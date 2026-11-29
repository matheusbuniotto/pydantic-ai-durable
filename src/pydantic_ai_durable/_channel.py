"""Shared durable conversation channel behavior for DurableHarness and DurableConversation."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from typing import Any, TypeVar

import aiosqlite
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter

from pydantic_ai_durable.engine import DurableStepEngine, TurnResult
from pydantic_ai_durable.extensions.compaction import BackgroundCompactor
from pydantic_ai_durable.extensions.docs import DocDefinition, DocumentManager
from pydantic_ai_durable.extensions.memo import MemoManager
from pydantic_ai_durable.models import (
    ConversationRecord,
    SubmissionRecord,
    SubmissionStatus,
    TaskRecord,
    TaskStatus,
    TranscriptEntryKind,
    TranscriptEntryRecord,
)
from pydantic_ai_durable.providers.registry import ModelsRegistry, resolve_agent
from pydantic_ai_durable.steering import global_steering_queue
from pydantic_ai_durable.storage.base import DurableStorage
from pydantic_ai_durable.streaming.hub import (
    AgentEvent,
    ConversationViewState,
    ReactiveDocumentState,
    ReactiveViewState,
    StreamEvent,
    multiplayer_hub,
    stream_hub,
)
from pydantic_ai_durable.tasks.approvals import ApprovalManager, ApprovalRequestRecord

TDoc = TypeVar("TDoc")


def _repair_history_for_new_prompt(history: list[ModelMessage]) -> list[ModelMessage]:
    """Close out any dangling tool calls left by a crash before submitting a new user prompt."""
    if not history:
        return history
    try:
        from pydantic_ai.messages import repair_messages

        return repair_messages(history, repair_last_response=True)
    except Exception:
        return history


class _DurableChannelMixin:
    """Common durable channel operations shared by DurableHarness and DurableConversation."""

    conversation_id: str
    storage: DurableStorage
    models: ModelsRegistry
    agent: Any
    parent_conversation_id: str | None
    fork_entry_id: str | None
    current_leaf_entry_id: str | None
    engine: DurableStepEngine
    compaction_threshold: int
    auto_compact: bool
    _busy: bool
    _initialized: bool

    @property
    def approvals(self) -> ApprovalManager:
        return ApprovalManager(self.storage)

    def enqueue_steering(self, message: str) -> None:
        global_steering_queue.enqueue(self.conversation_id, message)

    def steer(self, message: str) -> None:
        global_steering_queue.enqueue(self.conversation_id, message)

    async def _ensure_conversation(self) -> None:
        if not self._initialized:
            await self.storage.init_db()
            existing = await self.storage.get_conversation(self.conversation_id)
            if existing is None:
                record = ConversationRecord(
                    conversation_id=self.conversation_id,
                    parent_conversation_id=self.parent_conversation_id,
                    fork_entry_id=self.fork_entry_id,
                    agent_config_json=json.dumps(
                        {"name": getattr(self.agent, "name", "agent") if self.agent else "agent"}
                    ),
                )
                await self.storage.insert_conversation(record)
            self._initialized = True

    async def watch(self) -> AsyncIterator[StreamEvent]:
        async for event in stream_hub.subscribe(self.conversation_id):
            yield event

    async def get_doc(
        self,
        doc_def: DocDefinition[TDoc],
        doc_id: str = "default",
        conn: aiosqlite.Connection | None = None,
    ) -> TDoc:
        await self._ensure_conversation()
        return await DocumentManager.get_doc(
            self.storage,
            doc_def,
            self.conversation_id,
            doc_id=doc_id,
            conn=conn,
        )

    async def set_doc(
        self,
        doc_def: DocDefinition[TDoc],
        value: TDoc,
        doc_id: str = "default",
        conn: aiosqlite.Connection | None = None,
    ) -> None:
        await self._ensure_conversation()
        await DocumentManager.set_doc(
            self.storage,
            doc_def,
            self.conversation_id,
            value,
            doc_id=doc_id,
            conn=conn,
        )
        await self.refresh_view_states()

    async def document_state(
        self,
        doc_def: DocDefinition[TDoc],
        doc_id: str = "default",
    ) -> ReactiveDocumentState[TDoc]:
        current_val = await self.get_doc(doc_def, doc_id=doc_id)
        r_doc: ReactiveDocumentState[TDoc] = ReactiveDocumentState(current_val)
        stream_hub.register_reactive_doc(self.conversation_id, doc_def.doc_type, doc_id, r_doc)
        return r_doc

    async def memo(self, key: str, value: Any = None) -> Any:
        return await MemoManager.memo(self.storage, self.conversation_id, key, value)

    def connect_client(self, client_id: str) -> None:
        multiplayer_hub.connect(self.conversation_id, client_id)
        try:
            asyncio.create_task(self.refresh_view_states())
        except RuntimeError:
            pass

    def disconnect_client(self, client_id: str) -> None:
        multiplayer_hub.disconnect(self.conversation_id, client_id)
        try:
            asyncio.create_task(self.refresh_view_states())
        except RuntimeError:
            pass

    def get_connected_clients(self) -> list[str]:
        return multiplayer_hub.get_connected_clients(self.conversation_id)

    async def watch_events(self) -> AsyncIterator[AgentEvent]:
        async for evt in stream_hub.subscribe_events(self.conversation_id):
            yield evt

    async def _build_view_snapshot(self, version: int = 1) -> ConversationViewState:
        transcript_entries = await self.get_transcript()
        formatted_entries = []
        for e in transcript_entries:
            try:
                msg = json.loads(e.message_json)
            except Exception:
                msg = e.message_json
            formatted_entries.append(
                {
                    "entry_id": e.entry_id,
                    "kind": e.kind.value,
                    "created_at": e.created_at,
                    "message": msg,
                }
            )

        doc_records = await self.storage.list_durable_docs(self.conversation_id)
        docs_dict: dict[str, Any] = {}
        for d in doc_records:
            try:
                docs_dict[f"{d.doc_type}:{d.doc_id}"] = json.loads(d.data_json)
            except Exception:
                docs_dict[f"{d.doc_type}:{d.doc_id}"] = d.data_json

        status = "busy" if self._busy else "idle"
        clients = multiplayer_hub.get_connected_clients(self.conversation_id)

        pending_records = await self.approvals.list_pending(self.conversation_id)
        pending_approvals = [
            {
                "challenge_token": p.challenge_token,
                "task_id": p.task_id,
                "tool_name": p.tool_name,
                "args": json.loads(p.args_json) if isinstance(p.args_json, str) else p.args_json,
                "prompt_message": p.prompt_message,
                "status": p.status.value if hasattr(p.status, "value") else str(p.status),
                "created_at": p.created_at,
                "expires_at": p.expires_at,
            }
            for p in pending_records
        ]

        return ConversationViewState(
            conversation_id=self.conversation_id,
            status=status,
            current_leaf_entry_id=self.current_leaf_entry_id,
            entries=formatted_entries,
            docs=docs_dict,
            connected_clients=clients,
            pending_approvals=pending_approvals,
            version=version,
        )

    async def view_state(self) -> ReactiveViewState:
        await self._ensure_conversation()
        snapshot = await self._build_view_snapshot(version=1)
        rv = ReactiveViewState(snapshot)
        stream_hub.register_reactive_view(self.conversation_id, rv)
        return rv

    async def refresh_view_states(self) -> None:
        views = stream_hub._reactive_views.get(self.conversation_id, set())
        if not views:
            return
        base_snapshot = await self._build_view_snapshot(version=1)
        for rv in list(views):
            new_state = ConversationViewState(
                conversation_id=base_snapshot.conversation_id,
                status=base_snapshot.status,
                current_leaf_entry_id=base_snapshot.current_leaf_entry_id,
                entries=base_snapshot.entries,
                docs=base_snapshot.docs,
                connected_clients=base_snapshot.connected_clients,
                pending_approvals=base_snapshot.pending_approvals,
                version=rv.value.version + 1,
            )
            rv.notify(new_state)

    async def get_transcript(self) -> list[TranscriptEntryRecord]:
        leaf_id = self.current_leaf_entry_id or self.fork_entry_id
        if not leaf_id:
            return await self.storage.get_conversation_transcript(self.conversation_id)
        return await self.storage.get_ancestor_entries(leaf_id)

    async def get_history(self) -> list[ModelMessage]:
        entries = await self.get_transcript()
        handoff_idx = -1
        for i, e in enumerate(entries):
            if e.kind == TranscriptEntryKind.SYSTEM:
                try:
                    data = json.loads(e.message_json)
                    if data.get("type") == "handoff":
                        handoff_idx = i
                except Exception:
                    pass

        if handoff_idx != -1:
            entries = entries[handoff_idx + 1 :]

        messages: list[ModelMessage] = []
        for e in entries:
            if e.kind in (
                TranscriptEntryKind.MODEL_REQUEST,
                TranscriptEntryKind.MODEL_RESPONSE,
                TranscriptEntryKind.TOOL_CALL,
            ):
                try:
                    parsed = ModelMessagesTypeAdapter.validate_json(e.message_json)
                    messages.extend(parsed)
                except Exception:
                    pass
        return messages

    async def run(
        self,
        prompt: str | None = None,
        deps: Any = None,
        request_id: str | None = None,
        when_busy: str | None = None,
    ) -> Any:
        if self._busy:
            if when_busy == "steer" and prompt:
                global_steering_queue.enqueue(self.conversation_id, prompt)
                return None
            raise RuntimeError(f"Conversation {self.conversation_id} is busy")

        if prompt is None or not prompt.strip():
            steer = global_steering_queue.pop_next(self.conversation_id)
            if steer:
                prompt = steer
            else:
                raise ValueError("Prompt cannot be empty")

        if self.agent is None:
            self.agent = self.models.create_agent()
        elif not isinstance(self.agent, Agent):
            self.agent = resolve_agent(self.agent, models=self.models)

        await self._ensure_conversation()

        self._busy = True
        try:
            stream_hub.publish(
                self.conversation_id,
                StreamEvent(
                    conversation_id=self.conversation_id,
                    event_type="turn_started",
                    data={"prompt": prompt, "request_id": request_id},
                ),
            )
            await self.refresh_view_states()

            if request_id:
                existing = await self.storage.get_submission(request_id)
                if existing is not None and existing.status == SubmissionStatus.SETTLED:
                    output_val = existing.result_json
                    if output_val is not None:
                        try:
                            output_val = json.loads(output_val)
                        except Exception:
                            pass
                    return TurnResult(
                        output=output_val,
                        leaf_entry_id=self.current_leaf_entry_id or "",
                        all_messages=[],
                        token_usage={},
                    )

            history = _repair_history_for_new_prompt(await self.get_history())

            task_id = f"task-{uuid.uuid4().hex[:12]}"
            task = TaskRecord(
                task_id=task_id,
                task_type="user_turn",
                status=TaskStatus.PENDING,
                owner_kind="conversation",
                owner_id=self.conversation_id,
                phase="pending",
                input_json=json.dumps({"prompt": prompt}),
                state_json=json.dumps({"phase": "pending"}),
            )
            await self.storage.insert_task(task)

            if request_id:
                submission = SubmissionRecord(
                    request_id=request_id,
                    conversation_id=self.conversation_id,
                    prompt_text=prompt,
                    task_id=task_id,
                    status=SubmissionStatus.ACTIVE,
                )
                await self.storage.insert_submission(submission)

            parent_id = self.current_leaf_entry_id or self.fork_entry_id

            turn_result = await self.engine.run_turn(
                agent=self.agent,
                user_prompt=prompt,
                conversation_id=self.conversation_id,
                task_id=task_id,
                parent_entry_id=parent_id,
                message_history=history if history else None,
                deps=deps,
            )

            self.current_leaf_entry_id = turn_result.leaf_entry_id

            if turn_result.waiting_approval:
                stream_hub.publish(
                    self.conversation_id,
                    StreamEvent(
                        conversation_id=self.conversation_id,
                        event_type="approval_requested",
                        data={
                            "challenge_token": turn_result.challenge_token,
                            "task_id": task_id,
                        },
                    ),
                )
            else:
                stream_hub.publish(
                    self.conversation_id,
                    StreamEvent(
                        conversation_id=self.conversation_id,
                        event_type="turn_completed",
                        data={
                            "output": turn_result.output,
                            "token_usage": turn_result.token_usage,
                        },
                    ),
                )
            await self.refresh_view_states()

            if (
                not turn_result.waiting_approval
                and self.auto_compact
                and BackgroundCompactor.should_compact(
                    turn_result.token_usage.get("total_tokens", 0),
                    threshold=self.compaction_threshold,
                )
            ):
                await BackgroundCompactor.compact_conversation(
                    self.storage,
                    self.conversation_id,
                    turn_result.leaf_entry_id,
                )

            if request_id and not turn_result.waiting_approval:
                out_str = (
                    turn_result.output.model_dump_json()
                    if hasattr(turn_result.output, "model_dump_json")
                    else (
                        json.dumps(turn_result.output)
                        if isinstance(turn_result.output, (dict, list, int, float, bool))
                        else str(turn_result.output)
                    )
                )
                await self.storage.update_submission(
                    request_id=request_id,
                    status=SubmissionStatus.SETTLED,
                    result_json=out_str,
                )

            return turn_result
        finally:
            self._busy = False
            await self.refresh_view_states()

    run_turn = run

    async def resolve_approval(
        self,
        challenge_token: str,
        approved: bool,
        reason: str = "",
        override_args: dict[str, Any] | None = None,
        approver: str = "operator",
    ) -> ApprovalRequestRecord:
        rec = await self.approvals.resolve(
            challenge_token=challenge_token,
            approved=approved,
            reason=reason,
            override_args=override_args,
            approver=approver,
        )
        await self.refresh_view_states()
        return rec

    async def list_pending_approvals(self) -> list[ApprovalRequestRecord]:
        return await self.approvals.list_pending(self.conversation_id)

    async def wait_for_approval(
        self,
        challenge_token: str,
        poll_interval: float = 0.05,
        timeout: float | None = None,
    ) -> ApprovalRequestRecord:
        return await self.approvals.wait_for_resolution(
            challenge_token=challenge_token,
            poll_interval=poll_interval,
            timeout=timeout,
        )

    async def run_saga(
        self,
        saga_def: Any,
        input_data: Any,
        task_id: str | None = None,
    ) -> Any:
        from pydantic_ai_durable.tasks.sagas import SagaCoordinator
        from pydantic_ai_durable.tasks.tree import TaskRunner

        runner = TaskRunner(self.storage)
        coordinator = SagaCoordinator(self.storage, task_runner=runner, stream_hub=stream_hub)
        return await coordinator.run_saga(
            saga_def=saga_def,
            input_data=input_data,
            task_id=task_id,
            owner_kind="conversation",
            owner_id=self.conversation_id,
            conversation_id=self.conversation_id,
        )

    async def wait_for_task(
        self,
        task_id: str,
        poll_interval: float = 0.05,
        timeout: float | None = None,
    ) -> TaskRecord:
        from pydantic_ai_durable.tasks.tree import TaskRunner

        runner = TaskRunner(self.storage)
        return await runner.wait_for_task(task_id, poll_interval=poll_interval, timeout=timeout)
