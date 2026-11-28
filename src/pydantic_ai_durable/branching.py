from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from pydantic_ai import Agent

from pydantic_ai_durable._channel import _DurableChannelMixin
from pydantic_ai_durable.engine import DurableStepEngine
from pydantic_ai_durable.models import (
    ConversationRecord,
    TranscriptEntryRecord,
)
from pydantic_ai_durable.providers.registry import (
    ModelsRegistry,
    global_models_registry,
    resolve_agent,
)
from pydantic_ai_durable.storage.base import DurableStorage

if TYPE_CHECKING:
    from pydantic_ai_durable.env import ExecutionEnv

logger = logging.getLogger("pydantic_ai_durable.branching")

TDoc = TypeVar("TDoc")


class InvalidForkEntryError(ValueError):
    pass


async def get_branch_ancestors(
    storage: DurableStorage,
    leaf_entry_id: str,
) -> list[TranscriptEntryRecord]:
    if not leaf_entry_id:
        return []
    return await storage.get_ancestor_entries(leaf_entry_id)


class DurableConversation(_DurableChannelMixin):
    def __init__(
        self,
        conversation_id: str,
        storage: DurableStorage,
        agent: Agent[Any, Any] | Any = None,
        parent_conversation_id: str | None = None,
        fork_entry_id: str | None = None,
        current_leaf_entry_id: str | None = None,
        compaction_threshold: int = 4000,
        auto_compact: bool = False,
        env: ExecutionEnv | None = None,
        env_factory: Callable[[str, Path | str | None], ExecutionEnv] | ExecutionEnv | None = None,
        models: ModelsRegistry | None = None,
    ) -> None:
        self.conversation_id = conversation_id
        self.storage = storage
        self.models = models or global_models_registry
        self.agent = resolve_agent(agent, models=self.models) if agent is not None else None
        self.parent_conversation_id = parent_conversation_id
        self.fork_entry_id = fork_entry_id
        self.current_leaf_entry_id = current_leaf_entry_id or fork_entry_id
        self.engine = DurableStepEngine(storage)
        self.compaction_threshold = compaction_threshold
        self.auto_compact = auto_compact
        self._env = env
        self._env_factory = env_factory
        self._busy = False
        self._initialized = False

    @property
    def env(self) -> ExecutionEnv:
        if self._env is not None:
            return self._env
        if self._env_factory is not None:
            if callable(self._env_factory):
                return self._env_factory(self.conversation_id, None)
            return self._env_factory
        from pydantic_ai_durable.env import LocalExecutionEnv

        return LocalExecutionEnv(cwd=Path.cwd())

    async def fork(
        self,
        fork_entry_id: str | None = None,
        new_conversation_id: str | None = None,
        agent: Any = None,
        env: ExecutionEnv | None = None,
    ) -> DurableConversation:
        target_fork_id = fork_entry_id or self.current_leaf_entry_id
        if target_fork_id is None:
            raise InvalidForkEntryError("Fork entry ID cannot be None")

        entry = await self.storage.get_transcript_entry(target_fork_id)
        if entry is None:
            raise InvalidForkEntryError(f"Fork entry '{target_fork_id}' does not exist in storage")

        child_conv_id = new_conversation_id or f"conv-{uuid.uuid4().hex[:12]}"
        child_agent = resolve_agent(agent, models=self.models) if agent is not None else self.agent

        record = ConversationRecord(
            conversation_id=child_conv_id,
            parent_conversation_id=self.conversation_id,
            fork_entry_id=target_fork_id,
            agent_config_json=json.dumps(
                {"name": getattr(child_agent, "name", "agent") if child_agent else "agent"}
            ),
        )
        await self.storage.insert_conversation(record)

        child = DurableConversation(
            conversation_id=child_conv_id,
            storage=self.storage,
            agent=child_agent,
            parent_conversation_id=self.conversation_id,
            fork_entry_id=target_fork_id,
            current_leaf_entry_id=target_fork_id,
            compaction_threshold=self.compaction_threshold,
            auto_compact=self.auto_compact,
            env=env if env is not None else self._env,
            env_factory=self._env_factory,
            models=self.models,
        )
        child._initialized = True
        return child

    async def submit(
        self,
        prompt: str | dict[str, Any] | None = None,
        deps: Any = None,
        request_id: str | None = None,
        when_busy: str | None = None,
    ) -> Any:
        effective_prompt = prompt
        effective_req_id = request_id
        if isinstance(prompt, dict):
            effective_req_id = request_id or prompt.get("requestId") or prompt.get("request_id")
            effective_prompt = prompt.get("content") or prompt.get("prompt") or prompt.get("input")
        return await self.run(
            prompt=effective_prompt,
            deps=deps,
            request_id=effective_req_id,
            when_busy=when_busy,
        )


Conversation = DurableConversation
