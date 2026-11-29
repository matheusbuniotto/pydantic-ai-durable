"""Guardrails verifying README.md API snippets, SQLite concurrency, and sync durable_tool safety."""

from __future__ import annotations

import asyncio
import inspect
from pathlib import Path

import pytest
from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel

import pya_durable
import pydantic_ai_durable
from pydantic_ai_durable import (
    AgentEvent,
    ApprovalRequiredError,
    ConversationRecord,
    ConversationViewState,
    DurableConversation,
    DurableHarness,
    Harness,
    JsonlStorage,
    MemoryStorage,
    SagaContext,
    SagaPolicy,
    SagaResult,
    SqliteStorage,
    TaskRecord,
    TaskStatus,
    ToolInvocationStatus,
    approval_gate,
    create_models,
    define_saga,
    durable_execution_context,
    durable_tool,
    openrouter_provider,
    set_tool_partial_output,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_no_fictional_gpt_luna_references() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8").lower()
    assert "gpt-6-luna" not in readme
    assert "gpt-luna" not in readme

    for py_file in (REPO_ROOT / "src").rglob("*.py"):
        content = py_file.read_text(encoding="utf-8").lower()
        assert "gpt-6-luna" not in content, f"Found fictional model in {py_file}"
        assert "gpt-luna" not in content, f"Found fictional model in {py_file}"


def test_py_typed_markers_present() -> None:
    assert (Path(pydantic_ai_durable.__file__).parent / "py.typed").is_file()
    assert (Path(pya_durable.__file__).parent / "py.typed").is_file()


def test_readme_api_signatures_match_implementation() -> None:
    # 1. set_tool_partial_output must be awaited
    assert inspect.iscoroutinefunction(set_tool_partial_output)

    # 2. resolve_approval uses challenge_token=
    sig_resolve = inspect.signature(DurableHarness.resolve_approval)
    assert "challenge_token" in sig_resolve.parameters
    assert "token" not in sig_resolve.parameters

    # 3. SagaContext uses wait_on (not wait_for_children)
    assert hasattr(SagaContext, "wait_on")
    assert not hasattr(SagaContext, "wait_for_children")
    sig_wait = inspect.signature(SagaContext.wait_on)
    assert "child_task_ids" in sig_wait.parameters
    assert "next_step" in sig_wait.parameters
    assert "policy" in sig_wait.parameters

    # 4. fork uses fork_entry_id= (not entry_id=)
    for cls in (DurableHarness, DurableConversation):
        sig_fork = inspect.signature(cls.fork)
        assert "fork_entry_id" in sig_fork.parameters
        assert "new_conversation_id" in sig_fork.parameters
        assert "entry_id" not in sig_fork.parameters

    # 5. ConversationViewState & AgentEvent fields
    state = ConversationViewState(conversation_id="c1")
    assert hasattr(state, "transcript")
    assert hasattr(state, "active_task")
    assert not hasattr(state, "active_tasks")

    evt = AgentEvent(conversation_id="c1", event_type="turn_started")
    assert evt.event_type == "turn_started"
    assert not hasattr(evt, "payload")

    # 6. Storage backends & provider helpers exported cleanly
    assert SqliteStorage is not None
    assert MemoryStorage is not None
    assert JsonlStorage is not None
    assert callable(create_models)
    assert callable(openrouter_provider)


@pytest.mark.asyncio
async def test_readme_saga_definition_valid() -> None:
    @define_saga(name="cloud.provision_cluster", initial_step="reserve_nodes")
    class ProvisionClusterSaga:
        async def reserve_nodes(self, ctx: SagaContext) -> SagaResult:
            w1 = await ctx.spawn_child("cloud.reserve", {"type": "gpu-h100"})
            w2 = await ctx.spawn_child("cloud.reserve", {"type": "cpu-m6i"})
            return ctx.wait_on(
                [w1.task_id, w2.task_id],
                next_step="configure_network",
                policy=SagaPolicy.FAIL_FAST,
            )

        async def configure_network(self, ctx: SagaContext) -> SagaResult:
            ctx.state["cluster_ready"] = True
            return ctx.complete(result="Cluster active")

        async def compensate_reserve_nodes(self, ctx: SagaContext) -> None:
            pass

    assert ProvisionClusterSaga.name == "cloud.provision_cluster"
    assert ProvisionClusterSaga.initial_step == "reserve_nodes"
    assert "reserve_nodes" in ProvisionClusterSaga.steps
    assert "configure_network" in ProvisionClusterSaga.steps
    assert "reserve_nodes" in ProvisionClusterSaga.compensations


@pytest.mark.asyncio
async def test_sqlite_concurrent_forks_serialized_safely(tmp_path: Path) -> None:
    """Concurrent asyncio.gather forks and runs must not interleave SQLite transactions."""
    db_path = tmp_path / "concurrent.sqlite"
    async with SqliteStorage(db_path) as storage:
        agent = Agent(TestModel(custom_output_text="stem-ok"))
        harness = await Harness.open(storage, agent=agent, conversation_id="root-conc")
        root = await harness.root()
        res = await root.run("Seed shared context")
        assert res is not None

        forks = [
            await root.fork(
                fork_entry_id=res.leaf_entry_id,
                new_conversation_id=f"fork-{i}",
                agent=Agent(TestModel(custom_output_text=f"branch-{i}-ok")),
            )
            for i in range(6)
        ]

        results = await asyncio.gather(
            *[f.run(f"Prompt for branch {i}") for i, f in enumerate(forks)]
        )
        assert [r.output for r in results] == [f"branch-{i}-ok" for i in range(6)]
        assert await storage.check_integrity()


@pytest.mark.asyncio
async def test_sync_durable_tool_enforces_approval_gate(tmp_path: Path) -> None:
    """Sync @durable_tool(require_approval=True) must not silently skip approval gates."""
    executed = False

    @durable_tool(replay="unsafe", require_approval=True, approval_prompt="Approve sync action")
    def dangerous_sync_op(target: str) -> str:
        nonlocal executed
        executed = True
        return f"deleted {target}"

    async with SqliteStorage(tmp_path / "sync_appr.sqlite") as storage:
        await storage.insert_conversation(
            ConversationRecord(conversation_id="c-sync", agent_config_json="{}")
        )
        await storage.insert_task(
            TaskRecord(
                task_id="t-sync",
                task_type="user_turn",
                status=TaskStatus.RUNNING,
                owner_kind="conversation",
                owner_id="c-sync",
                phase="running",
                input_json="{}",
                state_json="{}",
            )
        )
        async with durable_execution_context(storage, "t-sync", "c-sync"):
            with pytest.raises(ApprovalRequiredError) as exc_info:
                await dangerous_sync_op("prod-db")

        assert not executed
        pending = await storage.list_pending_approvals("c-sync")
        assert len(pending) == 1
        assert pending[0].challenge_token == exc_info.value.challenge_token


@pytest.mark.asyncio
async def test_sync_unsafe_durable_tool_records_before_crash(tmp_path: Path) -> None:
    """Sync @durable_tool(replay='unsafe') must persist STARTED before executing the function."""

    class _SyncCrash(BaseException):
        pass

    @durable_tool(replay="unsafe")
    def crash_sync_charge(amount: int) -> str:
        raise _SyncCrash(f"crash during {amount}")

    async with SqliteStorage(tmp_path / "sync_unsafe.sqlite") as storage:
        await storage.insert_conversation(
            ConversationRecord(conversation_id="c-sync-u", agent_config_json="{}")
        )
        await storage.insert_task(
            TaskRecord(
                task_id="t-sync-u",
                task_type="user_turn",
                status=TaskStatus.RUNNING,
                owner_kind="conversation",
                owner_id="c-sync-u",
                phase="running",
                input_json="{}",
                state_json="{}",
            )
        )
        async with durable_execution_context(storage, "t-sync-u", "c-sync-u"):
            with pytest.raises(_SyncCrash):
                await crash_sync_charge(99)

        invocations = await storage.get_tool_invocations_by_task("t-sync-u")
        assert len(invocations) == 1
        assert invocations[0].tool_name == "crash_sync_charge"
        assert invocations[0].status == ToolInvocationStatus.STARTED


def test_sync_safe_tool_with_outer_approval_gate_does_not_skip() -> None:
    """Even a plain sync safe tool with @approval_gate stacked above must raise ApprovalRequiredError."""
    executed = False

    @approval_gate(prompt="Approve safe sync op")
    @durable_tool(replay="safe")
    def guarded_sync() -> str:
        nonlocal executed
        executed = True
        return "ok"

    with pytest.raises(ApprovalRequiredError):
        guarded_sync()
    assert not executed
