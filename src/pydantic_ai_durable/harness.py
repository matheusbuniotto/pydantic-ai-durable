from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    TypeVar,
)

from pydantic_ai import Agent

from pydantic_ai_durable._channel import _DurableChannelMixin
from pydantic_ai_durable.branching import DurableConversation, InvalidForkEntryError
from pydantic_ai_durable.engine import DurableStepEngine, TurnResult
from pydantic_ai_durable.extensions.registry import (
    ExtensionDefinition,
    ExtensionRegistry,
    SectionContext,
    global_extension_registry,
)
from pydantic_ai_durable.models import ConversationRecord
from pydantic_ai_durable.providers.registry import (
    ModelsRegistry,
    global_models_registry,
    resolve_agent,
)
from pydantic_ai_durable.storage.base import DurableStorage
from pydantic_ai_durable.tasks.recovery import CrashRecoveryManager

if TYPE_CHECKING:
    from pydantic_ai_durable.env import ExecutionEnv

TOutput = TypeVar("TOutput")
TDoc = TypeVar("TDoc")


class DurableHarness(_DurableChannelMixin, Generic[TOutput]):
    def __init__(
        self,
        agent: Agent[Any, TOutput] | Any = None,
        storage: DurableStorage | None = None,
        conversation_id: str | None = None,
        parent_conversation_id: str | None = None,
        fork_entry_id: str | None = None,
        compaction_threshold: int = 4000,
        auto_compact: bool = False,
        registry: ExtensionRegistry | None = None,
        env: ExecutionEnv | None = None,
        env_factory: Callable[[str, Path | str | None], ExecutionEnv] | ExecutionEnv | None = None,
        models: ModelsRegistry | None = None,
    ) -> None:
        if isinstance(agent, DurableStorage) and storage is None:
            storage = agent
            agent = None

        if storage is None:
            raise ValueError("A DurableStorage instance must be provided to DurableHarness")

        self.models = models or global_models_registry
        self.agent = resolve_agent(agent, models=self.models) if agent is not None else None
        self.storage = storage
        self.conversation_id = conversation_id or f"conv-{uuid.uuid4().hex[:12]}"
        self.parent_conversation_id = parent_conversation_id
        self.fork_entry_id = fork_entry_id
        self.current_leaf_entry_id: str | None = fork_entry_id
        self.engine = DurableStepEngine(storage)
        self.compaction_threshold = compaction_threshold
        self.auto_compact = auto_compact
        self.registry = registry if registry is not None else global_extension_registry
        self._env = env
        self._env_factory = env_factory
        self._busy = False
        self._initialized = False

    @classmethod
    async def open(
        cls,
        storage: DurableStorage,
        *,
        models: ModelsRegistry | None = None,
        registry: ExtensionRegistry | None = None,
        env: ExecutionEnv | None = None,
        env_factory: Callable[[str, Path | str | None], ExecutionEnv] | ExecutionEnv | None = None,
        agent: Any = None,
        conversation_id: str | None = None,
        compaction_threshold: int = 4000,
        auto_compact: bool = False,
    ) -> DurableHarness[Any]:
        await storage.init_db()
        harness = cls(
            agent=agent,
            storage=storage,
            conversation_id=conversation_id,
            compaction_threshold=compaction_threshold,
            auto_compact=auto_compact,
            registry=registry,
            env=env,
            env_factory=env_factory,
            models=models,
        )
        await harness._ensure_conversation()
        return harness

    def get_conversation_env(
        self,
        conversation_id: str | None = None,
        cwd: Path | str | None = None,
    ) -> ExecutionEnv:
        target_id = conversation_id or self.conversation_id
        if self._env is not None:
            return self._env
        if self._env_factory is not None:
            if callable(self._env_factory):
                return self._env_factory(target_id, cwd)
            return self._env_factory
        from pydantic_ai_durable.env import LocalExecutionEnv

        return LocalExecutionEnv(cwd=cwd or Path.cwd())

    @property
    def env(self) -> ExecutionEnv:
        return self.get_conversation_env()

    def install_extension(self, ext: ExtensionDefinition) -> None:
        self.registry.install(ext)

    def uninstall_extension(self, name: str) -> None:
        self.registry.uninstall(name)

    async def root(
        self,
        options_or_agent: Any = None,
        *,
        agent: Any = None,
        cwd: Path | str | None = None,
        env: ExecutionEnv | None = None,
    ) -> DurableConversation:
        target_agent = agent
        target_cwd = cwd
        target_env = env

        if isinstance(options_or_agent, dict):
            if "agent" in options_or_agent and target_agent is None:
                target_agent = options_or_agent["agent"]
            if "cwd" in options_or_agent and target_cwd is None:
                target_cwd = options_or_agent["cwd"]
            if "env" in options_or_agent and target_env is None:
                target_env = options_or_agent["env"]
            if target_agent is None and (
                "model" in options_or_agent or "provider" in options_or_agent
            ):
                target_agent = options_or_agent
        elif options_or_agent is not None and target_agent is None:
            target_agent = options_or_agent

        resolved_agent = (
            resolve_agent(target_agent, models=self.models)
            if target_agent is not None
            else self.agent
        )
        conv_env = target_env or self.get_conversation_env(self.conversation_id, cwd=target_cwd)

        conv = DurableConversation(
            conversation_id=self.conversation_id,
            storage=self.storage,
            agent=resolved_agent,
            parent_conversation_id=self.parent_conversation_id,
            fork_entry_id=self.fork_entry_id,
            current_leaf_entry_id=self.current_leaf_entry_id,
            compaction_threshold=self.compaction_threshold,
            auto_compact=self.auto_compact,
            env=conv_env,
            env_factory=self._env_factory,
            models=self.models,
        )
        await conv._ensure_conversation()
        return conv

    async def conversation(
        self,
        conversation_id: str,
        *,
        agent: Any = None,
        cwd: Path | str | None = None,
        env: ExecutionEnv | None = None,
    ) -> DurableConversation:
        resolved_agent = (
            resolve_agent(agent, models=self.models) if agent is not None else self.agent
        )
        conv_env = env or self.get_conversation_env(conversation_id, cwd=cwd)

        conv = DurableConversation(
            conversation_id=conversation_id,
            storage=self.storage,
            agent=resolved_agent,
            compaction_threshold=self.compaction_threshold,
            auto_compact=self.auto_compact,
            env=conv_env,
            env_factory=self._env_factory,
            models=self.models,
        )
        await conv._ensure_conversation()
        return conv

    async def close(self) -> None:
        if hasattr(self.storage, "close"):
            await self.storage.close()

    async def submit(
        self,
        prompt: str | dict[str, Any] | None = None,
        deps: Any = None,
        request_id: str | None = None,
        when_busy: str | None = None,
    ) -> TurnResult[TOutput] | None:
        effective_prompt = prompt
        effective_req_id = request_id
        if isinstance(prompt, dict):
            effective_req_id = request_id or prompt.get("requestId") or prompt.get("request_id")
            effective_prompt = prompt.get("content") or prompt.get("prompt") or prompt.get("input")

        section_ctx = SectionContext(conversation_id=self.conversation_id)
        rendered_sections = await self.registry.render_prompt_sections(section_ctx)
        if rendered_sections:
            if effective_prompt:
                effective_prompt = f"{rendered_sections}\n\n{effective_prompt}"
            else:
                effective_prompt = rendered_sections
        return await self.run(
            prompt=effective_prompt,
            deps=deps,
            request_id=effective_req_id,
            when_busy=when_busy,
        )

    async def resume(self, task_id: str | None = None) -> Any:
        manager = CrashRecoveryManager(self.storage, agent=self.agent)
        res = await manager.resume(task_id=task_id)
        if isinstance(res, TurnResult):
            self.current_leaf_entry_id = res.leaf_entry_id
        return res

    async def fork(
        self,
        fork_entry_id: str | None = None,
        new_conversation_id: str | None = None,
        agent: Any = None,
        env: ExecutionEnv | None = None,
    ) -> DurableHarness[Any]:
        await self._ensure_conversation()

        target_fork_id = fork_entry_id or self.current_leaf_entry_id
        if target_fork_id:
            ancestor = await self.storage.get_transcript_entry(target_fork_id)
            if ancestor is None:
                raise InvalidForkEntryError(f"Fork entry {target_fork_id} not found")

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

        child = DurableHarness(
            agent=child_agent,
            storage=self.storage,
            conversation_id=child_conv_id,
            parent_conversation_id=self.conversation_id,
            fork_entry_id=target_fork_id,
            compaction_threshold=self.compaction_threshold,
            auto_compact=self.auto_compact,
            registry=self.registry,
            env=env if env is not None else self._env,
            env_factory=self._env_factory,
            models=self.models,
        )
        child._initialized = True
        return child


Harness = DurableHarness
