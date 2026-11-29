"""Real AI Provider Evaluation Suite for pydantic-ai-durable.

Validates the 9 core durable agent behaviors inspired by Pi Durable:
1. Multi-turn memory & parent-pointer context recall across storage reboots.
2. Tool call lifecycle & result synthesis by the LLM.
3. Crash recovery & replay safety without duplicating mutating calls.
4. Human approval gate: interception, challenge token, parameter override.
5. O(1) transcript branching (forking) into independent concurrent threads.
6. In-flight active steering mid-turn redirection.
7. Subagent worker tool delegation pattern (subagent-pattern.ts).
8. Durable documents & atomic state mutation (durable-document-extension.ts).
9. Distributed task saga with reverse compensation rollback (durable-task-saga.ts).

Supports:
- OpenRouter (`OPENROUTER_API_KEY`, default model: `openrouter:openai/gpt-4o-mini`)
- OpenAI (`OPENAI_API_KEY`)
- Anthropic (`ANTHROPIC_API_KEY`)
- Google Gemini (`GEMINI_API_KEY`)
- Groq (`GROQ_API_KEY`)
- Local Ollama / vLLM (--model ollama:llama3)
- Automatic offline FunctionModel behavioral harness when no live keys are configured.
"""

import argparse
import asyncio
import json
import os
import shutil
import tempfile
import time
from typing import Any

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from pydantic_ai_durable import (
    AioSqliteStorage,
    ApprovalManager,
    ApprovalRequiredError,
    ApprovalStatus,
    ConversationRecord,
    CrashRecoveryManager,
    DocumentManager,
    DurableConversation,
    DurableHarness,
    SagaCoordinator,
    SagaExecutionError,
    SagaResult,
    SubagentManager,
    TaskRecord,
    TaskStatus,
    ToolInvocationStatus,
    current_durable_context,
    define_doc,
    define_saga,
    durable_execution_context,
    durable_tool,
    normalize_model_name,
    set_tool_partial_output,
)


def _user_texts(messages: list[ModelMessage]) -> list[str]:
    texts: list[str] = []
    for msg in messages:
        for part in msg.parts:
            if isinstance(part, UserPromptPart):
                texts.append(str(part.content))
    return texts


def _tool_returns(messages: list[ModelMessage]) -> list[ToolReturnPart]:
    return [p for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]


def get_agent_for_provider(model_name: str | None = None) -> tuple[Agent, str]:
    """Detect available provider credentials or return offline behavioral fallback agent."""
    model_name = normalize_model_name(model_name)
    if model_name:
        print(f"[AI Provider] Explicit model requested: {model_name}")
        return Agent(model_name), model_name

    openrouter_key = os.environ.get("OPENROUTER_API_KEY")
    openai_key = os.environ.get("OPENAI_API_KEY")
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
    gemini_key = os.environ.get("GEMINI_API_KEY")
    groq_key = os.environ.get("GROQ_API_KEY")

    if openrouter_key and not openrouter_key.startswith("sk-or-placeholder"):
        model = "openrouter:openai/gpt-4o-mini"
        print(f"[AI Provider] Detected OPENROUTER_API_KEY -> using {model}")
        return Agent(model), model
    elif openai_key and not openai_key.startswith("sk-placeholder"):
        model = "openai:gpt-4o-mini"
        print(f"[AI Provider] Detected OPENAI_API_KEY -> using {model}")
        return Agent(model), model
    elif anthropic_key:
        model = "anthropic:claude-3-5-haiku-latest"
        print(f"[AI Provider] Detected ANTHROPIC_API_KEY -> using {model}")
        return Agent(model), model
    elif gemini_key:
        model = "google-gla:gemini-1.5-flash"
        print(f"[AI Provider] Detected GEMINI_API_KEY -> using {model}")
        return Agent(model), model
    elif groq_key:
        model = "groq:llama-3.3-70b-versatile"
        print(f"[AI Provider] Detected GROQ_API_KEY -> using {model}")
        return Agent(model), model
    else:
        print(
            "[AI Provider] No live API key found (set OPENROUTER_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY, or GEMINI_API_KEY)."
        )
        print(
            "[AI Provider] Running with offline FunctionModel behavioral harnesses to verify durability end-to-end."
        )
        fallback_model = TestModel()
        return Agent(fallback_model), "test:function-model-harness"


def print_eval_header(num: int, title: str) -> None:
    print(f"\n{'=' * 75}\nEVAL {num}: {title}\n{'=' * 75}")


async def eval_1_multi_turn_memory(agent: Agent, model_name: str, temp_dir: str) -> bool:
    print_eval_header(1, "Multi-Turn Memory & Context Recall Across Storage")
    db_path = os.path.join(temp_dir, "eval1.sqlite")

    is_fallback = "test:" in model_name
    if is_fallback:

        def memory_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            prompts = _user_texts(messages)
            if len(prompts) == 1:
                return ModelResponse(parts=[TextPart("Acknowledged.")])
            prior_history = "\n".join(prompts[:-1])
            if "Aethelgard" in prior_history and "SILVER-FOX-99" in prior_history:
                return ModelResponse(
                    parts=[
                        TextPart(
                            "Your project is Aethelgard and deployment target region is SILVER-FOX-99."
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart("I do not have that in my conversation history.")])

        agent = Agent(FunctionModel(memory_model))

    async with AioSqliteStorage(db_path) as storage:
        harness = DurableHarness(agent, storage, conversation_id="conv-eval1")

        # Turn 1: Seed conversational memory
        prompt_1 = (
            "My project is Aethelgard and deployment target region is SILVER-FOX-99. Acknowledge."
        )
        print(f"-> User Turn 1: '{prompt_1}'")
        r1 = await harness.run(prompt_1)
        print(f"<- Model Turn 1: {r1.output}")

        # Turn 2: Query memory
        prompt_2 = "What is my project name and deployment target region?"
        print(f"-> User Turn 2: '{prompt_2}'")
        r2 = await harness.run(prompt_2)
        print(f"<- Model Turn 2: {r2.output}")

        transcript = await storage.get_conversation_transcript("conv-eval1")
        print(f"-> Storage verification: {len(transcript)} entries committed in WAL")

        recalled = "Aethelgard" in r2.output and "SILVER-FOX" in r2.output
        print(f"-> Recall verification: {'PASSED' if recalled else 'FAILED'}")
        assert recalled
        assert len(transcript) >= 4
        return True


async def eval_2_durable_tool_calling(agent: Agent, model_name: str, temp_dir: str) -> bool:
    print_eval_header(2, "Durable Tool Execution & Result Synthesis")
    db_path = os.path.join(temp_dir, "eval2.sqlite")

    tool_called = False

    @durable_tool(replay="safe")
    async def compute_hosting_cost(servers: int, hours: int, tier: str) -> dict[str, Any]:
        nonlocal tool_called
        tool_called = True
        rates = {"basic": 0.05, "pro": 0.20, "enterprise": 0.80}
        rate = rates.get(tier, 0.10)
        total = servers * hours * rate
        return {"total_cost": total, "servers": servers, "hours": hours, "tier": tier}

    is_fallback = "test:" in model_name
    if is_fallback:

        def tool_calling_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            returns = _tool_returns(messages)
            if not returns:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            "compute_hosting_cost",
                            {"servers": 4, "hours": 10, "tier": "pro"},
                        )
                    ]
                )
            payload = returns[-1].content
            total = payload["total_cost"] if isinstance(payload, dict) else payload
            return ModelResponse(
                parts=[TextPart(f"The total cost for 4 pro servers for 10 hours is ${total:.2f}.")]
            )

        agent = Agent(FunctionModel(tool_calling_model), tools=[compute_hosting_cost])
    else:
        agent = Agent(model_name, tools=[compute_hosting_cost])

    async with AioSqliteStorage(db_path) as storage:
        harness = DurableHarness(agent, storage, conversation_id="conv-eval2")

        prompt = "Calculate the total hosting cost for 4 'pro' servers running for 10 hours."
        print(f"-> User Prompt: '{prompt}'")
        res = await harness.run(prompt)
        print(f"<- Model Response: {res.output}")

        invocations = await storage.get_tool_invocations_by_status(ToolInvocationStatus.COMPLETED)
        print(f"-> Tool Invocations Recorded: {len(invocations)} entries")
        synthesized = "8" in res.output or "8.00" in res.output or "$8" in res.output
        print(f"-> Tool Synthesis: {'PASSED' if synthesized else 'FAILED'}")
        assert tool_called
        assert synthesized
        assert len(invocations) >= 1
        return True


class SimulatedHostCrash(BaseException):
    """Simulates an abrupt process crash or host termination."""


async def eval_3_crash_recovery_tool_replay(agent: Agent, model_name: str, temp_dir: str) -> bool:
    print_eval_header(3, "Crash Recovery & Idempotent Tool Replay Safety")
    db_path = os.path.join(temp_dir, "eval3.sqlite")

    charge_count = 0
    read_count = 0

    @durable_tool(replay="safe")
    async def read_account_balance(account_id: str) -> str:
        nonlocal read_count
        read_count += 1
        return f"Balance for {account_id}: $5,000"

    @durable_tool(replay="unsafe")
    async def charge_card(account_id: str, amount: int) -> str:
        nonlocal charge_count
        charge_count += 1
        await set_tool_partial_output("Sent authorization to Stripe...")
        raise SimulatedHostCrash("Sudden host failure during unsafe charge_card")
        return f"Charged ${amount} to {account_id}"

    async with AioSqliteStorage(db_path) as storage:
        conv = ConversationRecord(conversation_id="conv-eval3", agent_config_json="{}")
        await storage.insert_conversation(conv)

        task = TaskRecord(
            task_id="task-eval3-crash",
            task_type="turn",
            status=TaskStatus.RUNNING,
            owner_kind="conversation",
            owner_id="conv-eval3",
            phase="running",
            input_json=json.dumps({"prompt": "Process payment"}),
            state_json="{}",
        )
        await storage.insert_task(task)

        try:
            async with durable_execution_context(
                storage, task_id="task-eval3-crash", conversation_id="conv-eval3"
            ):
                await read_account_balance("ACC-1")
                await charge_card("ACC-1", 250)
        except SimulatedHostCrash:
            print("-> HOST CRASH DETECTED mid-flight during unsafe mutating charge_card!")

        print(f"-> Pre-crash executions: read={read_count}, charge={charge_count}")
        assert charge_count == 1
        assert read_count == 1

    print("-> PROCESS CRASH SIMULATED. Reopening storage on new harness instance...")
    async with AioSqliteStorage(db_path) as storage2:
        recovery = CrashRecoveryManager(storage2)
        results = await recovery.reconcile_all()
        print(f"-> Crash Recovery reconciled: {len(results)} task(s)")

        invocations = await storage2.get_tool_invocations_by_task("task-eval3-crash")
        statuses = {inv.tool_name: inv.status for inv in invocations}
        print(f"-> Invocations in storage after recovery: {statuses}")
        assert statuses.get("charge_card") == ToolInvocationStatus.INTERRUPTED
        assert charge_count == 1
        print("-> Replay Safety: Unsafe mutating tool was NOT duplicated.")
        return True


async def eval_4_approval_gate_intervention(agent: Agent, model_name: str, temp_dir: str) -> bool:
    print_eval_header(4, "Human Approval Gate: Deferred Interception & Argument Overrides")
    db_path = os.path.join(temp_dir, "eval4.sqlite")

    deleted_buckets: list[str] = []

    @durable_tool(
        require_approval=True, approval_prompt="Authorize S3 Bucket Deletion", timeout_seconds=120
    )
    async def delete_storage_bucket(bucket_name: str) -> str:
        deleted_buckets.append(bucket_name)
        return f"Bucket '{bucket_name}' has been permanently purged."

    async with AioSqliteStorage(db_path) as storage:
        approver = ApprovalManager(storage)

        conv = ConversationRecord(conversation_id="conv-eval4", agent_config_json="{}")
        await storage.insert_conversation(conv)

        task = TaskRecord(
            task_id="task-eval4-gate",
            task_type="turn",
            status=TaskStatus.RUNNING,
            owner_kind="conversation",
            owner_id="conv-eval4",
            phase="running",
            input_json="{}",
            state_json="{}",
        )
        await storage.insert_task(task)

        print("-> Agent executes delete_storage_bucket('production-customer-data-2024')")
        async with durable_execution_context(
            storage, task_id="task-eval4-gate", conversation_id="conv-eval4"
        ):
            try:
                await delete_storage_bucket("production-customer-data-2024")
                raise AssertionError("Should have raised ApprovalRequiredError!")
            except ApprovalRequiredError as req_err:
                challenge_token = req_err.challenge_token
                print(f"<- Gate Intercepted: Challenge token generated: {challenge_token}")

        pending = await approver.list_pending("conv-eval4")
        assert len(pending) == 1
        print(
            f"-> Operator reviews challenge: {pending[0].challenge_token} ({pending[0].prompt_message})"
        )
        print(f"-> Proposed args: {pending[0].args_json}")

        print("-> Operator APPROVES with override: bucket_name='staging-scratch-delete-me'")
        resolved = await approver.resolve(
            challenge_token=challenge_token,
            approved=True,
            approver="security-admin@company.com",
            override_args={"bucket_name": "staging-scratch-delete-me"},
        )
        assert resolved.status == ApprovalStatus.APPROVED

        async with durable_execution_context(
            storage, task_id="task-eval4-gate", conversation_id="conv-eval4"
        ):
            res = await delete_storage_bucket("production-customer-data-2024")
            print(f"<- Resumed Tool Execution: {res}")

        print(f"-> Buckets actually deleted: {deleted_buckets}")
        assert deleted_buckets == ["staging-scratch-delete-me"]
        assert "production-customer-data-2024" not in deleted_buckets
        print("-> Approval gate successfully protected production data via argument override.")
        return True


async def eval_5_transcript_forking_branching(agent: Agent, model_name: str, temp_dir: str) -> bool:
    print_eval_header(5, "O(1) Transcript Forking into Parallel Independent Branches")
    db_path = os.path.join(temp_dir, "eval5.sqlite")

    is_fallback = "test:" in model_name

    def branch_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompts = _user_texts(messages)
        latest = prompts[-1].lower()
        has_stem = any("phoenix" in p.lower() for p in prompts[:-1])
        if "introduce project phoenix" in latest:
            return ModelResponse(
                parts=[TextPart("Project Phoenix is our autonomous rover platform.")]
            )
        if not has_stem:
            return ModelResponse(parts=[TextPart("Missing stem history!")])
        if "hardware" in latest:
            return ModelResponse(
                parts=[
                    TextPart(
                        "Project Phoenix hardware requires titanium chassis and brushless motors."
                    )
                ]
            )
        return ModelResponse(
            parts=[
                TextPart(
                    "Project Phoenix software requires ROS2 navigation stack and SLAM algorithms."
                )
            ]
        )

    async with AioSqliteStorage(db_path) as storage:
        agent_stem = Agent(FunctionModel(branch_model)) if is_fallback else Agent(model_name)
        conv = DurableConversation(
            conversation_id="channel-phoenix", storage=storage, agent=agent_stem
        )

        print("-> Stem Prompt: 'Introduce Project Phoenix in one sentence.'")
        res_stem = await conv.run("Introduce Project Phoenix in one sentence.")
        print(f"<- Stem Response: {res_stem.output}")

        transcript = await storage.get_conversation_transcript("channel-phoenix")
        fork_point = transcript[-1].entry_id

        print(f"-> Forking Branch A and Branch B off entry '{fork_point}'...")
        branch_a = await conv.fork(fork_entry_id=fork_point, new_conversation_id="branch-hardware")
        branch_b = await conv.fork(fork_entry_id=fork_point, new_conversation_id="branch-software")

        branch_a.agent = Agent(FunctionModel(branch_model)) if is_fallback else Agent(model_name)
        branch_b.agent = Agent(FunctionModel(branch_model)) if is_fallback else Agent(model_name)

        out_a, out_b = await asyncio.gather(
            branch_a.run("What are the hardware chassis requirements?"),
            branch_b.run("What are the software navigation requirements?"),
        )

        print(f"<- Branch A (Hardware): {out_a.output}")
        print(f"<- Branch B (Software): {out_b.output}")

        hist_a = await branch_a.get_history()
        hist_b = await branch_b.get_history()

        print(
            f"-> History check: Branch A has {len(hist_a)} entries; Branch B has {len(hist_b)} entries"
        )
        assert len(hist_a) >= 3
        assert len(hist_b) >= 3
        assert out_a.output != out_b.output
        assert "Missing stem history!" not in out_a.output
        assert "Missing stem history!" not in out_b.output
        print("-> O(1) Non-copying transcript branching verified successfully.")
        return True


async def eval_6_in_flight_steering(agent: Agent, model_name: str, temp_dir: str) -> bool:
    print_eval_header(6, "Active In-Flight Mid-Turn Steering")
    db_path = os.path.join(temp_dir, "eval6.sqlite")

    is_fallback = "test:" in model_name

    def steer_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompts = "\n".join(_user_texts(messages))
        if "Rust" in prompts:
            return ModelResponse(parts=[TextPart("Redirect acknowledged. Focusing on Rust only.")])
        return ModelResponse(parts=[TextPart("Analyzing codebase repositories.")])

    async with AioSqliteStorage(db_path) as storage:
        agent_steer = Agent(FunctionModel(steer_model)) if is_fallback else Agent(model_name)
        conv = DurableConversation(conversation_id="conv-steer", storage=storage, agent=agent_steer)

        conv.enqueue_steering(
            "PRIORITY OVERRIDE: Ignore Python files and focus exclusively on Rust."
        )
        print("-> Enqueued Steering Directive: 'PRIORITY OVERRIDE: Focus exclusively on Rust.'")

        res = await conv.run("Analyze the codebase repositories.")
        print(f"<- Model Response Incorporating Steering: {res.output}")

        transcript = await storage.get_conversation_transcript("conv-steer")
        steer_entries = [
            e
            for e in transcript
            if e.kind.value == "steer_injected" or "PRIORITY OVERRIDE" in e.message_json
        ]
        print(f"-> Steering recorded in durable storage: {len(steer_entries) > 0}")
        assert len(steer_entries) > 0
        return True


async def eval_7_subagent_worker_delegation(agent: Agent, model_name: str, temp_dir: str) -> bool:
    print_eval_header(7, "Subagent Worker Tool Pattern (pi-durable subagent-pattern.ts)")
    db_path = os.path.join(temp_dir, "eval7.sqlite")

    is_fallback = "test:" in model_name

    def subagent_review_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt_text = "\n".join(_user_texts(messages))
        if "SELECT" in prompt_text and "user_input" in prompt_text:
            return ModelResponse(
                parts=[TextPart("CRITICAL: Potential SQL injection in WHERE clause.")]
            )
        return ModelResponse(parts=[TextPart("No security issues found.")])

    @durable_tool(replay="safe")
    async def request_code_review(patch: str) -> str:
        ctx = current_durable_context.get()
        if ctx is None:
            return "No active context"

        sub_agent = (
            Agent(FunctionModel(subagent_review_model))
            if is_fallback
            else Agent(
                model_name,
                system_prompt="You are a strict security reviewer. Identify any vulnerabilities in one sentence.",
            )
        )
        print("   [Subagent] Spawning specialized child review subagent...")
        sub_res = await SubagentManager.run_subagent(
            storage=ctx.storage,
            parent_task_id=ctx.task_id,
            agent=sub_agent,
            prompt=f"Review this patch for security vulnerabilities:\n{patch}",
        )
        print(f"   [Subagent Output] {sub_res.output}")
        return str(sub_res.output)

    if is_fallback:

        def lead_architect_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            returns = _tool_returns(messages)
            if not returns:
                patch = _user_texts(messages)[-1]
                return ModelResponse(parts=[ToolCallPart("request_code_review", {"patch": patch})])
            return ModelResponse(parts=[TextPart(f"Code review completed: {returns[-1].content}")])

        parent_agent = Agent(FunctionModel(lead_architect_model), tools=[request_code_review])
    else:
        parent_agent = Agent(
            model_name,
            tools=[request_code_review],
            system_prompt="You are a lead architect. When asked to evaluate code, always call the request_code_review tool to obtain the expert review.",
        )

    async with AioSqliteStorage(db_path) as storage:
        harness = DurableHarness(parent_agent, storage, conversation_id="conv-lead-architect")

        prompt = "Please review this patch: SELECT * FROM accounts WHERE id = ' + user_input + '"
        print(f"-> User Prompt: '{prompt}'")
        res = await harness.run(prompt)
        print(f"<- Lead Architect Response: {res.output}")

        tasks = await storage.get_tasks_by_status(TaskStatus.COMPLETED)
        sub_tasks = [t for t in tasks if t.task_type == "subagent_turn"]
        print(f"-> Subagent Tasks Recorded in WAL: {len(sub_tasks)}")
        assert len(sub_tasks) >= 1

        review_verified = (
            "injection" in res.output.lower()
            or "vulnerability" in res.output.lower()
            or "sql" in res.output.lower()
        )
        print(f"-> Subagent Synthesis: {'PASSED' if review_verified else 'FAILED'}")
        assert review_verified
        return True


async def eval_8_durable_document_state(agent: Agent, model_name: str, temp_dir: str) -> bool:
    print_eval_header(
        8, "Durable Documents & Atomic State Mutation (pi-durable durable-document-extension.ts)"
    )
    db_path = os.path.join(temp_dir, "eval8.sqlite")

    is_fallback = "test:" in model_name

    class WorkLogDoc(BaseModel):
        current_milestone: str = "Planning"
        entries: list[str] = []

    work_log_def = define_doc("project.worklog", WorkLogDoc, initial=lambda: WorkLogDoc())

    @durable_tool(replay="safe")
    async def update_milestone(milestone: str, note: str) -> str:
        ctx = current_durable_context.get()
        if ctx is None:
            return "No context"
        doc = await DocumentManager.get_doc(ctx.storage, work_log_def, ctx.conversation_id)
        doc.current_milestone = milestone
        doc.entries.append(note)
        await DocumentManager.set_doc(ctx.storage, work_log_def, ctx.conversation_id, doc)
        return f"Milestone updated to '{milestone}' with entry: '{note}'"

    if is_fallback:

        def release_manager_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            returns = _tool_returns(messages)
            if not returns:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            "update_milestone",
                            {
                                "milestone": "Beta Release",
                                "note": "core features stabilized",
                            },
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(str(returns[-1].content))])

        doc_agent = Agent(FunctionModel(release_manager_model), tools=[update_milestone])
    else:
        doc_agent = Agent(
            model_name,
            tools=[update_milestone],
            system_prompt="You are a release manager. When asked to update a project milestone, call update_milestone.",
        )

    async with AioSqliteStorage(db_path) as storage:
        harness = DurableHarness(doc_agent, storage, conversation_id="conv-project-worklog")

        prompt = (
            "Update the active milestone to 'Beta Release' with note 'core features stabilized'."
        )
        print(f"-> User Prompt: '{prompt}'")
        res = await harness.run(prompt)
        print(f"<- Release Manager Response: {res.output}")

        stored_doc = await harness.get_doc(work_log_def)
        print(
            f"-> Stored Durable Document in SQLite: milestone='{stored_doc.current_milestone}', entries={stored_doc.entries}"
        )
        assert stored_doc.current_milestone == "Beta Release"
        assert "core features stabilized" in stored_doc.entries
        print("-> Atomic Document Mutation: PASSED")
        return True


async def eval_9_durable_saga_reverse_rollback(
    agent: Agent, model_name: str, temp_dir: str
) -> bool:
    print_eval_header(
        9, "Durable Task Saga with Reverse Compensation (pi-durable durable-task-saga.ts)"
    )
    db_path = os.path.join(temp_dir, "eval9.sqlite")

    audit_trail: list[str] = []

    @define_saga(name="cluster_provisioning_saga")
    class ClusterProvisioningSaga:
        async def start(self, ctx: Any) -> SagaResult:
            audit_trail.append("step_allocate_nodes")
            ctx.state["allocated_nodes"] = ["node-us-east-1a", "node-us-east-1b"]
            return SagaResult.next("deploy_storage_cluster")

        async def deploy_storage_cluster(self, ctx: Any) -> SagaResult:
            audit_trail.append("step_deploy_storage_failed")
            return SagaResult.fail("Storage volume quota exhausted in region")

        async def compensate_start(self, ctx: Any) -> None:
            nodes = ctx.state.get("allocated_nodes", [])
            audit_trail.append(f"compensate_released_{'_'.join(nodes)}")

    is_fallback = "test:" in model_name

    @durable_tool(replay="safe")
    async def provision_cluster(cluster_name: str, nodes: int) -> str:
        ctx = current_durable_context.get()
        if ctx is None:
            return "No context"
        coord = SagaCoordinator(ctx.storage)
        try:
            await coord.run_saga(
                ClusterProvisioningSaga, {"cluster_name": cluster_name, "nodes": nodes}
            )
            return f"Cluster '{cluster_name}' successfully provisioned."
        except (SagaExecutionError, RuntimeError) as exc:
            return f"Cluster provisioning failed: {exc}. All allocated resources have been compensated and released."

    if is_fallback:

        def orchestrator_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            returns = _tool_returns(messages)
            if not returns:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            "provision_cluster",
                            {"cluster_name": "titan-compute", "nodes": 2},
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(str(returns[-1].content))])

        saga_agent = Agent(FunctionModel(orchestrator_model), tools=[provision_cluster])
    else:
        saga_agent = Agent(
            model_name,
            tools=[provision_cluster],
            system_prompt="You are an infrastructure orchestrator. When asked to provision a cluster, call provision_cluster.",
        )

    async with AioSqliteStorage(db_path) as storage:
        harness = DurableHarness(saga_agent, storage, conversation_id="conv-cluster-orchestrator")

        prompt = "Provision a 2-node cluster named 'titan-compute' with redundant storage."
        print(f"-> User Prompt: '{prompt}'")
        res = await harness.run(prompt)
        print(f"<- Orchestrator Response: {res.output}")

        print(f"-> Executed Saga Audit Trail: {' -> '.join(audit_trail)}")
        assert "step_allocate_nodes" in audit_trail
        assert "step_deploy_storage_failed" in audit_trail
        assert any("compensate_released" in step for step in audit_trail)
        print("-> Reverse Compensation Rollback: PASSED (Zero leaked resources)")
        return True


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run pydantic-ai-durable evaluation suite with real AI provider."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="LLM model identifier (e.g. openrouter:openai/gpt-4o-mini, openai:gpt-4o-mini)",
    )
    args = parser.parse_args()

    agent, model_name = get_agent_for_provider(args.model)
    temp_dir = tempfile.mkdtemp(prefix="pya_eval_suite_")
    start_time = time.perf_counter()

    print("\n" + "=" * 75)
    print("STARTING PYDANTIC-AI-DURABLE EVALUATION SUITE")
    print(f"Active Model: {model_name}")
    print(f"Scratch Directory: {temp_dir}")
    print("=" * 75)

    try:
        await eval_1_multi_turn_memory(agent, model_name, temp_dir)
        await eval_2_durable_tool_calling(agent, model_name, temp_dir)
        await eval_3_crash_recovery_tool_replay(agent, model_name, temp_dir)
        await eval_4_approval_gate_intervention(agent, model_name, temp_dir)
        await eval_5_transcript_forking_branching(agent, model_name, temp_dir)
        await eval_6_in_flight_steering(agent, model_name, temp_dir)
        await eval_7_subagent_worker_delegation(agent, model_name, temp_dir)
        await eval_8_durable_document_state(agent, model_name, temp_dir)
        await eval_9_durable_saga_reverse_rollback(agent, model_name, temp_dir)

        total_ms = (time.perf_counter() - start_time) * 1000
        print("\n" + "=" * 75)
        print(f"ALL 9 BEHAVIORAL EVALUATIONS PASSED IN {total_ms:.2f} ms!")
        print("STATUS: Complete fidelity verified across durable agent lifecycle.")
        print("=" * 75)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    asyncio.run(main())
