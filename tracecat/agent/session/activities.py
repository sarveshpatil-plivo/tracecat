"""Temporal activities for agent session management.

These activities handle:
- Loading session history from DB for runtime resume
- Persisting session history from runtime for durability (atomic with chat messages)
"""

from __future__ import annotations

import uuid
from typing import Any

from pydantic import BaseModel, Field
from temporalio import activity
from temporalio.exceptions import ApplicationError
from tracecat_ee.agent.activities import (
    AgentActivities,
    BuildAgentScopeToolDefsArgs,
    BuildAgentToolDefsArgs,
    BuildToolDefsResult,
)

from tracecat.agent.common.stream_types import HarnessType, UnifiedStreamEvent
from tracecat.agent.executor.schemas import ToolExecutionResult
from tracecat.agent.preset.activities import (
    ResolveAgentPresetConfigActivityInput,
    ResolveAgentsConfigActivityInput,
    resolve_agent_preset_config_activity,
    resolve_agents_config_activity,
    resolve_custom_model_provider_config_activity,
)
from tracecat.agent.preset.resolver import (
    ResolvedAgentsRuntimeConfig,
    ResolvedSubagentConfig,
)
from tracecat.agent.schemas import ToolFilters
from tracecat.agent.session.schemas import AgentSessionCreate
from tracecat.agent.session.service import AgentSessionService
from tracecat.agent.session.types import AgentSessionEntity
from tracecat.agent.stream.artifacts import artifact_stream_event
from tracecat.agent.stream.connector import AgentStream
from tracecat.agent.subagents import (
    AgentSubagentsConfig,
    ResolvedAgentsConfig,
    has_manual_tool_approvals,
)
from tracecat.agent.tokens import InternalToolContext
from tracecat.agent.types import AgentConfig
from tracecat.agent.workflow_config import agent_config_from_payload
from tracecat.artifacts.bindings import artifact_side_effects_for_tool_result
from tracecat.artifacts.resolution import resolve_artifact_side_effects
from tracecat.auth.types import Role
from tracecat.chat.schemas import ChatMessage
from tracecat.contexts import ctx_role
from tracecat.logger import logger
from tracecat.storage.object import StoredObject, retrieve_stored_object

ROOT_AGENT_SCOPE = "root"


class CreateSessionInput(BaseModel):
    """Input for create_session_activity."""

    role: Role
    session_id: uuid.UUID
    require_existing: bool = False
    # Entity context
    entity_type: AgentSessionEntity
    entity_id: uuid.UUID
    # Session config
    title: str = "New Chat"
    created_by: uuid.UUID | None = None
    tools: list[str] | None = None
    agent_preset_id: uuid.UUID | None = None
    agent_preset_version_id: uuid.UUID | None = None
    agents_binding: ResolvedAgentsConfig | None = None
    harness_type: HarnessType = HarnessType.CLAUDE_CODE
    # Workflow run tracking (for approval lookups)
    curr_run_id: uuid.UUID | None = None
    # First user prompt for best-effort auto-title
    initial_user_prompt: str | None = None


class CreateSessionResult(BaseModel):
    """Result from create_session_activity."""

    session_id: uuid.UUID
    success: bool
    error: str | None = None


class PendingToolResult(BaseModel):
    """Pending tool execution result that preserves approval ordering."""

    tool_call_id: str
    tool_name: str
    tool_input: dict[str, Any] | None = None
    stored_result: StoredObject | None = None
    raw_result: Any = None
    is_error: bool = False


class ReconcileToolResultsInput(BaseModel):
    """Input for reconciling approved tool results back into agent state."""

    session_id: uuid.UUID
    workspace_id: uuid.UUID
    role: Role
    pending_results: list[PendingToolResult]
    active_stream_id: uuid.UUID | None = None


class ReconcileToolResultsResult(BaseModel):
    """Result from reconciling approved tool results."""

    results: list[ToolExecutionResult]


class LoadSessionInput(BaseModel):
    """Input for load_session_activity."""

    role: Role
    session_id: uuid.UUID


class LoadSessionResult(BaseModel):
    """Result from load_session_activity."""

    found: bool
    sdk_session_id: str | None = None
    # Legacy replay compatibility only. New activity executions do not populate
    # SDK JSONL across Temporal boundaries.
    sdk_session_data: str | None = Field(default=None, deprecated=True)
    is_fork: bool = False  # If True, runtime should use fork_session=True with SDK
    agents_binding: ResolvedAgentsConfig | None = None
    has_resume_state: bool = False
    error: str | None = None


class PrepareTurnInput(BaseModel):
    """Inputs for the fused durable-agent pre-executor phase."""

    role: Role
    session_id: uuid.UUID
    user_prompt: str
    config: AgentConfig | None = None
    preset_slug: str | None = None
    preset_version: int | None = None
    title: str = "New Chat"
    entity_type: AgentSessionEntity
    entity_id: uuid.UUID
    tools: list[str] | None = None
    agent_preset_id: uuid.UUID | None = None
    agent_preset_version_id: uuid.UUID | None = None
    harness_type: HarnessType = HarnessType.CLAUDE_CODE
    continue_existing_session: bool = False
    curr_run_id: uuid.UUID


class PreparedSubagentScope(BaseModel):
    """Resolved subagent metadata and its compiled tool scope."""

    resolved: ResolvedSubagentConfig
    config: AgentConfig
    build_result: BuildToolDefsResult


class PrepareTurnResult(BaseModel):
    """Composite result for executor dispatch after one activity roundtrip."""

    config: AgentConfig
    load_result: LoadSessionResult
    root_build_result: BuildToolDefsResult
    subagents: list[PreparedSubagentScope]


class LoadSessionMessagesInput(BaseModel):
    """Input for load_session_messages_activity."""

    role: Role
    session_id: uuid.UUID


class LoadSessionMessagesResult(BaseModel):
    """Result from load_session_messages_activity."""

    messages: list[ChatMessage] | None = None
    error: str | None = None


def _session_create_args(input: CreateSessionInput) -> AgentSessionCreate:
    return AgentSessionCreate(
        id=input.session_id,
        title=input.title,
        created_by=input.created_by,
        entity_type=input.entity_type,
        entity_id=input.entity_id,
        tools=input.tools,
        agent_preset_id=input.agent_preset_id,
        agent_preset_version_id=input.agent_preset_version_id,
        harness_type=input.harness_type,
    )


async def _create_or_update_session(
    input: CreateSessionInput,
    *,
    session_already_loaded: bool = False,
) -> CreateSessionResult:
    try:
        async with AgentSessionService.with_session(role=input.role) as service:
            if input.require_existing:
                agent_session = await service.get_session(input.session_id)
                if agent_session is None:
                    raise ApplicationError(
                        f"Session {input.session_id} does not exist",
                        non_retryable=True,
                    )
                created = False
            elif session_already_loaded:
                # The fused prepare path has already loaded this session. Avoid
                # entering the create-or-get path (and therefore any create
                # write) while retaining the per-turn side effects below.
                agent_session = await service.get_session(input.session_id)
                if agent_session is None:
                    agent_session, created = await service.get_or_create_session(
                        _session_create_args(input),
                        agents_binding=input.agents_binding,
                    )
                else:
                    created = False
            else:
                agent_session, created = await service.get_or_create_session(
                    _session_create_args(input),
                    agents_binding=input.agents_binding,
                )

            # Reconcile agents_binding for pre-existing sessions. Chat-created
            # sessions may be inserted before the durable workflow resolves the
            # current preset's subagent bindings, so a fresh session can have a
            # NULL binding even though this run already has a concrete binding.
            # Backfill that first-run case. Once an SDK session exists, or the
            # row forks from a parent SDK history, the binding is part of the
            # resumable runtime topology and explicit mismatches must continue
            # to fail.
            if not created:
                disabled_agents_binding = ResolvedAgentsConfig()
                requested_agents_binding = (
                    input.agents_binding or disabled_agents_binding
                )
                if agent_session.agents_binding is None:
                    has_resume_state = (
                        agent_session.sdk_session_id is not None
                        or agent_session.parent_session_id is not None
                    )
                    should_backfill_agents_binding = input.agents_binding is not None
                    stored_agents_binding = (
                        requested_agents_binding
                        if should_backfill_agents_binding and not has_resume_state
                        else disabled_agents_binding
                    )
                else:
                    stored_agents_binding = ResolvedAgentsConfig.model_validate(
                        agent_session.agents_binding
                    )
                    should_backfill_agents_binding = False

                if stored_agents_binding != requested_agents_binding:
                    # Non-retryable: retrying with the same mismatched input
                    # will deterministically fail; surface to the caller.
                    raise ApplicationError(
                        "Agent session was created with a different agents binding",
                        non_retryable=True,
                    )
                if should_backfill_agents_binding:
                    agent_session.agents_binding = stored_agents_binding.model_dump(
                        mode="json"
                    )
                    service.session.add(agent_session)
                    await service.session.commit()

            # Set curr_run_id if provided (for workflow-initiated sessions) and
            # clear any prior error. Clearing last_error here is what makes the
            # previous run's error irrelevant once a new turn starts.
            if input.curr_run_id is not None:
                agent_session.curr_run_id = input.curr_run_id
                agent_session.last_error = None
                service.session.add(agent_session)
                await service.session.commit()

            # Avoid duplicate title generation when run_turn already attempted
            # first-prompt auto-title before spawning this workflow.
            if created and input.initial_user_prompt is not None:
                await service.auto_title_session_on_first_prompt(
                    agent_session,
                    input.initial_user_prompt,
                )

        if created:
            logger.info(
                "Created agent session",
                session_id=input.session_id,
                entity_type=input.entity_type,
                entity_id=input.entity_id,
            )
        else:
            logger.debug(
                "Agent session already exists",
                session_id=input.session_id,
            )

        # Initialize the Redis stream cursor so GET /stream returns events
        # instead of 204. Chat sessions do this in send_message before the
        # SSE response starts; workflow-based ai.* sessions must do it here,
        # before the executor activity runs, so the frontend can connect as
        # soon as it sees the session ID in the workflow history.
        # Skip for require_existing (approval continuations) — they resume
        # mid-stream and must not clear the existing Redis buffer.
        if not input.require_existing and input.role.workspace_id is not None:
            stream = await AgentStream.new(
                session_id=input.session_id,
                workspace_id=input.role.workspace_id,
            )
            await stream.clear_buffer()

        return CreateSessionResult(session_id=input.session_id, success=True)

    except ApplicationError:
        raise
    except Exception as e:
        logger.error("Failed to create agent session", error=str(e))
        return CreateSessionResult(
            session_id=input.session_id, success=False, error=str(e)
        )


@activity.defn
async def create_session_activity(input: CreateSessionInput) -> CreateSessionResult:
    """Create or get an existing agent session in the database.

    This is called at the start of an agent workflow to establish
    the session record that will track the agent's execution.
    Idempotent - safe to call multiple times for the same session_id.

    If curr_run_id is provided, it will be set on the session to enable
    approval submission to locate the running workflow.
    """
    ctx_role.set(input.role)
    return await _create_or_update_session(input)


@activity.defn
async def load_session_activity(input: LoadSessionInput) -> LoadSessionResult:
    """Load lightweight agent session resume metadata.

    The full SDK JSONL history is loaded inside run_agent_activity. Keeping this
    activity metadata-only avoids carrying joined session history through
    Temporal workflow/activity payloads while preserving workflow command shape.
    """
    ctx_role.set(input.role)

    try:
        async with AgentSessionService.with_session(role=input.role) as service:
            agent_session = await service.get_session(input.session_id)

            if agent_session is None:
                return LoadSessionResult(found=False)

            is_fork = False
            sdk_session_id = agent_session.sdk_session_id
            agents_binding = (
                ResolvedAgentsConfig.model_validate(agent_session.agents_binding)
                if agent_session.agents_binding is not None
                else None
            )
            has_resume_state = (
                agent_session.sdk_session_id is not None
                or agent_session.parent_session_id is not None
            )

            # For forked sessions, only fork on the first turn (when child has
            # no sdk_session_id yet). Subsequent turns resume the child's own
            # SDK session normally.
            if (
                agent_session.parent_session_id is not None
                and agent_session.sdk_session_id is None
            ):
                parent_session = await service.get_session(
                    agent_session.parent_session_id
                )
                if parent_session is None:
                    logger.warning(
                        "Forked session references non-existent parent",
                        session_id=input.session_id,
                        parent_session_id=agent_session.parent_session_id,
                    )
                    return LoadSessionResult(
                        found=True,
                        agents_binding=agents_binding,
                        has_resume_state=has_resume_state,
                    )
                is_fork = True
                sdk_session_id = parent_session.sdk_session_id

            return LoadSessionResult(
                found=True,
                sdk_session_id=sdk_session_id,
                is_fork=is_fork,
                agents_binding=agents_binding,
                has_resume_state=has_resume_state,
            )

    except Exception as e:
        logger.error("Failed to load agent session", error=str(e))
        return LoadSessionResult(found=False, error=str(e))


def agents_config_from_binding(
    binding: ResolvedAgentsConfig,
) -> AgentSubagentsConfig:
    """Convert a persisted binding to the resolver's input shape."""
    return AgentSubagentsConfig.model_validate(binding.model_dump(mode="json"))


def preserved_agents_binding(
    load_result: LoadSessionResult,
) -> ResolvedAgentsConfig | None:
    """Return the stable resumed topology represented by session metadata."""
    if not load_result.found:
        return None
    if load_result.agents_binding is not None:
        return load_result.agents_binding
    if load_result.has_resume_state:
        return ResolvedAgentsConfig()
    return None


async def _apply_custom_model_provider_config(
    role: Role,
    config: AgentConfig,
) -> None:
    if config.model_provider != "custom-model-provider":
        return
    result = await resolve_custom_model_provider_config_activity(
        role,
        config.catalog_id,
    )
    config.base_url = result.base_url
    config.passthrough = result.passthrough
    if result.model_name:
        config.model_name = result.model_name
    logger.info(
        "Applied custom model provider runtime config",
        passthrough=config.passthrough,
        has_model_name_override=result.model_name is not None,
        has_base_url=bool(config.base_url),
    )


async def _resolve_prepare_config(input: PrepareTurnInput) -> AgentConfig:
    if input.preset_slug:
        activity_input = (
            ResolveAgentPresetConfigActivityInput(
                role=input.role,
                preset_version_id=input.agent_preset_version_id,
            )
            if input.agent_preset_version_id is not None
            else ResolveAgentPresetConfigActivityInput(
                role=input.role,
                preset_slug=input.preset_slug,
                preset_version=input.preset_version,
            )
        )
        preset_config_payload = await resolve_agent_preset_config_activity(
            activity_input
        )
        config = agent_config_from_payload(preset_config_payload)
        if override_config := input.config:
            if override_config.actions:
                config.actions = override_config.actions
            if override_config.instructions:
                if config.instructions:
                    config.instructions = "\n".join(
                        [config.instructions, override_config.instructions]
                    )
                else:
                    config.instructions = override_config.instructions
    else:
        if input.config is None:
            raise ApplicationError(
                "Config must be provided if preset_slug is not set",
                non_retryable=True,
            )
        config = input.config

    await _apply_custom_model_provider_config(input.role, config)
    return config


async def _resolve_prepare_agents_config(
    input: PrepareTurnInput,
    config: AgentConfig,
    *,
    agents: AgentSubagentsConfig | None = None,
    follow_latest_versions: bool | None = None,
) -> ResolvedAgentsRuntimeConfig:
    agents_config = agents if agents is not None else config.agents
    if not agents_config.enabled:
        return ResolvedAgentsRuntimeConfig()
    if not agents_config.subagents:
        return ResolvedAgentsRuntimeConfig(enabled=True)
    return await resolve_agents_config_activity(
        ResolveAgentsConfigActivityInput(
            role=input.role,
            agents=agents_config,
            parent_preset_id=input.agent_preset_id,
            parent_slug=input.preset_slug,
            follow_latest_versions=follow_latest_versions,
        )
    )


def _scope_tool_defs_args(
    *,
    scope: str,
    config: AgentConfig,
    internal_tool_context: InternalToolContext | None = None,
    fail_on_mcp_discovery_error: bool = False,
) -> BuildAgentScopeToolDefsArgs:
    return BuildAgentScopeToolDefsArgs(
        scope=scope,
        tool_filters=ToolFilters(
            namespaces=config.namespaces,
            actions=config.actions,
        ),
        tool_approvals=config.tool_approvals,
        mcp_servers=config.mcp_servers,
        internal_tool_context=internal_tool_context,
        fail_on_mcp_discovery_error=fail_on_mcp_discovery_error,
    )


def _apply_tool_approvals(
    config: AgentConfig,
    build_result: BuildToolDefsResult,
) -> None:
    if build_result.tool_approvals is not None:
        config.tool_approvals = build_result.tool_approvals


@activity.defn
async def prepare_turn_activity(input: PrepareTurnInput) -> PrepareTurnResult:
    """Resolve and persist everything needed before executor dispatch."""
    ctx_role.set(input.role)

    config = await _resolve_prepare_config(input)
    load_result = await load_session_activity(
        LoadSessionInput(role=input.role, session_id=input.session_id)
    )
    if binding := preserved_agents_binding(load_result):
        agents_result = await _resolve_prepare_agents_config(
            input,
            config,
            agents=agents_config_from_binding(binding),
            follow_latest_versions=False,
        )
    else:
        agents_result = await _resolve_prepare_agents_config(input, config)

    create_result = await _create_or_update_session(
        CreateSessionInput(
            role=input.role,
            session_id=input.session_id,
            require_existing=input.continue_existing_session,
            title=input.title,
            created_by=input.role.user_id,
            entity_type=input.entity_type,
            entity_id=input.entity_id,
            tools=input.tools,
            agent_preset_id=input.agent_preset_id,
            agent_preset_version_id=input.agent_preset_version_id,
            agents_binding=agents_result.to_agents_binding(),
            harness_type=input.harness_type,
            curr_run_id=input.curr_run_id,
            initial_user_prompt=input.user_prompt,
        ),
        session_already_loaded=load_result.found,
    )
    if not create_result.success:
        raise ApplicationError(
            f"Failed to create agent session: {create_result.error}",
            non_retryable=True,
        )

    internal_tool_context = (
        InternalToolContext(
            preset_id=input.entity_id,
            entity_type="agent_preset_builder",
        )
        if input.entity_type == AgentSessionEntity.AGENT_PRESET_BUILDER
        else None
    )
    scope_args = [
        _scope_tool_defs_args(
            scope=ROOT_AGENT_SCOPE,
            config=config,
            internal_tool_context=internal_tool_context,
        )
    ]
    prepared_subagents: list[tuple[ResolvedSubagentConfig, AgentConfig]] = []
    for resolved_subagent in agents_result.subagents:
        child_config = agent_config_from_payload(resolved_subagent.config)
        if has_manual_tool_approvals(child_config.tool_approvals):
            raise ApplicationError(
                f"Subagent preset '{resolved_subagent.binding.preset}' uses manual approvals, "
                "which are not supported for subagents yet.",
                non_retryable=True,
            )
        await _apply_custom_model_provider_config(input.role, child_config)
        prepared_subagents.append((resolved_subagent, child_config))
        scope_args.append(
            _scope_tool_defs_args(
                scope=resolved_subagent.alias,
                config=child_config,
                fail_on_mcp_discovery_error=True,
            )
        )

    build_result = await AgentActivities().build_agent_tool_definitions(
        BuildAgentToolDefsArgs(role=input.role, scopes=scope_args)
    )
    root_build_result = build_result.scopes.get(ROOT_AGENT_SCOPE)
    if root_build_result is None:
        raise ApplicationError(
            "Batched agent tool compilation did not return the root scope",
            non_retryable=True,
        )
    _apply_tool_approvals(config, root_build_result)

    result_subagents: list[PreparedSubagentScope] = []
    for resolved_subagent, child_config in prepared_subagents:
        child_build_result = build_result.scopes.get(resolved_subagent.alias)
        if child_build_result is None:
            raise ApplicationError(
                "Batched agent tool compilation did not return scope "
                f"'{resolved_subagent.alias}'",
                non_retryable=True,
            )
        if has_manual_tool_approvals(child_build_result.tool_approvals):
            raise ApplicationError(
                f"Subagent preset '{resolved_subagent.binding.preset}' uses manual approvals, "
                "which are not supported for subagents yet.",
                non_retryable=True,
            )
        _apply_tool_approvals(child_config, child_build_result)
        result_subagents.append(
            PreparedSubagentScope(
                resolved=resolved_subagent,
                config=child_config,
                build_result=child_build_result,
            )
        )

    return PrepareTurnResult(
        config=config,
        load_result=load_result,
        root_build_result=root_build_result,
        subagents=result_subagents,
    )


@activity.defn
async def load_session_messages_activity(
    input: LoadSessionMessagesInput,
) -> LoadSessionMessagesResult:
    """Load the full chat message history for a completed agent session."""
    ctx_role.set(input.role)

    try:
        async with AgentSessionService.with_session(role=input.role) as service:
            # Terminal load: this runs before finalize_turn clears curr_run_id,
            # so include the just-completed turn's rows in message_history.
            messages = await service.list_messages(
                input.session_id, include_active=True
            )
        return LoadSessionMessagesResult(messages=messages)

    except Exception as e:
        logger.warning(
            "Failed to load agent session messages",
            session_id=str(input.session_id),
            error=str(e),
        )
        raise


@activity.defn
async def reconcile_tool_results_activity(
    input: ReconcileToolResultsInput,
) -> ReconcileToolResultsResult:
    """Materialize executor results and clean interrupted approval state."""
    ctx_role.set(input.role)
    results: list[ToolExecutionResult] = []
    stream = await AgentStream.new(
        session_id=input.session_id,
        workspace_id=input.workspace_id,
        stream_id=input.active_stream_id,
    )

    for pending in input.pending_results:
        try:
            if pending.stored_result is not None:
                output = await retrieve_stored_object(pending.stored_result)
                is_error = False
            else:
                output = pending.raw_result
                is_error = pending.is_error
        except Exception as e:
            logger.exception(
                "Failed to materialize tool result",
                tool_call_id=pending.tool_call_id,
                tool_name=pending.tool_name,
                error=str(e),
            )
            raise

        result = ToolExecutionResult(
            tool_call_id=pending.tool_call_id,
            tool_name=pending.tool_name,
            result=output,
            is_error=is_error,
        )
        results.append(result)
        await stream.append(
            UnifiedStreamEvent.tool_result_event(
                tool_call_id=result.tool_call_id,
                tool_name=result.tool_name,
                output=result.result,
                is_error=result.is_error,
            )
        )
        artifact_effects = list(
            artifact_side_effects_for_tool_result(
                tool_name=result.tool_name,
                tool_input=pending.tool_input,
                tool_output=result.result,
                is_error=result.is_error,
                tool_call_id=result.tool_call_id,
            )
        )
        if artifact_effects:
            try:
                async with AgentSessionService.with_session(role=input.role) as service:
                    artifact_effects = await resolve_artifact_side_effects(
                        artifact_effects,
                        session=service.session,
                        role=service.role,
                    )
                    if artifact_effects:
                        await service.apply_artifact_side_effects(
                            input.session_id,
                            artifact_effects,
                        )
            except Exception as e:
                logger.warning(
                    "Failed to persist artifact side effects",
                    session_id=input.session_id,
                    tool_call_id=result.tool_call_id,
                    error=str(e),
                )
                raise

        for artifact_effect in artifact_effects:
            await stream.append(
                artifact_stream_event(artifact_effect.op, artifact_effect.artifact)
            )

    if results:
        async with AgentSessionService.with_session(role=input.role) as service:
            await service.replace_interrupt_with_tool_results(
                input.session_id,
                results,
            )

    return ReconcileToolResultsResult(results=results)


class FinalizeTurnInput(BaseModel):
    """Input for finalize_turn_activity."""

    role: Role
    session_id: uuid.UUID
    run_id: uuid.UUID


@activity.defn
async def finalize_turn_activity(input: FinalizeTurnInput) -> None:
    """Clear active-turn pointers at terminal (compare-and-clear by run_id).

    Idempotent and replay-safe: nulls curr_run_id/active_stream_id only while the
    session still points at this run, so a stale terminal never clears a newer
    live turn.
    """
    ctx_role.set(input.role)
    try:
        async with AgentSessionService.with_session(role=input.role) as service:
            await service.finalize_turn(input.session_id, input.run_id)
    except Exception as e:
        logger.warning(
            "Failed to finalize agent turn pointers",
            session_id=str(input.session_id),
            run_id=str(input.run_id),
            error=str(e),
        )
        raise


def get_session_activities() -> list:
    """Get all session-related activities for worker registration."""
    return [
        create_session_activity,
        prepare_turn_activity,
        load_session_activity,
        load_session_messages_activity,
        reconcile_tool_results_activity,
        finalize_turn_activity,
    ]
