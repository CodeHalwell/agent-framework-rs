//! Agents: the [`SupportsAgentRun`] trait and the concrete [`Agent`].
//!
//! Rust equivalent of `agent_framework._agents`.

use async_trait::async_trait;
use futures::stream::{Stream, StreamExt};
use serde_json::Value;
use std::pin::Pin;
use std::sync::Arc;
use tracing::Instrument;
use uuid::Uuid;

use crate::client::{ChatClient, FunctionInvokingChatClient};
use crate::compaction::{CompactionProvider, CompactionStrategy};
use crate::error::{Error, Result};
use crate::history::ensure_history_provider;
use crate::memory::{ContextProvider, SessionContext};
use crate::middleware::{AgentContext, ChatContext, MiddlewarePipeline, Terminal};
use crate::session::AgentSession;
use crate::tools::{ToolDefinition, ToolSource};
use crate::types::{
    prepare_messages, AgentResponse, AgentResponseUpdate, ChatOptions, ChatResponse, IntoMessages,
    Message, ResponseFormat,
};

/// A boxed stream of agent run updates.
pub type AgentRunStream = Pin<Box<dyn Stream<Item = Result<AgentResponseUpdate>> + Send>>;

/// Per-run option overrides for a single [`SupportsAgentRun::run_with_options`] /
/// [`SupportsAgentRun::run_stream`] call, merged over the agent's build-time defaults.
///
/// Mirrors upstream `run`/`run_stream` per-call keyword arguments and .NET
/// `AgentRunOptions`: the per-run [`ChatOptions`] take precedence over the
/// agent's defaults (via [`ChatOptions::merge`], matching Python's
/// `run_chat_options & ChatOptions(...)`), and
/// [`additional_tools`](Self::additional_tools) are appended to the tool list
/// for that call only.
#[derive(Debug, Clone, Default)]
pub struct AgentRunOptions {
    /// Chat-option overrides merged over the agent's defaults (per-run wins).
    pub chat_options: Option<ChatOptions>,
    /// Extra tools available only for this run, appended to the agent's tools.
    ///
    /// Declaration-only tools (no executor) surface their calls back to the
    /// caller instead of being executed locally — this is how a hosting
    /// frontend injects client-side tools (see the AG-UI router).
    pub additional_tools: Vec<ToolDefinition>,
    /// Run as a background (long-running) operation, overriding
    /// [`ChatOptions::background`] for this run.
    ///
    /// Mirrors .NET `AgentRunOptions.AllowBackgroundResponses` (Python
    /// passes `background` in the run options). When the service accepts
    /// the request without finishing it, the response carries a
    /// [`continuation_token`](AgentResponse::continuation_token) to poll or
    /// resume with. A background run needs a session, so that the follow-up
    /// runs share its conversation.
    pub background: Option<bool>,
    /// Poll or resume the background run that issued this token, overriding
    /// [`ChatOptions::continuation_token`] for this run.
    ///
    /// Mirrors .NET `AgentRunOptions.ContinuationToken`. A run that carries
    /// one continues an existing operation, so it takes no new messages, and
    /// neither history nor context providers are consulted for the request.
    pub continuation_token: Option<crate::types::ContinuationToken>,
}

impl AgentRunOptions {
    /// Empty options (no overrides).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the per-run chat-option overrides (merged over the agent defaults,
    /// per-run winning).
    pub fn with_chat_options(mut self, options: ChatOptions) -> Self {
        self.chat_options = Some(options);
        self
    }

    /// Append a tool available only for this run.
    pub fn with_tool(mut self, tool: ToolDefinition) -> Self {
        self.additional_tools.push(tool);
        self
    }

    /// Append multiple tools available only for this run.
    pub fn with_tools(mut self, tools: impl IntoIterator<Item = ToolDefinition>) -> Self {
        self.additional_tools.extend(tools);
        self
    }

    /// Ask for a background (long-running) run. See [`Self::background`].
    pub fn with_background(mut self, background: bool) -> Self {
        self.background = Some(background);
        self
    }

    /// Poll or resume a background run. See [`Self::continuation_token`].
    pub fn with_continuation_token(mut self, token: crate::types::ContinuationToken) -> Self {
        self.continuation_token = Some(token);
        self
    }

    /// Whether these options carry no overrides at all. Used by the default
    /// [`SupportsAgentRun::run_with_options`] to decide whether to warn about ignoring
    /// options it cannot honor.
    pub fn is_empty(&self) -> bool {
        self.chat_options.is_none()
            && self.additional_tools.is_empty()
            && self.background.is_none()
            && self.continuation_token.is_none()
    }

    /// The effective chat options for a run: `base` (the agent's defaults)
    /// merged with [`Self::chat_options`], then [`Self::background`] and
    /// [`Self::continuation_token`] applied on top, as .NET's
    /// `ApplyAgentRunOptionsOverrides` does.
    fn effective_chat_options(&self, base: &ChatOptions) -> ChatOptions {
        let mut options = match &self.chat_options {
            Some(overrides) => base.clone().merge(overrides.clone()),
            None => base.clone(),
        };
        if self.background.is_some() {
            options.background = self.background;
        }
        if self.continuation_token.is_some() {
            options.continuation_token = self.continuation_token.clone();
        }
        options
    }
}

/// Reject a run whose background options cannot be honored, as .NET's
/// `ChatClientAgent.PrepareSessionAndMessagesAsync` does: a continuation
/// token resumes an operation that already has its input, so new messages
/// alongside one are an error, and a background run must be given a session
/// so that the follow-up run that polls it continues the same conversation.
fn validate_background_run(
    options: &ChatOptions,
    input: &[Message],
    has_session: bool,
) -> Result<()> {
    if options.continuation_token.is_some() && !input.is_empty() {
        return Err(Error::AgentExecution(
            "Input messages are not allowed when continuing a background response using a \
             continuation token."
                .into(),
        ));
    }
    if options.background == Some(true) && !has_session {
        return Err(Error::AgentExecution(
            "A session must be provided when running with background responses enabled.".into(),
        ));
    }
    Ok(())
}

/// Whether a run's options make it part of a background operation: one that
/// asks for background responses or resumes one with a continuation token.
fn is_background_run(options: &ChatOptions) -> bool {
    options.background == Some(true) || options.continuation_token.is_some()
}

/// The messages a run's completion hooks record as the response. While a
/// background operation is still running ([`AgentResponse::continuation_token`]
/// is set) its own reply is incomplete, so it is not recorded yet: the run
/// that finally completes the operation records it. Tool interactions the
/// run already completed before the operation went pending (a function call
/// together with its result) are final, though, and the next run will not
/// see them again, so those are recorded now. The run's input is recorded
/// either way, by the run that sent it.
fn persistable_response(messages: &[Message], continuation_pending: bool) -> Vec<Message> {
    if !continuation_pending {
        return messages.to_vec();
    }
    let contents = || messages.iter().flat_map(|m| m.contents.iter());
    let answered: std::collections::HashSet<&str> = contents()
        .filter_map(crate::types::Content::as_function_result)
        .map(|r| r.call_id.as_str())
        .collect();
    let called: std::collections::HashSet<&str> = contents()
        .filter_map(crate::types::Content::as_function_call)
        .map(|c| c.call_id.as_str())
        .collect();
    messages
        .iter()
        .filter_map(|message| {
            let completed: Vec<crate::types::Content> = message
                .contents
                .iter()
                .filter(|content| match content {
                    crate::types::Content::FunctionCall(call) => {
                        answered.contains(call.call_id.as_str())
                    }
                    crate::types::Content::FunctionResult(result) => {
                        called.contains(result.call_id.as_str())
                    }
                    _ => false,
                })
                .cloned()
                .collect();
            (!completed.is_empty()).then(|| Message {
                contents: completed,
                ..message.clone()
            })
        })
        .collect()
}

/// Map a completed run into buffered agent updates — one update per message,
/// each with a distinct `message_id` so that re-aggregation via
/// [`AgentResponse::from_updates`] keeps the message boundaries. Shared by
/// the default [`SupportsAgentRun::run_stream`] and [`Agent`]'s middleware-path
/// replay.
///
/// Response-level metadata survives the replay: `response_id` and
/// `conversation_id` ride on every update, and `usage_details` rides the
/// final update as a [`Content::Usage`] item (aggregation folds it back into
/// [`AgentResponse::usage_details`], never into message contents) — the
/// same contract as the tool-loop replay in `FunctionInvokingChatClient`.
/// `background` says whether the run was a background one (it asked for
/// background responses or resumed one with a continuation token): its final
/// update then carries the operation state, so aggregating an earlier pending
/// stream with this one ends (or keeps) the operation correctly.
pub(crate) fn response_to_updates(
    response: AgentResponse,
    background: bool,
) -> Vec<Result<AgentResponseUpdate>> {
    let AgentResponse {
        messages,
        response_id,
        conversation_id,
        usage_details,
        finish_reason,
        continuation_token,
        ..
    } = response;
    let last = messages.len().saturating_sub(1);
    let operation_state = background.then(|| {
        if continuation_token.is_some() {
            crate::types::OperationState::InProgress
        } else {
            crate::types::OperationState::Terminal
        }
    });
    // Keep provider message ids only when all present and distinct; otherwise
    // positional ids for every message. A service (e.g. Assistants) can reuse
    // one run id across the tool-call and final assistant messages, and
    // `AgentResponse::from_updates` keys by id — a duplicate would merge
    // the final answer into the tool-call message, so streamed and
    // non-streamed responses would differ.
    let keep_provider_ids = {
        let mut seen = std::collections::HashSet::new();
        messages.iter().all(|m| {
            m.message_id
                .as_ref()
                .is_some_and(|id| !id.is_empty() && seen.insert(id.as_str()))
        })
    };
    let mut updates: Vec<Result<AgentResponseUpdate>> = messages
        .into_iter()
        .enumerate()
        .map(|(i, m)| {
            let message_id = if keep_provider_ids {
                m.message_id.clone()
            } else {
                Some(format!("msg-{i}"))
            };
            let mut contents = m.contents;
            if i == last {
                if let Some(usage) = usage_details.clone() {
                    contents.push(crate::types::Content::Usage(crate::types::UsageContent {
                        details: usage,
                    }));
                }
            }
            Ok(AgentResponseUpdate {
                contents,
                role: Some(m.role),
                author_name: m.author_name,
                message_id,
                response_id: response_id.clone(),
                conversation_id: conversation_id.clone(),
                // Only the final update carries it, exactly as `client.rs`
                // does for `ChatResponse`: `AgentResponse::from_updates`
                // takes the last reason it sees, and tagging every update
                // would claim each message ended the turn.
                finish_reason: (i == last).then(|| finish_reason.clone()).flatten(),
                // Same rule, same reason: the resume handle belongs to the
                // operation, not to each message, so it rides the final
                // update and aggregation picks it up there. Without this a
                // streamed response lost it entirely — including the blocked
                // response a policy check produces, which is the one a caller
                // most needs to be able to resume.
                continuation_token: (i == last).then(|| continuation_token.clone()).flatten(),
                operation_state: (i == last).then_some(operation_state).flatten(),
                ..Default::default()
            })
        })
        .collect();
    // A reason with no messages is still worth emitting — a turn the content
    // filter stopped before any text is exactly that shape.
    if updates.is_empty()
        && (usage_details.is_some()
            || response_id.is_some()
            || finish_reason.is_some()
            || continuation_token.is_some()
            || operation_state.is_some())
    {
        let contents = usage_details
            .map(|u| {
                vec![crate::types::Content::Usage(crate::types::UsageContent {
                    details: u,
                })]
            })
            .unwrap_or_default();
        updates.push(Ok(AgentResponseUpdate {
            contents,
            role: Some(crate::types::Role::assistant()),
            response_id,
            conversation_id,
            finish_reason,
            continuation_token,
            operation_state,
            ..Default::default()
        }));
    }
    updates
}

/// Sanitize an agent name into a valid tool/function identifier, mirroring
/// Python's `_sanitize_agent_name` (`_agents.py:53-87`).
///
/// Every character that is not ASCII alphanumeric or `_` is replaced with `_`;
/// runs of `_` are collapsed to one; leading/trailing `_` are trimmed. An
/// all-invalid name (e.g. `"@@@"`) becomes `"agent"`, and a name that would
/// start with a digit is prefixed with `_`. `None` maps to `None`.
fn sanitize_agent_name(agent_name: Option<&str>) -> Option<String> {
    let name = agent_name?;
    let replaced: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    // Collapse consecutive underscores into one.
    let mut collapsed = String::with_capacity(replaced.len());
    let mut prev_underscore = false;
    for c in replaced.chars() {
        if c == '_' {
            if !prev_underscore {
                collapsed.push('_');
            }
            prev_underscore = true;
        } else {
            collapsed.push(c);
            prev_underscore = false;
        }
    }
    let trimmed = collapsed.trim_matches('_');
    if trimmed.is_empty() {
        return Some("agent".to_string());
    }
    let mut result = trimmed.to_string();
    if result.starts_with(|c: char| c.is_ascii_digit()) {
        result.insert(0, '_');
    }
    Some(result)
}

/// The common interface implemented by all agents.
#[async_trait]
pub trait SupportsAgentRun: Send + Sync {
    /// Run the agent to completion.
    async fn run(
        &self,
        messages: Vec<Message>,
        session: Option<&mut AgentSession>,
    ) -> Result<AgentResponse>;

    /// Run the agent to completion, applying per-run [`AgentRunOptions`] over
    /// the agent's build-time defaults.
    ///
    /// The default implementation ignores `options` and delegates to
    /// [`SupportsAgentRun::run`], emitting a `tracing::warn!` when non-empty options are
    /// supplied — mirroring upstream agents that silently drop kwargs they do
    /// not understand. Agents that support per-run overrides (notably
    /// [`Agent`]) override this.
    async fn run_with_options(
        &self,
        messages: Vec<Message>,
        session: Option<&mut AgentSession>,
        options: AgentRunOptions,
    ) -> Result<AgentResponse> {
        if !options.is_empty() {
            tracing::warn!(
                agent = %self.id(),
                "agent does not support per-run options; ignoring them"
            );
        }
        self.run(messages, session).await
    }

    /// Run the agent and stream incremental [`AgentResponseUpdate`]s.
    ///
    /// The default implementation is a **buffered fallback**: it runs to
    /// completion via [`SupportsAgentRun::run_with_options`] and yields the response's
    /// messages as updates. Agents with a real streaming backend (notably
    /// [`Agent`], [`WorkflowAgent`](crate::workflow::WorkflowAgent), and the
    /// A2A client agent) override this to stream incrementally.
    ///
    /// `session` is taken **by value**: the returned stream owns it and
    /// drives its context providers (including any history provider) once
    /// the stream is fully consumed. When a provider's storage is shared (as
    /// [`InMemoryHistoryProvider`](crate::history::InMemoryHistoryProvider)'s
    /// is, via `Arc`), the write-back is
    /// observable through a clone taken before streaming.
    async fn run_stream(
        &self,
        messages: Vec<Message>,
        session: Option<AgentSession>,
        options: Option<AgentRunOptions>,
    ) -> Result<AgentRunStream> {
        let mut owned = session;
        let options = options.unwrap_or_default();
        let background = options.background == Some(true) || options.continuation_token.is_some();
        let response = self
            .run_with_options(messages, owned.as_mut(), options)
            .await?;
        Ok(futures::stream::iter(response_to_updates(response, background)).boxed())
    }

    /// A stable identifier for this agent.
    fn id(&self) -> &str;

    /// The optional human-readable name.
    fn name(&self) -> Option<&str> {
        None
    }

    /// The optional human-readable description.
    fn description(&self) -> Option<&str> {
        None
    }

    /// The display name: `name` if set, else `id`.
    fn display_name(&self) -> String {
        self.name()
            .map(str::to_string)
            .unwrap_or_else(|| self.id().to_string())
    }

    /// A fresh session for a new conversation.
    fn create_session(&self) -> AgentSession {
        AgentSession::new()
    }
}

/// The primary concrete agent: pairs a chat client with instructions, default
/// options, tools, context providers, and middleware.
///
/// Cheaply cloneable (the client, context providers, and middleware are shared
/// via `Arc`), which is what makes [`Agent::as_tool`] possible.
#[derive(Clone)]
pub struct Agent {
    id: String,
    name: Option<String>,
    description: Option<String>,
    client: Arc<dyn ChatClient>,
    chat_options: ChatOptions,
    context_providers: Vec<Arc<dyn ContextProvider>>,
    agent_middleware: MiddlewarePipeline<AgentContext>,
    /// Middleware run around the underlying chat-client call (mirrors
    /// Python's `use_chat_middleware`). See [`Agent::call_chat_client`].
    chat_middleware: MiddlewarePipeline<ChatContext>,
    /// Dynamic tool sources (e.g. MCP servers), resolved fresh on every run
    /// and appended after the agent's static/context/per-run tools. See
    /// [`ToolSource`] and [`Agent::prepare_request`].
    tool_sources: Vec<Arc<dyn ToolSource>>,
    /// Content-capture policy for the `invoke_agent` span. Set by
    /// [`AgentBuilder::with_observability_config`]; without one it is the
    /// default, which captures nothing. Only the span's error text consults
    /// it here — request and response content is recorded a layer down, by
    /// the [`ObservableChatClient`](crate::observability::ObservableChatClient)
    /// the same builder call installs.
    observability: crate::observability::ObservabilityConfig,
    /// See [`AgentBuilder::require_per_service_call_history_persistence`].
    per_service_call_history: bool,
}

/// A callback receiving each [`AgentResponseUpdate`] streamed by an agent
/// running as a tool — see [`AsToolOptions::stream_callback`].
pub type AgentToolStreamCallback = Arc<dyn Fn(&AgentResponseUpdate) + Send + Sync>;

/// Options for [`Agent::as_tool`].
#[derive(Clone, Default)]
pub struct AsToolOptions {
    /// The tool name. Defaults to the agent's name (else its id).
    pub name: Option<String>,
    /// The tool description. Defaults to the agent's description (else empty).
    pub description: Option<String>,
    /// The single string argument's name. Defaults to `"task"`.
    pub arg_name: Option<String>,
    /// The argument's description. Defaults to `"Task for {tool_name}"`.
    pub arg_description: Option<String>,
    /// Whether calls to this delegated tool require human approval before
    /// executing (default: no). Mirrors upstream `as_tool(approval_mode=…)`.
    pub approval_mode: crate::tools::ApprovalMode,
    /// Observe the sub-agent's streamed updates as they arrive. When set,
    /// the wrapper runs the sub-agent via `run_stream` and invokes the
    /// callback on every update before aggregating the final response.
    /// Mirrors upstream `as_tool(stream_callback=…)`.
    pub stream_callback: Option<AgentToolStreamCallback>,
    /// Forward the **parent** agent's session to the sub-agent, so both
    /// share the same session identity and state bag.
    ///
    /// The sub-agent receives a [`AgentSession::child`] of the parent's
    /// session: same `session_id`, shared `state`, but an **isolated**
    /// `service_session_id` — the parent's server-side conversation pointer
    /// (whose tool call is still pending mid-run) must not leak into the
    /// sub-agent's own service calls. Mirrors upstream
    /// `as_tool(propagate_session=True)` with the child-session isolation
    /// fix (microsoft/agent-framework#5875). Defaults to `false` (a fresh
    /// session per call).
    pub propagate_session: bool,
}

impl std::fmt::Debug for AsToolOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AsToolOptions")
            .field("name", &self.name)
            .field("description", &self.description)
            .field("arg_name", &self.arg_name)
            .field("arg_description", &self.arg_description)
            .field("approval_mode", &self.approval_mode)
            .field("stream_callback", &self.stream_callback.is_some())
            .field("propagate_session", &self.propagate_session)
            .finish()
    }
}

impl AsToolOptions {
    pub fn new() -> Self {
        Self::default()
    }
    /// Set the tool name.
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }
    /// Set the tool description.
    pub fn description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }
    /// Set the argument name (default `"task"`).
    pub fn arg_name(mut self, arg_name: impl Into<String>) -> Self {
        self.arg_name = Some(arg_name.into());
        self
    }
    /// Set the argument description.
    pub fn arg_description(mut self, arg_description: impl Into<String>) -> Self {
        self.arg_description = Some(arg_description.into());
        self
    }
    /// Require human approval before every call to the delegated tool.
    pub fn approval_mode(mut self, mode: crate::tools::ApprovalMode) -> Self {
        self.approval_mode = mode;
        self
    }
    /// Observe the sub-agent's streamed updates (see
    /// [`AsToolOptions::stream_callback`]).
    pub fn stream_callback(mut self, callback: AgentToolStreamCallback) -> Self {
        self.stream_callback = Some(callback);
        self
    }
    /// Forward the parent agent's session to the sub-agent (see
    /// [`AsToolOptions::propagate_session`]).
    pub fn propagate_session(mut self, propagate: bool) -> Self {
        self.propagate_session = propagate;
        self
    }
}

impl Agent {
    /// Start building an agent from a chat client. The client is automatically
    /// wrapped with [`FunctionInvokingChatClient`] so local tools are executed.
    pub fn builder(client: impl ChatClient + 'static) -> AgentBuilder {
        AgentBuilder::new(client)
    }

    /// The agent's default instructions.
    pub fn instructions(&self) -> Option<&str> {
        self.chat_options.instructions.as_deref()
    }

    /// Run and stream incremental updates — an ergonomic wrapper over the
    /// object-safe [`SupportsAgentRun::run_stream`] trait method (the real streaming
    /// implementation), accepting `impl IntoMessages`.
    ///
    /// The session's context providers (including any history provider) are
    /// driven when the stream completes; because provider storage is shared
    /// via `Arc`, updates are visible on the original session once the
    /// returned stream is fully consumed. Pass per-run [`AgentRunOptions`] to
    /// override the agent's defaults for this call only.
    pub async fn run_stream(
        &self,
        messages: impl IntoMessages,
        session: Option<AgentSession>,
        options: Option<AgentRunOptions>,
    ) -> Result<AgentRunStream> {
        SupportsAgentRun::run_stream(self, messages.into_messages(), session, options).await
    }

    /// Ergonomic streaming run with a fresh session and no per-run options
    /// (mirrors [`Agent::run_once`]).
    pub async fn run_stream_once(&self, messages: impl IntoMessages) -> Result<AgentRunStream> {
        SupportsAgentRun::run_stream(self, messages.into_messages(), None, None).await
    }

    /// Ergonomic run without an explicit session.
    pub async fn run_once(&self, messages: impl IntoMessages) -> Result<AgentResponse> {
        self.run(messages.into_messages(), None).await
    }

    /// The real streaming implementation, shared by the [`SupportsAgentRun::run_stream`]
    /// trait impl. Kept as an inherent helper so the trait method stays a thin
    /// forwarder.
    async fn run_stream_impl(
        &self,
        input: Vec<Message>,
        session: Option<AgentSession>,
        run_options: AgentRunOptions,
    ) -> Result<AgentRunStream> {
        validate_background_run(
            &run_options.effective_chat_options(&self.chat_options),
            &input,
            session.is_some(),
        )?;
        let mut session = session.unwrap_or_else(|| self.create_session());
        let (final_messages, mut options) = self
            .prepare_request(&input, &mut session, &run_options)
            .await?;
        let service_history = options.conversation_id.is_some();
        let background = options.background == Some(true) || options.continuation_token.is_some();
        let per_call = self.per_call_history(&session, service_history, &input, &mut options);

        // When agent middleware is configured, route the run through the same
        // pipeline as `run` (so guardrails/rewrites/termination apply) and then
        // emit the resulting messages as updates. Token-level streaming is only
        // used when there is no agent middleware to honor.
        if self.has_middleware() {
            let response = match self.run_core(final_messages, options, true).await {
                Ok(r) => r,
                Err(e) => {
                    for cp in self.finish_providers(&session, service_history, per_call.as_ref()) {
                        let _ = cp
                            .after_run_in_session(&session, &input, &[], Some(&e))
                            .await;
                    }
                    return Err(e);
                }
            };
            self.update_session_conversation_id(&mut session, response.conversation_id.as_deref())?;
            let reply =
                persistable_response(&response.messages, response.continuation_token.is_some());
            for cp in self.finish_providers(&session, service_history, per_call.as_ref()) {
                cp.after_run_in_session(&session, &input, &reply, None)
                    .await?;
            }
            // Distinct message ids keep boundaries when re-aggregated; the
            // response's conversation/response ids and usage ride along so
            // service-managed continuity survives the middleware replay.
            return Ok(futures::stream::iter(response_to_updates(response, background)).boxed());
        }

        let (final_messages, options) = self
            .apply_chat_middleware_pre_call(final_messages, options)
            .await?;
        // Capture the structured-output format before `options` is consumed, so
        // the stream's terminal aggregation can auto-populate `value` (task 3).
        let response_format = options.response_format.clone();
        let agent_name = self.name.clone();
        let providers = self.finish_providers(&session, service_history, per_call.as_ref());
        let inner = match self
            .client
            .get_streaming_response(final_messages, options)
            .await
        {
            Ok(s) => s,
            Err(e) => {
                // Failure before the stream opens: let providers observe it.
                for cp in &providers {
                    let _ = cp
                        .after_run_in_session(&session, &input, &[], Some(&e))
                        .await;
                }
                return Err(e);
            }
        };

        // Wrap the inner stream: forward mapped updates, then update the session.
        let stream = async_stream_forward(
            inner,
            agent_name,
            session,
            input,
            providers,
            response_format,
        );
        Ok(stream.boxed())
    }

    /// Assemble the final message list and options for a request, applying
    /// context providers (including history) over the session.
    async fn prepare_request(
        &self,
        input: &[Message],
        session: &mut AgentSession,
        run_options: &AgentRunOptions,
    ) -> Result<(Vec<Message>, ChatOptions)> {
        // Auto-attach a fresh `InMemoryHistoryProvider` to a non-service-managed
        // session that doesn't already carry a history provider, so local
        // multi-turn conversations keep accumulating history the way the old
        // `AgentThread` message store used to.
        ensure_history_provider(session);
        let service_session_id = session.service_session_id().map(str::to_string);

        // Merge per-run chat-option overrides over the agent's defaults, with
        // the per-run side winning (mirrors Python's `run_chat_options &
        // ChatOptions(...)`, whose right-hand side takes precedence — see
        // `ChatOptions::merge`).
        let mut options = run_options.effective_chat_options(&self.chat_options);
        // A service-managed session's id drives continuity and wins; on a
        // local session, a per-run / agent-default `conversation_id` override
        // survives (previously it was unconditionally cleared here, silently
        // starting a new service conversation despite the documented per-run
        // precedence).
        options.conversation_id = service_session_id
            .clone()
            .or(options.conversation_id.take());

        // Context provider injection: run every provider's `before_run` over a
        // shared `SessionContext`, then fold the result into the request
        // (provider instructions AFTER the agent's own; provider messages —
        // including, via the auto-attached/explicit `HistoryProvider`, thread
        // history — PREPENDED ahead of the run's own input; provider tools
        // appended, deduplicated by name).
        // A conversation id from the options (an agent default or a per-run
        // override) means the service stores history too.
        //
        // A run that resumes a background operation consults none of them:
        // the operation already has its input, history included, so loading
        // history or context again would have nothing to send it to (.NET
        // skips both for a continuation token the same way).
        let continuing = options.continuation_token.is_some();
        let providers = if continuing {
            Vec::new()
        } else {
            self.providers_for(session, options.conversation_id.is_some())
        };
        let mut ctx = SessionContext::new(input.to_vec());
        ctx.session_id = Some(session.session_id().to_string());
        ctx.service_session_id = service_session_id.clone();
        ctx.session = Some(session.clone());
        ctx.agent = Some(crate::memory::AgentInfo {
            id: self.id.clone(),
            name: self.name.clone(),
            description: self.description.clone(),
        });
        for provider in &providers {
            provider.before_run(&mut ctx).await?;
            // Attribute the messages this provider added (wherever it put
            // them; a history provider prepends) to it.
            let source = provider.source_id();
            for message in &mut ctx.messages {
                if !message
                    .additional_properties
                    .contains_key(crate::memory::ATTRIBUTION_KEY)
                {
                    crate::memory::attribute_message(message, &source, Some(&source), &[]);
                }
            }
        }
        if let Some(instr) = ctx.instructions {
            options.instructions = Some(match options.instructions.take() {
                Some(base) => format!("{base}\n{instr}"),
                None => instr,
            });
        }
        let mut history = ctx.messages;
        // A provider may rewrite the run's input (for example to strip an
        // attachment it has analyzed and summarized), as upstream allows.
        let input_for_model = ctx.input_messages;

        // A continuation still needs the tools the providers inject: the
        // operation may come back with a call to one of them (a FIDES
        // `inspect_variable`, a skill's `load_skill`), and without its
        // executor the call could not run. So the non-history providers are
        // consulted on a scratch context for their tools only; whatever
        // messages or instructions they would add are dropped, since the
        // operation already has its input.
        if continuing {
            let mut scratch = SessionContext::new(Vec::new());
            scratch.session_id = ctx.session_id.clone();
            scratch.service_session_id = ctx.service_session_id.clone();
            scratch.session = ctx.session.clone();
            scratch.agent = ctx.agent.clone();
            for provider in self
                .providers_for(session, options.conversation_id.is_some())
                .into_iter()
                .filter(|p| !p.is_history_provider())
            {
                provider.before_run(&mut scratch).await?;
            }
            ctx.tools.append(&mut scratch.tools);
        }

        // Deduplicate by name: a tool may be defined on the agent and also
        // injected by a context provider. Providers rejecting duplicate
        // tool names would otherwise fail the request.
        for t in ctx.tools {
            if !options.tools.iter().any(|existing| existing.name == t.name) {
                options.tools.push(t);
            }
        }

        // Append per-run additional tools (deduplicated by name), available for
        // this call only. Declaration-only tools (no executor) surface their
        // calls back to the caller (frontend-tool pattern) via the
        // function-invocation loop's declaration-only handling in `client.rs`.
        for t in &run_options.additional_tools {
            if !options.tools.iter().any(|existing| existing.name == t.name) {
                options.tools.push(t.clone());
            }
        }

        // Resolve dynamic tool sources (e.g. MCP servers) fresh for this run,
        // appended after every tool assembled above (dedup by name against
        // those tools plus any earlier source already appended in this same
        // loop; first registrant wins) — mirrors the Python reference's
        // `existing_names` skip when (re)loading MCP tools/prompts
        // (`_mcp.py:654,696`). A source's failure propagates out of the whole
        // run; see [`ToolSource::resolve_tools`].
        for source in &self.tool_sources {
            let resolved = source.resolve_tools().await?;
            for t in resolved {
                if options.tools.iter().any(|existing| existing.name == t.name) {
                    tracing::warn!(
                        source = source.source_name(),
                        tool = %t.name,
                        "tool source produced a tool whose name collides with an existing \
                         tool; skipping"
                    );
                    continue;
                }
                options.tools.push(t);
            }
        }

        history.extend(input_for_model);
        let instructions = options.instructions.take();
        // A continuation request sends no messages — not even the system
        // instructions — since the operation it resumes already has them.
        let final_messages = if continuing {
            Vec::new()
        } else {
            prepare_messages(history, instructions.as_deref())
        };

        // Hand the run's session to the function-invocation loop (which pops
        // it before the wire client sees the options), so invoked tools can
        // read it from `FunctionInvocationContext::session` — the channel
        // behind `as_tool` + `propagate_session`. The clone shares the
        // session's state bag by reference (see `SessionState`).
        options.session = Some(session.clone());
        Ok((final_messages, options))
    }

    /// Run the agent middleware pipeline with a terminal that calls the chat
    /// client, returning the aggregated response. Shared by `run` and the
    /// middleware path of `run_stream` (thread updates are handled by callers).
    ///
    /// Wrapped in an `invoke_agent` span (OTel GenAI semconv). The plain
    /// token-streaming path does not go through here; that path is observed at
    /// the chat-client decorator level (see [`crate::observability`]).
    async fn run_core(
        &self,
        final_messages: Vec<Message>,
        options: ChatOptions,
        is_streaming: bool,
    ) -> Result<AgentResponse> {
        let span = crate::observability::agent_span(
            self.name.as_deref().unwrap_or(self.id.as_str()),
            &self.id,
        );
        async move {
            let result = self
                .run_core_inner(final_messages, options, is_streaming)
                .await;
            let span = tracing::Span::current();
            match &result {
                Ok(response) => {
                    if let Some(usage) = &response.usage_details {
                        if let Some(input) = usage.input_token_count {
                            span.record(crate::observability::attr::INPUT_TOKENS, input);
                        }
                        if let Some(output) = usage.output_token_count {
                            span.record(crate::observability::attr::OUTPUT_TOKENS, output);
                        }
                    }
                }
                Err(err) => {
                    crate::observability::record_error(&span, err, &self.observability);
                }
            }
            result
        }
        .instrument(span)
        .await
    }

    async fn run_core_inner(
        &self,
        final_messages: Vec<Message>,
        options: ChatOptions,
        is_streaming: bool,
    ) -> Result<AgentResponse> {
        let client = self.client.clone();
        let chat_middleware = self.chat_middleware.clone();
        let terminal: Terminal<AgentContext> = Box::new(move |mut ctx: AgentContext| {
            let client = client.clone();
            let options = options.clone();
            let chat_middleware = chat_middleware.clone();
            Box::pin(async move {
                if ctx.terminate {
                    return Ok(ctx);
                }
                let response = Self::call_chat_client(
                    &client,
                    &chat_middleware,
                    ctx.messages.clone(),
                    options,
                    ctx.is_streaming,
                )
                .await?;
                ctx.result = Some(AgentResponse::from_chat_response(response));
                Ok(ctx)
            }) as crate::tools::BoxFuture<Result<AgentContext>>
        });

        let ctx = AgentContext::new(final_messages, is_streaming);
        let ctx = self.agent_middleware.execute(ctx, terminal).await?;
        let mut response = ctx.result.ok_or_else(|| {
            crate::error::Error::AgentExecution("agent produced no result".into())
        })?;

        if let Some(name) = &self.name {
            for m in &mut response.messages {
                if m.author_name.is_none() {
                    m.author_name = Some(name.clone());
                }
            }
        }
        Ok(response)
    }

    /// Invoke the chat client once, routed through the chat-middleware
    /// pipeline (mirrors Python's `use_chat_middleware`).
    ///
    /// Middleware may mutate `messages`/`chat_options` before the call, then
    /// observe (or override, via [`ChatContext::result`]) the response after
    /// calling `next.run(...)`. A middleware that sets `terminate = true`
    /// without invoking `next` short-circuits the call entirely: the
    /// underlying client is never invoked, and [`ChatContext::result`] (if
    /// set) becomes the returned response.
    async fn call_chat_client(
        client: &Arc<dyn ChatClient>,
        chat_middleware: &MiddlewarePipeline<ChatContext>,
        messages: Vec<Message>,
        options: ChatOptions,
        is_streaming: bool,
    ) -> Result<ChatResponse> {
        if chat_middleware.is_empty() {
            return client.get_response(messages, options).await;
        }
        let client = client.clone();
        let terminal: Terminal<ChatContext> = Box::new(move |mut ctx: ChatContext| {
            let client = client.clone();
            Box::pin(async move {
                if ctx.terminate {
                    return Ok(ctx);
                }
                let response = client
                    .get_response(ctx.messages.clone(), ctx.chat_options.clone())
                    .await?;
                ctx.result = Some(response);
                Ok(ctx)
            }) as crate::tools::BoxFuture<Result<ChatContext>>
        });
        let ctx = ChatContext::new(messages, options, is_streaming);
        let ctx = chat_middleware.execute(ctx, terminal).await?;
        ctx.result.ok_or_else(|| {
            crate::error::Error::AgentExecution("chat middleware produced no result".into())
        })
    }

    /// Apply chat middleware to a *streaming* call's `messages`/`chat_options`
    /// before the real network call.
    ///
    /// Unlike [`Agent::call_chat_client`], this only honors *pre-call*
    /// mutation: a real token stream can't flow back through
    /// [`ChatContext::result`] (typed for a complete [`ChatResponse`]), so any
    /// middleware logic placed *after* `next.run(...)` observes
    /// `ctx.result == None` and cannot post-process individual streamed
    /// tokens, and `terminate`/`result` short-circuiting is not honored here.
    /// This mirrors upstream Python's `use_chat_middleware`, whose streaming
    /// path likewise hands middleware an unconsumed async generator rather
    /// than driving it through the pipeline. Full interception (including
    /// short-circuiting) for chat middleware is available via
    /// [`Agent::run`]/[`Agent::run_once`], and via `run_stream` too
    /// when at least one agent middleware is also configured (that path
    /// funnels through [`Agent::run_core`] and replays the result as
    /// updates).
    async fn apply_chat_middleware_pre_call(
        &self,
        messages: Vec<Message>,
        options: ChatOptions,
    ) -> Result<(Vec<Message>, ChatOptions)> {
        if self.chat_middleware.is_empty() {
            return Ok((messages, options));
        }
        let terminal: Terminal<ChatContext> = Box::new(|ctx| Box::pin(async move { Ok(ctx) }));
        let ctx = ChatContext::new(messages, options, true);
        let ctx = self.chat_middleware.execute(ctx, terminal).await?;
        Ok((ctx.messages, ctx.chat_options))
    }

    /// Whether this agent has any agent-level middleware configured.
    fn has_middleware(&self) -> bool {
        !self.agent_middleware.is_empty()
    }

    /// The effective context providers for a run: the session's, combined
    /// with the agent's own. There is no aggregate wrapper any more — callers
    /// iterate this list directly. `options_conversation` is whether
    /// the run's options carried a conversation id; a service id the session
    /// adopted during the run counts too.
    fn run_providers(
        &self,
        session: &AgentSession,
        options_conversation: bool,
    ) -> Vec<Arc<dyn ContextProvider>> {
        self.providers_for(
            session,
            options_conversation || session.service_session_id().is_some(),
        )
    }

    /// Install per-model-call history persistence for this run, when it is
    /// on and a local history provider records the run.
    fn per_call_history(
        &self,
        session: &AgentSession,
        service_history: bool,
        input: &[Message],
        options: &mut ChatOptions,
    ) -> Option<Arc<PerCallHistory>> {
        if !self.per_service_call_history {
            return None;
        }
        // A background run's reply arrives over several runs, and a caller
        // may stop consuming a stream before a per-call hook could fire, so
        // such a run is recorded at its end instead — as .NET's
        // `PerServiceCallChatHistoryPersistingChatClient` falls back for
        // `AllowBackgroundResponses` / a continuation token.
        if is_background_run(options) {
            tracing::warn!(
                agent = self.name.as_deref().unwrap_or(self.id.as_str()),
                "per-service-call history persistence is not used for background responses; \
                 history is recorded at the end of the run instead"
            );
            return None;
        }
        let providers: Vec<_> = self
            .run_providers(session, service_history)
            .into_iter()
            .filter(|p| p.is_history_provider())
            .collect();
        if providers.is_empty() {
            return None;
        }
        let state = Arc::new(PerCallHistory {
            providers,
            session: session.clone(),
            input: input.to_vec(),
            author_name: self.name.clone(),
            last_len: std::sync::Mutex::new(None),
            fired: std::sync::atomic::AtomicBool::new(false),
        });
        let observer_state = state.clone();
        options.service_call_observer = Some(crate::client::ServiceCallObserver(Arc::new(
            move |request, response| {
                let state = observer_state.clone();
                Box::pin(async move { state.observe(request, response).await })
            },
        )));
        Some(state)
    }

    /// The providers whose completion hooks end a run: [`Self::run_providers`],
    /// with history providers that recorded the run call by call replaced so
    /// they do not record it again.
    fn finish_providers(
        &self,
        session: &AgentSession,
        service_history: bool,
        per_call: Option<&Arc<PerCallHistory>>,
    ) -> Vec<Arc<dyn ContextProvider>> {
        let providers = self.run_providers(session, service_history);
        let Some(per_call) = per_call else {
            return providers;
        };
        providers
            .into_iter()
            .map(|p| {
                if p.is_history_provider() {
                    Arc::new(PerCallFinish {
                        inner: p,
                        state: per_call.clone(),
                    }) as Arc<dyn ContextProvider>
                } else {
                    p
                }
            })
            .collect()
    }

    /// The session's providers then the agent's, without history providers
    /// when the service stores the conversation, as .NET's
    /// `ResolveChatHistoryProvider` does: the service already has those
    /// turns, so loading them locally would send them twice.
    fn providers_for(
        &self,
        session: &AgentSession,
        service_stores_history: bool,
    ) -> Vec<Arc<dyn ContextProvider>> {
        let mut providers = session.context_providers.clone();
        providers.extend(self.context_providers.iter().cloned());
        if service_stores_history {
            providers.retain(|p| !p.is_history_provider());
        }
        providers
    }

    /// Reconcile a run's conversation id with the session, mirroring Python's
    /// `_update_thread_with_type_and_conversation_id` (`_agents.py:1204-1234`).
    ///
    /// * No id returned while the session *is* service-managed → the service
    ///   doesn't support service-managed sessions for this request, so surface
    ///   an [`Error::AgentExecution`] (matches Python raising
    ///   `AgentExecutionException`, GAP item 14).
    /// * An id returned that the session newly adopts is simply recorded on
    ///   the session; there is no `thread_created` hook any more (upstream
    ///   removed it — see [`crate::memory::ContextProvider`]).
    fn update_session_conversation_id(
        &self,
        session: &mut AgentSession,
        response_conversation_id: Option<&str>,
    ) -> Result<()> {
        match response_conversation_id {
            None => {
                if session.service_session_id().is_some() {
                    return Err(Error::AgentExecution(
                        "Service did not return a valid conversation id when using a service \
                         managed thread."
                            .into(),
                    ));
                }
                Ok(())
            }
            Some(cid) => {
                session.try_adopt_service_session_id(cid);
                Ok(())
            }
        }
    }
}

/// One run's per-model-call history persistence; see
/// [`AgentBuilder::require_per_service_call_history_persistence`].
struct PerCallHistory {
    providers: Vec<Arc<dyn ContextProvider>>,
    session: AgentSession,
    input: Vec<Message>,
    author_name: Option<String>,
    /// How much of the next request is already recorded: the previous
    /// request plus its reply (the loop only appends to the conversation).
    /// `None` before the first call, whose new messages are the run input.
    last_len: std::sync::Mutex<Option<usize>>,
    fired: std::sync::atomic::AtomicBool,
}

impl PerCallHistory {
    async fn observe(&self, request: Vec<Message>, response: ChatResponse) -> Result<()> {
        // A conversation id means the service holds this turn.
        if response.conversation_id.is_some() {
            return Ok(());
        }
        let new_request = {
            let mut last = self
                .last_len
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let new_request = match *last {
                None => self.input.clone(),
                Some(n) if n <= request.len() => request[n..].to_vec(),
                Some(_) => request.clone(),
            };
            *last = Some(request.len() + response.messages.len());
            new_request
        };
        let mut reply = response.messages;
        if let Some(name) = &self.author_name {
            for m in &mut reply {
                if m.author_name.is_none() && m.role == crate::types::Role::assistant() {
                    m.author_name = Some(name.clone());
                }
            }
        }
        for provider in self.providers.iter().rev() {
            provider
                .after_run_in_session(&self.session, &new_request, &reply, None)
                .await?;
        }
        self.fired.store(true, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }
}

/// A history provider at the end of a run it recorded call by call: it
/// records the run only if no model call did (a run without a tool loop).
struct PerCallFinish {
    inner: Arc<dyn ContextProvider>,
    state: Arc<PerCallHistory>,
}

#[async_trait]
impl ContextProvider for PerCallFinish {
    async fn before_run(&self, ctx: &mut SessionContext) -> Result<()> {
        self.inner.before_run(ctx).await
    }

    async fn after_run_in_session(
        &self,
        session: &AgentSession,
        request_messages: &[Message],
        response_messages: &[Message],
        error: Option<&Error>,
    ) -> Result<()> {
        if error.is_none() && self.state.fired.load(std::sync::atomic::Ordering::SeqCst) {
            return Ok(());
        }
        self.inner
            .after_run_in_session(session, request_messages, response_messages, error)
            .await
    }

    fn is_history_provider(&self) -> bool {
        true
    }
}

/// State carried while forwarding a chat stream as agent updates.
type ForwardFinish = Option<(
    AgentSession,
    Vec<Message>,
    Vec<Arc<dyn ContextProvider>>,
    Option<ResponseFormat>,
)>;

/// Forward an inner chat stream as agent updates and update the session on end.
fn async_stream_forward(
    inner: crate::client::ChatStream,
    agent_name: Option<String>,
    session: AgentSession,
    input: Vec<Message>,
    providers: Vec<Arc<dyn ContextProvider>>,
    response_format: Option<ResponseFormat>,
) -> impl Stream<Item = Result<AgentResponseUpdate>> + Send {
    let finish: ForwardFinish = Some((session, input, providers, response_format));
    futures::stream::unfold(
        (
            inner,
            Vec::<crate::types::ChatResponseUpdate>::new(),
            false,
            finish,
        ),
        move |(mut inner, mut collected, done, mut finish)| {
            let agent_name = agent_name.clone();
            async move {
                if done {
                    return None;
                }
                match inner.next().await {
                    Some(Ok(update)) => {
                        collected.push(update.clone());
                        let mut au = AgentResponseUpdate::from_chat_update(&update);
                        if au.author_name.is_none() {
                            au.author_name = agent_name.clone();
                        }
                        Some((Ok(au), (inner, collected, false, finish)))
                    }
                    Some(Err(e)) => {
                        // Failure mid-stream: let context providers observe the
                        // error before surfacing it. The stream error takes
                        // precedence, so the hooks' results are discarded.
                        if let Some((session, input, providers, _rf)) = finish.take() {
                            for cp in &providers {
                                let _ = cp
                                    .after_run_in_session(&session, &input, &[], Some(&e))
                                    .await;
                            }
                        }
                        Some((Err(e), (inner, collected, true, None)))
                    }
                    None => {
                        // Stream finished: reconcile the conversation id and fire
                        // the context providers' completion hook (which records
                        // history, for any attached `HistoryProvider`). Surface
                        // any failure as the final item rather than dropping it.
                        if let Some((mut session, input, providers, response_format)) =
                            finish.take()
                        {
                            let response = ChatResponse::from_updates_with_format(
                                collected.clone(),
                                response_format.as_ref(),
                            );
                            match response.conversation_id.as_deref() {
                                None => {
                                    if session.service_session_id().is_some() {
                                        return Some((
                                            Err(Error::AgentExecution(
                                                "Service did not return a valid conversation id \
                                                 when using a service managed thread."
                                                    .into(),
                                            )),
                                            (inner, collected, true, None),
                                        ));
                                    }
                                }
                                Some(cid) => {
                                    session.try_adopt_service_session_id(cid);
                                }
                            }
                            // A conversation id in the reply means the
                            // service has this turn, so history providers
                            // must not record it too.
                            let service_history = response.conversation_id.is_some();
                            let reply = persistable_response(
                                &response.messages,
                                response.continuation_token.is_some(),
                            );
                            for cp in providers
                                .into_iter()
                                .filter(|p| !(service_history && p.is_history_provider()))
                            {
                                if let Err(e) = cp
                                    .after_run_in_session(&session, &input, &reply, None)
                                    .await
                                {
                                    return Some((Err(e), (inner, collected, true, None)));
                                }
                            }
                        }
                        None
                    }
                }
            }
        },
    )
}

#[async_trait]
impl SupportsAgentRun for Agent {
    async fn run(
        &self,
        messages: Vec<Message>,
        session: Option<&mut AgentSession>,
    ) -> Result<AgentResponse> {
        self.run_with_options(messages, session, AgentRunOptions::default())
            .await
    }

    async fn run_with_options(
        &self,
        messages: Vec<Message>,
        session: Option<&mut AgentSession>,
        options: AgentRunOptions,
    ) -> Result<AgentResponse> {
        validate_background_run(
            &options.effective_chat_options(&self.chat_options),
            &messages,
            session.is_some(),
        )?;
        let mut owned_session;
        let session: &mut AgentSession = match session {
            Some(s) => s,
            None => {
                owned_session = self.create_session();
                &mut owned_session
            }
        };

        let (final_messages, mut chat_options) =
            self.prepare_request(&messages, session, &options).await?;
        let service_history = chat_options.conversation_id.is_some();
        let per_call =
            self.per_call_history(session, service_history, &messages, &mut chat_options);
        let response = match self.run_core(final_messages, chat_options, false).await {
            Ok(r) => r,
            Err(e) => {
                // Failure path: let context providers observe the error.
                // The run's error takes precedence over any hook failure, so
                // the hook result is intentionally discarded.
                for cp in self.finish_providers(session, service_history, per_call.as_ref()) {
                    let _ = cp
                        .after_run_in_session(session, &messages, &[], Some(&e))
                        .await;
                }
                return Err(e);
            }
        };

        // Persist / validate the service-managed conversation id before
        // firing the completion hooks (tasks: service-session adoption +
        // missing-id error).
        self.update_session_conversation_id(session, response.conversation_id.as_deref())?;

        // Fire the context providers' success completion hook (this is what
        // records history, for any attached `HistoryProvider`).
        let reply = persistable_response(&response.messages, response.continuation_token.is_some());
        for cp in self.finish_providers(session, service_history, per_call.as_ref()) {
            cp.after_run_in_session(session, &messages, &reply, None)
                .await?;
        }

        Ok(response)
    }

    async fn run_stream(
        &self,
        messages: Vec<Message>,
        session: Option<AgentSession>,
        options: Option<AgentRunOptions>,
    ) -> Result<AgentRunStream> {
        self.run_stream_impl(messages, session, options.unwrap_or_default())
            .await
    }

    fn id(&self) -> &str {
        &self.id
    }
    fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }
    fn description(&self) -> Option<&str> {
        self.description.as_deref()
    }

    fn create_session(&self) -> AgentSession {
        // A service-managed conversation id yields a service session;
        // otherwise eagerly attach a fresh `InMemoryHistoryProvider` (rather
        // than relying solely on `prepare_request`'s auto-attach) so history
        // is observable across clones (e.g. during streaming): the only way a
        // caller observes the post-stream write-back through a clone taken
        // beforehand is if the provider (and therefore its `Arc`) already
        // exists at clone time.
        //
        // The agent's own context providers are NOT copied onto the session
        // here: [`Agent::providers_for`] merges the session's providers
        // with the agent's own at request time, so copying them here would
        // double-invoke the agent's providers for every run against this
        // session.
        match &self.chat_options.conversation_id {
            Some(id) => AgentSession::service(id.clone()),
            None => {
                let mut session = AgentSession::new();
                ensure_history_provider(&mut session);
                session
            }
        }
    }
}

/// Builder for [`Agent`].
pub struct AgentBuilder {
    id: Option<String>,
    name: Option<String>,
    description: Option<String>,
    instructions: Option<String>,
    /// The raw, caller-supplied client. Wrapping in [`FunctionInvokingChatClient`]
    /// is deferred to [`AgentBuilder::build`] so that builder-collected
    /// function middleware can be threaded into the wrapper's constructor.
    client: Arc<dyn ChatClient>,
    chat_options: ChatOptions,
    context_providers: Vec<Arc<dyn ContextProvider>>,
    agent_middleware: Vec<Arc<crate::middleware::AgentMiddleware>>,
    chat_middleware: Vec<Arc<crate::middleware::ChatMiddleware>>,
    function_middleware: Vec<Arc<crate::middleware::FunctionMiddleware>>,
    /// Governs the tool-loop spans; `None` leaves the wrapper reading the
    /// environment. See [`AgentBuilder::observability_config`].
    observability: Option<crate::observability::ObservabilityConfig>,
    function_invocation_config: Option<crate::tools::FunctionInvocationConfig>,
    tool_sources: Vec<Arc<dyn ToolSource>>,
    per_service_call_history: bool,
}

impl AgentBuilder {
    fn new(client: impl ChatClient + 'static) -> Self {
        Self {
            id: None,
            name: None,
            description: None,
            instructions: None,
            client: Arc::new(client),
            chat_options: ChatOptions::new(),
            context_providers: Vec::new(),
            agent_middleware: Vec::new(),
            chat_middleware: Vec::new(),
            function_middleware: Vec::new(),
            observability: None,
            function_invocation_config: None,
            tool_sources: Vec::new(),
            per_service_call_history: false,
        }
    }

    /// Persist history after every model call instead of once per run
    /// (upstream's `require_per_service_call_history_persistence`, which
    /// `create_harness_agent` turns on).
    ///
    /// With a local history provider (the service does not store the
    /// conversation), each model call of the tool loop records what it added:
    /// the run's input with the first reply, then each batch of tool results
    /// with the reply that followed. A long tool run that fails midway keeps
    /// the turns it completed. Runs without a tool loop record once, at the
    /// end, as before. When the service stores the conversation this has no
    /// effect: history providers are not used then.
    pub fn require_per_service_call_history_persistence(mut self, enabled: bool) -> Self {
        self.per_service_call_history = enabled;
        self
    }

    pub fn id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }
    pub fn description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }
    pub fn instructions(mut self, instructions: impl Into<String>) -> Self {
        self.instructions = Some(instructions.into());
        self
    }
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.chat_options.model = Some(model.into());
        self
    }
    pub fn temperature(mut self, temperature: f32) -> Self {
        self.chat_options.temperature = Some(temperature);
        self
    }
    pub fn max_tokens(mut self, max_tokens: u32) -> Self {
        self.chat_options.max_tokens = Some(max_tokens);
        self
    }
    /// Request a structured-output response format (e.g. a JSON schema).
    pub fn response_format(mut self, format: ResponseFormat) -> Self {
        self.chat_options.response_format = Some(format);
        self
    }
    /// Add a tool available to the agent.
    pub fn tool(mut self, tool: ToolDefinition) -> Self {
        self.chat_options.tools.push(tool);
        self
    }
    /// Add multiple tools.
    pub fn tools(mut self, tools: impl IntoIterator<Item = ToolDefinition>) -> Self {
        self.chat_options.tools.extend(tools);
        self
    }
    /// Register a dynamic tool source (e.g. an MCP server wrapper), resolved
    /// fresh on every run and appended after the agent's static/context/
    /// per-run tools (dedup by name against those and any earlier-registered
    /// source; first registrant wins). Call repeatedly to register more than
    /// one source. See [`ToolSource`], resolved internally by every
    /// [`Agent`] run.
    pub fn tool_source(mut self, source: Arc<dyn ToolSource>) -> Self {
        self.tool_sources.push(source);
        self
    }
    /// Add a single context provider (repeatable; providers run in
    /// registration order, agent providers after any thread-level ones).
    pub fn context_provider(mut self, provider: Arc<dyn ContextProvider>) -> Self {
        self.context_providers.push(provider);
        self
    }
    /// Set the context provider list, replacing any previously registered.
    pub fn context_providers(mut self, providers: Vec<Arc<dyn ContextProvider>>) -> Self {
        self.context_providers = providers;
        self
    }
    /// Attach conversation-history compaction, via a
    /// [`CompactionProvider`] wrapping
    /// `strategy` (with the default `ApproxTokenizer`; use
    /// [`AgentBuilder::context_provider`] with
    /// [`CompactionProvider::with_tokenizer`](crate::compaction::CompactionProvider::with_tokenizer)
    /// for a custom tokenizer).
    ///
    /// Registered as one of the agent's own context providers, which
    /// `Agent::providers_for` always runs *after* the session's —
    /// including the auto-attached (or explicitly attached)
    /// [`HistoryProvider`](crate::history::HistoryProvider), which lives on
    /// the session — so compaction sees, and can shrink, the full
    /// history-prepended message list for the run. Not calling this leaves
    /// the default behavior unchanged: the full history is sent every run.
    pub fn with_compaction(self, strategy: impl CompactionStrategy + 'static) -> Self {
        self.context_provider(Arc::new(CompactionProvider::new(strategy)))
    }
    /// Compact with an [`AsyncCompactionStrategy`](crate::compaction::AsyncCompactionStrategy)
    /// — LLM summarization, a pipeline, or a triggered strategy.
    pub fn with_async_compaction(
        self,
        strategy: impl crate::compaction::AsyncCompactionStrategy + 'static,
    ) -> Self {
        self.context_provider(Arc::new(CompactionProvider::with_async_strategy(strategy)))
    }
    /// Add an agent middleware.
    pub fn middleware(mut self, mw: Arc<crate::middleware::AgentMiddleware>) -> Self {
        self.agent_middleware.push(mw);
        self
    }
    /// Add a chat middleware, run around the underlying chat-client call on
    /// every request (repeatable, like [`AgentBuilder::middleware`]).
    /// See the chat-client call pipeline for exactly what it can observe
    /// and mutate.
    pub fn chat_middleware(mut self, mw: Arc<crate::middleware::ChatMiddleware>) -> Self {
        self.chat_middleware.push(mw);
        self
    }
    /// Add a function-invocation middleware, run around every local tool call
    /// (repeatable). Plumbed down into the [`FunctionInvokingChatClient`]
    /// this builder wraps the underlying client with.
    pub fn function_middleware(mut self, mw: Arc<crate::middleware::FunctionMiddleware>) -> Self {
        self.function_middleware.push(mw);
        self
    }
    /// Set the [`ObservabilityConfig`](crate::observability::ObservabilityConfig)
    /// for the `execute_tool` spans this agent's tool loop emits — content
    /// capture and the GenAI semantic-convention version.
    ///
    /// The builder wraps the caller's client in a
    /// [`FunctionInvokingChatClient`] itself, so this is the only way to reach
    /// that wrapper's own config. Pass the same value given to an
    /// [`ObservableChatClient`](crate::observability::ObservableChatClient)
    /// around the same client, so one trace reports one convention version
    /// across its chat and tool spans. Left unset, the tool loop reads the
    /// environment, as it always has.
    pub fn observability_config(
        mut self,
        config: crate::observability::ObservabilityConfig,
    ) -> Self {
        self.observability = Some(config);
        self
    }

    /// Set the [`FunctionInvocationConfig`](crate::tools::FunctionInvocationConfig)
    /// for this agent's tool loop: iteration cap, the per-request call and
    /// wall-clock budgets, the consecutive-error limit, and how unknown calls
    /// and tool errors are reported.
    ///
    /// Like [`observability_config`](Self::observability_config), this is the
    /// only way to reach that config: the builder wraps the caller's client in
    /// a [`FunctionInvokingChatClient`] itself, so configuring one before
    /// handing it over would just be wrapped again.
    ///
    /// ```no_run
    /// # use agent_framework_core::prelude::*;
    /// # fn demo<C: ChatClient + 'static>(client: C) {
    /// let config = FunctionInvocationConfig {
    ///     // Bound an unattended run three ways.
    ///     max_iterations: 10,
    ///     max_function_calls: Some(25),
    ///     max_duration_seconds: Some(120.0),
    ///     ..Default::default()
    /// };
    /// let agent = Agent::builder(client).function_invocation_config(config).build();
    /// # let _ = agent;
    /// # }
    /// ```
    pub fn function_invocation_config(
        mut self,
        config: crate::tools::FunctionInvocationConfig,
    ) -> Self {
        self.function_invocation_config = Some(config);
        self
    }

    /// Override the whole chat options object (advanced).
    pub fn chat_options(mut self, options: ChatOptions) -> Self {
        // Preserve tools/instructions collected so far by merging.
        self.chat_options = options.merge(self.chat_options);
        self
    }

    /// Build the agent.
    pub fn build(mut self) -> Agent {
        if let Some(instr) = self.instructions.take() {
            self.chat_options.instructions = Some(match self.chat_options.instructions.take() {
                Some(existing) => format!("{instr}\n{existing}"),
                None => instr,
            });
        }
        if self.chat_options.model.is_none() {
            self.chat_options.model = self.client.model().map(str::to_string);
        }
        // Wrap the raw client in `FunctionInvokingChatClient` now that all
        // builder-collected function middleware is known.
        // A named agent's name goes on each model response as it arrives,
        // below the loop, so the assistant messages the loop resends match
        // the ones history replays next turn (see `PromptCachePreserving`).
        let raw: Arc<dyn ChatClient> = match &self.name {
            Some(name) => Arc::new(PromptCachePreserving {
                inner: self.client,
                name: name.clone(),
            }),
            None => self.client,
        };
        let mut invoking =
            FunctionInvokingChatClient::new(raw).with_function_middleware(self.function_middleware);
        // Without an explicit config the agent span follows the same rule
        // the tool spans already do — `FunctionInvokingChatClient::new`
        // reads `ENABLE_SENSITIVE_DATA` — so one environment flag governs
        // both rather than the agent span quietly opting itself out.
        let observability = self
            .observability
            .unwrap_or_else(crate::observability::ObservabilityConfig::from_env);
        invoking = invoking.with_observability_config(observability.clone());
        if let Some(config) = self.function_invocation_config {
            invoking = invoking.with_config(config);
        }
        let client: Arc<dyn ChatClient> = Arc::new(invoking);
        Agent {
            id: self.id.unwrap_or_else(|| Uuid::new_v4().to_string()),
            name: self.name,
            description: self.description,
            client,
            chat_options: self.chat_options,
            context_providers: self.context_providers,
            agent_middleware: MiddlewarePipeline::new(self.agent_middleware),
            chat_middleware: MiddlewarePipeline::new(self.chat_middleware),
            tool_sources: self.tool_sources,
            observability,
            per_service_call_history: self.per_service_call_history,
        }
    }
}

/// Sets a named agent's `author_name` on each model response as it arrives,
/// beneath the function-invocation loop (.NET's
/// `PromptCachePreservingChatClient`, #10674).
///
/// The agent stamps its name on the run's messages when the run ends. By
/// then the loop has already resent the assistant tool-call messages of
/// earlier iterations without it, while history replays them with the name
/// on the next turn. Providers that serialize the name (Chat Completions'
/// `name` field) then see a request that diverges right after the previous
/// user message, and automatic prefix caching cannot reuse the cache.
/// Per-call history persistence also stores the reply before the run ends.
/// An existing `author_name` is never overwritten; the end-of-run stamp
/// stays as the fallback for messages this layer never sees.
struct PromptCachePreserving {
    inner: Arc<dyn ChatClient>,
    name: String,
}

#[async_trait]
impl ChatClient for PromptCachePreserving {
    async fn get_response(
        &self,
        messages: Vec<Message>,
        options: ChatOptions,
    ) -> Result<ChatResponse> {
        let mut response = self.inner.get_response(messages, options).await?;
        for m in &mut response.messages {
            if m.author_name.is_none() {
                m.author_name = Some(self.name.clone());
            }
        }
        Ok(response)
    }

    async fn get_streaming_response(
        &self,
        messages: Vec<Message>,
        options: ChatOptions,
    ) -> Result<crate::client::ChatStream> {
        let stream = self.inner.get_streaming_response(messages, options).await?;
        let name = self.name.clone();
        // A stream may name its author on a message's opening chunk only.
        // The chunks after it continue under that author, so they inherit
        // it rather than taking the agent's name, which would read as a
        // change of author and split (or re-attribute) the message. A change
        // of a known message id or role starts a new message and forgets
        // the author.
        let mut author: Option<String> = None;
        let mut message: (Option<String>, Option<crate::types::Role>) = (None, None);
        Ok(Box::pin(stream.map(move |update| {
            update.map(|mut u| {
                let starts_new =
                    (message.0.is_some() && u.message_id.is_some() && u.message_id != message.0)
                        || (message.1.is_some() && u.role.is_some() && u.role != message.1);
                if starts_new {
                    author = None;
                }
                if u.message_id.is_some() {
                    message.0 = u.message_id.clone();
                }
                if u.role.is_some() {
                    message.1 = u.role.clone();
                }
                match &u.author_name {
                    Some(explicit) => author = Some(explicit.clone()),
                    None => {
                        u.author_name = Some(author.clone().unwrap_or_else(|| name.clone()));
                    }
                }
                u
            })
        })))
    }

    fn model(&self) -> Option<&str> {
        self.inner.model()
    }

    fn service_url(&self) -> Option<&str> {
        self.inner.service_url()
    }
}

#[cfg(feature = "experimental-agent-hooks")]
impl AgentBuilder {
    /// Install the agent-hooks seams and build: `agent_mw` and `function_mw`
    /// go first in their lists (outermost), and `wrap_client` decorates the
    /// raw client below the function-invocation loop. Also returns the
    /// agent's own tool names. Only [`crate::agent_hooks::AgentHooks`] calls
    /// this, so the seams are always installed together.
    pub(crate) fn install_agent_hooks(
        mut self,
        agent_mw: Arc<crate::middleware::AgentMiddleware>,
        function_outer_mw: Arc<crate::middleware::FunctionMiddleware>,
        function_inner_mw: Arc<crate::middleware::FunctionMiddleware>,
        wrap_client: impl FnOnce(Arc<dyn ChatClient>) -> Arc<dyn ChatClient>,
    ) -> (Agent, Vec<String>) {
        self.agent_middleware.insert(0, agent_mw);
        self.function_middleware.insert(0, function_outer_mw);
        self.function_middleware.push(function_inner_mw);
        // Resolve the default model from the raw client before wrapping.
        if self.chat_options.model.is_none() {
            self.chat_options.model = self.client.model().map(str::to_string);
        }
        self.client = wrap_client(self.client);
        let tools = self
            .chat_options
            .tools
            .iter()
            .map(|t| t.name.clone())
            .collect();
        (self.build(), tools)
    }
}

impl Agent {
    /// The tool definitions the agent offers on every run.
    pub fn tools(&self) -> &[ToolDefinition] {
        &self.chat_options.tools
    }

    /// The chat client the agent calls: the configured client wrapped in the
    /// function-invocation layer.
    pub fn chat_client(&self) -> &Arc<dyn ChatClient> {
        &self.client
    }

    /// The context providers configured on the agent (a session's own
    /// providers run alongside them).
    pub fn context_providers(&self) -> &[Arc<dyn ContextProvider>] {
        &self.context_providers
    }

    /// The agent description, if any.
    pub fn description(&self) -> Option<&str> {
        self.description.as_deref()
    }

    /// Create a new **service-managed** session bound to `service_session_id`,
    /// mirroring Python's `get_new_thread(service_thread_id=…)`
    /// (`_agents.py:1078-1082`).
    ///
    /// The agent's own context providers are NOT copied onto the returned
    /// session; see the note on [`Agent::create_session`].
    pub fn create_session_with_service_id(
        &self,
        service_session_id: impl Into<String>,
    ) -> AgentSession {
        AgentSession::service(service_session_id)
    }

    /// Reconstruct a session from state (as produced by
    /// [`AgentSession::to_dict`]), mirroring Python's
    /// `BaseAgent.deserialize_thread` (`_agents.py:378-392`).
    ///
    /// Conversation history is **not** part of this state (see
    /// [`AgentSession::to_dict`]); reattach a [`crate::history::HistoryProvider`]
    /// (e.g. via [`crate::history::InMemoryHistoryProvider::from_dict`]) to
    /// `context_providers` separately when restoring a conversation. The
    /// agent's own context providers are NOT copied onto the returned
    /// session; see the note on [`Agent::create_session`].
    pub fn session_from_dict(&self, state: &Value) -> Result<AgentSession> {
        AgentSession::from_dict(state)
    }

    /// Wrap this agent as a [`ToolDefinition`] usable by another agent's
    /// `.tool(...)`. Mirrors Python `BaseAgent.as_tool`.
    ///
    /// The tool takes a single string argument (default name `"task"`) and,
    /// on each call, runs this agent and returns the response text. By
    /// default each call runs **statelessly** (a fresh session per call);
    /// with [`AsToolOptions::propagate_session`] the parent agent's session
    /// is forwarded instead (as an [`AgentSession::child`]). Set
    /// [`AsToolOptions::stream_callback`] to observe the sub-agent's
    /// streamed updates, and [`AsToolOptions::approval_mode`] to gate calls
    /// behind human approval.
    ///
    /// A run that ends with pending user-input requests (function-approval
    /// requests from the sub-agent's own tools) cannot be satisfied from
    /// within a tool call and surfaces as a tool error — mirroring
    /// upstream's `UserInputRequiredException`.
    ///
    /// ```no_run
    /// # use agent_framework_core::prelude::*;
    /// # use agent_framework_core::agent::AsToolOptions;
    /// # fn demo(researcher: Agent, coordinator_client: impl ChatClient + 'static) {
    /// let research_tool = researcher.as_tool(AsToolOptions::new().name("research"));
    /// let coordinator = Agent::builder(coordinator_client)
    ///     .tool(research_tool)
    ///     .build();
    /// # let _ = coordinator;
    /// # }
    /// ```
    pub fn as_tool(&self, options: AsToolOptions) -> ToolDefinition {
        // Mirror Python `name or _sanitize_agent_name(self.name)`: an explicit
        // name is used verbatim; a derived name is sanitized into a valid tool
        // identifier. Falls back to the agent id when no name is available.
        let tool_name = options
            .name
            .or_else(|| sanitize_agent_name(self.name.as_deref()))
            .unwrap_or_else(|| self.id.clone());
        let description = options
            .description
            .or_else(|| self.description.clone())
            .unwrap_or_default();
        let arg_name = options.arg_name.unwrap_or_else(|| "task".to_string());
        let arg_description = options
            .arg_description
            .unwrap_or_else(|| format!("Task for {tool_name}"));
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                arg_name.clone(): { "type": "string", "description": arg_description }
            },
            "required": [arg_name.clone()],
            "additionalProperties": false,
        });
        ToolDefinition {
            name: tool_name.clone(),
            description: description.clone(),
            parameters: schema.clone(),
            kind: crate::tools::ToolKind::Function,
            approval_mode: options.approval_mode,
            executor: Some(Arc::new(AgentAsTool {
                agent: Arc::new(self.clone()),
                name: tool_name,
                description,
                parameters: schema,
                arg_key: arg_name,
                propagate_session: options.propagate_session,
                stream_callback: options.stream_callback,
            })),
        }
    }
}

/// The [`Tool`] behind [`Agent::as_tool`]: delegates each call to the wrapped
/// agent. Reads the parent run's session from the invocation context (via
/// [`Tool::invoke_in_context`]) when `propagate_session` is enabled.
///
/// [`Tool`]: crate::tools::Tool
struct AgentAsTool {
    agent: Arc<Agent>,
    name: String,
    description: String,
    parameters: Value,
    arg_key: String,
    propagate_session: bool,
    stream_callback: Option<AgentToolStreamCallback>,
}

impl AgentAsTool {
    async fn run_task(
        &self,
        arguments: Value,
        parent_session: Option<&AgentSession>,
    ) -> Result<Value> {
        let task = arguments
            .get(&self.arg_key)
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();

        // With `propagate_session`, run the sub-agent on a *child* of the
        // parent's session: shared identity + state, isolated server-side
        // conversation pointer (see `AgentSession::child`). Without it (or
        // when the call arrives without a session — e.g. a direct
        // `Tool::invoke`), the sub-agent runs on a fresh session per call.
        let mut child = if self.propagate_session {
            parent_session.map(AgentSession::child)
        } else {
            None
        };

        let response = match &self.stream_callback {
            Some(callback) => {
                let mut stream = SupportsAgentRun::run_stream(
                    self.agent.as_ref(),
                    task.into_messages(),
                    child.clone(),
                    None,
                )
                .await?;
                let mut updates = Vec::new();
                while let Some(update) = stream.next().await {
                    let update = update?;
                    callback(&update);
                    updates.push(update);
                }
                AgentResponse::from_updates(updates)
            }
            None => {
                SupportsAgentRun::run(self.agent.as_ref(), task.into_messages(), child.as_mut())
                    .await?
            }
        };

        // Pending user-input (approval) requests cannot be answered from
        // within a tool call; surface them as a tool error (upstream raises
        // `UserInputRequiredException` here).
        if !response.user_input_requests().is_empty() {
            return Err(Error::tool(format!(
                "agent tool '{}' ended its run with pending user-input requests, \
                 which cannot be satisfied from within a tool call",
                self.name
            )));
        }
        Ok(Value::String(response.text()))
    }
}

#[async_trait]
impl crate::tools::Tool for AgentAsTool {
    fn name(&self) -> &str {
        &self.name
    }
    fn description(&self) -> &str {
        &self.description
    }
    fn parameters_schema(&self) -> Value {
        self.parameters.clone()
    }

    async fn invoke(&self, arguments: Value) -> Result<Value> {
        self.run_task(arguments, None).await
    }

    async fn invoke_in_context(
        &self,
        arguments: Value,
        ctx: &crate::middleware::FunctionInvocationContext,
    ) -> Result<Value> {
        self.run_task(arguments, ctx.session.as_ref()).await
    }
}

#[cfg(test)]
mod tests {
    /// `response_to_updates` feeds the buffered `run_stream` and the
    /// middleware streaming path. It dropped `finish_reason` entirely, so a
    /// content-filtered turn reached hosting as a normal `stop` on exactly
    /// the paths that do not go through `client.rs`.
    #[test]
    fn response_to_updates_carries_the_finish_reason_on_the_last_update_only() {
        let response = super::AgentResponse {
            messages: vec![
                crate::types::Message::assistant("partial"),
                crate::types::Message::assistant("cut off here"),
            ],
            finish_reason: Some(crate::types::FinishReason::new(
                crate::types::FinishReason::CONTENT_FILTER,
            )),
            ..Default::default()
        };
        let updates: Vec<_> = super::response_to_updates(response, false)
            .into_iter()
            .map(|u| u.expect("update"))
            .collect();
        assert_eq!(updates.len(), 2);
        assert!(
            updates[0].finish_reason.is_none(),
            "only the turn's last update ended the turn"
        );
        assert_eq!(
            updates[1].finish_reason.as_ref().map(|r| r.as_str()),
            Some(crate::types::FinishReason::CONTENT_FILTER)
        );
    }

    /// A turn the filter stopped before any text is a reason with no
    /// messages; it must still reach the stream rather than vanishing.
    /// The resume handle has to survive the streaming replay, not just exist
    /// on the buffered response.
    ///
    /// `response_to_updates` dropped it: `ChatResponse`/`AgentResponse` had
    /// the field and the update types did not, so every streamed response
    /// lost its continuation token and a background run could not be picked
    /// back up. The case that made it matter is a policy-blocked streamed run
    /// — the middleware sets the token precisely so the caller can resume,
    /// and the replay was throwing it away.
    #[test]
    fn response_to_updates_carries_the_continuation_token_through_aggregation() {
        let token = crate::types::ContinuationToken::new("resume-abc");
        let response = super::AgentResponse {
            messages: vec![
                crate::types::Message::assistant("first"),
                crate::types::Message::assistant("second"),
            ],
            continuation_token: Some(token.clone()),
            ..Default::default()
        };
        let updates: Vec<AgentResponseUpdate> = super::response_to_updates(response, false)
            .into_iter()
            .map(|u| u.unwrap())
            .collect();

        // Carried on the final update only: the handle belongs to the
        // operation, not to each message.
        assert_eq!(updates.len(), 2);
        assert!(updates[0].continuation_token.is_none());
        assert_eq!(updates[1].continuation_token.as_ref(), Some(&token));

        // And it survives back through aggregation, which is what a caller
        // streaming the run actually ends up holding.
        let aggregated = super::AgentResponse::from_updates(updates);
        assert_eq!(aggregated.continuation_token.as_ref(), Some(&token));
    }

    #[test]
    fn a_finish_reason_with_no_messages_still_produces_an_update() {
        let response = super::AgentResponse {
            finish_reason: Some(crate::types::FinishReason::new(
                crate::types::FinishReason::CONTENT_FILTER,
            )),
            ..Default::default()
        };
        let updates: Vec<_> = super::response_to_updates(response, false)
            .into_iter()
            .map(|u| u.expect("update"))
            .collect();
        assert_eq!(updates.len(), 1);
        assert_eq!(
            updates[0].finish_reason.as_ref().map(|r| r.as_str()),
            Some(crate::types::FinishReason::CONTENT_FILTER)
        );
    }

    use super::*;
    use crate::client::ChatStream;
    use crate::compaction::Truncation;
    use crate::types::{ChatResponse, ChatResponseUpdate};
    use futures::stream;
    use std::sync::Mutex;

    /// A chat client that records the full message list of every request it
    /// receives and always replies with the same canned text.
    #[derive(Clone, Default)]
    struct RecordingClient {
        received: Arc<Mutex<Vec<Vec<Message>>>>,
    }

    impl RecordingClient {
        fn requests(&self) -> Vec<Vec<Message>> {
            self.received.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl ChatClient for RecordingClient {
        async fn get_response(
            &self,
            messages: Vec<Message>,
            _options: ChatOptions,
        ) -> Result<ChatResponse> {
            self.received.lock().unwrap().push(messages);
            Ok(ChatResponse::from_text("ok"))
        }

        async fn get_streaming_response(
            &self,
            messages: Vec<Message>,
            options: ChatOptions,
        ) -> Result<ChatStream> {
            let resp = self.get_response(messages, options).await?;
            let updates: Vec<Result<ChatResponseUpdate>> = resp
                .messages
                .into_iter()
                .map(|m| {
                    Ok(ChatResponseUpdate {
                        contents: m.contents,
                        role: Some(m.role),
                        ..Default::default()
                    })
                })
                .collect();
            Ok(Box::pin(stream::iter(updates)))
        }
    }

    #[tokio::test]
    async fn without_compaction_sends_the_full_accumulated_history() {
        let client = RecordingClient::default();
        let agent = Agent::builder(client.clone()).build();
        let mut session = agent.create_session();

        agent
            .run(vec![Message::user("turn 1")], Some(&mut session))
            .await
            .unwrap();
        agent
            .run(vec![Message::user("turn 2")], Some(&mut session))
            .await
            .unwrap();
        agent
            .run(vec![Message::user("turn 3")], Some(&mut session))
            .await
            .unwrap();

        let requests = client.requests();
        assert_eq!(requests.len(), 3);

        // Third request: the full history accumulated by turns 1 and 2 (2
        // user + 2 assistant messages) plus this turn's own input.
        let last = requests.last().unwrap();
        assert_eq!(last.len(), 5);
        assert_eq!(last[0].text(), "turn 1");
        assert_eq!(last[2].text(), "turn 2");
        assert_eq!(last.last().unwrap().text(), "turn 3");
    }

    #[tokio::test]
    async fn with_compaction_sends_only_the_compacted_message_set() {
        let client = RecordingClient::default();
        let agent = Agent::builder(client.clone())
            .with_compaction(Truncation::new(2))
            .build();
        let mut session = agent.create_session();

        agent
            .run(vec![Message::user("turn 1")], Some(&mut session))
            .await
            .unwrap();
        agent
            .run(vec![Message::user("turn 2")], Some(&mut session))
            .await
            .unwrap();
        agent
            .run(vec![Message::user("turn 3")], Some(&mut session))
            .await
            .unwrap();

        let requests = client.requests();
        assert_eq!(requests.len(), 3);

        // Third request: compaction caps the *stored history* (4 messages
        // by then) at 2 before this turn's own input is appended, so the
        // outgoing request is 3 messages, and the oldest turn is gone.
        let last = requests.last().unwrap();
        assert_eq!(last.len(), 3);
        assert!(last.iter().all(|m| m.text() != "turn 1"));
        assert_eq!(last[0].text(), "turn 2");
        assert_eq!(last.last().unwrap().text(), "turn 3");
    }

    #[tokio::test]
    async fn with_compaction_runs_after_the_history_provider_in_combined_providers() {
        // Direct check on `providers_for` ordering: the agent-level
        // provider attached by `with_compaction` must come after the
        // session's auto-attached history provider.
        let client = RecordingClient::default();
        let agent = Agent::builder(client)
            .with_compaction(Truncation::new(2))
            .build();
        let session = agent.create_session();

        let providers = agent.providers_for(&session, false);
        assert_eq!(providers.len(), 2);
        assert!(providers[0].is_history_provider());
        assert!(!providers[1].is_history_provider());
    }
}
