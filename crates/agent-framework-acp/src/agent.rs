//! [`AcpAgent`]: an ACP agent as a framework [`SupportsAgentRun`] agent.

use std::path::PathBuf;
use std::sync::Arc;

use agent_framework_core::agent::{AgentRunOptions, AgentRunStream, SupportsAgentRun};
use agent_framework_core::error::Result;
use agent_framework_core::session::{AgentSession, SessionState};
use agent_framework_core::types::{
    AgentResponse, AgentResponseUpdate, Content, DataContent, FinishReason, Message, Role,
    TextReasoningContent, UsageContent, UsageDetails,
};
use agent_framework_sandbox::{ExecutionBoundary, LocalProcessBoundary};
use async_trait::async_trait;
use futures::StreamExt;
use serde_json::{json, Value};
use tokio::sync::mpsc;

use crate::client::{AcpClient, AgentCommand, ClientShutdownReport, Timeouts};
use crate::error::AcpError;
use crate::fs::FileSystemAccess;
use crate::permissions::{PermissionHandler, RejectAll};
use crate::providers::Provider;
use crate::schema::{ContentBlock, McpServer, PromptCapabilities, SessionUpdate, StopReason};
use crate::session::{AcpSession, SessionConfig, SessionEvent};

/// The provider name recorded for telemetry.
pub const AGENT_PROVIDER_NAME: &str = "acp";

/// Keys under which a run's final update records what happened, in
/// `additional_properties`.
pub mod record_keys {
    /// The ACP session id (also the response's `conversation_id`).
    pub const SESSION_ID: &str = "acp.session_id";
    /// The model this client selected and the agent confirmed.
    pub const SELECTED_MODEL: &str = "acp.selected_model";
    /// The model the agent reported in effect when the turn ended.
    pub const REPORTED_MODEL: &str = "acp.reported_model";
    /// The agent's stop reason.
    pub const STOP_REASON: &str = "acp.stop_reason";
    /// Every permission request answered in the run.
    pub const PERMISSIONS: &str = "acp.permissions";
    /// The shutdown: sessions closed, processes signalled, killed and
    /// surviving.
    pub const SHUTDOWN: &str = "acp.shutdown";
}

/// Keys the adapter keeps in an [`AgentSession`]'s state between runs.
pub mod state_keys {
    /// The tool calls each ACP session has finished, as an object from
    /// session id to a list of call ids. A run that resumes the session
    /// refuses permission for them without asking, as the run that saw
    /// them finish would: resuming does not replay history.
    pub const FINISHED_CALLS: &str = "acp.finished_calls";
}

/// The calls the session's state says `session_id` has finished.
fn finished_calls(state: &SessionState, session_id: &str) -> Vec<String> {
    state
        .get(state_keys::FINISHED_CALLS)
        .and_then(|all| all.get(session_id).cloned())
        .and_then(|calls| serde_json::from_value(calls).ok())
        .unwrap_or_default()
}

/// Add what `client` saw finish to the session's state.
fn keep_finished_calls(state: &SessionState, client: &AcpClient) {
    let seen = client.inner.broker.all_finished_calls();
    if seen.is_empty() {
        return;
    }
    let mut all = match state.get(state_keys::FINISHED_CALLS) {
        Some(Value::Object(all)) => all,
        _ => serde_json::Map::new(),
    };
    for (session_id, calls) in seen {
        let mut kept = finished_calls(state, &session_id);
        kept.extend(calls);
        kept.sort();
        kept.dedup();
        all.insert(session_id, json!(kept));
    }
    state.insert(state_keys::FINISHED_CALLS, Value::Object(all));
}

/// Runs a prompt through an ACP agent such as Codex or Claude Code.
///
/// Each run starts the agent through the configured
/// [`ExecutionBoundary`], opens a session (resuming the framework
/// session's ACP session when it has one, by `session/resume` or
/// `session/load`), selects the exact model asked for, streams the turn,
/// and shuts the agent down — closing the session, draining its last
/// events and stopping every process it started — whether the run
/// succeeds, fails or is dropped. The tool calls a session finished are
/// kept in the framework session's state ([`state_keys::FINISHED_CALLS`]),
/// so a later run that resumes it never puts them to the host again.
///
/// Agent messages stream as text, thoughts as reasoning. Tool calls are
/// the agent's own and are not represented as function calls; use
/// [`AcpClient`] directly to observe them. The final update records the
/// selected and reported models, the permission decisions and the
/// shutdown (see [`record_keys`]).
#[derive(Clone)]
pub struct AcpAgent {
    inner: Arc<Inner>,
}

struct Inner {
    id: String,
    name: Option<String>,
    description: Option<String>,
    command: AgentCommand,
    boundary: Arc<dyn ExecutionBoundary>,
    permissions: Arc<dyn PermissionHandler>,
    file_system: Option<Arc<dyn FileSystemAccess>>,
    timeouts: Timeouts,
    cwd: PathBuf,
    model: Option<String>,
    mode: Option<String>,
    mcp_servers: Vec<McpServer>,
}

impl std::fmt::Debug for AcpAgent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AcpAgent")
            .field("id", &self.inner.id)
            .field("name", &self.inner.name)
            .field("command", &self.inner.command)
            .field("cwd", &self.inner.cwd)
            .field("model", &self.inner.model)
            .finish_non_exhaustive()
    }
}

/// Builds an [`AcpAgent`].
pub struct AcpAgentBuilder {
    id: Option<String>,
    name: Option<String>,
    description: Option<String>,
    command: AgentCommand,
    boundary: Arc<dyn ExecutionBoundary>,
    permissions: Arc<dyn PermissionHandler>,
    file_system: Option<Arc<dyn FileSystemAccess>>,
    timeouts: Timeouts,
    cwd: Option<PathBuf>,
    model: Option<String>,
    mode: Option<String>,
    mcp_servers: Vec<McpServer>,
}

impl AcpAgentBuilder {
    /// The agent id (default: a random UUID).
    pub fn id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }

    /// The agent name.
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// The agent description.
    pub fn description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }

    /// Where the agent process runs (default: [`LocalProcessBoundary`]).
    pub fn boundary(mut self, boundary: Arc<dyn ExecutionBoundary>) -> Self {
        self.boundary = boundary;
        self
    }

    /// Who decides permission requests (default: [`RejectAll`]).
    pub fn permission_handler(mut self, handler: Arc<dyn PermissionHandler>) -> Self {
        self.permissions = handler;
        self
    }

    /// Serve the agent's file requests.
    pub fn file_system(mut self, file_system: Arc<dyn FileSystemAccess>) -> Self {
        self.file_system = Some(file_system);
        self
    }

    /// Stage timeouts.
    pub fn timeouts(mut self, timeouts: Timeouts) -> Self {
        self.timeouts = timeouts;
        self
    }

    /// The workspace (default: the current directory).
    pub fn cwd(mut self, cwd: impl Into<PathBuf>) -> Self {
        self.cwd = Some(cwd.into());
        self
    }

    /// The exact model to select on every run (a run's
    /// `ChatOptions::model` overrides it).
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// The mode to select on every run.
    pub fn mode(mut self, mode: impl Into<String>) -> Self {
        self.mode = Some(mode.into());
        self
    }

    /// An MCP server for the agent to connect to.
    pub fn mcp_server(mut self, server: McpServer) -> Self {
        self.mcp_servers.push(server);
        self
    }

    /// Build the agent.
    pub fn build(self) -> AcpAgent {
        AcpAgent {
            inner: Arc::new(Inner {
                id: self.id.unwrap_or_else(|| uuid::Uuid::new_v4().to_string()),
                name: self.name,
                description: self.description,
                command: self.command,
                boundary: self.boundary,
                permissions: self.permissions,
                file_system: self.file_system,
                timeouts: self.timeouts,
                cwd: self
                    .cwd
                    .unwrap_or_else(|| std::env::current_dir().unwrap_or_default()),
                model: self.model,
                mode: self.mode,
                mcp_servers: self.mcp_servers,
            }),
        }
    }
}

impl AcpAgent {
    /// Start building an agent that runs `command`.
    pub fn builder(command: AgentCommand) -> AcpAgentBuilder {
        AcpAgentBuilder {
            id: None,
            name: None,
            description: None,
            command,
            boundary: Arc::new(LocalProcessBoundary::new()),
            permissions: Arc::new(RejectAll),
            file_system: None,
            timeouts: Timeouts::default(),
            cwd: None,
            model: None,
            mode: None,
            mcp_servers: Vec::new(),
        }
    }

    /// Start building an agent for a provider preset, on its subscription
    /// only ([`Provider::subscription_command`]).
    pub fn for_provider(provider: &Provider) -> AcpAgentBuilder {
        Self::builder(provider.subscription_command())
            .id(provider.id)
            .name(provider.name)
    }

    async fn connect(&self) -> std::result::Result<AcpClient, AcpError> {
        let mut builder = AcpClient::builder(self.inner.command.clone())
            .boundary(self.inner.boundary.clone())
            .permission_handler(self.inner.permissions.clone())
            .timeouts(self.inner.timeouts);
        if let Some(fs) = &self.inner.file_system {
            builder = builder.file_system(fs.clone());
        }
        builder.connect().await
    }

    fn start(
        &self,
        messages: &[Message],
        resume: Option<String>,
        state: Option<SessionState>,
        options: AgentRunOptions,
    ) -> mpsc::UnboundedReceiver<Result<AgentResponseUpdate>> {
        let (tx, rx) = mpsc::unbounded_channel();
        let agent = self.clone();
        let messages = messages.to_vec();
        let model = options
            .chat_options
            .as_ref()
            .and_then(|c| c.model.clone())
            .or_else(|| self.inner.model.clone());
        tokio::spawn(async move {
            let client = match agent.connect().await {
                Ok(client) => client,
                Err(error) => {
                    let _ = tx.send(Err(error.into()));
                    return;
                }
            };
            // What earlier runs saw finish stays finished.
            if let (Some(state), Some(id)) = (&state, &resume) {
                client.remember_finished_calls(id, finished_calls(state, id));
            }
            // The run lives as long as its receiver; when the caller drops
            // it, the drive future is dropped (cancelling the turn) and the
            // shutdown below still runs.
            let closed = tx.clone();
            let driven = tokio::select! {
                result = agent.drive(&client, &messages, resume, model, &tx) => Some(result),
                () = closed.closed() => None,
            };
            if let Some(state) = &state {
                keep_finished_calls(state, &client);
            }
            let report = client.shutdown().await;
            match driven {
                Some(Ok(mut last)) => {
                    last.additional_properties
                        .insert(record_keys::SHUTDOWN.into(), shutdown_record(&report));
                    let _ = tx.send(Ok(last));
                }
                Some(Err(error)) => {
                    let _ = tx.send(Err(error.into()));
                }
                None => {}
            }
        });
        rx
    }

    async fn open(
        &self,
        client: &AcpClient,
        resume: Option<String>,
        model: Option<String>,
    ) -> std::result::Result<AcpSession, AcpError> {
        let config = SessionConfig {
            cwd: self.inner.cwd.clone(),
            mcp_servers: self.inner.mcp_servers.clone(),
            model,
            mode: self.inner.mode.clone(),
        };
        let capabilities = client.capabilities();
        match resume {
            Some(id) if capabilities.supports_resume() => client.resume_session(&id, config).await,
            Some(id) if capabilities.load_session => Ok(client.load_session(&id, config).await?.0),
            // Starting afresh would quietly lose the conversation the
            // caller asked to continue.
            Some(_) => Err(AcpError::CapabilityMissing(
                "session/resume or session/load, needed to continue a session",
            )),
            None => client.new_session(config).await,
        }
    }

    async fn drive(
        &self,
        client: &AcpClient,
        messages: &[Message],
        resume: Option<String>,
        model: Option<String>,
        tx: &mpsc::UnboundedSender<Result<AgentResponseUpdate>>,
    ) -> std::result::Result<AgentResponseUpdate, AcpError> {
        // Checked before a session is opened, so a refused prompt leaves
        // nothing behind.
        let prompt = prompt_blocks(messages, &client.capabilities().prompt_capabilities)?;
        let session = self.open(client, resume, model).await?;
        let mut turn = session.prompt(prompt).await?;
        while let Some(event) = turn.next().await {
            if let Some(update) = to_update(&event) {
                let _ = tx.send(Ok(update));
            }
        }
        let outcome = turn.finish().await?;
        if outcome.timed_out {
            return Err(AcpError::Timeout("session/prompt".into()));
        }
        let mut last = AgentResponseUpdate {
            role: Some(Role::assistant()),
            conversation_id: Some(session.id().to_string()),
            finish_reason: Some(finish_reason(&outcome.stop_reason)),
            raw_representation: Some(outcome.raw.clone()),
            ..Default::default()
        };
        if let Some(details) = outcome.usage.as_ref().and_then(usage) {
            last.contents.push(Content::Usage(UsageContent { details }));
        }
        let props = &mut last.additional_properties;
        props.insert(record_keys::SESSION_ID.into(), json!(session.id()));
        props.insert(
            record_keys::STOP_REASON.into(),
            json!(outcome.stop_reason.as_str()),
        );
        if let Some(model) = session.selected_model() {
            props.insert(record_keys::SELECTED_MODEL.into(), json!(model));
        }
        if let Some(model) = &outcome.reported_model {
            props.insert(record_keys::REPORTED_MODEL.into(), json!(model));
        }
        props.insert(
            record_keys::PERMISSIONS.into(),
            serde_json::to_value(session.permission_log()).unwrap_or(Value::Null),
        );
        Ok(last)
    }
}

fn shutdown_record(report: &ClientShutdownReport) -> Value {
    let pids = |list: &[agent_framework_sandbox::ProcessIdentity]| -> Vec<Value> {
        list.iter()
            .map(|p| json!({"pid": p.pid, "name": p.name}))
            .collect()
    };
    json!({
        "sessions": report.sessions,
        "drained": report.drained,
        "exited_within_grace": report.process.exited_within_grace,
        "signalled": pids(&report.process.signalled),
        "killed": pids(&report.process.killed),
        "survivors": pids(&report.process.survivors),
        "verified": report.process.verified,
    })
}

fn finish_reason(stop: &StopReason) -> FinishReason {
    FinishReason::new(match stop {
        StopReason::EndTurn => FinishReason::STOP,
        StopReason::MaxTokens | StopReason::MaxTurnRequests => FinishReason::LENGTH,
        StopReason::Refusal => FinishReason::CONTENT_FILTER,
        other => other.as_str(),
    })
}

/// Token counts from an ACP `usage` object, in either spelling.
fn usage(raw: &Value) -> Option<UsageDetails> {
    let count = |keys: &[&str]| {
        keys.iter()
            .find_map(|k| raw.get(*k).and_then(Value::as_u64))
    };
    let details = UsageDetails {
        input_token_count: count(&["inputTokens", "input_tokens"]),
        output_token_count: count(&["outputTokens", "output_tokens"]),
        total_token_count: count(&["totalTokens", "total_tokens"]),
        cache_read_input_token_count: count(&["cachedReadTokens", "cache_read_input_tokens"]),
        cache_creation_input_token_count: count(&[
            "cachedWriteTokens",
            "cache_creation_input_tokens",
        ]),
        ..Default::default()
    };
    (details != UsageDetails::default()).then_some(details)
}

/// One session event as a response update, for those that carry text.
fn to_update(event: &SessionEvent) -> Option<AgentResponseUpdate> {
    if event.replayed {
        return None;
    }
    let (content, message_id) = match &event.update {
        SessionUpdate::AgentMessageChunk {
            content,
            message_id,
        } => (Content::text(content.as_text()?), message_id),
        SessionUpdate::AgentThoughtChunk {
            content,
            message_id,
        } => (
            Content::TextReasoning(TextReasoningContent {
                text: content.as_text()?.to_string(),
                ..Default::default()
            }),
            message_id,
        ),
        _ => return None,
    };
    Some(AgentResponseUpdate {
        contents: vec![content],
        role: Some(Role::assistant()),
        message_id: message_id.clone(),
        raw_representation: Some(event.raw.clone()),
        ..Default::default()
    })
}

/// The text of a run's prompt: a lone user message's text, otherwise each
/// message on its own paragraph under its role. Content other than text is
/// not included here; the run sends it alongside (see [`AcpAgent`]).
pub fn format_prompt(messages: &[Message]) -> String {
    match messages {
        [] => String::new(),
        [only] if only.role == Role::user() => only.text(),
        _ => messages
            .iter()
            .map(|m| format!("{}: {}", m.role.as_str(), m.text()))
            .collect::<Vec<_>>()
            .join("\n\n"),
    }
}

/// The prompt for a run: the text as [`format_prompt`] gives it, then the
/// messages' images (where the agent takes them) and linked resources, in
/// order. Anything else that would carry meaning to the agent is refused
/// rather than left out.
fn prompt_blocks(
    messages: &[Message],
    accepts: &PromptCapabilities,
) -> std::result::Result<Vec<ContentBlock>, AcpError> {
    let mut blocks = Vec::new();
    let text = format_prompt(messages);
    if !text.is_empty() {
        blocks.push(ContentBlock::text(text));
    }
    for content in messages.iter().flat_map(|m| &m.contents) {
        match content {
            // In the text above, or not part of what is asked.
            Content::Text(_) | Content::TextReasoning(_) | Content::Usage(_) => {}
            Content::Data(data) => blocks.push(image_block(data, accepts)?),
            Content::Uri(link) => blocks.push(ContentBlock::ResourceLink {
                uri: link.uri.clone(),
                name: link
                    .uri
                    .rsplit('/')
                    .find(|part| !part.is_empty())
                    .unwrap_or(&link.uri)
                    .to_string(),
                mime_type: Some(link.media_type.clone()).filter(|m| !m.is_empty()),
            }),
            other => {
                let kind = serde_json::to_value(other)
                    .ok()
                    .and_then(|v| v.get("type").and_then(Value::as_str).map(str::to_string))
                    .unwrap_or_else(|| "content of an unknown kind".into());
                return Err(AcpError::UnsupportedPrompt(kind));
            }
        }
    }
    if blocks.is_empty() {
        blocks.push(ContentBlock::text(""));
    }
    Ok(blocks)
}

/// An image from a base64 `data:` URI, if the agent takes images.
fn image_block(
    data: &DataContent,
    accepts: &PromptCapabilities,
) -> std::result::Result<ContentBlock, AcpError> {
    let (header, payload) = data
        .uri
        .strip_prefix("data:")
        .and_then(|rest| rest.split_once(','))
        .unwrap_or_default();
    let (declared, encoding) = header.split_once(';').unwrap_or((header, ""));
    let mime_type = data
        .media_type
        .clone()
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| declared.to_string());
    if !mime_type.starts_with("image/") || encoding != "base64" {
        let kind = if mime_type.is_empty() {
            "data".to_string()
        } else {
            format!("{mime_type} data")
        };
        return Err(AcpError::UnsupportedPrompt(kind));
    }
    if !accepts.image {
        return Err(AcpError::CapabilityMissing("images in a prompt"));
    }
    Ok(ContentBlock::Image {
        data: payload.to_string(),
        mime_type,
    })
}

#[async_trait]
impl SupportsAgentRun for AcpAgent {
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
        let resume = session
            .as_ref()
            .and_then(|s| s.service_session_id().map(str::to_string));
        let state = session.as_ref().map(|s| s.state.clone());
        let mut rx = self.start(&messages, resume, state, options);
        let mut updates = Vec::new();
        while let Some(update) = rx.recv().await {
            updates.push(update?);
        }
        let mut response = AgentResponse::from_updates(updates);
        if let Some(name) = &self.inner.name {
            for m in &mut response.messages {
                m.author_name.get_or_insert_with(|| name.clone());
            }
        }
        if let (Some(session), Some(id)) = (session, response.conversation_id.as_deref()) {
            session.set_service_session_id(id);
        }
        Ok(response)
    }

    /// Streams the agent's messages and thoughts; the final update carries
    /// the finish reason, usage, the ACP session id (as `conversation_id`,
    /// to resume with) and the run record (see [`record_keys`]).
    async fn run_stream(
        &self,
        messages: Vec<Message>,
        session: Option<AgentSession>,
        options: Option<AgentRunOptions>,
    ) -> Result<AgentRunStream> {
        let resume = session
            .as_ref()
            .and_then(|s| s.service_session_id().map(str::to_string));
        let state = session.as_ref().map(|s| s.state.clone());
        let mut rx = self.start(&messages, resume, state, options.unwrap_or_default());
        let author = self.inner.name.clone();
        Ok(futures::stream::poll_fn(move |cx| rx.poll_recv(cx))
            .map(move |item| {
                item.map(|mut update| {
                    if update.author_name.is_none() && !update.contents.is_empty() {
                        update.author_name = author.clone();
                    }
                    update
                })
            })
            .boxed())
    }

    fn id(&self) -> &str {
        &self.inner.id
    }

    fn name(&self) -> Option<&str> {
        self.inner.name.as_deref()
    }

    fn description(&self) -> Option<&str> {
        self.inner.description.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_framework_core::types::{FunctionCallContent, UriContent};

    fn takes_images() -> PromptCapabilities {
        serde_json::from_value(json!({"image": true})).unwrap()
    }

    #[test]
    fn a_prompt_carries_images_and_links_after_its_text() {
        let message = Message::with_contents(
            Role::user(),
            vec![
                Content::text("compare these"),
                Content::Data(DataContent::from_bytes(b"png", "image/png")),
                Content::Uri(UriContent {
                    uri: "file:///work/spec.md".into(),
                    media_type: "text/markdown".into(),
                }),
            ],
        );
        let blocks = prompt_blocks(&[message], &takes_images()).unwrap();
        assert_eq!(blocks.len(), 3, "{blocks:?}");
        assert_eq!(blocks[0], ContentBlock::text("compare these"));
        assert!(
            matches!(&blocks[1], ContentBlock::Image { mime_type, data } if mime_type == "image/png" && data == "cG5n"),
            "{blocks:?}"
        );
        assert!(
            matches!(&blocks[2], ContentBlock::ResourceLink { uri, name, mime_type }
                if uri == "file:///work/spec.md" && name == "spec.md"
                    && mime_type.as_deref() == Some("text/markdown")),
            "{blocks:?}"
        );
    }

    #[test]
    fn what_cannot_be_sent_is_refused_not_dropped() {
        let image = Message::with_contents(
            Role::user(),
            vec![Content::Data(DataContent::from_bytes(b"png", "image/png"))],
        );
        let refused = prompt_blocks(&[image], &PromptCapabilities::default()).unwrap_err();
        assert!(
            matches!(refused, AcpError::CapabilityMissing(_)),
            "{refused}"
        );

        let pdf = Message::with_contents(
            Role::user(),
            vec![Content::Data(DataContent::from_bytes(
                b"%PDF",
                "application/pdf",
            ))],
        );
        let refused = prompt_blocks(&[pdf], &takes_images()).unwrap_err();
        assert!(
            matches!(&refused, AcpError::UnsupportedPrompt(kind) if kind.contains("application/pdf")),
            "{refused}"
        );

        let call = Message::with_contents(
            Role::assistant(),
            vec![Content::FunctionCall(FunctionCallContent::new(
                "c1", "lookup", None,
            ))],
        );
        let refused = prompt_blocks(&[Message::user("go on"), call], &takes_images()).unwrap_err();
        assert!(
            matches!(refused, AcpError::UnsupportedPrompt(_)),
            "{refused}"
        );
    }
}
