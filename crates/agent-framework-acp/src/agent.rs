//! [`AcpAgent`]: an ACP agent as a framework [`SupportsAgentRun`] agent.

use std::path::PathBuf;
use std::sync::Arc;

use agent_framework_core::agent::{AgentRunOptions, AgentRunStream, SupportsAgentRun};
use agent_framework_core::error::Result;
use agent_framework_core::session::AgentSession;
use agent_framework_core::types::{
    AgentResponse, AgentResponseUpdate, Content, FinishReason, Message, Role, TextReasoningContent,
    UsageContent, UsageDetails,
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
use crate::schema::{ContentBlock, McpServer, SessionUpdate, StopReason};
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

/// Runs a prompt through an ACP agent such as Codex or Claude Code.
///
/// Each run starts the agent through the configured
/// [`ExecutionBoundary`], opens a session (resuming the framework
/// session's ACP session when it has one, by `session/resume` or
/// `session/load`), selects the exact model asked for, streams the turn,
/// and shuts the agent down — closing the session, draining its last
/// events and stopping every process it started — whether the run
/// succeeds, fails or is dropped.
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
        options: AgentRunOptions,
    ) -> mpsc::UnboundedReceiver<Result<AgentResponseUpdate>> {
        let (tx, rx) = mpsc::unbounded_channel();
        let agent = self.clone();
        let prompt = format_prompt(messages);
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
            // The run lives as long as its receiver; when the caller drops
            // it, the drive future is dropped (cancelling the turn) and the
            // shutdown below still runs.
            let closed = tx.clone();
            let driven = tokio::select! {
                result = agent.drive(&client, prompt, resume, model, &tx) => Some(result),
                () = closed.closed() => None,
            };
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
            Some(id) => {
                tracing::warn!(
                    target: "agent_framework::acp",
                    session = %id,
                    "the agent can neither resume nor load sessions; starting a new one"
                );
                client.new_session(config).await
            }
            None => client.new_session(config).await,
        }
    }

    async fn drive(
        &self,
        client: &AcpClient,
        prompt: String,
        resume: Option<String>,
        model: Option<String>,
        tx: &mpsc::UnboundedSender<Result<AgentResponseUpdate>>,
    ) -> std::result::Result<AgentResponseUpdate, AcpError> {
        let session = self.open(client, resume, model).await?;
        let mut turn = session.prompt(vec![ContentBlock::text(prompt)]).await?;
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

/// The prompt for a run: a lone user message's text, otherwise each
/// message on its own paragraph under its role.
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
        let mut rx = self.start(&messages, resume, options);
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
        let mut rx = self.start(&messages, resume, options.unwrap_or_default());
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
