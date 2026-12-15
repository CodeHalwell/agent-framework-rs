//! The Agent Client Protocol's wire types, as far as a client needs them.
//!
//! Version 1 of the protocol, read leniently: unknown fields are ignored,
//! unknown enum values are kept as `Other`, and an update this module does
//! not know is passed through as [`SessionUpdate::Other`], so a newer agent
//! never breaks an older host.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

/// The protocol version this client speaks.
pub const PROTOCOL_VERSION: u16 = 1;

/// JSON-RPC error codes the protocol gives meaning to.
pub mod error_codes {
    /// The agent needs the user to sign in before it can do this.
    pub const AUTH_REQUIRED: i64 = -32000;
    /// A resource (a file, a session) does not exist.
    pub const RESOURCE_NOT_FOUND: i64 = -32002;
    /// The request was cancelled (`$/cancel_request`).
    pub const REQUEST_CANCELLED: i64 = -32800;
    /// The method is not implemented by the receiver.
    pub const METHOD_NOT_FOUND: i64 = -32601;
    /// The parameters were not valid for the method.
    pub const INVALID_PARAMS: i64 = -32602;
    /// The receiver failed while handling the request.
    pub const INTERNAL_ERROR: i64 = -32603;
}

/// A name and version, for the client or the agent.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Implementation {
    /// The programmatic name.
    #[serde(default)]
    pub name: String,
    /// A display name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// The version.
    #[serde(default)]
    pub version: String,
}

/// What this client offers the agent.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClientCapabilities {
    /// File access through the client.
    #[serde(default)]
    pub fs: FileSystemCapability,
    /// Terminals run by the client. This client runs none.
    #[serde(default)]
    pub terminal: bool,
}

/// Which file methods the client answers.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FileSystemCapability {
    /// `fs/read_text_file`.
    #[serde(default)]
    pub read_text_file: bool,
    /// `fs/write_text_file`.
    #[serde(default)]
    pub write_text_file: bool,
}

/// What the agent offers, from its `initialize` response.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentCapabilities {
    /// `session/load` is available.
    #[serde(default)]
    pub load_session: bool,
    /// Which content the prompt may carry.
    #[serde(default)]
    pub prompt_capabilities: PromptCapabilities,
    /// Which MCP transports the agent can connect to.
    #[serde(default)]
    pub mcp_capabilities: McpCapabilities,
    /// Optional session methods (`close`, `resume`, `list`), each present
    /// as an object when supported.
    #[serde(default)]
    pub session_capabilities: SessionCapabilities,
}

impl AgentCapabilities {
    /// `session/close` is available.
    pub fn supports_close(&self) -> bool {
        self.session_capabilities.close.is_some()
    }

    /// `session/resume` is available.
    pub fn supports_resume(&self) -> bool {
        self.session_capabilities.resume.is_some()
    }
}

/// Prompt content beyond text and resource links.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PromptCapabilities {
    /// Images.
    #[serde(default)]
    pub image: bool,
    /// Audio.
    #[serde(default)]
    pub audio: bool,
    /// Embedded resources.
    #[serde(default)]
    pub embedded_context: bool,
}

/// MCP transports beyond stdio.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpCapabilities {
    /// Streamable HTTP servers.
    #[serde(default)]
    pub http: bool,
    /// SSE servers.
    #[serde(default)]
    pub sse: bool,
}

/// Optional session methods. Each is an object when supported.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionCapabilities {
    /// `session/close`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub close: Option<Value>,
    /// `session/resume`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resume: Option<Value>,
    /// `session/list`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub list: Option<Value>,
}

/// A way to sign in that the agent offers.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AuthMethod {
    /// The id to pass to `authenticate` (`methodId` in later revisions).
    #[serde(default, alias = "methodId")]
    pub id: String,
    /// A display name.
    #[serde(default)]
    pub name: String,
    /// A description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// The method's type (`agent`, `terminal`, ...), when given.
    #[serde(default, rename = "type", skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
}

/// The agent's answer to `initialize`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InitializeResponse {
    /// The version the agent will speak.
    #[serde(default)]
    pub protocol_version: u16,
    /// What the agent offers.
    #[serde(default)]
    pub agent_capabilities: AgentCapabilities,
    /// Ways to sign in.
    #[serde(default)]
    pub auth_methods: Vec<AuthMethod>,
    /// The agent's name and version.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_info: Option<Implementation>,
}

/// An MCP server for the agent to connect to in a session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum McpServer {
    /// A server the agent starts as a subprocess.
    Stdio {
        /// The server's name.
        name: String,
        /// The executable.
        command: PathBuf,
        /// Its arguments.
        args: Vec<String>,
        /// Its environment.
        env: Vec<(String, String)>,
    },
    /// A streamable HTTP server (needs [`McpCapabilities::http`]).
    Http {
        /// The server's name.
        name: String,
        /// Its URL.
        url: String,
        /// Headers to send.
        headers: Vec<(String, String)>,
    },
}

impl McpServer {
    /// The server as the protocol spells it.
    pub fn to_wire(&self) -> Value {
        let pairs = |items: &[(String, String)]| -> Value {
            items
                .iter()
                .map(|(name, value)| json!({"name": name, "value": value}))
                .collect()
        };
        match self {
            McpServer::Stdio {
                name,
                command,
                args,
                env,
            } => json!({
                "name": name,
                "command": command.display().to_string(),
                "args": args,
                "env": pairs(env),
            }),
            McpServer::Http { name, url, headers } => json!({
                "type": "http",
                "name": name,
                "url": url,
                "headers": pairs(headers),
            }),
        }
    }
}

/// A mode the agent can operate in.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionMode {
    /// The mode's id.
    #[serde(default)]
    pub id: String,
    /// A display name.
    #[serde(default)]
    pub name: String,
    /// A description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// The session's modes (`modes` in a session setup response).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionModeState {
    /// The mode in effect.
    #[serde(default)]
    pub current_mode_id: String,
    /// The modes on offer.
    #[serde(default)]
    pub available_modes: Vec<SessionMode>,
}

/// A model in the legacy `models` field, which agents that predate session
/// config options still send.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LegacyModelInfo {
    /// The model's id.
    #[serde(default)]
    pub model_id: String,
    /// A display name.
    #[serde(default)]
    pub name: String,
    /// A description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// The legacy `models` field of a session setup response.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LegacyModelState {
    /// The model in effect.
    #[serde(default)]
    pub current_model_id: String,
    /// The models on offer.
    #[serde(default)]
    pub available_models: Vec<LegacyModelInfo>,
}

/// One value of a select config option.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfigValue {
    /// The value to send.
    pub value: String,
    /// A display name.
    #[serde(default)]
    pub name: String,
    /// A description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// A session config option (`configOptions`), the protocol's way of
/// offering model, mode and other choices.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionConfigOption {
    /// The option's id, sent back as `configId`.
    #[serde(default)]
    pub id: String,
    /// A display name.
    #[serde(default)]
    pub name: String,
    /// A description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// What the option is about (`model`, `mode`, `model_config`, ...).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
    /// `select`, `boolean`, ...
    #[serde(default, rename = "type")]
    pub kind: String,
    /// The value in effect.
    #[serde(default)]
    pub current_value: Value,
    /// For a select, its values, flat or in groups.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub options: Vec<Value>,
}

impl SessionConfigOption {
    /// Whether this option chooses the model: category `model`, or, for
    /// agents that predate categories, an id of `model` or `models`.
    pub fn is_model(&self) -> bool {
        match self.category.as_deref() {
            Some(category) => category == "model",
            None => matches!(self.id.as_str(), "model" | "models"),
        }
    }

    /// Whether this option chooses the mode.
    pub fn is_mode(&self) -> bool {
        match self.category.as_deref() {
            Some(category) => category == "mode",
            None => self.id == "mode",
        }
    }

    /// The current value as a string, for a select.
    pub fn current(&self) -> Option<&str> {
        self.current_value.as_str()
    }

    /// A select's values, with groups flattened.
    pub fn values(&self) -> Vec<ConfigValue> {
        fn walk(items: &[Value], out: &mut Vec<ConfigValue>) {
            for item in items {
                if let Some(group) = item.get("options").and_then(Value::as_array) {
                    walk(group, out);
                } else if let Ok(value) = serde_json::from_value::<ConfigValue>(item.clone()) {
                    out.push(value);
                }
            }
        }
        let mut out = Vec::new();
        walk(&self.options, &mut out);
        out
    }
}

/// The setup half of `session/new`, `session/load` and `session/resume`
/// responses.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionSetup {
    /// The session id (`session/new` only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// Modes, in the shape that predates config options.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modes: Option<SessionModeState>,
    /// Models, in the shape that predates config options.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub models: Option<LegacyModelState>,
    /// Config options.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config_options: Option<Vec<SessionConfigOption>>,
}

/// A piece of content in a prompt or a message chunk.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentBlock {
    /// Text.
    Text {
        /// The text.
        text: String,
    },
    /// An image (needs [`PromptCapabilities::image`] in a prompt).
    #[serde(rename_all = "camelCase")]
    Image {
        /// Base64 data.
        data: String,
        /// The MIME type.
        mime_type: String,
    },
    /// A link to a resource the agent can read.
    #[serde(rename_all = "camelCase")]
    ResourceLink {
        /// The resource's URI.
        uri: String,
        /// Its name.
        name: String,
        /// Its MIME type.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mime_type: Option<String>,
    },
    /// An embedded resource (needs [`PromptCapabilities::embedded_context`]).
    Resource {
        /// The resource: `uri` with `text` or `blob`.
        resource: Value,
    },
    /// Content of a kind this client does not know.
    #[serde(other)]
    Unknown,
}

impl ContentBlock {
    /// A text block.
    pub fn text(text: impl Into<String>) -> Self {
        ContentBlock::Text { text: text.into() }
    }

    /// The text, for a text block.
    pub fn as_text(&self) -> Option<&str> {
        match self {
            ContentBlock::Text { text } => Some(text),
            _ => None,
        }
    }
}

/// What a tool call does, for presentation and policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolKind {
    /// Reads files or data.
    Read,
    /// Edits files.
    Edit,
    /// Deletes files.
    Delete,
    /// Moves or renames files.
    Move,
    /// Searches.
    Search,
    /// Runs a command.
    Execute,
    /// Internal reasoning.
    Think,
    /// Fetches from the network.
    Fetch,
    /// Switches the session mode.
    SwitchMode,
    /// Anything else.
    #[serde(other)]
    Other,
}

/// Where a tool call stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolCallStatus {
    /// Not started; possibly awaiting approval.
    Pending,
    /// Running.
    InProgress,
    /// Finished successfully.
    Completed,
    /// Finished with an error.
    Failed,
    /// A status this client does not know.
    #[serde(other)]
    Unknown,
}

impl ToolCallStatus {
    /// Completed or failed: the call has run and must not run again.
    pub fn is_terminal(self) -> bool {
        matches!(self, ToolCallStatus::Completed | ToolCallStatus::Failed)
    }
}

/// A file a tool call touches.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallLocation {
    /// The path.
    #[serde(default)]
    pub path: PathBuf,
    /// The line, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line: Option<u32>,
}

/// A tool call's fields. `tool_call` updates carry most of them;
/// `tool_call_update` updates and permission requests carry only what
/// changed, so every field but the id is optional.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolCallFields {
    /// The call's id, stable for the session.
    #[serde(default)]
    pub tool_call_id: String,
    /// The tool's name (protocol revisions that carry it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// A display title for this invocation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// What the call does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<ToolKind>,
    /// Where it stands.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<ToolCallStatus>,
    /// Output to show (content, diffs, terminals), as sent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<Vec<Value>>,
    /// Files it touches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub locations: Option<Vec<ToolCallLocation>>,
    /// The arguments, as the agent sent them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_input: Option<Value>,
    /// The raw result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_output: Option<Value>,
    /// Agent-specific metadata.
    #[serde(default, rename = "_meta", skip_serializing_if = "Option::is_none")]
    pub meta: Option<Value>,
}

impl ToolCallFields {
    /// The tool's name: the `name` field, else a `toolName` an agent put
    /// in its `_meta` (Claude Code does).
    pub fn tool_name(&self) -> Option<String> {
        if let Some(name) = &self.name {
            return Some(name.clone());
        }
        let meta = self.meta.as_ref()?.as_object()?;
        meta.get("toolName")
            .or_else(|| meta.values().find_map(|v| v.get("toolName")))
            .and_then(Value::as_str)
            .map(str::to_string)
    }
}

/// One step of the agent's plan.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanEntry {
    /// What the step is.
    #[serde(default)]
    pub content: String,
    /// `high`, `medium` or `low`.
    #[serde(default)]
    pub priority: String,
    /// `pending`, `in_progress` or `completed`.
    #[serde(default)]
    pub status: String,
}

/// A `session/update` notification's payload.
#[derive(Debug, Clone, PartialEq)]
pub enum SessionUpdate {
    /// Part of a user message (sent when history is replayed).
    UserMessageChunk {
        /// The content.
        content: ContentBlock,
        /// The message it belongs to, when the agent says.
        message_id: Option<String>,
    },
    /// Part of the agent's reply.
    AgentMessageChunk {
        /// The content.
        content: ContentBlock,
        /// The message it belongs to, when the agent says.
        message_id: Option<String>,
    },
    /// Part of the agent's reasoning.
    AgentThoughtChunk {
        /// The content.
        content: ContentBlock,
        /// The message it belongs to, when the agent says.
        message_id: Option<String>,
    },
    /// A new tool call.
    ToolCall(ToolCallFields),
    /// A change to an existing tool call.
    ToolCallUpdate(ToolCallFields),
    /// The agent's plan, replacing any earlier one.
    Plan {
        /// The steps.
        entries: Vec<PlanEntry>,
    },
    /// The mode in effect changed.
    CurrentModeUpdate {
        /// The new mode.
        current_mode_id: String,
    },
    /// The config options changed; the full set, as now in effect.
    ConfigOptionUpdate {
        /// The options.
        config_options: Vec<SessionConfigOption>,
    },
    /// Any other update, kept as sent.
    Other {
        /// Its `sessionUpdate` discriminator.
        kind: String,
        /// The whole update.
        raw: Value,
    },
}

impl SessionUpdate {
    /// Read an `update` object. Never fails: anything unrecognised, or
    /// recognised but malformed, becomes [`SessionUpdate::Other`].
    pub fn from_value(raw: Value) -> Self {
        let kind = raw
            .get("sessionUpdate")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let field = |name: &str| raw.get(name).cloned().unwrap_or(Value::Null);
        let chunk = || -> Option<(ContentBlock, Option<String>)> {
            let content = serde_json::from_value(field("content")).ok()?;
            let message_id = raw
                .get("messageId")
                .and_then(Value::as_str)
                .map(str::to_string);
            Some((content, message_id))
        };
        let parsed = match kind.as_str() {
            "user_message_chunk" => {
                chunk().map(|(content, message_id)| SessionUpdate::UserMessageChunk {
                    content,
                    message_id,
                })
            }
            "agent_message_chunk" => {
                chunk().map(|(content, message_id)| SessionUpdate::AgentMessageChunk {
                    content,
                    message_id,
                })
            }
            "agent_thought_chunk" => {
                chunk().map(|(content, message_id)| SessionUpdate::AgentThoughtChunk {
                    content,
                    message_id,
                })
            }
            "tool_call" => serde_json::from_value(raw.clone())
                .ok()
                .map(SessionUpdate::ToolCall),
            "tool_call_update" => serde_json::from_value(raw.clone())
                .ok()
                .map(SessionUpdate::ToolCallUpdate),
            "plan" => serde_json::from_value(field("entries"))
                .ok()
                .map(|entries| SessionUpdate::Plan { entries }),
            "current_mode_update" => raw.get("currentModeId").and_then(Value::as_str).map(|id| {
                SessionUpdate::CurrentModeUpdate {
                    current_mode_id: id.to_string(),
                }
            }),
            "config_option_update" => serde_json::from_value(field("configOptions"))
                .ok()
                .map(|config_options| SessionUpdate::ConfigOptionUpdate { config_options }),
            _ => None,
        };
        parsed.unwrap_or(SessionUpdate::Other { kind, raw })
    }

    /// The tool call this update is about, if any.
    pub fn tool_call(&self) -> Option<&ToolCallFields> {
        match self {
            SessionUpdate::ToolCall(fields) | SessionUpdate::ToolCallUpdate(fields) => Some(fields),
            _ => None,
        }
    }
}

/// Why a prompt turn ended.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(from = "String", into = "String")]
pub enum StopReason {
    /// The agent finished.
    EndTurn,
    /// The model's token limit was reached.
    MaxTokens,
    /// The agent's limit on model requests in one turn was reached.
    MaxTurnRequests,
    /// The model refused.
    Refusal,
    /// The client cancelled the turn.
    Cancelled,
    /// A reason this client does not know.
    Other(String),
}

impl From<String> for StopReason {
    fn from(value: String) -> Self {
        match value.as_str() {
            "end_turn" => StopReason::EndTurn,
            "max_tokens" => StopReason::MaxTokens,
            "max_turn_requests" => StopReason::MaxTurnRequests,
            "refusal" => StopReason::Refusal,
            "cancelled" => StopReason::Cancelled,
            _ => StopReason::Other(value),
        }
    }
}

impl From<StopReason> for String {
    fn from(value: StopReason) -> Self {
        value.as_str().to_string()
    }
}

impl StopReason {
    /// The wire spelling.
    pub fn as_str(&self) -> &str {
        match self {
            StopReason::EndTurn => "end_turn",
            StopReason::MaxTokens => "max_tokens",
            StopReason::MaxTurnRequests => "max_turn_requests",
            StopReason::Refusal => "refusal",
            StopReason::Cancelled => "cancelled",
            StopReason::Other(other) => other,
        }
    }
}

/// What a permission option grants or refuses, and for how long.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionOptionKind {
    /// Allow this call.
    AllowOnce,
    /// Allow this call and others like it.
    AllowAlways,
    /// Refuse this call.
    RejectOnce,
    /// Refuse this call and others like it.
    RejectAlways,
    /// A kind this client does not know.
    #[serde(other)]
    Other,
}

/// One answer the agent offers to a permission request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PermissionOption {
    /// The id to answer with.
    pub option_id: String,
    /// A display name.
    #[serde(default)]
    pub name: String,
    /// What it means.
    pub kind: PermissionOptionKind,
}

/// Build a `session/request_permission` response.
pub(crate) fn permission_outcome(option_id: Option<&str>) -> Value {
    match option_id {
        Some(id) => json!({"outcome": {"outcome": "selected", "optionId": id}}),
        None => json!({"outcome": {"outcome": "cancelled"}}),
    }
}

/// Merge `params` with `_meta`-free extras, for requests built from parts.
pub(crate) fn object(pairs: Vec<(&str, Value)>) -> Value {
    let mut map = Map::new();
    for (key, value) in pairs {
        if !value.is_null() {
            map.insert(key.to_string(), value);
        }
    }
    Value::Object(map)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_capabilities_leniently() {
        let init: InitializeResponse = serde_json::from_value(json!({
            "protocolVersion": 1,
            "agentCapabilities": {
                "loadSession": true,
                "sessionCapabilities": {"close": {}, "list": null},
                "somethingNew": {"x": 1}
            },
            "authMethods": [{"methodId": "chatgpt", "name": "ChatGPT"}],
        }))
        .unwrap();
        assert!(init.agent_capabilities.load_session);
        assert!(init.agent_capabilities.supports_close());
        assert!(!init.agent_capabilities.supports_resume());
        assert_eq!(init.auth_methods[0].id, "chatgpt");
    }

    #[test]
    fn flattens_grouped_select_values() {
        let option: SessionConfigOption = serde_json::from_value(json!({
            "id": "model", "name": "Model", "category": "model", "type": "select",
            "currentValue": "a",
            "options": [
                {"value": "a", "name": "A"},
                {"group": "more", "name": "More", "options": [{"value": "b", "name": "B"}]}
            ]
        }))
        .unwrap();
        assert!(option.is_model());
        let values: Vec<_> = option.values().into_iter().map(|v| v.value).collect();
        assert_eq!(values, ["a", "b"]);
    }

    #[test]
    fn unknown_updates_pass_through() {
        let raw = json!({"sessionUpdate": "usage_update", "used": 10});
        match SessionUpdate::from_value(raw.clone()) {
            SessionUpdate::Other { kind, raw: kept } => {
                assert_eq!(kind, "usage_update");
                assert_eq!(kept, raw);
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn tool_names_come_from_name_or_meta() {
        let fields: ToolCallFields = serde_json::from_value(json!({
            "toolCallId": "t1",
            "_meta": {"claudeCode": {"toolName": "Edit"}}
        }))
        .unwrap();
        assert_eq!(fields.tool_name().as_deref(), Some("Edit"));
        let named: ToolCallFields =
            serde_json::from_value(json!({"toolCallId": "t1", "name": "read_file"})).unwrap();
        assert_eq!(named.tool_name().as_deref(), Some("read_file"));
    }

    #[test]
    fn stop_reasons_round_trip() {
        for wire in ["end_turn", "cancelled", "something_new"] {
            let reason: StopReason = serde_json::from_value(json!(wire)).unwrap();
            assert_eq!(serde_json::to_value(&reason).unwrap(), json!(wire));
        }
    }
}
