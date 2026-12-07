//! Conversion between native MCP values and Agent Framework run values.
//!
//! Port of upstream's `_conversion.py` (`mcp_to_run` / `mcp_from_run`).

use std::collections::HashSet;

use agent_framework_core::agent::AgentRunOptions;
use agent_framework_core::error::{Error, Result};
use agent_framework_core::types::{AgentResponse, Content, Message, Role};
use agent_framework_mcp::{error_codes, ContentBlock, RpcError};
use base64::Engine as _;
use serde_json::{json, Map, Value};

use crate::options::chat_options_from_arguments;

/// The fallback resource URI for binary output that is neither image nor
/// audio (upstream's `af://binary`).
pub const BINARY_RESOURCE_URI: &str = "af://binary";

const USER_INPUT_MESSAGE: &str =
    "The agent requires external input. MCP tool result conversion does not \
     manage human-in-the-loop continuation; handle it in the application contract.";

/// Agent Framework run arguments converted from MCP tool arguments: the
/// Rust counterpart of upstream's `AgentRunArgs`.
#[derive(Debug, Clone, Default)]
pub struct McpRunArgs {
    /// One user message holding the selected string argument.
    pub messages: Vec<Message>,
    /// Per-run options: chat options copied from the selected
    /// chat-option arguments, and nothing else.
    pub options: AgentRunOptions,
    /// The complete MCP arguments, as received (upstream keeps them as the
    /// message's `raw_representation`, which the Rust `Message` has no field
    /// for). App-owned parameters are read from here.
    pub arguments: Map<String, Value>,
}

/// Convert native MCP tool arguments into Agent Framework run arguments.
///
/// The application owns the MCP tool schema and chooses which string
/// argument carries the user request (`argument_name`, upstream's default is
/// `"task"`). Only the names in `chat_option_arguments` that are present are
/// copied into the run's chat options (see
/// [`chat_options_from_arguments`]); other arguments stay in
/// [`McpRunArgs::arguments`] and are not forwarded to the model client.
///
/// This does not validate `arguments` against any schema; validate them
/// first (as [`AgentMcpTool::call_tool`](crate::AgentMcpTool::call_tool)
/// does).
///
/// # Errors
///
/// An `INVALID_PARAMS` [`RpcError`] when the selected argument is missing or
/// is not a string.
pub fn mcp_to_run<I, S>(
    arguments: Option<&Map<String, Value>>,
    argument_name: &str,
    chat_option_arguments: I,
) -> std::result::Result<McpRunArgs, RpcError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let Some(message_value) = arguments.and_then(|a| a.get(argument_name)) else {
        return Err(RpcError::new(
            error_codes::INVALID_PARAMS,
            format!("MCP tool arguments must include a '{argument_name}' string."),
        ));
    };
    let Some(text) = message_value.as_str() else {
        return Err(RpcError::new(
            error_codes::INVALID_PARAMS,
            format!("MCP tool argument '{argument_name}' must be a string."),
        ));
    };
    let arguments = arguments.cloned().unwrap_or_default();
    let selected: Map<String, Value> = chat_option_arguments
        .into_iter()
        .filter_map(|name| {
            let name = name.as_ref();
            arguments
                .get(name)
                .map(|value| (name.to_string(), value.clone()))
        })
        .collect();
    let mut options = AgentRunOptions::new();
    if !selected.is_empty() {
        options = options.with_chat_options(chat_options_from_arguments(&selected));
    }
    Ok(McpRunArgs {
        messages: vec![Message::user(text)],
        options,
        arguments,
    })
}

/// Convert an [`AgentResponse`] into native MCP content blocks.
///
/// Messages are flattened in order; user-role messages are omitted. Text
/// becomes a text block (empty text is kept), URI content a `resource_link`
/// named after the URI's last path segment, and inline data an `image`,
/// `audio` or embedded `resource` block (`af://binary`). Every other content
/// type is omitted with a `tracing` warning: `CallToolResult.content` has no
/// block for function calls, results, reasoning and the like.
///
/// Expects current-run output, not replayed conversation history.
///
/// # Errors
///
/// [`Error::Content`] when the output requires user input — a function
/// approval request, an OAuth consent request, a pending computer-use call,
/// or a function call with no result in the same output (a declaration-only
/// tool's call, which the caller must execute) — in any message, whatever its
/// role, and even when text is present too. Also when data content is not a
/// valid base64 `data:` URI.
pub fn mcp_from_run(response: &AgentResponse) -> Result<Vec<ContentBlock>> {
    mcp_from_messages(&response.messages)
}

/// Convert a single [`Message`] into native MCP content blocks; see
/// [`mcp_from_run`].
pub fn mcp_from_message(message: &Message) -> Result<Vec<ContentBlock>> {
    mcp_from_messages(std::slice::from_ref(message))
}

/// Convert messages (one run's output) into native MCP content blocks; see
/// [`mcp_from_run`].
pub fn mcp_from_messages(messages: &[Message]) -> Result<Vec<ContentBlock>> {
    if requires_user_input(messages) {
        return Err(Error::Content(USER_INPUT_MESSAGE.to_string()));
    }
    let user = Role::user();
    let mut blocks = Vec::new();
    for message in messages.iter().filter(|m| m.role != user) {
        for content in &message.contents {
            match content {
                Content::Text(text) => blocks.push(ContentBlock::Text(text.text.clone())),
                Content::Uri(uri) => {
                    let last = uri.uri.rsplit('/').next().unwrap_or_default();
                    let name = if last.is_empty() { &uri.uri } else { last };
                    blocks.push(ContentBlock::ResourceLink {
                        uri: uri.uri.clone(),
                        mime_type: (!uri.media_type.is_empty()).then(|| uri.media_type.clone()),
                        name: Some(name.to_string()),
                    });
                }
                Content::Data(data) => {
                    blocks.push(data_block(&data.uri, data.media_type.as_deref())?);
                }
                other => {
                    tracing::warn!(
                        content_type = %content_type(other),
                        "Agent Framework content type is not supported in MCP tool results and was omitted."
                    );
                }
            }
        }
    }
    Ok(blocks)
}

/// Whether any message carries content that needs the caller's input.
fn requires_user_input(messages: &[Message]) -> bool {
    let contents = || messages.iter().flat_map(|m| m.contents.iter());
    let answered: HashSet<&str> = contents()
        .filter_map(|c| match c {
            Content::FunctionResult(r) => Some(r.call_id.as_str()),
            _ => None,
        })
        .collect();
    contents().any(|c| match c {
        Content::FunctionApprovalRequest(_) | Content::OauthConsentRequest(_) => true,
        Content::ComputerToolCall(call) => call.user_input_request,
        Content::FunctionCall(call) => !answered.contains(call.call_id.as_str()),
        _ => false,
    })
}

fn data_block(uri: &str, media_type: Option<&str>) -> Result<ContentBlock> {
    let invalid_uri =
        || Error::Content("Agent Framework data content must contain a base64 data URI.".into());
    let (prefix, encoded) = uri.split_once(',').ok_or_else(invalid_uri)?;
    if !prefix.starts_with("data:") || !prefix.contains(";base64") {
        return Err(invalid_uri());
    }
    base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .map_err(|_| {
            Error::Content("Agent Framework data content contains invalid base64 data.".into())
        })?;
    // Rust's `DataContent::media_type` is optional; fall back to the URI's.
    let media_type = media_type
        .filter(|m| !m.is_empty())
        .map(str::to_string)
        .or_else(|| {
            let declared = prefix["data:".len()..]
                .split(';')
                .next()
                .unwrap_or_default();
            (!declared.is_empty()).then(|| declared.to_string())
        });
    Ok(match media_type {
        Some(m) if m.starts_with("image/") => ContentBlock::Image {
            data: encoded.to_string(),
            mime_type: m,
        },
        Some(m) if m.starts_with("audio/") => ContentBlock::Audio {
            data: encoded.to_string(),
            mime_type: m,
        },
        other => {
            let mut resource = json!({ "uri": BINARY_RESOURCE_URI, "blob": encoded });
            if let Some(m) = other {
                resource["mimeType"] = Value::String(m);
            }
            ContentBlock::Resource(resource)
        }
    })
}

/// The content's `type` tag, for logs.
fn content_type(content: &Content) -> String {
    serde_json::to_value(content)
        .ok()
        .and_then(|v| v.get("type").and_then(Value::as_str).map(str::to_string))
        .unwrap_or_else(|| "unknown".to_string())
}
