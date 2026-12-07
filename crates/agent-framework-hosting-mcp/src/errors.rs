//! Client-safe MCP tool errors and error results.
//!
//! Port of upstream's `_errors.py`.

use agent_framework_core::error::Error;
use agent_framework_mcp::{error_codes, CallToolResult, ContentBlock, RpcError};

/// Why [`AgentMcpTool::call_tool`](crate::AgentMcpTool::call_tool) or
/// [`WorkflowMcpTool::call_tool`](crate::WorkflowMcpTool::call_tool) did not
/// produce a tool result.
///
/// Failures *while running* the target (target resolution, the run, the
/// session store, result conversion) are not errors here: they become a
/// `CallToolResult` with `is_error: true` and a generic message, as upstream.
#[derive(Debug, Clone, thiserror::Error)]
pub enum McpToolError {
    /// A JSON-RPC protocol error to send to the client as the response's
    /// `error`: an unknown tool name or invalid arguments (`INVALID_PARAMS`).
    /// Its message never contains argument values.
    #[error(transparent)]
    Protocol(#[from] RpcError),
    /// The application passed an empty (or whitespace-only) `session_owner`.
    /// A server bug, not a client error (upstream raises `ValueError`).
    #[error("session_owner must be a non-empty string when set.")]
    InvalidOwner,
}

impl McpToolError {
    /// The JSON-RPC error to answer the client with: a protocol error as is,
    /// and an invalid owner as a generic `INTERNAL_ERROR` (the cause is the
    /// server's, and is not the client's business).
    pub fn to_rpc_error(&self) -> RpcError {
        match self {
            McpToolError::Protocol(e) => e.clone(),
            McpToolError::InvalidOwner => {
                RpcError::new(error_codes::INTERNAL_ERROR, "Internal error")
            }
        }
    }
}

/// One step of a JSON path: an object key or an array index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PathSegment<'a> {
    /// An object property name.
    Key(&'a str),
    /// An array index.
    Index(usize),
}

/// Format a validation location as a JSON path (`$.a[0].b`) without input
/// values.
pub fn json_path<'a>(location: impl IntoIterator<Item = PathSegment<'a>>) -> String {
    let mut out = String::from("$");
    for segment in location {
        match segment {
            PathSegment::Key(key) => {
                out.push('.');
                out.push_str(key);
            }
            PathSegment::Index(index) => {
                out.push('[');
                out.push_str(&index.to_string());
                out.push(']');
            }
        }
    }
    out
}

/// An MCP tool result that reports an execution failure to the client:
/// `is_error: true` and one text block.
pub fn tool_error_result(text: impl Into<String>) -> CallToolResult {
    CallToolResult {
        content: vec![ContentBlock::Text(text.into())],
        is_error: true,
        structured_content: None,
        meta: None,
    }
}

/// Log an unexpected tool failure and return a generic result for the
/// client.
///
/// Error text can contain provider error bodies, endpoints, deployment names
/// or file paths, so it goes only to the application log, and only when
/// `log_details` is set (upstream gates it on the sensitive-data setting).
/// The error's kind is always logged.
pub(crate) fn tool_execution_error(
    tool_name: &str,
    error: &Error,
    log_details: bool,
) -> CallToolResult {
    let error_type = error_type(error);
    if log_details {
        tracing::error!(
            tool = %tool_name,
            error_type = %error_type,
            error = %error,
            "MCP tool failed."
        );
    } else {
        tracing::error!(tool = %tool_name, error_type = %error_type, "MCP tool failed.");
    }
    tool_error_result(format!("Error executing tool {tool_name}"))
}

/// The error's variant name (`Service`, `Configuration`, ...), which carries
/// no payload text.
pub(crate) fn error_type(error: &Error) -> String {
    let debug = format!("{error:?}");
    debug
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .next()
        .unwrap_or_default()
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_path_formats_keys_and_indexes() {
        assert_eq!(json_path([]), "$");
        assert_eq!(
            json_path([
                PathSegment::Key("metadata"),
                PathSegment::Key("tags"),
                PathSegment::Index(0)
            ]),
            "$.metadata.tags[0]"
        );
    }

    #[test]
    fn error_type_is_the_variant_name() {
        assert_eq!(error_type(&Error::service("secret")), "Service");
        assert_eq!(
            error_type(&Error::Configuration("secret".into())),
            "Configuration"
        );
    }
}
