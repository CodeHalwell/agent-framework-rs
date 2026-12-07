//! # agent-framework-hosting-mcp
//!
//! Expose an agent or a workflow **as an MCP tool**, from an MCP server the
//! application owns. This is the inverse of `agent-framework-mcp`, which is
//! an MCP *client*. Port of upstream's `agent-framework-hosting-mcp`
//! package.
//!
//! The crate deliberately owns no server lifecycle, routes, transport,
//! authentication, authorization, session-key policy or concurrency policy,
//! and picks no web framework. It provides two conversion functions and two
//! adapters, built on `agent-framework-mcp`'s protocol types:
//!
//! - [`mcp_to_run`] converts native MCP tool arguments into run arguments
//!   ([`McpRunArgs`]), copying only explicitly selected arguments into chat
//!   options.
//! - [`mcp_from_run`] / [`mcp_from_message`] convert an [`AgentResponse`] or
//!   a [`Message`] into MCP [`ContentBlock`]s.
//! - [`AgentMcpTool`] generates the native tool definition from an agent and
//!   keeps listing, argument validation, execution, result conversion and
//!   optional session persistence (feature `session-store`) aligned.
//! - [`WorkflowMcpTool`] does the same for a [`Workflow`], from its input
//!   schema.
//!
//! The application calls `list_tools()` from its `tools/list` handler and
//! `call_tool(..)` from its `tools/call` handler, serializing the results
//! with [`ListToolsResult`]'s `Serialize` and
//! [`CallToolResult::to_wire_json`]. A [`McpToolError`] becomes the JSON-RPC
//! response's `error` ([`McpToolError::to_rpc_error`]).
//!
//! ```no_run
//! use std::sync::Arc;
//! use agent_framework_core::agent::SupportsAgentRun;
//! use agent_framework_hosting_mcp::AgentMcpTool;
//! use serde_json::{json, Value};
//!
//! # async fn demo(agent: Arc<dyn SupportsAgentRun>, request: Value) -> agent_framework_core::Result<()> {
//! let tool = AgentMcpTool::builder(agent)
//!     .name("run_agent")
//!     .argument_description("The request for the hosted agent.")
//!     .parameter("audience", json!({"type": "string"}))
//!     .chat_option_parameter("temperature", json!({"type": "number", "minimum": 0}))
//!     .build()?;
//!
//! // tools/list
//! let listed = serde_json::to_value(tool.list_tools().await?)?;
//!
//! // tools/call
//! let params = &request["params"];
//! let response = match tool
//!     .call_tool(
//!         params["name"].as_str().unwrap_or_default(),
//!         params.get("arguments").and_then(Value::as_object),
//!         None,
//!     )
//!     .await
//! {
//!     Ok(result) => json!({"jsonrpc": "2.0", "id": request["id"], "result": result.to_wire_json()}),
//!     Err(e) => json!({"jsonrpc": "2.0", "id": request["id"], "error": e.to_rpc_error()}),
//! };
//! # let _ = (listed, response);
//! # Ok(())
//! # }
//! ```
//!
//! ## Failures
//!
//! Unknown tool names and schema-invalid arguments are JSON-RPC errors
//! (`INVALID_PARAMS`) naming the failing JSON path and schema keyword, never
//! the submitted value. Everything after validation — target resolution, the
//! session store, the run, result conversion — fails as a tool result with
//! `isError: true` and the fixed text `Error executing tool <name>`; the
//! error is logged on `tracing` (its kind always, its text only with
//! `log_error_details(true)`), never sent to the client.
//!
//! Output that needs the caller's input (approval requests, OAuth consent,
//! pending computer-use calls, declaration-only function calls) is refused
//! by [`mcp_from_run`], and so is an `isError` result from the adapters: a
//! tool result cannot carry a human-in-the-loop continuation. Likewise a
//! workflow run that stops with pending requests.
//!
//! MCP tool calls return one final result; agent output is not streamed as
//! partial content.
//!
//! [`AgentResponse`]: agent_framework_core::types::AgentResponse
//! [`Message`]: agent_framework_core::types::Message
//! [`Workflow`]: agent_framework_core::workflow::Workflow
//! [`ContentBlock`]: agent_framework_mcp::ContentBlock
//! [`ListToolsResult`]: agent_framework_mcp::ListToolsResult
//! [`CallToolResult::to_wire_json`]: agent_framework_mcp::CallToolResult::to_wire_json

#![cfg_attr(docsrs, feature(doc_cfg))]

mod agent_tool;
mod conversion;
mod errors;
mod options;
mod schema;
mod target;
mod workflow_tool;

#[cfg(feature = "session-store")]
pub use agent_tool::SESSION_OWNER_PARTITION;
pub use agent_tool::{AgentMcpTool, AgentMcpToolBuilder};
pub use conversion::{
    mcp_from_message, mcp_from_messages, mcp_from_run, mcp_to_run, McpRunArgs, BINARY_RESOURCE_URI,
};
pub use errors::{json_path, tool_error_result, McpToolError, PathSegment};
pub use options::chat_options_from_arguments;
pub use target::McpTarget;
pub use workflow_tool::{WorkflowMcpTool, WorkflowMcpToolBuilder};

/// Re-exported protocol types the adapters produce.
pub use agent_framework_mcp::{
    error_codes, CallToolResult, ContentBlock, ListToolsResult, RpcError, ToolDescriptor,
};
