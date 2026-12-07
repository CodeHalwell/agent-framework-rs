//! Expose an agent **as an MCP tool**: `AgentMcpTool` from the
//! `hosting-mcp` feature, served by a small app-owned MCP endpoint.
//!
//! `agent-framework-mcp` is the client side: it connects an agent to tools a
//! remote MCP server offers. `hosting-mcp` is the other direction: it turns
//! an agent (or a workflow, with `WorkflowMcpTool`) into the tool, so any MCP
//! client — another agent, an IDE, a desktop assistant — can call it.
//!
//! The adapter owns no server: the application routes MCP's `tools/list`
//! and `tools/call` to `list_tools()` and `call_tool(..)` from whatever
//! server it already runs. Here that is about 40 lines of axum speaking
//! JSON-RPC, and the caller is the framework's own MCP HTTP client.
//!
//! Offline and self-terminating (a canned model, an ephemeral port):
//!
//! ```bash
//! cargo run -p agent-framework-examples --example hosting_mcp_agent
//! ```

use std::sync::Arc;

use agent_framework::hosting_mcp::{error_codes, AgentMcpTool, RpcError};
use agent_framework::mcp::McpStreamableHttpTool;
use agent_framework::prelude::*;
use async_trait::async_trait;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use serde_json::{json, Value};

/// A canned model, so the example needs no API key.
struct CannedClient;

#[async_trait]
impl ChatClient for CannedClient {
    async fn get_response(
        &self,
        messages: Vec<Message>,
        options: ChatOptions,
    ) -> Result<ChatResponse> {
        let task = messages.last().map(Message::text).unwrap_or_default();
        let tone = options
            .additional_properties
            .get("tone")
            .and_then(Value::as_str)
            .unwrap_or("neutral");
        Ok(ChatResponse::from_text(format!(
            "({tone}) Summary of '{task}': it is short."
        )))
    }

    async fn get_streaming_response(
        &self,
        _m: Vec<Message>,
        _o: ChatOptions,
    ) -> Result<ChatStream> {
        Ok(Box::pin(futures::stream::empty()))
    }
}

/// The application's MCP endpoint: JSON-RPC 2.0 over one POST route.
async fn mcp_endpoint(
    State(tool): State<Arc<AgentMcpTool<Agent>>>,
    Json(request): Json<Value>,
) -> Response {
    // Notifications (no `id`) get no response body.
    let Some(id) = request.get("id").cloned() else {
        return StatusCode::ACCEPTED.into_response();
    };
    let params = &request["params"];
    let outcome: std::result::Result<Value, RpcError> = match request["method"].as_str() {
        Some("initialize") => Ok(json!({
            "protocolVersion": "2025-06-18",
            "capabilities": { "tools": {} },
            "serverInfo": { "name": "summarizer-server", "version": "1.0.0" },
        })),
        Some("ping") => Ok(json!({})),
        Some("tools/list") => match tool.list_tools().await {
            Ok(listed) => Ok(serde_json::to_value(listed).unwrap_or_default()),
            Err(_) => Err(RpcError::new(error_codes::INTERNAL_ERROR, "Internal error")),
        },
        Some("tools/call") => tool
            .call_tool(
                params["name"].as_str().unwrap_or_default(),
                params.get("arguments").and_then(Value::as_object),
                // The authenticated principal would go here, from the
                // server's own authentication (scopes stored sessions).
                None,
            )
            .await
            .map(|result| result.to_wire_json())
            .map_err(|e| e.to_rpc_error()),
        _ => Err(RpcError::new(
            error_codes::METHOD_NOT_FOUND,
            "Method not found",
        )),
    };
    let body = match outcome {
        Ok(result) => json!({ "jsonrpc": "2.0", "id": id, "result": result }),
        Err(error) => json!({ "jsonrpc": "2.0", "id": id, "error": error }),
    };
    Json(body).into_response()
}

#[tokio::main]
async fn main() -> Result<()> {
    // 1. The agent to expose.
    let agent = Arc::new(
        Agent::builder(CannedClient)
            .name("Summarizer Agent")
            .description("Summarizes a piece of text.")
            .build(),
    );

    // 2. Its MCP tool: the schema is generated from the agent and validated
    //    on every call. `tone` is copied into the run's chat options;
    //    anything else the schema does not declare is refused.
    let tool = AgentMcpTool::builder(agent)
        .argument_description("The text to summarize.")
        .chat_option_parameter(
            "tone",
            json!({ "type": "string", "enum": ["neutral", "playful"] }),
        )
        .build()?;
    println!(
        "Tool definition:\n{}\n",
        serde_json::to_string_pretty(&tool.tool().await?)?
    );

    // 3. Serve it.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .map_err(|e| Error::Other(e.to_string()))?;
    let url = format!(
        "http://{}/mcp",
        listener
            .local_addr()
            .map_err(|e| Error::Other(e.to_string()))?
    );
    let app = Router::new()
        .route("/mcp", post(mcp_endpoint))
        .with_state(Arc::new(tool));
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // 4. Call it as any MCP client would.
    let client = McpStreamableHttpTool::new("summarizer", url);
    let tools = client.tool_definitions().await?;
    let summarize = &tools[0];
    println!(
        "Client sees tool '{}': {}",
        summarize.name, summarize.description
    );
    let executor = summarize
        .executor
        .as_ref()
        .expect("an MCP tool is executable");

    let answer = executor
        .invoke(json!({ "task": "The quick brown fox.", "tone": "playful" }))
        .await?;
    println!("Result: {answer}");

    // Invalid arguments are a JSON-RPC error naming the path and keyword,
    // never the value.
    match executor
        .invoke(json!({ "task": "x", "tone": "angry" }))
        .await
    {
        Ok(value) => println!("Unexpected success: {value}"),
        Err(e) => println!("Rejected: {e}"),
    }

    client.close().await?;
    Ok(())
}
