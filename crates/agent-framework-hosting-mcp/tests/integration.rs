//! Port of upstream's `test_integration.py` and the client-mode cases of
//! `test_agent_tool.py` / `test_workflow_tool.py`: the adapters behind a
//! small axum JSON-RPC endpoint, driven over real HTTP by
//! `agent-framework-mcp`'s client in both protocol eras.

mod common;

use std::sync::Arc;

use agent_framework_core::prelude::*;
use agent_framework_core::workflow::{FunctionExecutor, Workflow, WorkflowBuilder};
use agent_framework_hosting_mcp::{
    error_codes, AgentMcpTool, ContentBlock, McpToolError, RpcError, WorkflowMcpTool,
};
use agent_framework_mcp::{
    McpClient, McpProtocolMode, McpStreamableHttpTool, McpStreamableHttpTransport,
};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use common::{
    args, chat_option_parameters, matrix_agent, matrix_tool, validation_cases, RecordingClient,
};
use serde_json::{json, Value};

/// What the endpoint serves.
#[derive(Clone)]
enum Hosted {
    Agent(Arc<AgentMcpTool<Agent>>),
    Workflow(Arc<WorkflowMcpTool>),
}

#[derive(Clone)]
struct Server {
    hosted: Hosted,
    /// Whether `server/discover` (the modern era) is offered.
    modern: bool,
}

impl Hosted {
    async fn list(&self) -> Result<Value> {
        let listed = match self {
            Hosted::Agent(tool) => tool.list_tools().await?,
            Hosted::Workflow(tool) => tool.list_tools().await?,
        };
        Ok(serde_json::to_value(listed)?)
    }

    async fn call(&self, params: &Value) -> std::result::Result<Value, McpToolError> {
        let name = params["name"].as_str().unwrap_or_default();
        let arguments = params.get("arguments").and_then(Value::as_object);
        let result = match self {
            Hosted::Agent(tool) => tool.call_tool(name, arguments, None).await?,
            Hosted::Workflow(tool) => tool.call_tool(name, arguments).await?,
        };
        Ok(result.to_wire_json())
    }
}

/// A minimal app-owned MCP server: JSON-RPC 2.0 over one POST endpoint.
async fn endpoint(State(server): State<Server>, Json(request): Json<Value>) -> Response {
    let Some(id) = request.get("id").cloned() else {
        return StatusCode::ACCEPTED.into_response();
    };
    let method = request["method"].as_str().unwrap_or_default();
    let params = &request["params"];
    let modern_request = params
        .pointer("/_meta/io.modelcontextprotocol~1protocolVersion")
        .is_some();
    let outcome: std::result::Result<Value, RpcError> = match method {
        "server/discover" if server.modern => Ok(json!({
            "supportedVersions": ["2026-07-28"],
            "capabilities": {"tools": {}},
            "_meta": {"io.modelcontextprotocol/serverInfo": {"name": "hosting-mcp-test", "version": "1"}},
        })),
        "initialize" => Ok(json!({
            "protocolVersion": "2025-06-18",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "hosting-mcp-test", "version": "1"},
        })),
        "ping" => Ok(json!({})),
        "tools/list" => server
            .hosted
            .list()
            .await
            .map_err(|_| RpcError::new(error_codes::INTERNAL_ERROR, "Internal error")),
        "tools/call" => server
            .hosted
            .call(params)
            .await
            .map_err(|e| e.to_rpc_error()),
        other => Err(RpcError::new(
            error_codes::METHOD_NOT_FOUND,
            format!("Method not found: {other}"),
        )),
    };
    let body = match outcome {
        Ok(mut result) => {
            if modern_request && method != "server/discover" {
                result["resultType"] = json!("complete");
            }
            json!({"jsonrpc": "2.0", "id": id, "result": result})
        }
        Err(error) => json!({"jsonrpc": "2.0", "id": id, "error": error}),
    };
    Json(body).into_response()
}

async fn serve(server: Server) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = Router::new()
        .route("/mcp", post(endpoint))
        .with_state(server);
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("http://{addr}/mcp")
}

async fn connect(url: &str, mode: McpProtocolMode) -> McpClient {
    let transport = McpStreamableHttpTransport::new(url, Default::default(), None).unwrap();
    let client = McpClient::new(Arc::new(transport)).protocol_mode(mode);
    client.initialize("hosting-mcp-tests", "0").await.unwrap();
    client
}

/// `(client mode, server offers the modern era, expected version)`.
const MODES: [(McpProtocolMode, bool, &str); 3] = [
    (McpProtocolMode::Auto, true, "2026-07-28"),
    (McpProtocolMode::Legacy, true, "2025-06-18"),
    (McpProtocolMode::Auto, false, "2025-06-18"),
];

/// Upstream's `test_mcp_tool_calls_locally_hosted_agent`: an MCP *tool*
/// (the client crate's `McpStreamableHttpTool`) calling the hosted agent.
#[tokio::test]
async fn mcp_tool_calls_locally_hosted_agent() {
    let hosted_client = RecordingClient::new();
    let hosted_agent = Arc::new(
        Agent::builder(hosted_client.clone())
            .name("HostedAgent")
            .description("Hosted test agent.")
            .build(),
    );
    let tool = AgentMcpTool::builder(hosted_agent)
        .name("run_agent")
        .chat_option_parameter("reasoning_effort", json!({"type": "string"}))
        .build()
        .unwrap();
    let url = serve(Server {
        hosted: Hosted::Agent(Arc::new(tool)),
        modern: true,
    })
    .await;

    let mcp = McpStreamableHttpTool::new("hosted_agent", url);
    let definitions = mcp.tool_definitions().await.unwrap();
    assert_eq!(definitions.len(), 1);
    assert_eq!(definitions[0].name, "run_agent");
    assert_eq!(definitions[0].description, "Hosted test agent.");
    let result = definitions[0]
        .executor
        .as_ref()
        .unwrap()
        .invoke(json!({"task": "hello through MCP", "reasoning_effort": "low"}))
        .await
        .unwrap();
    assert_eq!(result, json!("response: hello through MCP"));
    let options = hosted_client.last_options().unwrap();
    assert_eq!(
        options.additional_properties.get("reasoning_effort"),
        Some(&json!("low"))
    );
    mcp.close().await.unwrap();
}

/// Upstream's validation matrix in its `auto` and `legacy` client modes.
#[tokio::test]
async fn agent_tool_validates_schema_over_both_protocol_eras() {
    for (mode, modern, expected_version) in MODES {
        let client = RecordingClient::new();
        let tool = Arc::new(matrix_tool(matrix_agent(&client)));
        let url = serve(Server {
            hosted: Hosted::Agent(tool.clone()),
            modern,
        })
        .await;
        let mcp = connect(&url, mode).await;
        assert_eq!(
            mcp.protocol_version().await.as_deref(),
            Some(expected_version)
        );
        let tools = mcp.list_tools().await.unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "agent");
        assert_eq!(
            tools[0].input_schema,
            tool.tool().await.unwrap().input_schema
        );

        for (case, arguments, valid) in validation_cases() {
            let case = format!("{case} {mode:?} modern={modern}");
            let calls_before = client.calls().len();
            let arguments = arguments.map(Value::Object).unwrap_or(Value::Null);
            let raw = mcp.call_tool_raw("agent", arguments).await;
            if valid {
                let raw = raw.unwrap_or_else(|e| panic!("{case}: {e}"));
                if modern && mode == McpProtocolMode::Auto {
                    assert_eq!(raw["resultType"], "complete", "{case}");
                }
                assert!(raw.get("isError").is_none(), "{case}");
                assert!(!raw["content"].as_array().unwrap().is_empty(), "{case}");
                assert_eq!(client.calls().len(), calls_before + 1, "{case}");
            } else {
                let error = raw.expect_err(&case).to_string();
                assert!(error.contains("-32602"), "{case}: {error}");
                assert!(
                    error.contains("Invalid MCP tool arguments"),
                    "{case}: {error}"
                );
                assert_eq!(client.calls().len(), calls_before, "{case}");
            }
        }

        let error = mcp
            .call_tool_raw("made_up_tool", json!({"task": "x"}))
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains("Unknown MCP tool: made_up_tool"), "{error}");
        mcp.close().await.unwrap();
    }
}

#[tokio::test]
async fn agent_execution_failure_is_an_error_result_over_the_wire() {
    let client = RecordingClient::failing("secret endpoint https://internal");
    let tool = AgentMcpTool::builder(common::agent(&client, "agent"))
        .chat_option_parameters(chat_option_parameters())
        .build()
        .unwrap();
    let url = serve(Server {
        hosted: Hosted::Agent(Arc::new(tool)),
        modern: true,
    })
    .await;
    let mcp = connect(&url, McpProtocolMode::Auto).await;
    let result = mcp
        .call_tool("agent", Value::Object(args(json!({"task": "hello"}))))
        .await
        .unwrap();
    assert!(result.is_error);
    assert_eq!(
        result.content,
        vec![ContentBlock::Text("Error executing tool agent".into())]
    );
}

fn repeat_workflow() -> Workflow {
    WorkflowBuilder::new()
        .add_executor(Arc::new(FunctionExecutor::new(
            "repeat",
            |value: Value, ctx| async move {
                let text = value["text"].as_str().unwrap_or_default().to_string();
                let repeat = value["repeat"].as_u64().unwrap_or_default() as usize;
                ctx.yield_output(text.repeat(repeat)).await
            },
        )))
        .set_start("repeat")
        .build()
        .unwrap()
}

/// Upstream's `test_workflow_tool_serves_both_protocol_eras`.
#[tokio::test]
async fn workflow_tool_serves_both_protocol_eras() {
    for (mode, modern, expected_version) in MODES {
        let tool = WorkflowMcpTool::builder(repeat_workflow())
            .name("repeat_text")
            .input_schema(json!({
                "type": "object",
                "properties": {"text": {"type": "string"}, "repeat": {"type": "integer"}},
                "required": ["text", "repeat"],
            }))
            .build()
            .unwrap();
        let url = serve(Server {
            hosted: Hosted::Workflow(Arc::new(tool)),
            modern,
        })
        .await;
        let mcp = connect(&url, mode).await;
        assert_eq!(
            mcp.protocol_version().await.as_deref(),
            Some(expected_version)
        );
        let tools = mcp.list_tools().await.unwrap();
        assert_eq!(
            tools.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(),
            ["repeat_text"]
        );
        let result = mcp
            .call_tool("repeat_text", json!({"text": "go", "repeat": 2}))
            .await
            .unwrap();
        assert!(!result.is_error);
        assert_eq!(result.content, vec![ContentBlock::Text("gogo".into())]);
        mcp.close().await.unwrap();
    }
}
