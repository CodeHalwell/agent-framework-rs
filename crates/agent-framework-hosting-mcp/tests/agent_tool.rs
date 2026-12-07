//! Port of upstream `tests/hosting_mcp/test_agent_tool.py` (the parts without
//! a session store; those are in `sessions.rs`).

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use agent_framework_core::prelude::*;
use agent_framework_core::workflow::{FunctionExecutor, WorkflowAgent, WorkflowBuilder};
use agent_framework_hosting_mcp::{
    error_codes, AgentMcpTool, ContentBlock, McpTarget, McpToolError,
};
use common::protocol_error;
use common::{
    agent, args, chat_option_parameters, matrix_agent, matrix_tool, pausing_agent,
    validation_cases, with, without, LogCapture, RecordingClient,
};
use serde_json::{json, Map, Value};

#[tokio::test]
async fn generates_schema_from_agent_with_overrides() {
    let client = RecordingClient::new();
    let agent = Arc::new(
        Agent::builder(client.clone())
            .name("Research Agent")
            .description("Agent description")
            .build(),
    );
    let tool = AgentMcpTool::builder(agent)
        .name("research")
        .description("Tool description")
        .argument_name("prompt")
        .argument_description("Research request")
        .parameter("audience", json!({"type": "string"}))
        .required_parameter("audience")
        .chat_option_parameter(
            "reasoning_effort",
            json!({"type": "string", "enum": ["low", "medium", "high"]}),
        )
        .build()
        .unwrap();

    let listed = tool.list_tools().await.unwrap();
    assert_eq!(listed.tools.len(), 1);
    let definition = &listed.tools[0];
    assert_eq!(definition.name, "research");
    assert_eq!(definition.description.as_deref(), Some("Tool description"));
    assert_eq!(
        definition.input_schema,
        json!({
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Research request"},
                "audience": {"type": "string"},
                "reasoning_effort": {"type": "string", "enum": ["low", "medium", "high"]},
            },
            "required": ["prompt", "audience"],
            "additionalProperties": false,
        })
    );
    // The wire shape is what a server returns from `tools/list`.
    let wire = serde_json::to_value(&listed).unwrap();
    assert_eq!(wire["tools"][0]["inputSchema"], definition.input_schema);
    assert!(wire.get("nextCursor").is_none());

    let run = tool
        .mcp_to_run(Some(&args(json!({
            "prompt": "Investigate MCP",
            "audience": "developers",
            "reasoning_effort": "high",
        }))))
        .unwrap();
    assert_eq!(run.messages[0].text(), "Investigate MCP");
    let options = run.options.chat_options.unwrap();
    assert_eq!(
        options.additional_properties.get("reasoning_effort"),
        Some(&json!("high"))
    );
    assert_eq!(options.additional_properties.len(), 1);
}

#[tokio::test]
async fn uses_agent_metadata_by_default() {
    let client = RecordingClient::new();
    let agent = Arc::new(
        Agent::builder(client)
            .name("Research Agent")
            .description("Agent description")
            .build(),
    );
    let tool = AgentMcpTool::new(agent).unwrap();
    let definition = tool.tool().await.unwrap();
    assert_eq!(definition.name, "Research_Agent");
    assert_eq!(definition.description.as_deref(), Some("Agent description"));
    assert_eq!(
        definition.input_schema["properties"]["task"],
        json!({"type": "string", "description": "Task for Research_Agent"})
    );
    assert_eq!(definition.input_schema["required"], json!(["task"]));
}

#[tokio::test]
async fn unnamed_agent_needs_a_name_override() {
    let client = RecordingClient::new();
    let unnamed: Arc<dyn SupportsAgentRun> = Arc::new(Agent::builder(client.clone()).build());
    let tool = AgentMcpTool::new(unnamed.clone()).unwrap();
    match tool.list_tools().await {
        Err(Error::Configuration(m)) => assert!(m.contains("override or an agent name")),
        other => panic!("{other:?}"),
    }
    let result = tool
        .call_tool("agent", Some(&args(json!({"task": "hi"}))), None)
        .await
        .unwrap();
    assert!(result.is_error);
    assert!(client.calls().is_empty());

    let named = AgentMcpTool::builder(unnamed)
        .name("custom")
        .build()
        .unwrap();
    let definition = named.tool().await.unwrap();
    assert_eq!(definition.name, "custom");
    assert_eq!(definition.description.as_deref(), Some(""));
}

#[test]
fn build_rejects_invalid_configuration() {
    let client = RecordingClient::new();
    let cases: Vec<(&str, AgentMcpToolBuilderFn)> = vec![
        ("repeated in additional", |b| b.parameter("task", json!({}))),
        ("repeated in additional", |b| {
            b.chat_option_parameter("task", json!({}))
        }),
        ("distinct names", |b| {
            b.parameter("x", json!({}))
                .chat_option_parameter("x", json!({}))
        }),
        ("more than once", |b| {
            b.parameter("x", json!({})).parameter("x", json!({}))
        }),
        ("not defined", |b| b.required_parameter("missing")),
        ("invalid MCP tool input schema", |b| {
            b.chat_option_parameter("max_tokens", json!({"type": "unsupported"}))
        }),
    ];
    for (expected, configure) in cases {
        let builder = AgentMcpTool::builder(agent(&client, "agent"));
        match configure(builder).build() {
            Err(Error::Configuration(m)) => assert!(m.contains(expected), "{expected}: {m}"),
            other => panic!("{expected}: {other:?}"),
        }
    }
}

type AgentMcpToolBuilderFn = fn(
    agent_framework_hosting_mcp::AgentMcpToolBuilder<Agent>,
) -> agent_framework_hosting_mcp::AgentMcpToolBuilder<Agent>;

#[test]
fn build_rejects_workflow_agent_targets() {
    let workflow = WorkflowBuilder::new()
        .add_executor(Arc::new(FunctionExecutor::new("start", |_, _| async {
            Ok(())
        })))
        .set_start("start")
        .build()
        .unwrap();
    let target = Arc::new(WorkflowAgent::new(workflow, "wf"));
    match AgentMcpTool::new(target) {
        Err(Error::Configuration(m)) => assert!(m.contains("WorkflowMcpTool")),
        other => panic!("{other:?}"),
    }
}

#[tokio::test]
async fn runs_the_agent() {
    let client = RecordingClient::new();
    let tool = AgentMcpTool::new(agent(&client, "agent")).unwrap();
    let result = tool
        .call_tool("agent", Some(&args(json!({"task": "hello"}))), None)
        .await
        .unwrap();
    assert!(!result.is_error);
    assert_eq!(
        result.content,
        vec![ContentBlock::Text("response: hello".into())]
    );
    assert_eq!(
        result.to_wire_json(),
        json!({"content": [{"type": "text", "text": "response: hello"}]})
    );
    assert_eq!(client.calls(), vec![vec!["hello".to_string()]]);
}

#[tokio::test]
async fn unknown_tool_name_is_invalid_params() {
    let client = RecordingClient::new();
    let tool = AgentMcpTool::builder(agent(&client, "agent"))
        .name("available_tool")
        .build()
        .unwrap();
    let err = protocol_error(tool.call_tool("made_up_tool", None, None).await);
    assert_eq!(err.code, error_codes::INVALID_PARAMS);
    assert_eq!(err.message, "Unknown MCP tool: made_up_tool");
    assert!(client.calls().is_empty());
}

#[tokio::test]
async fn rejects_empty_session_owner() {
    let client = RecordingClient::new();
    let tool = AgentMcpTool::new(agent(&client, "agent")).unwrap();
    for owner in ["", "  "] {
        let result = tool
            .call_tool("agent", Some(&args(json!({"task": "hello"}))), Some(owner))
            .await;
        assert!(
            matches!(result, Err(McpToolError::InvalidOwner)),
            "{owner:?}"
        );
    }
    assert!(client.calls().is_empty());
    assert_eq!(
        McpToolError::InvalidOwner.to_rpc_error().code,
        error_codes::INTERNAL_ERROR
    );
}

#[tokio::test]
async fn reports_invalid_arguments_without_input_values() {
    let client = RecordingClient::new();
    let tool = AgentMcpTool::builder(agent(&client, "agent"))
        .chat_option_parameters(chat_option_parameters())
        .build()
        .unwrap();
    let err = protocol_error(
        tool.call_tool(
            "agent",
            Some(&args(json!({"task": "hello", "max_tokens": 9999}))),
            None,
        )
        .await,
    );
    assert_eq!(err.code, error_codes::INVALID_PARAMS);
    assert_eq!(
        err.message,
        "Invalid MCP tool arguments at $.max_tokens (failed 'maximum')."
    );
    assert!(!err.message.contains("9999"));
    assert!(client.calls().is_empty());
}

#[tokio::test]
async fn accepts_mapping_arguments_under_any_argument_name() {
    for name in ["task", "prompt"] {
        let client = RecordingClient::new();
        let tool = AgentMcpTool::builder(agent(&client, "agent"))
            .argument_name(name)
            .build()
            .unwrap();
        let mut arguments = Map::new();
        arguments.insert(name.into(), json!("hello"));
        let result = tool
            .call_tool("agent", Some(&arguments), None)
            .await
            .unwrap();
        assert!(!result.is_error);
        assert_eq!(client.calls(), vec![vec!["hello".to_string()]]);
    }
}

#[test]
fn returns_generic_error_result_on_execution_failure() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    for log_details in [false, true] {
        let logs = LogCapture::start();
        let client = RecordingClient::failing("secret endpoint https://internal");
        let tool = AgentMcpTool::builder(agent(&client, "agent"))
            .log_error_details(log_details)
            .build()
            .unwrap();
        let result = rt
            .block_on(tool.call_tool("agent", Some(&args(json!({"task": "hello"}))), None))
            .unwrap();
        assert!(result.is_error);
        assert_eq!(
            result.content,
            vec![ContentBlock::Text("Error executing tool agent".into())]
        );
        assert!(!format!("{:?}", result.to_wire_json()).contains("secret"));
        let text = logs.text();
        assert!(text.contains("error_type=Service"), "{text}");
        assert_eq!(text.contains("secret endpoint"), log_details, "{text}");
    }
}

#[test]
fn returns_generic_error_result_when_target_factory_fails() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let logs = LogCapture::start();
    let target: McpTarget<Agent> = McpTarget::factory(|| async {
        Err(Error::Configuration(
            "secret endpoint https://internal".into(),
        ))
    });
    let tool = AgentMcpTool::builder(target).name("agent").build().unwrap();
    let result = rt
        .block_on(tool.call_tool("agent", Some(&args(json!({"task": "hello"}))), None))
        .unwrap();
    assert!(result.is_error);
    assert_eq!(
        result.content,
        vec![ContentBlock::Text("Error executing tool agent".into())]
    );
    assert!(logs.text().contains("error_type=Configuration"));
    assert!(!logs.text().contains("secret endpoint"));
}

#[tokio::test]
async fn factory_targets_are_cached_unless_disabled() {
    for cache in [true, false] {
        let client = RecordingClient::new();
        let built = Arc::new(AtomicUsize::new(0));
        let (c, b) = (client.clone(), built.clone());
        let target = McpTarget::factory(move || {
            b.fetch_add(1, Ordering::SeqCst);
            let agent = agent(&c, "agent");
            async move { Ok(agent) }
        })
        .cache(cache);
        let tool = AgentMcpTool::builder(target).build().unwrap();
        for _ in 0..2 {
            let r = tool
                .call_tool("agent", Some(&args(json!({"task": "hi"}))), None)
                .await
                .unwrap();
            assert!(!r.is_error);
        }
        assert_eq!(built.load(Ordering::SeqCst), if cache { 1 } else { 2 });
    }
}

/// Upstream's `test_agent_tool_rejects_input_pauses` (session cases in
/// `sessions.rs`). OAuth consent comes from the model here: the Rust tool
/// loop has no `UserInputRequiredException` for a tool to raise.
#[tokio::test]
async fn rejects_input_pauses() {
    for pause in ["approval", "declaration", "oauth"] {
        for include_text in [false, true] {
            let (client, agent, invoked) = pausing_agent(pause, include_text);
            let tool = AgentMcpTool::new(agent).unwrap();
            let result = tool
                .call_tool("agent", Some(&args(json!({"task": "hello"}))), None)
                .await
                .unwrap();
            let case = format!("{pause} text={include_text}");
            assert!(result.is_error, "{case}");
            assert_eq!(
                result.content,
                vec![ContentBlock::Text("Error executing tool agent".into())],
                "{case}"
            );
            assert_eq!(client.calls().len(), 1, "{case}");
            assert_eq!(invoked.load(Ordering::SeqCst), 0, "{case}");
        }
    }
}

#[tokio::test]
async fn validates_schema_before_execution() {
    for (case, arguments, valid) in validation_cases() {
        let client = RecordingClient::new();
        let tool = matrix_tool(matrix_agent(&client));
        let snapshot = arguments.clone();
        let result = tool.call_tool("agent", arguments.as_ref(), None).await;
        assert_eq!(arguments, snapshot, "{case}: arguments must not be mutated");
        if valid {
            let result = result.unwrap_or_else(|e| panic!("{case}: {e:?}"));
            assert!(!result.is_error, "{case}");
            assert!(!result.content.is_empty(), "{case}");
            assert_eq!(client.calls().len(), 1, "{case}");
            let arguments = arguments.unwrap();
            let options = client.last_options().unwrap();
            assert_eq!(options.model.as_deref(), Some("approved-model"), "{case}");
            assert_eq!(
                options.max_tokens.map(Value::from),
                Some(json!(arguments["max_tokens"].as_f64().unwrap() as u64)),
                "{case}"
            );
            assert_eq!(options.store, Some(false), "{case}");
            for key in ["audience", "metadata", "selection", "session_id"] {
                assert!(
                    !options.additional_properties.contains_key(key),
                    "{case}: {key}"
                );
            }
        } else {
            let err = protocol_error(result);
            assert_eq!(err.code, error_codes::INVALID_PARAMS, "{case}");
            assert!(
                err.message.starts_with("Invalid MCP tool arguments at $"),
                "{case}: {}",
                err.message
            );
            assert!(client.calls().is_empty(), "{case}");
        }
    }
}

#[tokio::test]
async fn validation_errors_name_path_and_keyword() {
    let client = RecordingClient::new();
    let tool = matrix_tool(matrix_agent(&client));
    let cases = [
        (without("audience"), "at $ (failed 'required')"),
        (
            with("undeclared", json!(1)),
            "at $ (failed 'additionalProperties')",
        ),
        (
            with("max_tokens", json!("8")),
            "at $.max_tokens (failed 'type')",
        ),
        (
            with("metadata", json!({"tags": [1], "priority": "low"})),
            "at $.metadata.tags[0] (failed 'type')",
        ),
        (
            with("selection", json!(0)),
            "at $.selection (failed 'oneOf')",
        ),
    ];
    for (arguments, expected) in cases {
        let err = protocol_error(tool.call_tool("agent", arguments.as_ref(), None).await);
        assert!(
            err.message.contains(expected),
            "{expected}: {}",
            err.message
        );
    }
}
