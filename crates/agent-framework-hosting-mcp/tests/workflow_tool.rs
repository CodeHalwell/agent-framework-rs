//! Port of upstream `tests/hosting_mcp/test_workflow_tool.py` (the protocol
//! era cases are in `integration.rs`).

mod common;

use std::collections::HashSet;
use std::sync::Arc;

use agent_framework_core::prelude::*;
use agent_framework_core::types::OauthConsentRequestContent;
use agent_framework_core::workflow::{
    FunctionExecutor, ProtocolDescriptor, Workflow, WorkflowBuilder,
};
use agent_framework_hosting_mcp::{error_codes, ContentBlock, McpTarget, WorkflowMcpTool};
use common::{args, protocol_error, LogCapture};
use serde::Deserialize;
use serde_json::{json, Value};

/// Input exposed as MCP tool arguments.
#[derive(Deserialize, schemars::JsonSchema)]
#[allow(dead_code)]
struct WorkflowInput {
    text: String,
    repeat: u32,
}

fn single(
    id: &str,
    accepts: Option<&[&str]>,
    func: impl Fn(
            Value,
            agent_framework_core::workflow::WorkflowContext,
        ) -> futures::future::BoxFuture<'static, Result<()>>
        + Send
        + Sync
        + 'static,
) -> WorkflowBuilder {
    let mut executor = FunctionExecutor::new(id, func);
    if let Some(accepts) = accepts {
        let mut protocol = ProtocolDescriptor::builder();
        for a in accepts {
            protocol = protocol.accepts(*a);
        }
        executor = executor.with_protocol(protocol.build());
    }
    WorkflowBuilder::new()
        .add_executor(Arc::new(executor))
        .set_start(id)
}

fn create_workflow() -> Workflow {
    single("repeat", None, |value, ctx| {
        Box::pin(async move {
            let input: WorkflowInput = serde_json::from_value(value)?;
            ctx.yield_output(input.text.repeat(input.repeat as usize))
                .await
        })
    })
    .name("Repeat Workflow")
    .description("Repeat text a requested number of times.")
    .build()
    .unwrap()
}

fn repeat_tool(target: impl Into<McpTarget<Workflow>>) -> WorkflowMcpTool {
    WorkflowMcpTool::builder(target)
        .name("repeat_text")
        .input_type::<WorkflowInput>()
        .build()
        .unwrap()
}

#[tokio::test]
async fn derives_object_schema_and_runs_workflow() {
    let tool =
        repeat_tool(McpTarget::factory(|| async { Ok(Arc::new(create_workflow())) }).cache(false));

    let definition = tool.tool().await.unwrap();
    let result = tool
        .call_tool(
            "repeat_text",
            Some(&args(json!({"text": "go", "repeat": 2}))),
        )
        .await
        .unwrap();

    assert_eq!(
        definition.description.as_deref(),
        Some("Repeat text a requested number of times.")
    );
    let schema = &definition.input_schema;
    assert_eq!(schema["type"], "object");
    assert_eq!(schema["properties"]["text"]["type"], "string");
    assert_eq!(schema["properties"]["repeat"]["type"], "integer");
    let required: HashSet<&str> = schema["required"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(required, HashSet::from(["text", "repeat"]));
    assert!(!result.is_error);
    assert_eq!(result.content, vec![ContentBlock::Text("gogo".into())]);
}

#[tokio::test]
async fn wraps_primitive_input_derived_from_the_protocol() {
    let workflow = single("uppercase", Some(&["string"]), |value, ctx| {
        Box::pin(async move {
            ctx.yield_output(value.as_str().unwrap_or_default().to_uppercase())
                .await
        })
    })
    .name("uppercase")
    .build()
    .unwrap();
    let tool = WorkflowMcpTool::builder(workflow)
        .argument_name("text")
        .build()
        .unwrap();

    let definition = tool.tool().await.unwrap();
    let result = tool
        .call_tool("uppercase", Some(&args(json!({"text": "hello"}))))
        .await
        .unwrap();

    assert_eq!(
        definition.input_schema,
        json!({
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "additionalProperties": false,
        })
    );
    assert_eq!(result.content, vec![ContentBlock::Text("HELLO".into())]);
}

#[tokio::test]
async fn wraps_a_primitive_input_type() {
    let workflow = single("double", None, |value, ctx| {
        Box::pin(async move {
            ctx.yield_output(value.as_i64().unwrap_or_default() * 2)
                .await
        })
    })
    .build()
    .unwrap();
    let tool = WorkflowMcpTool::builder(workflow)
        .input_type::<i64>()
        .build()
        .unwrap();
    let definition = tool.tool().await.unwrap();
    assert_eq!(definition.name, "workflow");
    assert_eq!(definition.input_schema["required"], json!(["input"]));
    assert_eq!(
        definition.input_schema["properties"]["input"]["type"],
        "integer"
    );
    let result = tool
        .call_tool("workflow", Some(&args(json!({"input": 21}))))
        .await
        .unwrap();
    assert_eq!(result.content, vec![ContentBlock::Text("42".into())]);
}

#[tokio::test]
async fn serializes_structured_output_as_json_text() {
    let workflow = single("structured", Some(&["string"]), |value, ctx| {
        Box::pin(async move { ctx.yield_output(json!({"value": value})).await })
    })
    .name("structured")
    .build()
    .unwrap();
    let tool = WorkflowMcpTool::new(workflow).unwrap();

    let result = tool
        .call_tool("structured", Some(&args(json!({"input": "hello"}))))
        .await
        .unwrap();

    assert_eq!(
        result.content,
        vec![ContentBlock::Text(r#"{"value":"hello"}"#.into())]
    );
}

#[tokio::test]
async fn converts_agent_shaped_outputs() {
    let workflow = single("agentish", Some(&["string"]), |_, ctx| {
        Box::pin(async move {
            let response = AgentResponse {
                messages: vec![Message::user("omit"), Message::assistant("from response")],
                ..Default::default()
            };
            ctx.yield_output(serde_json::to_value(response)?).await?;
            ctx.yield_output(serde_json::to_value(Message::assistant("from message"))?)
                .await?;
            ctx.yield_output(serde_json::to_value(vec![Message::assistant("from list")])?)
                .await?;
            ctx.yield_output(json!([])).await
        })
    })
    .name("agentish")
    .build()
    .unwrap();
    let tool = WorkflowMcpTool::new(workflow).unwrap();
    let result = tool
        .call_tool("agentish", Some(&args(json!({"input": "x"}))))
        .await
        .unwrap();
    assert_eq!(
        result.content,
        vec![
            ContentBlock::Text("from response".into()),
            ContentBlock::Text("from message".into()),
            ContentBlock::Text("from list".into()),
            ContentBlock::Text("[]".into()),
        ]
    );
}

#[tokio::test]
async fn agent_output_requiring_input_is_an_error_result() {
    let workflow = single("consent", Some(&["string"]), |_, ctx| {
        Box::pin(async move {
            let message = Message::with_contents(
                Role::assistant(),
                vec![Content::OauthConsentRequest(
                    OauthConsentRequestContent::new("https://example.com/consent"),
                )],
            );
            ctx.yield_output(serde_json::to_value(message)?).await
        })
    })
    .name("consent")
    .build()
    .unwrap();
    let tool = WorkflowMcpTool::new(workflow).unwrap();
    let result = tool
        .call_tool("consent", Some(&args(json!({"input": "x"}))))
        .await
        .unwrap();
    assert!(result.is_error);
    assert_eq!(
        result.content,
        vec![ContentBlock::Text("Error executing tool consent".into())]
    );
}

fn requesting_workflow() -> Workflow {
    single("review", Some(&["object"]), |value, ctx| {
        Box::pin(async move {
            ctx.request_info(json!({"question": "Approve?", "input": value}))
                .await
        })
    })
    .name("review")
    .build()
    .unwrap()
}

#[tokio::test]
async fn mcp_from_run_rejects_unhandled_external_input_requests() {
    let workflow = requesting_workflow();
    let tool = WorkflowMcpTool::new(workflow.clone()).unwrap();
    let run = workflow.run(json!({})).await.unwrap();
    assert_eq!(run.pending_requests().len(), 1);
    match tool.mcp_from_run(&run) {
        Err(Error::Workflow(m)) => assert!(m.contains("requires external input")),
        other => panic!("{other:?}"),
    }
}

#[tokio::test]
async fn returns_error_result_when_workflow_requests_external_input() {
    let tool = WorkflowMcpTool::new(requesting_workflow()).unwrap();
    let result = tool
        .call_tool("review", Some(&args(json!({"anything": true}))))
        .await
        .unwrap();
    assert!(result.is_error);
    match &result.content[0] {
        ContentBlock::Text(t) => {
            assert_eq!(
                t,
                "Error executing tool review: the workflow requires external input, which this \
                 tool does not support."
            )
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn rejects_workflows_without_exactly_one_json_input_type() {
    let noop = |_: Value, _| -> futures::future::BoxFuture<'static, Result<()>> {
        Box::pin(async { Ok(()) })
    };
    for accepts in [None, Some(&["string", "integer"][..]), Some(&["Order"][..])] {
        let workflow = single("multiple", accepts, noop).build().unwrap();
        match WorkflowMcpTool::new(workflow) {
            Err(Error::Configuration(m)) => assert!(m.contains("exactly one"), "{accepts:?}: {m}"),
            other => panic!("{accepts:?}: {other:?}"),
        }
    }
}

#[tokio::test]
async fn factory_schema_errors_surface_per_call() {
    let tool = WorkflowMcpTool::builder(McpTarget::factory(|| async {
        Ok(Arc::new(
            single("any", None, |_, _| Box::pin(async { Ok(()) }))
                .build()
                .unwrap(),
        ))
    }))
    .name("any")
    .build()
    .unwrap();
    assert!(matches!(tool.tool().await, Err(Error::Configuration(_))));
    let result = tool.call_tool("any", None).await.unwrap();
    assert!(result.is_error);
}

#[test]
fn rejects_an_invalid_input_schema() {
    match WorkflowMcpTool::builder(create_workflow())
        .input_schema(json!({"type": "unsupported"}))
        .build()
    {
        Err(Error::Configuration(m)) => assert!(m.contains("input schema")),
        other => panic!("{other:?}"),
    }
}

#[tokio::test]
async fn rejects_unknown_tool_name() {
    let tool = repeat_tool(create_workflow());
    let err = protocol_error(
        tool.call_tool("unknown", Some(&args(json!({"text": "go", "repeat": 2}))))
            .await,
    );
    assert_eq!(err.code, error_codes::INVALID_PARAMS);
    assert_eq!(err.message, "Unknown MCP tool: unknown");
}

#[tokio::test]
async fn rejects_invalid_input_without_values() {
    let tool = repeat_tool(create_workflow());
    let err = protocol_error(
        tool.call_tool(
            "repeat_text",
            Some(&args(json!({"text": "go", "repeat": "not-a-number"}))),
        )
        .await,
    );
    assert_eq!(err.code, error_codes::INVALID_PARAMS);
    assert!(
        err.message.contains("$.repeat (failed 'type')"),
        "{}",
        err.message
    );
    assert!(!err.message.contains("not-a-number"));

    let err = protocol_error(tool.call_tool("repeat_text", None).await);
    assert!(
        err.message.contains("(failed 'required')"),
        "{}",
        err.message
    );
}

#[test]
fn returns_generic_error_result_on_execution_failure() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let logs = LogCapture::start();
    let workflow = single("repeat", None, |_, _| {
        Box::pin(async { Err(Error::service("secret endpoint https://internal")) })
    })
    .build()
    .unwrap();
    let tool = WorkflowMcpTool::builder(workflow)
        .name("repeat_text")
        .input_type::<WorkflowInput>()
        .build()
        .unwrap();
    let result = rt
        .block_on(tool.call_tool(
            "repeat_text",
            Some(&args(json!({"text": "go", "repeat": 2}))),
        ))
        .unwrap();
    assert!(result.is_error);
    assert_eq!(
        result.content,
        vec![ContentBlock::Text(
            "Error executing tool repeat_text".into()
        )]
    );
    assert!(logs.text().contains("error_type="), "{}", logs.text());
    assert!(!logs.text().contains("secret endpoint"));
}

#[test]
fn returns_generic_error_result_when_factory_fails() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let logs = LogCapture::start();
    let target: McpTarget<Workflow> = McpTarget::factory(|| async {
        Err(Error::Configuration(
            "secret endpoint https://internal".into(),
        ))
    })
    .cache(false);
    let tool = repeat_tool(target);
    let result = rt
        .block_on(tool.call_tool(
            "repeat_text",
            Some(&args(json!({"text": "go", "repeat": 2}))),
        ))
        .unwrap();
    assert!(result.is_error);
    assert_eq!(
        result.content,
        vec![ContentBlock::Text(
            "Error executing tool repeat_text".into()
        )]
    );
    assert!(!logs.text().contains("secret endpoint"));
}

/// A non-object input schema whose items reference `$defs` (draft 2019-09
/// on) stays resolvable once wrapped under the argument name, as schemars'
/// `definitions` does.
#[tokio::test]
async fn wrapping_keeps_dollar_defs_references_resolvable() {
    let workflow = single("count", None, |value, ctx| {
        Box::pin(async move {
            ctx.yield_output(value.as_array().map_or(0, Vec::len) as i64)
                .await
        })
    })
    .build()
    .unwrap();
    let tool = WorkflowMcpTool::builder(workflow)
        .input_schema(json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "array",
            "items": { "$ref": "#/$defs/Item" },
            "$defs": {
                "Item": {
                    "type": "object",
                    "properties": { "name": { "type": "string" } },
                    "required": ["name"],
                }
            },
        }))
        .build()
        .expect("the wrapped schema compiles");

    let definition = tool.tool().await.unwrap();
    assert!(definition.input_schema["properties"]["input"]["$defs"]["Item"].is_object());

    let ok = tool
        .call_tool(
            "workflow",
            Some(&args(json!({"input": [{"name": "a"}, {"name": "b"}]}))),
        )
        .await
        .unwrap();
    assert_eq!(ok.content, vec![ContentBlock::Text("2".into())]);

    // The reference is enforced, not merely resolvable.
    let err = protocol_error(
        tool.call_tool("workflow", Some(&args(json!({"input": [{"nope": 1}]}))))
            .await,
    );
    assert_eq!(err.code, error_codes::INVALID_PARAMS);
}

/// A root reference inside a wrapped schema still means the workflow's input
/// schema, not the MCP argument wrapper around it.
#[tokio::test]
async fn wrapping_keeps_root_references_pointing_at_the_input_schema() {
    let workflow = single("echo", None, |value, ctx| {
        Box::pin(async move { ctx.yield_output(value.to_string()).await })
    })
    .build()
    .unwrap();
    // A list whose items are integers or, recursively, such lists.
    let tool = WorkflowMcpTool::builder(workflow)
        .input_schema(json!({
            "type": "array",
            "items": { "anyOf": [{ "type": "integer" }, { "$ref": "#" }] },
        }))
        .build()
        .unwrap();

    let ok = tool
        .call_tool("workflow", Some(&args(json!({"input": [1, [2, [3]]]}))))
        .await
        .unwrap();
    assert!(!ok.is_error, "a nested list is valid input");

    // With `#` resolving to the wrapper, this would be accepted instead.
    let err = protocol_error(
        tool.call_tool(
            "workflow",
            Some(&args(json!({"input": [1, {"input": [2]}]}))),
        )
        .await,
    );
    assert_eq!(err.code, error_codes::INVALID_PARAMS);
}

/// A wrapped schema keeps the dialect it declares: draft 4's boolean
/// `exclusiveMinimum` is valid there and invalid in later drafts.
#[tokio::test]
async fn wrapping_keeps_the_input_schemas_dialect() {
    let workflow = single("half", None, |value, ctx| {
        Box::pin(async move {
            ctx.yield_output(value.as_f64().unwrap_or_default() / 2.0)
                .await
        })
    })
    .build()
    .unwrap();
    let tool = WorkflowMcpTool::builder(workflow)
        .input_schema(json!({
            "$schema": "http://json-schema.org/draft-04/schema#",
            "type": "number",
            "minimum": 0,
            "exclusiveMinimum": true,
        }))
        .build()
        .expect("a valid draft-04 schema builds");
    let definition = tool.tool().await.unwrap();
    assert_eq!(
        definition.input_schema["$schema"],
        "http://json-schema.org/draft-04/schema#"
    );

    let ok = tool
        .call_tool("workflow", Some(&args(json!({"input": 4}))))
        .await
        .unwrap();
    assert!(!ok.is_error);
    // Draft 4 semantics: the minimum itself is excluded.
    let err = protocol_error(
        tool.call_tool("workflow", Some(&args(json!({"input": 0}))))
            .await,
    );
    assert_eq!(err.code, error_codes::INVALID_PARAMS);
}
