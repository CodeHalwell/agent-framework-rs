//! Shared test fixtures.
#![allow(dead_code)]

use std::collections::VecDeque;
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use agent_framework_core::prelude::*;
use agent_framework_core::types::{FunctionArguments, OauthConsentRequestContent};
use agent_framework_hosting_mcp::AgentMcpTool;
use async_trait::async_trait;
use serde_json::{json, Map, Value};

pub fn args(v: Value) -> Map<String, Value> {
    v.as_object().unwrap().clone()
}

/// Records each request's message texts and options, and answers with the
/// queued responses, else `"response: <last message text>"`.
#[derive(Clone, Default)]
pub struct RecordingClient {
    pub calls: Arc<Mutex<Vec<Vec<String>>>>,
    pub options: Arc<Mutex<Vec<ChatOptions>>>,
    pub queued: Arc<Mutex<VecDeque<ChatResponse>>>,
    pub fail_with: Option<String>,
}

impl RecordingClient {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn failing(message: &str) -> Self {
        Self {
            fail_with: Some(message.to_string()),
            ..Self::default()
        }
    }

    pub fn queue(&self, response: ChatResponse) {
        self.queued.lock().unwrap().push_back(response);
    }

    pub fn calls(&self) -> Vec<Vec<String>> {
        self.calls.lock().unwrap().clone()
    }

    pub fn last_options(&self) -> Option<ChatOptions> {
        self.options.lock().unwrap().last().cloned()
    }
}

#[async_trait]
impl ChatClient for RecordingClient {
    async fn get_response(
        &self,
        messages: Vec<Message>,
        options: ChatOptions,
    ) -> Result<ChatResponse> {
        if let Some(message) = &self.fail_with {
            return Err(Error::service(message.clone()));
        }
        self.calls
            .lock()
            .unwrap()
            .push(messages.iter().map(Message::text).collect());
        self.options.lock().unwrap().push(options);
        if let Some(response) = self.queued.lock().unwrap().pop_front() {
            return Ok(response);
        }
        let last = messages.last().map(Message::text).unwrap_or_default();
        Ok(ChatResponse::from_text(format!("response: {last}")))
    }

    async fn get_streaming_response(
        &self,
        _messages: Vec<Message>,
        _options: ChatOptions,
    ) -> Result<ChatStream> {
        Ok(Box::pin(futures::stream::empty()))
    }
}

/// An agent over `client` named `name`.
pub fn agent(client: &RecordingClient, name: &str) -> Arc<Agent> {
    Arc::new(Agent::builder(client.clone()).name(name).build())
}

thread_local! {
    static CAPTURED: std::cell::RefCell<Option<Vec<u8>>> = const { std::cell::RefCell::new(None) };
}

/// Captures `tracing` output on the current thread while it is alive.
///
/// One global subscriber routes events to a per-thread buffer, so callsite
/// interest is never cached as "off" by a concurrently running test (which
/// a scoped `set_default` subscriber is prone to).
pub struct LogCapture;

struct ThreadWriter;

impl Write for ThreadWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        CAPTURED.with(|c| {
            if let Some(b) = c.borrow_mut().as_mut() {
                b.extend_from_slice(buf);
            }
        });
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl LogCapture {
    /// Capture on the current thread (use a current-thread runtime).
    pub fn start() -> Self {
        static INIT: std::sync::Once = std::sync::Once::new();
        INIT.call_once(|| {
            let subscriber = tracing_subscriber::fmt()
                .with_writer(|| ThreadWriter)
                .with_ansi(false)
                .finish();
            tracing::subscriber::set_global_default(subscriber).unwrap();
        });
        CAPTURED.with(|c| *c.borrow_mut() = Some(Vec::new()));
        LogCapture
    }

    pub fn text(&self) -> String {
        CAPTURED.with(|c| {
            String::from_utf8_lossy(c.borrow().as_deref().unwrap_or_default()).to_string()
        })
    }
}

impl Drop for LogCapture {
    fn drop(&mut self) {
        CAPTURED.with(|c| *c.borrow_mut() = None);
    }
}

/// An agent whose model answers with a pause of kind `pause`.
pub fn pausing_agent(
    pause: &str,
    include_text: bool,
) -> (RecordingClient, Arc<Agent>, Arc<AtomicUsize>) {
    let invoked = Arc::new(AtomicUsize::new(0));
    let counter = invoked.clone();
    let mut gated = FunctionTool::new(
        "gated",
        "Test function",
        json!({"type": "object", "properties": {}}),
        move |_| {
            counter.fetch_add(1, Ordering::SeqCst);
            async { Ok(json!("done")) }
        },
    );
    if pause == "approval" {
        gated = gated.with_approval_mode(ApprovalMode::AlwaysRequire);
    }
    let mut definition = gated.into_definition();
    if pause == "declaration" {
        definition.executor = None;
    }
    let request = if pause == "oauth" {
        Content::OauthConsentRequest(OauthConsentRequestContent::new(
            "https://example.com/consent",
        ))
    } else {
        Content::FunctionCall(FunctionCallContent::new(
            "call-1",
            "gated",
            Some(FunctionArguments::Raw("{}".into())),
        ))
    };
    let mut contents = vec![request];
    if include_text {
        contents.insert(0, Content::text("Waiting for input"));
    }
    let client = RecordingClient::new();
    client.queue(ChatResponse {
        messages: vec![Message::with_contents(Role::assistant(), contents)],
        ..Default::default()
    });
    client.queue(ChatResponse::from_text("Completed"));
    let agent = Arc::new(
        Agent::builder(client.clone())
            .name("agent")
            .tool(definition)
            .build(),
    );
    (client, agent, invoked)
}

pub fn chat_option_parameters() -> Vec<(&'static str, Value)> {
    vec![
        (
            "model",
            json!({"type": "string", "enum": ["approved-model"]}),
        ),
        (
            "max_tokens",
            json!({"type": "integer", "minimum": 1, "maximum": 8}),
        ),
        ("store", json!({"type": "boolean", "const": false})),
    ]
}

pub fn tool_parameters() -> Vec<(&'static str, Value)> {
    vec![
        ("audience", json!({"type": "string", "minLength": 1})),
        (
            "metadata",
            json!({
                "type": "object",
                "properties": {
                    "tags": {"type": "array", "minItems": 1, "items": {"type": "string", "minLength": 1}},
                    "priority": {"$ref": "#/properties/metadata/$defs/priority"},
                },
                "required": ["tags", "priority"],
                "additionalProperties": false,
                "$defs": {"priority": {"enum": ["low", "high"]}},
            }),
        ),
        (
            "selection",
            json!({"oneOf": [{"type": "integer", "minimum": 1, "maximum": 3}, {"const": "auto"}]}),
        ),
    ]
}

pub fn valid_arguments() -> Map<String, Value> {
    args(json!({
        "task": "hello",
        "audience": "developers",
        "model": "approved-model",
        "max_tokens": 8,
        "store": false,
    }))
}

pub fn with(key: &str, value: Value) -> Option<Map<String, Value>> {
    let mut a = valid_arguments();
    a.insert(key.into(), value);
    Some(a)
}

pub fn without(key: &str) -> Option<Map<String, Value>> {
    let mut a = valid_arguments();
    a.remove(key);
    Some(a)
}

/// Upstream's schema-validation matrix (`direct` mode, no session; the
/// session modes are in `sessions.rs`, the client modes in
/// `integration.rs`).
/// `(case, arguments, valid)`.
pub type ValidationCase = (&'static str, Option<Map<String, Value>>, bool);

pub fn validation_cases() -> Vec<ValidationCase> {
    let mut nested = valid_arguments();
    nested.insert(
        "metadata".into(),
        json!({"tags": ["first"], "priority": "low"}),
    );
    nested.insert("selection".into(), json!("auto"));
    vec![
        ("valid-overrides", Some(valid_arguments()), true),
        ("valid-minimum", with("max_tokens", json!(1)), true),
        (
            "valid-whole-number-float",
            with("max_tokens", json!(3.0)),
            true,
        ),
        ("valid-nested-arguments", Some(nested), true),
        ("valid-composition", with("selection", json!(2)), true),
        ("no-arguments", None, false),
        ("empty-arguments", Some(Map::new()), false),
        ("missing-task", without("task"), false),
        ("missing-audience", without("audience"), false),
        ("missing-model", without("model"), false),
        ("missing-max_tokens", without("max_tokens"), false),
        ("missing-store", without("store"), false),
        ("null-task", with("task", Value::Null), false),
        ("non-string-task", with("task", json!(1)), false),
        ("empty-audience", with("audience", json!("")), false),
        ("invalid-enum", with("model", json!("other-model")), false),
        ("below-minimum", with("max_tokens", json!(0)), false),
        ("above-maximum", with("max_tokens", json!(9)), false),
        ("numeric-string", with("max_tokens", json!("8")), false),
        ("boolean-integer", with("max_tokens", json!(true)), false),
        ("fractional-integer", with("max_tokens", json!(3.5)), false),
        ("invalid-const", with("store", json!(true)), false),
        ("non-boolean-store", with("store", json!(0)), false),
        ("unknown-property", with("undeclared", json!(true)), false),
        ("nested-required", with("metadata", json!({})), false),
        (
            "nested-array-length",
            with("metadata", json!({"tags": [], "priority": "low"})),
            false,
        ),
        (
            "nested-array-item-type",
            with("metadata", json!({"tags": [1], "priority": "low"})),
            false,
        ),
        (
            "local-reference",
            with("metadata", json!({"tags": ["first"], "priority": "other"})),
            false,
        ),
        (
            "nested-unknown-property",
            with(
                "metadata",
                json!({"tags": ["first"], "priority": "low", "undeclared": true}),
            ),
            false,
        ),
        ("composition", with("selection", json!(0)), false),
    ]
}

/// Build the matrix tool over `agent`.
pub fn matrix_tool(agent: Arc<Agent>) -> AgentMcpTool<Agent> {
    AgentMcpTool::builder(agent)
        .parameters(tool_parameters())
        .required_parameters(["audience", "model", "max_tokens", "store"])
        .chat_option_parameters(chat_option_parameters())
        .build()
        .unwrap()
}

/// An agent with defaults the matrix's chat options override.
pub fn matrix_agent(client: &RecordingClient) -> Arc<Agent> {
    Arc::new(
        Agent::builder(client.clone())
            .name("agent")
            .chat_options(ChatOptions {
                model: Some("default-model".into()),
                max_tokens: Some(2),
                store: Some(true),
                ..Default::default()
            })
            .build(),
    )
}

/// Unwrap a protocol error.
pub fn protocol_error(
    result: std::result::Result<
        agent_framework_hosting_mcp::CallToolResult,
        agent_framework_hosting_mcp::McpToolError,
    >,
) -> agent_framework_hosting_mcp::RpcError {
    match result {
        Err(agent_framework_hosting_mcp::McpToolError::Protocol(e)) => e,
        other => panic!("expected a protocol error, got {other:?}"),
    }
}
