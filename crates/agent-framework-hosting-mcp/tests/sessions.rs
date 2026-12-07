//! Session persistence (feature `session-store`): the session cases of
//! upstream's `test_agent_tool.py`.

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use agent_framework_core::prelude::*;
use agent_framework_core::session_store::{
    serialize_session, AgentSessionStore, AgentSessionStoreKey, InMemoryAgentSessionStore,
};
use agent_framework_hosting_mcp::{
    error_codes, AgentMcpTool, ContentBlock, SESSION_OWNER_PARTITION,
};
use async_trait::async_trait;
use common::{
    agent, args, chat_option_parameters, matrix_agent, pausing_agent, protocol_error,
    tool_parameters, validation_cases, with, RecordingClient,
};
use serde_json::{json, Value};

/// Counts reads and writes over an in-memory store.
#[derive(Default)]
struct CountingStore {
    inner: InMemoryAgentSessionStore,
    gets: AtomicUsize,
    saves: AtomicUsize,
}

impl CountingStore {
    fn counts(&self) -> (usize, usize) {
        (
            self.gets.load(Ordering::SeqCst),
            self.saves.load(Ordering::SeqCst),
        )
    }
}

#[async_trait]
impl AgentSessionStore for CountingStore {
    async fn save_session(
        &self,
        agent: &dyn SupportsAgentRun,
        key: &AgentSessionStoreKey,
        session: &AgentSession,
    ) -> Result<()> {
        self.saves.fetch_add(1, Ordering::SeqCst);
        self.inner.save_session(agent, key, session).await
    }

    async fn get_session(
        &self,
        agent: &dyn SupportsAgentRun,
        key: &AgentSessionStoreKey,
    ) -> Result<Option<AgentSession>> {
        self.gets.fetch_add(1, Ordering::SeqCst);
        self.inner.get_session(agent, key).await
    }

    async fn delete_session(
        &self,
        agent: &dyn SupportsAgentRun,
        key: &AgentSessionStoreKey,
    ) -> Result<()> {
        self.inner.delete_session(agent, key).await
    }
}

fn key(id: &str) -> AgentSessionStoreKey {
    AgentSessionStoreKey::new(id).unwrap()
}

fn session_tool(agent: Arc<Agent>, store: Arc<CountingStore>) -> AgentMcpTool<Agent> {
    AgentMcpTool::builder(agent)
        .parameter("session_id", json!({"type": "string"}))
        .session_store(store, "session_id")
        .build()
        .unwrap()
}

fn text(result: &agent_framework_hosting_mcp::CallToolResult) -> &str {
    match &result.content[0] {
        ContentBlock::Text(t) => t,
        other => panic!("{other:?}"),
    }
}

#[tokio::test]
async fn runs_with_a_stored_session() {
    let client = RecordingClient::new();
    let agent = agent(&client, "session-agent");
    let store = Arc::new(CountingStore::default());
    let tool = session_tool(agent.clone(), store.clone());

    let first = tool
        .call_tool(
            "session-agent",
            Some(&args(json!({"task": "first", "session_id": "session-1"}))),
            None,
        )
        .await
        .unwrap();
    let second = tool
        .call_tool(
            "session-agent",
            Some(&args(json!({"task": "second", "session_id": "session-1"}))),
            None,
        )
        .await
        .unwrap();

    assert!(!first.is_error && !second.is_error);
    assert_eq!(text(&first), "response: first");
    assert_eq!(text(&second), "response: second");
    assert_eq!(
        client.calls(),
        vec![
            vec!["first".to_string()],
            vec![
                "first".to_string(),
                "response: first".to_string(),
                "second".to_string()
            ],
        ]
    );
    assert!(store
        .get_session(agent.as_ref(), &key("session-1"))
        .await
        .unwrap()
        .is_some());
}

#[test]
fn rejects_undefined_session_parameter() {
    let client = RecordingClient::new();
    let store = Arc::new(CountingStore::default());
    match AgentMcpTool::builder(agent(&client, "agent"))
        .session_store(store, "session_id")
        .build()
    {
        Err(Error::Configuration(m)) => assert!(m.contains("session_id_parameter")),
        other => panic!("{other:?}"),
    }
}

#[tokio::test]
async fn always_requires_the_session_parameter() {
    let client = RecordingClient::new();
    let tool = session_tool(agent(&client, "agent"), Arc::default());
    let definition = tool.tool().await.unwrap();
    assert_eq!(
        definition.input_schema["required"],
        json!(["task", "session_id"])
    );
}

#[tokio::test]
async fn rejects_invalid_runtime_session_id() {
    for arguments in [
        json!({"task": "hello"}),
        json!({"task": "hello", "session_id": ""}),
        json!({"task": "hello", "session_id": "   "}),
    ] {
        let client = RecordingClient::new();
        let store = Arc::new(CountingStore::default());
        let tool = session_tool(agent(&client, "agent"), store.clone());
        let err = protocol_error(
            tool.call_tool("agent", Some(&args(arguments.clone())), None)
                .await,
        );
        assert_eq!(err.code, error_codes::INVALID_PARAMS, "{arguments}");
        assert_eq!(store.counts(), (0, 0), "{arguments}");
        assert!(client.calls().is_empty());
    }
}

#[tokio::test]
async fn unknown_tool_does_not_touch_the_store() {
    let client = RecordingClient::new();
    let store = Arc::new(CountingStore::default());
    let tool = session_tool(agent(&client, "agent"), store.clone());
    let err = protocol_error(tool.call_tool("made_up_tool", None, None).await);
    assert_eq!(err.code, error_codes::INVALID_PARAMS);
    assert_eq!(store.counts(), (0, 0));
}

#[tokio::test]
async fn scopes_sessions_by_owner() {
    let client = RecordingClient::new();
    let agent = agent(&client, "agent");
    let store = Arc::new(CountingStore::default());
    let tool = session_tool(agent.clone(), store.clone());

    for (task, owner) in [
        ("a-first", "user-a"),
        ("b-first", "user-b"),
        ("a-second", "user-a"),
    ] {
        let result = tool
            .call_tool(
                "agent",
                Some(&args(json!({"task": task, "session_id": "shared"}))),
                Some(owner),
            )
            .await
            .unwrap();
        assert!(!result.is_error);
    }

    assert_eq!(
        client.calls(),
        vec![
            vec!["a-first".to_string()],
            vec!["b-first".to_string()],
            vec![
                "a-first".to_string(),
                "response: a-first".to_string(),
                "a-second".to_string()
            ],
        ]
    );
    // An unscoped id does not reach an owned session.
    assert!(store
        .get_session(agent.as_ref(), &key("shared"))
        .await
        .unwrap()
        .is_none());
    let owned = key("shared")
        .with_partition(SESSION_OWNER_PARTITION, "user-a")
        .unwrap();
    assert!(store
        .get_session(agent.as_ref(), &owned)
        .await
        .unwrap()
        .is_some());
}

/// Upstream's validation matrix in its `new` and `existing` session modes,
/// plus the session-id cases.
#[tokio::test]
async fn validates_schema_before_session_access() {
    let mut cases = validation_cases();
    cases.push(("null-session-id", with("session_id", Value::Null), false));
    cases.push(("non-string-session-id", with("session_id", json!(1)), false));
    cases.push((
        "session-id-pattern",
        with("session_id", json!("other")),
        false,
    ));
    for existing in [false, true] {
        for (case, arguments, valid) in cases.clone() {
            let case = format!("{case} existing={existing}");
            let client = RecordingClient::new();
            let agent = matrix_agent(&client);
            let store = Arc::new(CountingStore::default());
            if existing {
                let session = agent.create_session();
                session
                    .state
                    .insert("marker", json!({"values": ["unchanged"]}));
                store
                    .inner
                    .save_session(agent.as_ref(), &key("session-1"), &session)
                    .await
                    .unwrap();
            }
            let before = snapshot(&store, &agent).await;
            let mut parameters = tool_parameters();
            parameters.push((
                "session_id",
                json!({"type": "string", "pattern": "^session-[0-9]+$"}),
            ));
            let tool = AgentMcpTool::builder(agent.clone())
                .parameters(parameters)
                .required_parameters(["audience", "model", "max_tokens", "store"])
                .chat_option_parameters(chat_option_parameters())
                .session_store(store.clone(), "session_id")
                .build()
                .unwrap();
            let arguments = arguments.map(|mut a| {
                a.entry("session_id").or_insert(json!("session-1"));
                a
            });

            let result = tool.call_tool("agent", arguments.as_ref(), None).await;
            if valid {
                let result = result.unwrap_or_else(|e| panic!("{case}: {e:?}"));
                assert!(!result.is_error, "{case}");
                assert_eq!(store.counts(), (1, 1), "{case}");
                assert_eq!(client.calls().len(), 1, "{case}");
            } else {
                let err = protocol_error(result);
                assert_eq!(err.code, error_codes::INVALID_PARAMS, "{case}");
                assert_eq!(store.counts(), (0, 0), "{case}");
                assert!(client.calls().is_empty(), "{case}");
                assert_eq!(snapshot(&store, &agent).await, before, "{case}");
            }
        }
    }
}

async fn snapshot(store: &CountingStore, agent: &Arc<Agent>) -> Option<Value> {
    store
        .inner
        .get_session(agent.as_ref(), &key("session-1"))
        .await
        .unwrap()
        .map(|s| serialize_session(&s))
}

fn stored_contents(snapshot: &Value) -> Vec<Content> {
    let messages: Vec<Message> =
        serde_json::from_value(snapshot["history"].clone()).unwrap_or_default();
    messages.into_iter().flat_map(|m| m.contents).collect()
}

/// An input pause still saves the session (with its pending request) before
/// the call fails, and an approval can then be resumed from it.
#[tokio::test]
async fn input_pause_saves_the_session_before_failing() {
    for pause in ["approval", "declaration", "oauth"] {
        for include_text in [false, true] {
            let case = format!("{pause} text={include_text}");
            let (client, agent, invoked) = pausing_agent(pause, include_text);
            let store = Arc::new(CountingStore::default());
            let tool = session_tool(agent.clone(), store.clone());
            let result = tool
                .call_tool(
                    "agent",
                    Some(&args(json!({"task": "hello", "session_id": "session-1"}))),
                    None,
                )
                .await
                .unwrap();
            assert!(result.is_error, "{case}");
            assert_eq!(text(&result), "Error executing tool agent", "{case}");
            assert_eq!(store.counts(), (1, 1), "{case}");

            let mut session = store
                .get_session(agent.as_ref(), &key("session-1"))
                .await
                .unwrap()
                .unwrap_or_else(|| panic!("{case}: session not saved"));
            let contents = stored_contents(&serialize_session(&session));
            let request = contents.iter().find(|c| match c {
                Content::FunctionApprovalRequest(_) => pause == "approval",
                Content::OauthConsentRequest(_) => pause == "oauth",
                Content::FunctionCall(call) => pause == "declaration" && call.call_id == "call-1",
                _ => false,
            });
            let request = request
                .unwrap_or_else(|| panic!("{case}: {contents:?}"))
                .clone();

            if let Content::FunctionApprovalRequest(approval) = request {
                assert_eq!(approval.function_call.call_id, "call-1");
                assert_eq!(approval.function_call.name, "gated");
                let resumed = agent
                    .run(
                        vec![Message::with_contents(
                            Role::user(),
                            vec![Content::FunctionApprovalResponse(
                                approval.create_response(true),
                            )],
                        )],
                        Some(&mut session),
                    )
                    .await
                    .unwrap();
                let blocks = tool.mcp_from_run(&resumed).unwrap();
                assert_eq!(
                    blocks,
                    vec![ContentBlock::Text("Completed".into())],
                    "{case}"
                );
                assert_eq!(invoked.load(Ordering::SeqCst), 1, "{case}");
                assert_eq!(client.calls().len(), 2, "{case}");
            } else {
                assert_eq!(invoked.load(Ordering::SeqCst), 0, "{case}");
            }
        }
    }
}
