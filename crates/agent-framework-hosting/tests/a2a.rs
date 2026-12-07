//! A2A hosting tests: agent card, JSON-RPC `message/send` / `tasks/get` /
//! `tasks/cancel` in the default message-only mode and the opt-in task mode,
//! and malformed-request error paths.

mod common;

use agent_framework_hosting::a2a::A2ARouter;
use axum::http::StatusCode;
use serde_json::json;

use common::{get_json, post_json, post_raw, FailWhen, FailingAgent, MockAgent, LEAKY_ERROR_TEXT};

fn a2a_router() -> A2ARouter {
    A2ARouter::for_agent(
        "invoice-agent",
        MockAgent::new("a1").named("Invoice Agent").arc(),
        "http://localhost:8080/a2a",
    )
}

/// The default, message-only host.
fn router() -> axum::Router {
    a2a_router().into_router()
}

/// The opt-in task-mode host.
fn task_router() -> axum::Router {
    a2a_router().with_task_store().into_router()
}

#[tokio::test]
async fn agent_card_shape() {
    let (status, card) = get_json(router(), "/.well-known/agent-card.json").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(card["name"], "invoice-agent");
    assert_eq!(card["url"], "http://localhost:8080/a2a");
    assert_eq!(card["preferredTransport"], "JSONRPC");
    assert_eq!(card["protocolVersion"], "0.3.0");
    // Capabilities are camelCase and streaming is off.
    assert_eq!(card["capabilities"]["streaming"], false);
    assert_eq!(card["capabilities"]["pushNotifications"], false);
    assert_eq!(card["capabilities"]["stateTransitionHistory"], false);
    assert_eq!(card["defaultInputModes"], json!(["text"]));
    assert_eq!(card["defaultOutputModes"], json!(["text"]));
    // One skill derived from the agent metadata.
    assert_eq!(card["skills"][0]["id"], "invoice-agent");
}

fn send_message(text: &str) -> serde_json::Value {
    json!({
        "jsonrpc": "2.0",
        "id": "1",
        "method": "message/send",
        "params": {
            "message": {
                "kind": "message",
                "role": "user",
                "messageId": "m1",
                "parts": [{ "kind": "text", "text": text }],
            }
        }
    })
}

/// `message/send` whose message continues `task_id`.
fn send_message_for_task(task_id: &str) -> serde_json::Value {
    let mut req = send_message("Hello");
    req["params"]["message"]["taskId"] = json!(task_id);
    req
}

// ---------------------------------------------------------------------------
// Default: message-only (upstream #10454)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn message_send_returns_an_agent_message_by_default() {
    let (status, resp) = post_json(router(), "/", &send_message("Show invoices")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(resp["id"], "1");

    let message = &resp["result"];
    assert_eq!(message["kind"], "message");
    assert_eq!(message["role"], "agent");
    assert!(message["messageId"].is_string());
    assert!(message["contextId"].is_string(), "a context id is minted");
    assert!(message.get("taskId").is_none(), "no task is created");
    assert_eq!(message["parts"][0]["text"], "echo: Show invoices");
}

#[tokio::test]
async fn message_send_echoes_the_callers_context_id() {
    let mut req = send_message("Hello");
    req["params"]["message"]["contextId"] = json!("ctx-42");
    let (_, resp) = post_json(router(), "/", &req).await;
    assert_eq!(resp["result"]["contextId"], "ctx-42");
}

#[tokio::test]
async fn task_operations_are_unsupported_by_default() {
    for method in ["tasks/get", "tasks/cancel", "tasks/resubscribe"] {
        let req = json!({
            "jsonrpc": "2.0", "id": "9", "method": method,
            "params": { "id": "any-task" },
        });
        let (status, resp) = post_json(router(), "/", &req).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(resp["error"]["code"], -32004, "{method}");
    }
}

#[tokio::test]
async fn a_message_referring_to_a_task_is_unsupported_by_default() {
    let (_, resp) = post_json(router(), "/", &send_message_for_task("t-1")).await;
    assert_eq!(resp["error"]["code"], -32004);

    let mut req = send_message("Hello");
    req["params"]["message"]["referenceTaskIds"] = json!(["t-1"]);
    let (_, resp) = post_json(router(), "/", &req).await;
    assert_eq!(resp["error"]["code"], -32004);

    // Empty task references are not references.
    let mut req = send_message("Hello");
    req["params"]["message"]["taskId"] = json!("");
    req["params"]["message"]["referenceTaskIds"] = json!([]);
    let (_, resp) = post_json(router(), "/", &req).await;
    assert_eq!(resp["result"]["kind"], "message");
}

#[tokio::test]
async fn a_message_stream_referring_to_a_task_is_unsupported() {
    let mut req = send_message_for_task("t-1");
    req["method"] = json!("message/stream");
    let (_, resp) = post_json(router(), "/", &req).await;
    assert_eq!(resp["error"]["code"], -32004);
}

#[tokio::test]
async fn an_agent_failure_is_reported_without_its_detail() {
    let app = A2ARouter::for_agent(
        "failing",
        FailingAgent::new("f1", FailWhen::OnCall).arc(),
        "http://localhost:8080/a2a",
    )
    .into_router();
    let (status, resp) = post_json(app, "/", &send_message("Hello")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(resp["error"]["code"], -32603);
    let text = resp.to_string();
    assert!(!text.contains(LEAKY_ERROR_TEXT), "leaked: {text}");
    assert!(!text.contains("sk-secret"), "leaked: {text}");
}

// ---------------------------------------------------------------------------
// Opt-in task mode
// ---------------------------------------------------------------------------

#[tokio::test]
async fn message_send_returns_completed_task() {
    let (status, resp) = post_json(task_router(), "/", &send_message("Show invoices")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(resp["jsonrpc"], "2.0");
    assert_eq!(resp["id"], "1");

    let task = &resp["result"];
    assert_eq!(task["kind"], "task");
    assert!(task["id"].is_string());
    assert!(task["contextId"].is_string());
    assert_eq!(task["status"]["state"], "completed");

    // Artifact carries the agent's text reply.
    assert_eq!(task["artifacts"][0]["parts"][0]["kind"], "text");
    assert_eq!(
        task["artifacts"][0]["parts"][0]["text"],
        "echo: Show invoices"
    );

    // History has the inbound user message and the agent reply.
    assert_eq!(task["history"].as_array().unwrap().len(), 2);
    assert_eq!(task["history"][0]["role"], "user");
    assert_eq!(task["history"][1]["role"], "agent");
}

#[tokio::test]
async fn tasks_get_roundtrip() {
    let app = task_router();

    // Send a message, capture the task id.
    let (_, sent) = post_json(app.clone(), "/", &send_message("Hello")).await;
    let task_id = sent["result"]["id"].as_str().unwrap().to_string();

    // Retrieve it via tasks/get.
    let get = json!({
        "jsonrpc": "2.0", "id": "2", "method": "tasks/get",
        "params": { "id": task_id },
    });
    let (status, resp) = post_json(app, "/", &get).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(resp["result"]["id"], task_id);
    assert_eq!(resp["result"]["status"]["state"], "completed");
}

#[tokio::test]
async fn tasks_get_unknown_is_task_not_found() {
    let get = json!({
        "jsonrpc": "2.0", "id": "3", "method": "tasks/get",
        "params": { "id": "does-not-exist" },
    });
    let (status, resp) = post_json(task_router(), "/", &get).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(resp["error"]["code"], -32001);
}

#[tokio::test]
async fn tasks_cancel_terminal_task_not_cancelable() {
    let app = task_router();
    let (_, sent) = post_json(app.clone(), "/", &send_message("Hello")).await;
    let task_id = sent["result"]["id"].as_str().unwrap().to_string();

    let cancel = json!({
        "jsonrpc": "2.0", "id": "4", "method": "tasks/cancel",
        "params": { "id": task_id },
    });
    let (_, resp) = post_json(app, "/", &cancel).await;
    // Completed tasks are terminal → TaskNotCancelableError.
    assert_eq!(resp["error"]["code"], -32002);
}

#[tokio::test]
async fn task_mode_still_accepts_a_message_carrying_a_task_id() {
    let (_, resp) = post_json(task_router(), "/", &send_message_for_task("t-1")).await;
    assert_eq!(resp["result"]["kind"], "task");
}

#[tokio::test]
async fn the_card_advertises_no_streaming_or_push_in_either_mode() {
    for app in [router(), task_router()] {
        let (_, card) = get_json(app, "/.well-known/agent-card.json").await;
        assert_eq!(card["capabilities"]["streaming"], false);
        assert_eq!(card["capabilities"]["pushNotifications"], false);
    }
}

#[tokio::test]
async fn message_stream_unsupported() {
    let req = json!({
        "jsonrpc": "2.0", "id": "5", "method": "message/stream",
        "params": { "message": { "kind": "message", "role": "user", "messageId": "m", "parts": [] } },
    });
    let (_, resp) = post_json(router(), "/", &req).await;
    assert_eq!(resp["error"]["code"], -32004);
}

#[tokio::test]
async fn malformed_json_is_parse_error() {
    let (status, text) = post_raw(router(), "/", "{ not json ".to_string()).await;
    assert_eq!(status, StatusCode::OK);
    let resp: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(resp["error"]["code"], -32700);
    assert!(resp["id"].is_null());
}

#[tokio::test]
async fn missing_method_is_invalid_request() {
    let req = json!({ "jsonrpc": "2.0", "id": "6", "params": {} });
    let (_, resp) = post_json(router(), "/", &req).await;
    assert_eq!(resp["error"]["code"], -32600);
    assert_eq!(resp["id"], "6");
}

#[tokio::test]
async fn unknown_method_is_method_not_found() {
    let req = json!({ "jsonrpc": "2.0", "id": "7", "method": "foo/bar", "params": {} });
    let (_, resp) = post_json(router(), "/", &req).await;
    assert_eq!(resp["error"]["code"], -32601);
}

#[tokio::test]
async fn message_send_missing_message_is_invalid_params() {
    let req = json!({ "jsonrpc": "2.0", "id": "8", "method": "message/send", "params": {} });
    let (_, resp) = post_json(router(), "/", &req).await;
    assert_eq!(resp["error"]["code"], -32602);
}
