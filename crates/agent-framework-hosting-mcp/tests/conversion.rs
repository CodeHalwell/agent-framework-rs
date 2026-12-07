//! Port of upstream `tests/hosting_mcp/test_conversion.py`.

use agent_framework_core::error::Error;
use agent_framework_core::types::{
    AgentResponse, ComputerToolCallContent, Content, DataContent, FunctionApprovalRequestContent,
    FunctionArguments, FunctionCallContent, FunctionResultContent, Message,
    OauthConsentRequestContent, Role, UriContent,
};
use agent_framework_hosting_mcp::{
    error_codes, mcp_from_message, mcp_from_run, mcp_to_run, ContentBlock,
};
use serde_json::{json, Map, Value};

fn args(v: Value) -> Map<String, Value> {
    v.as_object().unwrap().clone()
}

fn response(messages: Vec<Message>) -> AgentResponse {
    AgentResponse {
        messages,
        ..Default::default()
    }
}

#[test]
fn mcp_to_run_converts_selected_argument() {
    let arguments = args(json!({
        "prompt": "hello",
        "temperature": 0.2,
        "max_tokens": 100,
        "tenant": "example",
    }));

    let run = mcp_to_run(
        Some(&arguments),
        "prompt",
        ["temperature", "max_tokens", "top_p"],
    )
    .unwrap();

    assert_eq!(run.messages.len(), 1);
    assert_eq!(run.messages[0].role, Role::user());
    assert_eq!(run.messages[0].text(), "hello");
    assert_eq!(run.arguments, arguments);
    let options = run.options.chat_options.unwrap();
    assert_eq!(options.temperature, Some(0.2));
    assert_eq!(options.max_tokens, Some(100));
    assert_eq!(options.top_p, None);
    assert!(options.additional_properties.is_empty());
}

#[test]
fn mcp_to_run_without_selected_options_sets_none() {
    let run = mcp_to_run(Some(&args(json!({"task": "hi"}))), "task", [] as [&str; 0]).unwrap();
    assert!(run.options.is_empty());
}

#[test]
fn mcp_to_run_rejects_missing_argument() {
    let err = mcp_to_run(Some(&Map::new()), "task", [] as [&str; 0]).unwrap_err();
    assert_eq!(err.code, error_codes::INVALID_PARAMS);
    assert!(err.message.contains("'task' string"), "{}", err.message);
    let err = mcp_to_run(None, "task", [] as [&str; 0]).unwrap_err();
    assert!(err.message.contains("'task' string"));
}

#[test]
fn mcp_to_run_rejects_non_string_argument() {
    let err = mcp_to_run(Some(&args(json!({"task": 42}))), "task", [] as [&str; 0]).unwrap_err();
    assert_eq!(err.code, error_codes::INVALID_PARAMS);
    assert!(err.message.contains("'task' must be a string"));
}

#[test]
fn mcp_from_run_converts_final_response() {
    let result = response(vec![
        Message::user("omit me"),
        Message::with_contents(
            Role::assistant(),
            vec![
                Content::text("hello"),
                Content::Uri(UriContent {
                    uri: "https://example.com/image.png".into(),
                    media_type: "image/png".into(),
                }),
                Content::Data(DataContent::from_bytes(b"image", "image/png")),
                Content::Data(DataContent::from_bytes(b"audio", "audio/wav")),
                Content::Data(DataContent::from_bytes(
                    b"bytes",
                    "application/octet-stream",
                )),
            ],
        ),
    ]);

    let blocks = mcp_from_run(&result).unwrap();

    assert_eq!(
        blocks,
        vec![
            ContentBlock::Text("hello".into()),
            ContentBlock::ResourceLink {
                uri: "https://example.com/image.png".into(),
                mime_type: Some("image/png".into()),
                name: Some("image.png".into()),
            },
            ContentBlock::Image {
                data: "aW1hZ2U=".into(),
                mime_type: "image/png".into()
            },
            ContentBlock::Audio {
                data: "YXVkaW8=".into(),
                mime_type: "audio/wav".into()
            },
            ContentBlock::Resource(json!({
                "uri": "af://binary",
                "blob": "Ynl0ZXM=",
                "mimeType": "application/octet-stream",
            })),
        ]
    );
}

#[test]
fn resource_link_without_path_segment_is_named_after_uri() {
    let blocks = mcp_from_message(&Message::with_contents(
        Role::assistant(),
        vec![Content::Uri(UriContent {
            uri: "https://example.com/".into(),
            media_type: String::new(),
        })],
    ))
    .unwrap();
    assert_eq!(
        blocks,
        vec![ContentBlock::ResourceLink {
            uri: "https://example.com/".into(),
            mime_type: None,
            name: Some("https://example.com/".into()),
        }]
    );
}

#[test]
fn data_without_media_type_uses_the_uri_media_type() {
    let blocks = mcp_from_message(&Message::with_contents(
        Role::assistant(),
        vec![Content::Data(DataContent {
            uri: "data:image/png;base64,aW1hZ2U=".into(),
            media_type: None,
        })],
    ))
    .unwrap();
    assert_eq!(
        blocks,
        vec![ContentBlock::Image {
            data: "aW1hZ2U=".into(),
            mime_type: "image/png".into()
        }]
    );
}

#[test]
fn mcp_from_run_preserves_empty_text() {
    let blocks = mcp_from_message(&Message::assistant("")).unwrap();
    assert_eq!(blocks, vec![ContentBlock::Text(String::new())]);
}

#[test]
fn mcp_from_run_omits_content_not_supported_in_tool_results() {
    let mut result = FunctionResultContent::new("call-1", Some(json!("Error: Function failed.")));
    result.exception = Some("test-token-value at /srv/private/tool.py".into());
    let blocks = mcp_from_message(&Message::with_contents(
        Role::assistant(),
        vec![
            Content::FunctionCall(FunctionCallContent::new(
                "call-1",
                "get_weather",
                Some(FunctionArguments::Raw("{}".into())),
            )),
            Content::FunctionResult(result),
            Content::text("hello"),
        ],
    ))
    .unwrap();

    assert_eq!(blocks, vec![ContentBlock::Text("hello".into())]);
    let payload: Vec<Value> = blocks.iter().map(ContentBlock::to_json).collect();
    assert!(!Value::Array(payload)
        .to_string()
        .contains("test-token-value"));
}

#[test]
fn mcp_from_run_omits_user_messages() {
    assert!(mcp_from_run(&response(vec![Message::user("omit me")]))
        .unwrap()
        .is_empty());
}

fn function_call() -> FunctionCallContent {
    FunctionCallContent::new("call-1", "gated", Some(FunctionArguments::Raw("{}".into())))
}

fn user_input_requests() -> Vec<(&'static str, Content)> {
    vec![
        (
            "function_approval_request",
            Content::FunctionApprovalRequest(FunctionApprovalRequestContent {
                id: "call-1".into(),
                function_call: function_call(),
            }),
        ),
        ("function_call", Content::FunctionCall(function_call())),
        (
            "oauth_consent_request",
            Content::OauthConsentRequest(OauthConsentRequestContent::new(
                "https://example.com/consent",
            )),
        ),
        (
            "computer_tool_call",
            Content::ComputerToolCall(ComputerToolCallContent {
                id: "item-1".into(),
                call_id: "call-1".into(),
                actions: vec![json!({"type": "click"})],
                status: None,
                pending_safety_checks: None,
                user_input_request: true,
                additional_properties: Map::new(),
            }),
        ),
    ]
}

fn assert_requires_input(result: agent_framework_core::Result<Vec<ContentBlock>>, case: &str) {
    match result {
        Err(Error::Content(message)) => {
            assert!(
                message.contains("requires external input"),
                "{case}: {message}"
            )
        }
        other => panic!("{case}: expected a content error, got {other:?}"),
    }
}

#[test]
fn mcp_from_run_rejects_user_input_requests() {
    for (kind, request) in user_input_requests() {
        for include_text in [false, true] {
            for as_response in [false, true] {
                let contents = if include_text {
                    vec![Content::text("Waiting for input"), request.clone()]
                } else {
                    vec![request.clone()]
                };
                let message = Message::with_contents(Role::assistant(), contents);
                let case = format!("{kind} text={include_text} response={as_response}");
                let result = if as_response {
                    mcp_from_run(&response(vec![message]))
                } else {
                    mcp_from_message(&message)
                };
                assert_requires_input(result, &case);
            }
        }
    }
}

#[test]
fn mcp_from_run_rejects_user_input_requests_before_role_filtering() {
    for role in [Role::user(), Role::tool()] {
        let message = Message::with_contents(
            role.clone(),
            vec![Content::OauthConsentRequest(
                OauthConsentRequestContent::new("https://example.com/consent"),
            )],
        );
        assert_requires_input(mcp_from_message(&message), role.as_str());
    }
}

#[test]
fn answered_function_call_in_another_message_is_not_a_pause() {
    let result = response(vec![
        Message::with_contents(
            Role::assistant(),
            vec![Content::FunctionCall(function_call())],
        ),
        Message::with_contents(
            Role::tool(),
            vec![Content::FunctionResult(FunctionResultContent::new(
                "call-1",
                Some(json!("ok")),
            ))],
        ),
        Message::assistant("done"),
    ]);
    assert_eq!(
        mcp_from_run(&result).unwrap(),
        vec![ContentBlock::Text("done".into())]
    );
}

#[test]
fn completed_computer_call_is_not_a_pause() {
    let mut call = match user_input_requests().remove(3).1 {
        Content::ComputerToolCall(call) => call,
        _ => unreachable!(),
    };
    call.user_input_request = false;
    let message = Message::with_contents(
        Role::assistant(),
        vec![Content::ComputerToolCall(call), Content::text("ok")],
    );
    assert_eq!(
        mcp_from_message(&message).unwrap(),
        vec![ContentBlock::Text("ok".into())]
    );
}

#[test]
fn mcp_from_run_rejects_invalid_data_uri() {
    let message = Message::with_contents(
        Role::assistant(),
        vec![Content::Data(DataContent {
            uri: "not-a-data-uri".into(),
            media_type: Some("application/octet-stream".into()),
        })],
    );
    match mcp_from_message(&message) {
        Err(Error::Content(m)) => assert!(m.contains("base64 data URI"), "{m}"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn mcp_from_run_rejects_invalid_base64_data() {
    let message = Message::with_contents(
        Role::assistant(),
        vec![Content::Data(DataContent {
            uri: "data:application/octet-stream;base64,not valid base64".into(),
            media_type: Some("application/octet-stream".into()),
        })],
    );
    match mcp_from_message(&message) {
        Err(Error::Content(m)) => assert!(m.contains("invalid base64"), "{m}"),
        other => panic!("{other:?}"),
    }
}
