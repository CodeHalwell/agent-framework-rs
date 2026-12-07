//! Hermetic loopback tests for [`FoundryEmbeddingClient`]: a hand-rolled fake
//! Foundry server on a bare `std::net::TcpListener` exercises the real
//! `reqwest` path end to end — the outbound URL shape
//! (`{base}/openai/v1/embeddings`, with no `api-version`), both auth paths,
//! the request body, and the OpenAI-shaped response parsing this client
//! shares with `agent-framework-openai`.
//!
//! A loopback host is neither a Foundry resource host nor a serverless one,
//! so [`models_openai_base_url`](agent_framework_foundry::embeddings::models_openai_base_url)
//! treats it as a gateway: `{endpoint}/models` becomes `{endpoint}/openai/v1`.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};

use agent_framework_azure::StaticTokenCredential;
use agent_framework_core::client::EmbeddingClient;
use agent_framework_core::types::{
    Content, DataContent, EmbeddingGenerationOptions, EmbeddingInput,
};
use agent_framework_foundry::FoundryEmbeddingClient;
use serde_json::json;

/// One recorded request: its start-line, headers (lowercased names), body.
#[derive(Clone, Debug)]
struct Recorded {
    start_line: String,
    headers: HashMap<String, String>,
    body: String,
}

/// Serve exactly one request with `(status, body)`, recording the request.
fn one_shot_server(status: u16, body: &'static str) -> (String, Arc<Mutex<Option<Recorded>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().unwrap();
    let seen = Arc::new(Mutex::new(None));
    let seen_writer = seen.clone();
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        serve_one(&mut stream, status, body, |recorded| {
            *seen_writer.lock().unwrap() = Some(recorded);
        });
    });
    (format!("http://{addr}"), seen)
}

/// Read one request from `stream`, hand it to `record`, then answer it with
/// `(status, body)`. Recording comes first so a test that reads what was
/// asked as soon as its call returns never races the server.
fn serve_one(stream: &mut TcpStream, status: u16, body: &str, record: impl FnOnce(Recorded)) {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let (mut header_end, mut content_length) = (None, 0usize);
    loop {
        let n = stream.read(&mut chunk).expect("read request");
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
        if header_end.is_none() {
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                header_end = Some(pos);
                let headers = String::from_utf8_lossy(&buf[..pos]).to_ascii_lowercase();
                content_length = headers
                    .lines()
                    .find_map(|l| l.strip_prefix("content-length:"))
                    .and_then(|v| v.trim().parse().ok())
                    .unwrap_or(0);
            }
        }
        if let Some(pos) = header_end {
            if buf.len() >= pos + 4 + content_length {
                break;
            }
        }
    }
    let raw = String::from_utf8_lossy(&buf).to_string();
    let (head, req_body) = raw.split_once("\r\n\r\n").unwrap_or((raw.as_str(), ""));
    let mut lines = head.lines();
    let start_line = lines.next().unwrap_or_default().to_string();
    let headers = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        .collect();
    record(Recorded {
        start_line,
        headers,
        body: req_body.to_string(),
    });

    let reason = if status == 200 { "OK" } else { "ERR" };
    let response = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len(),
    );
    stream.write_all(response.as_bytes()).expect("write");
}

/// Two vectors returned out of order, each tagged with its input `index` —
/// the response parser must sort them back.
const OUT_OF_ORDER_BODY: &str = r#"{
  "data": [
    {"index": 1, "embedding": [2.0, 2.5]},
    {"index": 0, "embedding": [1.0, 1.5]}
  ],
  "model": "text-embedding-3-small",
  "usage": {"prompt_tokens": 7, "total_tokens": 7}
}"#;

/// One vector for a one-input request.
const ONE_VECTOR_BODY: &str = r#"{
  "data": [{"index": 0, "embedding": [1.0, 1.5]}],
  "model": "text-embedding-3-small",
  "usage": {"prompt_tokens": 3, "total_tokens": 3}
}"#;

fn recorded(seen: &Arc<Mutex<Option<Recorded>>>) -> Recorded {
    seen.lock().unwrap().clone().expect("one request")
}

fn body_of(req: &Recorded) -> serde_json::Value {
    serde_json::from_str(&req.body).expect("json body")
}

/// The whole retirement of the Azure AI Inference route in one request: the
/// path is `/openai/v1/embeddings`, there is no `api-version` query and no
/// `extra-parameters` header, and the key travels as a bearer token rather
/// than in `api-key`.
#[tokio::test]
async fn posts_to_the_openai_v1_route_with_the_key_as_a_bearer_token() {
    let (endpoint, seen) = one_shot_server(200, OUT_OF_ORDER_BODY);
    let client = FoundryEmbeddingClient::new(
        format!("{endpoint}/models"),
        "text-embedding-3-small",
        "secret-key",
    )
    .unwrap();
    assert_eq!(client.service_url(), format!("{endpoint}/openai/v1"));

    let batch = client
        .get_embeddings(vec!["alpha".into(), "beta".into()], None)
        .await
        .expect("embeddings");

    let req = recorded(&seen);
    assert_eq!(req.start_line, "POST /openai/v1/embeddings HTTP/1.1");
    assert!(!req.start_line.contains("api-version"));
    assert_eq!(
        req.headers.get("authorization").map(String::as_str),
        Some("Bearer secret-key")
    );
    assert!(!req.headers.contains_key("api-key"));
    assert!(!req.headers.contains_key("extra-parameters"));

    assert_eq!(
        body_of(&req),
        json!({ "input": ["alpha", "beta"], "model": "text-embedding-3-small" })
    );

    // The service answered out of order; `index` puts it back.
    assert_eq!(batch.embeddings.len(), 2);
    assert_eq!(batch.embeddings[0].vector, vec![1.0, 1.5]);
    assert_eq!(batch.embeddings[1].vector, vec![2.0, 2.5]);
    assert_eq!(
        batch.embeddings[0].model.as_deref(),
        Some("text-embedding-3-small")
    );
    let usage = batch.usage.expect("usage reported");
    assert_eq!(usage.input_token_count, Some(7));
    assert_eq!(usage.total_token_count, Some(7));
}

/// `input_type` and every `extra_parameters` entry arrive as top-level body
/// fields, with no pass-through header: the OpenAI v1 route takes extra
/// fields as they are.
#[tokio::test]
async fn input_type_and_extra_parameters_arrive_top_level_on_the_models_route() {
    let (endpoint, seen) = one_shot_server(200, ONE_VECTOR_BODY);
    let client = FoundryEmbeddingClient::new(format!("{endpoint}/models"), "m", "k").unwrap();

    let mut options = EmbeddingGenerationOptions::new()
        .with_model("custom-model")
        .with_dimensions(512);
    let props = &mut options.additional_properties;
    props.insert("encoding_format".into(), json!("float"));
    props.insert("input_type".into(), json!("document"));
    props.insert("extra_parameters".into(), json!({ "truncate": "END" }));

    client
        .get_embeddings(vec!["alpha".into()], Some(options))
        .await
        .expect("embeddings");

    let req = recorded(&seen);
    assert!(!req.headers.contains_key("extra-parameters"));
    assert_eq!(
        body_of(&req),
        json!({
            "input": ["alpha"],
            "model": "custom-model",
            "dimensions": 512,
            "encoding_format": "float",
            "truncate": "END",
            "input_type": "document",
        })
    );
}

/// The project route sends the same body. Before upstream #10493 it dropped
/// `input_type` and forwarded only `encoding_format`/`user`.
#[tokio::test]
async fn input_type_and_extra_parameters_arrive_top_level_on_the_project_route() {
    let (endpoint, seen) = one_shot_server(200, ONE_VECTOR_BODY);
    // A loopback "project": the derivation keeps a host without the
    // `.services.ai.` marker as it is and replaces the project path.
    let client = FoundryEmbeddingClient::with_project_endpoint(
        &format!("{endpoint}/api/projects/p"),
        "m",
        Arc::new(StaticTokenCredential::new("entra-token")),
    )
    .unwrap();

    let mut options = EmbeddingGenerationOptions::new();
    let props = &mut options.additional_properties;
    props.insert("input_type".into(), json!("query"));
    props.insert("extra_parameters".into(), json!({ "custom": "value" }));

    client
        .get_embeddings(vec!["alpha".into()], Some(options))
        .await
        .expect("embeddings");

    let req = recorded(&seen);
    assert_eq!(req.start_line, "POST /openai/v1/embeddings HTTP/1.1");
    assert_eq!(
        req.headers.get("authorization").map(String::as_str),
        Some("Bearer entra-token")
    );
    assert!(!req.headers.contains_key("extra-parameters"));
    assert_eq!(
        body_of(&req),
        json!({ "input": ["alpha"], "model": "m", "custom": "value", "input_type": "query" })
    );
}

#[tokio::test]
async fn a_token_credential_authenticates_with_a_bearer_header() {
    let (endpoint, seen) = one_shot_server(200, ONE_VECTOR_BODY);
    let client = FoundryEmbeddingClient::with_credential(
        format!("{endpoint}/models"),
        "text-embedding-3-small",
        Arc::new(StaticTokenCredential::new("entra-token")),
    )
    .unwrap();

    client
        .get_embeddings(vec!["alpha".into()], None)
        .await
        .expect("embeddings");

    let req = recorded(&seen);
    assert_eq!(
        req.headers.get("authorization").map(String::as_str),
        Some("Bearer entra-token")
    );
    assert!(!req.headers.contains_key("api-key"));
}

/// A credential that records which audience it was asked for.
#[derive(Clone, Default)]
struct RecordingCredential {
    scopes: Arc<Mutex<Vec<String>>>,
}

#[async_trait::async_trait]
impl agent_framework_azure::TokenCredential for RecordingCredential {
    async fn get_token(&self) -> agent_framework_core::error::Result<String> {
        self.scopes.lock().unwrap().push("<unscoped>".into());
        Ok("unscoped-token".into())
    }

    async fn get_token_for_scope(
        &self,
        scope: &str,
    ) -> agent_framework_core::error::Result<String> {
        self.scopes.lock().unwrap().push(scope.to_string());
        Ok("scoped-token".into())
    }
}

/// Upstream asks the credential for the cognitive-services audience, not the
/// `https://ai.azure.com/.default` project audience the Responses API uses.
/// Asking a real credential for the wrong one yields a token the service
/// rejects, and the failure looks like a permissions problem rather than a
/// scope bug, so this pins that the scope is requested explicitly.
#[tokio::test]
async fn the_credential_is_asked_for_the_cognitive_services_scope() {
    let (endpoint, _seen) = one_shot_server(200, ONE_VECTOR_BODY);
    let credential = RecordingCredential::default();
    let client = FoundryEmbeddingClient::with_credential(
        format!("{endpoint}/models"),
        "m",
        Arc::new(credential.clone()),
    )
    .unwrap();

    client
        .get_embeddings(vec!["alpha".into()], None)
        .await
        .expect("embeddings");

    assert_eq!(
        credential.scopes.lock().unwrap().clone(),
        vec!["https://cognitiveservices.azure.com/.default".to_string()],
    );
}

#[tokio::test]
async fn an_overridden_scope_reaches_the_credential() {
    let (endpoint, _seen) = one_shot_server(200, ONE_VECTOR_BODY);
    let credential = RecordingCredential::default();
    let client = FoundryEmbeddingClient::with_credential(
        format!("{endpoint}/models"),
        "m",
        Arc::new(credential.clone()),
    )
    .unwrap()
    .with_scope("https://sovereign.example/.default");

    client
        .get_embeddings(vec!["alpha".into()], None)
        .await
        .expect("embeddings");

    assert_eq!(
        credential.scopes.lock().unwrap().clone(),
        vec!["https://sovereign.example/.default".to_string()]
    );
}

#[tokio::test]
async fn a_response_without_a_model_falls_back_to_the_requested_one() {
    const NO_MODEL_BODY: &str = r#"{"data": [{"index": 0, "embedding": [0.5]}]}"#;
    let (endpoint, _seen) = one_shot_server(200, NO_MODEL_BODY);
    let client =
        FoundryEmbeddingClient::new(format!("{endpoint}/models"), "client-default", "k").unwrap();

    let batch = client
        .get_embeddings(
            vec!["alpha".into()],
            Some(EmbeddingGenerationOptions::new().with_model("per-request-model")),
        )
        .await
        .expect("embeddings");

    // Upstream stamps `response.model or text_model`.
    assert_eq!(
        batch.embeddings[0].model.as_deref(),
        Some("per-request-model")
    );
}

/// `encoding_format: "base64"` comes back as packed little-endian f32s.
#[tokio::test]
async fn base64_vectors_are_decoded_as_little_endian_f32() {
    // 0.5f32 and -2.0f32, little-endian, base64-encoded.
    const BASE64_BODY: &str = r#"{
      "data": [{"index": 0, "embedding": "AAAAPwAAAMA="}],
      "usage": {"prompt_tokens": 2, "total_tokens": 2}
    }"#;
    let (endpoint, seen) = one_shot_server(200, BASE64_BODY);
    let client = FoundryEmbeddingClient::new(format!("{endpoint}/models"), "m", "k").unwrap();
    let mut options = EmbeddingGenerationOptions::new();
    options
        .additional_properties
        .insert("encoding_format".into(), json!("base64"));

    let batch = client
        .get_embeddings(vec!["alpha".into()], Some(options))
        .await
        .expect("embeddings");

    assert_eq!(
        body_of(&recorded(&seen))["encoding_format"],
        json!("base64")
    );
    assert_eq!(batch[0].vector, vec![0.5, -2.0]);
}

#[tokio::test]
async fn a_429_is_classified_as_a_retryable_service_status() {
    const THROTTLED: &str = r#"{"error": {"message": "rate limited"}}"#;
    let (endpoint, _seen) = one_shot_server(429, THROTTLED);
    let client = FoundryEmbeddingClient::new(format!("{endpoint}/models"), "m", "k").unwrap();

    let err = client
        .get_embeddings(vec!["alpha".into()], None)
        .await
        .expect_err("429 must surface");

    match err {
        agent_framework_core::error::Error::ServiceStatus { status, .. } => {
            assert_eq!(status, 429);
        }
        other => panic!("expected ServiceStatus, got {other:?}"),
    }
}

#[tokio::test]
async fn empty_input_short_circuits_without_a_request() {
    // Nothing is listening on port 1, so any request at all would fail.
    let client = FoundryEmbeddingClient::new("http://127.0.0.1:1/models", "m", "k").unwrap();
    let batch = client.get_embeddings(Vec::new(), None).await.expect("ok");
    assert!(batch.embeddings.is_empty());
    assert!(batch.usage.is_none());
}

/// Images are refused before any request: the text in the same batch must
/// not be sent on its own either (upstream's
/// `test_project_mode_rejects_images_before_sending_text`).
#[tokio::test]
async fn image_input_errors_with_zero_http_calls_on_either_route() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    listener.set_nonblocking(true).unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());

    let models = FoundryEmbeddingClient::new(format!("{endpoint}/models"), "m", "k").unwrap();
    let project = FoundryEmbeddingClient::with_project_endpoint(
        &format!("{endpoint}/api/projects/p"),
        "m",
        Arc::new(StaticTokenCredential::new("t")),
    )
    .unwrap();
    let image = || Content::Data(DataContent::from_bytes(&[0x89, 0x50], "image/png"));

    for client in [models, project] {
        let err = client
            .get_embeddings(vec!["hello".into(), image().into()], None)
            .await
            .expect_err("images are not embeddable here");
        assert!(
            matches!(err, agent_framework_core::error::Error::Content(_)),
            "{err:?}"
        );
        assert!(err.to_string().contains("index 1"), "{err}");
        assert!(
            err.to_string().contains("CohereFoundryEmbeddingClient"),
            "the error should say where image embeddings went: {err}"
        );
    }
    // Nothing ever connected.
    assert!(
        listener.accept().is_err(),
        "no request may be sent for a batch containing an image"
    );

    // A remote image is refused the same way.
    let remote = Content::Uri(agent_framework_core::types::UriContent {
        uri: "https://example.com/cat.png".into(),
        media_type: "image/png".into(),
    });
    let client = FoundryEmbeddingClient::new(format!("{endpoint}/models"), "m", "k").unwrap();
    let err = client
        .get_embeddings(vec![EmbeddingInput::from(remote)], None)
        .await
        .expect_err("remote image");
    assert!(err.to_string().contains("CohereFoundryEmbeddingClient"));
    assert!(listener.accept().is_err());
}

/// A short or padded batch would misalign the caller's data.
#[tokio::test]
async fn a_batch_with_the_wrong_vector_count_errors() {
    let (endpoint, _seen) = one_shot_server(200, OUT_OF_ORDER_BODY);
    let client = FoundryEmbeddingClient::new(format!("{endpoint}/models"), "m", "k").unwrap();
    let err = client
        .get_embeddings(vec!["alpha".into()], None)
        .await
        .expect_err("padded batch");
    assert!(
        err.to_string().contains("2 embeddings for 1 inputs"),
        "{err}"
    );
}
