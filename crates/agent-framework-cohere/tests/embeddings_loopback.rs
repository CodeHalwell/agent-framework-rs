//! Hermetic loopback tests for the Cohere embedding clients: a hand-rolled
//! fake Cohere v2 embed server on a bare `std::net::TcpListener` exercises
//! the real `reqwest` path end to end — the route, the `Authorization`
//! header, the request body, batching, response parsing and error
//! classification. The harness is the one `agent-framework-foundry`'s and
//! `agent-framework-gemini`'s embedding tests use, extended to answer each
//! request from its own body, as upstream's mocked transport does
//! (`tests/cohere/conftest.py`).

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};

use agent_framework_azure::TokenCredential;
use agent_framework_cohere::{
    CohereEmbeddingClient, CohereEmbeddingOptions, CohereFoundryEmbeddingClient, CohereInputType,
    DEFAULT_SCOPE,
};
use agent_framework_core::client::EmbeddingClient;
use agent_framework_core::error::Error;
use agent_framework_core::types::{
    Content, DataContent, EmbeddingGenerationOptions, EmbeddingInput, UriContent,
};
use serde_json::{json, Value};

/// One recorded request: its start-line, headers (lowercased names), body.
#[derive(Clone, Debug)]
struct Recorded {
    start_line: String,
    headers: HashMap<String, String>,
    body: String,
}

impl Recorded {
    fn json(&self) -> Value {
        serde_json::from_str(&self.body).expect("json body")
    }

    fn authorization(&self) -> Option<&str> {
        self.headers.get("authorization").map(String::as_str)
    }
}

/// A response: status, extra headers, body.
type Reply = (u16, Vec<(String, String)>, String);

/// Serve `count` requests, answering each with `handler(request)` and
/// recording it.
fn server(
    count: usize,
    handler: impl Fn(&Recorded) -> Reply + Send + 'static,
) -> (String, Arc<Mutex<Vec<Recorded>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().unwrap();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_writer = seen.clone();
    std::thread::spawn(move || {
        for _ in 0..count {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let request = read_request(&mut stream);
            let reply = handler(&request);
            seen_writer.lock().unwrap().push(request);
            write_reply(&mut stream, reply);
        }
    });
    (format!("http://{addr}"), seen)
}

/// Upstream's fake: one vector per input (`[0.1 * (i + 1), 0.2]`) and
/// billed units of 3 input tokens and 5 image tokens per request.
fn cohere_ok(request: &Recorded) -> Reply {
    let inputs = request.json()["inputs"].as_array().map_or(0, Vec::len);
    let vectors: Vec<Value> = (0..inputs)
        .map(|i| json!([0.1 * (i as f64 + 1.0), 0.2]))
        .collect();
    let body = json!({
        "id": "embed-1",
        "response_type": "embeddings_by_type",
        "embeddings": { "float": vectors },
        "meta": { "billed_units": { "input_tokens": 3, "image_tokens": 5, "images": 1 } },
    });
    (200, Vec::new(), body.to_string())
}

fn read_request(stream: &mut TcpStream) -> Recorded {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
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
    let (head, body) = raw.split_once("\r\n\r\n").unwrap_or((raw.as_str(), ""));
    let mut lines = head.lines();
    let start_line = lines.next().unwrap_or_default().to_string();
    let headers = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        .collect();
    Recorded {
        start_line,
        headers,
        body: body.to_string(),
    }
}

fn write_reply(stream: &mut TcpStream, (status, headers, body): Reply) {
    let reason = if status == 200 { "OK" } else { "ERR" };
    let extra: String = headers
        .iter()
        .map(|(k, v)| format!("{k}: {v}\r\n"))
        .collect();
    let response = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\n{extra}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len(),
    );
    stream.write_all(response.as_bytes()).expect("write");
}

/// A bound listener nothing answers on, for asserting that no request is
/// ever sent: `accept` on it fails unless something connected.
fn silent_listener() -> (String, TcpListener) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    listener.set_nonblocking(true).unwrap();
    (
        format!("http://{}", listener.local_addr().unwrap()),
        listener,
    )
}

fn png() -> Content {
    Content::Data(DataContent::from_bytes(
        &[0x89, 0x50, 0x4e, 0x47],
        "image/png",
    ))
}

/// Upstream's `test_text_image_and_combined_inputs`.
#[tokio::test]
async fn text_image_and_combined_inputs_reach_the_wire_as_content_parts() {
    let (base_url, seen) = server(1, cohere_ok);
    let client = CohereEmbeddingClient::new("test-key", "embed-v4.0").with_base_url(&base_url);
    let image = png();
    let Content::Data(data) = &image else {
        unreachable!()
    };
    let uri = data.uri.clone();

    let batch = client
        .get_embeddings(
            vec![
                "plain text".into(),
                Content::text("text content").into(),
                image.clone().into(),
                EmbeddingInput::new(vec![Content::text("caption"), image]),
            ],
            None,
        )
        .await
        .expect("embeddings");

    assert_eq!(batch.len(), 4);
    assert_eq!(batch[0].vector, vec![0.1, 0.2]);
    assert_eq!(batch[0].dimensions(), 2);
    assert_eq!(batch[3].vector, vec![0.4, 0.2]);
    assert!(batch
        .iter()
        .all(|e| e.model.as_deref() == Some("embed-v4.0")));
    // 3 input tokens + 5 image tokens: both are model input.
    let usage = batch.usage.as_ref().expect("usage");
    assert_eq!(usage.input_token_count, Some(8));
    assert_eq!(usage.output_token_count, None);

    let requests = seen.lock().unwrap().clone();
    assert_eq!(requests.len(), 1);
    let req = &requests[0];
    assert_eq!(req.start_line, "POST /v2/embed HTTP/1.1");
    assert_eq!(req.authorization(), Some("Bearer test-key"));
    assert!(req
        .headers
        .get("user-agent")
        .is_some_and(|ua| ua.contains("agent-framework-cohere")));
    let body = req.json();
    assert_eq!(body["model"], json!("embed-v4.0"));
    assert_eq!(body["input_type"], json!("search_document"));
    assert_eq!(body["embedding_types"], json!(["float"]));
    assert!(body.get("output_dimension").is_none());
    assert!(body.get("truncate").is_none());
    assert!(body.get("max_tokens").is_none());
    let contents: Vec<Value> = body["inputs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["content"].clone())
        .collect();
    assert_eq!(
        contents,
        vec![
            json!([{ "type": "text", "text": "plain text" }]),
            json!([{ "type": "text", "text": "text content" }]),
            json!([{ "type": "image_url", "image_url": { "url": uri } }]),
            json!([
                { "type": "text", "text": "caption" },
                { "type": "image_url", "image_url": { "url": uri } },
            ]),
        ]
    );
    assert!(uri.starts_with("data:image/png;base64,"));
}

/// Upstream's `test_large_input_is_split_into_batches`: 97 inputs are 96 + 1,
/// sent in order, with the vectors concatenated and the usage summed.
#[tokio::test]
async fn a_large_batch_is_split_into_requests_of_96() {
    let (base_url, seen) = server(2, cohere_ok);
    let client = CohereEmbeddingClient::new("k", "embed-v4.0").with_base_url(&base_url);

    let batch = client
        .get_embeddings((0..97).map(|i| format!("text {i}").into()).collect(), None)
        .await
        .expect("embeddings");

    let requests = seen.lock().unwrap().clone();
    let sizes: Vec<usize> = requests
        .iter()
        .map(|r| r.json()["inputs"].as_array().unwrap().len())
        .collect();
    assert_eq!(sizes, vec![96, 1]);
    assert_eq!(
        requests[1].json()["inputs"][0]["content"][0]["text"],
        json!("text 96"),
        "the second request carries the last input"
    );
    assert_eq!(batch.len(), 97);
    // The 97th vector is the first of the second response.
    assert_eq!(batch[96].vector, vec![0.1, 0.2]);
    assert_eq!(batch[95].vector[0], (0.1f64 * 96.0) as f32);
    assert_eq!(batch.usage.unwrap().input_token_count, Some(16));
}

/// Upstream's `test_options_are_mapped`, on the wire, with a per-call model.
#[tokio::test]
async fn options_and_a_per_call_model_reach_the_wire() {
    let (base_url, seen) = server(1, cohere_ok);
    let client = CohereEmbeddingClient::new("k", "embed-v4.0").with_base_url(&base_url);

    let options = EmbeddingGenerationOptions::new()
        .with_model("embed-other")
        .with_dimensions(256)
        .with_input_type(CohereInputType::SearchQuery)
        .with_truncate(agent_framework_cohere::CohereTruncate::End)
        .with_max_tokens(128);
    let batch = client
        .get_embeddings(vec!["query".into()], Some(options))
        .await
        .expect("embeddings");

    let body = seen.lock().unwrap()[0].json();
    assert_eq!(body["model"], json!("embed-other"));
    assert_eq!(body["input_type"], json!("search_query"));
    assert_eq!(body["output_dimension"], json!(256));
    assert_eq!(body["truncate"], json!("END"));
    assert_eq!(body["max_tokens"], json!(128));
    assert_eq!(batch[0].model.as_deref(), Some("embed-other"));
}

/// Upstream's `test_remote_image_url_raises`: Cohere takes inline images
/// only, so a remote URL is refused, naming the input, with nothing sent.
#[tokio::test]
async fn a_remote_image_url_is_refused_before_any_request() {
    let (base_url, listener) = silent_listener();
    let client = CohereEmbeddingClient::new("k", "embed-v4.0").with_base_url(base_url);
    let remote = Content::Uri(UriContent {
        uri: "https://example.com/cat.jpg".into(),
        media_type: "image/jpeg".into(),
    });

    let err = client
        .get_embeddings(vec!["fine".into(), remote.into()], None)
        .await
        .expect_err("remote image");

    assert!(matches!(err, Error::Content(_)), "{err:?}");
    assert!(
        err.to_string().contains("index 1") && err.to_string().contains("base64 data URI"),
        "{err}"
    );
    assert!(listener.accept().is_err(), "no request may be sent");
}

/// A bad input late in a batch larger than one request must not leave the
/// earlier requests already sent.
#[tokio::test]
async fn a_bad_input_in_a_later_chunk_sends_nothing() {
    let (base_url, listener) = silent_listener();
    let client = CohereEmbeddingClient::new("k", "embed-v4.0").with_base_url(base_url);
    let mut values: Vec<EmbeddingInput> = (0..100).map(|i| format!("t{i}").into()).collect();
    values.push(EmbeddingInput::new(Vec::new()));

    let err = client.get_embeddings(values, None).await.unwrap_err();
    assert!(err.to_string().contains("index 100"), "{err}");
    assert!(listener.accept().is_err(), "no request may be sent");
}

#[tokio::test]
async fn empty_input_short_circuits_without_a_request() {
    let (base_url, listener) = silent_listener();
    let client = CohereEmbeddingClient::new("k", "embed-v4.0").with_base_url(base_url);
    let batch = client.get_embeddings(Vec::new(), None).await.unwrap();
    assert!(batch.is_empty());
    assert!(batch.usage.is_none());
    assert!(listener.accept().is_err());
}

/// Upstream's `test_count_mismatch_raises`.
#[tokio::test]
async fn a_vector_count_mismatch_is_an_invalid_response() {
    let (base_url, _seen) = server(1, |_| {
        (
            200,
            Vec::new(),
            json!({ "embeddings": { "float": [[0.1]] } }).to_string(),
        )
    });
    let client = CohereEmbeddingClient::new("k", "embed-v4.0").with_base_url(&base_url);

    let err = client
        .get_embeddings(vec!["a".into(), "b".into()], None)
        .await
        .expect_err("mismatch");
    assert!(
        err.to_string().contains("1 float embeddings for 2 inputs"),
        "{err}"
    );
}

#[tokio::test]
async fn usage_is_omitted_when_no_units_are_billed() {
    let (base_url, _seen) = server(1, |_| {
        (
            200,
            Vec::new(),
            json!({ "embeddings": { "float": [[0.5, 0.5]] } }).to_string(),
        )
    });
    let client = CohereEmbeddingClient::new("k", "embed-v4.0").with_base_url(&base_url);
    let batch = client.get_embeddings(vec!["a".into()], None).await.unwrap();
    assert!(batch.usage.is_none());
}

/// Upstream's `test_api_errors_are_mapped` and
/// `test_older_model_image_limit_is_reported_by_service`: the service's own
/// message reaches the caller.
#[tokio::test]
async fn http_errors_are_classified_with_the_service_message() {
    for (status, expect) in [
        (401u16, "auth"),
        (403, "auth"),
        (400, "request"),
        (429, "status"),
        (500, "status"),
    ] {
        let (base_url, _seen) = server(1, move |_| {
            (
                status,
                vec![("Retry-After".into(), "7".into())],
                json!({ "message": "total number of images must be at most 1" }).to_string(),
            )
        });
        let client = CohereEmbeddingClient::new("k", "embed-v4.0").with_base_url(&base_url);
        let err = client
            .get_embeddings(vec!["a".into()], None)
            .await
            .expect_err("error status");
        let matched = match expect {
            "auth" => matches!(err, Error::ServiceInvalidAuth { .. }),
            "request" => matches!(err, Error::ServiceInvalidRequest { .. }),
            _ => matches!(err, Error::ServiceStatus { .. }),
        };
        assert!(matched, "{status}: {err:?}");
        assert!(
            err.to_string().contains(&format!("status {status}")),
            "{err}"
        );
        assert!(
            err.to_string()
                .contains("total number of images must be at most 1"),
            "{err}"
        );
        if expect == "status" {
            assert_eq!(err.retry_after(), Some(7.0), "{status}");
        }
    }
}

/// The token-safety property upstream pins with
/// `test_foundry_token_is_not_sent_on_cross_origin_redirect`: a redirect to
/// another origin is followed, but without the `Authorization` header.
/// `reqwest` strips it when the host or port changes; this pins that the
/// client keeps that default rather than, say, re-adding the header itself.
/// It uses the key path because the Entra path refuses plain-HTTP loopback
/// URLs, but both put the bearer token in the same header.
#[tokio::test]
async fn a_bearer_token_is_not_sent_on_a_cross_origin_redirect() {
    let (other_origin, redirected) = server(1, cohere_ok);
    let location = format!("{other_origin}/v2/embed");
    let (base_url, first) = server(1, move |_| {
        (
            307,
            vec![("Location".into(), location.clone())],
            String::new(),
        )
    });
    let client = CohereFoundryEmbeddingClient::with_key(&base_url, "foundry-key", "embed-v-4-0");

    let batch = client
        .get_embeddings(vec!["hello".into()], None)
        .await
        .expect("the redirect is followed");
    assert_eq!(batch.len(), 1);

    assert_eq!(
        first.lock().unwrap()[0].authorization(),
        Some("Bearer foundry-key")
    );
    let redirected = redirected.lock().unwrap().clone();
    assert_eq!(redirected.len(), 1, "the redirect was followed");
    assert_eq!(redirected[0].start_line, "POST /v2/embed HTTP/1.1");
    assert_eq!(
        redirected[0].authorization(),
        None,
        "the token must not follow the redirect to another origin"
    );
}

/// Upstream's `test_foundry_resource_builds_base_url` and
/// `test_foundry_injected_client`, on the wire: the Foundry route is the
/// Cohere route under `/providers/cohere`, keyed by bearer token.
#[tokio::test]
async fn the_foundry_client_posts_under_providers_cohere_with_its_key() {
    let (base_url, seen) = server(1, cohere_ok);
    let client = CohereFoundryEmbeddingClient::with_key(
        format!("{base_url}/providers/cohere/"),
        "foundry-key",
        "embed-v-4-0",
    );

    let batch = client
        .get_embeddings(vec!["hello".into(), png().into()], None)
        .await
        .expect("embeddings");
    assert_eq!(batch.len(), 2);

    let req = seen.lock().unwrap()[0].clone();
    assert_eq!(req.start_line, "POST /providers/cohere/v2/embed HTTP/1.1");
    assert_eq!(req.authorization(), Some("Bearer foundry-key"));
    assert_eq!(req.json()["model"], json!("embed-v-4-0"));
}

/// A credential that records each scope it is asked for, and can fail.
#[derive(Clone, Default)]
struct RecordingCredential {
    scopes: Arc<Mutex<Vec<String>>>,
    fail: bool,
}

#[async_trait::async_trait]
impl TokenCredential for RecordingCredential {
    async fn get_token(&self) -> agent_framework_core::error::Result<String> {
        self.get_token_for_scope("<unscoped>").await
    }

    async fn get_token_for_scope(
        &self,
        scope: &str,
    ) -> agent_framework_core::error::Result<String> {
        self.scopes.lock().unwrap().push(scope.to_string());
        if self.fail {
            Err(Error::Configuration("token acquisition failed".into()))
        } else {
            Ok("entra-token".into())
        }
    }
}

/// Upstream's `test_foundry_token_provider_rejects_http`: an Entra token is
/// never minted for, let alone sent to, a plain-HTTP endpoint.
#[tokio::test]
async fn an_entra_credential_refuses_a_non_https_url_before_fetching_a_token() {
    let (base_url, listener) = silent_listener();
    let credential = RecordingCredential::default();
    let client = CohereFoundryEmbeddingClient::with_credential(
        base_url,
        Arc::new(credential.clone()),
        "embed-v-4-0",
    );

    let err = client
        .get_embeddings(vec!["hello".into()], None)
        .await
        .expect_err("http is refused");

    assert!(matches!(err, Error::Configuration(_)), "{err:?}");
    assert!(
        err.to_string().contains("requires an HTTPS endpoint"),
        "{err}"
    );
    assert!(
        credential.scopes.lock().unwrap().is_empty(),
        "no token may be fetched"
    );
    assert!(listener.accept().is_err(), "no request may be sent");
}

/// Upstream's `test_foundry_token_provider_failure_does_not_send_request`.
/// The URL is HTTPS on a silent loopback port: a request, had one been
/// made, would show up as a connection.
#[tokio::test]
async fn a_token_failure_sends_no_request() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let base_url = format!("https://{}", listener.local_addr().unwrap());
    let credential = RecordingCredential {
        fail: true,
        ..Default::default()
    };
    let client = CohereFoundryEmbeddingClient::with_credential(
        base_url,
        Arc::new(credential.clone()),
        "embed-v-4-0",
    );

    let err = client
        .get_embeddings(vec!["hello".into()], None)
        .await
        .expect_err("token failure");
    assert!(
        err.to_string().contains("token acquisition failed"),
        "{err}"
    );
    // Asked once, for the data-plane scope.
    assert_eq!(
        credential.scopes.lock().unwrap().clone(),
        vec![DEFAULT_SCOPE.to_string()]
    );
    assert!(listener.accept().is_err(), "no request may be sent");
}
