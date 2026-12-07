//! The Cohere v2 embed client, and the request engine both clients share.
//!
//! Rust equivalent of upstream's `RawCohereEmbeddingClient`
//! (`agent_framework_cohere/_embedding_client.py`). Upstream goes through
//! the `cohere` SDK's `AsyncClientV2.embed`; this speaks the same REST route
//! directly (`POST {base_url}/v2/embed`), as the other provider crates here
//! speak theirs, so the crate takes on no SDK.
//!
//! # Inputs
//!
//! Each [`EmbeddingInput`] becomes one entry of the request's `inputs`
//! array, and so one vector. Its items become that entry's `content` parts,
//! in order:
//!
//! - a [`Content::Text`] item becomes `{"type": "text", "text": …}`;
//! - an image, meaning a [`Content::Data`] or [`Content::Uri`] with an
//!   `image/*` media type whose URI is a `data:` URI, becomes
//!   `{"type": "image_url", "image_url": {"url": "data:…"}}`.
//!
//! So a single text, a single image, and a text-and-image pair embedded as
//! *one* vector are all one input each, which is what lets a multimodal
//! model such as `embed-v4.0` put them in one vector space.
//!
//! Anything else is refused before any request is sent, with an error
//! naming the input's index: an input with no items, a non-image media
//! type, and an image at a **remote** URL. Cohere's embed API takes images
//! inline only, so a remote URL would be rejected by the service anyway;
//! refusing it here says how to fix it (fetch the bytes and use
//! [`DataContent::from_bytes`](agent_framework_core::types::DataContent::from_bytes)).
//!
//! # Options
//!
//! | Option | Wire field | Default |
//! | --- | --- | --- |
//! | [`EmbeddingGenerationOptions::model`] | `model` | the client's model |
//! | [`EmbeddingGenerationOptions::dimensions`] | `output_dimension` | not sent |
//! | `input_type` ([`CohereEmbeddingOptions::with_input_type`]) | `input_type` | `search_document` |
//! | `truncate` ([`CohereEmbeddingOptions::with_truncate`]) | `truncate` | not sent |
//! | `max_tokens` ([`CohereEmbeddingOptions::with_max_tokens`]) | `max_tokens` | not sent |
//!
//! `embedding_types` is always `["float"]`, the one vector type the core
//! [`Embedding`] holds. `input_type` defaults to `search_document`, as
//! upstream's does: it is the right choice when indexing, which is the
//! common case. A search query wants `search_query`, since Cohere conditions
//! the vector on it. The three string options are checked against the
//! values Cohere accepts before any request is sent, so a typo is reported
//! where it was made rather than as a 400.
//!
//! # Batching
//!
//! Cohere accepts at most [`COHERE_MAX_INPUTS_PER_REQUEST`] inputs per
//! request. A larger batch is split into consecutive requests, sent one
//! after another, and the vectors are concatenated in input order. Each
//! response must hold exactly one float vector per input it was sent;
//! anything else is an invalid response, since a short or padded batch
//! would silently pair vectors with the wrong inputs.
//!
//! # Usage
//!
//! Cohere bills text and image tokens separately
//! (`meta.billed_units.input_tokens` and `.image_tokens`). Both are model
//! input, so the batch's [`UsageDetails::input_token_count`] is their sum
//! across every request. Usage is omitted when no response reported either.
//!
//! # Errors
//!
//! | Status | Error |
//! | --- | --- |
//! | 401, 403 | [`Error::ServiceInvalidAuth`] |
//! | 429 | [`Error::ServiceStatus`], with `Retry-After` |
//! | other 4xx | [`Error::ServiceInvalidRequest`] |
//! | anything else | [`Error::ServiceStatus`], with `Retry-After` |
//!
//! The response body is included in the message, truncated to 2000
//! characters as upstream truncates it. Upstream maps 429 to an invalid
//! request like any other 4xx; here it stays a retryable
//! [`Error::ServiceStatus`] carrying its `Retry-After`, as every sibling
//! client in this workspace classifies it, so a retrying wrapper can wait
//! as long as the service asks.

use std::sync::Arc;

use agent_framework_azure::TokenCredential;
use agent_framework_core::client::EmbeddingClient;
use agent_framework_core::error::{Error, Result};
use agent_framework_core::types::{
    Content, Embedding, EmbeddingGenerationOptions, EmbeddingInput, GeneratedEmbeddings,
    UsageDetails,
};
use serde_json::{json, Map, Value};

/// The Cohere API's base URL.
pub const COHERE_API_BASE_URL: &str = "https://api.cohere.com";
/// The most inputs Cohere's embed API accepts in one request.
pub const COHERE_MAX_INPUTS_PER_REQUEST: usize = 96;

/// The Cohere API key.
pub const COHERE_API_KEY_ENV: &str = "COHERE_API_KEY";
/// The embedding model (or, for Foundry, the deployment) name.
pub const COHERE_EMBEDDING_MODEL_ENV: &str = "COHERE_EMBEDDING_MODEL";
/// A base URL override for [`CohereEmbeddingClient`].
pub const COHERE_BASE_URL_ENV: &str = "COHERE_BASE_URL";

/// The longest slice of an error body kept in an error message, as
/// upstream's `str(ex.body)[:2000]`. An HTML error page from a proxy can be
/// far longer, and none of it past this point helps.
const MAX_ERROR_BODY_CHARS: usize = 2000;

const INPUT_TYPE_KEY: &str = "input_type";
const TRUNCATE_KEY: &str = "truncate";
const MAX_TOKENS_KEY: &str = "max_tokens";

/// How the vectors will be used, which Cohere conditions them on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CohereInputType {
    /// Documents being indexed for search. The default.
    SearchDocument,
    /// Queries searched against indexed documents.
    SearchQuery,
    /// Inputs to a text classifier.
    Classification,
    /// Inputs being grouped by similarity.
    Clustering,
    /// Image inputs, for models that require it.
    Image,
}

impl CohereInputType {
    /// Every input type, in wire-name order of the docs.
    pub const ALL: [CohereInputType; 5] = [
        Self::SearchDocument,
        Self::SearchQuery,
        Self::Classification,
        Self::Clustering,
        Self::Image,
    ];

    /// The wire name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SearchDocument => "search_document",
            Self::SearchQuery => "search_query",
            Self::Classification => "classification",
            Self::Clustering => "clustering",
            Self::Image => "image",
        }
    }
}

/// How an input over the model's token limit is handled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CohereTruncate {
    /// Refuse the input.
    None,
    /// Drop tokens from the start.
    Start,
    /// Drop tokens from the end.
    End,
}

impl CohereTruncate {
    /// Every mode.
    pub const ALL: [CohereTruncate; 3] = [Self::None, Self::Start, Self::End];

    /// The wire name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "NONE",
            Self::Start => "START",
            Self::End => "END",
        }
    }
}

/// Typed setters for the Cohere options on [`EmbeddingGenerationOptions`],
/// mirroring upstream's `CohereEmbeddingOptions`.
///
/// They write `input_type`, `truncate` and `max_tokens` into
/// [`EmbeddingGenerationOptions::additional_properties`], so the same keys
/// set by hand (from a config file, say) work too.
pub trait CohereEmbeddingOptions: Sized {
    /// Set how the vectors will be used. Defaults to
    /// [`CohereInputType::SearchDocument`].
    fn with_input_type(self, input_type: CohereInputType) -> Self;
    /// Set how over-long inputs are handled.
    fn with_truncate(self, truncate: CohereTruncate) -> Self;
    /// Set the most tokens embedded per input.
    fn with_max_tokens(self, max_tokens: u32) -> Self;
}

impl CohereEmbeddingOptions for EmbeddingGenerationOptions {
    fn with_input_type(mut self, input_type: CohereInputType) -> Self {
        self.additional_properties
            .insert(INPUT_TYPE_KEY.into(), json!(input_type.as_str()));
        self
    }

    fn with_truncate(mut self, truncate: CohereTruncate) -> Self {
        self.additional_properties
            .insert(TRUNCATE_KEY.into(), json!(truncate.as_str()));
        self
    }

    fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.additional_properties
            .insert(MAX_TOKENS_KEY.into(), json!(max_tokens));
        self
    }
}

/// How a request authenticates.
#[derive(Clone)]
pub(crate) enum Auth {
    /// `Authorization: Bearer <key>`: a Cohere API key, or a Foundry
    /// resource key.
    Key(String),
    /// `Authorization: Bearer <token>`, a Microsoft Entra ID token fetched
    /// for `scope` before each request.
    Credential {
        credential: Arc<dyn TokenCredential>,
        scope: String,
    },
}

/// The request engine behind both clients: one wire format, one base URL,
/// one way to authenticate.
#[derive(Clone)]
pub(crate) struct Engine {
    http: reqwest::Client,
    /// Without a trailing slash.
    pub(crate) base_url: String,
    pub(crate) model: String,
    pub(crate) auth: Auth,
}

impl Engine {
    pub(crate) fn new(base_url: impl Into<String>, model: impl Into<String>, auth: Auth) -> Self {
        Self {
            http: crate::http_client(),
            base_url: base_url.into().trim_end_matches('/').to_string(),
            model: model.into(),
            auth,
        }
    }

    pub(crate) fn url(&self) -> String {
        format!("{}/v2/embed", self.base_url)
    }

    /// Everything in the request body except `inputs`, which differs per
    /// batch. Fails on an option Cohere would reject, before any request.
    pub(crate) fn base_request(
        &self,
        options: Option<&EmbeddingGenerationOptions>,
    ) -> Result<Map<String, Value>> {
        let model = options
            .and_then(|o| o.model.as_deref())
            .filter(|m| !m.trim().is_empty())
            .unwrap_or(&self.model);
        if model.trim().is_empty() {
            return Err(Error::Configuration(
                "a Cohere embedding model is required, either on the client or in the options"
                    .into(),
            ));
        }
        let properties = options.map(|o| &o.additional_properties);
        let string_option = |key: &str, allowed: &[&str]| -> Result<Option<String>> {
            match properties.and_then(|p| p.get(key)) {
                None | Some(Value::Null) => Ok(None),
                Some(Value::String(s)) if s.is_empty() => Ok(None),
                Some(Value::String(s)) if allowed.contains(&s.as_str()) => Ok(Some(s.clone())),
                Some(other) => Err(Error::Configuration(format!(
                    "invalid Cohere `{key}` option {other}: expected one of {}",
                    allowed.join(", ")
                ))),
            }
        };
        let input_types = CohereInputType::ALL.map(CohereInputType::as_str);
        let truncates = CohereTruncate::ALL.map(CohereTruncate::as_str);

        let mut request = Map::new();
        request.insert("model".into(), json!(model));
        request.insert(
            "input_type".into(),
            json!(string_option(INPUT_TYPE_KEY, &input_types)?
                .unwrap_or_else(|| CohereInputType::SearchDocument.as_str().into())),
        );
        request.insert("embedding_types".into(), json!(["float"]));
        // Zero is treated as unset, as upstream's truthiness check does.
        if let Some(dimensions) = options.and_then(|o| o.dimensions).filter(|d| *d > 0) {
            request.insert("output_dimension".into(), json!(dimensions));
        }
        if let Some(truncate) = string_option(TRUNCATE_KEY, &truncates)? {
            request.insert("truncate".into(), json!(truncate));
        }
        match properties.and_then(|p| p.get(MAX_TOKENS_KEY)) {
            None | Some(Value::Null) => {}
            Some(value) => match value.as_u64() {
                Some(0) => {}
                Some(max_tokens) => {
                    request.insert("max_tokens".into(), json!(max_tokens));
                }
                None => {
                    return Err(Error::Configuration(format!(
                        "invalid Cohere `max_tokens` option {value}: expected a positive integer"
                    )))
                }
            },
        }
        Ok(request)
    }

    /// Embed `values`, batching as the [module docs](self) describe.
    pub(crate) async fn embed(
        &self,
        values: Vec<EmbeddingInput>,
        options: Option<EmbeddingGenerationOptions>,
    ) -> Result<GeneratedEmbeddings> {
        // Upstream returns an empty batch without calling the service.
        if values.is_empty() {
            return Ok(GeneratedEmbeddings::new(Vec::new()));
        }
        let request = self.base_request(options.as_ref())?;
        let model = request["model"].as_str().unwrap_or_default().to_string();
        // Every input is converted before the first request, so a bad one
        // late in a large batch cannot leave earlier batches already sent.
        let inputs = values
            .into_iter()
            .enumerate()
            .map(|(index, value)| to_embed_input(value, index))
            .collect::<Result<Vec<_>>>()?;

        let mut vectors = Vec::with_capacity(inputs.len());
        let (mut input_tokens, mut image_tokens) = (None::<u64>, None::<u64>);
        for batch in inputs.chunks(COHERE_MAX_INPUTS_PER_REQUEST) {
            let mut body = request.clone();
            body.insert("inputs".into(), Value::Array(batch.to_vec()));
            let response = self.post(Value::Object(body)).await?;

            let batch_vectors = parse_float_embeddings(&response, batch.len())?;
            vectors.extend(batch_vectors);
            let billed = &response["meta"]["billed_units"];
            if let Some(tokens) = token_count(&billed["input_tokens"]) {
                *input_tokens.get_or_insert(0) += tokens;
            }
            if let Some(tokens) = token_count(&billed["image_tokens"]) {
                *image_tokens.get_or_insert(0) += tokens;
            }
        }

        let mut result = GeneratedEmbeddings::new(
            vectors
                .into_iter()
                .map(|vector| Embedding {
                    vector,
                    model: Some(model.clone()),
                })
                .collect(),
        );
        if input_tokens.is_some() || image_tokens.is_some() {
            result.usage = Some(UsageDetails {
                input_token_count: Some(input_tokens.unwrap_or(0) + image_tokens.unwrap_or(0)),
                ..Default::default()
            });
        }
        Ok(result)
    }

    /// The `Authorization` header value for one request.
    async fn authorization(&self) -> Result<String> {
        match &self.auth {
            Auth::Key(key) => Ok(format!("Bearer {key}")),
            Auth::Credential { credential, scope } => {
                // Checked before the token is fetched, so a token is never
                // minted for a request that would carry it in clear text.
                if !self
                    .base_url
                    .get(..8)
                    .is_some_and(|s| s.eq_ignore_ascii_case("https://"))
                {
                    return Err(Error::Configuration(format!(
                        "Microsoft Entra ID authentication requires an HTTPS endpoint, not {:?}",
                        self.base_url
                    )));
                }
                let token = credential.get_token_for_scope(scope).await?;
                if token.trim().is_empty() {
                    return Err(Error::Configuration(
                        "the Microsoft Entra ID credential returned an empty token".into(),
                    ));
                }
                Ok(format!("Bearer {token}"))
            }
        }
    }

    async fn post(&self, body: Value) -> Result<Value> {
        let authorization = self.authorization().await?;
        let resp = self
            .http
            .post(self.url())
            .header(reqwest::header::AUTHORIZATION, authorization)
            .json(&body)
            .send()
            .await
            .map_err(|e| {
                Error::service(format!(
                    "Cohere embeddings request failed: {}",
                    agent_framework_core::error::error_chain(&e)
                ))
            })?;

        let status = resp.status();
        if !status.is_success() {
            let retry_after = parse_retry_after(resp.headers());
            let text = resp.text().await.unwrap_or_default();
            return Err(classify_error(status.as_u16(), &text, retry_after));
        }
        resp.json()
            .await
            .map_err(|e| Error::service(format!("Cohere returned an invalid JSON response: {e}")))
    }
}

/// Map an HTTP failure onto this workspace's error variants; see the
/// [module docs](self).
pub(crate) fn classify_error(status: u16, body: &str, retry_after: Option<f64>) -> Error {
    let body: String = body.chars().take(MAX_ERROR_BODY_CHARS).collect();
    let message = format!("Cohere embeddings request failed with status {status}: {body}");
    match status {
        401 | 403 => Error::service_invalid_auth(message),
        429 => Error::service_status(status, message, retry_after),
        400..=499 => Error::service_invalid_request(message),
        _ => Error::service_status(status, message, retry_after),
    }
}

/// Parse a `Retry-After` header in its seconds form, as the sibling clients
/// do. A date-form or unparseable value is treated as absent.
fn parse_retry_after(headers: &reqwest::header::HeaderMap) -> Option<f64> {
    headers
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|s| s.is_finite() && *s >= 0.0)
}

/// A billed-unit count. Cohere reports them as numbers that may carry a
/// fractional part (`3.0`), so both integer and float forms are read.
fn token_count(value: &Value) -> Option<u64> {
    value
        .as_u64()
        .or_else(|| value.as_f64().filter(|f| *f >= 0.0).map(|f| f as u64))
}

/// Read `embeddings.float`, requiring exactly `expected` vectors.
fn parse_float_embeddings(response: &Value, expected: usize) -> Result<Vec<Vec<f32>>> {
    let invalid = |received: &str| {
        Error::service(format!(
            "invalid Cohere response: Cohere returned {received} float embeddings for {expected} \
             inputs"
        ))
    };
    let Some(rows) = response["embeddings"]["float"].as_array() else {
        return Err(invalid("no"));
    };
    if rows.len() != expected {
        return Err(invalid(&rows.len().to_string()));
    }
    rows.iter()
        .enumerate()
        .map(|(i, row)| {
            let values = row.as_array().ok_or_else(|| {
                Error::service(format!(
                    "invalid Cohere response: float embedding {i} is not an array"
                ))
            })?;
            values
                .iter()
                .map(|v| {
                    v.as_f64().map(|f| f as f32).ok_or_else(|| {
                        Error::service(format!(
                            "invalid Cohere response: float embedding {i} holds a non-number"
                        ))
                    })
                })
                .collect()
        })
        .collect()
}

/// Whether a media type names an image.
fn is_image_media_type(media_type: &str) -> bool {
    media_type.starts_with("image/")
}

/// One content item as a Cohere `content` part, or an error naming the
/// input's `index`.
fn to_content_part(content: Content, index: usize) -> Result<Value> {
    let image_part = |uri: String| -> Result<Value> {
        if !uri.starts_with("data:") {
            return Err(Error::Content(format!(
                "image content at index {index} must be a base64 data URI; Cohere does not \
                 fetch remote images. Load the bytes and use DataContent::from_bytes to embed \
                 them"
            )));
        }
        Ok(json!({ "type": "image_url", "image_url": { "url": uri } }))
    };
    match content {
        Content::Text(t) => Ok(json!({ "type": "text", "text": t.text })),
        Content::Data(d) if d.media_type.as_deref().is_some_and(is_image_media_type) => {
            image_part(d.uri)
        }
        Content::Uri(u) if is_image_media_type(&u.media_type) => image_part(u.uri),
        other => {
            let media_type = match &other {
                Content::Data(d) => d.media_type.clone().unwrap_or_default(),
                Content::Uri(u) => u.media_type.clone(),
                _ => String::new(),
            };
            Err(Error::Content(format!(
                "unsupported content at index {index} (media type {media_type:?}): expected \
                 text, or an image (a media type starting with \"image/\")"
            )))
        }
    }
}

/// One input as a Cohere `inputs[]` entry.
fn to_embed_input(value: EmbeddingInput, index: usize) -> Result<Value> {
    if value.contents.is_empty() {
        return Err(Error::Content(format!(
            "the embedding input at index {index} has no content"
        )));
    }
    let parts = value
        .contents
        .into_iter()
        .map(|content| to_content_part(content, index))
        .collect::<Result<Vec<_>>>()?;
    Ok(json!({ "content": parts }))
}

/// A Cohere API embeddings client (`POST {base_url}/v2/embed`).
///
/// See the [module docs](self) for inputs, options, batching and errors.
///
/// ```no_run
/// # use agent_framework_cohere::CohereEmbeddingClient;
/// # use agent_framework_core::client::EmbeddingClient;
/// # async fn demo() -> agent_framework_core::error::Result<()> {
/// let client = CohereEmbeddingClient::new("co-...", "embed-v4.0");
/// let batch = client.get_embeddings(vec!["hello".into()], None).await?;
/// println!("{} dims", batch[0].dimensions());
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct CohereEmbeddingClient {
    inner: Arc<Engine>,
}

impl std::fmt::Debug for CohereEmbeddingClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CohereEmbeddingClient")
            .field("base_url", &self.inner.base_url)
            .field("model", &self.inner.model)
            .finish_non_exhaustive()
    }
}

impl CohereEmbeddingClient {
    /// Create a client for the Cohere API, sending `api_key` as a bearer
    /// token.
    pub fn new(api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            inner: Arc::new(Engine::new(
                COHERE_API_BASE_URL,
                model,
                Auth::Key(api_key.into()),
            )),
        }
    }

    /// Build a client from `COHERE_API_KEY`, `COHERE_EMBEDDING_MODEL` and,
    /// optionally, `COHERE_BASE_URL`.
    ///
    /// The key and the model are required, as upstream's `required_fields`
    /// makes them, and a missing one errors here rather than at the first
    /// request. Blank values count as unset.
    pub fn from_env() -> Result<Self> {
        let api_key = non_blank_env(COHERE_API_KEY_ENV).ok_or_else(|| {
            Error::Configuration(format!(
                "a Cohere API key is required: set {COHERE_API_KEY_ENV}"
            ))
        })?;
        let client = Self::new(api_key, required_model_env()?);
        Ok(match non_blank_env(COHERE_BASE_URL_ENV) {
            Some(base_url) => client.with_base_url(base_url),
            None => client,
        })
    }

    /// Override the base URL (default [`COHERE_API_BASE_URL`]), for a proxy
    /// or a Cohere-compatible deployment. Requests go to `{base_url}/v2/embed`.
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        Arc::make_mut(&mut self.inner).base_url = base_url.into().trim_end_matches('/').to_string();
        self
    }

    /// The default embedding model.
    pub fn model(&self) -> &str {
        &self.inner.model
    }

    /// The base URL requests go to, as upstream's `service_url()` reports it.
    pub fn service_url(&self) -> &str {
        &self.inner.base_url
    }
}

#[async_trait::async_trait]
impl EmbeddingClient for CohereEmbeddingClient {
    async fn get_embeddings(
        &self,
        values: Vec<EmbeddingInput>,
        options: Option<EmbeddingGenerationOptions>,
    ) -> Result<GeneratedEmbeddings> {
        self.inner.embed(values, options).await
    }

    fn model(&self) -> Option<&str> {
        Some(&self.inner.model)
    }
}

/// An environment variable, treating a blank value as unset: env templates
/// routinely declare optional variables as `""`.
pub(crate) fn non_blank_env(key: &str) -> Option<String> {
    std::env::var(key).ok().filter(|v| !v.trim().is_empty())
}

/// `COHERE_EMBEDDING_MODEL`, which both clients require.
pub(crate) fn required_model_env() -> Result<String> {
    non_blank_env(COHERE_EMBEDDING_MODEL_ENV).ok_or_else(|| {
        Error::Configuration(format!(
            "a Cohere embedding model is required: set {COHERE_EMBEDDING_MODEL_ENV}"
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_framework_core::types::{DataContent, UriContent};

    fn engine() -> Engine {
        Engine::new("https://cohere.test/", "embed-v4.0", Auth::Key("k".into()))
    }

    #[test]
    fn the_route_is_v2_embed_under_the_base_url() {
        assert_eq!(engine().url(), "https://cohere.test/v2/embed");
        let client = CohereEmbeddingClient::new("k", "m");
        assert_eq!(client.service_url(), COHERE_API_BASE_URL);
        assert_eq!(
            client.with_base_url("https://proxy.test/").service_url(),
            "https://proxy.test"
        );
    }

    #[test]
    fn a_bare_request_defaults_input_type_and_asks_for_floats() {
        assert_eq!(
            Value::Object(engine().base_request(None).unwrap()),
            json!({
                "model": "embed-v4.0",
                "input_type": "search_document",
                "embedding_types": ["float"],
            })
        );
    }

    /// Upstream's `test_options_are_mapped`.
    #[test]
    fn options_are_mapped() {
        let options = EmbeddingGenerationOptions::new()
            .with_model("embed-other")
            .with_dimensions(256)
            .with_input_type(CohereInputType::SearchQuery)
            .with_truncate(CohereTruncate::End)
            .with_max_tokens(128);
        assert_eq!(
            Value::Object(engine().base_request(Some(&options)).unwrap()),
            json!({
                "model": "embed-other",
                "input_type": "search_query",
                "embedding_types": ["float"],
                "output_dimension": 256,
                "truncate": "END",
                "max_tokens": 128,
            })
        );
    }

    #[test]
    fn unknown_option_values_are_refused_before_a_request() {
        for (key, value) in [
            ("input_type", json!("search_documents")),
            ("input_type", json!(3)),
            ("truncate", json!("end")),
            ("max_tokens", json!("many")),
            ("max_tokens", json!(-1)),
        ] {
            let mut options = EmbeddingGenerationOptions::new();
            options.additional_properties.insert(key.into(), value);
            let err = engine().base_request(Some(&options)).unwrap_err();
            assert!(matches!(err, Error::Configuration(_)), "{key}: {err:?}");
            assert!(err.to_string().contains(key), "{err}");
        }
    }

    #[test]
    fn a_model_is_required_somewhere() {
        let empty = Engine::new("https://c.test", "", Auth::Key("k".into()));
        assert!(empty.base_request(None).is_err());
        let options = EmbeddingGenerationOptions::new().with_model("per-call");
        assert_eq!(
            empty.base_request(Some(&options)).unwrap()["model"],
            json!("per-call")
        );
    }

    #[test]
    fn text_image_and_combined_inputs_become_content_parts() {
        let image = DataContent::from_bytes(&[0x89, 0x50], "image/png");
        let uri = image.uri.clone();
        assert!(uri.starts_with("data:image/png;base64,"));
        let image = Content::Data(image);

        let converted: Vec<Value> = [
            EmbeddingInput::from("plain text"),
            image.clone().into(),
            EmbeddingInput::new(vec![Content::text("caption"), image]),
        ]
        .into_iter()
        .enumerate()
        .map(|(i, v)| to_embed_input(v, i).unwrap())
        .collect();
        assert_eq!(
            converted,
            vec![
                json!({ "content": [{ "type": "text", "text": "plain text" }] }),
                json!({ "content": [{ "type": "image_url", "image_url": { "url": uri } }] }),
                json!({ "content": [
                    { "type": "text", "text": "caption" },
                    { "type": "image_url", "image_url": { "url": uri } },
                ] }),
            ]
        );
    }

    #[test]
    fn a_uri_image_is_accepted_only_as_a_data_uri() {
        let inline = Content::Uri(UriContent {
            uri: "data:image/jpeg;base64,AAAA".into(),
            media_type: "image/jpeg".into(),
        });
        assert!(to_embed_input(inline.into(), 0).is_ok());

        let remote = Content::Uri(UriContent {
            uri: "https://example.com/cat.jpg".into(),
            media_type: "image/jpeg".into(),
        });
        let err = to_embed_input(remote.into(), 4).unwrap_err();
        assert!(
            err.to_string().contains("index 4") && err.to_string().contains("base64 data URI"),
            "{err}"
        );
    }

    /// Upstream's `test_unsupported_inputs_raise_before_request`.
    #[test]
    fn unsupported_inputs_name_their_index() {
        for value in [
            EmbeddingInput::from(Content::Data(DataContent::from_bytes(
                b"%PDF",
                "application/pdf",
            ))),
            EmbeddingInput::from(Content::Uri(UriContent {
                uri: "https://example.com/doc.pdf".into(),
                media_type: "application/pdf".into(),
            })),
            EmbeddingInput::new(Vec::new()),
        ] {
            let err = to_embed_input(value, 0).unwrap_err();
            assert!(matches!(err, Error::Content(_)));
            assert!(err.to_string().contains("index 0"), "{err}");
        }
    }

    #[test]
    fn a_vector_count_mismatch_is_an_invalid_response() {
        let response = json!({ "embeddings": { "float": [[0.1]] } });
        let err = parse_float_embeddings(&response, 2).unwrap_err();
        assert!(
            err.to_string().contains("1 float embeddings for 2 inputs"),
            "{err}"
        );
        let err = parse_float_embeddings(&json!({}), 1).unwrap_err();
        assert!(
            err.to_string().contains("no float embeddings for 1 inputs"),
            "{err}"
        );
    }

    /// Upstream's `test_api_errors_are_mapped`, plus the 429 this port keeps
    /// retryable.
    #[test]
    fn http_errors_are_classified() {
        assert!(matches!(
            classify_error(401, "", None),
            Error::ServiceInvalidAuth { .. }
        ));
        assert!(matches!(
            classify_error(403, "", None),
            Error::ServiceInvalidAuth { .. }
        ));
        assert!(matches!(
            classify_error(400, "", None),
            Error::ServiceInvalidRequest { .. }
        ));
        assert!(matches!(
            classify_error(422, "", None),
            Error::ServiceInvalidRequest { .. }
        ));
        let throttled = classify_error(429, "", Some(2.0));
        assert_eq!(throttled.status(), Some(429));
        assert_eq!(throttled.retry_after(), Some(2.0));
        let server = classify_error(500, "boom", None);
        assert_eq!(server.status(), Some(500));
        assert!(server.to_string().contains("status 500"), "{server}");
    }

    #[test]
    fn an_error_body_is_truncated_to_2000_characters() {
        // Multi-byte characters, so a byte-based cut would panic or split
        // one.
        let body = "é".repeat(5000);
        let err = classify_error(500, &body, None);
        let message = err.to_string();
        assert_eq!(message.matches('é').count(), MAX_ERROR_BODY_CHARS);
    }
}
