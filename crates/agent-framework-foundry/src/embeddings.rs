//! Azure AI Foundry text embeddings client.
//!
//! Rust equivalent of upstream's `RawFoundryEmbeddingClient`
//! (`agent_framework_foundry/_embedding_client.py`). Since upstream #10493
//! dropped the `azure-ai-inference` dependency, every request uses **one**
//! wire format, the OpenAI-compatible `POST {base}/openai/v1/embeddings`
//! route of a Foundry resource. Two endpoints lead to it:
//!
//! - a Foundry **Models** endpoint ([`FoundryEmbeddingClient::new`] /
//!   [`FoundryEmbeddingClient::with_credential`]), mapped onto the resource's
//!   `/openai/v1` route by [`models_openai_base_url`];
//! - a Foundry **project** endpoint
//!   ([`FoundryEmbeddingClient::with_project_endpoint`]), mapped by
//!   [`openai_model_base_url`]. This is the endpoint
//!   [`crate::FoundryChatClient`] already takes, so a project with an
//!   embedding deployment needs nothing else.
//!
//! Both routes send the same body and read the same response. The request
//! and response are OpenAI-shaped, so response parsing and error
//! classification are shared with `agent-framework-openai` rather than
//! duplicated, as `agent_framework_azure::AzureOpenAIEmbeddingClient` does.
//!
//! # What changed with the move off Azure AI Inference (breaking)
//!
//! The old Models route was `POST {endpoint}/embeddings?api-version=…`, an
//! Azure AI Inference surface with its own quirks: a query-string version,
//! an `extra-parameters: pass-through` header for model-specific fields, and
//! a separate `/images/embeddings` route. That surface is retired upstream,
//! and so is all of it here:
//!
//! - no `api-version` query parameter and no `with_api_version`; the
//!   `/openai/v1` route is path-versioned;
//! - no `extra-parameters` header; the OpenAI v1 route takes extra body
//!   fields as they are;
//! - **no image embeddings**. An image input is refused before any request
//!   is sent, with an error pointing at `CohereFoundryEmbeddingClient` in
//!   `agent-framework-cohere`, which is where multimodal Cohere models
//!   deployed in Foundry are reached now. `FOUNDRY_IMAGE_EMBEDDING_MODEL` is
//!   no longer read.
//!
//! # Request body
//!
//! `input`, `model`, `dimensions` (from
//! [`EmbeddingGenerationOptions::dimensions`]) and `encoding_format` are sent
//! as OpenAI fields. Two more option keys are read from
//! [`EmbeddingGenerationOptions::additional_properties`], as upstream's
//! `FoundryEmbeddingOptions` does: `input_type`, and `extra_parameters` (an
//! object). Both go into the body as **top-level** fields, the way the OpenAI
//! SDK's `extra_body` merges them upstream: each `extra_parameters` entry
//! under its own name, then `input_type`, which wins over an
//! `extra_parameters` entry of the same name. Nothing else in
//! `additional_properties` reaches the wire, so an option meant for another
//! provider is not sent here as an unknown field.
//!
//! # Authentication
//!
//! An API key is sent as `Authorization: Bearer <key>`, as upstream's OpenAI
//! SDK sends it, not as the `api-key` header the Azure AI Inference route
//! used. An Entra ID [`TokenCredential`] is asked for [`DEFAULT_SCOPE`] on
//! both routes.
//!
//! # Endpoint precedence
//!
//! [`FoundryEmbeddingClient::from_env`] uses `FOUNDRY_MODELS_ENDPOINT` when
//! it is set and falls back to the project endpoint otherwise, as upstream
//! does when both are configured through the environment. Upstream refuses
//! a Models endpoint and a project endpoint passed together as arguments;
//! here each endpoint has its own constructor (see `SCOPE.md`, "Expressed
//! differently"), so that combination cannot be expressed in the first
//! place.

use std::sync::Arc;

use agent_framework_azure::TokenCredential;
use agent_framework_core::client::EmbeddingClient;
use agent_framework_core::error::{Error, Result};
use agent_framework_core::types::{
    Content, EmbeddingGenerationOptions, EmbeddingInput, GeneratedEmbeddings,
};
use serde_json::{json, Map, Value};

/// The Foundry Models endpoint (e.g.
/// `https://<resource>.services.ai.azure.com/models`). Requests go to the
/// resource's `/openai/v1` route; see [`models_openai_base_url`].
pub const FOUNDRY_MODELS_ENDPOINT_ENV: &str = "FOUNDRY_MODELS_ENDPOINT";
/// API key for the Foundry Models endpoint, sent as a bearer token.
pub const FOUNDRY_MODELS_API_KEY_ENV: &str = "FOUNDRY_MODELS_API_KEY";
/// The default text embedding model (deployment) name.
pub const FOUNDRY_EMBEDDING_MODEL_ENV: &str = "FOUNDRY_EMBEDDING_MODEL";
/// The Foundry **project** endpoint (e.g.
/// `https://<resource>.services.ai.azure.com/api/projects/<project>`), the
/// same endpoint [`crate::FoundryChatClient`] takes.
pub const FOUNDRY_PROJECT_ENDPOINT_ENV: &str = "FOUNDRY_PROJECT_ENDPOINT";
/// Alias for [`FOUNDRY_PROJECT_ENDPOINT_ENV`], read second.
///
/// [`crate::FoundryChatClient::from_env`] takes this as its *primary* name,
/// so an environment set up for the chat client is picked up here too,
/// rather than reporting that no endpoint is set while one plainly is.
pub const FOUNDRY_ENDPOINT_ENV: &str = "FOUNDRY_ENDPOINT";

/// Default Entra ID scope requested for the bearer token.
///
/// This is the **data plane** audience for Azure AI Services, the one
/// upstream requests for a Models endpoint and the one
/// [`agent_framework_azure::AzureOpenAIClient`] uses. It is *not*
/// [`crate::FOUNDRY_SCOPE`] (`https://ai.azure.com/.default`), the Foundry
/// **project** audience that [`crate::FoundryChatClient`] needs for the
/// Responses API. Both routes here end on a resource's `/openai/v1` host,
/// so both use this one. Override with [`FoundryEmbeddingClient::with_scope`]
/// if a deployment needs something else.
pub const DEFAULT_SCOPE: &str = "https://cognitiveservices.azure.com/.default";

/// Hosts that are Foundry *serverless* deployments. They do not serve the
/// `/openai/v1` route, so a client built on one could never succeed.
const SERVERLESS_HOST_SUFFIXES: &[&str] = &[".inference.ai.azure.com", ".models.ai.azure.com"];

/// Host markers of a Foundry (or Azure OpenAI / Cognitive Services) resource,
/// whose OpenAI route is scoped to the resource rather than to the path.
const RESOURCE_HOST_MARKERS: &[&str] = &[
    ".services.ai.azure.",
    ".openai.azure.",
    ".cognitiveservices.azure.",
];

/// An endpoint split into the pieces the URL mapping needs.
struct EndpointParts<'a> {
    scheme: &'a str,
    /// Everything between `://` and the path: userinfo, host and port.
    authority: &'a str,
    /// The path, without query or fragment. May be empty.
    path: &'a str,
}

impl EndpointParts<'_> {
    /// The host alone, lowercased: no userinfo, no port.
    fn hostname(&self) -> String {
        let host = self
            .authority
            .rsplit_once('@')
            .map_or(self.authority, |(_, h)| h);
        let host = match host.rsplit_once(':') {
            Some((name, port)) if !name.is_empty() && port.chars().all(|c| c.is_ascii_digit()) => {
                name
            }
            _ => host,
        };
        host.to_ascii_lowercase()
    }
}

/// Split `endpoint` as `urlsplit` does, refusing one with no scheme or host.
fn split_endpoint<'a>(endpoint: &'a str, what: &str) -> Result<EndpointParts<'a>> {
    let trimmed = endpoint.trim();
    let invalid = || Error::Configuration(format!("invalid Foundry {what}: {endpoint:?}"));
    let (scheme, rest) = trimmed.split_once("://").ok_or_else(invalid)?;
    if scheme.is_empty() {
        return Err(invalid());
    }
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let (authority, rest) = rest.split_at(authority_end);
    if authority.is_empty() {
        return Err(invalid());
    }
    let path_end = rest.find(['?', '#']).unwrap_or(rest.len());
    Ok(EndpointParts {
        scheme,
        authority,
        path: &rest[..path_end],
    })
}

/// Derive the resource-scoped OpenAI **v1** model route from a Foundry
/// project endpoint, as upstream's `_get_openai_model_base_url` does.
///
/// `https://<resource>.services.ai.azure.com/api/projects/<project>`
/// becomes `https://<resource>.openai.azure.com/openai/v1`. The project path
/// is dropped: the model route is scoped to the *resource*, not to the
/// project underneath it.
///
/// A host without `.services.ai.` keeps its name, as upstream's
/// single-shot replace does. A custom or sovereign-cloud domain is the
/// caller's business, and refusing it here would reject a deployment that
/// works.
///
/// Upstream's URL ends in `/`, because the OpenAI SDK joins relative paths
/// onto it. This one does not, because this client appends `/embeddings`
/// itself.
pub fn openai_model_base_url(project_endpoint: &str) -> Result<String> {
    let parts = split_endpoint(project_endpoint, "project endpoint")?;
    resource_openai_base_url(&parts)
}

fn resource_openai_base_url(parts: &EndpointParts<'_>) -> Result<String> {
    let authority = parts.authority.replacen(".services.ai.", ".openai.", 1);
    Ok(format!("{}://{authority}/openai/v1", parts.scheme))
}

/// Map a Foundry **Models** endpoint onto the OpenAI-compatible `/openai/v1`
/// base URL, as upstream's `_get_models_openai_base_url` does.
///
/// In order:
///
/// 1. A path already ending in `/openai/v1` is kept as it is.
/// 2. A Foundry resource host (`*.services.ai.azure.*`,
///    `*.openai.azure.*`, `*.cognitiveservices.azure.*`) gets the
///    resource-scoped route, `.services.ai.` becoming `.openai.` as in
///    [`openai_model_base_url`]. The old `/models` path is dropped, since
///    the OpenAI route belongs to the resource.
/// 3. Any other host, such as an API gateway in front of a resource, keeps
///    its path, without a trailing `/models`, and gets `/openai/v1`
///    appended. A gateway's own prefix is how it routes, so it cannot be
///    dropped.
///
/// A serverless host (`*.inference.ai.azure.com`, `*.models.ai.azure.com`)
/// is refused. Those deployments serve only the retired Azure AI Inference
/// route, so a client built on one would fail on every call. Erroring here
/// says so at construction time and names the alternatives.
///
/// Query strings and fragments are dropped. The result has no trailing
/// slash; see [`openai_model_base_url`] for why.
pub fn models_openai_base_url(endpoint: &str) -> Result<String> {
    let parts = split_endpoint(endpoint, "Models endpoint")?;
    let host = parts.hostname();
    if SERVERLESS_HOST_SUFFIXES
        .iter()
        .any(|suffix| host.ends_with(suffix))
    {
        return Err(Error::Configuration(format!(
            "serverless endpoint {endpoint:?} is not supported by FoundryEmbeddingClient: it does \
             not serve the /openai/v1 route. Use the Foundry resource endpoint \
             (https://<resource>.services.ai.azure.com) instead, or CohereEmbeddingClient from \
             agent-framework-cohere for Cohere serverless deployments"
        )));
    }
    let path = parts.path.trim_end_matches('/');
    if path.ends_with("/openai/v1") {
        return Ok(format!("{}://{}{path}", parts.scheme, parts.authority));
    }
    if RESOURCE_HOST_MARKERS
        .iter()
        .any(|marker| host.contains(marker))
    {
        return resource_openai_base_url(&parts);
    }
    let path = path.strip_suffix("/models").unwrap_or(path);
    Ok(format!(
        "{}://{}{path}/openai/v1",
        parts.scheme, parts.authority
    ))
}

/// Option keys forwarded under their own names, on both routes: the
/// OpenAI `encoding_format` field and the `input_type` hint upstream merges
/// into `extra_body`. `dimensions` has a typed slot on the options struct.
///
/// `user` is not forwarded. Upstream's `FoundryEmbeddingOptions` has no such
/// field, so its request never carries one.
const ENCODING_FORMAT_KEY: &str = "encoding_format";
const INPUT_TYPE_KEY: &str = "input_type";
/// The option key whose object entries are merged into the body as
/// top-level fields, as upstream passes `extra_parameters` through the
/// OpenAI SDK's `extra_body`.
const EXTRA_PARAMETERS_KEY: &str = "extra_parameters";

enum Auth {
    ApiKey(String),
    Credential(Arc<dyn TokenCredential>),
}

impl Clone for Auth {
    fn clone(&self) -> Self {
        match self {
            Auth::ApiKey(key) => Auth::ApiKey(key.clone()),
            Auth::Credential(cred) => Auth::Credential(cred.clone()),
        }
    }
}

/// A Foundry text embeddings client (`POST {base}/openai/v1/embeddings`).
///
/// ```no_run
/// # use agent_framework_foundry::FoundryEmbeddingClient;
/// # use agent_framework_core::client::EmbeddingClient;
/// # async fn demo() -> agent_framework_core::error::Result<()> {
/// let client = FoundryEmbeddingClient::from_env(None)?;
/// let batch = client.get_embeddings(vec!["hello".into()], None).await?;
/// println!("{} dims", batch[0].dimensions());
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct FoundryEmbeddingClient {
    inner: Arc<Inner>,
}

#[derive(Clone)]
struct Inner {
    http: reqwest::Client,
    /// The `/openai/v1` base URL, without a trailing slash.
    base_url: String,
    model: String,
    scope: String,
    auth: Auth,
}

impl std::fmt::Debug for FoundryEmbeddingClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FoundryEmbeddingClient")
            .field("base_url", &self.inner.base_url)
            .field("model", &self.inner.model)
            .field(
                "auth",
                &match self.inner.auth {
                    Auth::ApiKey(_) => "api-key",
                    Auth::Credential(_) => "token-credential",
                },
            )
            .finish_non_exhaustive()
    }
}

impl FoundryEmbeddingClient {
    /// Create a client for a Foundry **Models** endpoint, authenticating with
    /// an API key.
    ///
    /// The endpoint is mapped onto its `/openai/v1` route by
    /// [`models_openai_base_url`], which refuses serverless endpoints; that
    /// is why this returns a `Result`. The key is sent as `Authorization:
    /// Bearer <key>`, as upstream's OpenAI SDK sends it.
    pub fn new(
        endpoint: impl AsRef<str>,
        model: impl Into<String>,
        api_key: impl Into<String>,
    ) -> Result<Self> {
        Ok(Self::build(
            models_openai_base_url(endpoint.as_ref())?,
            model,
            Auth::ApiKey(api_key.into()),
        ))
    }

    /// Create a client for a Foundry **Models** endpoint, authenticating via
    /// a [`TokenCredential`] (Microsoft Entra ID bearer token).
    ///
    /// The token is requested for [`DEFAULT_SCOPE`] through
    /// [`TokenCredential::get_token_for_scope`], so a credential that mints
    /// per-audience tokens gets the right one without the caller having to
    /// know which. A credential wrapping one fixed token ignores the scope,
    /// as that trait method's default does, so such a token must already
    /// carry the right audience.
    pub fn with_credential(
        endpoint: impl AsRef<str>,
        model: impl Into<String>,
        credential: Arc<dyn TokenCredential>,
    ) -> Result<Self> {
        Ok(Self::build(
            models_openai_base_url(endpoint.as_ref())?,
            model,
            Auth::Credential(credential),
        ))
    }

    /// Create a client against a Foundry **project** endpoint, reaching the
    /// resource's OpenAI v1 model route (upstream #8454).
    ///
    /// This is the endpoint a Foundry user already has, the one
    /// [`crate::FoundryChatClient`] takes.
    ///
    /// Entra ID only, as upstream requires a token credential for a project
    /// endpoint, which is why there is no key-taking counterpart. The token
    /// is requested for [`DEFAULT_SCOPE`], the data-plane audience the
    /// derived `*.openai.azure.com` host expects, *not*
    /// [`crate::FOUNDRY_SCOPE`].
    pub fn with_project_endpoint(
        project_endpoint: &str,
        model: impl Into<String>,
        credential: Arc<dyn TokenCredential>,
    ) -> Result<Self> {
        Ok(Self::build(
            openai_model_base_url(project_endpoint)?,
            model,
            Auth::Credential(credential),
        ))
    }

    fn build(base_url: String, model: impl Into<String>, auth: Auth) -> Self {
        Self {
            inner: Arc::new(Inner {
                http: crate::http_client(),
                base_url,
                model: model.into(),
                scope: DEFAULT_SCOPE.to_string(),
                auth,
            }),
        }
    }

    /// Build a client from the environment. `model` overrides
    /// `FOUNDRY_EMBEDDING_MODEL` when supplied.
    ///
    /// - `FOUNDRY_MODELS_ENDPOINT`, when set, selects the Models endpoint.
    ///   It authenticates with `FOUNDRY_MODELS_API_KEY` when that is set,
    ///   and otherwise with `DefaultAzureCredential` scoped to
    ///   [`DEFAULT_SCOPE`], so a managed-identity or `az login` environment
    ///   works with no key configured.
    /// - Otherwise `FOUNDRY_PROJECT_ENDPOINT` (or its alias
    ///   `FOUNDRY_ENDPOINT`) selects the project route, with
    ///   `DefaultAzureCredential`.
    ///
    /// The Models endpoint wins when both are set, as upstream does. The
    /// model is required, as upstream's `required_fields` makes it, and a
    /// missing one errors here rather than at the first request. Blank
    /// values count as unset, since env templates routinely declare optional
    /// variables as `""`.
    pub fn from_env(model: Option<String>) -> Result<Self> {
        let non_blank = |key: &str| {
            std::env::var(key)
                .ok()
                .filter(|e: &String| !e.trim().is_empty())
        };
        let models_endpoint = non_blank(FOUNDRY_MODELS_ENDPOINT_ENV);
        // Each candidate is filtered *before* the fallback is considered: a
        // present-but-blank primary would otherwise satisfy `or_else`, and
        // the alias would never be read.
        let project_endpoint =
            non_blank(FOUNDRY_PROJECT_ENDPOINT_ENV).or_else(|| non_blank(FOUNDRY_ENDPOINT_ENV));
        if models_endpoint.is_none() && project_endpoint.is_none() {
            return Err(Error::Configuration(format!(
                "a Foundry endpoint is required: set {FOUNDRY_MODELS_ENDPOINT_ENV} for a Models \
                 endpoint, or {FOUNDRY_PROJECT_ENDPOINT_ENV} for a project"
            )));
        }
        let model = model
            .filter(|m| !m.trim().is_empty())
            .or_else(|| non_blank(FOUNDRY_EMBEDDING_MODEL_ENV))
            .ok_or_else(|| {
                Error::Configuration(format!(
                    "an embedding model is required: pass one or set {FOUNDRY_EMBEDDING_MODEL_ENV}"
                ))
            })?;
        let default_credential = || -> Arc<dyn TokenCredential> {
            Arc::new(agent_framework_azure::DefaultAzureCredential::new(
                DEFAULT_SCOPE,
            ))
        };

        let Some(endpoint) = models_endpoint else {
            let project_endpoint = project_endpoint.expect("checked above");
            return Self::with_project_endpoint(&project_endpoint, model, default_credential());
        };
        match non_blank(FOUNDRY_MODELS_API_KEY_ENV) {
            Some(api_key) => Self::new(endpoint, model, api_key),
            None => Self::with_credential(endpoint, model, default_credential()),
        }
    }

    /// Override the Entra ID scope requested for the bearer token (see
    /// [`DEFAULT_SCOPE`]). No effect on the API-key path.
    pub fn with_scope(mut self, scope: impl Into<String>) -> Self {
        Arc::make_mut(&mut self.inner).scope = scope.into();
        self
    }

    /// The default embedding model.
    pub fn model(&self) -> &str {
        &self.inner.model
    }

    /// The `/openai/v1` base URL requests go to (`{base}/embeddings`), as
    /// upstream's `service_url()` reports it, without the trailing slash.
    pub fn service_url(&self) -> &str {
        &self.inner.base_url
    }

    /// The full request URL.
    fn url(&self) -> String {
        format!("{}/embeddings", self.inner.base_url)
    }

    /// Build the request body. See the module docs for which options reach
    /// the wire and in what order they are merged.
    fn body_for(&self, values: &[String], options: Option<&EmbeddingGenerationOptions>) -> Value {
        let mut body = Map::new();
        body.insert("input".into(), json!(values));
        body.insert(
            "model".into(),
            json!(options
                .and_then(|o| o.model.as_deref())
                .filter(|m| !m.is_empty())
                .unwrap_or(&self.inner.model)),
        );
        let Some(options) = options else {
            return Value::Object(body);
        };
        if let Some(dimensions) = options.dimensions {
            body.insert("dimensions".into(), json!(dimensions));
        }
        let properties = &options.additional_properties;
        if let Some(format) = properties.get(ENCODING_FORMAT_KEY) {
            body.insert(ENCODING_FORMAT_KEY.into(), format.clone());
        }
        // A non-object `extra_parameters` has nothing to merge; sending it as
        // a literal field would put an unknown field on the wire, so it is
        // dropped like any other unsupported entry.
        if let Some(Value::Object(extras)) = properties.get(EXTRA_PARAMETERS_KEY) {
            for (key, value) in extras {
                body.insert(key.clone(), value.clone());
            }
        }
        // Last, so it wins over an `extra_parameters` entry of the same name,
        // as upstream sets it into `extra_body` after copying the extras.
        if let Some(input_type) = properties.get(INPUT_TYPE_KEY).filter(|v| !v.is_null()) {
            body.insert(INPUT_TYPE_KEY.into(), input_type.clone());
        }
        Value::Object(body)
    }
}

/// Whether `content` is an image, as upstream's `_is_image_content` decides.
fn is_image(content: &Content) -> bool {
    match content {
        Content::Data(d) => d
            .media_type
            .as_deref()
            .is_some_and(|m| m.starts_with("image/")),
        Content::Uri(u) => u.media_type.starts_with("image/"),
        _ => false,
    }
}

/// Reduce a batch to its texts, refusing any other input with its index
/// before a request is sent.
///
/// Images get their own error naming the Cohere client, because before
/// upstream #10493 this client embedded them, and a caller upgrading needs
/// to know where that went rather than that images are "unsupported".
fn texts_of(values: Vec<EmbeddingInput>) -> Result<Vec<String>> {
    values
        .into_iter()
        .enumerate()
        .map(|(index, value)| {
            if value.contents.iter().any(is_image) {
                return Err(Error::Content(format!(
                    "image content at index {index} is not supported by FoundryEmbeddingClient. \
                     Use CohereFoundryEmbeddingClient from the agent-framework-cohere crate for \
                     multimodal Cohere embedding models deployed in Foundry"
                )));
            }
            match <[Content; 1]>::try_from(value.contents) {
                Ok([Content::Text(t)]) => Ok(t.text),
                _ => Err(Error::Content(format!(
                    "unsupported Foundry embedding input at index {index}: expected exactly one \
                     text item"
                ))),
            }
        })
        .collect()
}

impl FoundryEmbeddingClient {
    /// Send one embeddings request and parse its batch, stamping the
    /// requested model on vectors the service left unattributed (upstream
    /// stamps `response.model or model` the same way).
    async fn embed(&self, body: Value) -> Result<GeneratedEmbeddings> {
        let requested = body["model"].as_str().unwrap_or_default().to_string();
        let request = self.inner.http.post(self.url()).json(&body);
        let request = match &self.inner.auth {
            // The OpenAI v1 route takes a key as a bearer token, which is how
            // upstream's OpenAI SDK sends it.
            Auth::ApiKey(key) => request.bearer_auth(key),
            Auth::Credential(credential) => {
                let token = credential.get_token_for_scope(&self.inner.scope).await?;
                request.bearer_auth(token)
            }
        };

        let resp = request.send().await.map_err(|e| {
            Error::service(format!(
                "request failed: {}",
                agent_framework_core::error::error_chain(&e)
            ))
        })?;

        if !resp.status().is_success() {
            let status = resp.status();
            let retry_after = parse_retry_after(resp.headers());
            let text = resp.text().await.unwrap_or_default();
            // Wire-compatible with OpenAI; classification shared verbatim.
            return Err(agent_framework_openai::classify_service_error(
                status.as_u16(),
                &text,
                format!("Foundry embeddings API error {status}: {text}"),
                retry_after,
            ));
        }

        let value: Value = resp
            .json()
            .await
            .map_err(|e| Error::service(format!("invalid response json: {e}")))?;
        // Restores input order from each item's `index`, decodes base64
        // (little-endian f32) vectors, and reads usage from
        // `prompt_tokens`/`total_tokens`, as upstream does.
        let mut batch = agent_framework_openai::embeddings::parse_embeddings_response(&value)?;
        for embedding in &mut batch.embeddings {
            if embedding.model.is_none() {
                embedding.model = Some(requested.clone());
            }
        }
        Ok(batch)
    }
}

/// Parse a `Retry-After` header into a delay in seconds, when present.
fn parse_retry_after(headers: &reqwest::header::HeaderMap) -> Option<f64> {
    headers
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|s| s.is_finite() && *s >= 0.0)
}

#[async_trait::async_trait]
impl EmbeddingClient for FoundryEmbeddingClient {
    async fn get_embeddings(
        &self,
        values: Vec<EmbeddingInput>,
        options: Option<EmbeddingGenerationOptions>,
    ) -> Result<GeneratedEmbeddings> {
        // Upstream returns an empty batch without calling the service.
        if values.is_empty() {
            return Ok(GeneratedEmbeddings::new(Vec::new()));
        }
        let texts = texts_of(values)?;
        let batch = self.embed(self.body_for(&texts, options.as_ref())).await?;
        // A short or padded batch would silently misalign the caller's data.
        if batch.embeddings.len() != texts.len() {
            return Err(Error::service(format!(
                "Foundry returned {} embeddings for {} inputs",
                batch.embeddings.len(),
                texts.len()
            )));
        }
        Ok(batch)
    }

    fn model(&self) -> Option<&str> {
        Some(&self.inner.model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_framework_core::types::DataContent;

    fn credential() -> Arc<dyn TokenCredential> {
        Arc::new(agent_framework_azure::StaticTokenCredential::new("t"))
    }

    /// Upstream's table (`test_models_endpoint_uses_openai_v1_route`), minus
    /// the trailing slash this port does not keep, plus the cases its prose
    /// describes.
    #[test]
    fn models_endpoints_map_onto_the_openai_v1_route() {
        for (endpoint, expected) in [
            // Upstream's cases.
            (
                "https://test.services.ai.azure.com/models",
                "https://test.openai.azure.com/openai/v1",
            ),
            (
                "https://test.openai.azure.com/",
                "https://test.openai.azure.com/openai/v1",
            ),
            (
                "https://test.cognitiveservices.azure.com",
                "https://test.cognitiveservices.azure.com/openai/v1",
            ),
            (
                "https://gateway.azure-api.net/foundry/models",
                "https://gateway.azure-api.net/foundry/openai/v1",
            ),
            (
                "https://gateway.azure-api.net/foundry/openai/v1",
                "https://gateway.azure-api.net/foundry/openai/v1",
            ),
            // A resource host keeps none of its old path.
            (
                "https://test.services.ai.azure.com/api/projects/p",
                "https://test.openai.azure.com/openai/v1",
            ),
            // Trailing slashes, queries and fragments are not part of the
            // route.
            (
                "https://gateway.azure-api.net/foundry/openai/v1/?x=1#f",
                "https://gateway.azure-api.net/foundry/openai/v1",
            ),
            (
                "https://gateway.azure-api.net/models/",
                "https://gateway.azure-api.net/openai/v1",
            ),
            // Host matching is case-insensitive, as `urlsplit().hostname` is.
            (
                "https://Test.Services.AI.Azure.com/models",
                "https://Test.Services.AI.Azure.com/openai/v1",
            ),
            // A port survives.
            (
                "http://127.0.0.1:8080/models",
                "http://127.0.0.1:8080/openai/v1",
            ),
        ] {
            assert_eq!(
                models_openai_base_url(endpoint).unwrap(),
                expected,
                "{endpoint}"
            );
        }
    }

    /// Serverless deployments serve only the retired Azure AI Inference
    /// route, so they are refused at construction rather than at every call.
    #[test]
    fn serverless_endpoints_are_refused_at_construction() {
        for endpoint in [
            "https://my-endpoint.inference.ai.azure.com",
            "https://cohere-embed.eastus.models.ai.azure.com",
            "https://COHERE-embed.eastus.MODELS.ai.azure.com/v1",
        ] {
            let err = models_openai_base_url(endpoint).expect_err(endpoint);
            assert!(
                err.to_string().contains("serverless endpoint")
                    && err.to_string().contains("CohereEmbeddingClient"),
                "{err}"
            );
            assert!(FoundryEmbeddingClient::new(endpoint, "m", "k").is_err());
            assert!(FoundryEmbeddingClient::with_credential(endpoint, "m", credential()).is_err());
        }
    }

    #[test]
    fn a_malformed_endpoint_is_refused() {
        for bad in [
            "",
            "   ",
            "myres.services.ai.azure.com",
            "https://",
            "://host",
        ] {
            let err = openai_model_base_url(bad).expect_err("{bad:?} should be refused");
            assert!(err.to_string().contains("invalid Foundry project endpoint"));
            let err = models_openai_base_url(bad).expect_err("{bad:?} should be refused");
            assert!(err.to_string().contains("invalid Foundry Models endpoint"));
        }
    }

    /// The derivation upstream #8454 added: the model route is scoped to the
    /// *resource*, so the project path is dropped and the host moves from
    /// `.services.ai.` to `.openai.`.
    #[test]
    fn a_project_endpoint_becomes_the_resource_openai_v1_route() {
        assert_eq!(
            openai_model_base_url("https://myres.services.ai.azure.com/api/projects/proj").unwrap(),
            "https://myres.openai.azure.com/openai/v1"
        );
        assert_eq!(
            openai_model_base_url("https://myres.services.ai.azure.com/api/projects/proj/?x=1#f")
                .unwrap(),
            "https://myres.openai.azure.com/openai/v1"
        );
        // A host without the Foundry marker keeps its name, as upstream's
        // single-shot replace does: a custom domain is not an error.
        assert_eq!(
            openai_model_base_url("https://custom.example.com/api/projects/p").unwrap(),
            "https://custom.example.com/openai/v1"
        );
    }

    /// Both routes now speak the same path-versioned OpenAI v1 surface: no
    /// `?api-version=` on either.
    #[test]
    fn neither_route_carries_an_api_version() {
        let models =
            FoundryEmbeddingClient::new("https://r.services.ai.azure.com/models", "m", "k")
                .unwrap();
        assert_eq!(
            models.url(),
            "https://r.openai.azure.com/openai/v1/embeddings"
        );
        let project = FoundryEmbeddingClient::with_project_endpoint(
            "https://r.services.ai.azure.com/api/projects/p",
            "m",
            credential(),
        )
        .unwrap();
        assert_eq!(
            project.url(),
            "https://r.openai.azure.com/openai/v1/embeddings"
        );
        assert_eq!(
            project.service_url(),
            "https://r.openai.azure.com/openai/v1"
        );
    }

    #[test]
    fn a_bare_body_carries_input_and_model() {
        let client = FoundryEmbeddingClient::new("https://e/models", "default-model", "k").unwrap();
        assert_eq!(
            client.body_for(&["a".into(), "b".into()], None),
            json!({ "input": ["a", "b"], "model": "default-model" })
        );
    }

    /// Upstream's `test_options_passed_through`: typed fields as OpenAI
    /// fields, `extra_parameters` and `input_type` merged at the top level.
    #[test]
    fn options_reach_the_body_with_extras_merged_top_level() {
        let mut options = EmbeddingGenerationOptions::new()
            .with_model("custom-model")
            .with_dimensions(512);
        let props = &mut options.additional_properties;
        props.insert("encoding_format".into(), json!("float"));
        props.insert("input_type".into(), json!("document"));
        props.insert("extra_parameters".into(), json!({ "truncate": "END" }));
        // Not an option this client knows: never sent.
        props.insert("user".into(), json!("alice"));

        for client in [
            FoundryEmbeddingClient::new("https://e/models", "m", "k").unwrap(),
            FoundryEmbeddingClient::with_project_endpoint(
                "https://r.services.ai.azure.com/api/projects/p",
                "m",
                credential(),
            )
            .unwrap(),
        ] {
            assert_eq!(
                client.body_for(&["hello".into()], Some(&options)),
                json!({
                    "input": ["hello"],
                    "model": "custom-model",
                    "dimensions": 512,
                    "encoding_format": "float",
                    "truncate": "END",
                    "input_type": "document",
                }),
                "{client:?}"
            );
        }
    }

    #[test]
    fn input_type_wins_over_an_extra_parameter_of_the_same_name() {
        let client = FoundryEmbeddingClient::new("https://e/models", "m", "k").unwrap();
        let mut options = EmbeddingGenerationOptions::new();
        options.additional_properties.insert(
            "extra_parameters".into(),
            json!({ "input_type": "from-extras", "knob": 1 }),
        );
        options
            .additional_properties
            .insert("input_type".into(), json!("query"));
        let body = client.body_for(&["a".into()], Some(&options));
        assert_eq!(body["input_type"], json!("query"));
        assert_eq!(body["knob"], json!(1));
        assert!(body.get("extra_parameters").is_none());
    }

    #[test]
    fn a_non_object_extra_parameters_is_dropped_rather_than_sent() {
        let client = FoundryEmbeddingClient::new("https://e/models", "m", "k").unwrap();
        let mut options = EmbeddingGenerationOptions::new();
        options
            .additional_properties
            .insert("extra_parameters".into(), json!("not-a-map"));
        let body = client.body_for(&["a".into()], Some(&options));
        assert_eq!(body, json!({ "input": ["a"], "model": "m" }));
    }

    #[test]
    fn images_and_other_media_are_refused_with_their_index() {
        let image = Content::Data(DataContent::from_bytes(&[0x89, 0x50], "image/png"));
        let err = texts_of(vec!["ok".into(), image.into()]).unwrap_err();
        assert!(matches!(err, Error::Content(_)));
        assert!(
            err.to_string().contains("index 1")
                && err.to_string().contains("CohereFoundryEmbeddingClient"),
            "{err}"
        );

        // An image with a caption is still an image.
        let captioned = EmbeddingInput::new(vec![
            Content::text("caption"),
            Content::Data(DataContent::from_bytes(&[1], "image/jpeg")),
        ]);
        let err = texts_of(vec![captioned]).unwrap_err();
        assert!(err.to_string().contains("CohereFoundryEmbeddingClient"));

        let audio = Content::Data(DataContent::from_bytes(&[1], "audio/wav"));
        let err = texts_of(vec![audio.into()]).unwrap_err();
        assert!(err.to_string().contains("index 0"), "{err}");
        assert!(!err.to_string().contains("Cohere"), "{err}");
    }

    #[test]
    fn the_default_scope_is_the_data_plane_not_the_project_audience() {
        // Regression guard for a real mix-up: FOUNDRY_SCOPE
        // (https://ai.azure.com/.default) is the project audience the
        // Responses API needs; the OpenAI v1 data plane rejects it.
        assert_eq!(
            DEFAULT_SCOPE,
            "https://cognitiveservices.azure.com/.default"
        );
        assert_ne!(DEFAULT_SCOPE, crate::FOUNDRY_SCOPE);

        let client = FoundryEmbeddingClient::new("https://e/models", "m", "k")
            .unwrap()
            .with_scope("https://custom/.default");
        assert_eq!(client.inner.scope, "https://custom/.default");
    }

    #[test]
    fn from_env_requires_an_endpoint_and_a_model_but_no_key() {
        temp_env_absent(|| {
            let err = FoundryEmbeddingClient::from_env(None).expect_err("no endpoint");
            assert!(
                err.to_string().contains(FOUNDRY_MODELS_ENDPOINT_ENV)
                    && err.to_string().contains(FOUNDRY_PROJECT_ENDPOINT_ENV),
                "the error should name both endpoints a caller could set: {err}"
            );

            std::env::set_var(FOUNDRY_MODELS_ENDPOINT_ENV, "https://e/models");
            let err = FoundryEmbeddingClient::from_env(None).expect_err("no model");
            assert!(
                err.to_string().contains(FOUNDRY_EMBEDDING_MODEL_ENV),
                "{err}"
            );

            // A keyless managed-identity or `az login` environment resolves
            // to a credential rather than erroring.
            let client = FoundryEmbeddingClient::from_env(Some("m".into()))
                .expect("keyless env must fall back to a credential");
            assert!(matches!(client.inner.auth, Auth::Credential(_)));
            assert_eq!(client.inner.scope, DEFAULT_SCOPE);

            std::env::set_var(FOUNDRY_MODELS_API_KEY_ENV, "k");
            let keyed = FoundryEmbeddingClient::from_env(Some("m".into())).expect("keyed");
            assert!(matches!(keyed.inner.auth, Auth::ApiKey(_)));

            // A blank key is treated as absent rather than sent as "".
            std::env::set_var(FOUNDRY_MODELS_API_KEY_ENV, "   ");
            let blank = FoundryEmbeddingClient::from_env(Some("m".into())).expect("blank key");
            assert!(matches!(blank.inner.auth, Auth::Credential(_)));

            // A serverless endpoint from the environment errors, too.
            std::env::set_var(
                FOUNDRY_MODELS_ENDPOINT_ENV,
                "https://x.eastus.models.ai.azure.com",
            );
            assert!(FoundryEmbeddingClient::from_env(Some("m".into())).is_err());
        });
    }

    #[test]
    fn from_env_accepts_a_project_endpoint_and_prefers_a_models_one() {
        temp_env_absent(|| {
            std::env::set_var(FOUNDRY_EMBEDDING_MODEL_ENV, "text-embedding-3-small");
            std::env::set_var(
                FOUNDRY_PROJECT_ENDPOINT_ENV,
                "https://myres.services.ai.azure.com/api/projects/proj",
            );
            let client = FoundryEmbeddingClient::from_env(None).expect("project endpoint suffices");
            assert_eq!(
                client.url(),
                "https://myres.openai.azure.com/openai/v1/embeddings"
            );
            assert!(matches!(client.inner.auth, Auth::Credential(_)));

            // The chat client's own primary name works too, so one Foundry
            // environment configures both clients.
            std::env::remove_var(FOUNDRY_PROJECT_ENDPOINT_ENV);
            std::env::set_var(
                FOUNDRY_ENDPOINT_ENV,
                "https://myres.services.ai.azure.com/api/projects/proj",
            );
            let aliased = FoundryEmbeddingClient::from_env(None).expect("alias is accepted");
            assert_eq!(
                aliased.url(),
                "https://myres.openai.azure.com/openai/v1/embeddings"
            );

            // With both set the Models endpoint wins, as upstream does.
            std::env::set_var(
                FOUNDRY_MODELS_ENDPOINT_ENV,
                "https://gw.example/foundry/models",
            );
            let client = FoundryEmbeddingClient::from_env(None).expect("models endpoint wins");
            assert_eq!(
                client.url(),
                "https://gw.example/foundry/openai/v1/embeddings"
            );
        });
    }

    /// A present-but-blank primary must not shadow the alias.
    #[test]
    fn a_blank_project_endpoint_falls_through_to_the_alias() {
        temp_env_absent(|| {
            std::env::set_var(FOUNDRY_EMBEDDING_MODEL_ENV, "m");
            std::env::set_var(FOUNDRY_PROJECT_ENDPOINT_ENV, "   ");
            std::env::set_var(
                FOUNDRY_ENDPOINT_ENV,
                "https://res.services.ai.azure.com/api/projects/p",
            );
            let client =
                FoundryEmbeddingClient::from_env(None).expect("the alias must still be read");
            assert_eq!(
                client.url(),
                "https://res.openai.azure.com/openai/v1/embeddings"
            );
        });
    }

    /// `std::env::set_var` mutates process-global state, so tests using
    /// [`temp_env_absent`] on different threads would see each other's
    /// variables. One lock makes them sequential; a poisoned lock is
    /// recovered rather than propagating one test's panic into every other.
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Run `f` with the Foundry embedding variables unset, restoring
    /// whatever was there before.
    fn temp_env_absent(f: impl FnOnce()) {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let keys = [
            FOUNDRY_MODELS_ENDPOINT_ENV,
            FOUNDRY_MODELS_API_KEY_ENV,
            FOUNDRY_EMBEDDING_MODEL_ENV,
            FOUNDRY_PROJECT_ENDPOINT_ENV,
            FOUNDRY_ENDPOINT_ENV,
        ];
        let saved: Vec<(&str, Option<String>)> =
            keys.iter().map(|k| (*k, std::env::var(k).ok())).collect();
        for key in keys {
            std::env::remove_var(key);
        }
        f();
        for (key, value) in saved {
            match value {
                Some(v) => std::env::set_var(key, v),
                None => std::env::remove_var(key),
            }
        }
    }
}
