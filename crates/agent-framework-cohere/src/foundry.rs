//! Cohere models deployed in Microsoft Foundry.
//!
//! Rust equivalent of upstream's `RawCohereFoundryEmbeddingClient`
//! (`agent_framework_cohere/_foundry_client.py`). A Foundry resource serves
//! the Cohere v2 API itself under `/providers/cohere`, so requests go to
//! `POST {base_url}/v2/embed` with exactly the body
//! [`CohereEmbeddingClient`](crate::CohereEmbeddingClient) sends, and text,
//! image and combined inputs work the same way. This is where image
//! embeddings in Foundry went when `agent-framework-foundry`'s
//! `FoundryEmbeddingClient` moved onto the text-only `/openai/v1` route.
//!
//! # Base URL
//!
//! Either the resource name, giving [`foundry_base_url`]
//! (`https://{resource}.services.ai.azure.com/providers/cohere`), or a full
//! base URL ending in `/providers/cohere`, for a sovereign cloud or a
//! gateway. In [`CohereFoundryEmbeddingClient::from_env`],
//! `COHERE_FOUNDRY_BASE_URL` wins over `COHERE_FOUNDRY_RESOURCE`, as
//! upstream's `base_url` takes precedence over `resource`.
//!
//! # Authentication
//!
//! - A Foundry resource key ([`CohereFoundryEmbeddingClient::with_key`]),
//!   sent as `Authorization: Bearer <key>` as the Cohere SDK sends it
//!   upstream.
//! - A Microsoft Entra ID [`TokenCredential`]
//!   ([`CohereFoundryEmbeddingClient::with_credential`]), asked for
//!   [`DEFAULT_SCOPE`] before each request. A token is only ever sent over
//!   HTTPS: a request to a non-`https` base URL is refused before the
//!   credential is asked for a token. Redirects to another origin drop the
//!   token (see [`crate`]'s HTTP client).
//!
//! Upstream takes a token *provider* callable and serialises calls to a
//! synchronous one on a worker thread. A [`TokenCredential`] is already
//! async and owns its own caching and locking, so none of that machinery
//! has a counterpart here.

use std::sync::Arc;

use agent_framework_azure::TokenCredential;
use agent_framework_core::client::EmbeddingClient;
use agent_framework_core::error::{Error, Result};
use agent_framework_core::types::{
    EmbeddingGenerationOptions, EmbeddingInput, GeneratedEmbeddings,
};

use crate::embeddings::{non_blank_env, required_model_env, Auth, Engine};

/// The Foundry resource name; see [`foundry_base_url`].
pub const COHERE_FOUNDRY_RESOURCE_ENV: &str = "COHERE_FOUNDRY_RESOURCE";
/// A full Cohere-compatible Foundry base URL, ending in `/providers/cohere`.
/// Wins over [`COHERE_FOUNDRY_RESOURCE_ENV`].
pub const COHERE_FOUNDRY_BASE_URL_ENV: &str = "COHERE_FOUNDRY_BASE_URL";
/// The Foundry resource key. Without it, `from_env` uses Entra ID.
pub const COHERE_FOUNDRY_API_KEY_ENV: &str = "COHERE_FOUNDRY_API_KEY";

/// The Entra ID scope requested for a Foundry token: the Azure AI Services
/// data-plane audience, the one upstream's documented
/// `get_bearer_token_provider(credential, …)` call uses.
pub const DEFAULT_SCOPE: &str = "https://cognitiveservices.azure.com/.default";

/// The Cohere-compatible base URL of a Foundry resource:
/// `https://{resource}.services.ai.azure.com/providers/cohere`.
pub fn foundry_base_url(resource: &str) -> String {
    format!(
        "https://{}.services.ai.azure.com/providers/cohere",
        resource.trim()
    )
}

/// A Cohere embeddings client for models deployed in Microsoft Foundry.
///
/// ```no_run
/// # use std::sync::Arc;
/// # use agent_framework_cohere::{foundry_base_url, CohereFoundryEmbeddingClient, DEFAULT_SCOPE};
/// # use agent_framework_azure::DefaultAzureCredential;
/// # use agent_framework_core::client::EmbeddingClient;
/// # async fn demo() -> agent_framework_core::error::Result<()> {
/// let client = CohereFoundryEmbeddingClient::with_credential(
///     foundry_base_url("my-foundry-resource"),
///     Arc::new(DefaultAzureCredential::new(DEFAULT_SCOPE)),
///     "embed-v-4-0",
/// );
/// let batch = client.get_embeddings(vec!["A red bicycle".into()], None).await?;
/// # let _ = batch;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct CohereFoundryEmbeddingClient {
    inner: Arc<Engine>,
}

impl std::fmt::Debug for CohereFoundryEmbeddingClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CohereFoundryEmbeddingClient")
            .field("base_url", &self.inner.base_url)
            .field("model", &self.inner.model)
            .field(
                "auth",
                &match self.inner.auth {
                    Auth::Key(_) => "api-key",
                    Auth::Credential { .. } => "token-credential",
                },
            )
            .finish_non_exhaustive()
    }
}

impl CohereFoundryEmbeddingClient {
    /// Create a client authenticating with the Foundry resource key.
    ///
    /// `base_url` is the full Cohere-compatible base URL; build it from a
    /// resource name with [`foundry_base_url`].
    pub fn with_key(
        base_url: impl Into<String>,
        api_key: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        Self {
            inner: Arc::new(Engine::new(base_url, model, Auth::Key(api_key.into()))),
        }
    }

    /// Create a client authenticating with a Microsoft Entra ID
    /// [`TokenCredential`], asked for [`DEFAULT_SCOPE`].
    ///
    /// `base_url` must be `https`. That is checked when a request is made,
    /// before a token is fetched, as upstream checks it.
    pub fn with_credential(
        base_url: impl Into<String>,
        credential: Arc<dyn TokenCredential>,
        model: impl Into<String>,
    ) -> Self {
        Self {
            inner: Arc::new(Engine::new(
                base_url,
                model,
                Auth::Credential {
                    credential,
                    scope: DEFAULT_SCOPE.to_string(),
                },
            )),
        }
    }

    /// Build a client from the environment:
    ///
    /// - the model from `COHERE_EMBEDDING_MODEL` (required);
    /// - the base URL from `COHERE_FOUNDRY_BASE_URL`, or else
    ///   [`foundry_base_url`] of `COHERE_FOUNDRY_RESOURCE` (one is required);
    /// - the key from `COHERE_FOUNDRY_API_KEY`, or else
    ///   `DefaultAzureCredential` scoped to [`DEFAULT_SCOPE`].
    ///
    /// Upstream requires a key or a token provider to be passed. Falling
    /// back to `DefaultAzureCredential` instead matches how this
    /// workspace's other Foundry clients' `from_env` behave, so a
    /// managed-identity or `az login` environment works with no key
    /// configured.
    pub fn from_env() -> Result<Self> {
        let model = required_model_env()?;
        let base_url = non_blank_env(COHERE_FOUNDRY_BASE_URL_ENV)
            .or_else(|| non_blank_env(COHERE_FOUNDRY_RESOURCE_ENV).map(|r| foundry_base_url(&r)))
            .ok_or_else(|| {
                Error::Configuration(format!(
                    "Cohere Foundry requires {COHERE_FOUNDRY_RESOURCE_ENV} or \
                     {COHERE_FOUNDRY_BASE_URL_ENV}"
                ))
            })?;
        Ok(match non_blank_env(COHERE_FOUNDRY_API_KEY_ENV) {
            Some(key) => Self::with_key(base_url, key, model),
            None => Self::with_credential(
                base_url,
                Arc::new(agent_framework_azure::DefaultAzureCredential::new(
                    DEFAULT_SCOPE,
                )),
                model,
            ),
        })
    }

    /// Override the Entra ID scope (see [`DEFAULT_SCOPE`]). No effect on the
    /// key path.
    pub fn with_scope(mut self, scope: impl Into<String>) -> Self {
        if let Auth::Credential { scope: current, .. } = &mut Arc::make_mut(&mut self.inner).auth {
            *current = scope.into();
        }
        self
    }

    /// The default embedding model (deployment).
    pub fn model(&self) -> &str {
        &self.inner.model
    }

    /// The base URL requests go to, as upstream's `service_url()` reports it.
    pub fn service_url(&self) -> &str {
        &self.inner.base_url
    }
}

#[async_trait::async_trait]
impl EmbeddingClient for CohereFoundryEmbeddingClient {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embeddings::{
        CohereEmbeddingClient, COHERE_API_KEY_ENV, COHERE_BASE_URL_ENV, COHERE_EMBEDDING_MODEL_ENV,
    };

    #[test]
    fn a_resource_builds_the_providers_cohere_base_url() {
        assert_eq!(
            foundry_base_url("my-resource"),
            "https://my-resource.services.ai.azure.com/providers/cohere"
        );
        let client =
            CohereFoundryEmbeddingClient::with_key(foundry_base_url("my-resource"), "k", "m");
        assert_eq!(
            client.service_url(),
            "https://my-resource.services.ai.azure.com/providers/cohere"
        );
        assert_eq!(
            client.inner.url(),
            "https://my-resource.services.ai.azure.com/providers/cohere/v2/embed"
        );
    }

    #[test]
    fn foundry_from_env_prefers_the_base_url_and_falls_back_to_entra() {
        with_clean_env(|| {
            assert!(CohereFoundryEmbeddingClient::from_env()
                .unwrap_err()
                .to_string()
                .contains(COHERE_EMBEDDING_MODEL_ENV));

            std::env::set_var(COHERE_EMBEDDING_MODEL_ENV, "embed-v-4-0");
            let err = CohereFoundryEmbeddingClient::from_env().unwrap_err();
            assert!(
                err.to_string().contains(COHERE_FOUNDRY_RESOURCE_ENV),
                "{err}"
            );

            std::env::set_var(COHERE_FOUNDRY_RESOURCE_ENV, "ignored");
            std::env::set_var(
                COHERE_FOUNDRY_BASE_URL_ENV,
                "https://custom.services.ai.azure.com/providers/cohere",
            );
            std::env::set_var(COHERE_FOUNDRY_API_KEY_ENV, "env-key");
            let client = CohereFoundryEmbeddingClient::from_env().unwrap();
            assert_eq!(client.model(), "embed-v-4-0");
            assert_eq!(
                client.service_url(),
                "https://custom.services.ai.azure.com/providers/cohere"
            );
            assert!(matches!(client.inner.auth, Auth::Key(ref k) if k == "env-key"));

            // The resource is used when no base URL is set.
            std::env::remove_var(COHERE_FOUNDRY_BASE_URL_ENV);
            std::env::set_var(COHERE_FOUNDRY_RESOURCE_ENV, "res");
            let client = CohereFoundryEmbeddingClient::from_env().unwrap();
            assert_eq!(client.service_url(), foundry_base_url("res"));

            // No key: Entra ID, for the data-plane scope.
            std::env::set_var(COHERE_FOUNDRY_API_KEY_ENV, "  ");
            let client = CohereFoundryEmbeddingClient::from_env().unwrap();
            assert!(matches!(
                client.inner.auth,
                Auth::Credential { ref scope, .. } if scope == DEFAULT_SCOPE
            ));
            let client = client.with_scope("https://sovereign/.default");
            assert!(matches!(
                client.inner.auth,
                Auth::Credential { ref scope, .. } if scope == "https://sovereign/.default"
            ));
        });
    }

    #[test]
    fn cohere_from_env_requires_a_key_and_a_model() {
        with_clean_env(|| {
            let err = CohereEmbeddingClient::from_env().unwrap_err();
            assert!(err.to_string().contains(COHERE_API_KEY_ENV), "{err}");

            std::env::set_var(COHERE_API_KEY_ENV, "env-key");
            let err = CohereEmbeddingClient::from_env().unwrap_err();
            assert!(
                err.to_string().contains(COHERE_EMBEDDING_MODEL_ENV),
                "{err}"
            );

            std::env::set_var(COHERE_EMBEDDING_MODEL_ENV, "embed-v4.0");
            let client = CohereEmbeddingClient::from_env().unwrap();
            assert_eq!(client.model(), "embed-v4.0");
            assert_eq!(client.service_url(), crate::COHERE_API_BASE_URL);

            std::env::set_var(COHERE_BASE_URL_ENV, "https://custom.cohere.test/");
            let client = CohereEmbeddingClient::from_env().unwrap();
            assert_eq!(client.service_url(), "https://custom.cohere.test");
        });
    }

    /// `std::env::set_var` is process-global, so tests touching the
    /// environment take one lock and restore what was there before, keeping
    /// a developer's real Cohere settings out of them (upstream's
    /// `clear_cohere_env` fixture).
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn with_clean_env(f: impl FnOnce()) {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let keys = [
            COHERE_API_KEY_ENV,
            COHERE_EMBEDDING_MODEL_ENV,
            COHERE_BASE_URL_ENV,
            COHERE_FOUNDRY_API_KEY_ENV,
            COHERE_FOUNDRY_RESOURCE_ENV,
            COHERE_FOUNDRY_BASE_URL_ENV,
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
