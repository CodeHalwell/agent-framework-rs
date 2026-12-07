//! # agent-framework-cohere
//!
//! Cohere multimodal embeddings for `agent-framework-rs`, ported from
//! upstream's `agent-framework-cohere` package (upstream #10493).
//!
//! Two clients share one wire format, Cohere's v2 embed API
//! (`POST {base_url}/v2/embed`):
//!
//! | Client | Base URL | Authentication |
//! | --- | --- | --- |
//! | [`CohereEmbeddingClient`] | `https://api.cohere.com` (or `COHERE_BASE_URL`) | Cohere API key |
//! | [`CohereFoundryEmbeddingClient`] | `https://{resource}.services.ai.azure.com/providers/cohere` | Foundry key, or Entra ID |
//!
//! The Foundry client exists because the Foundry embeddings client in
//! `agent-framework-foundry` no longer embeds images: upstream moved it onto
//! the OpenAI-compatible `/openai/v1` route, which is text only. Cohere
//! models deployed in a Foundry resource are reached through the resource's
//! `/providers/cohere` route instead, which serves the Cohere API itself, so
//! text, images and combined inputs work the same way on both clients.
//!
//! ```no_run
//! use agent_framework_cohere::{CohereEmbeddingClient, CohereEmbeddingOptions, CohereInputType};
//! use agent_framework_core::client::EmbeddingClient;
//! use agent_framework_core::types::{Content, DataContent, EmbeddingGenerationOptions, EmbeddingInput};
//!
//! # async fn demo(png: &[u8]) -> agent_framework_core::error::Result<()> {
//! // COHERE_API_KEY and COHERE_EMBEDDING_MODEL=embed-v4.0
//! let client = CohereEmbeddingClient::from_env()?;
//! let image = Content::Data(DataContent::from_bytes(png, "image/png"));
//! let batch = client
//!     .get_embeddings(
//!         vec![
//!             "A photo of a red bicycle".into(),
//!             image.clone().into(),
//!             // One combined text-and-image vector.
//!             EmbeddingInput::new(vec![Content::text("A product photo"), image]),
//!         ],
//!         Some(EmbeddingGenerationOptions::new().with_input_type(CohereInputType::SearchDocument)),
//!     )
//!     .await?;
//! assert_eq!(batch.len(), 3);
//! # Ok(())
//! # }
//! ```
//!
//! See [`embeddings`] for the request mapping, batching and error handling,
//! and [`foundry`] for the Foundry route and its authentication.
//!
//! # Environment
//!
//! | Variable | Used by | Meaning |
//! | --- | --- | --- |
//! | `COHERE_EMBEDDING_MODEL` | both | The model, or Foundry deployment, name (required) |
//! | `COHERE_API_KEY` | [`CohereEmbeddingClient`] | Cohere API key (required) |
//! | `COHERE_BASE_URL` | [`CohereEmbeddingClient`] | Base URL override |
//! | `COHERE_FOUNDRY_BASE_URL` | [`CohereFoundryEmbeddingClient`] | Full base URL, ending in `/providers/cohere`; wins over the resource |
//! | `COHERE_FOUNDRY_RESOURCE` | [`CohereFoundryEmbeddingClient`] | Foundry resource name |
//! | `COHERE_FOUNDRY_API_KEY` | [`CohereFoundryEmbeddingClient`] | Foundry resource key; Entra ID when unset |

pub mod embeddings;
pub mod foundry;

pub use embeddings::{
    CohereEmbeddingClient, CohereEmbeddingOptions, CohereInputType, CohereTruncate,
    COHERE_API_BASE_URL, COHERE_API_KEY_ENV, COHERE_BASE_URL_ENV, COHERE_EMBEDDING_MODEL_ENV,
    COHERE_MAX_INPUTS_PER_REQUEST,
};
pub use foundry::{
    foundry_base_url, CohereFoundryEmbeddingClient, COHERE_FOUNDRY_API_KEY_ENV,
    COHERE_FOUNDRY_BASE_URL_ENV, COHERE_FOUNDRY_RESOURCE_ENV, DEFAULT_SCOPE,
};

/// The HTTP client every request from this crate goes through, carrying the
/// framework's `User-Agent`
/// ([`agent_framework_core::user_agent::user_agent`]), as the sibling
/// provider crates' clients do.
///
/// Redirects use `reqwest`'s default policy, which follows them but drops
/// `Authorization` when the host or port changes. Upstream follows
/// redirects too, and relies on `httpx` doing the same, so a bearer token
/// (a Cohere key or an Entra ID token) is never sent to another origin.
/// The `a_bearer_token_is_not_sent_on_a_cross_origin_redirect` loopback
/// test pins this.
pub(crate) fn http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .user_agent(agent_framework_core::user_agent::user_agent(
            env!("CARGO_PKG_NAME"),
            env!("CARGO_PKG_VERSION"),
        ))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
}
