//! Cohere multimodal embeddings: text, an image, and a text-and-image pair
//! embedded into one vector space, then compared.
//!
//! Two clients speak the same Cohere v2 embed API. `CohereEmbeddingClient`
//! calls the Cohere API with a Cohere key; `CohereFoundryEmbeddingClient`
//! calls a Cohere model deployed in a Microsoft Foundry resource (its
//! `/providers/cohere` route), with the resource key or Entra ID. The
//! Foundry one is where image embeddings in Foundry live now that
//! `FoundryEmbeddingClient` is text only.
//!
//! Skips gracefully unless one of them is configured:
//!
//! ```bash
//! COHERE_API_KEY=... COHERE_EMBEDDING_MODEL=embed-v4.0 \
//! cargo run -p agent-framework-examples --example cohere_embeddings
//!
//! az login && COHERE_FOUNDRY_RESOURCE=<resource> COHERE_EMBEDDING_MODEL=embed-v-4-0 \
//! cargo run -p agent-framework-examples --example cohere_embeddings
//! ```

use std::sync::Arc;

use agent_framework::cohere::{
    CohereEmbeddingClient, CohereEmbeddingOptions, CohereFoundryEmbeddingClient, CohereInputType,
};
use agent_framework::prelude::*;
use agent_framework_core::types::DataContent;

/// A 1x1 red PNG, so the example needs no image file.
const RED_PIXEL_PNG: [u8; 69] = [
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53,
    0xde, 0x00, 0x00, 0x00, 0x0c, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xf8, 0xcf, 0xc0, 0x00,
    0x00, 0x03, 0x01, 0x01, 0x00, 0xc9, 0xfe, 0x92, 0xef, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e,
    0x44, 0xae, 0x42, 0x60, 0x82,
];

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (norm(a) * norm(b))
}

#[tokio::main]
async fn main() -> Result<()> {
    let set = |key: &str| std::env::var(key).is_ok_and(|v| !v.trim().is_empty());
    if !set("COHERE_EMBEDDING_MODEL") {
        println!(
            "Set COHERE_EMBEDDING_MODEL and COHERE_API_KEY (or COHERE_FOUNDRY_RESOURCE) to run."
        );
        return Ok(());
    }
    let client: Arc<dyn EmbeddingClient> =
        if set("COHERE_FOUNDRY_RESOURCE") || set("COHERE_FOUNDRY_BASE_URL") {
            Arc::new(CohereFoundryEmbeddingClient::from_env()?)
        } else if set("COHERE_API_KEY") {
            Arc::new(CohereEmbeddingClient::from_env()?)
        } else {
            println!("Set COHERE_API_KEY, or COHERE_FOUNDRY_RESOURCE for a Foundry deployment.");
            return Ok(());
        };

    let image = Content::Data(DataContent::from_bytes(&RED_PIXEL_PNG, "image/png"));
    let inputs: Vec<EmbeddingInput> = vec![
        "A solid red square".into(),
        "Quarterly revenue grew by 12%".into(),
        image.clone().into(),
        // One vector for the text and the image together.
        EmbeddingInput::new(vec![Content::text("A product photo"), image]),
    ];
    let batch = client
        .get_embeddings(
            inputs,
            Some(
                EmbeddingGenerationOptions::new().with_input_type(CohereInputType::SearchDocument),
            ),
        )
        .await?;

    let labels = ["red text", "revenue text", "red image", "caption + image"];
    for (label, embedding) in labels.iter().zip(&batch) {
        println!("{label:>16}: {} dims", embedding.dimensions());
    }
    println!(
        "image vs 'A solid red square'   : {:.3}",
        cosine(&batch[2].vector, &batch[0].vector)
    );
    println!(
        "image vs 'Quarterly revenue...' : {:.3}",
        cosine(&batch[2].vector, &batch[1].vector)
    );
    if let Some(usage) = &batch.usage {
        println!("billed input tokens: {:?}", usage.input_token_count);
    }
    Ok(())
}
