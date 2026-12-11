//! Text embedding abstraction and local ONNX backend.
//!
//! [`Embedder`] keeps the ingestion pipeline testable: production uses a
//! quantized ONNX model through [`OnnxEmbedder`], while tests use
//! [`MockEmbedder`] without downloading weights.

use std::path::PathBuf;

use crate::error::{Error, Result};

mod onnx;

pub use onnx::{OnnxEmbedder, download_model, model_is_cached};

/// A text embedding backend.
pub trait Embedder: Send + Sync {
    /// Number of dimensions produced by this backend.
    fn dimensions(&self) -> usize;

    /// Embed one micro-batch of texts.
    fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>>;

    /// Embed a single query.
    fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        let texts = [text.to_string()];
        let mut vectors = self.embed_batch(&texts)?;
        vectors
            .pop()
            .ok_or_else(|| Error::Embedding("embedder returned no vector".to_string()))
    }
}

/// Quantized models supported by the local ONNX backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Model {
    /// BAAI BGE small English v1.5, quantized. 384 dimensions.
    #[default]
    BgeSmallEnV15Q,
    /// all-MiniLM-L6-v2, quantized. 384 dimensions.
    AllMiniLmL6V2Q,
}

impl Model {
    /// Stable model identifier used in messages and metadata.
    pub fn id(self) -> &'static str {
        match self {
            Self::BgeSmallEnV15Q => "BGESmallENV15Q",
            Self::AllMiniLmL6V2Q => "AllMiniLML6V2Q",
        }
    }

    /// Embedding dimensions produced by the model.
    pub fn dimensions(self) -> usize {
        384
    }

    pub(crate) fn fastembed(self) -> fastembed::EmbeddingModel {
        match self {
            Self::BgeSmallEnV15Q => fastembed::EmbeddingModel::BGESmallENV15Q,
            Self::AllMiniLmL6V2Q => fastembed::EmbeddingModel::AllMiniLML6V2Q,
        }
    }
}

/// Configuration for the local ONNX embedder.
#[derive(Debug, Clone)]
pub struct EmbedderConfig {
    /// Quantized model to load.
    pub model: Model,
    /// Directory used by the Hugging Face cache.
    pub cache_dir: PathBuf,
    /// Refuse to touch the network when the model is not cached.
    pub offline: bool,
    /// Maximum texts per ONNX inference batch.
    pub micro_batch_size: usize,
    /// Tokenizer truncation length.
    pub max_length: usize,
}

impl Default for EmbedderConfig {
    fn default() -> Self {
        Self {
            model: Model::default(),
            cache_dir: default_cache_dir(),
            offline: false,
            micro_batch_size: 32,
            max_length: 512,
        }
    }
}

/// Default model cache in the user's local data directory.
///
/// `SIFT_MODEL_DIR` overrides the location, which is useful for tests and for
/// pinning a shared cache.
pub fn default_cache_dir() -> PathBuf {
    if let Some(directory) = std::env::var_os("SIFT_MODEL_DIR") {
        return PathBuf::from(directory);
    }

    dirs::data_local_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("sift")
        .join("models")
}

/// Embed texts in bounded micro-batches, validating count and dimensions.
pub fn embed_all(
    embedder: &dyn Embedder,
    texts: &[String],
    micro_batch_size: usize,
) -> Result<Vec<Vec<f32>>> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }

    let batch_size = micro_batch_size.max(1);
    let mut vectors = Vec::with_capacity(texts.len());

    for batch in texts.chunks(batch_size) {
        let embedded = embedder.embed_batch(batch)?;
        if embedded.len() != batch.len() {
            return Err(Error::Embedding(format!(
                "expected {} vectors, got {}",
                batch.len(),
                embedded.len()
            )));
        }
        for vector in &embedded {
            if vector.len() != embedder.dimensions() {
                return Err(Error::Embedding(format!(
                    "expected {} dimensions, got {}",
                    embedder.dimensions(),
                    vector.len()
                )));
            }
        }
        vectors.extend(embedded);
    }

    Ok(vectors)
}

/// Deterministic embedder for tests and offline CI.
///
/// Vectors are derived from a BLAKE3 XOF of the text and L2-normalized, so
/// cosine similarity is meaningful while remaining fully deterministic.
pub struct MockEmbedder {
    dimensions: usize,
}

impl MockEmbedder {
    /// Create a mock embedder with the given dimensionality.
    pub fn new(dimensions: usize) -> Self {
        Self {
            dimensions: dimensions.max(1),
        }
    }

    fn vector(&self, text: &str) -> Vec<f32> {
        let mut hasher = blake3::Hasher::new();
        hasher.update(text.as_bytes());
        let mut reader = hasher.finalize_xof();
        let mut bytes = vec![0u8; self.dimensions * 4];
        reader.fill(&mut bytes);

        let mut vector: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| {
                let value = u32::from_le_bytes(*chunk);
                (value as f32 / u32::MAX as f32) * 2.0 - 1.0
            })
            .collect();

        let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
        if norm > 0.0 {
            for value in &mut vector {
                *value /= norm;
            }
        } else if let Some(first) = vector.first_mut() {
            *first = 1.0;
        }

        vector
    }
}

impl Embedder for MockEmbedder {
    fn dimensions(&self) -> usize {
        self.dimensions
    }

    fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|text| self.vector(text)).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn norm(vector: &[f32]) -> f32 {
        vector.iter().map(|value| value * value).sum::<f32>().sqrt()
    }

    #[test]
    fn mock_embeddings_are_deterministic_and_normalized() {
        let embedder = MockEmbedder::new(16);

        let first = embedder.embed_batch(&["alpha".to_string()]).unwrap();
        let second = embedder.embed_batch(&["alpha".to_string()]).unwrap();
        let other = embedder.embed_batch(&["beta".to_string()]).unwrap();

        assert_eq!(first, second);
        assert_ne!(first, other);
        assert_eq!(first[0].len(), 16);
        assert!((norm(&first[0]) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn embed_all_respects_micro_batches() {
        let embedder = MockEmbedder::new(8);
        let texts: Vec<String> = (0..5).map(|index| format!("text {index}")).collect();

        let vectors = embed_all(&embedder, &texts, 2).unwrap();

        assert_eq!(vectors.len(), 5);
        assert!(vectors.iter().all(|vector| vector.len() == 8));
    }

    #[test]
    fn embed_query_returns_one_vector() {
        let embedder = MockEmbedder::new(8);

        let vector = embedder.embed_query("query").unwrap();

        assert_eq!(vector.len(), 8);
    }
}
