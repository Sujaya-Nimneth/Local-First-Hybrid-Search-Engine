//! Local ONNX embedding backend backed by `fastembed`.
//!
//! Models are cached in the user's local data directory. Offline loads fail
//! before touching the network when required files are missing.

use std::path::PathBuf;
use std::sync::Mutex;

use fastembed::{TextEmbedding, TextInitOptions};

use super::{Embedder, EmbedderConfig};
use crate::error::{Error, Result};

/// Quantized ONNX text embedder.
pub struct OnnxEmbedder {
    model: Mutex<TextEmbedding>,
    dimensions: usize,
    micro_batch_size: usize,
}

impl OnnxEmbedder {
    /// Load the configured model, downloading it when `offline` is false.
    pub fn load(config: &EmbedderConfig) -> Result<Self> {
        if config.offline && !model_is_cached(config) {
            return Err(Error::ModelUnavailable(format!(
                "model {} is not cached at {}; run `sift model download` while online, or pass --no-embed",
                config.model.id(),
                config.cache_dir.display()
            )));
        }

        let options = TextInitOptions::new(config.model.fastembed())
            .with_cache_dir(config.cache_dir.clone())
            .with_show_download_progress(!config.offline)
            .with_max_length(config.max_length);

        let model = TextEmbedding::try_new(options).map_err(|error| {
            Error::Embedding(format!(
                "failed to load model {}: {error}",
                config.model.id()
            ))
        })?;

        Ok(Self {
            model: Mutex::new(model),
            dimensions: config.model.dimensions(),
            micro_batch_size: config.micro_batch_size.max(1),
        })
    }
}

impl Embedder for OnnxEmbedder {
    fn dimensions(&self) -> usize {
        self.dimensions
    }

    fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        let mut model = self
            .model
            .lock()
            .map_err(|_| Error::Embedding("embedding model lock poisoned".to_string()))?;

        model
            .embed(texts, Some(self.micro_batch_size))
            .map_err(|error| Error::Embedding(error.to_string()))
    }
}

/// Download and cache the configured model. Returns the cache directory.
pub fn download_model(config: &EmbedderConfig) -> Result<PathBuf> {
    if !model_is_cached(config) {
        let embedder = OnnxEmbedder::load(config)?;
        drop(embedder);
    }
    Ok(config.cache_dir.clone())
}

/// Whether every file fastembed needs is already present in the HF cache.
pub fn model_is_cached(config: &EmbedderConfig) -> bool {
    let model = config.model.fastembed();
    let Ok(info) = TextEmbedding::get_model_info(&model) else {
        return false;
    };

    let cache_dir = std::env::var_os("HF_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| config.cache_dir.clone());
    let cache = hf_hub::Cache::new(cache_dir);
    let repo = cache.model(info.model_code.clone());

    [
        info.model_file.as_str(),
        "tokenizer.json",
        "config.json",
        "special_tokens_map.json",
        "tokenizer_config.json",
    ]
    .iter()
    .all(|file| repo.get(file).is_some())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedder::Model;

    #[test]
    fn offline_load_fails_fast_with_actionable_message() {
        let directory = tempfile::tempdir().unwrap();
        let config = EmbedderConfig {
            model: Model::BgeSmallEnV15Q,
            cache_dir: directory.path().to_path_buf(),
            offline: true,
            ..EmbedderConfig::default()
        };

        let Err(error) = OnnxEmbedder::load(&config) else {
            panic!("offline load should fail when the cache is empty");
        };

        assert!(matches!(error, Error::ModelUnavailable(_)));
        let message = error.to_string();
        assert!(message.contains("sift model download"), "{message}");
        assert!(message.contains("--no-embed"), "{message}");
    }

    #[test]
    fn empty_cache_is_not_cached() {
        let directory = tempfile::tempdir().unwrap();
        let config = EmbedderConfig {
            cache_dir: directory.path().to_path_buf(),
            ..EmbedderConfig::default()
        };

        assert!(!model_is_cached(&config));
    }

    #[test]
    #[ignore = "downloads and runs the quantized ONNX model"]
    fn onnx_backend_embeds_text() {
        let config = EmbedderConfig::default();
        let embedder = OnnxEmbedder::load(&config).expect("load model");

        let vectors = embedder
            .embed_batch(&["hello world".to_string(), "local search".to_string()])
            .unwrap();

        assert_eq!(embedder.dimensions(), 384);
        assert_eq!(vectors.len(), 2);
        assert!(vectors.iter().all(|vector| vector.len() == 384));
        let norm = vectors[0]
            .iter()
            .map(|value| value * value)
            .sum::<f32>()
            .sqrt();
        assert!((norm - 1.0).abs() < 0.1, "norm was {norm}");
    }
}
