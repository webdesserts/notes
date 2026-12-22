//! Embedding manager for provider lifecycle and query/document encoding.

use anyhow::{Context, Result};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use tokio::sync::RwLock;

use crate::config::{EmbeddingConfig, EmbeddingProviderKind};

#[cfg(test)]
use super::provider::CandleProvider;
use super::provider::{
    DisabledProvider, EmbeddingError, EmbeddingProvider, provider_from_config_with_fallback,
};

/// Manages semantic embedding provider lifecycle and encoding.
///
/// Delegates model loading and inference to a pluggable [`EmbeddingProvider`],
/// validates provider output dimensions, and tracks diagnostic encoding counts.
/// Vector persistence and legacy JSON cache archival are owned by SQLite
/// [`crate::index::store`].
pub struct EmbeddingManager {
    /// Active embedding backend (default: non-blocking [`super::provider::CandleProvider`])
    provider: Arc<dyn EmbeddingProvider>,
    /// Whether semantic embeddings are enabled (when `false`, retrieval
    /// degrades cleanly to lexical FTS5 + graph without loading any model).
    enabled: bool,
    /// Whether the provider has been initialized.
    initialized: RwLock<bool>,
    /// Number of texts sent to the model for encoding since construction.
    /// Diagnostic counter used by tests and telemetry.
    encoded_text_count: AtomicU64,
}

impl EmbeddingManager {
    /// Create a new embedding manager backed by the default [`CandleProvider`].
    ///
    /// The model will be downloaded automatically if not present (unless
    /// compiled with `embedded-model`).
    #[cfg(test)]
    pub fn new(vault_path: &Path) -> Self {
        let model_dir = vault_path.join(".obsidian/models/all-MiniLM-L6-v2");
        Self::with_provider(vault_path, Arc::new(CandleProvider::new(model_dir)))
    }

    /// Create a new embedding manager from [`EmbeddingConfig`], selecting
    /// [`super::onnx::LocalOnnxProvider`] when configured and installed locally,
    /// returning a disabled manager for [`EmbeddingProviderKind::Disabled`], or
    /// falling back to [`super::provider::CandleProvider`] when local ONNX
    /// weights are absent.
    pub fn from_config(vault_path: &Path, config: &EmbeddingConfig) -> Self {
        if config.provider == EmbeddingProviderKind::Disabled {
            return Self::disabled(vault_path);
        }
        let provider = provider_from_config_with_fallback(config, vault_path);
        Self::with_provider(vault_path, provider)
    }

    /// Create a new embedding manager backed by an explicit [`EmbeddingProvider`].
    pub fn with_provider(_vault_path: &Path, provider: Arc<dyn EmbeddingProvider>) -> Self {
        Self {
            provider,
            enabled: true,
            initialized: RwLock::new(false),
            encoded_text_count: AtomicU64::new(0),
        }
    }

    /// Create a disabled embedding manager that never loads a model and causes
    /// retrieval to degrade cleanly to lexical FTS5 + graph mode.
    ///
    /// Uses [`DisabledProvider`] (`provider_id = "disabled"`) so disabled-mode
    /// index metadata never collides with or poisons an active provider's
    /// SQLite index generation.
    pub fn disabled(vault_path: &Path) -> Self {
        let mut manager = Self::with_provider(vault_path, Arc::new(DisabledProvider));
        manager.enabled = false;
        manager
    }

    /// Whether semantic embeddings are enabled on this manager.
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Access the underlying embedding provider metadata and capabilities.
    pub fn provider(&self) -> &dyn EmbeddingProvider {
        self.provider.as_ref()
    }

    /// Embedding vector dimension produced by the active provider.
    pub fn dim(&self) -> usize {
        self.provider.dim()
    }

    /// Maximum input token length configured on the active provider.
    pub fn max_tokens(&self) -> usize {
        self.provider.max_tokens()
    }

    /// Canonical model identifier of the active provider.
    pub fn model_id(&self) -> &str {
        self.provider.model_id()
    }

    /// Initialize the active embedding provider (idempotent).
    ///
    /// No-op when embeddings are disabled. Holds the write lock for the entire
    /// initialization to prevent TOCTOU races across concurrent callers.
    pub async fn initialize(&self) -> Result<()> {
        if !self.enabled {
            return Ok(());
        }

        let mut initialized = self.initialized.write().await;
        if *initialized {
            return Ok(());
        }

        self.provider
            .initialize()
            .await
            .context("Failed to initialize embedding provider")?;

        anyhow::ensure!(
            self.provider.dim() > 0,
            "embedding provider `{}` ({}) reported zero dimension",
            self.provider.provider_id(),
            self.provider.model_id()
        );

        *initialized = true;

        tracing::info!(
            provider = self.provider.provider_id(),
            model_id = self.provider.model_id(),
            dim = self.provider.dim(),
            max_tokens = self.provider.max_tokens(),
            "Embedding manager initialized"
        );
        Ok(())
    }

    /// Ensure the active provider is initialized before encoding.
    async fn ensure_loaded(&self) -> Result<()> {
        if !*self.initialized.read().await {
            self.initialize().await?;
        }
        Ok(())
    }

    /// Encode query texts through the active provider.
    pub async fn encode_query_texts(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        anyhow::ensure!(self.enabled, "embeddings are disabled");
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        self.ensure_loaded().await?;
        let expected_dim = self.provider.dim();
        let mut results = Vec::with_capacity(texts.len());
        for text in texts {
            let embedding = self.provider.embed_query(text).await?;
            if embedding.len() != expected_dim {
                return Err(EmbeddingError::DimensionMismatch {
                    expected: expected_dim,
                    actual: embedding.len(),
                }
                .into());
            }
            self.encoded_text_count.fetch_add(1, Ordering::Relaxed);
            results.push(embedding);
        }
        Ok(results)
    }

    /// Encode section chunk documents directly through the active provider.
    pub async fn encode_documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        anyhow::ensure!(self.enabled, "embeddings are disabled");
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        self.ensure_loaded().await?;
        let expected_dim = self.provider.dim();
        let embeddings = self.provider.embed_documents(texts).await?;
        anyhow::ensure!(
            embeddings.len() == texts.len(),
            "embedding provider `{}` returned {} vectors for {} input texts",
            self.provider.provider_id(),
            embeddings.len(),
            texts.len()
        );
        for embedding in &embeddings {
            if embedding.len() != expected_dim {
                return Err(EmbeddingError::DimensionMismatch {
                    expected: expected_dim,
                    actual: embedding.len(),
                }
                .into());
            }
        }
        self.encoded_text_count
            .fetch_add(texts.len() as u64, Ordering::Relaxed);
        Ok(embeddings)
    }

    /// Compatibility no-op for note invalidation.
    ///
    /// Vector persistence and incremental re-indexing are owned by SQLite
    /// [`crate::index::store`]; this method remains temporarily until the file
    /// watcher retires its legacy invalidation calls.
    pub async fn invalidate(&self, _note_path: &str) {}

    /// Number of texts sent to the model for encoding since construction.
    pub fn encoded_text_count(&self) -> u64 {
        self.encoded_text_count.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embeddings::onnx::ONNX_PROVIDER_ID;
    use crate::embeddings::provider::{
        CANDLE_PROVIDER_ID, DISABLED_PROVIDER_ID, StubEmbeddingProvider,
    };
    use std::sync::atomic::AtomicUsize;

    struct CountingProvider {
        dim: usize,
        init_calls: AtomicUsize,
        query_calls: AtomicUsize,
        doc_calls: AtomicUsize,
    }

    impl CountingProvider {
        fn new(dim: usize) -> Self {
            Self {
                dim,
                init_calls: AtomicUsize::new(0),
                query_calls: AtomicUsize::new(0),
                doc_calls: AtomicUsize::new(0),
            }
        }
    }

    #[async_trait::async_trait]
    impl EmbeddingProvider for CountingProvider {
        fn provider_id(&self) -> &str {
            "counting"
        }

        fn model_id(&self) -> &str {
            "counting-model"
        }

        fn dim(&self) -> usize {
            self.dim
        }

        fn max_tokens(&self) -> usize {
            256
        }

        fn model_fingerprint(&self) -> Option<String> {
            Some("counting-fp".to_string())
        }

        async fn initialize(&self) -> std::result::Result<(), EmbeddingError> {
            self.init_calls.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }

        async fn embed_query(&self, _text: &str) -> std::result::Result<Vec<f32>, EmbeddingError> {
            self.query_calls.fetch_add(1, Ordering::SeqCst);
            Ok(vec![0.25; self.dim])
        }

        async fn embed_documents(
            &self,
            texts: &[&str],
        ) -> std::result::Result<Vec<Vec<f32>>, EmbeddingError> {
            self.doc_calls.fetch_add(1, Ordering::SeqCst);
            Ok(vec![vec![0.5; self.dim]; texts.len()])
        }
    }

    enum FaultMode {
        ShortBatch,
        WrongDocDim(usize),
        WrongQueryDim(usize),
    }

    struct FaultyEmbeddingProvider {
        dim: usize,
        mode: FaultMode,
    }

    #[async_trait::async_trait]
    impl EmbeddingProvider for FaultyEmbeddingProvider {
        fn provider_id(&self) -> &str {
            "faulty"
        }

        fn model_id(&self) -> &str {
            "faulty-model"
        }

        fn dim(&self) -> usize {
            self.dim
        }

        fn max_tokens(&self) -> usize {
            256
        }

        fn model_fingerprint(&self) -> Option<String> {
            Some("faulty-fp".to_string())
        }

        async fn embed_query(&self, _text: &str) -> std::result::Result<Vec<f32>, EmbeddingError> {
            match self.mode {
                FaultMode::WrongQueryDim(actual_dim) => Ok(vec![0.5; actual_dim]),
                _ => Ok(vec![0.5; self.dim]),
            }
        }

        async fn embed_documents(
            &self,
            texts: &[&str],
        ) -> std::result::Result<Vec<Vec<f32>>, EmbeddingError> {
            match self.mode {
                FaultMode::ShortBatch => {
                    let count = texts.len().saturating_sub(1);
                    Ok(vec![vec![0.5; self.dim]; count])
                }
                FaultMode::WrongDocDim(actual_dim) => Ok(vec![vec![0.5; actual_dim]; texts.len()]),
                FaultMode::WrongQueryDim(_) => Ok(vec![vec![0.5; self.dim]; texts.len()]),
            }
        }
    }

    #[test]
    fn from_config_routes_all_provider_kinds() {
        let vault = tempfile::tempdir().unwrap();

        // Disabled -> DisabledProvider with enabled == false.
        let disabled_cfg = EmbeddingConfig {
            provider: EmbeddingProviderKind::Disabled,
            ..EmbeddingConfig::default()
        };
        let disabled = EmbeddingManager::from_config(vault.path(), &disabled_cfg);
        assert!(!disabled.is_enabled());
        assert_eq!(disabled.provider().provider_id(), DISABLED_PROVIDER_ID);
        assert_eq!(disabled.model_id(), "disabled");

        // Candle -> CandleProvider.
        let candle_cfg = EmbeddingConfig {
            provider: EmbeddingProviderKind::Candle,
            ..EmbeddingConfig::default()
        };
        let candle = EmbeddingManager::from_config(vault.path(), &candle_cfg);
        assert!(candle.is_enabled());
        assert_eq!(candle.provider().provider_id(), CANDLE_PROVIDER_ID);

        // LocalOnnx with weights present -> LocalOnnxProvider.
        let onnx_dir = vault.path().join("onnx-weights");
        std::fs::create_dir_all(onnx_dir.join("onnx")).unwrap();
        std::fs::write(onnx_dir.join("onnx/model_quantized.onnx"), b"stub").unwrap();
        std::fs::write(onnx_dir.join("tokenizer.json"), b"{}").unwrap();
        let onnx_present_cfg = EmbeddingConfig {
            provider: EmbeddingProviderKind::LocalOnnx,
            model_path: Some(onnx_dir),
            ..EmbeddingConfig::default()
        };
        let onnx = EmbeddingManager::from_config(vault.path(), &onnx_present_cfg);
        assert!(onnx.is_enabled());
        assert_eq!(onnx.provider().provider_id(), ONNX_PROVIDER_ID);

        // LocalOnnx with missing weights -> falls back to CandleProvider.
        let onnx_missing_cfg = EmbeddingConfig {
            provider: EmbeddingProviderKind::LocalOnnx,
            model_path: Some(vault.path().join("nonexistent-onnx")),
            ..EmbeddingConfig::default()
        };
        let onnx_fallback = EmbeddingManager::from_config(vault.path(), &onnx_missing_cfg);
        assert!(onnx_fallback.is_enabled());
        assert_eq!(onnx_fallback.provider().provider_id(), CANDLE_PROVIDER_ID);

        // OpenAiCompatible -> currently falls back to CandleProvider.
        let openai_cfg = EmbeddingConfig {
            provider: EmbeddingProviderKind::OpenAiCompatible,
            endpoint: Some("http://127.0.0.1:8080/v1/embeddings".to_string()),
            ..EmbeddingConfig::default()
        };
        let openai = EmbeddingManager::from_config(vault.path(), &openai_cfg);
        assert!(openai.is_enabled());
        assert_eq!(openai.provider().provider_id(), CANDLE_PROVIDER_ID);
    }

    #[tokio::test]
    async fn encode_query_texts_and_documents_delegate_and_count() {
        let vault = tempfile::tempdir().unwrap();
        let provider = Arc::new(CountingProvider::new(16));
        let manager = EmbeddingManager::with_provider(vault.path(), provider.clone());

        assert_eq!(manager.provider().provider_id(), "counting");
        assert_eq!(manager.model_id(), "counting-model");
        assert_eq!(manager.dim(), 16);
        assert_eq!(manager.max_tokens(), 256);
        assert_eq!(manager.encoded_text_count(), 0);

        // Empty slices short-circuit without initializing or calling provider.
        assert!(manager.encode_query_texts(&[]).await.unwrap().is_empty());
        assert!(manager.encode_documents(&[]).await.unwrap().is_empty());
        assert_eq!(provider.init_calls.load(Ordering::SeqCst), 0);
        assert_eq!(manager.encoded_text_count(), 0);

        // Document batch delegates once and increments count by batch length.
        let docs = manager
            .encode_documents(&["Rust ownership", "SQLite FTS5"])
            .await
            .unwrap();
        assert_eq!(docs.len(), 2);
        assert!(docs.iter().all(|v| v.len() == 16));
        assert_eq!(provider.doc_calls.load(Ordering::SeqCst), 1);
        assert_eq!(manager.encoded_text_count(), 2);

        // Query encoding delegates per query and increments count accordingly.
        let queries = manager
            .encode_query_texts(&["rust".to_string(), "sqlite".to_string()])
            .await
            .unwrap();
        assert_eq!(queries.len(), 2);
        assert!(queries.iter().all(|v| v.len() == 16));
        assert_eq!(provider.query_calls.load(Ordering::SeqCst), 2);
        assert_eq!(manager.encoded_text_count(), 4);

        // Compatibility invalidate is a safe no-op and writes nothing to disk.
        manager.invalidate("knowledge/rust.md").await;
        assert!(!vault.path().join(".obsidian").exists());
    }

    #[tokio::test]
    async fn initialize_is_idempotent_across_calls_and_encodes() {
        let vault = tempfile::tempdir().unwrap();
        let provider = Arc::new(CountingProvider::new(8));
        let manager = EmbeddingManager::with_provider(vault.path(), provider.clone());

        manager.initialize().await.unwrap();
        manager.initialize().await.unwrap();
        manager.encode_documents(&["alpha"]).await.unwrap();
        manager
            .encode_query_texts(&["beta".to_string()])
            .await
            .unwrap();

        assert_eq!(
            provider.init_calls.load(Ordering::SeqCst),
            1,
            "provider.initialize() must only run once"
        );
    }

    #[tokio::test]
    async fn disabled_manager_short_circuits_all_operations() {
        let vault = tempfile::tempdir().unwrap();
        let cfg = EmbeddingConfig {
            provider: EmbeddingProviderKind::Disabled,
            ..EmbeddingConfig::default()
        };
        let manager = EmbeddingManager::from_config(vault.path(), &cfg);

        assert!(!manager.is_enabled());
        assert_eq!(manager.provider().provider_id(), DISABLED_PROVIDER_ID);
        assert_eq!(manager.model_id(), "disabled");
        assert_eq!(
            manager.provider().model_fingerprint().as_deref(),
            Some("disabled:none")
        );

        // `initialize()` and `invalidate()` are no-ops when disabled.
        manager.initialize().await.unwrap();
        manager.invalidate("knowledge/rust.md").await;

        // Encoding entrypoints fail fast without touching any counter.
        assert!(
            manager
                .encode_query_texts(&["hello".to_string()])
                .await
                .is_err()
        );
        assert!(manager.encode_documents(&["hello"]).await.is_err());
        assert_eq!(manager.encoded_text_count(), 0);
        assert!(!vault.path().join(".obsidian").exists());
    }

    #[tokio::test]
    async fn rejects_zero_dim_provider_on_initialize() {
        let vault = tempfile::tempdir().unwrap();
        let provider = Arc::new(StubEmbeddingProvider::new(0).with_fingerprint("zero-dim-fp"));
        let manager = EmbeddingManager::with_provider(vault.path(), provider);
        assert_eq!(
            manager.provider().model_fingerprint().as_deref(),
            Some("zero-dim-fp")
        );

        let err = manager
            .initialize()
            .await
            .expect_err("zero-dim provider must fail initialize");
        assert!(
            err.to_string().contains("zero dimension"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn rejects_short_batch_and_wrong_dimensions_without_counting() {
        let vault = tempfile::tempdir().unwrap();

        let short_batch = EmbeddingManager::with_provider(
            vault.path(),
            Arc::new(FaultyEmbeddingProvider {
                dim: 8,
                mode: FaultMode::ShortBatch,
            }),
        );
        let err = short_batch
            .encode_documents(&["alpha", "beta"])
            .await
            .expect_err("short batch must be rejected");
        assert!(
            err.to_string().contains("returned 1 vectors for 2"),
            "unexpected error: {err}"
        );
        assert_eq!(short_batch.encoded_text_count(), 0);

        let wrong_doc_dim = EmbeddingManager::with_provider(
            vault.path(),
            Arc::new(FaultyEmbeddingProvider {
                dim: 8,
                mode: FaultMode::WrongDocDim(4),
            }),
        );
        let err = wrong_doc_dim
            .encode_documents(&["alpha"])
            .await
            .expect_err("wrong-dim document output must be rejected");
        assert!(
            err.to_string()
                .contains("embedding dimension mismatch: expected 8, got 4"),
            "unexpected error: {err}"
        );
        assert_eq!(wrong_doc_dim.encoded_text_count(), 0);

        let wrong_query_dim = EmbeddingManager::with_provider(
            vault.path(),
            Arc::new(FaultyEmbeddingProvider {
                dim: 8,
                mode: FaultMode::WrongQueryDim(12),
            }),
        );
        let err = wrong_query_dim
            .encode_query_texts(&["rust async".to_string()])
            .await
            .expect_err("wrong-dim query output must be rejected");
        assert!(
            err.to_string()
                .contains("embedding dimension mismatch: expected 8, got 12"),
            "unexpected error: {err}"
        );
        assert_eq!(wrong_query_dim.encoded_text_count(), 0);
    }
}
