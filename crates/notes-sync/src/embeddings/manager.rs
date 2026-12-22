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
    use crate::index::query::IndexHandle;
    use crate::index::store::{IndexMeta, IndexStore};
    use crate::tools::search::index_vault_into_store;
    use std::collections::HashSet;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicUsize;

    struct CountingProvider {
        dim: usize,
        fingerprint: String,
        init_calls: AtomicUsize,
        query_calls: AtomicUsize,
        doc_calls: AtomicUsize,
        encoded_docs: Mutex<Vec<String>>,
    }

    impl CountingProvider {
        fn new(dim: usize) -> Self {
            Self {
                dim,
                fingerprint: "counting-fp".to_string(),
                init_calls: AtomicUsize::new(0),
                query_calls: AtomicUsize::new(0),
                doc_calls: AtomicUsize::new(0),
                encoded_docs: Mutex::new(Vec::new()),
            }
        }

        fn with_fingerprint(mut self, fingerprint: impl Into<String>) -> Self {
            self.fingerprint = fingerprint.into();
            self
        }

        fn encoded_docs(&self) -> Vec<String> {
            self.encoded_docs.lock().unwrap().clone()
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
            Some(self.fingerprint.clone())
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
            self.encoded_docs
                .lock()
                .unwrap()
                .extend(texts.iter().map(|s| (*s).to_string()));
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
        std::fs::write(onnx_dir.join("onnx/model_quantized.onnx_data"), b"weights").unwrap();
        std::fs::write(onnx_dir.join("tokenizer.json"), b"{}").unwrap();
        std::fs::write(onnx_dir.join("config.json"), b"{}").unwrap();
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

    fn meta_for_manager(vault_path: &Path, manager: &EmbeddingManager) -> IndexMeta {
        let provider = manager.provider();
        let dim = provider.dim().max(1);
        let fingerprint = provider.model_fingerprint().unwrap_or_else(|| {
            format!(
                "{}:{}:max_tokens={}:dim={}",
                provider.provider_id(),
                provider.model_id(),
                provider.max_tokens(),
                dim
            )
        });
        IndexMeta::v2(
            vault_path.to_string_lossy().to_string(),
            provider.provider_id(),
            provider.model_id(),
            fingerprint,
            dim,
            1,
            1,
        )
    }

    fn write_vault_note(vault_path: &Path, rel_path: &str, content: &str) {
        let full = vault_path.join(rel_path);
        if let Some(parent) = full.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(full, content).unwrap();
    }

    #[tokio::test]
    async fn sqlite_store_cold_reopen_reuses_persisted_embeddings() {
        let tmp = tempfile::tempdir().unwrap();
        let vault = tmp.path().join("vault");
        let index_dir = tmp.path().join("index");
        write_vault_note(
            &vault,
            "knowledge/rust.md",
            "---\ntitle: Rust Notes\n---\n# Ownership\n\nBorrow checker prevents data races.\n",
        );
        write_vault_note(
            &vault,
            "knowledge/sqlite.md",
            "---\ntitle: SQLite Notes\n---\n# WAL Mode\n\nSQLite stores f16 vectors and FTS5 chunks.\n",
        );
        let paths = vec![
            "knowledge/rust.md".to_string(),
            "knowledge/sqlite.md".to_string(),
        ];

        // First cold open: index vault and persist chunks + embeddings to SQLite.
        let provider1 = Arc::new(CountingProvider::new(8).with_fingerprint("fp-v1"));
        let manager1 = EmbeddingManager::with_provider(&vault, provider1.clone());
        let meta = meta_for_manager(&vault, &manager1);
        let store1 = IndexStore::open(&index_dir, &meta).unwrap();
        assert_eq!(store1.generation(), 1);
        let handle1 = IndexHandle::new(store1);

        index_vault_into_store(&vault, &paths, &handle1, &manager1).await;
        let first_encoded = manager1.encoded_text_count();
        assert!(first_encoded >= 2, "expected chunks for both notes to be encoded");
        assert!(provider1.doc_calls.load(Ordering::SeqCst) > 0);

        // Drop IndexHandle (closing SQLite) and EmbeddingManager.
        drop(handle1);
        drop(manager1);

        // Inspect persisted state directly on cold reopen before running indexing again.
        let provider2 = Arc::new(CountingProvider::new(8).with_fingerprint("fp-v1"));
        let manager2 = EmbeddingManager::with_provider(&vault, provider2.clone());
        let meta2 = meta_for_manager(&vault, &manager2);
        let store2 = IndexStore::open(&index_dir, &meta2).unwrap();
        assert_eq!(
            store2.generation(),
            1,
            "matching metadata on cold reopen must keep the existing generation"
        );
        let stats_before = store2.list_note_stats().unwrap();
        let matrix_before = store2.load_chunk_vector_matrix().unwrap();
        assert_eq!(stats_before.len(), 2);
        assert_eq!(matrix_before.dim, 8);
        assert_eq!(matrix_before.chunks.len() as u64, first_encoded);
        assert_eq!(matrix_before.vectors.len(), matrix_before.chunks.len() * 8);

        // Run indexing again with a fresh manager + provider: zero re-encoding.
        let handle2 = IndexHandle::new(store2);
        index_vault_into_store(&vault, &paths, &handle2, &manager2).await;
        assert_eq!(
            manager2.encoded_text_count(),
            0,
            "cold reopen with unchanged vault must reuse persisted SQLite embeddings"
        );
        assert_eq!(provider2.doc_calls.load(Ordering::SeqCst), 0);

        // Verify persisted chunks and vectors remain intact after the no-op pass.
        drop(handle2);
        let store_verify = IndexStore::open(&index_dir, &meta2).unwrap();
        assert_eq!(store_verify.generation(), 1);
        let matrix_after = store_verify.load_chunk_vector_matrix().unwrap();
        assert_eq!(matrix_after.chunks, matrix_before.chunks);
        assert_eq!(matrix_after.vectors, matrix_before.vectors);
    }

    #[tokio::test]
    async fn sqlite_store_edit_and_delete_between_opens_reencodes_only_edited_note() {
        let tmp = tempfile::tempdir().unwrap();
        let vault = tmp.path().join("vault");
        let index_dir = tmp.path().join("index");
        write_vault_note(
            &vault,
            "keep.md",
            "---\ntitle: Keep Note\n---\n# Stable\n\nUNCHANGED_SENTINEL_CONTENT remains untouched.\n",
        );
        write_vault_note(
            &vault,
            "edit.md",
            "---\ntitle: Edit Note\n---\n# Draft\n\nINITIAL_DRAFT_CONTENT before modification.\n",
        );
        write_vault_note(
            &vault,
            "delete.md",
            "---\ntitle: Delete Note\n---\n# Ephemeral\n\nEPHEMERAL_SENTINEL_CONTENT to be removed.\n",
        );
        let initial_paths = vec![
            "keep.md".to_string(),
            "edit.md".to_string(),
            "delete.md".to_string(),
        ];

        // First open: index all three notes.
        let provider1 = Arc::new(CountingProvider::new(8).with_fingerprint("fp-v1"));
        let manager1 = EmbeddingManager::with_provider(&vault, provider1);
        let meta = meta_for_manager(&vault, &manager1);
        let handle1 = IndexHandle::new(IndexStore::open(&index_dir, &meta).unwrap());
        index_vault_into_store(&vault, &initial_paths, &handle1, &manager1).await;
        assert!(manager1.encoded_text_count() >= 3);
        drop(handle1);
        drop(manager1);

        // Between cold opens: edit `edit.md` and delete `delete.md` on disk.
        write_vault_note(
            &vault,
            "edit.md",
            "---\ntitle: Edit Note\n---\n# Revised\n\nUPDATED_REVISED_CONTENT after editing on disk.\n",
        );
        std::fs::remove_file(vault.join("delete.md")).unwrap();
        let remaining_paths = vec!["keep.md".to_string(), "edit.md".to_string()];
        let remaining_set: HashSet<&str> = remaining_paths.iter().map(String::as_str).collect();

        // Reopen IndexStore, reconcile deleted notes, and re-index with a fresh manager.
        let provider2 = Arc::new(CountingProvider::new(8).with_fingerprint("fp-v1"));
        let manager2 = EmbeddingManager::with_provider(&vault, provider2.clone());
        let meta2 = meta_for_manager(&vault, &manager2);
        let mut store2 = IndexStore::open(&index_dir, &meta2).unwrap();
        assert_eq!(store2.generation(), 1);

        for stat in store2.list_note_stats().unwrap() {
            if !remaining_set.contains(stat.path.as_str()) {
                assert!(store2.delete_note(&stat.path).unwrap());
            }
        }

        let handle2 = IndexHandle::new(store2);
        index_vault_into_store(&vault, &remaining_paths, &handle2, &manager2).await;

        // Only the edited note's chunks were re-encoded; unchanged note was NOT re-encoded.
        let encoded_docs = provider2.encoded_docs();
        assert!(
            !encoded_docs.is_empty(),
            "edited note must be re-encoded on reopen"
        );
        assert_eq!(manager2.encoded_text_count(), encoded_docs.len() as u64);
        assert!(
            encoded_docs
                .iter()
                .any(|text| text.contains("UPDATED_REVISED_CONTENT")),
            "expected edited note content to be encoded, got: {encoded_docs:?}"
        );
        assert!(
            encoded_docs
                .iter()
                .all(|text| !text.contains("UNCHANGED_SENTINEL_CONTENT")),
            "unchanged note must not be re-encoded, got: {encoded_docs:?}"
        );
        assert!(
            encoded_docs
                .iter()
                .all(|text| !text.contains("EPHEMERAL_SENTINEL_CONTENT")),
            "deleted note must not be encoded, got: {encoded_docs:?}"
        );

        // Verify IndexStore contains only keep.md and updated edit.md, and delete.md is gone.
        drop(handle2);
        let store_verify = IndexStore::open(&index_dir, &meta2).unwrap();
        let stored_paths: HashSet<String> = store_verify
            .list_note_stats()
            .unwrap()
            .into_iter()
            .map(|s| s.path)
            .collect();
        assert_eq!(stored_paths.len(), 2);
        assert!(stored_paths.contains("keep.md"));
        assert!(stored_paths.contains("edit.md"));
        assert!(!stored_paths.contains("delete.md"));

        let matrix = store_verify.load_chunk_vector_matrix().unwrap();
        assert!(matrix.chunks.iter().all(|c| c.note_path != "delete.md"));
        assert!(
            matrix
                .chunks
                .iter()
                .any(|c| c.note_path == "edit.md" && c.text_body.contains("UPDATED_REVISED_CONTENT"))
        );
        assert!(
            matrix
                .chunks
                .iter()
                .any(|c| c.note_path == "keep.md" && c.text_body.contains("UNCHANGED_SENTINEL_CONTENT"))
        );
    }

    #[tokio::test]
    async fn sqlite_store_dim_or_fingerprint_mismatch_triggers_generation_rebuild() {
        let tmp = tempfile::tempdir().unwrap();
        let vault = tmp.path().join("vault");
        let index_dir = tmp.path().join("index");
        write_vault_note(
            &vault,
            "alpha.md",
            "---\ntitle: Alpha\n---\n# Overview\n\nAlpha note content for generation rebuild test.\n",
        );
        write_vault_note(
            &vault,
            "beta.md",
            "---\ntitle: Beta\n---\n# Details\n\nBeta note content for generation rebuild test.\n",
        );
        let paths = vec!["alpha.md".to_string(), "beta.md".to_string()];

        // Generation 1: dim = 8, fingerprint = "fp-v1".
        let provider1 = Arc::new(CountingProvider::new(8).with_fingerprint("fp-v1"));
        let manager1 = EmbeddingManager::with_provider(&vault, provider1);
        let meta1 = meta_for_manager(&vault, &manager1);
        let store1 = IndexStore::open(&index_dir, &meta1).unwrap();
        assert_eq!(store1.generation(), 1);
        let handle1 = IndexHandle::new(store1);
        index_vault_into_store(&vault, &paths, &handle1, &manager1).await;
        let expected_chunk_count = manager1.encoded_text_count();
        assert!(expected_chunk_count >= 2);
        drop(handle1);
        drop(manager1);

        // Case 1: Provider dim mismatch (8 -> 16, same fingerprint) triggers clean generation 2 rebuild.
        let provider_dim = Arc::new(CountingProvider::new(16).with_fingerprint("fp-v1"));
        let manager_dim = EmbeddingManager::with_provider(&vault, provider_dim);
        let meta_dim = meta_for_manager(&vault, &manager_dim);
        let store_dim = IndexStore::open(&index_dir, &meta_dim).unwrap();
        assert_eq!(
            store_dim.generation(),
            2,
            "provider dim mismatch must trigger a new SQLite generation"
        );
        assert!(
            store_dim.list_note_stats().unwrap().is_empty(),
            "freshly rebuilt generation must start empty before re-indexing"
        );
        let handle_dim = IndexHandle::new(store_dim);
        index_vault_into_store(&vault, &paths, &handle_dim, &manager_dim).await;
        assert_eq!(
            manager_dim.encoded_text_count(),
            expected_chunk_count,
            "all notes must be re-encoded after a dim-mismatch generation rebuild"
        );
        drop(handle_dim);

        let verify_dim = IndexStore::open(&index_dir, &meta_dim).unwrap();
        assert_eq!(verify_dim.generation(), 2);
        assert_eq!(verify_dim.meta().dim, 16);
        assert_eq!(verify_dim.meta().model_fingerprint, "fp-v1");
        let matrix_dim = verify_dim.load_chunk_vector_matrix().unwrap();
        assert_eq!(matrix_dim.dim, 16);
        assert_eq!(matrix_dim.chunks.len() as u64, expected_chunk_count);
        assert_eq!(matrix_dim.vectors.len(), matrix_dim.chunks.len() * 16);
        drop(verify_dim);

        // Case 2: Provider model_fingerprint mismatch (same dim = 16, "fp-v1" -> "fp-v2") triggers generation 3 rebuild.
        let provider_fp = Arc::new(CountingProvider::new(16).with_fingerprint("fp-v2"));
        let manager_fp = EmbeddingManager::with_provider(&vault, provider_fp);
        let meta_fp = meta_for_manager(&vault, &manager_fp);
        let store_fp = IndexStore::open(&index_dir, &meta_fp).unwrap();
        assert_eq!(
            store_fp.generation(),
            3,
            "provider model_fingerprint mismatch must trigger a new SQLite generation"
        );
        assert!(
            store_fp.list_note_stats().unwrap().is_empty(),
            "freshly rebuilt generation must start empty before re-indexing"
        );
        let handle_fp = IndexHandle::new(store_fp);
        index_vault_into_store(&vault, &paths, &handle_fp, &manager_fp).await;
        assert_eq!(
            manager_fp.encoded_text_count(),
            expected_chunk_count,
            "all notes must be re-encoded after a fingerprint-mismatch generation rebuild"
        );
        drop(handle_fp);

        let verify_fp = IndexStore::open(&index_dir, &meta_fp).unwrap();
        assert_eq!(verify_fp.generation(), 3);
        assert_eq!(verify_fp.meta().dim, 16);
        assert_eq!(verify_fp.meta().model_fingerprint, "fp-v2");
        let matrix_fp = verify_fp.load_chunk_vector_matrix().unwrap();
        assert_eq!(matrix_fp.dim, 16);
        assert_eq!(matrix_fp.chunks.len() as u64, expected_chunk_count);
        assert_eq!(matrix_fp.vectors.len(), matrix_fp.chunks.len() * 16);
    }

    #[tokio::test]
    async fn encode_query_texts_does_not_mutate_sqlite_index_store() {
        let tmp = tempfile::tempdir().unwrap();
        let vault = tmp.path().join("vault");
        let index_dir = tmp.path().join("index");
        write_vault_note(
            &vault,
            "notes/query_check.md",
            "---\ntitle: Query Check\n---\n# Section\n\nPersisted chunk body must stay untouched by query encoding.\n",
        );
        let paths = vec!["notes/query_check.md".to_string()];

        let provider = Arc::new(CountingProvider::new(8).with_fingerprint("fp-query"));
        let manager = EmbeddingManager::with_provider(&vault, provider.clone());
        let meta = meta_for_manager(&vault, &manager);
        let handle = IndexHandle::new(IndexStore::open(&index_dir, &meta).unwrap());
        index_vault_into_store(&vault, &paths, &handle, &manager).await;
        let encoded_after_index = manager.encoded_text_count();
        assert!(encoded_after_index > 0);
        drop(handle);

        // Snapshot persisted SQLite state before calling `encode_query_texts`.
        let store_before = IndexStore::open(&index_dir, &meta).unwrap();
        let gen_before = store_before.generation();
        let meta_before = store_before.meta().clone();
        let stats_before = store_before.list_note_stats().unwrap();
        let matrix_before = store_before.load_chunk_vector_matrix().unwrap();
        drop(store_before);

        // Encode query texts through EmbeddingManager.
        let query_vecs = manager
            .encode_query_texts(&[
                "persisted chunk body".to_string(),
                "another semantic query".to_string(),
            ])
            .await
            .unwrap();
        assert_eq!(query_vecs.len(), 2);
        assert!(query_vecs.iter().all(|v| v.len() == 8));
        assert_eq!(manager.encoded_text_count(), encoded_after_index + 2);
        assert_eq!(provider.query_calls.load(Ordering::SeqCst), 2);

        // Reopen IndexStore and assert zero mutations to generation, metadata, rows, or embeddings.
        let store_after = IndexStore::open(&index_dir, &meta).unwrap();
        assert_eq!(store_after.generation(), gen_before);
        assert_eq!(store_after.meta(), &meta_before);
        assert_eq!(store_after.list_note_stats().unwrap(), stats_before);
        let matrix_after = store_after.load_chunk_vector_matrix().unwrap();
        assert_eq!(matrix_after.dim, matrix_before.dim);
        assert_eq!(matrix_after.chunks, matrix_before.chunks);
        assert_eq!(matrix_after.vectors, matrix_before.vectors);
    }
}
