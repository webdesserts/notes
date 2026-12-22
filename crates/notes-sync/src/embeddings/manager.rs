//! Embedding manager for generating and caching note embeddings.

use anyhow::{Context, Result};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use tokio::fs;
use tokio::sync::{Mutex, RwLock};

use crate::config::{EmbeddingConfig, EmbeddingProviderKind};

use super::persist::{
    CACHE_FILENAME, CacheEntry, ValidatedCache, build_envelope, decode_cache,
    encode_and_write_cache,
};
#[cfg(test)]
use super::provider::CandleProvider;
use super::provider::{
    DisabledProvider, EmbeddingError, EmbeddingProvider, provider_from_config_with_fallback,
};

/// Manages semantic embeddings for notes.
///
/// Delegates model loading and inference to a pluggable [`EmbeddingProvider`]
/// while handling content-addressed note caching and atomic persistence.
///
/// The note-embedding cache is persisted across processes: it loads on
/// initialization and, whenever a completed batch completes while the cache
/// holds unpersisted mutations (from the batch itself or an earlier
/// invalidation), publishes one atomic snapshot to disk.
/// Entries are only reused when note content, model identity and vector
/// dimension all match; anything else is recomputed. Query embeddings are
/// never cached or persisted (see [`Self::encode_query_texts`]).
pub struct EmbeddingManager {
    /// Active embedding backend (default: non-blocking [`CandleProvider`])
    provider: Arc<dyn EmbeddingProvider>,
    /// Whether semantic embeddings are enabled (when `false`, retrieval
    /// degrades cleanly to lexical FTS5 + graph without loading any model).
    enabled: bool,
    /// Cache of note embeddings: note_path -> (content_hash, embedding)
    cache: RwLock<HashMap<String, CacheEntry>>,
    /// Path to the cache file
    cache_path: PathBuf,
    /// Whether the provider and persisted cache have been initialized
    initialized: RwLock<bool>,
    /// Monotonic generation counter of cache mutations (inserts and
    /// invalidations). A snapshot commit records the generation it actually
    /// captured, so any later mutation is detectable by plain inequality
    /// between the two counters — committing generation G can never clear
    /// the unpersisted state of a mutation from G+1.
    mutation_seq: AtomicU64,
    /// Generation captured by the last successful snapshot publish. The cache
    /// has unpersisted mutations exactly when `mutation_seq != persisted_seq`.
    persisted_seq: AtomicU64,
    /// Serializes snapshot commits within this process so an earlier snapshot
    /// cannot overwrite a later one.
    flush_lock: Mutex<()>,
    /// Number of note texts sent to the model for encoding since construction.
    /// Diagnostic only: lets tests prove compatible restarts re-encode nothing.
    encoded_text_count: AtomicU64,
    /// Test-only deterministic-interleaving gate for [`Self::flush_snapshot`]:
    /// when armed, the flush sends on the first channel when it reaches the
    /// point between the atomic file write and the generation commit, then
    /// waits on the second before continuing. Lets tests inject a mutation
    /// into exactly the window where the old read-then-clear dirtiness check
    /// could lose it.
    #[cfg(test)]
    flush_gate: std::sync::Mutex<
        Option<(
            tokio::sync::oneshot::Sender<()>,
            tokio::sync::oneshot::Receiver<()>,
        )>,
    >,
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
    /// [`super::LocalOnnxProvider`] when configured and installed locally,
    /// returning a disabled manager for [`EmbeddingProviderKind::Disabled`], or
    /// falling back to [`CandleProvider`] when local ONNX weights are absent.
    pub fn from_config(vault_path: &Path, config: &EmbeddingConfig) -> Self {
        if config.provider == EmbeddingProviderKind::Disabled {
            return Self::disabled(vault_path);
        }
        let provider = provider_from_config_with_fallback(config, vault_path);
        Self::with_provider(vault_path, provider)
    }

    /// Create a new embedding manager backed by an explicit [`EmbeddingProvider`].
    pub fn with_provider(vault_path: &Path, provider: Arc<dyn EmbeddingProvider>) -> Self {
        let cache_path = vault_path.join(".obsidian").join(CACHE_FILENAME);

        Self {
            provider,
            enabled: true,
            cache: RwLock::new(HashMap::new()),
            cache_path,
            initialized: RwLock::new(false),
            mutation_seq: AtomicU64::new(0),
            persisted_seq: AtomicU64::new(0),
            flush_lock: Mutex::new(()),
            encoded_text_count: AtomicU64::new(0),
            #[cfg(test)]
            flush_gate: std::sync::Mutex::new(None),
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

    /// Initialize the embedding manager by initializing the active provider
    /// and loading any compatible on-disk cache.
    ///
    /// Uses write lock for the entire operation to prevent race conditions.
    pub async fn initialize(&self) -> Result<()> {
        if !self.enabled {
            return Ok(());
        }

        // Hold write lock for entire initialization to prevent TOCTOU race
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

        // Load cache from disk
        self.load_cache().await?;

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

    /// Ensure the provider and cache are initialized before use.
    async fn ensure_loaded(&self) -> Result<()> {
        if !*self.initialized.read().await {
            self.initialize().await?;
        }
        Ok(())
    }

    /// Encode texts for a search query without touching the note cache.
    ///
    /// Query embeddings are deliberately kept out of the persisted note index:
    /// they are ephemeral, not content-addressed by note path, and persisting
    /// them would dirty the snapshot on every search.
    pub async fn encode_query_texts(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        anyhow::ensure!(self.enabled, "embeddings are disabled");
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

    /// Encode section chunk documents directly through the active provider
    /// without touching the legacy whole-note JSON cache.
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

    /// Get embeddings for multiple notes in batch.
    ///
    /// Cached entries are reused when the note content hash and vector
    /// dimension match; misses are computed in chunks. On successful completion
    /// the cache is persisted if this batch mutated it — or if a prior
    /// invalidation (note edit or delete) left it dirty, which the next
    /// completed batch flushes even when that batch had only cache hits.
    pub async fn get_embeddings_batch(
        &self,
        notes: &[(String, String)], // (path, content)
    ) -> Result<Vec<(String, Vec<f32>)>> {
        anyhow::ensure!(self.enabled, "embeddings are disabled");
        self.ensure_loaded().await?;

        let expected_dim = self.provider.dim();
        let mut results = Vec::with_capacity(notes.len());
        let mut to_compute: Vec<(String, String, String)> = Vec::new(); // (path, content, content_hash)

        // Check cache for each note
        {
            let cache = self.cache.read().await;
            for (path, content) in notes.iter() {
                let content_hash = compute_hash(content);

                if let Some(entry) = cache.get(path)
                    && entry.content_hash == content_hash
                    && entry.embedding.len() == expected_dim
                {
                    results.push((path.clone(), entry.embedding.clone()));
                    continue;
                }

                // Need to compute this one - store hash to avoid recomputing later
                to_compute.push((path.clone(), content.clone(), content_hash));
            }
        }

        // Batch compute embeddings for cache misses in chunks to limit memory usage
        if !to_compute.is_empty() {
            let total = to_compute.len();
            tracing::info!(
                "Computing {} embeddings in chunks ({} cached)",
                total,
                results.len()
            );

            const CHUNK_SIZE: usize = 25;

            let mut computed = 0;
            for chunk in to_compute.chunks(CHUNK_SIZE) {
                let texts: Vec<&str> = chunk
                    .iter()
                    .map(|(_, content, _)| content.as_str())
                    .collect();
                let embeddings = self.provider.embed_documents(&texts).await?;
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

                let mut cache = self.cache.write().await;
                for ((path, _, content_hash), embedding) in chunk.iter().zip(embeddings) {
                    cache.insert(
                        path.clone(),
                        CacheEntry {
                            content_hash: content_hash.clone(),
                            embedding: embedding.clone(),
                        },
                    );
                    results.push((path.clone(), embedding));
                    computed += 1;
                }
                // Record the mutation while holding the cache lock so
                // dirtiness and snapshot contents stay consistent.
                self.record_mutation(&cache);

                tracing::debug!("Computed {}/{} embeddings", computed, total);
            }

            tracing::debug!(cache_size = results.len(), "Embedding computation complete");
        } else {
            tracing::debug!(cache_hits = results.len(), "All embeddings from cache");
        }

        // Persist once at successful completion of the batch while the cache
        // holds unpersisted mutations — whether this batch mutated it or an
        // earlier invalidation did.
        if self.has_unpersisted_mutations()
            && let Err(e) = self.flush_snapshot().await
        {
            // Persistence problems degrade performance (next start
            // recomputes); they never fail an otherwise valid batch.
            tracing::warn!(
                "Failed to persist embedding cache: {}. Next start will recompute.",
                e
            );
        }

        Ok(results)
    }

    /// Record a cache mutation while the caller holds the cache write lock,
    /// keeping the generation coherent with the changed entries.
    fn record_mutation(&self, _cache: &HashMap<String, CacheEntry>) {
        self.mutation_seq.fetch_add(1, Ordering::Release);
    }

    /// Whether any completed mutation is not yet reflected in a persisted
    /// snapshot: the generation counters have diverged. A pure comparison —
    /// never a read-then-clear — so a writer cannot slip between the check
    /// and the bookkeeping.
    fn has_unpersisted_mutations(&self) -> bool {
        self.mutation_seq.load(Ordering::Acquire) != self.persisted_seq.load(Ordering::Acquire)
    }

    /// Publish one consistent snapshot of the cache to disk.
    ///
    /// Snapshots are serialized in-process via [`Self::flush_lock`], cloned
    /// under a short read lock (never held across I/O), and encoded/written
    /// off the async executor. The commit records the generation captured with
    /// the snapshot; mutations that race the write leave the generation
    /// counters unequal, so the next completed batch flushes again. There is
    /// no read-then-clear step for a writer to slip into. Concurrent processes
    /// publishing to the same file degrade to last-writer-wins via atomic
    /// replacement.
    async fn flush_snapshot(&self) -> Result<()> {
        let _guard = self.flush_lock.lock().await;

        let fingerprint = self
            .provider
            .model_fingerprint()
            .context("model fingerprint unavailable; cannot persist embedding cache")?;
        let dimension = self.provider.dim();

        // Capture the snapshot and its generation coherently under one short
        // read lock: a concurrent batch holds the write lock across both its
        // insert and its `record_mutation` bump, so this pair is never torn.
        let (snapshot, seq_at_snapshot) = {
            let cache = self.cache.read().await;
            let seq = self.mutation_seq.load(Ordering::Acquire);
            (cache.clone(), seq)
        };

        let envelope = build_envelope(&fingerprint, dimension, snapshot);
        encode_and_write_cache(&self.cache_path, &envelope).await?;

        // Test-only gate pausing between the write and the commit, exposing
        // exactly the interleaving window (see `flush_gate`).
        #[cfg(test)]
        let flush_gate = self.flush_gate.lock().unwrap().take();
        #[cfg(test)]
        if let Some((reached_tx, release_rx)) = flush_gate {
            let _ = reached_tx.send(());
            let _ = release_rx.await;
        }

        // Commit records only the generation actually captured. Anything that
        // mutated after the capture — including while the file was being
        // written — keeps the counters unequal, which
        // [`Self::has_unpersisted_mutations`] detects by comparison alone.
        self.persisted_seq.store(seq_at_snapshot, Ordering::Release);

        tracing::debug!(
            entries = envelope.entries.len(),
            "Persisted embedding cache snapshot"
        );
        Ok(())
    }

    /// Load cache from disk, falling back to an empty cache on any problem.
    ///
    /// Missing, incompatible, malformed or unreadable caches all rebuild
    /// safely with diagnostic logging. The file is never deleted here: another
    /// process may be replacing it, and the next snapshot publish overwrites
    /// atomically anyway.
    async fn load_cache(&self) -> Result<()> {
        let json = match fs::read_to_string(&self.cache_path).await {
            Ok(json) => json,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                tracing::debug!("No embedding cache on disk; starting with empty cache");
                return Ok(());
            }
            Err(e) => {
                tracing::warn!(
                    "Failed to read embedding cache: {}. Starting with empty cache.",
                    e
                );
                return Ok(());
            }
        };

        let Some(fingerprint) = self.provider.model_fingerprint() else {
            tracing::warn!("Model fingerprint unavailable; skipping embedding cache load");
            return Ok(());
        };
        let expected_dim = self.provider.dim();

        match decode_cache(json, &fingerprint, expected_dim).await {
            Ok(Some(ValidatedCache {
                entries,
                dropped_entries,
            })) => {
                let mut cache = self.cache.write().await;
                if dropped_entries > 0 {
                    tracing::warn!(
                        dropped = dropped_entries,
                        "Dropped malformed entries from embedding cache; they will be recomputed"
                    );
                    // Mark dirty so the next completed batch republishes a
                    // cleaned snapshot instead of leaving malformed records
                    // on disk forever.
                    self.record_mutation(&cache);
                }
                *cache = entries;
                tracing::debug!("Loaded embedding cache ({} entries)", cache.len());
            }
            Ok(None) => {
                tracing::info!(
                    "Embedding cache is incompatible (different model or format); rebuilding"
                );
            }
            Err(e) => {
                tracing::warn!(
                    "Failed to decode embedding cache: {}. Starting with empty cache.",
                    e
                );
            }
        }

        Ok(())
    }

    /// Invalidate cache entry for a note (edit or delete).
    ///
    /// Removes the in-memory entry and marks the cache dirty; the next
    /// completed batch persists the snapshot. No per-event disk write and no
    /// debounce timer: a burst of watcher invalidations costs O(1) flushes.
    pub async fn invalidate(&self, note_path: &str) {
        let mut cache = self.cache.write().await;
        if cache.remove(note_path).is_some() {
            self.record_mutation(&cache);
        }
    }

    /// Number of note texts sent to the model for encoding since construction.
    /// Diagnostic counter: production code never reads it, but it lets tests
    /// and tooling prove compatible restarts re-encode nothing. (The counter
    /// itself is always maintained.)
    pub fn encoded_text_count(&self) -> u64 {
        self.encoded_text_count.load(Ordering::Relaxed)
    }

    /// Compute cosine similarity between two embeddings.
    pub fn cosine_similarity(a: &[f32], b: &[f32]) -> Result<f32> {
        semantic_embeddings::cosine_similarity(a, b)
    }
}

/// Compute SHA-256 hash of content.
fn compute_hash(content: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(content.as_bytes());
    hex::encode(hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embeddings::persist::CacheEnvelope;
    use crate::embeddings::provider::StubEmbeddingProvider;

    #[test]
    fn test_compute_hash() {
        let hash1 = compute_hash("hello world");
        let hash2 = compute_hash("hello world");
        let hash3 = compute_hash("different content");

        assert_eq!(hash1, hash2);
        assert_ne!(hash1, hash3);
        assert_eq!(hash1.len(), 64); // SHA-256 hex = 64 chars
    }

    #[tokio::test]
    async fn test_manager_supports_dynamic_dimensions_and_reuses_cache() {
        let vault = tempfile::tempdir().unwrap();
        let notes = vec![
            ("knowledge/rust.md".to_string(), "Rust ownership".to_string()),
            ("knowledge/sql.md".to_string(), "SQLite FTS5".to_string()),
        ];

        let provider = Arc::new(StubEmbeddingProvider::new(16));
        let first = EmbeddingManager::with_provider(vault.path(), provider);
        assert_eq!(first.provider().provider_id(), "stub");
        assert_eq!(first.model_id(), "stub-model-16d");
        assert_eq!(first.dim(), 16);
        assert_eq!(first.max_tokens(), 512);

        let first_results = first.get_embeddings_batch(&notes).await.unwrap();
        assert_eq!(first_results.len(), 2);
        assert!(first_results.iter().all(|(_, v)| v.len() == 16));
        assert_eq!(first.encoded_text_count(), 2);

        let cache_json =
            std::fs::read_to_string(vault.path().join(".obsidian").join(CACHE_FILENAME)).unwrap();
        let envelope: CacheEnvelope = serde_json::from_str(&cache_json).unwrap();
        assert_eq!(envelope.dimension, 16);

        // Fresh manager with same dim + fingerprint reuses cache with 0 re-encodings.
        let second =
            EmbeddingManager::with_provider(vault.path(), Arc::new(StubEmbeddingProvider::new(16)));
        let second_results = second.get_embeddings_batch(&notes).await.unwrap();
        assert_eq!(second.encoded_text_count(), 0);
        assert_eq!(first_results, second_results);
    }

    #[tokio::test]
    async fn test_manager_rebuilds_cache_on_dimension_mismatch() {
        let vault = tempfile::tempdir().unwrap();
        let notes = vec![("knowledge/a.md".to_string(), "alpha".to_string())];

        let p16 = Arc::new(StubEmbeddingProvider::new(16).with_fingerprint("shared-fp"));
        let first = EmbeddingManager::with_provider(vault.path(), p16);
        let first_res = first.get_embeddings_batch(&notes).await.unwrap();
        assert_eq!(first_res[0].1.len(), 16);
        assert_eq!(first.encoded_text_count(), 1);

        // Even with an identical model fingerprint, a different dimension must
        // invalidate the cached snapshot and recompute cleanly.
        let p32 = Arc::new(StubEmbeddingProvider::new(32).with_fingerprint("shared-fp"));
        let second = EmbeddingManager::with_provider(vault.path(), p32);
        let second_res = second.get_embeddings_batch(&notes).await.unwrap();
        assert_eq!(second.encoded_text_count(), 1);
        assert_eq!(second_res[0].1.len(), 32);

        let cache_json =
            std::fs::read_to_string(vault.path().join(".obsidian").join(CACHE_FILENAME)).unwrap();
        let envelope: CacheEnvelope = serde_json::from_str(&cache_json).unwrap();
        assert_eq!(envelope.dimension, 32);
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

    #[tokio::test]
    async fn test_manager_rejects_zero_dim_provider_on_initialize() {
        let vault = tempfile::tempdir().unwrap();
        let provider = Arc::new(StubEmbeddingProvider::new(0));
        let manager = EmbeddingManager::with_provider(vault.path(), provider);

        let err = manager
            .initialize()
            .await
            .expect_err("zero-dim provider must fail initialize");
        assert!(
            err.to_string().contains("zero dimension"),
            "unexpected error: {err}"
        );
        assert!(!vault.path().join(".obsidian").join(CACHE_FILENAME).exists());
    }

    #[tokio::test]
    async fn test_manager_rejects_short_batch_without_caching_or_counting() {
        let vault = tempfile::tempdir().unwrap();
        let provider = Arc::new(FaultyEmbeddingProvider {
            dim: 8,
            mode: FaultMode::ShortBatch,
        });
        let manager = EmbeddingManager::with_provider(vault.path(), provider);
        let notes = vec![
            ("knowledge/a.md".to_string(), "alpha".to_string()),
            ("knowledge/b.md".to_string(), "beta".to_string()),
        ];

        let err = manager
            .get_embeddings_batch(&notes)
            .await
            .expect_err("short batch must be rejected");
        assert!(
            err.to_string().contains("returned 1 vectors for 2"),
            "unexpected error: {err}"
        );
        assert_eq!(manager.encoded_text_count(), 0);
        assert!(manager.cache.read().await.is_empty());
        assert!(!vault.path().join(".obsidian").join(CACHE_FILENAME).exists());
    }

    #[tokio::test]
    async fn test_manager_rejects_wrong_dim_in_batch_without_caching_or_counting() {
        let vault = tempfile::tempdir().unwrap();
        let provider = Arc::new(FaultyEmbeddingProvider {
            dim: 8,
            mode: FaultMode::WrongDocDim(4),
        });
        let manager = EmbeddingManager::with_provider(vault.path(), provider);
        let notes = vec![("knowledge/a.md".to_string(), "alpha".to_string())];

        let err = manager
            .get_embeddings_batch(&notes)
            .await
            .expect_err("wrong-dim batch output must be rejected");
        assert!(
            err.to_string()
                .contains("embedding dimension mismatch: expected 8, got 4"),
            "unexpected error: {err}"
        );
        assert_eq!(manager.encoded_text_count(), 0);
        assert!(manager.cache.read().await.is_empty());
        assert!(!vault.path().join(".obsidian").join(CACHE_FILENAME).exists());
    }

    #[tokio::test]
    async fn test_manager_rejects_wrong_dim_in_query_without_counting() {
        let vault = tempfile::tempdir().unwrap();
        let provider = Arc::new(FaultyEmbeddingProvider {
            dim: 8,
            mode: FaultMode::WrongQueryDim(12),
        });
        let manager = EmbeddingManager::with_provider(vault.path(), provider);

        let err = manager
            .encode_query_texts(&["rust async".to_string()])
            .await
            .expect_err("wrong-dim query output must be rejected");
        assert!(
            err.to_string()
                .contains("embedding dimension mismatch: expected 8, got 12"),
            "unexpected error: {err}"
        );
        assert_eq!(manager.encoded_text_count(), 0);
    }
}

/// Model-bearing tests for cache persistence and recovery. These exercise the
/// real embedded model (assets checked in under
/// `crates/semantic-embeddings/models/`; never downloaded) through the real
/// `EmbeddingManager` seam, so they only compile and run when the
/// `embedded-model` feature is enabled:
///
/// ```text
/// cargo test -p notes-sync --features embedded-model
/// ```
#[cfg(all(test, feature = "embedded-model"))]
mod persistence_tests {
    use super::*;
    use crate::embeddings::persist::{
        CACHE_FILENAME, CACHE_FORMAT_VERSION, CacheEnvelope, EMBEDDING_PIPELINE_VERSION,
    };
    use std::sync::Arc;

    fn note(path: &str, content: &str) -> (String, String) {
        (path.to_string(), content.to_string())
    }

    fn demo_notes() -> Vec<(String, String)> {
        vec![
            note(
                "knowledge/rust.md",
                "Rust is a systems programming language focused on safety and speed. ",
            ),
            note(
                "knowledge/gardening.md",
                "Tomatoes need full sun and consistent watering to thrive.",
            ),
            note(
                "episodes/2026-09-04.md",
                "Spent the morning debugging the embedding cache and walking the dog.",
            ),
        ]
    }

    async fn new_manager(vault: &Path) -> Arc<EmbeddingManager> {
        let manager = Arc::new(EmbeddingManager::new(vault));
        manager
            .initialize()
            .await
            .expect("model + cache initialization must succeed");
        manager
    }

    fn read_envelope(vault: &Path) -> CacheEnvelope {
        let path = vault.join(".obsidian").join(CACHE_FILENAME);
        let json = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("cache file must exist at {}: {}", path.display(), e));
        serde_json::from_str(&json).expect("persisted cache must decode as the v1 envelope")
    }

    fn write_envelope(vault: &Path, envelope: &CacheEnvelope) {
        let path = vault.join(".obsidian").join(CACHE_FILENAME);
        std::fs::write(&path, serde_json::to_string(envelope).unwrap()).unwrap();
    }

    /// A fresh manager over the same vault must reuse persisted embeddings for
    /// unchanged notes: no note text is re-encoded after restart (query
    /// encoding is the only other legitimate encode caller, and none happens
    /// here).
    #[tokio::test]
    async fn test_fresh_manager_reuses_persisted_embeddings_without_reencoding() {
        let vault = tempfile::tempdir().unwrap();
        let notes = demo_notes();

        let first = new_manager(vault.path()).await;
        let first_results = first.get_embeddings_batch(&notes).await.unwrap();
        assert_eq!(first.encoded_text_count(), 3);
        assert!(vault.path().join(".obsidian").join(CACHE_FILENAME).exists());
        drop(first);

        let second = new_manager(vault.path()).await;
        let second_results = second.get_embeddings_batch(&notes).await.unwrap();
        assert_eq!(
            second.encoded_text_count(),
            0,
            "unchanged compatible notes must cause zero encoding calls after restart"
        );
        assert_eq!(first_results, second_results);

        // And the reused vectors match what was persisted.
        let envelope = read_envelope(vault.path());
        for (path, embedding) in &second_results {
            assert_eq!(
                envelope.entries[path].embedding, *embedding,
                "reused embedding for {path} must equal the persisted one"
            );
        }
    }

    /// Edited content is re-encoded and the snapshot reflects the new hash;
    /// deleted notes disappear from search results and, after an invalidation
    /// plus the next completed batch, from the persisted snapshot too.
    #[tokio::test]
    async fn test_edits_and_deletes_are_current_after_restart() {
        let vault = tempfile::tempdir().unwrap();
        let notes = demo_notes();

        let first = new_manager(vault.path()).await;
        first.get_embeddings_batch(&notes).await.unwrap();
        drop(first);

        // Edit one note, drop another (simulating the watcher invalidation for
        // the deletion on the second manager).
        let mut after = demo_notes();
        after[0] = note(
            "knowledge/rust.md",
            "Rust ownership makes data races impossible at compile time.",
        );
        after.truncate(2); // "episodes/2026-09-04.md" deleted

        let second = new_manager(vault.path()).await;
        second.invalidate("episodes/2026-09-04.md").await;
        let results = second.get_embeddings_batch(&after).await.unwrap();

        assert_eq!(
            second.encoded_text_count(),
            1,
            "only the edited note is re-encoded"
        );
        assert_eq!(results.len(), 2);
        assert!(results.iter().all(|(p, _)| p != "episodes/2026-09-04.md"));

        // The completed batch flushed the invalidation's dirtiness: the
        // snapshot no longer holds the deleted note.
        let envelope = read_envelope(vault.path());
        assert_eq!(envelope.entries.len(), 2);
        assert!(!envelope.entries.contains_key("episodes/2026-09-04.md"));
        let edited_hash = compute_hash(&after[0].1);
        assert_eq!(
            envelope.entries["knowledge/rust.md"].content_hash,
            edited_hash
        );
    }

    /// A cache-hit-only completed batch must still flush dirtiness left behind
    /// by an invalidation burst — one flush, no per-event writes.
    #[tokio::test]
    async fn test_invalidation_burst_flushed_by_next_completed_batch() {
        let vault = tempfile::tempdir().unwrap();
        let notes = demo_notes();

        let manager = new_manager(vault.path()).await;
        manager.get_embeddings_batch(&notes).await.unwrap();
        assert_eq!(read_envelope(vault.path()).entries.len(), 3);

        // Watcher-style burst: several invalidations, no disk writes between.
        manager.invalidate("knowledge/rust.md").await;
        manager.invalidate("knowledge/gardening.md").await;

        // A search touching only the remaining note (all cache hits) flushes.
        let results = manager
            .get_embeddings_batch(&[note("episodes/2026-09-04.md", &notes[2].1)])
            .await
            .unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(manager.encoded_text_count(), 3, "no re-encoding, hits only");

        let envelope = read_envelope(vault.path());
        assert_eq!(envelope.entries.len(), 1);
        assert!(envelope.entries.contains_key("episodes/2026-09-04.md"));
    }

    /// A different model fingerprint invalidates the whole snapshot: rebuild,
    /// and the next publish overwrites the file with the correct identity.
    #[tokio::test]
    async fn test_model_fingerprint_mismatch_rebuilds() {
        let vault = tempfile::tempdir().unwrap();
        let notes = demo_notes();

        let first = new_manager(vault.path()).await;
        first.get_embeddings_batch(&notes).await.unwrap();
        drop(first);

        // Tamper: same shape, different model identity.
        let mut envelope = read_envelope(vault.path());
        envelope.model_fingerprint = "all-MiniLM-L6-v2-but-actually-different".to_string();
        write_envelope(vault.path(), &envelope);

        let second = new_manager(vault.path()).await;
        let results = second.get_embeddings_batch(&notes).await.unwrap();
        assert_eq!(
            second.encoded_text_count(),
            3,
            "incompatible model identity must rebuild, not mix vectors"
        );
        assert_eq!(results.len(), 3);

        let republished = read_envelope(vault.path());
        assert_ne!(
            republished.model_fingerprint,
            "all-MiniLM-L6-v2-but-actually-different"
        );
        assert_eq!(republished.entries.len(), 3);
    }

    /// Missing, malformed and truncated caches all rebuild safely and leave a
    /// valid populated snapshot behind.
    #[tokio::test]
    async fn test_missing_malformed_and_truncated_caches_rebuild() {
        let notes = demo_notes();

        // Missing.
        let vault = tempfile::tempdir().unwrap();
        let manager = new_manager(vault.path()).await;
        let results = manager.get_embeddings_batch(&notes).await.unwrap();
        assert_eq!(results.len(), 3);
        assert_eq!(read_envelope(vault.path()).entries.len(), 3);
        drop(manager);

        // Malformed.
        let vault = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(vault.path().join(".obsidian")).unwrap();
        std::fs::write(
            vault.path().join(".obsidian").join(CACHE_FILENAME),
            b"{corrupt!!",
        )
        .unwrap();
        let manager = new_manager(vault.path()).await;
        let results = manager.get_embeddings_batch(&notes).await.unwrap();
        assert_eq!(results.len(), 3);
        assert_eq!(read_envelope(vault.path()).entries.len(), 3);
        drop(manager);

        // Truncated (simulated interrupted write).
        let vault = tempfile::tempdir().unwrap();
        let manager = new_manager(vault.path()).await;
        manager.get_embeddings_batch(&notes).await.unwrap();
        drop(manager);
        let cache_path = vault.path().join(".obsidian").join(CACHE_FILENAME);
        let json = std::fs::read_to_string(&cache_path).unwrap();
        std::fs::write(&cache_path, &json[..json.len() / 2]).unwrap();

        let manager = new_manager(vault.path()).await;
        let results = manager.get_embeddings_batch(&notes).await.unwrap();
        assert_eq!(results.len(), 3);
        assert_eq!(read_envelope(vault.path()).entries.len(), 3);
    }

    /// Malformed envelope records (wrong dimension) are dropped at load, not
    /// trusted, while all well-formed records — including legal note names
    /// beginning with `__` — are reused.
    #[tokio::test]
    async fn test_malformed_records_are_dropped_not_reused() {
        let vault = tempfile::tempdir().unwrap();
        let notes = demo_notes();

        let manager = new_manager(vault.path()).await;
        manager.get_embeddings_batch(&notes).await.unwrap();
        drop(manager);

        let mut envelope = read_envelope(vault.path());
        envelope.entries.insert(
            "notes/wrongdim.md".to_string(),
            serde_json::from_value(serde_json::json!({
                "content_hash": "h",
                "embedding": [0.1, 0.2]
            }))
            .unwrap(),
        );
        // NOTE: non-finite vectors cannot be represented in JSON at all (they
        // arrive only from in-memory corruption, covered by the persist unit
        // tests), so the file-level fixture uses shape malformations.
        envelope.entries.insert(
            "__valid-note.md".to_string(),
            envelope.entries["knowledge/rust.md"].clone(),
        );
        write_envelope(vault.path(), &envelope);

        let second = new_manager(vault.path()).await;
        let results = second.get_embeddings_batch(&notes).await.unwrap();
        assert_eq!(
            second.encoded_text_count(),
            0,
            "well-formed entries are still reused"
        );
        assert_eq!(
            results.len(),
            3,
            "malformed records never surface as results"
        );

        let republished = read_envelope(vault.path());
        assert_eq!(republished.entries.len(), 4);
        assert!(!republished.entries.contains_key("notes/wrongdim.md"));
        assert!(republished.entries.contains_key("__valid-note.md"));
    }

    /// Regression for the parent's real MCP probe: a note named
    /// `__valid-note.md` is a legal note name. After a restart it must be
    /// reused from the cache without re-encoding, not re-encoded on every
    /// process launch.
    #[tokio::test]
    async fn test_dunder_prefixed_note_is_reused_after_restart() {
        let vault = tempfile::tempdir().unwrap();
        let dunder_note = note(
            "__valid-note.md",
            "A perfectly ordinary note with a double-underscore name.",
        );

        let first = new_manager(vault.path()).await;
        let first_results = first
            .get_embeddings_batch(std::slice::from_ref(&dunder_note))
            .await
            .unwrap();
        assert_eq!(first.encoded_text_count(), 1);
        assert!(
            read_envelope(vault.path())
                .entries
                .contains_key("__valid-note.md")
        );
        drop(first);

        let second = new_manager(vault.path()).await;
        let second_results = second
            .get_embeddings_batch(std::slice::from_ref(&dunder_note))
            .await
            .unwrap();
        assert_eq!(
            second.encoded_text_count(),
            0,
            "a __-prefixed legal note name must be reused after restart, not re-encoded"
        );
        assert_eq!(first_results, second_results);
    }

    /// Regression for the parent's zero-vector probe: a cached vector of 384
    /// zeroes (and, per cosine similarity's actual arithmetic, finite vectors
    /// whose norm overflows to +inf or underflows to 0) must be recomputed on
    /// restart instead of being reused to silently erase search matches.
    #[tokio::test]
    async fn test_zero_and_degenerate_norm_vectors_are_recomputed() {
        let vault = tempfile::tempdir().unwrap();
        let notes = demo_notes();

        let first = new_manager(vault.path()).await;
        let dim = first.dim();
        first.get_embeddings_batch(&notes).await.unwrap();
        drop(first);

        // Tamper three otherwise-compatible entries with finite vectors whose
        // similarity arithmetic is degenerate.
        let mut envelope = read_envelope(vault.path());
        envelope
            .entries
            .get_mut("knowledge/rust.md")
            .unwrap()
            .embedding = vec![0.0; dim];
        envelope
            .entries
            .get_mut("knowledge/gardening.md")
            .unwrap()
            .embedding = vec![1e20; dim];
        envelope
            .entries
            .get_mut("episodes/2026-09-04.md")
            .unwrap()
            .embedding = vec![1e-25; dim];
        write_envelope(vault.path(), &envelope);

        let second = new_manager(vault.path()).await;
        let results = second.get_embeddings_batch(&notes).await.unwrap();
        assert_eq!(
            second.encoded_text_count(),
            3,
            "zero/overflowing/underflowing-norm vectors must be recomputed"
        );
        assert_eq!(results.len(), 3);
        for (_, embedding) in &results {
            let norm = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!(
                norm.is_finite() && norm > 0.0,
                "recomputed vector must have a usable norm"
            );
        }

        // The republished snapshot no longer holds the degenerate vectors.
        let republished = read_envelope(vault.path());
        assert_ne!(
            republished.entries["knowledge/rust.md"].embedding,
            vec![0.0; dim]
        );
    }

    /// Deterministic interleaving regression at the production flush seam:
    /// a mutation that lands between the snapshot file write and the commit
    /// must keep the cache unpersisted, so the next completed batch — even an
    /// all-hits one — flushes it.
    #[tokio::test]
    async fn test_flush_racing_mutation_keeps_unpersisted_state() {
        let vault = tempfile::tempdir().unwrap();
        let notes = demo_notes();

        let manager = EmbeddingManager::new(vault.path());
        manager.initialize().await.expect("model + cache init");
        manager.get_embeddings_batch(&notes).await.unwrap();
        assert_eq!(read_envelope(vault.path()).entries.len(), 3);

        // Arm the flush gate, then run the production flush in a task.
        let (reached_tx, reached_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = tokio::sync::oneshot::channel();
        *manager.flush_gate.lock().unwrap() = Some((reached_tx, release_rx));
        let manager = Arc::new(manager);

        let flush_mgr = Arc::clone(&manager);
        let flush_task = tokio::spawn(async move { flush_mgr.flush_snapshot().await });

        // The flush is now paused after writing the file, before committing
        // the captured generation. Inject a mutation into exactly that window.
        reached_rx
            .await
            .expect("flush must reach the commit boundary");
        manager.invalidate("knowledge/rust.md").await;
        release_tx
            .send(())
            .expect("flush still waiting on the gate");
        flush_task.await.unwrap().expect("flush must succeed");

        // A commit must acknowledge only its captured generation.
        assert!(
            manager.has_unpersisted_mutations(),
            "a mutation racing the snapshot write must keep the cache unpersisted"
        );

        // The next completed batch — over the surviving notes, all cache
        // hits — must flush the raced mutation and drop the invalidated note.
        let surviving = notes[1..].to_vec();
        let results = manager.get_embeddings_batch(&surviving).await.unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(
            manager.encoded_text_count(),
            3,
            "all hits, no re-encoding; the flush must not depend on it"
        );
        assert!(!manager.has_unpersisted_mutations());

        let envelope = read_envelope(vault.path());
        assert_eq!(envelope.entries.len(), 2);
        assert!(!envelope.entries.contains_key("knowledge/rust.md"));
    }

    /// The startup preload and a concurrent on-demand search interleave chunk
    /// inserts; each published snapshot is a consistent point-in-time clone
    /// and the completed preload leaves the full populated cache persisted.
    /// No global barrier: the search must not wait for the preload.
    #[tokio::test]
    async fn test_preload_and_search_interleaving_publishes_consistent_snapshot() {
        let vault = tempfile::tempdir().unwrap();

        // Enough notes to span multiple 25-note chunks so chunk boundaries can
        // actually interleave.
        let preload_notes: Vec<(String, String)> = (0..60)
            .map(|i| {
                note(
                    &format!("notes/n{i}.md"),
                    &format!("Note {i} about caching, gardens, and systems programming."),
                )
            })
            .collect();
        let search_notes: Vec<(String, String)> = preload_notes[..10].to_vec();

        let manager = new_manager(vault.path()).await;

        let preload_mgr = manager.clone();
        let preload =
            tokio::spawn(async move { preload_mgr.get_embeddings_batch(&preload_notes).await });
        let search_mgr = manager.clone();
        let search =
            tokio::spawn(async move { search_mgr.get_embeddings_batch(&search_notes).await });

        let preload_results = preload.await.unwrap().unwrap();
        let search_results = search.await.unwrap().unwrap();
        assert_eq!(preload_results.len(), 60);
        assert_eq!(search_results.len(), 10);

        let dim = manager.dim();
        let envelope = read_envelope(vault.path());
        assert_eq!(envelope.format_version, CACHE_FORMAT_VERSION);
        assert_eq!(envelope.embedding_version, EMBEDDING_PIPELINE_VERSION);
        assert_eq!(envelope.dimension, dim);
        assert!(!envelope.model_fingerprint.is_empty());
        assert_eq!(
            envelope.entries.len(),
            60,
            "completed preload fully persisted"
        );
        for (path, entry) in &envelope.entries {
            assert_eq!(entry.embedding.len(), dim, "consistent {path}");
            assert!(
                entry.embedding.iter().all(|v| v.is_finite()),
                "finite {path}"
            );
        }
    }

    /// Query encoding is ephemeral: it never creates or dirties the note cache.
    #[tokio::test]
    async fn test_query_encoding_is_not_persisted() {
        let vault = tempfile::tempdir().unwrap();
        let manager = new_manager(vault.path()).await;

        let embeddings = manager
            .encode_query_texts(&["how do I keep tomatoes alive?".to_string()])
            .await
            .unwrap();
        assert_eq!(embeddings.len(), 1);
        assert_eq!(embeddings[0].len(), manager.dim());

        assert_eq!(manager.encoded_text_count(), 1);
        assert!(!vault.path().join(".obsidian").join(CACHE_FILENAME).exists());
    }

    #[tokio::test]
    async fn test_disabled_manager_from_config_guards_all_calls_and_exposes_disabled_metadata() {
        let vault = tempfile::tempdir().unwrap();
        let cfg = EmbeddingConfig {
            provider: EmbeddingProviderKind::Disabled,
            ..EmbeddingConfig::default()
        };
        let manager = EmbeddingManager::from_config(vault.path(), &cfg);
        assert!(!manager.is_enabled());
        assert_eq!(manager.provider().provider_id(), "disabled");
        assert_eq!(manager.model_id(), "disabled");
        assert_eq!(
            manager.provider().model_fingerprint().as_deref(),
            Some("disabled:none")
        );

        // `initialize()` is a no-op when disabled and never loads a model.
        manager.initialize().await.unwrap();

        // All encoding entrypoints fail fast when disabled.
        assert!(
            manager
                .encode_query_texts(&["hello".to_string()])
                .await
                .is_err()
        );
        assert!(manager.encode_documents(&["hello"]).await.is_err());
        assert!(
            manager
                .get_embeddings_batch(&[("a.md".to_string(), "body".to_string())])
                .await
                .is_err()
        );
        assert_eq!(manager.encoded_text_count(), 0);
    }
}
