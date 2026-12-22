//! Background search indexing worker with stat-based startup reconciliation,
//! post-init generation swaps, debounced coalescing queue, and clean
//! `CancellationToken` shutdown.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tokio::sync::{OwnedMutexGuard, mpsc, oneshot, watch};
use tokio_util::sync::CancellationToken;

use crate::embeddings::EmbeddingManager;
use crate::index::query::{
    IndexHandle, build_note_index_input_from_prepared, prepare_note_for_indexing,
};
use crate::index::store::{
    DEFAULT_STALE_GEN_GRACE, IndexError, IndexMeta, NoteIndexInput, StagingGeneration,
    StoredNoteStat,
};
use crate::tools::common::normalize_vault_path;

/// Default coalescing debounce window for incremental upsert/delete events.
pub const DEFAULT_DEBOUNCE_WINDOW: Duration = Duration::from_millis(500);

/// Number of notes committed per incremental SQLite batch during startup
/// reconciliation and full generation rebuilds.
pub const INDEX_UPSERT_BATCH_SIZE: usize = 16;

/// Default maximum chunk texts sent per embedding provider batch call.
pub const DEFAULT_EMBED_BATCH_SIZE: usize = 32;

/// Lifecycle state of the background [`IndexWorker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IndexState {
    Idle,
    Reconciling,
    Indexing,
    Rebuilding,
    Error,
    Disabled,
}

impl IndexState {
    /// Lowercase wire/CLI string label.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Reconciling => "reconciling",
            Self::Indexing => "indexing",
            Self::Rebuilding => "rebuilding",
            Self::Error => "error",
            Self::Disabled => "disabled",
        }
    }
}

/// Live health and progress snapshot published by [`IndexWorker`] via
/// [`watch::Receiver<IndexStatus>`] and surfaced on `:8082/status`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexStatus {
    pub state: IndexState,
    pub indexed_notes: usize,
    pub indexed_chunks: usize,
    pub pending_jobs: usize,
    pub provider: String,
    pub model_id: String,
    pub last_error: Option<String>,
}

/// Commands accepted by the background [`IndexWorker`] event loop.
enum WorkerCommand {
    Upsert(String),
    Delete(String),
    Rebuild(oneshot::Sender<Result<IndexStatus, String>>),
    Flush(oneshot::Sender<()>),
}

/// Coalesced pending mutation for a single vault-relative note path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PendingOp {
    Upsert,
    Delete,
}

/// Configuration for [`IndexWorker`].
#[derive(Debug, Clone)]
pub struct IndexWorkerConfig {
    pub debounce_window: Duration,
    pub upsert_batch_size: usize,
    pub embed_batch_size: usize,
    pub stale_gen_grace: Duration,
}

impl Default for IndexWorkerConfig {
    fn default() -> Self {
        Self {
            debounce_window: DEFAULT_DEBOUNCE_WINDOW,
            upsert_batch_size: INDEX_UPSERT_BATCH_SIZE,
            embed_batch_size: DEFAULT_EMBED_BATCH_SIZE,
            stale_gen_grace: DEFAULT_STALE_GEN_GRACE,
        }
    }
}

/// Cloneable control & status handle for a running [`IndexWorker`].
#[derive(Clone)]
pub struct IndexWorkerHandle {
    tx: mpsc::UnboundedSender<WorkerCommand>,
    status_rx: watch::Receiver<IndexStatus>,
    cancel: CancellationToken,
    done_rx: watch::Receiver<bool>,
}

impl IndexWorkerHandle {
    /// Enqueue a vault-relative markdown path for debounced re-indexing.
    pub fn enqueue_upsert(&self, rel_path: impl Into<String>) {
        let normalized = normalize_vault_path(&rel_path.into());
        if normalized.is_empty() {
            return;
        }
        let _ = self.tx.send(WorkerCommand::Upsert(normalized));
    }

    /// Enqueue a vault-relative markdown path for debounced deletion from SQLite.
    pub fn enqueue_delete(&self, rel_path: impl Into<String>) {
        let normalized = normalize_vault_path(&rel_path.into());
        if normalized.is_empty() {
            return;
        }
        let _ = self.tx.send(WorkerCommand::Delete(normalized));
    }

    /// Trigger a full generation rebuild + atomic swap and await the updated [`IndexStatus`].
    pub async fn rebuild(&self) -> Result<IndexStatus, String> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(WorkerCommand::Rebuild(reply_tx))
            .map_err(|_| "index worker is not running".to_string())?;
        reply_rx
            .await
            .map_err(|_| "index worker stopped before completing rebuild".to_string())?
    }

    /// Force any pending debounced jobs to drain immediately and await completion.
    pub async fn flush(&self) {
        let (reply_tx, reply_rx) = oneshot::channel();
        if self.tx.send(WorkerCommand::Flush(reply_tx)).is_ok() {
            let _ = reply_rx.await;
        }
    }

    /// Snapshot the current [`IndexStatus`].
    pub fn status(&self) -> IndexStatus {
        self.status_rx.borrow().clone()
    }

    /// Subscribe to live [`IndexStatus`] updates.
    pub fn status_rx(&self) -> watch::Receiver<IndexStatus> {
        self.status_rx.clone()
    }

    /// Signal cancellation without waiting for shutdown.
    pub fn cancel(&self) {
        self.cancel.cancel();
    }

    /// Signal cancellation and wait for the worker to finish any active SQLite
    /// batch commit and flush WAL cleanly.
    pub async fn shutdown(&self) {
        self.cancel.cancel();
        let mut done_rx = self.done_rx.clone();
        while !*done_rx.borrow() {
            if done_rx.changed().await.is_err() {
                break;
            }
        }
    }
}

/// Build expected schema-v2 [`IndexMeta`] from the vault path and active
/// [`EmbeddingManager`] provider (using post-init `dim()` and
/// `model_fingerprint()` once initialized).
pub fn build_expected_index_meta(vault_path: &Path, embeddings: &EmbeddingManager) -> IndexMeta {
    let canonical_vault = std::fs::canonicalize(vault_path)
        .unwrap_or_else(|_| vault_path.to_path_buf())
        .to_string_lossy()
        .to_string();
    let provider = embeddings.provider();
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
        canonical_vault,
        provider.provider_id(),
        provider.model_id(),
        fingerprint,
        dim,
        1,
        1,
    )
}

/// Background worker owning startup reconciliation, post-init generation
/// verification, and incremental debounced indexing against [`IndexHandle`].
pub struct IndexWorker {
    vault_path: PathBuf,
    index: IndexHandle,
    embeddings: Arc<EmbeddingManager>,
    config: IndexWorkerConfig,
    cancel: CancellationToken,
    rx: mpsc::UnboundedReceiver<WorkerCommand>,
    status_tx: watch::Sender<IndexStatus>,
    done_tx: watch::Sender<bool>,
}

impl IndexWorker {
    /// Spawn a background [`IndexWorker`] task using a pre-acquired startup
    /// single-flight indexing guard so no concurrent query can start a
    /// duplicate initial indexing pass.
    pub fn spawn(
        vault_path: PathBuf,
        index: IndexHandle,
        embeddings: Arc<EmbeddingManager>,
        config: IndexWorkerConfig,
        cancel: CancellationToken,
        startup_guard: OwnedMutexGuard<()>,
    ) -> IndexWorkerHandle {
        let (tx, rx) = mpsc::unbounded_channel();
        let initial_state = if embeddings.is_enabled() {
            IndexState::Reconciling
        } else {
            IndexState::Disabled
        };
        let initial_status = IndexStatus {
            state: initial_state,
            indexed_notes: 0,
            indexed_chunks: 0,
            pending_jobs: 0,
            provider: embeddings.provider().provider_id().to_string(),
            model_id: embeddings.model_id().to_string(),
            last_error: None,
        };
        let (status_tx, status_rx) = watch::channel(initial_status);
        let (done_tx, done_rx) = watch::channel(false);

        let worker = Self {
            vault_path,
            index,
            embeddings,
            config,
            cancel: cancel.clone(),
            rx,
            status_tx,
            done_tx,
        };

        tokio::spawn(async move {
            worker.run(startup_guard).await;
        });

        IndexWorkerHandle {
            tx,
            status_rx,
            cancel,
            done_rx,
        }
    }

    fn resting_state(&self) -> IndexState {
        if self.embeddings.is_enabled() {
            IndexState::Idle
        } else {
            IndexState::Disabled
        }
    }

    fn update_status(&self, f: impl FnOnce(&mut IndexStatus)) {
        self.status_tx.send_modify(f);
    }

    async fn refresh_counts(&self) {
        if let Ok((notes, chunks)) = self.index.counts().await {
            let provider = self.embeddings.provider().provider_id().to_string();
            let model_id = self.embeddings.model_id().to_string();
            self.update_status(|s| {
                s.indexed_notes = notes;
                s.indexed_chunks = chunks;
                s.provider = provider;
                s.model_id = model_id;
            });
        }
    }

    async fn run(mut self, startup_guard: OwnedMutexGuard<()>) {
        // Phase 1: Startup initialization, post-init generation check & reconciliation.
        if !self.cancel.is_cancelled() {
            self.run_startup_reconcile(startup_guard).await;
        } else {
            drop(startup_guard);
        }

        // Phase 2: Event loop with debounced coalescing queue.
        let mut pending: BTreeMap<String, PendingOp> = BTreeMap::new();
        let mut flush_deadline: Option<tokio::time::Instant> = None;

        loop {
            if self.cancel.is_cancelled() {
                break;
            }

            let maybe_cmd: Option<WorkerCommand> = match flush_deadline {
                Some(deadline) => {
                    tokio::select! {
                        biased;
                        () = self.cancel.cancelled() => break,
                        cmd = self.rx.recv() => cmd,
                        () = tokio::time::sleep_until(deadline) => {
                            flush_deadline = None;
                            self.drain_pending(&mut pending).await;
                            continue;
                        }
                    }
                }
                None => {
                    tokio::select! {
                        biased;
                        () = self.cancel.cancelled() => break,
                        cmd = self.rx.recv() => cmd,
                    }
                }
            };

            let Some(cmd) = maybe_cmd else {
                // All handles dropped: flush any pending work before exit.
                if !pending.is_empty() && !self.cancel.is_cancelled() {
                    self.drain_pending(&mut pending).await;
                }
                break;
            };

            match cmd {
                WorkerCommand::Upsert(path) => {
                    pending.insert(path, PendingOp::Upsert);
                    let count = pending.len();
                    self.update_status(|s| s.pending_jobs = count);
                    if flush_deadline.is_none() {
                        flush_deadline = Some(tokio::time::Instant::now() + self.config.debounce_window);
                    }
                }
                WorkerCommand::Delete(path) => {
                    pending.insert(path, PendingOp::Delete);
                    let count = pending.len();
                    self.update_status(|s| s.pending_jobs = count);
                    if flush_deadline.is_none() {
                        flush_deadline = Some(tokio::time::Instant::now() + self.config.debounce_window);
                    }
                }
                WorkerCommand::Flush(reply) => {
                    flush_deadline = None;
                    if !pending.is_empty() {
                        self.drain_pending(&mut pending).await;
                    }
                    let _ = reply.send(());
                }
                WorkerCommand::Rebuild(reply) => {
                    flush_deadline = None;
                    pending.clear();
                    self.update_status(|s| s.pending_jobs = 0);
                    let result = self.run_full_rebuild().await;
                    let _ = reply.send(result);
                }
            }
        }

        // Clean shutdown: checkpoint SQLite WAL so no uncheckpointed frames linger.
        if let Err(err) = self.index.checkpoint_wal().await {
            tracing::warn!(error = %err, "Failed to checkpoint SQLite WAL during IndexWorker shutdown");
        }
        let _ = self.done_tx.send(true);
    }

    async fn run_startup_reconcile(&self, _startup_guard: OwnedMutexGuard<()>) {
        self.update_status(|s| {
            s.state = IndexState::Reconciling;
            s.last_error = None;
        });

        // 1. Initialize embedding provider when enabled, then check whether the
        //    post-init resolved fingerprint/dim matches the opened SQLite meta.
        if self.embeddings.is_enabled() {
            if let Err(err) = self.embeddings.initialize().await {
                let msg = format!("embedding initialization failed: {err}");
                tracing::warn!("{msg}");
                self.refresh_counts().await;
                self.update_status(|s| {
                    s.state = IndexState::Error;
                    s.last_error = Some(msg);
                });
                return;
            }
            if self.cancel.is_cancelled() {
                return;
            }

            let expected_meta = build_expected_index_meta(&self.vault_path, &self.embeddings);
            match self.index.meta().await {
                Ok(current_meta) if !current_meta.is_compatible_with(&expected_meta) => {
                    tracing::info!(
                        old_dim = current_meta.dim,
                        new_dim = expected_meta.dim,
                        old_fp = %current_meta.model_fingerprint,
                        new_fp = %expected_meta.model_fingerprint,
                        "Post-init embedding metadata mismatch; rebuilding fresh index generation"
                    );
                    self.update_status(|s| {
                        s.state = IndexState::Rebuilding;
                        s.provider = expected_meta.provider_id.clone();
                        s.model_id = expected_meta.model_id.clone();
                    });
                    match rebuild_generation_into_store(
                        &self.vault_path,
                        &self.index,
                        &self.embeddings,
                        expected_meta,
                        &self.config,
                        &self.cancel,
                    )
                    .await
                    {
                        Ok(_) => {
                            self.refresh_counts().await;
                            self.update_status(|s| {
                                s.state = self.resting_state();
                                s.last_error = None;
                            });
                        }
                        Err(err) => {
                            if !self.cancel.is_cancelled() {
                                tracing::warn!(error = %err, "Post-init index generation rebuild failed");
                                self.refresh_counts().await;
                                self.update_status(|s| {
                                    s.state = IndexState::Error;
                                    s.last_error = Some(err);
                                });
                            }
                        }
                    }
                    return;
                }
                Ok(_) => {}
                Err(err) => {
                    let msg = format!("failed to inspect active index metadata: {err}");
                    tracing::warn!("{msg}");
                    self.update_status(|s| {
                        s.state = IndexState::Error;
                        s.last_error = Some(msg);
                    });
                    return;
                }
            }
        }

        // 2. Walk vault files on disk (off the async runtime) and compare against SQLite.
        let vault_path = self.vault_path.clone();
        let disk_files = match tokio::task::spawn_blocking(move || walk_vault_markdown_files(&vault_path))
            .await
        {
            Ok(Ok(files)) => files,
            Ok(Err(err)) => {
                let msg = format!("failed to scan vault markdown files: {err}");
                tracing::warn!("{msg}");
                self.update_status(|s| {
                    s.state = IndexState::Error;
                    s.last_error = Some(msg);
                });
                return;
            }
            Err(err) => {
                let msg = format!("vault scan task failed: {err}");
                tracing::warn!("{msg}");
                self.update_status(|s| {
                    s.state = IndexState::Error;
                    s.last_error = Some(msg);
                });
                return;
            }
        };

        if self.cancel.is_cancelled() {
            return;
        }

        let existing_stats: HashMap<String, StoredNoteStat> = match self.index.list_note_stats().await
        {
            Ok(stats) => stats
                .into_iter()
                .map(|stat| (stat.path.clone(), stat))
                .collect(),
            Err(err) => {
                let msg = format!("failed to read existing note stats: {err}");
                tracing::warn!("{msg}");
                self.update_status(|s| {
                    s.state = IndexState::Error;
                    s.last_error = Some(msg);
                });
                return;
            }
        };

        // 3. Prune deleted vault files that exist in SQLite but no longer exist on disk.
        let disk_path_set: HashSet<&str> = disk_files
            .iter()
            .map(|entry| entry.rel_path.as_str())
            .collect();
        let deleted_paths: Vec<String> = existing_stats
            .keys()
            .filter(|stored_path| !disk_path_set.contains(stored_path.as_str()))
            .cloned()
            .collect();
        if !deleted_paths.is_empty() {
            match self.index.delete_notes_batch(deleted_paths).await {
                Ok(pruned) => {
                    tracing::info!(pruned, "Pruned deleted vault files from search index");
                }
                Err(err) => {
                    tracing::warn!(error = %err, "Failed to prune deleted notes during startup reconciliation");
                }
            }
        }

        // 4. Incrementally index new/changed notes in batches of `upsert_batch_size`,
        //    skipping unchanged notes with 0 re-embeds.
        let dim = self.index.dim();
        let embeddings_enabled = self.embeddings.is_enabled();
        let batch_cap = self.config.upsert_batch_size.max(1);
        let mut batch: Vec<NoteIndexInput> = Vec::with_capacity(batch_cap);
        let mut skipped_unchanged = 0usize;
        let mut indexed_notes = 0usize;
        let mut entered_indexing = false;
        let mut fatal_error: Option<String> = None;

        for entry in &disk_files {
            if self.cancel.is_cancelled() {
                break;
            }

            // Fast stat check: unchanged `(mtime_ns, size_bytes)` skips disk read + hash + embed.
            if let Some(existing) = existing_stats.get(&entry.rel_path)
                && entry.mtime_ns != 0
                && existing.mtime_ns == entry.mtime_ns
                && existing.size_bytes == entry.size_bytes
            {
                skipped_unchanged += 1;
                continue;
            }

            let Ok(content) = tokio::fs::read_to_string(&entry.full_path).await else {
                continue;
            };
            let prepared = prepare_note_for_indexing(&entry.rel_path, &content);

            // Second-level content_hash check: if mtime changed (e.g. git touch/sync)
            // but content bytes are identical, skip re-embedding!
            if let Some(existing) = existing_stats.get(&prepared.normalized_path)
                && existing.content_hash == prepared.content_hash
            {
                skipped_unchanged += 1;
                continue;
            }

            if !entered_indexing {
                entered_indexing = true;
                self.update_status(|s| s.state = IndexState::Indexing);
            }

            let chunk_embeddings = match encode_note_chunks(
                &self.embeddings,
                &prepared.normalized_path,
                &prepared.chunk_texts,
                embeddings_enabled,
                self.config.embed_batch_size,
            )
            .await
            {
                ChunkEncodeOutcome::Ready(vecs) => vecs,
                ChunkEncodeOutcome::SkipNote => continue,
                ChunkEncodeOutcome::ProviderError(msg) => {
                    fatal_error = Some(msg);
                    break;
                }
            };

            let input = build_note_index_input_from_prepared(
                &prepared,
                &content,
                chunk_embeddings.as_deref(),
                dim,
                entry.mtime_ns,
            );
            batch.push(input);

            if batch.len() >= batch_cap {
                let to_write = std::mem::take(&mut batch);
                match self.index.upsert_notes_batch(to_write).await {
                    Ok(n) => {
                        indexed_notes += n;
                        self.refresh_counts().await;
                    }
                    Err(err) => {
                        tracing::warn!(error = %err, "Failed to commit startup reconciliation batch");
                    }
                }
            }
        }

        if !batch.is_empty() {
            match self.index.upsert_notes_batch(batch).await {
                Ok(n) => indexed_notes += n,
                Err(err) => {
                    tracing::warn!(error = %err, "Failed to commit final startup reconciliation batch");
                }
            }
        }

        self.refresh_counts().await;
        if let Some(err) = fatal_error {
            self.update_status(|s| {
                s.state = IndexState::Error;
                s.last_error = Some(err);
            });
        } else {
            self.update_status(|s| {
                s.state = self.resting_state();
                s.last_error = None;
            });
        }

        tracing::info!(
            indexed_notes,
            skipped_unchanged,
            total_disk_files = disk_files.len(),
            "IndexWorker startup reconciliation finished"
        );
    }

    async fn drain_pending(&self, pending: &mut BTreeMap<String, PendingOp>) {
        if pending.is_empty() || self.cancel.is_cancelled() {
            return;
        }
        let jobs = std::mem::take(pending);
        let _guard = self.index.lock_indexing().await;

        self.update_status(|s| {
            s.state = IndexState::Indexing;
            s.pending_jobs = jobs.len();
        });

        let mut delete_paths = Vec::new();
        let mut upsert_paths = Vec::new();
        for (path, op) in jobs {
            match op {
                PendingOp::Delete => delete_paths.push(path),
                PendingOp::Upsert => upsert_paths.push(path),
            }
        }

        if !delete_paths.is_empty()
            && let Err(err) = self.index.delete_notes_batch(delete_paths).await
        {
            tracing::warn!(error = %err, "IndexWorker failed to delete notes batch");
        }

        let mut fatal_error: Option<String> = None;

        if !upsert_paths.is_empty() && !self.cancel.is_cancelled() {
            let embeddings_enabled = self.embeddings.is_enabled();
            if embeddings_enabled && let Err(err) = self.embeddings.initialize().await {
                fatal_error = Some(format!("embedding initialization failed: {err}"));
            }

            if fatal_error.is_none() {
                let existing_stats: HashMap<String, StoredNoteStat> = self
                    .index
                    .list_note_stats()
                    .await
                    .unwrap_or_default()
                    .into_iter()
                    .map(|stat| (stat.path.clone(), stat))
                    .collect();

                let dim = self.index.dim();
                let batch_cap = self.config.upsert_batch_size.max(1);
                let mut batch: Vec<NoteIndexInput> = Vec::with_capacity(batch_cap);
                let mut missing_on_disk: Vec<String> = Vec::new();

                for rel_path in upsert_paths {
                    if self.cancel.is_cancelled() {
                        break;
                    }
                    let full_path = self.vault_path.join(&rel_path);
                    let content = match tokio::fs::read_to_string(&full_path).await {
                        Ok(c) => c,
                        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                            missing_on_disk.push(rel_path);
                            continue;
                        }
                        Err(err) => {
                            tracing::warn!(
                                path = %rel_path,
                                error = %err,
                                "IndexWorker failed to read note for upsert"
                            );
                            continue;
                        }
                    };

                    let mtime_ns = read_mtime_ns(&full_path).await;
                    let prepared = prepare_note_for_indexing(&rel_path, &content);

                    if let Some(existing) = existing_stats.get(&prepared.normalized_path)
                        && existing.content_hash == prepared.content_hash
                    {
                        continue;
                    }

                    let chunk_embeddings = match encode_note_chunks(
                        &self.embeddings,
                        &prepared.normalized_path,
                        &prepared.chunk_texts,
                        embeddings_enabled,
                        self.config.embed_batch_size,
                    )
                    .await
                    {
                        ChunkEncodeOutcome::Ready(vecs) => vecs,
                        ChunkEncodeOutcome::SkipNote => continue,
                        ChunkEncodeOutcome::ProviderError(msg) => {
                            fatal_error = Some(msg);
                            break;
                        }
                    };

                    batch.push(build_note_index_input_from_prepared(
                        &prepared,
                        &content,
                        chunk_embeddings.as_deref(),
                        dim,
                        mtime_ns,
                    ));

                    if batch.len() >= batch_cap {
                        let to_write = std::mem::take(&mut batch);
                        if let Err(err) = self.index.upsert_notes_batch(to_write).await {
                            tracing::warn!(error = %err, "IndexWorker failed to commit incremental upsert batch");
                        }
                    }
                }

                if !missing_on_disk.is_empty()
                    && let Err(err) = self.index.delete_notes_batch(missing_on_disk).await
                {
                    tracing::warn!(error = %err, "IndexWorker failed to remove vanished notes");
                }

                if !batch.is_empty()
                    && let Err(err) = self.index.upsert_notes_batch(batch).await
                {
                    tracing::warn!(error = %err, "IndexWorker failed to commit final incremental upsert batch");
                }
            }
        }

        self.refresh_counts().await;
        if let Some(err) = fatal_error {
            self.update_status(|s| {
                s.state = IndexState::Error;
                s.pending_jobs = pending.len();
                s.last_error = Some(err);
            });
        } else {
            self.update_status(|s| {
                s.state = self.resting_state();
                s.pending_jobs = pending.len();
                s.last_error = None;
            });
        }
    }

    async fn run_full_rebuild(&self) -> Result<IndexStatus, String> {
        let _guard = self.index.lock_indexing().await;
        self.update_status(|s| {
            s.state = IndexState::Rebuilding;
            s.last_error = None;
        });

        if self.embeddings.is_enabled()
            && let Err(err) = self.embeddings.initialize().await
        {
            let msg = format!("embedding initialization failed during rebuild: {err}");
            self.update_status(|s| {
                s.state = IndexState::Error;
                s.last_error = Some(msg.clone());
            });
            return Err(msg);
        }

        let expected_meta = build_expected_index_meta(&self.vault_path, &self.embeddings);
        match rebuild_generation_into_store(
            &self.vault_path,
            &self.index,
            &self.embeddings,
            expected_meta,
            &self.config,
            &self.cancel,
        )
        .await
        {
            Ok(_) => {
                self.refresh_counts().await;
                self.update_status(|s| {
                    s.state = self.resting_state();
                    s.pending_jobs = 0;
                    s.last_error = None;
                });
                Ok(self.status_rx_snapshot())
            }
            Err(err) => {
                self.refresh_counts().await;
                self.update_status(|s| {
                    s.state = IndexState::Error;
                    s.last_error = Some(err.clone());
                });
                Err(err)
            }
        }
    }

    fn status_rx_snapshot(&self) -> IndexStatus {
        self.status_tx.borrow().clone()
    }
}

/// Summary returned by [`rebuild_generation_into_store`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RebuildSummary {
    pub generation: u64,
    pub indexed_notes: usize,
    pub indexed_chunks: usize,
}

/// Build a fresh SQLite generation DB for `vault_path`, populate it in
/// incremental batches via `spawn_blocking`, and atomically swap it into
/// `index` via [`IndexHandle::commit_generation`].
///
/// Reused by both [`IndexWorker`] (post-init mismatch + live `POST /index/rebuild`)
/// and the offline `notes index rebuild` CLI fallback.
pub async fn rebuild_generation_into_store(
    vault_path: &Path,
    index: &IndexHandle,
    embeddings: &EmbeddingManager,
    expected_meta: IndexMeta,
    config: &IndexWorkerConfig,
    cancel: &CancellationToken,
) -> Result<RebuildSummary, String> {
    let vault_owned = vault_path.to_path_buf();
    let disk_files = tokio::task::spawn_blocking(move || walk_vault_markdown_files(&vault_owned))
        .await
        .map_err(|e| format!("vault scan task failed: {e}"))?
        .map_err(|e| format!("failed to scan vault markdown files: {e}"))?;

    if cancel.is_cancelled() {
        return Err("index rebuild cancelled".to_string());
    }

    let dim = expected_meta.dim;
    let mut staging = index
        .begin_rebuild_generation(expected_meta)
        .await
        .map_err(|e| format!("failed to begin staging generation: {e}"))?;

    let embeddings_enabled = embeddings.is_enabled();
    let batch_cap = config.upsert_batch_size.max(1);
    let mut batch: Vec<NoteIndexInput> = Vec::with_capacity(batch_cap);

    for entry in &disk_files {
        if cancel.is_cancelled() {
            return Err("index rebuild cancelled".to_string());
        }
        let Ok(content) = tokio::fs::read_to_string(&entry.full_path).await else {
            continue;
        };
        let prepared = prepare_note_for_indexing(&entry.rel_path, &content);
        let chunk_embeddings = match encode_note_chunks(
            embeddings,
            &prepared.normalized_path,
            &prepared.chunk_texts,
            embeddings_enabled,
            config.embed_batch_size,
        )
        .await
        {
            ChunkEncodeOutcome::Ready(vecs) => vecs,
            ChunkEncodeOutcome::SkipNote => continue,
            ChunkEncodeOutcome::ProviderError(msg) => return Err(msg),
        };

        batch.push(build_note_index_input_from_prepared(
            &prepared,
            &content,
            chunk_embeddings.as_deref(),
            dim,
            entry.mtime_ns,
        ));

        if batch.len() >= batch_cap {
            let to_write = std::mem::take(&mut batch);
            staging = write_staging_batch(staging, to_write).await?;
        }
    }

    if !batch.is_empty() {
        staging = write_staging_batch(staging, batch).await?;
    }

    if cancel.is_cancelled() {
        return Err("index rebuild cancelled".to_string());
    }

    let generation = index
        .commit_generation(staging, config.stale_gen_grace)
        .await
        .map_err(|e| format!("failed to commit rebuilt generation: {e}"))?;

    let (indexed_notes, indexed_chunks) = index
        .counts()
        .await
        .map_err(|e| format!("failed to read rebuilt index counts: {e}"))?;

    Ok(RebuildSummary {
        generation,
        indexed_notes,
        indexed_chunks,
    })
}

async fn write_staging_batch(
    mut staging: StagingGeneration,
    notes: Vec<NoteIndexInput>,
) -> Result<StagingGeneration, String> {
    tokio::task::spawn_blocking(move || -> Result<StagingGeneration, IndexError> {
        for note in &notes {
            staging.upsert_note(note)?;
        }
        Ok(staging)
    })
    .await
    .map_err(|e| format!("staging upsert task failed: {e}"))?
    .map_err(|e| format!("failed to write note to staging generation: {e}"))
}

enum ChunkEncodeOutcome {
    Ready(Option<Vec<Vec<f32>>>),
    SkipNote,
    ProviderError(String),
}

async fn encode_note_chunks(
    embeddings: &EmbeddingManager,
    normalized_path: &str,
    chunk_texts: &[String],
    embeddings_enabled: bool,
    embed_batch_size: usize,
) -> ChunkEncodeOutcome {
    if !embeddings_enabled {
        return ChunkEncodeOutcome::Ready(None);
    }
    if chunk_texts.is_empty() {
        return ChunkEncodeOutcome::Ready(Some(Vec::new()));
    }
    let batch_size = embed_batch_size.max(1);
    let mut out = Vec::with_capacity(chunk_texts.len());
    for chunk_batch in chunk_texts.chunks(batch_size) {
        let refs: Vec<&str> = chunk_batch.iter().map(String::as_str).collect();
        match embeddings.encode_documents(&refs).await {
            Ok(vecs) => out.extend(vecs),
            Err(err) => {
                let msg = format!("chunk embedding failed for `{normalized_path}`: {err}");
                tracing::warn!("{msg}");
                return ChunkEncodeOutcome::ProviderError(msg);
            }
        }
    }
    if out.len() != chunk_texts.len() {
        tracing::warn!(
            path = %normalized_path,
            expected = chunk_texts.len(),
            actual = out.len(),
            "Embedding provider returned mismatched chunk vector count; skipping note"
        );
        return ChunkEncodeOutcome::SkipNote;
    }
    ChunkEncodeOutcome::Ready(Some(out))
}

/// Vault markdown file entry discovered during startup reconciliation or rebuild.
#[derive(Debug, Clone)]
pub(crate) struct VaultMarkdownFile {
    pub rel_path: String,
    pub full_path: PathBuf,
    pub mtime_ns: i64,
    pub size_bytes: u64,
}

/// Whether any component inside a **vault-relative** path starts with `.`
/// (e.g. `.obsidian/`, `.git/`, `.trash/`, `.hidden.md`).
///
/// Ancestor directories above the vault root are never inspected, so vaults
/// rooted under dot-prefixed temp or config paths work cleanly.
pub(crate) fn has_hidden_relative_component(rel_path: &Path) -> bool {
    rel_path.components().any(|component| {
        matches!(
            component,
            Component::Normal(name) if name.to_string_lossy().starts_with('.')
        )
    })
}

/// Walk all non-hidden `.md` files under `vault_path`, collecting relative
/// paths and `(mtime_ns, size_bytes)` metadata.
pub(crate) fn walk_vault_markdown_files(
    vault_path: &Path,
) -> Result<Vec<VaultMarkdownFile>, std::io::Error> {
    let mut out = Vec::new();
    if !vault_path.exists() {
        return Ok(out);
    }
    walk_dir_recursive(vault_path, vault_path, &mut out)?;
    out.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    Ok(out)
}

fn walk_dir_recursive(
    vault_root: &Path,
    dir: &Path,
    out: &mut Vec<VaultMarkdownFile>,
) -> Result<(), std::io::Error> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let file_name = entry.file_name();
        let file_name_str = file_name.to_string_lossy();

        // Skip dot-prefixed entries relative to the vault (never inspecting ancestors above vault_root).
        if file_name_str.starts_with('.') {
            continue;
        }

        let file_type = entry.file_type()?;
        if file_type.is_dir() {
            walk_dir_recursive(vault_root, &path, out)?;
        } else if file_type.is_file() && file_name_str.ends_with(".md") {
            let rel = path.strip_prefix(vault_root).unwrap_or(&path);
            if has_hidden_relative_component(rel) {
                continue;
            }
            let rel_path = normalize_vault_path(&rel.to_string_lossy());
            let (mtime_ns, size_bytes) = match entry.metadata() {
                Ok(meta) => {
                    let mtime_ns = meta
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                        .map(|d| d.as_nanos() as i64)
                        .unwrap_or(0);
                    (mtime_ns, meta.len())
                }
                Err(_) => (0, 0),
            };
            out.push(VaultMarkdownFile {
                rel_path,
                full_path: path,
                mtime_ns,
                size_bytes,
            });
        }
    }
    Ok(())
}

async fn read_mtime_ns(path: &Path) -> i64 {
    tokio::fs::metadata(path)
        .await
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos() as i64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embeddings::provider::{EmbeddingError, EmbeddingProvider};
    use crate::index::store::IndexStore;
    use async_trait::async_trait;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    /// Deterministic mock provider whose `dim()` / `model_fingerprint()` can
    /// optionally change during `initialize()` (simulating post-init custom
    /// ONNX model resolution or in-place weight replacement).
    struct CountingMockProvider {
        pre_dim: usize,
        post_dim: usize,
        post_fp: String,
        initialized: AtomicBool,
        embed_calls: AtomicUsize,
    }

    impl CountingMockProvider {
        fn fixed(dim: usize, fp: &str) -> Self {
            Self {
                pre_dim: dim,
                post_dim: dim,
                post_fp: fp.to_string(),
                initialized: AtomicBool::new(false),
                embed_calls: AtomicUsize::new(0),
            }
        }

        fn shifting_after_init(pre_dim: usize, post_dim: usize, post_fp: &str) -> Self {
            Self {
                pre_dim,
                post_dim,
                post_fp: post_fp.to_string(),
                initialized: AtomicBool::new(false),
                embed_calls: AtomicUsize::new(0),
            }
        }

        fn calls(&self) -> usize {
            self.embed_calls.load(Ordering::SeqCst)
        }
    }

    #[async_trait]
    impl EmbeddingProvider for CountingMockProvider {
        fn provider_id(&self) -> &'static str {
            "mock-worker"
        }
        fn model_id(&self) -> &str {
            "mock-worker-v1"
        }
        fn dim(&self) -> usize {
            if self.initialized.load(Ordering::SeqCst) {
                self.post_dim
            } else {
                self.pre_dim
            }
        }
        fn max_tokens(&self) -> usize {
            512
        }
        fn model_fingerprint(&self) -> Option<String> {
            if self.initialized.load(Ordering::SeqCst) {
                Some(self.post_fp.clone())
            } else {
                None
            }
        }
        async fn initialize(&self) -> Result<(), EmbeddingError> {
            self.initialized.store(true, Ordering::SeqCst);
            Ok(())
        }
        async fn embed_query(&self, _text: &str) -> Result<Vec<f32>, EmbeddingError> {
            let dim = self.dim();
            let mut v = vec![0.0f32; dim];
            v[0] = 1.0;
            Ok(v)
        }
        async fn embed_documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
            self.embed_calls.fetch_add(texts.len(), Ordering::SeqCst);
            let dim = self.dim();
            Ok(texts
                .iter()
                .map(|t| {
                    let mut v = vec![0.05f32; dim];
                    v[t.len() % dim] += 1.0;
                    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                    v.into_iter().map(|x| x / norm).collect()
                })
                .collect())
        }
    }

    #[tokio::test]
    async fn test_warm_startup_reconcile_skips_unchanged_and_prunes_deleted() {
        let dir = tempfile::tempdir().unwrap();
        let vault = dir.path().join("vault");
        let index_dir = dir.path().join("index");
        tokio::fs::create_dir_all(vault.join("plans")).await.unwrap();
        tokio::fs::create_dir_all(vault.join(".obsidian")).await.unwrap();
        tokio::fs::write(vault.join("plans/keep.md"), "# Keep\n\nStable note.\n")
            .await
            .unwrap();
        tokio::fs::write(vault.join("plans/remove.md"), "# Remove\n\nTemporary note.\n")
            .await
            .unwrap();
        tokio::fs::write(vault.join(".obsidian/ignored.md"), "# Ignored\n")
            .await
            .unwrap();

        // Cold startup: indexes both non-hidden notes.
        let p1 = Arc::new(CountingMockProvider::fixed(4, "fp-v1"));
        let emb1 = Arc::new(EmbeddingManager::with_provider(
            &vault,
            Arc::clone(&p1) as Arc<dyn EmbeddingProvider>,
        ));
        emb1.initialize().await.unwrap();
        let meta1 = build_expected_index_meta(&vault, &emb1);
        let store1 = IndexStore::open(&index_dir, &meta1).unwrap();
        let handle1 = IndexHandle::new(store1);
        let guard1 = handle1.lock_indexing().await;
        let worker1 = IndexWorker::spawn(
            vault.clone(),
            handle1.clone(),
            emb1,
            IndexWorkerConfig::default(),
            CancellationToken::new(),
            guard1,
        );
        handle1.wait_for_indexing().await;
        worker1.flush().await;

        assert!(p1.calls() >= 2, "cold startup should embed initial notes");
        let stats1 = handle1.list_note_stats().await.unwrap();
        let paths1: Vec<&str> = stats1.iter().map(|s| s.path.as_str()).collect();
        assert_eq!(paths1, vec!["plans/keep.md", "plans/remove.md"]);
        assert_eq!(worker1.status().state, IndexState::Idle);
        assert_eq!(worker1.status().indexed_notes, 2);
        worker1.shutdown().await;

        // Delete `plans/remove.md` while offline, keep `plans/keep.md` untouched.
        tokio::fs::remove_file(vault.join("plans/remove.md"))
            .await
            .unwrap();

        // Warm restart: must skip `plans/keep.md` with 0 re-embeds and prune `plans/remove.md`.
        let p2 = Arc::new(CountingMockProvider::fixed(4, "fp-v1"));
        let emb2 = Arc::new(EmbeddingManager::with_provider(
            &vault,
            Arc::clone(&p2) as Arc<dyn EmbeddingProvider>,
        ));
        emb2.initialize().await.unwrap();
        let meta2 = build_expected_index_meta(&vault, &emb2);
        let store2 = IndexStore::open(&index_dir, &meta2).unwrap();
        let handle2 = IndexHandle::new(store2);
        let guard2 = handle2.lock_indexing().await;
        let worker2 = IndexWorker::spawn(
            vault.clone(),
            handle2.clone(),
            emb2,
            IndexWorkerConfig::default(),
            CancellationToken::new(),
            guard2,
        );
        handle2.wait_for_indexing().await;
        worker2.flush().await;

        assert_eq!(
            p2.calls(),
            0,
            "warm startup must perform 0 re-embeds for unchanged notes"
        );
        let stats2 = handle2.list_note_stats().await.unwrap();
        let paths2: Vec<&str> = stats2.iter().map(|s| s.path.as_str()).collect();
        assert_eq!(
            paths2,
            vec!["plans/keep.md"],
            "deleted vault files must be pruned from SQLite on startup reconciliation"
        );
        assert_eq!(worker2.status().indexed_notes, 1);
        worker2.shutdown().await;
    }

    #[tokio::test]
    async fn test_post_init_generation_swap_rebuilds_when_dim_or_fingerprint_changes() {
        let dir = tempfile::tempdir().unwrap();
        let vault = dir.path().join("vault");
        let index_dir = dir.path().join("index");
        tokio::fs::create_dir_all(&vault).await.unwrap();
        tokio::fs::write(vault.join("note.md"), "# Note\n\nCustom dim ONNX content.\n")
            .await
            .unwrap();

        // Provider reports dim=4 and fingerprint=None before initialize(), then
        // resolves to dim=8 and fingerprint="sha256:custom8" after initialize().
        let provider = Arc::new(CountingMockProvider::shifting_after_init(
            4,
            8,
            "sha256:custom8",
        ));
        let embeddings = Arc::new(EmbeddingManager::with_provider(
            &vault,
            Arc::clone(&provider) as Arc<dyn EmbeddingProvider>,
        ));

        // Open store BEFORE `embeddings.initialize()`, mirroring `SharedState::new`.
        let pre_meta = build_expected_index_meta(&vault, &embeddings);
        assert_eq!(pre_meta.dim, 4);
        let store = IndexStore::open(&index_dir, &pre_meta).unwrap();
        let initial_gen = store.generation();
        let handle = IndexHandle::new(store);
        assert_eq!(handle.dim(), 4);

        let guard = handle.lock_indexing().await;
        let worker = IndexWorker::spawn(
            vault.clone(),
            handle.clone(),
            embeddings,
            IndexWorkerConfig::default(),
            CancellationToken::new(),
            guard,
        );
        handle.wait_for_indexing().await;
        worker.flush().await;

        assert_eq!(handle.dim(), 8, "IndexHandle dim must update after generation swap");
        let post_meta = handle.meta().await.unwrap();
        assert_eq!(post_meta.dim, 8);
        assert_eq!(post_meta.model_fingerprint, "sha256:custom8");
        assert!(
            post_meta.generation > initial_gen,
            "generation number must advance on post-init swap"
        );
        assert_eq!(worker.status().state, IndexState::Idle);
        assert_eq!(worker.status().indexed_notes, 1);

        worker.shutdown().await;
    }

    #[tokio::test]
    async fn test_graceful_cancellation_completes_under_one_second() {
        let dir = tempfile::tempdir().unwrap();
        let vault = dir.path().join("vault");
        let index_dir = dir.path().join("index");
        tokio::fs::create_dir_all(&vault).await.unwrap();
        tokio::fs::write(vault.join("a.md"), "# A\n\nBody.\n")
            .await
            .unwrap();

        let embeddings = Arc::new(EmbeddingManager::disabled(&vault));
        let meta = build_expected_index_meta(&vault, &embeddings);
        let store = IndexStore::open(&index_dir, &meta).unwrap();
        let handle = IndexHandle::new(store);
        let guard = handle.lock_indexing().await;
        let cancel = CancellationToken::new();

        let worker = IndexWorker::spawn(
            vault.clone(),
            handle.clone(),
            embeddings,
            IndexWorkerConfig::default(),
            cancel.clone(),
            guard,
        );
        handle.wait_for_indexing().await;

        // Enqueue a pending job so the debounce timer is armed, then cancel immediately.
        worker.enqueue_upsert("a.md");
        let start = std::time::Instant::now();
        worker.shutdown().await;
        let elapsed = start.elapsed();

        assert!(
            elapsed < Duration::from_secs(1),
            "graceful CancellationToken shutdown took {:?}, expected <1s",
            elapsed
        );
    }

    #[tokio::test]
    async fn test_coalescing_queue_batches_rapid_bursts_and_supports_rebuild() {
        let dir = tempfile::tempdir().unwrap();
        let vault = dir.path().join("vault");
        let index_dir = dir.path().join("index");
        tokio::fs::create_dir_all(&vault).await.unwrap();

        let provider = Arc::new(CountingMockProvider::fixed(4, "fp-burst"));
        let embeddings = Arc::new(EmbeddingManager::with_provider(
            &vault,
            Arc::clone(&provider) as Arc<dyn EmbeddingProvider>,
        ));
        embeddings.initialize().await.unwrap();
        let meta = build_expected_index_meta(&vault, &embeddings);
        let store = IndexStore::open(&index_dir, &meta).unwrap();
        let initial_gen = store.generation();
        let handle = IndexHandle::new(store);
        let guard = handle.lock_indexing().await;

        let worker = IndexWorker::spawn(
            vault.clone(),
            handle.clone(),
            embeddings,
            IndexWorkerConfig {
                debounce_window: Duration::from_millis(80),
                ..IndexWorkerConfig::default()
            },
            CancellationToken::new(),
            guard,
        );
        handle.wait_for_indexing().await;

        // Rapid burst of 5 edits to the same note must coalesce into 1 embed.
        tokio::fs::write(vault.join("burst.md"), "# Burst\n\nFinal text.\n")
            .await
            .unwrap();
        for _ in 0..5 {
            worker.enqueue_upsert("burst.md");
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(provider.calls(), 1, "rapid burst on same path must coalesce");
        assert_eq!(worker.status().indexed_notes, 1);

        // Full rebuild advances generation atomically.
        let rebuilt = worker.rebuild().await.unwrap();
        assert_eq!(rebuilt.state, IndexState::Idle);
        assert_eq!(rebuilt.indexed_notes, 1);
        assert!(handle.meta().await.unwrap().generation > initial_gen);

        worker.shutdown().await;
    }
}
