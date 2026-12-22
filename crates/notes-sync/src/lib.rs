use rmcp::{
    ServiceExt,
    handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::*,
    tool, tool_handler, tool_router,
    transport::stdio,
};
use schemars::JsonSchema;
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::RwLock;
use tokio_util::sync::CancellationToken;

use rmcp::transport::streamable_http_server::{
    StreamableHttpService, session::local::LocalSessionManager,
};

pub mod cli;
pub mod config;
mod embeddings;
mod graph;
pub mod index;
mod tools;
mod watcher;

// `sections`/`storage` moved to the `notes-core` crate (autonomy#69); these
// re-exports keep every existing `crate::sections::...`/`crate::storage::...`
// path in `tools/*.rs` resolving unchanged.
use notes_core::sections;
use notes_core::storage;

pub use config::{Config, DEFAULT_EXCLUDED_FOLDERS, EmbeddingConfig, EmbeddingProviderKind, SearchConfig};
use embeddings::EmbeddingManager;
use graph::GraphIndex;
use index::{
    IndexHandle, IndexStatus, IndexStore, IndexWorker, IndexWorkerConfig, IndexWorkerHandle,
    WorkerOwnershipLock, build_expected_index_meta, vault_index_dir,
};
use storage::FileStorage;
use watcher::VaultWatcher;

/// Parameters for the GetNoteInfo tool
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GetNoteInfoParams {
    /// Note reference - supports: "memory:Note Name", "memory:knowledge/Note Name", "knowledge/Note Name", "[[Note Name]]"
    pub note: String,
}

/// Parameters for the UpdateFrontmatter tool
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UpdateFrontmatterParams {
    /// Note reference - supports wiki-links ([[Note]]), memory URIs (memory:knowledge/Note), or plain names
    pub note: String,
    /// Frontmatter fields to update
    pub updates: std::collections::HashMap<String, serde_json::Value>,
    /// Content hash from ReadNote - required to verify note hasn't changed
    pub content_hash: String,
}

/// Parameters for the Search tool
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SearchParams {
    /// The search query - what information are you looking for? Supports wiki-links: [[Note]] searches using that note's content. Multiple notes: [[TypeScript]] [[Projects]] finds notes similar to BOTH. Mixed: 'type safety in [[TypeScript]]' combines note content with text. Wiki-links enable graph boosting (connected notes rank higher).
    pub query: String,
    /// Maximum number of results (default 10, max 50).
    #[serde(default)]
    pub limit: Option<usize>,
    /// Opt-in vault folders to include despite default exclusions (`archive/`, `private/`), e.g. `["archive/"]` or `["private/"]`.
    #[serde(default)]
    pub include_folders: Vec<String>,
    /// Optional vault-relative path prefix filter, e.g. `"plans/"`.
    #[serde(default)]
    pub path_prefix: Option<String>,
    /// Show detailed score breakdown (semantic, graph proximity, boost calculation). Useful for understanding how results are ranked.
    #[serde(default)]
    pub debug: bool,
}

/// Parameters for the Recommend tool
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RecommendParams {
    /// Free text describing the current focus. [[wiki-links]] in it are used as seeds too.
    #[serde(default)]
    pub query: String,
    /// Optional additional free-form context text (combined with `query` for OR-mode FTS5 and semantic similarity).
    #[serde(default)]
    pub context_text: Option<String>,
    /// Seed notes or sections for graph proximity: relative paths (`projects/X.md`), section refs (`projects/X.md#2.1`), or note names. Seeds are never returned.
    #[serde(default)]
    pub seeds: Vec<String>,
    /// Notes to leave out of the results: relative paths or note names (e.g. notes already open).
    #[serde(default)]
    pub exclude: Vec<String>,
    /// Already-expanded section addresses on partially-mounted notes to exclude, e.g. `["plans/big.md#1.1", "plans/big.md#preamble"]`.
    #[serde(default)]
    pub exclude_sections: Vec<String>,
    /// Maximum number of results (default 5, max 20).
    #[serde(default)]
    pub limit: Option<usize>,
    /// Opt-in vault folders to include despite default exclusions (`archive/`, `private/`).
    #[serde(default)]
    pub include_folders: Vec<String>,
    /// Minimum calibrated confidence threshold in `[0.0, 1.0]` (default `0.55`, or `0.35` for empty-query seed-only calls).
    #[serde(default)]
    pub min_score: Option<f32>,
    /// Include per-signal breakdown (`signals`) in each returned hit.
    #[serde(default)]
    pub debug: bool,
}

/// Parameters for the ReadNote tool
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReadNoteParams {
    /// Note reference - supports wiki-links ([[Note]]), memory URIs (memory:knowledge/Note), or plain names
    pub note: String,
    /// Optional section path (from the outline tool's `path` field) to read just
    /// one section instead of the whole note, e.g. "Daily Log > 2026-W26-4".
    /// content_hash then scopes to that section only.
    #[serde(default)]
    pub section: Option<String>,
}

/// Parameters for the Outline tool
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OutlineParams {
    /// Note reference - supports wiki-links ([[Note]]), memory URIs (memory:knowledge/Note), or plain names
    pub note: String,
}

/// Parameters for the WriteNote tool
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WriteNoteParams {
    /// Note reference - supports wiki-links ([[Note]]), memory URIs (memory:knowledge/Note), or plain names
    pub note: String,
    /// The content to write. For a whole-note write, the entire note
    /// content. When `section` is set: a create (content_hash omitted)
    /// takes body-only content and the heading line is synthesized
    /// automatically; an edit (content_hash set) takes the section's full
    /// replacement text, including its own heading line.
    pub content: String,
    /// Content hash from ReadNote/Outline. Omit to create a new note or a
    /// new section; required to overwrite an existing note or edit an
    /// existing section.
    pub content_hash: Option<String>,
    /// Optional section path (from the Outline tool's `path` field) to
    /// scope the write to one section instead of the whole note - creating
    /// it (and any missing ancestor headings) when content_hash is omitted,
    /// or overwriting it in place when content_hash is set.
    #[serde(default)]
    pub section: Option<String>,
}

/// A single find-and-replace operation for the ReplaceInNote tool
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReplaceOperation {
    /// Text to search for - must match exactly and appear only once
    #[serde(rename = "oldText")]
    pub old_text: String,
    /// Text to replace with
    #[serde(rename = "newText")]
    pub new_text: String,
}

/// Parameters for the ReplaceInNote tool
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReplaceInNoteParams {
    /// Note reference - supports wiki-links ([[Note]]), memory URIs (memory:knowledge/Note), or plain names
    pub note: String,
    /// Array of edit operations. Each oldText must identify exactly one
    /// possible match (overlapping occurrences all count) within the note,
    /// or within the selected section when `section` is set. The whole
    /// batch is validated before anything is written.
    pub edits: Vec<ReplaceOperation>,
    /// Preview changes without applying them (default: false)
    #[serde(default, rename = "dryRun")]
    pub dry_run: bool,
    /// Optional section path (from the Outline tool's `path` field) to scope
    /// matching to one section instead of the whole note. Each oldText must
    /// be unique inside that section; identical text elsewhere is
    /// irrelevant. Missing or ambiguous paths are refused without writing.
    #[serde(default)]
    pub section: Option<String>,
}

/// Parameters for the DeleteNote tool
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DeleteNoteParams {
    /// Note reference - supports wiki-links ([[Note]]), memory URIs (memory:knowledge/Note), or plain names
    pub note: String,
}

/// Parameters for the Backlinks tool
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BacklinksParams {
    /// Note reference - supports wiki-links ([[Note]]), memory URIs (memory:knowledge/Note), or plain names
    pub note: String,
}

/// Parameters for the MoveNote tool
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MoveNoteParams {
    /// Source note reference
    pub from: String,
    /// Destination note reference
    pub to: String,
}

/// Controls whether a [`SharedState`] instance owns background SQLite indexing
/// or delegates indexing to an external daemon (e.g., `NotesSync.app`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IndexOwnership {
    /// Spawn an in-process [`IndexWorker`], hold `<index_dir>/worker.lock` when
    /// available, and allow inline population if the store is empty.
    #[default]
    Owned,
    /// Read-only index consumer: do NOT spawn [`IndexWorker`], do NOT hold
    /// `worker.lock`, and do NOT trigger inline `ensure_store_populated`.
    /// `VaultWatcher` still runs to keep the lightweight `GraphIndex` live.
    ExternalDaemon,
}

/// Shared state that can be reused across multiple HTTP sessions.
/// Pre-initialized once, then passed to each session's MemoryServer.
#[derive(Clone)]
pub struct SharedState {
    config: Arc<Config>,
    graph: Arc<RwLock<GraphIndex>>,
    embeddings: Arc<EmbeddingManager>,
    index: IndexHandle,
    index_ownership: IndexOwnership,
    index_worker: Option<IndexWorkerHandle>,
    #[expect(dead_code, reason = "kept alive to hold <index_dir>/worker.lock while owned")]
    worker_lock: Option<Arc<WorkerOwnershipLock>>,
    storage: Arc<FileStorage>,
    /// File watcher handle - kept alive for the lifetime of the shared state.
    #[expect(dead_code, reason = "kept alive to retain the active notify file watcher")]
    watcher: Option<Arc<VaultWatcher>>,
}

/// Resolve the default per-vault SQLite index directory under XDG state (or
/// `<NOTES_CONFIG_DIR>/state`), falling back inside `.obsidian/index-v2` if
/// XDG resolution fails.
pub fn resolve_default_vault_index_dir(vault_path: &Path) -> PathBuf {
    match config::resolve_state_dir() {
        Ok(state_dir) => vault_index_dir(&state_dir, vault_path),
        Err(_) => vault_path.join(".obsidian").join("index-v2"),
    }
}

fn resolve_backups_dir_for_index_dir(index_dir: &Path) -> PathBuf {
    if let Some(parent) = index_dir.parent() {
        if parent.file_name().and_then(|n| n.to_str()) == Some("indexes")
            && let Some(state_root) = parent.parent()
        {
            return state_root.join("backups");
        }
        return parent.join("backups");
    }
    index_dir.join("backups")
}

fn open_vault_index_store_in(
    index_dir: &Path,
    vault_path: &Path,
    embeddings: &EmbeddingManager,
    ownership: IndexOwnership,
) -> Result<IndexStore, index::IndexError> {
    if ownership == IndexOwnership::Owned {
        // Archive legacy `<vault>/.obsidian/.embeddings-cache.json` (rename, never delete)
        // before opening the SQLite store or initializing embeddings.
        // ExternalDaemon skips archival and leaves vault housekeeping to the owning daemon.
        let backups_dir = resolve_backups_dir_for_index_dir(index_dir);
        match index::archive_legacy_json_cache(vault_path, &backups_dir) {
            Ok(archived) if !archived.is_empty() => {
                tracing::info!(
                    count = archived.len(),
                    backups_dir = %backups_dir.display(),
                    "Archived legacy JSON embedding cache(s)"
                );
            }
            Ok(_) => {}
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    backups_dir = %backups_dir.display(),
                    "Failed to archive legacy JSON embedding cache; continuing startup"
                );
            }
        }
    }

    let meta = build_expected_index_meta(vault_path, embeddings);
    if ownership == IndexOwnership::ExternalDaemon
        || embeddings.provider().model_fingerprint().is_none()
    {
        // ExternalDaemon is a read-only consumer and must NEVER clobber `<index_dir>/current`
        // with a mismatched provider/dim generation (e.g. `NOTES_EMBED_PROVIDER=disabled`).
        // Likewise, when an Owned provider is not yet initialized (lazy ONNX/Candle),
        // reuse any structurally valid active v2 generation intact until `IndexWorker`
        // performs the authoritative post-init compatibility check.
        IndexStore::open_existing_or_create(index_dir, &meta)
    } else {
        IndexStore::open(index_dir, &meta)
    }
}

impl SharedState {
    /// Initialize shared state (async, call once before starting HTTP server).
    pub async fn new(config: Config) -> Result<Self, Box<dyn std::error::Error>> {
        Self::new_with_cancel(config, CancellationToken::new()).await
    }

    /// Initialize shared state with a caller-owned [`CancellationToken`] for
    /// coordinated shutdown (used by `NotesSync.app`'s `DaemonHost`).
    pub async fn new_with_cancel(
        config: Config,
        cancel: CancellationToken,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let index_dir = resolve_default_vault_index_dir(&config.vault_path);
        Self::new_with_index_dir_and_cancel(config, index_dir, cancel).await
    }

    /// Initialize shared state with an explicit SQLite `index_dir` (hermetic
    /// constructor for tests so `cargo test` never writes into host XDG state).
    pub async fn new_with_index_dir(
        config: Config,
        index_dir: PathBuf,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::new_with_index_dir_and_cancel(config, index_dir, CancellationToken::new()).await
    }

    /// Initialize shared state with an explicit `index_dir` and [`CancellationToken`].
    pub async fn new_with_index_dir_and_cancel(
        config: Config,
        index_dir: PathBuf,
        cancel: CancellationToken,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::new_with_index_dir_cancel_and_ownership(
            config,
            index_dir,
            cancel,
            IndexOwnership::Owned,
            None,
        )
        .await
    }

    /// Initialize shared state using the default vault index dir with explicit
    /// [`IndexOwnership`] and optional pre-acquired [`WorkerOwnershipLock`].
    pub async fn new_with_ownership(
        config: Config,
        ownership: IndexOwnership,
        worker_lock: Option<WorkerOwnershipLock>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let index_dir = resolve_default_vault_index_dir(&config.vault_path);
        Self::new_with_index_dir_cancel_and_ownership(
            config,
            index_dir,
            CancellationToken::new(),
            ownership,
            worker_lock,
        )
        .await
    }

    /// Initialize shared state with an explicit `index_dir`, [`CancellationToken`],
    /// [`IndexOwnership`], and optional pre-acquired [`WorkerOwnershipLock`].
    pub async fn new_with_index_dir_cancel_and_ownership(
        config: Config,
        index_dir: PathBuf,
        cancel: CancellationToken,
        ownership: IndexOwnership,
        preacquired_lock: Option<WorkerOwnershipLock>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        // Initialize graph index by scanning the vault
        let mut graph = GraphIndex::new();
        graph.initialize(&config.vault_path).await?;

        let graph = Arc::new(RwLock::new(graph));

        // Create embedding manager from config (respecting `embeddings.provider = disabled`
        // and falling back to Candle if `local-onnx` weights are absent).
        let embeddings = Arc::new(EmbeddingManager::from_config(
            &config.vault_path,
            &config.embeddings,
        ));

        // Open per-vault SQLite v2 index store (`0700`/`0600`) off the async
        // worker thread (`flock` + WAL DDL).
        let index_dir_for_open = index_dir.clone();
        let vault_for_open = config.vault_path.clone();
        let embeddings_for_open = Arc::clone(&embeddings);
        let opened_store = tokio::task::spawn_blocking(move || {
            open_vault_index_store_in(
                &index_dir_for_open,
                &vault_for_open,
                &embeddings_for_open,
                ownership,
            )
        })
        .await??;
        let index = IndexHandle::new(opened_store);

        let (index_worker, worker_lock) = match ownership {
            IndexOwnership::Owned => {
                // Acquire `<index_dir>/worker.lock` non-blockingly if caller did not
                // already acquire it. If another process holds it (rare boot race),
                // warn and STILL run `Owned` so primary daemons (`NotesSync.app`)
                // never silently lose their indexer.
                let lock = match preacquired_lock {
                    Some(lock) => Some(Arc::new(lock)),
                    None => {
                        let dir_for_lock = index_dir.clone();
                        match tokio::task::spawn_blocking(move || {
                            WorkerOwnershipLock::try_acquire(&dir_for_lock)
                        })
                        .await
                        {
                            Ok(Ok(Some(lock))) => Some(Arc::new(lock)),
                            Ok(Ok(None)) => {
                                tracing::warn!(
                                    index_dir = %index_dir.display(),
                                    "worker.lock is already held by another process; continuing as Owned indexer"
                                );
                                None
                            }
                            Ok(Err(err)) => {
                                tracing::warn!(
                                    index_dir = %index_dir.display(),
                                    error = %err,
                                    "Failed to acquire worker.lock; continuing as Owned indexer"
                                );
                                None
                            }
                            Err(err) => {
                                tracing::warn!(
                                    index_dir = %index_dir.display(),
                                    error = %err,
                                    "worker.lock task panicked; continuing as Owned indexer"
                                );
                                None
                            }
                        }
                    }
                };

                // Claim the single-flight indexing lock BEFORE spawning `IndexWorker` so
                // any concurrent `search`/`recommend` arriving right after startup never
                // launches a duplicate initial pass.
                let startup_guard = index.lock_indexing().await;
                let worker_config = IndexWorkerConfig {
                    embed_batch_size: config.embeddings.batch_size.max(1),
                    ..IndexWorkerConfig::default()
                };
                let worker = IndexWorker::spawn(
                    config.vault_path.clone(),
                    index.clone(),
                    Arc::clone(&embeddings),
                    worker_config,
                    cancel,
                    startup_guard,
                );
                (Some(worker), lock)
            }
            IndexOwnership::ExternalDaemon => {
                // Read-only consumer: do not hold `worker.lock`, do not spawn
                // `IndexWorker`, and do not eagerly initialize ONNX embeddings.
                drop(preacquired_lock);
                (None, None)
            }
        };

        // Create storage backend
        let storage = Arc::new(FileStorage::new(config.vault_path.clone()));

        // Start file watcher to keep graph index (and, when Owned, background
        // search index) up to date on external filesystem edits.
        let watcher = match VaultWatcher::start(
            config.vault_path.clone(),
            graph.clone(),
            index_worker.clone(),
        ) {
            Ok(w) => {
                tracing::info!("File watcher started successfully");
                Some(Arc::new(w))
            }
            Err(e) => {
                tracing::warn!(
                    "Failed to start file watcher: {}. Graph index will not auto-update.",
                    e
                );
                None
            }
        };

        Ok(Self {
            config: Arc::new(config),
            graph,
            embeddings,
            index,
            index_ownership: ownership,
            index_worker,
            worker_lock,
            storage,
            watcher,
        })
    }

    /// Access the underlying [`IndexHandle`].
    pub fn index_handle(&self) -> &IndexHandle {
        &self.index
    }

    /// Current [`IndexOwnership`] mode for this shared state.
    pub fn index_ownership(&self) -> IndexOwnership {
        self.index_ownership
    }

    /// Access the background [`IndexWorkerHandle`] when running in [`IndexOwnership::Owned`] mode.
    pub fn index_worker(&self) -> Option<&IndexWorkerHandle> {
        self.index_worker.as_ref()
    }

    /// Subscribe to live [`IndexStatus`] updates from the background worker.
    pub fn index_status_rx(&self) -> Option<tokio::sync::watch::Receiver<IndexStatus>> {
        self.index_worker.as_ref().map(|w| w.status_rx())
    }

    /// Read the current [`IndexStatus`] snapshot.
    pub fn index_status(&self) -> Option<IndexStatus> {
        self.index_worker.as_ref().map(|w| w.status())
    }

    /// Gracefully shut down the background [`IndexWorker`], finishing any active
    /// SQLite batch commit and checkpointing WAL.
    pub async fn shutdown(&self) {
        if let Some(worker) = &self.index_worker {
            worker.shutdown().await;
        }
    }
}

/// The main MCP server state, holding configuration and shared resources.
#[derive(Clone)]
pub struct MemoryServer {
    /// Shared state (graph, embeddings, storage, config) - same across all sessions
    shared: SharedState,
    tool_router: ToolRouter<Self>,
}

#[tool_router]
impl MemoryServer {
    /// Create a new server for stdio transport (single client).
    pub async fn new(config: Config) -> Result<Self, Box<dyn std::error::Error>> {
        let shared = SharedState::new(config).await?;
        Ok(Self::from_shared(shared))
    }

    /// Create a new server backed by an explicit SQLite `index_dir` (hermetic
    /// constructor for tests).
    pub async fn new_with_index_dir(
        config: Config,
        index_dir: PathBuf,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let shared = SharedState::new_with_index_dir(config, index_dir).await?;
        Ok(Self::from_shared(shared))
    }

    /// Create a server from pre-initialized shared state (sync, for HTTP factory).
    pub fn from_shared(shared: SharedState) -> Self {
        Self {
            shared,
            tool_router: Self::tool_router(),
        }
    }

    // Accessor methods for shared state fields
    fn config(&self) -> &Config {
        &self.shared.config
    }

    fn graph(&self) -> &Arc<RwLock<GraphIndex>> {
        &self.shared.graph
    }

    fn embeddings(&self) -> &Arc<EmbeddingManager> {
        &self.shared.embeddings
    }

    fn index(&self) -> &IndexHandle {
        &self.shared.index
    }

    fn index_worker(&self) -> Option<&IndexWorkerHandle> {
        self.shared.index_worker.as_ref()
    }

    fn allow_inline_populate(&self) -> bool {
        matches!(self.shared.index_ownership, IndexOwnership::Owned)
    }

    fn storage(&self) -> &FileStorage {
        &self.shared.storage
    }

    /// Synchronously update `GraphIndex` (including two-tier `GraphSnapshot`)
    /// from disk after a mutating tool succeeds, then push an immediate upsert
    /// hint to [`IndexWorkerHandle`] so the edit becomes searchable in `<1s`.
    async fn sync_graph_and_enqueue_upsert(&self, rel_path: &str) {
        let normalized = tools::common::normalize_vault_path(rel_path);
        if normalized.is_empty() {
            return;
        }
        let full_path = self.config().vault_path.join(&normalized);
        match tokio::fs::read_to_string(&full_path).await {
            Ok(content) => {
                let note_name = Path::new(&normalized)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or_default()
                    .to_string();
                let mut graph = self.graph().write().await;
                graph.update_note_content(&note_name, PathBuf::from(&normalized), &content);
            }
            Err(err) => {
                tracing::warn!(
                    path = %normalized,
                    error = %err,
                    "Failed to read note for synchronous GraphIndex update"
                );
            }
        }
        if let Some(worker) = self.index_worker() {
            worker.enqueue_upsert(normalized);
        }
    }

    #[tool(
        description = "Get metadata and graph connections for a note. Returns frontmatter, file paths, and links/backlinks. Use ReadNote tool to get content."
    )]
    async fn get_note_info(
        &self,
        params: Parameters<GetNoteInfoParams>,
    ) -> Result<CallToolResult, ErrorData> {
        let graph = self.graph().read().await;
        tools::get_note_info::execute(
            &self.config().vault_path,
            &self.config().vault_name,
            &graph,
            &params.0.note,
        )
        .await
    }

    #[tool(
        description = "Update frontmatter metadata in a note. Requires content_hash from ReadNote. Returns JSON with new content_hash."
    )]
    async fn update_frontmatter(
        &self,
        params: Parameters<UpdateFrontmatterParams>,
    ) -> Result<CallToolResult, ErrorData> {
        let (uri, exists) = {
            let graph = self.graph().read().await;
            tools::common::resolve_note_uri(self.storage(), &graph, &params.0.note)
                .await
                .map_err(|e| {
                    ErrorData::internal_error(format!("Failed to resolve note: {}", e), None)
                })?
        };
        let result = tools::update_frontmatter::execute_resolved(
            self.storage(),
            &params.0.note,
            uri,
            exists,
            params.0.updates,
            &params.0.content_hash,
        )
        .await?;
        if let Some(rel_path) = extract_json_path(&result) {
            self.sync_graph_and_enqueue_upsert(&rel_path).await;
        }
        Ok(result)
    }

    #[tool(
        description = "Search for relevant note sections using hybrid FTS5 lexical BM25, semantic embeddings, and auto-seeded two-tier Personalized PageRank. Returns dual-payload v2 structuredContent (schema_version: 2 with exact loadable section addresses) and concise Markdown. Excludes archive/ and private/ by default unless opted in via include_folders. Supports [[Note Name]] and [[Note#Heading]] wiki-link seeds."
    )]
    async fn search(&self, params: Parameters<SearchParams>) -> Result<CallToolResult, ErrorData> {
        // Clone immutable Arc<GraphSnapshot> under read lock, then drop lock
        // immediately before any SQLite, embedding, or PPR work.
        let snapshot = {
            let graph = self.graph().read().await;
            graph.snapshot()
        };
        tools::search::execute(
            &self.config().vault_path,
            snapshot,
            self.index(),
            self.embeddings(),
            &self.config().search,
            &params.0,
            self.allow_inline_populate(),
        )
        .await
    }

    #[tool(
        description = "Recommend related note sections for an agent's current focus using hybrid FTS5 (OR-mode), semantic embeddings, and two-tier Personalized PageRank with calibrated Noisy-OR confidence (default min_score 0.55). Returns v2 structured content (schema_version: 2); seeds, excluded notes/sections, and archive/ + private/ (unless opted in via include_folders) are never returned."
    )]
    async fn recommend(
        &self,
        params: Parameters<RecommendParams>,
    ) -> Result<CallToolResult, ErrorData> {
        // Clone immutable Arc<GraphSnapshot> under read lock, then drop lock
        // immediately before any SQLite, embedding, or PPR work.
        let snapshot = {
            let graph = self.graph().read().await;
            graph.snapshot()
        };
        tools::search::recommend(
            &self.config().vault_path,
            snapshot,
            self.index(),
            self.embeddings(),
            &self.config().search,
            &params.0,
            self.allow_inline_populate(),
        )
        .await
    }

    #[tool(
        description = "Read the complete contents of a note. Returns JSON with content and content_hash. Content includes line numbers (cat -n format: right-aligned number + tab). content_hash is computed on raw content — pass it through to WriteNote unchanged."
    )]
    async fn read_note(
        &self,
        params: Parameters<ReadNoteParams>,
    ) -> Result<CallToolResult, ErrorData> {
        let graph = self.graph().read().await;
        tools::read_note::execute_scoped(
            self.storage(),
            &graph,
            &params.0.note,
            params.0.section.as_deref(),
        )
        .await
    }

    #[tool(
        description = "Discover a note's addressable sections (frontmatter, preamble, and heading-delimited sections) for section-scoped reads and writes on oversized notes. This is a fallback for oversized notes, not the primary editing path — prefer small, heavily-linked notes where possible. Returns a flat list of sections, each with a `path` — the literal string to pass as the `section` param of ReadNote or WriteNote."
    )]
    async fn outline(
        &self,
        params: Parameters<OutlineParams>,
    ) -> Result<CallToolResult, ErrorData> {
        let graph = self.graph().read().await;
        tools::outline::execute(self.storage(), &graph, &params.0.note).await
    }

    #[tool(
        description = "Create a new note or overwrite an existing note. For existing notes, include content_hash from ReadNote. Returns JSON with new content_hash for chained writes. Optionally pass `section` (a path from the Outline tool) to scope the write to one section: omit content_hash to create it (and any missing ancestor headings, synthesized automatically) with body-only content, or set content_hash to overwrite an existing section in place with its full replacement text including the heading line."
    )]
    async fn write_note(
        &self,
        params: Parameters<WriteNoteParams>,
    ) -> Result<CallToolResult, ErrorData> {
        let (uri, exists) = {
            let graph = self.graph().read().await;
            tools::common::resolve_note_uri(self.storage(), &graph, &params.0.note)
                .await
                .map_err(|e| {
                    ErrorData::internal_error(format!("Failed to resolve note: {}", e), None)
                })?
        };
        let result = tools::write_note::execute_scoped_resolved(
            &self.config().vault_path,
            self.storage(),
            &params.0.note,
            uri,
            exists,
            &params.0.content,
            params.0.content_hash.as_deref(),
            params.0.section.as_deref(),
        )
        .await?;
        if let Some(rel_path) = extract_json_path(&result) {
            self.sync_graph_and_enqueue_upsert(&rel_path).await;
        }
        Ok(result)
    }

    #[tool(
        description = "Make surgical text replacements in a note. Each edit specifies oldText (must identify exactly one possible match in the scope) and newText. No content hash needed: the note is read fresh for this operation and the batch is fully validated before anything is written. Pass the optional `section` (a path from the Outline tool) to scope matching to that section only - identical text elsewhere is irrelevant, and missing or ambiguous paths are refused without writing. Edits apply progressively within a batch (later edits see earlier output). Returns JSON with the new content_hash of the replaced scope: the whole note when unscoped, the modified section when scoped."
    )]
    async fn replace_in_note(
        &self,
        params: Parameters<ReplaceInNoteParams>,
    ) -> Result<CallToolResult, ErrorData> {
        let edits: Vec<tools::replace_in_note::Edit> = params
            .0
            .edits
            .into_iter()
            .map(|e| tools::replace_in_note::Edit {
                old_text: e.old_text,
                new_text: e.new_text,
            })
            .collect();
        let dry_run = params.0.dry_run;

        let (uri, exists) = {
            let graph = self.graph().read().await;
            tools::common::resolve_note_uri(self.storage(), &graph, &params.0.note)
                .await
                .map_err(|e| {
                    ErrorData::internal_error(format!("Failed to resolve note: {}", e), None)
                })?
        };
        let result = tools::replace_in_note::execute_resolved(
            &self.config().vault_path,
            self.storage(),
            &params.0.note,
            uri,
            exists,
            edits,
            params.0.section.as_deref(),
            dry_run,
        )
        .await?;
        // Dry runs preview edits without writing to disk: skip graph and index updates.
        if !dry_run && let Some(rel_path) = extract_json_path(&result) {
            self.sync_graph_and_enqueue_upsert(&rel_path).await;
        }
        Ok(result)
    }

    #[tool(
        description = "Permanently delete a note from the vault. Returns an error if the note doesn't exist."
    )]
    async fn delete_note(
        &self,
        params: Parameters<DeleteNoteParams>,
    ) -> Result<CallToolResult, ErrorData> {
        let (result, deleted_path) = tools::delete_note::execute_with_path(
            &self.config().vault_path,
            self.storage(),
            self.graph(),
            &params.0.note,
        )
        .await?;
        if let Some(worker) = self.index_worker() {
            worker.enqueue_delete(deleted_path);
        }
        Ok(result)
    }

    #[tool(
        description = "List a note's backlinks (notes that link to it) and its outgoing wiki-links, using the vault's link graph."
    )]
    async fn backlinks(
        &self,
        params: Parameters<BacklinksParams>,
    ) -> Result<CallToolResult, ErrorData> {
        tools::backlinks::execute(self.storage(), self.graph(), &params.0.note).await
    }

    #[tool(
        description = "Move or rename a note. Automatically updates wiki-links in all notes that reference the moved note. Fails if destination already exists."
    )]
    async fn move_note(
        &self,
        params: Parameters<MoveNoteParams>,
    ) -> Result<CallToolResult, ErrorData> {
        let (result, outcome) = tools::move_note::execute_with_outcome(
            &self.config().vault_path,
            self.storage(),
            self.graph(),
            &params.0.from,
            &params.0.to,
        )
        .await?;
        if let Some(worker) = self.index_worker() {
            worker.enqueue_delete(outcome.from_path);
            worker.enqueue_upsert(outcome.to_path);
            for rewritten in outcome.rewritten_paths {
                worker.enqueue_upsert(rewritten);
            }
        }
        Ok(result)
    }
}

/// Extract the vault-relative `"path"` field from a JSON tool response payload.
fn extract_json_path(result: &CallToolResult) -> Option<String> {
    let text = result.content.first()?.raw.as_text()?.text.as_str();
    let json: serde_json::Value = serde_json::from_str(text).ok()?;
    json.get("path")?.as_str().map(String::from)
}

#[tool_handler]
impl rmcp::ServerHandler for MemoryServer {
    fn get_info(&self) -> ServerInfo {
        ServerInfo {
            protocol_version: ProtocolVersion::LATEST,
            capabilities: ServerCapabilities::builder().enable_tools().build(),
            server_info: Implementation {
                name: "obsidian-memory".into(),
                version: env!("CARGO_PKG_VERSION").into(),
                ..Default::default()
            },
            instructions: Some(
                "Obsidian Memory MCP server - provides tools for managing notes and memory in an Obsidian vault."
                    .into(),
            ),
        }
    }
}

// ---------------------------------------------------------------------------
// Server functions
// ---------------------------------------------------------------------------

/// Run the server with STDIO transport (defaults to [`IndexOwnership::Owned`]).
pub async fn run_stdio_server(config: Config) -> Result<(), Box<dyn std::error::Error>> {
    run_stdio_server_with_ownership(config, IndexOwnership::Owned, None).await
}

/// Run the server with STDIO transport and explicit [`IndexOwnership`].
pub async fn run_stdio_server_with_ownership(
    config: Config,
    ownership: IndexOwnership,
    worker_lock: Option<WorkerOwnershipLock>,
) -> Result<(), Box<dyn std::error::Error>> {
    tracing::info!(
        vault = %config.vault_path.display(),
        ownership = ?ownership,
        "Starting Obsidian Memory MCP server (stdio)"
    );
    let shared = SharedState::new_with_ownership(config, ownership, worker_lock).await?;
    let server = MemoryServer::from_shared(shared.clone());

    let service = server.serve(stdio()).await.inspect_err(|e| {
        tracing::error!("Error starting server: {}", e);
    })?;

    tracing::info!("Obsidian Memory MCP server started (stdio)");
    let wait_res = service.waiting().await;
    shared.shutdown().await;
    wait_res?;

    Ok(())
}

/// Health check router, shared between the server and tests.
pub fn health_router() -> axum::Router {
    axum::Router::new().route("/health", axum::routing::get(|| async { "OK" }))
}

/// Run the server with HTTP transport, shutting down on SIGINT/SIGTERM.
///
/// Used by the `notes` CLI. Embedders that own their own lifecycle (the
/// NotesSync desktop app) should call [`serve_http_with_state`] with their own
/// [`CancellationToken`] instead, so no process-wide signal handler is installed.
pub async fn run_http_server(
    config: Config,
    listen: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    serve_http(config, listen, notes_core::runtime::shutdown_signal()).await
}

/// Run the MCP HTTP server (`/mcp` + `/health`) until `shutdown` resolves.
pub async fn serve_http(
    config: Config,
    listen: &str,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> Result<(), Box<dyn std::error::Error>> {
    tracing::info!("Vault path: {}", config.vault_path.display());

    let cancel = CancellationToken::new();
    let shared = SharedState::new_with_cancel(config, cancel.clone()).await?;
    let cancel_trigger = cancel.clone();
    tokio::spawn(async move {
        shutdown.await;
        cancel_trigger.cancel();
    });

    serve_http_with_state(shared, listen, cancel).await
}

/// Run the MCP HTTP server (`/mcp` + `/health`) over a pre-initialized
/// [`SharedState`] until `cancel` triggers, then cleanly shut down the
/// background [`IndexWorker`] and flush SQLite WAL before returning.
///
/// Embedders (such as `NotesSync.app`'s `DaemonHost`) create `SharedState` via
/// [`SharedState::new_with_cancel`] to retain live access to
/// [`SharedState::index_worker`] / [`SharedState::index_status_rx`] for `:8082/status`
/// and `POST /index/rebuild`.
pub async fn serve_http_with_state(
    shared: SharedState,
    listen: &str,
    cancel: CancellationToken,
) -> Result<(), Box<dyn std::error::Error>> {
    let shared_arc = Arc::new(shared);

    let service = StreamableHttpService::new(
        {
            let shared = shared_arc.clone();
            move || Ok(MemoryServer::from_shared((*shared).clone()))
        },
        LocalSessionManager::default().into(),
        Default::default(),
    );

    let router = axum::Router::new()
        .merge(health_router())
        .nest_service("/mcp", service);

    let addr: std::net::SocketAddr = match listen.parse() {
        Ok(addr) => addr,
        Err(e) => {
            shared_arc.shutdown().await;
            return Err(format!("Invalid listen address '{}': {}", listen, e).into());
        }
    };

    if addr.ip().is_unspecified() {
        tracing::info!(
            "Binding to all interfaces ({}). Ensure a reverse proxy handles authentication.",
            addr.ip()
        );
    }

    let listener = match tokio::net::TcpListener::bind(addr).await {
        Ok(listener) => listener,
        Err(e) => {
            shared_arc.shutdown().await;
            return Err(format!("Failed to bind to {} - {}", listen, e).into());
        }
    };

    tracing::info!(
        "Obsidian Memory MCP server started (HTTP) at http://{}/mcp",
        addr
    );

    let shutdown_token = cancel.clone();
    let serve_res = axum::serve(listener, router)
        .with_graceful_shutdown(async move { shutdown_token.cancelled().await })
        .await;

    // Ensure background IndexWorker finishes any active batch and flushes WAL.
    shared_arc.shutdown().await;

    serve_res?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use axum::http::StatusCode;
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    /// Build a real `MemoryServer` over a fresh vault path, for wiring
    /// defeat-checks that need to prove a guard is actually called from
    /// inside the real `#[tool]`-generated handler - not just callable in
    /// isolation as a free function. `SharedState` is built as a raw struct
    /// literal (this module can see its private fields, since `mod tests`
    /// is a descendant of the module that defines them): a bare, unpopulated
    /// `GraphIndex::new()` (note resolution falls back to `storage.exists`
    /// for top-level note names with no subdirectory - see
    /// `tools::common::resolve_note_uri` - so fixtures just need a file on
    /// disk, not graph registration, for the tests that use this helper
    /// today), `EmbeddingManager::new` (confirmed synchronous/cheap - it
    /// only sets up paths, no model load until `.initialize()`/first
    /// search), `FileStorage::new`, and no watcher.
    fn test_server(vault_path: &std::path::Path) -> super::MemoryServer {
        let embeddings = std::sync::Arc::new(super::EmbeddingManager::disabled(vault_path));
        let index_dir = vault_path.join(".obsidian").join("test-index-v2");
        let meta = super::build_expected_index_meta(vault_path, &embeddings);
        let store = super::IndexStore::open(&index_dir, &meta)
            .expect("test IndexStore should open in temp vault");
        let index = super::IndexHandle::new(store);
        let startup_guard = index
            .try_lock_indexing()
            .expect("fresh IndexHandle lock must be available");
        let index_worker = super::IndexWorker::spawn(
            vault_path.to_path_buf(),
            index.clone(),
            std::sync::Arc::clone(&embeddings),
            super::IndexWorkerConfig::default(),
            tokio_util::sync::CancellationToken::new(),
            startup_guard,
        );
        let shared = super::SharedState {
            config: std::sync::Arc::new(super::Config::new(&vault_path.to_string_lossy())),
            graph: std::sync::Arc::new(tokio::sync::RwLock::new(super::GraphIndex::new())),
            embeddings,
            index,
            index_ownership: super::IndexOwnership::Owned,
            index_worker: Some(index_worker),
            worker_lock: None,
            storage: std::sync::Arc::new(super::FileStorage::new(vault_path.to_path_buf())),
            watcher: None,
        };
        super::MemoryServer::from_shared(shared)
    }

    // D7 wiring defeat-checks (memory/o:9): each of these calls the real
    // `#[tool]`-generated async method through `test_server`, proving the
    // named guard/stub is wired into the actual handler's call path -
    // exercising it in isolation (as a free function) can't prove that.

    /// replace_in_note supports section-scoped replacement: with `section`
    /// set, only the resolved section changes and the response hash describes
    /// the modified section. Runs through the real `#[tool]`-generated
    /// handler to prove the wiring, not just the tool function.
    #[tokio::test]
    async fn test_replace_in_note_section_supported_through_real_handler() {
        let temp_dir = tempfile::TempDir::new().unwrap();
        let original_content =
            "# Intro\n\nshared phrase outside\n\n## Details\n\nshared phrase inside\n";
        tokio::fs::write(temp_dir.path().join("test.md"), original_content)
            .await
            .unwrap();

        let server = test_server(temp_dir.path());
        let result = server
            .replace_in_note(rmcp::handler::server::wrapper::Parameters(
                super::ReplaceInNoteParams {
                    note: "test".to_string(),
                    edits: vec![super::ReplaceOperation {
                        old_text: "shared phrase".to_string(),
                        new_text: "REPLACED".to_string(),
                    }],
                    dry_run: false,
                    section: Some("Details".to_string()),
                },
            ))
            .await
            .expect("section-scoped replace_in_note must be supported");
        assert!(!result.is_error.unwrap_or(false));

        let on_disk = tokio::fs::read_to_string(temp_dir.path().join("test.md"))
            .await
            .unwrap();
        assert_eq!(
            on_disk,
            "# Intro\n\nshared phrase outside\n\n## Details\n\nREPLACED inside\n"
        );

        // The scoped response hash describes the modified section, not the
        // whole file - consistent with write_note's section-edit response.
        let json: serde_json::Value =
            serde_json::from_str(&result.content[0].raw.as_text().unwrap().text).unwrap();
        let new_section = "## Details\n\nREPLACED inside\n";
        assert_eq!(
            json["content_hash"].as_str().unwrap(),
            notes_core::ContentHash::from_content(new_section).as_str()
        );
    }

    /// Missing and ambiguous section paths refuse replacement without
    /// changing the note (criterion `scope-rejection`). Runs both refusals
    /// through the real handler against the same on-disk note.
    #[tokio::test]
    async fn test_replace_in_note_section_refusals_through_real_handler() {
        let temp_dir = tempfile::TempDir::new().unwrap();
        let original_content = "# Notes\n\nfirst\n\n# Notes\n\nsecond\n";
        tokio::fs::write(temp_dir.path().join("test.md"), original_content)
            .await
            .unwrap();

        let server = test_server(temp_dir.path());
        let make_params = |section: &str| {
            rmcp::handler::server::wrapper::Parameters(super::ReplaceInNoteParams {
                note: "test".to_string(),
                edits: vec![super::ReplaceOperation {
                    old_text: "first".to_string(),
                    new_text: "REPLACED - must never land on disk".to_string(),
                }],
                dry_run: false,
                section: Some(section.to_string()),
            })
        };

        // Unknown path: refused, naming the outline tool.
        let err = server
            .replace_in_note(make_params("Missing Section"))
            .await
            .expect_err("an unresolved section must refuse replacement");
        assert!(err.message.contains("Section not found"));

        // Duplicate heading path: refused as ambiguous, listing candidates.
        let err = server
            .replace_in_note(make_params("Notes"))
            .await
            .expect_err("an ambiguous section must refuse replacement");
        assert!(err.message.contains("is ambiguous, matches"));

        let on_disk = tokio::fs::read_to_string(temp_dir.path().join("test.md"))
            .await
            .unwrap();
        assert_eq!(
            on_disk, original_content,
            "both refusals must leave the note byte-for-byte unchanged"
        );
    }

    /// No caller hash input on the replacement surface: the removed
    /// `content_hash` field must be rejected as an unknown field by the
    /// schema (deny_unknown_fields), not silently accepted-and-ignored or
    /// pretended-checked.
    #[test]
    fn test_replace_in_note_rejects_legacy_content_hash_field() {
        let payload = serde_json::json!({
            "note": "test",
            "edits": [{"oldText": "a", "newText": "b"}],
            "content_hash": "a-hash-the-caller-had-left-over",
        });

        let result: Result<super::ReplaceInNoteParams, _> = serde_json::from_value(payload);
        let err = result
            .expect_err("a supplied legacy content_hash must be rejected, not silently ignored");
        assert!(
            err.to_string().contains("content_hash"),
            "error should name the removed field, got: {}",
            err
        );
    }

    /// The canonical replace-behavior fixture, run through the real handler
    /// (the same JSON file the notes-core kernel and the native adapter
    /// exercise): ok cases write the expected bytes, error cases are refused
    /// with bytes untouched.
    #[tokio::test]
    async fn test_canonical_replace_fixture_through_real_handler() {
        let fixture_path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../notes-core/test-fixtures/replace-behavior.json"
        );
        let raw = std::fs::read_to_string(fixture_path).unwrap();
        let fixture: serde_json::Value = serde_json::from_str(&raw).unwrap();

        for case in fixture["cases"].as_array().unwrap() {
            let temp_dir = tempfile::TempDir::new().unwrap();
            let content = case["content"].as_str().unwrap().to_string();
            tokio::fs::write(temp_dir.path().join("test.md"), &content)
                .await
                .unwrap();

            let server = test_server(temp_dir.path());
            let edits: Vec<super::ReplaceOperation> = case["edits"]
                .as_array()
                .unwrap()
                .iter()
                .map(|e| super::ReplaceOperation {
                    old_text: e["oldText"].as_str().unwrap().to_string(),
                    new_text: e["newText"].as_str().unwrap().to_string(),
                })
                .collect();
            let section = case["section"].as_str().map(|s| s.to_string());
            let id = case["id"].as_str().unwrap();

            let result = server
                .replace_in_note(rmcp::handler::server::wrapper::Parameters(
                    super::ReplaceInNoteParams {
                        note: "test".to_string(),
                        edits,
                        dry_run: false,
                        section,
                    },
                ))
                .await;

            match case["expect"].as_str().unwrap() {
                "ok" => {
                    let result = result.unwrap_or_else(|e| {
                        panic!(
                            "fixture case {id} should succeed through the handler: {}",
                            e.message
                        )
                    });
                    assert!(
                        !result.is_error.unwrap_or(false),
                        "fixture case {id} must not be a tool-level error"
                    );
                }
                "error" => {
                    let err = result.expect_err("fixture case must be refused");
                    assert!(
                        !err.message.is_empty(),
                        "fixture case {id} refusal should carry a message"
                    );
                }
                other => panic!("fixture case {id}: unknown expect kind {other}"),
            }

            let on_disk = tokio::fs::read_to_string(temp_dir.path().join("test.md"))
                .await
                .unwrap();
            assert_eq!(
                on_disk,
                case["expectedContent"].as_str().unwrap(),
                "fixture case {id}: on-disk bytes must match the canonical fixture"
            );
        }
    }

    #[tokio::test]
    async fn test_write_note_section_create_through_real_handler() {
        let temp_dir = tempfile::TempDir::new().unwrap();

        let server = test_server(temp_dir.path());
        let result = server
            .write_note(rmcp::handler::server::wrapper::Parameters(
                super::WriteNoteParams {
                    note: "test".to_string(),
                    content: "first entry".to_string(),
                    content_hash: None,
                    section: Some("Daily Log".to_string()),
                },
            ))
            .await
            .expect("section create through the real handler should succeed");
        assert!(!result.is_error.unwrap_or(false));

        let on_disk = tokio::fs::read_to_string(temp_dir.path().join("test.md"))
            .await
            .unwrap();
        assert_eq!(on_disk, "# Daily Log\nfirst entry");
    }

    #[tokio::test]
    async fn test_health_endpoint() {
        let router = super::health_router();

        let request = axum::http::Request::builder()
            .uri("/health")
            .body(axum::body::Body::empty())
            .unwrap();

        let response = router.oneshot(request).await.unwrap();

        assert_eq!(response.status(), StatusCode::OK);

        let body = response.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(&body[..], b"OK");
    }

    // Regression coverage for memory/o:8: a tool params struct that silently
    // tolerates unknown fields lets a client-side typo (or an invented
    // parameter, like the incident's `section` on write_note) pass through
    // deserialization unnoticed instead of surfacing as an error.

    #[test]
    fn test_deny_unknown_fields_rejects_unknown_field_on_update_frontmatter() {
        let payload = serde_json::json!({
            "note": "test",
            "updates": {},
            "content_hash": "abc123",
            "bogus_field": "nope",
        });

        let result: Result<super::UpdateFrontmatterParams, _> = serde_json::from_value(payload);
        let err = result.expect_err("unknown field should be rejected, not silently ignored");
        assert!(
            err.to_string().contains("bogus_field"),
            "error should name the offending field, got: {}",
            err
        );
    }

    #[test]
    fn test_deny_unknown_fields_rejects_unknown_field_on_write_note() {
        let payload = serde_json::json!({
            "note": "test",
            "content": "hello",
            "bogus_field": "nope",
        });

        let result: Result<super::WriteNoteParams, _> = serde_json::from_value(payload);
        let err = result.expect_err("unknown field should be rejected, not silently ignored");
        assert!(
            err.to_string().contains("bogus_field"),
            "error should name the offending field, got: {}",
            err
        );
    }

    #[test]
    fn test_search_params_forward_compat_and_deny_unknown_fields() {
        let legacy: super::SearchParams =
            serde_json::from_value(serde_json::json!({ "query": "rust" })).unwrap();
        assert_eq!(legacy.query, "rust");
        assert_eq!(legacy.limit, None);
        assert!(legacy.include_folders.is_empty());
        assert_eq!(legacy.path_prefix, None);
        assert!(!legacy.debug);

        let full: super::SearchParams = serde_json::from_value(serde_json::json!({
            "query": "rust",
            "limit": 20,
            "include_folders": ["archive/", "private/"],
            "path_prefix": "plans/",
            "debug": true,
        }))
        .unwrap();
        assert_eq!(full.limit, Some(20));
        assert_eq!(full.include_folders, vec!["archive/", "private/"]);
        assert_eq!(full.path_prefix.as_deref(), Some("plans/"));
        assert!(full.debug);

        let unknown: Result<super::SearchParams, _> = serde_json::from_value(serde_json::json!({
            "query": "rust",
            "unknown_field": true,
        }));
        assert!(
            unknown.unwrap_err().to_string().contains("unknown_field"),
            "SearchParams must keep deny_unknown_fields"
        );
    }

    #[test]
    fn test_recommend_params_forward_compat_and_deny_unknown_fields() {
        let legacy: super::RecommendParams = serde_json::from_value(serde_json::json!({})).unwrap();
        assert_eq!(legacy.query, "");
        assert!(legacy.seeds.is_empty());
        assert!(legacy.exclude.is_empty());
        assert!(legacy.exclude_sections.is_empty());
        assert_eq!(legacy.limit, None);
        assert!(legacy.include_folders.is_empty());

        let wave2: super::RecommendParams = serde_json::from_value(serde_json::json!({
            "query": "ppr tuning",
            "seeds": ["plans/search.md#2.1"],
            "exclude": ["knowledge/Full.md"],
            "exclude_sections": ["plans/big.md#1.1", "plans/big.md#preamble"],
            "limit": 8,
            "include_folders": ["archive/"],
        }))
        .unwrap();
        assert_eq!(
            wave2.exclude_sections,
            vec!["plans/big.md#1.1", "plans/big.md#preamble"]
        );
        assert_eq!(wave2.include_folders, vec!["archive/"]);
        assert_eq!(wave2.limit, Some(8));

        let unknown: Result<super::RecommendParams, _> =
            serde_json::from_value(serde_json::json!({
                "query": "ppr",
                "bogus_param": 1,
            }));
        assert!(
            unknown.unwrap_err().to_string().contains("bogus_param"),
            "RecommendParams must keep deny_unknown_fields"
        );
    }

    #[test]
    fn test_search_and_recommend_schemas_expose_optional_fields_and_deny_additional() {
        let search_schema = serde_json::to_value(schemars::schema_for!(super::SearchParams))
            .expect("SearchParams schema should serialize");
        assert_eq!(search_schema["additionalProperties"], false);
        let search_props = search_schema["properties"]
            .as_object()
            .expect("SearchParams schema should have properties");
        for field in ["query", "limit", "include_folders", "path_prefix", "debug"] {
            assert!(
                search_props.contains_key(field),
                "SearchParams schema missing property `{field}`"
            );
        }
        let search_required: Vec<&str> = search_schema["required"]
            .as_array()
            .map(|arr| arr.iter().filter_map(|v| v.as_str()).collect())
            .unwrap_or_default();
        assert_eq!(search_required, vec!["query"]);

        let recommend_schema = serde_json::to_value(schemars::schema_for!(super::RecommendParams))
            .expect("RecommendParams schema should serialize");
        assert_eq!(recommend_schema["additionalProperties"], false);
        let recommend_props = recommend_schema["properties"]
            .as_object()
            .expect("RecommendParams schema should have properties");
        for field in [
            "query",
            "context_text",
            "seeds",
            "exclude",
            "exclude_sections",
            "limit",
            "include_folders",
            "min_score",
            "debug",
        ] {
            assert!(
                recommend_props.contains_key(field),
                "RecommendParams schema missing property `{field}`"
            );
        }
        let recommend_required: Vec<&str> = recommend_schema
            .get("required")
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().filter_map(|v| v.as_str()).collect())
            .unwrap_or_default();
        assert!(
            recommend_required.is_empty(),
            "all RecommendParams fields should be optional, got: {recommend_required:?}"
        );
    }

    #[tokio::test]
    async fn test_memory_server_search_and_recommend_handlers() {
        let dir = tempfile::tempdir().unwrap();
        let vault = dir.path().join("vault");
        tokio::fs::create_dir_all(vault.join("plans")).await.unwrap();
        tokio::fs::write(
            vault.join("plans/alpha.md"),
            "# Alpha\n\nUnified hybrid search linking to [[plans/beta]].\n",
        )
        .await
        .unwrap();
        tokio::fs::write(
            vault.join("plans/beta.md"),
            "# Beta\n\nTarget note about unified hybrid search and PPR.\n",
        )
        .await
        .unwrap();

        let config = super::Config {
            vault_path: vault.clone(),
            vault_name: "test-vault".to_string(),
            embeddings: super::EmbeddingConfig {
                provider: super::EmbeddingProviderKind::Disabled,
                ..super::EmbeddingConfig::default()
            },
            search: super::SearchConfig::default(),
        };

        let server = super::MemoryServer::new_with_index_dir(config, dir.path().join("index"))
            .await
            .unwrap();
        server.index().wait_for_indexing().await;

        let search_res = server
            .search(rmcp::handler::server::wrapper::Parameters(super::SearchParams {
                query: "unified hybrid search".to_string(),
                limit: Some(5),
                include_folders: Vec::new(),
                path_prefix: None,
                debug: false,
            }))
            .await
            .unwrap();
        let search_json = search_res
            .structured_content
            .as_ref()
            .expect("search structuredContent");
        assert_eq!(search_json["schema_version"], 2);
        assert_eq!(search_json["mode"], "degraded_lexical");
        assert!(!search_json["results"].as_array().unwrap().is_empty());

        let rec_res = server
            .recommend(rmcp::handler::server::wrapper::Parameters(super::RecommendParams {
                query: "unified hybrid search".to_string(),
                context_text: None,
                seeds: vec!["plans/alpha.md".to_string()],
                exclude: Vec::new(),
                exclude_sections: Vec::new(),
                limit: Some(5),
                include_folders: Vec::new(),
                min_score: Some(0.20),
                debug: false,
            }))
            .await
            .unwrap();
        let rec_json = rec_res
            .structured_content
            .as_ref()
            .expect("recommend structuredContent");
        assert_eq!(rec_json["schema_version"], 2);
        let rec_results = rec_json["results"].as_array().unwrap();
        assert!(
            !rec_results.iter().any(|r| r["path"] == "plans/alpha.md"),
            "seed note must be excluded from MemoryServer::recommend"
        );
        assert!(
            rec_results.iter().any(|r| r["path"] == "plans/beta.md"),
            "linked target note should be recommended by MemoryServer::recommend"
        );

        server.shared.shutdown().await;
    }

    /// Deliverable 4 & Verification #2: All 5 mutating tools (`write_note`,
    /// `replace_in_note` dry_run true vs false, `update_frontmatter`,
    /// `move_note`, `delete_note`) keep `GraphIndex` synchronously fresh and
    /// push hints to `IndexWorker` so search reflects changes in `<1s`.
    #[tokio::test]
    async fn test_five_mutating_tools_keep_graph_and_search_fresh_and_dry_run_noop() {
        let dir = tempfile::tempdir().unwrap();
        let vault = dir.path().join("vault");
        tokio::fs::create_dir_all(vault.join("plans")).await.unwrap();
        tokio::fs::write(
            vault.join("plans/target.md"),
            "# Target\n\nStable reference target note.\n",
        )
        .await
        .unwrap();

        let config = super::Config {
            vault_path: vault.clone(),
            vault_name: "test-vault".to_string(),
            embeddings: super::EmbeddingConfig {
                provider: super::EmbeddingProviderKind::Disabled,
                ..super::EmbeddingConfig::default()
            },
            search: super::SearchConfig::default(),
        };

        let server = super::MemoryServer::new_with_index_dir(config, dir.path().join("index"))
            .await
            .unwrap();
        server.index().wait_for_indexing().await;

        let search_paths = |server: super::MemoryServer, q: String| async move {
            let res = server
                .search(rmcp::handler::server::wrapper::Parameters(super::SearchParams {
                    query: q,
                    limit: Some(10),
                    include_folders: Vec::new(),
                    path_prefix: None,
                    debug: false,
                }))
                .await
                .unwrap();
            res.structured_content
                .as_ref()
                .unwrap()["results"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|r| r["path"].as_str().map(String::from))
                .collect::<Vec<_>>()
        };

        // Helper to poll search within <1s budget (500ms coalescing debounce + SQLite write).
        let wait_search_contains =
            |server: super::MemoryServer, query: &'static str, expected_path: &'static str| async move {
                let start = std::time::Instant::now();
                let deadline = tokio::time::Instant::now() + std::time::Duration::from_millis(950);
                while tokio::time::Instant::now() < deadline {
                    let paths = search_paths(server.clone(), query.to_string()).await;
                    if paths.iter().any(|p| p == expected_path) {
                        return start.elapsed();
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(40)).await;
                }
                panic!(
                    "expected `{expected_path}` for query `{query}` within <1s (elapsed {:?})",
                    start.elapsed()
                );
            };

        // 1. `write_note`: creates a new note linking to [[target]].
        let write_res = server
            .write_note(rmcp::handler::server::wrapper::Parameters(super::WriteNoteParams {
                note: "plans/live".to_string(),
                content: "# Live Note\n\nInitial alpha_zephyr_token linking to [[target]].\n"
                    .to_string(),
                content_hash: None,
                section: None,
            }))
            .await
            .unwrap();
        let write_json: serde_json::Value =
            serde_json::from_str(&write_res.content[0].raw.as_text().unwrap().text).unwrap();
        // Synchronous GraphIndex update must be visible immediately!
        {
            let g = server.graph().read().await;
            assert!(
                g.get_forward_links("plans/live.md")
                    .is_some_and(|links| links.contains("target")),
                "write_note must update GraphIndex synchronously"
            );
        }
        let elapsed = wait_search_contains(server.clone(), "alpha_zephyr_token", "plans/live.md").await;
        assert!(elapsed < std::time::Duration::from_secs(1));

        // 2a. `replace_in_note` with `dry_run: true` MUST be a no-op on disk, graph, and index!
        let status_before_dry_run = server.index_worker().expect("owned worker").status();
        let _ = server
            .replace_in_note(rmcp::handler::server::wrapper::Parameters(
                super::ReplaceInNoteParams {
                    note: "plans/live".to_string(),
                    edits: vec![super::ReplaceOperation {
                        old_text: "alpha_zephyr_token".to_string(),
                        new_text: "dry_run_phantom_token [[phantom_link]]".to_string(),
                    }],
                    dry_run: true,
                    section: None,
                },
            ))
            .await
            .unwrap();
        assert_eq!(
            server.index_worker().expect("owned worker").status().pending_jobs,
            status_before_dry_run.pending_jobs,
            "replace_in_note(dry_run: true) must NOT enqueue an index job"
        );
        {
            let g = server.graph().read().await;
            assert!(
                !g.get_forward_links("plans/live.md")
                    .unwrap()
                    .contains("phantom_link"),
                "replace_in_note(dry_run: true) must NOT mutate GraphIndex"
            );
        }
        assert!(
            search_paths(server.clone(), "dry_run_phantom_token".to_string())
                .await
                .is_empty()
        );

        // 2b. `replace_in_note` with `dry_run: false` updates graph synchronously + index in <1s.
        let replace_res = server
            .replace_in_note(rmcp::handler::server::wrapper::Parameters(
                super::ReplaceInNoteParams {
                    note: "plans/live".to_string(),
                    edits: vec![super::ReplaceOperation {
                        old_text: "alpha_zephyr_token linking to [[target]]".to_string(),
                        new_text: "beta_quasar_token linking to [[target]] and [[second_link]]"
                            .to_string(),
                    }],
                    dry_run: false,
                    section: None,
                },
            ))
            .await
            .unwrap();
        let replace_json: serde_json::Value =
            serde_json::from_str(&replace_res.content[0].raw.as_text().unwrap().text).unwrap();
        {
            let g = server.graph().read().await;
            assert!(
                g.get_forward_links("plans/live.md")
                    .is_some_and(|links| links.contains("second_link")),
                "replace_in_note(dry_run: false) must update GraphIndex synchronously"
            );
        }
        let elapsed = wait_search_contains(server.clone(), "beta_quasar_token", "plans/live.md").await;
        assert!(elapsed < std::time::Duration::from_secs(1));

        // 3. `update_frontmatter` updates frontmatter title/tags -> searchable via FTS5 in <1s.
        let current_hash = replace_json["content_hash"]
            .as_str()
            .unwrap_or_else(|| write_json["content_hash"].as_str().unwrap())
            .to_string();
        let mut updates = std::collections::HashMap::new();
        updates.insert(
            "tags".to_string(),
            serde_json::json!(["gamma_frontmatter_tag"]),
        );
        let _ = server
            .update_frontmatter(rmcp::handler::server::wrapper::Parameters(
                super::UpdateFrontmatterParams {
                    note: "plans/live".to_string(),
                    updates,
                    content_hash: current_hash,
                },
            ))
            .await
            .unwrap();
        let elapsed =
            wait_search_contains(server.clone(), "gamma_frontmatter_tag", "plans/live.md").await;
        assert!(elapsed < std::time::Duration::from_secs(1));

        // 4. `move_note` removes old path + indexes new path in <1s and updates graph synchronously.
        let _ = server
            .move_note(rmcp::handler::server::wrapper::Parameters(
                super::MoveNoteParams {
                    from: "plans/live".to_string(),
                    to: "plans/renamed".to_string(),
                },
            ))
            .await
            .unwrap();
        {
            let g = server.graph().read().await;
            assert!(g.get_forward_links("plans/live.md").is_none());
            assert!(g.get_forward_links("plans/renamed.md").is_some());
        }
        let elapsed =
            wait_search_contains(server.clone(), "beta_quasar_token", "plans/renamed.md").await;
        assert!(elapsed < std::time::Duration::from_secs(1));
        assert!(
            !search_paths(server.clone(), "beta_quasar_token".to_string())
                .await
                .contains(&"plans/live.md".to_string()),
            "old path must be deleted from search index after move_note"
        );

        // 5. `delete_note` removes from GraphIndex synchronously and from search index in <1s.
        let _ = server
            .delete_note(rmcp::handler::server::wrapper::Parameters(
                super::DeleteNoteParams {
                    note: "plans/renamed".to_string(),
                },
            ))
            .await
            .unwrap();
        {
            let g = server.graph().read().await;
            assert!(
                g.get_forward_links("plans/renamed.md").is_none(),
                "delete_note must remove note from GraphIndex synchronously"
            );
        }
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_millis(950);
        let mut gone = false;
        while tokio::time::Instant::now() < deadline {
            if search_paths(server.clone(), "beta_quasar_token".to_string())
                .await
                .is_empty()
            {
                gone = true;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(40)).await;
        }
        assert!(gone, "delete_note must remove note from search index within <1s");

        server.shared.shutdown().await;
    }

    /// Blocker 2 regression: `SharedState` startup archives legacy JSON embedding
    /// caches under `<vault>/.obsidian/` (e.g. `memory-embedding-cache-v1.json`
    /// and `.embeddings-cache.json`) into `<state_dir>/backups/` via rename
    /// (never deleting them).
    #[tokio::test]
    async fn shared_state_startup_archives_legacy_json_cache_into_backups() {
        let tmp = tempfile::TempDir::new().unwrap();
        let vault = tmp.path().join("vault");
        let state_dir = tmp.path().join("state");
        std::fs::create_dir_all(vault.join(".obsidian")).unwrap();
        let v1_path = vault.join(".obsidian").join("memory-embedding-cache-v1.json");
        let dot_path = vault.join(".obsidian").join(".embeddings-cache.json");
        let legacy_payload = r#"{"version":1,"entries":{"note.md":[0.1,0.2]}}"#;
        std::fs::write(&v1_path, legacy_payload).unwrap();
        std::fs::write(&dot_path, legacy_payload).unwrap();

        let index_dir = crate::index::vault_index_dir(&state_dir, &vault);
        let config = crate::Config {
            vault_path: vault.clone(),
            vault_name: "legacy-upgrade-vault".to_string(),
            embeddings: crate::EmbeddingConfig {
                provider: crate::EmbeddingProviderKind::Disabled,
                ..crate::EmbeddingConfig::default()
            },
            search: crate::SearchConfig::default(),
        };

        let shared = crate::SharedState::new_with_index_dir(config, index_dir)
            .await
            .unwrap();
        shared.index.wait_for_indexing().await;

        assert!(
            !v1_path.exists(),
            "legacy memory-embedding-cache-v1.json must be moved out of .obsidian/ on startup"
        );
        assert!(
            !dot_path.exists(),
            "legacy .embeddings-cache.json must be moved out of .obsidian/ on startup"
        );
        let backups_dir = state_dir.join("backups");
        assert!(
            backups_dir.is_dir(),
            "backups directory must be created under <state_dir>/backups"
        );
        let archived_files: Vec<_> = std::fs::read_dir(&backups_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .collect();
        assert_eq!(archived_files.len(), 2);
        for entry in archived_files {
            let archived_contents = std::fs::read_to_string(entry.path()).unwrap();
            assert_eq!(archived_contents, legacy_payload);
        }

        shared.shutdown().await;
    }

    #[tokio::test]
    async fn external_daemon_mode_skips_worker_and_inline_populate_while_keeping_graph_watcher_live()
    {
        let tmp = tempfile::tempdir().unwrap();
        let vault = tmp.path().join("vault");
        let index_dir = tmp.path().join("index");
        std::fs::create_dir_all(&vault).unwrap();
        std::fs::write(
            vault.join("existing.md"),
            "# Existing\n\nContains external_daemon_unindexed_token.\n",
        )
        .unwrap();

        let config = crate::Config {
            vault_path: vault.clone(),
            vault_name: "external-daemon-vault".to_string(),
            embeddings: crate::EmbeddingConfig {
                provider: crate::EmbeddingProviderKind::Disabled,
                ..crate::EmbeddingConfig::default()
            },
            search: crate::SearchConfig::default(),
        };

        let shared = crate::SharedState::new_with_index_dir_cancel_and_ownership(
            config,
            index_dir,
            tokio_util::sync::CancellationToken::new(),
            crate::IndexOwnership::ExternalDaemon,
            None,
        )
        .await
        .unwrap();

        assert_eq!(shared.index_ownership(), crate::IndexOwnership::ExternalDaemon);
        assert!(
            shared.index_worker().is_none(),
            "ExternalDaemon must not spawn an in-process IndexWorker"
        );
        assert!(shared.index_status().is_none());
        assert_eq!(
            shared.index_handle().counts().await.unwrap(),
            (0, 0),
            "ExternalDaemon must not index the vault on startup"
        );

        // Calling `search` on an empty store in ExternalDaemon mode must NOT trigger
        // inline `ensure_store_populated`.
        let server = crate::MemoryServer::from_shared(shared.clone());
        let _ = server
            .search(rmcp::handler::server::wrapper::Parameters(super::SearchParams {
                query: "external_daemon_unindexed_token".to_string(),
                limit: Some(5),
                include_folders: Vec::new(),
                path_prefix: None,
                debug: false,
            }))
            .await
            .unwrap();
        assert_eq!(
            shared.index_handle().counts().await.unwrap(),
            (0, 0),
            "ExternalDaemon search must not inline-populate an empty SQLite store"
        );

        // External filesystem edits must STILL update the in-memory GraphIndex via VaultWatcher.
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        std::fs::write(
            vault.join("external_edit.md"),
            "# External Edit\n\nLinks to [[LiveTarget]].\n",
        )
        .unwrap();

        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(4);
        let mut saw_graph_update = false;
        while tokio::time::Instant::now() < deadline {
            let g = server.graph().read().await;
            if g.get_forward_links("external_edit.md")
                .is_some_and(|links| links.contains("LiveTarget"))
            {
                saw_graph_update = true;
                break;
            }
            drop(g);
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        assert!(
            saw_graph_update,
            "ExternalDaemon VaultWatcher must keep GraphIndex live on external edits"
        );

        shared.shutdown().await;
    }

    #[tokio::test]
    async fn external_daemon_disabled_provider_preserves_existing_generation_and_counts() {
        let tmp = tempfile::tempdir().unwrap();
        let vault = tmp.path().join("vault");
        let index_dir = tmp.path().join("index");
        std::fs::create_dir_all(&vault).unwrap();
        std::fs::write(
            vault.join("seeded.md"),
            "# Seeded\n\nIndexed by an active daemon.\n",
        )
        .unwrap();

        // Seed a live index generation with a non-disabled provider (`StubEmbeddingProvider`, dim=4).
        let stub_provider = std::sync::Arc::new(
            crate::embeddings::provider::StubEmbeddingProvider::new(4)
                .with_fingerprint("stub-fp-v1"),
        );
        let stub_embeddings =
            crate::EmbeddingManager::with_provider(&vault, stub_provider);
        let seed_meta = super::build_expected_index_meta(&vault, &stub_embeddings);
        let mut seed_store = crate::IndexStore::open(&index_dir, &seed_meta).unwrap();
        seed_store
            .upsert_note(&crate::index::NoteIndexInput {
                path: "seeded.md".to_string(),
                title: "Seeded".to_string(),
                folder: String::new(),
                tags: Vec::new(),
                aliases: Vec::new(),
                content_hash: "a1b2c3d4e5f6".to_string(),
                note_tokens: 8,
                outline_sections: 1,
                mtime_ns: 1_700_000_000_000_000_000,
                size_bytes: 42,
                indexed_at: 1_700_000_000,
                sections: vec![crate::index::SectionIndexInput {
                    section_id: "seeded".to_string(),
                    section_path: "Seeded".to_string(),
                    heading_level: 1,
                    start_line: 1,
                    end_line: 3,
                    section_tokens: 8,
                }],
                chunks: vec![crate::index::ChunkIndexInput {
                    chunk_idx: 0,
                    section_id: Some("seeded".to_string()),
                    section_path: Some("Seeded".to_string()),
                    start_line: 1,
                    end_line: 3,
                    section_tokens: 8,
                    is_whole_note: true,
                    address: "seeded.md#seeded".to_string(),
                    content_hash: "a1b2c3d4e5f6".to_string(),
                    chunk_hash: "0123456789ab".to_string(),
                    text_body: "Indexed by an active daemon.".to_string(),
                    embedding: vec![1.0, 0.0, 0.0, 0.0],
                }],
                links: Vec::new(),
            })
            .unwrap();
        let seeded_gen = seed_store.meta().generation;
        let seeded_counts = seed_store.count_notes_and_chunks().unwrap();
        assert_eq!(seeded_counts, (1, 1));
        let current_before = std::fs::read_to_string(index_dir.join("current")).unwrap();
        drop(seed_store);

        // Construct `SharedState` in `ExternalDaemon` mode with `EmbeddingProviderKind::Disabled`
        // (an eager-fingerprint provider with `dim = 1` that would clobber under `OpenMode::Strict`).
        let config = crate::Config {
            vault_path: vault.clone(),
            vault_name: "external-daemon-preserve-vault".to_string(),
            embeddings: crate::EmbeddingConfig {
                provider: crate::EmbeddingProviderKind::Disabled,
                ..crate::EmbeddingConfig::default()
            },
            search: crate::SearchConfig::default(),
        };

        let shared = crate::SharedState::new_with_index_dir_cancel_and_ownership(
            config,
            index_dir.clone(),
            tokio_util::sync::CancellationToken::new(),
            crate::IndexOwnership::ExternalDaemon,
            None,
        )
        .await
        .unwrap();

        let current_after = std::fs::read_to_string(index_dir.join("current")).unwrap();
        assert_eq!(
            current_after, current_before,
            "ExternalDaemon must not overwrite <index_dir>/current"
        );
        let live_meta = shared.index_handle().meta().await.unwrap();
        assert_eq!(live_meta.generation, seeded_gen);
        assert_eq!(live_meta.provider_id, seed_meta.provider_id);
        assert_eq!(live_meta.dim, 4);
        assert_eq!(
            shared.index_handle().counts().await.unwrap(),
            seeded_counts,
            "ExternalDaemon must preserve existing indexed (notes, chunks) counts"
        );

        shared.shutdown().await;
    }
}
