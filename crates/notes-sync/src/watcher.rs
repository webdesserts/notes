//! File watcher for keeping the graph index and background search index up to date.
//!
//! Watches the vault directory for changes to markdown files, updates the
//! two-tier [`GraphIndex`], and enqueues `Upsert`/`Delete` jobs onto
//! [`IndexWorkerHandle`].
//! Uses debouncing to batch rapid filesystem events.
//!
//! Note: The read whitelist is NOT invalidated by the file watcher. Instead,
//! staleness is detected at write-time using content hash comparison. This
//! approach correctly handles:
//! - Multiple MCP servers (each checks against actual file content)
//! - Self-edits (client's own writes don't invalidate their whitelist entry)
//! - External edits (hash mismatch triggers re-read requirement)

use notify::RecommendedWatcher;
use notify_debouncer_mini::{DebouncedEventKind, Debouncer, new_debouncer};
use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime};
use tokio::sync::{RwLock, mpsc};

use crate::graph::GraphIndex;
use crate::index::IndexWorkerHandle;
use crate::tools::common::normalize_vault_path;

/// Watches vault directory and updates graph + search indexes on file changes.
pub struct VaultWatcher {
    _debouncer: Debouncer<RecommendedWatcher>,
}

impl VaultWatcher {
    /// Start watching the vault directory.
    ///
    /// Spawns a background task that listens for file system events, updates
    /// the graph index, and (when `index_worker` is `Some`) enqueues
    /// `Upsert`/`Delete` jobs on `index_worker`.
    pub fn start(
        vault_path: PathBuf,
        graph: Arc<RwLock<GraphIndex>>,
        index_worker: Option<IndexWorkerHandle>,
    ) -> Result<Self, notify::Error> {
        let canonical_vault_path =
            std::fs::canonicalize(&vault_path).unwrap_or_else(|_| vault_path.clone());
        let (tx, rx) = mpsc::channel(100);
        let watch_root = canonical_vault_path.clone();

        // Create debouncer that sends events to our channel
        let mut debouncer = new_debouncer(
            Duration::from_millis(500),
            move |result: Result<Vec<notify_debouncer_mini::DebouncedEvent>, notify::Error>| {
                if let Ok(events) = result {
                    // Filter for markdown files only
                    let md_events: Vec<_> = events
                        .into_iter()
                        .filter(|e| e.path.extension().map(|ext| ext == "md").unwrap_or(false))
                        .collect();

                    if !md_events.is_empty() {
                        let _ = tx.blocking_send(md_events);
                    }
                }
            },
        )?;

        // Start watching the canonicalized vault path so macOS FSEvents paths
        // (`/private/var/...`) strip cleanly against `canonical_vault_path`.
        debouncer
            .watcher()
            .watch(&watch_root, notify::RecursiveMode::Recursive)?;

        tracing::info!("Started file watcher for {}", watch_root.display());

        // Spawn background task to process events
        tokio::spawn(process_events(
            rx,
            vault_path,
            canonical_vault_path,
            graph,
            index_worker,
        ));

        Ok(Self {
            _debouncer: debouncer,
        })
    }
}

/// Resolve a filesystem event path relative to the vault root (trying both the
/// canonicalized vault root and the raw configured root). Returns `None` if the
/// event path lies outside the vault.
fn relative_vault_path<'a>(
    event_path: &'a Path,
    canonical_vault: &Path,
    raw_vault: &Path,
) -> Option<&'a Path> {
    event_path
        .strip_prefix(canonical_vault)
        .ok()
        .or_else(|| event_path.strip_prefix(raw_vault).ok())
}

/// Whether a **vault-relative** path contains any hidden dot-prefixed component
/// (e.g., `.obsidian/`, `.git/`, `.trash/`, `.hidden.md`).
///
/// Inspects only the relative path so vaults living under dot-prefixed temp or
/// config directories (e.g., `/tmp/.hidden_root/vault/note.md`) still deliver
/// events normally.
fn has_hidden_component(relative_path: &Path) -> bool {
    relative_path.components().any(|c| {
        matches!(
            c,
            Component::Normal(name) if name.to_string_lossy().starts_with('.')
        )
    })
}

/// Process file system events and update the graph index and background search worker.
///
/// Uses mtime tracking to avoid infinite loops on Docker bind mounts where
/// reading files can trigger additional filesystem events (atime updates).
async fn process_events(
    mut rx: mpsc::Receiver<Vec<notify_debouncer_mini::DebouncedEvent>>,
    vault_path: PathBuf,
    canonical_vault_path: PathBuf,
    graph: Arc<RwLock<GraphIndex>>,
    index_worker: Option<IndexWorkerHandle>,
) {
    // Track file mtimes to detect real changes vs spurious events
    let mut mtime_cache: HashMap<PathBuf, SystemTime> = HashMap::new();

    while let Some(events) = rx.recv().await {
        for event in events {
            let path = &event.path;

            let Some(relative_path) =
                relative_vault_path(path, &canonical_vault_path, &vault_path)
            else {
                tracing::trace!(
                    "Skipping {} - outside vault root {}",
                    path.display(),
                    canonical_vault_path.display()
                );
                continue;
            };

            // Skip hidden files and directories INSIDE the vault only
            // (never rejecting vaults rooted under dot-prefixed ancestor dirs).
            if has_hidden_component(relative_path) {
                continue;
            }

            let relative_path_str = normalize_vault_path(&relative_path.to_string_lossy());
            if relative_path_str.is_empty() {
                continue;
            }

            match event.kind {
                DebouncedEventKind::Any => {
                    process_watcher_path(
                        path,
                        &relative_path_str,
                        &graph,
                        index_worker.as_ref(),
                        &mut mtime_cache,
                    )
                    .await;
                    // Note: Read whitelist is NOT invalidated here. Staleness is detected
                    // at write-time via content hash comparison. This handles self-edits
                    // correctly (client's own writes don't block subsequent writes).
                }
                DebouncedEventKind::AnyContinuous => {
                    // Continuous events (like ongoing writes) - skip until settled
                }
                _ => {
                    // Handle any future event kinds
                }
            }
        }
    }
}

/// Process a single debounced vault-relative markdown path using async
/// `symlink_metadata` (never following symlinks and never blocking Tokio
/// worker threads). Regular files are upserted; `NotFound` triggers delete;
/// symlinks and directories (e.g. `dir.md/`) are ignored.
async fn process_watcher_path(
    path: &Path,
    relative_path_str: &str,
    graph: &Arc<RwLock<GraphIndex>>,
    index_worker: Option<&IndexWorkerHandle>,
    mtime_cache: &mut HashMap<PathBuf, SystemTime>,
) {
    match tokio::fs::symlink_metadata(path).await {
        Ok(meta) if meta.file_type().is_file() => {
            // Check mtime BEFORE processing to avoid infinite loops
            let current_mtime = meta.modified().ok();
            let cached_mtime = mtime_cache.get(path).copied();

            if current_mtime.is_some() && current_mtime == cached_mtime {
                tracing::trace!("Skipping {} - mtime unchanged", path.display());
                return;
            }

            // Cache mtime BEFORE reading file (prevents race condition)
            if let Some(mtime) = current_mtime {
                mtime_cache.insert(path.to_path_buf(), mtime);
            }

            // Now process the file
            tracing::trace!("Processing {} - mtime changed", path.display());
            if let Err(e) = update_file(relative_path_str, path, graph).await {
                tracing::warn!("Failed to update index for {}: {}", path.display(), e);
            }
            if let Some(worker) = index_worker {
                worker.enqueue_upsert(relative_path_str);
                tracing::debug!("Enqueued search index upsert for: {}", relative_path_str);
            }
        }
        Ok(_) => {
            // Ignore symlinks (preventing outside-vault escapes) and directories
            // such as `dir.md/`.
            tracing::debug!(
                "Ignoring non-regular-file path in watcher: {}",
                path.display()
            );
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            // File was deleted or renamed away - clean up cache entry
            mtime_cache.remove(path);

            remove_file(relative_path_str, path, graph).await;
            if let Some(worker) = index_worker {
                worker.enqueue_delete(relative_path_str);
                tracing::debug!("Enqueued search index delete for: {}", relative_path_str);
            }
        }
        Err(e) => {
            tracing::warn!("Failed to stat {} in watcher: {}", path.display(), e);
        }
    }
}

/// Update the graph index (including two-tier section CSR snapshot) for a single file.
async fn update_file(
    relative_path: &str,
    file_path: &Path,
    graph: &Arc<RwLock<GraphIndex>>,
) -> Result<(), std::io::Error> {
    let content = tokio::fs::read_to_string(file_path).await?;

    // Get note name (filename without .md extension)
    let note_name = file_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_string();

    let mut graph = graph.write().await;
    graph.update_note_content(&note_name, PathBuf::from(relative_path), &content);

    tracing::debug!("Updated graph index for: {}", relative_path);

    Ok(())
}

/// Remove a file from the graph index.
async fn remove_file(
    relative_path: &str,
    file_path: &Path,
    graph: &Arc<RwLock<GraphIndex>>,
) {
    let note_name = file_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_string();

    if !note_name.is_empty() {
        let mut graph = graph.write().await;
        graph.remove_note(&note_name, Path::new(relative_path));
        tracing::debug!("Removed from graph index: {}", relative_path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embeddings::EmbeddingManager;
    use crate::index::{
        IndexHandle, IndexStore, IndexWorker, IndexWorkerConfig, build_expected_index_meta,
    };
    use std::fs;
    use tempfile::TempDir;
    use tokio_util::sync::CancellationToken;

    async fn spawn_test_worker(
        vault: &Path,
        index_dir: &Path,
    ) -> (IndexHandle, IndexWorkerHandle) {
        let embeddings = Arc::new(EmbeddingManager::disabled(vault));
        let meta = build_expected_index_meta(vault, &embeddings);
        let store = IndexStore::open(index_dir, &meta).unwrap();
        let handle = IndexHandle::new(store);
        let guard = handle.lock_indexing().await;
        let worker = IndexWorker::spawn(
            vault.to_path_buf(),
            handle.clone(),
            embeddings,
            IndexWorkerConfig {
                debounce_window: Duration::from_millis(50),
                ..IndexWorkerConfig::default()
            },
            CancellationToken::new(),
            guard,
        );
        handle.wait_for_indexing().await;
        (handle, worker)
    }

    #[test]
    fn test_has_hidden_component_checks_relative_path_only() {
        let vault = Path::new("/tmp/.hidden_root/vault");
        let visible = Path::new("/tmp/.hidden_root/vault/plans/note.md");
        let hidden_dir = Path::new("/tmp/.hidden_root/vault/.obsidian/workspace.md");
        let hidden_file = Path::new("/tmp/.hidden_root/vault/plans/.draft.md");

        let rel_visible = relative_vault_path(visible, vault, vault).unwrap();
        assert!(!has_hidden_component(rel_visible));

        let rel_hidden_dir = relative_vault_path(hidden_dir, vault, vault).unwrap();
        assert!(has_hidden_component(rel_hidden_dir));

        let rel_hidden_file = relative_vault_path(hidden_file, vault, vault).unwrap();
        assert!(has_hidden_component(rel_hidden_file));
    }

    #[tokio::test]
    async fn test_watcher_starts_successfully() {
        let temp_dir = TempDir::new().unwrap();
        let vault = temp_dir.path().join("vault");
        let index_dir = temp_dir.path().join("index");
        fs::create_dir_all(&vault).unwrap();
        let graph = Arc::new(RwLock::new(GraphIndex::new()));
        let (_index, worker) = spawn_test_worker(&vault, &index_dir).await;

        let watcher = VaultWatcher::start(vault, graph, Some(worker.clone()));
        assert!(watcher.is_ok());
        worker.shutdown().await;
    }

    #[tokio::test]
    async fn test_update_file_indexes_links() {
        let temp_dir = TempDir::new().unwrap();
        let file_path = temp_dir.path().join("test.md");
        fs::write(&file_path, "Links to [[Note A]] and [[Note B]]").unwrap();

        let graph = Arc::new(RwLock::new(GraphIndex::new()));

        update_file("test.md", &file_path, &graph).await.unwrap();

        let graph = graph.read().await;
        let links = graph.get_forward_links("test.md").unwrap();
        assert!(links.contains("Note A"));
        assert!(links.contains("Note B"));
    }

    #[tokio::test]
    async fn test_remove_file_clears_index() {
        let temp_dir = TempDir::new().unwrap();
        let file_path = temp_dir.path().join("test.md");

        let graph = Arc::new(RwLock::new(GraphIndex::new()));

        // First add the note
        {
            let mut g = graph.write().await;
            g.update_note(
                "test",
                PathBuf::from("test.md"),
                ["Note A"].iter().map(|s| s.to_string()).collect(),
            );
        }

        // Verify it exists
        {
            let g = graph.read().await;
            assert!(g.get_forward_links("test.md").is_some());
        }

        remove_file("test.md", &file_path, &graph).await;

        // Verify it's gone
        let g = graph.read().await;
        assert!(g.get_forward_links("test.md").is_none());
    }

    /// Deliverable 3 & Verification #3: Watcher delivers live events under a
    /// dot-prefixed `TempDir` (e.g. `.hidden_root/vault/note.md`) while still
    /// ignoring `.obsidian/` inside `relative_path`.
    #[tokio::test]
    async fn test_watcher_delivers_events_under_dot_prefixed_root_and_ignores_obsidian() {
        let temp_dir = TempDir::new().unwrap();
        let vault = temp_dir.path().join(".hidden_root").join("vault");
        let index_dir = temp_dir.path().join("index");
        fs::create_dir_all(vault.join(".obsidian")).unwrap();

        let graph = Arc::new(RwLock::new(GraphIndex::new()));
        let (index, worker) = spawn_test_worker(&vault, &index_dir).await;

        let _watcher =
            VaultWatcher::start(vault.clone(), graph.clone(), Some(worker.clone())).unwrap();

        // Give OS watcher a brief moment to settle registration.
        tokio::time::sleep(Duration::from_millis(100)).await;

        // Write both a hidden `.obsidian/secret.md` (must be ignored) and a visible `note.md`.
        fs::write(vault.join(".obsidian/secret.md"), "# Secret\n\nIgnored.\n").unwrap();
        fs::write(vault.join("note.md"), "# Visible\n\nLinks to [[Target]].\n").unwrap();

        // Poll up to 4s for notify debouncer (500ms) + worker debounce (50ms).
        let deadline = tokio::time::Instant::now() + Duration::from_secs(4);
        let mut saw_note = false;
        while tokio::time::Instant::now() < deadline {
            let stats = index.list_note_stats().await.unwrap();
            if stats.iter().any(|s| s.path == "note.md") {
                saw_note = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(
            saw_note,
            "watcher must deliver create event for note.md even under dot-prefixed ancestor `.hidden_root`"
        );

        let stats = index.list_note_stats().await.unwrap();
        assert!(
            !stats.iter().any(|s| s.path.contains(".obsidian")),
            ".obsidian/ files inside relative_path must still be ignored"
        );
        {
            let g = graph.read().await;
            let links = g.get_forward_links("note.md").expect("graph updated");
            assert!(links.contains("Target"));
            assert!(g.get_forward_links(".obsidian/secret.md").is_none());
        }

        // Delete `note.md` and verify watcher removes it from both graph and SQLite index.
        fs::remove_file(vault.join("note.md")).unwrap();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(4);
        let mut saw_deleted = false;
        while tokio::time::Instant::now() < deadline {
            let stats = index.list_note_stats().await.unwrap();
            if !stats.iter().any(|s| s.path == "note.md") {
                saw_deleted = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(saw_deleted, "watcher must propagate delete to IndexWorker");
        assert!(graph.read().await.get_forward_links("note.md").is_none());

        worker.shutdown().await;
    }

    /// Blocker 3 regression: `process_watcher_path` uses async `symlink_metadata`
    /// and ignores symlinks pointing to outside `.md` files as well as
    /// directories named `dir.md/` (never indexing either into GraphIndex or SQLite).
    #[tokio::test]
    async fn test_watcher_ignores_symlinks_and_md_directories() {
        let temp_dir = TempDir::new().unwrap();
        let vault = temp_dir.path().join("vault");
        let index_dir = temp_dir.path().join("index");
        let outside = temp_dir.path().join("outside_secret.md");
        fs::create_dir_all(vault.join("dir.md")).unwrap();
        fs::write(&outside, "# Secret\n\nLinks to [[OutsideTarget]].\n").unwrap();
        let symlink_path = vault.join("escape.md");
        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside, &symlink_path).unwrap();

        let graph = Arc::new(RwLock::new(GraphIndex::new()));
        let (index, worker) = spawn_test_worker(&vault, &index_dir).await;
        let mut mtime_cache = HashMap::new();

        #[cfg(unix)]
        process_watcher_path(
            &symlink_path,
            "escape.md",
            &graph,
            Some(&worker),
            &mut mtime_cache,
        )
        .await;
        process_watcher_path(
            &vault.join("dir.md"),
            "dir.md",
            &graph,
            Some(&worker),
            &mut mtime_cache,
        )
        .await;
        worker.flush().await;

        {
            let g = graph.read().await;
            assert!(
                g.get_forward_links("escape.md").is_none(),
                "symlink to outside .md must never be indexed into GraphIndex"
            );
            assert!(
                g.get_forward_links("dir.md").is_none(),
                "dir.md/ directory must never be indexed into GraphIndex"
            );
        }
        let stats = index.list_note_stats().await.unwrap();
        assert!(
            stats.is_empty(),
            "symlink and dir.md/ must never be indexed into SQLite; got {stats:?}"
        );

        worker.shutdown().await;
    }
}
