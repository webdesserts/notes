//! `notes` CLI: MCP server (stdio / HTTP) and P2P vault sync.
//!
//! Shared by the standalone `notes` binary and `NotesSync.app`, which dispatches
//! here when launched through a path whose file stem is `notes` (the cask
//! `binary` symlink). Only `argv[0]` decides; `args[1..]` are never inspected.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::config::{DEFAULT_ONNX_MODEL_ID, resolve_admin_token_path};
use crate::embeddings::EmbeddingManager;
use crate::embeddings::models::{
    HUGGINGFACE_BASE_URL, download_model_in, format_bytes, list_models_in, remove_model_in,
    resolve_model_dir_in, resolve_models_root_dir,
};
use crate::index::{
    IndexHandle, IndexStatus, IndexStore, IndexWorkerConfig, LocalIndexStats, RebuildSummary,
    WorkerOwnershipLock, build_expected_index_meta, rebuild_generation_into_store,
};
use crate::{
    Config, IndexOwnership, resolve_default_vault_index_dir, run_http_server,
    run_stdio_server_with_ownership,
};
use clap::Parser;
use serde::Deserialize;
use tokio_util::sync::CancellationToken;
use tracing_subscriber::{EnvFilter, fmt, prelude::*};

/// Default `:8082` control API address (`NOTES_CONTROL_LISTEN` overrides).
const DEFAULT_CONTROL_LISTEN: &str = "127.0.0.1:8082";

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#[derive(Parser)]
#[command(
    name = "notes",
    version,
    about = "Notes MCP server and P2P vault sync CLI"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Command>,
}

#[derive(clap::Subcommand)]
pub enum Command {
    /// MCP server
    Mcp {
        #[command(subcommand)]
        action: McpAction,
    },

    /// Sync daemon
    Sync {
        #[command(subcommand)]
        action: SyncAction,
    },

    /// Manage local ONNX embedding models
    Models {
        #[command(subcommand)]
        action: ModelsAction,
    },

    /// Inspect or rebuild the local hybrid search index
    Index {
        #[command(subcommand)]
        action: IndexAction,
    },

    /// Start all services (sync + MCP HTTP)
    #[cfg(feature = "sync")]
    Up {
        /// Path to the vault directory
        #[arg(long)]
        vault: PathBuf,

        /// Address for MCP HTTP to listen on
        #[arg(long, default_value = "0.0.0.0:3000")]
        listen: String,

        /// Address for the sync daemon health endpoint (optional)
        #[arg(long)]
        health_listen: Option<String>,

        /// Enable verbose logging
        #[arg(long)]
        verbose: bool,
    },
}

#[derive(clap::Subcommand)]
pub enum McpAction {
    /// Start MCP stdio transport
    Io {
        /// Path to the vault directory
        #[arg(long)]
        vault: PathBuf,
    },

    /// Start MCP HTTP server
    Up {
        /// Path to the vault directory
        #[arg(long)]
        vault: PathBuf,

        /// Address to listen on
        #[arg(long, default_value = "127.0.0.1:3000")]
        listen: String,
    },
}

#[derive(clap::Subcommand)]
pub enum SyncAction {
    /// Start sync daemon
    #[cfg(feature = "sync")]
    Up {
        /// Path to the vault directory
        #[arg(long)]
        vault: PathBuf,

        /// Address for the health endpoint (optional, e.g. 127.0.0.1:8081)
        #[arg(long)]
        health_listen: Option<String>,

        /// Path to an alternate ed25519 identity key file (default: .sync/daemon.key)
        #[arg(long)]
        identity_key: Option<std::path::PathBuf>,

        /// Start an embedded iroh relay on this address (e.g. 0.0.0.0:3340)
        #[arg(long)]
        relay_listen: Option<String>,

        /// Enable verbose logging
        #[arg(long)]
        verbose: bool,
    },

    /// Pair this device with a sync mesh on the local network
    #[cfg(feature = "sync")]
    Pair {
        /// Path to the vault directory
        #[arg(long)]
        vault: PathBuf,

        /// Device name to advertise during pairing (default: system hostname)
        #[arg(long)]
        device_name: Option<String>,
    },
}

#[derive(clap::Subcommand)]
pub enum ModelsAction {
    /// List supported and installed local ONNX models
    List,

    /// Print the resolved local directory for a model
    Path {
        /// Model ID (default: onnx-community/bge-small-en-v1.5-ONNX)
        #[arg(default_value = DEFAULT_ONNX_MODEL_ID)]
        model_id: String,
    },

    /// Download a local ONNX model from Hugging Face Hub
    Download {
        /// Model ID (default: onnx-community/bge-small-en-v1.5-ONNX)
        #[arg(default_value = DEFAULT_ONNX_MODEL_ID)]
        model_id: String,

        /// Re-download files even if they already exist locally
        #[arg(long)]
        force: bool,
    },

    /// Remove a cached local ONNX model directory
    Remove {
        /// Model ID to remove
        model_id: String,
    },
}

#[derive(clap::Subcommand)]
pub enum IndexAction {
    /// Show search index status (queries NotesSync.app daemon if running for this vault, else reads local SQLite metadata)
    Status {
        /// Path to the vault directory
        #[arg(long)]
        vault: PathBuf,
    },

    /// Rebuild the search index from scratch (routes through NotesSync.app daemon if running for this vault, else rebuilds locally)
    Rebuild {
        /// Path to the vault directory
        #[arg(long)]
        vault: PathBuf,
    },
}

// ---------------------------------------------------------------------------
// Entrypoints
// ---------------------------------------------------------------------------

/// `true` solely when `argv[0]`'s file stem is `notes`.
pub fn should_dispatch_cli(args: &[OsString]) -> bool {
    args.first()
        .and_then(|a| Path::new(a).file_stem())
        .is_some_and(|stem| stem == "notes")
}

/// Parse `args` (including `argv[0]`) and run the CLI on a fresh tokio runtime.
pub fn run_from_os_args(args: Vec<OsString>) -> anyhow::Result<()> {
    let cli = Cli::parse_from(args);
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    rt.block_on(run(cli)).map_err(|e| anyhow::anyhow!("{e}"))
}

/// Run a parsed CLI invocation.
pub async fn run(cli: Cli) -> Result<(), Box<dyn std::error::Error>> {
    match cli.command {
        // `notes` with no args → help
        None => {
            use clap::CommandFactory;
            Cli::command().print_help()?;
            println!();
            Ok(())
        }

        Some(Command::Mcp { action }) => match action {
            McpAction::Io { vault } => {
                let vault = vault.to_string_lossy().to_string();
                init_mcp_tracing();
                let config = Config::load_for_vault(&vault)?;
                let index_dir = resolve_default_vault_index_dir(&config.vault_path);
                let (ownership, worker_lock) =
                    resolve_stdio_index_ownership(&config.vault_path, &index_dir).await;
                run_stdio_server_with_ownership(config, ownership, worker_lock).await
            }

            McpAction::Up { vault, listen } => {
                let vault = vault.to_string_lossy().to_string();
                init_mcp_tracing();
                let config = Config::load_for_vault(&vault)?;
                run_http_server(config, &listen).await
            }
        },

        #[cfg(feature = "sync")]
        Some(Command::Sync { action }) => match action {
            SyncAction::Up {
                vault,
                health_listen,
                identity_key,
                relay_listen,
                verbose,
            } => {
                notes_core::runtime::init_tracing(verbose, "sync_daemon");
                sync_daemon::daemon::run(sync_daemon::daemon::DaemonRunConfig {
                    vault,
                    identity_key,
                    health_listen,
                    relay_listen,
                    advertised_relay_url: None,
                })
                .await?;
                Ok(())
            }

            SyncAction::Pair { vault, device_name } => {
                // Initialize tracing so allowlist/adoption warnings surface. The
                // pairing helpers log via `tracing`, and the CLI runs without the
                // daemon's subscriber, so without this those warnings vanish.
                notes_core::runtime::init_tracing(false, "sync_daemon");
                sync_daemon::pair::run(vault, device_name).await?;
                Ok(())
            }
        },

        #[cfg(not(feature = "sync"))]
        Some(Command::Sync { .. }) => {
            eprintln!("Sync daemon is not available in this build.");
            eprintln!("Rebuild with: cargo build --features daemon");
            std::process::exit(1);
        }

        Some(Command::Models { action }) => run_models_command(action).await,

        Some(Command::Index { action }) => run_index_command(action).await,

        #[cfg(feature = "sync")]
        Some(Command::Up {
            vault,
            listen,
            health_listen,
            verbose,
        }) => {
            notes_core::runtime::init_tracing(verbose, "notes");

            let vault_str = vault.to_string_lossy().to_string();

            let config = Config::load_for_vault(&vault_str)?;

            // Spawn sync daemon as background task
            let sync_config = sync_daemon::daemon::DaemonRunConfig {
                vault,
                identity_key: None,
                health_listen,
                relay_listen: None,
                advertised_relay_url: None,
            };
            let sync_handle = tokio::spawn(async move {
                if let Err(e) = sync_daemon::daemon::run(sync_config).await {
                    tracing::error!("Sync daemon error: {}", e);
                }
            });

            // Run MCP HTTP server on main task
            let mcp_result = run_http_server(config, &listen).await;

            // On shutdown, abort the sync daemon
            sync_handle.abort();
            mcp_result
        }
    }
}

/// Initialize tracing for MCP server (logs to stderr, respects RUST_LOG).
fn init_mcp_tracing() {
    tracing_subscriber::registry()
        .with(fmt::layer().with_writer(std::io::stderr))
        .with(EnvFilter::from_default_env())
        .init();
}

async fn run_models_command(action: ModelsAction) -> Result<(), Box<dyn std::error::Error>> {
    let models_root = resolve_models_root_dir()?;

    match action {
        ModelsAction::List => {
            let models = list_models_in(&models_root);
            println!("Models directory: {}", models_root.display());
            for model in models {
                println!("\n{}", model.id);
                if let Some(desc) = &model.description {
                    println!("  Description: {desc}");
                }
                println!("  Status:      {}", model.state.as_str());
                println!("  Path:        {}", model.path.display());
                println!("  Size:        {}", format_bytes(model.total_bytes));
                if model.files_present.is_empty() {
                    println!("  Files:       (none)");
                } else {
                    println!("  Files:       {}", model.files_present.join(", "));
                }
            }
            Ok(())
        }
        ModelsAction::Path { model_id } => {
            let dir = resolve_model_dir_in(&models_root, &model_id)?;
            println!("{}", dir.display());
            Ok(())
        }
        ModelsAction::Download { model_id, force } => {
            println!("Downloading `{model_id}` into {}...", models_root.display());
            let summary =
                download_model_in(&models_root, &model_id, HUGGINGFACE_BASE_URL, force).await?;
            println!(
                "Model `{}` ready at {} ({})",
                summary.model_id,
                summary.model_dir.display(),
                format_bytes(summary.total_bytes)
            );
            if !summary.downloaded_files.is_empty() {
                println!("  Downloaded: {}", summary.downloaded_files.join(", "));
            }
            if !summary.skipped_files.is_empty() {
                println!("  Already present: {}", summary.skipped_files.join(", "));
            }
            Ok(())
        }
        ModelsAction::Remove { model_id } => {
            let removed = remove_model_in(&models_root, &model_id)?;
            println!("Removed `{model_id}` from {}", removed.display());
            Ok(())
        }
    }
}

// ---------------------------------------------------------------------------
// `notes index` subcommands (daemon-coherent status + rebuild)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct DaemonStatusPayload {
    #[serde(default)]
    daemon_running: bool,
    #[serde(default)]
    vault_path: Option<PathBuf>,
    #[serde(default)]
    index: Option<IndexStatus>,
}

#[derive(Debug, Deserialize)]
struct DaemonRebuildPayload {
    #[serde(default)]
    ok: bool,
    #[serde(default)]
    index: Option<IndexStatus>,
    #[serde(default)]
    error: Option<String>,
}

#[derive(Debug)]
enum IndexStatusReport {
    Daemon(IndexStatus),
    Local(Option<LocalIndexStats>),
}

#[derive(Debug)]
enum IndexRebuildReport {
    Daemon(IndexStatus),
    Local {
        provider: String,
        model_id: String,
        summary: RebuildSummary,
    },
}

fn resolve_control_base_url() -> String {
    let listen = std::env::var("NOTES_CONTROL_LISTEN")
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| DEFAULT_CONTROL_LISTEN.to_string());
    if listen.starts_with("http://") || listen.starts_with("https://") {
        listen.trim_end_matches('/').to_string()
    } else {
        format!("http://{}", listen.trim_end_matches('/'))
    }
}

fn ensure_loopback_control_url(control_base_url: &str) -> Result<(), String> {
    let url = reqwest::Url::parse(control_base_url)
        .map_err(|e| format!("Invalid control URL '{control_base_url}': {e}"))?;
    let is_loopback = match url.host_str() {
        Some(host) if host.eq_ignore_ascii_case("localhost") => true,
        Some(host) => {
            let unbracketed = host
                .strip_prefix('[')
                .and_then(|h| h.strip_suffix(']'))
                .unwrap_or(host);
            unbracketed
                .parse::<std::net::IpAddr>()
                .is_ok_and(|ip| ip.is_loopback())
        }
        None => false,
    };
    if !is_loopback {
        return Err(format!(
            "Refusing to send admin token to non-loopback control URL '{control_base_url}'. \
             Set NOTES_CONTROL_LISTEN to a loopback address (127.0.0.1, ::1, or localhost)."
        ));
    }
    Ok(())
}

fn canonical_vault_path(path: &Path) -> PathBuf {
    let expanded = notes_core::runtime::expand_tilde(&path.to_string_lossy());
    std::fs::canonicalize(&expanded).unwrap_or(expanded)
}

/// Probe `:8082/status` and return the daemon payload ONLY when the daemon is
/// running and serving the exact same canonical vault path.
async fn probe_matching_daemon(
    control_base_url: &str,
    target_vault: &Path,
) -> Option<DaemonStatusPayload> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_millis(1500))
        .build()
        .ok()?;
    let url = format!("{}/status", control_base_url.trim_end_matches('/'));
    let resp = client.get(&url).send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let body = resp.text().await.ok()?;
    let payload: DaemonStatusPayload = serde_json::from_str(&body).ok()?;
    if !payload.daemon_running {
        return None;
    }
    let daemon_vault = payload.vault_path.as_deref()?;
    if canonical_vault_path(daemon_vault) != canonical_vault_path(target_vault) {
        return None;
    }
    Some(payload)
}

/// Decide whether `notes mcp io` should run in [`IndexOwnership::ExternalDaemon`]
/// (delegating background indexing to a running `NotesSync.app` or peer `notes mcp io`)
/// or acquire `<index_dir>/worker.lock` and run in [`IndexOwnership::Owned`].
async fn resolve_stdio_index_ownership(
    vault_path: &Path,
    index_dir: &Path,
) -> (IndexOwnership, Option<WorkerOwnershipLock>) {
    let control_base_url = resolve_control_base_url();
    resolve_stdio_index_ownership_with_control_url(vault_path, index_dir, &control_base_url).await
}

async fn resolve_stdio_index_ownership_with_control_url(
    vault_path: &Path,
    index_dir: &Path,
    control_base_url: &str,
) -> (IndexOwnership, Option<WorkerOwnershipLock>) {
    if probe_matching_daemon(control_base_url, vault_path)
        .await
        .is_some_and(|d| d.index.is_some())
    {
        tracing::info!(
            vault = %vault_path.display(),
            control_url = %control_base_url,
            "Detected running Notes daemon for vault; starting stdio MCP in ExternalDaemon mode"
        );
        return (IndexOwnership::ExternalDaemon, None);
    }

    let dir = index_dir.to_path_buf();
    match tokio::task::spawn_blocking(move || WorkerOwnershipLock::try_acquire(&dir)).await {
        Ok(Ok(Some(lock))) => (IndexOwnership::Owned, Some(lock)),
        Ok(Ok(None)) => {
            tracing::info!(
                vault = %vault_path.display(),
                index_dir = %index_dir.display(),
                "Another process holds worker.lock for vault; starting stdio MCP in ExternalDaemon mode"
            );
            (IndexOwnership::ExternalDaemon, None)
        }
        Ok(Err(err)) => {
            tracing::warn!(
                index_dir = %index_dir.display(),
                error = %err,
                "Failed to check worker.lock; falling back to Owned mode"
            );
            (IndexOwnership::Owned, None)
        }
        Err(err) => {
            tracing::warn!(
                index_dir = %index_dir.display(),
                error = %err,
                "worker.lock probe task panicked; falling back to Owned mode"
            );
            (IndexOwnership::Owned, None)
        }
    }
}

async fn query_index_status(
    vault_path: &Path,
    control_base_url: &str,
    index_dir: &Path,
) -> Result<IndexStatusReport, Box<dyn std::error::Error>> {
    if let Some(daemon) = probe_matching_daemon(control_base_url, vault_path).await
        && let Some(index) = daemon.index
    {
        return Ok(IndexStatusReport::Daemon(index));
    }

    let dir = index_dir.to_path_buf();
    let local = tokio::task::spawn_blocking(move || IndexStore::inspect(&dir)).await??;
    Ok(IndexStatusReport::Local(local))
}

async fn trigger_index_rebuild(
    config: &Config,
    control_base_url: &str,
    admin_token_path: Option<&Path>,
    index_dir: &Path,
) -> Result<IndexRebuildReport, Box<dyn std::error::Error>> {
    if probe_matching_daemon(control_base_url, &config.vault_path)
        .await
        .is_some()
    {
        ensure_loopback_control_url(control_base_url)?;

        let token_path = admin_token_path.ok_or_else(|| {
            "A live daemon is serving this vault, but no admin.token path could be resolved; \
             refusing offline index rebuild to prevent split-brain."
                .to_string()
        })?;
        let raw_token = tokio::fs::read_to_string(token_path)
            .await
            .map_err(|err| {
                format!(
                    "A live daemon is serving this vault, but admin token at '{}' could not be \
                     read ({err}); refusing offline index rebuild to prevent split-brain.",
                    token_path.display()
                )
            })?;
        let token = raw_token.trim();
        if token.is_empty() {
            return Err(format!(
                "A live daemon is serving this vault, but admin token at '{}' is empty; \
                 refusing offline index rebuild to prevent split-brain.",
                token_path.display()
            )
            .into());
        }

        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(300))
            .build()?;
        let url = format!("{}/index/rebuild", control_base_url.trim_end_matches('/'));
        let resp = client
            .post(&url)
            .header(reqwest::header::AUTHORIZATION, format!("Bearer {token}"))
            .send()
            .await?;
        let status = resp.status();
        let body = resp.text().await?;
        let payload: Option<DaemonRebuildPayload> = serde_json::from_str(&body).ok();
        return match (status.is_success(), payload) {
            (
                true,
                Some(DaemonRebuildPayload {
                    ok: true,
                    index: Some(index),
                    ..
                }),
            ) => Ok(IndexRebuildReport::Daemon(index)),
            (_, payload) => {
                let err_detail = payload
                    .and_then(|p| p.error)
                    .unwrap_or_else(|| format!("HTTP {status}: {body}"));
                Err(format!("Daemon index rebuild failed: {err_detail}").into())
            }
        };
    }

    // Offline local DB generation rebuild fallback.
    let embeddings = EmbeddingManager::from_config(&config.vault_path, &config.embeddings);
    if embeddings.is_enabled() {
        embeddings.initialize().await?;
    }
    let expected_meta = build_expected_index_meta(&config.vault_path, &embeddings);
    let open_dir = index_dir.to_path_buf();
    let open_meta = expected_meta.clone();
    let store = tokio::task::spawn_blocking(move || IndexStore::open(&open_dir, &open_meta))
        .await??;
    let index = IndexHandle::new(store);
    let worker_cfg = IndexWorkerConfig {
        embed_batch_size: config.embeddings.batch_size.max(1),
        ..IndexWorkerConfig::default()
    };
    let summary = rebuild_generation_into_store(
        &config.vault_path,
        &index,
        &embeddings,
        expected_meta.clone(),
        &worker_cfg,
        &CancellationToken::new(),
    )
    .await
    .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
    let _ = index.checkpoint_wal().await;

    Ok(IndexRebuildReport::Local {
        provider: expected_meta.provider_id,
        model_id: expected_meta.model_id,
        summary,
    })
}

async fn run_index_command(action: IndexAction) -> Result<(), Box<dyn std::error::Error>> {
    let control_base_url = resolve_control_base_url();

    match action {
        IndexAction::Status { vault } => {
            let vault_expanded = notes_core::runtime::expand_tilde(&vault.to_string_lossy());
            let index_dir = resolve_default_vault_index_dir(&vault_expanded);
            match query_index_status(&vault_expanded, &control_base_url, &index_dir).await? {
                IndexStatusReport::Daemon(status) => {
                    println!("Source:         daemon ({control_base_url})");
                    println!("Vault:          {}", canonical_vault_path(&vault_expanded).display());
                    println!("State:          {}", status.state.as_str());
                    println!("Indexed notes:  {}", status.indexed_notes);
                    println!("Indexed chunks: {}", status.indexed_chunks);
                    println!("Pending jobs:   {}", status.pending_jobs);
                    println!("Provider:       {}", status.provider);
                    println!("Model ID:       {}", status.model_id);
                    if let Some(err) = status.last_error {
                        println!("Last error:     {err}");
                    }
                }
                IndexStatusReport::Local(Some(stats)) => {
                    println!("Source:         local SQLite (daemon not active for this vault)");
                    println!("Vault:          {}", stats.meta.vault_canonical_path);
                    println!("State:          offline");
                    println!("Indexed notes:  {}", stats.indexed_notes);
                    println!("Indexed chunks: {}", stats.indexed_chunks);
                    println!("Pending jobs:   0");
                    println!("Provider:       {}", stats.meta.provider_id);
                    println!("Model ID:       {}", stats.meta.model_id);
                    println!("Dimension:      {}", stats.meta.dim);
                    println!("Generation:     {}", stats.meta.generation);
                    println!("Database:       {}", stats.db_path.display());
                }
                IndexStatusReport::Local(None) => {
                    println!(
                        "No local search index found for {} (looked in {})",
                        canonical_vault_path(&vault_expanded).display(),
                        index_dir.display()
                    );
                }
            }
            Ok(())
        }
        IndexAction::Rebuild { vault } => {
            let vault_str = vault.to_string_lossy().to_string();
            let config = Config::load_for_vault(&vault_str)?;
            let index_dir = resolve_default_vault_index_dir(&config.vault_path);
            let admin_token_path = resolve_admin_token_path().ok();

            match trigger_index_rebuild(
                &config,
                &control_base_url,
                admin_token_path.as_deref(),
                &index_dir,
            )
            .await?
            {
                IndexRebuildReport::Daemon(status) => {
                    println!("Rebuilt search index via live NotesSync.app daemon ({control_base_url}):");
                    println!("  State:          {}", status.state.as_str());
                    println!("  Indexed notes:  {}", status.indexed_notes);
                    println!("  Indexed chunks: {}", status.indexed_chunks);
                    println!("  Pending jobs:   {}", status.pending_jobs);
                    println!("  Provider:       {}", status.provider);
                    println!("  Model ID:       {}", status.model_id);
                }
                IndexRebuildReport::Local {
                    provider,
                    model_id,
                    summary,
                } => {
                    println!("Rebuilt local search index offline:");
                    println!("  Generation:     {}", summary.generation);
                    println!("  Indexed notes:  {}", summary.indexed_notes);
                    println!("  Indexed chunks: {}", summary.indexed_chunks);
                    println!("  Provider:       {provider}");
                    println!("  Model ID:       {model_id}");
                }
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(v: &[&str]) -> Vec<OsString> {
        v.iter().map(OsString::from).collect()
    }

    #[test]
    fn dispatches_only_on_argv0_stem() {
        assert!(should_dispatch_cli(&args(&["notes"])));
        assert!(should_dispatch_cli(&args(&[
            "/opt/homebrew/bin/notes",
            "mcp"
        ])));
        assert!(!should_dispatch_cli(&args(&[
            "/Applications/NotesSync.app/Contents/MacOS/desktop",
            "notes"
        ])));
        assert!(!should_dispatch_cli(&args(&["notes-sync"])));
        assert!(!should_dispatch_cli(&[]));
    }

    #[test]
    fn cli_parses_version_and_subcommands() {
        use clap::CommandFactory;
        Cli::command().debug_assert();
        assert!(Cli::try_parse_from(["notes", "--version"]).is_err());
        assert!(Cli::try_parse_from(["notes", "mcp", "io", "--vault", "/tmp/v"]).is_ok());

        // `notes models` subcommands
        let parsed = Cli::try_parse_from(["notes", "models", "list"]).unwrap();
        assert!(matches!(
            parsed.command,
            Some(Command::Models {
                action: ModelsAction::List
            })
        ));

        let parsed = Cli::try_parse_from(["notes", "models", "path"]).unwrap();
        match parsed.command {
            Some(Command::Models {
                action: ModelsAction::Path { model_id },
            }) => assert_eq!(model_id, DEFAULT_ONNX_MODEL_ID),
            _ => panic!("expected ModelsAction::Path"),
        }

        let parsed = Cli::try_parse_from(["notes", "models", "download", "--force"]).unwrap();
        match parsed.command {
            Some(Command::Models {
                action: ModelsAction::Download { model_id, force },
            }) => {
                assert_eq!(model_id, DEFAULT_ONNX_MODEL_ID);
                assert!(force);
            }
            _ => panic!("expected ModelsAction::Download"),
        }

        let parsed = Cli::try_parse_from([
            "notes",
            "models",
            "remove",
            "onnx-community/bge-small-en-v1.5-ONNX",
        ])
        .unwrap();
        match parsed.command {
            Some(Command::Models {
                action: ModelsAction::Remove { model_id },
            }) => assert_eq!(model_id, DEFAULT_ONNX_MODEL_ID),
            _ => panic!("expected ModelsAction::Remove"),
        }

        // `notes models remove` requires a model_id
        assert!(Cli::try_parse_from(["notes", "models", "remove"]).is_err());

        // `notes index` subcommands
        let parsed =
            Cli::try_parse_from(["notes", "index", "status", "--vault", "/tmp/v"]).unwrap();
        assert!(matches!(
            parsed.command,
            Some(Command::Index {
                action: IndexAction::Status { .. }
            })
        ));
        let parsed =
            Cli::try_parse_from(["notes", "index", "rebuild", "--vault", "/tmp/v"]).unwrap();
        assert!(matches!(
            parsed.command,
            Some(Command::Index {
                action: IndexAction::Rebuild { .. }
            })
        ));
    }

    #[tokio::test]
    async fn index_cli_routes_to_matching_daemon_and_falls_back_when_mismatched_or_offline() {
        use axum::{Json, Router, extract::State, http::HeaderMap, http::StatusCode, routing};
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let dir = tempfile::tempdir().unwrap();
        let vault_a = dir.path().join("vault-a");
        let vault_b = dir.path().join("vault-b");
        let index_a = dir.path().join("index-a");
        let index_b = dir.path().join("index-b");
        let token_path = dir.path().join("admin.token");
        std::fs::create_dir_all(&vault_a).unwrap();
        std::fs::create_dir_all(&vault_b).unwrap();
        std::fs::write(vault_a.join("a.md"), "# A\n\nAlpha note.\n").unwrap();
        std::fs::write(vault_b.join("b.md"), "# B\n\nBeta note.\n").unwrap();
        let token = "c".repeat(64);
        std::fs::write(&token_path, &token).unwrap();

        #[derive(Clone)]
        struct MockDaemon {
            vault: PathBuf,
            token: String,
            rebuild_hits: Arc<AtomicUsize>,
        }

        let state = MockDaemon {
            vault: vault_a.clone(),
            token: token.clone(),
            rebuild_hits: Arc::new(AtomicUsize::new(0)),
        };

        let app = Router::new()
            .route(
                "/status",
                routing::get(|State(s): State<MockDaemon>| async move {
                    Json(serde_json::json!({
                        "ok": true,
                        "daemon_running": true,
                        "vault_path": s.vault,
                        "index": {
                            "state": "idle",
                            "indexed_notes": 7,
                            "indexed_chunks": 21,
                            "pending_jobs": 2,
                            "provider": "mock-daemon",
                            "model_id": "mock-v1",
                            "last_error": null
                        }
                    }))
                }),
            )
            .route(
                "/index/rebuild",
                routing::post(|State(s): State<MockDaemon>, headers: HeaderMap| async move {
                    let expected = format!("Bearer {}", s.token);
                    let got = headers
                        .get(axum::http::header::AUTHORIZATION)
                        .and_then(|v| v.to_str().ok());
                    if got != Some(expected.as_str()) {
                        return (
                            StatusCode::UNAUTHORIZED,
                            Json(serde_json::json!({ "ok": false, "error": "unauthorized" })),
                        );
                    }
                    s.rebuild_hits.fetch_add(1, Ordering::SeqCst);
                    (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "ok": true,
                            "index": {
                                "state": "idle",
                                "indexed_notes": 7,
                                "indexed_chunks": 21,
                                "pending_jobs": 0,
                                "provider": "mock-daemon",
                                "model_id": "mock-v1",
                                "last_error": null
                            }
                        })),
                    )
                }),
            )
            .with_state(state.clone());

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{addr}");
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        // 1. Matching canonical vault -> `status` reads live daemon metrics.
        match query_index_status(&vault_a, &base_url, &index_a)
            .await
            .unwrap()
        {
            IndexStatusReport::Daemon(status) => {
                assert_eq!(status.indexed_notes, 7);
                assert_eq!(status.indexed_chunks, 21);
                assert_eq!(status.pending_jobs, 2);
                assert_eq!(status.provider, "mock-daemon");
            }
            other => panic!("expected daemon status for matching vault, got {other:?}"),
        }

        // 2. Matching canonical vault + readable admin.token -> `rebuild` calls POST /index/rebuild.
        let cfg_a = Config {
            vault_path: vault_a.clone(),
            vault_name: "vault-a".to_string(),
            embeddings: crate::EmbeddingConfig {
                provider: crate::EmbeddingProviderKind::Disabled,
                ..crate::EmbeddingConfig::default()
            },
            search: crate::SearchConfig::default(),
        };
        match trigger_index_rebuild(&cfg_a, &base_url, Some(&token_path), &index_a)
            .await
            .unwrap()
        {
            IndexRebuildReport::Daemon(status) => {
                assert_eq!(status.indexed_notes, 7);
                assert_eq!(status.pending_jobs, 0);
            }
            other => panic!("expected daemon rebuild for matching vault, got {other:?}"),
        }
        assert_eq!(state.rebuild_hits.load(Ordering::SeqCst), 1);

        // 3. Mismatched vault (`vault_b` while daemon serves `vault_a`) -> offline local rebuild
        //    and local SQLite status inspection (never hitting daemon rebuild!).
        let cfg_b = Config {
            vault_path: vault_b.clone(),
            vault_name: "vault-b".to_string(),
            embeddings: crate::EmbeddingConfig {
                provider: crate::EmbeddingProviderKind::Disabled,
                ..crate::EmbeddingConfig::default()
            },
            search: crate::SearchConfig::default(),
        };
        match trigger_index_rebuild(&cfg_b, &base_url, Some(&token_path), &index_b)
            .await
            .unwrap()
        {
            IndexRebuildReport::Local { summary, .. } => {
                assert_eq!(summary.indexed_notes, 1);
                assert!(summary.indexed_chunks >= 1);
                assert!(summary.generation >= 2);
            }
            other => panic!("expected offline local rebuild for mismatched vault, got {other:?}"),
        }
        assert_eq!(
            state.rebuild_hits.load(Ordering::SeqCst),
            1,
            "mismatched vault must NOT trigger daemon rebuild"
        );

        match query_index_status(&vault_b, &base_url, &index_b)
            .await
            .unwrap()
        {
            IndexStatusReport::Local(Some(stats)) => {
                assert_eq!(stats.indexed_notes, 1);
                assert_eq!(stats.meta.provider_id, "disabled");
            }
            other => panic!("expected local SQLite stats for mismatched vault, got {other:?}"),
        }

        server_task.abort();
    }

    /// Blocker 4 + Cleanup #6 regression:
    /// 1. `canonical_vault_path` expands `~` so daemon-reported `~/...` matches
    ///    canonical `/Users/...` (and vice versa).
    /// 2. When a matching live daemon is running, `trigger_index_rebuild` MUST
    ///    refuse (naming `token_path`) instead of silently falling back to an
    ///    offline generation swap when `admin.token` is missing or empty.
    /// 3. `ensure_loopback_control_url` rejects non-loopback control URLs.
    #[tokio::test]
    async fn cli_refuses_offline_fallback_on_live_daemon_and_expands_tilde() {
        let tmp = tempfile::TempDir::new().unwrap();
        let vault = tmp.path().join("vault");
        let index_dir = tmp.path().join("index");
        std::fs::create_dir_all(&vault).unwrap();
        std::fs::write(vault.join("note.md"), "# Note\n\nBody.\n").unwrap();

        // 1. Tilde expansion matches `$HOME` canonical path.
        if let Some(home) = std::env::home_dir() {
            assert_eq!(
                canonical_vault_path(Path::new("~")),
                canonical_vault_path(&home)
            );
            assert_eq!(
                canonical_vault_path(Path::new("~/nonexistent-vault-check")),
                home.join("nonexistent-vault-check")
            );
        }

        // 2. Loopback guard accepts loopback and rejects remote hosts.
        assert!(ensure_loopback_control_url("http://127.0.0.1:8082").is_ok());
        assert!(ensure_loopback_control_url("http://localhost:8082").is_ok());
        assert!(ensure_loopback_control_url("http://[::1]:8082").is_ok());
        assert!(ensure_loopback_control_url("http://192.168.1.50:8082").is_err());
        assert!(ensure_loopback_control_url("http://example.com:8082").is_err());

        // 3. Spin up a mock daemon reporting `vault` as active.
        let daemon_vault = vault.clone();
        let app = axum::Router::new().route(
            "/status",
            axum::routing::get(move || {
                let v = daemon_vault.clone();
                async move {
                    axum::Json(serde_json::json!({
                        "daemon_running": true,
                        "vault_path": v,
                        "index": {
                            "state": "idle",
                            "indexed_notes": 1,
                            "indexed_chunks": 1,
                            "pending_jobs": 0,
                            "provider": "mock-daemon",
                            "model_id": "mock",
                            "last_error": null
                        }
                    }))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{addr}");
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let cfg = Config {
            vault_path: vault.clone(),
            vault_name: "vault".to_string(),
            embeddings: crate::EmbeddingConfig {
                provider: crate::EmbeddingProviderKind::Disabled,
                ..crate::EmbeddingConfig::default()
            },
            search: crate::SearchConfig::default(),
        };

        // Missing admin.token -> error naming token_path, NO offline DB created.
        let missing_token = tmp.path().join("missing-admin.token");
        let err = trigger_index_rebuild(&cfg, &base_url, Some(&missing_token), &index_dir)
            .await
            .expect_err("must refuse offline rebuild when live daemon is running and token is missing");
        let err_msg = err.to_string();
        assert!(
            err_msg.contains(&missing_token.display().to_string()),
            "error must name missing token_path; got: {err_msg}"
        );
        assert!(
            !index_dir.exists(),
            "must NOT create offline SQLite index when refusing split-brain"
        );

        // Empty admin.token -> error naming token_path, NO offline DB created.
        let empty_token = tmp.path().join("empty-admin.token");
        std::fs::write(&empty_token, "   \n").unwrap();
        let err = trigger_index_rebuild(&cfg, &base_url, Some(&empty_token), &index_dir)
            .await
            .expect_err("must refuse offline rebuild when live daemon is running and token is empty");
        let err_msg = err.to_string();
        assert!(
            err_msg.contains(&empty_token.display().to_string()),
            "error must name empty token_path; got: {err_msg}"
        );
        assert!(
            !index_dir.exists(),
            "must NOT create offline SQLite index when refusing split-brain"
        );

        server_task.abort();
    }

    #[tokio::test]
    async fn resolve_stdio_index_ownership_honors_worker_lock_and_daemon_index_presence() {
        let tmp = tempfile::TempDir::new().unwrap();
        let vault = tmp.path().join("vault");
        let index_dir = tmp.path().join("index");
        std::fs::create_dir_all(&vault).unwrap();

        // Reserve an ephemeral port and drop the listener so we never hit a live `:8082` daemon.
        let closed_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let dead_url = format!("http://{}", closed_listener.local_addr().unwrap());
        drop(closed_listener);

        // 1. Lock-free + no daemon -> Owned(Some(lock)).
        let (ownership_first, lock_first) =
            resolve_stdio_index_ownership_with_control_url(&vault, &index_dir, &dead_url).await;
        assert_eq!(ownership_first, IndexOwnership::Owned);
        assert!(
            lock_first.is_some(),
            "lock-free stdio startup must acquire and return WorkerOwnershipLock"
        );

        // 2. Lock-held + no daemon -> ExternalDaemon(None).
        let (ownership_second, lock_second) =
            resolve_stdio_index_ownership_with_control_url(&vault, &index_dir, &dead_url).await;
        assert_eq!(ownership_second, IndexOwnership::ExternalDaemon);
        assert!(
            lock_second.is_none(),
            "contended worker.lock must fall back to ExternalDaemon(None)"
        );

        drop(lock_first);

        // 3. Matching daemon with `index: null` must fall through to `WorkerOwnershipLock`.
        let vault_for_null = vault.clone();
        let null_index_app = axum::Router::new().route(
            "/status",
            axum::routing::get(move || {
                let v = vault_for_null.clone();
                async move {
                    axum::Json(serde_json::json!({
                        "daemon_running": true,
                        "vault_path": v,
                        "index": null
                    }))
                }
            }),
        );
        let null_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let null_url = format!("http://{}", null_listener.local_addr().unwrap());
        let null_server = tokio::spawn(async move {
            let _ = axum::serve(null_listener, null_index_app).await;
        });

        let (ownership_null, lock_null) =
            resolve_stdio_index_ownership_with_control_url(&vault, &index_dir, &null_url).await;
        assert_eq!(
            ownership_null,
            IndexOwnership::Owned,
            "daemon with index: null must fall through to worker.lock acquisition"
        );
        assert!(lock_null.is_some());
        drop(lock_null);
        null_server.abort();

        // 4. Matching daemon with active `index` -> ExternalDaemon(None) even when lock is free.
        let vault_for_active = vault.clone();
        let active_index_app = axum::Router::new().route(
            "/status",
            axum::routing::get(move || {
                let v = vault_for_active.clone();
                async move {
                    axum::Json(serde_json::json!({
                        "daemon_running": true,
                        "vault_path": v,
                        "index": {
                            "state": "idle",
                            "indexed_notes": 1,
                            "indexed_chunks": 1,
                            "pending_jobs": 0,
                            "provider": "mock-daemon",
                            "model_id": "mock",
                            "last_error": null
                        }
                    }))
                }
            }),
        );
        let active_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let active_url = format!("http://{}", active_listener.local_addr().unwrap());
        let active_server = tokio::spawn(async move {
            let _ = axum::serve(active_listener, active_index_app).await;
        });

        let (ownership_active, lock_active) =
            resolve_stdio_index_ownership_with_control_url(&vault, &index_dir, &active_url).await;
        assert_eq!(ownership_active, IndexOwnership::ExternalDaemon);
        assert!(lock_active.is_none());
        active_server.abort();
    }
}
