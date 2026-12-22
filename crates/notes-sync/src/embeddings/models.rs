//! Local ONNX embedding model storage, discovery, download, and safe removal.
//!
//! Models are stored under `~/.local/state/notes/models/<sanitized-model-id>/`
//! (resolved via `app-config` with `NOTES_MODEL_DIR` and `NOTES_XDG_*`
//! overrides) with `0700` directories and `0600` files, written atomically via
//! same-directory temp files + rename.

use std::collections::BTreeSet;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use app_config::{AppPaths, ResolveOptions};
use futures_util::StreamExt;
use sha2::{Digest, Sha256};
use tempfile::NamedTempFile;

use crate::config::{
    DEFAULT_ONNX_DIM, DEFAULT_ONNX_MAX_TOKENS, DEFAULT_ONNX_MODEL_ID, NOTES_MODEL_DIR_ENV,
    NOTES_XDG_ENV_PREFIX,
};

/// Default Hugging Face Hub base URL used by `notes models download`.
pub const HUGGINGFACE_BASE_URL: &str = "https://huggingface.co";

/// Supported local ONNX model specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelSpec {
    /// Canonical Hugging Face model ID (e.g. `"onnx-community/bge-small-en-v1.5-ONNX"`).
    pub id: &'static str,
    /// Short human-readable summary.
    pub description: &'static str,
    /// Output embedding dimension.
    pub dim: usize,
    /// Default max sequence length in tokens.
    pub max_tokens: usize,
    /// Required repository-relative files to download.
    pub files: &'static [&'static str],
}

/// Supported local ONNX models (first entry is the default Gate G1 winner).
pub const SUPPORTED_MODELS: &[ModelSpec] = &[ModelSpec {
    id: DEFAULT_ONNX_MODEL_ID,
    description: "BGE-small-en-v1.5 Q8 ONNX (384-dim, 512-tok, CLS pooling)",
    dim: DEFAULT_ONNX_DIM,
    max_tokens: DEFAULT_ONNX_MAX_TOKENS,
    files: &[
        "onnx/model_quantized.onnx",
        "onnx/model_quantized.onnx_data",
        "tokenizer.json",
        "config.json",
    ],
}];

/// Typed errors for local model storage and CLI management.
#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error("failed to resolve local models directory: {0}")]
    ResolvePaths(String),

    #[error("invalid model ID `{model_id}`: {reason}")]
    InvalidModelId { model_id: String, reason: String },

    #[error("unsupported model `{model_id}`; supported models: {supported}")]
    UnsupportedModel { model_id: String, supported: String },

    #[error("I/O error during {context} ({path}): {source}")]
    Io {
        context: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("failed to download `{url}`: {reason}")]
    Download { url: String, reason: String },

    #[error("refusing unsafe model path `{path}`")]
    UnsafePath { path: PathBuf },

    #[error("model `{model_id}` is not installed at `{path}`")]
    NotInstalled { model_id: String, path: PathBuf },
}

/// Resolved on-disk assets for a local ONNX embedding model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedOnnxFiles {
    /// Root model directory containing `tokenizer.json` (and optionally `config.json`).
    pub model_dir: PathBuf,
    /// Path to the `.onnx` weights file.
    pub model_path: PathBuf,
    /// Path to `tokenizer.json`.
    pub tokenizer_path: PathBuf,
    /// Optional path to `config.json`.
    pub config_path: Option<PathBuf>,
}

/// Installation state of a local model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelInstallState {
    Installed,
    Partial,
    NotInstalled,
}

impl ModelInstallState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Installed => "installed",
            Self::Partial => "partial",
            Self::NotInstalled => "not installed",
        }
    }
}

/// Summary of a model returned by [`list_models_in`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelStatus {
    pub id: String,
    pub description: Option<String>,
    pub path: PathBuf,
    pub state: ModelInstallState,
    pub files_present: Vec<String>,
    pub total_bytes: u64,
}

/// Summary of a completed model download.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadSummary {
    pub model_id: String,
    pub model_dir: PathBuf,
    pub downloaded_files: Vec<String>,
    pub skipped_files: Vec<String>,
    pub total_bytes: u64,
}

/// Look up a supported model specification by canonical ID.
pub fn find_model_spec(model_id: &str) -> Option<&'static ModelSpec> {
    SUPPORTED_MODELS.iter().find(|spec| spec.id == model_id)
}

/// Validate a Hugging Face model ID and map it to a single safe directory name.
///
/// Rejects path traversal (`..`), absolute paths, backslashes, NUL bytes,
/// leading dots, and characters outside `[A-Za-z0-9._/-]`.
pub fn validate_and_sanitize_model_id(model_id: &str) -> Result<String, ModelError> {
    let trimmed = model_id.trim();
    if trimmed.is_empty() {
        return Err(ModelError::InvalidModelId {
            model_id: model_id.to_string(),
            reason: "model ID must not be empty".to_string(),
        });
    }
    if trimmed.starts_with('/') || trimmed.ends_with('/') || trimmed.contains("//") {
        return Err(ModelError::InvalidModelId {
            model_id: model_id.to_string(),
            reason: "model ID must not start/end with `/` or contain `//`".to_string(),
        });
    }
    if trimmed.contains('\\') || trimmed.contains('\0') {
        return Err(ModelError::InvalidModelId {
            model_id: model_id.to_string(),
            reason: "model ID contains forbidden path characters".to_string(),
        });
    }

    let segments: Vec<&str> = trimmed.split('/').collect();
    if segments.len() > 2 {
        return Err(ModelError::InvalidModelId {
            model_id: model_id.to_string(),
            reason: "model ID must be `<name>` or `<org>/<name>`".to_string(),
        });
    }

    for seg in &segments {
        if seg.is_empty() || *seg == "." || *seg == ".." || seg.starts_with('.') {
            return Err(ModelError::InvalidModelId {
                model_id: model_id.to_string(),
                reason: format!("invalid path segment `{seg}`"),
            });
        }
        if !seg
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        {
            return Err(ModelError::InvalidModelId {
                model_id: model_id.to_string(),
                reason: "model ID may only contain ASCII letters, digits, `.`, `_`, `-`, and `/`"
                    .to_string(),
            });
        }
    }

    let sanitized = segments.join("--");
    debug_assert!(!sanitized.contains('/'));
    debug_assert!(!sanitized.contains('\\'));
    debug_assert!(sanitized != "." && sanitized != "..");
    Ok(sanitized)
}

/// Resolve the root directory where local ONNX models are stored.
///
/// Precedence:
/// 1. `NOTES_MODEL_DIR` environment variable (if set and non-empty).
/// 2. `~/.local/state/notes/models` via `app-config` (respecting `NOTES_XDG_STATE_DIR`).
pub fn resolve_models_root_dir() -> Result<PathBuf, ModelError> {
    resolve_models_root_dir_with(|key| std::env::var(key).ok())
}

/// Pure helper for [`resolve_models_root_dir`] with an injectable env lookup.
pub fn resolve_models_root_dir_with(
    env_lookup: impl Fn(&str) -> Option<String>,
) -> Result<PathBuf, ModelError> {
    if let Some(raw) = env_lookup(NOTES_MODEL_DIR_ENV)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    {
        return Ok(notes_core::runtime::expand_tilde(&raw));
    }

    let app = AppPaths::resolve_with(
        "notes",
        &ResolveOptions::new().env_prefix(NOTES_XDG_ENV_PREFIX),
    )
    .map_err(|err| ModelError::ResolvePaths(err.to_string()))?;
    Ok(app.state_dir().join("models"))
}

/// Resolve the directory for `model_id` inside `models_root`.
pub fn resolve_model_dir_in(models_root: &Path, model_id: &str) -> Result<PathBuf, ModelError> {
    let sanitized = validate_and_sanitize_model_id(model_id)?;
    Ok(models_root.join(sanitized))
}

/// Resolve the directory (or explicit `.onnx` file path) for `model_id`, honoring
/// an explicit `EmbeddingConfig.model_path` override when present.
pub fn resolve_model_location(
    model_id: &str,
    explicit_model_path: Option<&Path>,
) -> Result<PathBuf, ModelError> {
    if let Some(path) = explicit_model_path {
        return Ok(path.to_path_buf());
    }
    let root = resolve_models_root_dir()?;
    resolve_model_dir_in(&root, model_id)
}

fn is_non_empty_file(path: &Path) -> bool {
    fs::metadata(path).is_ok_and(|meta| meta.is_file() && meta.len() > 0)
}

/// Locate the ONNX model file, `tokenizer.json`, and optional `config.json`
/// inside a model directory (or from an explicit `.onnx` file path).
///
/// Checks both `<dir>/onnx/model_quantized.onnx` and `<dir>/model_quantized.onnx`
/// (as well as unquantized `onnx/model.onnx` / `model.onnx` fallbacks),
/// requiring non-empty regular files.
pub fn find_onnx_model_files(path: &Path) -> Option<ResolvedOnnxFiles> {
    if is_non_empty_file(path) && path.extension().and_then(|e| e.to_str()) == Some("onnx") {
        let parent = path.parent()?;
        let model_dir = if parent.file_name().and_then(|n| n.to_str()) == Some("onnx") {
            parent.parent().unwrap_or(parent)
        } else {
            parent
        };
        let tokenizer_path = [
            model_dir.join("tokenizer.json"),
            parent.join("tokenizer.json"),
        ]
        .into_iter()
        .find(|p| is_non_empty_file(p))?;
        let config_path = [model_dir.join("config.json"), parent.join("config.json")]
            .into_iter()
            .find(|p| is_non_empty_file(p));
        return Some(ResolvedOnnxFiles {
            model_dir: model_dir.to_path_buf(),
            model_path: path.to_path_buf(),
            tokenizer_path,
            config_path,
        });
    }

    if !path.is_dir() {
        return None;
    }

    let model_path = [
        path.join("onnx").join("model_quantized.onnx"),
        path.join("model_quantized.onnx"),
        path.join("onnx").join("model.onnx"),
        path.join("model.onnx"),
    ]
    .into_iter()
    .find(|p| is_non_empty_file(p))?;

    let tokenizer_path = path.join("tokenizer.json");
    if !is_non_empty_file(&tokenizer_path) {
        return None;
    }

    let config_path = Some(path.join("config.json")).filter(|p| is_non_empty_file(p));

    Some(ResolvedOnnxFiles {
        model_dir: path.to_path_buf(),
        model_path,
        tokenizer_path,
        config_path,
    })
}

/// Locate and validate ONNX model assets for `model_id` at `location`.
///
/// For known catalog models ([`find_model_spec`]), requires every file declared
/// in [`ModelSpec::files`] (including external weight sidecars such as
/// `onnx/model_quantized.onnx_data`) to exist as a non-empty regular file under
/// the resolved model directory. For unlisted/custom models, preserves generic
/// `.onnx` + `tokenizer.json` discovery (requiring non-empty regular files).
pub fn find_onnx_model_files_for_model(
    model_id: &str,
    location: &Path,
) -> Option<ResolvedOnnxFiles> {
    let resolved = find_onnx_model_files(location)?;
    if let Some(spec) = find_model_spec(model_id)
        && !spec
            .files
            .iter()
            .all(|rel| is_non_empty_file(&resolved.model_dir.join(rel)))
    {
        return None;
    }
    Some(resolved)
}

/// List supported models and any additional cached model directories under `models_root`.
pub fn list_models_in(models_root: &Path) -> Vec<ModelStatus> {
    let mut statuses = Vec::new();
    let mut known_dirs = BTreeSet::new();

    for spec in SUPPORTED_MODELS {
        let Ok(sanitized) = validate_and_sanitize_model_id(spec.id) else {
            continue;
        };
        known_dirs.insert(sanitized.clone());
        let dir = models_root.join(&sanitized);
        let (files_present, total_bytes) = scan_model_dir(&dir);
        let state = if find_onnx_model_files_for_model(spec.id, &dir).is_some() {
            ModelInstallState::Installed
        } else if !files_present.is_empty() {
            ModelInstallState::Partial
        } else {
            ModelInstallState::NotInstalled
        };
        statuses.push(ModelStatus {
            id: spec.id.to_string(),
            description: Some(spec.description.to_string()),
            path: dir,
            state,
            files_present,
            total_bytes,
        });
    }

    if let Ok(entries) = fs::read_dir(models_root) {
        let mut extra_dirs: Vec<(String, PathBuf)> = entries
            .flatten()
            .filter_map(|entry| {
                let path = entry.path();
                if !path.is_dir() {
                    return None;
                }
                let name = entry.file_name().to_str()?.to_string();
                if known_dirs.contains(&name) {
                    return None;
                }
                Some((name, path))
            })
            .collect();
        extra_dirs.sort_by(|a, b| a.0.cmp(&b.0));

        for (dir_name, dir_path) in extra_dirs {
            let (files_present, total_bytes) = scan_model_dir(&dir_path);
            let model_id = dir_name.replace("--", "/");
            let state = if find_onnx_model_files_for_model(&model_id, &dir_path).is_some() {
                ModelInstallState::Installed
            } else if !files_present.is_empty() {
                ModelInstallState::Partial
            } else {
                ModelInstallState::NotInstalled
            };
            statuses.push(ModelStatus {
                id: model_id,
                description: None,
                path: dir_path,
                state,
                files_present,
                total_bytes,
            });
        }
    }

    statuses
}

/// Download a supported ONNX model from Hugging Face Hub into `models_root`.
///
/// Writes each file atomically via a same-directory temp file (`0600` on Unix)
/// and creates directories with `0700` permissions on Unix.
pub async fn download_model_in(
    models_root: &Path,
    model_id: &str,
    base_url: &str,
    force: bool,
) -> Result<DownloadSummary, ModelError> {
    let spec = find_model_spec(model_id).ok_or_else(|| ModelError::UnsupportedModel {
        model_id: model_id.to_string(),
        supported: SUPPORTED_MODELS
            .iter()
            .map(|s| s.id)
            .collect::<Vec<_>>()
            .join(", "),
    })?;

    let model_dir = resolve_model_dir_in(models_root, spec.id)?;
    ensure_private_dir(models_root)?;
    ensure_private_dir(&model_dir)?;

    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::limited(10))
        .build()
        .map_err(|err| ModelError::Download {
            url: base_url.to_string(),
            reason: err.to_string(),
        })?;

    let base = base_url.trim_end_matches('/');
    let mut downloaded_files = Vec::new();
    let mut skipped_files = Vec::new();
    let mut total_bytes: u64 = 0;

    for rel_file in spec.files {
        let dest = model_dir.join(rel_file);
        if let Some(parent) = dest.parent() {
            ensure_private_dir(parent)?;
        }

        if !force
            && let Ok(meta) = fs::metadata(&dest)
            && meta.is_file()
            && meta.len() > 0
        {
            total_bytes += meta.len();
            skipped_files.push((*rel_file).to_string());
            continue;
        }

        let url = format!("{base}/{}/resolve/main/{rel_file}", spec.id);
        let bytes = download_file_atomic(&client, &url, &dest).await?;
        total_bytes += bytes;
        downloaded_files.push((*rel_file).to_string());
    }

    Ok(DownloadSummary {
        model_id: spec.id.to_string(),
        model_dir,
        downloaded_files,
        skipped_files,
        total_bytes,
    })
}

/// Safely remove a cached model directory inside `models_root`.
///
/// Refuses invalid IDs, path traversal, and symlink targets that could escape
/// `models_root`.
pub fn remove_model_in(models_root: &Path, model_id: &str) -> Result<PathBuf, ModelError> {
    let target = resolve_model_dir_in(models_root, model_id)?;

    let meta = match fs::symlink_metadata(&target) {
        Ok(meta) => meta,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Err(ModelError::NotInstalled {
                model_id: model_id.to_string(),
                path: target,
            });
        }
        Err(source) => {
            return Err(ModelError::Io {
                context: "stat model directory",
                path: target,
                source,
            });
        }
    };

    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(ModelError::UnsafePath { path: target });
    }

    // Verify canonical parent matches canonical models_root before deletion.
    let canon_root = fs::canonicalize(models_root).map_err(|source| ModelError::Io {
        context: "canonicalize models root",
        path: models_root.to_path_buf(),
        source,
    })?;
    let canon_target = fs::canonicalize(&target).map_err(|source| ModelError::Io {
        context: "canonicalize model directory",
        path: target.clone(),
        source,
    })?;
    if canon_target.parent() != Some(canon_root.as_path()) {
        return Err(ModelError::UnsafePath { path: target });
    }

    fs::remove_dir_all(&canon_target).map_err(|source| ModelError::Io {
        context: "remove model directory",
        path: canon_target.clone(),
        source,
    })?;

    Ok(target)
}

/// Format a byte count into a compact human-readable string (e.g. `"33.8 MB"`).
pub fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.1} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

async fn download_file_atomic(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
) -> Result<u64, ModelError> {
    let response = client
        .get(url)
        .send()
        .await
        .map_err(|err| ModelError::Download {
            url: url.to_string(),
            reason: err.to_string(),
        })?
        .error_for_status()
        .map_err(|err| ModelError::Download {
            url: url.to_string(),
            reason: err.to_string(),
        })?;

    let parent = dest.parent().ok_or_else(|| ModelError::UnsafePath {
        path: dest.to_path_buf(),
    })?;

    let mut tmp = NamedTempFile::new_in(parent).map_err(|source| ModelError::Io {
        context: "create temporary download file",
        path: parent.to_path_buf(),
        source,
    })?;

    set_private_file_permissions(tmp.path())?;

    let mut stream = response.bytes_stream();
    let mut hasher = Sha256::new();
    let mut written: u64 = 0;

    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|err| ModelError::Download {
            url: url.to_string(),
            reason: err.to_string(),
        })?;
        tmp.write_all(&chunk).map_err(|source| ModelError::Io {
            context: "write downloaded chunk",
            path: dest.to_path_buf(),
            source,
        })?;
        hasher.update(&chunk);
        written += chunk.len() as u64;
    }

    if written == 0 {
        return Err(ModelError::Download {
            url: url.to_string(),
            reason: "downloaded file is empty".to_string(),
        });
    }

    tmp.as_file().sync_all().map_err(|source| ModelError::Io {
        context: "sync temporary download file",
        path: dest.to_path_buf(),
        source,
    })?;

    tmp.persist(dest).map_err(|err| ModelError::Io {
        context: "persist downloaded model file",
        path: dest.to_path_buf(),
        source: err.error,
    })?;

    let sha256 = hex::encode(hasher.finalize());
    tracing::info!(
        file = %dest.display(),
        bytes = written,
        sha256 = %sha256,
        "Downloaded local ONNX model asset"
    );

    Ok(written)
}

fn scan_model_dir(dir: &Path) -> (Vec<String>, u64) {
    if !dir.is_dir() {
        return (Vec::new(), 0);
    }
    let mut files = Vec::new();
    let mut total_bytes = 0u64;
    collect_files_recursive(dir, dir, &mut files, &mut total_bytes);
    files.sort();
    (files, total_bytes)
}

fn collect_files_recursive(root: &Path, current: &Path, out: &mut Vec<String>, total: &mut u64) {
    let Ok(entries) = fs::read_dir(current) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            collect_files_recursive(root, &path, out, total);
        } else if meta.is_file()
            && let Ok(rel) = path.strip_prefix(root)
        {
            out.push(rel.to_string_lossy().replace('\\', "/"));
            *total += meta.len();
        }
    }
}

fn ensure_private_dir(path: &Path) -> Result<(), ModelError> {
    fs::create_dir_all(path).map_err(|source| ModelError::Io {
        context: "create model directory",
        path: path.to_path_buf(),
        source,
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o700)).map_err(|source| {
            ModelError::Io {
                context: "set 0700 permissions on model directory",
                path: path.to_path_buf(),
                source,
            }
        })?;
    }
    Ok(())
}

fn set_private_file_permissions(path: &Path) -> Result<(), ModelError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o600)).map_err(|source| {
            ModelError::Io {
                context: "set 0600 permissions on model file",
                path: path.to_path_buf(),
                source,
            }
        })?;
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Router, routing::get};
    use tempfile::TempDir;

    #[test]
    fn sanitize_model_id_accepts_valid_and_rejects_traversal() {
        assert_eq!(
            validate_and_sanitize_model_id("onnx-community/bge-small-en-v1.5-ONNX").unwrap(),
            "onnx-community--bge-small-en-v1.5-ONNX"
        );
        assert_eq!(
            validate_and_sanitize_model_id("bge-small-en-v1.5").unwrap(),
            "bge-small-en-v1.5"
        );

        let bad_ids = [
            "",
            "   ",
            ".",
            "..",
            "../secret",
            "org/..",
            "org/../other",
            "/etc/passwd",
            "org/name/",
            "org//name",
            "a/b/c",
            "org\\name",
            ".hidden/model",
            "org/.hidden",
            "org/name with spaces",
            "org/name\0bad",
        ];
        for bad in bad_ids {
            assert!(
                matches!(
                    validate_and_sanitize_model_id(bad),
                    Err(ModelError::InvalidModelId { .. })
                ),
                "expected InvalidModelId for `{bad}`"
            );
        }
    }

    #[test]
    fn resolve_models_root_dir_prefers_notes_model_dir_env() {
        let dir = resolve_models_root_dir_with(|key| {
            if key == NOTES_MODEL_DIR_ENV {
                Some("/tmp/custom-notes-models".to_string())
            } else {
                None
            }
        })
        .unwrap();
        assert_eq!(dir, PathBuf::from("/tmp/custom-notes-models"));
    }

    #[test]
    fn find_onnx_model_files_supports_nested_flat_and_explicit_file() {
        let tmp = TempDir::new().unwrap();

        // 1. Nested HuggingFace layout: <dir>/onnx/model_quantized.onnx
        let nested = tmp.path().join("nested");
        fs::create_dir_all(nested.join("onnx")).unwrap();
        fs::write(nested.join("onnx/model_quantized.onnx"), b"onnx").unwrap();
        fs::write(nested.join("tokenizer.json"), b"{}").unwrap();
        fs::write(nested.join("config.json"), b"{}").unwrap();
        let resolved = find_onnx_model_files(&nested).unwrap();
        assert_eq!(resolved.model_path, nested.join("onnx/model_quantized.onnx"));
        assert_eq!(resolved.tokenizer_path, nested.join("tokenizer.json"));
        assert_eq!(resolved.config_path, Some(nested.join("config.json")));

        // 2. Explicit file path into nested onnx/ directory
        let from_file = find_onnx_model_files(&nested.join("onnx/model_quantized.onnx")).unwrap();
        assert_eq!(from_file.model_dir, nested);
        assert_eq!(from_file.tokenizer_path, nested.join("tokenizer.json"));

        // 3. Flat layout: <dir>/model_quantized.onnx
        let flat = tmp.path().join("flat");
        fs::create_dir_all(&flat).unwrap();
        fs::write(flat.join("model_quantized.onnx"), b"onnx").unwrap();
        fs::write(flat.join("tokenizer.json"), b"{}").unwrap();
        let resolved_flat = find_onnx_model_files(&flat).unwrap();
        assert_eq!(resolved_flat.model_path, flat.join("model_quantized.onnx"));
        assert_eq!(resolved_flat.config_path, None);

        // 4. Incomplete directory (missing tokenizer.json)
        let incomplete = tmp.path().join("incomplete");
        fs::create_dir_all(&incomplete).unwrap();
        fs::write(incomplete.join("model_quantized.onnx"), b"onnx").unwrap();
        assert!(find_onnx_model_files(&incomplete).is_none());
    }

    #[test]
    fn list_and_remove_models_in_tempdir_is_safe() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("models");
        fs::create_dir_all(&root).unwrap();

        // Initially not installed
        let initial = list_models_in(&root);
        assert_eq!(initial.len(), 1);
        assert_eq!(initial[0].id, DEFAULT_ONNX_MODEL_ID);
        assert_eq!(initial[0].state, ModelInstallState::NotInstalled);

        // Create partial model (missing external weights file -> Partial, not Installed)
        let model_dir = resolve_model_dir_in(&root, DEFAULT_ONNX_MODEL_ID).unwrap();
        fs::create_dir_all(model_dir.join("onnx")).unwrap();
        fs::write(model_dir.join("onnx/model_quantized.onnx"), vec![1u8; 64]).unwrap();
        fs::write(model_dir.join("tokenizer.json"), vec![2u8; 32]).unwrap();
        fs::write(model_dir.join("config.json"), vec![3u8; 16]).unwrap();

        let partial = list_models_in(&root);
        assert_eq!(partial[0].state, ModelInstallState::Partial);

        // Add external weights data file -> Installed
        fs::write(
            model_dir.join("onnx/model_quantized.onnx_data"),
            vec![4u8; 128],
        )
        .unwrap();

        let installed = list_models_in(&root);
        assert_eq!(installed[0].state, ModelInstallState::Installed);
        assert_eq!(installed[0].total_bytes, 240);
        assert_eq!(installed[0].files_present.len(), 4);

        // Traversal attempts fail before touching disk
        assert!(matches!(
            remove_model_in(&root, "../outside"),
            Err(ModelError::InvalidModelId { .. })
        ));
        assert!(matches!(
            remove_model_in(&root, "/tmp"),
            Err(ModelError::InvalidModelId { .. })
        ));

        // Symlink inside models_root pointing outside is refused
        #[cfg(unix)]
        {
            let outside = tmp.path().join("outside-target");
            fs::create_dir_all(&outside).unwrap();
            let link = root.join("evil-link");
            std::os::unix::fs::symlink(&outside, &link).unwrap();
            assert!(matches!(
                remove_model_in(&root, "evil-link"),
                Err(ModelError::UnsafePath { .. })
            ));
            assert!(outside.exists(), "outside directory must not be touched");
        }

        // Valid removal succeeds and removes directory
        let removed = remove_model_in(&root, DEFAULT_ONNX_MODEL_ID).unwrap();
        assert_eq!(removed, model_dir);
        assert!(!model_dir.exists());

        // Removing again reports NotInstalled
        assert!(matches!(
            remove_model_in(&root, DEFAULT_ONNX_MODEL_ID),
            Err(ModelError::NotInstalled { .. })
        ));
    }

    #[tokio::test]
    async fn download_model_in_writes_atomically_with_private_permissions() {
        let app = Router::new()
            .route(
                "/onnx-community/bge-small-en-v1.5-ONNX/resolve/main/onnx/model_quantized.onnx",
                get(|| async { vec![0xABu8; 128] }),
            )
            .route(
                "/onnx-community/bge-small-en-v1.5-ONNX/resolve/main/onnx/model_quantized.onnx_data",
                get(|| async { vec![0xCDu8; 256] }),
            )
            .route(
                "/onnx-community/bge-small-en-v1.5-ONNX/resolve/main/tokenizer.json",
                get(|| async { r#"{"version":"1.0"}"# }),
            )
            .route(
                "/onnx-community/bge-small-en-v1.5-ONNX/resolve/main/config.json",
                get(|| async { r#"{"hidden_size":384}"# }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("models");
        let base_url = format!("http://{addr}");

        let summary = download_model_in(&root, DEFAULT_ONNX_MODEL_ID, &base_url, false)
            .await
            .unwrap();
        assert_eq!(summary.downloaded_files.len(), 4);
        assert!(summary.skipped_files.is_empty());
        assert!(summary.total_bytes > 384);
        assert!(find_onnx_model_files(&summary.model_dir).is_some());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir_mode = fs::metadata(&summary.model_dir).unwrap().permissions().mode() & 0o777;
            assert_eq!(dir_mode, 0o700);
            let file_mode = fs::metadata(summary.model_dir.join("tokenizer.json"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(file_mode, 0o600);
        }

        // Second download without --force skips existing files
        let second = download_model_in(&root, DEFAULT_ONNX_MODEL_ID, &base_url, false)
            .await
            .unwrap();
        assert!(second.downloaded_files.is_empty());
        assert_eq!(second.skipped_files.len(), 4);

        server.abort();
    }

    #[test]
    fn zero_byte_onnx_data_is_treated_as_partial_and_incomplete() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("models");
        let model_dir = resolve_model_dir_in(&root, DEFAULT_ONNX_MODEL_ID).unwrap();
        fs::create_dir_all(model_dir.join("onnx")).unwrap();
        fs::write(model_dir.join("onnx/model_quantized.onnx"), vec![1u8; 64]).unwrap();
        fs::write(model_dir.join("onnx/model_quantized.onnx_data"), b"").unwrap();
        fs::write(model_dir.join("tokenizer.json"), vec![2u8; 32]).unwrap();
        fs::write(model_dir.join("config.json"), vec![3u8; 16]).unwrap();

        assert!(find_onnx_model_files_for_model(DEFAULT_ONNX_MODEL_ID, &model_dir).is_none());
        let statuses = list_models_in(&root);
        assert_eq!(statuses[0].state, ModelInstallState::Partial);

        // Unlisted/custom model IDs still use generic non-empty `.onnx` + `tokenizer.json` discovery
        let custom_dir = tmp.path().join("custom-model");
        fs::create_dir_all(&custom_dir).unwrap();
        fs::write(custom_dir.join("model.onnx"), b"onnx").unwrap();
        fs::write(custom_dir.join("tokenizer.json"), b"{}").unwrap();
        assert!(find_onnx_model_files_for_model("custom/my-model", &custom_dir).is_some());

        // 0-byte `.onnx` in an unlisted/custom model is rejected
        fs::write(custom_dir.join("model.onnx"), b"").unwrap();
        assert!(find_onnx_model_files_for_model("custom/my-model", &custom_dir).is_none());
    }

    #[tokio::test]
    async fn download_model_in_resumes_partial_three_file_install_with_private_permissions() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("models");
        let model_dir = resolve_model_dir_in(&root, DEFAULT_ONNX_MODEL_ID).unwrap();
        fs::create_dir_all(model_dir.join("onnx")).unwrap();
        fs::write(
            model_dir.join("onnx/model_quantized.onnx"),
            vec![0xABu8; 64],
        )
        .unwrap();
        fs::write(model_dir.join("tokenizer.json"), r#"{"version":"1.0"}"#).unwrap();
        fs::write(model_dir.join("config.json"), r#"{"hidden_size":384}"#).unwrap();

        assert_eq!(list_models_in(&root)[0].state, ModelInstallState::Partial);
        assert!(find_onnx_model_files_for_model(DEFAULT_ONNX_MODEL_ID, &model_dir).is_none());

        // Only serve the missing external weights file; existing files must be skipped.
        let app = Router::new().route(
            "/onnx-community/bge-small-en-v1.5-ONNX/resolve/main/onnx/model_quantized.onnx_data",
            get(|| async { vec![0xCDu8; 256] }),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let base_url = format!("http://{addr}");
        let summary = download_model_in(&root, DEFAULT_ONNX_MODEL_ID, &base_url, false)
            .await
            .unwrap();

        assert_eq!(
            summary.downloaded_files,
            vec!["onnx/model_quantized.onnx_data".to_string()]
        );
        assert_eq!(
            summary.skipped_files,
            vec![
                "onnx/model_quantized.onnx".to_string(),
                "tokenizer.json".to_string(),
                "config.json".to_string(),
            ]
        );
        assert_eq!(list_models_in(&root)[0].state, ModelInstallState::Installed);
        assert!(
            find_onnx_model_files_for_model(DEFAULT_ONNX_MODEL_ID, &summary.model_dir).is_some()
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let onnx_dir_mode = fs::metadata(summary.model_dir.join("onnx"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(onnx_dir_mode, 0o700);
            let data_file_mode =
                fs::metadata(summary.model_dir.join("onnx/model_quantized.onnx_data"))
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777;
            assert_eq!(data_file_mode, 0o600);
        }

        server.abort();
    }
}
