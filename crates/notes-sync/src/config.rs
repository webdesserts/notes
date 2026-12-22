//! Shared server, embedding, and search configuration for `notes-sync` and `NotesSync.app`.
//!
//! Configuration lives in `~/.config/notes/config.toml` (resolved via
//! `app-config` with `NOTES_CONFIG_DIR` / `NOTES_XDG_*` overrides) so the
//! standalone `notes` CLI and `NotesSync.app` share a single schema.

use std::path::{Path, PathBuf};

use app_config::{AppPaths, ResolveOptions};
use serde::{Deserialize, Serialize};

use crate::embeddings::provider::{
    CANDLE_MINILM_MAX_TOKENS, CANDLE_MINILM_MODEL_ID, EmbeddingError, validate_loopback_endpoint,
};

/// Overrides the config directory (tests, dev runs), matching `NotesSync.app`.
pub const NOTES_CONFIG_DIR_ENV: &str = "NOTES_CONFIG_DIR";

/// Env prefix for XDG overrides (`NOTES_XDG_CONFIG_DIR`, `NOTES_XDG_STATE_DIR`, ...).
pub const NOTES_XDG_ENV_PREFIX: &str = "NOTES_XDG";

/// Environment variable overrides for `[embeddings]`.
pub const NOTES_EMBED_PROVIDER_ENV: &str = "NOTES_EMBED_PROVIDER";
pub const NOTES_EMBED_MODEL_ID_ENV: &str = "NOTES_EMBED_MODEL_ID";
pub const NOTES_EMBED_MODEL_PATH_ENV: &str = "NOTES_EMBED_MODEL_PATH";
pub const NOTES_MODEL_DIR_ENV: &str = "NOTES_MODEL_DIR";
pub const NOTES_EMBED_MAX_TOKENS_ENV: &str = "NOTES_EMBED_MAX_TOKENS";
pub const NOTES_EMBED_BATCH_SIZE_ENV: &str = "NOTES_EMBED_BATCH_SIZE";
pub const NOTES_EMBED_ENDPOINT_ENV: &str = "NOTES_EMBED_ENDPOINT";

/// Locked Gate G1 ONNX model (`onnx-community/bge-small-en-v1.5-ONNX` Q8, 384-dim, 512-tok).
pub const DEFAULT_ONNX_MODEL_ID: &str = "onnx-community/bge-small-en-v1.5-ONNX";

/// Default token ceiling for `LocalOnnx` (`bge-small-en-v1.5-ONNX`).
pub const DEFAULT_ONNX_MAX_TOKENS: usize = 512;

/// Default embedding dimension for `LocalOnnx` (`bge-small-en-v1.5-ONNX`).
pub const DEFAULT_ONNX_DIM: usize = 384;

/// Default batch size for background chunk embedding.
///
/// Kept at `1` so `local-onnx` executes each chunk at its exact token length
/// without rectangular `[PAD]` inflation (`O(B * max(L)^2)` attention scratch).
pub const DEFAULT_EMBEDDING_BATCH_SIZE: usize = 1;

/// Vault folders excluded by default from `search`, `recommend`, and two-tier PPR:
/// retired notes (`archive/`) and private notes (`private/`).
///
/// `personal/` stays searchable by default (read-only boundary, never search
/// exclusion). `journal/` is already archived under `archive/journal/`.
pub const DEFAULT_EXCLUDED_FOLDERS: [&str; 2] = ["archive/", "private/"];

/// Locked Gate G1 calibrated recommendation confidence floor (`tau`).
pub const DEFAULT_RECOMMEND_MIN_SCORE: f32 = 0.55;

/// Pre-registered Reciprocal Rank Fusion smoothing constant (`k`).
pub const DEFAULT_RRF_K: f32 = 60.0;

/// Typed configuration loading and validation errors.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// Failed to resolve XDG config paths.
    #[error("failed to resolve notes config directory: {0}")]
    ResolvePaths(String),

    /// Failed to read or parse `config.toml`.
    #[error("failed to load config file `{path}`: {reason}")]
    LoadFile { path: PathBuf, reason: String },

    /// Unknown embedding provider string.
    #[error(
        "unknown embedding provider `{value}`; expected one of `candle`, `local-onnx`, `openai-compatible`, or `disabled`"
    )]
    InvalidProvider { value: String },

    /// Malformed environment variable override.
    #[error("invalid value `{value}` for `{var}`: {reason}")]
    InvalidEnvValue {
        var: &'static str,
        value: String,
        reason: String,
    },

    /// `batch_size` must be strictly positive.
    #[error("embedding `batch_size` must be greater than zero")]
    InvalidBatchSize,

    /// `max_tokens` must be strictly positive when specified.
    #[error("embedding `max_tokens` must be greater than zero")]
    InvalidMaxTokens,

    /// `openai-compatible` provider requires an explicit loopback endpoint URL.
    #[error("`openai-compatible` embedding provider requires a loopback `endpoint` URL")]
    MissingEndpoint,

    /// Configured endpoint URL failed loopback or URL validation.
    #[error(transparent)]
    EndpointValidation(#[from] EmbeddingError),

    /// `recommend_min_score` must be finite and within `[0.0, 1.0]`.
    #[error("search `recommend_min_score` must be finite and in 0.0..=1.0, got {value}")]
    InvalidRecommendMinScore { value: f32 },

    /// `rrf_k` must be finite and strictly positive.
    #[error("search `rrf_k` must be finite and greater than zero, got {value}")]
    InvalidRrfK { value: f32 },
}

/// Embedding inference backend selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum EmbeddingProviderKind {
    /// Built-in pure-Rust Candle backend (`all-MiniLM-L6-v2`, 256-tok).
    #[default]
    #[serde(rename = "candle")]
    Candle,

    /// Local ONNX Runtime backend (`onnx-community/bge-small-en-v1.5-ONNX` Q8,
    /// 384-dim, 512-tok, CLS pooling — locked Gate G1 winner, wired in `N6a`).
    #[serde(rename = "local-onnx", alias = "onnx")]
    LocalOnnx,

    /// Optional loopback-only OpenAI-compatible HTTP `/v1/embeddings` backend.
    #[serde(
        rename = "openai-compatible",
        alias = "openai-http",
        alias = "openai"
    )]
    OpenAiCompatible,

    /// Disable semantic embeddings (run lexical FTS5 + graph only).
    #[serde(rename = "disabled", alias = "none")]
    Disabled,
}

impl EmbeddingProviderKind {
    /// Canonical model ID used when [`EmbeddingConfig::model_id`] is unset.
    pub fn default_model_id(self) -> &'static str {
        match self {
            Self::Candle => CANDLE_MINILM_MODEL_ID,
            Self::LocalOnnx => DEFAULT_ONNX_MODEL_ID,
            Self::OpenAiCompatible | Self::Disabled => "",
        }
    }

    /// Default sequence token ceiling used when [`EmbeddingConfig::max_tokens`] is unset.
    pub fn default_max_tokens(self) -> usize {
        match self {
            Self::Candle => CANDLE_MINILM_MAX_TOKENS,
            Self::LocalOnnx | Self::OpenAiCompatible => DEFAULT_ONNX_MAX_TOKENS,
            Self::Disabled => 0,
        }
    }

    /// Parse a provider name from CLI/env input (case-insensitive).
    pub fn parse(raw: &str) -> Result<Self, ConfigError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "candle" => Ok(Self::Candle),
            "local-onnx" | "onnx" => Ok(Self::LocalOnnx),
            "openai-compatible" | "openai-http" | "openai" => Ok(Self::OpenAiCompatible),
            "disabled" | "none" => Ok(Self::Disabled),
            _ => Err(ConfigError::InvalidProvider {
                value: raw.to_string(),
            }),
        }
    }
}

/// Semantic embedding configuration (`[embeddings]` in `config.toml`).
///
/// All fields have serde defaults so existing `config.toml` files without an
/// `[embeddings]` section load cleanly without breaking. Unknown/advanced keys
/// are retained in `extra` so desktop UI saves never clobber hand-edited fields.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EmbeddingConfig {
    /// Selected inference backend.
    pub provider: EmbeddingProviderKind,

    /// Optional canonical model ID override. When `None`, uses
    /// [`EmbeddingProviderKind::default_model_id`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,

    /// Optional local directory containing model weights and tokenizer files.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_path: Option<PathBuf>,

    /// Optional maximum token sequence length override. When `None`, uses
    /// [`EmbeddingProviderKind::default_max_tokens`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<usize>,

    /// Number of chunks/documents encoded per batch during indexing.
    pub batch_size: usize,

    /// Optional loopback-only HTTP endpoint URL for `openai-compatible` mode.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,

    /// Unknown/future keys in `[embeddings]`, preserved across config saves.
    #[serde(flatten)]
    pub extra: toml::Table,
}

impl Default for EmbeddingConfig {
    fn default() -> Self {
        Self {
            provider: EmbeddingProviderKind::default(),
            model_id: None,
            model_path: None,
            max_tokens: None,
            batch_size: DEFAULT_EMBEDDING_BATCH_SIZE,
            endpoint: None,
            extra: toml::Table::new(),
        }
    }
}

impl EmbeddingConfig {
    /// Returns `true` when every field equals [`Self::default`].
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Effective model ID (explicit override or provider default).
    pub fn effective_model_id(&self) -> &str {
        self.model_id
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| self.provider.default_model_id())
    }

    /// Effective token ceiling (explicit override or provider default).
    pub fn effective_max_tokens(&self) -> usize {
        self.max_tokens
            .unwrap_or_else(|| self.provider.default_max_tokens())
    }

    /// Normalize blank strings to `None` and expand leading `~` in `model_path`.
    pub fn normalized(mut self) -> Self {
        self.model_id = self
            .model_id
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        self.endpoint = self
            .endpoint
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        self.model_path = self
            .model_path
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| {
                p.to_str()
                    .map(notes_core::runtime::expand_tilde)
                    .unwrap_or(p)
            });
        self
    }

    /// Apply `NOTES_EMBED_*` (and `NOTES_MODEL_DIR`) environment overrides from
    /// the current process environment.
    pub fn apply_env(&mut self) -> Result<(), ConfigError> {
        self.apply_env_with(|key| std::env::var(key).ok())
    }

    /// Pure env-override helper for hermetic testing without mutating process env.
    pub fn apply_env_with(
        &mut self,
        lookup: impl Fn(&str) -> Option<String>,
    ) -> Result<(), ConfigError> {
        let nonempty = |key: &str| lookup(key).map(|v| v.trim().to_string()).filter(|v| !v.is_empty());

        if let Some(raw) = nonempty(NOTES_EMBED_PROVIDER_ENV) {
            self.provider = EmbeddingProviderKind::parse(&raw)?;
        }
        if let Some(raw) = nonempty(NOTES_EMBED_MODEL_ID_ENV) {
            self.model_id = Some(raw);
        }
        if let Some(raw) = nonempty(NOTES_EMBED_MODEL_PATH_ENV).or_else(|| nonempty(NOTES_MODEL_DIR_ENV))
        {
            self.model_path = Some(notes_core::runtime::expand_tilde(&raw));
        }
        if let Some(raw) = nonempty(NOTES_EMBED_MAX_TOKENS_ENV) {
            let parsed = raw.parse::<usize>().map_err(|e| ConfigError::InvalidEnvValue {
                var: NOTES_EMBED_MAX_TOKENS_ENV,
                value: raw,
                reason: e.to_string(),
            })?;
            self.max_tokens = Some(parsed);
        }
        if let Some(raw) = nonempty(NOTES_EMBED_BATCH_SIZE_ENV) {
            let parsed = raw.parse::<usize>().map_err(|e| ConfigError::InvalidEnvValue {
                var: NOTES_EMBED_BATCH_SIZE_ENV,
                value: raw,
                reason: e.to_string(),
            })?;
            self.batch_size = parsed;
        }
        if let Some(raw) = nonempty(NOTES_EMBED_ENDPOINT_ENV) {
            self.endpoint = Some(raw);
        }

        Ok(())
    }

    /// Validate invariants (positive limits and loopback-only endpoint guard).
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.batch_size == 0 {
            return Err(ConfigError::InvalidBatchSize);
        }
        if self.max_tokens == Some(0) {
            return Err(ConfigError::InvalidMaxTokens);
        }
        if let Some(endpoint) = self.endpoint.as_deref() {
            validate_loopback_endpoint(endpoint)?;
        } else if self.provider == EmbeddingProviderKind::OpenAiCompatible {
            return Err(ConfigError::MissingEndpoint);
        }
        Ok(())
    }
}

/// Search and recommendation defaults (`[search]` in `config.toml`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SearchConfig {
    /// Vault-relative folder prefixes excluded by default from `search`,
    /// `recommend`, and two-tier PPR (unless opted in via `include_folders`).
    pub excluded_folders: Vec<String>,

    /// Calibrated confidence floor for automatic recommendations (`tau`).
    pub recommend_min_score: f32,

    /// Pre-registered Reciprocal Rank Fusion smoothing constant (`k`).
    pub rrf_k: f32,

    /// Unknown/future keys in `[search]`, preserved across config saves.
    #[serde(flatten)]
    pub extra: toml::Table,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            excluded_folders: DEFAULT_EXCLUDED_FOLDERS
                .iter()
                .map(|folder| (*folder).to_string())
                .collect(),
            recommend_min_score: DEFAULT_RECOMMEND_MIN_SCORE,
            rrf_k: DEFAULT_RRF_K,
            extra: toml::Table::new(),
        }
    }
}

impl SearchConfig {
    /// Returns `true` when every field equals [`Self::default`].
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Validate numeric calibration bounds.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if !self.recommend_min_score.is_finite()
            || !(0.0..=1.0).contains(&self.recommend_min_score)
        {
            return Err(ConfigError::InvalidRecommendMinScore {
                value: self.recommend_min_score,
            });
        }
        if !self.rrf_k.is_finite() || self.rrf_k <= 0.0 {
            return Err(ConfigError::InvalidRrfK { value: self.rrf_k });
        }
        Ok(())
    }
}

/// Subset of `~/.config/notes/config.toml` read by the `notes` CLI.
///
/// Desktop-specific fields (`vault_path`, `relay_url`, `autostart_enabled`,
/// `relay_listen`) are ignored cleanly so both binaries share one `config.toml`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SharedConfigFile {
    pub embeddings: EmbeddingConfig,
    pub search: SearchConfig,
}

/// Resolve the shared `config.toml` path (`NOTES_CONFIG_DIR` override or XDG via `app-config`).
pub fn resolve_config_file_path() -> Result<PathBuf, ConfigError> {
    Ok(resolve_config_dir()?.join("config.toml"))
}

/// Resolve the shared config directory (`NOTES_CONFIG_DIR` override or XDG via `app-config`).
pub fn resolve_config_dir() -> Result<PathBuf, ConfigError> {
    if let Some(dir) = std::env::var_os(NOTES_CONFIG_DIR_ENV).filter(|d| !d.is_empty()) {
        return Ok(PathBuf::from(dir));
    }
    let app = AppPaths::resolve_with(
        "notes",
        &ResolveOptions::new().env_prefix(NOTES_XDG_ENV_PREFIX),
    )
    .map_err(|e| ConfigError::ResolvePaths(e.to_string()))?;
    Ok(app.config_dir().to_path_buf())
}

/// Resolve the shared state directory (`<NOTES_CONFIG_DIR>/state` override or XDG via `app-config`).
pub fn resolve_state_dir() -> Result<PathBuf, ConfigError> {
    if let Some(dir) = std::env::var_os(NOTES_CONFIG_DIR_ENV).filter(|d| !d.is_empty()) {
        return Ok(PathBuf::from(dir).join("state"));
    }
    let app = AppPaths::resolve_with(
        "notes",
        &ResolveOptions::new().env_prefix(NOTES_XDG_ENV_PREFIX),
    )
    .map_err(|e| ConfigError::ResolvePaths(e.to_string()))?;
    Ok(app.state_dir().to_path_buf())
}

/// Resolve the `:8082` control API bearer token path (`<config_dir>/admin.token`).
pub fn resolve_admin_token_path() -> Result<PathBuf, ConfigError> {
    Ok(resolve_config_dir()?.join("admin.token"))
}

/// Server configuration for the Obsidian vault.
#[derive(Debug, Clone)]
pub struct Config {
    /// Path to the Obsidian vault root directory
    pub vault_path: PathBuf,
    /// Name of the vault (derived from vault_path)
    pub vault_name: String,
    /// Embedding provider and model configuration
    pub embeddings: EmbeddingConfig,
    /// Search and recommendation defaults (exclusions, calibration constants)
    pub search: SearchConfig,
}

impl Config {
    /// Create configuration from a vault path (with tilde expansion) using default
    /// embedding and search settings.
    pub fn new(vault_path: &str) -> Self {
        Self::with_settings(
            vault_path,
            EmbeddingConfig::default(),
            SearchConfig::default(),
        )
    }

    /// Create configuration from a vault path with explicit embedding and search settings.
    pub fn with_settings(
        vault_path: &str,
        embeddings: EmbeddingConfig,
        search: SearchConfig,
    ) -> Self {
        let vault_path = notes_core::runtime::expand_tilde(vault_path);
        let vault_name = vault_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("vault")
            .to_string();

        Self {
            vault_path,
            vault_name,
            embeddings,
            search,
        }
    }

    /// Load `~/.config/notes/config.toml` (missing file yields defaults), apply
    /// `NOTES_EMBED_*` environment overrides, validate, and attach to `vault_path`.
    pub fn load_for_vault(vault_path: &str) -> Result<Self, ConfigError> {
        let config_file = resolve_config_file_path()?;
        Self::load_from_file(vault_path, &config_file, |key| std::env::var(key).ok())
    }

    /// Hermetic loader reading an explicit `config_file` with an injected env lookup.
    pub fn load_from_file(
        vault_path: &str,
        config_file: &Path,
        env_lookup: impl Fn(&str) -> Option<String>,
    ) -> Result<Self, ConfigError> {
        let shared: SharedConfigFile =
            app_config::load_toml_optional(config_file).map_err(|e| ConfigError::LoadFile {
                path: config_file.to_path_buf(),
                reason: e.to_string(),
            })?
            .unwrap_or_default();

        let mut embeddings = shared.embeddings.normalized();
        embeddings.apply_env_with(env_lookup)?;
        embeddings = embeddings.normalized();
        embeddings.validate()?;

        let search = shared.search;
        search.validate()?;

        Ok(Self::with_settings(vault_path, embeddings, search))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::fs;

    #[test]
    fn defaults_match_locked_gate_g1_and_exclusion_policy() {
        let emb = EmbeddingConfig::default();
        assert_eq!(emb.provider, EmbeddingProviderKind::Candle);
        assert_eq!(emb.effective_model_id(), CANDLE_MINILM_MODEL_ID);
        assert_eq!(emb.effective_max_tokens(), 256);
        assert_eq!(emb.batch_size, 1);
        assert!(emb.validate().is_ok());

        assert_eq!(
            EmbeddingProviderKind::LocalOnnx.default_model_id(),
            "onnx-community/bge-small-en-v1.5-ONNX"
        );
        assert_eq!(EmbeddingProviderKind::LocalOnnx.default_max_tokens(), 512);

        let search = SearchConfig::default();
        assert_eq!(search.excluded_folders, vec!["archive/", "private/"]);
        assert!(
            !search
                .excluded_folders
                .iter()
                .any(|f| f.starts_with("personal")),
            "personal/ must stay searchable by default"
        );
        assert_eq!(search.recommend_min_score, 0.55);
        assert_eq!(search.rrf_k, 60.0);
        assert!(search.validate().is_ok());
    }

    #[test]
    fn existing_config_without_embeddings_or_search_loads_cleanly() {
        let tmp = tempfile::tempdir().unwrap();
        let file = tmp.path().join("config.toml");
        fs::write(
            &file,
            "vault_path = \"/tmp/notes\"\nrelay_url = \"https://relay.example.com/\"\nrelay_listen = false\n",
        )
        .unwrap();

        let cfg = Config::load_from_file("/tmp/notes", &file, |_| None).unwrap();
        assert_eq!(cfg.embeddings, EmbeddingConfig::default());
        assert_eq!(cfg.search, SearchConfig::default());
    }

    #[test]
    fn missing_config_file_loads_defaults() {
        let tmp = tempfile::tempdir().unwrap();
        let missing = tmp.path().join("does-not-exist.toml");

        let cfg = Config::load_from_file("/tmp/notes", &missing, |_| None).unwrap();
        assert_eq!(cfg.embeddings, EmbeddingConfig::default());
        assert_eq!(cfg.search, SearchConfig::default());
    }

    #[test]
    fn load_from_file_reads_toml_and_applies_env_overrides() {
        let tmp = tempfile::tempdir().unwrap();
        let file = tmp.path().join("config.toml");
        fs::write(
            &file,
            r#"
[embeddings]
provider = "local-onnx"
model_id = "onnx-community/bge-small-en-v1.5-ONNX"
max_tokens = 512
batch_size = 32

[search]
excluded_folders = ["archive/", "private/", "scratch/"]
recommend_min_score = 0.60
rrf_k = 50.0
"#,
        )
        .unwrap();

        let env = HashMap::from([
            (NOTES_EMBED_PROVIDER_ENV, "openai-compatible".to_string()),
            (
                NOTES_EMBED_ENDPOINT_ENV,
                "http://127.0.0.1:8081/v1/embeddings".to_string(),
            ),
            (NOTES_EMBED_BATCH_SIZE_ENV, "8".to_string()),
        ]);

        let cfg = Config::load_from_file("/tmp/notes", &file, |k| env.get(k).cloned()).unwrap();
        assert_eq!(cfg.embeddings.provider, EmbeddingProviderKind::OpenAiCompatible);
        assert_eq!(
            cfg.embeddings.endpoint.as_deref(),
            Some("http://127.0.0.1:8081/v1/embeddings")
        );
        assert_eq!(cfg.embeddings.batch_size, 8);
        assert_eq!(cfg.embeddings.max_tokens, Some(512));
        assert_eq!(
            cfg.search.excluded_folders,
            vec!["archive/", "private/", "scratch/"]
        );
        assert_eq!(cfg.search.recommend_min_score, 0.60);
        assert_eq!(cfg.search.rrf_k, 50.0);
    }

    #[test]
    fn rejects_non_loopback_endpoint_and_missing_openai_endpoint() {
        let mut cfg = EmbeddingConfig {
            provider: EmbeddingProviderKind::OpenAiCompatible,
            endpoint: None,
            ..Default::default()
        };
        assert!(matches!(cfg.validate(), Err(ConfigError::MissingEndpoint)));

        cfg.endpoint = Some("https://api.openai.com/v1/embeddings".to_string());
        assert!(matches!(
            cfg.validate(),
            Err(ConfigError::EndpointValidation(
                EmbeddingError::NonLoopbackEndpoint { .. }
            ))
        ));

        cfg.endpoint = Some("http://127.0.0.1:8081/v1/embeddings".to_string());
        assert!(cfg.validate().is_ok());

        cfg.endpoint = Some("http://localhost:8081/v1/embeddings".to_string());
        assert!(cfg.validate().is_ok());

        cfg.endpoint = Some("http://[::1]:8081/v1/embeddings".to_string());
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn rejects_zero_batch_size_and_max_tokens_and_bad_search_bounds() {
        let mut emb = EmbeddingConfig {
            batch_size: 0,
            ..Default::default()
        };
        assert!(matches!(emb.validate(), Err(ConfigError::InvalidBatchSize)));

        emb.batch_size = 16;
        emb.max_tokens = Some(0);
        assert!(matches!(emb.validate(), Err(ConfigError::InvalidMaxTokens)));

        let bad_score = SearchConfig {
            recommend_min_score: 1.5,
            ..Default::default()
        };
        assert!(matches!(
            bad_score.validate(),
            Err(ConfigError::InvalidRecommendMinScore { .. })
        ));

        let bad_rrf = SearchConfig {
            rrf_k: 0.0,
            ..Default::default()
        };
        assert!(matches!(
            bad_rrf.validate(),
            Err(ConfigError::InvalidRrfK { .. })
        ));
    }

    #[test]
    fn preserves_unknown_extra_keys_on_round_trip() {
        let raw = r#"
[embeddings]
provider = "local-onnx"
quantization = "q8"
coreml_ep = true

[search]
excluded_folders = ["archive/", "private/"]
debug_signals = true
"#;
        let parsed: SharedConfigFile = toml::from_str(raw).unwrap();
        assert_eq!(
            parsed.embeddings.extra.get("quantization"),
            Some(&toml::Value::String("q8".to_string()))
        );
        assert_eq!(
            parsed.embeddings.extra.get("coreml_ep"),
            Some(&toml::Value::Boolean(true))
        );
        assert_eq!(
            parsed.search.extra.get("debug_signals"),
            Some(&toml::Value::Boolean(true))
        );

        let serialized = toml::to_string_pretty(&parsed).unwrap();
        let reparsed: SharedConfigFile = toml::from_str(&serialized).unwrap();
        assert_eq!(reparsed, parsed);
    }
}
