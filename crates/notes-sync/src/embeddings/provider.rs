//! Pluggable embedding provider abstraction and local Candle implementation.
//!
//! Defines the async [`EmbeddingProvider`] trait and typed [`EmbeddingError`]
//! so `EmbeddingManager` and downstream search/indexing layers are decoupled
//! from any specific inference backend or fixed vector dimension. Future
//! backends — such as `LocalOnnxProvider` (`N6a`, `bge-small-en-v1.5-ONNX`) or
//! optional loopback OpenAI-compatible HTTP providers — implement this trait
//! directly.

use async_trait::async_trait;
use semantic_embeddings::SemanticEmbeddings;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::RwLock;

use crate::config::{EmbeddingConfig, EmbeddingProviderKind};

#[cfg(not(feature = "embedded-model"))]
use super::download::download_model;
use super::models::find_onnx_model_files_for_model;
use super::onnx::LocalOnnxProvider;

/// Provider identifier for the built-in pure-Rust Candle backend.
pub const CANDLE_PROVIDER_ID: &str = "candle";

/// Provider identifier when semantic embeddings are explicitly disabled.
pub const DISABLED_PROVIDER_ID: &str = "disabled";

/// Hugging Face model ID for the built-in Candle BERT encoder.
pub const CANDLE_MINILM_MODEL_ID: &str = "sentence-transformers/all-MiniLM-L6-v2";

/// Embedding dimension of `all-MiniLM-L6-v2`.
pub const CANDLE_MINILM_DIM: usize = semantic_embeddings::EMBEDDING_DIM;

/// Explicit token-length ceiling for `all-MiniLM-L6-v2`.
///
/// The upstream `tokenizer.json` ships with `"truncation": { "max_length": 128 }`
/// even though `all-MiniLM-L6-v2` was trained up to 256 tokens (`config.json`
/// supports 512). We override truncation to 256 tokens on load so long notes
/// and chunks are not silently clipped at 128 tokens.
pub const CANDLE_MINILM_MAX_TOKENS: usize = 256;

/// Architectural positional-embedding limit (`max_position_embeddings`) of
/// `all-MiniLM-L6-v2`. Requesting more tokens than this fails during BERT
/// position-embedding lookup.
pub const CANDLE_MINILM_MAX_POSITION_EMBEDDINGS: usize = 512;

/// Typed error contract for [`EmbeddingProvider`] implementations.
#[derive(Debug, thiserror::Error)]
pub enum EmbeddingError {
    /// Provider was invoked before initialization completed.
    #[error("embedding provider is not initialized: {0}")]
    NotInitialized(String),

    /// Failed to download, read, parse, or load model assets.
    #[error("failed to load embedding model: {0}")]
    ModelLoad(String),

    /// Model tokenization or inference failed.
    #[error("embedding inference failed: {0}")]
    Inference(String),

    /// Provider returned a vector whose length did not match [`EmbeddingProvider::dim`].
    #[error("embedding dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },

    /// Blocking inference task panicked or was cancelled.
    #[error("embedding blocking task failed: {0}")]
    TaskJoin(#[from] tokio::task::JoinError),

    /// Endpoint URL could not be parsed or uses an unsupported scheme.
    #[error("invalid embedding endpoint URL `{url}`: {reason}")]
    InvalidEndpoint { url: String, reason: String },

    /// Endpoint URL targets a non-loopback host when loopback-only mode is enforced.
    #[error("non-loopback embedding endpoint rejected: `{url}` ({reason})")]
    NonLoopbackEndpoint { url: String, reason: String },

    /// HTTP transport or remote API error for HTTP-backed providers.
    #[error("HTTP embedding request failed: {0}")]
    Http(String),
}

/// Validate that an HTTP(S) embedding endpoint targets strictly a loopback host
/// (`127.0.0.0/8`, `::1`, or `localhost`).
///
/// Rejects non-HTTP(S) schemes, missing hosts, wildcard binds (`0.0.0.0`, `::`),
/// cloud metadata IPs (`169.254.169.254`), private LAN addresses, and remote
/// domains to prevent SSRF and unintended vault text egress.
///
/// Any future HTTP provider calling this guard should also configure its client
/// with `reqwest::redirect::Policy::none()` so a local endpoint cannot redirect
/// vault text off-host via a `302` or other HTTP redirect.
pub fn validate_loopback_endpoint(endpoint: &str) -> Result<reqwest::Url, EmbeddingError> {
    let url = reqwest::Url::parse(endpoint).map_err(|err| EmbeddingError::InvalidEndpoint {
        url: endpoint.to_string(),
        reason: err.to_string(),
    })?;

    match url.scheme() {
        "http" | "https" => {}
        scheme => {
            return Err(EmbeddingError::InvalidEndpoint {
                url: endpoint.to_string(),
                reason: format!("unsupported scheme `{scheme}`; expected `http` or `https`"),
            });
        }
    }

    let host = url.host().ok_or_else(|| EmbeddingError::InvalidEndpoint {
        url: endpoint.to_string(),
        reason: "URL has no host".to_string(),
    })?;

    if is_loopback_host(&host) {
        return Ok(url);
    }

    Err(EmbeddingError::NonLoopbackEndpoint {
        url: endpoint.to_string(),
        reason: format!("host `{host}` is not loopback (`127.0.0.1`, `::1`, or `localhost`)"),
    })
}

fn is_loopback_host(host: &url::Host<&str>) -> bool {
    match host {
        url::Host::Domain(domain) => domain.eq_ignore_ascii_case("localhost"),
        url::Host::Ipv4(ip) => ip.is_loopback(),
        url::Host::Ipv6(ip) => ip.is_loopback(),
    }
}

/// Asynchronous text-embedding provider interface.
///
/// Implementations must be `Send + Sync` and must not block the Tokio async
/// executor (CPU/GPU inference should run via `tokio::task::spawn_blocking` or
/// async I/O).
#[async_trait]
pub trait EmbeddingProvider: Send + Sync {
    /// Short backend identifier (e.g. `"candle"`, `"onnx"`, `"openai-http"`).
    fn provider_id(&self) -> &str;

    /// Canonical model identifier (e.g. `"sentence-transformers/all-MiniLM-L6-v2"`).
    fn model_id(&self) -> &str;

    /// Output vector dimension produced by this provider.
    fn dim(&self) -> usize;

    /// Maximum input sequence length in tokens supported/configured for this model.
    fn max_tokens(&self) -> usize;

    /// Stable identity fingerprint for cache/index invalidation, if available.
    ///
    /// Local weight-based providers may return `None` before [`Self::initialize`]
    /// has loaded the model assets.
    ///
    /// **Uniqueness invariant:** SQLite index persistence
    /// ([`crate::index::store::IndexMeta`]) checks `model_fingerprint` alongside
    /// `provider_id`, `model_id`, and `dim` to determine generation
    /// compatibility on open. Implementations **must** incorporate `provider_id`,
    /// `model_id`, `max_tokens`, and pooling/prefix semantics (or cryptographic
    /// hashes of the full model/tokenizer config and weights) into the returned
    /// fingerprint so switching between models or configurations that share a
    /// dimension (e.g. `all-MiniLM-L6-v2` 384d -> `bge-small-en-v1.5` 384d, or
    /// updated local weights) always triggers a clean SQLite generation rebuild.
    fn model_fingerprint(&self) -> Option<String>;

    /// Perform any one-time async initialization (model download, weight load,
    /// session creation). Implementations must be idempotent.
    async fn initialize(&self) -> Result<(), EmbeddingError> {
        Ok(())
    }

    /// Encode a single search query into a normalized embedding vector of length [`Self::dim`].
    ///
    /// Asymmetric models apply query instruction prefixes here.
    async fn embed_query(&self, text: &str) -> Result<Vec<f32>, EmbeddingError>;

    /// Encode a batch of document texts into normalized embedding vectors, each
    /// of length [`Self::dim`], preserving input order.
    async fn embed_documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, EmbeddingError>;
}

/// Override the truncation `max_length` in a Hugging Face `tokenizer.json`
/// payload (and strip fixed `padding` if present).
///
/// Used by [`CandleProvider`] to lift `all-MiniLM-L6-v2` from its shipped
/// 128-token truncation cliff to 256 tokens without mutating on-disk files.
pub fn override_tokenizer_max_length(
    tokenizer_json: &str,
    max_tokens: usize,
) -> Result<String, EmbeddingError> {
    if max_tokens == 0 {
        return Err(EmbeddingError::ModelLoad(
            "max_tokens must be greater than zero".to_string(),
        ));
    }

    let mut data: serde_json::Value = serde_json::from_str(tokenizer_json).map_err(|err| {
        EmbeddingError::ModelLoad(format!("failed to parse tokenizer.json: {err}"))
    })?;

    let root = data.as_object_mut().ok_or_else(|| {
        EmbeddingError::ModelLoad("tokenizer.json root must be a JSON object".to_string())
    })?;

    // Remove fixed padding (e.g. Fixed: 128) so variable-length sequences match
    // sentence-transformers behavior.
    root.remove("padding");

    match root.get_mut("truncation").and_then(|v| v.as_object_mut()) {
        Some(truncation) => {
            truncation.insert(
                "max_length".to_string(),
                serde_json::Value::from(max_tokens),
            );
        }
        None => {
            root.insert(
                "truncation".to_string(),
                serde_json::json!({
                    "direction": "Right",
                    "max_length": max_tokens,
                    "strategy": "LongestFirst",
                    "stride": 0
                }),
            );
        }
    }

    serde_json::to_string(&data).map_err(|err| {
        EmbeddingError::ModelLoad(format!("failed to serialize patched tokenizer.json: {err}"))
    })
}

/// Pure-Rust Candle `all-MiniLM-L6-v2` embedding provider.
///
/// Runs all model loading, tokenization, and CPU inference on
/// `tokio::task::spawn_blocking` so the Tokio async runtime is never blocked,
/// and applies the explicit 256-token truncation override on both disk-loaded
/// and embedded tokenizers.
pub struct CandleProvider {
    embeddings: Arc<SemanticEmbeddings>,
    loaded: RwLock<bool>,
    /// Directory containing `config.json`, `tokenizer.json`, and `model.safetensors`.
    #[cfg_attr(
        feature = "embedded-model",
        expect(
            dead_code,
            reason = "embedded-model loads weights from binary rather than model_dir"
        )
    )]
    model_dir: PathBuf,
    max_tokens: usize,
}

fn validate_candle_max_tokens(
    max_tokens: usize,
    max_position_embeddings: usize,
) -> Result<(), EmbeddingError> {
    if max_tokens == 0 || max_tokens > max_position_embeddings {
        return Err(EmbeddingError::ModelLoad(format!(
            "max_tokens ({max_tokens}) must be within 1..={max_position_embeddings}"
        )));
    }
    Ok(())
}

impl CandleProvider {
    /// Create a new `CandleProvider` using the default 256-token truncation
    /// ceiling for `all-MiniLM-L6-v2`.
    pub fn new(model_dir: PathBuf) -> Self {
        const {
            assert!(
                CANDLE_MINILM_MAX_TOKENS >= 1
                    && CANDLE_MINILM_MAX_TOKENS <= CANDLE_MINILM_MAX_POSITION_EMBEDDINGS
            );
        }
        Self {
            embeddings: Arc::new(SemanticEmbeddings::new()),
            loaded: RwLock::new(false),
            model_dir,
            max_tokens: CANDLE_MINILM_MAX_TOKENS,
        }
    }

    /// Create a new `CandleProvider` with an explicit token truncation ceiling.
    ///
    /// Rejects values outside `1..=CANDLE_MINILM_MAX_POSITION_EMBEDDINGS` (`1..=512`).
    pub fn with_max_tokens(model_dir: PathBuf, max_tokens: usize) -> Result<Self, EmbeddingError> {
        validate_candle_max_tokens(max_tokens, CANDLE_MINILM_MAX_POSITION_EMBEDDINGS)?;
        Ok(Self {
            embeddings: Arc::new(SemanticEmbeddings::new()),
            loaded: RwLock::new(false),
            model_dir,
            max_tokens,
        })
    }

    async fn ensure_loaded(&self) -> Result<(), EmbeddingError> {
        if !*self.loaded.read().await {
            self.initialize().await?;
        }
        Ok(())
    }

    fn validate_dim(&self, vec: &[f32]) -> Result<(), EmbeddingError> {
        let expected = self.dim();
        if vec.len() != expected {
            return Err(EmbeddingError::DimensionMismatch {
                expected,
                actual: vec.len(),
            });
        }
        Ok(())
    }
}

#[cfg(not(feature = "embedded-model"))]
fn parse_max_position_embeddings(config_json: &str) -> Result<Option<usize>, EmbeddingError> {
    let data: serde_json::Value = serde_json::from_str(config_json)
        .map_err(|err| EmbeddingError::ModelLoad(format!("failed to parse config.json: {err}")))?;
    match data.get("max_position_embeddings") {
        Some(value) => {
            let max_pos = value.as_u64().ok_or_else(|| {
                EmbeddingError::ModelLoad(
                    "config.json `max_position_embeddings` must be a non-negative integer"
                        .to_string(),
                )
            })?;
            let max_pos = usize::try_from(max_pos).map_err(|_| {
                EmbeddingError::ModelLoad(format!(
                    "config.json `max_position_embeddings` ({max_pos}) overflows usize"
                ))
            })?;
            Ok(Some(max_pos))
        }
        None => Ok(None),
    }
}

#[cfg(not(feature = "embedded-model"))]
fn load_candle_from_dir(
    embeddings: &SemanticEmbeddings,
    model_dir: &std::path::Path,
    max_tokens: usize,
) -> Result<(), EmbeddingError> {
    let config_path = model_dir.join("config.json");
    let tokenizer_path = model_dir.join("tokenizer.json");
    let weights_path = model_dir.join("model.safetensors");

    let config_json = std::fs::read_to_string(&config_path).map_err(|err| {
        EmbeddingError::ModelLoad(format!("failed to read {}: {err}", config_path.display()))
    })?;
    let max_position_embeddings = parse_max_position_embeddings(&config_json)?
        .unwrap_or(CANDLE_MINILM_MAX_POSITION_EMBEDDINGS);
    validate_candle_max_tokens(max_tokens, max_position_embeddings)?;

    let raw_tokenizer_json = std::fs::read_to_string(&tokenizer_path).map_err(|err| {
        EmbeddingError::ModelLoad(format!("failed to read {}: {err}", tokenizer_path.display()))
    })?;
    let tokenizer_json = override_tokenizer_max_length(&raw_tokenizer_json, max_tokens)?;
    let model_weights = std::fs::read(&weights_path).map_err(|err| {
        EmbeddingError::ModelLoad(format!("failed to read {}: {err}", weights_path.display()))
    })?;

    embeddings
        .load_model(&config_json, &tokenizer_json, &model_weights)
        .map_err(|err| EmbeddingError::ModelLoad(err.to_string()))
}

#[async_trait]
impl EmbeddingProvider for CandleProvider {
    fn provider_id(&self) -> &str {
        CANDLE_PROVIDER_ID
    }

    fn model_id(&self) -> &str {
        CANDLE_MINILM_MODEL_ID
    }

    fn dim(&self) -> usize {
        CANDLE_MINILM_DIM
    }

    fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    fn model_fingerprint(&self) -> Option<String> {
        self.embeddings.model_fingerprint()
    }

    async fn initialize(&self) -> Result<(), EmbeddingError> {
        let mut loaded = self.loaded.write().await;
        if *loaded {
            return Ok(());
        }

        #[cfg(feature = "embedded-model")]
        {
            validate_candle_max_tokens(self.max_tokens, CANDLE_MINILM_MAX_POSITION_EMBEDDINGS)?;
            let embeddings = Arc::clone(&self.embeddings);
            let max_tokens = self.max_tokens;
            tokio::task::spawn_blocking(move || {
                let tokenizer_json = override_tokenizer_max_length(
                    semantic_embeddings::embedded_tokenizer_json(),
                    max_tokens,
                )?;
                embeddings
                    .load_embedded_model_with_tokenizer(&tokenizer_json)
                    .map_err(|err| EmbeddingError::ModelLoad(err.to_string()))
            })
            .await??;
            tracing::info!(
                provider = CANDLE_PROVIDER_ID,
                model_id = CANDLE_MINILM_MODEL_ID,
                max_tokens = self.max_tokens,
                "Loaded embedded Candle model"
            );
        }

        #[cfg(not(feature = "embedded-model"))]
        {
            download_model(&self.model_dir)
                .await
                .map_err(|err| EmbeddingError::ModelLoad(err.to_string()))?;

            let embeddings = Arc::clone(&self.embeddings);
            let model_dir = self.model_dir.clone();
            let max_tokens = self.max_tokens;
            tokio::task::spawn_blocking(move || {
                load_candle_from_dir(&embeddings, &model_dir, max_tokens)
            })
            .await??;

            tracing::info!(
                provider = CANDLE_PROVIDER_ID,
                model_id = CANDLE_MINILM_MODEL_ID,
                max_tokens = self.max_tokens,
                "Loaded Candle model from disk"
            );
        }

        *loaded = true;
        Ok(())
    }

    async fn embed_query(&self, text: &str) -> Result<Vec<f32>, EmbeddingError> {
        self.ensure_loaded().await?;
        let embeddings = Arc::clone(&self.embeddings);
        let owned = text.to_string();

        let vector = tokio::task::spawn_blocking(move || {
            embeddings
                .encode(&owned)
                .map_err(|err| EmbeddingError::Inference(err.to_string()))
        })
        .await??;

        self.validate_dim(&vector)?;
        Ok(vector)
    }

    async fn embed_documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        self.ensure_loaded().await?;
        let embeddings = Arc::clone(&self.embeddings);
        let owned: Vec<String> = texts.iter().map(|t| (*t).to_string()).collect();

        let vectors = tokio::task::spawn_blocking(move || {
            embeddings
                .encode_batch(&owned)
                .map_err(|err| EmbeddingError::Inference(err.to_string()))
        })
        .await??;

        if vectors.len() != texts.len() {
            return Err(EmbeddingError::Inference(format!(
                "batch size mismatch: expected {} vectors, got {}",
                texts.len(),
                vectors.len()
            )));
        }

        for vector in &vectors {
            self.validate_dim(vector)?;
        }

        Ok(vectors)
    }
}

/// Construct an [`EmbeddingProvider`] strictly matching [`EmbeddingConfig`].
///
/// For [`EmbeddingProviderKind::LocalOnnx`], returns a [`LocalOnnxProvider`]
/// even if the local model files are not yet downloaded; calling `initialize()`
/// will return an actionable error pointing to `notes models download`.
pub fn provider_from_config(
    config: &EmbeddingConfig,
    vault_path: &Path,
) -> Result<Arc<dyn EmbeddingProvider>, EmbeddingError> {
    match config.provider {
        EmbeddingProviderKind::Candle => {
            let model_dir = config
                .model_path
                .clone()
                .unwrap_or_else(|| vault_path.join(".obsidian/models/all-MiniLM-L6-v2"));
            let max_tokens = config.effective_max_tokens();
            Ok(Arc::new(CandleProvider::with_max_tokens(
                model_dir, max_tokens,
            )?))
        }
        EmbeddingProviderKind::LocalOnnx => Ok(Arc::new(LocalOnnxProvider::from_config(config)?)),
        EmbeddingProviderKind::OpenAiCompatible => Err(EmbeddingError::ModelLoad(
            "openai-compatible embedding provider is not enabled in local-only mode".to_string(),
        )),
        EmbeddingProviderKind::Disabled => Err(EmbeddingError::ModelLoad(
            "embedding provider is disabled in configuration".to_string(),
        )),
    }
}

/// Construct an [`EmbeddingProvider`] from [`EmbeddingConfig`], falling back to
/// [`CandleProvider`] when `local-onnx` is configured but its weights have not
/// yet been downloaded locally.
pub fn provider_from_config_with_fallback(
    config: &EmbeddingConfig,
    vault_path: &Path,
) -> Arc<dyn EmbeddingProvider> {
    let candle_fallback = || {
        let model_dir = vault_path.join(".obsidian/models/all-MiniLM-L6-v2");
        Arc::new(CandleProvider::new(model_dir)) as Arc<dyn EmbeddingProvider>
    };

    match config.provider {
        EmbeddingProviderKind::LocalOnnx => match LocalOnnxProvider::from_config(config) {
            Ok(provider)
                if find_onnx_model_files_for_model(
                    provider.model_id(),
                    provider.model_location(),
                )
                .is_some() =>
            {
                Arc::new(provider)
            }
            Ok(provider) => {
                tracing::warn!(
                    model_id = provider.model_id(),
                    path = %provider.model_location().display(),
                    "Local ONNX model not found or incomplete; falling back to CandleProvider. \
                     Run `notes models download {}` to install local ONNX weights.",
                    provider.model_id()
                );
                candle_fallback()
            }
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "Invalid local-onnx embedding configuration; falling back to CandleProvider"
                );
                candle_fallback()
            }
        },
        EmbeddingProviderKind::Candle => match provider_from_config(config, vault_path) {
            Ok(provider) => provider,
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "Invalid Candle embedding configuration; using default CandleProvider"
                );
                candle_fallback()
            }
        },
        EmbeddingProviderKind::OpenAiCompatible | EmbeddingProviderKind::Disabled => {
            tracing::warn!(
                provider = ?config.provider,
                "Embedding provider kind is not active for EmbeddingManager; falling back to CandleProvider"
            );
            candle_fallback()
        }
    }
}

/// No-op [`EmbeddingProvider`] used when semantic embeddings are explicitly disabled.
///
/// Exposes distinct metadata (`provider_id = "disabled"`, `model_id = "disabled"`)
/// so disabled-mode indexing never writes placeholder vectors under an active
/// provider's index metadata.
#[derive(Debug, Default, Clone, Copy)]
pub struct DisabledProvider;

#[async_trait]
impl EmbeddingProvider for DisabledProvider {
    fn provider_id(&self) -> &str {
        DISABLED_PROVIDER_ID
    }

    fn model_id(&self) -> &str {
        "disabled"
    }

    fn dim(&self) -> usize {
        1
    }

    fn max_tokens(&self) -> usize {
        0
    }

    fn model_fingerprint(&self) -> Option<String> {
        Some("disabled:none".to_string())
    }

    async fn initialize(&self) -> Result<(), EmbeddingError> {
        Ok(())
    }

    async fn embed_query(&self, _text: &str) -> Result<Vec<f32>, EmbeddingError> {
        Err(EmbeddingError::ModelLoad(
            "embedding provider is disabled".to_string(),
        ))
    }

    async fn embed_documents(&self, _texts: &[&str]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        Err(EmbeddingError::ModelLoad(
            "embedding provider is disabled".to_string(),
        ))
    }
}

/// Deterministic, offline, configurable-dimension [`EmbeddingProvider`] for
/// unit tests across `embeddings` and `tools::search`.
#[cfg(test)]
pub(crate) struct StubEmbeddingProvider {
    model_id: String,
    fingerprint: String,
    dim: usize,
    max_tokens: usize,
}

#[cfg(test)]
impl StubEmbeddingProvider {
    pub(crate) fn new(dim: usize) -> Self {
        Self {
            model_id: format!("stub-model-{dim}d"),
            fingerprint: format!("stub-fp-{dim}d"),
            dim,
            max_tokens: 512,
        }
    }

    pub(crate) fn with_fingerprint(mut self, fingerprint: impl Into<String>) -> Self {
        self.fingerprint = fingerprint.into();
        self
    }

    fn encode_deterministic(&self, text: &str) -> Vec<f32> {
        use sha2::{Digest, Sha256};

        let digest = Sha256::digest(text.as_bytes());
        let mut vec = Vec::with_capacity(self.dim);
        for i in 0..self.dim {
            let byte = digest[i % digest.len()];
            // Map byte into [-1.0, 1.0], avoiding an all-zero vector.
            let val = ((byte as f32) / 127.5) - 1.0 + 0.01;
            vec.push(val);
        }
        let norm = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for x in &mut vec {
                *x /= norm;
            }
        }
        vec
    }
}

#[cfg(test)]
#[async_trait]
impl EmbeddingProvider for StubEmbeddingProvider {
    fn provider_id(&self) -> &str {
        "stub"
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    fn model_fingerprint(&self) -> Option<String> {
        Some(self.fingerprint.clone())
    }

    async fn embed_query(&self, text: &str) -> Result<Vec<f32>, EmbeddingError> {
        Ok(self.encode_deterministic(text))
    }

    async fn embed_documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        Ok(texts
            .iter()
            .map(|text| self.encode_deterministic(text))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validate_loopback_endpoint_accepts_loopback_hosts() {
        let allowed = [
            "http://127.0.0.1:8081/v1/embeddings",
            "https://127.0.0.1/v1/embeddings",
            "http://127.0.0.2:8081/v1/embeddings",
            "http://[::1]:8081/v1/embeddings",
            "https://[::1]/v1/embeddings",
            "http://localhost:8081/v1/embeddings",
            "http://LOCALHOST:8081/v1/embeddings",
            "https://localhost/v1/embeddings",
        ];

        for endpoint in allowed {
            assert!(
                validate_loopback_endpoint(endpoint).is_ok(),
                "expected loopback endpoint to be accepted: {endpoint}"
            );
        }
    }

    #[test]
    fn test_validate_loopback_endpoint_rejects_non_loopback_hosts() {
        let rejected = [
            "http://0.0.0.0:8081/v1/embeddings",
            "http://[::]:8081/v1/embeddings",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.1:8081/v1/embeddings",
            "http://192.168.1.50:8081/v1/embeddings",
            "https://api.openai.com/v1/embeddings",
            "https://umbra.computer/v1/embeddings",
            "http://localhost.evil.com/v1/embeddings",
            "http://127.0.0.1.nip.io/v1/embeddings",
            "http://localhost@evil.com/v1/embeddings",
            "http://[::ffff:127.0.0.1]:8081/v1/embeddings",
        ];

        for endpoint in rejected {
            let err = validate_loopback_endpoint(endpoint)
                .expect_err(&format!("expected non-loopback endpoint to fail: {endpoint}"));
            assert!(
                matches!(err, EmbeddingError::NonLoopbackEndpoint { .. }),
                "expected NonLoopbackEndpoint for {endpoint}, got {err:?}"
            );
        }
    }

    #[test]
    fn test_validate_loopback_endpoint_rejects_invalid_urls_and_schemes() {
        let invalid = [
            "not a url",
            "ftp://127.0.0.1:8081/v1/embeddings",
            "file:///etc/passwd",
            "ws://127.0.0.1:8081/v1/embeddings",
        ];

        for endpoint in invalid {
            let err = validate_loopback_endpoint(endpoint)
                .expect_err(&format!("expected invalid endpoint to fail: {endpoint}"));
            assert!(
                matches!(err, EmbeddingError::InvalidEndpoint { .. }),
                "expected InvalidEndpoint for {endpoint}, got {err:?}"
            );
        }
    }

    #[test]
    fn test_override_tokenizer_max_length_updates_128_to_256_and_strips_padding() {
        let raw = r#"{
            "version": "1.0",
            "truncation": {
                "direction": "Right",
                "max_length": 128,
                "strategy": "LongestFirst",
                "stride": 0
            },
            "padding": {
                "strategy": { "Fixed": 128 }
            },
            "model": { "type": "WordPiece" }
        }"#;

        let patched = override_tokenizer_max_length(raw, CANDLE_MINILM_MAX_TOKENS).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&patched).unwrap();

        assert_eq!(parsed["truncation"]["max_length"], 256);
        assert_eq!(parsed["truncation"]["direction"], "Right");
        assert_eq!(parsed["truncation"]["strategy"], "LongestFirst");
        assert_eq!(parsed["truncation"]["stride"], 0);
        assert!(parsed.get("padding").is_none());
        assert_eq!(parsed["model"]["type"], "WordPiece");
    }

    #[test]
    fn test_override_tokenizer_max_length_inserts_truncation_when_absent_or_null() {
        for raw in [
            r#"{"version":"1.0","model":{}}"#,
            r#"{"version":"1.0","truncation":null,"model":{}}"#,
        ] {
            let patched = override_tokenizer_max_length(raw, 256).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(&patched).unwrap();
            assert_eq!(parsed["truncation"]["max_length"], 256);
            assert_eq!(parsed["truncation"]["direction"], "Right");
            assert_eq!(parsed["truncation"]["strategy"], "LongestFirst");
            assert_eq!(parsed["truncation"]["stride"], 0);
        }
    }

    #[test]
    fn test_override_tokenizer_max_length_rejects_invalid_inputs() {
        assert!(matches!(
            override_tokenizer_max_length("{not json", 256),
            Err(EmbeddingError::ModelLoad(_))
        ));
        assert!(matches!(
            override_tokenizer_max_length("[]", 256),
            Err(EmbeddingError::ModelLoad(_))
        ));
        assert!(matches!(
            override_tokenizer_max_length("{}", 0),
            Err(EmbeddingError::ModelLoad(_))
        ));
    }

    #[test]
    fn test_candle_provider_metadata_defaults() {
        let provider = CandleProvider::new(PathBuf::from("/tmp/nonexistent-model"));
        assert_eq!(provider.provider_id(), "candle");
        assert_eq!(provider.model_id(), "sentence-transformers/all-MiniLM-L6-v2");
        assert_eq!(provider.dim(), 384);
        assert_eq!(provider.max_tokens(), 256);
        assert!(provider.model_fingerprint().is_none());

        let min_custom =
            CandleProvider::with_max_tokens(PathBuf::from("/tmp/nonexistent-model"), 1).unwrap();
        assert_eq!(min_custom.max_tokens(), 1);

        let max_custom =
            CandleProvider::with_max_tokens(PathBuf::from("/tmp/nonexistent-model"), 512).unwrap();
        assert_eq!(max_custom.max_tokens(), 512);

        assert!(matches!(
            CandleProvider::with_max_tokens(PathBuf::from("/tmp/nonexistent-model"), 0),
            Err(EmbeddingError::ModelLoad(_))
        ));
        assert!(matches!(
            CandleProvider::with_max_tokens(PathBuf::from("/tmp/nonexistent-model"), 513),
            Err(EmbeddingError::ModelLoad(_))
        ));
    }

    #[cfg(not(feature = "embedded-model"))]
    #[test]
    fn test_parse_max_position_embeddings_and_bounds() {
        assert_eq!(
            parse_max_position_embeddings(r#"{"max_position_embeddings": 512}"#).unwrap(),
            Some(512)
        );
        assert_eq!(parse_max_position_embeddings(r#"{}"#).unwrap(), None);
        assert!(matches!(
            parse_max_position_embeddings(r#"{"max_position_embeddings": "bad"}"#),
            Err(EmbeddingError::ModelLoad(_))
        ));
        assert!(validate_candle_max_tokens(256, 256).is_ok());
        assert!(matches!(
            validate_candle_max_tokens(257, 256),
            Err(EmbeddingError::ModelLoad(_))
        ));
    }

    #[tokio::test]
    async fn test_stub_provider_supports_arbitrary_dimensions() {
        for dim in [4, 16, 256, 768] {
            let provider = StubEmbeddingProvider::new(dim);
            assert_eq!(provider.dim(), dim);

            let q = provider.embed_query("rust async").await.unwrap();
            assert_eq!(q.len(), dim);
            let norm = q.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-5);

            let docs = provider.embed_documents(&["doc a", "doc b"]).await.unwrap();
            assert_eq!(docs.len(), 2);
            assert_eq!(docs[0].len(), dim);
            assert_eq!(docs[1].len(), dim);
            assert_ne!(docs[0], docs[1]);
        }
    }

    #[test]
    fn test_provider_from_config_selects_local_onnx_and_falls_back_when_missing() {
        let tmp = tempfile::tempdir().unwrap();
        let missing_dir = tmp.path().join("missing-onnx");

        let cfg = EmbeddingConfig {
            provider: EmbeddingProviderKind::LocalOnnx,
            model_path: Some(missing_dir.clone()),
            ..Default::default()
        };

        // Strict factory returns LocalOnnxProvider
        let strict = provider_from_config(&cfg, tmp.path()).unwrap();
        assert_eq!(strict.provider_id(), "local-onnx");
        assert_eq!(strict.model_id(), "onnx-community/bge-small-en-v1.5-ONNX");
        assert_eq!(strict.dim(), 384);
        assert_eq!(strict.max_tokens(), 512);

        // Fallback factory falls back to Candle when ONNX model files aren't installed
        let fallback = provider_from_config_with_fallback(&cfg, tmp.path());
        assert_eq!(fallback.provider_id(), CANDLE_PROVIDER_ID);

        // Once all required ONNX model files exist, fallback factory selects LocalOnnxProvider
        std::fs::create_dir_all(missing_dir.join("onnx")).unwrap();
        std::fs::write(missing_dir.join("onnx/model_quantized.onnx"), b"stub").unwrap();
        std::fs::write(
            missing_dir.join("onnx/model_quantized.onnx_data"),
            b"weights",
        )
        .unwrap();
        std::fs::write(missing_dir.join("tokenizer.json"), b"{}").unwrap();
        std::fs::write(missing_dir.join("config.json"), b"{}").unwrap();

        let installed = provider_from_config_with_fallback(&cfg, tmp.path());
        assert_eq!(installed.provider_id(), "local-onnx");
    }

    #[test]
    fn test_provider_from_config_with_fallback_falls_back_when_onnx_data_missing_or_empty() {
        let tmp = tempfile::tempdir().unwrap();
        let partial_dir = tmp.path().join("partial-onnx");
        std::fs::create_dir_all(partial_dir.join("onnx")).unwrap();
        std::fs::write(partial_dir.join("onnx/model_quantized.onnx"), b"stub").unwrap();
        std::fs::write(partial_dir.join("tokenizer.json"), b"{}").unwrap();
        std::fs::write(partial_dir.join("config.json"), b"{}").unwrap();

        let cfg = EmbeddingConfig {
            provider: EmbeddingProviderKind::LocalOnnx,
            model_path: Some(partial_dir.clone()),
            ..Default::default()
        };

        // Missing external weights sidecar -> falls back to CandleProvider
        let missing_data = provider_from_config_with_fallback(&cfg, tmp.path());
        assert_eq!(missing_data.provider_id(), CANDLE_PROVIDER_ID);

        // 0-byte external weights sidecar -> still falls back to CandleProvider
        std::fs::write(partial_dir.join("onnx/model_quantized.onnx_data"), b"").unwrap();
        let empty_data = provider_from_config_with_fallback(&cfg, tmp.path());
        assert_eq!(empty_data.provider_id(), CANDLE_PROVIDER_ID);

        // Non-empty external weights sidecar -> selects LocalOnnxProvider
        std::fs::write(
            partial_dir.join("onnx/model_quantized.onnx_data"),
            b"weights",
        )
        .unwrap();
        let complete = provider_from_config_with_fallback(&cfg, tmp.path());
        assert_eq!(complete.provider_id(), "local-onnx");
    }
}
