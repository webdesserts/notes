//! Local ONNX Runtime embedding provider (`LocalOnnxProvider`).
//!
//! Runs `onnx-community/bge-small-en-v1.5-ONNX` (Q8, 384-dim, 512-tok, CLS
//! pooling + L2 normalization — locked Gate G1 winner) 100% locally via `ort`
//! (`=2.0.0-rc.10` static universal `arm64` + `x86_64`) and pure-Rust
//! `tokenizers`. All model loading, tokenization, and inference execute on
//! `tokio::task::spawn_blocking` so async MCP/HTTP handlers are never blocked.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock as StdRwLock};

use async_trait::async_trait;
use ndarray::{Array2, ArrayViewD, Axis};
use ort::session::Session;
use ort::value::TensorRef;
use sha2::{Digest, Sha256};
use tokenizers::{EncodeOptions, Encoding, Tokenizer};
use tokio::sync::RwLock;

use crate::config::{
    DEFAULT_EMBEDDING_BATCH_SIZE, DEFAULT_ONNX_DIM, DEFAULT_ONNX_MAX_TOKENS, DEFAULT_ONNX_MODEL_ID,
    EmbeddingConfig,
};

use super::models::{find_onnx_model_files_for_model, resolve_model_location};
use super::provider::{EmbeddingError, EmbeddingProvider, override_tokenizer_max_length};

/// Provider identifier for the local ONNX Runtime backend.
pub const ONNX_PROVIDER_ID: &str = "local-onnx";

/// Official BGE v1.5 retrieval query instruction prefix.
///
/// Applied to queries (`embed_query`) for BGE models; passages (`embed_documents`)
/// are embedded without a prefix, matching Gate G1 calibration.
pub const BGE_QUERY_PREFIX: &str = "Represent this sentence for searching relevant passages: ";

/// Minimum L2 norm denominator to avoid division by zero on degenerate outputs.
const L2_NORM_EPS: f32 = 1e-12;

/// Internal loaded ONNX session + tokenizer state.
struct OnnxState {
    session: Session,
    tokenizer: Tokenizer,
    pad_token_id: u32,
    expects_token_type_ids: bool,
    dim: usize,
    fingerprint: String,
}

/// Padded batch input tensors ready for ONNX Runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PaddedBatch {
    pub input_ids: Array2<i64>,
    pub attention_mask: Array2<i64>,
    pub token_type_ids: Array2<i64>,
}

/// Local ONNX Runtime embedding provider (`onnx-community/bge-small-en-v1.5-ONNX`).
///
/// Loads `model_quantized.onnx` (checking both `<dir>/onnx/model_quantized.onnx`
/// and `<dir>/model_quantized.onnx`, or an explicit `.onnx` file path) and
/// `tokenizer.json`, runs CLS pooling (`output[:, 0, :]`) + L2 normalization,
/// and enforces `max_tokens` truncation and `batch_size` chunking.
pub struct LocalOnnxProvider {
    model_id: String,
    model_location: PathBuf,
    max_tokens: usize,
    batch_size: usize,
    query_prefix: Option<String>,
    dim: Arc<AtomicUsize>,
    fingerprint: Arc<StdRwLock<Option<String>>>,
    state: Arc<Mutex<Option<OnnxState>>>,
    loaded: RwLock<bool>,
}

impl LocalOnnxProvider {
    /// Construct a `LocalOnnxProvider` targeting `model_location` (either a model
    /// directory or an explicit `.onnx` file path).
    pub fn new(
        model_id: impl Into<String>,
        model_location: PathBuf,
        max_tokens: usize,
        batch_size: usize,
    ) -> Result<Self, EmbeddingError> {
        if max_tokens == 0 {
            return Err(EmbeddingError::ModelLoad(
                "max_tokens must be greater than zero".to_string(),
            ));
        }
        if batch_size == 0 {
            return Err(EmbeddingError::ModelLoad(
                "batch_size must be greater than zero".to_string(),
            ));
        }

        let model_id = model_id.into();
        let query_prefix = default_query_prefix_for_model(&model_id).map(str::to_string);

        Ok(Self {
            model_id,
            model_location,
            max_tokens,
            batch_size,
            query_prefix,
            dim: Arc::new(AtomicUsize::new(DEFAULT_ONNX_DIM)),
            fingerprint: Arc::new(StdRwLock::new(None)),
            state: Arc::new(Mutex::new(None)),
            loaded: RwLock::new(false),
        })
    }

    /// Construct a `LocalOnnxProvider` from [`EmbeddingConfig`].
    ///
    /// Resolves the model location from `config.model_path` -> `NOTES_MODEL_DIR`
    /// -> `~/.local/state/notes/models/<sanitized-model-id>`.
    pub fn from_config(config: &EmbeddingConfig) -> Result<Self, EmbeddingError> {
        let model_id = config
            .model_id
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_ONNX_MODEL_ID);
        let max_tokens = config.max_tokens.unwrap_or(DEFAULT_ONNX_MAX_TOKENS);
        let batch_size = if config.batch_size == 0 {
            DEFAULT_EMBEDDING_BATCH_SIZE
        } else {
            config.batch_size
        };
        let location = resolve_model_location(model_id, config.model_path.as_deref())
            .map_err(|err| EmbeddingError::ModelLoad(err.to_string()))?;

        Self::new(model_id, location, max_tokens, batch_size)
    }

    /// Configured model directory or explicit `.onnx` file path.
    pub fn model_location(&self) -> &Path {
        &self.model_location
    }

    /// Configured batch size for `embed_documents`.
    #[cfg(test)]
    pub(crate) fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// Configured query prefix (if any) applied in `embed_query`.
    #[cfg(test)]
    pub(crate) fn query_prefix(&self) -> Option<&str> {
        self.query_prefix.as_deref()
    }

    async fn ensure_loaded(&self) -> Result<(), EmbeddingError> {
        if !*self.loaded.read().await {
            self.initialize().await?;
        }
        Ok(())
    }

    async fn encode_texts(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        self.ensure_loaded().await?;

        let mut all_embeddings = Vec::with_capacity(texts.len());
        for chunk in texts.chunks(self.batch_size) {
            let batch_owned: Vec<String> = chunk.to_vec();
            let state = Arc::clone(&self.state);
            let dim_atomic = Arc::clone(&self.dim);

            let batch_vecs = tokio::task::spawn_blocking(move || {
                let mut guard = state.lock().map_err(|_| {
                    EmbeddingError::Inference("ONNX session mutex poisoned".to_string())
                })?;
                let onnx = guard.as_mut().ok_or_else(|| {
                    EmbeddingError::NotInitialized(
                        "LocalOnnxProvider state missing after initialization".to_string(),
                    )
                })?;
                let vectors = run_onnx_batch(onnx, &batch_owned)?;
                if let Some(first) = vectors.first() {
                    onnx.dim = first.len();
                    dim_atomic.store(first.len(), Ordering::Release);
                }
                Ok::<Vec<Vec<f32>>, EmbeddingError>(vectors)
            })
            .await??;

            let expected_dim = self.dim();
            for vec in &batch_vecs {
                if vec.len() != expected_dim {
                    return Err(EmbeddingError::DimensionMismatch {
                        expected: expected_dim,
                        actual: vec.len(),
                    });
                }
            }

            all_embeddings.extend(batch_vecs);
        }

        Ok(all_embeddings)
    }
}

#[async_trait]
impl EmbeddingProvider for LocalOnnxProvider {
    fn provider_id(&self) -> &str {
        ONNX_PROVIDER_ID
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn dim(&self) -> usize {
        self.dim.load(Ordering::Acquire)
    }

    fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    fn model_fingerprint(&self) -> Option<String> {
        self.fingerprint.read().ok().and_then(|guard| guard.clone())
    }

    async fn initialize(&self) -> Result<(), EmbeddingError> {
        let mut loaded = self.loaded.write().await;
        if *loaded {
            return Ok(());
        }

        let model_id = self.model_id.clone();
        let location = self.model_location.clone();
        let max_tokens = self.max_tokens;
        let query_prefix = self.query_prefix.clone();
        let state = Arc::clone(&self.state);
        let dim_atomic = Arc::clone(&self.dim);
        let fp_lock = Arc::clone(&self.fingerprint);

        tokio::task::spawn_blocking(move || {
            let onnx_state =
                load_onnx_state(&model_id, &location, max_tokens, query_prefix.as_deref())?;
            dim_atomic.store(onnx_state.dim, Ordering::Release);
            if let Ok(mut fp) = fp_lock.write() {
                *fp = Some(onnx_state.fingerprint.clone());
            }
            let mut guard = state.lock().map_err(|_| {
                EmbeddingError::ModelLoad("ONNX session mutex poisoned".to_string())
            })?;
            *guard = Some(onnx_state);
            Ok::<(), EmbeddingError>(())
        })
        .await??;

        tracing::info!(
            provider = ONNX_PROVIDER_ID,
            model_id = %self.model_id,
            dim = self.dim(),
            max_tokens = self.max_tokens,
            batch_size = self.batch_size,
            path = %self.model_location.display(),
            "Loaded local ONNX embedding model"
        );

        *loaded = true;
        Ok(())
    }

    async fn embed_query(&self, text: &str) -> Result<Vec<f32>, EmbeddingError> {
        let formatted = format_query_text(text, self.query_prefix.as_deref());
        let mut vectors = self.encode_texts(vec![formatted]).await?;
        vectors.pop().ok_or_else(|| {
            EmbeddingError::Inference("ONNX inference returned no vectors for query".to_string())
        })
    }

    async fn embed_documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let owned: Vec<String> = texts.iter().map(|t| (*t).to_string()).collect();
        self.encode_texts(owned).await
    }
}

/// Default query instruction prefix for known model families.
pub(crate) fn default_query_prefix_for_model(model_id: &str) -> Option<&'static str> {
    let lower = model_id.to_ascii_lowercase();
    if lower.contains("bge-") && lower.contains("-en-") {
        Some(BGE_QUERY_PREFIX)
    } else {
        None
    }
}

/// Format a query string with an optional asymmetric query prefix.
///
/// Leaves empty queries untouched and avoids double-prefixing if the caller
/// already included the prefix.
pub(crate) fn format_query_text(text: &str, query_prefix: Option<&str>) -> String {
    match query_prefix {
        Some(prefix) if !prefix.is_empty() && !text.is_empty() && !text.starts_with(prefix) => {
            format!("{prefix}{text}")
        }
        _ => text.to_string(),
    }
}

/// Load a `tokenizers::Tokenizer` from raw `tokenizer.json` text with `max_tokens`
/// truncation enforced and fixed padding stripped.
pub(crate) fn load_tokenizer_from_str(
    raw_tokenizer_json: &str,
    max_tokens: usize,
) -> Result<(Tokenizer, u32, String), EmbeddingError> {
    let patched = override_tokenizer_max_length(raw_tokenizer_json, max_tokens)?;
    let tokenizer = tokenizers::from_bytes(patched.as_bytes()).map_err(|err| {
        EmbeddingError::ModelLoad(format!("failed to load tokenizer.json: {err}"))
    })?;
    let pad_token_id = tokenizer.token_to_id("[PAD]").unwrap_or(0);
    Ok((tokenizer, pad_token_id, patched))
}

/// Build rectangular padded `(input_ids, attention_mask, token_type_ids)` tensors
/// of shape `[batch_size, max_seq_len]` from a slice of tokenizer encodings.
pub(crate) fn build_padded_batch(
    encodings: &[Encoding],
    pad_token_id: u32,
) -> Result<PaddedBatch, EmbeddingError> {
    if encodings.is_empty() {
        return Err(EmbeddingError::Inference(
            "cannot build ONNX batch from empty encodings".to_string(),
        ));
    }

    let batch_size = encodings.len();
    let max_len = encodings.iter().map(|enc| enc.ids().len()).max().unwrap_or(0);

    if max_len == 0 {
        return Err(EmbeddingError::Inference(
            "tokenizer produced empty token sequence".to_string(),
        ));
    }

    let mut input_ids = Array2::<i64>::from_elem((batch_size, max_len), i64::from(pad_token_id));
    let mut attention_mask = Array2::<i64>::zeros((batch_size, max_len));
    let mut token_type_ids = Array2::<i64>::zeros((batch_size, max_len));

    for (row, enc) in encodings.iter().enumerate() {
        let ids = enc.ids();
        let mask = enc.attention_mask();
        let types = enc.type_ids();
        for col in 0..ids.len() {
            input_ids[[row, col]] = i64::from(ids[col]);
            attention_mask[[row, col]] =
                i64::from(mask.and_then(|m| m.get(col).copied()).unwrap_or(1));
            token_type_ids[[row, col]] =
                i64::from(types.and_then(|t| t.get(col).copied()).unwrap_or(0));
        }
    }

    Ok(PaddedBatch {
        input_ids,
        attention_mask,
        token_type_ids,
    })
}

/// Extract CLS token embeddings (`output[:, 0, :]` for 3D `[B, L, D]` tensors,
/// or `output[:, :]` for 2D `[B, D]` tensors) and L2-normalize each vector.
pub(crate) fn cls_pool_and_normalize(
    output: ArrayViewD<'_, f32>,
    expected_batch_size: usize,
) -> Result<Vec<Vec<f32>>, EmbeddingError> {
    let shape = output.shape();
    let (batch, dim, pooled_rows): (usize, usize, Vec<Vec<f32>>) = match shape {
        [b, seq_len, d] => {
            if *b != expected_batch_size {
                return Err(EmbeddingError::Inference(format!(
                    "ONNX output batch mismatch: expected {expected_batch_size}, got {b}"
                )));
            }
            if *seq_len == 0 || *d == 0 {
                return Err(EmbeddingError::Inference(format!(
                    "ONNX output has invalid shape [{b}, {seq_len}, {d}]"
                )));
            }
            // CLS pooling: take token index 0 along sequence axis (`output[:, 0, :]`).
            let cls_view = output.index_axis(Axis(1), 0);
            let mut rows = Vec::with_capacity(*b);
            for row_idx in 0..*b {
                let row = cls_view.index_axis(Axis(0), row_idx);
                rows.push(row.iter().copied().collect());
            }
            (*b, *d, rows)
        }
        [b, d] => {
            if *b != expected_batch_size {
                return Err(EmbeddingError::Inference(format!(
                    "ONNX output batch mismatch: expected {expected_batch_size}, got {b}"
                )));
            }
            if *d == 0 {
                return Err(EmbeddingError::Inference(format!(
                    "ONNX output has invalid shape [{b}, {d}]"
                )));
            }
            let mut rows = Vec::with_capacity(*b);
            for row_idx in 0..*b {
                let row = output.index_axis(Axis(0), row_idx);
                rows.push(row.iter().copied().collect());
            }
            (*b, *d, rows)
        }
        other => {
            return Err(EmbeddingError::Inference(format!(
                "unexpected ONNX output tensor rank {}: shape {other:?}",
                other.len()
            )));
        }
    };

    debug_assert_eq!(pooled_rows.len(), batch);
    let mut normalized = Vec::with_capacity(batch);
    for mut vec in pooled_rows {
        debug_assert_eq!(vec.len(), dim);
        l2_normalize_in_place(&mut vec)?;
        normalized.push(vec);
    }
    Ok(normalized)
}

/// L2-normalize `vec` in place, rejecting NaN/Inf outputs.
pub(crate) fn l2_normalize_in_place(vec: &mut [f32]) -> Result<(), EmbeddingError> {
    let mut norm_sq = 0.0f64;
    for &x in vec.iter() {
        if !x.is_finite() {
            return Err(EmbeddingError::Inference(
                "ONNX embedding output contained non-finite value".to_string(),
            ));
        }
        let xf = f64::from(x);
        norm_sq += xf * xf;
    }
    let norm = (norm_sq.sqrt() as f32).max(L2_NORM_EPS);
    for x in vec.iter_mut() {
        *x /= norm;
    }
    Ok(())
}

fn load_onnx_state(
    model_id: &str,
    location: &Path,
    max_tokens: usize,
    query_prefix: Option<&str>,
) -> Result<OnnxState, EmbeddingError> {
    let files = find_onnx_model_files_for_model(model_id, location).ok_or_else(|| {
        EmbeddingError::ModelLoad(format!(
            "local ONNX model `{model_id}` not found or incomplete at `{}`. \
             Run `notes models download {model_id}` (or `notes models download`) to install it locally.",
            location.display()
        ))
    })?;

    let config_bytes = match &files.config_path {
        Some(path) => Some(fs::read(path).map_err(|err| {
            EmbeddingError::ModelLoad(format!("failed to read {}: {err}", path.display()))
        })?),
        None => None,
    };

    let (config_dim, config_max_pos) = match &config_bytes {
        Some(bytes) => parse_model_config(bytes)?,
        None => (None, None),
    };

    if let Some(max_pos) = config_max_pos
        && max_tokens > max_pos
    {
        return Err(EmbeddingError::ModelLoad(format!(
            "max_tokens ({max_tokens}) exceeds model max_position_embeddings ({max_pos})"
        )));
    }

    let raw_tokenizer_json = fs::read_to_string(&files.tokenizer_path).map_err(|err| {
        EmbeddingError::ModelLoad(format!(
            "failed to read {}: {err}",
            files.tokenizer_path.display()
        ))
    })?;
    let (tokenizer, pad_token_id, patched_tokenizer_json) =
        load_tokenizer_from_str(&raw_tokenizer_json, max_tokens)?;

    let fingerprint = compute_model_fingerprint(
        model_id,
        max_tokens,
        query_prefix,
        config_bytes.as_deref(),
        patched_tokenizer_json.as_bytes(),
        &files.model_path,
    )?;

    let intra_threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 4))
        .unwrap_or(2);

    let session = Session::builder()
        .map_err(|err| EmbeddingError::ModelLoad(format!("failed to create ORT builder: {err}")))?
        .with_intra_threads(intra_threads)
        .map_err(|err| EmbeddingError::ModelLoad(format!("failed to configure ORT threads: {err}")))?
        .commit_from_file(&files.model_path)
        .map_err(|err| {
            EmbeddingError::ModelLoad(format!(
                "failed to load ONNX model {}: {err}",
                files.model_path.display()
            ))
        })?;

    let expects_token_type_ids = session
        .inputs
        .iter()
        .any(|input| input.name == "token_type_ids");

    let dim = config_dim.unwrap_or(DEFAULT_ONNX_DIM);

    Ok(OnnxState {
        session,
        tokenizer,
        pad_token_id,
        expects_token_type_ids,
        dim,
        fingerprint,
    })
}

fn run_onnx_batch(onnx: &mut OnnxState, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
    let inputs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let encodings = onnx
        .tokenizer
        .encode(inputs, &EncodeOptions::default())
        .wait()
        .map_err(|err| EmbeddingError::Inference(format!("tokenization failed: {err}")))?;

    let batch = build_padded_batch(&encodings, onnx.pad_token_id)?;

    let input_ids_tensor = TensorRef::from_array_view(batch.input_ids.view()).map_err(|err| {
        EmbeddingError::Inference(format!("failed to build input_ids tensor: {err}"))
    })?;
    let attention_mask_tensor =
        TensorRef::from_array_view(batch.attention_mask.view()).map_err(|err| {
            EmbeddingError::Inference(format!("failed to build attention_mask tensor: {err}"))
        })?;

    let outputs = if onnx.expects_token_type_ids {
        let token_type_ids_tensor = TensorRef::from_array_view(batch.token_type_ids.view())
            .map_err(|err| {
                EmbeddingError::Inference(format!("failed to build token_type_ids tensor: {err}"))
            })?;
        onnx.session
            .run(ort::inputs![
                "input_ids" => input_ids_tensor,
                "attention_mask" => attention_mask_tensor,
                "token_type_ids" => token_type_ids_tensor,
            ])
            .map_err(|err| EmbeddingError::Inference(format!("ONNX inference failed: {err}")))?
    } else {
        onnx.session
            .run(ort::inputs![
                "input_ids" => input_ids_tensor,
                "attention_mask" => attention_mask_tensor,
            ])
            .map_err(|err| EmbeddingError::Inference(format!("ONNX inference failed: {err}")))?
    };

    if outputs.len() == 0 {
        return Err(EmbeddingError::Inference(
            "ONNX session returned zero output tensors".to_string(),
        ));
    }

    let output_array = outputs[0].try_extract_array::<f32>().map_err(|err| {
        EmbeddingError::Inference(format!("failed to extract f32 output tensor: {err}"))
    })?;

    cls_pool_and_normalize(output_array, texts.len())
}

fn parse_model_config(bytes: &[u8]) -> Result<(Option<usize>, Option<usize>), EmbeddingError> {
    let data: serde_json::Value = serde_json::from_slice(bytes)
        .map_err(|err| EmbeddingError::ModelLoad(format!("failed to parse config.json: {err}")))?;
    let hidden_size = data
        .get("hidden_size")
        .and_then(|v| v.as_u64())
        .and_then(|v| usize::try_from(v).ok());
    let max_pos = data
        .get("max_position_embeddings")
        .and_then(|v| v.as_u64())
        .and_then(|v| usize::try_from(v).ok());
    Ok((hidden_size, max_pos))
}

fn compute_model_fingerprint(
    model_id: &str,
    max_tokens: usize,
    query_prefix: Option<&str>,
    config_bytes: Option<&[u8]>,
    patched_tokenizer_bytes: &[u8],
    model_path: &Path,
) -> Result<String, EmbeddingError> {
    let mut hasher = Sha256::new();
    hasher.update(ONNX_PROVIDER_ID.as_bytes());
    hasher.update(b"\0");
    hasher.update(model_id.as_bytes());
    hasher.update(b"\0");
    hasher.update(max_tokens.to_le_bytes());
    hasher.update(b"\0cls-l2\0");
    if let Some(prefix) = query_prefix {
        hasher.update(prefix.as_bytes());
    }
    hasher.update(b"\0");
    if let Some(cfg) = config_bytes {
        hasher.update(cfg);
    }
    hasher.update(b"\0");
    hasher.update(patched_tokenizer_bytes);
    hasher.update(b"\0");

    let mut file = fs::File::open(model_path).map_err(|err| {
        EmbeddingError::ModelLoad(format!("failed to open {}: {err}", model_path.display()))
    })?;
    std::io::copy(&mut file, &mut hasher).map_err(|err| {
        EmbeddingError::ModelLoad(format!("failed to hash {}: {err}", model_path.display()))
    })?;

    // Include sibling external-weights file (`<model>.onnx_data`) when present
    // so swapping quantized weights invalidates cached embeddings.
    let mut external_data_os = model_path.as_os_str().to_os_string();
    external_data_os.push("_data");
    let external_data_path = PathBuf::from(external_data_os);
    if external_data_path.is_file() {
        hasher.update(b"\0onnx_data\0");
        let mut data_file = fs::File::open(&external_data_path).map_err(|err| {
            EmbeddingError::ModelLoad(format!(
                "failed to open {}: {err}",
                external_data_path.display()
            ))
        })?;
        std::io::copy(&mut data_file, &mut hasher).map_err(|err| {
            EmbeddingError::ModelLoad(format!(
                "failed to hash {}: {err}",
                external_data_path.display()
            ))
        })?;
    }

    Ok(hex::encode(hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, Array3};
    use tempfile::TempDir;

    /// Minimal valid WordPiece `tokenizer.json` for offline unit tests.
    fn sample_wordpiece_tokenizer_json() -> &'static str {
        r###"{
            "version": "1.0",
            "truncation": {
                "direction": "Right",
                "max_length": 128,
                "strategy": "LongestFirst",
                "stride": 0
            },
            "padding": {
                "strategy": { "Fixed": 128 },
                "direction": "Right",
                "pad_id": 0,
                "pad_type_id": 0,
                "pad_token": "[PAD]"
            },
            "added_tokens": [
                { "id": 0, "content": "[PAD]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 1, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 2, "content": "[CLS]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 3, "content": "[SEP]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }
            ],
            "normalizer": {
                "type": "BertNormalizer",
                "clean_text": true,
                "handle_chinese_chars": true,
                "strip_accents": null,
                "lowercase": true
            },
            "pre_tokenizer": { "type": "BertPreTokenizer" },
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    { "SpecialToken": { "id": "[CLS]", "type_id": 0 } },
                    { "Sequence": { "id": "A", "type_id": 0 } },
                    { "SpecialToken": { "id": "[SEP]", "type_id": 0 } }
                ],
                "pair": [
                    { "SpecialToken": { "id": "[CLS]", "type_id": 0 } },
                    { "Sequence": { "id": "A", "type_id": 0 } },
                    { "SpecialToken": { "id": "[SEP]", "type_id": 0 } },
                    { "Sequence": { "id": "B", "type_id": 1 } },
                    { "SpecialToken": { "id": "[SEP]", "type_id": 1 } }
                ],
                "special_tokens": {
                    "[CLS]": { "id": "[CLS]", "ids": [2], "tokens": ["[CLS]"] },
                    "[SEP]": { "id": "[SEP]", "ids": [3], "tokens": ["[SEP]"] }
                }
            },
            "decoder": { "type": "WordPiece", "prefix": "##", "cleanup": true },
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 100,
                "vocab": {
                    "[PAD]": 0,
                    "[UNK]": 1,
                    "[CLS]": 2,
                    "[SEP]": 3,
                    "rust": 4,
                    "search": 5,
                    "notes": 6,
                    "local": 7,
                    "onnx": 8
                }
            }
        }"###
    }

    #[test]
    fn tokenizer_enforces_max_tokens_truncation_and_dynamic_batch_padding() {
        let (tokenizer, pad_id, _) =
            load_tokenizer_from_str(sample_wordpiece_tokenizer_json(), 5).unwrap();
        assert_eq!(pad_id, 0);

        // Long input gets truncated to 5 tokens: [CLS] + 3 tokens + [SEP]
        let encodings = tokenizer
            .encode(
                vec![
                    "rust search notes local onnx rust search",
                    "rust",
                ],
                &EncodeOptions::default(),
            )
            .wait()
            .unwrap();

        assert_eq!(encodings[0].ids().len(), 5);
        assert_eq!(encodings[0].ids()[0], 2); // [CLS]
        assert_eq!(encodings[0].ids()[4], 3); // [SEP]
        assert_eq!(encodings[1].ids().len(), 3); // [CLS] rust [SEP]

        let batch = build_padded_batch(&encodings, pad_id).unwrap();
        assert_eq!(batch.input_ids.shape(), &[2, 5]);
        assert_eq!(batch.attention_mask.shape(), &[2, 5]);
        assert_eq!(batch.token_type_ids.shape(), &[2, 5]);

        // Row 0: no padding
        assert_eq!(batch.attention_mask.row(0).to_vec(), vec![1, 1, 1, 1, 1]);
        // Row 1: 3 real tokens + 2 pad tokens
        assert_eq!(batch.input_ids.row(1).to_vec(), vec![2, 4, 3, 0, 0]);
        assert_eq!(batch.attention_mask.row(1).to_vec(), vec![1, 1, 1, 0, 0]);
        assert_eq!(batch.token_type_ids.row(1).to_vec(), vec![0, 0, 0, 0, 0]);
    }

    #[test]
    fn cls_pooling_extracts_token_zero_and_l2_normalizes() {
        // Shape [batch=2, seq=3, dim=4]
        let mut hidden = Array3::<f32>::zeros((2, 3, 4));
        // Batch 0, CLS token (index 0): [3, 4, 0, 0] -> norm 5 -> [0.6, 0.8, 0, 0]
        hidden[[0, 0, 0]] = 3.0;
        hidden[[0, 0, 1]] = 4.0;
        // Put large decoy values in non-CLS tokens to prove CLS (not mean) pooling is used
        hidden[[0, 1, 2]] = 100.0;
        hidden[[0, 2, 3]] = 100.0;

        // Batch 1, CLS token (index 0): [0, 0, -6, 8] -> norm 10 -> [0, 0, -0.6, 0.8]
        hidden[[1, 0, 2]] = -6.0;
        hidden[[1, 0, 3]] = 8.0;
        hidden[[1, 1, 0]] = 999.0;

        let pooled = cls_pool_and_normalize(hidden.view().into_dyn(), 2).unwrap();
        assert_eq!(pooled.len(), 2);
        assert!((pooled[0][0] - 0.6).abs() < 1e-6);
        assert!((pooled[0][1] - 0.8).abs() < 1e-6);
        assert!(pooled[0][2].abs() < 1e-6);
        assert!(pooled[0][3].abs() < 1e-6);

        assert!(pooled[1][0].abs() < 1e-6);
        assert!(pooled[1][1].abs() < 1e-6);
        assert!((pooled[1][2] + 0.6).abs() < 1e-6);
        assert!((pooled[1][3] - 0.8).abs() < 1e-6);

        for vec in &pooled {
            let norm = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn cls_pooling_supports_2d_output_and_rejects_non_finite() {
        let mut arr = Array2::<f32>::zeros((1, 2));
        arr[[0, 0]] = 3.0;
        arr[[0, 1]] = 4.0;
        let out = cls_pool_and_normalize(arr.view().into_dyn(), 1).unwrap();
        assert!((out[0][0] - 0.6).abs() < 1e-6);
        assert!((out[0][1] - 0.8).abs() < 1e-6);

        arr[[0, 0]] = f32::NAN;
        assert!(matches!(
            cls_pool_and_normalize(arr.view().into_dyn(), 1),
            Err(EmbeddingError::Inference(_))
        ));
    }

    #[test]
    fn query_prefix_applies_only_to_bge_queries_without_double_prefix() {
        assert_eq!(
            default_query_prefix_for_model(DEFAULT_ONNX_MODEL_ID),
            Some(BGE_QUERY_PREFIX)
        );
        assert_eq!(
            default_query_prefix_for_model("sentence-transformers/all-MiniLM-L6-v2"),
            None
        );

        let q = format_query_text("hybrid search", Some(BGE_QUERY_PREFIX));
        assert_eq!(
            q,
            "Represent this sentence for searching relevant passages: hybrid search"
        );

        // No double prefix
        assert_eq!(format_query_text(&q, Some(BGE_QUERY_PREFIX)), q);
        // Passages (None prefix) stay raw
        assert_eq!(format_query_text("hybrid search", None), "hybrid search");
        // Empty query stays empty
        assert_eq!(format_query_text("", Some(BGE_QUERY_PREFIX)), "");
    }

    #[tokio::test]
    async fn missing_model_dir_returns_actionable_download_hint() {
        let tmp = TempDir::new().unwrap();
        let missing_dir = tmp.path().join("does-not-exist");

        let provider =
            LocalOnnxProvider::new(DEFAULT_ONNX_MODEL_ID, missing_dir, 512, 16).unwrap();
        assert_eq!(provider.provider_id(), ONNX_PROVIDER_ID);
        assert_eq!(provider.model_id(), DEFAULT_ONNX_MODEL_ID);
        assert_eq!(provider.dim(), 384);
        assert_eq!(provider.max_tokens(), 512);
        assert_eq!(provider.batch_size(), 16);
        assert_eq!(provider.query_prefix(), Some(BGE_QUERY_PREFIX));
        assert!(provider.model_fingerprint().is_none());

        let err = provider.initialize().await.unwrap_err();
        let msg = err.to_string();
        assert!(
            matches!(err, EmbeddingError::ModelLoad(_)),
            "expected ModelLoad, got {err:?}"
        );
        assert!(
            msg.contains("notes models download"),
            "expected actionable `notes models download` hint, got: {msg}"
        );
    }

    #[tokio::test]
    async fn missing_onnx_data_returns_actionable_download_hint() {
        let tmp = TempDir::new().unwrap();
        let partial_dir = tmp.path().join("partial-onnx");
        fs::create_dir_all(partial_dir.join("onnx")).unwrap();
        fs::write(partial_dir.join("onnx/model_quantized.onnx"), b"stub").unwrap();
        fs::write(partial_dir.join("tokenizer.json"), b"{}").unwrap();
        fs::write(partial_dir.join("config.json"), b"{}").unwrap();

        let provider = LocalOnnxProvider::new(DEFAULT_ONNX_MODEL_ID, partial_dir, 512, 16).unwrap();
        let err = provider.initialize().await.unwrap_err();
        let msg = err.to_string();
        assert!(
            matches!(err, EmbeddingError::ModelLoad(_)),
            "expected ModelLoad, got {err:?}"
        );
        assert!(
            msg.contains("notes models download"),
            "expected actionable `notes models download` hint, got: {msg}"
        );
    }

    #[test]
    fn fingerprint_changes_when_external_onnx_data_changes() {
        let tmp = TempDir::new().unwrap();
        let onnx_dir = tmp.path().join("onnx");
        fs::create_dir_all(&onnx_dir).unwrap();
        let model_path = onnx_dir.join("model_quantized.onnx");
        let data_path = onnx_dir.join("model_quantized.onnx_data");

        fs::write(&model_path, b"graph-bytes").unwrap();
        let fp_no_data = compute_model_fingerprint(
            DEFAULT_ONNX_MODEL_ID,
            512,
            Some(BGE_QUERY_PREFIX),
            None,
            b"{}",
            &model_path,
        )
        .unwrap();

        fs::write(&data_path, b"weights-v1").unwrap();
        let fp_v1 = compute_model_fingerprint(
            DEFAULT_ONNX_MODEL_ID,
            512,
            Some(BGE_QUERY_PREFIX),
            None,
            b"{}",
            &model_path,
        )
        .unwrap();

        fs::write(&data_path, b"weights-v2").unwrap();
        let fp_v2 = compute_model_fingerprint(
            DEFAULT_ONNX_MODEL_ID,
            512,
            Some(BGE_QUERY_PREFIX),
            None,
            b"{}",
            &model_path,
        )
        .unwrap();

        assert_ne!(fp_no_data, fp_v1);
        assert_ne!(fp_v1, fp_v2);
    }

    #[test]
    fn constructor_rejects_zero_max_tokens_or_batch_size() {
        let tmp = TempDir::new().unwrap();
        assert!(matches!(
            LocalOnnxProvider::new(DEFAULT_ONNX_MODEL_ID, tmp.path().to_path_buf(), 0, 16),
            Err(EmbeddingError::ModelLoad(_))
        ));
        assert!(matches!(
            LocalOnnxProvider::new(DEFAULT_ONNX_MODEL_ID, tmp.path().to_path_buf(), 512, 0),
            Err(EmbeddingError::ModelLoad(_))
        ));
    }
}
