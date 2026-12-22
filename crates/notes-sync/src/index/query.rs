//! Unified section-level hybrid retrieval kernel for `search` and `recommend`.
//!
//! Combines three signals over a single SQLite [`IndexStore`] + immutable two-tier
//! [`GraphSnapshot`] (`Section` + `Note` reverse-CSR):
//!
//! 1. **Lexical FTS5 BM25** (`chunks_fts`) with locked Gate `G1` saturation
//!    `s_lex = |bm25| / (|bm25| + 15.0)` (`B_0.5 = 15.0`).
//! 2. **Semantic multi-chunk cosine** with locked Gate `G1` affine calibration
//!    `s_sem_cal = ((cos - 0.60) / 0.25).clamp(0.0, 1.0)` (gracefully degraded
//!    to lexical + graph when embeddings are disabled or unavailable).
//! 3. **Auto-seeded 1-pass privacy-masked two-tier PPR** (`S_auto = 0.45`,
//!    `P_0.5 = 0.05`, `s_graph = ppr / (ppr + 0.05)`) with `Note`-to-section
//!    landing resolution and zero excluded-folder bridging.
//!
//! Ranks section candidates with pre-registered RRF (`k = 60.0`, `w_lex = 1.0`,
//! `w_sem = 1.0`, `w_graph = 0.6`) and gates/scores with calibrated weighted
//! Noisy-OR confidence (`alpha_sem = 0.85`, `alpha_lex = 0.80`,
//! `alpha_graph = 0.45`).

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use notes_core::frontmatter::parse_frontmatter;
use notes_core::{ChunkConfig, chunk_note, parse_wiki_links_with_lines};
use once_cell::sync::Lazy;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;

use crate::config::DEFAULT_EXCLUDED_FOLDERS;
use crate::embeddings::EmbeddingManager;
use crate::graph::{
    GraphSnapshot, NOTE_LANDING_DISCOUNT, ResolvedGraphNode, TwoTierPprConfig, WeightedSeed,
    ppr_two_tier, saturate_ppr,
};
use crate::index::fts::{FtsQueryMode, normalize_bm25_saturating};
use crate::index::store::{
    ChunkIndexInput, ChunkVectorMatrix, FtsChunkHit, IndexError, IndexMeta, IndexStore,
    NoteIndexInput, SectionIndexInput, SectionLinkInput, StagingGeneration, StoredChunkMeta,
    StoredNoteStat, content_hash_sha256_12, dot_product,
};
use crate::tools::common::normalize_vault_path;

/// Locked Gate `G1` lexical BM25 half-saturation constant (`B_0.5 = 15.0`).
pub const BM25_HALF_SATURATION: f64 = crate::index::fts::BM25_HALF_SATURATION;

/// Locked Gate `G1` semantic affine calibration floor (`cos <= 0.60 -> 0.0`).
pub const SEMANTIC_CAL_FLOOR: f64 = 0.60;

/// Locked Gate `G1` semantic affine calibration span (`cos >= 0.85 -> 1.0`).
pub const SEMANTIC_CAL_SPAN: f64 = 0.25;

/// Locked Gate `G1` PPR half-saturation constant (`P_0.5 = 0.05`).
pub const PPR_HALF_SATURATION: f64 = crate::graph::PPR_HALF_SATURATION as f64;

/// Locked Gate `G1` weighted Noisy-OR semantic weight (`0.85`).
pub const ALPHA_SEM: f64 = 0.85;

/// Locked Gate `G1` weighted Noisy-OR lexical weight (`0.80`).
pub const ALPHA_LEX: f64 = 0.80;

/// Locked Gate `G1` weighted Noisy-OR graph weight (`0.45`).
pub const ALPHA_GRAPH: f64 = 0.45;

/// Pre-registered Reciprocal Rank Fusion smoothing constant (`k = 60.0`).
pub const RRF_K: f64 = 60.0;

/// Pre-registered RRF lexical weight.
pub const RRF_W_LEX: f64 = 1.0;

/// Pre-registered RRF semantic weight.
pub const RRF_W_SEM: f64 = 1.0;

/// Pre-registered RRF graph weight.
pub const RRF_W_GRAPH: f64 = 0.6;

/// Auto-seeding threshold (`S_auto = 0.45`) for 1-pass PPR.
pub const AUTO_SEED_THRESHOLD: f64 = 0.45;

/// Maximum number of auto-seeded sections per query.
pub const MAX_AUTO_SEEDS: usize = 5;

/// Weight multiplier for auto-seeds relative to explicit seeds (`1.0`).
pub const AUTO_SEED_WEIGHT_SCALE: f32 = 0.5;

/// Default calibrated confidence floor for `recommend` (`tau = 0.55`).
pub const DEFAULT_RECOMMEND_MIN_SCORE: f64 = 0.55;

/// Dedicated floor for empty-query seed-only `recommend` (`s_graph >= 0.35`).
pub const SEED_ONLY_RECOMMEND_MIN_SCORE: f64 = 0.35;

/// Noise floor for `search` (`score < 0.15` dropped).
pub const SEARCH_MIN_SCORE: f64 = 0.15;

/// Second-chunk calibrated semantic reinforcement factor within a section.
pub const SECOND_CHUNK_SEM_WEIGHT: f64 = 0.15;

/// Minimum Pass 1 evidence for a section to win `Note`-to-section PPR landing.
const NOTE_LANDING_PASS1_FLOOR: f64 = 0.15;

/// Maximum preamble token count eligible for pure-graph `Note`-to-section landing.
const PURE_GRAPH_PREAMBLE_MAX_TOKENS: usize = 600;

/// Pass 1 candidate pool size per leg (FTS5 and semantic).
const PASS1_CANDIDATE_LIMIT: usize = 60;

/// Number of top resolved PPR sections included in `recommend`'s candidate union.
const RECOMMEND_GRAPH_CANDIDATES: usize = 25;

/// Maximum snippet length in Unicode scalar values.
const MAX_SNIPPET_CHARS: usize = 180;

/// Default and maximum result limits.
pub const DEFAULT_SEARCH_LIMIT: usize = 10;
pub const MAX_SEARCH_LIMIT: usize = 50;
pub const DEFAULT_RECOMMEND_LIMIT: usize = 5;
pub const MAX_RECOMMEND_LIMIT: usize = 20;

/// Per-note second-section score gates.
const SEARCH_SECOND_SECTION_MIN_SCORE: f64 = 0.35;
const SEARCH_SECOND_SECTION_RATIO: f64 = 0.70;
const RECOMMEND_SECOND_SECTION_MIN_SCORE: f64 = 0.75;

/// Regex for extracting `[[wiki-links]]` from query text.
static WIKI_LINK_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\[\[([^\]]+)\]\]").expect("valid wiki-link regex"));

/// Regex for collapsing whitespace.
static WHITESPACE_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\s+").expect("valid whitespace regex"));

/// Retrieval mode reported in v2 responses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetrievalMode {
    Hybrid,
    DegradedLexical,
}

/// Which retrieval entrypoint is being executed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetrievalKind {
    Search,
    Recommend,
}

/// Per-signal diagnostic breakdown (emitted ONLY when `debug: true`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NotesSignalBreakdown {
    pub lexical_bm25: f64,
    pub lexical_rank: Option<usize>,
    pub semantic_cosine: f64,
    pub semantic_rank: Option<usize>,
    pub graph_ppr: f64,
    pub graph_rank: Option<usize>,
    pub rrf: f64,
}

/// Canonical section-level hit shared by v2 `search` and `recommend`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NotesHit {
    pub address: String,
    pub path: String,
    pub name: String,
    pub title: String,
    pub section_id: Option<String>,
    pub section_path: Option<String>,
    pub section_tokens: usize,
    pub is_whole_note: bool,
    pub content_hash: String,
    pub start_line: usize,
    pub end_line: usize,
    pub snippet: String,
    pub score: f64,
    pub matched_terms: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signals: Option<NotesSignalBreakdown>,
    pub semantic: f64,
    pub graph: f64,
}

/// Canonical v2 structured response for `search`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NotesSearchResponse {
    pub schema_version: u32,
    pub query: String,
    pub mode: RetrievalMode,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub degraded_reason: Option<String>,
    pub explicit_seeds: Vec<String>,
    pub auto_seeds: Vec<String>,
    pub excluded_folders: Vec<String>,
    pub results: Vec<NotesHit>,
}

/// Canonical v2 structured response for `recommend`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NotesRecommendResponse {
    pub schema_version: u32,
    pub query: String,
    pub mode: RetrievalMode,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub degraded_reason: Option<String>,
    pub seeds: Vec<String>,
    pub auto_seeds: Vec<String>,
    pub excluded_folders: Vec<String>,
    pub results: Vec<NotesHit>,
}

/// Unified input to [`retrieve`] / [`retrieve_with_query_embedding`].
#[derive(Debug, Clone)]
pub struct RetrievalRequest {
    pub kind: RetrievalKind,
    pub query: String,
    pub seeds: Vec<String>,
    pub exclude: Vec<String>,
    pub exclude_sections: Vec<String>,
    pub excluded_folders: Vec<String>,
    pub include_folders: Vec<String>,
    pub path_prefix: Option<String>,
    pub limit: usize,
    pub min_score: Option<f64>,
    pub rrf_k: f64,
    pub debug: bool,
}

impl RetrievalRequest {
    /// Construct a `search` retrieval request with locked defaults.
    pub fn for_search(query: impl Into<String>) -> Self {
        Self {
            kind: RetrievalKind::Search,
            query: query.into(),
            seeds: Vec::new(),
            exclude: Vec::new(),
            exclude_sections: Vec::new(),
            excluded_folders: DEFAULT_EXCLUDED_FOLDERS
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            include_folders: Vec::new(),
            path_prefix: None,
            limit: DEFAULT_SEARCH_LIMIT,
            min_score: None,
            rrf_k: RRF_K,
            debug: false,
        }
    }

    /// Construct a `recommend` retrieval request with locked defaults.
    pub fn for_recommend(query: impl Into<String>) -> Self {
        Self {
            kind: RetrievalKind::Recommend,
            query: query.into(),
            seeds: Vec::new(),
            exclude: Vec::new(),
            exclude_sections: Vec::new(),
            excluded_folders: DEFAULT_EXCLUDED_FOLDERS
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            include_folders: Vec::new(),
            path_prefix: None,
            limit: DEFAULT_RECOMMEND_LIMIT,
            min_score: None,
            rrf_k: RRF_K,
            debug: false,
        }
    }
}

/// Raw outcome produced by the unified retrieval kernel, convertible into
/// [`NotesSearchResponse`] or [`NotesRecommendResponse`].
#[derive(Debug, Clone, PartialEq)]
pub struct RetrievalOutcome {
    pub query: String,
    pub mode: RetrievalMode,
    pub degraded_reason: Option<String>,
    pub explicit_seeds: Vec<String>,
    pub auto_seeds: Vec<String>,
    pub excluded_folders: Vec<String>,
    pub results: Vec<NotesHit>,
}

impl RetrievalOutcome {
    /// Convert into the v2 `search` wire response (`schema_version: 2`).
    pub fn into_search_response(self) -> NotesSearchResponse {
        NotesSearchResponse {
            schema_version: 2,
            query: self.query,
            mode: self.mode,
            degraded_reason: self.degraded_reason,
            explicit_seeds: self.explicit_seeds,
            auto_seeds: self.auto_seeds,
            excluded_folders: self.excluded_folders,
            results: self.results,
        }
    }

    /// Convert into the v2 `recommend` wire response (`schema_version: 2`).
    pub fn into_recommend_response(self) -> NotesRecommendResponse {
        NotesRecommendResponse {
            schema_version: 2,
            query: self.query,
            mode: self.mode,
            degraded_reason: self.degraded_reason,
            seeds: self.explicit_seeds,
            auto_seeds: self.auto_seeds,
            excluded_folders: self.excluded_folders,
            results: self.results,
        }
    }
}

// ---------------------------------------------------------------------------
// Locked Gate G1 pure calibration & fusion helpers
// ---------------------------------------------------------------------------

/// Locked Gate `G1` lexical saturation: `s_lex = |bm25| / (|bm25| + 15.0)`.
pub fn calibrate_lexical(bm25_raw: f64) -> f64 {
    normalize_bm25_saturating(bm25_raw)
}

/// Locked Gate `G1` semantic affine calibration:
/// `s_sem_cal = ((cos - 0.60) / 0.25).clamp(0.0, 1.0)`.
pub fn calibrate_semantic(cos: f64) -> f64 {
    if !cos.is_finite() {
        return 0.0;
    }
    ((cos - SEMANTIC_CAL_FLOOR) / SEMANTIC_CAL_SPAN).clamp(0.0, 1.0)
}

/// Locked Gate `G1` graph saturation: `s_graph = ppr / (ppr + 0.05)`.
pub fn calibrate_graph(raw_ppr: f64) -> f64 {
    if !raw_ppr.is_finite() || raw_ppr <= 0.0 {
        return 0.0;
    }
    saturate_ppr(raw_ppr as f32) as f64
}

/// Locked Gate `G1` weighted Noisy-OR calibrated confidence:
/// `1.0 - (1.0 - 0.85 * s_sem_cal) * (1.0 - 0.80 * s_lex) * (1.0 - 0.45 * s_graph)`.
pub fn calibrated_confidence(s_lex: f64, s_sem_cal: f64, s_graph: f64) -> f64 {
    let lex = if s_lex.is_finite() {
        s_lex.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let sem = if s_sem_cal.is_finite() {
        s_sem_cal.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let graph = if s_graph.is_finite() {
        s_graph.clamp(0.0, 1.0)
    } else {
        0.0
    };
    (1.0 - (1.0 - ALPHA_LEX * lex) * (1.0 - ALPHA_SEM * sem) * (1.0 - ALPHA_GRAPH * graph))
        .clamp(0.0, 1.0)
}

/// Pre-registered Reciprocal Rank Fusion score (`k = 60.0`, `1.0 / 1.0 / 0.6`).
pub fn rrf_score(
    lex_rank: Option<usize>,
    sem_rank: Option<usize>,
    graph_rank: Option<usize>,
    k: f64,
) -> f64 {
    let k = if k.is_finite() && k > 0.0 { k } else { RRF_K };
    let mut score = 0.0;
    if let Some(rank) = lex_rank {
        score += RRF_W_LEX / (k + rank as f64);
    }
    if let Some(rank) = sem_rank {
        score += RRF_W_SEM / (k + rank as f64);
    }
    if let Some(rank) = graph_rank {
        score += RRF_W_GRAPH / (k + rank as f64);
    }
    score
}

// ---------------------------------------------------------------------------
// Query parsing & folder filtering helpers
// ---------------------------------------------------------------------------

/// Parse `[[wiki-links]]` out of `query`, returning `(wiki_link_targets, remaining_text)`.
///
/// Strips `|alias` suffixes while preserving `#` inside filenames and `#Heading`
/// / `#section_id` fragments for `#`-safe resolution against [`GraphSnapshot`].
pub fn parse_query_links(query: &str) -> (Vec<String>, String) {
    let mut note_refs = Vec::new();
    for cap in WIKI_LINK_RE.captures_iter(query) {
        if let Some(m) = cap.get(1) {
            let raw = m.as_str();
            let target = raw.split('|').next().unwrap_or(raw).trim();
            if !target.is_empty() && !note_refs.iter().any(|existing| existing == target) {
                note_refs.push(target.to_string());
            }
        }
    }

    let stripped = WIKI_LINK_RE.replace_all(query, " ");
    let remaining = WHITESPACE_RE.replace_all(stripped.trim(), " ").to_string();
    (note_refs, remaining)
}

/// Normalize a folder prefix to lowercase with a single trailing `/`.
pub fn normalize_folder_prefix(raw: &str) -> Option<String> {
    let normalized = normalize_vault_path(raw);
    if normalized.is_empty() {
        return None;
    }
    Some(format!("{}/", normalized.to_ascii_lowercase()))
}

/// Whether `path` (vault-relative) is excluded given `excluded_folders` and
/// `include_folders` opt-ins.
///
/// `include_folders` supports both folder prefixes (e.g. `"archive/journal/"`)
/// and single-file opt-ins (e.g. `"archive/old.md"`).
pub fn is_path_excluded(
    path: &str,
    excluded_folders: &[String],
    include_folders: &[String],
) -> bool {
    let normalized = normalize_vault_path(path).to_ascii_lowercase();
    if normalized.is_empty() {
        return false;
    }
    if include_folders.iter().any(|f| {
        let prefix = normalize_vault_path(f).to_ascii_lowercase();
        !prefix.is_empty()
            && (normalized == prefix
                || normalized
                    .strip_prefix(&prefix)
                    .is_some_and(|rest| rest.starts_with('/')))
    }) {
        return false;
    }
    excluded_folders
        .iter()
        .filter_map(|f| normalize_folder_prefix(f))
        .any(|prefix| normalized.starts_with(&prefix))
}

/// Whether `path` (vault-relative) matches an optional `path_prefix` filter.
pub fn matches_path_prefix(path: &str, path_prefix: Option<&str>) -> bool {
    let Some(raw) = path_prefix else {
        return true;
    };
    let prefix = normalize_vault_path(raw).to_ascii_lowercase();
    if prefix.is_empty() {
        return true;
    }
    let normalized = normalize_vault_path(path).to_ascii_lowercase();
    normalized == prefix
        || normalized
            .strip_prefix(&prefix)
            .is_some_and(|rest| rest.starts_with('/'))
}

/// Effective excluded folders reported in v2 responses (default/configured
/// excluded folders not fully opted back in via `include_folders`).
pub fn effective_excluded_folders(
    excluded_folders: &[String],
    include_folders: &[String],
) -> Vec<String> {
    let included: Vec<String> = include_folders
        .iter()
        .filter_map(|f| normalize_folder_prefix(f))
        .collect();
    let mut out = Vec::new();
    for folder in excluded_folders {
        let Some(norm) = normalize_folder_prefix(folder) else {
            continue;
        };
        let fully_included = included
            .iter()
            .any(|inc| norm == *inc || norm.starts_with(inc));
        if !fully_included && !out.contains(&norm) {
            out.push(norm);
        }
    }
    out
}

/// Prefixes safe to pre-filter inside SQLite FTS5 without dropping a nested
/// `include_folders` opt-in (e.g. `include_folders = ["archive/journal/"]`).
fn fts_prefilter_exclusions(
    excluded_folders: &[String],
    include_folders: &[String],
) -> Vec<String> {
    let included: Vec<String> = include_folders
        .iter()
        .filter_map(|f| normalize_folder_prefix(f))
        .collect();
    let mut out = Vec::new();
    for folder in excluded_folders {
        let Some(norm) = normalize_folder_prefix(folder) else {
            continue;
        };
        let overlaps_include = included
            .iter()
            .any(|inc| norm == *inc || norm.starts_with(inc) || inc.starts_with(&norm));
        if !overlaps_include && !out.contains(&norm) {
            out.push(norm);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Async query embedding + unified synchronous retrieval kernel
// ---------------------------------------------------------------------------

/// Compute the query text to embed (if any) for `request`.
pub fn semantic_query_text(request: &RetrievalRequest) -> Option<String> {
    let (wiki_refs, remaining) = parse_query_links(&request.query);
    if !remaining.is_empty() {
        return Some(remaining);
    }
    match request.kind {
        RetrievalKind::Search if !wiki_refs.is_empty() => Some(wiki_refs.join(" ")),
        // Empty-query `recommend` with seeds is seed-only PPR mode.
        _ => None,
    }
}

/// Encode the query embedding asynchronously without holding any graph or
/// SQLite locks. Gracefully degrades to `(None, Some(reason))` when embeddings
/// are disabled or inference fails.
pub async fn encode_query_embedding_or_degrade(
    embeddings: Option<&EmbeddingManager>,
    request: &RetrievalRequest,
) -> (Option<Vec<f32>>, Option<String>) {
    let Some(manager) = embeddings else {
        return (None, Some("embeddings unavailable".to_string()));
    };
    if !manager.is_enabled() {
        return (None, Some("embeddings disabled".to_string()));
    }
    let Some(query_text) = semantic_query_text(request) else {
        return (None, None);
    };

    match manager.encode_query_texts(&[query_text]).await {
        Ok(mut vecs) => match vecs.pop() {
            Some(v) => match l2_normalize(&v) {
                Some(norm) => (Some(norm), None),
                None => (
                    None,
                    Some("query embedding had zero or non-finite L2 norm".to_string()),
                ),
            },
            None => (
                None,
                Some("embedding provider returned empty query vector list".to_string()),
            ),
        },
        Err(err) => {
            tracing::warn!(
                error = %err,
                "Query embedding failed; degrading to lexical + graph retrieval"
            );
            (None, Some(format!("embedding error: {err}")))
        }
    }
}

/// Unified async retrieval entrypoint over `IndexStore` + `Arc<GraphSnapshot>` +
/// optional `EmbeddingManager`.
///
/// Callers MUST clone `Arc<GraphSnapshot>` under `graph.read().await` and drop
/// the read lock BEFORE calling this function.
pub async fn retrieve(
    store: &IndexStore,
    snapshot: Arc<GraphSnapshot>,
    embeddings: Option<&EmbeddingManager>,
    request: &RetrievalRequest,
) -> Result<RetrievalOutcome, IndexError> {
    let (query_embedding, degraded_reason) =
        encode_query_embedding_or_degrade(embeddings, request).await;
    retrieve_with_query_embedding(
        store,
        &snapshot,
        query_embedding.as_deref(),
        degraded_reason,
        request,
    )
}

/// Internal state protected by [`std::sync::Mutex`] inside [`IndexHandle`].
struct CachedIndexStore {
    store: IndexStore,
    /// Last observed SQLite `PRAGMA data_version` on `store`, used to detect
    /// external WAL commits from another process (`NotesSync.app`) and
    /// invalidate cached vectors/metadata.
    last_data_version: Option<i64>,
    /// Cached full chunk vector matrix (`chunks` + decoded `f32` vectors),
    /// lazily populated on semantic queries and invalidated on any mutation.
    cached_vectors: Option<Arc<ChunkVectorMatrix>>,
    /// Cached chunk metadata without decoded `f32` vectors, lazily populated
    /// on lexical-only / seed-only queries when `cached_vectors` is `None`.
    cached_metadata: Option<Arc<ChunkVectorMatrix>>,
}

impl CachedIndexStore {
    fn new(store: IndexStore) -> Self {
        let last_data_version = store.data_version().ok();
        Self {
            store,
            last_data_version,
            cached_vectors: None,
            cached_metadata: None,
        }
    }

    fn invalidate_cache(&mut self) {
        self.cached_vectors = None;
        self.cached_metadata = None;
    }

    /// Check whether an external process committed a new SQLite generation
    /// (`<index_dir>/current`) or a WAL write (`PRAGMA data_version`).
    ///
    /// Returns `Some(new_dim)` when the active generation store was reopened
    /// and swapped so [`IndexHandle`] can refresh its cached `dim` atomic.
    fn refresh_if_external_changed(&mut self) -> Option<usize> {
        match self.store.try_reopen_current() {
            Ok(Some(new_store)) => {
                let old_gen = self.store.generation();
                let new_gen = new_store.generation();
                let new_dim = new_store.meta().dim;
                tracing::info!(
                    old_gen,
                    new_gen,
                    new_dim,
                    "Reopened IndexStore after external generation swap"
                );
                self.store = new_store;
                self.last_data_version = self.store.data_version().ok();
                self.invalidate_cache();
                return Some(new_dim);
            }
            Ok(None) => {}
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    "Skipping external generation refresh; continuing with current store"
                );
            }
        }

        match self.store.data_version() {
            Ok(version) if self.last_data_version != Some(version) => {
                tracing::debug!(
                    prev = ?self.last_data_version,
                    current = version,
                    "Detected external SQLite WAL commit via PRAGMA data_version; invalidating cache"
                );
                self.last_data_version = Some(version);
                self.invalidate_cache();
            }
            Ok(_) => {}
            Err(err) => {
                tracing::debug!(error = %err, "Failed to read SQLite PRAGMA data_version");
            }
        }

        None
    }

    fn upsert_notes_batch(&mut self, notes: &[NoteIndexInput]) -> usize {
        let mut written = 0usize;
        for note in notes {
            match self.store.upsert_note(note) {
                Ok(()) => written += 1,
                Err(err) => {
                    tracing::warn!(
                        path = %note.path,
                        error = %err,
                        "Failed to upsert note into IndexStore"
                    );
                }
            }
        }
        if written > 0 {
            self.invalidate_cache();
        }
        written
    }

    fn delete_note(&mut self, path: &str) -> Result<bool, IndexError> {
        let deleted = self.store.delete_note(path)?;
        self.invalidate_cache();
        Ok(deleted)
    }

    fn delete_notes_batch(&mut self, paths: &[String]) -> Result<usize, IndexError> {
        let mut deleted = 0usize;
        for path in paths {
            if self.store.delete_note(path)? {
                deleted += 1;
            }
        }
        if deleted > 0 {
            self.invalidate_cache();
        }
        Ok(deleted)
    }

    fn commit_generation(
        &mut self,
        staging: StagingGeneration,
        stale_gen_grace: Duration,
    ) -> Result<(u64, usize), IndexError> {
        let generation = self.store.commit_generation(staging, stale_gen_grace)?;
        let new_dim = self.store.meta().dim;
        self.last_data_version = self.store.data_version().ok();
        self.invalidate_cache();
        Ok((generation, new_dim))
    }

    fn replace_store(&mut self, new_store: IndexStore) -> usize {
        let new_dim = new_store.meta().dim;
        self.store = new_store;
        self.last_data_version = self.store.data_version().ok();
        self.invalidate_cache();
        new_dim
    }

    fn matrix_for_query(
        &mut self,
        needs_vectors: bool,
    ) -> Result<Arc<ChunkVectorMatrix>, IndexError> {
        if needs_vectors {
            if let Some(mat) = &self.cached_vectors {
                return Ok(Arc::clone(mat));
            }
            let mat = Arc::new(self.store.load_chunk_vector_matrix()?);
            self.cached_vectors = Some(Arc::clone(&mat));
            self.cached_metadata = None;
            Ok(mat)
        } else {
            if let Some(mat) = &self.cached_vectors {
                return Ok(Arc::clone(mat));
            }
            if let Some(mat) = &self.cached_metadata {
                return Ok(Arc::clone(mat));
            }
            let mat = Arc::new(self.store.load_chunk_metadata_only()?);
            self.cached_metadata = Some(Arc::clone(&mat));
            Ok(mat)
        }
    }
}

/// Async-safe handle to [`IndexStore`] that offloads all synchronous SQLite
/// I/O and vector scans onto [`tokio::task::spawn_blocking`], caches the
/// in-memory [`ChunkVectorMatrix`] between writes, and coordinates single-flight
/// vault indexing.
#[derive(Clone)]
pub struct IndexHandle {
    inner: Arc<std::sync::Mutex<CachedIndexStore>>,
    dim: Arc<AtomicUsize>,
    index_lock: Arc<tokio::sync::Mutex<()>>,
}

impl IndexHandle {
    /// Wrap an opened [`IndexStore`] in a cached, `spawn_blocking`-backed handle.
    pub fn new(store: IndexStore) -> Self {
        let dim = store.meta().dim;
        Self {
            inner: Arc::new(std::sync::Mutex::new(CachedIndexStore::new(store))),
            dim: Arc::new(AtomicUsize::new(dim)),
            index_lock: Arc::new(tokio::sync::Mutex::new(())),
        }
    }

    /// Vector dimension recorded in the active store's `IndexMeta`.
    pub fn dim(&self) -> usize {
        self.dim.load(Ordering::Acquire)
    }

    /// Acquire the single-flight indexing lock without blocking if another task
    /// is already indexing the vault.
    pub fn try_lock_indexing(&self) -> Option<tokio::sync::OwnedMutexGuard<()>> {
        self.index_lock.clone().try_lock_owned().ok()
    }

    /// Acquire the single-flight indexing lock asynchronously.
    pub async fn lock_indexing(&self) -> tokio::sync::OwnedMutexGuard<()> {
        self.index_lock.clone().lock_owned().await
    }

    /// Wait until any in-flight indexing pass has released the single-flight lock.
    #[cfg(test)]
    pub async fn wait_for_indexing(&self) {
        let _guard = self.index_lock.lock().await;
    }

    /// Read the active store's [`IndexMeta`] off the Tokio async worker thread.
    pub async fn meta(&self) -> Result<IndexMeta, IndexError> {
        let inner = Arc::clone(&self.inner);
        let dim_atomic = Arc::clone(&self.dim);
        tokio::task::spawn_blocking(move || {
            let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(new_dim) = guard.refresh_if_external_changed() {
                dim_atomic.store(new_dim, Ordering::Release);
            }
            guard.store.meta().clone()
        })
        .await
        .map_err(|e| IndexError::TaskJoin {
            reason: format!("meta task failed: {e}"),
        })
    }

    /// Read `(indexed_notes, indexed_chunks)` counts off the Tokio async worker thread.
    pub async fn counts(&self) -> Result<(usize, usize), IndexError> {
        let inner = Arc::clone(&self.inner);
        let dim_atomic = Arc::clone(&self.dim);
        tokio::task::spawn_blocking(move || {
            let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(new_dim) = guard.refresh_if_external_changed() {
                dim_atomic.store(new_dim, Ordering::Release);
            }
            guard.store.count_notes_and_chunks()
        })
        .await
        .map_err(|e| IndexError::TaskJoin {
            reason: format!("counts task failed: {e}"),
        })?
    }

    /// List `(path, content_hash, mtime_ns, ...)` stats for all indexed notes
    /// off the Tokio async worker thread.
    pub async fn list_note_stats(&self) -> Result<Vec<StoredNoteStat>, IndexError> {
        let inner = Arc::clone(&self.inner);
        let dim_atomic = Arc::clone(&self.dim);
        tokio::task::spawn_blocking(move || {
            let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(new_dim) = guard.refresh_if_external_changed() {
                dim_atomic.store(new_dim, Ordering::Release);
            }
            guard.store.list_note_stats()
        })
        .await
        .map_err(|e| IndexError::TaskJoin {
            reason: format!("list_note_stats task failed: {e}"),
        })?
    }

    /// Refresh `(mtime_ns, size_bytes)` for `content_hash`-matched notes off
    /// the Tokio async worker thread without invalidating cached vectors.
    pub async fn refresh_note_stats_batch(
        &self,
        updates: Vec<(String, i64, u64)>,
    ) -> Result<usize, IndexError> {
        if updates.is_empty() {
            return Ok(0);
        }
        let inner = Arc::clone(&self.inner);
        tokio::task::spawn_blocking(move || {
            let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.store.refresh_note_stats_batch(&updates)
        })
        .await
        .map_err(|e| IndexError::TaskJoin {
            reason: format!("refresh_note_stats_batch task failed: {e}"),
        })?
    }

    /// Upsert a batch of notes off the Tokio async worker thread and invalidate
    /// the cached chunk matrix if at least one note was written.
    pub async fn upsert_notes_batch(&self, notes: Vec<NoteIndexInput>) -> Result<usize, IndexError> {
        if notes.is_empty() {
            return Ok(0);
        }
        let inner = Arc::clone(&self.inner);
        tokio::task::spawn_blocking(move || {
            let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
            Ok(guard.upsert_notes_batch(&notes))
        })
        .await
        .map_err(|e| IndexError::TaskJoin {
            reason: format!("upsert_notes_batch task failed: {e}"),
        })?
    }

    /// Delete a single note by vault-relative path off the Tokio async worker
    /// thread and invalidate cached vectors/metadata.
    pub async fn delete_note(&self, path: &str) -> Result<bool, IndexError> {
        let normalized = normalize_vault_path(path);
        let inner = Arc::clone(&self.inner);
        tokio::task::spawn_blocking(move || {
            let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.delete_note(&normalized)
        })
        .await
        .map_err(|e| IndexError::TaskJoin {
            reason: format!("delete_note task failed: {e}"),
        })?
    }

    /// Delete a batch of notes off the Tokio async worker thread and invalidate
    /// cached vectors/metadata if at least one row was deleted.
    pub async fn delete_notes_batch(&self, paths: Vec<String>) -> Result<usize, IndexError> {
        if paths.is_empty() {
            return Ok(0);
        }
        let inner = Arc::clone(&self.inner);
        tokio::task::spawn_blocking(move || {
            let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.delete_notes_batch(&paths)
        })
        .await
        .map_err(|e| IndexError::TaskJoin {
            reason: format!("delete_notes_batch task failed: {e}"),
        })?
    }

    /// Create a fresh [`StagingGeneration`] DB on disk while live queries keep
    /// serving from the current generation.
    pub async fn begin_rebuild_generation(
        &self,
        new_meta: IndexMeta,
    ) -> Result<StagingGeneration, IndexError> {
        let inner = Arc::clone(&self.inner);
        tokio::task::spawn_blocking(move || {
            let guard = inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.store.begin_rebuild_generation(&new_meta)
        })
        .await
        .map_err(|e| IndexError::TaskJoin {
            reason: format!("begin_rebuild_generation task failed: {e}"),
        })?
    }

    /// Atomically commit a populated [`StagingGeneration`], swap the active
    /// SQLite connection and dimension, and invalidate cached vectors/metadata.
    pub async fn commit_generation(
        &self,
        staging: StagingGeneration,
        stale_gen_grace: Duration,
    ) -> Result<u64, IndexError> {
        let inner = Arc::clone(&self.inner);
        let dim_atomic = Arc::clone(&self.dim);
        tokio::task::spawn_blocking(move || {
            let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
            let (generation, new_dim) = guard.commit_generation(staging, stale_gen_grace)?;
            dim_atomic.store(new_dim, Ordering::Release);
            Ok(generation)
        })
        .await
        .map_err(|e| IndexError::TaskJoin {
            reason: format!("commit_generation task failed: {e}"),
        })?
    }

    /// Replace the underlying [`IndexStore`] atomically, updating `dim()` and
    /// invalidating cached vectors/metadata.
    pub async fn replace_store(&self, new_store: IndexStore) -> Result<(), IndexError> {
        let inner = Arc::clone(&self.inner);
        let dim_atomic = Arc::clone(&self.dim);
        tokio::task::spawn_blocking(move || {
            let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
            let new_dim = guard.replace_store(new_store);
            dim_atomic.store(new_dim, Ordering::Release);
        })
        .await
        .map_err(|e| IndexError::TaskJoin {
            reason: format!("replace_store task failed: {e}"),
        })
    }

    /// Checkpoint the active SQLite WAL off the Tokio async worker thread.
    pub async fn checkpoint_wal(&self) -> Result<(), IndexError> {
        let inner = Arc::clone(&self.inner);
        tokio::task::spawn_blocking(move || {
            let guard = inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.store.checkpoint_wal()
        })
        .await
        .map_err(|e| IndexError::TaskJoin {
            reason: format!("checkpoint_wal task failed: {e}"),
        })?
    }

    /// Run hybrid retrieval off the Tokio async worker thread using the cached
    /// [`ChunkVectorMatrix`] (or lightweight metadata-only cache when
    /// `query_embedding` is `None`).
    pub async fn retrieve_with_query_embedding(
        &self,
        snapshot: Arc<GraphSnapshot>,
        query_embedding: Option<Vec<f32>>,
        degraded_reason: Option<String>,
        request: RetrievalRequest,
    ) -> Result<RetrievalOutcome, IndexError> {
        let inner = Arc::clone(&self.inner);
        let dim_atomic = Arc::clone(&self.dim);
        tokio::task::spawn_blocking(move || {
            let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(new_dim) = guard.refresh_if_external_changed() {
                dim_atomic.store(new_dim, Ordering::Release);
            }
            let needs_vectors = query_embedding.is_some();
            let matrix = guard.matrix_for_query(needs_vectors)?;
            retrieve_with_matrix(
                &guard.store,
                &matrix,
                &snapshot,
                query_embedding.as_deref(),
                degraded_reason,
                &request,
            )
        })
        .await
        .map_err(|e| IndexError::TaskJoin {
            reason: format!("retrieval blocking task failed: {e}"),
        })?
    }
}

/// Synchronous core retrieval kernel executed after query embedding (loads the
/// chunk matrix or metadata from `store` and delegates to
/// [`retrieve_with_matrix`]).
pub fn retrieve_with_query_embedding(
    store: &IndexStore,
    snapshot: &GraphSnapshot,
    query_embedding: Option<&[f32]>,
    degraded_reason: Option<String>,
    request: &RetrievalRequest,
) -> Result<RetrievalOutcome, IndexError> {
    let matrix = if query_embedding.is_some() {
        store.load_chunk_vector_matrix()?
    } else {
        store.load_chunk_metadata_only()?
    };
    retrieve_with_matrix(
        store,
        &matrix,
        snapshot,
        query_embedding,
        degraded_reason,
        request,
    )
}

/// Synchronous core retrieval kernel operating over a preloaded or cached
/// [`ChunkVectorMatrix`].
pub fn retrieve_with_matrix(
    store: &IndexStore,
    matrix: &ChunkVectorMatrix,
    snapshot: &GraphSnapshot,
    query_embedding: Option<&[f32]>,
    mut degraded_reason: Option<String>,
    request: &RetrievalRequest,
) -> Result<RetrievalOutcome, IndexError> {
    let (wiki_refs, remaining_text) = parse_query_links(&request.query);
    let effective_excluded =
        effective_excluded_folders(&request.excluded_folders, &request.include_folders);

    // Combine explicit seed refs from `[[wiki-links]]` in query + `request.seeds`.
    let mut raw_explicit_refs = wiki_refs.clone();
    for seed in &request.seeds {
        let trimmed = seed.trim();
        if !trimmed.is_empty() && !raw_explicit_refs.iter().any(|s| s == trimmed) {
            raw_explicit_refs.push(trimmed.to_string());
        }
    }

    // Resolve explicit seeds (`#`-safe) against GraphSnapshot, filtering out excluded folders.
    let mut explicit_seed_nodes: Vec<ResolvedGraphNode> = Vec::new();
    let mut explicit_seed_node_set: HashSet<u32> = HashSet::new();
    let mut explicit_seed_labels: Vec<String> = Vec::new();
    let mut explicit_whole_note_paths: HashSet<String> = HashSet::new();
    let mut explicit_section_keys: HashSet<(String, String)> = HashSet::new();

    for raw_ref in &raw_explicit_refs {
        for resolved in snapshot.resolve_seed_ref(raw_ref) {
            let Some(owner_path) = resolved_node_path(snapshot, resolved) else {
                continue;
            };
            if is_path_excluded(
                owner_path,
                &request.excluded_folders,
                &request.include_folders,
            ) {
                continue;
            }
            if explicit_seed_node_set.insert(resolved.node_id()) {
                explicit_seed_nodes.push(resolved);
            }
            let label = resolved_node_label(snapshot, resolved);
            if !explicit_seed_labels.contains(&label) {
                explicit_seed_labels.push(label);
            }
            match resolved {
                ResolvedGraphNode::Note(_) => {
                    explicit_whole_note_paths.insert(owner_path.to_string());
                }
                ResolvedGraphNode::Section(sec_node_id) => {
                    if let Some(sec) = snapshot.section_by_node_id(sec_node_id) {
                        explicit_section_keys
                            .insert((owner_path.to_string(), sec.section_id.clone()));
                    }
                }
            }
        }
    }

    let is_seed_only_recommend = request.kind == RetrievalKind::Recommend
        && remaining_text.trim().is_empty()
        && !explicit_seed_nodes.is_empty();

    // Early return on completely empty search / recommend with no text and no seeds.
    if remaining_text.trim().is_empty() && raw_explicit_refs.is_empty() {
        let mode = if degraded_reason.is_some() {
            RetrievalMode::DegradedLexical
        } else {
            RetrievalMode::Hybrid
        };
        return Ok(RetrievalOutcome {
            query: request.query.clone(),
            mode,
            degraded_reason,
            explicit_seeds: explicit_seed_labels,
            auto_seeds: Vec::new(),
            excluded_folders: effective_excluded,
            results: Vec::new(),
        });
    }

    // Verify query embedding dimensionality against the store's vector matrix.
    let active_query_vec: Option<Vec<f32>> = match query_embedding {
        Some(vec) if vec.len() == matrix.dim => l2_normalize(vec),
        Some(vec) if matrix.chunks.is_empty() => l2_normalize(vec),
        Some(vec) => {
            degraded_reason = Some(format!(
                "query embedding dim {} does not match index dim {}",
                vec.len(),
                matrix.dim
            ));
            None
        }
        None => None,
    };

    let mode = if degraded_reason.is_some() {
        RetrievalMode::DegradedLexical
    } else {
        RetrievalMode::Hybrid
    };

    // -----------------------------------------------------------------------
    // Pass 1a: Lexical FTS5 leg
    // -----------------------------------------------------------------------
    let fts_text = if !remaining_text.trim().is_empty() {
        remaining_text.clone()
    } else if request.kind == RetrievalKind::Search && !wiki_refs.is_empty() {
        wiki_refs.join(" ")
    } else {
        String::new()
    };

    let fts_mode = match request.kind {
        RetrievalKind::Search => FtsQueryMode::Search,
        RetrievalKind::Recommend => FtsQueryMode::Recommend,
    };
    let fts_excluded_owned =
        fts_prefilter_exclusions(&request.excluded_folders, &request.include_folders);
    let fts_excluded_refs: Vec<&str> = fts_excluded_owned.iter().map(String::as_str).collect();

    let fts_chunk_hits: Vec<FtsChunkHit> = if fts_text.trim().is_empty() {
        Vec::new()
    } else {
        store
            .search_fts(
                &fts_text,
                fts_mode,
                &fts_excluded_refs,
                request.path_prefix.as_deref(),
                PASS1_CANDIDATE_LIMIT * 4,
            )?
            .into_iter()
            .filter(|hit| {
                !is_path_excluded(
                    &hit.note_path,
                    &request.excluded_folders,
                    &request.include_folders,
                ) && matches_path_prefix(&hit.note_path, request.path_prefix.as_deref())
            })
            .collect()
    };

    // Aggregate chunks into section candidates keyed by canonical `address`.
    let mut candidates: HashMap<String, SectionCandidate> = HashMap::new();

    for hit in fts_chunk_hits {
        let s_lex = calibrate_lexical(hit.bm25_raw);
        let entry = candidates
            .entry(hit.address.clone())
            .or_insert_with(|| SectionCandidate::from_fts(&hit));
        entry.merge_fts(&hit, s_lex);
    }

    // Rank lexical section candidates (top PASS1_CANDIDATE_LIMIT).
    let mut lex_ranked: Vec<(String, f64)> = candidates
        .iter()
        .filter(|(_, c)| c.s_lex > 0.0)
        .map(|(addr, c)| (addr.clone(), c.s_lex))
        .collect();
    lex_ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    lex_ranked.truncate(PASS1_CANDIDATE_LIMIT);
    for (idx, (addr, _)) in lex_ranked.iter().enumerate() {
        if let Some(c) = candidates.get_mut(addr) {
            c.lex_rank = Some(idx + 1);
        }
    }

    // -----------------------------------------------------------------------
    // Pass 1b: Semantic multi-chunk cosine leg
    // -----------------------------------------------------------------------
    if let Some(q_vec) = active_query_vec.as_deref()
        && !matrix.chunks.is_empty()
        && matrix.vectors.len() >= matrix.chunks.len() * matrix.dim
    {
        // Aggregate per-section best & second-best cosine across chunks.
        let mut sem_agg: HashMap<String, SemSectionAccum> = HashMap::new();
        for (row_idx, chunk) in matrix.chunks.iter().enumerate() {
            if is_path_excluded(
                &chunk.note_path,
                &request.excluded_folders,
                &request.include_folders,
            ) || !matches_path_prefix(&chunk.note_path, request.path_prefix.as_deref())
            {
                continue;
            }
            let cos = (dot_product(q_vec, matrix.vector(row_idx)) as f64).clamp(-1.0, 1.0);
            sem_agg
                .entry(chunk.address.clone())
                .and_modify(|acc| acc.observe(row_idx, cos))
                .or_insert_with(|| SemSectionAccum::new(row_idx, cos));
        }

        let mut sem_ranked: Vec<(String, f64, f64, usize)> = sem_agg
            .into_iter()
            .filter_map(|(addr, acc)| {
                let c1 = calibrate_semantic(acc.best_cos);
                let c2 = calibrate_semantic(acc.second_cos);
                let s_sem_cal = (c1 + SECOND_CHUNK_SEM_WEIGHT * c2).clamp(0.0, 1.0);
                // Only assign semantic RRF rank to sections above the calibrated
                // semantic floor (`s_sem_cal > 0.0`), matching `lex_ranked` (`s_lex > 0.0`)
                // so noise-floor cosine scores never distort RRF for graph-only hits.
                if s_sem_cal > 0.0 {
                    Some((addr, s_sem_cal, acc.best_cos, acc.best_row_idx))
                } else {
                    None
                }
            })
            .collect();

        sem_ranked.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| b.2.total_cmp(&a.2))
                .then_with(|| a.0.cmp(&b.0))
        });
        sem_ranked.truncate(PASS1_CANDIDATE_LIMIT);

        for (idx, (addr, s_sem_cal, best_cos, best_row_idx)) in sem_ranked.into_iter().enumerate() {
            let chunk = &matrix.chunks[best_row_idx];
            let entry = candidates
                .entry(addr)
                .or_insert_with(|| SectionCandidate::from_chunk(chunk));
            entry.merge_semantic(chunk, best_cos, s_sem_cal, idx + 1);
        }
    }

    // -----------------------------------------------------------------------
    // Pass 1 -> Pass 2: Auto-seeding + 1-pass privacy-masked two-tier PPR
    // -----------------------------------------------------------------------
    let mut ppr_seeds: Vec<WeightedSeed> = explicit_seed_nodes
        .iter()
        .map(|node| WeightedSeed {
            node_id: node.node_id(),
            weight: 1.0,
        })
        .collect();

    let mut auto_seed_labels: Vec<String> = Vec::new();
    let mut max_auto_seed_evidence: f64 = 0.0;

    let mut auto_candidates: Vec<(&String, f64)> = candidates
        .iter()
        .filter_map(|(addr, c)| {
            let evidence = c.s_lex.max(c.s_sem_cal);
            if evidence >= AUTO_SEED_THRESHOLD {
                Some((addr, evidence))
            } else {
                None
            }
        })
        .collect();
    auto_candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));

    let mut auto_seeded_nodes: HashSet<u32> = HashSet::new();
    for (addr, evidence) in auto_candidates {
        if auto_seed_labels.len() >= MAX_AUTO_SEEDS {
            break;
        }
        let Some(cand) = candidates.get(addr) else {
            continue;
        };
        let Some(note_idx) = snapshot.note_index(&cand.path) else {
            continue;
        };
        let resolved = cand
            .section_id
            .as_deref()
            .and_then(|sid| snapshot.section_node_id(note_idx, sid))
            .map(ResolvedGraphNode::Section)
            .unwrap_or(ResolvedGraphNode::Note(note_idx));

        let node_id = resolved.node_id();
        if explicit_seed_node_set.contains(&node_id) || !auto_seeded_nodes.insert(node_id) {
            continue;
        }
        ppr_seeds.push(WeightedSeed {
            node_id,
            weight: AUTO_SEED_WEIGHT_SCALE * (evidence as f32),
        });
        auto_seed_labels.push(resolved_node_label(snapshot, resolved));
        if evidence > max_auto_seed_evidence {
            max_auto_seed_evidence = evidence;
        }
    }

    let auto_only_ppr = explicit_seed_nodes.is_empty() && !auto_seed_labels.is_empty();

    // Index chunks by note_path for pure-graph Note-to-section landing resolution.
    let mut chunks_by_note: HashMap<&str, Vec<&StoredChunkMeta>> = HashMap::new();
    for chunk in &matrix.chunks {
        chunks_by_note
            .entry(chunk.note_path.as_str())
            .or_default()
            .push(chunk);
    }

    let mut graph_ranked_addrs: HashSet<String> = HashSet::new();

    if !ppr_seeds.is_empty() && snapshot.node_count() > 0 {
        let ppr_config = TwoTierPprConfig {
            excluded_folders: request.excluded_folders.clone(),
            include_folders: request.include_folders.clone(),
            ..TwoTierPprConfig::default()
        };
        let ppr = ppr_two_tier(snapshot, &ppr_seeds, &ppr_config);

        // Collect raw PPR mass per canonical section address.
        let mut raw_ppr_by_addr: HashMap<String, f64> = HashMap::new();

        // 1. Direct Section-node PPR mass.
        let notes = snapshot.notes();
        let note_count = notes.len() as u32;
        let directly_seeded_notes: HashSet<u32> = ppr_seeds
            .iter()
            .filter(|seed| {
                seed.node_id < note_count
                    && seed.weight.is_finite()
                    && seed.weight > 0.0
                    && ppr.seeded_note_indices.contains(&seed.node_id)
            })
            .map(|seed| seed.node_id)
            .collect();
        for (sec_idx, &mass) in ppr.section_scores.iter().enumerate() {
            if mass <= 0.0 {
                continue;
            }
            let sec_node_id = note_count + sec_idx as u32;
            let sec = &snapshot.sections()[sec_idx];
            if ppr.seeded_section_nodes.contains(&sec_node_id)
                || directly_seeded_notes.contains(&sec.note_idx)
            {
                continue;
            }
            let note = &notes[sec.note_idx as usize];
            if !matches_path_prefix(&note.path, request.path_prefix.as_deref()) {
                continue;
            }
            if let Some(chunk) = find_chunk_for_section(
                &chunks_by_note,
                &note.path,
                &sec.section_id,
                sec.start_line,
                sec.end_line,
            ) {
                let addr = chunk.address.clone();
                candidates
                    .entry(addr.clone())
                    .or_insert_with(|| SectionCandidate::from_chunk(chunk));
                raw_ppr_by_addr
                    .entry(addr)
                    .and_modify(|v| *v = v.max(mass as f64))
                    .or_insert(mass as f64);
            }
        }

        // 2. Step 5: Resolve Note-node PPR mass onto one best target section `s*`.
        for (note_idx, &note_mass) in ppr.note_scores.iter().enumerate() {
            if note_mass <= 0.0 {
                continue;
            }
            let note = &notes[note_idx];
            if !matches_path_prefix(&note.path, request.path_prefix.as_deref()) {
                continue;
            }
            let Some(note_chunks) = chunks_by_note.get(note.path.as_str()) else {
                continue;
            };
            if note_chunks.is_empty() {
                continue;
            }

            let target_chunk = resolve_note_landing_chunk(
                note_idx as u32,
                snapshot,
                &ppr.section_scores,
                note_chunks,
                &candidates,
            );
            let addr = target_chunk.address.clone();
            candidates
                .entry(addr.clone())
                .or_insert_with(|| SectionCandidate::from_chunk(target_chunk));

            let landed = (NOTE_LANDING_DISCOUNT as f64) * (note_mass as f64);
            raw_ppr_by_addr
                .entry(addr)
                .and_modify(|v| *v = v.max(landed))
                .or_insert(landed);
        }

        // Assign `s_graph` (with auto-seed-only attenuation) and 1-based `graph_rank`.
        let mut graph_ranked: Vec<(String, f64)> = raw_ppr_by_addr
            .into_iter()
            .filter(|(_, raw)| *raw > 0.0)
            .collect();
        graph_ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        for (idx, (addr, raw_ppr)) in graph_ranked.into_iter().enumerate() {
            let rank = idx + 1;
            let mut s_graph = calibrate_graph(raw_ppr);
            if auto_only_ppr {
                s_graph *= max_auto_seed_evidence;
            }
            if let Some(c) = candidates.get_mut(&addr) {
                c.s_graph = s_graph.clamp(0.0, 1.0);
                c.graph_rank = Some(rank);
            }
            if rank <= RECOMMEND_GRAPH_CANDIDATES {
                graph_ranked_addrs.insert(addr);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Fusion (RRF + calibrated Noisy-OR confidence), exclusions & capping
    // -----------------------------------------------------------------------
    let mut scored: Vec<ScoredCandidate> = Vec::with_capacity(candidates.len());

    for cand in candidates.into_values() {
        let rrf = rrf_score(cand.lex_rank, cand.sem_rank, cand.graph_rank, request.rrf_k);
        let score = if is_seed_only_recommend {
            cand.s_graph
        } else {
            calibrated_confidence(cand.s_lex, cand.s_sem_cal, cand.s_graph)
        };
        scored.push(ScoredCandidate { cand, rrf, score });
    }

    let results = match request.kind {
        RetrievalKind::Search => finalize_search_hits(scored, request),
        RetrievalKind::Recommend => finalize_recommend_hits(
            scored,
            snapshot,
            request,
            &explicit_seed_nodes,
            &explicit_whole_note_paths,
            &explicit_section_keys,
            &graph_ranked_addrs,
            is_seed_only_recommend,
        ),
    };

    Ok(RetrievalOutcome {
        query: request.query.clone(),
        mode,
        degraded_reason,
        explicit_seeds: explicit_seed_labels,
        auto_seeds: auto_seed_labels,
        excluded_folders: effective_excluded,
        results,
    })
}

// ---------------------------------------------------------------------------
// Finalization, exclusions & per-note section capping
// ---------------------------------------------------------------------------

fn finalize_search_hits(
    mut scored: Vec<ScoredCandidate>,
    request: &RetrievalRequest,
) -> Vec<NotesHit> {
    let min_score = request.min_score.unwrap_or(SEARCH_MIN_SCORE);
    let limit = request.limit.clamp(1, MAX_SEARCH_LIMIT);

    scored.retain(|s| {
        s.score >= min_score || (request.min_score.is_none() && s.cand.lex_rank.is_some())
    });
    scored.sort_by(|a, b| {
        b.rrf
            .total_cmp(&a.rrf)
            .then_with(|| b.score.total_cmp(&a.score))
            .then_with(|| a.cand.address.cmp(&b.cand.address))
    });

    let mut kept_per_note: HashMap<String, Vec<KeptSection>> = HashMap::new();
    let mut results = Vec::with_capacity(limit);

    for item in scored {
        if results.len() >= limit {
            break;
        }
        let note_kept = kept_per_note.entry(item.cand.path.clone()).or_default();
        if note_kept.len() >= 2 {
            continue;
        }
        if let Some(first) = note_kept.first() {
            if sections_overlap(
                first.section_id.as_deref(),
                first.start_line,
                first.end_line,
                item.cand.section_id.as_deref(),
                item.cand.start_line,
                item.cand.end_line,
            ) {
                continue;
            }
            if item.score < SEARCH_SECOND_SECTION_MIN_SCORE
                || item.score < SEARCH_SECOND_SECTION_RATIO * first.score
            {
                continue;
            }
        }

        note_kept.push(KeptSection {
            section_id: item.cand.section_id.clone(),
            start_line: item.cand.start_line,
            end_line: item.cand.end_line,
            score: item.score,
        });
        results.push(item.into_notes_hit(request.debug));
    }

    results
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal finalizer receives already-resolved seed sets without allocating a wrapper struct"
)]
fn finalize_recommend_hits(
    mut scored: Vec<ScoredCandidate>,
    snapshot: &GraphSnapshot,
    request: &RetrievalRequest,
    explicit_seed_nodes: &[ResolvedGraphNode],
    explicit_whole_note_paths: &HashSet<String>,
    explicit_section_keys: &HashSet<(String, String)>,
    top_graph_addrs: &HashSet<String>,
    is_seed_only: bool,
) -> Vec<NotesHit> {
    let default_floor = if is_seed_only {
        SEED_ONLY_RECOMMEND_MIN_SCORE
    } else {
        DEFAULT_RECOMMEND_MIN_SCORE
    };
    let min_score = request.min_score.unwrap_or(default_floor);
    let limit = request.limit.clamp(1, MAX_RECOMMEND_LIMIT);

    // Build whole-note exclusions from explicit whole-note seeds + `request.exclude`.
    let mut excluded_notes: HashSet<String> = explicit_whole_note_paths.clone();
    for raw_excl in &request.exclude {
        let resolved = snapshot.resolve_seed_ref(raw_excl);
        if resolved.is_empty() {
            let norm = normalize_vault_path(
                raw_excl
                    .trim()
                    .strip_prefix("notes:")
                    .unwrap_or(raw_excl.trim()),
            );
            if !norm.is_empty() {
                excluded_notes.insert(norm);
            }
        } else {
            for node in resolved {
                if let Some(path) = resolved_node_path(snapshot, node) {
                    excluded_notes.insert(path.to_string());
                }
            }
        }
    }

    // Build section-level exclusions from explicit section seeds + `request.exclude_sections`.
    let mut excluded_sections: HashSet<(String, String)> = explicit_section_keys.clone();
    let mut excluded_line_spans: HashMap<String, Vec<(usize, usize)>> = HashMap::new();

    // Populate line-span exclusions for explicit section seeds too so oversized
    // `>4,000`-token `#L<start>..<end>` chunks belonging to a seeded section are
    // suppressed even when the caller didn't duplicate the seed in `exclude_sections`.
    for &node in explicit_seed_nodes {
        if let ResolvedGraphNode::Section(sec_node_id) = node
            && let Some(sec) = snapshot.section_by_node_id(sec_node_id)
            && let Some(note) = snapshot.note_by_id(sec.note_idx)
        {
            excluded_sections.insert((note.path.clone(), sec.section_id.clone()));
            excluded_line_spans
                .entry(note.path.clone())
                .or_default()
                .push((sec.start_line, sec.end_line));
        }
    }

    for sec_node_id in snapshot.resolve_exclude_sections(&request.exclude_sections) {
        if let Some(sec) = snapshot.section_by_node_id(sec_node_id)
            && let Some(note) = snapshot.note_by_id(sec.note_idx)
        {
            excluded_sections.insert((note.path.clone(), sec.section_id.clone()));
            excluded_line_spans
                .entry(note.path.clone())
                .or_default()
                .push((sec.start_line, sec.end_line));
        }
    }
    // Direct string fallback for `exclude_sections` entries not present in GraphSnapshot.
    for entry in &request.exclude_sections {
        if let Some((path, sel)) = split_path_and_selector_fallback(entry) {
            excluded_sections.insert((path, sel));
        }
    }
    // Note paths that have at least one seeded/excluded section (used to suppress
    // whole-note collapsed chunks of tiny notes when a section seed like
    // `notes/tiny.md#1` was passed).
    let excluded_section_note_paths: HashSet<String> = excluded_sections
        .iter()
        .map(|(path, _)| path.clone())
        .collect();

    // Candidate union: (top 60 RRF) ∪ (top 25 resolved PPR sections).
    scored.sort_by(|a, b| {
        b.rrf
            .total_cmp(&a.rrf)
            .then_with(|| b.score.total_cmp(&a.score))
            .then_with(|| a.cand.address.cmp(&b.cand.address))
    });
    let mut union_pool: Vec<ScoredCandidate> = Vec::new();
    for (idx, item) in scored.into_iter().enumerate() {
        if idx < PASS1_CANDIDATE_LIMIT || top_graph_addrs.contains(&item.cand.address) {
            union_pool.push(item);
        }
    }

    // Filter exclusions & calibrated confidence floor.
    union_pool.retain(|item| {
        if item.score < min_score {
            return false;
        }
        if excluded_notes.contains(&item.cand.path) {
            return false;
        }
        if item.cand.is_whole_note && excluded_section_note_paths.contains(&item.cand.path) {
            return false;
        }
        if let Some(sid) = item.cand.section_id.as_deref()
            && excluded_sections.contains(&(item.cand.path.clone(), sid.to_string()))
        {
            return false;
        }
        if item.cand.section_id.is_none()
            && !item.cand.is_whole_note
            && let Some(spans) = excluded_line_spans.get(&item.cand.path)
            && spans
                .iter()
                .any(|&(s, e)| item.cand.start_line <= e && item.cand.end_line >= s)
        {
            return false;
        }
        true
    });

    // Order by calibrated `score` descending (tie-break by `rrf`, then `address`).
    union_pool.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| b.rrf.total_cmp(&a.rrf))
            .then_with(|| a.cand.address.cmp(&b.cand.address))
    });

    // Per-note capping: top 1 section per note by default; allow a 2nd distinct
    // non-overlapping section only if `score >= 0.75`.
    let mut kept_per_note: HashMap<String, Vec<KeptSection>> = HashMap::new();
    let mut results = Vec::with_capacity(limit);

    for item in union_pool {
        if results.len() >= limit {
            break;
        }
        let note_kept = kept_per_note.entry(item.cand.path.clone()).or_default();
        if note_kept.len() >= 2 {
            continue;
        }
        if let Some(first) = note_kept.first() {
            if item.score < RECOMMEND_SECOND_SECTION_MIN_SCORE {
                continue;
            }
            if sections_overlap(
                first.section_id.as_deref(),
                first.start_line,
                first.end_line,
                item.cand.section_id.as_deref(),
                item.cand.start_line,
                item.cand.end_line,
            ) {
                continue;
            }
        }

        note_kept.push(KeptSection {
            section_id: item.cand.section_id.clone(),
            start_line: item.cand.start_line,
            end_line: item.cand.end_line,
            score: item.score,
        });
        results.push(item.into_notes_hit(request.debug));
    }

    results
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

struct KeptSection {
    section_id: Option<String>,
    start_line: usize,
    end_line: usize,
    score: f64,
}

struct SemSectionAccum {
    best_row_idx: usize,
    best_cos: f64,
    second_cos: f64,
}

impl SemSectionAccum {
    fn new(row_idx: usize, cos: f64) -> Self {
        Self {
            best_row_idx: row_idx,
            best_cos: cos,
            second_cos: 0.0,
        }
    }

    fn observe(&mut self, row_idx: usize, cos: f64) {
        if cos > self.best_cos {
            self.second_cos = self.best_cos;
            self.best_cos = cos;
            self.best_row_idx = row_idx;
        } else if cos > self.second_cos {
            self.second_cos = cos;
        }
    }
}

struct SectionCandidate {
    address: String,
    path: String,
    title: String,
    section_id: Option<String>,
    section_path: Option<String>,
    section_tokens: usize,
    is_whole_note: bool,
    content_hash: String,
    start_line: usize,
    end_line: usize,
    text_body: String,
    best_text_evidence: f64,
    s_lex: f64,
    lex_rank: Option<usize>,
    matched_terms: Vec<String>,
    best_cos: f64,
    s_sem_cal: f64,
    sem_rank: Option<usize>,
    s_graph: f64,
    graph_rank: Option<usize>,
}

impl SectionCandidate {
    fn from_fts(hit: &FtsChunkHit) -> Self {
        Self {
            address: hit.address.clone(),
            path: hit.note_path.clone(),
            title: hit.title.clone(),
            section_id: hit.section_id.clone(),
            section_path: hit.section_path.clone(),
            section_tokens: hit.section_tokens,
            is_whole_note: hit.is_whole_note,
            content_hash: hit.content_hash.clone(),
            start_line: hit.start_line,
            end_line: hit.end_line,
            text_body: hit.text_body.clone(),
            best_text_evidence: 0.0,
            s_lex: 0.0,
            lex_rank: None,
            matched_terms: Vec::new(),
            best_cos: 0.0,
            s_sem_cal: 0.0,
            sem_rank: None,
            s_graph: 0.0,
            graph_rank: None,
        }
    }

    fn from_chunk(chunk: &StoredChunkMeta) -> Self {
        Self {
            address: chunk.address.clone(),
            path: chunk.note_path.clone(),
            title: chunk.title.clone(),
            section_id: chunk.section_id.clone(),
            section_path: chunk.section_path.clone(),
            section_tokens: chunk.section_tokens,
            is_whole_note: chunk.is_whole_note,
            content_hash: chunk.content_hash.clone(),
            start_line: chunk.start_line,
            end_line: chunk.end_line,
            text_body: chunk.text_body.clone(),
            best_text_evidence: 0.0,
            s_lex: 0.0,
            lex_rank: None,
            matched_terms: Vec::new(),
            best_cos: 0.0,
            s_sem_cal: 0.0,
            sem_rank: None,
            s_graph: 0.0,
            graph_rank: None,
        }
    }

    fn merge_fts(&mut self, hit: &FtsChunkHit, s_lex: f64) {
        if s_lex > self.s_lex {
            self.s_lex = s_lex;
        }
        if s_lex > self.best_text_evidence {
            self.best_text_evidence = s_lex;
            self.start_line = hit.start_line;
            self.end_line = hit.end_line;
            self.text_body = hit.text_body.clone();
        }
        for term in &hit.matched_terms {
            if !self.matched_terms.contains(term) {
                self.matched_terms.push(term.clone());
            }
        }
    }

    fn merge_semantic(
        &mut self,
        chunk: &StoredChunkMeta,
        best_cos: f64,
        s_sem_cal: f64,
        rank: usize,
    ) {
        self.best_cos = best_cos;
        self.s_sem_cal = s_sem_cal;
        self.sem_rank = Some(rank);
        if s_sem_cal > self.best_text_evidence {
            self.best_text_evidence = s_sem_cal;
            self.start_line = chunk.start_line;
            self.end_line = chunk.end_line;
            self.text_body = chunk.text_body.clone();
        }
    }
}

struct ScoredCandidate {
    cand: SectionCandidate,
    rrf: f64,
    score: f64,
}

impl ScoredCandidate {
    fn into_notes_hit(self, debug: bool) -> NotesHit {
        let name = file_stem(&self.cand.path);
        let snippet = extract_snippet(&self.cand.text_body);
        let semantic = self.cand.best_cos.clamp(0.0, 1.0);
        let graph = self.cand.s_graph.clamp(0.0, 1.0);
        let signals = if debug {
            Some(NotesSignalBreakdown {
                lexical_bm25: self.cand.s_lex,
                lexical_rank: self.cand.lex_rank,
                semantic_cosine: semantic,
                semantic_rank: self.cand.sem_rank,
                graph_ppr: graph,
                graph_rank: self.cand.graph_rank,
                rrf: self.rrf,
            })
        } else {
            None
        };

        NotesHit {
            address: self.cand.address,
            path: self.cand.path,
            name,
            title: self.cand.title,
            section_id: self.cand.section_id,
            section_path: self.cand.section_path,
            section_tokens: self.cand.section_tokens,
            is_whole_note: self.cand.is_whole_note,
            content_hash: self.cand.content_hash,
            start_line: self.cand.start_line,
            end_line: self.cand.end_line,
            snippet,
            score: self.score.clamp(0.0, 1.0),
            matched_terms: self.cand.matched_terms,
            signals,
            semantic,
            graph,
        }
    }
}

fn find_chunk_for_section<'a>(
    chunks_by_note: &'a HashMap<&str, Vec<&'a StoredChunkMeta>>,
    note_path: &str,
    section_id: &str,
    sec_start_line: usize,
    sec_end_line: usize,
) -> Option<&'a StoredChunkMeta> {
    let chunks = chunks_by_note.get(note_path)?;
    // 1. Exact `section_id` match.
    if let Some(found) = chunks
        .iter()
        .find(|c| c.section_id.as_deref() == Some(section_id))
    {
        return Some(*found);
    }
    // 2. Whole-note collapse fallback (tiny / bounded single-section note).
    if let Some(found) = chunks.iter().find(|c| c.is_whole_note) {
        return Some(*found);
    }
    // 3. Oversized `#L` / long-preamble chunk fallback: match a chunk whose
    //    line span overlaps `[sec_start_line, sec_end_line]`.
    if let Some(found) = chunks.iter().find(|c| {
        c.section_id.is_none() && c.start_line <= sec_end_line && c.end_line >= sec_start_line
    }) {
        return Some(*found);
    }
    chunks.first().copied()
}

/// Step 5 `Note`-node PPR landing -> best target section resolution (Plan §3.1.4 #5).
fn resolve_note_landing_chunk<'a>(
    note_idx: u32,
    snapshot: &GraphSnapshot,
    section_scores: &[f32],
    note_chunks: &[&'a StoredChunkMeta],
    candidates: &HashMap<String, SectionCandidate>,
) -> &'a StoredChunkMeta {
    // Helper to look up direct PPR score of a chunk's section in `GraphSnapshot`.
    let direct_ppr = |chunk: &StoredChunkMeta| -> f64 {
        let Some(sid) = chunk.section_id.as_deref() else {
            return 0.0;
        };
        let Some(sec_node_id) = snapshot.section_node_id(note_idx, sid) else {
            return 0.0;
        };
        let Some(sec_idx) = (sec_node_id as usize).checked_sub(snapshot.note_count()) else {
            return 0.0;
        };
        section_scores.get(sec_idx).copied().unwrap_or(0.0) as f64
    };

    // 1. If any section of `n` had lexical or semantic signal in Pass 1 (>= 0.15),
    //    pick `argmax_s (0.6 * max(s_sem_cal, s_lex) + 0.4 * saturate_ppr(ppr[s]))`.
    let mut best_pass1: Option<(&'a StoredChunkMeta, f64)> = None;
    for &chunk in note_chunks {
        if let Some(cand) = candidates.get(&chunk.address) {
            let pass1 = cand.s_sem_cal.max(cand.s_lex);
            if pass1 >= NOTE_LANDING_PASS1_FLOOR {
                let combined = 0.6 * pass1 + 0.4 * calibrate_graph(direct_ppr(chunk));
                if best_pass1.is_none_or(|(_, best)| combined > best) {
                    best_pass1 = Some((chunk, combined));
                }
            }
        }
    }
    if let Some((chunk, _)) = best_pass1 {
        return chunk;
    }

    // 2. Else if a section of `n` has direct `ppr[s]` clearly above sibling
    //    containment baseline (`max_direct > 1.2 * min_direct` when multiple
    //    sections have direct PPR, or only one section has direct PPR), pick
    //    `argmax_s ppr[s]`. Otherwise fall through to Rule 3 so uniform
    //    downward containment mass never preempts Rule 3.
    let mut best_direct: Option<(&'a StoredChunkMeta, f64)> = None;
    let mut min_direct = f64::INFINITY;
    let mut seen_sections: HashSet<&str> = HashSet::new();
    for &chunk in note_chunks {
        let mass = direct_ppr(chunk);
        if mass > 0.0 {
            if let Some(sid) = chunk.section_id.as_deref() {
                seen_sections.insert(sid);
            }
            if mass < min_direct {
                min_direct = mass;
            }
            if best_direct.is_none_or(|(_, best)| mass > best) {
                best_direct = Some((chunk, mass));
            }
        }
    }
    if let Some((chunk, max_direct)) = best_direct
        && (seen_sections.len() <= 1 || max_direct > 1.2 * min_direct)
    {
        return chunk;
    }

    // 3. Pure page-level graph neighbor: whole-note if collapsed, else `preamble`
    //    (if non-empty and <= 600 tok), else section `"1"`, else first chunk.
    if let Some(&whole) = note_chunks.iter().find(|c| c.is_whole_note) {
        return whole;
    }
    if let Some(&preamble) = note_chunks.iter().find(|c| {
        c.section_id.as_deref() == Some("preamble")
            && c.section_tokens <= PURE_GRAPH_PREAMBLE_MAX_TOKENS
            && !c.text_body.trim().is_empty()
    }) {
        return preamble;
    }
    if let Some(&sec1) = note_chunks
        .iter()
        .find(|c| c.section_id.as_deref() == Some("1"))
    {
        return sec1;
    }
    note_chunks[0]
}

fn sections_overlap(
    a_id: Option<&str>,
    a_start: usize,
    a_end: usize,
    b_id: Option<&str>,
    b_start: usize,
    b_end: usize,
) -> bool {
    match (a_id, b_id) {
        (Some(sa), Some(sb)) => {
            sa == sb
                || sa
                    .strip_prefix(sb)
                    .is_some_and(|rest| rest.starts_with('.'))
                || sb
                    .strip_prefix(sa)
                    .is_some_and(|rest| rest.starts_with('.'))
        }
        (None, None) => a_start <= b_end && b_start <= a_end,
        _ => false,
    }
}

fn resolved_node_path(snapshot: &GraphSnapshot, node: ResolvedGraphNode) -> Option<&str> {
    match node {
        ResolvedGraphNode::Note(note_idx) => snapshot.note_by_id(note_idx).map(|n| n.path.as_str()),
        ResolvedGraphNode::Section(sec_node_id) => {
            let sec = snapshot.section_by_node_id(sec_node_id)?;
            snapshot.note_by_id(sec.note_idx).map(|n| n.path.as_str())
        }
    }
}

fn resolved_node_label(snapshot: &GraphSnapshot, node: ResolvedGraphNode) -> String {
    match node {
        ResolvedGraphNode::Note(note_idx) => snapshot
            .note_by_id(note_idx)
            .map(|n| n.path.clone())
            .unwrap_or_default(),
        ResolvedGraphNode::Section(sec_node_id) => snapshot
            .section_by_node_id(sec_node_id)
            .and_then(|sec| {
                snapshot
                    .note_by_id(sec.note_idx)
                    .map(|n| format!("{}#{}", n.path, sec.section_id))
            })
            .unwrap_or_default(),
    }
}

fn split_path_and_selector_fallback(entry: &str) -> Option<(String, String)> {
    let trimmed = entry.trim();
    let stripped = trimmed.strip_prefix("notes:").unwrap_or(trimmed);
    let pos = stripped.rfind('#')?;
    let path = normalize_vault_path(stripped[..pos].trim());
    let selector = stripped[pos + 1..].trim();
    if path.is_empty() || selector.is_empty() {
        return None;
    }
    Some((path, selector.to_string()))
}

fn l2_normalize(vec: &[f32]) -> Option<Vec<f32>> {
    if vec.is_empty() {
        return None;
    }
    let mut sum_sq = 0.0f64;
    for &v in vec {
        if !v.is_finite() {
            return None;
        }
        sum_sq += (v as f64) * (v as f64);
    }
    let norm = sum_sq.sqrt();
    if !norm.is_finite() || norm <= 0.0 {
        return None;
    }
    Some(vec.iter().map(|&v| (v as f64 / norm) as f32).collect())
}

fn file_stem(path: &str) -> String {
    Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_string()
}

/// Extract a clean `<= 180`-char snippet from a chunk's `text_body`, stripping
/// the leading `# Title > Section` breadcrumb line emitted by `notes_core::chunk_note`
/// (which joins breadcrumb and body with a single `\n`).
fn extract_snippet(text_body: &str) -> String {
    let trimmed = text_body.trim();
    let without_breadcrumb = if trimmed.starts_with("# ") {
        match trimmed.find('\n') {
            Some(pos) => trimmed[pos + 1..].trim(),
            None => trimmed,
        }
    } else {
        trimmed
    };
    let source = if without_breadcrumb.is_empty() {
        trimmed
    } else {
        without_breadcrumb
    };
    let collapsed = WHITESPACE_RE.replace_all(source, " ");
    let collapsed = collapsed.trim();
    if collapsed.chars().count() <= MAX_SNIPPET_CHARS {
        return collapsed.to_string();
    }
    let mut out: String = collapsed.chars().take(MAX_SNIPPET_CHARS - 1).collect();
    if let Some(last_space) = out.rfind(' ')
        && last_space > MAX_SNIPPET_CHARS / 2
    {
        out.truncate(last_space);
    }
    out.push('…');
    out
}

// ---------------------------------------------------------------------------
// Shared Markdown -> NoteIndexInput builder (used by SharedState & tests)
// ---------------------------------------------------------------------------

/// Pre-chunked note metadata and exact chunk texts ready for embedding and
/// indexing into [`IndexStore`].
///
/// Chunking once via [`prepare_note_for_indexing`] guarantees that the texts
/// passed to the embedding provider are byte-for-byte identical to the
/// `text_body` values stored in SQLite, even when YAML frontmatter `title`
/// differs in length from the filename stem and alters split boundaries.
#[derive(Debug, Clone)]
pub struct PreparedNoteChunking {
    pub normalized_path: String,
    pub folder: String,
    pub title: String,
    pub tags: Vec<String>,
    pub aliases: Vec<String>,
    pub content_hash: String,
    pub chunking: notes_core::ChunkingOutput,
    pub chunk_texts: Vec<String>,
}

/// Parse YAML frontmatter metadata and chunk `content` once using the resolved
/// frontmatter `title` (falling back to filename stem).
pub fn prepare_note_for_indexing(rel_path: &str, content: &str) -> PreparedNoteChunking {
    let normalized_path = normalize_vault_path(rel_path);
    let stem = file_stem(&normalized_path);
    let folder = normalized_path
        .rsplit_once('/')
        .map(|(dir, _)| format!("{dir}/"))
        .unwrap_or_default();

    let (title, tags, aliases) = extract_frontmatter_metadata(content, &stem);
    let chunking = chunk_note(
        &normalized_path,
        Some(&title),
        content,
        &ChunkConfig::default(),
    );
    let content_hash = content_hash_sha256_12(content.as_bytes());
    let chunk_texts: Vec<String> = chunking.chunks.iter().map(|c| c.text.clone()).collect();

    PreparedNoteChunking {
        normalized_path,
        folder,
        title,
        tags,
        aliases,
        content_hash,
        chunking,
        chunk_texts,
    }
}

/// Build a complete [`NoteIndexInput`] from an already-chunked
/// [`PreparedNoteChunking`] and matching chunk embeddings.
///
/// Panics if `embeddings` is `Some(vecs)` and
/// `vecs.len() != prepared.chunking.chunks.len()` so chunk-to-vector
/// misalignment can never silently occur.
///
/// If `embeddings` is `None` (explicitly disabled lexical-only indexing), each
/// chunk receives a unit fallback vector `[1.0, 0.0, ...]` of length
/// `fallback_dim` so FTS5 and section metadata remain fully queryable.
pub fn build_note_index_input_from_prepared(
    prepared: &PreparedNoteChunking,
    content: &str,
    embeddings: Option<&[Vec<f32>]>,
    fallback_dim: usize,
    mtime_ns: i64,
) -> NoteIndexInput {
    if let Some(vecs) = embeddings {
        assert_eq!(
            vecs.len(),
            prepared.chunking.chunks.len(),
            "chunk embedding count mismatch for `{}`: got {} vectors for {} chunks",
            prepared.normalized_path,
            vecs.len(),
            prepared.chunking.chunks.len()
        );
    }

    let sections: Vec<SectionIndexInput> = prepared
        .chunking
        .outline
        .sections
        .iter()
        .map(|sec| SectionIndexInput {
            section_id: sec.id.clone(),
            section_path: sec.heading_path.join(" > "),
            heading_level: sec.level,
            start_line: sec.start_line,
            end_line: sec.end_line,
            section_tokens: sec.estimated_tokens,
        })
        .collect();

    let unit_fallback = |dim: usize| -> Vec<f32> {
        let mut v = vec![0.0f32; dim.max(1)];
        v[0] = 1.0;
        v
    };

    let chunks: Vec<ChunkIndexInput> = prepared
        .chunking
        .chunks
        .iter()
        .enumerate()
        .map(|(idx, chunk)| {
            let embedding = embeddings
                .map(|vecs| vecs[idx].clone())
                .unwrap_or_else(|| unit_fallback(fallback_dim));
            ChunkIndexInput {
                chunk_idx: chunk.chunk_index,
                section_id: chunk.section_id.clone(),
                section_path: chunk.section_path_display(),
                start_line: chunk.start_line,
                end_line: chunk.end_line,
                section_tokens: chunk.section_tokens,
                is_whole_note: chunk.is_whole_note,
                address: chunk.address.clone(),
                content_hash: prepared.content_hash.clone(),
                chunk_hash: content_hash_sha256_12(chunk.text.as_bytes()),
                text_body: chunk.text.clone(),
                embedding,
            }
        })
        .collect();

    let located_links = parse_wiki_links_with_lines(content);
    let links: Vec<SectionLinkInput> = located_links
        .into_iter()
        .filter_map(|link| {
            let source_section_id = prepared
                .chunking
                .outline
                .sections
                .iter()
                .find(|s| link.line >= s.start_line && link.line <= s.end_line)
                .or_else(|| prepared.chunking.outline.sections.first())?
                .id
                .clone();
            Some(SectionLinkInput {
                source_section_id,
                target_raw: link.raw_target,
                target_note_path: None,
                target_section_hint: None,
                line_num: link.line,
                edge_kind: "wiki_link".to_string(),
            })
        })
        .collect();

    NoteIndexInput {
        path: prepared.normalized_path.clone(),
        title: prepared.title.clone(),
        folder: prepared.folder.clone(),
        tags: prepared.tags.clone(),
        aliases: prepared.aliases.clone(),
        content_hash: prepared.content_hash.clone(),
        note_tokens: prepared.chunking.outline.note_tokens,
        outline_sections: prepared.chunking.outline.heading_count,
        mtime_ns,
        size_bytes: content.len() as u64,
        indexed_at: unix_now_secs(),
        sections,
        chunks,
        links,
    }
}

/// Build a complete [`NoteIndexInput`] from Markdown `content` and precomputed
/// chunk embeddings (one vector per chunk emitted by [`prepare_note_for_indexing`]).
///
/// If `embeddings` is `None` (degraded lexical-only indexing), each chunk gets a
/// unit fallback vector `[1.0, 0.0, ...]` of length `fallback_dim` so FTS5 and
/// section metadata remain fully queryable.
pub fn build_note_index_input(
    rel_path: &str,
    content: &str,
    embeddings: Option<&[Vec<f32>]>,
    fallback_dim: usize,
    mtime_ns: i64,
) -> NoteIndexInput {
    let prepared = prepare_note_for_indexing(rel_path, content);
    build_note_index_input_from_prepared(&prepared, content, embeddings, fallback_dim, mtime_ns)
}

fn extract_frontmatter_metadata(content: &str, fallback_title: &str) -> (String, Vec<String>, Vec<String>) {
    let parsed = parse_frontmatter(content);
    let Some(fm) = parsed.frontmatter else {
        return (fallback_title.to_string(), Vec::new(), Vec::new());
    };

    let title = fm
        .get("title")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .unwrap_or_else(|| fallback_title.to_string());
    let tags = json_string_list(fm.get("tags"));
    let aliases = json_string_list(fm.get("aliases"));
    (title, tags, aliases)
}

fn json_string_list(value: Option<&JsonValue>) -> Vec<String> {
    match value {
        Some(JsonValue::String(s)) if !s.trim().is_empty() => vec![s.trim().to_string()],
        Some(JsonValue::Array(items)) => items
            .iter()
            .filter_map(JsonValue::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect(),
        _ => Vec::new(),
    }
}

fn unix_now_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embeddings::provider::{EmbeddingError, EmbeddingProvider};
    use crate::graph::GraphIndex;
    use crate::index::store::IndexMeta;
    use async_trait::async_trait;
    use std::path::PathBuf;

    /// Deterministic multi-axis mock embedding provider for retrieval kernel tests.
    struct TopicMockProvider {
        dim: usize,
    }

    impl TopicMockProvider {
        fn new() -> Self {
            Self { dim: 6 }
        }

        fn vector_for(&self, text: &str) -> Vec<f32> {
            let lower = text.to_ascii_lowercase();
            let mut v = vec![0.02f32; self.dim];
            if lower.contains("pagerank") || lower.contains("graph") || lower.contains("ppr") {
                v[0] += 1.0;
            }
            if lower.contains("sqlite") || lower.contains("fts5") || lower.contains("bm25") {
                v[1] += 1.0;
            }
            if lower.contains("queue") || lower.contains("episode") || lower.contains("triage") {
                v[2] += 1.0;
            }
            if lower.contains("quantum") || lower.contains("lattice") {
                v[3] += 1.0;
            }
            if lower.contains("cooking") || lower.contains("risotto") {
                v[4] += 1.0;
            }
            if lower.contains("alpha_topic") || lower.contains("beta_topic") {
                v[5] += 1.0;
            }
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            v.into_iter().map(|x| x / norm).collect()
        }
    }

    #[async_trait]
    impl EmbeddingProvider for TopicMockProvider {
        fn provider_id(&self) -> &'static str {
            "mock-topic"
        }
        fn model_id(&self) -> &str {
            "mock-topic-v1"
        }
        fn dim(&self) -> usize {
            self.dim
        }
        fn max_tokens(&self) -> usize {
            512
        }
        fn model_fingerprint(&self) -> Option<String> {
            Some("mock-topic-fp".to_string())
        }
        async fn initialize(&self) -> Result<(), EmbeddingError> {
            Ok(())
        }
        async fn embed_query(&self, text: &str) -> Result<Vec<f32>, EmbeddingError> {
            Ok(self.vector_for(text))
        }
        async fn embed_documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
            Ok(texts.iter().map(|t| self.vector_for(t)).collect())
        }
    }

    /// Provider that always errors on inference, proving graceful fallback.
    struct FailingProvider;

    #[async_trait]
    impl EmbeddingProvider for FailingProvider {
        fn provider_id(&self) -> &'static str {
            "failing-mock"
        }
        fn model_id(&self) -> &str {
            "failing-v1"
        }
        fn dim(&self) -> usize {
            6
        }
        fn max_tokens(&self) -> usize {
            512
        }
        fn model_fingerprint(&self) -> Option<String> {
            Some("failing-fp".to_string())
        }
        async fn initialize(&self) -> Result<(), EmbeddingError> {
            Err(EmbeddingError::ModelLoad("simulated offline model missing".to_string()))
        }
        async fn embed_query(&self, _text: &str) -> Result<Vec<f32>, EmbeddingError> {
            Err(EmbeddingError::Inference("simulated failure".to_string()))
        }
        async fn embed_documents(&self, _texts: &[&str]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
            Err(EmbeddingError::Inference("simulated failure".to_string()))
        }
    }

    async fn build_test_env(
        notes: &[(&str, &str)],
    ) -> (
        tempfile::TempDir,
        IndexStore,
        Arc<GraphSnapshot>,
        EmbeddingManager,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let vault_dir = dir.path().join("vault");
        let index_dir = dir.path().join("index");
        std::fs::create_dir_all(&vault_dir).unwrap();

        let provider = Arc::new(TopicMockProvider::new());
        let embeddings = EmbeddingManager::with_provider(&vault_dir, provider.clone());
        embeddings.initialize().await.unwrap();

        let meta = IndexMeta::v2(
            vault_dir.to_string_lossy(),
            "mock-topic",
            "mock-topic-v1",
            "mock-topic-fp",
            provider.dim(),
            1,
            1,
        );
        let mut store = IndexStore::open(&index_dir, &meta).unwrap();
        let mut graph = GraphIndex::new();

        for (rel_path, content) in notes {
            let stem = file_stem(rel_path);
            graph.update_note_content(&stem, PathBuf::from(rel_path), content);

            let prepared = prepare_note_for_indexing(rel_path, content);
            let chunk_texts: Vec<&str> = prepared.chunk_texts.iter().map(String::as_str).collect();
            let vecs = if chunk_texts.is_empty() {
                Vec::new()
            } else {
                provider.embed_documents(&chunk_texts).await.unwrap()
            };
            let input = build_note_index_input_from_prepared(
                &prepared,
                content,
                Some(&vecs),
                provider.dim(),
                100,
            );
            store.upsert_note(&input).unwrap();
        }

        let snapshot = graph.snapshot();
        (dir, store, snapshot, embeddings)
    }

    #[test]
    fn test_locked_gate_g1_calibration_and_rrf_constants() {
        // B_0.5 = 15.0: |bm25| = 15.0 -> 0.5
        assert!((calibrate_lexical(-15.0) - 0.5).abs() < 1e-12);
        assert!((calibrate_lexical(-30.0) - (30.0 / 45.0)).abs() < 1e-12);
        assert_eq!(calibrate_lexical(0.0), 0.0);

        // s_sem_cal = ((cos - 0.60) / 0.25).clamp(0.0, 1.0)
        assert_eq!(calibrate_semantic(0.55), 0.0);
        assert_eq!(calibrate_semantic(0.60), 0.0);
        assert!((calibrate_semantic(0.725) - 0.5).abs() < 1e-12);
        assert_eq!(calibrate_semantic(0.85), 1.0);
        assert_eq!(calibrate_semantic(0.99), 1.0);

        // P_0.5 = 0.05: ppr = 0.05 -> 0.5
        assert!((calibrate_graph(0.05) - 0.5).abs() < 1e-6);
        assert_eq!(calibrate_graph(0.0), 0.0);

        // Weighted Noisy-OR: 1 - (1 - 0.85*s_sem_cal)*(1 - 0.80*s_lex)*(1 - 0.45*s_graph)
        assert!((ALPHA_SEM - 0.85).abs() < 1e-12);
        assert!((ALPHA_LEX - 0.80).abs() < 1e-12);
        assert!((ALPHA_GRAPH - 0.45).abs() < 1e-12);
        let lex_only = calibrated_confidence(1.0, 0.0, 0.0);
        assert!((lex_only - 0.80).abs() < 1e-12);
        let sem_only = calibrated_confidence(0.0, 1.0, 0.0);
        assert!((sem_only - 0.85).abs() < 1e-12);
        let graph_only = calibrated_confidence(0.0, 0.0, 1.0);
        assert!((graph_only - 0.45).abs() < 1e-12);
        // Graph-only max (0.45) is strictly below DEFAULT_RECOMMEND_MIN_SCORE (0.55)
        assert!(graph_only < DEFAULT_RECOMMEND_MIN_SCORE);

        let combined = calibrated_confidence(0.6, 0.5, 0.4);
        let expected = 1.0 - (1.0 - 0.80 * 0.6) * (1.0 - 0.85 * 0.5) * (1.0 - 0.45 * 0.4);
        assert!((combined - expected).abs() < 1e-12);

        // Pre-registered RRF: k = 60.0, w_lex = 1.0, w_sem = 1.0, w_graph = 0.6
        let rrf = rrf_score(Some(1), Some(2), Some(3), RRF_K);
        let expected_rrf = 1.0 / 61.0 + 1.0 / 62.0 + 0.6 / 63.0;
        assert!((rrf - expected_rrf).abs() < 1e-12);
    }

    #[tokio::test]
    async fn test_end_to_end_hybrid_search_and_auto_seeded_ppr() {
        let padding = "filler prose for multi-section sizing ".repeat(60);
        let notes = [
            (
                "plans/ppr.md",
                &format!(
                    "# Intro\n\n{padding}\n\n## Two-Tier PPR\n\nPersonalized pagerank over graph sections linking to [[plans/target#Deep Target]].\n\n## Unrelated\n\nNothing about cooking risotto here.\n"
                )[..],
            ),
            (
                "plans/target.md",
                &format!(
                    "# Overview\n\n{padding}\n\n## Deep Target\n\nDownstream architecture notes referenced by the traversal design.\n\n## Appendix\n\nOther unrelated notes.\n"
                )[..],
            ),
            (
                "knowledge/cooking.md",
                "# Risotto\n\nStir broth slowly into arborio rice.\n",
            ),
        ];

        let (_dir, store, snapshot, embeddings) = build_test_env(&notes).await;

        let mut req = RetrievalRequest::for_search("pagerank graph");
        req.debug = true;
        let outcome = retrieve(&store, snapshot, Some(&embeddings), &req)
            .await
            .unwrap();
        let resp = outcome.into_search_response();

        assert_eq!(resp.schema_version, 2);
        assert_eq!(resp.mode, RetrievalMode::Hybrid);
        assert!(resp.degraded_reason.is_none());
        assert!(
            !resp.auto_seeds.is_empty(),
            "top Pass 1 candidate >= S_auto (0.45) should trigger auto-seeding"
        );
        assert!(!resp.results.is_empty());
        assert_eq!(resp.results[0].path, "plans/ppr.md");
        assert_eq!(resp.results[0].address, "notes:plans/ppr.md#1.1");
        assert_eq!(resp.results[0].section_id.as_deref(), Some("1.1"));
        assert!(!resp.results[0].is_whole_note);
        assert_eq!(resp.results[0].content_hash.len(), 12);
        assert!(resp.results[0].signals.is_some());
        assert!(
            resp.results[0].graph.abs() < 1e-12,
            "auto-seeded source section must not receive self-teleport PPR mass"
        );

        // Linked target section `plans/target.md#1.1` should receive graph boost via auto-seeded PPR
        let target_hit = resp
            .results
            .iter()
            .find(|h| h.address == "notes:plans/target.md#1.1")
            .expect("auto-seeded PPR should surface linked neighbor section");
        assert_eq!(target_hit.section_id.as_deref(), Some("1.1"));
        assert!(target_hit.graph > 0.0);
        if let Some(sibling_hit) = resp
            .results
            .iter()
            .find(|h| h.address == "notes:plans/target.md#1")
        {
            assert!(
                target_hit.graph > sibling_hit.graph,
                "directly linked section #1.1 should have higher graph PPR than sibling #1"
            );
        }
    }

    #[tokio::test]
    async fn test_single_token_offline_lexical_only_recommend_recall_at_b15() {
        // Build a realistic ~120-note vault so SQLite FTS5 IDF matches live vault scale,
        // then verify single-token offline lexical-only `recommend` behavior at B_0.5 = 15.0:
        // - With a linked seed neighbor (lexical + graph), it clears default tau = 0.55.
        // - Without seeds (pure 1-term SQLite BM25F, bounded by 2.2 * IDF), it ranks #1
        //   under a lowered floor (`min_score = 0.30`) and matches `0.80 * s_lex` exactly.
        let mut owned_notes: Vec<(String, String)> = Vec::with_capacity(125);
        for i in 0..120 {
            owned_notes.push((
                format!("knowledge/background-{i:03}.md"),
                format!(
                    "# Background Note {i}\n\nGeneral engineering architecture notes about distributed systems, caching, telemetry, and testing iteration {i}.\n"
                ),
            ));
        }
        owned_notes.push((
            "plans/pagerank-kernel.md".to_string(),
            "---\ntitle: personalized_pagerank Kernel\ntags: [personalized_pagerank]\naliases: [personalized_pagerank]\n---\n\n# personalized_pagerank\n\nThe `personalized_pagerank` function computes two-tier PPR in Rust.\n".to_string(),
        ));
        owned_notes.push((
            "plans/search-index.md".to_string(),
            "# Search Index\n\nSee [[plans/pagerank-kernel]] for graph scoring.\n".to_string(),
        ));

        let refs: Vec<(&str, &str)> = owned_notes
            .iter()
            .map(|(p, c)| (p.as_str(), c.as_str()))
            .collect();
        let (dir, store, snapshot, _enabled) = build_test_env(&refs).await;
        let disabled = EmbeddingManager::disabled(&dir.path().join("vault"));

        // 1. Offline lexical + graph (corroborated by seed): clears default tau = 0.55
        let mut seeded_req = RetrievalRequest::for_recommend("personalized_pagerank");
        seeded_req.seeds = vec!["plans/search-index.md".to_string()];
        seeded_req.debug = true;
        let seeded_resp = retrieve(&store, Arc::clone(&snapshot), Some(&disabled), &seeded_req)
            .await
            .unwrap()
            .into_recommend_response();

        assert_eq!(seeded_resp.mode, RetrievalMode::DegradedLexical);
        assert!(
            !seeded_resp.results.is_empty(),
            "single rare token with seed corroboration must clear default tau=0.55 offline at B_0.5=15.0"
        );
        assert_eq!(seeded_resp.results[0].path, "plans/pagerank-kernel.md");
        assert!(seeded_resp.results[0].score >= DEFAULT_RECOMMEND_MIN_SCORE);

        // 2. Pure 1-token offline lexical-only (no seeds): ranks #1 and matches exact Noisy-OR formula
        let mut pure_lex_req = RetrievalRequest::for_recommend("personalized_pagerank");
        pure_lex_req.min_score = Some(0.25);
        pure_lex_req.debug = true;
        let pure_resp = retrieve(&store, snapshot, Some(&disabled), &pure_lex_req)
            .await
            .unwrap()
            .into_recommend_response();
        assert_eq!(pure_resp.mode, RetrievalMode::DegradedLexical);
        assert!(!pure_resp.results.is_empty());
        assert_eq!(pure_resp.results[0].path, "plans/pagerank-kernel.md");
        let sig = pure_resp.results[0].signals.as_ref().unwrap();
        let expected_score = calibrated_confidence(sig.lexical_bm25, 0.0, sig.graph_ppr);
        assert!((pure_resp.results[0].score - expected_score).abs() < 1e-12);
    }

    #[tokio::test]
    async fn test_privacy_exclusions_zero_bridging_and_personal_allowed() {
        // Graph: plans/start.md -> private/bridge.md -> plans/hidden_neighbor.md
        // With default exclusions, private/bridge.md MUST NOT bridge PPR mass!
        let notes = [
            (
                "plans/start.md",
                "# Start\n\nLinks to [[private/bridge]] and nothing else.\n",
            ),
            (
                "private/bridge.md",
                "# Secret Bridge\n\nPrivate quantum lattice notes linking to [[plans/hidden_neighbor]].\n",
            ),
            (
                "archive/legacy.md",
                "# Legacy\n\nArchived quantum lattice notes.\n",
            ),
            (
                "personal/study.md",
                "# Personal Study\n\nPersonal quantum lattice notes.\n",
            ),
            (
                "plans/hidden_neighbor.md",
                "# Hidden Neighbor\n\nUnrelated prose with no query match.\n",
            ),
        ];

        let (_dir, store, snapshot, embeddings) = build_test_env(&notes).await;

        // 1. Seed-only recommend from plans/start.md: private/bridge.md must NOT bridge to hidden_neighbor.md
        let mut seed_req = RetrievalRequest::for_recommend("");
        seed_req.seeds = vec!["plans/start.md".to_string()];
        seed_req.min_score = Some(0.01);
        let seed_resp = retrieve(&store, Arc::clone(&snapshot), Some(&embeddings), &seed_req)
            .await
            .unwrap()
            .into_recommend_response();
        assert!(
            seed_resp.results.is_empty(),
            "excluded private/ node must not appear or bridge mass to hidden_neighbor, got: {:?}",
            seed_resp.results.iter().map(|r| &r.path).collect::<Vec<_>>()
        );

        // 2. Default search excludes archive/ & private/, keeps personal/
        let search_req = RetrievalRequest::for_search("quantum lattice");
        let search_resp = retrieve(&store, Arc::clone(&snapshot), Some(&embeddings), &search_req)
            .await
            .unwrap()
            .into_search_response();
        let paths: Vec<&str> = search_resp.results.iter().map(|r| r.path.as_str()).collect();
        assert!(paths.contains(&"personal/study.md"));
        assert!(!paths.contains(&"private/bridge.md"));
        assert!(!paths.contains(&"archive/legacy.md"));
        assert_eq!(search_resp.excluded_folders, vec!["archive/", "private/"]);

        // 3. Opt-in `include_folders: ["archive/"]` surfaces archive/ while keeping private/ excluded
        let mut opt_in = RetrievalRequest::for_search("quantum lattice");
        opt_in.include_folders = vec!["archive/".to_string()];
        let opt_resp = retrieve(&store, Arc::clone(&snapshot), Some(&embeddings), &opt_in)
            .await
            .unwrap()
            .into_search_response();
        let opt_paths: Vec<&str> = opt_resp.results.iter().map(|r| r.path.as_str()).collect();
        assert!(opt_paths.contains(&"archive/legacy.md"));
        assert!(!opt_paths.contains(&"private/bridge.md"));
        assert_eq!(opt_resp.excluded_folders, vec!["private/"]);

        // 4. `path_prefix` restricts results to matching folder without bypassing exclusions
        let mut prefixed = RetrievalRequest::for_search("quantum lattice");
        prefixed.path_prefix = Some("personal/".to_string());
        let pref_resp = retrieve(&store, Arc::clone(&snapshot), Some(&embeddings), &prefixed)
            .await
            .unwrap()
            .into_search_response();
        assert_eq!(pref_resp.results.len(), 1);
        assert_eq!(pref_resp.results[0].path, "personal/study.md");

        let mut blocked_prefix = RetrievalRequest::for_search("quantum lattice");
        blocked_prefix.path_prefix = Some("private/".to_string());
        let blocked_resp = retrieve(&store, snapshot, Some(&embeddings), &blocked_prefix)
            .await
            .unwrap()
            .into_search_response();
        assert!(blocked_resp.results.is_empty());
    }

    #[tokio::test]
    async fn test_per_note_section_cap_and_tiny_oversized_and_hash_in_filename() {
        // Multi-section note with 3 distinct matching sections (>300 tok so not collapsed)
        let pad = "context words ".repeat(100);
        let multi = format!(
            "# Section One\n\nalpha_topic beta_topic details one {pad}\n\n# Section Two\n\nalpha_topic beta_topic details two {pad}\n\n# Section Three\n\nalpha_topic beta_topic details three {pad}\n"
        );
        // Tiny note (<= 300 tokens -> is_whole_note = true, bare `notes:<path>`)
        let tiny = "# Tiny\n\nShort alpha_topic beta_topic note.\n";
        // Oversized flat headingless note (> 300 tokens -> `#Lstart..end`, section_id = None)
        let oversized_flat = (1..=120)
            .map(|i| format!("Line {i} discusses alpha_topic and beta_topic in flat prose."))
            .collect::<Vec<_>>()
            .join("\n");
        // `#`-in-filename multi-section note
        let hash_file = format!(
            "# Intro\n\n{pad}\n\n## Triage\n\nQueue episode triage for alpha_topic beta_topic.\n\n## Followup\n\nSecond section of queue episode triage for alpha_topic beta_topic.\n"
        );

        let notes = [
            ("plans/multi.md", multi.as_str()),
            ("knowledge/tiny.md", tiny),
            ("notes/flat-long.md", oversized_flat.as_str()),
            ("episodes/Queue #7 & #8.md", hash_file.as_str()),
        ];

        let (_dir, store, snapshot, embeddings) = build_test_env(&notes).await;

        let mut req = RetrievalRequest::for_search("alpha_topic beta_topic");
        req.limit = 20;
        let resp = retrieve(&store, Arc::clone(&snapshot), Some(&embeddings), &req)
            .await
            .unwrap()
            .into_search_response();

        // Per-note cap in `search`: at most 2 sections from `plans/multi.md`
        let multi_hits: Vec<&NotesHit> = resp
            .results
            .iter()
            .filter(|h| h.path == "plans/multi.md")
            .collect();
        assert!(
            multi_hits.len() <= 2 && !multi_hits.is_empty(),
            "expected 1..=2 capped sections for plans/multi.md, got {}",
            multi_hits.len()
        );

        // Tiny note collapses to whole-note bare address
        let tiny_hit = resp
            .results
            .iter()
            .find(|h| h.path == "knowledge/tiny.md")
            .expect("tiny note should match");
        assert!(tiny_hit.is_whole_note);
        assert_eq!(tiny_hit.section_id, None);
        assert_eq!(tiny_hit.address, "notes:knowledge/tiny.md");

        // Oversized flat note emits `#L<start>..<end>` address with `section_id: None`
        let flat_hit = resp
            .results
            .iter()
            .find(|h| h.path == "notes/flat-long.md")
            .expect("flat oversized note should match");
        assert!(!flat_hit.is_whole_note);
        assert_eq!(flat_hit.section_id, None);
        assert!(
            flat_hit.address.starts_with("notes:notes/flat-long.md#L"),
            "expected #Lstart..end address, got {}",
            flat_hit.address
        );

        // `#`-in-filename note emits exact `notes:episodes/Queue #7 & #8.md#<id>`
        let hash_hit = resp
            .results
            .iter()
            .find(|h| h.path == "episodes/Queue #7 & #8.md")
            .expect("#-in-filename note should match");
        assert!(hash_hit.address.starts_with("notes:episodes/Queue #7 & #8.md#"));

        // `exclude_sections` on `#`-in-filename suppresses ONLY section 1.1, leaving 1.2 recommendable
        let mut rec = RetrievalRequest::for_recommend("alpha_topic beta_topic queue episode triage");
        rec.exclude_sections = vec!["episodes/Queue #7 & #8.md#1.1".to_string()];
        rec.exclude = vec!["plans/multi.md".to_string(), "knowledge/tiny.md".to_string()];
        rec.min_score = Some(0.30);
        let rec_resp = retrieve(&store, snapshot, Some(&embeddings), &rec)
            .await
            .unwrap()
            .into_recommend_response();
        assert!(
            !rec_resp
                .results
                .iter()
                .any(|h| h.address == "notes:episodes/Queue #7 & #8.md#1.1"),
            "excluded section 1.1 on #-filename must be suppressed"
        );
        assert!(
            rec_resp
                .results
                .iter()
                .any(|h| h.address == "notes:episodes/Queue #7 & #8.md#1.2"),
            "unexcluded sibling section 1.2 on #-filename should still be recommended"
        );
    }

    #[tokio::test]
    async fn test_failing_embedding_provider_degrades_gracefully_to_lexical_and_graph() {
        let notes = [
            (
                "plans/fts.md",
                "# SQLite FTS5\n\nExact sqlite fts5 bm25 query sanitization.\n",
            ),
        ];
        let (dir, store, snapshot, _ok_mgr) = build_test_env(&notes).await;
        let failing_mgr =
            EmbeddingManager::with_provider(&dir.path().join("vault"), Arc::new(FailingProvider));

        let req = RetrievalRequest::for_search("sqlite fts5");
        let resp = retrieve(&store, snapshot, Some(&failing_mgr), &req)
            .await
            .unwrap()
            .into_search_response();

        assert_eq!(resp.mode, RetrievalMode::DegradedLexical);
        assert!(
            resp.degraded_reason
                .as_deref()
                .is_some_and(|r| r.contains("embedding error")),
            "degraded_reason should explain fallback: {:?}",
            resp.degraded_reason
        );
        assert_eq!(resp.results.len(), 1);
        assert_eq!(resp.results[0].path, "plans/fts.md");
    }

    /// Blocker #2 regression test: an isolated note with zero wiki-links and
    /// borderline `s_sem_cal = 0.51` (`cos = 0.7275`) must get `graph == 0.0`
    /// (no self-teleport PPR inflation) and stay strictly below `tau = 0.55`.
    #[tokio::test]
    async fn test_isolated_note_gets_zero_graph_no_self_teleport_inflation() {
        let dir = tempfile::tempdir().unwrap();
        let index_dir = dir.path().join("index");
        let meta = IndexMeta::v2(
            dir.path().to_string_lossy(),
            "manual",
            "manual-2d",
            "manual-fp",
            2,
            1,
            1,
        );
        let mut store = IndexStore::open(&index_dir, &meta).unwrap();
        let mut graph = GraphIndex::new();

        // Isolated note with zero outgoing/incoming wiki-links.
        let content = "# Isolated Topic\n\nCompletely unlinked standalone memo about orbital mechanics.\n";
        graph.update_note_content("isolated", PathBuf::from("notes/isolated.md"), content);

        let prepared = prepare_note_for_indexing("notes/isolated.md", content);
        // Unit vector along +x: [1.0, 0.0].
        let doc_vecs = vec![vec![1.0f32, 0.0f32]; prepared.chunking.chunks.len()];
        let input = build_note_index_input_from_prepared(
            &prepared,
            content,
            Some(&doc_vecs),
            2,
            100,
        );
        store.upsert_note(&input).unwrap();
        let snapshot = graph.snapshot();

        // Query vector with exact cosine = 0.7275 -> s_sem_cal = (0.7275 - 0.60) / 0.25 = 0.51
        // (> AUTO_SEED_THRESHOLD = 0.45, so Pass 1 auto-seeds this section).
        let cos = 0.7275f32;
        let q_vec = [cos, (1.0 - cos * cos).sqrt()];

        // Query text does not match lexical FTS5 terms -> pure semantic s_sem_cal = 0.51.
        let mut search_req = RetrievalRequest::for_search("zzz_no_lexical_match_token");
        search_req.debug = true;
        let search_resp = retrieve_with_query_embedding(
            &store,
            &snapshot,
            Some(&q_vec),
            None,
            &search_req,
        )
        .unwrap()
        .into_search_response();

        assert_eq!(search_resp.results.len(), 1);
        let hit = &search_resp.results[0];
        assert_eq!(hit.path, "notes/isolated.md");
        assert!(
            hit.graph.abs() < 1e-12,
            "isolated auto-seeded note must have graph == 0.0, got {}",
            hit.graph
        );
        // True confidence: 0.85 * 0.51 = 0.4335 < 0.55.
        assert!(
            hit.score < DEFAULT_RECOMMEND_MIN_SCORE,
            "isolated note with s_sem_cal=0.51 must stay below tau=0.55, got {}",
            hit.score
        );

        // Recommend at default tau = 0.55 must suppress this isolated borderline note.
        let rec_req = RetrievalRequest::for_recommend("zzz_no_lexical_match_token");
        let rec_resp = retrieve_with_query_embedding(
            &store,
            &snapshot,
            Some(&q_vec),
            None,
            &rec_req,
        )
        .unwrap()
        .into_recommend_response();
        assert!(
            rec_resp.results.is_empty(),
            "isolated borderline note must not bypass tau=0.55 via self-teleport PPR"
        );
    }

    /// Blocker #3 regression test: when YAML frontmatter `title` is substantially
    /// longer than the filename stem (shifting split boundaries / chunk count),
    /// `prepare_note_for_indexing` + `build_note_index_input_from_prepared` keep
    /// chunk texts and embeddings aligned 1:1.
    #[test]
    fn test_frontmatter_title_chunking_keeps_embeddings_aligned_1_to_1() {
        let long_title = "Comprehensive Architectural Specification for Distributed Multi-Region Consensus and Recovery ".repeat(4);
        // Craft a section whose size sits near a chunk split boundary so a long
        // breadcrumb changes split boundaries compared to `title: None`.
        let para = "Distributed consensus requires careful quorum intersection and durable write-ahead logging across replicas. ".repeat(18);
        let content = format!(
            "---\ntitle: \"{long_title}\"\n---\n\n# Overview\n\n{para}\n\n{para}\n\n{para}\n\n{para}\n"
        );

        let without_fm = chunk_note("a.md", None, &content, &ChunkConfig::default());
        let prepared = prepare_note_for_indexing("a.md", &content);

        // Breadcrumbs must reflect the frontmatter title, not the bare stem `"a"`.
        assert!(
            prepared
                .chunk_texts
                .iter()
                .all(|t| t.starts_with(&format!("# {}", prepared.title))),
            "prepared chunk texts must use frontmatter title in breadcrumb"
        );
        assert_ne!(
            prepared.chunk_texts[0], without_fm.chunks[0].text,
            "frontmatter title must produce distinct chunk text from filename stem"
        );

        // Assign distinct unit vectors per prepared chunk and verify 1:1 parity.
        let vecs: Vec<Vec<f32>> = (0..prepared.chunk_texts.len())
            .map(|i| {
                let mut v = vec![0.0f32; 8];
                v[i % 8] = 1.0;
                v
            })
            .collect();
        let input = build_note_index_input_from_prepared(&prepared, &content, Some(&vecs), 8, 123);
        assert_eq!(input.chunks.len(), prepared.chunk_texts.len());
        for (idx, chunk) in input.chunks.iter().enumerate() {
            assert_eq!(chunk.text_body, prepared.chunk_texts[idx]);
            assert_eq!(chunk.embedding, vecs[idx]);
        }
    }

    /// Cleanup #2 unit test: single-file `include_folders` opt-in parity
    /// (`include_folders: ["archive/old.md"]`) in both `is_path_excluded` and
    /// `GraphSnapshot::allowed_mask`.
    #[test]
    fn test_single_file_include_folders_opt_in_parity() {
        let excluded = vec!["archive/".to_string(), "private/".to_string()];
        let include = vec!["archive/old.md".to_string()];

        assert!(
            !is_path_excluded("archive/old.md", &excluded, &include),
            "single-file opt-in must un-exclude archive/old.md"
        );
        assert!(
            is_path_excluded("archive/other.md", &excluded, &include),
            "sibling archive/other.md must remain excluded"
        );
        assert!(
            is_path_excluded("archive/old.md.bak", &excluded, &include),
            "prefix collision archive/old.md.bak must remain excluded"
        );

        let mut graph = GraphIndex::new();
        graph.update_note_content("old", PathBuf::from("archive/old.md"), "# Old\n\nBody.\n");
        graph.update_note_content(
            "other",
            PathBuf::from("archive/other.md"),
            "# Other\n\nBody.\n",
        );
        let snapshot = graph.snapshot();
        let (allowed, _) = snapshot.build_allowed_mask(&excluded, &include);

        let old_idx = snapshot
            .notes()
            .iter()
            .position(|n| n.path == "archive/old.md")
            .unwrap();
        let other_idx = snapshot
            .notes()
            .iter()
            .position(|n| n.path == "archive/other.md")
            .unwrap();
        assert!(allowed[old_idx], "GraphSnapshot must allow single-file opt-in");
        assert!(
            !allowed[other_idx],
            "GraphSnapshot must keep sibling excluded"
        );
    }

    /// Cleanup #4 unit test: Step 5 `resolve_note_landing_chunk` Rule 2 does not
    /// preempt Rule 3 under uniform downward containment PPR across sections.
    #[test]
    fn test_resolve_note_landing_chunk_rule3_reachable_under_uniform_containment() {
        // Multi-section note with a >600-tok preamble and heading section "1".
        let long_preamble = "preamble filler words for token count ".repeat(140);
        let content = format!("{long_preamble}\n\n# First Heading\n\nSection one body.\n");

        let mut graph = GraphIndex::new();
        graph.update_note_content("target", PathBuf::from("plans/target.md"), &content);
        let snapshot = graph.snapshot();
        let note_idx = snapshot
            .notes()
            .iter()
            .position(|n| n.path == "plans/target.md")
            .unwrap() as u32;

        let chunks = [
            StoredChunkMeta {
                chunk_id: 1,
                note_path: "plans/target.md".to_string(),
                title: "target".to_string(),
                folder: "plans/".to_string(),
                chunk_idx: 0,
                section_id: Some("preamble".to_string()),
                section_path: None,
                start_line: 1,
                end_line: 2,
                section_tokens: 750, // > 600-tok preamble threshold
                is_whole_note: false,
                address: "notes:plans/target.md#preamble".to_string(),
                content_hash: "h".to_string(),
                text_body: long_preamble,
            },
            StoredChunkMeta {
                chunk_id: 2,
                note_path: "plans/target.md".to_string(),
                title: "target".to_string(),
                folder: "plans/".to_string(),
                chunk_idx: 1,
                section_id: Some("1".to_string()),
                section_path: Some("First Heading".to_string()),
                start_line: 4,
                end_line: 6,
                section_tokens: 20,
                is_whole_note: false,
                address: "notes:plans/target.md#1".to_string(),
                content_hash: "h".to_string(),
                text_body: "# target > First Heading\nSection one body.".to_string(),
            },
        ];
        let chunk_refs: Vec<&StoredChunkMeta> = chunks.iter().collect();
        let candidates = HashMap::new();

        // Case A: uniform downward containment mass across both sections ->
        // Rule 2 must NOT preempt Rule 3, so Rule 3 skips the >600-tok preamble
        // and lands on section "1".
        let uniform_scores = vec![0.02f32; snapshot.section_count()];
        let landed_uniform = resolve_note_landing_chunk(
            note_idx,
            &snapshot,
            &uniform_scores,
            &chunk_refs,
            &candidates,
        );
        assert_eq!(landed_uniform.section_id.as_deref(), Some("1"));

        // Case B: direct link boosts preamble well above sibling baseline (> 1.2x) ->
        // Rule 2 wins and picks preamble.
        let mut boosted_scores = vec![0.02f32; snapshot.section_count()];
        let preamble_sec_idx = snapshot
            .section_node_id(note_idx, "preamble")
            .unwrap() as usize
            - snapshot.note_count();
        boosted_scores[preamble_sec_idx] = 0.10;
        let landed_boosted = resolve_note_landing_chunk(
            note_idx,
            &snapshot,
            &boosted_scores,
            &chunk_refs,
            &candidates,
        );
        assert_eq!(landed_boosted.section_id.as_deref(), Some("preamble"));
    }

    /// Cleanup #5 unit test: `find_chunk_for_section` matches overlapping `#L`
    /// chunks when `section_id` is `None` instead of falling back to `chunks.first()`.
    #[test]
    fn test_find_chunk_for_section_matches_oversized_line_span() {
        let chunks = [
            StoredChunkMeta {
                chunk_id: 1,
                note_path: "plans/big.md".to_string(),
                title: "big".to_string(),
                folder: "plans/".to_string(),
                chunk_idx: 0,
                section_id: None,
                section_path: None,
                start_line: 1,
                end_line: 50,
                section_tokens: 4500,
                is_whole_note: false,
                address: "notes:plans/big.md#L1-50".to_string(),
                content_hash: "h".to_string(),
                text_body: "top".to_string(),
            },
            StoredChunkMeta {
                chunk_id: 2,
                note_path: "plans/big.md".to_string(),
                title: "big".to_string(),
                folder: "plans/".to_string(),
                chunk_idx: 1,
                section_id: None,
                section_path: Some("Deep Section".to_string()),
                start_line: 120,
                end_line: 180,
                section_tokens: 4500,
                is_whole_note: false,
                address: "notes:plans/big.md#L120-180".to_string(),
                content_hash: "h".to_string(),
                text_body: "deep".to_string(),
            },
        ];
        let mut by_note: HashMap<&str, Vec<&StoredChunkMeta>> = HashMap::new();
        by_note.insert("plans/big.md", chunks.iter().collect());

        let found = find_chunk_for_section(&by_note, "plans/big.md", "2.1", 130, 170).unwrap();
        assert_eq!(found.address, "notes:plans/big.md#L120-180");
    }

    /// Cleanup #6 unit test: `extract_snippet` strips the single-newline
    /// `# Title > Section` breadcrumb without discarding the first paragraph.
    #[test]
    fn test_extract_snippet_strips_single_newline_breadcrumb() {
        let single_para = "# My Title > Section A\nFirst paragraph with key details.";
        assert_eq!(
            extract_snippet(single_para),
            "First paragraph with key details."
        );

        let multi_para = "# My Title > Section A\nFirst paragraph stays.\n\nSecond paragraph too.";
        assert_eq!(
            extract_snippet(multi_para),
            "First paragraph stays. Second paragraph too."
        );
    }

    /// Cleanup #8 unit test: tiny-note section seed (`notes/tiny.md#1`) must
    /// exclude the tiny note's collapsed whole-note chunk from `recommend`.
    #[tokio::test]
    async fn test_recommend_excludes_tiny_note_when_section_seed_given() {
        let notes = [
            (
                "notes/tiny.md",
                "# Tiny Note\n\nShort pagerank graph note linking to [[notes/neighbor]].\n",
            ),
            (
                "notes/neighbor.md",
                "# Neighbor\n\nDetailed pagerank graph reference.\n",
            ),
        ];
        let (_dir, store, snapshot, embeddings) = build_test_env(&notes).await;

        let mut req = RetrievalRequest::for_recommend("pagerank graph");
        req.seeds = vec!["notes/tiny.md#1".to_string()];
        req.min_score = Some(0.20);
        let resp = retrieve(&store, snapshot, Some(&embeddings), &req)
            .await
            .unwrap()
            .into_recommend_response();

        assert!(
            !resp.results.iter().any(|h| h.path == "notes/tiny.md"),
            "tiny note seeded via `notes/tiny.md#1` must not appear in recommend results"
        );
        assert!(
            resp.results.iter().any(|h| h.path == "notes/neighbor.md"),
            "neighbor note should still be recommended"
        );
    }

    /// N4b optional cleanup: `CachedIndexStore` cache reuse, invalidation on
    /// `upsert_notes_batch` / `delete_note`, and `vectors.is_empty()` after
    /// `load_chunk_metadata_only`.
    #[test]
    fn test_cached_index_store_reuse_invalidation_and_metadata_only() {
        let dir = tempfile::tempdir().unwrap();
        let meta = IndexMeta::v2(
            dir.path().to_string_lossy(),
            "test-provider",
            "test-model",
            "test-fp",
            4,
            1,
            1,
        );
        let store = IndexStore::open(dir.path(), &meta).unwrap();
        let mut cached = CachedIndexStore::new(store);

        let note_a = build_note_index_input(
            "plans/a.md",
            "# Alpha\n\nFirst note content.\n",
            Some(&[vec![1.0, 0.0, 0.0, 0.0]]),
            4,
            100,
        );
        assert_eq!(cached.upsert_notes_batch(&[note_a]), 1);

        // 1. Metadata-only query populates `cached_metadata` with empty `vectors`.
        let meta_mat_1 = cached.matrix_for_query(false).unwrap();
        assert_eq!(meta_mat_1.chunks.len(), 1);
        assert!(
            meta_mat_1.vectors.is_empty(),
            "load_chunk_metadata_only must leave vectors empty"
        );
        let meta_mat_2 = cached.matrix_for_query(false).unwrap();
        assert!(
            Arc::ptr_eq(&meta_mat_1, &meta_mat_2),
            "repeated metadata-only queries must reuse cached Arc"
        );

        // 2. Semantic query populates `cached_vectors` and reuses it across both
        //    semantic and subsequent metadata-only queries.
        let vec_mat_1 = cached.matrix_for_query(true).unwrap();
        assert_eq!(vec_mat_1.chunks.len(), 1);
        assert_eq!(vec_mat_1.vectors.len(), 4);
        assert!(cached.cached_metadata.is_none());

        let vec_mat_2 = cached.matrix_for_query(true).unwrap();
        assert!(
            Arc::ptr_eq(&vec_mat_1, &vec_mat_2),
            "repeated semantic queries must reuse cached_vectors Arc"
        );
        let meta_via_vec = cached.matrix_for_query(false).unwrap();
        assert!(
            Arc::ptr_eq(&vec_mat_1, &meta_via_vec),
            "metadata-only query should reuse already-warm cached_vectors"
        );

        // 3. `upsert_notes_batch` invalidates the cache.
        let note_b = build_note_index_input(
            "plans/b.md",
            "# Beta\n\nSecond note content.\n",
            Some(&[vec![0.0, 1.0, 0.0, 0.0]]),
            4,
            200,
        );
        assert_eq!(cached.upsert_notes_batch(&[note_b]), 1);
        assert!(cached.cached_vectors.is_none());
        assert!(cached.cached_metadata.is_none());

        let vec_mat_3 = cached.matrix_for_query(true).unwrap();
        assert!(!Arc::ptr_eq(&vec_mat_1, &vec_mat_3));
        assert_eq!(vec_mat_3.chunks.len(), 2);

        // 4. `delete_note` invalidates the cache and removes the deleted note's chunks.
        assert!(cached.delete_note("plans/a.md").unwrap());
        assert!(cached.cached_vectors.is_none());
        assert!(cached.cached_metadata.is_none());

        let vec_mat_4 = cached.matrix_for_query(true).unwrap();
        assert!(!Arc::ptr_eq(&vec_mat_3, &vec_mat_4));
        assert_eq!(vec_mat_4.chunks.len(), 1);
        assert_eq!(vec_mat_4.chunks[0].note_path, "plans/b.md");
    }

    /// N4b optional cleanup: standalone MCP caller passing an oversized section
    /// seed (`seeds: ["plans/big.md#1.1"]`) WITHOUT duplicating it in
    /// `exclude_sections` must NOT receive `#L<start>..<end>` chunks from that
    /// seeded section back.
    #[tokio::test]
    async fn test_recommend_excludes_oversized_line_chunks_of_seeded_section_without_exclude_sections() {
        // Build an oversized section (`>4,000` tokens -> >16,000 chars) so
        // `chunk_note` emits `#L<start>..<end>` chunks with `section_id: None`.
        let mut big_md = String::from(
            "# Big Plan\n\nShort overview.\n\n## Oversized Seed Section\n\n",
        );
        for i in 0..420 {
            big_md.push_str(&format!(
                "Paragraph {i}: pagerank graph calibration details linking to [[plans/target]] and repeated context tokens to exceed four thousand tokens easily.\n\n"
            ));
        }
        big_md.push_str("## Separate Sibling Section\n\nPagerank graph calibration notes in sibling section.\n");

        let notes = [
            ("plans/big.md", big_md.as_str()),
            (
                "plans/target.md",
                "# Target Note\n\nPagerank graph calibration target note.\n",
            ),
        ];
        let (_dir, store, snapshot, embeddings) = build_test_env(&notes).await;

        // Verify precondition: `plans/big.md` actually produced `#L` chunks inside section `1.1`.
        let matrix = store.load_chunk_metadata_only().unwrap();
        let big_note_idx = snapshot.note_index("plans/big.md").unwrap();
        let sec_node = snapshot.section_node_id(big_note_idx, "1.1").unwrap();
        let (sec_start, sec_end) = {
            let sec = snapshot.section_by_node_id(sec_node).unwrap();
            (sec.start_line, sec.end_line)
        };
        let oversized_chunks_in_seed: Vec<_> = matrix
            .chunks
            .iter()
            .filter(|c| {
                c.note_path == "plans/big.md"
                    && c.section_id.is_none()
                    && !c.is_whole_note
                    && c.start_line <= sec_end
                    && c.end_line >= sec_start
            })
            .collect();
        assert!(
            !oversized_chunks_in_seed.is_empty(),
            "test fixture must emit #L chunks inside oversized section 1.1"
        );

        // Pass ONLY `seeds: ["plans/big.md#1.1"]` — `exclude_sections` is EMPTY!
        let mut req = RetrievalRequest::for_recommend("pagerank graph calibration");
        req.seeds = vec!["plans/big.md#1.1".to_string()];
        req.exclude_sections = Vec::new();
        req.min_score = Some(0.20);
        let resp = retrieve(&store, snapshot, Some(&embeddings), &req)
            .await
            .unwrap()
            .into_recommend_response();

        for hit in &resp.results {
            if hit.path == "plans/big.md" {
                let overlaps_seeded = hit.start_line <= sec_end && hit.end_line >= sec_start;
                assert!(
                    !overlaps_seeded,
                    "oversized #L chunk {} overlapping seeded section 1.1 (L{}..{}) must be excluded even without exclude_sections",
                    hit.address,
                    sec_start,
                    sec_end
                );
            }
        }
        assert!(
            resp.results.iter().any(|h| h.path == "plans/target.md"),
            "linked target note should still be recommended"
        );
    }

    #[tokio::test]
    async fn cached_index_store_refreshes_on_external_wal_commit_and_generation_swap() {
        let tmp = tempfile::tempdir().unwrap();
        let meta_v1 = IndexMeta::v2(
            tmp.path().to_string_lossy(),
            "test",
            "test-model",
            "fp-v1",
            4,
            1,
            1,
        );

        // Writer (daemon) and reader (notes mcp io) open the same index_dir.
        let writer = IndexHandle::new(IndexStore::open(tmp.path(), &meta_v1).unwrap());
        let reader = IndexHandle::new(IndexStore::open(tmp.path(), &meta_v1).unwrap());

        // Seed initial note via writer and warm reader's cached vectors.
        let note_a = build_note_index_input(
            "plans/a.md",
            "# Alpha\n\nInitial alpha_signal_token content.\n",
            Some(&[vec![1.0, 0.0, 0.0, 0.0]]),
            4,
            100,
        );
        writer.upsert_notes_batch(vec![note_a]).await.unwrap();
        assert_eq!(reader.counts().await.unwrap(), (1, 1));

        let graph = GraphIndex::new();
        let snapshot = graph.snapshot();
        let req_a = RetrievalRequest {
            kind: RetrievalKind::Search,
            query: "alpha_signal_token".to_string(),
            seeds: Vec::new(),
            exclude: Vec::new(),
            exclude_sections: Vec::new(),
            excluded_folders: Vec::new(),
            include_folders: Vec::new(),
            path_prefix: None,
            limit: 5,
            min_score: None,
            rrf_k: 60.0,
            debug: false,
        };
        let out_a = reader
            .retrieve_with_query_embedding(
                Arc::clone(&snapshot),
                Some(vec![1.0, 0.0, 0.0, 0.0]),
                None,
                req_a,
            )
            .await
            .unwrap();
        assert_eq!(out_a.results.len(), 1);
        assert_eq!(out_a.results[0].path, "plans/a.md");

        // 1. External WAL commit via writer: reader must observe via PRAGMA data_version.
        let note_b = build_note_index_input(
            "plans/b.md",
            "# Beta\n\nFresh external_wal_token content.\n",
            Some(&[vec![0.0, 1.0, 0.0, 0.0]]),
            4,
            200,
        );
        writer.upsert_notes_batch(vec![note_b]).await.unwrap();

        let req_b = RetrievalRequest {
            kind: RetrievalKind::Search,
            query: "external_wal_token".to_string(),
            seeds: Vec::new(),
            exclude: Vec::new(),
            exclude_sections: Vec::new(),
            excluded_folders: Vec::new(),
            include_folders: Vec::new(),
            path_prefix: None,
            limit: 5,
            min_score: None,
            rrf_k: 60.0,
            debug: false,
        };
        let out_b = reader
            .retrieve_with_query_embedding(
                Arc::clone(&snapshot),
                Some(vec![0.0, 1.0, 0.0, 0.0]),
                None,
                req_b,
            )
            .await
            .unwrap();
        assert!(
            out_b.results.iter().any(|r| r.path == "plans/b.md"),
            "reader must invalidate cached vectors on external WAL commit"
        );
        assert_eq!(reader.counts().await.unwrap(), (2, 2));

        // 2. External generation swap via writer (new dim = 8, new generation = 2):
        // reader must reopen generation 2, update dim(), and serve the new data.
        let meta_v2 = IndexMeta {
            model_fingerprint: "fp-v2".to_string(),
            dim: 8,
            ..meta_v1
        };
        let mut staging = writer.begin_rebuild_generation(meta_v2).await.unwrap();
        let note_c = build_note_index_input(
            "plans/c.md",
            "# Gamma\n\nSwapped generation_two_token content.\n",
            Some(&[vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]),
            8,
            300,
        );
        staging.upsert_note(&note_c).unwrap();
        let new_gen = writer
            .commit_generation(staging, Duration::from_secs(300))
            .await
            .unwrap();
        assert_eq!(new_gen, 2);

        let reader_meta = reader.meta().await.unwrap();
        assert_eq!(reader_meta.generation, 2);
        assert_eq!(reader_meta.dim, 8);
        assert_eq!(reader.dim(), 8);
        assert_eq!(reader.counts().await.unwrap(), (1, 1));

        let req_c = RetrievalRequest {
            kind: RetrievalKind::Search,
            query: "generation_two_token".to_string(),
            seeds: Vec::new(),
            exclude: Vec::new(),
            exclude_sections: Vec::new(),
            excluded_folders: Vec::new(),
            include_folders: Vec::new(),
            path_prefix: None,
            limit: 5,
            min_score: None,
            rrf_k: 60.0,
            debug: false,
        };
        let out_c = reader
            .retrieve_with_query_embedding(
                snapshot,
                Some(vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                None,
                req_c,
            )
            .await
            .unwrap();
        assert_eq!(out_c.results.len(), 1);
        assert_eq!(out_c.results[0].path, "plans/c.md");
    }
}
