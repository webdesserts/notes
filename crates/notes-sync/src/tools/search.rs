//! Search and recommend MCP tools backed by the unified section-level
//! retrieval kernel ([`crate::index::query`]).
//!
//! - `search` returns a dual-payload `CallToolResult`: `schema_version: 2`
//!   machine-readable JSON in `structured_content` AND concise Markdown in
//!   `content` (calibrated confidence `0.87`, never `1%–3% relevant`).
//! - `recommend` returns `CallToolResult::structured` (`schema_version: 2`).

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::UNIX_EPOCH;

use rmcp::model::{CallToolResult, Content, ErrorData};
use tokio::fs;
use tokio::sync::OwnedMutexGuard;

use crate::config::SearchConfig;
use crate::embeddings::EmbeddingManager;
use crate::graph::GraphSnapshot;
use crate::index::query::{
    DEFAULT_RECOMMEND_LIMIT, DEFAULT_SEARCH_LIMIT, IndexHandle, MAX_RECOMMEND_LIMIT,
    MAX_SEARCH_LIMIT, NotesSearchResponse, RetrievalKind, RetrievalMode, RetrievalRequest,
    build_note_index_input_from_prepared, encode_query_embedding_or_degrade, parse_query_links,
    prepare_note_for_indexing,
};
use crate::index::store::{NoteIndexInput, StoredNoteStat};

/// Maximum number of chunks sent per embedding provider batch during on-demand
/// vault indexing.
const INDEX_EMBED_BATCH_SIZE: usize = 32;

/// Number of notes committed per incremental SQLite upsert batch during
/// background/initial vault indexing so notes become searchable promptly.
const INDEX_UPSERT_BATCH_SIZE: usize = 16;

/// Execute the v2 `search` MCP tool.
///
/// Callers MUST clone `snapshot` under `graph.read().await` and drop the read
/// lock BEFORE calling this function.
pub async fn execute(
    vault_path: &Path,
    snapshot: Arc<GraphSnapshot>,
    store: &IndexHandle,
    embeddings: &EmbeddingManager,
    search_config: &SearchConfig,
    params: &crate::SearchParams,
    allow_inline_populate: bool,
) -> Result<CallToolResult, ErrorData> {
    let limit = params
        .limit
        .unwrap_or(DEFAULT_SEARCH_LIMIT)
        .clamp(1, MAX_SEARCH_LIMIT);

    tracing::info!(
        query_len = params.query.len(),
        limit,
        include_folders = params.include_folders.len(),
        has_path_prefix = params.path_prefix.is_some(),
        debug = params.debug,
        "Starting v2 hybrid search"
    );

    if allow_inline_populate {
        ensure_store_populated(vault_path, &snapshot, store, embeddings).await;
    }

    let request = RetrievalRequest {
        kind: RetrievalKind::Search,
        query: params.query.clone(),
        seeds: Vec::new(),
        exclude: Vec::new(),
        exclude_sections: Vec::new(),
        excluded_folders: search_config.excluded_folders.clone(),
        include_folders: params.include_folders.clone(),
        path_prefix: params.path_prefix.clone(),
        limit,
        min_score: None,
        rrf_k: search_config.rrf_k as f64,
        debug: params.debug,
    };

    // Compute query embedding asynchronously with zero locks held.
    let (query_embedding, degraded_reason) =
        encode_query_embedding_or_degrade(Some(embeddings), &request).await;

    // Run synchronous SQLite FTS5 + cached cosine + 2-tier PPR + RRF off the
    // Tokio async worker thread via `spawn_blocking`.
    let outcome = store
        .retrieve_with_query_embedding(snapshot, query_embedding, degraded_reason, request)
        .await
        .map_err(|e| ErrorData::internal_error(format!("Search retrieval failed: {e}"), None))?;

    let response = outcome.into_search_response();

    tracing::info!(
        results = response.results.len(),
        mode = ?response.mode,
        top_score = response.results.first().map(|r| r.score).unwrap_or(0.0),
        "v2 hybrid search complete"
    );

    let json = serde_json::to_value(&response).map_err(|e| {
        ErrorData::internal_error(format!("Failed to serialize search response: {e}"), None)
    })?;
    let markdown = format_search_markdown(&response, params.debug);

    Ok(CallToolResult {
        content: vec![Content::text(markdown)],
        structured_content: Some(json),
        is_error: Some(false),
        meta: None,
    })
}

/// Execute the v2 `recommend` MCP tool.
///
/// Callers MUST clone `snapshot` under `graph.read().await` and drop the read
/// lock BEFORE calling this function.
pub async fn recommend(
    vault_path: &Path,
    snapshot: Arc<GraphSnapshot>,
    store: &IndexHandle,
    embeddings: &EmbeddingManager,
    search_config: &SearchConfig,
    params: &crate::RecommendParams,
    allow_inline_populate: bool,
) -> Result<CallToolResult, ErrorData> {
    let limit = params
        .limit
        .unwrap_or(DEFAULT_RECOMMEND_LIMIT)
        .clamp(1, MAX_RECOMMEND_LIMIT);

    // Combine `query` and optional `context_text` cleanly.
    let combined_query = combine_query_and_context(&params.query, params.context_text.as_deref());

    tracing::info!(
        query_len = combined_query.len(),
        seeds = params.seeds.len(),
        exclude = params.exclude.len(),
        exclude_sections = params.exclude_sections.len(),
        include_folders = params.include_folders.len(),
        debug = params.debug,
        "Starting v2 recommend"
    );

    if allow_inline_populate {
        ensure_store_populated(vault_path, &snapshot, store, embeddings).await;
    }

    // Honor `SearchConfig::recommend_min_score` when `params.min_score` is `None`
    // for non-seed-only calls, while keeping `SEED_ONLY_RECOMMEND_MIN_SCORE = 0.35`
    // for empty-query seed-only calls.
    let (wiki_refs, remaining_text) = parse_query_links(&combined_query);
    let is_seed_only =
        remaining_text.trim().is_empty() && (!params.seeds.is_empty() || !wiki_refs.is_empty());
    let min_score = match params.min_score {
        Some(v) => Some(f64::from(v).clamp(0.0, 1.0)),
        None if is_seed_only => None,
        None => Some(f64::from(search_config.recommend_min_score).clamp(0.0, 1.0)),
    };

    let request = RetrievalRequest {
        kind: RetrievalKind::Recommend,
        query: combined_query,
        seeds: params.seeds.clone(),
        exclude: params.exclude.clone(),
        exclude_sections: params.exclude_sections.clone(),
        excluded_folders: search_config.excluded_folders.clone(),
        include_folders: params.include_folders.clone(),
        path_prefix: None,
        limit,
        min_score,
        rrf_k: search_config.rrf_k as f64,
        debug: params.debug,
    };

    let (query_embedding, degraded_reason) =
        encode_query_embedding_or_degrade(Some(embeddings), &request).await;

    let outcome = store
        .retrieve_with_query_embedding(snapshot, query_embedding, degraded_reason, request)
        .await
        .map_err(|e| ErrorData::internal_error(format!("Recommend retrieval failed: {e}"), None))?;

    let response = outcome.into_recommend_response();

    tracing::info!(
        results = response.results.len(),
        mode = ?response.mode,
        "v2 recommend complete"
    );

    let json = serde_json::to_value(&response).map_err(|e| {
        ErrorData::internal_error(format!("Failed to serialize recommend response: {e}"), None)
    })?;

    Ok(CallToolResult::structured(json))
}

/// Populate `store` incrementally from `paths` on disk, chunking each note once
/// with its resolved YAML frontmatter `title`, skipping unchanged notes whose
/// `(content_hash, mtime_ns)` already match SQLite, and committing in small
/// batches off the Tokio worker thread.
///
/// Acquires the single-flight indexing lock on `store` so concurrent callers
/// never launch duplicate indexing passes.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "convenience wrapper used by tests; startup uses index_vault_into_store_with_guard"
    )
)]
pub async fn index_vault_into_store(
    vault_path: &Path,
    paths: &[String],
    store: &IndexHandle,
    embeddings: &EmbeddingManager,
) {
    if paths.is_empty() {
        return;
    }
    let guard = store.lock_indexing().await;
    index_vault_into_store_with_guard(vault_path, paths, store, embeddings, guard).await;
}

/// Same as [`index_vault_into_store`], using an already-acquired single-flight
/// indexing guard so callers (such as [`crate::SharedState::new`]) can claim
/// single-flight ownership before spawning a background task.
pub async fn index_vault_into_store_with_guard(
    vault_path: &Path,
    paths: &[String],
    store: &IndexHandle,
    embeddings: &EmbeddingManager,
    _indexing_guard: OwnedMutexGuard<()>,
) {
    if paths.is_empty() {
        return;
    }

    let dim = store.dim();
    let existing_stats: HashMap<String, StoredNoteStat> = match store.list_note_stats().await {
        Ok(stats) => stats
            .into_iter()
            .map(|stat| (stat.path.clone(), stat))
            .collect(),
        Err(err) => {
            tracing::warn!(error = %err, "Failed to read existing note stats; indexing all notes");
            HashMap::new()
        }
    };

    let embeddings_enabled = embeddings.is_enabled();
    let mut batch: Vec<NoteIndexInput> = Vec::with_capacity(INDEX_UPSERT_BATCH_SIZE);
    let mut skipped_unchanged = 0usize;
    let mut indexed_notes = 0usize;

    for rel_path in paths {
        let full_path = vault_path.join(rel_path);
        let Ok(content) = fs::read_to_string(&full_path).await else {
            continue;
        };
        let mtime_ns = fs::metadata(&full_path)
            .await
            .ok()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos() as i64)
            .unwrap_or(0);

        let prepared = prepare_note_for_indexing(rel_path, &content);
        if let Some(existing) = existing_stats.get(&prepared.normalized_path)
            && existing.content_hash == prepared.content_hash
            && existing.mtime_ns == mtime_ns
        {
            skipped_unchanged += 1;
            continue;
        }

        let chunk_embeddings = if embeddings_enabled {
            if prepared.chunk_texts.is_empty() {
                Some(Vec::new())
            } else {
                match encode_chunks_batched(embeddings, &prepared.chunk_texts).await {
                    Ok(vecs) if vecs.len() == prepared.chunking.chunks.len() => Some(vecs),
                    Ok(vecs) => {
                        tracing::warn!(
                            path = %prepared.normalized_path,
                            expected = prepared.chunking.chunks.len(),
                            actual = vecs.len(),
                            "Embedding provider returned mismatched chunk vector count; skipping note to avoid corrupting index"
                        );
                        continue;
                    }
                    Err(err) => {
                        // Do NOT persist dummy `[1.0, 0.0, ...]` vectors under an
                        // active model's metadata: skipping leaves the note
                        // unindexed so a subsequent run retries real embeddings.
                        tracing::warn!(
                            path = %prepared.normalized_path,
                            error = %err,
                            "Chunk embedding failed during vault indexing; aborting remaining semantic indexing without writing placeholder vectors"
                        );
                        break;
                    }
                }
            }
        } else {
            // Explicitly disabled mode (`provider_id = "disabled"`, `dim = 1`):
            // persist FTS5 + section metadata with placeholder 1-dim vectors.
            None
        };

        let input = build_note_index_input_from_prepared(
            &prepared,
            &content,
            chunk_embeddings.as_deref(),
            dim,
            mtime_ns,
        );
        batch.push(input);

        if batch.len() >= INDEX_UPSERT_BATCH_SIZE {
            let to_write = std::mem::take(&mut batch);
            match store.upsert_notes_batch(to_write).await {
                Ok(n) => indexed_notes += n,
                Err(err) => {
                    tracing::warn!(error = %err, "Failed to commit batch into IndexStore");
                }
            }
        }
    }

    if !batch.is_empty() {
        match store.upsert_notes_batch(batch).await {
            Ok(n) => indexed_notes += n,
            Err(err) => {
                tracing::warn!(error = %err, "Failed to commit final batch into IndexStore");
            }
        }
    }

    tracing::debug!(
        indexed_notes,
        skipped_unchanged,
        total_paths = paths.len(),
        "Incremental v2 vault indexing pass finished"
    );
}

/// Ensure the store has been populated for standalone/test callers without
/// ever launching duplicate indexing passes or blocking behind an in-flight
/// background startup index.
async fn ensure_store_populated(
    vault_path: &Path,
    snapshot: &GraphSnapshot,
    store: &IndexHandle,
    embeddings: &EmbeddingManager,
) {
    if snapshot.note_count() == 0 {
        return;
    }
    // Single-flight non-blocking check: if background indexing is already
    // running, do NOT block the request or launch a duplicate pass.
    let Some(indexing_guard) = store.try_lock_indexing() else {
        return;
    };
    let is_empty = store
        .list_note_stats()
        .await
        .map(|stats| stats.is_empty())
        .unwrap_or(false);
    if is_empty {
        let paths: Vec<String> = snapshot.notes().iter().map(|n| n.path.clone()).collect();
        index_vault_into_store_with_guard(vault_path, &paths, store, embeddings, indexing_guard)
            .await;
    }
}

async fn encode_chunks_batched(
    embeddings: &EmbeddingManager,
    texts: &[String],
) -> anyhow::Result<Vec<Vec<f32>>> {
    let mut out = Vec::with_capacity(texts.len());
    for batch in texts.chunks(INDEX_EMBED_BATCH_SIZE) {
        let refs: Vec<&str> = batch.iter().map(String::as_str).collect();
        let vecs = embeddings.encode_documents(&refs).await?;
        out.extend(vecs);
    }
    Ok(out)
}

fn combine_query_and_context(query: &str, context_text: Option<&str>) -> String {
    let q = query.trim();
    let ctx = context_text.map(str::trim).unwrap_or("");
    match (q.is_empty(), ctx.is_empty()) {
        (true, true) => String::new(),
        (false, true) => q.to_string(),
        (true, false) => ctx.to_string(),
        (false, false) => format!("{q} {ctx}"),
    }
}

/// Format concise, human-readable Markdown for v2 `search` `content` payload.
///
/// Displays calibrated confidence (`0.87`, never `1%–3% relevant`), exact
/// loadable `address`, heading `section_path`, `Lstart..end`, and snippet, plus
/// per-signal diagnostic lines when `debug: true`.
pub fn format_search_markdown(response: &NotesSearchResponse, debug: bool) -> String {
    let mut out = String::from("# Search Results\n\n");

    if !response.query.is_empty() {
        out.push_str(&format!("Query: \"{}\"", response.query));
        if response.mode == RetrievalMode::DegradedLexical {
            out.push_str(" *(degraded lexical + graph mode)*");
        }
        out.push_str("\n\n");
    }

    if response.results.is_empty() {
        out.push_str("No relevant notes found.\n");
        return out;
    }

    out.push_str(&format!(
        "Found {} relevant section{}:\n\n",
        response.results.len(),
        if response.results.len() == 1 { "" } else { "s" }
    ));

    for (idx, hit) in response.results.iter().enumerate() {
        out.push_str(&format!(
            "{}. **[[{}]]** — `{}` ({:.2})\n",
            idx + 1,
            hit.title,
            hit.address,
            hit.score
        ));
        if let Some(section_path) = hit.section_path.as_deref() {
            out.push_str(&format!(
                "   - Section: {} (L{}..{})\n",
                section_path, hit.start_line, hit.end_line
            ));
        } else {
            out.push_str(&format!(
                "   - Lines: L{}..{}\n",
                hit.start_line, hit.end_line
            ));
        }
        if !hit.snippet.is_empty() {
            out.push_str(&format!("   - Snippet: {}\n", hit.snippet));
        }
        if debug && let Some(signals) = &hit.signals {
            out.push_str(&format!(
                "   - Signals: lex={:.3} (rank {:?}), sem={:.3} (rank {:?}), graph={:.3} (rank {:?}), rrf={:.5}\n",
                signals.lexical_bm25,
                signals.lexical_rank,
                signals.semantic_cosine,
                signals.semantic_rank,
                signals.graph_ppr,
                signals.graph_rank,
                signals.rrf
            ));
        }
        out.push('\n');
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embeddings::provider::{EmbeddingError, EmbeddingProvider};
    use crate::graph::GraphIndex;
    use crate::index::store::IndexMeta;
    use async_trait::async_trait;
    use serde_json::Value;

    /// Deterministic keyword-axis mock embedding provider for tool-level tests.
    struct KeywordMockProvider {
        dim: usize,
    }

    impl KeywordMockProvider {
        fn new() -> Self {
            Self { dim: 4 }
        }

        fn vector_for(&self, text: &str) -> Vec<f32> {
            let lower = text.to_ascii_lowercase();
            let mut v = vec![0.05f32; self.dim];
            if lower.contains("pagerank") || lower.contains("graph") {
                v[0] += 1.0;
            }
            if lower.contains("sqlite") || lower.contains("fts5") {
                v[1] += 1.0;
            }
            if lower.contains("cooking") || lower.contains("pasta") {
                v[2] += 1.0;
            }
            if lower.contains("secret") || lower.contains("archive") {
                v[3] += 1.0;
            }
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            v.into_iter().map(|x| x / norm).collect()
        }
    }

    #[async_trait]
    impl EmbeddingProvider for KeywordMockProvider {
        fn provider_id(&self) -> &'static str {
            "mock-keyword"
        }
        fn model_id(&self) -> &str {
            "mock-keyword-v1"
        }
        fn dim(&self) -> usize {
            self.dim
        }
        fn max_tokens(&self) -> usize {
            512
        }
        fn model_fingerprint(&self) -> Option<String> {
            Some("mock-keyword-fp".to_string())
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

    async fn setup_fixture() -> (
        tempfile::TempDir,
        Arc<GraphSnapshot>,
        IndexHandle,
        EmbeddingManager,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let vault = dir.path().join("vault");
        let index_dir = dir.path().join("index");
        fs::create_dir_all(vault.join("plans")).await.unwrap();
        fs::create_dir_all(vault.join("archive")).await.unwrap();
        fs::create_dir_all(vault.join("private")).await.unwrap();
        fs::create_dir_all(vault.join("personal")).await.unwrap();

        let files = [
            (
                "plans/search.md",
                "---\ntitle: Unified Search\n---\n\n# Overview\n\nHigh-level intro to search architecture.\n\n## Two-Tier PPR\n\nPersonalized pagerank over graph sections with hub-dampened containment edges.\n\n## SQLite FTS5\n\nFull-text search using SQLite FTS5 and BM25 saturation.\n",
            ),
            (
                "plans/neighbor.md",
                "# Graph Neighbor\n\nLinked from [[plans/search#Two-Tier PPR]] for graph propagation.\n",
            ),
            (
                "archive/old.md",
                "# Old Search\n\nArchived pagerank graph notes.\n",
            ),
            (
                "private/diary.md",
                "# Private Notes\n\nPrivate pagerank graph diary.\n",
            ),
            (
                "personal/goals.md",
                "# Personal Goals\n\nPersonal pagerank graph study notes.\n",
            ),
        ];

        for (rel, body) in &files {
            fs::write(vault.join(rel), body).await.unwrap();
        }

        let mut graph = GraphIndex::new();
        graph.initialize(&vault).await.unwrap();
        let snapshot = graph.snapshot();

        let provider: Arc<dyn EmbeddingProvider> = Arc::new(KeywordMockProvider::new());
        let embeddings = EmbeddingManager::with_provider(&vault, provider);
        embeddings.initialize().await.unwrap();

        let meta = IndexMeta::v2(
            vault.to_string_lossy(),
            "mock-keyword",
            "mock-keyword-v1",
            "mock-keyword-fp",
            4,
            1,
            1,
        );
        let store = IndexHandle::new(crate::index::store::IndexStore::open(&index_dir, &meta).unwrap());

        (dir, snapshot, store, embeddings)
    }

    #[tokio::test]
    async fn test_search_tool_emits_dual_payload_v2_and_honors_debug_flag() {
        let (dir, snapshot, store, embeddings) = setup_fixture().await;
        let vault = dir.path().join("vault");
        let cfg = SearchConfig::default();

        // debug = false: signals omitted in structuredContent
        let params = crate::SearchParams {
            query: "pagerank graph".to_string(),
            limit: Some(5),
            include_folders: Vec::new(),
            path_prefix: Some("plans/".to_string()),
            debug: false,
        };
        let res = execute(
            &vault,
            Arc::clone(&snapshot),
            &store,
            &embeddings,
            &cfg,
            &params,
            true,
        )
            .await
            .unwrap();

        assert_eq!(res.is_error, Some(false));
        let structured = res.structured_content.as_ref().expect("structuredContent");
        assert_eq!(structured["schema_version"], 2);
        assert_eq!(structured["mode"], "hybrid");
        let results = structured["results"].as_array().unwrap();
        assert!(!results.is_empty());
        assert_eq!(results[0]["path"], "plans/search.md");
        assert!(results[0]["address"].as_str().unwrap().starts_with("notes:plans/search.md"));
        assert!(results[0].get("signals").is_none(), "signals must be omitted when debug=false");

        // Markdown content must NOT contain legacy "% relevant"
        let md = res.content[0].as_text().unwrap().text.as_str();
        assert!(!md.contains("% relevant"));
        assert!(md.contains("notes:plans/search.md"));
        assert!(!md.contains("Signals:"));

        // debug = true: signals emitted in both JSON and Markdown
        let debug_params = crate::SearchParams {
            debug: true,
            ..params
        };
        let debug_res = execute(
            &vault,
            snapshot,
            &store,
            &embeddings,
            &cfg,
            &debug_params,
            true,
        )
            .await
            .unwrap();
        let debug_json = debug_res.structured_content.as_ref().unwrap();
        assert!(debug_json["results"][0].get("signals").is_some());
        let debug_md = debug_res.content[0].as_text().unwrap().text.as_str();
        assert!(debug_md.contains("Signals:"));
    }

    #[tokio::test]
    async fn test_recommend_tool_emits_v2_schema_and_respects_exclusions() {
        let (dir, snapshot, store, embeddings) = setup_fixture().await;
        let vault = dir.path().join("vault");
        let cfg = SearchConfig::default();

        let params = crate::RecommendParams {
            query: "pagerank graph".to_string(),
            context_text: None,
            seeds: vec!["plans/neighbor.md".to_string()],
            exclude: Vec::new(),
            exclude_sections: vec!["plans/search.md#1.1".to_string()],
            limit: Some(5),
            include_folders: Vec::new(),
            min_score: Some(0.30),
            debug: true,
        };
        let res = recommend(&vault, snapshot, &store, &embeddings, &cfg, &params, true)
            .await
            .unwrap();

        let structured: &Value = res.structured_content.as_ref().expect("structuredContent");
        assert_eq!(structured["schema_version"], 2);
        assert_eq!(structured["mode"], "hybrid");
        let results = structured["results"].as_array().unwrap();
        // Seed `plans/neighbor.md`, `archive/old.md`, `private/diary.md` must never appear;
        // `personal/goals.md` is allowed by default.
        let paths: Vec<&str> = results
            .iter()
            .filter_map(|r| r["path"].as_str())
            .collect();
        assert!(!paths.contains(&"plans/neighbor.md"));
        assert!(!paths.contains(&"archive/old.md"));
        assert!(!paths.contains(&"private/diary.md"));
        assert!(
            !results
                .iter()
                .any(|r| r["address"] == "notes:plans/search.md#1.1"),
            "excluded section must be suppressed"
        );
        assert!(paths.contains(&"personal/goals.md"));
    }

    #[tokio::test]
    async fn test_disabled_embeddings_degrade_gracefully_to_lexical_and_graph() {
        let (dir, snapshot, store, _enabled) = setup_fixture().await;
        let vault = dir.path().join("vault");
        let disabled = EmbeddingManager::disabled(&vault);
        let cfg = SearchConfig::default();

        let params = crate::SearchParams {
            query: "sqlite fts5".to_string(),
            limit: Some(5),
            include_folders: Vec::new(),
            path_prefix: None,
            debug: false,
        };
        let res = execute(&vault, snapshot, &store, &disabled, &cfg, &params, true)
            .await
            .unwrap();
        let structured = res.structured_content.as_ref().unwrap();
        assert_eq!(structured["schema_version"], 2);
        assert_eq!(structured["mode"], "degraded_lexical");
        assert!(structured["degraded_reason"].as_str().is_some());
        let results = structured["results"].as_array().unwrap();
        assert!(!results.is_empty());
        assert_eq!(results[0]["path"], "plans/search.md");
    }

    #[tokio::test]
    async fn test_recommend_honors_search_config_recommend_min_score() {
        let (dir, snapshot, store, embeddings) = setup_fixture().await;
        let vault = dir.path().join("vault");

        // Configure a very high `recommend_min_score` (0.99) in SearchConfig:
        // non-seed-only recommend with `params.min_score: None` must honor it.
        let strict_cfg = SearchConfig {
            recommend_min_score: 0.99,
            ..SearchConfig::default()
        };
        let params = crate::RecommendParams {
            query: "pagerank graph".to_string(),
            context_text: None,
            seeds: Vec::new(),
            exclude: Vec::new(),
            exclude_sections: Vec::new(),
            limit: Some(5),
            include_folders: Vec::new(),
            min_score: None,
            debug: false,
        };
        let strict_res = recommend(
            &vault,
            Arc::clone(&snapshot),
            &store,
            &embeddings,
            &strict_cfg,
            &params,
            true,
        )
            .await
            .unwrap();
        let strict_results = strict_res.structured_content.as_ref().unwrap()["results"]
            .as_array()
            .unwrap();
        assert!(
            strict_results.is_empty(),
            "non-seed-only recommend should honor SearchConfig::recommend_min_score=0.99"
        );

        // Empty-query seed-only recommend must still use SEED_ONLY_RECOMMEND_MIN_SCORE (0.35),
        // not the non-seed-only `recommend_min_score`.
        let seed_only_params = crate::RecommendParams {
            query: String::new(),
            context_text: None,
            seeds: vec!["plans/neighbor.md".to_string()],
            exclude: Vec::new(),
            exclude_sections: Vec::new(),
            limit: Some(5),
            include_folders: Vec::new(),
            min_score: None,
            debug: false,
        };
        let seed_res = recommend(
            &vault,
            snapshot,
            &store,
            &embeddings,
            &strict_cfg,
            &seed_only_params,
            true,
        )
            .await
            .unwrap();
        let seed_results = seed_res.structured_content.as_ref().unwrap()["results"]
            .as_array()
            .unwrap();
        assert!(
            !seed_results.is_empty(),
            "empty-query seed-only recommend should keep SEED_ONLY_RECOMMEND_MIN_SCORE=0.35"
        );
    }

    #[tokio::test]
    async fn test_index_vault_skips_unchanged_notes_on_restart() {
        let (dir, snapshot, store, embeddings) = setup_fixture().await;
        let vault = dir.path().join("vault");
        let paths: Vec<String> = snapshot.notes().iter().map(|n| n.path.clone()).collect();

        // First indexing pass embeds all notes.
        index_vault_into_store(&vault, &paths, &store, &embeddings).await;
        let first_encoded = embeddings.encoded_text_count();
        assert!(first_encoded > 0);

        // Second indexing pass with unchanged files skips every note (0 new embeddings).
        index_vault_into_store(&vault, &paths, &store, &embeddings).await;
        assert_eq!(
            embeddings.encoded_text_count(),
            first_encoded,
            "unchanged notes matching (content_hash, mtime_ns) must not be re-embedded"
        );
    }
}
