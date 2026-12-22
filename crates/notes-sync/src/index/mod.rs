//! Local per-vault hybrid search index (SQLite schema v2, FTS5, `f16` vectors).

pub mod fts;
pub mod query;
pub mod store;
pub mod worker;

pub use fts::{
    BM25_HALF_SATURATION, FTS_COLUMN_WEIGHTS, FtsQueryMode, SanitizedFtsQuery, build_fts_query,
    build_recommend_query, build_search_query, lexical_score_with_coverage, matched_query_terms,
    normalize_bm25_saturating, normalize_bm25_with_half_sat,
};
pub use query::{
    ALPHA_GRAPH, ALPHA_LEX, ALPHA_SEM, AUTO_SEED_THRESHOLD, DEFAULT_RECOMMEND_LIMIT,
    DEFAULT_RECOMMEND_MIN_SCORE, DEFAULT_SEARCH_LIMIT, IndexHandle, MAX_RECOMMEND_LIMIT,
    MAX_SEARCH_LIMIT, NotesHit, NotesRecommendResponse, NotesSearchResponse, NotesSignalBreakdown,
    PreparedNoteChunking, RRF_K, RRF_W_GRAPH, RRF_W_LEX, RRF_W_SEM, RetrievalKind, RetrievalMode,
    RetrievalOutcome, RetrievalRequest, SEARCH_MIN_SCORE, SEED_ONLY_RECOMMEND_MIN_SCORE,
    SEMANTIC_CAL_FLOOR, SEMANTIC_CAL_SPAN, build_note_index_input,
    build_note_index_input_from_prepared, calibrate_graph, calibrate_lexical, calibrate_semantic,
    calibrated_confidence, effective_excluded_folders, encode_query_embedding_or_degrade,
    is_path_excluded, matches_path_prefix, parse_query_links, prepare_note_for_indexing, retrieve,
    retrieve_with_matrix, retrieve_with_query_embedding, rrf_score,
};
pub use store::{
    ChunkIndexInput, ChunkVectorMatrix, DEFAULT_STALE_GEN_GRACE, FtsChunkHit, INDEX_SCHEMA_VERSION,
    IndexError, IndexMeta, IndexStore, LocalIndexStats, NoteIndexInput, SectionIndexInput,
    SectionLinkInput, StagingGeneration, StoredChunkMeta, StoredNoteStat, StoredSection,
    StoredSectionLink, VECTOR_DTYPE_F16, WorkerOwnershipLock, archive_legacy_json_cache,
    content_hash_sha256_12, decode_f16_to_f32, dot_product, encode_f16_normalized,
    vault_index_dir,
};
pub use worker::{
    DEFAULT_DEBOUNCE_WINDOW, DEFAULT_EMBED_BATCH_SIZE, INDEX_UPSERT_BATCH_SIZE, IndexState,
    IndexStatus, IndexWorker, IndexWorkerConfig, IndexWorkerHandle, RebuildSummary,
    build_expected_index_meta, rebuild_generation_into_store,
};
