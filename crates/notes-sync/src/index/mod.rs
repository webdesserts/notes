//! Local per-vault hybrid search index (SQLite schema v2, FTS5, `f16` vectors).

pub mod fts;
pub mod store;

pub use fts::{
    BM25_HALF_SATURATION, FTS_COLUMN_WEIGHTS, FtsQueryMode, SanitizedFtsQuery, build_fts_query,
    build_recommend_query, build_search_query, lexical_score_with_coverage, matched_query_terms,
    normalize_bm25_saturating, normalize_bm25_with_half_sat,
};
pub use store::{
    ChunkIndexInput, ChunkVectorMatrix, DEFAULT_STALE_GEN_GRACE, FtsChunkHit, INDEX_SCHEMA_VERSION,
    IndexError, IndexMeta, IndexStore, NoteIndexInput, SectionIndexInput, SectionLinkInput,
    StagingGeneration, StoredChunkMeta, StoredNoteStat, StoredSection, StoredSectionLink,
    VECTOR_DTYPE_F16, archive_legacy_json_cache, content_hash_sha256_12, decode_f16_to_f32,
    dot_product, encode_f16_normalized, vault_index_dir,
};
