//! Per-vault `0700`/`0600` SQLite index store with FTS5, `f16` vectors,
//! WAL-safe generation swaps, and non-destructive legacy cache archival.

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use half::f16;
use rusqlite::{Connection, OpenFlags, OptionalExtension, params};
use sha2::{Digest, Sha256};
use tempfile::NamedTempFile;
use thiserror::Error;

use crate::index::fts::{
    FTS_COLUMN_WEIGHTS, FtsQueryMode, build_fts_query, matched_query_terms,
    normalize_bm25_saturating,
};
use crate::tools::common::normalize_vault_path;

/// Current SQLite index schema version (v2: section-level chunks + section_links).
pub const INDEX_SCHEMA_VERSION: u32 = 2;

/// Vector storage dtype recorded in `meta`.
pub const VECTOR_DTYPE_F16: &str = "f16";

/// Default grace period before startup cleanup unlinks superseded generation DBs.
///
/// Prevents deleting a generation file that a concurrent `notes mcp io` reader
/// still holds open during a `NotesSync.app` rebuild swap.
pub const DEFAULT_STALE_GEN_GRACE: Duration = Duration::from_secs(300);

/// Pointer file inside `<index_dir>` naming the active generation SQLite file.
const CURRENT_POINTER_FILE: &str = "current";

/// Default SQLite `busy_timeout` in milliseconds.
const DEFAULT_SQLITE_BUSY_TIMEOUT_MS: u32 = 5000;

/// Exclusive advisory lock file coordinating generation swaps and cleanup.
const INDEX_LOCK_FILE: &str = "index.lock";

/// Persistent non-blocking advisory lock held for the lifetime of an active
/// [`crate::index::IndexWorker`] so concurrent `notes mcp io` processes detect
/// an active indexer without needing an HTTP daemon control socket.
const WORKER_LOCK_FILE: &str = "worker.lock";

/// Legacy JSON embedding cache filenames under `<vault>/.obsidian/`.
const LEGACY_CACHE_FILENAMES: &[&str] = &[
    "memory-embedding-cache-v1.json",
    "embedding-cache.json",
    ".embeddings-cache.json",
];

/// Typed error surface for the SQLite index store.
#[derive(Debug, Error)]
pub enum IndexError {
    #[error("SQLite error during {context}: {source}")]
    Sqlite {
        context: &'static str,
        #[source]
        source: rusqlite::Error,
    },

    #[error("I/O error during {context} ({path}): {source}")]
    Io {
        context: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("invalid embedding vector: {reason}")]
    InvalidVector { reason: String },

    #[error("invalid index metadata: {reason}")]
    InvalidMeta { reason: String },

    #[error("blocking index task failed: {reason}")]
    TaskJoin { reason: String },
}

/// Metadata identity stored in the `meta` table of each generation DB.
///
/// Any mismatch on open (other than `generation`) triggers a clean WAL-safe
/// generation bump rather than mutating or corrupting an existing DB in place.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexMeta {
    pub schema_version: u32,
    pub vault_canonical_path: String,
    pub provider_id: String,
    pub model_id: String,
    pub model_fingerprint: String,
    pub dim: usize,
    pub chunker_version: u32,
    pub prompt_version: u32,
    pub generation: u64,
}

impl IndexMeta {
    /// Construct expected metadata for schema v2 (`generation` is filled on open/swap).
    pub fn v2(
        vault_canonical_path: impl Into<String>,
        provider_id: impl Into<String>,
        model_id: impl Into<String>,
        model_fingerprint: impl Into<String>,
        dim: usize,
        chunker_version: u32,
        prompt_version: u32,
    ) -> Self {
        Self {
            schema_version: INDEX_SCHEMA_VERSION,
            vault_canonical_path: vault_canonical_path.into(),
            provider_id: provider_id.into(),
            model_id: model_id.into(),
            model_fingerprint: model_fingerprint.into(),
            dim,
            chunker_version,
            prompt_version,
            generation: 0,
        }
    }

    /// Whether `other` matches this metadata's compatibility identity (ignoring `generation`).
    pub fn is_compatible_with(&self, other: &Self) -> bool {
        self.schema_version == other.schema_version
            && self.provider_id == other.provider_id
            && self.model_id == other.model_id
            && self.model_fingerprint == other.model_fingerprint
            && self.dim == other.dim
            && self.chunker_version == other.chunker_version
            && self.prompt_version == other.prompt_version
    }

    /// Whether `other` has compatible schema, chunker, and prompt versions (and
    /// a non-zero embedding dimension), ignoring provider/model/fingerprint/dim
    /// differences.
    ///
    /// Used when opening an existing generation *before* lazy embedding provider
    /// initialization (`model_fingerprint() == None`) so warm generations are
    /// reused intact until `IndexWorker` performs the authoritative post-init
    /// compatibility check.
    pub fn is_structurally_compatible_with(&self, other: &Self) -> bool {
        self.schema_version == other.schema_version
            && self.chunker_version == other.chunker_version
            && self.prompt_version == other.prompt_version
            && self.dim > 0
    }
}

/// Self-contained input describing a note, its outline sections, chunks, and links.
#[derive(Debug, Clone)]
pub struct NoteIndexInput {
    pub path: String,
    pub title: String,
    pub folder: String,
    pub tags: Vec<String>,
    pub aliases: Vec<String>,
    /// 12-char lowercase hex SHA-256 of raw file bytes (see [`content_hash_sha256_12`]).
    pub content_hash: String,
    pub note_tokens: usize,
    pub outline_sections: usize,
    pub mtime_ns: i64,
    pub size_bytes: u64,
    pub indexed_at: i64,
    pub sections: Vec<SectionIndexInput>,
    pub chunks: Vec<ChunkIndexInput>,
    pub links: Vec<SectionLinkInput>,
}

/// Outline section record stored in `sections`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SectionIndexInput {
    pub section_id: String,
    pub section_path: String,
    pub heading_level: u8,
    pub start_line: usize,
    pub end_line: usize,
    pub section_tokens: usize,
}

/// Indexed chunk record stored in `chunks` and synchronized with `chunks_fts`.
#[derive(Debug, Clone)]
pub struct ChunkIndexInput {
    pub chunk_idx: usize,
    pub section_id: Option<String>,
    pub section_path: Option<String>,
    pub start_line: usize,
    pub end_line: usize,
    pub section_tokens: usize,
    pub is_whole_note: bool,
    pub address: String,
    pub content_hash: String,
    pub chunk_hash: String,
    pub text_body: String,
    /// Unpacked `f32` embedding (L2-normalized and packed as little-endian `f16` on write).
    pub embedding: Vec<f32>,
}

/// Section-originated wiki-link edge stored in `section_links`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SectionLinkInput {
    pub source_section_id: String,
    pub target_raw: String,
    pub target_note_path: Option<String>,
    pub target_section_hint: Option<String>,
    pub line_num: usize,
    pub edge_kind: String,
}

/// Lightweight note stat row for fast startup reconciliation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredNoteStat {
    pub path: String,
    pub content_hash: String,
    pub mtime_ns: i64,
    pub size_bytes: u64,
}

/// Persisted outline section row read back from `sections`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredSection {
    pub note_path: String,
    pub section_id: String,
    pub section_path: String,
    pub heading_level: u8,
    pub start_line: usize,
    pub end_line: usize,
    pub section_tokens: usize,
}

/// Persisted section-level link edge read back from `section_links`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredSectionLink {
    pub source_path: String,
    pub source_section_id: String,
    pub target_raw: String,
    pub target_note_path: Option<String>,
    pub target_section_hint: Option<String>,
    pub line_num: usize,
    pub edge_kind: String,
}

/// Metadata for a chunk loaded into [`ChunkVectorMatrix`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredChunkMeta {
    pub chunk_id: i64,
    pub note_path: String,
    pub title: String,
    pub folder: String,
    pub chunk_idx: usize,
    pub section_id: Option<String>,
    pub section_path: Option<String>,
    pub start_line: usize,
    pub end_line: usize,
    pub section_tokens: usize,
    pub is_whole_note: bool,
    pub address: String,
    pub content_hash: String,
    pub text_body: String,
}

/// Contiguous in-memory `f32` vector matrix mirrored from SQLite `f16` BLOBs.
#[derive(Debug, Clone)]
pub struct ChunkVectorMatrix {
    pub dim: usize,
    pub chunks: Vec<StoredChunkMeta>,
    /// Row-major `chunks.len() * dim` L2-normalized `f32` values.
    pub vectors: Vec<f32>,
}

impl ChunkVectorMatrix {
    /// Borrow the `f32` embedding slice for row `idx`.
    pub fn vector(&self, idx: usize) -> &[f32] {
        let start = idx * self.dim;
        &self.vectors[start..start + self.dim]
    }
}

/// Lexical FTS5 match returned by [`IndexStore::search_fts`].
#[derive(Debug, Clone)]
pub struct FtsChunkHit {
    pub chunk_id: i64,
    pub note_path: String,
    pub title: String,
    pub folder: String,
    pub section_id: Option<String>,
    pub section_path: Option<String>,
    pub start_line: usize,
    pub end_line: usize,
    pub section_tokens: usize,
    pub is_whole_note: bool,
    pub address: String,
    pub content_hash: String,
    pub text_body: String,
    /// Raw SQLite FTS5 `bm25()` score (negative; more negative = stronger match).
    pub bm25_raw: f64,
    /// Normalized saturating BM25 score `|bm25| / (|bm25| + 15.0)` in `[0.0, 1.0)`.
    pub bm25_norm: f64,
    /// Sanitized query terms matched in this chunk's indexed fields.
    pub matched_terms: Vec<String>,
}

/// Lightweight metadata & row counts read directly from an on-disk SQLite index
/// directory without creating or mutating any generation files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalIndexStats {
    pub meta: IndexMeta,
    pub db_path: PathBuf,
    pub indexed_notes: usize,
    pub indexed_chunks: usize,
}

/// Handle to a background staging generation DB prior to atomic pointer flip.
pub struct StagingGeneration {
    generation: u64,
    db_path: PathBuf,
    meta: IndexMeta,
    conn: Connection,
}

impl StagingGeneration {
    /// Generation number assigned to this staging DB.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Path to the staging SQLite file on disk.
    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    /// Metadata recorded in this staging generation.
    pub fn meta(&self) -> &IndexMeta {
        &self.meta
    }

    /// Upsert a note into the staging generation prior to [`IndexStore::commit_generation`].
    pub fn upsert_note(&mut self, note: &NoteIndexInput) -> Result<(), IndexError> {
        upsert_note_in_conn(&mut self.conn, self.meta.dim, note)
    }
}

/// Per-vault SQLite index store owning the active generation connection.
pub struct IndexStore {
    index_dir: PathBuf,
    db_path: PathBuf,
    meta: IndexMeta,
    conn: Connection,
}

impl IndexStore {
    /// Open (or initialize / rebuild) the per-vault SQLite index in `index_dir`.
    ///
    /// Enforces `0700` on `index_dir` and `0600` on SQLite DB files (Unix).
    /// Acquires `index.lock` while inspecting/updating `current` and sweeping
    /// stale generations older than [`DEFAULT_STALE_GEN_GRACE`].
    pub fn open(index_dir: &Path, expected_meta: &IndexMeta) -> Result<Self, IndexError> {
        Self::open_with_grace(index_dir, expected_meta, DEFAULT_STALE_GEN_GRACE)
    }

    /// Open the index store with a custom stale-generation cleanup grace window.
    pub fn open_with_grace(
        index_dir: &Path,
        expected_meta: &IndexMeta,
        stale_gen_grace: Duration,
    ) -> Result<Self, IndexError> {
        Self::open_with_grace_and_timeout(
            index_dir,
            expected_meta,
            stale_gen_grace,
            DEFAULT_SQLITE_BUSY_TIMEOUT_MS,
        )
    }

    /// Open an existing active generation if its schema, chunker, and prompt
    /// versions match `fallback_meta` (ignoring provider/model/fingerprint/dim),
    /// otherwise create a fresh generation seeded from `fallback_meta`.
    ///
    /// Use this before lazy embedding providers have initialized (when
    /// `model_fingerprint()` is `None`) so restarts and concurrent processes
    /// never clobber a warm generation before `IndexWorker` runs the
    /// authoritative post-init compatibility check.
    pub fn open_existing_or_create(
        index_dir: &Path,
        fallback_meta: &IndexMeta,
    ) -> Result<Self, IndexError> {
        Self::open_with_mode(
            index_dir,
            fallback_meta,
            DEFAULT_STALE_GEN_GRACE,
            DEFAULT_SQLITE_BUSY_TIMEOUT_MS,
            OpenMode::ReuseStructurallyValid,
        )
    }

    fn open_with_grace_and_timeout(
        index_dir: &Path,
        expected_meta: &IndexMeta,
        stale_gen_grace: Duration,
        busy_timeout_ms: u32,
    ) -> Result<Self, IndexError> {
        Self::open_with_mode(
            index_dir,
            expected_meta,
            stale_gen_grace,
            busy_timeout_ms,
            OpenMode::Strict,
        )
    }

    fn open_with_mode(
        index_dir: &Path,
        expected_meta: &IndexMeta,
        stale_gen_grace: Duration,
        busy_timeout_ms: u32,
        mode: OpenMode,
    ) -> Result<Self, IndexError> {
        if expected_meta.dim == 0 {
            return Err(IndexError::InvalidMeta {
                reason: "embedding dim must be > 0".to_string(),
            });
        }

        ensure_private_dir(index_dir)?;
        let _lock = IndexFileLock::acquire_exclusive(index_dir)?;

        let active_ptr = read_current_pointer(index_dir)?;
        let mut next_gen = highest_existing_generation(index_dir)?.saturating_add(1).max(1);

        if let Some((gen_num, filename)) = active_ptr {
            let db_path = index_dir.join(&filename);
            if db_path.is_file() {
                set_private_file_perms(&db_path)?;
                match open_sqlite_connection_with_timeout(&db_path, busy_timeout_ms) {
                    Ok(conn) => match read_meta(&conn) {
                        Ok(Some(existing_meta))
                            if match mode {
                                OpenMode::Strict => {
                                    existing_meta.is_compatible_with(expected_meta)
                                }
                                OpenMode::ReuseStructurallyValid => {
                                    existing_meta.is_structurally_compatible_with(expected_meta)
                                }
                            } =>
                        {
                            let _ = cleanup_stale_generations_locked(
                                index_dir,
                                gen_num,
                                stale_gen_grace,
                            );
                            return Ok(Self {
                                index_dir: index_dir.to_path_buf(),
                                db_path,
                                meta: existing_meta,
                                conn,
                            });
                        }
                        Ok(Some(_)) | Ok(None) | Err(IndexError::InvalidMeta { .. }) => {
                            // Incompatible, missing, or invalid metadata: rebuild a new generation.
                        }
                        Err(err) if is_sqlite_corruption(&err) => {
                            // Genuine SQLite corruption: rebuild a new generation.
                        }
                        Err(err) => return Err(err),
                    },
                    Err(err) if is_sqlite_corruption(&err) => {
                        // Genuine SQLite corruption on open: rebuild a new generation.
                    }
                    Err(err) => return Err(err),
                }
            }
            next_gen = next_gen.max(gen_num.saturating_add(1));
        }

        // No compatible active generation: create a clean new generation DB.
        let mut new_meta = expected_meta.clone();
        new_meta.schema_version = INDEX_SCHEMA_VERSION;
        new_meta.generation = next_gen;

        let filename = generation_filename(next_gen);
        let db_path = index_dir.join(&filename);
        let conn = create_generation_db(&db_path, &new_meta)?;
        write_current_pointer_atomic(index_dir, &filename)?;
        let _ = cleanup_stale_generations_locked(index_dir, next_gen, stale_gen_grace);

        Ok(Self {
            index_dir: index_dir.to_path_buf(),
            db_path,
            meta: new_meta,
            conn,
        })
    }

    /// Directory containing generation DBs, `current`, and `index.lock`.
    pub fn index_dir(&self) -> &Path {
        &self.index_dir
    }

    /// Path to the currently active SQLite generation file.
    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    /// Metadata of the currently active generation.
    pub fn meta(&self) -> &IndexMeta {
        &self.meta
    }

    /// Active generation number.
    pub fn generation(&self) -> u64 {
        self.meta.generation
    }

    /// Return SQLite's `PRAGMA data_version` counter for this connection.
    ///
    /// SQLite increments `data_version` whenever another connection commits a
    /// write transaction to the database, enabling cheap cache-invalidation
    /// checks for long-lived `ExternalDaemon` readers.
    pub fn data_version(&self) -> Result<i64, IndexError> {
        self.conn
            .query_row("PRAGMA data_version", [], |row| row.get(0))
            .map_err(|source| IndexError::Sqlite {
                context: "read PRAGMA data_version",
                source,
            })
    }

    /// Inspect `<index_dir>/current` and, if another process has atomically
    /// committed a newer (or different) generation, reopen that generation's
    /// SQLite DB without acquiring `index.lock` or creating any new generation.
    ///
    /// Returns `Ok(None)` when already on the active generation or when no
    /// valid `current` pointer / generation file exists yet (degrading
    /// gracefully during an initial rebuild).
    pub fn try_reopen_current(&self) -> Result<Option<Self>, IndexError> {
        let Some((gen_num, filename)) = read_current_pointer(&self.index_dir)? else {
            return Ok(None);
        };
        if gen_num == self.meta.generation {
            return Ok(None);
        }
        let db_path = self.index_dir.join(&filename);
        if !db_path.is_file() {
            return Ok(None);
        }
        let conn = open_existing_sqlite_connection(&db_path)?;
        let Some(new_meta) = read_meta(&conn)? else {
            return Ok(None);
        };
        Ok(Some(Self {
            index_dir: self.index_dir.clone(),
            db_path,
            meta: new_meta,
            conn,
        }))
    }

    /// Transactionally upsert a note, its sections, chunks (`chunks` + `chunks_fts`),
    /// and section-level links (`section_links`).
    pub fn upsert_note(&mut self, note: &NoteIndexInput) -> Result<(), IndexError> {
        upsert_note_in_conn(&mut self.conn, self.meta.dim, note)
    }

    /// Transactionally delete a note and cascade across `sections`, `chunks`,
    /// `chunks_fts`, and `section_links`.
    ///
    /// Returns `true` if a row existed and was deleted.
    pub fn delete_note(&mut self, note_path: &str) -> Result<bool, IndexError> {
        let tx = self.conn.transaction().map_err(|source| IndexError::Sqlite {
            context: "begin delete_note transaction",
            source,
        })?;

        tx.execute(
            "DELETE FROM chunks_fts WHERE rowid IN (SELECT chunk_id FROM chunks WHERE note_path = ?1)",
            params![note_path],
        )
        .map_err(|source| IndexError::Sqlite {
            context: "delete chunks_fts rows",
            source,
        })?;

        let affected = tx
            .execute("DELETE FROM notes WHERE path = ?1", params![note_path])
            .map_err(|source| IndexError::Sqlite {
                context: "delete note row",
                source,
            })?;

        tx.commit().map_err(|source| IndexError::Sqlite {
            context: "commit delete_note transaction",
            source,
        })?;

        Ok(affected > 0)
    }

    /// List lightweight note stats (`path`, `content_hash`, `mtime_ns`, `size_bytes`)
    /// for startup reconciliation.
    pub fn list_note_stats(&self) -> Result<Vec<StoredNoteStat>, IndexError> {
        let mut stmt = self
            .conn
            .prepare("SELECT path, content_hash, mtime_ns, size_bytes FROM notes ORDER BY path")
            .map_err(|source| IndexError::Sqlite {
                context: "prepare list_note_stats",
                source,
            })?;

        let rows = stmt
            .query_map([], |row| {
                let size_bytes: i64 = row.get(3)?;
                Ok(StoredNoteStat {
                    path: row.get(0)?,
                    content_hash: row.get(1)?,
                    mtime_ns: row.get(2)?,
                    size_bytes: size_bytes.max(0) as u64,
                })
            })
            .map_err(|source| IndexError::Sqlite {
                context: "query list_note_stats",
                source,
            })?;

        let mut out = Vec::new();
        for row in rows {
            out.push(row.map_err(|source| IndexError::Sqlite {
                context: "read note stat row",
                source,
            })?);
        }
        Ok(out)
    }

    /// Refresh `(mtime_ns, size_bytes)` for notes whose `content_hash` matched
    /// unchanged content on disk (e.g. after `touch` or `git checkout`), so
    /// subsequent warm startups skip reading and re-hashing them.
    pub fn refresh_note_stats_batch(
        &mut self,
        updates: &[(String, i64, u64)],
    ) -> Result<usize, IndexError> {
        if updates.is_empty() {
            return Ok(0);
        }
        let tx = self.conn.transaction().map_err(|source| IndexError::Sqlite {
            context: "begin refresh_note_stats_batch transaction",
            source,
        })?;
        let mut updated = 0usize;
        {
            let mut stmt = tx
                .prepare("UPDATE notes SET mtime_ns = ?2, size_bytes = ?3 WHERE path = ?1")
                .map_err(|source| IndexError::Sqlite {
                    context: "prepare refresh_note_stats_batch",
                    source,
                })?;
            for (path, mtime_ns, size_bytes) in updates {
                let size_i64 = i64::try_from(*size_bytes).unwrap_or(i64::MAX);
                let rows = stmt
                    .execute(params![path, mtime_ns, size_i64])
                    .map_err(|source| IndexError::Sqlite {
                        context: "execute refresh_note_stats_batch",
                        source,
                    })?;
                updated += rows;
            }
        }
        tx.commit().map_err(|source| IndexError::Sqlite {
            context: "commit refresh_note_stats_batch transaction",
            source,
        })?;
        Ok(updated)
    }

    /// List all persisted outline sections across the vault.
    pub fn list_sections(&self) -> Result<Vec<StoredSection>, IndexError> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT note_path, section_id, section_path, heading_level, start_line, end_line, section_tokens \
                 FROM sections ORDER BY note_path, start_line",
            )
            .map_err(|source| IndexError::Sqlite {
                context: "prepare list_sections",
                source,
            })?;

        let rows = stmt
            .query_map([], |row| {
                Ok(StoredSection {
                    note_path: row.get(0)?,
                    section_id: row.get(1)?,
                    section_path: row.get(2)?,
                    heading_level: row.get::<_, i64>(3)?.clamp(0, 255) as u8,
                    start_line: row.get::<_, i64>(4)?.max(0) as usize,
                    end_line: row.get::<_, i64>(5)?.max(0) as usize,
                    section_tokens: row.get::<_, i64>(6)?.max(0) as usize,
                })
            })
            .map_err(|source| IndexError::Sqlite {
                context: "query list_sections",
                source,
            })?;

        let mut out = Vec::new();
        for row in rows {
            out.push(row.map_err(|source| IndexError::Sqlite {
                context: "read section row",
                source,
            })?);
        }
        Ok(out)
    }

    /// List all persisted section-level wiki-link edges across the vault.
    pub fn list_section_links(&self) -> Result<Vec<StoredSectionLink>, IndexError> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT source_path, source_section_id, target_raw, target_note_path, \
                        target_section_hint, line_num, edge_kind \
                 FROM section_links ORDER BY source_path, line_num, link_id",
            )
            .map_err(|source| IndexError::Sqlite {
                context: "prepare list_section_links",
                source,
            })?;

        let rows = stmt
            .query_map([], |row| {
                Ok(StoredSectionLink {
                    source_path: row.get(0)?,
                    source_section_id: row.get(1)?,
                    target_raw: row.get(2)?,
                    target_note_path: row.get(3)?,
                    target_section_hint: row.get(4)?,
                    line_num: row.get::<_, i64>(5)?.max(0) as usize,
                    edge_kind: row.get(6)?,
                })
            })
            .map_err(|source| IndexError::Sqlite {
                context: "query list_section_links",
                source,
            })?;

        let mut out = Vec::new();
        for row in rows {
            out.push(row.map_err(|source| IndexError::Sqlite {
                context: "read section_link row",
                source,
            })?);
        }
        Ok(out)
    }

    /// Load all chunk embeddings into a contiguous in-memory `f32` matrix.
    pub fn load_chunk_vector_matrix(&self) -> Result<ChunkVectorMatrix, IndexError> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT c.chunk_id, c.note_path, n.title, n.folder, c.chunk_idx, \
                        c.section_id, c.section_path, c.start_line, c.end_line, \
                        c.section_tokens, c.is_whole_note, c.address, c.content_hash, \
                        c.text_body, c.embedding \
                 FROM chunks c \
                 JOIN notes n ON n.path = c.note_path \
                 ORDER BY c.chunk_id",
            )
            .map_err(|source| IndexError::Sqlite {
                context: "prepare load_chunk_vector_matrix",
                source,
            })?;

        let mut rows = stmt.query([]).map_err(|source| IndexError::Sqlite {
            context: "query load_chunk_vector_matrix",
            source,
        })?;

        let dim = self.meta.dim;
        let mut chunks = Vec::new();
        let mut vectors = Vec::new();

        while let Some(row) = rows.next().map_err(|source| IndexError::Sqlite {
            context: "iterate chunk vector row",
            source,
        })? {
            let blob: Vec<u8> = row.get(14).map_err(|source| IndexError::Sqlite {
                context: "read chunk embedding blob",
                source,
            })?;
            let decoded = decode_f16_to_f32(&blob, dim)?;
            vectors.extend_from_slice(&decoded);

            chunks.push(StoredChunkMeta {
                chunk_id: row.get(0).map_err(|source| IndexError::Sqlite {
                    context: "read chunk_id",
                    source,
                })?,
                note_path: row.get(1).map_err(|source| IndexError::Sqlite {
                    context: "read note_path",
                    source,
                })?,
                title: row.get(2).map_err(|source| IndexError::Sqlite {
                    context: "read title",
                    source,
                })?,
                folder: row.get(3).map_err(|source| IndexError::Sqlite {
                    context: "read folder",
                    source,
                })?,
                chunk_idx: row.get::<_, i64>(4).map_err(|source| IndexError::Sqlite {
                    context: "read chunk_idx",
                    source,
                })?.max(0) as usize,
                section_id: row.get(5).map_err(|source| IndexError::Sqlite {
                    context: "read section_id",
                    source,
                })?,
                section_path: row.get(6).map_err(|source| IndexError::Sqlite {
                    context: "read section_path",
                    source,
                })?,
                start_line: row.get::<_, i64>(7).map_err(|source| IndexError::Sqlite {
                    context: "read start_line",
                    source,
                })?.max(0) as usize,
                end_line: row.get::<_, i64>(8).map_err(|source| IndexError::Sqlite {
                    context: "read end_line",
                    source,
                })?.max(0) as usize,
                section_tokens: row.get::<_, i64>(9).map_err(|source| IndexError::Sqlite {
                    context: "read section_tokens",
                    source,
                })?.max(0) as usize,
                is_whole_note: row.get::<_, i64>(10).map_err(|source| IndexError::Sqlite {
                    context: "read is_whole_note",
                    source,
                })? != 0,
                address: row.get(11).map_err(|source| IndexError::Sqlite {
                    context: "read address",
                    source,
                })?,
                content_hash: row.get(12).map_err(|source| IndexError::Sqlite {
                    context: "read content_hash",
                    source,
                })?,
                text_body: row.get(13).map_err(|source| IndexError::Sqlite {
                    context: "read text_body",
                    source,
                })?,
            });
        }

        Ok(ChunkVectorMatrix {
            dim,
            chunks,
            vectors,
        })
    }

    /// Load chunk metadata without reading or decoding `f16` embedding blobs.
    ///
    /// Used by degraded lexical-only and seed-only queries so they never scan
    /// or decode vector blobs from SQLite.
    pub fn load_chunk_metadata_only(&self) -> Result<ChunkVectorMatrix, IndexError> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT c.chunk_id, c.note_path, n.title, n.folder, c.chunk_idx, \
                        c.section_id, c.section_path, c.start_line, c.end_line, \
                        c.section_tokens, c.is_whole_note, c.address, c.content_hash, \
                        c.text_body \
                 FROM chunks c \
                 JOIN notes n ON n.path = c.note_path \
                 ORDER BY c.chunk_id",
            )
            .map_err(|source| IndexError::Sqlite {
                context: "prepare load_chunk_metadata_only",
                source,
            })?;

        let mut rows = stmt.query([]).map_err(|source| IndexError::Sqlite {
            context: "query load_chunk_metadata_only",
            source,
        })?;

        let dim = self.meta.dim;
        let mut chunks = Vec::new();

        while let Some(row) = rows.next().map_err(|source| IndexError::Sqlite {
            context: "iterate chunk metadata row",
            source,
        })? {
            chunks.push(StoredChunkMeta {
                chunk_id: row.get(0).map_err(|source| IndexError::Sqlite {
                    context: "read chunk_id",
                    source,
                })?,
                note_path: row.get(1).map_err(|source| IndexError::Sqlite {
                    context: "read note_path",
                    source,
                })?,
                title: row.get(2).map_err(|source| IndexError::Sqlite {
                    context: "read title",
                    source,
                })?,
                folder: row.get(3).map_err(|source| IndexError::Sqlite {
                    context: "read folder",
                    source,
                })?,
                chunk_idx: row
                    .get::<_, i64>(4)
                    .map_err(|source| IndexError::Sqlite {
                        context: "read chunk_idx",
                        source,
                    })?
                    .max(0) as usize,
                section_id: row.get(5).map_err(|source| IndexError::Sqlite {
                    context: "read section_id",
                    source,
                })?,
                section_path: row.get(6).map_err(|source| IndexError::Sqlite {
                    context: "read section_path",
                    source,
                })?,
                start_line: row
                    .get::<_, i64>(7)
                    .map_err(|source| IndexError::Sqlite {
                        context: "read start_line",
                        source,
                    })?
                    .max(0) as usize,
                end_line: row
                    .get::<_, i64>(8)
                    .map_err(|source| IndexError::Sqlite {
                        context: "read end_line",
                        source,
                    })?
                    .max(0) as usize,
                section_tokens: row
                    .get::<_, i64>(9)
                    .map_err(|source| IndexError::Sqlite {
                        context: "read section_tokens",
                        source,
                    })?
                    .max(0) as usize,
                is_whole_note: row.get::<_, i64>(10).map_err(|source| IndexError::Sqlite {
                    context: "read is_whole_note",
                    source,
                })? != 0,
                address: row.get(11).map_err(|source| IndexError::Sqlite {
                    context: "read address",
                    source,
                })?,
                content_hash: row.get(12).map_err(|source| IndexError::Sqlite {
                    context: "read content_hash",
                    source,
                })?,
                text_body: row.get(13).map_err(|source| IndexError::Sqlite {
                    context: "read text_body",
                    source,
                })?,
            });
        }

        Ok(ChunkVectorMatrix {
            dim,
            chunks,
            vectors: Vec::new(),
        })
    }

    /// Execute a sanitized FTS5 lexical query against `chunks_fts`.
    ///
    /// Returns hits ordered by BM25 strength (most negative `bm25_raw` first),
    /// skipping any paths matching `excluded_prefixes` and honoring optional `path_prefix`.
    pub fn search_fts(
        &self,
        raw_query: &str,
        mode: FtsQueryMode,
        excluded_prefixes: &[&str],
        path_prefix: Option<&str>,
        limit: usize,
    ) -> Result<Vec<FtsChunkHit>, IndexError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let Some(sanitized) = build_fts_query(raw_query, mode) else {
            return Ok(Vec::new());
        };

        let normalized_excluded: Vec<String> = excluded_prefixes
            .iter()
            .filter_map(|p| normalize_folder_prefix(p))
            .collect();
        let normalized_prefix: Option<String> = path_prefix
            .map(|p| normalize_vault_path(p).to_ascii_lowercase())
            .filter(|p| !p.is_empty());

        let [w_title, w_tags, w_aliases, w_section, w_body] = FTS_COLUMN_WEIGHTS;
        let sql = format!(
            "SELECT c.chunk_id, c.note_path, n.title, n.folder, n.tags, n.aliases, \
                    c.section_id, c.section_path, c.start_line, c.end_line, \
                    c.section_tokens, c.is_whole_note, c.address, c.content_hash, \
                    c.text_body, bm25(chunks_fts, {w_title}, {w_tags}, {w_aliases}, {w_section}, {w_body}) AS score \
             FROM chunks_fts \
             JOIN chunks c ON c.chunk_id = chunks_fts.rowid \
             JOIN notes n ON n.path = c.note_path \
             WHERE chunks_fts MATCH ?1 \
             ORDER BY score ASC, c.note_path ASC, c.chunk_idx ASC"
        );

        let mut stmt = self
            .conn
            .prepare_cached(&sql)
            .map_err(|source| IndexError::Sqlite {
                context: "prepare search_fts",
                source,
            })?;

        let mut rows = stmt
            .query(params![sanitized.match_expr])
            .map_err(|source| IndexError::Sqlite {
                context: "query search_fts",
                source,
            })?;

        let mut hits = Vec::new();
        while let Some(row) = rows.next().map_err(|source| IndexError::Sqlite {
            context: "iterate search_fts row",
            source,
        })? {
            let note_path: String = row.get(1).map_err(|source| IndexError::Sqlite {
                context: "read fts note_path",
                source,
            })?;

            let normalized_path = normalize_vault_path(&note_path).to_ascii_lowercase();
            if normalized_excluded
                .iter()
                .any(|prefix| normalized_path.starts_with(prefix))
            {
                continue;
            }
            if let Some(prefix) = normalized_prefix.as_deref()
                && !path_matches_normalized_prefix(&normalized_path, prefix)
            {
                continue;
            }

            let title: String = row.get(2).map_err(|source| IndexError::Sqlite {
                context: "read fts title",
                source,
            })?;
            let folder: String = row.get(3).map_err(|source| IndexError::Sqlite {
                context: "read fts folder",
                source,
            })?;
            let tags: String = row.get(4).map_err(|source| IndexError::Sqlite {
                context: "read fts tags",
                source,
            })?;
            let aliases: String = row.get(5).map_err(|source| IndexError::Sqlite {
                context: "read fts aliases",
                source,
            })?;
            let section_id: Option<String> = row.get(6).map_err(|source| IndexError::Sqlite {
                context: "read fts section_id",
                source,
            })?;
            let section_path: Option<String> = row.get(7).map_err(|source| IndexError::Sqlite {
                context: "read fts section_path",
                source,
            })?;
            let start_line = row.get::<_, i64>(8).map_err(|source| IndexError::Sqlite {
                context: "read fts start_line",
                source,
            })?.max(0) as usize;
            let end_line = row.get::<_, i64>(9).map_err(|source| IndexError::Sqlite {
                context: "read fts end_line",
                source,
            })?.max(0) as usize;
            let section_tokens = row.get::<_, i64>(10).map_err(|source| IndexError::Sqlite {
                context: "read fts section_tokens",
                source,
            })?.max(0) as usize;
            let is_whole_note = row.get::<_, i64>(11).map_err(|source| IndexError::Sqlite {
                context: "read fts is_whole_note",
                source,
            })? != 0;
            let address: String = row.get(12).map_err(|source| IndexError::Sqlite {
                context: "read fts address",
                source,
            })?;
            let content_hash: String = row.get(13).map_err(|source| IndexError::Sqlite {
                context: "read fts content_hash",
                source,
            })?;
            let text_body: String = row.get(14).map_err(|source| IndexError::Sqlite {
                context: "read fts text_body",
                source,
            })?;
            let bm25_raw: f64 = row.get(15).map_err(|source| IndexError::Sqlite {
                context: "read fts bm25_raw",
                source,
            })?;

            let sec_ref = section_path.as_deref().unwrap_or("");
            let matched = matched_query_terms(
                &sanitized.terms,
                &[&title, &tags, &aliases, sec_ref, &text_body],
            );

            hits.push(FtsChunkHit {
                chunk_id: row.get(0).map_err(|source| IndexError::Sqlite {
                    context: "read fts chunk_id",
                    source,
                })?,
                note_path,
                title,
                folder,
                section_id,
                section_path,
                start_line,
                end_line,
                section_tokens,
                is_whole_note,
                address,
                content_hash,
                text_body,
                bm25_raw,
                bm25_norm: normalize_bm25_saturating(bm25_raw),
                matched_terms: matched,
            });

            if hits.len() >= limit {
                break;
            }
        }

        Ok(hits)
    }

    /// Begin building a fresh generation DB (`index-gen-<n+1>.sqlite`) in the background
    /// while readers continue serving from the current generation.
    pub fn begin_rebuild_generation(
        &self,
        new_meta: &IndexMeta,
    ) -> Result<StagingGeneration, IndexError> {
        if new_meta.dim == 0 {
            return Err(IndexError::InvalidMeta {
                reason: "embedding dim must be > 0".to_string(),
            });
        }
        let _lock = IndexFileLock::acquire_exclusive(&self.index_dir)?;
        let highest = highest_existing_generation(&self.index_dir)?;
        let next_gen = highest.max(self.meta.generation).saturating_add(1);

        let mut meta = new_meta.clone();
        meta.schema_version = INDEX_SCHEMA_VERSION;
        meta.generation = next_gen;

        let db_path = self.index_dir.join(generation_filename(next_gen));
        let conn = create_generation_db(&db_path, &meta)?;

        Ok(StagingGeneration {
            generation: next_gen,
            db_path,
            meta,
            conn,
        })
    }

    /// Atomically flip `current` to a populated [`StagingGeneration`], switch this
    /// store's active connection, and clean up any old generations outside `stale_gen_grace`.
    pub fn commit_generation(
        &mut self,
        staging: StagingGeneration,
        stale_gen_grace: Duration,
    ) -> Result<u64, IndexError> {
        // Checkpoint WAL on the staging DB before publishing it as current.
        let _ = staging
            .conn
            .execute_batch("PRAGMA wal_checkpoint(TRUNCATE);");

        let _lock = IndexFileLock::acquire_exclusive(&self.index_dir)?;
        if !staging.db_path.is_file() {
            return Err(IndexError::Io {
                context: "verify staging generation db exists before commit",
                path: staging.db_path,
                source: std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    "staging generation database file is missing",
                ),
            });
        }
        if let Some((current_gen, _)) = read_current_pointer(&self.index_dir)?
            && current_gen >= staging.generation
        {
            return Err(IndexError::InvalidMeta {
                reason: format!(
                    "cannot commit generation {}: current pointer is already at generation {}",
                    staging.generation, current_gen
                ),
            });
        }
        let filename = generation_filename(staging.generation);
        write_current_pointer_atomic(&self.index_dir, &filename)?;

        self.db_path = staging.db_path;
        self.meta = staging.meta;
        self.conn = staging.conn;

        let _ = cleanup_stale_generations_locked(
            &self.index_dir,
            self.meta.generation,
            stale_gen_grace,
        );
        Ok(self.meta.generation)
    }

    /// Explicitly sweep superseded generation DB files whose age exceeds `grace`.
    ///
    /// Returns the number of generation DB sets removed.
    pub fn cleanup_stale_generations(&self, grace: Duration) -> Result<usize, IndexError> {
        let _lock = IndexFileLock::acquire_exclusive(&self.index_dir)?;
        cleanup_stale_generations_locked(&self.index_dir, self.meta.generation, grace)
    }

    /// Return `(indexed_notes, indexed_chunks)` counts from the active generation DB.
    pub fn count_notes_and_chunks(&self) -> Result<(usize, usize), IndexError> {
        count_notes_and_chunks_in_conn(&self.conn)
    }

    /// Checkpoint the active SQLite WAL so pending frames are flushed cleanly to
    /// the main database file (called during graceful shutdown).
    pub fn checkpoint_wal(&self) -> Result<(), IndexError> {
        self.conn
            .execute_batch("PRAGMA wal_checkpoint(TRUNCATE);")
            .map_err(|source| IndexError::Sqlite {
                context: "checkpoint WAL on shutdown",
                source,
            })?;
        Ok(())
    }

    /// Inspect an on-disk index directory without creating directories, acquiring
    /// write locks, or bumping generations. Returns `Ok(None)` when no active
    /// generation exists yet.
    pub fn inspect(index_dir: &Path) -> Result<Option<LocalIndexStats>, IndexError> {
        if !index_dir.is_dir() {
            return Ok(None);
        }
        let Some((_, filename)) = read_current_pointer(index_dir)? else {
            return Ok(None);
        };
        let db_path = index_dir.join(&filename);
        if !db_path.is_file() {
            return Ok(None);
        }
        let flags = rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY
            | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let conn = Connection::open_with_flags(&db_path, flags).map_err(|source| {
            IndexError::Sqlite {
                context: "open SQLite index read-only for inspection",
                source,
            }
        })?;
        let _ = conn.busy_timeout(Duration::from_millis(u64::from(
            DEFAULT_SQLITE_BUSY_TIMEOUT_MS,
        )));
        let Some(meta) = read_meta(&conn)? else {
            return Ok(None);
        };
        let (indexed_notes, indexed_chunks) = count_notes_and_chunks_in_conn(&conn)?;
        Ok(Some(LocalIndexStats {
            meta,
            db_path,
            indexed_notes,
            indexed_chunks,
        }))
    }
}

fn count_notes_and_chunks_in_conn(conn: &Connection) -> Result<(usize, usize), IndexError> {
    let notes_count: i64 = conn
        .query_row("SELECT COUNT(*) FROM notes", [], |row| row.get(0))
        .map_err(|source| IndexError::Sqlite {
            context: "count notes",
            source,
        })?;
    let chunks_count: i64 = conn
        .query_row("SELECT COUNT(*) FROM chunks", [], |row| row.get(0))
        .map_err(|source| IndexError::Sqlite {
            context: "count chunks",
            source,
        })?;
    Ok((notes_count.max(0) as usize, chunks_count.max(0) as usize))
}

/// Compute the 12-char lowercase hex SHA-256 content hash matching Autonomy's
/// `FileSystem.readCachedFile` (`sha256(bytes).slice(0, 12)`).
pub fn content_hash_sha256_12(content: &[u8]) -> String {
    let digest = Sha256::digest(content);
    hex::encode(&digest[..6])
}

/// Derive the per-vault index directory under `<state_root>/indexes/<blake3_16(canonical_vault_path)>`.
pub fn vault_index_dir(state_root: &Path, vault_path: &Path) -> PathBuf {
    let canonical = fs::canonicalize(vault_path).unwrap_or_else(|_| vault_path.to_path_buf());
    let hash = blake3::hash(canonical.to_string_lossy().as_bytes());
    let short_hex = &hash.to_hex()[..16];
    state_root.join("indexes").join(short_hex)
}

/// L2-normalize an `f32` embedding and serialize it as packed little-endian IEEE 754 `f16` bytes.
pub fn encode_f16_normalized(vec: &[f32]) -> Result<Vec<u8>, IndexError> {
    if vec.is_empty() {
        return Err(IndexError::InvalidVector {
            reason: "embedding vector is empty".to_string(),
        });
    }
    let mut sum_sq = 0.0f64;
    for &v in vec {
        if !v.is_finite() {
            return Err(IndexError::InvalidVector {
                reason: "embedding contains non-finite value".to_string(),
            });
        }
        sum_sq += (v as f64) * (v as f64);
    }
    let norm = sum_sq.sqrt();
    if !norm.is_finite() || norm <= 0.0 {
        return Err(IndexError::InvalidVector {
            reason: "embedding has zero or non-finite L2 norm".to_string(),
        });
    }

    let mut bytes = Vec::with_capacity(vec.len() * 2);
    for &v in vec {
        let normalized = (v as f64 / norm) as f32;
        bytes.extend_from_slice(&f16::from_f32(normalized).to_le_bytes());
    }
    Ok(bytes)
}

/// Deserialize packed little-endian `f16` bytes back into `f32` values.
pub fn decode_f16_to_f32(blob: &[u8], expected_dim: usize) -> Result<Vec<f32>, IndexError> {
    if expected_dim == 0 {
        return Err(IndexError::InvalidVector {
            reason: "expected embedding dim must be > 0".to_string(),
        });
    }
    let expected_bytes = expected_dim
        .checked_mul(2)
        .ok_or_else(|| IndexError::InvalidVector {
            reason: format!("embedding dim {expected_dim} overflows byte length"),
        })?;
    if blob.len() != expected_bytes {
        return Err(IndexError::InvalidVector {
            reason: format!(
                "expected {} bytes for dim {}, got {}",
                expected_bytes,
                expected_dim,
                blob.len()
            ),
        });
    }
    let mut out = Vec::with_capacity(expected_dim);
    for &chunk in blob.as_chunks::<2>().0 {
        let val = f16::from_le_bytes(chunk).to_f32();
        if !val.is_finite() {
            return Err(IndexError::InvalidVector {
                reason: "decoded f16 embedding contains non-finite value".to_string(),
            });
        }
        out.push(val);
    }
    Ok(out)
}

/// Dot product of two equal-length `f32` slices (equals cosine similarity for L2-normalized vectors).
pub fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Archive legacy JSON embedding caches from `<vault>/.obsidian/` into `backups_dir`
/// using atomic `fs::rename` (NEVER `remove_file`).
///
/// Returns the destination paths of any archived files.
pub fn archive_legacy_json_cache(
    vault_path: &Path,
    backups_dir: &Path,
) -> Result<Vec<PathBuf>, IndexError> {
    let obsidian_dir = vault_path.join(".obsidian");
    if !obsidian_dir.is_dir() {
        return Ok(Vec::new());
    }

    let ts = unix_now_secs();
    let mut archived = Vec::new();

    for filename in LEGACY_CACHE_FILENAMES {
        let src = obsidian_dir.join(filename);
        if src.symlink_metadata().is_err() {
            continue;
        }
        ensure_private_dir(backups_dir)?;

        let stem = filename.strip_suffix(".json").unwrap_or(filename);
        let target = unique_backup_target(backups_dir, stem, "json", ts);

        match fs::rename(&src, &target) {
            Ok(()) => {
                set_private_file_perms(&target)?;
            }
            Err(e) if e.kind() == std::io::ErrorKind::CrossesDevices => {
                copy_archive_cross_device(&src, backups_dir, &target)?;
            }
            Err(source) => {
                return Err(IndexError::Io {
                    context: "archive legacy JSON embedding cache via rename",
                    path: src,
                    source,
                });
            }
        }
        archived.push(target);
    }

    Ok(archived)
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpenMode {
    Strict,
    ReuseStructurallyValid,
}

fn copy_archive_cross_device(
    src: &Path,
    backups_dir: &Path,
    target: &Path,
) -> Result<(), IndexError> {
    let mut reader = File::open(src).map_err(|source| IndexError::Io {
        context: "open legacy JSON cache for cross-device archive",
        path: src.to_path_buf(),
        source,
    })?;
    let mut tmp = NamedTempFile::new_in(backups_dir).map_err(|source| IndexError::Io {
        context: "create temp file for cross-device archive",
        path: backups_dir.to_path_buf(),
        source,
    })?;
    set_private_file_perms(tmp.path())?;
    std::io::copy(&mut reader, &mut tmp).map_err(|source| IndexError::Io {
        context: "copy legacy JSON cache into backup temp file",
        path: tmp.path().to_path_buf(),
        source,
    })?;
    tmp.as_file().sync_all().map_err(|source| IndexError::Io {
        context: "fsync cross-device backup temp file",
        path: tmp.path().to_path_buf(),
        source,
    })?;
    tmp.persist(target).map_err(|e| IndexError::Io {
        context: "persist cross-device backup file",
        path: target.to_path_buf(),
        source: e.error,
    })?;
    fs::remove_file(src).map_err(|source| IndexError::Io {
        context: "remove legacy JSON cache after cross-device backup",
        path: src.to_path_buf(),
        source,
    })?;
    Ok(())
}

fn is_sqlite_corruption(err: &IndexError) -> bool {
    matches!(
        err,
        IndexError::Sqlite {
            source: rusqlite::Error::SqliteFailure(ffi_err, _),
            ..
        } if matches!(
            ffi_err.code,
            rusqlite::ErrorCode::DatabaseCorrupt | rusqlite::ErrorCode::NotADatabase
        )
    )
}

fn normalize_folder_prefix(raw: &str) -> Option<String> {
    let normalized = normalize_vault_path(raw);
    if normalized.is_empty() {
        return None;
    }
    Some(format!("{}/", normalized.to_ascii_lowercase()))
}

fn path_matches_normalized_prefix(normalized_path: &str, normalized_prefix: &str) -> bool {
    normalized_path == normalized_prefix
        || normalized_path
            .strip_prefix(normalized_prefix)
            .is_some_and(|rest| rest.starts_with('/'))
}

struct IndexFileLock {
    file: File,
}

impl IndexFileLock {
    fn acquire_exclusive(index_dir: &Path) -> Result<Self, IndexError> {
        let lock_path = index_dir.join(INDEX_LOCK_FILE);
        let mut opts = OpenOptions::new();
        opts.create(true).read(true).write(true).truncate(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let file = opts.open(&lock_path).map_err(|source| IndexError::Io {
            context: "open index.lock",
            path: lock_path.clone(),
            source,
        })?;
        set_private_file_perms(&lock_path)?;
        file.lock().map_err(|source| IndexError::Io {
            context: "acquire exclusive lock on index.lock",
            path: lock_path,
            source,
        })?;
        Ok(Self { file })
    }
}

impl Drop for IndexFileLock {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

/// Persistent non-blocking OS file lock (`<index_dir>/worker.lock`) held for
/// the lifetime of an active background indexer.
///
/// Automatically released by the OS on normal shutdown or unexpected crash.
pub struct WorkerOwnershipLock {
    file: File,
}

impl WorkerOwnershipLock {
    /// Attempt to acquire `<index_dir>/worker.lock` without blocking.
    ///
    /// Returns `Ok(Some(lock))` if acquired, or `Ok(None)` if another process
    /// (or handle) already holds the lock.
    pub fn try_acquire(index_dir: &Path) -> Result<Option<Self>, IndexError> {
        ensure_private_dir(index_dir)?;
        let lock_path = index_dir.join(WORKER_LOCK_FILE);
        let mut opts = OpenOptions::new();
        opts.create(true).read(true).write(true).truncate(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let file = opts.open(&lock_path).map_err(|source| IndexError::Io {
            context: "open worker.lock",
            path: lock_path.clone(),
            source,
        })?;
        set_private_file_perms(&lock_path)?;
        match file.try_lock() {
            Ok(()) => Ok(Some(Self { file })),
            Err(std::fs::TryLockError::WouldBlock) => Ok(None),
            Err(std::fs::TryLockError::Error(source)) => Err(IndexError::Io {
                context: "try_lock worker.lock",
                path: lock_path,
                source,
            }),
        }
    }
}

impl Drop for WorkerOwnershipLock {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

fn generation_filename(gen_num: u64) -> String {
    format!("index-gen-{gen_num}.sqlite")
}

fn parse_generation_filename(name: &str) -> Option<u64> {
    let rest = name.strip_prefix("index-gen-")?;
    let num_str = rest.strip_suffix(".sqlite")?;
    if num_str.is_empty() || !num_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    num_str.parse::<u64>().ok()
}

fn highest_existing_generation(index_dir: &Path) -> Result<u64, IndexError> {
    let mut max_gen = 0u64;
    let entries = fs::read_dir(index_dir).map_err(|source| IndexError::Io {
        context: "read index_dir entries",
        path: index_dir.to_path_buf(),
        source,
    })?;
    for entry in entries {
        let entry = entry.map_err(|source| IndexError::Io {
            context: "iterate index_dir entry",
            path: index_dir.to_path_buf(),
            source,
        })?;
        if let Some(name) = entry.file_name().to_str()
            && let Some(g) = parse_generation_filename(name)
        {
            max_gen = max_gen.max(g);
        }
    }
    Ok(max_gen)
}

fn read_current_pointer(index_dir: &Path) -> Result<Option<(u64, String)>, IndexError> {
    let ptr_path = index_dir.join(CURRENT_POINTER_FILE);
    let raw = match fs::read_to_string(&ptr_path) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(source) => {
            return Err(IndexError::Io {
                context: "read current pointer",
                path: ptr_path,
                source,
            });
        }
    };
    let name = raw.trim();
    match parse_generation_filename(name) {
        Some(gen_num) => Ok(Some((gen_num, name.to_string()))),
        None => Ok(None),
    }
}

fn write_current_pointer_atomic(index_dir: &Path, filename: &str) -> Result<(), IndexError> {
    let ptr_path = index_dir.join(CURRENT_POINTER_FILE);
    let mut tmp = NamedTempFile::new_in(index_dir).map_err(|source| IndexError::Io {
        context: "create temp file for current pointer",
        path: index_dir.to_path_buf(),
        source,
    })?;
    writeln!(tmp, "{filename}").map_err(|source| IndexError::Io {
        context: "write current pointer",
        path: tmp.path().to_path_buf(),
        source,
    })?;
    tmp.as_file().sync_all().map_err(|source| IndexError::Io {
        context: "fsync current pointer",
        path: tmp.path().to_path_buf(),
        source,
    })?;
    set_private_file_perms(tmp.path())?;
    tmp.persist(&ptr_path).map_err(|e| IndexError::Io {
        context: "persist current pointer",
        path: ptr_path,
        source: e.error,
    })?;
    Ok(())
}

fn open_sqlite_connection(db_path: &Path) -> Result<Connection, IndexError> {
    open_sqlite_connection_with_timeout(db_path, DEFAULT_SQLITE_BUSY_TIMEOUT_MS)
}

/// Open an already-existing generation SQLite file without `SQLITE_OPEN_CREATE`,
/// `PRAGMA journal_mode = WAL`, or `chmod`. Used by `try_reopen_current()` so a
/// concurrently pruned generation never creates a ghost empty `.sqlite` file and
/// read-only reopens avoid WAL-mode write locks.
fn open_existing_sqlite_connection(db_path: &Path) -> Result<Connection, IndexError> {
    let flags = OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let conn = Connection::open_with_flags(db_path, flags).map_err(|source| IndexError::Sqlite {
        context: "open existing SQLite connection",
        source,
    })?;
    conn.execute_batch(&format!(
        "PRAGMA busy_timeout = {DEFAULT_SQLITE_BUSY_TIMEOUT_MS};
         PRAGMA foreign_keys = ON;"
    ))
    .map_err(|source| IndexError::Sqlite {
        context: "configure existing SQLite pragmas",
        source,
    })?;
    Ok(conn)
}

fn open_sqlite_connection_with_timeout(
    db_path: &Path,
    busy_timeout_ms: u32,
) -> Result<Connection, IndexError> {
    let conn = Connection::open(db_path).map_err(|source| IndexError::Sqlite {
        context: "open SQLite connection",
        source,
    })?;
    // busy_timeout MUST run first so journal_mode = WAL waits rather than immediately
    // failing with SQLITE_BUSY under concurrent daemon + CLI access.
    conn.execute_batch(&format!(
        "PRAGMA busy_timeout = {busy_timeout_ms};
         PRAGMA journal_mode = WAL;
         PRAGMA synchronous = NORMAL;
         PRAGMA foreign_keys = ON;"
    ))
    .map_err(|source| IndexError::Sqlite {
        context: "configure SQLite pragmas",
        source,
    })?;
    set_private_file_perms(db_path)?;
    // Enforce 0600 on WAL/SHM sidecars if already created by SQLite.
    for suffix in ["-wal", "-shm"] {
        let sidecar = PathBuf::from(format!("{}{suffix}", db_path.display()));
        if sidecar.exists() {
            let _ = set_private_file_perms(&sidecar);
        }
    }
    Ok(conn)
}

fn create_generation_db(db_path: &Path, meta: &IndexMeta) -> Result<Connection, IndexError> {
    // Pre-create with 0600 before SQLite opens it so there is no 0644 window.
    let mut opts = OpenOptions::new();
    opts.create(true).write(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let _ = opts.open(db_path).map_err(|source| IndexError::Io {
        context: "pre-create generation sqlite file",
        path: db_path.to_path_buf(),
        source,
    })?;
    set_private_file_perms(db_path)?;

    let mut conn = open_sqlite_connection(db_path)?;
    conn.execute_batch(SCHEMA_V2_DDL)
        .map_err(|source| IndexError::Sqlite {
            context: "initialize schema v2",
            source,
        })?;

    write_meta(&mut conn, meta)?;
    // Re-apply 0600 on WAL/SHM files that SQLite created during DDL.
    for suffix in ["-wal", "-shm"] {
        let sidecar = PathBuf::from(format!("{}{suffix}", db_path.display()));
        if sidecar.exists() {
            let _ = set_private_file_perms(&sidecar);
        }
    }
    Ok(conn)
}

const SCHEMA_V2_DDL: &str = r#"
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS notes (
    path             TEXT PRIMARY KEY,
    title            TEXT NOT NULL,
    folder           TEXT NOT NULL,
    tags             TEXT NOT NULL,
    aliases          TEXT NOT NULL,
    content_hash     TEXT NOT NULL,
    note_tokens      INTEGER NOT NULL,
    outline_sections INTEGER NOT NULL,
    mtime_ns         INTEGER NOT NULL,
    size_bytes       INTEGER NOT NULL,
    indexed_at       INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS sections (
    note_path      TEXT NOT NULL REFERENCES notes(path) ON DELETE CASCADE,
    section_id     TEXT NOT NULL,
    section_path   TEXT NOT NULL,
    heading_level  INTEGER NOT NULL,
    start_line     INTEGER NOT NULL,
    end_line       INTEGER NOT NULL,
    section_tokens INTEGER NOT NULL,
    PRIMARY KEY (note_path, section_id)
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id       INTEGER PRIMARY KEY,
    note_path      TEXT NOT NULL REFERENCES notes(path) ON DELETE CASCADE,
    chunk_idx      INTEGER NOT NULL,
    section_id     TEXT,
    section_path   TEXT,
    start_line     INTEGER NOT NULL,
    end_line       INTEGER NOT NULL,
    section_tokens INTEGER NOT NULL,
    is_whole_note  INTEGER NOT NULL,
    address        TEXT NOT NULL,
    content_hash   TEXT NOT NULL,
    chunk_hash     TEXT NOT NULL,
    text_body      TEXT NOT NULL,
    embedding      BLOB NOT NULL,
    UNIQUE(note_path, chunk_idx)
);

CREATE INDEX IF NOT EXISTS idx_chunks_note_path ON chunks(note_path);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    title,
    tags,
    aliases,
    section_path,
    text_body,
    tokenize='unicode61'
);

CREATE TABLE IF NOT EXISTS section_links (
    link_id             INTEGER PRIMARY KEY,
    source_path         TEXT NOT NULL REFERENCES notes(path) ON DELETE CASCADE,
    source_section_id   TEXT NOT NULL,
    target_raw          TEXT NOT NULL,
    target_note_path    TEXT,
    target_section_hint TEXT,
    line_num            INTEGER NOT NULL,
    edge_kind           TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_section_links_source ON section_links(source_path);
CREATE INDEX IF NOT EXISTS idx_section_links_target ON section_links(target_note_path);
"#;

fn write_meta(conn: &mut Connection, meta: &IndexMeta) -> Result<(), IndexError> {
    let tx = conn.transaction().map_err(|source| IndexError::Sqlite {
        context: "begin write_meta transaction",
        source,
    })?;
    let pairs = [
        ("schema_version", meta.schema_version.to_string()),
        ("vault_canonical_path", meta.vault_canonical_path.clone()),
        ("provider_id", meta.provider_id.clone()),
        ("model_id", meta.model_id.clone()),
        ("model_fingerprint", meta.model_fingerprint.clone()),
        ("dim", meta.dim.to_string()),
        ("vector_dtype", VECTOR_DTYPE_F16.to_string()),
        ("chunker_version", meta.chunker_version.to_string()),
        ("prompt_version", meta.prompt_version.to_string()),
        ("generation", meta.generation.to_string()),
    ];
    {
        let mut stmt = tx
            .prepare("INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)")
            .map_err(|source| IndexError::Sqlite {
                context: "prepare write_meta",
                source,
            })?;
        for (k, v) in &pairs {
            stmt.execute(params![k, v])
                .map_err(|source| IndexError::Sqlite {
                    context: "insert meta key",
                    source,
                })?;
        }
    }
    tx.commit().map_err(|source| IndexError::Sqlite {
        context: "commit write_meta",
        source,
    })?;
    Ok(())
}

fn read_meta(conn: &Connection) -> Result<Option<IndexMeta>, IndexError> {
    let has_meta_table: Option<i64> = conn
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'meta'",
            [],
            |row| row.get(0),
        )
        .optional()
        .map_err(|source| IndexError::Sqlite {
            context: "check meta table existence",
            source,
        })?;
    if has_meta_table.is_none() {
        return Ok(None);
    }

    let get_key = |key: &str| -> Result<Option<String>, IndexError> {
        conn.query_row(
            "SELECT value FROM meta WHERE key = ?1",
            params![key],
            |row| row.get(0),
        )
        .optional()
        .map_err(|source| IndexError::Sqlite {
            context: "read meta key",
            source,
        })
    };

    let Some(schema_version) = get_key("schema_version")? else {
        return Ok(None);
    };
    let Some(vault_canonical_path) = get_key("vault_canonical_path")? else {
        return Ok(None);
    };
    let Some(provider_id) = get_key("provider_id")? else {
        return Ok(None);
    };
    let Some(model_id) = get_key("model_id")? else {
        return Ok(None);
    };
    let Some(model_fingerprint) = get_key("model_fingerprint")? else {
        return Ok(None);
    };
    let Some(dim) = get_key("dim")? else {
        return Ok(None);
    };
    let Some(vector_dtype) = get_key("vector_dtype")? else {
        return Ok(None);
    };
    if vector_dtype != VECTOR_DTYPE_F16 {
        return Err(IndexError::InvalidMeta {
            reason: format!(
                "unsupported meta.vector_dtype '{vector_dtype}', expected '{VECTOR_DTYPE_F16}'"
            ),
        });
    }
    let Some(chunker_version) = get_key("chunker_version")? else {
        return Ok(None);
    };
    let Some(prompt_version) = get_key("prompt_version")? else {
        return Ok(None);
    };
    let Some(generation) = get_key("generation")? else {
        return Ok(None);
    };

    let parse_err = |field: &str| IndexError::InvalidMeta {
        reason: format!("invalid integer for meta.{field}"),
    };

    Ok(Some(IndexMeta {
        schema_version: schema_version
            .parse()
            .map_err(|_| parse_err("schema_version"))?,
        vault_canonical_path,
        provider_id,
        model_id,
        model_fingerprint,
        dim: dim.parse().map_err(|_| parse_err("dim"))?,
        chunker_version: chunker_version
            .parse()
            .map_err(|_| parse_err("chunker_version"))?,
        prompt_version: prompt_version
            .parse()
            .map_err(|_| parse_err("prompt_version"))?,
        generation: generation.parse().map_err(|_| parse_err("generation"))?,
    }))
}

fn upsert_note_in_conn(
    conn: &mut Connection,
    expected_dim: usize,
    note: &NoteIndexInput,
) -> Result<(), IndexError> {
    // Validate & encode all chunk vectors before starting the SQLite transaction.
    let mut encoded_vectors = Vec::with_capacity(note.chunks.len());
    for chunk in &note.chunks {
        if chunk.embedding.len() != expected_dim {
            return Err(IndexError::InvalidVector {
                reason: format!(
                    "chunk {} of '{}' has dim {}, expected {}",
                    chunk.chunk_idx,
                    note.path,
                    chunk.embedding.len(),
                    expected_dim
                ),
            });
        }
        encoded_vectors.push(encode_f16_normalized(&chunk.embedding)?);
    }

    let tags_joined = note.tags.join(" ");
    let aliases_joined = note.aliases.join(" ");

    let tx = conn.transaction().map_err(|source| IndexError::Sqlite {
        context: "begin upsert_note transaction",
        source,
    })?;

    // Clear prior FTS5 rows + child tables for this note before reinserting.
    tx.execute(
        "DELETE FROM chunks_fts WHERE rowid IN (SELECT chunk_id FROM chunks WHERE note_path = ?1)",
        params![note.path],
    )
    .map_err(|source| IndexError::Sqlite {
        context: "delete old chunks_fts rows",
        source,
    })?;

    tx.execute(
        "DELETE FROM chunks WHERE note_path = ?1",
        params![note.path],
    )
    .map_err(|source| IndexError::Sqlite {
        context: "delete old chunks",
        source,
    })?;

    tx.execute(
        "DELETE FROM sections WHERE note_path = ?1",
        params![note.path],
    )
    .map_err(|source| IndexError::Sqlite {
        context: "delete old sections",
        source,
    })?;

    tx.execute(
        "DELETE FROM section_links WHERE source_path = ?1",
        params![note.path],
    )
    .map_err(|source| IndexError::Sqlite {
        context: "delete old section_links",
        source,
    })?;

    tx.execute(
        "INSERT OR REPLACE INTO notes \
         (path, title, folder, tags, aliases, content_hash, note_tokens, outline_sections, \
          mtime_ns, size_bytes, indexed_at) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
        params![
            note.path,
            note.title,
            note.folder,
            tags_joined,
            aliases_joined,
            note.content_hash,
            note.note_tokens as i64,
            note.outline_sections as i64,
            note.mtime_ns,
            note.size_bytes as i64,
            note.indexed_at,
        ],
    )
    .map_err(|source| IndexError::Sqlite {
        context: "upsert note row",
        source,
    })?;

    {
        let mut sec_stmt = tx
            .prepare(
                "INSERT INTO sections \
                 (note_path, section_id, section_path, heading_level, start_line, end_line, section_tokens) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            )
            .map_err(|source| IndexError::Sqlite {
                context: "prepare insert section",
                source,
            })?;
        for sec in &note.sections {
            sec_stmt
                .execute(params![
                    note.path,
                    sec.section_id,
                    sec.section_path,
                    sec.heading_level as i64,
                    sec.start_line as i64,
                    sec.end_line as i64,
                    sec.section_tokens as i64,
                ])
                .map_err(|source| IndexError::Sqlite {
                    context: "insert section row",
                    source,
                })?;
        }
    }

    {
        let mut chunk_stmt = tx
            .prepare(
                "INSERT INTO chunks \
                 (note_path, chunk_idx, section_id, section_path, start_line, end_line, \
                  section_tokens, is_whole_note, address, content_hash, chunk_hash, text_body, embedding) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
            )
            .map_err(|source| IndexError::Sqlite {
                context: "prepare insert chunk",
                source,
            })?;
        let mut fts_stmt = tx
            .prepare(
                "INSERT INTO chunks_fts (rowid, title, tags, aliases, section_path, text_body) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            )
            .map_err(|source| IndexError::Sqlite {
                context: "prepare insert chunks_fts",
                source,
            })?;

        for (chunk, vec_blob) in note.chunks.iter().zip(encoded_vectors.iter()) {
            chunk_stmt
                .execute(params![
                    note.path,
                    chunk.chunk_idx as i64,
                    chunk.section_id,
                    chunk.section_path,
                    chunk.start_line as i64,
                    chunk.end_line as i64,
                    chunk.section_tokens as i64,
                    i64::from(chunk.is_whole_note),
                    chunk.address,
                    chunk.content_hash,
                    chunk.chunk_hash,
                    chunk.text_body,
                    vec_blob.as_slice(),
                ])
                .map_err(|source| IndexError::Sqlite {
                    context: "insert chunk row",
                    source,
                })?;
            let chunk_id = tx.last_insert_rowid();
            fts_stmt
                .execute(params![
                    chunk_id,
                    note.title,
                    tags_joined,
                    aliases_joined,
                    chunk.section_path.as_deref().unwrap_or(""),
                    chunk.text_body,
                ])
                .map_err(|source| IndexError::Sqlite {
                    context: "insert chunks_fts row",
                    source,
                })?;
        }
    }

    {
        let mut link_stmt = tx
            .prepare(
                "INSERT INTO section_links \
                 (source_path, source_section_id, target_raw, target_note_path, \
                  target_section_hint, line_num, edge_kind) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            )
            .map_err(|source| IndexError::Sqlite {
                context: "prepare insert section_link",
                source,
            })?;
        for link in &note.links {
            link_stmt
                .execute(params![
                    note.path,
                    link.source_section_id,
                    link.target_raw,
                    link.target_note_path,
                    link.target_section_hint,
                    link.line_num as i64,
                    link.edge_kind,
                ])
                .map_err(|source| IndexError::Sqlite {
                    context: "insert section_link row",
                    source,
                })?;
        }
    }

    tx.commit().map_err(|source| IndexError::Sqlite {
        context: "commit upsert_note transaction",
        source,
    })?;
    Ok(())
}

/// Remove superseded `index-gen-<k>.sqlite` (plus `-wal`/`-shm`) whose newest
/// modification timestamp is older than `grace`. Caller must hold `index.lock`.
fn cleanup_stale_generations_locked(
    index_dir: &Path,
    active_gen: u64,
    grace: Duration,
) -> Result<usize, IndexError> {
    let now = SystemTime::now();
    let entries = fs::read_dir(index_dir).map_err(|source| IndexError::Io {
        context: "read index_dir for stale generation cleanup",
        path: index_dir.to_path_buf(),
        source,
    })?;

    let mut removed = 0usize;
    for entry in entries {
        let entry = entry.map_err(|source| IndexError::Io {
            context: "iterate index_dir for cleanup",
            path: index_dir.to_path_buf(),
            source,
        })?;
        let Some(name) = entry.file_name().to_str().map(str::to_string) else {
            continue;
        };
        let Some(gen_num) = parse_generation_filename(&name) else {
            continue;
        };
        if gen_num == active_gen {
            continue;
        }

        let db_path = index_dir.join(&name);
        let wal_path = PathBuf::from(format!("{}-wal", db_path.display()));
        let shm_path = PathBuf::from(format!("{}-shm", db_path.display()));

        // Determine the newest modification time across .sqlite, -wal, -shm.
        let mut newest = None;
        for candidate in [&db_path, &wal_path, &shm_path] {
            if let Ok(md) = fs::metadata(candidate)
                && let Ok(modified) = md.modified()
            {
                newest = Some(match newest {
                    Some(prev) if prev > modified => prev,
                    _ => modified,
                });
            }
        }

        let age = newest
            .and_then(|t| now.duration_since(t).ok())
            .unwrap_or(Duration::ZERO);
        if age < grace {
            continue;
        }

        for candidate in [&db_path, &wal_path, &shm_path] {
            if candidate.exists() {
                let _ = fs::remove_file(candidate);
            }
        }
        removed += 1;
    }

    Ok(removed)
}

fn ensure_private_dir(dir: &Path) -> Result<(), IndexError> {
    fs::create_dir_all(dir).map_err(|source| IndexError::Io {
        context: "create private directory",
        path: dir.to_path_buf(),
        source,
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700)).map_err(|source| {
            IndexError::Io {
                context: "chmod 0700 directory",
                path: dir.to_path_buf(),
                source,
            }
        })?;
    }
    Ok(())
}

fn set_private_file_perms(path: &Path) -> Result<(), IndexError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o600)).map_err(|source| {
            IndexError::Io {
                context: "chmod 0600 file",
                path: path.to_path_buf(),
                source,
            }
        })?;
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn unique_backup_target(backups_dir: &Path, stem: &str, ext: &str, ts: u64) -> PathBuf {
    let mut target = backups_dir.join(format!("{stem}-{ts}.{ext}"));
    let mut n = 1u32;
    while target.symlink_metadata().is_ok() {
        target = backups_dir.join(format!("{stem}-{ts}-{n}.{ext}"));
        n += 1;
    }
    target
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn sample_meta(dim: usize) -> IndexMeta {
        IndexMeta::v2(
            "/tmp/test-vault",
            "ort",
            "onnx-community/bge-small-en-v1.5-ONNX",
            "fp-bge-v1",
            dim,
            1,
            1,
        )
    }

    fn sample_note(path: &str, title: &str, body: &str, vec: Vec<f32>) -> NoteIndexInput {
        let hash = content_hash_sha256_12(body.as_bytes());
        let folder = path
            .split_once('/')
            .map(|(f, _)| f.to_string())
            .unwrap_or_default();
        NoteIndexInput {
            path: path.to_string(),
            title: title.to_string(),
            folder,
            tags: vec!["rust".to_string(), "search".to_string()],
            aliases: vec!["Search Plan".to_string()],
            content_hash: hash.clone(),
            note_tokens: 420,
            outline_sections: 2,
            mtime_ns: 1_700_000_000_000,
            size_bytes: body.len() as u64,
            indexed_at: 1_700_000_000,
            sections: vec![
                SectionIndexInput {
                    section_id: "1".to_string(),
                    section_path: "Overview".to_string(),
                    heading_level: 2,
                    start_line: 1,
                    end_line: 10,
                    section_tokens: 120,
                },
                SectionIndexInput {
                    section_id: "2".to_string(),
                    section_path: "Details".to_string(),
                    heading_level: 2,
                    start_line: 11,
                    end_line: 30,
                    section_tokens: 300,
                },
            ],
            chunks: vec![ChunkIndexInput {
                chunk_idx: 0,
                section_id: Some("2".to_string()),
                section_path: Some("Details".to_string()),
                start_line: 11,
                end_line: 30,
                section_tokens: 300,
                is_whole_note: false,
                address: format!("notes:{path}#2"),
                content_hash: hash,
                chunk_hash: blake3::hash(body.as_bytes()).to_hex().to_string(),
                text_body: body.to_string(),
                embedding: vec,
            }],
            links: vec![SectionLinkInput {
                source_section_id: "2".to_string(),
                target_raw: "[[Target Note#Section A]]".to_string(),
                target_note_path: Some("knowledge/Target Note.md".to_string()),
                target_section_hint: Some("Section A".to_string()),
                line_num: 15,
                edge_kind: "wiki_section".to_string(),
            }],
        }
    }

    #[cfg(unix)]
    #[test]
    fn enforces_0700_dir_and_0600_sqlite_file_modes() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = TempDir::new().unwrap();
        let idx_dir = tmp.path().join("indexes").join("vault-hash");
        let store = IndexStore::open(&idx_dir, &sample_meta(4)).unwrap();

        let dir_mode = fs::metadata(&idx_dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(dir_mode, 0o700, "index dir must be 0700");

        let db_mode = fs::metadata(store.db_path()).unwrap().permissions().mode() & 0o777;
        assert_eq!(db_mode, 0o600, "sqlite DB file must be 0600");

        let ptr_mode = fs::metadata(idx_dir.join(CURRENT_POINTER_FILE))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(ptr_mode, 0o600, "current pointer file must be 0600");
    }

    #[test]
    fn content_hash_is_12_char_lowercase_sha256_hex() {
        let hash = content_hash_sha256_12(b"hello world");
        assert_eq!(hash.len(), 12);
        assert!(hash.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
        // sha256("hello world") = b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9
        assert_eq!(hash, "b94d27b9934d");
    }

    #[test]
    fn f16_vector_round_trip_and_cosine_accuracy() {
        let v1 = vec![3.0f32, 4.0, 0.0, 0.0]; // normalized: [0.6, 0.8, 0, 0]
        let v2 = vec![4.0f32, 3.0, 0.0, 0.0]; // normalized: [0.8, 0.6, 0, 0] -> cos = 0.96
        let v3 = vec![0.0f32, 0.0, 1.0, 0.0]; // orthogonal -> cos = 0.0

        let b1 = encode_f16_normalized(&v1).unwrap();
        let b2 = encode_f16_normalized(&v2).unwrap();
        let b3 = encode_f16_normalized(&v3).unwrap();
        assert_eq!(b1.len(), 8);

        let d1 = decode_f16_to_f32(&b1, 4).unwrap();
        let d2 = decode_f16_to_f32(&b2, 4).unwrap();
        let d3 = decode_f16_to_f32(&b3, 4).unwrap();

        let self_cos = dot_product(&d1, &d1);
        assert!((self_cos - 1.0).abs() < 1e-2, "self cosine={self_cos}");

        let cross_cos = dot_product(&d1, &d2);
        assert!((cross_cos - 0.96).abs() < 1e-2, "cross cosine={cross_cos}");

        let ortho_cos = dot_product(&d1, &d3);
        assert!(ortho_cos.abs() < 1e-6, "ortho cosine={ortho_cos}");

        // Reject zero or NaN vectors.
        assert!(encode_f16_normalized(&[0.0, 0.0]).is_err());
        assert!(encode_f16_normalized(&[1.0, f32::NAN]).is_err());
    }

    #[test]
    fn incremental_upsert_and_delete_cascade_across_all_tables() {
        let tmp = TempDir::new().unwrap();
        let mut store = IndexStore::open(tmp.path(), &sample_meta(4)).unwrap();

        let note1 = sample_note(
            "plans/search.md",
            "Unified Search",
            "Implementing personalized_pagerank and C++ parser in search.rs",
            vec![1.0, 0.0, 0.0, 0.0],
        );
        store.upsert_note(&note1).unwrap();

        assert_eq!(store.list_note_stats().unwrap().len(), 1);
        assert_eq!(store.list_sections().unwrap().len(), 2);
        assert_eq!(store.list_section_links().unwrap().len(), 1);
        assert_eq!(store.load_chunk_vector_matrix().unwrap().chunks.len(), 1);

        // FTS5 finds the inserted note.
        let hits = store
            .search_fts("personalized_pagerank", FtsQueryMode::Search, &[], None, 10)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].address, "notes:plans/search.md#2");
        assert!(hits[0].bm25_raw < 0.0);
        assert!(hits[0].bm25_norm > 0.0 && hits[0].bm25_norm < 1.0);

        // Incremental upsert replaces old text in chunks_fts (no stale ghost hits).
        let note1_updated = sample_note(
            "plans/search.md",
            "Unified Search",
            "Switched completely to quantum_entanglement_index",
            vec![0.0, 1.0, 0.0, 0.0],
        );
        store.upsert_note(&note1_updated).unwrap();

        assert!(
            store
                .search_fts("personalized_pagerank", FtsQueryMode::Search, &[], None, 10)
                .unwrap()
                .is_empty(),
            "old FTS5 content must be removed on upsert"
        );
        assert_eq!(
            store
                .search_fts("quantum_entanglement_index", FtsQueryMode::Search, &[], None, 10)
                .unwrap()
                .len(),
            1
        );

        // Delete cascades across notes, sections, chunks, chunks_fts, and section_links.
        assert!(store.delete_note("plans/search.md").unwrap());
        assert!(!store.delete_note("plans/search.md").unwrap());
        assert!(store.list_note_stats().unwrap().is_empty());
        assert!(store.list_sections().unwrap().is_empty());
        assert!(store.list_section_links().unwrap().is_empty());
        assert!(store.load_chunk_vector_matrix().unwrap().chunks.is_empty());
        assert!(
            store
                .search_fts("quantum_entanglement_index", FtsQueryMode::Search, &[], None, 10)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn fts5_adversarial_queries_and_and_vs_or_modes_against_real_sqlite() {
        let tmp = TempDir::new().unwrap();
        let mut store = IndexStore::open(tmp.path(), &sample_meta(4)).unwrap();

        store
            .upsert_note(&sample_note(
                "knowledge/cpp.md",
                "C++ and Foo Bar",
                "Notes about C++ templates, foo:bar routing, a-b testing, and exact phrase matching.",
                vec![1.0, 0.0, 0.0, 0.0],
            ))
            .unwrap();
        store
            .upsert_note(&sample_note(
                "archive/old.md",
                "Old Archived Note",
                "Contains foo:bar in archive folder.",
                vec![0.0, 1.0, 0.0, 0.0],
            ))
            .unwrap();

        // Adversarial inputs never error against real SQLite FTS5.
        for adversarial in [
            "C++",
            "\"exact phrase\"",
            "foo:bar",
            "a-b",
            "OR",
            "AND NOT NEAR *",
            "(unbalanced",
            "\"unclosed quote",
            "",
            "+++---:::",
        ] {
            let res = store.search_fts(adversarial, FtsQueryMode::Search, &[], None, 10);
            assert!(
                res.is_ok(),
                "adversarial query {adversarial:?} must not fail FTS5: {res:?}"
            );
        }

        // Exact phrase + punctuation identifiers actually match expected doc.
        let hits = store
            .search_fts("foo:bar", FtsQueryMode::Search, &["archive/"], None, 10)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].note_path, "knowledge/cpp.md");

        // Plan AC-5 real-SQLite FTS5 assertions: "vault", "search.rs", "com.webdesserts.notes-sync".
        store
            .upsert_note(&sample_note(
                "knowledge/ac5.md",
                "AC5 Identifiers",
                "Stored in the vault. See crates/notes-sync/src/tools/search.rs and com.webdesserts.notes-sync.",
                vec![0.0, 0.0, 1.0, 0.0],
            ))
            .unwrap();
        for query in ["vault", "search.rs", "com.webdesserts.notes-sync"] {
            let ac5_hits = store
                .search_fts(query, FtsQueryMode::Search, &["archive/"], None, 10)
                .unwrap();
            assert_eq!(
                ac5_hits.len(),
                1,
                "expected AC-5 query {query:?} to match knowledge/ac5.md"
            );
            assert_eq!(ac5_hits[0].note_path, "knowledge/ac5.md");
        }

        // Search (AND) mode requires all clauses: adding nonexistent term returns 0.
        let and_miss = store
            .search_fts(
                "foo:bar nonexistent_xyz_token",
                FtsQueryMode::Search,
                &["archive/"],
                None,
                10,
            )
            .unwrap();
        assert!(and_miss.is_empty());

        // Recommend (OR) mode returns the match even when other terms are absent.
        let or_hit = store
            .search_fts(
                "We were looking at foo:bar and nonexistent_xyz_token earlier",
                FtsQueryMode::Recommend,
                &["archive/"],
                None,
                10,
            )
            .unwrap();
        assert_eq!(or_hit.len(), 1);
        assert_eq!(or_hit[0].note_path, "knowledge/cpp.md");
    }

    #[test]
    fn schema_mismatch_and_wal_generation_swap_with_grace_window_cleanup() {
        let tmp = TempDir::new().unwrap();
        let meta_v1 = sample_meta(4);
        let mut store = IndexStore::open(tmp.path(), &meta_v1).unwrap();
        assert_eq!(store.generation(), 1);

        store
            .upsert_note(&sample_note(
                "knowledge/a.md",
                "Note A",
                "Generation one content",
                vec![1.0, 0.0, 0.0, 0.0],
            ))
            .unwrap();
        let gen1_path = store.db_path().to_path_buf();

        // Explicit background staging generation swap while gen 1 is active.
        let mut staging = store.begin_rebuild_generation(&meta_v1).unwrap();
        assert_eq!(staging.generation(), 2);
        staging
            .upsert_note(&sample_note(
                "knowledge/b.md",
                "Note B",
                "Generation two content",
                vec![0.0, 1.0, 0.0, 0.0],
            ))
            .unwrap();

        // Commit with a long grace window: gen 1 stays intact for active concurrent readers.
        let new_gen = store
            .commit_generation(staging, Duration::from_secs(300))
            .unwrap();
        assert_eq!(new_gen, 2);
        assert!(gen1_path.exists(), "gen 1 must remain within grace window");
        assert_eq!(
            store
                .search_fts("Generation two", FtsQueryMode::Search, &[], None, 10)
                .unwrap()
                .len(),
            1
        );

        // Once outside grace window (Duration::ZERO), cleanup removes gen 1 safely.
        let removed = store.cleanup_stale_generations(Duration::ZERO).unwrap();
        assert_eq!(removed, 1);
        assert!(!gen1_path.exists(), "gen 1 should be swept after grace window");

        // Re-opening with a different model/dim automatically bumps to generation 3.
        let meta_new_model = IndexMeta::v2(
            "/tmp/test-vault",
            "ort",
            "different-model",
            "fp-v2",
            8,
            1,
            1,
        );
        let store_reopened = IndexStore::open(tmp.path(), &meta_new_model).unwrap();
        assert_eq!(store_reopened.generation(), 3);
        assert_eq!(store_reopened.meta().dim, 8);
    }

    #[test]
    fn archives_legacy_json_cache_via_rename_without_deleting() {
        let tmp = TempDir::new().unwrap();
        let vault = tmp.path().join("vault");
        let obsidian = vault.join(".obsidian");
        fs::create_dir_all(&obsidian).unwrap();

        let legacy_file = obsidian.join("memory-embedding-cache-v1.json");
        let payload = r#"{"format_version":1,"entries":{}}"#;
        fs::write(&legacy_file, payload).unwrap();

        let backups_dir = tmp.path().join("state").join("backups");
        let archived = archive_legacy_json_cache(&vault, &backups_dir).unwrap();
        assert_eq!(archived.len(), 1);
        assert!(!legacy_file.exists(), "original path should be moved");
        assert!(archived[0].exists(), "backup file must exist");
        assert_eq!(fs::read_to_string(&archived[0]).unwrap(), payload);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir_mode = fs::metadata(&backups_dir).unwrap().permissions().mode() & 0o777;
            assert_eq!(dir_mode, 0o700);
            let file_mode = fs::metadata(&archived[0]).unwrap().permissions().mode() & 0o777;
            assert_eq!(file_mode, 0o600);
        }

        // Calling again is a clean no-op.
        assert!(archive_legacy_json_cache(&vault, &backups_dir).unwrap().is_empty());
    }

    #[test]
    fn open_propagates_busy_error_without_overwriting_current() {
        let tmp = TempDir::new().unwrap();
        let meta = sample_meta(4);
        let mut store = IndexStore::open(tmp.path(), &meta).unwrap();
        assert_eq!(store.generation(), 1);

        // Verify busy_timeout is configured to 5000ms on normal open.
        let timeout: i64 = store
            .conn
            .query_row("PRAGMA busy_timeout;", [], |row| row.get(0))
            .unwrap();
        assert_eq!(timeout, i64::from(DEFAULT_SQLITE_BUSY_TIMEOUT_MS));

        store
            .upsert_note(&sample_note(
                "knowledge/keep.md",
                "Keep Me",
                "Important note that must survive SQLITE_BUSY",
                vec![1.0, 0.0, 0.0, 0.0],
            ))
            .unwrap();
        let db_path = store.db_path().to_path_buf();
        drop(store);

        // Hold an exclusive SQLite lock on generation 1 so a concurrent open hits SQLITE_BUSY.
        let locker = Connection::open(&db_path).unwrap();
        locker
            .execute_batch("PRAGMA locking_mode = EXCLUSIVE; BEGIN EXCLUSIVE;")
            .unwrap();

        let err = match IndexStore::open_with_grace_and_timeout(
            tmp.path(),
            &meta,
            DEFAULT_STALE_GEN_GRACE,
            50,
        ) {
            Ok(_) => panic!("open must fail with SQLITE_BUSY while DB is exclusively locked"),
            Err(err) => err,
        };
        assert!(
            matches!(
                err,
                IndexError::Sqlite {
                    source: rusqlite::Error::SqliteFailure(ffi_err, _),
                    ..
                } if matches!(
                    ffi_err.code,
                    rusqlite::ErrorCode::DatabaseBusy | rusqlite::ErrorCode::DatabaseLocked
                )
            ),
            "expected SQLITE_BUSY/LOCKED, got: {err:?}"
        );

        // `current` must remain untouched at generation 1, with no empty gen 2 created.
        assert_eq!(
            read_current_pointer(tmp.path()).unwrap(),
            Some((1, "index-gen-1.sqlite".to_string()))
        );
        assert!(!tmp.path().join("index-gen-2.sqlite").exists());

        // Releasing the lock allows normal open and preserves the existing data.
        locker.execute_batch("ROLLBACK;").unwrap();
        drop(locker);

        let reopened = IndexStore::open(tmp.path(), &meta).unwrap();
        assert_eq!(reopened.generation(), 1);
        assert_eq!(reopened.list_note_stats().unwrap().len(), 1);
        drop(reopened);

        // Genuine SQLite corruption DOES rebuild cleanly into generation 2.
        fs::write(&db_path, b"not a valid sqlite database file").unwrap();
        let rebuilt = IndexStore::open(tmp.path(), &meta).unwrap();
        assert_eq!(rebuilt.generation(), 2);
    }

    #[test]
    fn search_fts_normalizes_excluded_prefixes_and_path_prefix_segment_boundaries() {
        let tmp = TempDir::new().unwrap();
        let mut store = IndexStore::open(tmp.path(), &sample_meta(4)).unwrap();

        for path in [
            "Private/secret.md",
            "Archive/old.md",
            "private-notes/allowed.md",
            "plans/a.md",
            "Plans/b.md",
            "plans-old/a.md",
        ] {
            store
                .upsert_note(&sample_note(
                    path,
                    "Shared Title",
                    "Contains common_search_token for filtering verification.",
                    vec![1.0, 0.0, 0.0, 0.0],
                ))
                .unwrap();
        }

        // Case-insensitive + segment-boundary exclusion; empty prefix is ignored.
        let hits = store
            .search_fts(
                "common_search_token",
                FtsQueryMode::Search,
                &["private/", "archive/", ""],
                None,
                20,
            )
            .unwrap();
        let paths: Vec<&str> = hits.iter().map(|h| h.note_path.as_str()).collect();
        assert!(
            !paths.contains(&"Private/secret.md"),
            "Private/secret.md must be excluded: {paths:?}"
        );
        assert!(
            !paths.contains(&"Archive/old.md"),
            "Archive/old.md must be excluded: {paths:?}"
        );
        assert!(
            paths.contains(&"private-notes/allowed.md"),
            "sibling folder private-notes/ must NOT be excluded: {paths:?}"
        );

        // Excluded prefix without trailing slash or with leading `./` still enforces segment boundary.
        let hits_no_slash = store
            .search_fts(
                "common_search_token",
                FtsQueryMode::Search,
                &["private", "./archive"],
                None,
                20,
            )
            .unwrap();
        let paths_no_slash: Vec<&str> = hits_no_slash.iter().map(|h| h.note_path.as_str()).collect();
        assert!(!paths_no_slash.contains(&"Private/secret.md"));
        assert!(!paths_no_slash.contains(&"Archive/old.md"));
        assert!(paths_no_slash.contains(&"private-notes/allowed.md"));

        // `path_prefix = Some("plans")` matches `plans/a.md` and `Plans/b.md`, NOT `plans-old/a.md`.
        let plan_hits = store
            .search_fts(
                "common_search_token",
                FtsQueryMode::Search,
                &["private/", "archive/"],
                Some("plans"),
                20,
            )
            .unwrap();
        let plan_paths: Vec<&str> = plan_hits.iter().map(|h| h.note_path.as_str()).collect();
        assert_eq!(plan_paths, vec!["Plans/b.md", "plans/a.md"]);
    }

    #[test]
    fn commit_generation_rejects_stale_or_missing_staging() {
        let tmp = TempDir::new().unwrap();
        let meta = sample_meta(4);
        let mut store = IndexStore::open(tmp.path(), &meta).unwrap();
        assert_eq!(store.generation(), 1);

        let staging_gen2 = store.begin_rebuild_generation(&meta).unwrap();
        assert_eq!(staging_gen2.generation(), 2);
        let staging_gen3 = store.begin_rebuild_generation(&meta).unwrap();
        assert_eq!(staging_gen3.generation(), 3);

        // Commit gen 3 first.
        assert_eq!(
            store
                .commit_generation(staging_gen3, Duration::from_secs(300))
                .unwrap(),
            3
        );

        // Attempting to commit stale gen 2 must fail and leave current at gen 3.
        let err = store
            .commit_generation(staging_gen2, Duration::from_secs(300))
            .unwrap_err();
        assert!(matches!(err, IndexError::InvalidMeta { .. }));
        assert_eq!(
            read_current_pointer(tmp.path()).unwrap(),
            Some((3, "index-gen-3.sqlite".to_string()))
        );

        // Missing staging DB file must also fail cleanly.
        let staging_gen4 = store.begin_rebuild_generation(&meta).unwrap();
        fs::remove_file(staging_gen4.db_path()).unwrap();
        let err = store
            .commit_generation(staging_gen4, Duration::from_secs(300))
            .unwrap_err();
        assert!(matches!(
            err,
            IndexError::Io { source, .. } if source.kind() == std::io::ErrorKind::NotFound
        ));
    }

    #[test]
    fn decode_f16_rejects_zero_dim_overflow_and_non_finite_values() {
        assert!(matches!(
            decode_f16_to_f32(&[], 0),
            Err(IndexError::InvalidVector { .. })
        ));
        assert!(matches!(
            decode_f16_to_f32(&[], usize::MAX),
            Err(IndexError::InvalidVector { .. })
        ));

        for bad in [f16::NAN, f16::INFINITY, f16::NEG_INFINITY] {
            let mut blob = Vec::new();
            blob.extend_from_slice(&f16::from_f32(1.0).to_le_bytes());
            blob.extend_from_slice(&bad.to_le_bytes());
            assert!(
                matches!(
                    decode_f16_to_f32(&blob, 2),
                    Err(IndexError::InvalidVector { .. })
                ),
                "expected InvalidVector for {bad:?}"
            );
        }
    }

    #[test]
    fn parse_generation_filename_requires_ascii_digits_and_meta_validates_vector_dtype() {
        assert_eq!(parse_generation_filename("index-gen-42.sqlite"), Some(42));
        assert_eq!(parse_generation_filename("index-gen-+1.sqlite"), None);
        assert_eq!(parse_generation_filename("index-gen-.sqlite"), None);
        assert_eq!(parse_generation_filename("index-gen-1a.sqlite"), None);

        let tmp = TempDir::new().unwrap();
        let meta = sample_meta(4);
        let store = IndexStore::open(tmp.path(), &meta).unwrap();
        store
            .conn
            .execute(
                "UPDATE meta SET value = 'f32' WHERE key = 'vector_dtype'",
                [],
            )
            .unwrap();
        assert!(matches!(
            read_meta(&store.conn),
            Err(IndexError::InvalidMeta { .. })
        ));
        drop(store);

        // Re-opening rebuilds cleanly into generation 2 with f16 dtype.
        let rebuilt = IndexStore::open(tmp.path(), &meta).unwrap();
        assert_eq!(rebuilt.generation(), 2);
    }

    #[test]
    fn copy_archive_cross_device_preserves_content_perms_and_removes_source() {
        let tmp = TempDir::new().unwrap();
        let src = tmp.path().join("legacy.json");
        let backups_dir = tmp.path().join("backups");
        ensure_private_dir(&backups_dir).unwrap();
        let target = backups_dir.join("legacy-123.json");

        let payload = r#"{"ok":true}"#;
        fs::write(&src, payload).unwrap();

        copy_archive_cross_device(&src, &backups_dir, &target).unwrap();
        assert!(!src.exists(), "source must be removed after backup persists");
        assert_eq!(fs::read_to_string(&target).unwrap(), payload);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&target).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
    }

    #[test]
    fn worker_ownership_lock_detects_contention_and_releases_on_drop() {
        let tmp = TempDir::new().unwrap();
        let lock1 = WorkerOwnershipLock::try_acquire(tmp.path())
            .unwrap()
            .expect("first try_acquire must succeed");

        let second = WorkerOwnershipLock::try_acquire(tmp.path()).unwrap();
        assert!(
            second.is_none(),
            "second try_acquire must return None while first lock is held"
        );

        drop(lock1);

        let lock3 = WorkerOwnershipLock::try_acquire(tmp.path())
            .unwrap()
            .expect("try_acquire must succeed after first lock is dropped");
        drop(lock3);
    }

    #[test]
    fn try_reopen_current_degrades_gracefully_when_pointer_missing() {
        let tmp = TempDir::new().unwrap();
        let meta = sample_meta(4);
        let store = IndexStore::open(tmp.path(), &meta).unwrap();

        // Remove `current` pointer (simulating transient/missing pointer)
        fs::remove_file(tmp.path().join(CURRENT_POINTER_FILE)).unwrap();

        assert!(
            store.try_reopen_current().unwrap().is_none(),
            "missing current pointer must degrade gracefully to Ok(None)"
        );
    }
}
