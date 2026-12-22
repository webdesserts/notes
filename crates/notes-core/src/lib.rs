//! Note-editing core: heading-path section addressing and content-hash-guarded
//! storage. Extracted from the `notes-sync` MCP server crate so the same
//! outline/section-resolve/hash-verify mechanism can be shared by any
//! note-editing consumer (the MCP server today; a harness's native
//! hash-guarded read/write tools are the intended second consumer).
//!
//! This crate is a lift-out of the MCP server's `sections/` and `storage/`
//! modules, unmodified in behavior. It has no dependency on any MCP
//! protocol type, vault-path resolution, or graph/embedding state - see
//! `sections`'s and `storage`'s own module docs for the addressing grammar
//! and the read-first-write (optimistic locking) contract.
//!
//! It also holds the pure note helpers shared by the workspace: YAML
//! `frontmatter`, `note_ref` path/reference normalization and `wiki_links`
//! parsing, plus `runtime` (tracing setup, `~` expansion and the shutdown
//! signal) used by the `notes`, `sync-daemon` and desktop binaries.

pub mod chunker;
pub mod frontmatter;
pub mod note_ref;
pub mod replace;
pub mod runtime;
pub mod sections;
pub mod storage;
pub mod wiki_links;

pub use chunker::{
    ChunkConfig, ChunkingOutput, DEFAULT_MAX_CHUNK_TOKENS, DEFAULT_OVERLAP_TOKENS,
    MAX_SECTION_ADDRESS_TOKENS, NoteChunk, SINGLE_SECTION_MAX_TOKENS, WHOLE_NOTE_MAX_TOKENS,
    chunk_note, estimate_tokens,
};
pub use replace::{RejectedEdit, ReplacementEdit, ReplacementError, apply_replacements};
pub use sections::autonomy_outline::{AutonomyOutline, AutonomySection, autonomy_outline};
pub use sections::create::{ResolvedSectionCreate, SectionCreateError, create_section};
pub use sections::outline::{Outline, Section, SectionKind, build_outline, extract_section};
pub use sections::path::{SectionResolveError, resolve_section};
pub use sections::write::{
    ResolvedSectionWrite, SectionWriteError, resolve_section_for_edit, resolve_section_for_write,
    splice_section,
};
pub use storage::{ContentHash, FileStorage, NoteMetadata, Storage, StorageError, WriteResult};
pub use wiki_links::{LocatedWikiLink, parse_wiki_links_with_lines};
