//! Deterministic section-aware Markdown chunker built on
//! [`crate::sections::autonomy_outline`].
//!
//! Splits a Markdown note into embeddable chunks while computing exact,
//! deterministic, Nushell-safe Autonomy load addresses:
//!
//! - **Whole-note collapse:** When `note_tokens <= 300`, or when a note has a
//!   single heading (`heading_count == 1`), `note_tokens <= 2_000`, and no
//!   `>800`-token preamble (`!has_long_preamble`), all chunks carry
//!   `is_whole_note: true`, `section_id: None`, and bare `"notes:<path>"`.
//! - **Regular section:** When `section_tokens <= 4_000` (and
//!   `!has_long_preamble`), chunks carry `is_whole_note: false`,
//!   `section_id: Some(sec.id)` (e.g. `"1"`, `"2.1"`, `"preamble"`), and
//!   `"notes:<path>#<id>"`. Sections exceeding the embedding chunk window are
//!   split into overlapping sub-chunks that all map back to the same owning
//!   `section_id` and `address`, each carrying its exact 1-based line span.
//! - **Line-range fallback:** When a leaf section exceeds `4_000` tokens, a
//!   headingless note exceeds `300` tokens (`heading_count == 0 && note_tokens > 300`),
//!   or the file has a `>800`-token preamble (`has_long_preamble`), chunks
//!   carry `is_whole_note: false`, `section_id: None`, and
//!   `"notes:<path>#L<start_line>..<end_line>"`.

use serde::{Deserialize, Serialize};

use crate::sections::autonomy_outline::{
    AutonomyOutline, BYTES_PER_TOKEN, autonomy_outline,
};

/// Notes at or below this token count always collapse to whole-note addressing.
pub const WHOLE_NOTE_MAX_TOKENS: usize = 300;

/// Single-heading notes (without a long preamble) at or below this token count
/// collapse to whole-note addressing, matching Autonomy's `LOAD_BUDGET_TOKENS`.
pub const SINGLE_SECTION_MAX_TOKENS: usize = 2_000;

/// Sections exceeding this token count fall back to `#L<start>..<end>` line
/// spans so `ctx load` does not dump an unbounded leaf section into context.
pub const MAX_SECTION_ADDRESS_TOKENS: usize = 4_000;

/// Default maximum estimated tokens per emitted chunk (including breadcrumb),
/// sized for 512-token embedding models such as `bge-small-en-v1.5`.
pub const DEFAULT_MAX_CHUNK_TOKENS: usize = 420;

/// Default overlap in estimated tokens between consecutive sub-chunks.
pub const DEFAULT_OVERLAP_TOKENS: usize = 64;

/// Configuration for [`chunk_note`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkConfig {
    /// Maximum estimated tokens per chunk (including the prepended breadcrumb).
    pub max_chunk_tokens: usize,
    /// Target overlap in estimated tokens between consecutive sub-chunks.
    pub overlap_tokens: usize,
}

impl Default for ChunkConfig {
    fn default() -> Self {
        Self {
            max_chunk_tokens: DEFAULT_MAX_CHUNK_TOKENS,
            overlap_tokens: DEFAULT_OVERLAP_TOKENS,
        }
    }
}

/// A single embeddable chunk emitted by [`chunk_note`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NoteChunk {
    /// Zero-based sequential index of this chunk within the note.
    pub chunk_index: usize,
    /// Autonomy tree section ID (`"1"`, `"2.1"`, `"preamble"`), or `None` for
    /// whole-note and `#L<start>..<end>` line-range fallback chunks.
    pub section_id: Option<String>,
    /// Heading ancestor chain (e.g. `["Architecture", "Two-Tier PPR"]`), or
    /// empty for whole-note and flat headingless chunks.
    pub section_path: Vec<String>,
    /// Estimated token count of the owning section (or whole note when
    /// `is_whole_note` is `true`).
    pub section_tokens: usize,
    /// `true` when the note collapsed to bare whole-note addressing
    /// (`"notes:<path>"`).
    pub is_whole_note: bool,
    /// Exact, deterministic, Nushell-safe loadable address:
    /// - `"notes:<path>"` when `is_whole_note == true`
    /// - `"notes:<path>#<section_id>"` for normal sections
    /// - `"notes:<path>#L<start_line>..<end_line>"` for oversized, unheaded,
    ///   or long-preamble fallback chunks
    pub address: String,
    /// 1-based inclusive start line of this chunk (matching `content.split('\n')`).
    pub start_line: usize,
    /// 1-based inclusive end line of this chunk (matching `content.split('\n')`).
    pub end_line: usize,
    /// Embeddable chunk text with prepended `# Title > H1 > H2` breadcrumb.
    pub text: String,
    /// Estimated token count of [`Self::text`].
    pub text_tokens: usize,
}

impl NoteChunk {
    /// Human-readable heading breadcrumb joined by `" > "`, or `None` when
    /// [`Self::section_path`] is empty.
    pub fn section_path_display(&self) -> Option<String> {
        if self.section_path.is_empty() {
            None
        } else {
            Some(self.section_path.join(" > "))
        }
    }
}

/// Complete chunking result for a single Markdown note.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkingOutput {
    /// Autonomy-aligned outline computed from the note content.
    pub outline: AutonomyOutline,
    /// `true` if the note collapsed to whole-note addressing.
    pub is_whole_note: bool,
    /// Deterministic ordered list of chunks for this note.
    pub chunks: Vec<NoteChunk>,
}

/// Estimate token count using the same `ceil(utf8_bytes / 4)` formula as
/// [`autonomy_outline`] and Autonomy's `groups.ts`.
pub fn estimate_tokens(text: &str) -> usize {
    text.len().div_ceil(BYTES_PER_TOKEN)
}

/// Chunk a Markdown note deterministically into section-aware embeddable
/// chunks with Autonomy-compatible load addresses.
///
/// - `note_path`: vault-relative POSIX path (e.g. `"plans/foo.md"` or
///   `"episodes/Queue #7 & #8.md"`). Any leading `'/'` is trimmed.
/// - `note_title`: optional display title (e.g. from YAML frontmatter); falls
///   back to the file stem of `note_path`.
/// - `content`: full Markdown source of the note.
/// - `config`: chunk window and overlap settings.
pub fn chunk_note(
    note_path: &str,
    note_title: Option<&str>,
    content: &str,
    config: &ChunkConfig,
) -> ChunkingOutput {
    let rel_path = note_path.trim_start_matches('/');
    let title = resolve_title(rel_path, note_title);
    let outline = autonomy_outline(content);

    if content.trim().is_empty() {
        return ChunkingOutput {
            outline,
            is_whole_note: true,
            chunks: Vec::new(),
        };
    }

    let lines: Vec<&str> = content
        .split('\n')
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
        .collect();

    let max_chunk_tokens = config
        .max_chunk_tokens
        .clamp(1, MAX_SECTION_ADDRESS_TOKENS);
    let overlap_tokens = config
        .overlap_tokens
        .min(max_chunk_tokens.saturating_sub(1));

    // Rule 1: Tiny notes (`<= 300` tokens) always collapse to whole-note.
    // Rule 2: Unheaded notes `> 300` tokens fall back to `#L<start>..<end>`.
    // Rule 3: Single-heading notes `<= 2,000` tokens (without a `>800`-tok
    // preamble) collapse to whole-note.
    let is_whole_note = outline.note_tokens <= WHOLE_NOTE_MAX_TOKENS
        || (outline.heading_count == 1
            && outline.note_tokens <= SINGLE_SECTION_MAX_TOKENS
            && !outline.has_long_preamble);

    let mut chunks = Vec::new();

    if is_whole_note {
        let breadcrumb = build_breadcrumb(&title, &[]);
        let address = format!("notes:{rel_path}");
        let slices = split_line_range(
            &lines,
            1,
            outline.total_lines,
            &breadcrumb,
            max_chunk_tokens,
            overlap_tokens,
        );
        for slice in slices {
            let text = apply_breadcrumb(&breadcrumb, &slice.body);
            let text_tokens = estimate_tokens(&text);
            chunks.push(NoteChunk {
                chunk_index: chunks.len(),
                section_id: None,
                section_path: Vec::new(),
                section_tokens: outline.note_tokens,
                is_whole_note: true,
                address: address.clone(),
                start_line: slice.start_line,
                end_line: slice.end_line,
                text,
                text_tokens,
            });
        }
        return ChunkingOutput {
            outline,
            is_whole_note: true,
            chunks,
        };
    }

    // Flat headingless note > 300 tokens -> `#L<start>..<end>` fallback.
    if outline.heading_count == 0 {
        let breadcrumb = build_breadcrumb(&title, &[]);
        let slices = split_line_range(
            &lines,
            1,
            outline.total_lines,
            &breadcrumb,
            max_chunk_tokens,
            overlap_tokens,
        );
        for slice in slices {
            let text = apply_breadcrumb(&breadcrumb, &slice.body);
            let text_tokens = estimate_tokens(&text);
            let address = format!(
                "notes:{rel_path}#L{}..{}",
                slice.start_line, slice.end_line
            );
            chunks.push(NoteChunk {
                chunk_index: chunks.len(),
                section_id: None,
                section_path: Vec::new(),
                section_tokens: outline.note_tokens,
                is_whole_note: false,
                address,
                start_line: slice.start_line,
                end_line: slice.end_line,
                text,
                text_tokens,
            });
        }
        return ChunkingOutput {
            outline,
            is_whole_note: false,
            chunks,
        };
    }

    // Multi-section note (or single-heading > 2,000 tok / long-preamble note).
    for sec in &outline.sections {
        if is_range_blank(&lines, sec.start_line, sec.end_line) {
            continue;
        }

        let breadcrumb = build_breadcrumb(&title, &sec.heading_path);
        let slices = split_line_range(
            &lines,
            sec.start_line,
            sec.end_line,
            &breadcrumb,
            max_chunk_tokens,
            overlap_tokens,
        );

        // Emit `#L<start>..<end>` when the section exceeds 4,000 tokens OR
        // when the file has a `>800`-token preamble (which shifts all root IDs
        // by `+G` in Autonomy's Tree-sitter `paragraphGroups`).
        let use_line_fallback =
            sec.estimated_tokens > MAX_SECTION_ADDRESS_TOKENS || outline.has_long_preamble;

        for slice in slices {
            let text = apply_breadcrumb(&breadcrumb, &slice.body);
            let text_tokens = estimate_tokens(&text);
            let (section_id, address) = if use_line_fallback {
                (
                    None,
                    format!(
                        "notes:{rel_path}#L{}..{}",
                        slice.start_line, slice.end_line
                    ),
                )
            } else {
                (
                    Some(sec.id.clone()),
                    format!("notes:{rel_path}#{}", sec.id),
                )
            };

            chunks.push(NoteChunk {
                chunk_index: chunks.len(),
                section_id,
                section_path: sec.heading_path.clone(),
                section_tokens: sec.estimated_tokens,
                is_whole_note: false,
                address,
                start_line: slice.start_line,
                end_line: slice.end_line,
                text,
                text_tokens,
            });
        }
    }

    ChunkingOutput {
        outline,
        is_whole_note: false,
        chunks,
    }
}

fn resolve_title(rel_path: &str, note_title: Option<&str>) -> String {
    if let Some(t) = note_title.map(str::trim).filter(|t| !t.is_empty()) {
        return t.to_string();
    }
    let file_name = rel_path.rsplit('/').next().unwrap_or(rel_path);
    file_name
        .strip_suffix(".md")
        .or_else(|| file_name.strip_suffix(".MD"))
        .unwrap_or(file_name)
        .to_string()
}

fn build_breadcrumb(title: &str, heading_path: &[String]) -> String {
    match (title.is_empty(), heading_path.is_empty()) {
        (true, true) => String::new(),
        (false, true) => format!("# {title}"),
        (true, false) => format!("# {}", heading_path.join(" > ")),
        (false, false) => {
            if heading_path[0].eq_ignore_ascii_case(title) {
                format!("# {}", heading_path.join(" > "))
            } else {
                format!("# {title} > {}", heading_path.join(" > "))
            }
        }
    }
}

fn apply_breadcrumb(breadcrumb: &str, body: &str) -> String {
    if breadcrumb.is_empty() {
        body.to_string()
    } else if body.is_empty() {
        breadcrumb.to_string()
    } else {
        format!("{breadcrumb}\n{body}")
    }
}

fn is_range_blank(lines: &[&str], start_line: usize, end_line: usize) -> bool {
    if start_line == 0 || end_line < start_line || end_line > lines.len() {
        return true;
    }
    lines[(start_line - 1)..end_line]
        .iter()
        .all(|l| l.trim().is_empty())
}

struct ChunkSlice {
    start_line: usize,
    end_line: usize,
    body: String,
}

/// Split 1-based inclusive line range `start_line..=end_line` into chunks whose
/// `breadcrumb + "\n" + body` fits within `max_chunk_tokens`, with `overlap_tokens`
/// of line-level overlap between consecutive chunks.
fn split_line_range(
    lines: &[&str],
    start_line: usize,
    end_line: usize,
    breadcrumb: &str,
    max_chunk_tokens: usize,
    overlap_tokens: usize,
) -> Vec<ChunkSlice> {
    if start_line == 0 || end_line < start_line || end_line > lines.len() {
        return Vec::new();
    }

    let max_bytes = max_chunk_tokens * BYTES_PER_TOKEN;
    let prefix_bytes = if breadcrumb.is_empty() {
        0
    } else {
        breadcrumb.len() + 1 // +1 for '\n'
    };
    // Ensure a positive body budget even if the breadcrumb is very long.
    let body_budget = max_bytes
        .saturating_sub(prefix_bytes)
        .max(max_bytes / 2)
        .max(BYTES_PER_TOKEN);
    let overlap_bytes = (overlap_tokens * BYTES_PER_TOKEN).min(body_budget.saturating_sub(1));

    // Fast path: entire range fits in a single chunk.
    if range_byte_len(lines, start_line, end_line) <= body_budget {
        return vec![ChunkSlice {
            start_line,
            end_line,
            body: join_lines(lines, start_line, end_line),
        }];
    }

    let mut out = Vec::new();
    let mut cur = start_line;
    let mut prev_chunk_end = 0usize;

    while cur <= end_line {
        let cur_line = lines[cur - 1];

        // Single giant line exceeding the body budget: split on UTF-8 char
        // boundaries (preferring whitespace), keeping `cur..=cur` attribution.
        if cur_line.len() > body_budget {
            for piece in split_oversized_line(cur_line, body_budget, overlap_bytes) {
                out.push(ChunkSlice {
                    start_line: cur,
                    end_line: cur,
                    body: piece,
                });
            }
            prev_chunk_end = cur;
            cur += 1;
            continue;
        }

        // Expand `max_end` greedily while staying within `body_budget`.
        let mut max_end = cur;
        let mut acc_bytes = cur_line.len();
        while max_end < end_line {
            let next_len = lines[max_end].len() + 1; // +1 for '\n'
            if acc_bytes + next_len > body_budget {
                break;
            }
            acc_bytes += next_len;
            max_end += 1;
        }

        if max_end == end_line {
            out.push(ChunkSlice {
                start_line: cur,
                end_line,
                body: join_lines(lines, cur, end_line),
            });
            break;
        }

        // Prefer ending on a paragraph break (blank line) within the last
        // quarter of the window so we avoid splitting mid-paragraph, while
        // never snapping back to or before `prev_chunk_end`.
        let min_snap_bytes = (body_budget * 3) / 4;
        let snap_floor = cur.max(prev_chunk_end);
        let mut chunk_end = max_end;
        let mut scan_bytes = acc_bytes;
        let mut candidate = max_end;
        while candidate > snap_floor && scan_bytes >= min_snap_bytes {
            if lines[candidate - 1].trim().is_empty() {
                chunk_end = candidate;
                break;
            }
            scan_bytes = scan_bytes.saturating_sub(lines[candidate - 1].len() + 1);
            candidate -= 1;
        }

        out.push(ChunkSlice {
            start_line: cur,
            end_line: chunk_end,
            body: join_lines(lines, cur, chunk_end),
        });

        // Compute next start line with line-level overlap, guaranteeing strict
        // forward progress (`next_cur >= cur + 1`) and capping overlap so the
        // next iteration can always include at least `lines[chunk_end]`
        // (1-based line `chunk_end + 1`), preventing shrinking subset chunks.
        let next_line_cost = lines[chunk_end].len() + 1; // +1 for '\n'
        let effective_overlap = overlap_bytes.min(body_budget.saturating_sub(next_line_cost));
        let next_cur = if effective_overlap == 0 {
            chunk_end + 1
        } else {
            let mut back = chunk_end;
            let mut ov_bytes = 0usize;
            let mut chosen = chunk_end + 1;
            while back > cur {
                let line_len = lines[back - 1].len();
                let added = if chosen == chunk_end + 1 {
                    line_len
                } else {
                    line_len + 1
                };
                if ov_bytes + added > effective_overlap {
                    break;
                }
                ov_bytes += added;
                chosen = back;
                back -= 1;
            }
            chosen.max(cur + 1)
        };

        prev_chunk_end = chunk_end;
        cur = next_cur;
    }

    out
}

fn range_byte_len(lines: &[&str], start_line: usize, end_line: usize) -> usize {
    let slice = &lines[(start_line - 1)..end_line];
    let text_bytes: usize = slice.iter().map(|l| l.len()).sum();
    text_bytes + slice.len().saturating_sub(1)
}

fn join_lines(lines: &[&str], start_line: usize, end_line: usize) -> String {
    lines[(start_line - 1)..end_line].join("\n")
}

/// Split a single line longer than `budget_bytes` along UTF-8 character
/// boundaries (preferring whitespace boundaries) with optional overlap.
fn split_oversized_line(line: &str, budget_bytes: usize, overlap_bytes: usize) -> Vec<String> {
    let mut pieces = Vec::new();
    let len = line.len();
    let mut start = 0usize;

    while start < len {
        let remaining = len - start;
        if remaining <= budget_bytes {
            pieces.push(line[start..].to_string());
            break;
        }

        let hard_end = floor_char_boundary(line, start + budget_bytes);
        // Ensure at least one full UTF-8 char is consumed even if budget_bytes < char len.
        let hard_end = if hard_end <= start {
            ceil_char_boundary(line, start + 1)
        } else {
            hard_end
        };

        // Try snapping back to whitespace within the last 25% of the piece.
        let min_snap = floor_char_boundary(line, start + (budget_bytes * 3) / 4);
        let split_end = line[min_snap..hard_end]
            .rfind(char::is_whitespace)
            .map(|rel| min_snap + rel)
            .filter(|&pos| pos > start)
            .unwrap_or(hard_end);

        pieces.push(line[start..split_end].trim_end().to_string());

        let raw_next = split_end.saturating_sub(overlap_bytes);
        let mut next = ceil_char_boundary(line, raw_next);
        if next <= start {
            next = split_end;
        }
        // Skip leading whitespace on non-overlapping cuts.
        if next == split_end {
            let trimmed_ws = line[next..].len() - line[next..].trim_start().len();
            next += trimmed_ws;
        }
        start = next;
    }

    pieces
}

fn floor_char_boundary(s: &str, idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    let mut i = idx;
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn ceil_char_boundary(s: &str, idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    let mut i = idx;
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repeat_lines(prefix: &str, count: usize, width: usize) -> String {
        let filler = "x".repeat(width);
        (1..=count)
            .map(|i| format!("{prefix} {i}: {filler}"))
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn empty_and_whitespace_files_produce_no_chunks() {
        let cfg = ChunkConfig::default();

        let empty = chunk_note("notes/empty.md", None, "", &cfg);
        assert!(empty.is_whole_note);
        assert!(empty.chunks.is_empty());

        let ws = chunk_note("notes/ws.md", None, "   \n\t\n  \r\n", &cfg);
        assert!(ws.is_whole_note);
        assert!(ws.chunks.is_empty());
    }

    #[test]
    fn frontmatter_only_file_collapses_to_whole_note() {
        let content = "---\ntitle: Draft Note\ntags:\n  - scratch\n---\n";
        let out = chunk_note("scratch/draft.md", Some("Draft Note"), content, &ChunkConfig::default());

        assert!(out.is_whole_note);
        assert_eq!(out.chunks.len(), 1);
        let c = &out.chunks[0];
        assert_eq!(c.chunk_index, 0);
        assert_eq!(c.section_id, None);
        assert!(c.section_path.is_empty());
        assert_eq!(c.section_path_display(), None);
        assert!(c.is_whole_note);
        assert_eq!(c.address, "notes:scratch/draft.md");
        assert_eq!(c.start_line, 1);
        assert_eq!(c.end_line, out.outline.total_lines);
        assert!(c.text.starts_with("# Draft Note\n---"));
    }

    #[test]
    fn tiny_multi_heading_note_collapses_to_whole_note() {
        let content = "# Intro\nShort intro.\n\n## Details\nShort details.\n";
        let out = chunk_note("knowledge/Tiny.md", None, content, &ChunkConfig::default());

        assert!(out.outline.note_tokens <= WHOLE_NOTE_MAX_TOKENS);
        assert!(out.is_whole_note);
        assert_eq!(out.chunks.len(), 1);
        assert_eq!(out.chunks[0].section_id, None);
        assert!(out.chunks[0].is_whole_note);
        assert_eq!(out.chunks[0].address, "notes:knowledge/Tiny.md");
    }

    #[test]
    fn single_heading_under_2000_tokens_collapses_and_splits_for_embedding() {
        // ~900 tokens total (> 420 chunk window, <= 2000 single-section collapse cap)
        let body = repeat_lines("Line", 45, 70);
        let content = format!("# Solo Section\n{body}\n");
        let out = chunk_note("plans/solo-small.md", Some("Solo Small"), &content, &ChunkConfig::default());

        assert_eq!(out.outline.heading_count, 1);
        assert!(out.outline.note_tokens > WHOLE_NOTE_MAX_TOKENS);
        assert!(out.outline.note_tokens <= SINGLE_SECTION_MAX_TOKENS);
        assert!(out.is_whole_note);
        assert!(out.chunks.len() >= 2, "expected multiple embeddable chunks");

        for (i, c) in out.chunks.iter().enumerate() {
            assert_eq!(c.chunk_index, i);
            assert!(c.is_whole_note);
            assert_eq!(c.section_id, None);
            assert_eq!(c.address, "notes:plans/solo-small.md");
            assert_eq!(c.section_tokens, out.outline.note_tokens);
            assert!(c.text_tokens <= DEFAULT_MAX_CHUNK_TOKENS + 2);
            assert!(c.text.starts_with("# Solo Small\n"));
        }
    }

    #[test]
    fn single_heading_with_small_preamble_under_2000_tokens_collapses_to_whole_note() {
        // ~400-token preamble (<= 800) + single heading + ~500-token body = ~900 tokens (<= 2,000)
        let preamble = repeat_lines("Intro", 20, 70);
        let body = repeat_lines("Body", 25, 70);
        let content = format!("{preamble}\n\n# Solo Heading\n{body}\n");
        let out = chunk_note(
            "plans/small-preamble-solo.md",
            Some("Small Preamble Solo"),
            &content,
            &ChunkConfig::default(),
        );

        assert_eq!(out.outline.heading_count, 1);
        assert!(!out.outline.has_long_preamble);
        assert!(out.outline.note_tokens > WHOLE_NOTE_MAX_TOKENS);
        assert!(out.outline.note_tokens <= SINGLE_SECTION_MAX_TOKENS);
        assert!(out.is_whole_note);
        assert!(out.chunks.len() >= 2);

        for c in &out.chunks {
            assert!(c.is_whole_note);
            assert_eq!(c.section_id, None);
            assert_eq!(c.address, "notes:plans/small-preamble-solo.md");
        }
    }

    #[test]
    fn single_heading_with_long_preamble_under_2000_tokens_uses_line_ranges() {
        // ~900-token preamble (> 800) + single heading + ~300-token body = ~1,200 tokens (<= 2,000)
        let preamble = repeat_lines("LongIntro", 45, 70);
        let body = repeat_lines("Body", 15, 70);
        let content = format!("{preamble}\n\n# Solo Heading\n{body}\n");
        let out = chunk_note(
            "plans/long-preamble-solo.md",
            Some("Long Preamble Solo"),
            &content,
            &ChunkConfig::default(),
        );

        assert_eq!(out.outline.heading_count, 1);
        assert!(out.outline.has_long_preamble);
        assert!(out.outline.note_tokens <= SINGLE_SECTION_MAX_TOKENS);
        assert!(!out.is_whole_note);
        assert!(!out.chunks.is_empty());

        for c in &out.chunks {
            assert!(!c.is_whole_note);
            assert_eq!(c.section_id, None);
            assert_eq!(
                c.address,
                format!(
                    "notes:plans/long-preamble-solo.md#L{}..{}",
                    c.start_line, c.end_line
                )
            );
        }
    }

    #[test]
    fn single_heading_over_2000_tokens_stays_section_addressed() {
        // ~2,500 tokens (> 2,000, <= 4,000) -> stays section-addressed as #1
        let body = repeat_lines("Detail", 125, 70);
        let content = format!("# Big Solo\n{body}\n");
        let out = chunk_note("plans/solo-big.md", Some("Solo Big"), &content, &ChunkConfig::default());

        assert_eq!(out.outline.heading_count, 1);
        assert!(out.outline.note_tokens > SINGLE_SECTION_MAX_TOKENS);
        assert!(out.outline.note_tokens <= MAX_SECTION_ADDRESS_TOKENS);
        assert!(!out.is_whole_note);
        assert!(out.chunks.len() >= 5);

        for c in &out.chunks {
            assert!(!c.is_whole_note);
            assert_eq!(c.section_id.as_deref(), Some("1"));
            assert_eq!(c.address, "notes:plans/solo-big.md#1");
            assert_eq!(c.section_path, vec!["Big Solo"]);
            assert!(c.text.starts_with("# Solo Big > Big Solo\n"));
        }
    }

    #[test]
    fn normal_multi_section_deep_nesting_and_duplicate_headings() {
        let filler = "word ".repeat(80); // ~100 tokens per section so note > 300 tokens
        let content = format!(
            "Intro paragraph before headings.\n\n\
             # Overview\n{filler}\n\n\
             ## Architecture\n{filler}\n\n\
             ### Storage\n{filler}\n\n\
             #### SQLite\n{filler}\n\n\
             # Notes\n{filler}\n\n\
             ## Details\n{filler}\n\n\
             ## Details\n{filler}\n"
        );
        let out = chunk_note("plans/arch.md", Some("Arch Plan"), &content, &ChunkConfig::default());

        assert!(!out.is_whole_note);
        let ids: Vec<&str> = out
            .chunks
            .iter()
            .map(|c| c.section_id.as_deref().unwrap())
            .collect();
        assert_eq!(
            ids,
            vec!["preamble", "1", "1.1", "1.1.1", "1.1.1.1", "2", "2.1", "2.2"]
        );

        let deep = out.chunks.iter().find(|c| c.section_id.as_deref() == Some("1.1.1.1")).unwrap();
        assert_eq!(deep.address, "notes:plans/arch.md#1.1.1.1");
        assert_eq!(
            deep.section_path,
            vec!["Overview", "Architecture", "Storage", "SQLite"]
        );
        assert_eq!(
            deep.section_path_display().as_deref(),
            Some("Overview > Architecture > Storage > SQLite")
        );
        assert!(
            deep.text
                .starts_with("# Arch Plan > Overview > Architecture > Storage > SQLite\n")
        );

        // Duplicate sibling headings get distinct IDs 2.1 and 2.2
        let dup1 = out.chunks.iter().find(|c| c.section_id.as_deref() == Some("2.1")).unwrap();
        let dup2 = out.chunks.iter().find(|c| c.section_id.as_deref() == Some("2.2")).unwrap();
        assert_eq!(dup1.address, "notes:plans/arch.md#2.1");
        assert_eq!(dup2.address, "notes:plans/arch.md#2.2");
        assert_ne!(dup1.start_line, dup2.start_line);
    }

    #[test]
    fn oversized_leaf_section_falls_back_to_line_ranges() {
        let small = repeat_lines("Small", 10, 40);
        // ~4,500 tokens (> 4,000)
        let huge = repeat_lines("Huge", 225, 70);
        let content = format!("# Intro\n{small}\n\n# Benchmark Log\n{huge}\n\n# Conclusion\n{small}\n");
        let out = chunk_note("plans/huge.md", Some("Huge"), &content, &ChunkConfig::default());

        assert!(!out.is_whole_note);

        let intro: Vec<_> = out.chunks.iter().filter(|c| c.section_id.as_deref() == Some("1")).collect();
        assert_eq!(intro.len(), 1);
        assert_eq!(intro[0].address, "notes:plans/huge.md#1");

        let log_chunks: Vec<_> = out
            .chunks
            .iter()
            .filter(|c| c.section_path == vec!["Benchmark Log"])
            .collect();
        assert!(log_chunks.len() >= 10);
        for c in &log_chunks {
            assert_eq!(c.section_id, None);
            assert!(!c.is_whole_note);
            assert!(c.section_tokens > MAX_SECTION_ADDRESS_TOKENS);
            assert_eq!(
                c.address,
                format!("notes:plans/huge.md#L{}..{}", c.start_line, c.end_line)
            );
            assert!(c.text_tokens <= DEFAULT_MAX_CHUNK_TOKENS + 2);
        }

        let conclusion: Vec<_> = out.chunks.iter().filter(|c| c.section_id.as_deref() == Some("3")).collect();
        assert_eq!(conclusion.len(), 1);
        assert_eq!(conclusion[0].address, "notes:plans/huge.md#3");
    }

    #[test]
    fn unheaded_note_over_300_tokens_falls_back_to_line_ranges() {
        // ~500 tokens, zero headings -> must NOT collapse to whole-note
        let content = repeat_lines("Paragraph", 25, 70);
        let out = chunk_note("logs/flat.md", None, &content, &ChunkConfig::default());

        assert_eq!(out.outline.heading_count, 0);
        assert!(out.outline.note_tokens > WHOLE_NOTE_MAX_TOKENS);
        assert!(!out.is_whole_note);
        assert!(out.chunks.len() >= 2);

        for c in &out.chunks {
            assert_eq!(c.section_id, None);
            assert!(!c.is_whole_note);
            assert!(c.section_path.is_empty());
            assert_eq!(
                c.address,
                format!("notes:logs/flat.md#L{}..{}", c.start_line, c.end_line)
            );
        }
    }

    #[test]
    fn long_preamble_over_800_tokens_uses_line_ranges_for_entire_file() {
        // > 800 tokens before first heading -> Autonomy shifts all root IDs by +G
        let preamble = repeat_lines("Preamble", 50, 70);
        let section = repeat_lines("Body", 10, 40);
        let content = format!("{preamble}\n\n# First Heading\n{section}\n\n# Second Heading\n{section}\n");
        let out = chunk_note("plans/long-preamble.md", None, &content, &ChunkConfig::default());

        assert!(out.outline.has_long_preamble);
        assert!(!out.is_whole_note);
        assert!(!out.chunks.is_empty());

        for c in &out.chunks {
            assert_eq!(c.section_id, None);
            assert!(!c.is_whole_note);
            assert_eq!(
                c.address,
                format!(
                    "notes:plans/long-preamble.md#L{}..{}",
                    c.start_line, c.end_line
                )
            );
        }

        // Heading breadcrumbs are still preserved for display/embedding.
        assert!(
            out.chunks
                .iter()
                .any(|c| c.section_path == vec!["First Heading"])
        );
        assert!(
            out.chunks
                .iter()
                .any(|c| c.section_path == vec!["Second Heading"])
        );
    }

    #[test]
    fn hash_characters_in_filename_are_preserved_across_all_address_modes() {
        let path = "episodes/Queue #7 & #8.md";

        // 1. Whole-note
        let tiny = chunk_note(path, None, "Short episode note.\n", &ChunkConfig::default());
        assert_eq!(tiny.chunks[0].address, "notes:episodes/Queue #7 & #8.md");
        assert!(tiny.chunks[0].text.starts_with("# Queue #7 & #8\n"));

        // 2. Normal multi-section
        let filler = "word ".repeat(90);
        let multi = format!("# Act One\n{filler}\n## Scene\n{filler}\n# Act Two\n{filler}\n");
        let out = chunk_note(path, None, &multi, &ChunkConfig::default());
        let scene = out.chunks.iter().find(|c| c.section_id.as_deref() == Some("1.1")).unwrap();
        assert_eq!(scene.address, "notes:episodes/Queue #7 & #8.md#1.1");

        // 3. Unheaded line-range fallback
        let flat = repeat_lines("Note", 25, 70);
        let flat_out = chunk_note(path, None, &flat, &ChunkConfig::default());
        assert!(
            flat_out.chunks[0]
                .address
                .starts_with("notes:episodes/Queue #7 & #8.md#L1..")
        );
    }

    #[test]
    fn multi_chunk_section_preserves_breadcrumb_overlap_and_line_spans() {
        let body = repeat_lines("Item", 30, 50);
        let filler = "word ".repeat(90);
        let content = format!("# Parent\n{filler}\n## Target\n{body}\n");
        let cfg = ChunkConfig {
            max_chunk_tokens: 150,
            overlap_tokens: 30,
        };
        let out = chunk_note("plans/multi.md", Some("Multi"), &content, &cfg);

        let target_chunks: Vec<_> = out
            .chunks
            .iter()
            .filter(|c| c.section_id.as_deref() == Some("1.1"))
            .collect();
        assert!(target_chunks.len() >= 3);

        for c in &target_chunks {
            assert_eq!(c.address, "notes:plans/multi.md#1.1");
            assert!(c.text.starts_with("# Multi > Parent > Target\n"));
            assert!(c.start_line <= c.end_line);
        }

        // Consecutive sub-chunks advance strictly and overlap on at least 1 line.
        for pair in target_chunks.windows(2) {
            assert!(pair[1].start_line > pair[0].start_line);
            assert!(pair[1].start_line <= pair[0].end_line);
            assert!(pair[1].end_line > pair[0].end_line);
        }
    }

    #[test]
    fn overlap_caps_before_near_budget_unwrapped_paragraph() {
        // 8 short bullet lines (~280 B total) followed by a single unwrapped
        // ~1,500-byte paragraph (just under default ~1,650 B body budget).
        let short_lines: String = (1..=8)
            .map(|i| format!("- Short bullet item {i:02} with context"))
            .collect::<Vec<_>>()
            .join("\n");
        let unwrapped_para = "paragraph ".repeat(150); // 1,500 bytes on line 9
        let content = format!("{short_lines}\n{unwrapped_para}\nTrailing line.\n");

        let out = chunk_note(
            "notes/unwrapped.md",
            Some("Unwrapped"),
            &content,
            &ChunkConfig::default(),
        );

        assert!(out.chunks.len() >= 2);
        assert_eq!(out.chunks[0].start_line, 1);
        assert_eq!(out.chunks[0].end_line, 8);
        // Chunk 1 must overlap into the tail of 1..=8 AND include line 9 (no subset chunks).
        assert!(out.chunks[1].start_line > out.chunks[0].start_line);
        assert!(out.chunks[1].start_line <= out.chunks[0].end_line);
        assert!(out.chunks[1].end_line >= 9);

        for pair in out.chunks.windows(2) {
            assert!(
                pair[1].end_line > pair[0].end_line,
                "chunk end_line did not advance: {pair:#?}"
            );
        }
    }

    #[test]
    fn overlap_resets_before_oversized_line() {
        // 8 short bullet lines followed by a single oversized line (> body_budget).
        let short_lines: String = (1..=8)
            .map(|i| format!("- Short bullet item {i:02} with context"))
            .collect::<Vec<_>>()
            .join("\n");
        let oversized_line = "oversized ".repeat(250); // 2,500 bytes on line 9
        let content = format!("{short_lines}\n{oversized_line}\nTrailing line.\n");

        let out = chunk_note(
            "notes/oversized-after-short.md",
            Some("Oversized"),
            &content,
            &ChunkConfig::default(),
        );

        assert!(out.chunks.len() >= 3);
        assert_eq!(out.chunks[0].start_line, 1);
        assert_eq!(out.chunks[0].end_line, 8);
        // Immediately advances to the oversized line 9 with no shrinking subset chunks (2..=8, etc.).
        assert_eq!(out.chunks[1].start_line, 9);
        assert_eq!(out.chunks[1].end_line, 9);
        assert!(out.chunks[1].end_line > out.chunks[0].end_line);

        // Trailing line after the oversized line is not skipped.
        let last = out.chunks.last().unwrap();
        assert_eq!(last.start_line, 10);
        assert!(last.end_line > 9);
    }

    #[test]
    fn unicode_oversized_line_and_crlf_do_not_panic_and_preserve_line_numbers() {
        let emoji_line = "🦀日本語テスト ".repeat(80);
        let content = format!("# Section One\r\n{emoji_line}\r\n# Section Two\r\nDone.\r\n");
        let cfg = ChunkConfig {
            max_chunk_tokens: 80,
            overlap_tokens: 16,
        };
        let out = chunk_note("intl/unicode.md", None, &content, &cfg);

        assert!(!out.chunks.is_empty());
        for c in &out.chunks {
            assert!(!c.text.contains('\r'), "CRLF should be normalized to LF in chunk text");
        }

        let sec2 = out.chunks.iter().find(|c| c.section_id.as_deref() == Some("2")).unwrap();
        assert_eq!(sec2.start_line, 3);
        assert_eq!(sec2.end_line, 5);
    }

    #[test]
    fn breadcrumb_avoids_duplicating_matching_top_heading() {
        let filler = "word ".repeat(140);
        let content = format!("# Architecture\n{filler}\n## Details\n{filler}\n");
        let out = chunk_note("docs/Architecture.md", None, &content, &ChunkConfig::default());

        assert!(!out.is_whole_note);
        let sec1 = out.chunks.iter().find(|c| c.section_id.as_deref() == Some("1")).unwrap();
        assert!(sec1.text.starts_with("# Architecture\n"));
        assert!(!sec1.text.starts_with("# Architecture > Architecture"));

        let sec11 = out.chunks.iter().find(|c| c.section_id.as_deref() == Some("1.1")).unwrap();
        assert!(sec11.text.starts_with("# Architecture > Details\n"));
    }

    #[test]
    fn chunking_is_deterministic() {
        let content = format!("# One\n{}\n## Sub\n{}\n", repeat_lines("A", 20, 40), repeat_lines("B", 20, 40));
        let cfg = ChunkConfig::default();
        let first = chunk_note("plans/det.md", Some("Det"), &content, &cfg);
        let second = chunk_note("plans/det.md", Some("Det"), &content, &cfg);
        assert_eq!(first, second);
    }
}
