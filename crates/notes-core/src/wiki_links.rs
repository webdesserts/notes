//! Parser for Obsidian-style wiki links
//!
//! Supports:
//! - Basic links: `[[Note]]`
//! - Aliases: `[[Note|Display Text]]`
//! - Headers: `[[Note#Header]]`
//! - Block references: `[[Note#^block-id]]`
//! - Embeds: `![[Note]]`
//! - Paths: `[[folder/Note]]`

use serde::{Deserialize, Serialize};

/// A parsed wiki link from Obsidian markdown content.
///
/// Field naming follows Rust's `std::path::Path` conventions where applicable.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WikiLink {
    /// The note name without path or extension: "Note" (like `Path::file_stem()`)
    pub name: String,
    /// The parent directory path: "private/knowledge" or None for root (like `Path::parent()`)
    pub parent: Option<String>,
    /// File extension without the dot: "md" or None (like `Path::extension()`)
    pub extension: Option<String>,
    /// Header reference if present: "Header Section"
    pub header: Option<String>,
    /// Block ID if present: "block-123"
    pub block_id: Option<String>,
    /// Display alias if present: "my custom text"
    pub alias: Option<String>,
    /// Whether this is an embed (`![[...]]`)
    pub is_embed: bool,
}

impl WikiLink {
    /// Returns the file name with extension if present: "Note.md" or "Note"
    pub fn file_name(&self) -> String {
        match &self.extension {
            Some(ext) => format!("{}.{}", self.name, ext),
            None => self.name.clone(),
        }
    }

    /// Returns the full path without fragment: "private/knowledge/Note.md"
    pub fn path(&self) -> String {
        match &self.parent {
            Some(parent) => format!("{}/{}", parent, self.file_name()),
            None => self.file_name(),
        }
    }

    /// Returns alias if present, otherwise the name
    pub fn display_name(&self) -> &str {
        self.alias.as_deref().unwrap_or(&self.name)
    }
}

/// Parse all wiki links from markdown content
pub fn parse_wiki_links(content: &str) -> Vec<WikiLink> {
    let mut links = Vec::new();
    let chars: Vec<char> = content.chars().collect();
    let len = chars.len();
    let mut i = 0;

    while i < len {
        // Check for embed: ![[
        if i + 2 < len
            && chars[i] == '!'
            && chars[i + 1] == '['
            && chars[i + 2] == '['
            && let Some((link, end)) = parse_link_at(&chars, i + 1, true)
        {
            links.push(link);
            i = end;
            continue;
        }
        // Check for regular link: [[ (but not preceded by !)
        if i + 1 < len && chars[i] == '[' && chars[i + 1] == '[' {
            // Make sure it's not part of an embed we already handled
            if (i == 0 || chars[i - 1] != '!')
                && let Some((link, end)) = parse_link_at(&chars, i, false)
            {
                links.push(link);
                i = end;
                continue;
            }
        }
        i += 1;
    }

    links
}

/// Parse a link starting at position `start` (pointing to first `[`)
/// Returns the parsed link and the position after the closing `]]`
fn parse_link_at(chars: &[char], start: usize, is_embed: bool) -> Option<(WikiLink, usize)> {
    let len = chars.len();

    // Verify we have [[
    if start + 1 >= len || chars[start] != '[' || chars[start + 1] != '[' {
        return None;
    }

    // Find the closing ]]
    let content_start = start + 2;
    let mut i = content_start;
    let mut depth = 1;

    while i < len {
        if i + 1 < len && chars[i] == ']' && chars[i + 1] == ']' {
            depth -= 1;
            if depth == 0 {
                // Found closing ]]
                let content: String = chars[content_start..i].iter().collect();
                let link = parse_link_content(&content, is_embed);
                return Some((link, i + 2));
            }
        }
        if i + 1 < len && chars[i] == '[' && chars[i + 1] == '[' {
            depth += 1;
            i += 2;
            continue;
        }
        i += 1;
    }

    None
}

/// Parse the content inside [[ ]] into a WikiLink
fn parse_link_content(content: &str, is_embed: bool) -> WikiLink {
    // Split by | for alias
    let (target_part, alias) = if let Some(pipe_pos) = content.find('|') {
        let target = &content[..pipe_pos];
        let alias = &content[pipe_pos + 1..];
        (target, Some(alias.to_string()))
    } else {
        (content, None)
    };

    // Parse target for header/block references
    let (path_part, header, block_id) = parse_fragment(target_part);

    // Parse the path into parent, name, extension
    let (parent, name, extension) = parse_path(path_part);

    WikiLink {
        name,
        parent,
        extension,
        header,
        block_id,
        alias,
        is_embed,
    }
}

/// Parse a target string to extract the path and any fragment (header or block reference)
/// Returns (path_part, header, block_id)
fn parse_fragment(target: &str) -> (&str, Option<String>, Option<String>) {
    // Check for block reference: Note#^block-id
    if let Some(block_pos) = target.find("#^") {
        let path_part = &target[..block_pos];
        let block_id = &target[block_pos + 2..];
        return (path_part, None, Some(block_id.to_string()));
    }

    // Check for header reference: Note#Header
    if let Some(header_pos) = target.find('#') {
        let path_part = &target[..header_pos];
        let header = &target[header_pos + 1..];
        return (path_part, Some(header.to_string()), None);
    }

    // No fragment
    (target, None, None)
}

/// Parse a path string into parent, name, and extension
/// Returns (parent, name, extension)
fn parse_path(path: &str) -> (Option<String>, String, Option<String>) {
    let path = path.trim();

    // Split into parent and file_name
    let (parent, file_name) = if let Some(slash_pos) = path.rfind('/') {
        let parent = &path[..slash_pos];
        let file_name = &path[slash_pos + 1..];
        (Some(parent.to_string()), file_name)
    } else {
        (None, path)
    };

    // Split file_name into name and extension at the last dot
    let (name, extension) = if let Some(dot_pos) = file_name.rfind('.') {
        let name = &file_name[..dot_pos];
        let ext = &file_name[dot_pos + 1..];
        (name.to_string(), Some(ext.to_string()))
    } else {
        (file_name.to_string(), None)
    };

    (parent, name, extension)
}

/// Extract all unique note names from wiki links in content
///
/// A link's `name`/`extension` split can't distinguish a genuinely dotted note
/// name (`[[llama.cpp]]`) from an explicit `.md`-suffixed link (`[[Note.md]]`) —
/// both split at the last dot. Only the latter should have its extension
/// stripped, to match how a real file's `Path::file_stem()` only ever strips a
/// trailing `.md`; any other extension is kept as part of the note's name.
pub fn extract_linked_notes(content: &str) -> Vec<String> {
    let links = parse_wiki_links(content);
    let mut seen = std::collections::HashSet::new();
    let mut result = Vec::new();

    for link in links {
        let note_name = match link.extension.as_deref() {
            Some("md") => link.name.clone(),
            _ => link.file_name(),
        };
        if seen.insert(note_name.clone()) {
            result.push(note_name);
        }
    }

    result
}

/// A line-attributed, `#`-safe wiki link parsed by [`parse_wiki_links_with_lines`].
///
/// Preserves [`Self::raw_target`] **before** splitting on `#` so callers (such
/// as `GraphIndex`) can resolve vault filenames that legitimately contain `#`
/// (e.g. `Queue #7 & #8.md`) before falling back to splitting a `#heading`
/// fragment via [`Self::split_target`] or [`Self::split_target_candidates`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocatedWikiLink {
    /// Full trimmed target before any `|alias`, without splitting on `#`.
    pub raw_target: String,
    /// Display alias after `|`, if present and non-empty.
    pub alias: Option<String>,
    /// 1-based line number where this link appears (matching `content.split('\n')`).
    pub line: usize,
    /// Whether this is an embed (`![[...]]`).
    pub is_embed: bool,
}

impl LocatedWikiLink {
    /// Returns `true` if this link targets a heading/block within the current
    /// note (e.g. `[[#Heading]]` or `[[#^block-id]]`).
    pub fn is_within_note(&self) -> bool {
        self.raw_target.starts_with('#')
    }

    /// Split [`Self::raw_target`] into `(note_part, Option<heading_part>)` at
    /// the last `#` character, or return `("", Some(fragment))` when the link
    /// targets a heading/block within the current note (starts with `#`).
    ///
    /// - `"Note#Heading"` -> `("Note", Some("Heading"))`
    /// - `"Queue #7 & #8#Summary"` -> `("Queue #7 & #8", Some("Summary"))`
    /// - `"#Local Heading"` -> `("", Some("Local Heading"))`
    /// - `"#Phase #1"` -> `("", Some("Phase #1"))`
    /// - `"Plain Note"` -> `("Plain Note", None)`
    pub fn split_target(&self) -> (&str, Option<&str>) {
        if let Some(fragment) = self.raw_target.strip_prefix('#') {
            return ("", Some(fragment));
        }
        if let Some(pos) = self.raw_target.rfind('#') {
            (self.raw_target[..pos].trim(), Some(&self.raw_target[pos + 1..]))
        } else {
            (self.raw_target.as_str(), None)
        }
    }

    /// Return candidate `(note_part, Option<heading_part>)` pairs in resolution
    /// order so callers can resolve `#`-containing filenames before falling
    /// back to `#heading` splits:
    ///
    /// 1. For within-note links (`raw_target` starts with `#`), yields only
    ///    `("", Some(&raw_target[1..]))`.
    /// 2. Otherwise, yields `(raw_target, None)` first (exact filename match),
    ///    followed by splits at each `#` from right to left.
    pub fn split_target_candidates(&self) -> Vec<(&str, Option<&str>)> {
        if let Some(fragment) = self.raw_target.strip_prefix('#') {
            return vec![("", Some(fragment))];
        }

        let mut candidates = vec![(self.raw_target.as_str(), None)];
        for (pos, _) in self.raw_target.rmatch_indices('#') {
            candidates.push((self.raw_target[..pos].trim(), Some(&self.raw_target[pos + 1..])));
        }
        candidates
    }
}

/// Parse all wiki links from Markdown `content` with 1-based line numbers,
/// preserving `#` in [`LocatedWikiLink::raw_target`] and skipping links inside
/// fenced code blocks and inline code spans.
pub fn parse_wiki_links_with_lines(content: &str) -> Vec<LocatedWikiLink> {
    let mut links = Vec::new();
    let mut fence: Option<(char, usize)> = None;

    for (idx, raw_line) in content.split('\n').enumerate() {
        let line_number = idx + 1;
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);

        let (indent, rest) = leading_spaces(line);

        if let Some((fence_ch, fence_len)) = fence {
            if indent <= 3 && is_closing_code_fence(rest, fence_ch, fence_len) {
                fence = None;
            }
            continue;
        }

        if indent <= 3
            && let Some((fence_ch, fence_len)) = parse_opening_code_fence(rest)
        {
            fence = Some((fence_ch, fence_len));
            continue;
        }

        scan_line_wiki_links(line, line_number, &mut links);
    }

    links
}

fn leading_spaces(line: &str) -> (usize, &str) {
    let mut count = 0usize;
    let mut byte_idx = 0usize;
    for (idx, ch) in line.char_indices() {
        if ch == ' ' {
            count += 1;
            byte_idx = idx + 1;
        } else {
            return (count, &line[byte_idx..]);
        }
    }
    (count, "")
}

fn parse_opening_code_fence(rest: &str) -> Option<(char, usize)> {
    let ch = rest.chars().next()?;
    if ch != '`' && ch != '~' {
        return None;
    }
    let len = rest.bytes().take_while(|&b| b == ch as u8).count();
    if len < 3 {
        return None;
    }
    if ch == '`' && rest[len..].contains('`') {
        return None;
    }
    Some((ch, len))
}

fn is_closing_code_fence(rest: &str, ch: char, min_len: usize) -> bool {
    let len = rest.bytes().take_while(|&b| b == ch as u8).count();
    if len < min_len {
        return false;
    }
    rest[len..].bytes().all(|b| b == b' ' || b == b'\t')
}

fn scan_line_wiki_links(line: &str, line_number: usize, out: &mut Vec<LocatedWikiLink>) {
    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        // Skip inline code spans (`...`, ``...``, etc.) on this line.
        if bytes[i] == b'`' {
            let run_len = bytes[i..].iter().take_while(|&&b| b == b'`').count();
            if let Some(close_end) = find_closing_backticks(bytes, i + run_len, run_len) {
                i = close_end;
            } else {
                // Unclosed backtick run: treat as literal text.
                i += run_len;
            }
            continue;
        }

        // Embed: ![[...]]
        if i + 2 < len
            && bytes[i] == b'!'
            && bytes[i + 1] == b'['
            && bytes[i + 2] == b'['
            && let Some((link, end)) = parse_located_link_at(line, i + 1, line_number, true)
        {
            out.push(link);
            i = end;
            continue;
        }

        // Regular link: [[...]] (not preceded by '!')
        if i + 1 < len
            && bytes[i] == b'['
            && bytes[i + 1] == b'['
            && (i == 0 || bytes[i - 1] != b'!')
            && let Some((link, end)) = parse_located_link_at(line, i, line_number, false)
        {
            out.push(link);
            i = end;
            continue;
        }

        i += 1;
    }
}

fn find_closing_backticks(bytes: &[u8], start: usize, run_len: usize) -> Option<usize> {
    let len = bytes.len();
    let mut i = start;
    while i < len {
        if bytes[i] == b'`' {
            let found = bytes[i..].iter().take_while(|&&b| b == b'`').count();
            if found == run_len {
                return Some(i + found);
            }
            i += found;
        } else {
            i += 1;
        }
    }
    None
}

fn parse_located_link_at(
    line: &str,
    start: usize,
    line_number: usize,
    is_embed: bool,
) -> Option<(LocatedWikiLink, usize)> {
    let bytes = line.as_bytes();
    let len = bytes.len();
    if start + 1 >= len || bytes[start] != b'[' || bytes[start + 1] != b'[' {
        return None;
    }

    let content_start = start + 2;
    let mut i = content_start;
    let mut depth = 1usize;

    while i < len {
        if i + 1 < len && bytes[i] == b']' && bytes[i + 1] == b']' {
            depth -= 1;
            if depth == 0 {
                let inner = &line[content_start..i];
                let (raw_target, alias) = if let Some(pipe_pos) = inner.find('|') {
                    let target = inner[..pipe_pos].trim();
                    let alias_raw = &inner[pipe_pos + 1..];
                    let alias = if alias_raw.is_empty() {
                        None
                    } else {
                        Some(alias_raw.to_string())
                    };
                    (target, alias)
                } else {
                    (inner.trim(), None)
                };

                if raw_target.is_empty() {
                    return None;
                }

                return Some((
                    LocatedWikiLink {
                        raw_target: raw_target.to_string(),
                        alias,
                        line: line_number,
                        is_embed,
                    },
                    i + 2,
                ));
            }
            i += 2;
            continue;
        }
        if i + 1 < len && bytes[i] == b'[' && bytes[i + 1] == b'[' {
            depth += 1;
            i += 2;
            continue;
        }
        i += 1;
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_basic_wiki_links() {
        let content = "- [[CLAUDE]] - test\n- [[CLAUDE.local]] - another";
        let links = parse_wiki_links(content);

        assert_eq!(links.len(), 2);
        assert_eq!(links[0].name, "CLAUDE");
        assert_eq!(links[0].parent, None);
        assert_eq!(links[0].extension, None);
        assert!(!links[0].is_embed);
        // "CLAUDE.local" parses as name="CLAUDE", extension="local"
        assert_eq!(links[1].name, "CLAUDE");
        assert_eq!(links[1].extension, Some("local".to_string()));
        assert_eq!(links[1].file_name(), "CLAUDE.local");
    }

    #[test]
    fn parse_links_with_aliases() {
        let content = "[[Note Name|Display Text]]";
        let links = parse_wiki_links(content);

        assert_eq!(links.len(), 1);
        assert_eq!(links[0].name, "Note Name");
        assert_eq!(links[0].alias, Some("Display Text".to_string()));
        assert_eq!(links[0].display_name(), "Display Text");
    }

    #[test]
    fn parse_links_with_headers() {
        let content = "[[Note#Header Section]]";
        let links = parse_wiki_links(content);

        assert_eq!(links.len(), 1);
        assert_eq!(links[0].name, "Note");
        assert_eq!(links[0].header, Some("Header Section".to_string()));
    }

    #[test]
    fn parse_links_with_block_references() {
        let content = "[[Note#^block-123]]";
        let links = parse_wiki_links(content);

        assert_eq!(links.len(), 1);
        assert_eq!(links[0].name, "Note");
        assert_eq!(links[0].block_id, Some("block-123".to_string()));
    }

    #[test]
    fn parse_embed_links() {
        let content = "![[Image]]";
        let links = parse_wiki_links(content);

        assert_eq!(links.len(), 1);
        assert_eq!(links[0].name, "Image");
        assert!(links[0].is_embed);
    }

    #[test]
    fn parse_links_with_paths() {
        let content = "[[folder/subfolder/Note]]";
        let links = parse_wiki_links(content);

        assert_eq!(links.len(), 1);
        assert_eq!(links[0].name, "Note");
        assert_eq!(links[0].parent, Some("folder/subfolder".to_string()));
        assert_eq!(links[0].path(), "folder/subfolder/Note");
    }

    #[test]
    fn handle_multiple_links_in_one_line() {
        let content = "See [[Note1]] and [[Note2]] for details";
        let links = parse_wiki_links(content);

        assert_eq!(links.len(), 2);
        assert_eq!(links[0].name, "Note1");
        assert_eq!(links[1].name, "Note2");
    }

    #[test]
    fn handle_links_with_md_extension() {
        let content = "[[Note.md]]";
        let links = parse_wiki_links(content);

        assert_eq!(links.len(), 1);
        assert_eq!(links[0].name, "Note");
        assert_eq!(links[0].extension, Some("md".to_string()));
        assert_eq!(links[0].file_name(), "Note.md");
    }

    #[test]
    fn parse_full_complex_link() {
        let content = "[[private/knowledge/Note.md#header|my note]]";
        let links = parse_wiki_links(content);

        assert_eq!(links.len(), 1);
        let link = &links[0];
        assert_eq!(link.name, "Note");
        assert_eq!(link.parent, Some("private/knowledge".to_string()));
        assert_eq!(link.extension, Some("md".to_string()));
        assert_eq!(link.header, Some("header".to_string()));
        assert_eq!(link.alias, Some("my note".to_string()));
        assert_eq!(link.file_name(), "Note.md");
        assert_eq!(link.path(), "private/knowledge/Note.md");
        assert_eq!(link.display_name(), "my note");
    }

    #[test]
    fn display_name_falls_back_to_name() {
        let content = "[[Note]]";
        let links = parse_wiki_links(content);

        assert_eq!(links[0].display_name(), "Note");
    }

    #[test]
    fn extract_unique_note_names() {
        let content = "
            - [[CLAUDE]] - test
            - [[other/CLAUDE]] - same name different path
            - [[CLAUDE]] - duplicate
        ";
        let notes = extract_linked_notes(content);

        // Dedupes by name only
        assert_eq!(notes.len(), 1);
        assert!(notes.contains(&"CLAUDE".to_string()));
    }

    #[test]
    fn extract_notes_from_complex_content() {
        let content = "
            # Knowledge Index

            ## Meta
            - [[CLAUDE]] - General vault navigation
            - [[other/WORK]] - Current work

            ## Projects
            - [[Obsidian Memory MCP Server]]
        ";
        let notes = extract_linked_notes(content);

        assert_eq!(notes.len(), 3);
        assert!(notes.contains(&"CLAUDE".to_string()));
        assert!(notes.contains(&"WORK".to_string()));
        assert!(notes.contains(&"Obsidian Memory MCP Server".to_string()));
    }

    #[test]
    fn handle_embeds_and_regular_links() {
        let content = "![[Image]] and [[Note]]";
        let notes = extract_linked_notes(content);

        assert_eq!(notes.len(), 2);
        assert!(notes.contains(&"Image".to_string()));
        assert!(notes.contains(&"Note".to_string()));
    }

    #[test]
    fn return_empty_for_no_links() {
        let content = "Just some text with no links";
        let notes = extract_linked_notes(content);

        assert!(notes.is_empty());
    }

    #[test]
    fn extract_dotted_note_name() {
        let content = "[[llama.cpp]]";
        let notes = extract_linked_notes(content);

        assert_eq!(notes, vec!["llama.cpp".to_string()]);
    }

    #[test]
    fn extract_dotted_note_name_with_decimal_version() {
        let content = "[[Qwen 3.8]]";
        let notes = extract_linked_notes(content);

        assert_eq!(notes, vec!["Qwen 3.8".to_string()]);
    }

    #[test]
    fn extract_dotted_note_name_strips_parent_path() {
        let content = "[[knowledge/llama.cpp]]";
        let notes = extract_linked_notes(content);

        assert_eq!(notes, vec!["llama.cpp".to_string()]);
    }

    #[test]
    fn extract_explicit_md_extension_still_strips_it() {
        // Guard: an explicit `.md`-suffixed link is indistinguishable from a
        // dotted name at the parser level (both split at the last dot), so the
        // extractor must special-case exactly this extension to match
        // `Path::file_stem()`'s behavior on the corresponding file.
        let content = "[[Note.md]]";
        let notes = extract_linked_notes(content);

        assert_eq!(notes, vec!["Note".to_string()]);
    }

    #[test]
    fn located_links_track_lines_aliases_embeds_and_crlf() {
        let content = "Line 1 [[Alpha]] and [[Beta|B]]\r\n\r\nLine 3 ![[Diagram.png]]\r\n";
        let links = parse_wiki_links_with_lines(content);

        assert_eq!(
            links,
            vec![
                LocatedWikiLink {
                    raw_target: "Alpha".to_string(),
                    alias: None,
                    line: 1,
                    is_embed: false,
                },
                LocatedWikiLink {
                    raw_target: "Beta".to_string(),
                    alias: Some("B".to_string()),
                    line: 1,
                    is_embed: false,
                },
                LocatedWikiLink {
                    raw_target: "Diagram.png".to_string(),
                    alias: None,
                    line: 3,
                    is_embed: true,
                },
            ]
        );
    }

    #[test]
    fn located_links_preserve_hash_in_raw_target_and_provide_safe_splits() {
        let content = "\
See [[Queue #7 & #8]] and [[Queue #7 & #8#Summary|Ep Summary]]
Also [[Glass Parity Plan (ui#6)|Glass]] and [[Note#Section #1]]
Within-note [[#Local Heading]] and [[#^blk-1]]";
        let links = parse_wiki_links_with_lines(content);

        assert_eq!(links.len(), 6);

        // 1. Filename with multiple `#` and no heading
        assert_eq!(links[0].raw_target, "Queue #7 & #8");
        assert_eq!(links[0].line, 1);
        assert_eq!(
            links[0].split_target_candidates(),
            vec![
                ("Queue #7 & #8", None),
                ("Queue #7 &", Some("8")),
                ("Queue", Some("7 & #8")),
            ]
        );

        // 2. Filename with `#` AND `#Heading` AND `|Alias`
        assert_eq!(links[1].raw_target, "Queue #7 & #8#Summary");
        assert_eq!(links[1].alias.as_deref(), Some("Ep Summary"));
        assert_eq!(links[1].split_target(), ("Queue #7 & #8", Some("Summary")));
        assert_eq!(
            links[1].split_target_candidates()[0],
            ("Queue #7 & #8#Summary", None)
        );
        assert_eq!(
            links[1].split_target_candidates()[1],
            ("Queue #7 & #8", Some("Summary"))
        );

        // 3. Filename with `(ui#6)` and alias
        assert_eq!(links[2].raw_target, "Glass Parity Plan (ui#6)");
        assert_eq!(links[2].alias.as_deref(), Some("Glass"));
        assert_eq!(links[2].line, 2);

        // 4. Heading itself containing `#`
        assert_eq!(links[3].raw_target, "Note#Section #1");
        assert_eq!(
            links[3].split_target_candidates(),
            vec![
                ("Note#Section #1", None),
                ("Note#Section", Some("1")),
                ("Note", Some("Section #1")),
            ]
        );

        // 5 & 6. Within-note links
        assert!(links[4].is_within_note());
        assert_eq!(links[4].line, 3);
        assert_eq!(links[4].split_target(), ("", Some("Local Heading")));
        assert_eq!(
            links[4].split_target_candidates(),
            vec![("", Some("Local Heading"))]
        );
        assert!(links[5].is_within_note());
        assert_eq!(links[5].split_target(), ("", Some("^blk-1")));
    }

    #[test]
    fn within_note_heading_containing_hash_aligns_split_target_and_candidates() {
        let links = parse_wiki_links_with_lines("Jump to [[#Phase #1]] or [[#Phase #1|P1]].");
        assert_eq!(links.len(), 2);

        for link in &links {
            assert!(link.is_within_note());
            assert_eq!(link.raw_target, "#Phase #1");
            assert_eq!(link.split_target(), ("", Some("Phase #1")));
            assert_eq!(
                link.split_target_candidates(),
                vec![("", Some("Phase #1"))]
            );
        }
        assert_eq!(links[0].alias, None);
        assert_eq!(links[1].alias.as_deref(), Some("P1"));
    }

    #[test]
    fn located_links_skip_fenced_code_and_inline_code() {
        let content = "\
Before [[Keep1]] and `[[InlineIgnored]]` and ``[[DoubleTickIgnored]]``
```markdown
[[FencedBacktickIgnored]]
```
~~~
[[FencedTildeIgnored]]
~~~
Unclosed `tick still parses [[Keep2]]
Empty [[]] and [[   ]] and [[EmptyAlias|]]";
        let links = parse_wiki_links_with_lines(content);

        assert_eq!(links.len(), 3);
        assert_eq!(links[0].raw_target, "Keep1");
        assert_eq!(links[0].line, 1);
        assert_eq!(links[1].raw_target, "Keep2");
        assert_eq!(links[1].line, 8);
        assert_eq!(links[2].raw_target, "EmptyAlias");
        assert_eq!(links[2].alias, None);
        assert_eq!(links[2].line, 9);
    }
}
