//! Autonomy-aligned Markdown outline builder.
//!
//! Produces section IDs (`"preamble"`, `"1"`, `"1.1"`, `"2"`, …), levels,
//! normalized titles, ancestor paths, and 1-indexed inclusive line spans that
//! match Autonomy's Tree-sitter Markdown outline parser
//! (`@active-context/folding` `buildOutline` + `@active-context/contracts`
//! `preambleRange`).
//!
//! ## Differences from [`crate::sections::outline::build_outline`]
//!
//! - **Ownership spans:** Each heading owns ONLY its own lines up to (not
//!   including) the next heading of any level (`start_line..=end_line`), rather
//!   than spanning its entire descendant subtree.
//! - **YAML frontmatter:** Included in `"preamble"` (`1..=(first_heading - 1)`)
//!   rather than emitted as a separate `"Frontmatter"` section, and skipped
//!   during heading scanning so YAML `# comments` and closing `---` never
//!   produce bogus headings.
//! - **CommonMark block rules:** Recognizes document-level ATX (`#`..`######`,
//!   `0..=3` leading spaces) and setext (`===`/`---`) headings, while skipping
//!   headings inside fenced code blocks, indented code blocks, blockquotes,
//!   list items, and HTML blocks. Drops empty headings (`# `, `## ##`) and
//!   collapses internal whitespace in titles.
//! - **Long preambles (`>800` tokens):** Does **not** emulate Autonomy's
//!   Tree-sitter `paragraphGroups` AST splitting. Instead, emits a single
//!   `"preamble"` section with [`AutonomyOutline::has_long_preamble`] set to
//!   `true` so downstream chunkers emit `#L<start>..<end>` line ranges and let
//!   Autonomy snap on disk.

/// Reserved section ID for lines before the first heading (or a headingless
/// file), matching `@active-context/contracts` `PREAMBLE_SECTION_ID`.
pub const PREAMBLE_SECTION_ID: &str = "preamble";

/// Estimated token threshold above which Autonomy splits a preamble into
/// synthetic `paragraphGroups` (`packages/folding/src/groups.ts`).
pub const LONG_PREAMBLE_TOKENS: usize = 800;

/// UTF-8 bytes per estimated token used by Autonomy's `groups.ts`.
pub const BYTES_PER_TOKEN: usize = 4;

/// A single section in an Autonomy-aligned Markdown outline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AutonomySection {
    /// Tree ID: `"preamble"` for pre-heading lines, `"1"`, `"2"`, … for root
    /// headings, `"1.1"`, `"2.1"`, … for nested headings.
    pub id: String,
    /// Heading rank (`1..=6`), or `0` for `"preamble"`.
    pub level: u8,
    /// Normalized heading title (`"Preamble"` for the preamble section).
    pub title: String,
    /// Ancestor heading titles followed by `self.title` (`["Preamble"]` for
    /// the preamble section).
    pub heading_path: Vec<String>,
    /// 1-indexed inclusive start line (matching `content.split('\n')`).
    pub start_line: usize,
    /// 1-indexed inclusive end line (matching `content.split('\n')`).
    pub end_line: usize,
    /// Number of direct child headings (`0` for preamble and leaf headings).
    pub child_count: usize,
    /// Estimated token count of this section's lines (`utf8_bytes.div_ceil(4)`).
    pub estimated_tokens: usize,
}

impl AutonomySection {
    /// Human-readable heading breadcrumb joined by `" > "`.
    pub fn section_path(&self) -> String {
        self.heading_path.join(" > ")
    }

    /// True if this section is the `"preamble"` section.
    pub fn is_preamble(&self) -> bool {
        self.id == PREAMBLE_SECTION_ID
    }
}

/// Complete Autonomy-aligned outline of a Markdown document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AutonomyOutline {
    /// All sections in document order: optional `"preamble"` followed by every
    /// document-level ATX or setext heading.
    pub sections: Vec<AutonomySection>,
    /// Number of real heading sections (excluding `"preamble"`).
    pub heading_count: usize,
    /// Total lines in `content` (`content.split('\n').count()`).
    pub total_lines: usize,
    /// Estimated token count of the full document (`content.len().div_ceil(4)`).
    pub note_tokens: usize,
    /// True when a preamble exists and its UTF-8 byte length exceeds
    /// `LONG_PREAMBLE_TOKENS * BYTES_PER_TOKEN` (`3200` bytes).
    pub has_long_preamble: bool,
}

impl AutonomyOutline {
    /// Returns the `"preamble"` section if present.
    pub fn preamble(&self) -> Option<&AutonomySection> {
        self.sections.first().filter(|s| s.is_preamble())
    }

    /// Returns only the heading sections (excluding `"preamble"`).
    pub fn headings(&self) -> &[AutonomySection] {
        if self.sections.first().is_some_and(AutonomySection::is_preamble) {
            &self.sections[1..]
        } else {
            &self.sections
        }
    }
}

/// Build an Autonomy-aligned outline for Markdown `content`.
pub fn autonomy_outline(content: &str) -> AutonomyOutline {
    let lines: Vec<&str> = content.split('\n').collect();
    let total_lines = lines.len();
    let note_tokens = content.len().div_ceil(BYTES_PER_TOKEN);

    let raw_headings = scan_document_headings(&lines);
    let heading_count = raw_headings.len();

    // Build heading tree IDs, heading_path, child_count, and non-overlapping
    // line spans matching `packages/folding/src/outline.ts:45-69`.
    let mut heading_sections: Vec<AutonomySection> = Vec::with_capacity(heading_count);
    let mut stack: Vec<(u8, usize)> = Vec::new();
    let mut roots: usize = 0;

    for (i, item) in raw_headings.iter().enumerate() {
        while stack.last().is_some_and(|&(lvl, _)| lvl >= item.level) {
            stack.pop();
        }

        let id = if let Some(&(_, parent_idx)) = stack.last() {
            let parent = &mut heading_sections[parent_idx];
            parent.child_count += 1;
            format!("{}.{}", parent.id, parent.child_count)
        } else {
            roots += 1;
            roots.to_string()
        };

        let mut heading_path: Vec<String> = stack
            .iter()
            .map(|&(_, idx)| heading_sections[idx].title.clone())
            .collect();
        heading_path.push(item.title.clone());

        let end_line = raw_headings
            .get(i + 1)
            .map_or(total_lines, |next| item.line.max(next.line - 1));
        let byte_len = slice_byte_len(&lines, item.line, end_line);

        heading_sections.push(AutonomySection {
            id,
            level: item.level,
            title: item.title.clone(),
            heading_path,
            start_line: item.line,
            end_line,
            child_count: 0,
            estimated_tokens: byte_len.div_ceil(BYTES_PER_TOKEN),
        });

        stack.push((item.level, heading_sections.len() - 1));
    }

    // Preamble covers 1..=(first_heading - 1), or 1..=total_lines when there
    // are no headings, matching `@active-context/contracts` `preambleRange`.
    let preamble_end = heading_sections
        .first()
        .map_or(total_lines, |first| first.start_line - 1);

    let mut sections = Vec::with_capacity(heading_count + usize::from(preamble_end >= 1));
    let mut has_long_preamble = false;

    if preamble_end >= 1 {
        let preamble_bytes = slice_byte_len(&lines, 1, preamble_end);
        has_long_preamble = preamble_bytes > LONG_PREAMBLE_TOKENS * BYTES_PER_TOKEN;
        sections.push(AutonomySection {
            id: PREAMBLE_SECTION_ID.to_string(),
            level: 0,
            title: "Preamble".to_string(),
            heading_path: vec!["Preamble".to_string()],
            start_line: 1,
            end_line: preamble_end,
            child_count: 0,
            estimated_tokens: preamble_bytes.div_ceil(BYTES_PER_TOKEN),
        });
    }

    sections.extend(heading_sections);

    AutonomyOutline {
        sections,
        heading_count,
        total_lines,
        note_tokens,
        has_long_preamble,
    }
}

/// Byte length of `lines[(start_line - 1)..end_line].join("\n")` without
/// allocating.
fn slice_byte_len(lines: &[&str], start_line: usize, end_line: usize) -> usize {
    if start_line == 0 || end_line < start_line {
        return 0;
    }
    let slice = &lines[(start_line - 1)..end_line];
    let text_bytes: usize = slice.iter().map(|l| l.len()).sum();
    text_bytes + slice.len().saturating_sub(1)
}

struct RawHeading {
    level: u8,
    title: String,
    line: usize,
}

#[derive(Clone, Copy)]
struct FenceState {
    ch: char,
    len: usize,
    /// Minimum column indent required for lines to stay inside this fence when
    /// the fence lives inside a list item (`0` for document-level fences).
    min_indent: usize,
}

#[derive(Clone, Copy)]
enum HtmlBlockEnd {
    /// Ends on a line containing `-->`.
    Comment,
    /// Ends on a line containing `?>`.
    ProcessingInstruction,
    /// Ends on a line containing `>`.
    Declaration,
    /// Ends on a line containing `]]>`.
    Cdata,
    /// Ends on a line containing a closing tag (`</pre>`, `</script>`, `</style>`).
    RawTag(&'static str),
    /// CommonMark type 6/7 block: ends on the next blank line.
    BlankLine,
}

struct ParagraphBuf {
    start_line: usize,
    lines: Vec<String>,
}

/// Scan document-level ATX and setext headings, skipping YAML frontmatter,
/// fenced code blocks, indented code blocks, blockquotes, list items, and HTML
/// blocks.
fn scan_document_headings(lines: &[&str]) -> Vec<RawHeading> {
    let mut headings = Vec::new();
    let start_idx = frontmatter_end_index(lines).map_or(0, |end_idx| end_idx + 1);

    let mut fence: Option<FenceState> = None;
    let mut html_block: Option<HtmlBlockEnd> = None;
    let mut list_indent: Option<usize> = None;
    let mut paragraph: Option<ParagraphBuf> = None;

    for (idx, raw) in lines.iter().enumerate().skip(start_idx) {
        let line_number = idx + 1;
        let line = raw.strip_suffix('\r').unwrap_or(raw);

        // Blank line handling.
        if is_blank(line) {
            paragraph = None;
            if matches!(html_block, Some(HtmlBlockEnd::BlankLine)) {
                html_block = None;
            }
            continue;
        }

        let (indent, rest) = leading_indent(line);

        // Active fenced code block.
        if let Some(active_fence) = fence {
            if active_fence.min_indent > 0 && indent < active_fence.min_indent {
                // Dedented out of the enclosing list item, which also closes
                // the nested fence; fall through to process this line.
                fence = None;
                list_indent = None;
            } else {
                let rel_indent = indent - active_fence.min_indent;
                if rel_indent <= 3
                    && is_closing_fence(rest, active_fence.ch, active_fence.len)
                {
                    fence = None;
                }
                continue;
            }
        }

        // Active HTML block.
        if let Some(end_kind) = html_block {
            if html_block_closes_on_line(line, end_kind) {
                html_block = None;
            }
            continue;
        }

        // Active list item continuation (tight or loose).
        if let Some(min_indent) = list_indent {
            if indent >= min_indent {
                // Inside the list item: track any nested fenced code block so
                // lines inside it don't get misread if dedented, and never emit
                // headings from inside list items.
                let rel_indent = indent - min_indent;
                if rel_indent <= 3
                    && let Some((ch, len)) = parse_opening_fence(rest)
                {
                    fence = Some(FenceState {
                        ch,
                        len,
                        min_indent,
                    });
                }
                continue;
            }
            // Dedented below list item content column: the list ends unless
            // this line starts a new list item at document level (handled below).
            list_indent = None;
        }

        // Indented code block (4+ columns) when not continuing a paragraph.
        if indent >= 4 {
            if let Some(para) = &mut paragraph {
                para.lines.push(rest.to_string());
            }
            continue;
        }

        // Setext heading underline (only valid immediately after a paragraph).
        if let Some(para) = &paragraph
            && let Some(level) = parse_setext_underline(rest)
        {
            let title = normalize_whitespace(&para.lines.join(" "));
            if !title.is_empty() {
                headings.push(RawHeading {
                    level,
                    title,
                    line: para.start_line,
                });
            }
            paragraph = None;
            continue;
        }

        // Fenced code block opening at document level.
        if let Some((ch, len)) = parse_opening_fence(rest) {
            paragraph = None;
            fence = Some(FenceState {
                ch,
                len,
                min_indent: 0,
            });
            continue;
        }

        // ATX heading at document level.
        if let Some((level, title)) = parse_atx_heading(rest) {
            paragraph = None;
            if !title.is_empty() {
                headings.push(RawHeading {
                    level,
                    title,
                    line: line_number,
                });
            }
            continue;
        }

        // Thematic break (`---`, `***`, `___`).
        if is_thematic_break(rest) {
            paragraph = None;
            continue;
        }

        // Blockquote (`>`).
        if rest.starts_with('>') {
            paragraph = None;
            continue;
        }

        // List item marker (`- `, `* `, `+ `, `1. `, `1) `).
        if let Some(content_indent) = parse_list_marker(indent, rest) {
            paragraph = None;
            list_indent = Some(content_indent);
            continue;
        }

        // HTML block opening.
        if let Some(end_kind) = parse_html_block_start(rest) {
            paragraph = None;
            if !html_block_closes_on_line(line, end_kind) {
                html_block = Some(end_kind);
            }
            continue;
        }

        // Ordinary paragraph line.
        match &mut paragraph {
            Some(para) => para.lines.push(rest.to_string()),
            None => {
                paragraph = Some(ParagraphBuf {
                    start_line: line_number,
                    lines: vec![rest.to_string()],
                });
            }
        }
    }

    headings
}

/// If `lines` begins with a delimited YAML frontmatter block (`---` on line 1,
/// closed by `---` or `...` on a subsequent line), returns the 0-based index of
/// the closing delimiter line.
fn frontmatter_end_index(lines: &[&str]) -> Option<usize> {
    let first = lines.first()?.strip_suffix('\r').unwrap_or(lines[0]);
    if first != "---" {
        return None;
    }
    for (idx, raw) in lines.iter().enumerate().skip(1) {
        let line = raw.strip_suffix('\r').unwrap_or(raw);
        if line == "---" || line == "..." {
            return Some(idx);
        }
    }
    None
}

fn is_blank(line: &str) -> bool {
    line.bytes().all(|b| b == b' ' || b == b'\t')
}

/// Compute leading indentation in CommonMark columns (tab advances to next
/// multiple of 4) and return the slice starting at the first non-whitespace
/// character.
fn leading_indent(line: &str) -> (usize, &str) {
    let mut col = 0usize;
    let mut byte_idx = 0usize;
    for (idx, ch) in line.char_indices() {
        match ch {
            ' ' => {
                col += 1;
                byte_idx = idx + 1;
            }
            '\t' => {
                col += 4 - (col % 4);
                byte_idx = idx + 1;
            }
            _ => {
                return (col, &line[byte_idx..]);
            }
        }
    }
    (col, "")
}

/// Parse a CommonMark opening fenced code block (` ``` ` or `~~~`, 3+ chars).
/// Backtick fence info strings may not contain backticks.
fn parse_opening_fence(rest: &str) -> Option<(char, usize)> {
    let ch = rest.chars().next()?;
    if ch != '`' && ch != '~' {
        return None;
    }
    let len = rest.bytes().take_while(|&b| b == ch as u8).count();
    if len < 3 {
        return None;
    }
    let info = &rest[len..];
    if ch == '`' && info.contains('`') {
        return None;
    }
    Some((ch, len))
}

/// True if `rest` is a valid closing fence for `(ch, min_len)`: at least
/// `min_len` repetitions of `ch` followed only by optional spaces/tabs.
fn is_closing_fence(rest: &str, ch: char, min_len: usize) -> bool {
    let len = rest.bytes().take_while(|&b| b == ch as u8).count();
    if len < min_len {
        return false;
    }
    rest[len..].bytes().all(|b| b == b' ' || b == b'\t')
}

/// Parse an ATX heading (`#`..`######` followed by space, tab, or EOL) and
/// normalize its title to match Autonomy's `markdown.ts:34`.
fn parse_atx_heading(rest: &str) -> Option<(u8, String)> {
    let hash_count = rest.bytes().take_while(|&b| b == b'#').count();
    if hash_count == 0 || hash_count > 6 {
        return None;
    }
    let after = &rest[hash_count..];
    let raw_content = if after.is_empty() {
        ""
    } else if after.starts_with(' ') || after.starts_with('\t') {
        after.trim_start_matches([' ', '\t'])
    } else {
        return None;
    };

    // Match `markdown.ts:34`:
    // `.replace(/[ \t]+#+[ \t]*$/, "").replace(/^#+[ \t]*$/, "").replace(/\s+/g, " ").trim()`
    let stripped = strip_atx_closing_hashes(raw_content);
    let title = normalize_whitespace(stripped);
    Some((hash_count as u8, title))
}

fn strip_atx_closing_hashes(content: &str) -> &str {
    let trimmed_right = content.trim_end_matches([' ', '\t']);
    let without_hashes = trimmed_right.trim_end_matches('#');
    if without_hashes.len() == trimmed_right.len() {
        return content;
    }
    if without_hashes.is_empty() {
        return "";
    }
    if without_hashes.ends_with([' ', '\t']) {
        without_hashes.trim_end_matches([' ', '\t'])
    } else {
        content
    }
}

fn normalize_whitespace(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for word in text.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}

/// Parse a setext heading underline (`===` -> H1, `---` -> H2): 1+ of the same
/// character followed only by optional spaces/tabs.
fn parse_setext_underline(rest: &str) -> Option<u8> {
    let first = rest.as_bytes().first().copied()?;
    if first != b'=' && first != b'-' {
        return None;
    }
    let run_len = rest.bytes().take_while(|&b| b == first).count();
    if rest[run_len..].bytes().all(|b| b == b' ' || b == b'\t') {
        Some(if first == b'=' { 1 } else { 2 })
    } else {
        None
    }
}

/// True if `rest` is a CommonMark thematic break: 3+ of `-`, `*`, or `_` with
/// only optional spaces/tabs between/after them.
fn is_thematic_break(rest: &str) -> bool {
    let Some(first) = rest.as_bytes().first().copied() else {
        return false;
    };
    if first != b'-' && first != b'*' && first != b'_' {
        return false;
    }
    let mut count = 0usize;
    for b in rest.bytes() {
        if b == first {
            count += 1;
        } else if b != b' ' && b != b'\t' {
            return false;
        }
    }
    count >= 3
}

/// Parse a CommonMark unordered (`-`, `*`, `+`) or ordered (`1.`, `1)`) list
/// marker and return the content column indent of the list item.
fn parse_list_marker(indent: usize, rest: &str) -> Option<usize> {
    let bytes = rest.as_bytes();
    let first = *bytes.first()?;

    let marker_len = if first == b'-' || first == b'*' || first == b'+' {
        1
    } else if first.is_ascii_digit() {
        let digits = bytes.iter().take_while(|b| b.is_ascii_digit()).count();
        if digits == 0 || digits > 9 {
            return None;
        }
        let delim = *bytes.get(digits)?;
        if delim != b'.' && delim != b')' {
            return None;
        }
        digits + 1
    } else {
        return None;
    };

    let after = &rest[marker_len..];
    if after.is_empty() {
        return Some(indent + marker_len + 1);
    }

    let first_after = after.as_bytes()[0];
    if first_after != b' ' && first_after != b'\t' {
        return None;
    }

    let (spaces_after, after_ws) = leading_indent(after);
    if after_ws.is_empty() || spaces_after > 4 {
        Some(indent + marker_len + 1)
    } else {
        Some(indent + marker_len + spaces_after)
    }
}

/// CommonMark HTML block type 1–6 start detection.
fn parse_html_block_start(rest: &str) -> Option<HtmlBlockEnd> {
    if !rest.starts_with('<') {
        return None;
    }
    if rest.starts_with("<!--") {
        return Some(HtmlBlockEnd::Comment);
    }
    if rest.starts_with("<?") {
        return Some(HtmlBlockEnd::ProcessingInstruction);
    }
    if rest.starts_with("<![CDATA[") {
        return Some(HtmlBlockEnd::Cdata);
    }
    if rest.len() >= 3 && rest.starts_with("<!") && rest.as_bytes()[2].is_ascii_uppercase() {
        return Some(HtmlBlockEnd::Declaration);
    }

    let after_lt = &rest[1..];
    let is_closing = after_lt.starts_with('/');
    let tag_start = if is_closing { &after_lt[1..] } else { after_lt };
    let tag_len = tag_start
        .bytes()
        .take_while(|b| b.is_ascii_alphanumeric() || *b == b'-')
        .count();
    if tag_len == 0 {
        return None;
    }
    let tag = &tag_start[..tag_len];
    let after_tag = &tag_start[tag_len..];
    let valid_boundary = after_tag.is_empty()
        || after_tag.starts_with([' ', '\t', '>'])
        || after_tag.starts_with("/>");
    if !valid_boundary {
        return None;
    }

    if !is_closing {
        if tag.eq_ignore_ascii_case("pre") {
            return Some(HtmlBlockEnd::RawTag("</pre>"));
        }
        if tag.eq_ignore_ascii_case("script") {
            return Some(HtmlBlockEnd::RawTag("</script>"));
        }
        if tag.eq_ignore_ascii_case("style") {
            return Some(HtmlBlockEnd::RawTag("</style>"));
        }
    }

    // Type 6 block tags (can interrupt paragraphs).
    const TYPE6_TAGS: &[&str] = &[
        "address",
        "article",
        "aside",
        "base",
        "basefont",
        "blockquote",
        "body",
        "caption",
        "center",
        "col",
        "colgroup",
        "dd",
        "details",
        "dialog",
        "dir",
        "div",
        "dl",
        "dt",
        "fieldset",
        "figcaption",
        "figure",
        "footer",
        "form",
        "frame",
        "frameset",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "head",
        "header",
        "hr",
        "html",
        "iframe",
        "legend",
        "li",
        "link",
        "main",
        "menu",
        "menuitem",
        "nav",
        "noframes",
        "ol",
        "optgroup",
        "option",
        "p",
        "param",
        "search",
        "section",
        "summary",
        "table",
        "tbody",
        "td",
        "tfoot",
        "th",
        "thead",
        "title",
        "tr",
        "track",
        "ul",
    ];
    if TYPE6_TAGS.iter().any(|t| tag.eq_ignore_ascii_case(t)) {
        return Some(HtmlBlockEnd::BlankLine);
    }

    None
}

fn html_block_closes_on_line(line: &str, kind: HtmlBlockEnd) -> bool {
    match kind {
        HtmlBlockEnd::Comment => line.contains("-->"),
        HtmlBlockEnd::ProcessingInstruction => line.contains("?>"),
        HtmlBlockEnd::Declaration => line.contains('>'),
        HtmlBlockEnd::Cdata => line.contains("]]>"),
        HtmlBlockEnd::RawTag(closing) => line.to_ascii_lowercase().contains(closing),
        HtmlBlockEnd::BlankLine => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_preamble_threshold_is_exact_at_3200_bytes() {
        let exact = format!("{}\n# Heading\n", "a".repeat(3200));
        let outline_exact = autonomy_outline(&exact);
        assert!(!outline_exact.has_long_preamble);
        assert_eq!(outline_exact.preamble().unwrap().estimated_tokens, 800);

        let over = format!("{}\n# Heading\n", "a".repeat(3201));
        let outline_over = autonomy_outline(&over);
        assert!(outline_over.has_long_preamble);
        assert_eq!(outline_over.preamble().unwrap().estimated_tokens, 801);
    }

    #[test]
    fn section_path_joins_ancestor_chain() {
        let outline = autonomy_outline("# Root\n## Child\n### Leaf\n");
        let leaf = &outline.headings()[2];
        assert_eq!(leaf.id, "1.1.1");
        assert_eq!(leaf.section_path(), "Root > Child > Leaf");
    }
}
