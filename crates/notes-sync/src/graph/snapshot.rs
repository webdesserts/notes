//! Immutable two-tier (`Note` + `Section`) reverse-CSR graph snapshot.
//!
//! Represents the vault link graph with dense `u32` node IDs partitioned into
//! two contiguous ranges:
//!
//! - `Note` nodes: `[0 .. note_count)`
//! - `Section` nodes: `[note_count .. note_count + section_count)`
//!
//! Edges are stored in reverse-CSR format (`rev_offsets`, `rev_sources`,
//! `rev_weights`) for cache-friendly `<3 ms` 1-pass Personalized PageRank
//! power iteration, alongside precomputed `out_weight_default` sums for the
//! default-exclusion fast path (`["archive/", "private/"]`).

// Public surface consumed by Slice N4b (`index::query::retrieve`) and graph tests.
#![allow(dead_code)]

use std::collections::{HashMap, HashSet};
use std::path::Path;

use notes_core::{
    AutonomySection, LocatedWikiLink, autonomy_outline, parse_wiki_links_with_lines,
};

use crate::tools::common::normalize_vault_path;

/// Default folder prefixes excluded from search, recommend, and two-tier PPR.
/// `personal/` intentionally stays searchable by default.
pub const DEFAULT_EXCLUDED_FOLDERS: [&str; 2] = ["archive/", "private/"];

/// Forward wiki-link edge weight (`SourceSection -> TargetSection` or `TargetNote`).
pub const W_FORWARD_LINK: f32 = 1.0;

/// Reverse backlink edge weight (`TargetSection -> SourceSection` or `TargetNote -> SourceSection`).
pub const W_BACKLINK: f32 = 0.7;

/// Attenuated upward containment edge weight (`Section -> ParentNote`).
pub const W_CONTAIN_UP: f32 = 0.25;

/// Total hub-dampened downward containment budget (`ParentNote -> Section`).
/// Split evenly across a note's `M` sections (`W_CONTAIN_DOWN / M`).
pub const W_CONTAIN_DOWN: f32 = 0.35;

/// Section metadata used to construct a [`GraphSnapshot`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphSectionInput {
    /// Autonomy tree section ID (`"preamble"`, `"1"`, `"1.1"`, ...).
    pub section_id: String,
    /// Human-readable heading breadcrumb (`"Preamble"` or `"H2 > H3"`).
    pub section_path: String,
    /// 1-based inclusive start line.
    pub start_line: usize,
    /// 1-based inclusive end line.
    pub end_line: usize,
    /// Estimated token count of this section.
    pub section_tokens: usize,
}

/// Section-originated raw wiki-link used to construct a [`GraphSnapshot`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphLinkInput {
    /// Source section ID within the owning note (`"preamble"`, `"1.1"`, ...).
    pub source_section_id: String,
    /// Raw wiki-link target before splitting on `#` (and without `|alias`).
    pub raw_target: String,
}

/// Note input (sections + section-originated links) for building a [`GraphSnapshot`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphNoteInput {
    /// Vault-relative POSIX path (e.g. `"plans/unified-search.md"`).
    pub path: String,
    /// Addressable outline sections in document order.
    pub sections: Vec<GraphSectionInput>,
    /// Wiki-links attributed to their originating sections.
    pub links: Vec<GraphLinkInput>,
}

impl GraphNoteInput {
    /// Parse Markdown `content` using `notes_core::autonomy_outline` and
    /// `notes_core::parse_wiki_links_with_lines`, attributing every wiki-link
    /// to its enclosing section.
    pub fn from_markdown(path: impl Into<String>, content: &str) -> Self {
        let normalized_path = normalize_vault_path(&path.into());
        let outline = autonomy_outline(content);
        let located_links = parse_wiki_links_with_lines(content);

        let sections: Vec<GraphSectionInput> = outline
            .sections
            .iter()
            .map(section_input_from_autonomy)
            .collect();

        let links: Vec<GraphLinkInput> = located_links
            .into_iter()
            .filter_map(|link| {
                let source_section_id =
                    section_id_for_line(&outline.sections, link.line)?.to_string();
                Some(GraphLinkInput {
                    source_section_id,
                    raw_target: link.raw_target,
                })
            })
            .collect();

        Self {
            path: normalized_path,
            sections,
            links,
        }
    }

    /// Build a minimal single-section fallback note entry when only legacy
    /// note-level link targets are available (e.g. `GraphIndex::update_note`).
    pub(crate) fn from_legacy_links(path: impl Into<String>, links: &HashSet<String>) -> Self {
        let normalized_path = normalize_vault_path(&path.into());
        let mut sorted_links: Vec<GraphLinkInput> = links
            .iter()
            .map(|target| GraphLinkInput {
                source_section_id: "preamble".to_string(),
                raw_target: target.clone(),
            })
            .collect();
        sorted_links.sort_by(|a, b| a.raw_target.cmp(&b.raw_target));

        Self {
            path: normalized_path,
            sections: vec![GraphSectionInput {
                section_id: "preamble".to_string(),
                section_path: "Preamble".to_string(),
                start_line: 1,
                end_line: 1,
                section_tokens: 0,
            }],
            links: sorted_links,
        }
    }
}

/// Metadata for a `Note` node in [`GraphSnapshot`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NoteNode {
    /// Vault-relative POSIX path (e.g. `"plans/unified-search.md"`).
    pub path: String,
    /// File stem without `.md` extension (e.g. `"unified-search"`).
    pub name: String,
    /// Lowercased vault-relative path for case-insensitive folder prefix checks.
    pub normalized_lower_path: String,
    /// Whether this note is excluded under [`DEFAULT_EXCLUDED_FOLDERS`].
    pub default_excluded: bool,
    /// Start index (inclusive) in [`GraphSnapshot::sections`].
    pub section_start: u32,
    /// End index (exclusive) in [`GraphSnapshot::sections`].
    pub section_end: u32,
}

impl NoteNode {
    /// Number of sections belonging to this note.
    pub fn section_count(&self) -> usize {
        (self.section_end - self.section_start) as usize
    }
}

/// Metadata for a `Section` node in [`GraphSnapshot`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SectionNode {
    /// Parent note index (`0..note_count`, identical to the parent's dense node ID).
    pub note_idx: u32,
    /// Autonomy tree section ID (`"preamble"`, `"1"`, `"1.1"`, ...).
    pub section_id: String,
    /// Human-readable heading breadcrumb (`"Preamble"` or `"H2 > H3"`).
    pub section_path: String,
    /// Lowercased, whitespace-collapsed heading segments for `#Heading` resolution.
    pub normalized_segments: Vec<String>,
    /// 1-based inclusive start line.
    pub start_line: usize,
    /// 1-based inclusive end line.
    pub end_line: usize,
    /// Estimated token count of this section.
    pub section_tokens: usize,
    /// Mirrors parent note's `default_excluded` flag.
    pub default_excluded: bool,
}

/// Resolved target of a seed or reference string against [`GraphSnapshot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResolvedGraphNode {
    /// Note-level node ID (`0..note_count`).
    Note(u32),
    /// Section-level node ID (`note_count..node_count + section_count`).
    Section(u32),
}

impl ResolvedGraphNode {
    /// Return the underlying dense node ID.
    pub fn node_id(self) -> u32 {
        match self {
            Self::Note(id) | Self::Section(id) => id,
        }
    }
}

/// Immutable, generation-stamped two-tier (`Note` + `Section`) reverse-CSR graph.
#[derive(Debug, Clone)]
pub struct GraphSnapshot {
    generation: u64,
    notes: Vec<NoteNode>,
    sections: Vec<SectionNode>,
    path_to_note: HashMap<String, u32>,
    name_to_notes: HashMap<String, Vec<u32>>,
    /// Reverse-CSR row pointers (length `node_count() + 1`).
    rev_offsets: Vec<u32>,
    /// Reverse-CSR incoming source node IDs (length `edge_count()`).
    rev_sources: Vec<u32>,
    /// Reverse-CSR incoming edge weights (length `edge_count()`).
    rev_weights: Vec<f32>,
    /// Precomputed outgoing edge weight sum for each node under default exclusions
    /// (`["archive/", "private/"]`, `include_folders.is_empty()`).
    /// Only edges `(u -> v)` where both `u` and `v` are allowed by default are summed.
    out_weight_default: Vec<f32>,
}

impl GraphSnapshot {
    /// Construct an empty snapshot at generation `0`.
    pub fn empty() -> Self {
        Self {
            generation: 0,
            notes: Vec::new(),
            sections: Vec::new(),
            path_to_note: HashMap::new(),
            name_to_notes: HashMap::new(),
            rev_offsets: vec![0],
            rev_sources: Vec::new(),
            rev_weights: Vec::new(),
            out_weight_default: Vec::new(),
        }
    }

    /// Build an immutable two-tier reverse-CSR snapshot from note inputs.
    pub fn from_notes(generation: u64, inputs: &[GraphNoteInput]) -> Self {
        let mut sorted_inputs: Vec<&GraphNoteInput> = inputs.iter().collect();
        sorted_inputs.sort_by(|a, b| a.path.cmp(&b.path));

        let mut notes = Vec::with_capacity(sorted_inputs.len());
        let mut sections = Vec::new();
        let mut path_to_note = HashMap::with_capacity(sorted_inputs.len());
        let mut name_to_notes: HashMap<String, Vec<u32>> = HashMap::new();

        for input in &sorted_inputs {
            let path = normalize_vault_path(&input.path);
            if path.is_empty() || path_to_note.contains_key(&path) {
                continue;
            }
            let note_idx = notes.len() as u32;
            let name = file_stem_from_path(&path);
            let normalized_lower_path = path.to_ascii_lowercase();
            let default_excluded = is_default_excluded_lower(&normalized_lower_path);

            let section_start = sections.len() as u32;
            for sec in &input.sections {
                sections.push(SectionNode {
                    note_idx,
                    section_id: sec.section_id.clone(),
                    section_path: sec.section_path.clone(),
                    normalized_segments: normalize_heading_segments(&sec.section_path),
                    start_line: sec.start_line,
                    end_line: sec.end_line,
                    section_tokens: sec.section_tokens,
                    default_excluded,
                });
            }
            let section_end = sections.len() as u32;

            notes.push(NoteNode {
                path: path.clone(),
                name: name.clone(),
                normalized_lower_path,
                default_excluded,
                section_start,
                section_end,
            });
            path_to_note.insert(path, note_idx);
            name_to_notes.entry(name).or_default().push(note_idx);
        }

        let note_count = notes.len();
        let section_count = sections.len();
        let total_nodes = note_count + section_count;

        // Collect directed edges as (target_v, source_u, weight) so sorting groups
        // incoming edges by target node for reverse-CSR construction.
        let mut raw_edges: Vec<(u32, u32, f32)> = Vec::with_capacity(section_count * 3);

        // 1. Hub-dampened containment edges: Section <-> ParentNote.
        for (n_idx, note) in notes.iter().enumerate() {
            let m = note.section_count();
            if m == 0 {
                continue;
            }
            let note_node = n_idx as u32;
            let w_down = W_CONTAIN_DOWN / (m as f32);
            for sec_idx in note.section_start..note.section_end {
                let sec_node = (note_count as u32) + sec_idx;
                // Section -> ParentNote (upward attenuated)
                raw_edges.push((note_node, sec_node, W_CONTAIN_UP));
                // ParentNote -> Section (downward hub-dampened)
                raw_edges.push((sec_node, note_node, w_down));
            }
        }

        // 2. Section-originated `#`-safe wiki-link edges + reverse backlinks.
        for input in &sorted_inputs {
            let source_path = normalize_vault_path(&input.path);
            let Some(&source_note_idx) = path_to_note.get(&source_path) else {
                continue;
            };
            let source_note = &notes[source_note_idx as usize];

            for link in &input.links {
                let Some(source_sec_node) = find_section_node_by_id(
                    source_note,
                    &sections,
                    note_count,
                    &link.source_section_id,
                ) else {
                    continue;
                };

                let targets = resolve_wiki_link_targets(
                    source_note_idx,
                    &link.raw_target,
                    &notes,
                    &sections,
                    &path_to_note,
                    &name_to_notes,
                    note_count,
                );

                for target in targets {
                    let target_node = target.node_id();
                    if target_node == source_sec_node {
                        continue;
                    }
                    // Skip page-level self-links (Section -> own ParentNote) so they
                    // do not inflate containment mass.
                    if target_node == source_note_idx {
                        continue;
                    }
                    // Forward edge: SourceSection -> Target
                    raw_edges.push((target_node, source_sec_node, W_FORWARD_LINK));
                    // Reverse backlink: Target -> SourceSection
                    raw_edges.push((source_sec_node, target_node, W_BACKLINK));
                }
            }
        }

        // Sort by (target_v, source_u) and deduplicate parallel edges keeping max weight.
        raw_edges.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut deduped_edges: Vec<(u32, u32, f32)> = Vec::with_capacity(raw_edges.len());
        for (v, u, w) in raw_edges {
            if let Some(last) = deduped_edges.last_mut()
                && last.0 == v
                && last.1 == u
            {
                if w > last.2 {
                    last.2 = w;
                }
            } else {
                deduped_edges.push((v, u, w));
            }
        }

        // Build reverse-CSR and default-exclusion outgoing weight sums.
        let mut rev_offsets = vec![0u32; total_nodes + 1];
        for &(v, _, _) in &deduped_edges {
            rev_offsets[(v as usize) + 1] += 1;
        }
        for i in 1..=total_nodes {
            rev_offsets[i] += rev_offsets[i - 1];
        }

        let mut rev_sources = Vec::with_capacity(deduped_edges.len());
        let mut rev_weights = Vec::with_capacity(deduped_edges.len());
        let mut out_weight_default = vec![0.0f32; total_nodes];

        for (v, u, w) in deduped_edges {
            rev_sources.push(u);
            rev_weights.push(w);

            let u_excluded = node_default_excluded(u as usize, &notes, &sections);
            let v_excluded = node_default_excluded(v as usize, &notes, &sections);
            if !u_excluded && !v_excluded {
                out_weight_default[u as usize] += w;
            }
        }

        Self {
            generation,
            notes,
            sections,
            path_to_note,
            name_to_notes,
            rev_offsets,
            rev_sources,
            rev_weights,
            out_weight_default,
        }
    }

    /// Monotonic generation stamp of this immutable snapshot.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Number of `Note` nodes (`[0 .. note_count)`).
    pub fn note_count(&self) -> usize {
        self.notes.len()
    }

    /// Number of `Section` nodes (`[note_count .. note_count + section_count)`).
    pub fn section_count(&self) -> usize {
        self.sections.len()
    }

    /// Total number of nodes (`note_count + section_count`).
    pub fn node_count(&self) -> usize {
        self.notes.len() + self.sections.len()
    }

    /// Total number of directed edges in the reverse-CSR.
    pub fn edge_count(&self) -> usize {
        self.rev_sources.len()
    }

    /// Slice of all `Note` nodes.
    pub fn notes(&self) -> &[NoteNode] {
        &self.notes
    }

    /// Slice of all `Section` nodes.
    pub fn sections(&self) -> &[SectionNode] {
        &self.sections
    }

    /// Look up a `Note` node index by exact vault-relative path.
    pub fn note_index(&self, path: &str) -> Option<u32> {
        let normalized = normalize_vault_path(path);
        self.path_to_note.get(&normalized).copied()
    }

    /// Look up all `Note` node indices sharing a file stem.
    pub fn notes_for_name(&self, stem: &str) -> Option<&[u32]> {
        self.name_to_notes.get(stem).map(Vec::as_slice)
    }

    /// Look up a `Section` dense node ID given `(note_idx, section_id)`.
    pub fn section_node_id(&self, note_idx: u32, section_id: &str) -> Option<u32> {
        let note = self.notes.get(note_idx as usize)?;
        find_section_node_by_id(note, &self.sections, self.notes.len(), section_id)
    }

    /// Convert a dense `Section` node ID (`>= note_count`) into its [`SectionNode`].
    pub fn section_by_node_id(&self, node_id: u32) -> Option<&SectionNode> {
        let idx = (node_id as usize).checked_sub(self.notes.len())?;
        self.sections.get(idx)
    }

    /// Convert a `Note` node ID (`< note_count`) into its [`NoteNode`].
    pub fn note_by_id(&self, node_id: u32) -> Option<&NoteNode> {
        self.notes.get(node_id as usize)
    }

    /// Return all `Section` dense node IDs belonging to `note_idx`.
    pub fn note_section_node_ids(&self, note_idx: u32) -> std::ops::Range<u32> {
        let Some(note) = self.notes.get(note_idx as usize) else {
            return 0..0;
        };
        let base = self.notes.len() as u32;
        (base + note.section_start)..(base + note.section_end)
    }

    /// Reverse-CSR row pointers (length `node_count() + 1`).
    pub(crate) fn rev_offsets(&self) -> &[u32] {
        &self.rev_offsets
    }

    /// Reverse-CSR incoming source node IDs.
    pub(crate) fn rev_sources(&self) -> &[u32] {
        &self.rev_sources
    }

    /// Reverse-CSR incoming edge weights.
    pub(crate) fn rev_weights(&self) -> &[f32] {
        &self.rev_weights
    }

    /// Precomputed outgoing edge weight sums under default exclusions.
    pub(crate) fn out_weight_default(&self) -> &[f32] {
        &self.out_weight_default
    }

    /// Resolve a `#`-safe seed or target reference into dense graph node(s).
    ///
    /// Handles:
    /// - Filenames containing `#` (e.g. `projects/Queue #7 & #8.md` or
    ///   `projects/Queue #7 & #8.md#2.1`) by resolving the full target against
    ///   known notes before splitting on `#` from right to left.
    /// - Optional `notes:` URI prefix and `|alias` suffix.
    /// - Section selectors: exact `section_id` (`#2.1`, `#preamble`),
    ///   line-range (`#L10..25`), or heading suffix (`#Summary`, `#H2 > H3`).
    pub fn resolve_seed_ref(&self, raw_ref: &str) -> Vec<ResolvedGraphNode> {
        let cleaned = strip_notes_prefix_and_alias(raw_ref);
        if cleaned.is_empty() {
            return Vec::new();
        }

        // 1. Try full target with no `#` split first (`#`-safe for filenames with `#`).
        let full_notes = resolve_note_indices(cleaned, &self.path_to_note, &self.name_to_notes);
        if !full_notes.is_empty() {
            return full_notes
                .into_iter()
                .map(ResolvedGraphNode::Note)
                .collect();
        }

        // 2. Try splitting at each `#` from right to left.
        for (pos, _) in cleaned.rmatch_indices('#') {
            let note_part = cleaned[..pos].trim();
            let selector = cleaned[pos + 1..].trim();
            if note_part.is_empty() {
                continue;
            }
            let matched_notes =
                resolve_note_indices(note_part, &self.path_to_note, &self.name_to_notes);
            if matched_notes.is_empty() {
                continue;
            }

            let mut resolved = Vec::new();
            for note_idx in matched_notes {
                let sec_nodes = self.resolve_selector_on_note(note_idx, selector);
                if sec_nodes.is_empty() {
                    resolved.push(ResolvedGraphNode::Note(note_idx));
                } else {
                    for sec_node in sec_nodes {
                        resolved.push(ResolvedGraphNode::Section(sec_node));
                    }
                }
            }
            return resolved;
        }

        Vec::new()
    }

    /// Resolve `#`-safe `exclude_sections` entries (e.g. `"plans/big.md#1.1"`,
    /// `"projects/Queue #7 & #8.md#2.1"`, `"plans/big.md#L10..30"`) into dense
    /// `Section` node IDs.
    pub fn resolve_exclude_sections(&self, exclude_sections: &[String]) -> HashSet<u32> {
        let mut excluded = HashSet::new();
        for entry in exclude_sections {
            let cleaned = strip_notes_prefix_and_alias(entry);
            if cleaned.is_empty() {
                continue;
            }
            for (pos, _) in cleaned.rmatch_indices('#') {
                let note_part = cleaned[..pos].trim();
                let selector = cleaned[pos + 1..].trim();
                if note_part.is_empty() || selector.is_empty() {
                    continue;
                }
                let matched_notes =
                    resolve_note_indices(note_part, &self.path_to_note, &self.name_to_notes);
                if matched_notes.is_empty() {
                    continue;
                }
                for note_idx in matched_notes {
                    for sec_node in self.resolve_selector_on_note(note_idx, selector) {
                        excluded.insert(sec_node);
                    }
                }
                break;
            }
        }
        excluded
    }

    /// Resolve a selector (`section_id`, `L<start>..<end>`, or heading path) on a
    /// specific note into dense `Section` node ID(s).
    fn resolve_selector_on_note(&self, note_idx: u32, selector: &str) -> Vec<u32> {
        if selector.is_empty() || selector.starts_with('^') {
            return Vec::new();
        }
        let Some(note) = self.notes.get(note_idx as usize) else {
            return Vec::new();
        };

        // 1. Exact `section_id` match (e.g. "2.1", "preamble").
        if let Some(sec_node) =
            find_section_node_by_id(note, &self.sections, self.notes.len(), selector)
        {
            return vec![sec_node];
        }

        // 2. Line-range selector (`L10..25` or `L10`).
        if let Some((start_line, end_line)) = parse_line_range_selector(selector) {
            let base = self.notes.len() as u32;
            let mut matched = Vec::new();
            for sec_idx in note.section_start..note.section_end {
                let sec = &self.sections[sec_idx as usize];
                if sec.start_line <= end_line && sec.end_line >= start_line {
                    matched.push(base + sec_idx);
                }
            }
            return matched;
        }

        // 3. Heading suffix match (case-insensitive, whitespace-normalized).
        if let Some(sec_node) =
            resolve_heading_on_note(note, &self.sections, self.notes.len(), selector)
        {
            return vec![sec_node];
        }

        Vec::new()
    }

    /// Build a dense `allowed` mask (`len == node_count()`) for the given
    /// `excluded_folders` and `include_folders` lists.
    ///
    /// Also returns whether the precomputed [`Self::out_weight_default`] fast
    /// path is valid (`true` ONLY when `include_folders.is_empty()` and
    /// `excluded_folders` matches [`DEFAULT_EXCLUDED_FOLDERS`]).
    pub(crate) fn build_allowed_mask(
        &self,
        excluded_folders: &[String],
        include_folders: &[String],
    ) -> (Vec<bool>, bool) {
        let use_default_fast_path =
            include_folders.is_empty() && is_exact_default_exclusions(excluded_folders);

        let total = self.node_count();
        let mut allowed = Vec::with_capacity(total);

        if use_default_fast_path {
            for note in &self.notes {
                allowed.push(!note.default_excluded);
            }
            for sec in &self.sections {
                allowed.push(!sec.default_excluded);
            }
            return (allowed, true);
        }

        let norm_excluded: Vec<String> = excluded_folders
            .iter()
            .filter_map(|f| normalize_folder_prefix(f))
            .collect();
        let norm_included: Vec<String> = include_folders
            .iter()
            .map(|f| normalize_vault_path(f).to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect();

        let mut note_allowed = Vec::with_capacity(self.notes.len());
        for note in &self.notes {
            let is_excluded = norm_excluded
                .iter()
                .any(|prefix| note.normalized_lower_path.starts_with(prefix));
            let is_opted_in = is_excluded
                && norm_included.iter().any(|inc| {
                    note.normalized_lower_path == *inc
                        || note
                            .normalized_lower_path
                            .strip_prefix(inc.as_str())
                            .is_some_and(|rest| rest.starts_with('/'))
                });
            let ok = !is_excluded || is_opted_in;
            note_allowed.push(ok);
            allowed.push(ok);
        }
        for sec in &self.sections {
            allowed.push(note_allowed[sec.note_idx as usize]);
        }

        (allowed, false)
    }
}

/// Normalize a folder prefix to lowercase with a trailing `/` (returns `None`
/// for empty/root inputs so an empty string can never bypass exclusions).
pub(crate) fn normalize_folder_prefix(raw: &str) -> Option<String> {
    let normalized = normalize_vault_path(raw);
    if normalized.is_empty() {
        return None;
    }
    Some(format!("{}/", normalized.to_ascii_lowercase()))
}

fn is_default_excluded_lower(normalized_lower_path: &str) -> bool {
    DEFAULT_EXCLUDED_FOLDERS
        .iter()
        .any(|prefix| normalized_lower_path.starts_with(prefix))
}

fn is_exact_default_exclusions(excluded_folders: &[String]) -> bool {
    let norm: HashSet<String> = excluded_folders
        .iter()
        .filter_map(|f| normalize_folder_prefix(f))
        .collect();
    if norm.len() != DEFAULT_EXCLUDED_FOLDERS.len() {
        return false;
    }
    DEFAULT_EXCLUDED_FOLDERS
        .iter()
        .all(|prefix| norm.contains(*prefix))
}

fn node_default_excluded(node_id: usize, notes: &[NoteNode], sections: &[SectionNode]) -> bool {
    if let Some(note) = notes.get(node_id) {
        note.default_excluded
    } else if let Some(sec) = sections.get(node_id - notes.len()) {
        sec.default_excluded
    } else {
        true
    }
}

fn section_input_from_autonomy(section: &AutonomySection) -> GraphSectionInput {
    GraphSectionInput {
        section_id: section.id.clone(),
        section_path: section.section_path(),
        start_line: section.start_line,
        end_line: section.end_line,
        section_tokens: section.estimated_tokens,
    }
}

fn section_id_for_line(sections: &[AutonomySection], line: usize) -> Option<&str> {
    // Sections from `autonomy_outline` are sorted and non-overlapping.
    let idx = sections.partition_point(|s| s.end_line < line);
    if let Some(sec) = sections.get(idx)
        && line >= sec.start_line
        && line <= sec.end_line
    {
        return Some(sec.id.as_str());
    }
    // Fallback to last section if line is past end (e.g. trailing newline).
    sections.last().map(|s| s.id.as_str())
}

fn file_stem_from_path(path: &str) -> String {
    let file_name = Path::new(path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(path);
    file_name
        .strip_suffix(".md")
        .unwrap_or(file_name)
        .to_string()
}

fn strip_notes_prefix_and_alias(raw: &str) -> &str {
    let trimmed = raw.trim();
    let without_scheme = trimmed.strip_prefix("notes:").unwrap_or(trimmed);
    let without_alias = without_scheme.split('|').next().unwrap_or(without_scheme);
    without_alias.trim()
}

fn parse_line_range_selector(selector: &str) -> Option<(usize, usize)> {
    let rest = selector.strip_prefix('L')?;
    if let Some((start_s, end_s)) = rest.split_once("..") {
        let start = start_s.parse::<usize>().ok()?;
        let end = end_s.parse::<usize>().ok()?;
        if start == 0 || end < start {
            return None;
        }
        Some((start, end))
    } else {
        let line = rest.parse::<usize>().ok()?;
        if line == 0 {
            return None;
        }
        Some((line, line))
    }
}

fn normalize_heading_segments(path: &str) -> Vec<String> {
    path.split(" > ")
        .map(|segment| {
            segment
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .to_lowercase()
        })
        .filter(|s| !s.is_empty())
        .collect()
}

fn is_trailing_suffix(haystack: &[String], needle: &[String]) -> bool {
    if needle.is_empty() || needle.len() > haystack.len() {
        return false;
    }
    let offset = haystack.len() - needle.len();
    haystack[offset..] == *needle
}

fn find_section_node_by_id(
    note: &NoteNode,
    sections: &[SectionNode],
    note_count: usize,
    section_id: &str,
) -> Option<u32> {
    let base = note_count as u32;
    for sec_idx in note.section_start..note.section_end {
        if sections[sec_idx as usize].section_id == section_id {
            return Some(base + sec_idx);
        }
    }
    None
}

fn resolve_heading_on_note(
    note: &NoteNode,
    sections: &[SectionNode],
    note_count: usize,
    heading_query: &str,
) -> Option<u32> {
    let needle = normalize_heading_segments(heading_query);
    if needle.is_empty() {
        return None;
    }

    let base = note_count as u32;
    let mut matched: Option<u32> = None;

    for sec_idx in note.section_start..note.section_end {
        let sec = &sections[sec_idx as usize];
        if is_trailing_suffix(&sec.normalized_segments, &needle) {
            if matched.is_some() {
                // Ambiguous heading match -> caller falls back to Note node.
                return None;
            }
            matched = Some(base + sec_idx);
        }
    }

    matched
}

fn resolve_note_indices(
    note_part: &str,
    path_to_note: &HashMap<String, u32>,
    name_to_notes: &HashMap<String, Vec<u32>>,
) -> Vec<u32> {
    let normalized = normalize_vault_path(note_part);
    let stem = normalized.strip_suffix(".md").unwrap_or(&normalized);
    if stem.is_empty() {
        return Vec::new();
    }

    let with_ext = format!("{stem}.md");
    if let Some(&note_idx) = path_to_note.get(&with_ext) {
        return vec![note_idx];
    }
    if stem.contains('/') {
        return Vec::new();
    }

    name_to_notes.get(stem).cloned().unwrap_or_default()
}

fn resolve_wiki_link_targets(
    source_note_idx: u32,
    raw_target: &str,
    notes: &[NoteNode],
    sections: &[SectionNode],
    path_to_note: &HashMap<String, u32>,
    name_to_notes: &HashMap<String, Vec<u32>>,
    note_count: usize,
) -> Vec<ResolvedGraphNode> {
    let link = LocatedWikiLink {
        raw_target: raw_target.trim().to_string(),
        alias: None,
        line: 1,
        is_embed: false,
    };

    if link.raw_target.is_empty() {
        return Vec::new();
    }

    // Within-note heading link: `[[#Heading]]`
    if let Some(fragment) = link.raw_target.strip_prefix('#') {
        let frag = fragment.trim();
        if frag.is_empty() || frag.starts_with('^') {
            return Vec::new();
        }
        let source_note = &notes[source_note_idx as usize];
        if let Some(sec_node) = find_section_node_by_id(source_note, sections, note_count, frag)
            .or_else(|| resolve_heading_on_note(source_note, sections, note_count, frag))
        {
            return vec![ResolvedGraphNode::Section(sec_node)];
        }
        return Vec::new();
    }

    // Cross-note link: resolve full target before splitting `#` from right to left.
    for (note_part, fragment_opt) in link.split_target_candidates() {
        let matched_notes = resolve_note_indices(note_part, path_to_note, name_to_notes);
        if matched_notes.is_empty() {
            continue;
        }

        let mut out = Vec::with_capacity(matched_notes.len());
        for target_note_idx in matched_notes {
            if let Some(frag) = fragment_opt {
                let frag = frag.trim();
                if !frag.is_empty() && !frag.starts_with('^') {
                    let target_note = &notes[target_note_idx as usize];
                    if let Some(sec_node) =
                        find_section_node_by_id(target_note, sections, note_count, frag).or_else(
                            || resolve_heading_on_note(target_note, sections, note_count, frag),
                        )
                    {
                        out.push(ResolvedGraphNode::Section(sec_node));
                        continue;
                    }
                }
            }
            out.push(ResolvedGraphNode::Note(target_note_idx));
        }
        return out;
    }

    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn incoming_edges(snapshot: &GraphSnapshot, target_v: u32) -> Vec<(u32, f32)> {
        let start = snapshot.rev_offsets()[target_v as usize] as usize;
        let end = snapshot.rev_offsets()[(target_v as usize) + 1] as usize;
        (start..end)
            .map(|i| (snapshot.rev_sources()[i], snapshot.rev_weights()[i]))
            .collect()
    }

    #[test]
    fn test_snapshot_builds_two_tier_nodes_and_containment_weights() {
        let doc = GraphNoteInput::from_markdown(
            "plans/spec.md",
            "---\ntitle: Spec\n---\nIntro text.\n\n# Overview\nBody.\n\n## Details\nMore.\n",
        );
        let snap = GraphSnapshot::from_notes(1, &[doc]);

        assert_eq!(snap.generation(), 1);
        assert_eq!(snap.note_count(), 1);
        // preamble + "1" (Overview) + "1.1" (Details)
        assert_eq!(snap.section_count(), 3);
        assert_eq!(snap.node_count(), 4);

        let note_id = snap.note_index("plans/spec.md").unwrap();
        assert_eq!(note_id, 0);

        let pre = snap.section_node_id(note_id, "preamble").unwrap();
        let s1 = snap.section_node_id(note_id, "1").unwrap();
        let s11 = snap.section_node_id(note_id, "1.1").unwrap();

        // Check upward containment weights (Section -> ParentNote == 0.25)
        let note_in = incoming_edges(&snap, note_id);
        assert_eq!(note_in.len(), 3);
        for &(src, w) in &note_in {
            assert!(src == pre || src == s1 || src == s11);
            assert!((w - W_CONTAIN_UP).abs() < 1e-6);
        }

        // Check downward hub-dampened containment weights (ParentNote -> Section == 0.35 / 3)
        let expected_down = W_CONTAIN_DOWN / 3.0;
        for sec_node in [pre, s1, s11] {
            let sec_in = incoming_edges(&snap, sec_node);
            assert_eq!(sec_in, vec![(note_id, expected_down)]);
        }
    }

    #[test]
    fn test_snapshot_section_originated_heading_page_and_within_note_links() {
        let a = GraphNoteInput::from_markdown(
            "projects/A.md",
            "# First\nSee [[Target#Deep Heading]] and [[#Second]].\n\n# Second\nSee [[Target]] and [[Target#Missing]].\n",
        );
        let target = GraphNoteInput::from_markdown(
            "knowledge/Target.md",
            "# Top\nIntro.\n\n## Deep Heading\nExact section.\n",
        );
        let snap = GraphSnapshot::from_notes(2, &[a, target]);

        let a_note = snap.note_index("projects/A.md").unwrap();
        let t_note = snap.note_index("knowledge/Target.md").unwrap();
        let a_s1 = snap.section_node_id(a_note, "1").unwrap();
        let a_s2 = snap.section_node_id(a_note, "2").unwrap();
        let t_deep = snap.section_node_id(t_note, "1.1").unwrap();

        // Section 1 -> Target#Deep Heading (w=1.0) and backlink (w=0.7)
        assert!(incoming_edges(&snap, t_deep).contains(&(a_s1, W_FORWARD_LINK)));
        assert!(incoming_edges(&snap, a_s1).contains(&(t_deep, W_BACKLINK)));

        // Within-note [[#Second]]: Section 1 -> Section 2 (w=1.0) and backlink (w=0.7)
        assert!(incoming_edges(&snap, a_s2).contains(&(a_s1, W_FORWARD_LINK)));
        assert!(incoming_edges(&snap, a_s1).contains(&(a_s2, W_BACKLINK)));

        // Section 2 -> Target (page-level, w=1.0) and backlink (w=0.7)
        assert!(incoming_edges(&snap, t_note).contains(&(a_s2, W_FORWARD_LINK)));
        assert!(incoming_edges(&snap, a_s2).contains(&(t_note, W_BACKLINK)));
    }

    #[test]
    fn test_snapshot_hash_in_filename_links_seeds_and_exclude_sections() {
        let queue = GraphNoteInput::from_markdown(
            "projects/Queue #7 & #8.md",
            "Intro line.\n\n# Overview\nBody.\n\n# Summary\nKey points.\n\n## Details\nDeep dive.\n",
        );
        let glass = GraphNoteInput::from_markdown(
            "plans/Glass Parity Plan (ui#6).md",
            "Preamble.\n\n# Milestones\nWork.\n",
        );
        let caller = GraphNoteInput::from_markdown(
            "projects/Caller.md",
            "# Refs\nLink [[Queue #7 & #8]] and [[Queue #7 & #8#Summary|Sum]] and [[Glass Parity Plan (ui#6)|Glass]].\n",
        );

        let snap = GraphSnapshot::from_notes(3, &[queue, glass, caller]);

        let q_note = snap.note_index("projects/Queue #7 & #8.md").unwrap();
        let q_summary = snap.section_node_id(q_note, "2").unwrap();
        let q_details = snap.section_node_id(q_note, "2.1").unwrap();
        let g_note = snap.note_index("plans/Glass Parity Plan (ui#6).md").unwrap();
        let g_pre = snap.section_node_id(g_note, "preamble").unwrap();
        let c_note = snap.note_index("projects/Caller.md").unwrap();
        let c_refs = snap.section_node_id(c_note, "1").unwrap();

        // Wiki-links from Caller#1 resolve cleanly despite `#` in filenames
        assert!(incoming_edges(&snap, q_note).contains(&(c_refs, W_FORWARD_LINK)));
        assert!(incoming_edges(&snap, q_summary).contains(&(c_refs, W_FORWARD_LINK)));
        assert!(incoming_edges(&snap, g_note).contains(&(c_refs, W_FORWARD_LINK)));

        // `#`-safe seed resolution
        assert_eq!(
            snap.resolve_seed_ref("projects/Queue #7 & #8.md"),
            vec![ResolvedGraphNode::Note(q_note)]
        );
        assert_eq!(
            snap.resolve_seed_ref("projects/Queue #7 & #8.md#2.1"),
            vec![ResolvedGraphNode::Section(q_details)]
        );
        assert_eq!(
            snap.resolve_seed_ref("notes:projects/Queue #7 & #8.md#2.1"),
            vec![ResolvedGraphNode::Section(q_details)]
        );
        assert_eq!(
            snap.resolve_seed_ref("projects/Queue #7 & #8.md#Summary"),
            vec![ResolvedGraphNode::Section(q_summary)]
        );
        assert_eq!(
            snap.resolve_seed_ref("Queue #7 & #8"),
            vec![ResolvedGraphNode::Note(q_note)]
        );
        assert_eq!(
            snap.resolve_seed_ref("plans/Glass Parity Plan (ui#6).md#preamble"),
            vec![ResolvedGraphNode::Section(g_pre)]
        );

        // `#`-safe exclude_sections resolution (including line range)
        let excluded = snap.resolve_exclude_sections(&[
            "projects/Queue #7 & #8.md#2.1".to_string(),
            "plans/Glass Parity Plan (ui#6).md#L1..1".to_string(),
        ]);
        assert!(excluded.contains(&q_details));
        assert!(excluded.contains(&g_pre));
        assert_eq!(excluded.len(), 2);
    }

    #[test]
    fn test_default_exclusions_and_fast_path_flag() {
        let notes = vec![
            GraphNoteInput::from_markdown("archive/Old.md", "# Old\n"),
            GraphNoteInput::from_markdown("private/Secret.md", "# Secret\n"),
            GraphNoteInput::from_markdown("personal/Bio.md", "# Bio\n"),
            GraphNoteInput::from_markdown("projects/App.md", "# App\n"),
        ];
        let snap = GraphSnapshot::from_notes(1, &notes);

        let default_excl: Vec<String> = DEFAULT_EXCLUDED_FOLDERS
            .iter()
            .map(|s| (*s).to_string())
            .collect();

        // Default exclusions + empty include_folders -> uses fast path
        let (allowed, fast_path) = snap.build_allowed_mask(&default_excl, &[]);
        assert!(fast_path);
        assert!(!allowed[snap.note_index("archive/Old.md").unwrap() as usize]);
        assert!(!allowed[snap.note_index("private/Secret.md").unwrap() as usize]);
        assert!(allowed[snap.note_index("personal/Bio.md").unwrap() as usize]);
        assert!(allowed[snap.note_index("projects/App.md").unwrap() as usize]);

        // Non-empty include_folders -> disables out_weight_default fast path
        let (allowed_opt_in, fast_path_opt_in) =
            snap.build_allowed_mask(&default_excl, &["archive/".to_string()]);
        assert!(!fast_path_opt_in);
        assert!(allowed_opt_in[snap.note_index("archive/Old.md").unwrap() as usize]);
        assert!(!allowed_opt_in[snap.note_index("private/Secret.md").unwrap() as usize]);
    }
}
