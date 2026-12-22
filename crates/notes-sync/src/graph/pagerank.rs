//! Personalized PageRank implementation for graph proximity scoring.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use super::GraphIndex;
use super::snapshot::{DEFAULT_EXCLUDED_FOLDERS, GraphSnapshot, W_CONTAIN_DOWN};

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "legacy whole-note PageRank constant retained for compatibility tests"
    )
)]
const DEFAULT_DAMPING: f64 = 0.85;
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "legacy whole-note PageRank constant retained for compatibility tests"
    )
)]
const DEFAULT_TOLERANCE: f64 = 1e-6;
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "legacy whole-note PageRank constant retained for compatibility tests"
    )
)]
const DEFAULT_MAX_ITER: usize = 100;

/// Two-tier PPR damping factor (Plan §3.1.4).
pub const PPR_DAMPING: f32 = 0.85;

/// Two-tier PPR L1 convergence tolerance (Plan §3.1.4).
pub const PPR_TOLERANCE: f32 = 1e-4;

/// Two-tier PPR maximum power iterations (Plan §3.1.4).
pub const PPR_MAX_ITER: usize = 25;

/// Gate G1 locked half-saturation constant `P_0.5 = 0.05` for `s_graph = ppr / (ppr + P_0.5)`.
pub const PPR_HALF_SATURATION: f32 = 0.05;

/// Discount applied when landing a `Note`-level PPR score onto its best section
/// (`raw_ppr = max(ppr[s*], NOTE_LANDING_DISCOUNT * ppr[n])`).
pub const NOTE_LANDING_DISCOUNT: f32 = 0.85;

/// A weighted seed node for two-tier Personalized PageRank.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeightedSeed {
    /// Dense node ID in [`GraphSnapshot`] (`0..note_count` for Note,
    /// `note_count..node_count` for Section).
    pub node_id: u32,
    /// Positive seed weight (e.g. `1.0` for explicit seeds, `0.5 * evidence` for auto-seeds).
    pub weight: f32,
}

/// Configuration for privacy-masked 1-pass two-tier Personalized PageRank.
#[derive(Debug, Clone)]
pub struct TwoTierPprConfig {
    pub damping: f32,
    pub tolerance: f32,
    pub max_iter: usize,
    /// Folder prefixes excluded by default (`["archive/", "private/"]`).
    pub excluded_folders: Vec<String>,
    /// Folder prefixes explicitly opted back in (empty by default).
    pub include_folders: Vec<String>,
}

impl Default for TwoTierPprConfig {
    fn default() -> Self {
        Self {
            damping: PPR_DAMPING,
            tolerance: PPR_TOLERANCE,
            max_iter: PPR_MAX_ITER,
            excluded_folders: DEFAULT_EXCLUDED_FOLDERS
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            include_folders: Vec::new(),
        }
    }
}

/// Output of a 1-pass privacy-masked two-tier Personalized PageRank run.
#[derive(Debug, Clone)]
pub struct TwoTierPprResult {
    /// Raw converged PPR mass per `Note` node (`len == snapshot.note_count()`).
    /// Excluded notes and parent notes of seeded sections strictly have `0.0`.
    pub note_scores: Vec<f32>,
    /// Raw converged PPR mass per `Section` node (`len == snapshot.section_count()`).
    /// Excluded sections strictly have `0.0`.
    pub section_scores: Vec<f32>,
    /// `Note` indices that were directly seeded or own a seeded `Section`
    /// (excluded from `Note`-to-section landing).
    pub seeded_note_indices: HashSet<u32>,
    /// Dense `Section` node IDs that were directly seeded.
    pub seeded_section_nodes: HashSet<u32>,
    /// Number of power iterations executed.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "diagnostic convergence metric inspected in tests")
    )]
    pub iterations: usize,
    /// Whether L1 delta converged below `config.tolerance`.
    #[expect(
        dead_code,
        reason = "diagnostic convergence flag retained on TwoTierPprResult"
    )]
    pub converged: bool,
}

/// Gate G1 locked absolute saturating transform: `s_graph = ppr / (ppr + P_0.5)`.
///
/// Maps raw PPR mass into `[0.0, 1.0)` without per-query max-normalization so
/// distant neighbors never inflate to `1.0`.
pub fn saturate_ppr(raw_ppr: f32) -> f32 {
    if !raw_ppr.is_finite() || raw_ppr <= 0.0 {
        return 0.0;
    }
    raw_ppr / (raw_ppr + PPR_HALF_SATURATION)
}

/// Run privacy-masked 1-pass weighted Personalized PageRank over an immutable
/// two-tier [`GraphSnapshot`].
///
/// Guarantees:
/// - **Privacy masking:** Excluded `Note` and `Section` nodes never receive
///   mass and never bridge mass between allowed nodes.
/// - **Fast path:** Uses precomputed `out_weight_default` ONLY when
///   `config.include_folders.is_empty()` and `config.excluded_folders` matches
///   [`DEFAULT_EXCLUDED_FOLDERS`]; otherwise recomputes masked out-weights on
///   the fly for the active `allowed` mask.
/// - **Parent-note self-loop exclusion:** When a `Section` is seeded (without
///   its parent `Note` being directly seeded as a whole-note seed), downward
///   containment `ParentNote -> Section` is blocked for that parent so mass
///   cannot bounce `A#1.1 -> ParentNote A -> A#1.2` (while explicit within-note
///   `[[#Heading]]` edges and external backlinks still propagate). Parent notes
///   of seeded sections are also zeroed in `note_scores` so they never land
///   back onto themselves.
pub fn ppr_two_tier(
    snapshot: &GraphSnapshot,
    seeds: &[WeightedSeed],
    config: &TwoTierPprConfig,
) -> TwoTierPprResult {
    let note_count = snapshot.note_count();
    let section_count = snapshot.section_count();
    let n = snapshot.node_count();

    if n == 0 || seeds.is_empty() || config.max_iter == 0 {
        return TwoTierPprResult {
            note_scores: vec![0.0; note_count],
            section_scores: vec![0.0; section_count],
            seeded_note_indices: HashSet::new(),
            seeded_section_nodes: HashSet::new(),
            iterations: 0,
            converged: true,
        };
    }

    let (allowed, use_default_out_weight) =
        snapshot.build_allowed_mask(&config.excluded_folders, &config.include_folders);

    let mut personalization = vec![0.0f32; n];
    let mut seed_weight_sum = 0.0f32;
    let mut seeded_note_direct = HashSet::new();
    let mut seeded_note_indices = HashSet::new();
    let mut seeded_section_nodes = HashSet::new();
    let mut section_seeded_parent_mask = vec![false; note_count];

    for seed in seeds {
        let idx = seed.node_id as usize;
        if idx >= n || !allowed[idx] || !seed.weight.is_finite() || seed.weight <= 0.0 {
            continue;
        }
        personalization[idx] += seed.weight;
        seed_weight_sum += seed.weight;

        if idx < note_count {
            seeded_note_direct.insert(seed.node_id);
            seeded_note_indices.insert(seed.node_id);
        } else {
            seeded_section_nodes.insert(seed.node_id);
            let parent = snapshot.sections()[idx - note_count].note_idx;
            seeded_note_indices.insert(parent);
            section_seeded_parent_mask[parent as usize] = true;
        }
    }

    // If a note was explicitly seeded as a whole-note seed, allow its downward
    // containment edges so walk mass can reach its sections' outgoing links.
    for &direct_note in &seeded_note_direct {
        section_seeded_parent_mask[direct_note as usize] = false;
    }

    if seed_weight_sum <= 0.0 {
        return TwoTierPprResult {
            note_scores: vec![0.0; note_count],
            section_scores: vec![0.0; section_count],
            seeded_note_indices,
            seeded_section_nodes,
            iterations: 0,
            converged: true,
        };
    }

    let inv_sum = 1.0 / seed_weight_sum;
    for p in &mut personalization {
        *p *= inv_sum;
    }

    let rev_offsets = snapshot.rev_offsets();
    let rev_sources = snapshot.rev_sources();
    let rev_weights = snapshot.rev_weights();
    let notes = snapshot.notes();
    let sections = snapshot.sections();

    // Use `out_weight_default` ONLY on the exact default-exclusion fast path.
    let out_weights: Cow<'_, [f32]> = if use_default_out_weight {
        Cow::Borrowed(snapshot.out_weight_default())
    } else {
        let mut masked = vec![0.0f32; n];
        for v in 0..n {
            if !allowed[v] {
                continue;
            }
            let start = rev_offsets[v] as usize;
            let end = rev_offsets[v + 1] as usize;
            for edge_idx in start..end {
                let u = rev_sources[edge_idx] as usize;
                if allowed[u] {
                    masked[u] += rev_weights[edge_idx];
                }
            }
        }
        Cow::Owned(masked)
    };

    let damping = config.damping.clamp(0.0, 1.0);
    let mut scores = personalization.clone();
    let mut next = vec![0.0f32; n];
    let mut scaled = vec![0.0f32; n];
    let mut iterations = 0usize;
    let mut converged = false;

    for iter in 0..config.max_iter {
        iterations = iter + 1;

        // Pre-divide `scores[u] / effective_out_weight[u]` once per iteration so
        // the inner edge loop is division-free and branchless for excluded sources.
        let mut dangling_sum = 0.0f32;
        for u in 0..n {
            if !allowed[u] {
                scaled[u] = 0.0;
                continue;
            }
            let mut ow = out_weights[u];
            if u < note_count && section_seeded_parent_mask[u] && notes[u].section_count() > 0 {
                ow -= W_CONTAIN_DOWN;
                if ow < 1e-6 {
                    ow = 0.0;
                }
            }
            if ow > 0.0 {
                scaled[u] = scores[u] / ow;
            } else {
                scaled[u] = 0.0;
                dangling_sum += scores[u];
            }
        }

        let teleport = (1.0 - damping) + damping * dangling_sum;
        let mut diff = 0.0f32;

        // Update Note nodes [0 .. note_count)
        for v in 0..note_count {
            if !allowed[v] {
                next[v] = 0.0;
                continue;
            }
            let start = rev_offsets[v] as usize;
            let end = rev_offsets[v + 1] as usize;
            let mut sum = 0.0f32;
            for edge_idx in start..end {
                sum += scaled[rev_sources[edge_idx] as usize] * rev_weights[edge_idx];
            }
            let val = damping * sum + teleport * personalization[v];
            next[v] = val;
            diff += (val - scores[v]).abs();
        }

        // Update Section nodes [note_count .. n)
        for (sec_idx, section) in sections.iter().enumerate() {
            let v = note_count + sec_idx;
            if !allowed[v] {
                next[v] = 0.0;
                continue;
            }
            let start = rev_offsets[v] as usize;
            let end = rev_offsets[v + 1] as usize;
            let parent = section.note_idx;
            let mut sum = 0.0f32;

            if section_seeded_parent_mask[parent as usize] {
                // Block downward containment bounce `ParentNote -> Section` for
                // section-seeded parents while preserving explicit within-note
                // `Section -> Section` links and external backlinks.
                for edge_idx in start..end {
                    let u = rev_sources[edge_idx];
                    if u != parent {
                        sum += scaled[u as usize] * rev_weights[edge_idx];
                    }
                }
            } else {
                for edge_idx in start..end {
                    sum += scaled[rev_sources[edge_idx] as usize] * rev_weights[edge_idx];
                }
            }

            let val = damping * sum + teleport * personalization[v];
            next[v] = val;
            diff += (val - scores[v]).abs();
        }

        std::mem::swap(&mut scores, &mut next);

        if diff < config.tolerance {
            converged = true;
            break;
        }
    }

    let mut note_scores = scores[..note_count].to_vec();
    let section_scores = scores[note_count..].to_vec();

    // Parent-note self-loop exclusion: seeded notes and parent notes of seeded
    // sections never land back onto themselves in Step 5 Note-to-section resolution.
    for &note_idx in &seeded_note_indices {
        if let Some(slot) = note_scores.get_mut(note_idx as usize) {
            *slot = 0.0;
        }
    }

    TwoTierPprResult {
        note_scores,
        section_scores,
        seeded_note_indices,
        seeded_section_nodes,
        iterations,
        converged,
    }
}

/// Resolve a note reference to vault-relative paths (`#`-safe).
///
/// Accepts a relative path with or without `.md` (`projects/X`, `projects/X.md`),
/// an optional `notes:` URI prefix, or a bare note name (`X`), which matches
/// every same-named note in any folder. Resolves filenames containing `#`
/// (e.g. `projects/Queue #7 & #8.md` or `projects/Queue #7 & #8.md#2.1`)
/// against `graph` before splitting on `#` from right to left. A `|alias`
/// suffix is ignored. A path that does not exist resolves to nothing (it does
/// not fall back to a name lookup).
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "legacy whole-note reference resolver retained for compatibility tests"
    )
)]
pub fn resolve_note_ref(graph: &GraphIndex, note_ref: &str) -> Vec<String> {
    let trimmed = note_ref.trim();
    let without_scheme = trimmed.strip_prefix("notes:").unwrap_or(trimmed);
    let base = without_scheme
        .split('|')
        .next()
        .unwrap_or_default()
        .trim();
    if base.is_empty() {
        return Vec::new();
    }

    // 1. Try full target without splitting on `#` first (`#`-safe).
    let full = resolve_note_ref_candidate(graph, base);
    if !full.is_empty() {
        return full;
    }

    // 2. Try splitting at each `#` from right to left.
    for (pos, _) in base.rmatch_indices('#') {
        let prefix = base[..pos].trim();
        if prefix.is_empty() {
            continue;
        }
        let resolved = resolve_note_ref_candidate(graph, prefix);
        if !resolved.is_empty() {
            return resolved;
        }
    }

    Vec::new()
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "legacy whole-note reference helper retained for compatibility tests"
    )
)]
fn resolve_note_ref_candidate(graph: &GraphIndex, candidate: &str) -> Vec<String> {
    let trimmed = candidate.trim().trim_start_matches('/');
    let stem = trimmed.strip_suffix(".md").unwrap_or(trimmed);
    if stem.is_empty() {
        return Vec::new();
    }

    let with_ext = format!("{stem}.md");
    if graph.get_forward_links(&with_ext).is_some() {
        return vec![with_ext];
    }
    if stem.contains('/') {
        return Vec::new();
    }

    let mut paths: Vec<String> = graph
        .get_paths_for_name(stem)
        .map(|paths| paths.iter().cloned().collect())
        .unwrap_or_default();
    paths.sort();
    paths
}

/// Compute Personalized PageRank scores from one or more seed paths.
///
/// Returns a map of vault-relative paths to proximity scores (0.0-1.0, normalized
/// to the max), where higher scores indicate stronger connection to the seeds
/// through the link graph. Paths with zero score are omitted.
///
/// Algorithm:
/// - Random walks start at the seed nodes (restart probability split evenly)
/// - At each step: 85% follow random link, 15% restart at a seed
/// - Iterate until convergence or max iterations
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "legacy whole-note PageRank retained for compatibility tests"
    )
)]
pub fn personalized_pagerank(graph: &GraphIndex, seed_paths: &[String]) -> HashMap<String, f64> {
    personalized_pagerank_with_params(
        graph,
        seed_paths,
        DEFAULT_DAMPING,
        DEFAULT_TOLERANCE,
        DEFAULT_MAX_ITER,
    )
}

/// Compute Personalized PageRank with custom parameters.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "legacy whole-note PageRank retained for compatibility tests"
    )
)]
pub fn personalized_pagerank_with_params(
    graph: &GraphIndex,
    seed_paths: &[String],
    damping: f64,
    tolerance: f64,
    max_iter: usize,
) -> HashMap<String, f64> {
    // Index nodes once so the iteration works on dense vectors
    let mut nodes: Vec<&String> = graph.all_paths().collect();
    nodes.sort();
    let n = nodes.len();
    let index: HashMap<&str, usize> = nodes
        .iter()
        .enumerate()
        .map(|(i, path)| (path.as_str(), i))
        .collect();

    let mut seeds: Vec<usize> = seed_paths
        .iter()
        .filter_map(|path| index.get(path.as_str()).copied())
        .collect();
    seeds.sort_unstable();
    seeds.dedup();

    if n == 0 || seeds.is_empty() {
        return HashMap::new();
    }

    // Personalization vector (restart only at seed paths)
    let mut personalization = vec![0.0; n];
    let restart_prob = 1.0 / seeds.len() as f64;
    for &seed in &seeds {
        personalization[seed] = restart_prob;
    }

    // Reverse adjacency and out-degrees, computed once per call
    let start_time = std::time::Instant::now();
    let mut incoming: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut out_degree = vec![0usize; n];
    for (source, path) in nodes.iter().enumerate() {
        for target in graph.get_neighborhood(path) {
            if let Some(&t) = index.get(target.as_str()) {
                incoming[t].push(source);
                out_degree[source] += 1;
            }
        }
    }

    tracing::debug!(
        seeds = seeds.len(),
        nodes = n,
        avg_incoming = incoming.iter().map(Vec::len).sum::<usize>() / n,
        "Starting Personalized PageRank"
    );

    let mut scores = vec![1.0 / n as f64; n];
    let mut next = vec![0.0; n];
    let mut converged_at = None;
    for iteration in 0..max_iter {
        for (t, sources) in incoming.iter().enumerate() {
            // Every source has out_degree >= 1 because it has an edge to t
            let sum: f64 = sources
                .iter()
                .map(|&s| scores[s] / out_degree[s] as f64)
                .sum();
            next[t] = damping * sum + (1.0 - damping) * personalization[t];
        }

        // Check convergence (L1 distance)
        let diff: f64 = scores.iter().zip(&next).map(|(a, b)| (a - b).abs()).sum();
        std::mem::swap(&mut scores, &mut next);

        if diff < tolerance {
            converged_at = Some(iteration);
            break;
        }
    }

    let elapsed = start_time.elapsed();
    if let Some(iter) = converged_at {
        tracing::debug!(
            seeds = seeds.len(),
            iterations = iter,
            elapsed_ms = elapsed.as_millis(),
            "PageRank converged"
        );
    } else {
        tracing::warn!(
            seeds = seeds.len(),
            max_iter = max_iter,
            elapsed_ms = elapsed.as_millis(),
            "PageRank did not converge"
        );
    }

    // Normalize so all scores are relative to the max score
    let max_score = scores.iter().copied().fold(0.0f64, f64::max);
    if max_score <= 0.0 {
        return HashMap::new();
    }

    nodes
        .into_iter()
        .zip(scores)
        .filter(|(_, score)| *score > 0.0)
        .map(|(path, score)| (path.clone(), score / max_score))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::path::PathBuf;

    fn links(names: &[&str]) -> HashSet<String> {
        names.iter().map(|s| s.to_string()).collect()
    }

    fn seeds(paths: &[&str]) -> Vec<String> {
        paths.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn test_linear_graph() {
        // A -> B -> C (bidirectional due to backlinks)
        let mut graph = GraphIndex::new();
        graph.update_note("A", PathBuf::from("A.md"), links(&["B"]));
        graph.update_note("B", PathBuf::from("B.md"), links(&["C"]));
        graph.update_note("C", PathBuf::from("C.md"), HashSet::new());

        let scores = personalized_pagerank(&graph, &seeds(&["A.md"]));

        let score_a = scores.get("A.md").copied().unwrap_or(0.0);
        let score_b = scores.get("B.md").copied().unwrap_or(0.0);
        let score_c = scores.get("C.md").copied().unwrap_or(0.0);

        // A is the seed, B is 1 hop away, C is 2 hops away
        assert!(score_a >= 0.7);
        assert!(score_b >= 0.5);
        assert!(score_c < score_b);
        assert!(score_c > 0.0);
    }

    #[test]
    fn test_disconnected_nodes() {
        // A -> B, C (disconnected)
        let mut graph = GraphIndex::new();
        graph.update_note("A", PathBuf::from("A.md"), links(&["B"]));
        graph.update_note("B", PathBuf::from("B.md"), HashSet::new());
        graph.update_note("C", PathBuf::from("C.md"), HashSet::new());

        let scores = personalized_pagerank(&graph, &seeds(&["A.md"]));

        let score_b = scores.get("B.md").copied().unwrap_or(0.0);
        let score_c = scores.get("C.md").copied().unwrap_or(0.0);
        assert!(score_b > score_c);
    }

    #[test]
    fn test_scores_are_keyed_by_subfolder_path() {
        let mut graph = GraphIndex::new();
        graph.update_note("Hub", PathBuf::from("projects/Hub.md"), links(&["Leaf"]));
        graph.update_note("Leaf", PathBuf::from("knowledge/Leaf.md"), HashSet::new());

        let scores = personalized_pagerank(&graph, &seeds(&["projects/Hub.md"]));

        assert!(scores.get("knowledge/Leaf.md").copied().unwrap_or(0.0) > 0.0);
        assert!(!scores.contains_key("Leaf"));
    }

    #[test]
    fn test_two_seeds_add_instead_of_multiplying() {
        // Two separate components: A - B and C - D
        let mut graph = GraphIndex::new();
        graph.update_note("A", PathBuf::from("A.md"), links(&["B"]));
        graph.update_note("B", PathBuf::from("B.md"), HashSet::new());
        graph.update_note("C", PathBuf::from("C.md"), links(&["D"]));
        graph.update_note("D", PathBuf::from("D.md"), HashSet::new());

        let scores = personalized_pagerank(&graph, &seeds(&["A.md", "C.md"]));

        // Each neighbor is close to one seed only; a product across seeds would be 0
        assert!(scores.get("B.md").copied().unwrap_or(0.0) > 0.0);
        assert!(scores.get("D.md").copied().unwrap_or(0.0) > 0.0);
    }

    #[test]
    fn test_same_name_notes_keep_separate_scores() {
        let mut graph = GraphIndex::new();
        graph.update_note("X", PathBuf::from("knowledge/X.md"), links(&["Z"]));
        graph.update_note("X", PathBuf::from("projects/X.md"), HashSet::new());
        graph.update_note("Z", PathBuf::from("Z.md"), HashSet::new());

        let scores = personalized_pagerank(&graph, &seeds(&["Z.md"]));

        let linked = scores.get("knowledge/X.md").copied().unwrap_or(0.0);
        let unlinked = scores.get("projects/X.md").copied().unwrap_or(0.0);
        assert!(linked > 0.0);
        assert!(linked > unlinked);
    }

    #[test]
    fn test_unknown_seed_returns_empty() {
        let mut graph = GraphIndex::new();
        graph.update_note("A", PathBuf::from("A.md"), HashSet::new());
        assert!(personalized_pagerank(&graph, &seeds(&["Missing.md"])).is_empty());
        assert!(personalized_pagerank(&graph, &[]).is_empty());
    }

    #[test]
    fn test_resolve_note_ref() {
        let mut graph = GraphIndex::new();
        graph.update_note("X", PathBuf::from("knowledge/X.md"), HashSet::new());
        graph.update_note("X", PathBuf::from("projects/X.md"), HashSet::new());
        graph.update_note("Plan", PathBuf::from("plans/Plan.md"), HashSet::new());

        assert_eq!(
            resolve_note_ref(&graph, "plans/Plan"),
            vec!["plans/Plan.md"]
        );
        assert_eq!(
            resolve_note_ref(&graph, "plans/Plan.md"),
            vec!["plans/Plan.md"]
        );
        assert_eq!(
            resolve_note_ref(&graph, "Plan#Section"),
            vec!["plans/Plan.md"]
        );
        assert_eq!(
            resolve_note_ref(&graph, "Plan|alias"),
            vec!["plans/Plan.md"]
        );
        assert_eq!(
            resolve_note_ref(&graph, "X"),
            vec!["knowledge/X.md", "projects/X.md"]
        );
        assert_eq!(
            resolve_note_ref(&graph, "projects/X"),
            vec!["projects/X.md"]
        );
        assert!(resolve_note_ref(&graph, "scratch/X").is_empty());
        assert!(resolve_note_ref(&graph, "Missing").is_empty());
        assert!(resolve_note_ref(&graph, "  ").is_empty());
    }

    #[test]
    fn test_resolve_note_ref_hash_in_filename() {
        let mut graph = GraphIndex::new();
        graph.update_note(
            "Queue #7 & #8",
            PathBuf::from("projects/Queue #7 & #8.md"),
            HashSet::new(),
        );
        graph.update_note(
            "Glass Parity Plan (ui#6)",
            PathBuf::from("plans/Glass Parity Plan (ui#6).md"),
            HashSet::new(),
        );

        assert_eq!(
            resolve_note_ref(&graph, "projects/Queue #7 & #8.md"),
            vec!["projects/Queue #7 & #8.md"]
        );
        assert_eq!(
            resolve_note_ref(&graph, "projects/Queue #7 & #8.md#2.1"),
            vec!["projects/Queue #7 & #8.md"]
        );
        assert_eq!(
            resolve_note_ref(&graph, "notes:projects/Queue #7 & #8.md#2.1"),
            vec!["projects/Queue #7 & #8.md"]
        );
        assert_eq!(
            resolve_note_ref(&graph, "Queue #7 & #8#Summary|Ep Sum"),
            vec!["projects/Queue #7 & #8.md"]
        );
        assert_eq!(
            resolve_note_ref(&graph, "Glass Parity Plan (ui#6)"),
            vec!["plans/Glass Parity Plan (ui#6).md"]
        );
    }

    #[test]
    fn test_saturate_ppr_gate_g1_constants() {
        assert_eq!(saturate_ppr(0.0), 0.0);
        assert_eq!(saturate_ppr(-1.0), 0.0);
        assert_eq!(saturate_ppr(f32::NAN), 0.0);
        assert!((saturate_ppr(PPR_HALF_SATURATION) - 0.5).abs() < 1e-6);
        assert!(saturate_ppr(0.01) < saturate_ppr(0.05));
        assert!(saturate_ppr(0.05) < saturate_ppr(0.25));
        assert!(saturate_ppr(10.0) < 1.0);
    }

    #[test]
    fn test_ppr_zero_excluded_folder_bridging_and_opt_in() {
        use super::super::snapshot::GraphNoteInput;

        // Allowed A -> archive/Bridge -> Allowed B
        // Allowed A -> private/Secret -> Allowed C
        // Allowed A -> personal/Buddy (personal/ MUST stay searchable by default!)
        let notes = vec![
            GraphNoteInput::from_markdown(
                "projects/A.md",
                "# Start\nSee [[archive/Bridge]], [[private/Secret]], and [[personal/Buddy]].\n",
            ),
            GraphNoteInput::from_markdown("archive/Bridge.md", "# Bridge\nLeads to [[projects/B]].\n"),
            GraphNoteInput::from_markdown("projects/B.md", "# Target B\nReached only via archive.\n"),
            GraphNoteInput::from_markdown("private/Secret.md", "# Secret\nLeads to [[projects/C]].\n"),
            GraphNoteInput::from_markdown("projects/C.md", "# Target C\nReached only via private.\n"),
            GraphNoteInput::from_markdown("personal/Buddy.md", "# Buddy\nAllowed personal note.\n"),
        ];
        let snap = GraphSnapshot::from_notes(1, &notes);

        let a_note = snap.note_index("projects/A.md").unwrap();
        let a_s1 = snap.section_node_id(a_note, "1").unwrap();
        let arch_note = snap.note_index("archive/Bridge.md").unwrap();
        let b_note = snap.note_index("projects/B.md").unwrap();
        let priv_note = snap.note_index("private/Secret.md").unwrap();
        let c_note = snap.note_index("projects/C.md").unwrap();
        let pers_note = snap.note_index("personal/Buddy.md").unwrap();

        // 1. Default exclusions: archive/ and private/ strictly 0.0 and ZERO bridging!
        let default_res = ppr_two_tier(
            &snap,
            &[WeightedSeed {
                node_id: a_s1,
                weight: 1.0,
            }],
            &TwoTierPprConfig::default(),
        );

        assert_eq!(default_res.note_scores[arch_note as usize], 0.0);
        assert_eq!(default_res.note_scores[b_note as usize], 0.0);
        assert_eq!(default_res.note_scores[priv_note as usize], 0.0);
        assert_eq!(default_res.note_scores[c_note as usize], 0.0);
        for sec_node in snap
            .note_section_node_ids(arch_note)
            .chain(snap.note_section_node_ids(b_note))
            .chain(snap.note_section_node_ids(priv_note))
            .chain(snap.note_section_node_ids(c_note))
        {
            let sec_idx = (sec_node as usize) - snap.note_count();
            assert_eq!(
                default_res.section_scores[sec_idx], 0.0,
                "excluded or bridged section {sec_node} must have strictly 0.0 mass"
            );
        }
        // personal/ stays searchable by default
        assert!(default_res.note_scores[pers_note as usize] > 0.0);

        // 2. Opting in `archive/` enables bridging A -> Bridge -> B while keeping `private/` blocked.
        let opt_in_cfg = TwoTierPprConfig {
            include_folders: vec!["archive/".to_string()],
            ..TwoTierPprConfig::default()
        };
        let opt_in_res = ppr_two_tier(
            &snap,
            &[WeightedSeed {
                node_id: a_s1,
                weight: 1.0,
            }],
            &opt_in_cfg,
        );

        assert!(opt_in_res.note_scores[arch_note as usize] > 0.0);
        assert!(opt_in_res.note_scores[b_note as usize] > 0.0);
        assert_eq!(opt_in_res.note_scores[priv_note as usize], 0.0);
        assert_eq!(opt_in_res.note_scores[c_note as usize], 0.0);

        // 3. Seeding an excluded node directly under default exclusions produces all zeros.
        let excl_seed_res = ppr_two_tier(
            &snap,
            &[WeightedSeed {
                node_id: priv_note,
                weight: 1.0,
            }],
            &TwoTierPprConfig::default(),
        );
        assert_eq!(excl_seed_res.iterations, 0);
        assert!(excl_seed_res.note_scores.iter().all(|&s| s == 0.0));
        assert!(excl_seed_res.section_scores.iter().all(|&s| s == 0.0));
    }

    #[test]
    fn test_ppr_zero_hub_smearing() {
        use super::super::snapshot::GraphNoteInput;

        // Build a 50-section hub note + a specific targeted section note.
        let mut hub_md = String::new();
        for i in 1..=50 {
            hub_md.push_str(&format!("# Hub Section {i}\nGeneric text {i}.\n\n"));
        }

        let notes = vec![
            GraphNoteInput::from_markdown(
                "projects/Source.md",
                "# Entry\nLinks to [[Hub]] and [[Specific#Exact Target]].\n",
            ),
            GraphNoteInput::from_markdown("knowledge/Hub.md", &hub_md),
            GraphNoteInput::from_markdown(
                "projects/Specific.md",
                "# Intro\nOverview.\n\n## Exact Target\nFocused content.\n",
            ),
        ];
        let snap = GraphSnapshot::from_notes(1, &notes);

        let src_note = snap.note_index("projects/Source.md").unwrap();
        let src_s1 = snap.section_node_id(src_note, "1").unwrap();
        let hub_note = snap.note_index("knowledge/Hub.md").unwrap();
        let hub_s25 = snap.section_node_id(hub_note, "25").unwrap();
        let spec_note = snap.note_index("projects/Specific.md").unwrap();
        let spec_target = snap.section_node_id(spec_note, "1.1").unwrap();

        let res = ppr_two_tier(
            &snap,
            &[WeightedSeed {
                node_id: src_s1,
                weight: 1.0,
            }],
            &TwoTierPprConfig::default(),
        );

        let target_score = res.section_scores[(spec_target as usize) - snap.note_count()];
        let hub_child_score = res.section_scores[(hub_s25 as usize) - snap.note_count()];

        assert!(target_score > 0.0);
        // Specific section link must dominate unrelated hub child sections (> 20x).
        assert!(
            target_score > hub_child_score * 20.0,
            "expected specific target ({target_score}) to dominate hub child ({hub_child_score}) by >20x"
        );
    }

    #[test]
    fn test_ppr_parent_note_self_loop_exclusion() {
        use super::super::snapshot::GraphNoteInput;

        let notes = vec![
            GraphNoteInput::from_markdown(
                "plans/Big.md",
                "# Alpha\nLinks to [[#Gamma]] and [[External#Target]].\n\n# Beta\nUnlinked sibling.\n\n# Gamma\nExplicitly linked sibling.\n",
            ),
            GraphNoteInput::from_markdown(
                "projects/External.md",
                "# Target\nBacklinks to [[Big]].\n",
            ),
        ];
        let snap = GraphSnapshot::from_notes(1, &notes);

        let big_note = snap.note_index("plans/Big.md").unwrap();
        let alpha = snap.section_node_id(big_note, "1").unwrap();
        let beta = snap.section_node_id(big_note, "2").unwrap();
        let gamma = snap.section_node_id(big_note, "3").unwrap();
        let ext_note = snap.note_index("projects/External.md").unwrap();
        let ext_target = snap.section_node_id(ext_note, "1").unwrap();

        let res = ppr_two_tier(
            &snap,
            &[WeightedSeed {
                node_id: alpha,
                weight: 1.0,
            }],
            &TwoTierPprConfig::default(),
        );

        // Parent note of seeded section is zeroed (no trivial self-landing).
        assert_eq!(res.note_scores[big_note as usize], 0.0);
        assert!(res.seeded_note_indices.contains(&big_note));

        // Unlinked sibling `Beta` gets strictly 0.0 (containment bounce `Alpha -> Big -> Beta` blocked!).
        assert_eq!(
            res.section_scores[(beta as usize) - snap.note_count()],
            0.0
        );

        // Explicitly linked sibling `Gamma` via `[[#Gamma]]` STILL receives mass.
        assert!(res.section_scores[(gamma as usize) - snap.note_count()] > 0.0);

        // Cross-note link to `External#Target` STILL receives mass.
        assert!(res.section_scores[(ext_target as usize) - snap.note_count()] > 0.0);
    }

    #[test]
    fn test_ppr_large_25k_sections_synthetic_graph() {
        use super::super::snapshot::{GraphLinkInput, GraphNoteInput, GraphSectionInput};

        // 2,500 notes * 10 sections = 25,000 sections (27,500 nodes, ~90k directed edges)
        let num_notes = 2_500usize;
        let sections_per_note = 10usize;
        let mut inputs = Vec::with_capacity(num_notes);

        for i in 0..num_notes {
            let folder = if i % 50 == 0 {
                "archive"
            } else if i % 50 == 1 {
                "private"
            } else {
                "projects"
            };
            let path = format!("{folder}/note_{i}.md");
            let mut sections = Vec::with_capacity(sections_per_note);
            for s in 1..=sections_per_note {
                sections.push(GraphSectionInput {
                    section_id: s.to_string(),
                    section_path: format!("Section {s}"),
                    start_line: s * 10,
                    end_line: s * 10 + 9,
                    section_tokens: 100,
                });
            }
            // Add 1 cross-note section link + 1 page link per note (~40k wiki-link/backlink edges)
            let target_a = (i + 1) % num_notes;
            let target_b = (i + 7) % num_notes;
            let links = vec![
                GraphLinkInput {
                    source_section_id: "1".to_string(),
                    raw_target: format!("note_{target_a}#1"),
                },
                GraphLinkInput {
                    source_section_id: "2".to_string(),
                    raw_target: format!("note_{target_b}"),
                },
            ];
            inputs.push(GraphNoteInput {
                path,
                sections,
                links,
            });
        }

        let snap = GraphSnapshot::from_notes(1, &inputs);
        assert_eq!(snap.note_count(), 2_500);
        assert_eq!(snap.section_count(), 25_000);
        assert_eq!(snap.node_count(), 27_500);
        assert!(snap.edge_count() >= 55_000);

        let seed_note = snap.note_index("projects/note_2.md").unwrap();
        let seed_sec = snap.section_node_id(seed_note, "1").unwrap();

        let start = std::time::Instant::now();
        let res = ppr_two_tier(
            &snap,
            &[WeightedSeed {
                node_id: seed_sec,
                weight: 1.0,
            }],
            &TwoTierPprConfig::default(),
        );
        let elapsed = start.elapsed();

        assert!(res.iterations > 0 && res.iterations <= PPR_MAX_ITER);
        // Immediate neighbor note_3#1 must receive positive mass
        let neighbor_note = snap.note_index("projects/note_3.md").unwrap();
        let neighbor_sec = snap.section_node_id(neighbor_note, "1").unwrap();
        assert!(res.section_scores[(neighbor_sec as usize) - snap.note_count()] > 0.0);

        // Excluded notes must strictly have 0.0 mass
        let arch_note = snap.note_index("archive/note_0.md").unwrap();
        let priv_note = snap.note_index("private/note_1.md").unwrap();
        assert_eq!(res.note_scores[arch_note as usize], 0.0);
        assert_eq!(res.note_scores[priv_note as usize], 0.0);

        #[cfg(not(debug_assertions))]
        assert!(
            elapsed.as_millis() < 3,
            "2-tier PPR on 25k sections exceeded 3ms budget: {elapsed:?}"
        );
        #[cfg(debug_assertions)]
        assert!(
            elapsed.as_millis() < 500,
            "2-tier PPR on 25k sections too slow in debug mode: {elapsed:?}"
        );
    }
}
