//! Search and recommend tools: semantic search with graph boosting.

use anyhow::Result;
use once_cell::sync::Lazy;
use regex::Regex;
use rmcp::model::{CallToolResult, Content, ErrorData};
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use tokio::fs;

use super::common::normalize_vault_path;
use crate::embeddings::EmbeddingManager;
use crate::graph::GraphIndex;
use crate::graph::pagerank::{personalized_pagerank, resolve_note_ref};

/// Regex for extracting [[wiki-links]] from query text
static WIKI_LINK_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\[\[([^\]]+)\]\]").expect("Invalid wiki-link regex"));

/// Regex for normalizing whitespace
static WHITESPACE_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\s+").expect("Invalid whitespace regex"));

/// Default and maximum search result limits
const DEFAULT_SEARCH_LIMIT: usize = 10;
const MAX_SEARCH_LIMIT: usize = 50;
const MIN_SIMILARITY: f32 = 0.3;

/// Weight of the graph score in recommend's additive score
const GRAPH_WEIGHT: f32 = 0.3;
/// Number of top graph-proximity notes recommend considers besides the semantic matches
const GRAPH_CANDIDATES: usize = 20;
/// Vault folders excluded by default from `search` and `recommend`: retired notes
/// (`archive/`) and private notes (`private/`). `personal/` stays searchable by default.
const DEFAULT_EXCLUDED_PREFIXES: [&str; 2] = ["archive/", "private/"];

/// Normalize a folder prefix for opt-in matching (using shared vault-path
/// normalization, ASCII-lowercased, with a single trailing `/`). Returns `None`
/// for empty/root inputs so an empty string cannot bypass default exclusions.
fn normalize_folder_prefix(raw: &str) -> Option<String> {
    let normalized = normalize_vault_path(raw);
    if normalized.is_empty() {
        return None;
    }
    Some(format!("{}/", normalized.to_ascii_lowercase()))
}

/// Whether `path` (vault-relative) is excluded given `include_folders` opt-ins.
fn is_path_excluded(path: &str, include_folders: &[String]) -> bool {
    let normalized = normalize_vault_path(path).to_ascii_lowercase();
    let default_excluded = DEFAULT_EXCLUDED_PREFIXES
        .iter()
        .any(|prefix| normalized.starts_with(prefix));
    if !default_excluded {
        return false;
    }
    !include_folders
        .iter()
        .filter_map(|folder| normalize_folder_prefix(folder))
        .any(|prefix| normalized.starts_with(&prefix))
}

/// Whether `path` (vault-relative) matches an optional `path_prefix` filter.
fn matches_path_prefix(path: &str, path_prefix: Option<&str>) -> bool {
    let Some(raw) = path_prefix else {
        return true;
    };
    let prefix = normalize_vault_path(raw).to_ascii_lowercase();
    if prefix.is_empty() {
        return true;
    }
    let path = normalize_vault_path(path).to_ascii_lowercase();
    path == prefix
        || path
            .strip_prefix(&prefix)
            .is_some_and(|rest| rest.starts_with('/'))
}

const DEFAULT_RECOMMEND_LIMIT: usize = 5;
const MAX_RECOMMEND_LIMIT: usize = 20;

/// Search result with scores
#[derive(Debug)]
struct SearchResult {
    note_name: String,
    path: String,
    semantic_score: f32,
    graph_score: f32,
    final_score: f32,
}

/// One recommended note, as returned in recommend's structured content.
#[derive(Debug, Serialize, PartialEq)]
pub struct Recommendation {
    pub path: String,
    pub name: String,
    pub score: f32,
    pub semantic: f32,
    pub graph: f32,
}

/// Everything a query needs, computed once per call.
struct QueryContext {
    /// Vault-relative paths the note references resolved to
    seed_paths: Vec<String>,
    /// (path, embedding) for every note in the vault
    note_embeddings: Vec<(String, Vec<f32>)>,
    /// None when there is neither text nor a resolvable reference
    query_embedding: Option<Vec<f32>>,
    /// Personalized PageRank from all seeds at once, keyed by path
    graph_scores: HashMap<String, f64>,
}

/// Execute the Search tool.
pub async fn execute(
    vault_path: &Path,
    graph: &GraphIndex,
    embeddings: &EmbeddingManager,
    params: &crate::SearchParams,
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
        "Starting search"
    );

    let (note_refs, remaining_text) = parse_query(&params.query);
    let context = prepare(
        vault_path,
        graph,
        embeddings,
        &note_refs,
        &remaining_text,
        &params.include_folders,
    )
    .await?;

    if context.note_embeddings.is_empty() {
        return Ok(CallToolResult::success(vec![Content::text(
            "No notes found in vault.",
        )]));
    }

    let semantic: Vec<(String, f32)> = match &context.query_embedding {
        Some(query_embedding) => context
            .note_embeddings
            .iter()
            .map(|(path, embedding)| {
                let score =
                    EmbeddingManager::cosine_similarity(query_embedding, embedding).unwrap_or(0.0);
                (path.clone(), score)
            })
            .collect(),
        None => Vec::new(),
    };

    let results = rank_search_results(
        &semantic,
        &context.graph_scores,
        &params.include_folders,
        params.path_prefix.as_deref(),
        limit,
    );

    tracing::info!(
        results = results.len(),
        top_score = results.first().map(|r| r.final_score).unwrap_or(0.0),
        "Search complete"
    );

    // Format output
    let output = format_results(&note_refs, &remaining_text, &results, params.debug);

    Ok(CallToolResult::success(vec![Content::text(output)]))
}

/// Filter, boost, sort, and truncate search candidates.
fn rank_search_results(
    semantic: &[(String, f32)],
    graph_scores: &HashMap<String, f64>,
    include_folders: &[String],
    path_prefix: Option<&str>,
    limit: usize,
) -> Vec<SearchResult> {
    let limit = limit.clamp(1, MAX_SEARCH_LIMIT);
    let mut results: Vec<SearchResult> = semantic
        .iter()
        .filter(|(path, semantic_score)| {
            *semantic_score >= MIN_SIMILARITY
                && !is_path_excluded(path, include_folders)
                && matches_path_prefix(path, path_prefix)
        })
        .map(|(path, semantic_score)| {
            let graph_score = graph_scores.get(path).copied().unwrap_or(0.0) as f32;
            // Apply multiplicative boost, capped at 100%
            let final_score = (*semantic_score * (1.0 + graph_score)).min(1.0);
            SearchResult {
                note_name: note_name(path),
                path: path.clone(),
                semantic_score: *semantic_score,
                graph_score,
                final_score,
            }
        })
        .collect();

    results.sort_by(|a, b| {
        b.final_score
            .total_cmp(&a.final_score)
            .then_with(|| a.path.cmp(&b.path))
    });
    results.truncate(limit);
    results
}

/// Execute the Recommend tool.
///
/// Seeds come from `seeds` plus any [[wiki-links]] in `query`. Candidates are the
/// notes with semantic similarity >= MIN_SIMILARITY plus the top GRAPH_CANDIDATES
/// by graph proximity; score = semantic + GRAPH_WEIGHT * graph (not capped).
/// Seed notes, `exclude` (paths or names), and default-excluded folders
/// (`archive/`, `private/` unless opted in via `include_folders`) never appear
/// in the results.
pub async fn recommend(
    vault_path: &Path,
    graph: &GraphIndex,
    embeddings: &EmbeddingManager,
    params: &crate::RecommendParams,
) -> Result<CallToolResult, ErrorData> {
    let (mut note_refs, remaining_text) = parse_query(&params.query);
    for seed in &params.seeds {
        if !note_refs.contains(seed) {
            note_refs.push(seed.clone());
        }
    }
    let limit = params
        .limit
        .unwrap_or(DEFAULT_RECOMMEND_LIMIT)
        .clamp(1, MAX_RECOMMEND_LIMIT);

    // `params.exclude_sections` is intentionally a forward-compat no-op in N0 until Wave 1 N4b.
    tracing::info!(
        query_len = remaining_text.len(),
        seeds = note_refs.len(),
        exclude = params.exclude.len(),
        exclude_sections = params.exclude_sections.len(),
        include_folders = params.include_folders.len(),
        "Starting recommend"
    );

    let context = prepare(
        vault_path,
        graph,
        embeddings,
        &note_refs,
        &remaining_text,
        &params.include_folders,
    )
    .await?;

    let mut excluded: HashSet<String> = context.seed_paths.iter().cloned().collect();
    for note_ref in &params.exclude {
        excluded.extend(resolve_note_ref(graph, note_ref));
    }

    let semantic: Vec<(String, f32)> = match &context.query_embedding {
        Some(query_embedding) => context
            .note_embeddings
            .iter()
            .map(|(path, embedding)| {
                let score =
                    EmbeddingManager::cosine_similarity(query_embedding, embedding).unwrap_or(0.0);
                (path.clone(), score)
            })
            .collect(),
        None => Vec::new(),
    };

    let results = rank_recommendations(
        &semantic,
        &context.graph_scores,
        &excluded,
        &params.include_folders,
        limit,
    );

    tracing::info!(results = results.len(), "Recommend complete");

    Ok(CallToolResult::structured(serde_json::json!({
        "query": remaining_text,
        "seeds": context.seed_paths,
        "results": results,
    })))
}

/// Rank recommend candidates: (semantic >= MIN_SIMILARITY) ∪ (top GRAPH_CANDIDATES by graph).
fn rank_recommendations(
    semantic: &[(String, f32)],
    graph_scores: &HashMap<String, f64>,
    excluded: &HashSet<String>,
    include_folders: &[String],
    limit: usize,
) -> Vec<Recommendation> {
    let limit = limit.clamp(1, MAX_RECOMMEND_LIMIT);
    let semantic_by_path: HashMap<&str, f32> = semantic
        .iter()
        .map(|(path, score)| (path.as_str(), *score))
        .collect();

    let mut candidates: HashSet<&str> = semantic
        .iter()
        .filter(|(_, score)| *score >= MIN_SIMILARITY)
        .map(|(path, _)| path.as_str())
        .collect();

    let mut by_graph: Vec<(&str, f64)> = graph_scores
        .iter()
        .filter(|(path, _)| {
            !excluded.contains(path.as_str()) && !is_path_excluded(path, include_folders)
        })
        .map(|(path, score)| (path.as_str(), *score))
        .collect();
    by_graph.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    candidates.extend(
        by_graph
            .into_iter()
            .take(GRAPH_CANDIDATES)
            .map(|(path, _)| path),
    );

    let mut results: Vec<Recommendation> = candidates
        .into_iter()
        .filter(|path| !excluded.contains(*path) && !is_path_excluded(path, include_folders))
        .map(|path| {
            let semantic = semantic_by_path.get(path).copied().unwrap_or(0.0);
            let graph = graph_scores.get(path).copied().unwrap_or(0.0) as f32;
            Recommendation {
                path: path.to_string(),
                name: note_name(path),
                score: semantic + GRAPH_WEIGHT * graph,
                semantic,
                graph,
            }
        })
        .collect();

    results.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.path.cmp(&b.path))
    });
    results.truncate(limit);
    results
}

/// Resolve seed references while filtering out default-excluded folders unless opted in.
fn resolve_seed_paths(
    graph: &GraphIndex,
    note_refs: &[String],
    include_folders: &[String],
) -> Vec<String> {
    let mut seed_paths: Vec<String> = Vec::new();
    for note_ref in note_refs {
        for path in resolve_note_ref(graph, note_ref) {
            if !is_path_excluded(&path, include_folders) && !seed_paths.contains(&path) {
                seed_paths.push(path);
            }
        }
    }
    seed_paths
}

/// Resolve seeds, embed the vault and the query, and run PageRank once.
async fn prepare(
    vault_path: &Path,
    graph: &GraphIndex,
    embeddings: &EmbeddingManager,
    note_refs: &[String],
    remaining_text: &str,
    include_folders: &[String],
) -> Result<QueryContext, ErrorData> {
    let seed_paths = resolve_seed_paths(graph, note_refs, include_folders);

    let notes = get_all_notes(vault_path, graph).await;

    tracing::info!(
        vault_notes = notes.len(),
        wiki_links = note_refs.len(),
        seeds = seed_paths.len(),
        "Computing embeddings"
    );

    let note_embeddings = if notes.is_empty() {
        Vec::new()
    } else {
        embeddings.get_embeddings_batch(&notes).await.map_err(|e| {
            ErrorData::internal_error(format!("Failed to compute embeddings: {}", e), None)
        })?
    };

    let query_embedding = build_query_embedding(
        embeddings,
        &note_embeddings,
        &seed_paths,
        note_refs,
        remaining_text,
    )
    .await
    .map_err(|e| {
        ErrorData::internal_error(format!("Failed to build query embedding: {}", e), None)
    })?;

    let graph_scores = if seed_paths.is_empty() {
        HashMap::new()
    } else {
        personalized_pagerank(graph, &seed_paths)
    };

    Ok(QueryContext {
        seed_paths,
        note_embeddings,
        query_embedding,
        graph_scores,
    })
}

/// Parse wiki-links from query string.
fn parse_query(query: &str) -> (Vec<String>, String) {
    let mut note_refs = Vec::new();
    let mut remaining = query.to_string();

    // Find all [[wiki-links]] using pre-compiled regex
    for cap in WIKI_LINK_RE.captures_iter(query) {
        if let Some(m) = cap.get(1) {
            // Extract note name (handle aliases like [[Note|alias]])
            let note_ref = m.as_str();
            let note_name = note_ref.split('|').next().unwrap_or(note_ref);
            note_refs.push(note_name.to_string());
        }
    }

    // Remove wiki-links from remaining text
    remaining = WIKI_LINK_RE.replace_all(&remaining, "").to_string();
    remaining = remaining.trim().to_string();

    // Normalize whitespace using pre-compiled regex
    remaining = WHITESPACE_RE.replace_all(&remaining, " ").to_string();

    (note_refs, remaining)
}

/// Build the query embedding: the average of the seed notes' cached embeddings
/// and the embedding of the remaining text.
///
/// Seed embeddings come straight from the vault batch (keyed by path), so seeds
/// are never re-read or re-embedded. If no reference resolved and there is no
/// text, the reference names themselves are embedded.
async fn build_query_embedding(
    embeddings: &EmbeddingManager,
    note_embeddings: &[(String, Vec<f32>)],
    seed_paths: &[String],
    note_refs: &[String],
    remaining_text: &str,
) -> Result<Option<Vec<f32>>> {
    let mut vectors: Vec<Vec<f32>> = note_embeddings
        .iter()
        .filter(|(path, _)| seed_paths.contains(path))
        .map(|(_, embedding)| embedding.clone())
        .collect();

    // The remaining text, else (when no seed resolved) the reference names.
    let mut query_texts: Vec<String> = Vec::new();
    if !remaining_text.is_empty() {
        query_texts.push(remaining_text.to_string());
    } else if vectors.is_empty() && !note_refs.is_empty() {
        query_texts.push(note_refs.join(" "));
    }

    // Query embeddings are encoded explicitly and never written to the note
    // cache: they are ephemeral, not content-addressed by note path.
    if !query_texts.is_empty() {
        vectors.extend(embeddings.encode_query_texts(&query_texts).await?);
    }

    Ok(average(&vectors))
}

/// Element-wise mean of embeddings, `None` for an empty list, zero-length
/// vectors, or mismatched dimensions.
fn average(vectors: &[Vec<f32>]) -> Option<Vec<f32>> {
    let dim = vectors.first()?.len();
    if dim == 0 || vectors.iter().any(|v| v.len() != dim) {
        return None;
    }
    let mut combined = vec![0.0; dim];
    for vector in vectors {
        for (sum, val) in combined.iter_mut().zip(vector) {
            *sum += val;
        }
    }
    for val in &mut combined {
        *val /= vectors.len() as f32;
    }
    Some(combined)
}

/// Get all markdown notes in the vault.
async fn get_all_notes(vault_path: &Path, graph: &GraphIndex) -> Vec<(String, String)> {
    let mut notes = Vec::new();

    for rel_path in graph.all_paths() {
        let full_path = vault_path.join(rel_path);
        if let Ok(content) = fs::read_to_string(&full_path).await {
            notes.push((rel_path.clone(), content));
        }
    }

    notes
}

/// Note name (file stem) of a vault-relative path.
fn note_name(path: &str) -> String {
    Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_string()
}

/// Format search results for output.
fn format_results(
    note_refs: &[String],
    remaining_text: &str,
    results: &[SearchResult],
    debug: bool,
) -> String {
    let mut output = String::from("# Search Results\n\n");

    // Show what we're searching for
    if !note_refs.is_empty() || !remaining_text.is_empty() {
        output.push_str("Searching using: ");
        let parts: Vec<String> = note_refs
            .iter()
            .map(|n| format!("[[{}]]", n))
            .chain(if remaining_text.is_empty() {
                None
            } else {
                Some(format!("\"{}\"", remaining_text))
            })
            .collect();
        output.push_str(&parts.join(", "));
        output.push_str("\n\n");
    }

    if results.is_empty() {
        output.push_str("No relevant notes found.\n");
        return output;
    }

    output.push_str(&format!("Found {} relevant notes:\n\n", results.len()));

    for (i, result) in results.iter().enumerate() {
        let percent = (result.final_score * 100.0) as i32;
        output.push_str(&format!(
            "{}. **[[{}]]** ({}% relevant)\n",
            i + 1,
            result.note_name,
            percent
        ));

        if debug {
            let semantic_pct = (result.semantic_score * 100.0) as i32;
            let graph_pct = (result.graph_score * 100.0) as i32;

            output.push_str(&format!("   - Semantic: {}%\n", semantic_pct));
            output.push_str(&format!("   - Graph: {}%\n", graph_pct));

            // Show boost calculation
            if result.graph_score > 0.0 {
                let boosted = result.semantic_score * (1.0 + result.graph_score);
                if boosted > 1.0 {
                    output.push_str(&format!(
                        "   - Boost: {}% × {:.2} = {:.0}% (capped at 100%)\n",
                        semantic_pct,
                        1.0 + result.graph_score,
                        boosted * 100.0
                    ));
                } else {
                    output.push_str(&format!(
                        "   - Boost: {}% × {:.2} = {}%\n",
                        semantic_pct,
                        1.0 + result.graph_score,
                        percent
                    ));
                }
            }
        }

        output.push_str(&format!("   - Path: `{}`\n", result.path));
        output.push('\n');
    }

    output.push_str("*Use ReadNote to view note contents*\n");

    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_query_single_note() {
        let (refs, remaining) = parse_query("[[TypeScript]]");
        assert_eq!(refs, vec!["TypeScript"]);
        assert_eq!(remaining, "");
    }

    #[test]
    fn test_parse_query_multiple_notes() {
        let (refs, remaining) = parse_query("[[TypeScript]] [[Projects]]");
        assert_eq!(refs, vec!["TypeScript", "Projects"]);
        assert_eq!(remaining, "");
    }

    #[test]
    fn test_parse_query_mixed() {
        let (refs, remaining) = parse_query("type safety in [[TypeScript]]");
        assert_eq!(refs, vec!["TypeScript"]);
        assert_eq!(remaining, "type safety in");
    }

    #[test]
    fn test_parse_query_with_alias() {
        let (refs, remaining) = parse_query("[[Note Name|alias]]");
        assert_eq!(refs, vec!["Note Name"]);
        assert_eq!(remaining, "");
    }

    #[test]
    fn test_parse_query_plain_text() {
        let (refs, remaining) = parse_query("just plain text");
        assert!(refs.is_empty());
        assert_eq!(remaining, "just plain text");
    }

    fn semantic(entries: &[(&str, f32)]) -> Vec<(String, f32)> {
        entries.iter().map(|(p, s)| (p.to_string(), *s)).collect()
    }

    fn graph(entries: &[(&str, f64)]) -> HashMap<String, f64> {
        entries.iter().map(|(p, s)| (p.to_string(), *s)).collect()
    }

    #[test]
    fn test_rank_adds_graph_only_candidates() {
        let sem = semantic(&[("a.md", 0.6), ("b.md", 0.1)]);
        let gr = graph(&[("b.md", 1.0)]);
        let results = rank_recommendations(&sem, &gr, &HashSet::new(), &[], 5);

        let paths: Vec<&str> = results.iter().map(|r| r.path.as_str()).collect();
        assert_eq!(paths, vec!["a.md", "b.md"]);
        assert!((results[1].score - (0.1 + GRAPH_WEIGHT)).abs() < 1e-6);
        assert_eq!(results[1].name, "b");
    }

    #[test]
    fn test_rank_scores_are_uncapped_and_ordered() {
        let sem = semantic(&[("x/a.md", 0.9), ("b.md", 0.95)]);
        let gr = graph(&[("x/a.md", 1.0), ("b.md", 0.1)]);
        let results = rank_recommendations(&sem, &gr, &HashSet::new(), &[], 5);

        assert_eq!(results[0].path, "x/a.md");
        assert!(results[0].score > 1.0);
        assert!(results[0].score > results[1].score);
    }

    #[test]
    fn test_rank_excludes_and_limits() {
        let sem = semantic(&[("a.md", 0.9), ("b.md", 0.8), ("c.md", 0.7), ("d.md", 0.2)]);
        let gr = graph(&[("seed.md", 1.0), ("a.md", 0.5)]);
        let excluded: HashSet<String> = ["seed.md", "a.md"].iter().map(|s| s.to_string()).collect();
        let results = rank_recommendations(&sem, &gr, &excluded, &[], 2);

        let paths: Vec<&str> = results.iter().map(|r| r.path.as_str()).collect();
        assert_eq!(paths, vec!["b.md", "c.md"]);
    }

    #[test]
    fn test_rank_skips_archive_and_private_but_keeps_personal() {
        let sem = semantic(&[
            ("archive/old.md", 0.95),
            ("private/secret.md", 0.92),
            ("personal/notes/2025.md", 0.9),
            ("projects/live.md", 0.6),
            ("knowledge/private/notes.md", 0.5),
        ]);
        let gr = graph(&[
            ("archive/README.md", 1.0),
            ("private/diary.md", 1.0),
            ("personal/misc/x.md", 0.8),
            ("projects/live.md", 0.2),
        ]);
        let results = rank_recommendations(&sem, &gr, &HashSet::new(), &[], 5);

        let paths: Vec<&str> = results.iter().map(|r| r.path.as_str()).collect();
        assert_eq!(
            paths,
            vec![
                "personal/notes/2025.md",
                "projects/live.md",
                "knowledge/private/notes.md",
                "personal/misc/x.md",
            ]
        );
    }

    #[test]
    fn test_rank_recommendations_include_folders_opt_in() {
        let sem = semantic(&[
            ("archive/old.md", 0.95),
            ("private/secret.md", 0.9),
            ("projects/live.md", 0.6),
        ]);
        let gr = graph(&[("archive/README.md", 1.0), ("private/diary.md", 1.0)]);

        let results = rank_recommendations(&sem, &gr, &HashSet::new(), &["archive".to_string()], 5);
        let paths: Vec<&str> = results.iter().map(|r| r.path.as_str()).collect();
        assert_eq!(
            paths,
            vec!["archive/old.md", "projects/live.md", "archive/README.md"]
        );
    }

    #[test]
    fn test_rank_search_excludes_archive_and_private_but_keeps_personal() {
        let sem = semantic(&[
            ("archive/old.md", 0.95),
            ("private/secret.md", 0.92),
            ("personal/goals.md", 0.85),
            ("plans/search.md", 0.7),
        ]);
        let results = rank_search_results(&sem, &HashMap::new(), &[], None, 10);
        let paths: Vec<&str> = results.iter().map(|r| r.path.as_str()).collect();
        assert_eq!(paths, vec!["personal/goals.md", "plans/search.md"]);
    }

    #[test]
    fn test_rank_search_include_folders_and_path_prefix_and_limit() {
        let sem = semantic(&[
            ("archive/old.md", 0.95),
            ("archive/journal/2025.md", 0.93),
            ("private/secret.md", 0.92),
            ("plans/a.md", 0.8),
            ("plans/sub/b.md", 0.75),
            ("plans-old/c.md", 0.9),
        ]);

        // Opt into archive/ (normalizing missing trailing slash); private/ stays excluded
        let with_archive =
            rank_search_results(&sem, &HashMap::new(), &["archive".to_string()], None, 10);
        let paths: Vec<&str> = with_archive.iter().map(|r| r.path.as_str()).collect();
        assert_eq!(
            paths,
            vec![
                "archive/old.md",
                "archive/journal/2025.md",
                "plans-old/c.md",
                "plans/a.md",
                "plans/sub/b.md",
            ]
        );

        // Opt into private/
        let with_private = rank_search_results(
            &sem,
            &HashMap::new(),
            &["private/".to_string()],
            Some("private/"),
            10,
        );
        assert_eq!(
            with_private
                .iter()
                .map(|r| r.path.as_str())
                .collect::<Vec<_>>(),
            vec!["private/secret.md"]
        );

        // path_prefix filters accurately without matching sibling prefix plans-old/
        let plans_only = rank_search_results(&sem, &HashMap::new(), &[], Some("plans"), 10);
        assert_eq!(
            plans_only
                .iter()
                .map(|r| r.path.as_str())
                .collect::<Vec<_>>(),
            vec!["plans/a.md", "plans/sub/b.md"]
        );

        // path_prefix does not bypass default exclusions without include_folders
        let private_blocked = rank_search_results(&sem, &HashMap::new(), &[], Some("private/"), 10);
        assert!(private_blocked.is_empty());

        // limit clamps cleanly (0 -> 1, 100 -> 50)
        let clamped_low = rank_search_results(&sem, &HashMap::new(), &[], None, 0);
        assert_eq!(clamped_low.len(), 1);
        assert_eq!(clamped_low[0].path, "plans-old/c.md");

        let many: Vec<(String, f32)> = (0..60)
            .map(|i| (format!("plans/note-{i:02}.md"), 0.8))
            .collect();
        let clamped_high = rank_search_results(&many, &HashMap::new(), &[], None, 100);
        assert_eq!(clamped_high.len(), MAX_SEARCH_LIMIT);
    }

    /// Query text (and the ref-name fallback) is encoded ephemerally: neither
    /// path writes a `__query__` entry into the persisted note cache, and
    /// arbitrary provider dimensions work without hardcoded 384 assumptions.
    #[tokio::test]
    async fn test_build_query_embedding_does_not_persist_queries() {
        use crate::embeddings::provider::StubEmbeddingProvider;
        use std::sync::Arc;

        let vault = tempfile::tempdir().unwrap();
        let dim = 24;
        let manager =
            EmbeddingManager::with_provider(vault.path(), Arc::new(StubEmbeddingProvider::new(dim)));
        manager.initialize().await.unwrap();

        let text = build_query_embedding(&manager, &[], &[], &[], "keep tomatoes alive")
            .await
            .unwrap();
        assert_eq!(text.map(|e| e.len()), Some(dim));

        let refs = vec!["Unresolved Note".to_string()];
        let fallback = build_query_embedding(&manager, &[], &[], &refs, "")
            .await
            .unwrap();
        assert_eq!(fallback.map(|e| e.len()), Some(dim));

        assert_eq!(manager.encoded_text_count(), 2);
        assert!(
            !vault
                .path()
                .join(".obsidian")
                .join("memory-embedding-cache-v1.json")
                .exists()
        );
    }

    #[test]
    fn test_is_path_excluded() {
        assert!(is_path_excluded("archive/old.md", &[]));
        assert!(is_path_excluded("Archive/old.md", &[]));
        assert!(is_path_excluded("archive/journal/2025.md", &[]));
        assert!(is_path_excluded("private/secret.md", &[]));
        assert!(is_path_excluded("Private/secret.md", &[]));
        assert!(is_path_excluded("./private/secret.md", &[]));
        assert!(is_path_excluded("private\\secret.md", &[]));
        assert!(!is_path_excluded("personal/notes/2025.md", &[]));
        assert!(!is_path_excluded("projects/archive.md", &[]));
        assert!(!is_path_excluded("knowledge/private/x.md", &[]));
        assert!(!is_path_excluded("archived.md", &[]));
        assert!(!is_path_excluded("archive-notes/foo.md", &[]));
        assert!(!is_path_excluded("private-key.md", &[]));

        // Opt-in normalization & empty/root guards
        assert!(!is_path_excluded(
            "archive/old.md",
            &["archive".to_string()]
        ));
        assert!(!is_path_excluded(
            "archive/old.md",
            &["/archive/".to_string()]
        ));
        assert!(!is_path_excluded(
            "archive/old.md",
            &["./archive".to_string()]
        ));
        assert!(!is_path_excluded(
            "archive/old.md",
            &["Archive/".to_string()]
        ));
        assert!(!is_path_excluded(
            "Archive/old.md",
            &["archive\\".to_string()]
        ));
        assert!(is_path_excluded(
            "private/secret.md",
            &["archive/".to_string()]
        ));
        assert!(is_path_excluded(
            "private/secret.md",
            &[
                "".to_string(),
                "/".to_string(),
                ".".to_string(),
                "./".to_string()
            ]
        ));
    }

    #[test]
    fn test_matches_path_prefix() {
        assert!(matches_path_prefix("plans/a.md", None));
        assert!(matches_path_prefix("plans/a.md", Some("")));
        assert!(matches_path_prefix("plans/a.md", Some("/")));
        assert!(matches_path_prefix("plans/a.md", Some(".")));
        assert!(matches_path_prefix("plans/a.md", Some("./")));
        assert!(matches_path_prefix("plans/a.md", Some("plans/")));
        assert!(matches_path_prefix("plans/a.md", Some("plans")));
        assert!(matches_path_prefix("plans/a.md", Some("/plans/")));
        assert!(matches_path_prefix("plans/a.md", Some("./plans/")));
        assert!(matches_path_prefix("plans/a.md", Some("plans\\")));
        assert!(matches_path_prefix("plans/a.md", Some("plans//")));
        assert!(matches_path_prefix("plans/a.md", Some("Plans/")));
        assert!(matches_path_prefix("Plans/a.md", Some("plans/")));
        assert!(matches_path_prefix("plans/a.md", Some("plans/a.md")));
        assert!(!matches_path_prefix("plans-old/a.md", Some("plans")));
        assert!(!matches_path_prefix("plans-old/a.md", Some("plans/")));
        assert!(!matches_path_prefix("projects/plans/a.md", Some("plans/")));
    }

    #[tokio::test]
    async fn test_prepare_filters_excluded_folder_seeds_unless_opted_in() {
        use crate::embeddings::provider::StubEmbeddingProvider;
        use std::sync::Arc;

        let vault = tempfile::tempdir().unwrap();
        let manager =
            EmbeddingManager::with_provider(vault.path(), Arc::new(StubEmbeddingProvider::new(16)));
        manager.initialize().await.unwrap();

        let mut graph = GraphIndex::new();
        graph.update_note(
            "Index",
            std::path::PathBuf::from("knowledge/Index.md"),
            HashSet::new(),
        );
        graph.update_note(
            "Index",
            std::path::PathBuf::from("private/Index.md"),
            HashSet::new(),
        );

        let refs = vec!["Index".to_string()];

        let default_ctx = prepare(vault.path(), &graph, &manager, &refs, "", &[])
            .await
            .unwrap();
        assert_eq!(default_ctx.seed_paths, vec!["knowledge/Index.md"]);

        let opted_in_ctx = prepare(
            vault.path(),
            &graph,
            &manager,
            &refs,
            "",
            &["private/".to_string()],
        )
        .await
        .unwrap();
        assert_eq!(
            opted_in_ctx.seed_paths,
            vec!["knowledge/Index.md", "private/Index.md"]
        );
    }

    #[test]
    fn test_average() {
        assert!(average(&[]).is_none());
        assert!(average(&[vec![]]).is_none());
        assert!(average(&[vec![1.0, 2.0], vec![1.0]]).is_none());

        for dim in [4, 16, 512] {
            let mut a = vec![0.0; dim];
            let mut b = vec![0.0; dim];
            a[0] = 1.0;
            b[0] = 3.0;
            let avg = average(&[a, b]).unwrap();
            assert_eq!(avg.len(), dim);
            assert!((avg[0] - 2.0).abs() < 1e-6);
        }
    }
}
