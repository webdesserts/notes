//! FTS5 query sanitizer, AND/OR query builders, and BM25 score normalization.
//!
//! Pairs with SQLite's `unicode61` tokenizer (which splits on all non-alphanumeric
//! characters) by turning punctuation-bearing identifiers (`search.rs`, `foo:bar`,
//! `personalized_pagerank`, `a-b`) into exact adjacent FTS5 phrase clauses and
//! double-quoting every clause so FTS5 operators (`AND`, `OR`, `NOT`, `NEAR`,
//! `*`, `:`, `^`, parentheses) in arbitrary user or agent input can never trigger
//! SQLite syntax errors.

use std::collections::{HashMap, HashSet};

/// Locked Gate `G1` BM25 half-saturation constant (`B_0.5 = 15.0`).
///
/// At `|bm25| == 15.0`, [`normalize_bm25_saturating`] evaluates to `0.5`.
pub const BM25_HALF_SATURATION: f64 = 15.0;

/// Column weights for `chunks_fts(title, tags, aliases, section_path, text_body)`.
pub const FTS_COLUMN_WEIGHTS: [f64; 5] = [4.0, 2.5, 3.5, 2.0, 1.0];

/// Maximum number of clauses emitted in Search (AND) mode.
const MAX_SEARCH_CLAUSES: usize = 32;

/// Maximum number of top terms emitted in Recommend (OR) mode.
const MAX_RECOMMEND_TERMS: usize = 12;

/// FTS5 query construction mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FtsQueryMode {
    /// Interactive search: preserves quoted phrases and combines clauses with `AND`.
    Search,
    /// Automatic recommendation: extracts up to 12 high-information non-stopword
    /// terms/identifiers from long free-form context and combines them with `OR`.
    Recommend,
}

/// Sanitized FTS5 `MATCH` expression ready to bind to SQLite.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SanitizedFtsQuery {
    /// Safe FTS5 `MATCH` expression (never empty).
    pub match_expr: String,
    /// Normalized lowercase query terms/phrases represented in `match_expr`.
    pub terms: Vec<String>,
    /// Mode used to construct this query.
    pub mode: FtsQueryMode,
}

/// Build a safe FTS5 query for the requested mode.
///
/// Returns `None` when the input contains no searchable alphanumeric tokens
/// (or, in [`FtsQueryMode::Recommend`], only stopwords/punctuation).
pub fn build_fts_query(raw: &str, mode: FtsQueryMode) -> Option<SanitizedFtsQuery> {
    match mode {
        FtsQueryMode::Search => build_search_query(raw),
        FtsQueryMode::Recommend => build_recommend_query(raw),
    }
}

/// Build an FTS5 `AND` query with quoted-phrase support for interactive `search`.
pub fn build_search_query(raw: &str) -> Option<SanitizedFtsQuery> {
    let mut clauses = Vec::new();
    let mut terms = Vec::new();
    let mut seen = HashSet::new();

    for segment in split_quoted_segments(raw) {
        if clauses.len() >= MAX_SEARCH_CLAUSES {
            break;
        }
        match segment {
            Segment::Quoted(inner) => {
                let parts = extract_alnum_parts(inner);
                if parts.is_empty() {
                    continue;
                }
                let normalized = parts.join(" ");
                if seen.insert(normalized.clone()) {
                    clauses.push(format_fts_phrase(&parts));
                    terms.push(normalized);
                }
            }
            Segment::Unquoted(text) => {
                for word in text.split_whitespace() {
                    if clauses.len() >= MAX_SEARCH_CLAUSES {
                        break;
                    }
                    let parts = extract_alnum_parts(word);
                    if parts.is_empty() {
                        continue;
                    }
                    let normalized = parts.join(" ");
                    if seen.insert(normalized.clone()) {
                        clauses.push(format_fts_phrase(&parts));
                        terms.push(normalized);
                    }
                }
            }
        }
    }

    if clauses.is_empty() {
        return None;
    }

    Some(SanitizedFtsQuery {
        match_expr: clauses.join(" AND "),
        terms,
        mode: FtsQueryMode::Search,
    })
}

/// Build an FTS5 `OR` query of up to 12 high-information terms for `recommend`.
///
/// Filters common English stopwords and punctuation-only tokens while prioritizing
/// identifiers (paths, snake_case, kebab-case, digits/SHAs) and rarer/longer words
/// so long reasoning excerpts boost exact matches without returning 0 FTS hits.
pub fn build_recommend_query(raw: &str) -> Option<SanitizedFtsQuery> {
    struct Candidate {
        normalized: String,
        clause: String,
        first_pos: (usize, usize),
        count: usize,
        is_compound: bool,
        has_digit: bool,
        char_len: usize,
    }

    let mut by_key: HashMap<String, Candidate> = HashMap::new();

    for (pos, raw_token) in raw.split_whitespace().enumerate() {
        let trimmed = raw_token.trim_matches(|c: char| !c.is_alphanumeric());
        if trimmed.is_empty() {
            continue;
        }
        let parts = extract_alnum_parts(trimmed);
        if parts.is_empty() {
            continue;
        }

        // Do not treat English contractions/possessives whose only internal punctuation
        // is an ASCII or curly apostrophe (`'` / `’`) as compound code identifiers.
        let only_apostrophe_punct = trimmed
            .chars()
            .filter(|c| !c.is_alphanumeric())
            .all(|c| matches!(c, '\'' | '\u{2019}'));

        // If this is a compound identifier (e.g., `search.rs`, `personalized_pagerank`,
        // `foo:bar`, `a-b`), keep it as a phrase if at least one part is informative.
        if parts.len() >= 2 && parts.len() <= 5 && !only_apostrophe_punct {
            let any_informative = parts
                .iter()
                .any(|p| p.chars().count() >= 2 && !is_stopword(p));
            if any_informative {
                let normalized = parts.join(" ");
                let has_digit = parts.iter().any(|p| p.chars().any(|c| c.is_ascii_digit()));
                let char_len = normalized.chars().count();
                by_key
                    .entry(normalized.clone())
                    .and_modify(|c| c.count += 1)
                    .or_insert(Candidate {
                        normalized,
                        clause: format_fts_phrase(&parts),
                        first_pos: (pos, 0),
                        count: 1,
                        is_compound: true,
                        has_digit,
                        char_len,
                    });
                continue;
            }
        }

        // Otherwise add individual non-stopword alphanumeric parts.
        for (sub_idx, part) in parts.into_iter().enumerate() {
            if part.chars().count() < 2 || is_stopword(&part) {
                continue;
            }
            let has_digit = part.chars().any(|c| c.is_ascii_digit());
            let char_len = part.chars().count();
            by_key
                .entry(part.clone())
                .and_modify(|c| c.count += 1)
                .or_insert(Candidate {
                    clause: format_fts_phrase(std::slice::from_ref(&part)),
                    normalized: part,
                    first_pos: (pos, sub_idx),
                    count: 1,
                    is_compound: false,
                    has_digit,
                    char_len,
                });
        }
    }

    if by_key.is_empty() {
        return None;
    }

    let mut candidates: Vec<Candidate> = by_key.into_values().collect();
    // Rank candidates: compound identifiers & digit-bearing tokens (SHAs/ports/versions)
    // first, then term frequency (log-dampened) and length, with deterministic tie-breaks.
    candidates.sort_by(|a, b| {
        let score = |c: &Candidate| -> f64 {
            let tf = 1.0 + (c.count as f64).ln();
            let compound_bonus = if c.is_compound { 3.0 } else { 0.0 };
            let digit_bonus = if c.has_digit { 1.5 } else { 0.0 };
            let len_bonus = (c.char_len.min(16) as f64) * 0.15;
            tf + compound_bonus + digit_bonus + len_bonus
        };
        score(b)
            .total_cmp(&score(a))
            .then_with(|| a.first_pos.cmp(&b.first_pos))
            .then_with(|| a.normalized.cmp(&b.normalized))
    });

    candidates.truncate(MAX_RECOMMEND_TERMS);
    // Re-sort selected terms by original appearance order for deterministic output.
    candidates.sort_by(|a, b| {
        a.first_pos
            .cmp(&b.first_pos)
            .then_with(|| a.normalized.cmp(&b.normalized))
    });

    let clauses: Vec<String> = candidates.iter().map(|c| c.clause.clone()).collect();
    let terms: Vec<String> = candidates.into_iter().map(|c| c.normalized).collect();

    Some(SanitizedFtsQuery {
        match_expr: clauses.join(" OR "),
        terms,
        mode: FtsQueryMode::Recommend,
    })
}

/// Saturating BM25 normalization using the locked Gate `G1` calibration (`B_0.5 = 15.0`):
///
/// `|bm25| / (|bm25| + B_0.5)` in `[0.0, 1.0)`.
///
/// SQLite's `bm25()` returns negative values where more negative means a stronger
/// lexical match; taking `abs()` maps stronger matches monotonically toward `1.0`.
pub fn normalize_bm25_saturating(bm25_raw: f64) -> f64 {
    normalize_bm25_with_half_sat(bm25_raw, BM25_HALF_SATURATION)
}

/// Saturating BM25 normalization with an explicit half-saturation constant `b_half`.
pub fn normalize_bm25_with_half_sat(bm25_raw: f64, b_half: f64) -> f64 {
    if !bm25_raw.is_finite() || !b_half.is_finite() || b_half <= 0.0 {
        return 0.0;
    }
    let mag = bm25_raw.abs();
    if mag == 0.0 {
        return 0.0;
    }
    (mag / (mag + b_half)).clamp(0.0, 1.0)
}

/// Coverage-weighted lexical evidence in `[0.0, 1.0]` combining saturating BM25
/// (`B_0.5 = 15.0`) with query-term coverage (`0.35 + 0.65 * matched / total`).
pub fn lexical_score_with_coverage(
    bm25_raw: f64,
    matched_terms: usize,
    query_terms: usize,
) -> f64 {
    let base = normalize_bm25_saturating(bm25_raw);
    if base == 0.0 || query_terms == 0 {
        return 0.0;
    }
    let coverage = (matched_terms.min(query_terms) as f64) / (query_terms as f64);
    (base * (0.35 + 0.65 * coverage)).clamp(0.0, 1.0)
}

/// Return the subset of sanitized `query_terms` that appear in any of `haystacks`
/// under `unicode61`-equivalent lowercase alphanumeric tokenization.
pub fn matched_query_terms(query_terms: &[String], haystacks: &[&str]) -> Vec<String> {
    if query_terms.is_empty() {
        return Vec::new();
    }
    // Join tokenized haystacks with spaces, padded at both ends for boundary matching,
    // inserting a `\0` sentinel between distinct haystacks so multi-token phrases
    // cannot falsely match across field boundaries (matching SQLite FTS5 columns).
    let mut normalized_corpus = String::from(" ");
    for h in haystacks {
        for part in extract_alnum_parts(h) {
            normalized_corpus.push_str(&part);
            normalized_corpus.push(' ');
        }
        normalized_corpus.push('\0');
        normalized_corpus.push(' ');
    }

    query_terms
        .iter()
        .filter(|term| {
            if term.is_empty() {
                return false;
            }
            let needle = format!(" {term} ");
            normalized_corpus.contains(&needle)
        })
        .cloned()
        .collect()
}

enum Segment<'a> {
    Quoted(&'a str),
    Unquoted(&'a str),
}

/// Split raw query into quoted and unquoted segments. Unbalanced trailing quotes
/// are treated safely as quoted content rather than failing.
fn split_quoted_segments(raw: &str) -> Vec<Segment<'_>> {
    let mut segments = Vec::new();
    let mut in_quotes = false;
    let mut start = 0usize;

    for (idx, ch) in raw.char_indices() {
        if ch == '"' {
            if idx > start {
                let slice = &raw[start..idx];
                if in_quotes {
                    segments.push(Segment::Quoted(slice));
                } else {
                    segments.push(Segment::Unquoted(slice));
                }
            }
            in_quotes = !in_quotes;
            start = idx + ch.len_utf8();
        }
    }

    if start < raw.len() {
        let tail = &raw[start..];
        if in_quotes {
            segments.push(Segment::Quoted(tail));
        } else {
            segments.push(Segment::Unquoted(tail));
        }
    }

    segments
}

/// Extract lowercase alphanumeric runs matching SQLite's `unicode61` tokenization.
fn extract_alnum_parts(input: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut current = String::new();

    for ch in input.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                current.push(lc);
            }
        } else if !current.is_empty() {
            parts.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        parts.push(current);
    }

    parts
}

/// Format one or more already-alphanumeric lowercase parts as a double-quoted
/// FTS5 phrase literal.
fn format_fts_phrase(parts: &[String]) -> String {
    let mut out = String::with_capacity(parts.iter().map(|p| p.len() + 1).sum::<usize>() + 2);
    out.push('"');
    for (i, part) in parts.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(part);
    }
    out.push('"');
    out
}

/// Compact English + conversational stopword list for `recommend` OR-mode term extraction.
fn is_stopword(word: &str) -> bool {
    matches!(
        word,
        "a" | "about"
            | "above"
            | "after"
            | "again"
            | "against"
            | "ain"
            | "all"
            | "also"
            | "am"
            | "an"
            | "and"
            | "any"
            | "are"
            | "aren"
            | "as"
            | "at"
            | "be"
            | "because"
            | "been"
            | "before"
            | "being"
            | "below"
            | "between"
            | "both"
            | "but"
            | "by"
            | "can"
            | "cool"
            | "could"
            | "couldn"
            | "did"
            | "didn"
            | "do"
            | "does"
            | "doesn"
            | "doing"
            | "don"
            | "done"
            | "down"
            | "during"
            | "each"
            | "even"
            | "few"
            | "for"
            | "from"
            | "further"
            | "get"
            | "good"
            | "got"
            | "great"
            | "had"
            | "hadn"
            | "has"
            | "hasn"
            | "have"
            | "haven"
            | "having"
            | "he"
            | "hello"
            | "her"
            | "here"
            | "hers"
            | "herself"
            | "hey"
            | "hi"
            | "him"
            | "himself"
            | "his"
            | "how"
            | "if"
            | "in"
            | "into"
            | "is"
            | "isn"
            | "it"
            | "its"
            | "itself"
            | "just"
            | "let"
            | "like"
            | "ll"
            | "made"
            | "make"
            | "may"
            | "me"
            | "might"
            | "mightn"
            | "more"
            | "most"
            | "much"
            | "must"
            | "mustn"
            | "my"
            | "myself"
            | "need"
            | "needn"
            | "nice"
            | "no"
            | "nor"
            | "not"
            | "now"
            | "of"
            | "off"
            | "ok"
            | "okay"
            | "on"
            | "once"
            | "one"
            | "only"
            | "or"
            | "other"
            | "our"
            | "ours"
            | "ourselves"
            | "out"
            | "over"
            | "own"
            | "please"
            | "re"
            | "same"
            | "see"
            | "shan"
            | "she"
            | "should"
            | "shouldn"
            | "so"
            | "some"
            | "still"
            | "such"
            | "sure"
            | "than"
            | "thank"
            | "thanks"
            | "that"
            | "the"
            | "their"
            | "theirs"
            | "them"
            | "themselves"
            | "then"
            | "there"
            | "these"
            | "they"
            | "this"
            | "those"
            | "through"
            | "to"
            | "too"
            | "under"
            | "until"
            | "up"
            | "us"
            | "use"
            | "used"
            | "using"
            | "ve"
            | "very"
            | "want"
            | "was"
            | "wasn"
            | "we"
            | "well"
            | "were"
            | "weren"
            | "what"
            | "when"
            | "where"
            | "which"
            | "while"
            | "who"
            | "whom"
            | "why"
            | "will"
            | "with"
            | "won"
            | "work"
            | "would"
            | "wouldn"
            | "yes"
            | "yet"
            | "you"
            | "your"
            | "yours"
            | "yourself"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_sanitizes_adversarial_fts5_inputs() {
        let q = build_search_query("C++").expect("C++ yields token c");
        assert_eq!(q.match_expr, "\"c\"");
        assert_eq!(q.terms, vec!["c"]);

        let q = build_search_query("foo:bar").expect("foo:bar yields phrase");
        assert_eq!(q.match_expr, "\"foo bar\"");
        assert_eq!(q.terms, vec!["foo bar"]);

        let q = build_search_query("a-b").expect("a-b yields phrase");
        assert_eq!(q.match_expr, "\"a b\"");

        let q = build_search_query("search.rs personalized_pagerank")
            .expect("dotted and underscored identifiers yield phrases");
        assert_eq!(q.match_expr, "\"search rs\" AND \"personalized pagerank\"");

        // FTS5 boolean operators are quoted as literal tokens.
        let q = build_search_query("OR AND NOT NEAR * (foo)").expect("operators quoted");
        assert_eq!(
            q.match_expr,
            "\"or\" AND \"and\" AND \"not\" AND \"near\" AND \"foo\""
        );

        // Exact quoted phrase preserved alongside normal tokens.
        let q = build_search_query("\"exact phrase\" vault").expect("quoted phrase");
        assert_eq!(q.match_expr, "\"exact phrase\" AND \"vault\"");
        assert_eq!(q.terms, vec!["exact phrase", "vault"]);

        // Unbalanced quotes never error.
        let q = build_search_query("\"unclosed phrase").expect("unclosed quote");
        assert_eq!(q.match_expr, "\"unclosed phrase\"");

        // Empty or punctuation-only queries return None.
        assert!(build_search_query("").is_none());
        assert!(build_search_query("   ").is_none());
        assert!(build_search_query("+++ --- ::: () * \"\"\"").is_none());
    }

    #[test]
    fn recommend_extracts_top_or_terms_filtering_stopwords() {
        // Pure chitchat / stopwords returns None.
        assert!(build_recommend_query("ok thanks, that is very nice!").is_none());

        // Long reasoning excerpt extracts high-information terms joined by OR, capped at 12.
        let reasoning = "We need to debug the personalized_pagerank latency in crates/notes-sync/src/index/store.rs \
            and check why Netskope breaks SSE streaming on rhea with port 8083 and commit 8cdfa0b. \
            Also verify rusqlite wal checkpointing, f16 cosine vectors, section_links cascade, \
            autonomy_outline parity, and backlinks filtering for private folders.";
        let q = build_recommend_query(reasoning).expect("recommend query");
        assert_eq!(q.mode, FtsQueryMode::Recommend);
        assert!(q.match_expr.contains(" OR "));
        assert!(!q.match_expr.contains(" AND "));
        assert!(q.terms.len() <= MAX_RECOMMEND_TERMS);
        assert!(
            q.terms.iter().any(|t| t == "personalized pagerank"),
            "compound identifier should be prioritized: {:?}",
            q.terms
        );
        assert!(
            !q.terms.iter().any(|t| is_stopword(t)),
            "stopwords must be filtered out: {:?}",
            q.terms
        );
    }

    #[test]
    fn bm25_saturating_normalization_matches_gate_g1() {
        assert_eq!(normalize_bm25_saturating(0.0), 0.0);
        assert_eq!(normalize_bm25_saturating(f64::NAN), 0.0);
        assert_eq!(normalize_bm25_saturating(f64::INFINITY), 0.0);

        // At |bm25| == B_0.5 (15.0), score is exactly 0.5.
        let half = normalize_bm25_saturating(-15.0);
        assert!((half - 0.5).abs() < 1e-12);

        // Monotonicity: more negative raw BM25 -> higher normalized score.
        let weak = normalize_bm25_saturating(-3.0);
        let strong = normalize_bm25_saturating(-45.0);
        assert!(weak < half && half < strong && strong < 1.0);
        assert!((strong - 0.75).abs() < 1e-12);

        // Coverage weighting scales [0.35..1.0] of base score.
        let full_cov = lexical_score_with_coverage(-15.0, 2, 2);
        let half_cov = lexical_score_with_coverage(-15.0, 1, 2);
        assert!((full_cov - 0.5).abs() < 1e-12);
        assert!((half_cov - 0.5 * 0.675).abs() < 1e-12);
    }

    #[test]
    fn matched_query_terms_checks_unicode61_boundaries() {
        let terms = vec![
            "search rs".to_string(),
            "vault".to_string(),
            "missing".to_string(),
        ];
        let matched = matched_query_terms(
            &terms,
            &["NotesSync", "See crates/notes-sync/src/tools/search.rs in the vault."],
        );
        assert_eq!(matched, vec!["search rs", "vault"]);
    }

    #[test]
    fn matched_query_terms_does_not_match_phrases_across_field_boundaries() {
        let terms = vec!["search rs".to_string(), "search".to_string()];
        // "search" at end of title + "rs" at start of tags must NOT match phrase "search rs".
        let matched = matched_query_terms(&terms, &["Notes search", "rs tag"]);
        assert_eq!(matched, vec!["search"]);

        // Within a single field, "search.rs" matches "search rs".
        let same_field = matched_query_terms(&terms, &["See search.rs", "other"]);
        assert_eq!(same_field, vec!["search rs", "search"]);
    }

    #[test]
    fn recommend_filters_english_contractions_and_does_not_boost_apostrophes() {
        // Pure contractions + stopwords return None.
        assert!(
            build_recommend_query("don't didn't wasn't shouldn't won’t couldn't isn't aren't")
                .is_none()
        );

        // Contractions must never displace technical terms from the 12-term budget.
        let query = "We don't think it didn't work, wasn't it shouldn't haven't wouldn't \
            couldn't aren't isn't won't: alpha beta gamma delta epsilon zeta eta theta \
            iota kappa lambda mu sqlite's";
        let q = build_recommend_query(query).expect("technical terms remain");
        for contraction in ["don t", "didn t", "wasn t", "shouldn t", "don", "didn", "wasn"] {
            assert!(
                !q.terms.iter().any(|t| t == contraction),
                "contraction {contraction:?} must not appear in recommend terms: {:?}",
                q.terms
            );
        }
        assert!(
            q.terms.iter().any(|t| t == "sqlite"),
            "possessive stem 'sqlite' should remain as a normal term: {:?}",
            q.terms
        );
        assert!(
            !q.terms.iter().any(|t| t == "sqlite s"),
            "possessive must not be emitted as a compound phrase: {:?}",
            q.terms
        );
    }

    #[test]
    fn recommend_is_deterministic_on_multi_segment_first_pos_ties() {
        let input = "crates/notes-sync/src/index/store.rs/alpha/bravo/charlie/delta/echo/foxtrot/golf/hotel/india/juliet";
        let baseline = build_recommend_query(input).expect("recommend query");
        for _ in 0..16 {
            let next = build_recommend_query(input).expect("recommend query");
            assert_eq!(next, baseline);
        }
    }
}
