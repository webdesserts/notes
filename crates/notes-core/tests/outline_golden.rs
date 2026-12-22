//! Cross-repo golden parity suite locking `notes_core::sections::autonomy_outline`
//! against Autonomy's live `@active-context/folding` (`buildOutline`) and
//! `@active-context/contracts` (`preambleRange`) output stored in
//! `tests/fixtures/markdown-outline-golden.json`.

use notes_core::sections::autonomy_outline::{
    LONG_PREAMBLE_TOKENS, PREAMBLE_SECTION_ID, autonomy_outline,
};
use serde::Deserialize;

const GOLDEN_JSON: &str = include_str!("fixtures/markdown-outline-golden.json");

#[derive(Debug, Deserialize)]
struct GoldenFixture {
    schema_version: u32,
    cases: Vec<GoldenCase>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GoldenCase {
    name: String,
    #[serde(default)]
    long_preamble: bool,
    content: String,
    total_lines: usize,
    preamble: Option<GoldenPreamble>,
    headings: Vec<GoldenHeading>,
}

#[derive(Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
struct GoldenPreamble {
    start_line: usize,
    end_line: usize,
}

#[derive(Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
struct GoldenHeading {
    id: String,
    level: u8,
    title: String,
    heading_path: Vec<String>,
    start_line: usize,
    end_line: usize,
    child_count: usize,
}

#[test]
fn autonomy_outline_matches_golden_fixture() {
    let fixture: GoldenFixture =
        serde_json::from_str(GOLDEN_JSON).expect("golden fixture must be valid JSON");
    assert_eq!(fixture.schema_version, 1);
    assert!(
        fixture.cases.len() >= 15,
        "expected >= 15 adversarial golden cases, got {}",
        fixture.cases.len()
    );

    let mut checked_long_preamble = false;

    for case in &fixture.cases {
        let actual = autonomy_outline(&case.content);

        assert_eq!(
            actual.total_lines, case.total_lines,
            "[{}] total_lines mismatch",
            case.name
        );

        if case.long_preamble {
            // Documented exception (Plan §3.1.5 / §6.2.2 N1a):
            // `autonomy_outline` does NOT emulate Autonomy's Tree-sitter
            // `paragraphGroups` splitting for >800-token preambles. Instead it
            // emits a single `"preamble"` section with `has_long_preamble = true`
            // and exact lines/tokens so N1b can emit `#L<start>..<end>`.
            checked_long_preamble = true;
            assert!(
                actual.has_long_preamble,
                "[{}] expected has_long_preamble == true",
                case.name
            );
            assert!(
                case.preamble.is_none(),
                "[{}] Autonomy splits >800-tok preambles into root groups (preambleRange == null)",
                case.name
            );

            let preamble = actual
                .preamble()
                .expect("long preamble case must emit a single preamble section");
            assert_eq!(preamble.id, PREAMBLE_SECTION_ID);
            assert_eq!(preamble.level, 0);
            assert_eq!(preamble.title, "Preamble");
            assert_eq!(preamble.start_line, 1);
            assert!(
                preamble.estimated_tokens > LONG_PREAMBLE_TOKENS,
                "[{}] preamble estimated_tokens ({}) should exceed {}",
                case.name,
                preamble.estimated_tokens,
                LONG_PREAMBLE_TOKENS
            );

            // Autonomy prepended G synthetic paragraphGroup root items before
            // the real headings; verify our real headings match their exact
            // titles, levels, heading_paths, child_counts, and line spans.
            let real_headings = actual.headings();
            assert!(
                case.headings.len() > real_headings.len(),
                "[{}] expected Autonomy fixture to contain synthetic paragraphGroups + real headings",
                case.name
            );
            let group_count = case.headings.len() - real_headings.len();
            assert_eq!(
                preamble.end_line,
                real_headings[0].start_line - 1,
                "[{}] preamble must end right before first real heading",
                case.name
            );

            for (actual_h, expected_h) in real_headings
                .iter()
                .zip(case.headings[group_count..].iter())
            {
                assert_eq!(actual_h.level, expected_h.level, "[{}] level", case.name);
                assert_eq!(actual_h.title, expected_h.title, "[{}] title", case.name);
                assert_eq!(
                    actual_h.heading_path, expected_h.heading_path,
                    "[{}] heading_path",
                    case.name
                );
                assert_eq!(
                    actual_h.start_line, expected_h.start_line,
                    "[{}] start_line",
                    case.name
                );
                assert_eq!(
                    actual_h.end_line, expected_h.end_line,
                    "[{}] end_line",
                    case.name
                );
                assert_eq!(
                    actual_h.child_count, expected_h.child_count,
                    "[{}] child_count",
                    case.name
                );
            }
            continue;
        }

        // Standard cases: 100% exact parity on preamble AND every heading field.
        assert!(
            !actual.has_long_preamble,
            "[{}] unexpected has_long_preamble == true",
            case.name
        );

        let actual_preamble = actual.preamble().map(|p| GoldenPreamble {
            start_line: p.start_line,
            end_line: p.end_line,
        });
        assert_eq!(
            actual_preamble, case.preamble,
            "[{}] preamble mismatch",
            case.name
        );

        if let Some(p) = actual.preamble() {
            assert_eq!(p.id, PREAMBLE_SECTION_ID, "[{}] preamble id", case.name);
            assert_eq!(p.level, 0, "[{}] preamble level", case.name);
            assert_eq!(p.title, "Preamble", "[{}] preamble title", case.name);
            assert_eq!(
                p.heading_path,
                vec!["Preamble".to_string()],
                "[{}] preamble heading_path",
                case.name
            );
            assert_eq!(p.child_count, 0, "[{}] preamble child_count", case.name);
        }

        let actual_headings: Vec<GoldenHeading> = actual
            .headings()
            .iter()
            .map(|h| GoldenHeading {
                id: h.id.clone(),
                level: h.level,
                title: h.title.clone(),
                heading_path: h.heading_path.clone(),
                start_line: h.start_line,
                end_line: h.end_line,
                child_count: h.child_count,
            })
            .collect();

        assert_eq!(
            actual.heading_count,
            case.headings.len(),
            "[{}] heading_count mismatch",
            case.name
        );
        assert_eq!(
            actual_headings, case.headings,
            "[{}] headings mismatch",
            case.name
        );

        // Verify disjoint contiguous line cover across all emitted sections.
        if !actual.sections.is_empty() {
            assert_eq!(
                actual.sections[0].start_line, 1,
                "[{}] first section must start at line 1",
                case.name
            );
            for pair in actual.sections.windows(2) {
                assert_eq!(
                    pair[1].start_line,
                    pair[0].end_line + 1,
                    "[{}] sections {} and {} must be contiguous",
                    case.name,
                    pair[0].id,
                    pair[1].id
                );
            }
            assert_eq!(
                actual.sections.last().unwrap().end_line,
                actual.total_lines,
                "[{}] last section must end at total_lines",
                case.name
            );
        }
    }

    assert!(
        checked_long_preamble,
        "fixture must include at least one >800-token long preamble case"
    );
}
