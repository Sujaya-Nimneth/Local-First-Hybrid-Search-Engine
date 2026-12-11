//! End-to-end ingestion tests: scan → chunk → storage.

mod common;

use common::TestProject;
use sift::indexer::IndexOptions;

#[test]
fn indexes_multi_language_fixtures_and_markdown() {
    let mut project = TestProject::new();
    project.write("src/sample.rs", include_str!("fixtures/rust/sample.rs"));
    project.write(
        "web/sample.ts",
        include_str!("fixtures/typescript/sample.ts"),
    );
    project.write(
        "web/sample.js",
        include_str!("fixtures/javascript/sample.js"),
    );
    project.write(
        "scripts/sample.py",
        include_str!("fixtures/python/sample.py"),
    );
    project.write("cmd/sample.go", include_str!("fixtures/go/sample.go"));
    project.write(
        "docs/sample.md",
        include_str!("fixtures/markdown/sample.md"),
    );

    let options = IndexOptions::new(project.root());
    let report = project.index(&options);

    assert_eq!(report.added, 6);
    assert_eq!(report.files_written, 6);
    assert!(report.chunks_written > 0);
    assert!(report.skipped.is_empty());

    let first_hit = |query: &str| {
        project
            .storage()
            .search_chunks(query, 10)
            .unwrap()
            .into_iter()
            .next()
            .unwrap_or_else(|| panic!("no hit for {query:?}"))
    };

    assert_eq!(first_hit("parse_arguments").path, "src/sample.rs");
    assert_eq!(
        first_hit("parse_arguments").symbol_name.as_deref(),
        Some("parse_arguments")
    );
    assert_eq!(first_hit("SearchIndex").path, "web/sample.ts");
    assert_eq!(first_hit("Tokenizer").path, "web/sample.js");
    assert_eq!(first_hit("build_parser").path, "scripts/sample.py");
    assert_eq!(first_hit("strings").path, "cmd/sample.go");
    assert_eq!(first_hit("Installation").path, "docs/sample.md");
}

#[test]
fn reindexing_twice_writes_no_redundant_chunks() {
    let mut project = TestProject::new();
    project.write("src/lib.rs", include_str!("fixtures/rust/sample.rs"));
    project.write("guide.md", include_str!("fixtures/markdown/sample.md"));
    let options = IndexOptions::new(project.root());

    let first = project.index(&options);
    assert!(first.chunks_written > 0);
    let first_stats = project.storage().stats().unwrap();

    let second = project.index(&options);

    assert_eq!(second.added, 0);
    assert_eq!(second.modified, 0);
    assert_eq!(second.deleted, 0);
    assert_eq!(second.files_written, 0);
    assert_eq!(second.chunks_written, 0);
    assert_eq!(second.unchanged, 2);
    assert_eq!(project.storage().stats().unwrap(), first_stats);
}

#[test]
fn corrupted_and_empty_pdfs_are_skipped_without_aborting() {
    let mut project = TestProject::new();
    project.write("good.md", "# Good\n\nsearchable body\n");
    project.write("corrupted.pdf", b"%PDF-1.4\nthis is not a valid pdf");
    project.write("empty.pdf", b"");

    let options = IndexOptions::new(project.root());
    let report = project.index(&options);

    assert_eq!(report.added, 3);
    assert_eq!(report.files_written, 3);
    assert_eq!(report.skipped.len(), 2);
    assert!(
        report
            .skipped
            .iter()
            .all(|skipped| skipped.kind == "pdf" && !skipped.reason.is_empty())
    );
    assert_eq!(project.storage().stats().unwrap().files, 3);
    assert_eq!(
        project
            .storage()
            .search_chunks("searchable", 10)
            .unwrap()
            .len(),
        1
    );

    // Skipped files still store their hash, so the next run is a no-op.
    let second = project.index(&options);
    assert!(second.skipped.is_empty());
    assert_eq!(second.files_written, 0);
    assert_eq!(second.chunks_written, 0);
}

#[test]
fn oversized_function_is_split_and_searchable() {
    let mut project = TestProject::new();
    let mut source = String::from("pub fn huge() {\n");
    for line in 0..300 {
        source.push_str(&format!("    let value_{line} = {line};\n"));
    }
    source.push_str("}\n");
    project.write("src/huge.rs", source);

    let mut options = IndexOptions::new(project.root());
    options.chunk.max_chars = 500;
    options.chunk.overlap_lines = 2;

    let report = project.index(&options);

    assert!(report.chunks_written > 3);
    let hits = project.storage().search_chunks("value", 100).unwrap();
    let huge_hits: Vec<_> = hits
        .iter()
        .filter(|hit| hit.path == "src/huge.rs")
        .collect();
    assert!(huge_hits.len() > 2);
    assert!(
        huge_hits
            .iter()
            .all(|hit| hit.symbol_name.as_deref() == Some("huge"))
    );

    let mut ranges: Vec<(i64, i64)> = huge_hits
        .iter()
        .map(|hit| (hit.start_line, hit.end_line))
        .collect();
    ranges.sort();
    ranges.dedup();
    for pair in ranges.windows(2) {
        assert!(
            pair[0].1 >= pair[1].0,
            "expected line-aligned overlap: {pair:?}"
        );
    }
}
