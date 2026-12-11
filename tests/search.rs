//! End-to-end search tests for BM25, vector, and hybrid modes.

mod common;

use common::TestProject;
use sift::embedder::{Embedder, MockEmbedder};
use sift::indexer::IndexOptions;
use sift::search::{SearchFilters, SearchMode, SearchOptions, Searcher};
use sift::vector_index::VectorIndex;

fn setup_bm25() -> TestProject {
    let mut project = TestProject::new();
    project.write(
        "src/parser.rs",
        "pub fn parse_config() { let alpha = 1; let beta = 2; }\n",
    );
    project.write("docs/guide.md", "# Guide\n\nparse config and alpha\n");
    project.write("notes.txt", "unrelated content\n");
    let options = IndexOptions::new(project.root());
    project.index(&options);
    project
}

fn setup_hybrid() -> (TestProject, MockEmbedder, VectorIndex) {
    let mut project = TestProject::new();
    project.write(
        "src/parser.rs",
        "pub fn parse_config() { let alpha = 1; let beta = 2; }\n",
    );
    project.write("docs/guide.md", "# Guide\n\nparse config and alpha\n");
    project.write("notes.txt", "unrelated content\n");

    let embedder = MockEmbedder::new(16);
    let vectors = VectorIndex::open(project.vector_path(), embedder.dimensions()).unwrap();
    let options = IndexOptions::new(project.root());
    project.index_embedded(&options, &embedder, &vectors);

    (project, embedder, vectors)
}

fn bm25_options() -> SearchOptions {
    SearchOptions {
        mode: SearchMode::Bm25,
        explain: true,
        ..SearchOptions::default()
    }
}

#[test]
fn bm25_search_applies_filters_and_special_characters() {
    let project = setup_bm25();
    let searcher = Searcher::new(project.storage(), project.db_path(), None, None);

    let response = searcher.search("parse", &bm25_options()).unwrap();
    assert_eq!(response.results.len(), 2);
    assert!(response.results.iter().any(|r| r.path == "src/parser.rs"));
    assert!(response.results.iter().any(|r| r.path == "docs/guide.md"));
    assert!(
        response
            .results
            .iter()
            .all(|result| result.bm25_rank.is_some())
    );

    let mut by_extension = bm25_options();
    by_extension.filters = SearchFilters {
        extensions: vec!["rs".to_string()],
        path: None,
    };
    let response = searcher.search("parse", &by_extension).unwrap();
    assert_eq!(response.results.len(), 1);
    assert_eq!(response.results[0].path, "src/parser.rs");

    let mut by_path = bm25_options();
    by_path.filters = SearchFilters {
        extensions: Vec::new(),
        path: Some("docs".to_string()),
    };
    let response = searcher.search("parse", &by_path).unwrap();
    assert_eq!(response.results.len(), 1);
    assert_eq!(response.results[0].path, "docs/guide.md");

    for query in ["parse::config()", "a-b", "\"unterminated", "***", "AND OR"] {
        assert!(
            searcher.search(query, &bm25_options()).is_ok(),
            "query {query:?} failed"
        );
    }
}

#[test]
fn empty_and_edge_case_queries_return_empty_results() {
    let project = setup_bm25();
    let searcher = Searcher::new(project.storage(), project.db_path(), None, None);

    for query in ["", "   ", "!!!", "---"] {
        let response = searcher.search(query, &bm25_options()).unwrap();
        assert!(response.results.is_empty(), "query {query:?}");
    }

    let mut zero_limit = bm25_options();
    zero_limit.limit = 0;
    assert!(
        searcher
            .search("parse", &zero_limit)
            .unwrap()
            .results
            .is_empty()
    );

    let mut one = bm25_options();
    one.limit = 1;
    assert_eq!(searcher.search("parse", &one).unwrap().results.len(), 1);
}

#[test]
fn hybrid_search_fuses_ranks_with_rrf() {
    let (project, embedder, vectors) = setup_hybrid();
    let searcher = Searcher::new(
        project.storage(),
        project.db_path(),
        Some(&vectors),
        Some(&embedder),
    );
    let mut options = SearchOptions {
        mode: SearchMode::Hybrid,
        explain: true,
        ..SearchOptions::default()
    };

    let response = searcher.search("parse config", &options).unwrap();

    assert!(!response.results.is_empty());
    let both = response
        .results
        .iter()
        .find(|result| result.bm25_rank.is_some() && result.vector_rank.is_some())
        .expect("expected a result present in both candidate lists");
    let expected = 1.0 / (60.0 + both.bm25_rank.unwrap() as f32)
        + 1.0 / (60.0 + both.vector_rank.unwrap() as f32);
    assert!(
        (both.score - expected).abs() < 1e-6,
        "score {} != {expected}",
        both.score
    );
    assert!(
        response
            .results
            .iter()
            .any(|result| result.snippet.contains("[["))
    );

    options.filters = SearchFilters {
        extensions: vec!["rs".to_string()],
        path: None,
    };
    let filtered = searcher.search("parse config", &options).unwrap();
    assert!(
        filtered
            .results
            .iter()
            .all(|result| result.path == "src/parser.rs")
    );
}

#[test]
fn vector_mode_returns_semantic_hits() {
    let (project, embedder, vectors) = setup_hybrid();
    let searcher = Searcher::new(
        project.storage(),
        project.db_path(),
        Some(&vectors),
        Some(&embedder),
    );
    let options = SearchOptions {
        mode: SearchMode::Vector,
        explain: true,
        ..SearchOptions::default()
    };

    let response = searcher.search("alpha", &options).unwrap();

    assert!(!response.results.is_empty());
    assert!(
        response
            .results
            .iter()
            .all(|result| result.vector_rank.is_some() && result.bm25_rank.is_none())
    );
}

#[test]
fn vector_and_hybrid_modes_require_an_index() {
    let project = setup_bm25();
    let searcher = Searcher::new(project.storage(), project.db_path(), None, None);

    for mode in [SearchMode::Hybrid, SearchMode::Vector] {
        let options = SearchOptions {
            mode,
            ..SearchOptions::default()
        };
        let error = searcher.search("parse", &options).unwrap_err();
        assert!(matches!(error, sift::error::Error::Search(_)));
    }
}

#[test]
fn weights_change_the_fusion_order() {
    let (project, embedder, vectors) = setup_hybrid();
    let searcher = Searcher::new(
        project.storage(),
        project.db_path(),
        Some(&vectors),
        Some(&embedder),
    );

    let lexical = SearchOptions {
        mode: SearchMode::Hybrid,
        explain: true,
        bm25_weight: 10.0,
        vector_weight: 0.1,
        ..SearchOptions::default()
    };
    let response = searcher.search("parse", &lexical).unwrap();

    let top = response.results.first().unwrap();
    assert_eq!(top.bm25_rank, Some(1));
    assert!(
        response
            .results
            .iter()
            .any(|result| result.vector_rank.is_some())
    );
}
