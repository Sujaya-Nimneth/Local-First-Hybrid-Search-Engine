//! Hybrid retrieval: BM25 and HNSW candidates fused with Reciprocal Rank
//! Fusion.
//!
//! BM25 retrieval runs on a scoped worker thread with its own SQLite
//! connection while query embedding and HNSW search run on the caller thread,
//! so the two retrieval paths overlap.

use std::path::Path;
use std::time::Instant;

use serde::Serialize;

use crate::embedder::Embedder;
use crate::error::{Error, Result};
use crate::storage::{Bm25Candidate, ChunkDetails, Storage};
use crate::vector_index::VectorIndex;

mod bm25;
mod filter;
pub mod rrf;
mod snippet;

pub use filter::SearchFilters;

type Bm25Result = (Vec<Bm25Candidate>, f64);
type VectorCandidate = (ChunkDetails, f32);
type VectorResult = (Vec<VectorCandidate>, f64, f64);

/// Retrieval strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum SearchMode {
    /// BM25 plus vector retrieval fused with RRF.
    Hybrid,
    /// Lexical retrieval only.
    Bm25,
    /// Semantic retrieval only.
    Vector,
}

impl SearchMode {
    /// Stable lowercase name used in output.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Hybrid => "hybrid",
            Self::Bm25 => "bm25",
            Self::Vector => "vector",
        }
    }

    fn uses_bm25(self) -> bool {
        !matches!(self, Self::Vector)
    }

    fn uses_vector(self) -> bool {
        !matches!(self, Self::Bm25)
    }
}

/// Query options.
#[derive(Debug, Clone)]
pub struct SearchOptions {
    /// Retrieval mode.
    pub mode: SearchMode,
    /// Maximum results returned.
    pub limit: usize,
    /// RRF rank constant (default 60).
    pub k: f32,
    /// Weight applied to the BM25 term of the fusion score.
    pub bm25_weight: f32,
    /// Weight applied to the vector term of the fusion score.
    pub vector_weight: f32,
    /// Structured result filters.
    pub filters: SearchFilters,
    /// Include BM25/vector ranks and raw scores in results.
    pub explain: bool,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            mode: SearchMode::Hybrid,
            limit: 10,
            k: 60.0,
            bm25_weight: 1.0,
            vector_weight: 1.0,
            filters: SearchFilters::default(),
            explain: false,
        }
    }
}

/// A fused search result.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct SearchResult {
    /// SQLite chunk id.
    pub chunk_id: i64,
    /// Project-relative file path.
    pub path: String,
    /// First line of the chunk.
    pub start_line: i64,
    /// Last line of the chunk.
    pub end_line: i64,
    /// Best-effort AST symbol name.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub symbol_name: Option<String>,
    /// Combined RRF score.
    pub score: f32,
    /// 1-based BM25 rank, present with `--explain`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bm25_rank: Option<usize>,
    /// 1-based vector rank, present with `--explain`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vector_rank: Option<usize>,
    /// Raw BM25 score, present with `--explain`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bm25_score: Option<f32>,
    /// Raw cosine distance, present with `--explain`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vector_distance: Option<f32>,
    /// Compact context snippet with `[[match]]` markers.
    pub snippet: String,
}

/// Per-stage latencies in milliseconds.
#[derive(Debug, Clone, Copy, Default, Serialize, PartialEq)]
pub struct SearchTimings {
    /// Query embedding.
    pub embed_ms: f64,
    /// BM25 retrieval.
    pub bm25_ms: f64,
    /// HNSW search plus chunk hydration.
    pub hnsw_ms: f64,
    /// Reciprocal Rank Fusion and ranking.
    pub fusion_ms: f64,
    /// End-to-end search.
    pub total_ms: f64,
}

/// Search output.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct SearchResponse {
    /// Ranked results.
    pub results: Vec<SearchResult>,
    /// Stage latencies.
    pub timings: SearchTimings,
}

/// Retrieval context borrowed from the caller.
pub struct Searcher<'a> {
    storage: &'a Storage,
    db_path: &'a Path,
    vectors: Option<&'a VectorIndex>,
    embedder: Option<&'a dyn Embedder>,
}

impl<'a> Searcher<'a> {
    /// Create a searcher. BM25 mode only needs `storage` and `db_path`;
    /// vector/hybrid modes also need `vectors` and `embedder`.
    pub fn new(
        storage: &'a Storage,
        db_path: &'a Path,
        vectors: Option<&'a VectorIndex>,
        embedder: Option<&'a dyn Embedder>,
    ) -> Self {
        Self {
            storage,
            db_path,
            vectors,
            embedder,
        }
    }

    /// Run a query.
    pub fn search(&self, query: &str, options: &SearchOptions) -> Result<SearchResponse> {
        let started = Instant::now();
        let mut timings = SearchTimings::default();

        if options.bm25_weight < 0.0 || options.vector_weight < 0.0 {
            return Err(Error::Search(
                "bm25 and vector weights must be non-negative".to_string(),
            ));
        }
        if options.k < 0.0 {
            return Err(Error::Search("RRF k must be non-negative".to_string()));
        }
        if options.mode.uses_vector() && (self.vectors.is_none() || self.embedder.is_none()) {
            return Err(Error::Search(
                "vector search requires an embedding model and a vector index; run `sift model download` and `sift index`"
                    .to_string(),
            ));
        }

        let terms = bm25::tokenize_query(query);
        if terms.is_empty() || options.limit == 0 {
            timings.total_ms = elapsed_ms(started);
            return Ok(SearchResponse {
                results: Vec::new(),
                timings,
            });
        }

        let filters = filter::CompiledFilters::compile(&options.filters)?;
        let candidate_limit = candidate_limit(options.limit, filters.is_active());

        let mut bm25_result: Option<Result<Bm25Result>> = None;
        let mut vector_result: Option<Result<VectorResult>> = None;

        std::thread::scope(|scope| {
            let bm25_handle = if options.mode.uses_bm25() {
                let db_path = self.db_path.to_path_buf();
                let terms = terms.clone();
                Some(scope.spawn(move || -> Result<Bm25Result> {
                    let storage = Storage::open(&db_path)?;
                    let started = Instant::now();
                    let candidates = bm25::retrieve(&storage, &terms, candidate_limit)?;
                    Ok((candidates, elapsed_ms(started)))
                }))
            } else {
                None
            };

            if options.mode.uses_vector() {
                vector_result = Some(self.vector_candidates(query, candidate_limit));
            }

            if let Some(handle) = bm25_handle {
                bm25_result =
                    Some(handle.join().unwrap_or_else(|_| {
                        Err(Error::Search("BM25 worker panicked".to_string()))
                    }));
            }
        });

        let (bm25_candidates, bm25_ms) = match bm25_result {
            Some(result) => result?,
            None => (Vec::new(), 0.0),
        };
        timings.bm25_ms = bm25_ms;

        let (vector_candidates, embed_ms, hnsw_ms) = match vector_result {
            Some(result) => result?,
            None => (Vec::new(), 0.0, 0.0),
        };
        timings.embed_ms = embed_ms;
        timings.hnsw_ms = hnsw_ms;

        let bm25_filtered = bm25_candidates
            .into_iter()
            .filter(|candidate| filters.matches(&candidate.path))
            .map(|candidate| rrf::Candidate {
                chunk_id: candidate.chunk_id,
                path: candidate.path,
                start_line: candidate.start_line,
                end_line: candidate.end_line,
                symbol_name: candidate.symbol_name,
                content: candidate.content,
                score: candidate.score,
            })
            .collect();

        let vector_filtered = vector_candidates
            .into_iter()
            .filter(|(details, _)| filters.matches(&details.path))
            .map(|(details, distance)| rrf::Candidate {
                chunk_id: details.chunk_id,
                path: details.path,
                start_line: details.start_line,
                end_line: details.end_line,
                symbol_name: details.symbol_name,
                content: details.content,
                score: distance,
            })
            .collect();

        let fusion_started = Instant::now();
        let fused = rrf::fuse(
            bm25_filtered,
            vector_filtered,
            &rrf::FusionOptions {
                k: options.k,
                bm25_weight: options.bm25_weight,
                vector_weight: options.vector_weight,
                explain: options.explain,
                limit: options.limit,
            },
        );
        timings.fusion_ms = elapsed_ms(fusion_started);

        let results = fused
            .into_iter()
            .map(|result| {
                let snippet = snippet::make_snippet(&result.content, &terms);
                SearchResult {
                    chunk_id: result.chunk_id,
                    path: result.path,
                    start_line: result.start_line,
                    end_line: result.end_line,
                    symbol_name: result.symbol_name,
                    score: result.score,
                    bm25_rank: result.bm25_rank,
                    vector_rank: result.vector_rank,
                    bm25_score: result.bm25_score,
                    vector_distance: result.vector_distance,
                    snippet,
                }
            })
            .collect();

        timings.total_ms = elapsed_ms(started);
        Ok(SearchResponse { results, timings })
    }

    fn vector_candidates(&self, query: &str, limit: usize) -> Result<VectorResult> {
        let embedder = self
            .embedder
            .ok_or_else(|| Error::Search("vector search requires an embedder".to_string()))?;
        let vectors = self
            .vectors
            .ok_or_else(|| Error::Search("vector search requires a vector index".to_string()))?;

        if vectors.is_empty() {
            return Ok((Vec::new(), 0.0, 0.0));
        }

        let embed_started = Instant::now();
        let query_vector = embedder.embed_query(query)?;
        let embed_ms = elapsed_ms(embed_started);

        let hnsw_started = Instant::now();
        let search_limit = limit.min(vectors.len());
        let hits = vectors.search(&query_vector, search_limit)?;
        let ids: Vec<i64> = hits.iter().map(|hit| hit.chunk_id).collect();
        let details = self.storage.chunk_details(&ids)?;
        let candidates = hits
            .into_iter()
            .filter_map(|hit| {
                details
                    .get(&hit.chunk_id)
                    .cloned()
                    .map(|details| (details, hit.distance))
            })
            .collect();
        let hnsw_ms = elapsed_ms(hnsw_started);

        Ok((candidates, embed_ms, hnsw_ms))
    }
}

fn candidate_limit(limit: usize, filtered: bool) -> usize {
    let multiplier = if filtered { 40 } else { 20 };
    limit.saturating_mul(multiplier).clamp(50, 2_000)
}

fn elapsed_ms(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1_000.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedder::MockEmbedder;
    use crate::storage::{ChunkInput, FileRecord};
    use crate::vector_index::VectorIndex;

    fn record(path: &str) -> FileRecord {
        FileRecord {
            path: path.to_string(),
            blake3_hash: format!("hash-{path}"),
            mtime: 1,
            size: 10,
            file_type: "text".to_string(),
        }
    }

    fn chunk(index: i64, content: &str) -> ChunkInput {
        ChunkInput {
            chunk_index: index,
            start_line: 1,
            end_line: 1,
            symbol_name: None,
            content: content.to_string(),
        }
    }

    fn setup() -> (tempfile::TempDir, Storage, std::path::PathBuf) {
        let directory = tempfile::tempdir().unwrap();
        let db_path = directory.path().join("index.db");
        let mut storage = Storage::open(&db_path).unwrap();
        storage
            .upsert_batch(&[
                (
                    record("src/lib.rs"),
                    vec![chunk(0, "pub fn parse_config() { alpha beta }")],
                ),
                (
                    record("docs/guide.md"),
                    vec![chunk(0, "# Guide\n\nparse config and alpha")],
                ),
                (
                    record("docs/notes.txt"),
                    vec![chunk(0, "unrelated content")],
                ),
            ])
            .unwrap();
        (directory, storage, db_path)
    }

    fn options(mode: SearchMode) -> SearchOptions {
        SearchOptions {
            mode,
            ..SearchOptions::default()
        }
    }

    #[test]
    fn bm25_search_returns_snippets_and_ranks() {
        let (_directory, storage, db_path) = setup();
        let searcher = Searcher::new(&storage, &db_path, None, None);
        let mut options = options(SearchMode::Bm25);
        options.explain = true;

        let response = searcher.search("parse", &options).unwrap();

        assert_eq!(response.results.len(), 2);
        assert!(
            response
                .results
                .iter()
                .all(|result| result.bm25_rank.is_some())
        );
        assert!(
            response
                .results
                .iter()
                .all(|result| result.vector_rank.is_none())
        );
        assert!(
            response
                .results
                .iter()
                .any(|result| result.snippet.contains("[[parse]]"))
        );
    }

    #[test]
    fn special_character_queries_never_error() {
        let (_directory, storage, db_path) = setup();
        let searcher = Searcher::new(&storage, &db_path, None, None);

        for query in ["parse::config()", "a-b", "\"unterminated", "***", "AND OR"] {
            let response = searcher.search(query, &options(SearchMode::Bm25)).unwrap();
            assert!(response.results.len() <= 10);
        }
    }

    #[test]
    fn empty_and_punctuation_queries_return_no_results() {
        let (_directory, storage, db_path) = setup();
        let searcher = Searcher::new(&storage, &db_path, None, None);

        for query in ["", "   ", "!!!", "---"] {
            let response = searcher.search(query, &options(SearchMode::Bm25)).unwrap();
            assert!(response.results.is_empty());
        }
    }

    #[test]
    fn zero_limit_returns_no_results() {
        let (_directory, storage, db_path) = setup();
        let searcher = Searcher::new(&storage, &db_path, None, None);
        let mut options = options(SearchMode::Bm25);
        options.limit = 0;

        assert!(
            searcher
                .search("parse", &options)
                .unwrap()
                .results
                .is_empty()
        );
    }

    #[test]
    fn filters_apply_to_bm25_results() {
        let (_directory, storage, db_path) = setup();
        let searcher = Searcher::new(&storage, &db_path, None, None);

        let mut by_extension = options(SearchMode::Bm25);
        by_extension.filters.extensions = vec!["rs".to_string()];
        let response = searcher.search("parse", &by_extension).unwrap();
        assert_eq!(response.results.len(), 1);
        assert_eq!(response.results[0].path, "src/lib.rs");

        let mut by_path = options(SearchMode::Bm25);
        by_path.filters.path = Some("docs".to_string());
        let response = searcher.search("parse", &by_path).unwrap();
        assert_eq!(response.results.len(), 1);
        assert_eq!(response.results[0].path, "docs/guide.md");
    }

    fn vector_setup() -> (
        tempfile::TempDir,
        Storage,
        std::path::PathBuf,
        MockEmbedder,
        VectorIndex,
    ) {
        let (directory, storage, db_path) = setup();
        let embedder = MockEmbedder::new(8);
        let vectors = VectorIndex::open(directory.path().join("vectors.usearch"), 8).unwrap();
        for stored in storage.all_chunks().unwrap() {
            let vector = embedder.embed_query(&stored.content).unwrap();
            vectors.insert(stored.id, &vector).unwrap();
        }
        (directory, storage, db_path, embedder, vectors)
    }

    #[test]
    fn hybrid_search_fuses_bm25_and_vector_ranks() {
        let (_directory, storage, db_path, embedder, vectors) = vector_setup();
        let searcher = Searcher::new(&storage, &db_path, Some(&vectors), Some(&embedder));
        let mut options = options(SearchMode::Hybrid);
        options.explain = true;

        let response = searcher.search("parse config", &options).unwrap();

        assert!(!response.results.is_empty());
        let both = response
            .results
            .iter()
            .find(|result| result.bm25_rank.is_some() && result.vector_rank.is_some())
            .expect("expected a result present in both lists");
        let expected = 1.0 / (60.0 + both.bm25_rank.unwrap() as f32)
            + 1.0 / (60.0 + both.vector_rank.unwrap() as f32);
        assert!(
            (both.score - expected).abs() < 1e-6,
            "score {} != {expected}",
            both.score
        );
    }

    #[test]
    fn vector_mode_returns_vector_ranks_only() {
        let (_directory, storage, db_path, embedder, vectors) = vector_setup();
        let searcher = Searcher::new(&storage, &db_path, Some(&vectors), Some(&embedder));
        let mut options = options(SearchMode::Vector);
        options.explain = true;

        let response = searcher.search("alpha", &options).unwrap();

        assert!(!response.results.is_empty());
        assert!(
            response
                .results
                .iter()
                .all(|result| result.vector_rank.is_some())
        );
        assert!(
            response
                .results
                .iter()
                .all(|result| result.bm25_rank.is_none())
        );
    }

    #[test]
    fn vector_mode_requires_index_and_embedder() {
        let (_directory, storage, db_path) = setup();
        let searcher = Searcher::new(&storage, &db_path, None, None);

        let error = searcher
            .search("alpha", &options(SearchMode::Vector))
            .unwrap_err();

        assert!(matches!(error, Error::Search(_)));
    }

    #[test]
    fn explain_off_omits_ranks() {
        let (_directory, storage, db_path, embedder, vectors) = vector_setup();
        let searcher = Searcher::new(&storage, &db_path, Some(&vectors), Some(&embedder));

        let response = searcher
            .search("alpha", &options(SearchMode::Hybrid))
            .unwrap();

        assert!(
            response
                .results
                .iter()
                .all(|result| result.bm25_rank.is_none() && result.vector_rank.is_none())
        );
    }
}
