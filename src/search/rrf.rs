//! Reciprocal Rank Fusion of lexical and semantic candidates.
//!
//! `score = w_bm25 / (k + rank_bm25) + w_vec / (k + rank_vec)`, with 1-based
//! ranks measured after filtering.

use std::collections::HashMap;

#[derive(Debug, Clone)]
pub(crate) struct Candidate {
    pub chunk_id: i64,
    pub path: String,
    pub start_line: i64,
    pub end_line: i64,
    pub symbol_name: Option<String>,
    pub content: String,
    /// Raw BM25 score or vector distance.
    pub score: f32,
}

pub(crate) struct FusionOptions {
    pub k: f32,
    pub bm25_weight: f32,
    pub vector_weight: f32,
    pub explain: bool,
    pub limit: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct FusedResult {
    pub chunk_id: i64,
    pub path: String,
    pub start_line: i64,
    pub end_line: i64,
    pub symbol_name: Option<String>,
    pub content: String,
    pub score: f32,
    pub bm25_rank: Option<usize>,
    pub vector_rank: Option<usize>,
    pub bm25_score: Option<f32>,
    pub vector_distance: Option<f32>,
}

impl FusedResult {
    fn from_candidate(candidate: &Candidate) -> Self {
        Self {
            chunk_id: candidate.chunk_id,
            path: candidate.path.clone(),
            start_line: candidate.start_line,
            end_line: candidate.end_line,
            symbol_name: candidate.symbol_name.clone(),
            content: candidate.content.clone(),
            score: 0.0,
            bm25_rank: None,
            vector_rank: None,
            bm25_score: None,
            vector_distance: None,
        }
    }
}

pub(crate) fn fuse(
    bm25: Vec<Candidate>,
    vector: Vec<Candidate>,
    options: &FusionOptions,
) -> Vec<FusedResult> {
    let k = options.k.max(0.0);
    let mut fused: HashMap<i64, FusedResult> = HashMap::new();

    for (index, candidate) in bm25.into_iter().enumerate() {
        let rank = index + 1;
        let entry = fused
            .entry(candidate.chunk_id)
            .or_insert_with(|| FusedResult::from_candidate(&candidate));
        entry.bm25_rank = Some(rank);
        entry.bm25_score = Some(candidate.score);
        entry.score += options.bm25_weight / (k + rank as f32);
    }

    for (index, candidate) in vector.into_iter().enumerate() {
        let rank = index + 1;
        let entry = fused
            .entry(candidate.chunk_id)
            .or_insert_with(|| FusedResult::from_candidate(&candidate));
        entry.vector_rank = Some(rank);
        entry.vector_distance = Some(candidate.score);
        entry.score += options.vector_weight / (k + rank as f32);
    }

    let mut results: Vec<FusedResult> = fused.into_values().collect();
    results.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.path.cmp(&b.path))
            .then_with(|| a.start_line.cmp(&b.start_line))
            .then_with(|| a.chunk_id.cmp(&b.chunk_id))
    });
    results.truncate(options.limit);

    if !options.explain {
        for result in &mut results {
            result.bm25_rank = None;
            result.vector_rank = None;
            result.bm25_score = None;
            result.vector_distance = None;
        }
    }

    results
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(id: i64, path: &str, score: f32) -> Candidate {
        Candidate {
            chunk_id: id,
            path: path.to_string(),
            start_line: 1,
            end_line: 1,
            symbol_name: None,
            content: path.to_string(),
            score,
        }
    }

    fn options(k: f32, bm25_weight: f32, vector_weight: f32) -> FusionOptions {
        FusionOptions {
            k,
            bm25_weight,
            vector_weight,
            explain: true,
            limit: 10,
        }
    }

    fn assert_close(left: f32, right: f32) {
        assert!((left - right).abs() < 1e-6, "{left} != {right}");
    }

    #[test]
    fn rrf_matches_the_formula_and_orders_by_score() {
        let bm25 = vec![candidate(1, "a", -1.0), candidate(2, "b", -2.0)];
        let vector = vec![candidate(2, "b", 0.1), candidate(3, "c", 0.2)];

        let results = fuse(bm25, vector, &options(60.0, 1.0, 1.0));

        assert_eq!(results.len(), 3);
        assert_eq!(results[0].chunk_id, 2);
        assert_eq!(results[1].chunk_id, 1);
        assert_eq!(results[2].chunk_id, 3);
        assert_close(results[0].score, 1.0 / 62.0 + 1.0 / 61.0);
        assert_close(results[1].score, 1.0 / 61.0);
        assert_close(results[2].score, 1.0 / 62.0);
        assert_eq!(results[0].bm25_rank, Some(2));
        assert_eq!(results[0].vector_rank, Some(1));
    }

    #[test]
    fn weights_and_k_are_configurable() {
        let bm25 = vec![candidate(1, "a", -1.0), candidate(2, "b", -2.0)];
        let vector = vec![candidate(1, "a", 0.1)];

        let results = fuse(bm25, vector, &options(0.0, 2.0, 1.0));

        assert_eq!(results[0].chunk_id, 1);
        assert_close(results[0].score, 3.0);
        assert_close(results[1].score, 1.0);
    }

    #[test]
    fn explain_controls_rank_visibility() {
        let bm25 = vec![candidate(1, "a", -1.0)];
        let vector = vec![candidate(1, "a", 0.1)];

        let mut hidden = options(60.0, 1.0, 1.0);
        hidden.explain = false;
        let results = fuse(bm25, vector, &hidden);

        assert_eq!(results[0].bm25_rank, None);
        assert_eq!(results[0].vector_rank, None);
        assert_eq!(results[0].bm25_score, None);
        assert_eq!(results[0].vector_distance, None);
    }

    #[test]
    fn limit_truncates_after_fusion() {
        let bm25 = vec![
            candidate(1, "a", -1.0),
            candidate(2, "b", -2.0),
            candidate(3, "c", -3.0),
        ];

        let mut options = options(60.0, 1.0, 1.0);
        options.limit = 2;
        let results = fuse(bm25, Vec::new(), &options);

        assert_eq!(results.len(), 2);
    }
}
