# ADR 0003: Reciprocal Rank Fusion over score normalization

- Status: Accepted
- Date: 2026-12-11

## Context

BM25 scores and cosine distances are not comparable. Their scales and
distributions vary by query, corpus, and candidate depth. A linear blend
requires normalizing both lists first, and min-max or z-score normalization is
sensitive to outliers and to how many candidates are retrieved.

## Decision

Fuse ranked lists with Reciprocal Rank Fusion:

```text
score = w_bm25 / (k + rank_bm25) + w_vec / (k + rank_vec)
```

Ranks are 1-based and computed after structured filters. `k` defaults to 60
and both weights default to 1.0; all three are configurable. Duplicate chunk
ids from both lists are merged by summing their contributions. `--explain`
exposes each list's rank and raw score.

## Alternatives considered

- **Min-max normalized linear blend**: maps both lists into `[0, 1]`, but a
  single outlier compresses the rest of the list. The result depends heavily
  on the candidate cutoff.
- **Z-score blending**: assumes a roughly stable score distribution. That is
  false for short queries, rare identifiers, and small candidate sets.
- **Weighted raw scores**: BM25 is unbounded and negative in SQLite's FTS5;
  cosine distance is bounded but differently shaped. Adding them directly is
  not meaningful.
- **Learning-to-rank**: can outperform hand-tuned fusion, but requires labeled
  queries per corpus and a training pipeline. That is too much operational
  weight for the first local-first release.
- **Single retriever**: loses complementary behavior. Exact identifiers favor
  BM25; paraphrases favor embeddings.

## Consequences

Positive:

- Scale-free and robust to score outliers.
- No training data or calibration step.
- Easy to explain and debug: a result's score is a function of two ranks.
- Measured on the 10k-chunk evaluation set, hybrid RRF reached Recall@10 0.900
  and MRR@10 0.728, versus 0.500/0.500 for BM25 and 0.500/0.433 for vectors.
  BM25 remained perfect on exact identifiers; vectors carried paraphrases.

Negative:

- Rank-only fusion discards score magnitude, so a confident rank-1 result and
  a barely-rank-1 result contribute equally.
- `k` and the weights are heuristics. They are exposed as flags rather than
  learned.
- Candidate depth matters: a relevant item outside the retrieved list cannot
  be fused. The harness uses a bounded candidate multiplier for this reason.

Revisit if labeled query data becomes available, or if calibrated score
distributions prove stable enough for a learned or normalized blend to beat
RRF on the evaluation set.
