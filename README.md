# sift

Local-first hybrid search for code and docs. One Rust binary, no server.

## Problem

Most code search is either lexical (fast, exact, blind to paraphrase) or
vector-only (semantic, imprecise on identifiers). Hosted systems add a service,
a network hop, and a second copy of your source. sift keeps both retrievers in
one process over a local index: SQLite FTS5 for BM25, usearch HNSW for vectors,
and Reciprocal Rank Fusion to combine them.

## Architecture

```mermaid
flowchart LR
  FS[Filesystem] --> W[watcher / scanner]
  W --> C[chunker]
  C --> E[embedder]
  C --> S[(SQLite WAL + FTS5)]
  E --> V[(usearch HNSW)]
  Q[query] --> B[BM25]
  Q --> E2[query embedder]
  E2 --> H[HNSW search]
  B --> R[RRF]
  H --> R
  R --> O[results]
  S --> B
  V --> H
```

- SQLite is the source of truth for files and chunks. FTS5 serves BM25.
- usearch is a derived cache keyed by `chunk.id`; it can be rebuilt from SQLite.
- The watcher coalesces filesystem events. Queries read SQLite WAL snapshots
  and atomic vector-index snapshots while indexing is in flight.

## Quickstart

```sh
cargo install --path .
sift init && sift index .
sift "parse config"
```

The first `sift index` downloads the quantized ONNX model into the platform
local data directory. Use `sift model download` to prefetch it, `--offline` to
refuse network access, or `--no-embed` for FTS-only operation.

## Benchmarks

Measured 2026-12-11 on macOS 27.2.1 (arm64), Apple M2, 16 GiB RAM, release
build. Corpus: deterministic synthetic mix of Rust and Markdown, 10 chunks per
file, 30 labeled queries (15 exact identifiers, 15 natural-language
paraphrases). Reproduce:

```sh
cargo run --release --bin bench_eval -- --chunks 10000
cargo run --release --bin bench_eval -- --chunks 50000
```

### Indexing

| corpus | cold | incremental (1%) | no-op |
|---|---:|---:|---:|
| 10k chunks / 1k files | 54.7 s · 182.9 chunks/s · 18.3 files/s | 0.63 s · 158.6 chunks/s | 0.02 s |
| 50k chunks / 5k files | 297.1 s · 168.3 chunks/s · 16.8 files/s | 3.56 s · 140.4 chunks/s | 0.11 s |

Cold indexing includes ONNX embedding. Incremental rewrites 1% of files.

### Query latency (50k chunks)

| mode | p50 | p95 | p99 |
|---|---:|---:|---:|
| BM25 | 0.31 ms | 0.37 ms | 0.39 ms |
| Vector | 11.04 ms | 12.27 ms | 12.43 ms |
| Hybrid RRF | 11.16 ms | 12.35 ms | 12.62 ms |

Vector and hybrid latency is dominated by the query embedding. BM25 is
sub-millisecond.

### Retrieval quality

| corpus | mode | Recall@10 | MRR@10 | Recall@10 (identifier) | Recall@10 (NL) |
|---|---|---:|---:|---:|---:|
| 10k | BM25 | 0.500 | 0.500 | 1.000 | 0.000 |
| 10k | Vector | 0.500 | 0.433 | 0.200 | 0.800 |
| 10k | **Hybrid** | **0.900** | **0.728** | **1.000** | **0.800** |
| 50k | BM25 | 0.500 | 0.500 | 1.000 | 0.000 |
| 50k | Vector | 0.367 | 0.339 | 0.000 | 0.733 |
| 50k | **Hybrid** | **0.867** | **0.622** | **1.000** | **0.733** |

BM25 wins exact identifiers; vectors win paraphrases; RRF takes both. Hybrid
identifier MRR is below BM25 alone because a vector hit can outrank the exact
match; overall MRR still improves.

### Memory and disk

| corpus | peak RSS | index size | index / source |
|---|---:|---:|---:|
| 10k chunks | 387.5 MiB | 15.07 MiB | 17.6× |
| 50k chunks | 431.4 MiB | 59.50 MiB | 13.8× |

Peak RSS includes the ONNX model. The synthetic source is unusually dense;
treat the index/source ratio as a shape, not a universal constant.

Criterion microbenchmarks: RRF over 100 BM25 + 100 vector candidates ≈ 21 µs;
AST chunking of 500 Rust functions ≈ 2.3 ms.

## Trade-offs

- [ADR 0001: SQLite FTS5 + usearch](docs/adr/0001-sqlite-fts5-and-usearch-storage.md)
- [ADR 0002: AST-aware chunking](docs/adr/0002-ast-aware-chunking.md)
- [ADR 0003: RRF over score normalization](docs/adr/0003-rrf-over-score-normalization.md)

## Failure modes

- **Malformed input**: binary sniffing skips null-byte files; PDF extraction is
  panic-isolated; unreadable or unsupported files are recorded as skipped and
  never abort a run.
- **Crash during indexing**: each file's chunks are replaced in one SQLite
  transaction. A failed batch rolls back.
- **Crash during vector save**: the HNSW index is written to `.tmp` and
  atomically renamed; readers see the previous or next complete snapshot.
- **Lexical/vector drift**: `sift doctor` reports missing and orphan vectors;
  `--repair` rebuilds from SQLite chunk content.
- **Duplicate watchers**: `.sift/watch.lock` holds an advisory lock and PID.
- **Shutdown**: SIGINT/SIGTERM triggers a final reconciliation scan and atomic
  vector save.
- **Dropped filesystem events**: the watcher reconciles after each batch and
  stops once a scan observes no changes.

## Commands

```sh
sift init
sift index <path> [--offline|--no-embed] [--batch-size N]
sift watch <path>... [--debounce-ms 300]
sift query "<text>" [--mode hybrid|bm25|vector] [--ext rs,md] [--path src] [--json] [--explain] [--timing]
sift "<text>"
sift model download [--model NAME]
sift doctor [--repair]
sift status
```

## Development

```sh
cargo fmt --all -- --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --all-features
cargo bench --bench rrf --bench chunking
```

The default test suite uses a deterministic mock embedder and never touches
the network. The real ONNX tests are ignored by default:
`cargo test --all-features -- --ignored`.
