# sift

Local-first hybrid search engine for code and text.

## Features

- BLAKE3 content-addressed incremental indexing with exact add/modify/unchanged/delete diffing
- SQLite storage in WAL mode with FTS5 (Porter + unicode61), foreign keys, and transactional batch writes
- AST-aware chunking for Rust, TypeScript/JavaScript, Python, and Go via tree-sitter
- Markdown chunking by heading hierarchy with heading breadcrumbs preserved in every chunk
- PDF text extraction isolated from panics: encrypted, truncated, and corrupted PDFs are recorded as skipped instead of aborting a run
- Plain-text sliding-window fallback with configurable overlap
- Offline quantized ONNX embeddings (`BGESmallENV15Q` by default) cached in the user's local data directory, with micro-batching and memory-bounded ingestion
- Persistent HNSW vector index (usearch, cosine, f16) keyed directly by SQLite `chunk.id`, with tombstones and crash-safe atomic saves
- `sift doctor` detects and repairs drift between SQLite chunks and the vector index
- Hybrid query engine: concurrent BM25 and HNSW retrieval fused with Reciprocal Rank Fusion (`k=60` by default, configurable lexical/semantic weights)
- FTS5 queries are reduced to quoted alphanumeric terms, so `foo::bar()`, `a-b`, and unterminated quotes never cause syntax errors
- Structured filters (`--ext`, `--path`), compact highlighted snippets, `--explain` ranks, JSON output, and per-stage timing
- Live directory watching with a configurable debounce window, `.gitignore`/exclude-aware event filtering, burst coalescing, and reconciliation scans for dropped filesystem events
- Single-watcher lock, graceful SIGINT/SIGTERM shutdown with a final flush, and atomic vector-index saves that concurrent queries can read safely
- Parallel ingestion with rayon and bounded SQLite write batches
- Idempotent re-indexing: an unchanged project performs zero chunk and zero vector writes

## Usage

```sh
sift init                    # create .sift/ and the index database
sift model download          # cache the quantized embedding model
sift index <path>            # index text, code, and vectors
sift index <path> --offline  # fail instead of touching the network
sift index <path> --no-embed # full-text only, no model needed
sift doctor                  # compare SQLite chunks with the HNSW index
sift doctor --repair         # rebuild vectors from stored chunk content
sift status                  # show index statistics
```

### Query

```sh
sift "parse config"                                # shorthand, hybrid by default
sift query "parse config" --mode hybrid
sift query "parse config" --mode bm25 --ext rs,md --path src --limit 5
sift query "parse config" --json --explain --timing
```

Modes are `hybrid` (default), `bm25`, and `vector`. Hybrid scores use
`w_bm25 / (k + rank_bm25) + w_vec / (k + rank_vec)`; adjust with `--k`,
`--bm25-weight`, and `--vector-weight`. `--ext` takes comma-separated
extensions, `--path` accepts a prefix or glob, and `--limit` caps results.
`--explain` adds individual BM25/vector ranks and raw scores; `--timing`
reports embed, BM25, HNSW, fusion, and total latencies.

Terminal output is colored when stdout is a TTY. JSON snippets mark matches
with `[[term]]`; the terminal renderer converts those markers to color.

### Watch

```sh
sift watch .                         # watch the project, re-index on changes
sift watch src docs --debounce-ms 300
sift watch . --no-embed              # full-text only
```

`watch` performs a startup scan, then coalesces filesystem events into
debounced batches. Events inside `.sift`, `.git`, hidden paths, and custom
excludes are ignored; `.gitignore` is applied by the scanner on every pass.
A reconciliation scan follows each batch so dropped OS events still converge.
Only one watcher may hold `.sift/watch.lock`. `SIGINT`/`SIGTERM` trigger a
final flush and atomic vector-index save before exit. Queries keep working
during re-indexing through SQLite WAL snapshots and atomic vector-index
renames.

`sift scan` is an alias for `sift index`. Exclude globs can be added to
`.sift/config.json` or passed with `--exclude`. `--batch-size` controls files
per SQLite transaction; `--embed-batch-size` controls ONNX micro-batches.

The model cache defaults to the platform local data directory (for example
`~/Library/Application Support/sift/models` on macOS) and can be overridden
with `SIFT_MODEL_DIR`.

## Development

```sh
cargo fmt --all -- --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --all-features
```

The default suite uses a deterministic mock embedder and never touches the
network. The real ONNX model test is ignored by default:

```sh
cargo test --all-features -- --ignored
```

## Layout

- `src/config.rs` — project discovery, `.sift/` paths, exclude configuration
- `src/error.rs` — error type and result alias
- `src/storage/` — SQLite connection, migrations, FTS5, transactional and batched writes
- `src/scanner/` — ignore-aware traversal, BLAKE3 hashing, binary sniffing, diffing
- `src/chunker/` — unified `Chunk` model, tree-sitter code chunking, Markdown, PDF, text fallback
- `src/embedder/` — `Embedder` trait, deterministic mock, quantized ONNX backend, model cache
- `src/vector_index.rs` — usearch HNSW index with atomic persistence
- `src/search/` — safe BM25 queries, HNSW retrieval, RRF fusion, filters, snippets
- `src/doctor.rs` — chunk/vector consistency checks and rebuild
- `src/watcher/` — debounced directory watching, event filtering, lock guard, graceful shutdown
- `src/indexer.rs` — parallel scan → chunk → embed → batched storage pipeline
- `src/cli.rs` — clap commands (`init`, `status`, `index`, `query`, `model`, `doctor`, `watch`)
