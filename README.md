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
- `src/doctor.rs` — chunk/vector consistency checks and rebuild
- `src/indexer.rs` — parallel scan → chunk → embed → batched storage pipeline
- `src/cli.rs` — clap commands (`init`, `status`, `index`, `model`, `doctor`)
