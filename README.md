# sift

Local-first hybrid search engine for code and text.

## Features

- BLAKE3 content-addressed incremental indexing with exact add/modify/unchanged/delete diffing
- SQLite storage in WAL mode with FTS5 (Porter + unicode61), foreign keys, and transactional batch writes
- AST-aware chunking for Rust, TypeScript/JavaScript, Python, and Go via tree-sitter
- Markdown chunking by heading hierarchy with heading breadcrumbs preserved in every chunk
- PDF text extraction isolated from panics: encrypted, truncated, and corrupted PDFs are recorded as skipped instead of aborting a run
- Plain-text sliding-window fallback with configurable overlap
- Parallel ingestion with rayon and bounded SQLite write batches
- Idempotent re-indexing: an unchanged project performs zero chunk writes

## Usage

```sh
sift init          # create .sift/ and the index database
sift index <path>  # index a directory incrementally (`sift scan` is an alias)
sift status        # show index statistics
```

Exclude globs can be added to `.sift/config.json` or passed with `--exclude`.
`--batch-size` controls how many files share one SQLite write transaction.

## Development

```sh
cargo fmt --all -- --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --all-features
```

## Layout

- `src/config.rs` — project discovery, `.sift/` paths, exclude configuration
- `src/error.rs` — error type and result alias
- `src/storage/` — SQLite connection, migrations, FTS5, transactional and batched writes
- `src/scanner/` — ignore-aware traversal, BLAKE3 hashing, binary sniffing, diffing
- `src/chunker/` — unified `Chunk` model, tree-sitter code chunking, Markdown, PDF, text fallback
- `src/indexer.rs` — parallel scan → chunk → batched storage pipeline
- `src/cli.rs` — clap commands (`init`, `status`, `index`)
