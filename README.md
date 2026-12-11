# sift

Local-first hybrid search engine for code and text.

Phase 1 provides the foundation: a SQLite storage layer (WAL + FTS5), a BLAKE3
content-addressed file scanner with incremental diffing, and a small CLI.

## Usage

```sh
sift init          # create .sift/ and the index database
sift scan <path>   # index a directory incrementally
sift status        # show index statistics
```

## Development

```sh
cargo fmt --all -- --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --all-features
```

## Layout

- `src/config.rs` — project discovery, `.sift/` paths, exclude configuration
- `src/error.rs` — error type and result alias
- `src/storage/` — SQLite connection, migrations, FTS5, transactional writes
- `src/scanner/` — ignore-aware traversal, BLAKE3 hashing, diffing, chunking
- `src/cli.rs` — clap commands (`init`, `status`, `scan`)
