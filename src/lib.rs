//! sift — a local-first hybrid search engine.
//!
//! The crate is split into four concerns:
//!
//! - [`config`] discovers the project root and the `.sift/` index location.
//! - [`storage`] owns the SQLite database, migrations, and FTS5 index.
//! - [`scanner`] walks the filesystem, hashes files, and diffs against the index.
//! - [`cli`] exposes the user-facing commands.

pub mod chunker;
pub mod cli;
pub mod config;
pub mod doctor;
pub mod embedder;
pub mod error;
pub mod indexer;
pub mod scanner;
pub mod search;
pub mod storage;
pub mod vector_index;
pub mod watcher;
