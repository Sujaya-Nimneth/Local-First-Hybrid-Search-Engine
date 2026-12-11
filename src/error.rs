//! Error type shared across the crate.

/// Errors produced by sift.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Filesystem failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// SQLite failure.
    #[error("database error: {0}")]
    Database(#[from] rusqlite::Error),

    /// Filesystem traversal or diffing failure.
    #[error("scan error: {0}")]
    Scan(String),

    /// Invalid or unusable configuration.
    #[error("configuration error: {0}")]
    Config(String),

    /// No `.sift/` directory was found.
    #[error("sift is not initialized in {0}; run `sift init` first")]
    NotInitialized(String),

    /// A path was missing, not a directory, or outside the project root.
    #[error("invalid path: {0}")]
    InvalidPath(String),

    /// The embedding backend failed.
    #[error("embedding error: {0}")]
    Embedding(String),

    /// An embedding model is required but not available.
    #[error("embedding model unavailable: {0}")]
    ModelUnavailable(String),

    /// The vector index failed or is inconsistent.
    #[error("vector index error: {0}")]
    Vector(String),

    /// A query was invalid or a retrieval stage failed.
    #[error("search error: {0}")]
    Search(String),
}

/// Convenience alias used throughout the crate.
pub type Result<T> = std::result::Result<T, Error>;
