//! Project discovery and configuration.
//!
//! A sift project is any directory containing a `.sift/` directory. The
//! database and a small JSON configuration file live inside it. Commands that
//! operate on an existing project discover the root by walking up from the
//! current directory.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// Name of the project metadata directory.
pub const SIFT_DIR: &str = ".sift";

/// Database file name inside [`SIFT_DIR`].
pub const DB_FILE: &str = "index.db";

/// Configuration file name inside [`SIFT_DIR`].
pub const CONFIG_FILE: &str = "config.json";

/// Vector index file name inside [`SIFT_DIR`].
pub const VECTOR_FILE: &str = "vectors.usearch";

/// On-disk configuration stored at `.sift/config.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ConfigFile {
    /// Additional gitignore-style globs to exclude from scanning. Patterns are
    /// relative to the project root.
    #[serde(default)]
    pub exclude: Vec<String>,
}

/// Resolved project configuration.
#[derive(Debug, Clone)]
pub struct Config {
    /// Canonical project root.
    pub root: PathBuf,
    /// Canonical `.sift/` directory.
    pub sift_dir: PathBuf,
    /// Path to the SQLite database.
    pub db_path: PathBuf,
    /// Exclude globs loaded from `.sift/config.json`.
    pub exclude: Vec<String>,
}

impl Config {
    /// Initialize a project rooted at `root`, creating `.sift/` and a default
    /// configuration file when they do not exist. Initialization is idempotent.
    pub fn init(root: &Path) -> Result<Self> {
        let root = canonical_dir(root)?;
        let sift_dir = root.join(SIFT_DIR);
        fs::create_dir_all(&sift_dir)?;

        let config_path = sift_dir.join(CONFIG_FILE);
        if !config_path.exists() {
            let json = serde_json::to_string_pretty(&ConfigFile::default())
                .map_err(|err| Error::Config(err.to_string()))?;
            fs::write(&config_path, format!("{json}\n"))?;
        }

        Ok(Self {
            root,
            db_path: sift_dir.join(DB_FILE),
            exclude: load_exclude(&config_path)?,
            sift_dir,
        })
    }

    /// Path to the persistent HNSW vector index.
    pub fn vector_path(&self) -> PathBuf {
        self.sift_dir.join(VECTOR_FILE)
    }

    /// Discover the project root by walking up from `start`.
    pub fn discover(start: &Path) -> Result<Self> {
        let start = canonical_dir(start)?;

        for ancestor in start.ancestors() {
            let sift_dir = ancestor.join(SIFT_DIR);
            if sift_dir.is_dir() {
                let config_path = sift_dir.join(CONFIG_FILE);
                return Ok(Self {
                    root: ancestor.to_path_buf(),
                    db_path: sift_dir.join(DB_FILE),
                    exclude: load_exclude(&config_path)?,
                    sift_dir,
                });
            }
        }

        Err(Error::NotInitialized(start.display().to_string()))
    }
}

fn canonical_dir(path: &Path) -> Result<PathBuf> {
    let canonical = path
        .canonicalize()
        .map_err(|err| Error::InvalidPath(format!("{}: {err}", path.display())))?;
    if !canonical.is_dir() {
        return Err(Error::InvalidPath(format!(
            "{} is not a directory",
            canonical.display()
        )));
    }
    Ok(canonical)
}

fn load_exclude(config_path: &Path) -> Result<Vec<String>> {
    if !config_path.exists() {
        return Ok(Vec::new());
    }

    let raw = fs::read_to_string(config_path)?;
    let file: ConfigFile = serde_json::from_str(&raw)
        .map_err(|err| Error::Config(format!("{}: {err}", config_path.display())))?;
    Ok(file.exclude)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn init_creates_sift_directory_and_config() {
        let dir = tempfile::tempdir().unwrap();
        let config = Config::init(dir.path()).unwrap();

        assert_eq!(config.root, dir.path().canonicalize().unwrap());
        assert!(config.sift_dir.is_dir());
        assert!(config.db_path.ends_with(".sift/index.db"));
        assert!(config.vector_path().ends_with(".sift/vectors.usearch"));
        assert!(config.sift_dir.join(CONFIG_FILE).is_file());
        assert!(config.exclude.is_empty());
    }

    #[test]
    fn init_is_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let first = Config::init(dir.path()).unwrap();
        let second = Config::init(dir.path()).unwrap();

        assert_eq!(first.root, second.root);
        assert_eq!(first.db_path, second.db_path);
    }

    #[test]
    fn discover_walks_up_from_nested_directory() {
        let dir = tempfile::tempdir().unwrap();
        let config = Config::init(dir.path()).unwrap();
        let nested = dir.path().join("a/b");
        fs::create_dir_all(&nested).unwrap();

        let found = Config::discover(&nested).unwrap();

        assert_eq!(found.root, config.root);
        assert_eq!(found.db_path, config.db_path);
    }

    #[test]
    fn discover_fails_when_not_initialized() {
        let dir = tempfile::tempdir().unwrap();

        let result = Config::discover(dir.path());

        assert!(matches!(result, Err(Error::NotInitialized(_))));
    }

    #[test]
    fn exclude_globs_are_loaded_from_config_file() {
        let dir = tempfile::tempdir().unwrap();
        let config = Config::init(dir.path()).unwrap();
        fs::write(
            config.sift_dir.join(CONFIG_FILE),
            r#"{"exclude":["*.log","target/**"]}"#,
        )
        .unwrap();

        let found = Config::discover(dir.path()).unwrap();

        assert_eq!(found.exclude, vec!["*.log", "target/**"]);
    }
}
