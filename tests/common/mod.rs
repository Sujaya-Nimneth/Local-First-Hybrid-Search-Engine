//! Shared helpers for integration tests.

#![allow(dead_code)]

use std::fs;
use std::path::Path;

use sift::config::Config;
use sift::embedder::Embedder;
use sift::indexer::{self, IndexOptions, IndexReport};
use sift::scanner::{self, ScanDiff, ScanOptions};
use sift::storage::Storage;
use sift::vector_index::VectorIndex;

/// A temporary project with an initialized index.
pub struct TestProject {
    _dir: tempfile::TempDir,
    config: Config,
    storage: Storage,
}

impl TestProject {
    pub fn new() -> Self {
        let dir = tempfile::tempdir().expect("create tempdir");
        let config = Config::init(dir.path()).expect("initialize project");
        let storage = Storage::open(&config.db_path).expect("open storage");

        Self {
            _dir: dir,
            config,
            storage,
        }
    }

    pub fn root(&self) -> &Path {
        &self.config.root
    }

    pub fn db_path(&self) -> &Path {
        &self.config.db_path
    }

    pub fn storage(&self) -> &Storage {
        &self.storage
    }

    pub fn storage_mut(&mut self) -> &mut Storage {
        &mut self.storage
    }

    pub fn index(&mut self, options: &IndexOptions) -> IndexReport {
        indexer::index(&mut self.storage, &self.config.root, options).expect("index project")
    }

    pub fn index_embedded(
        &mut self,
        options: &IndexOptions,
        embedder: &dyn Embedder,
        vectors: &VectorIndex,
    ) -> IndexReport {
        indexer::index_with_embeddings(
            &mut self.storage,
            &self.config.root,
            options,
            embedder,
            vectors,
        )
        .expect("index project with embeddings")
    }

    pub fn vector_path(&self) -> std::path::PathBuf {
        self.config.vector_path()
    }

    pub fn write(&self, relative: &str, contents: impl AsRef<[u8]>) {
        let path = self.config.root.join(relative);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent directory");
        }
        fs::write(&path, contents).expect("write file");
    }

    pub fn remove(&self, relative: &str) {
        fs::remove_file(self.config.root.join(relative)).expect("remove file");
    }

    pub fn rename(&self, from: &str, to: &str) {
        let target = self.config.root.join(to);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent).expect("create parent directory");
        }
        fs::rename(self.config.root.join(from), target).expect("rename file");
    }

    pub fn scan(&self) -> ScanDiff {
        let index = self.storage.load_index().expect("load index");
        let options = ScanOptions::new(&self.config.root);
        scanner::scan(&self.config.root, &options, &index).expect("scan project")
    }

    pub fn scan_with_excludes(&self, excludes: &[&str]) -> ScanDiff {
        let index = self.storage.load_index().expect("load index");
        let mut options = ScanOptions::new(&self.config.root);
        options.excludes = excludes.iter().map(|glob| glob.to_string()).collect();
        scanner::scan(&self.config.root, &options, &index).expect("scan project")
    }

    pub fn scan_and_apply(&mut self) -> ScanDiff {
        let diff = self.scan();
        scanner::apply(&mut self.storage, &diff).expect("apply scan");
        diff
    }

    pub fn index_paths(&self) -> Vec<String> {
        let mut paths: Vec<String> = self
            .storage
            .load_index()
            .expect("load index")
            .into_keys()
            .collect();
        paths.sort();
        paths
    }

    pub fn search(&self, query: &str) -> Vec<String> {
        self.storage
            .search_chunks(query, 20)
            .expect("search chunks")
            .into_iter()
            .map(|hit| hit.path)
            .collect()
    }
}

impl Default for TestProject {
    fn default() -> Self {
        Self::new()
    }
}
