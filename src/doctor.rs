//! Consistency checks and repair between SQLite chunks and the HNSW index.

use std::path::{Path, PathBuf};

use crate::embedder::{Embedder, embed_all};
use crate::error::Result;
use crate::storage::Storage;
use crate::vector_index::VectorIndex;

/// Drift between the SQLite chunk table and the vector index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DoctorReport {
    /// Chunks stored in SQLite.
    pub sqlite_chunks: usize,
    /// Live vectors in the HNSW index.
    pub vector_entries: usize,
    /// Chunk ids with no vector.
    pub missing: Vec<u64>,
    /// Vectors that do not correspond to a current chunk.
    pub orphans: usize,
    /// True when both sides match exactly.
    pub consistent: bool,
}

impl DoctorReport {
    /// Number of chunks missing vectors.
    pub fn missing_count(&self) -> usize {
        self.missing.len()
    }
}

/// Compare SQLite chunk ids with the vector index.
pub fn check(storage: &Storage, vectors: &VectorIndex) -> Result<DoctorReport> {
    let ids = storage.all_chunk_ids()?;
    let mut missing = Vec::new();
    let mut present = 0usize;

    for id in &ids {
        if vectors.contains(*id) {
            present += 1;
        } else if let Ok(key) = u64::try_from(*id) {
            missing.push(key);
        }
    }

    let vector_entries = vectors.len();
    let orphans = vector_entries.saturating_sub(present);
    let consistent = missing.is_empty() && orphans == 0;

    Ok(DoctorReport {
        sqlite_chunks: ids.len(),
        vector_entries,
        missing,
        orphans,
        consistent,
    })
}

/// Rebuild the vector index from SQLite chunk content.
///
/// The replacement is built in a side file and atomically renamed over the
/// live index, so a failure leaves the previous index intact.
pub fn rebuild(
    storage: &Storage,
    embedder: &dyn Embedder,
    vector_path: &Path,
    micro_batch_size: usize,
) -> Result<usize> {
    let chunks = storage.all_chunks()?;
    let rebuild_path = rebuild_path(vector_path);
    let _ = std::fs::remove_file(&rebuild_path);

    let index = VectorIndex::open(&rebuild_path, embedder.dimensions())?;
    let mut written = 0usize;

    for batch in chunks.chunks(micro_batch_size.max(1)) {
        let texts: Vec<String> = batch.iter().map(|chunk| chunk.content.clone()).collect();
        let vectors = embed_all(embedder, &texts, micro_batch_size)?;

        for (chunk, vector) in batch.iter().zip(vectors) {
            index.insert(chunk.id, &vector)?;
            written += 1;
        }
    }

    index.save_atomic()?;
    drop(index);

    std::fs::rename(&rebuild_path, vector_path)?;
    Ok(written)
}

fn rebuild_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".rebuild");
    path.with_file_name(name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedder::MockEmbedder;
    use crate::storage::{ChunkInput, FileRecord};

    fn record(path: &str) -> FileRecord {
        FileRecord {
            path: path.to_string(),
            blake3_hash: format!("hash-{path}"),
            mtime: 1,
            size: 10,
            file_type: "text".to_string(),
        }
    }

    fn chunk(index: i64, content: &str) -> ChunkInput {
        ChunkInput {
            chunk_index: index,
            start_line: 1,
            end_line: 1,
            symbol_name: None,
            content: content.to_string(),
        }
    }

    fn setup() -> (tempfile::TempDir, Storage, VectorIndex, MockEmbedder) {
        let directory = tempfile::tempdir().unwrap();
        let mut storage = Storage::open(&directory.path().join("index.db")).unwrap();
        storage
            .upsert_batch(&[
                (record("a.rs"), vec![chunk(0, "alpha body")]),
                (record("b.rs"), vec![chunk(0, "beta body")]),
            ])
            .unwrap();

        let embedder = MockEmbedder::new(8);
        let index = VectorIndex::open(directory.path().join("vectors.usearch"), 8).unwrap();
        for stored in storage.all_chunks().unwrap() {
            let vector = embedder.embed_query(&stored.content).unwrap();
            index.insert(stored.id, &vector).unwrap();
        }

        (directory, storage, index, embedder)
    }

    #[test]
    fn detects_a_consistent_index() {
        let (_directory, storage, index, _embedder) = setup();

        let report = check(&storage, &index).unwrap();

        assert!(report.consistent);
        assert_eq!(report.sqlite_chunks, 2);
        assert_eq!(report.vector_entries, 2);
        assert!(report.missing.is_empty());
        assert_eq!(report.orphans, 0);
    }

    #[test]
    fn detects_missing_and_orphan_vectors() {
        let (_directory, storage, index, _embedder) = setup();
        let first = storage.all_chunk_ids().unwrap()[0];

        index.remove(first).unwrap();
        index.insert(999, &[0.5; 8]).unwrap();

        let report = check(&storage, &index).unwrap();

        assert!(!report.consistent);
        assert_eq!(report.missing, vec![first as u64]);
        assert_eq!(report.orphans, 1);
    }

    #[test]
    fn rebuild_repairs_drift() {
        let (directory, storage, index, embedder) = setup();
        let first = storage.all_chunk_ids().unwrap()[0];
        index.remove(first).unwrap();
        index.insert(999, &[0.5; 8]).unwrap();
        index.save_atomic().unwrap();
        drop(index);

        let path = directory.path().join("vectors.usearch");
        let written = rebuild(&storage, &embedder, &path, 2).unwrap();

        assert_eq!(written, 2);
        let repaired = VectorIndex::open(&path, 8).unwrap();
        let report = check(&storage, &repaired).unwrap();
        assert!(report.consistent);
        assert_eq!(report.vector_entries, 2);
    }
}
