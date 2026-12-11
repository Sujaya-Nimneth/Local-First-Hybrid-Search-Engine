//! Persistent HNSW vector index keyed by SQLite `chunk.id`.
//!
//! The index uses cosine distance with f16 scalar quantization. Saves are
//! crash-safe: the new index is written to a `.tmp` file and atomically renamed
//! over the previous file, so an interrupted save never corrupts the live
//! index.

use std::path::{Path, PathBuf};

use usearch::{Index, IndexOptions, MetricKind, ScalarKind};

use crate::error::{Error, Result};

/// A vector search hit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VectorHit {
    /// SQLite chunk id.
    pub chunk_id: i64,
    /// Cosine distance (lower is closer).
    pub distance: f32,
}

/// HNSW index synchronized with SQLite chunk ids.
pub struct VectorIndex {
    index: Index,
    path: PathBuf,
    dimensions: usize,
}

impl VectorIndex {
    /// Open an existing index or create a new one at `path`.
    pub fn open(path: impl Into<PathBuf>, dimensions: usize) -> Result<Self> {
        if dimensions == 0 {
            return Err(Error::Vector(
                "dimensions must be greater than zero".to_string(),
            ));
        }

        let path = path.into();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        // Do not touch `<file>.tmp` here: a concurrent writer may be in the
        // middle of an atomic save. The final file is always a complete
        // snapshot, and a stale temp file is overwritten by the next save.

        let options = IndexOptions {
            dimensions,
            metric: MetricKind::Cos,
            quantization: ScalarKind::F16,
            ..Default::default()
        };

        let index = if path.exists() {
            let metadata = Index::metadata(path_string(&path)?).map_err(vector_error)?;
            if metadata.dimensions != dimensions as u64 {
                return Err(Error::Vector(format!(
                    "vector index {} has {} dimensions but the embedder produces {}; run `sift doctor --repair`",
                    path.display(),
                    metadata.dimensions,
                    dimensions
                )));
            }

            let index = Index::new(&options).map_err(vector_error)?;
            index.load(path_string(&path)?).map_err(vector_error)?;
            index
        } else {
            Index::new(&options).map_err(vector_error)?
        };

        Ok(Self {
            index,
            path,
            dimensions,
        })
    }

    /// Path of the persisted index.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Vector dimensionality.
    pub fn dimensions(&self) -> usize {
        self.dimensions
    }

    /// Number of live vectors.
    pub fn len(&self) -> usize {
        self.index.size()
    }

    /// Whether the index holds no vectors.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether a chunk id is present.
    pub fn contains(&self, chunk_id: i64) -> bool {
        match key_for(chunk_id) {
            Ok(key) => self.index.contains(key),
            Err(_) => false,
        }
    }

    /// Insert or replace one vector.
    pub fn insert(&self, chunk_id: i64, vector: &[f32]) -> Result<()> {
        if vector.len() != self.dimensions {
            return Err(Error::Vector(format!(
                "expected {} dimensions, got {}",
                self.dimensions,
                vector.len()
            )));
        }

        let key = key_for(chunk_id)?;
        if self.index.contains(key) {
            self.index.remove(key).map_err(vector_error)?;
        }
        self.ensure_capacity(1)?;
        self.index.add::<f32>(key, vector).map_err(vector_error)?;
        Ok(())
    }

    fn ensure_capacity(&self, additional: usize) -> Result<()> {
        let needed = self.index.size() + additional;
        if needed > self.index.capacity() {
            let capacity = self
                .index
                .capacity()
                .max(64)
                .next_power_of_two()
                .max(needed);
            self.index.reserve(capacity).map_err(vector_error)?;
        }
        Ok(())
    }

    /// Insert or replace a batch of vectors. Returns the number written.
    pub fn insert_batch(&self, entries: &[(i64, Vec<f32>)]) -> Result<usize> {
        for (chunk_id, vector) in entries {
            self.insert(*chunk_id, vector)?;
        }
        Ok(entries.len())
    }

    /// Remove a chunk id. Returns whether it was present.
    pub fn remove(&self, chunk_id: i64) -> Result<bool> {
        let key = match key_for(chunk_id) {
            Ok(key) => key,
            Err(_) => return Ok(false),
        };
        if self.index.contains(key) {
            self.index.remove(key).map_err(vector_error)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Remove a batch of chunk ids. Returns the number removed.
    pub fn remove_batch(&self, chunk_ids: &[i64]) -> Result<usize> {
        let mut removed = 0;
        for chunk_id in chunk_ids {
            if self.remove(*chunk_id)? {
                removed += 1;
            }
        }
        Ok(removed)
    }

    /// Search for the nearest chunks. Results are ordered by distance.
    pub fn search(&self, query: &[f32], limit: usize) -> Result<Vec<VectorHit>> {
        if query.len() != self.dimensions {
            return Err(Error::Vector(format!(
                "expected {} dimensions, got {}",
                self.dimensions,
                query.len()
            )));
        }
        if limit == 0 || self.is_empty() {
            return Ok(Vec::new());
        }

        let matches = self
            .index
            .search::<f32>(query, limit)
            .map_err(vector_error)?;
        Ok(matches
            .keys
            .iter()
            .zip(matches.distances.iter())
            .filter_map(|(key, distance)| {
                i64::try_from(*key).ok().map(|chunk_id| VectorHit {
                    chunk_id,
                    distance: *distance,
                })
            })
            .collect())
    }

    /// Atomically persist the index: write `<file>.tmp`, fsync, then rename.
    pub fn save_atomic(&self) -> Result<()> {
        let temp = temp_path(&self.path);
        self.index.save(path_string(&temp)?).map_err(vector_error)?;

        if let Ok(file) = std::fs::File::open(&temp) {
            let _ = file.sync_all();
        }

        std::fs::rename(&temp, &self.path)?;
        Ok(())
    }

    /// Metadata of a persisted index without loading it.
    pub fn metadata(path: &Path) -> Result<VectorMetadata> {
        let metadata = Index::metadata(path_string(path)?).map_err(vector_error)?;
        Ok(VectorMetadata {
            dimensions: metadata.dimensions as usize,
            vectors: metadata.count_present as usize,
            deleted: metadata.count_deleted as usize,
        })
    }
}

/// Header metadata for a persisted vector index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VectorMetadata {
    /// Vector dimensions.
    pub dimensions: usize,
    /// Live vectors.
    pub vectors: usize,
    /// Soft-deleted vectors awaiting compaction.
    pub deleted: usize,
}

fn key_for(chunk_id: i64) -> Result<u64> {
    u64::try_from(chunk_id)
        .map_err(|_| Error::Vector(format!("chunk id {chunk_id} cannot be negative")))
}

fn path_string(path: &Path) -> Result<&str> {
    path.to_str()
        .ok_or_else(|| Error::Vector(format!("path is not valid UTF-8: {}", path.display())))
}

fn temp_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".tmp");
    path.with_file_name(name)
}

fn vector_error(error: impl std::fmt::Display) -> Error {
    Error::Vector(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_vector(axis: usize, dimensions: usize) -> Vec<f32> {
        let mut vector = vec![0.0; dimensions];
        vector[axis] = 1.0;
        vector
    }

    #[test]
    fn persists_and_reloads() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("vectors.usearch");

        {
            let index = VectorIndex::open(&path, 4).unwrap();
            index.insert(1, &unit_vector(0, 4)).unwrap();
            index.insert(2, &unit_vector(1, 4)).unwrap();
            index.save_atomic().unwrap();
            assert_eq!(index.len(), 2);
            assert!(index.contains(1));
            assert!(index.contains(2));
        }

        assert!(!temp_path(&path).exists());
        let index = VectorIndex::open(&path, 4).unwrap();
        assert_eq!(index.len(), 2);
        assert!(index.contains(1));
        assert!(index.contains(2));
    }

    #[test]
    fn removes_tombstoned_vectors() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("vectors.usearch");
        let index = VectorIndex::open(&path, 4).unwrap();

        index.insert(10, &unit_vector(0, 4)).unwrap();
        index.insert(11, &unit_vector(1, 4)).unwrap();
        assert!(index.remove(10).unwrap());
        assert!(!index.remove(10).unwrap());
        index.save_atomic().unwrap();
        drop(index);

        let index = VectorIndex::open(&path, 4).unwrap();
        assert!(!index.contains(10));
        assert!(index.contains(11));
        assert_eq!(index.len(), 1);
    }

    #[test]
    fn stale_temp_file_does_not_corrupt_the_live_index() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("vectors.usearch");

        {
            let index = VectorIndex::open(&path, 4).unwrap();
            index.insert(7, &unit_vector(2, 4)).unwrap();
            index.save_atomic().unwrap();
        }

        // Simulate a crash midway through a later save. Opening must ignore
        // the partial temp file and load the intact final snapshot.
        std::fs::write(temp_path(&path), b"partial garbage").unwrap();

        let index = VectorIndex::open(&path, 4).unwrap();
        assert_eq!(index.len(), 1);
        assert!(index.contains(7));

        index.insert(8, &unit_vector(3, 4)).unwrap();
        index.save_atomic().unwrap();
        assert!(!temp_path(&path).exists());
        drop(index);

        let index = VectorIndex::open(&path, 4).unwrap();
        assert!(index.contains(7));
        assert!(index.contains(8));
    }

    #[test]
    fn rejects_dimension_mismatch() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("vectors.usearch");

        {
            let index = VectorIndex::open(&path, 4).unwrap();
            index.insert(1, &unit_vector(0, 4)).unwrap();
            index.save_atomic().unwrap();
        }

        let Err(error) = VectorIndex::open(&path, 8) else {
            panic!("dimension mismatch should fail");
        };
        assert!(matches!(error, Error::Vector(_)));
        assert!(error.to_string().contains("doctor --repair"));
    }

    #[test]
    fn inserting_the_same_key_replaces_the_vector() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("vectors.usearch");
        let index = VectorIndex::open(&path, 2).unwrap();

        index.insert(5, &[1.0, 0.0]).unwrap();
        index.insert(5, &[0.0, 1.0]).unwrap();

        assert_eq!(index.len(), 1);
        let hits = index.search(&[0.0, 1.0], 1).unwrap();
        assert_eq!(hits[0].chunk_id, 5);
        assert!(hits[0].distance < 0.1, "distance was {}", hits[0].distance);
    }

    #[test]
    fn search_orders_by_cosine_distance() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("vectors.usearch");
        let index = VectorIndex::open(&path, 3).unwrap();

        index.insert(1, &[1.0, 0.0, 0.0]).unwrap();
        index.insert(2, &[0.0, 1.0, 0.0]).unwrap();
        index.insert(3, &[0.7, 0.7, 0.0]).unwrap();

        let hits = index.search(&[1.0, 0.0, 0.0], 3).unwrap();

        assert_eq!(hits[0].chunk_id, 1);
        assert_eq!(hits[1].chunk_id, 3);
        assert_eq!(hits[2].chunk_id, 2);
    }
}
