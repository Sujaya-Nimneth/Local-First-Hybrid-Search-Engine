//! Parallel ingestion pipeline: scan → chunk → batched storage writes.
//!
//! Changed files are read, extracted, and chunked in parallel with rayon.
//! Results are then written to SQLite in bounded batches, one transaction per
//! batch. Files that fail extraction (for example corrupted PDFs) are recorded
//! as skipped and never abort the run.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use rayon::prelude::*;
use serde::Serialize;

use crate::chunker::{Chunk, ChunkOptions, chunk_file};
use crate::embedder::{Embedder, embed_all};
use crate::error::{Error, Result};
use crate::scanner::{self, DiscoveredFile, ScanError, ScanOptions};
use crate::storage::{ChunkInput, FileRecord, Storage};
use crate::vector_index::VectorIndex;

/// Tuning for an ingestion run.
#[derive(Clone)]
pub struct IndexOptions {
    /// Scan root, excludes, and project root.
    pub scan: ScanOptions,
    /// Chunk bounds and overlap.
    pub chunk: ChunkOptions,
    /// Maximum number of files per SQLite write transaction.
    pub batch_size: usize,
    /// Maximum texts per embedding micro-batch.
    pub micro_batch_size: usize,
    /// Optional progress bar for CLI reporting.
    pub progress: Option<indicatif::ProgressBar>,
}

impl IndexOptions {
    /// Default ingestion options for a project root.
    pub fn new(project_root: impl Into<PathBuf>) -> Self {
        Self {
            scan: ScanOptions::new(project_root),
            chunk: ChunkOptions::default(),
            batch_size: 64,
            micro_batch_size: 32,
            progress: None,
        }
    }
}

/// A file that could not be ingested but did not abort the run.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct SkippedFile {
    /// Project-relative path.
    pub path: String,
    /// Stable machine-readable category (`pdf`, `empty`, `io`, ...).
    pub kind: String,
    /// Human-readable failure.
    pub reason: String,
}

/// Outcome of one ingestion run.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IndexReport {
    /// Files new to the index.
    pub added: usize,
    /// Files whose content hash changed.
    pub modified: usize,
    /// Files whose content hash was unchanged.
    pub unchanged: usize,
    /// Files removed from the index.
    pub deleted: usize,
    /// Binary files skipped by the scanner.
    pub binary: usize,
    /// File rows written to SQLite.
    pub files_written: usize,
    /// Chunk rows written to SQLite.
    pub chunks_written: usize,
    /// Vectors inserted into the HNSW index.
    pub vectors_written: usize,
    /// Vectors tombstoned in the HNSW index.
    pub vectors_removed: usize,
    /// Files recorded as skipped.
    pub skipped: Vec<SkippedFile>,
    /// Non-fatal scanner failures.
    pub scan_errors: Vec<ScanError>,
    /// Wall-clock duration of the run.
    pub elapsed: Duration,
}

enum Prepared {
    Ready {
        record: FileRecord,
        chunks: Vec<ChunkInput>,
    },
    Skipped {
        record: Option<FileRecord>,
        skipped: SkippedFile,
    },
}

/// Scan `scan_root`, chunk changed files in parallel, and write them in
/// bounded batches. Full-text only; see [`index_with_embeddings`] for vectors.
pub fn index(
    storage: &mut Storage,
    scan_root: &Path,
    options: &IndexOptions,
) -> Result<IndexReport> {
    run(storage, scan_root, options, None)
}

/// Scan, chunk, embed, and write both SQLite and the HNSW index.
///
/// Embedding runs in bounded micro-batches over bounded file batches, so peak
/// memory is proportional to `batch_size * chunks_per_file`, not the size of
/// the repository.
pub fn index_with_embeddings(
    storage: &mut Storage,
    scan_root: &Path,
    options: &IndexOptions,
    embedder: &dyn Embedder,
    vectors: &VectorIndex,
) -> Result<IndexReport> {
    run(storage, scan_root, options, Some((embedder, vectors)))
}

fn run(
    storage: &mut Storage,
    scan_root: &Path,
    options: &IndexOptions,
    embedding: Option<(&dyn Embedder, &VectorIndex)>,
) -> Result<IndexReport> {
    let started = Instant::now();
    let existing = storage.load_index()?;
    let diff = scanner::scan(scan_root, &options.scan, &existing)?;

    let mut report = IndexReport {
        added: diff.added.len(),
        modified: diff.modified.len(),
        unchanged: diff.unchanged.len(),
        deleted: diff.deleted.len(),
        binary: diff.skipped_binary.len(),
        scan_errors: diff.errors.clone(),
        ..IndexReport::default()
    };

    let changed: Vec<&DiscoveredFile> = diff.added.iter().chain(diff.modified.iter()).collect();
    let batch_size = options.batch_size.max(1);

    if let Some(progress) = &options.progress {
        progress.set_length(changed.len() as u64);
        progress.set_message("chunking");
    }

    for file_batch in changed.chunks(batch_size) {
        let prepared: Vec<Prepared> = file_batch
            .par_iter()
            .map(|file| prepare_file(file, &options.chunk))
            .collect();

        let mut write_batch: Vec<(FileRecord, Vec<ChunkInput>)> = Vec::new();
        let mut vectors_per_file: Vec<Option<Vec<Vec<f32>>>> = Vec::new();

        for item in prepared {
            match item {
                Prepared::Ready { record, chunks } => {
                    write_batch.push((record, chunks));
                    vectors_per_file.push(Some(Vec::new()));
                }
                Prepared::Skipped { record, skipped } => {
                    // Persist the hash for extraction failures so an unchanged
                    // broken file is not re-read on every run. IO failures are
                    // left out: the file is already gone.
                    if let Some(record) = record {
                        write_batch.push((record, Vec::new()));
                        vectors_per_file.push(None);
                    }
                    report.skipped.push(skipped);
                }
            }
        }

        if write_batch.is_empty() {
            if let Some(progress) = &options.progress {
                progress.inc(file_batch.len() as u64);
            }
            continue;
        }

        let paths: Vec<String> = write_batch
            .iter()
            .map(|(record, _)| record.path.clone())
            .collect();
        let old_ids: HashMap<String, Vec<i64>> = if embedding.is_some() {
            storage.chunk_ids_for_paths(&paths)?
        } else {
            HashMap::new()
        };

        if let Some((embedder, _)) = embedding {
            let mut texts = Vec::new();
            let mut ranges = Vec::new();

            for (index, (_, chunks)) in write_batch.iter().enumerate() {
                if chunks.is_empty() {
                    continue;
                }
                let start = texts.len();
                texts.extend(chunks.iter().map(|chunk| chunk.content.clone()));
                ranges.push((index, start, texts.len()));
            }

            let embedded = embed_all(embedder, &texts, options.micro_batch_size)?;
            for (index, start, end) in ranges {
                vectors_per_file[index] = Some(embedded[start..end].to_vec());
            }
        }

        let chunk_count: usize = write_batch.iter().map(|(_, chunks)| chunks.len()).sum();
        let ids = if embedding.is_some() {
            storage.upsert_batch_with_ids(&write_batch)?
        } else {
            storage.upsert_batch(&write_batch)?;
            Vec::new()
        };

        report.files_written += write_batch.len();
        report.chunks_written += chunk_count;

        if let Some((_, vector_index)) = embedding {
            for old in old_ids.values() {
                report.vectors_removed += vector_index.remove_batch(old)?;
            }

            for (index, maybe_vectors) in vectors_per_file.iter().enumerate() {
                let Some(vectors) = maybe_vectors else {
                    continue;
                };
                let chunk_ids = &ids[index];
                if vectors.len() != chunk_ids.len() {
                    return Err(Error::Vector(format!(
                        "embedding count mismatch for {}: {} vectors for {} chunks",
                        write_batch[index].0.path,
                        vectors.len(),
                        chunk_ids.len()
                    )));
                }
                for (chunk_id, vector) in chunk_ids.iter().zip(vectors) {
                    vector_index.insert(*chunk_id, vector)?;
                    report.vectors_written += 1;
                }
            }

            vector_index.save_atomic()?;
        }

        if let Some(progress) = &options.progress {
            progress.inc(file_batch.len() as u64);
            progress.set_message(format!(
                "{} chunk(s), {} vector(s)",
                report.chunks_written, report.vectors_written
            ));
        }
    }

    if !diff.deleted.is_empty() {
        let old_ids: HashMap<String, Vec<i64>> = if embedding.is_some() {
            storage.chunk_ids_for_paths(&diff.deleted)?
        } else {
            HashMap::new()
        };

        report.deleted = storage.delete_files(&diff.deleted)?;

        if let Some((_, vector_index)) = embedding {
            for old in old_ids.values() {
                report.vectors_removed += vector_index.remove_batch(old)?;
            }
            vector_index.save_atomic()?;
        }
    }

    if let Some(progress) = &options.progress {
        progress.finish_with_message(format!(
            "indexed {} file(s), {} chunk(s)",
            report.files_written, report.chunks_written
        ));
    }

    report.skipped.sort_by(|a, b| a.path.cmp(&b.path));
    report.elapsed = started.elapsed();
    Ok(report)
}

fn prepare_file(file: &DiscoveredFile, options: &ChunkOptions) -> Prepared {
    let bytes = match std::fs::read(&file.abs_path) {
        Ok(bytes) => bytes,
        Err(error) => {
            return Prepared::Skipped {
                record: None,
                skipped: SkippedFile {
                    path: file.path.clone(),
                    kind: "io".to_string(),
                    reason: error.to_string(),
                },
            };
        }
    };

    let record = FileRecord {
        path: file.path.clone(),
        blake3_hash: file.blake3_hash.clone(),
        mtime: file.mtime,
        size: file.size,
        file_type: file.file_type.clone(),
    };

    match chunk_file(&file.abs_path, &bytes, options) {
        Ok(chunks) => Prepared::Ready {
            record,
            chunks: to_inputs(chunks),
        },
        Err(error) => Prepared::Skipped {
            record: Some(record),
            skipped: SkippedFile {
                path: file.path.clone(),
                kind: error.kind().to_string(),
                reason: error.to_string(),
            },
        },
    }
}

fn to_inputs(chunks: Vec<Chunk>) -> Vec<ChunkInput> {
    chunks
        .into_iter()
        .enumerate()
        .map(|(index, chunk)| ChunkInput {
            chunk_index: index as i64,
            start_line: chunk.start_line,
            end_line: chunk.end_line,
            symbol_name: chunk.symbol_name,
            content: chunk.content,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use std::fs;

    fn setup() -> (tempfile::TempDir, Config, Storage) {
        let dir = tempfile::tempdir().unwrap();
        let config = Config::init(dir.path()).unwrap();
        let storage = Storage::open(&config.db_path).unwrap();
        (dir, config, storage)
    }

    fn write(root: &Path, relative: &str, contents: impl AsRef<[u8]>) {
        let path = root.join(relative);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, contents).unwrap();
    }

    fn options(config: &Config) -> IndexOptions {
        IndexOptions::new(&config.root)
    }

    #[test]
    fn indexes_multiple_document_types() {
        let (_dir, config, mut storage) = setup();
        write(
            &config.root,
            "src/lib.rs",
            "pub fn parse(input: &str) -> Vec<String> {\n    input.split(',').map(String::from).collect()\n}\n",
        );
        write(&config.root, "guide.md", "# Guide\n\nInstall and scan.\n");
        write(&config.root, "notes.txt", "plain text notes\n");

        let report = index(&mut storage, &config.root, &options(&config)).unwrap();

        assert_eq!(report.added, 3);
        assert_eq!(report.files_written, 3);
        assert!(report.chunks_written >= 3);
        assert_eq!(storage.stats().unwrap().files, 3);
        assert_eq!(storage.search_chunks("parse", 10).unwrap().len(), 1);
        assert_eq!(storage.search_chunks("Guide", 10).unwrap().len(), 1);
    }

    #[test]
    fn second_run_writes_zero_redundant_chunks() {
        let (_dir, config, mut storage) = setup();
        write(&config.root, "src/lib.rs", "pub fn alpha() {}\n");
        write(&config.root, "guide.md", "# Guide\n\nbody\n");

        let first = index(&mut storage, &config.root, &options(&config)).unwrap();
        assert!(first.chunks_written > 0);
        let first_stats = storage.stats().unwrap();

        let second = index(&mut storage, &config.root, &options(&config)).unwrap();

        assert_eq!(second.added, 0);
        assert_eq!(second.modified, 0);
        assert_eq!(second.deleted, 0);
        assert_eq!(second.files_written, 0);
        assert_eq!(second.chunks_written, 0);
        assert_eq!(second.unchanged, 2);
        assert_eq!(storage.stats().unwrap(), first_stats);
    }

    #[test]
    fn corrupted_pdf_is_skipped_without_aborting() {
        let (_dir, config, mut storage) = setup();
        write(&config.root, "good.txt", "searchable content\n");
        write(
            &config.root,
            "broken.pdf",
            b"%PDF-1.4\nthis is not a valid pdf",
        );

        let report = index(&mut storage, &config.root, &options(&config)).unwrap();

        assert_eq!(report.added, 2);
        assert_eq!(report.skipped.len(), 1);
        assert_eq!(report.skipped[0].path, "broken.pdf");
        assert_eq!(report.skipped[0].kind, "pdf");
        assert_eq!(report.files_written, 2);
        assert_eq!(storage.stats().unwrap().files, 2);
        assert_eq!(storage.search_chunks("searchable", 10).unwrap().len(), 1);

        // The skipped file's hash is stored, so a second run is a no-op.
        let second = index(&mut storage, &config.root, &options(&config)).unwrap();
        assert!(second.skipped.is_empty());
        assert_eq!(second.files_written, 0);
        assert_eq!(second.chunks_written, 0);
    }

    #[test]
    fn empty_pdf_is_skipped() {
        let (_dir, config, mut storage) = setup();
        write(&config.root, "empty.pdf", b"");

        let report = index(&mut storage, &config.root, &options(&config)).unwrap();

        assert_eq!(report.skipped.len(), 1);
        assert_eq!(report.skipped[0].kind, "pdf");
    }

    #[test]
    fn batch_size_one_still_indexes_every_file() {
        let (_dir, config, mut storage) = setup();
        for index in 0..5 {
            write(
                &config.root,
                &format!("file_{index}.txt"),
                format!("content number {index}\n"),
            );
        }

        let mut options = options(&config);
        options.batch_size = 1;
        let report = index(&mut storage, &config.root, &options).unwrap();

        assert_eq!(report.files_written, 5);
        assert_eq!(report.chunks_written, 5);
        assert_eq!(storage.stats().unwrap().files, 5);
    }

    fn index_vectors(
        config: &Config,
        storage: &mut Storage,
        embedder: &crate::embedder::MockEmbedder,
    ) -> (IndexReport, VectorIndex) {
        let vectors = VectorIndex::open(config.vector_path(), embedder.dimensions()).unwrap();
        let report =
            index_with_embeddings(storage, &config.root, &options(config), embedder, &vectors)
                .unwrap();
        (report, vectors)
    }

    #[test]
    fn embeddings_and_vectors_stay_consistent() {
        let (_dir, config, mut storage) = setup();
        write(
            &config.root,
            "src/lib.rs",
            "pub fn alpha() {}\npub fn beta() {}\n",
        );
        write(&config.root, "guide.md", "# Guide\n\nInstall and scan.\n");
        let embedder = crate::embedder::MockEmbedder::new(8);

        let (report, vectors) = index_vectors(&config, &mut storage, &embedder);

        assert_eq!(report.vectors_written, report.chunks_written);
        assert_eq!(report.vectors_removed, 0);
        let check = crate::doctor::check(&storage, &vectors).unwrap();
        assert!(check.consistent, "{check:?}");
        assert_eq!(check.sqlite_chunks, report.chunks_written);
        assert_eq!(check.vector_entries, report.chunks_written);
    }

    #[test]
    fn second_run_with_embeddings_writes_no_vectors() {
        let (_dir, config, mut storage) = setup();
        write(&config.root, "src/lib.rs", "pub fn alpha() {}\n");
        let embedder = crate::embedder::MockEmbedder::new(8);

        let (first, vectors) = index_vectors(&config, &mut storage, &embedder);
        assert!(first.vectors_written > 0);

        let second = index_with_embeddings(
            &mut storage,
            &config.root,
            &options(&config),
            &embedder,
            &vectors,
        )
        .unwrap();

        assert_eq!(second.files_written, 0);
        assert_eq!(second.chunks_written, 0);
        assert_eq!(second.vectors_written, 0);
        assert_eq!(second.vectors_removed, 0);
    }

    #[test]
    fn modifying_and_deleting_files_updates_vectors() {
        let (_dir, config, mut storage) = setup();
        write(&config.root, "src/lib.rs", "pub fn alpha() {}\n");
        write(&config.root, "src/other.rs", "pub fn gamma() {}\n");
        let embedder = crate::embedder::MockEmbedder::new(8);
        let (_report, vectors) = index_vectors(&config, &mut storage, &embedder);

        write(&config.root, "src/lib.rs", "pub fn beta() {}\n");
        let modified = index_with_embeddings(
            &mut storage,
            &config.root,
            &options(&config),
            &embedder,
            &vectors,
        )
        .unwrap();
        assert!(modified.vectors_removed > 0);
        assert!(modified.vectors_written > 0);
        assert!(crate::doctor::check(&storage, &vectors).unwrap().consistent);

        fs::remove_file(config.root.join("src/other.rs")).unwrap();
        let deleted = index_with_embeddings(
            &mut storage,
            &config.root,
            &options(&config),
            &embedder,
            &vectors,
        )
        .unwrap();
        assert!(deleted.vectors_removed > 0);
        assert!(crate::doctor::check(&storage, &vectors).unwrap().consistent);
    }

    #[test]
    fn doctor_rebuild_repairs_missing_vectors() {
        let (_dir, config, mut storage) = setup();
        write(&config.root, "src/lib.rs", "pub fn alpha() {}\n");
        write(&config.root, "src/other.rs", "pub fn gamma() {}\n");
        let embedder = crate::embedder::MockEmbedder::new(8);
        let (_report, vectors) = index_vectors(&config, &mut storage, &embedder);

        let first = storage.all_chunk_ids().unwrap()[0];
        vectors.remove(first).unwrap();
        vectors.save_atomic().unwrap();

        let drift = crate::doctor::check(&storage, &vectors).unwrap();
        assert!(!drift.consistent);
        assert_eq!(drift.missing, vec![first as u64]);
        drop(vectors);

        let written =
            crate::doctor::rebuild(&storage, &embedder, &config.vector_path(), 2).unwrap();
        assert_eq!(written, storage.stats().unwrap().chunks as usize);

        let repaired = VectorIndex::open(config.vector_path(), 8).unwrap();
        let check = crate::doctor::check(&storage, &repaired).unwrap();
        assert!(check.consistent, "{check:?}");
    }
}
