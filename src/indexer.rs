//! Parallel ingestion pipeline: scan → chunk → batched storage writes.
//!
//! Changed files are read, extracted, and chunked in parallel with rayon.
//! Results are then written to SQLite in bounded batches, one transaction per
//! batch. Files that fail extraction (for example corrupted PDFs) are recorded
//! as skipped and never abort the run.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use rayon::prelude::*;
use serde::Serialize;

use crate::chunker::{Chunk, ChunkOptions, chunk_file};
use crate::error::Result;
use crate::scanner::{self, DiscoveredFile, ScanError, ScanOptions};
use crate::storage::{ChunkInput, FileRecord, Storage};

/// Tuning for an ingestion run.
#[derive(Debug, Clone)]
pub struct IndexOptions {
    /// Scan root, excludes, and project root.
    pub scan: ScanOptions,
    /// Chunk bounds and overlap.
    pub chunk: ChunkOptions,
    /// Maximum number of files per SQLite write transaction.
    pub batch_size: usize,
}

impl IndexOptions {
    /// Default ingestion options for a project root.
    pub fn new(project_root: impl Into<PathBuf>) -> Self {
        Self {
            scan: ScanOptions::new(project_root),
            chunk: ChunkOptions::default(),
            batch_size: 64,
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
/// bounded batches.
pub fn index(
    storage: &mut Storage,
    scan_root: &Path,
    options: &IndexOptions,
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
    let prepared: Vec<Prepared> = changed
        .into_par_iter()
        .map(|file| prepare_file(file, &options.chunk))
        .collect();

    let batch_size = options.batch_size.max(1);
    let mut batch: Vec<(FileRecord, Vec<ChunkInput>)> = Vec::new();

    for item in prepared {
        match item {
            Prepared::Ready { record, chunks } => {
                batch.push((record, chunks));
            }
            Prepared::Skipped { record, skipped } => {
                // Persist the hash for extraction failures so an unchanged
                // broken file is not re-read on every run. IO failures are
                // left out: the file is already gone.
                if let Some(record) = record {
                    batch.push((record, Vec::new()));
                }
                report.skipped.push(skipped);
            }
        }

        if batch.len() >= batch_size {
            flush(storage, &mut batch, &mut report)?;
        }
    }
    flush(storage, &mut batch, &mut report)?;

    if !diff.deleted.is_empty() {
        report.deleted = storage.delete_files(&diff.deleted)?;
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

fn flush(
    storage: &mut Storage,
    batch: &mut Vec<(FileRecord, Vec<ChunkInput>)>,
    report: &mut IndexReport,
) -> Result<()> {
    if batch.is_empty() {
        return Ok(());
    }

    let files = std::mem::take(batch);
    let chunks: usize = files.iter().map(|(_, chunks)| chunks.len()).sum();
    storage.upsert_batch(&files)?;
    report.files_written += files.len();
    report.chunks_written += chunks;
    Ok(())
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
}
