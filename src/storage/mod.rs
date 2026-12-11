//! SQLite storage layer.
//!
//! The database is opened in WAL mode with foreign keys enforced and a busy
//! timeout so concurrent readers do not fail spuriously. Schema changes are
//! applied through [`migrations`] using `PRAGMA user_version`.
//!
//! File rows and their chunks are always written in a single transaction:
//! replacing a modified file atomically replaces its chunks, and a failed write
//! leaves the previous state intact.

use std::collections::HashMap;
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, OptionalExtension, params};

use crate::error::{Error, Result};

mod migrations;

/// A file row used for incremental diffing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileRecord {
    /// Project-relative path with `/` separators.
    pub path: String,
    /// BLAKE3 hash of the file contents.
    pub blake3_hash: String,
    /// Modification time in seconds since the Unix epoch.
    pub mtime: i64,
    /// File size in bytes.
    pub size: i64,
    /// Coarse file type derived from the extension.
    pub file_type: String,
}

/// A chunk ready to be written for a file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkInput {
    /// Zero-based position within the file.
    pub chunk_index: i64,
    /// First line covered by the chunk (1-based, inclusive).
    pub start_line: i64,
    /// Last line covered by the chunk (1-based, inclusive).
    pub end_line: i64,
    /// Best-effort symbol name for the chunk, if any.
    pub symbol_name: Option<String>,
    /// Chunk text.
    pub content: String,
}

/// A full-text search hit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchHit {
    /// Project-relative path of the containing file.
    pub path: String,
    /// First line covered by the matching chunk.
    pub start_line: i64,
    /// Last line covered by the matching chunk.
    pub end_line: i64,
    /// Symbol name for the matching chunk, if any.
    pub symbol_name: Option<String>,
    /// Highlighted excerpt around the match.
    pub snippet: String,
}

/// Aggregate index statistics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StorageStats {
    /// Number of indexed files.
    pub files: i64,
    /// Number of indexed chunks.
    pub chunks: i64,
    /// Most recent `indexed_at` timestamp, if the index is non-empty.
    pub last_indexed_at: Option<i64>,
}

/// Handle to the SQLite index.
pub struct Storage {
    conn: Connection,
}

impl Storage {
    /// Open (or create) the database at `path`, configure it, and apply any
    /// pending migrations.
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path)?;
        configure(&conn)?;
        migrate(&conn)?;
        Ok(Self { conn })
    }

    /// Open an in-memory database. Primarily useful for tests.
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        configure(&conn)?;
        migrate(&conn)?;
        Ok(Self { conn })
    }

    /// Load every indexed file keyed by its project-relative path.
    pub fn load_index(&self) -> Result<HashMap<String, FileRecord>> {
        let mut stmt = self
            .conn
            .prepare("SELECT path, blake3_hash, mtime, size, file_type FROM files")?;
        let rows = stmt.query_map([], |row| {
            Ok(FileRecord {
                path: row.get(0)?,
                blake3_hash: row.get(1)?,
                mtime: row.get(2)?,
                size: row.get(3)?,
                file_type: row.get(4)?,
            })
        })?;

        let mut index = HashMap::new();
        for row in rows {
            let record = row?;
            index.insert(record.path.clone(), record);
        }
        Ok(index)
    }

    /// Atomically insert or replace a file and its chunks.
    ///
    /// The file row and every chunk are written in one transaction. If any
    /// insert fails, the previous file and chunk state is preserved.
    pub fn upsert_file(&mut self, file: &FileRecord, chunks: &[ChunkInput]) -> Result<i64> {
        let indexed_at = now_unix();
        let tx = self.conn.transaction()?;
        let file_id = write_file(&tx, file, chunks, indexed_at)?;
        tx.commit()?;
        Ok(file_id)
    }

    /// Atomically insert or replace a bounded batch of files and their chunks.
    ///
    /// A single transaction covers the whole batch: if any file fails, every
    /// file in the batch is rolled back.
    pub fn upsert_batch(&mut self, files: &[(FileRecord, Vec<ChunkInput>)]) -> Result<usize> {
        if files.is_empty() {
            return Ok(0);
        }

        let indexed_at = now_unix();
        let tx = self.conn.transaction()?;
        for (file, chunks) in files {
            write_file(&tx, file, chunks, indexed_at)?;
        }
        tx.commit()?;
        Ok(files.len())
    }

    /// Delete a file and its chunks. Returns whether a row was removed.
    pub fn delete_file(&mut self, path: &str) -> Result<bool> {
        let tx = self.conn.transaction()?;
        let removed = remove_file(&tx, path)?;
        tx.commit()?;
        Ok(removed)
    }

    /// Delete a batch of files and their chunks in one transaction.
    pub fn delete_files(&mut self, paths: &[String]) -> Result<usize> {
        if paths.is_empty() {
            return Ok(0);
        }

        let tx = self.conn.transaction()?;
        let mut removed = 0;
        for path in paths {
            if remove_file(&tx, path)? {
                removed += 1;
            }
        }
        tx.commit()?;
        Ok(removed)
    }

    /// Index statistics for `sift status`.
    pub fn stats(&self) -> Result<StorageStats> {
        let files = self
            .conn
            .query_row("SELECT COUNT(*) FROM files", [], |row| row.get(0))?;
        let chunks = self
            .conn
            .query_row("SELECT COUNT(*) FROM chunks", [], |row| row.get(0))?;
        let last_indexed_at =
            self.conn
                .query_row("SELECT MAX(indexed_at) FROM files", [], |row| row.get(0))?;
        Ok(StorageStats {
            files,
            chunks,
            last_indexed_at,
        })
    }

    /// Run a full-text query against indexed chunks, best matches first.
    pub fn search_chunks(&self, query: &str, limit: usize) -> Result<Vec<SearchHit>> {
        let mut stmt = self.conn.prepare(
            "SELECT f.path,
                    c.start_line,
                    c.end_line,
                    c.symbol_name,
                    snippet(chunks_fts, 0, '[', ']', '…', 12)
             FROM chunks_fts
             JOIN chunks c ON c.id = chunks_fts.rowid
             JOIN files f ON f.id = c.file_id
             WHERE chunks_fts MATCH ?1
             ORDER BY bm25(chunks_fts)
             LIMIT ?2",
        )?;

        let rows = stmt.query_map(params![query, limit as i64], |row| {
            Ok(SearchHit {
                path: row.get(0)?,
                start_line: row.get(1)?,
                end_line: row.get(2)?,
                symbol_name: row.get(3)?,
                snippet: row.get(4)?,
            })
        })?;

        let mut hits = Vec::new();
        for row in rows {
            hits.push(row?);
        }
        Ok(hits)
    }
}

fn write_file(
    conn: &Connection,
    file: &FileRecord,
    chunks: &[ChunkInput],
    indexed_at: i64,
) -> Result<i64> {
    conn.execute(
        "INSERT INTO files (path, blake3_hash, mtime, size, file_type, indexed_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)
         ON CONFLICT(path) DO UPDATE SET
             blake3_hash = excluded.blake3_hash,
             mtime = excluded.mtime,
             size = excluded.size,
             file_type = excluded.file_type,
             indexed_at = excluded.indexed_at",
        params![
            file.path,
            file.blake3_hash,
            file.mtime,
            file.size,
            file.file_type,
            indexed_at
        ],
    )?;

    let file_id: i64 = conn.query_row(
        "SELECT id FROM files WHERE path = ?1",
        [&file.path],
        |row| row.get(0),
    )?;

    conn.execute("DELETE FROM chunks WHERE file_id = ?1", [file_id])?;

    {
        let mut stmt = conn.prepare(
            "INSERT INTO chunks
                 (file_id, chunk_index, start_line, end_line, symbol_name, content)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        )?;
        for chunk in chunks {
            stmt.execute(params![
                file_id,
                chunk.chunk_index,
                chunk.start_line,
                chunk.end_line,
                chunk.symbol_name,
                chunk.content
            ])?;
        }
    }

    Ok(file_id)
}

fn remove_file(conn: &Connection, path: &str) -> Result<bool> {
    let file_id: Option<i64> = conn
        .query_row("SELECT id FROM files WHERE path = ?1", [path], |row| {
            row.get(0)
        })
        .optional()?;

    let Some(file_id) = file_id else {
        return Ok(false);
    };

    // Delete chunks explicitly so the FTS cleanup triggers always fire.
    conn.execute("DELETE FROM chunks WHERE file_id = ?1", [file_id])?;
    conn.execute("DELETE FROM files WHERE id = ?1", [file_id])?;
    Ok(true)
}

fn configure(conn: &Connection) -> Result<()> {
    conn.busy_timeout(Duration::from_secs(5))?;
    conn.pragma_update(None, "foreign_keys", "ON")?;
    conn.pragma_update(None, "synchronous", "NORMAL")?;
    let _: String = conn.query_row("PRAGMA journal_mode = WAL", [], |row| row.get(0))?;
    Ok(())
}

fn migrate(conn: &Connection) -> Result<()> {
    let current: i64 = conn.query_row("PRAGMA user_version", [], |row| row.get(0))?;
    let current = current.max(0) as usize;
    if current > migrations::MIGRATIONS.len() {
        return Err(Error::Config(format!(
            "database schema version {current} is newer than supported version {}",
            migrations::MIGRATIONS.len()
        )));
    }

    for (index, sql) in migrations::MIGRATIONS.iter().enumerate().skip(current) {
        let tx = conn.unchecked_transaction()?;
        tx.execute_batch(sql)?;
        tx.pragma_update(None, "user_version", (index + 1) as i64)?;
        tx.commit()?;
    }
    Ok(())
}

fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs() as i64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(path: &str, hash: &str) -> FileRecord {
        FileRecord {
            path: path.to_string(),
            blake3_hash: hash.to_string(),
            mtime: 1,
            size: 10,
            file_type: "rust".to_string(),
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

    #[test]
    fn configures_wal_foreign_keys_busy_timeout_and_schema_version() {
        let dir = tempfile::tempdir().unwrap();
        let storage = Storage::open(&dir.path().join("index.db")).unwrap();

        let journal_mode: String = storage
            .conn
            .query_row("PRAGMA journal_mode", [], |row| row.get(0))
            .unwrap();
        let foreign_keys: i64 = storage
            .conn
            .query_row("PRAGMA foreign_keys", [], |row| row.get(0))
            .unwrap();
        let busy_timeout: i64 = storage
            .conn
            .query_row("PRAGMA busy_timeout", [], |row| row.get(0))
            .unwrap();
        let user_version: i64 = storage
            .conn
            .query_row("PRAGMA user_version", [], |row| row.get(0))
            .unwrap();

        assert_eq!(journal_mode.to_ascii_lowercase(), "wal");
        assert_eq!(foreign_keys, 1);
        assert!(busy_timeout >= 5_000);
        assert_eq!(user_version, migrations::MIGRATIONS.len() as i64);
    }

    #[test]
    fn migrations_are_idempotent_across_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("index.db");

        drop(Storage::open(&db_path).unwrap());
        let storage = Storage::open(&db_path).unwrap();

        let user_version: i64 = storage
            .conn
            .query_row("PRAGMA user_version", [], |row| row.get(0))
            .unwrap();
        assert_eq!(user_version, migrations::MIGRATIONS.len() as i64);
    }

    #[test]
    fn fts_triggers_track_insert_replace_and_delete() {
        let mut storage = Storage::open_in_memory().unwrap();

        storage
            .upsert_file(
                &file("src/lib.rs", "hash-1"),
                &[chunk(0, "quick brown fox")],
            )
            .unwrap();
        let hits = storage.search_chunks("quick", 10).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].path, "src/lib.rs");

        storage
            .upsert_file(
                &file("src/lib.rs", "hash-2"),
                &[chunk(0, "lazy dog sleeping")],
            )
            .unwrap();
        assert!(storage.search_chunks("quick", 10).unwrap().is_empty());
        assert_eq!(storage.search_chunks("dog", 10).unwrap().len(), 1);

        assert!(storage.delete_file("src/lib.rs").unwrap());
        assert!(storage.search_chunks("dog", 10).unwrap().is_empty());

        let stats = storage.stats().unwrap();
        assert_eq!(stats.files, 0);
        assert_eq!(stats.chunks, 0);
    }

    #[test]
    fn porter_and_unicode_tokenizers_are_active() {
        let mut storage = Storage::open_in_memory().unwrap();
        storage
            .upsert_file(
                &file("notes.md", "hash"),
                &[chunk(0, "running jumping — café naïve résumé")],
            )
            .unwrap();

        assert_eq!(storage.search_chunks("run", 10).unwrap().len(), 1);
        assert_eq!(storage.search_chunks("jumps", 10).unwrap().len(), 1);
        assert_eq!(storage.search_chunks("café", 10).unwrap().len(), 1);
        assert_eq!(storage.search_chunks("naive", 10).unwrap().len(), 1);
    }

    #[test]
    fn failed_upsert_rolls_back_file_and_chunks_atomically() {
        let mut storage = Storage::open_in_memory().unwrap();
        storage
            .upsert_file(
                &file("src/main.rs", "hash-v1"),
                &[chunk(0, "original content")],
            )
            .unwrap();

        let bad_chunks = [chunk(0, "replacement"), chunk(0, "duplicate index")];
        let result = storage.upsert_file(&file("src/main.rs", "hash-v2"), &bad_chunks);

        assert!(result.is_err());
        let index = storage.load_index().unwrap();
        assert_eq!(index["src/main.rs"].blake3_hash, "hash-v1");

        let stats = storage.stats().unwrap();
        assert_eq!(stats.files, 1);
        assert_eq!(stats.chunks, 1);
        assert_eq!(storage.search_chunks("original", 10).unwrap().len(), 1);
        assert!(storage.search_chunks("replacement", 10).unwrap().is_empty());

        // The connection remains usable after the rollback.
        storage
            .upsert_file(
                &file("src/main.rs", "hash-v3"),
                &[chunk(0, "third revision")],
            )
            .unwrap();
        assert_eq!(
            storage.load_index().unwrap()["src/main.rs"].blake3_hash,
            "hash-v3"
        );
        assert_eq!(storage.search_chunks("third", 10).unwrap().len(), 1);
    }

    #[test]
    fn index_survives_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("index.db");

        {
            let mut storage = Storage::open(&db_path).unwrap();
            storage
                .upsert_file(&file("a.rs", "hash"), &[chunk(0, "persisted text")])
                .unwrap();
        }

        let storage = Storage::open(&db_path).unwrap();
        assert_eq!(storage.stats().unwrap().files, 1);
        assert_eq!(storage.search_chunks("persisted", 10).unwrap().len(), 1);
    }

    #[test]
    fn batch_upsert_writes_all_files() {
        let mut storage = Storage::open_in_memory().unwrap();
        let batch = vec![
            (file("a.rs", "hash-a"), vec![chunk(0, "alpha body")]),
            (file("b.rs", "hash-b"), vec![chunk(0, "beta body")]),
        ];

        let written = storage.upsert_batch(&batch).unwrap();

        assert_eq!(written, 2);
        assert_eq!(storage.stats().unwrap().files, 2);
        assert_eq!(storage.search_chunks("alpha", 10).unwrap().len(), 1);
        assert_eq!(storage.search_chunks("beta", 10).unwrap().len(), 1);
    }

    #[test]
    fn failed_batch_rolls_back_every_file() {
        let mut storage = Storage::open_in_memory().unwrap();
        let batch = vec![
            (file("good.rs", "hash-good"), vec![chunk(0, "good body")]),
            (
                file("bad.rs", "hash-bad"),
                vec![chunk(0, "first"), chunk(0, "duplicate index")],
            ),
        ];

        assert!(storage.upsert_batch(&batch).is_err());

        assert_eq!(storage.stats().unwrap().files, 0);
        assert!(storage.search_chunks("good", 10).unwrap().is_empty());
    }

    #[test]
    fn delete_files_batch_removes_requested_files() {
        let mut storage = Storage::open_in_memory().unwrap();
        storage
            .upsert_batch(&[
                (file("a.rs", "ha"), vec![chunk(0, "alpha body")]),
                (file("b.rs", "hb"), vec![chunk(0, "beta body")]),
                (file("c.rs", "hc"), vec![chunk(0, "gamma body")]),
            ])
            .unwrap();

        let removed = storage
            .delete_files(&["a.rs".to_string(), "missing.rs".to_string()])
            .unwrap();

        assert_eq!(removed, 1);
        assert_eq!(storage.stats().unwrap().files, 2);
        assert!(storage.search_chunks("alpha", 10).unwrap().is_empty());
    }
}
