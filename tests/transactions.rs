//! Crash-safe transactional behavior of the storage layer.

use sift::storage::{ChunkInput, FileRecord, Storage};

fn record(hash: &str) -> FileRecord {
    FileRecord {
        path: "src/lib.rs".to_string(),
        blake3_hash: hash.to_string(),
        mtime: 1,
        size: 42,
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
fn failed_replacement_preserves_previous_file_and_chunks() {
    let mut storage = Storage::open_in_memory().unwrap();
    storage
        .upsert_file(&record("hash-v1"), &[chunk(0, "original body")])
        .unwrap();

    // The second chunk reuses index 0, violating UNIQUE(file_id, chunk_index)
    // after the file row has already been updated inside the transaction.
    let bad_chunks = [chunk(0, "replacement body"), chunk(0, "conflicting index")];
    let result = storage.upsert_file(&record("hash-v2"), &bad_chunks);

    assert!(result.is_err());
    let index = storage.load_index().unwrap();
    assert_eq!(index["src/lib.rs"].blake3_hash, "hash-v1");

    let stats = storage.stats().unwrap();
    assert_eq!(stats.files, 1);
    assert_eq!(stats.chunks, 1);
    assert_eq!(storage.search_chunks("original", 10).unwrap().len(), 1);
    assert!(storage.search_chunks("replacement", 10).unwrap().is_empty());
}

#[test]
fn rolled_back_write_survives_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("index.db");

    {
        let mut storage = Storage::open(&db_path).unwrap();
        storage
            .upsert_file(&record("hash-v1"), &[chunk(0, "durable body")])
            .unwrap();

        let bad_chunks = [chunk(0, "new body"), chunk(0, "duplicate")];
        assert!(
            storage
                .upsert_file(&record("hash-v2"), &bad_chunks)
                .is_err()
        );
    }

    // Reopening after the failed transaction sees only the committed state.
    let storage = Storage::open(&db_path).unwrap();
    let index = storage.load_index().unwrap();
    assert_eq!(index["src/lib.rs"].blake3_hash, "hash-v1");
    assert_eq!(storage.stats().unwrap().files, 1);
    assert_eq!(storage.stats().unwrap().chunks, 1);
    assert_eq!(storage.search_chunks("durable", 10).unwrap().len(), 1);
    assert!(storage.search_chunks("new", 10).unwrap().is_empty());
}
