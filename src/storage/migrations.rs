//! Schema migrations, applied in order and tracked with `PRAGMA user_version`.

/// Schema version 1: files, chunks, the FTS5 index, and synchronization
/// triggers.
pub const MIGRATION_001: &str = r#"
CREATE TABLE files (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    path        TEXT NOT NULL UNIQUE,
    blake3_hash TEXT NOT NULL,
    mtime       INTEGER NOT NULL,
    size        INTEGER NOT NULL,
    file_type   TEXT NOT NULL,
    indexed_at  INTEGER NOT NULL
);

CREATE INDEX idx_files_blake3_hash ON files(blake3_hash);

CREATE TABLE chunks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    file_id     INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    start_line  INTEGER NOT NULL,
    end_line    INTEGER NOT NULL,
    symbol_name TEXT,
    content     TEXT NOT NULL,
    UNIQUE (file_id, chunk_index)
);

CREATE INDEX idx_chunks_file_id ON chunks(file_id);

CREATE VIRTUAL TABLE chunks_fts USING fts5(
    content,
    symbol_name,
    content = 'chunks',
    content_rowid = 'id',
    tokenize = 'porter unicode61'
);

CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts (rowid, content, symbol_name)
    VALUES (new.id, new.content, new.symbol_name);
END;

CREATE TRIGGER chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts (chunks_fts, rowid, content, symbol_name)
    VALUES ('delete', old.id, old.content, old.symbol_name);
END;

CREATE TRIGGER chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts (chunks_fts, rowid, content, symbol_name)
    VALUES ('delete', old.id, old.content, old.symbol_name);
    INSERT INTO chunks_fts (rowid, content, symbol_name)
    VALUES (new.id, new.content, new.symbol_name);
END;
"#;

/// All migrations in application order.
pub const MIGRATIONS: &[&str] = &[MIGRATION_001];
