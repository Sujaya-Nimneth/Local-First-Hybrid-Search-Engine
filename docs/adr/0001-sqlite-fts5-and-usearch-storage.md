# ADR 0001: SQLite FTS5 and usearch for storage

- Status: Accepted
- Date: 2026-12-11

## Context

sift is a local-first, single-binary search engine. It needs durable file and
chunk metadata, BM25 lexical retrieval, approximate nearest-neighbor vector
retrieval, concurrent readers during re-indexing, crash safety, and no external
service to operate. The index must be reproducible from source files and
repairable when the lexical and vector stores disagree.

## Decision

Use SQLite in WAL mode with foreign keys for files and chunks, and FTS5 for
BM25. Use usearch for the HNSW vector index with cosine distance and f16
quantization. Key vectors directly by SQLite `chunk.id`. Persist the vector
index with a temp-file write followed by an atomic rename. Reconcile drift with
`sift doctor`, which rebuilds vectors from stored chunk content.

## Alternatives considered

- **Qdrant**: a separate service with its own storage, deployment, and upgrade
  surface. It provides stronger multi-tenant and filtering features, but sift
  targets one user and one repository on a laptop.
- **Embedded Tantivy**: excellent BM25 and a mature inverted index, but it is a
  second storage system with its own durability and transaction model. It does
  not simplify vector storage.
- **sqlite-vec**: attractive because everything would live in one SQLite file.
  Its ANN and quantization behavior did not match the HNSW, tombstone, and
  atomic-snapshot requirements at the time of evaluation. Sharing one file
  between FTS writes and vector writes also concentrates writer contention.
- **Single in-memory index**: fast, but loses durability and crash recovery.
- **LanceDB / DuckDB extensions**: larger dependency and format surface than
  the problem requires.

## Consequences

Positive:

- One process, one project directory, no server to run.
- SQLite transactions make per-file chunk replacement atomic.
- WAL lets queries read a consistent snapshot while the watcher writes.
- The vector index can always be rebuilt from SQLite, so it is a derived cache.
- Failure modes are explicit: `sift doctor` reports missing and orphan vectors.

Negative:

- Two stores can drift. This is mitigated by atomic saves, a startup
  reconciliation path, and `sift doctor --repair`.
- SQLite serializes writers. Ingestion uses bounded batches to keep
  transactions short; concurrent writers are not supported.
- FTS5 has a query syntax. User text is reduced to quoted alphanumeric terms
  before it reaches `MATCH`.
- usearch is a native dependency. The index file is not human-readable and its
  format is tied to the usearch version.

Revisit if the corpus grows into tens of millions of chunks, if multi-writer
ingestion becomes a requirement, or if FTS5 ranking limits become the dominant
quality bottleneck.
