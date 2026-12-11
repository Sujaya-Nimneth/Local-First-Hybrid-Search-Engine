# ADR 0002: AST-aware chunking with tree-sitter

- Status: Accepted
- Date: 2026-12-11

## Context

Chunk boundaries determine retrieval quality. A fixed-token window splits
functions and classes at arbitrary points, drops symbol names, and produces
embeddings of incomplete constructs. Line ranges then refer to fragments
rather than the unit a developer would search for.

## Decision

Parse supported source languages with tree-sitter: Rust, TypeScript/TSX,
JavaScript, Python, and Go. Emit semantic nodes (functions, methods, structs,
classes, impl blocks, traits, and modules) with exact line ranges and symbol
names. Container nodes produce a header chunk followed by member chunks.
Oversized nodes are split on line boundaries with configurable overlap.
Markdown splits by heading hierarchy and repeats the heading breadcrumb in
every section chunk. PDF and unknown text fall back to line-aligned windows.
A parse failure falls back to text chunking instead of failing ingestion.

## Alternatives considered

- **Fixed 512-token windows**: simple and language-agnostic, but semantically
  arbitrary. It also makes exact line attribution and symbol metadata
  impossible without extra heuristics.
- **Regex-based function detection**: brittle across nesting, generics,
  decorators, and string literals. It tends to work for one language and fail
  quietly for another.
- **Language server / IDE indexing**: precise, but requires per-language
  servers, project configuration, and long-running processes. It conflicts
  with the single-binary local-first constraint.
- **Sentence or paragraph chunking**: reasonable for prose, poor for code.
- **Whole-file chunks**: preserves context but exceeds embedding and retrieval
  limits on real files and dilutes relevance.

## Consequences

Positive:

- Chunks align with units developers search for, and carry symbol names.
- Line ranges are exact and can be opened directly by an editor.
- Oversized functions degrade to overlapping line windows rather than being
  dropped.
- Unsupported or malformed files still index through the text fallback.

Negative:

- Adds tree-sitter and one grammar crate per language to the build.
- Per-language node-kind tables need maintenance when grammars change.
- Parsing costs CPU. A Criterion benchmark measures roughly 2.3 ms for 500
  Rust functions on the reference machine.
- The fallback is lower quality than the AST path; it is a safety net, not a
  substitute.

Revisit if the language set grows enough that grammar maintenance dominates,
or if an embedded language server can provide precise ranges at lower cost.
