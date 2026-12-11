//! Unified ingestion chunking.
//!
//! [`chunk_file`] is the single entry point used by the ingestion pipeline. It
//! dispatches by file type: AST-aware code chunking and a plain-text sliding
//! window fallback. Document extractors (Markdown and PDF) are layered on in
//! the same module.

use std::path::Path;

mod code;
mod markdown;
mod pdf;
mod text;

pub use code::language_for_path;

/// A searchable chunk produced from a source document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chunk {
    /// Chunk text, line-aligned with the source.
    pub content: String,
    /// First source line covered by the chunk (1-based, inclusive).
    pub start_line: i64,
    /// Last source line covered by the chunk (1-based, inclusive).
    pub end_line: i64,
    /// Best-effort symbol name (function, class, heading, ...).
    pub symbol_name: Option<String>,
    /// Detected language or document type.
    pub language: String,
}

/// Bounds and overlap applied while chunking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkOptions {
    /// Maximum characters per chunk. A single longer line is kept intact.
    pub max_chars: usize,
    /// Lines of overlap between consecutive windows of one document or node.
    pub overlap_lines: usize,
}

impl Default for ChunkOptions {
    fn default() -> Self {
        Self {
            max_chars: 4_000,
            overlap_lines: 4,
        }
    }
}

/// A non-fatal document extraction failure.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ChunkError {
    /// The PDF could not be read, decrypted, or parsed.
    #[error("pdf extraction failed: {0}")]
    Pdf(String),
    /// The document parsed but contained no extractable text.
    #[error("no extractable text: {0}")]
    Empty(String),
}

impl ChunkError {
    /// Stable machine-readable category for structured warnings.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Pdf(_) => "pdf",
            Self::Empty(_) => "empty",
        }
    }
}

/// Document category selected for a file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DocumentKind {
    /// A supported source language.
    Code(&'static str),
    /// Markdown, chunked by heading hierarchy.
    Markdown,
    /// PDF text extraction.
    Pdf,
    /// Plain text or an unsupported format.
    Text,
}

/// Select the chunking strategy for a path and its contents.
pub fn classify(path: &Path, bytes: &[u8]) -> DocumentKind {
    if is_pdf(path, bytes) {
        return DocumentKind::Pdf;
    }
    if is_markdown(path) {
        return DocumentKind::Markdown;
    }
    match language_for_path(path) {
        Some(language) => DocumentKind::Code(language),
        None => DocumentKind::Text,
    }
}

fn is_pdf(path: &Path, bytes: &[u8]) -> bool {
    let extension_is_pdf = path
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("pdf"));

    extension_is_pdf || bytes.starts_with(b"%PDF-")
}

fn is_markdown(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            matches!(
                extension.to_ascii_lowercase().as_str(),
                "md" | "markdown" | "mdx"
            )
        })
}

/// Chunk a file's bytes.
///
/// Code is parsed with tree-sitter and falls back to text chunking when a
/// grammar is unavailable or parsing fails. Document extractors return
/// [`ChunkError`] so the caller can record a skipped file instead of aborting.
pub fn chunk_file(
    path: &Path,
    bytes: &[u8],
    options: &ChunkOptions,
) -> Result<Vec<Chunk>, ChunkError> {
    match classify(path, bytes) {
        DocumentKind::Pdf => pdf::chunk(bytes, options),
        DocumentKind::Markdown => {
            let source = String::from_utf8_lossy(bytes);
            Ok(markdown::chunk(&source, options))
        }
        DocumentKind::Code(language) => {
            let source = String::from_utf8_lossy(bytes);
            Ok(code::chunk(language, &source, options))
        }
        DocumentKind::Text => {
            let source = String::from_utf8_lossy(bytes);
            Ok(text::chunk(&source, "text", options))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn classifies_supported_documents() {
        assert_eq!(
            classify(Path::new("src/lib.rs"), b"fn main() {}"),
            DocumentKind::Code("rust")
        );
        assert_eq!(
            classify(Path::new("web/app.tsx"), b"export {}"),
            DocumentKind::Code("tsx")
        );
        assert_eq!(
            classify(Path::new("README.md"), b"# Title"),
            DocumentKind::Markdown
        );
        assert_eq!(
            classify(Path::new("paper.pdf"), b"%PDF-1.4"),
            DocumentKind::Pdf
        );
        assert_eq!(
            classify(Path::new("archive.bin"), b"%PDF-1.4"),
            DocumentKind::Pdf
        );
    }

    #[test]
    fn corrupted_pdf_is_reported_not_panicked() {
        let error = chunk_file(
            Path::new("broken.pdf"),
            b"%PDF-1.4\nnot really a pdf",
            &ChunkOptions::default(),
        )
        .unwrap_err();

        assert_eq!(error.kind(), "pdf");
    }

    #[test]
    fn markdown_dispatch_preserves_heading_context() {
        let chunks = chunk_file(
            Path::new("guide.md"),
            b"# Top\n\nbody\n\n## Child\n\nnested\n",
            &ChunkOptions::default(),
        )
        .unwrap();

        let child = chunks
            .iter()
            .find(|chunk| chunk.symbol_name.as_deref() == Some("Child"))
            .unwrap();
        assert!(child.content.starts_with("# Top\n## Child\n\n"));
    }

    #[test]
    fn unknown_extensions_fall_back_to_text() {
        let chunks = chunk_file(
            Path::new("notes.unknown"),
            b"first line\nsecond line\n",
            &ChunkOptions::default(),
        )
        .unwrap();

        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].language, "text");
        assert_eq!(chunks[0].start_line, 1);
        assert_eq!(chunks[0].end_line, 2);
    }
}
