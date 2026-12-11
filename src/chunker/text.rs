//! Plain-text sliding-window chunking.
//!
//! The same line-window helper is used for code gaps, oversized AST nodes,
//! extracted PDF text, and unsupported file types.

use super::{Chunk, ChunkOptions};

/// Chunk `source` as plain text using line-aligned windows.
pub(crate) fn chunk(source: &str, language: &str, options: &ChunkOptions) -> Vec<Chunk> {
    let lines: Vec<&str> = source.lines().collect();
    split_lines(&lines, 1, language, None, options)
}

/// Split `lines` into windows of at most [`ChunkOptions::max_chars`]
/// characters, overlapping consecutive windows by
/// [`ChunkOptions::overlap_lines`] lines.
///
/// `first_line` is the 1-based source line number of `lines[0]`. Every emitted
/// chunk satisfies `content.lines().count() == end_line - start_line + 1`.
pub(crate) fn split_lines(
    lines: &[&str],
    first_line: usize,
    language: &str,
    symbol: Option<String>,
    options: &ChunkOptions,
) -> Vec<Chunk> {
    split_lines_prefixed(lines, first_line, language, symbol, None, options)
}

/// Like [`split_lines`], but prepends a synthetic `prefix` (for example a
/// Markdown heading breadcrumb) to every chunk. The prefix does not consume
/// line numbers; ranges still refer to the body lines in `lines`.
pub(crate) fn split_lines_prefixed(
    lines: &[&str],
    first_line: usize,
    language: &str,
    symbol: Option<String>,
    prefix: Option<&str>,
    options: &ChunkOptions,
) -> Vec<Chunk> {
    if lines.is_empty() {
        return Vec::new();
    }

    let prefix_chars = prefix.map(|prefix| prefix.chars().count() + 2).unwrap_or(0);
    let max_chars = options.max_chars.max(prefix_chars + 1);
    let body_budget = max_chars.saturating_sub(prefix_chars).max(1);
    let overlap = options.overlap_lines.min(lines.len().saturating_sub(1));
    let mut chunks = Vec::new();
    let mut start = 0usize;

    while start < lines.len() {
        let mut end = start;
        let mut chars = 0usize;

        while end < lines.len() {
            let line_chars = lines[end].chars().count() + 1;
            if end > start && chars + line_chars > body_budget {
                break;
            }
            chars += line_chars;
            end += 1;
        }

        // Trailing blank lines add noise and would make `content.lines()`
        // disagree with the declared range. Keep internal blanks, drop the
        // trailing ones.
        let mut content_end = end;
        while content_end > start && lines[content_end - 1].trim().is_empty() {
            content_end -= 1;
        }

        if content_end > start {
            let body = lines[start..content_end].join("\n");
            let content = match prefix {
                Some(prefix) => format!("{prefix}\n\n{body}"),
                None => body,
            };

            chunks.push(Chunk {
                content,
                start_line: (first_line + start) as i64,
                end_line: (first_line + content_end - 1) as i64,
                symbol_name: symbol.clone(),
                language: language.to_string(),
            });
        }

        if end >= lines.len() {
            break;
        }

        // Always advance at least one line, even when the overlap would
        // otherwise hold the window in place.
        start = end.saturating_sub(overlap).max(start + 1);
    }

    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numbered_lines(count: usize) -> String {
        (1..=count)
            .map(|line| format!("line {line}"))
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn splits_with_configurable_overlap() {
        let source = numbered_lines(30);
        let options = ChunkOptions {
            max_chars: 40,
            overlap_lines: 2,
        };

        let chunks = chunk(&source, "text", &options);

        assert!(chunks.len() > 1);
        assert_eq!(chunks[0].start_line, 1);
        assert_eq!(chunks.last().unwrap().end_line, 30);
        for pair in chunks.windows(2) {
            assert_eq!(pair[0].end_line - pair[1].start_line + 1, 2);
        }
        for chunk in &chunks {
            assert_eq!(
                chunk.content.lines().count() as i64,
                chunk.end_line - chunk.start_line + 1
            );
        }
    }

    #[test]
    fn keeps_oversized_single_lines_intact() {
        let source = "x".repeat(200);
        let options = ChunkOptions {
            max_chars: 50,
            overlap_lines: 1,
        };

        let chunks = chunk(&source, "text", &options);

        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].content, source);
    }

    #[test]
    fn skips_blank_documents() {
        let options = ChunkOptions::default();
        assert!(chunk("", "text", &options).is_empty());
        assert!(chunk("   \n\n\t\n", "text", &options).is_empty());
    }
}
