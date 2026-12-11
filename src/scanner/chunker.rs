//! Deterministic line-based chunking and best-effort symbol detection.

use crate::storage::ChunkInput;

/// Maximum number of lines in a chunk.
pub const MAX_CHUNK_LINES: usize = 64;

/// Soft maximum number of bytes in a chunk. A single line larger than this is
/// still kept intact.
pub const MAX_CHUNK_BYTES: usize = 4 * 1024;

/// Split `content` into line-aligned chunks of at most [`MAX_CHUNK_LINES`]
/// lines or roughly [`MAX_CHUNK_BYTES`] bytes.
pub fn chunk_content(content: &str) -> Vec<ChunkInput> {
    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }

    let mut chunks = Vec::new();
    let mut start = 0usize;
    let mut bytes = 0usize;

    for (index, line) in lines.iter().enumerate() {
        let line_bytes = line.len() + 1;
        let too_many_lines = index - start >= MAX_CHUNK_LINES;
        let too_many_bytes = bytes + line_bytes > MAX_CHUNK_BYTES;

        if index > start && (too_many_lines || too_many_bytes) {
            chunks.push(build_chunk(
                chunks.len() as i64,
                &lines[start..index],
                start + 1,
            ));
            start = index;
            bytes = 0;
        }

        bytes += line_bytes;
    }

    if start < lines.len() {
        chunks.push(build_chunk(chunks.len() as i64, &lines[start..], start + 1));
    }

    chunks
}

fn build_chunk(index: i64, lines: &[&str], start_line: usize) -> ChunkInput {
    let end_line = start_line + lines.len() - 1;
    let symbol_name = lines.first().and_then(|line| detect_symbol(line));

    ChunkInput {
        chunk_index: index,
        start_line: start_line as i64,
        end_line: end_line as i64,
        symbol_name,
        content: lines.join("\n"),
    }
}

/// Extract a best-effort symbol name from a source line.
pub fn detect_symbol(line: &str) -> Option<String> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }

    if trimmed.starts_with('#') {
        let after_hashes = trimmed.trim_start_matches('#');
        if after_hashes.is_empty() || after_hashes.starts_with(char::is_whitespace) {
            let heading = after_hashes.trim();
            return (!heading.is_empty()).then(|| heading.to_string());
        }
    }

    let stripped = strip_prefixes(trimmed);

    if let Some(name) = keyword_name(stripped, "impl") {
        return Some(format!("impl {name}"));
    }

    for keyword in [
        "fn",
        "struct",
        "enum",
        "trait",
        "mod",
        "type",
        "class",
        "def",
        "func",
        "function",
        "interface",
    ] {
        if let Some(name) = keyword_name(stripped, keyword) {
            return Some(name);
        }
    }

    keyword_name(stripped, "macro_rules!")
}

fn strip_prefixes(mut text: &str) -> &str {
    const PREFIXES: &[&str] = &[
        "pub(crate)",
        "pub(super)",
        "pub(self)",
        "pub",
        "async",
        "unsafe",
        "extern",
        "export",
        "default",
        "const",
    ];

    loop {
        let trimmed = text.trim_start();
        let mut stripped = false;

        for prefix in PREFIXES {
            if let Some(rest) = trimmed.strip_prefix(prefix)
                && (rest.is_empty() || rest.starts_with(char::is_whitespace))
            {
                text = rest;
                stripped = true;
                break;
            }
        }

        if !stripped {
            return trimmed;
        }
    }
}

fn keyword_name(text: &str, keyword: &str) -> Option<String> {
    let rest = text.strip_prefix(keyword)?;
    if !rest.is_empty()
        && !rest.starts_with(|c: char| c.is_whitespace() || c == '<' || c == '*' || c == '!')
    {
        return None;
    }

    let rest = rest.trim_start_matches(|c: char| c.is_whitespace() || c == '*' || c == '!');

    if keyword == "impl" {
        let rest = skip_generics(rest);
        let head = rest.split(['{', ';']).next().unwrap_or(rest).trim();
        let head = head.split_whitespace().collect::<Vec<_>>().join(" ");
        return (!head.is_empty()).then_some(head);
    }

    let name: String = rest
        .chars()
        .take_while(|c| c.is_alphanumeric() || *c == '_')
        .collect();

    (!name.is_empty()).then_some(name)
}

fn skip_generics(text: &str) -> &str {
    if !text.starts_with('<') {
        return text;
    }

    let mut depth = 0usize;
    for (offset, ch) in text.char_indices() {
        match ch {
            '<' => depth += 1,
            '>' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return text[offset + ch.len_utf8()..].trim_start();
                }
            }
            _ => {}
        }
    }

    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_content_has_no_chunks() {
        assert!(chunk_content("").is_empty());
    }

    #[test]
    fn chunks_split_on_line_limit() {
        let content = (1..=MAX_CHUNK_LINES + 2)
            .map(|line| format!("line {line}"))
            .collect::<Vec<_>>()
            .join("\n");

        let chunks = chunk_content(&content);

        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].chunk_index, 0);
        assert_eq!(chunks[0].start_line, 1);
        assert_eq!(chunks[0].end_line, MAX_CHUNK_LINES as i64);
        assert_eq!(chunks[1].chunk_index, 1);
        assert_eq!(chunks[1].start_line, MAX_CHUNK_LINES as i64 + 1);
        assert_eq!(chunks[1].end_line, MAX_CHUNK_LINES as i64 + 2);
    }

    #[test]
    fn chunks_split_on_byte_limit() {
        let line = "x".repeat(MAX_CHUNK_BYTES / 2 + 10);
        let content = format!("{line}\n{line}\n{line}");

        let chunks = chunk_content(&content);

        assert!(chunks.len() >= 2);
        assert!(
            chunks
                .iter()
                .all(|chunk| chunk.content.len() <= MAX_CHUNK_BYTES)
        );
    }

    #[test]
    fn detects_common_symbols() {
        assert_eq!(
            detect_symbol("pub async fn run() {"),
            Some("run".to_string())
        );
        assert_eq!(
            detect_symbol("pub(crate) struct Config {"),
            Some("Config".to_string())
        );
        assert_eq!(
            detect_symbol("impl<T> Display for Foo<T> {"),
            Some("impl Display for Foo<T>".to_string())
        );
        assert_eq!(
            detect_symbol("def train(model):"),
            Some("train".to_string())
        );
        assert_eq!(detect_symbol("class Parser:"), Some("Parser".to_string()));
        assert_eq!(
            detect_symbol("## Storage layer"),
            Some("Storage layer".to_string())
        );
        assert_eq!(detect_symbol("#[derive(Debug)]"), None);
        assert_eq!(detect_symbol("let x = 1;"), None);
    }
}
