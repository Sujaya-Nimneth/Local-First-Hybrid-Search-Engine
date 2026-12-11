//! Markdown chunking by heading hierarchy.
//!
//! Each chunk covers one heading section and repeats its heading breadcrumb so
//! parent context survives even when a child section is retrieved in
//! isolation. Headings inside fenced code blocks are ignored.

use super::text;
use super::{Chunk, ChunkOptions};

#[derive(Debug, Clone)]
struct Heading {
    /// Zero-based line index of the heading.
    line: usize,
    /// Heading level, 1 through 6.
    level: usize,
    /// Heading text without the leading hashes.
    text: String,
}

/// Chunk a Markdown document. Returns plain-text windows when the document has
/// no headings.
pub(crate) fn chunk(source: &str, options: &ChunkOptions) -> Vec<Chunk> {
    let lines: Vec<&str> = source.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }

    let headings = scan_headings(&lines);
    if headings.is_empty() {
        return text::chunk(source, "markdown", options);
    }

    let mut chunks = Vec::new();

    // Content before the first heading.
    if headings[0].line > 0 {
        chunks.extend(text::split_lines(
            &lines[..headings[0].line],
            1,
            "markdown",
            None,
            options,
        ));
    }

    let mut stack: Vec<(usize, String)> = Vec::new();

    for (index, heading) in headings.iter().enumerate() {
        while stack
            .last()
            .is_some_and(|(level, _)| *level >= heading.level)
        {
            stack.pop();
        }
        stack.push((heading.level, heading.text.clone()));

        let section_end = headings
            .get(index + 1)
            .map(|next| next.line)
            .unwrap_or(lines.len());
        let context = stack
            .iter()
            .map(|(level, text)| format!("{} {text}", "#".repeat(*level)))
            .collect::<Vec<_>>()
            .join("\n");

        push_section(&lines, heading, section_end, &context, options, &mut chunks);
    }

    chunks
}

fn push_section(
    lines: &[&str],
    heading: &Heading,
    section_end: usize,
    context: &str,
    options: &ChunkOptions,
    chunks: &mut Vec<Chunk>,
) {
    let body_start = heading.line + 1;

    if body_start >= section_end {
        chunks.push(heading_only_chunk(heading, context));
        return;
    }

    let mut body = &lines[body_start..section_end];
    while body.last().is_some_and(|line| line.trim().is_empty()) {
        body = &body[..body.len() - 1];
    }

    if body.is_empty() {
        chunks.push(heading_only_chunk(heading, context));
        return;
    }

    chunks.extend(text::split_lines_prefixed(
        body,
        body_start + 1,
        "markdown",
        Some(heading.text.clone()),
        Some(context),
        options,
    ));
}

fn heading_only_chunk(heading: &Heading, context: &str) -> Chunk {
    Chunk {
        content: context.to_string(),
        start_line: (heading.line + 1) as i64,
        end_line: (heading.line + 1) as i64,
        symbol_name: Some(heading.text.clone()),
        language: "markdown".to_string(),
    }
}

fn scan_headings(lines: &[&str]) -> Vec<Heading> {
    let mut headings = Vec::new();
    let mut in_fence = false;

    for (index, line) in lines.iter().enumerate() {
        let trimmed = line.trim_start();

        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }

        let level = trimmed
            .chars()
            .take_while(|character| *character == '#')
            .count();
        if !(1..=6).contains(&level) {
            continue;
        }

        let rest = &trimmed[level..];
        if !rest.is_empty() && !rest.starts_with(char::is_whitespace) {
            continue;
        }

        let text = rest.trim();
        if !text.is_empty() {
            headings.push(Heading {
                line: index,
                level,
                text: text.to_string(),
            });
        }
    }

    headings
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_by_heading_hierarchy_and_preserves_context() {
        let source = include_str!("../../tests/fixtures/markdown/sample.md");
        let chunks = chunk(source, &ChunkOptions::default());

        let from_source = chunks
            .iter()
            .find(|chunk| chunk.symbol_name.as_deref() == Some("From source"))
            .expect("missing nested section");
        assert!(
            from_source
                .content
                .starts_with("# Sift Guide\n## Installation\n### From source\n\n")
        );
        assert!(from_source.content.contains("Build with cargo."));

        let usage = chunks
            .iter()
            .find(|chunk| chunk.symbol_name.as_deref() == Some("Usage"))
            .expect("missing usage section");
        assert!(usage.content.starts_with("# Sift Guide\n## Usage\n\n"));
        assert!(usage.content.contains("Scan a directory."));

        assert!(
            !chunks
                .iter()
                .any(|chunk| chunk.symbol_name.as_deref() == Some("not a heading")),
            "headings inside code fences must be ignored"
        );
    }

    #[test]
    fn emits_preamble_before_the_first_heading() {
        let source = "intro text\n\n# Title\n\nbody\n";
        let chunks = chunk(source, &ChunkOptions::default());

        assert_eq!(chunks[0].symbol_name, None);
        assert!(chunks[0].content.contains("intro text"));
        assert_eq!(chunks[1].symbol_name.as_deref(), Some("Title"));
    }

    #[test]
    fn oversized_sections_repeat_context_and_overlap() {
        let mut source = String::from("# Big\n\n");
        for line in 0..100 {
            source.push_str(&format!("paragraph line {line}\n"));
        }
        let options = ChunkOptions {
            max_chars: 200,
            overlap_lines: 2,
        };

        let chunks = chunk(&source, &options);

        assert!(chunks.len() > 2);
        for chunk in &chunks {
            assert!(chunk.content.starts_with("# Big\n\n"));
            assert_eq!(chunk.symbol_name.as_deref(), Some("Big"));
        }
        for pair in chunks.windows(2) {
            assert_eq!(pair[0].end_line - pair[1].start_line + 1, 2);
        }
    }

    #[test]
    fn heading_only_sections_still_produce_a_chunk() {
        let source = "# Alpha\n## Beta\n";
        let chunks = chunk(source, &ChunkOptions::default());

        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].content, "# Alpha");
        assert_eq!(chunks[1].content, "# Alpha\n## Beta");
    }
}
