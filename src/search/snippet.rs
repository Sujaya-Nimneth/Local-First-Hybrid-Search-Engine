//! Compact highlighted snippets.
//!
//! Matched query terms are wrapped in `[[...]]` markers. The CLI renders those
//! markers as color for interactive output and leaves them intact for JSON.

use std::cmp::Reverse;

use regex::{Regex, RegexBuilder};

const SNIPPET_CHARS: usize = 240;
const CONTEXT_BEFORE: usize = 80;

pub(crate) fn make_snippet(content: &str, terms: &[String]) -> String {
    let normalized = content.split_whitespace().collect::<Vec<_>>().join(" ");
    if normalized.is_empty() {
        return String::new();
    }

    let Some(pattern) = highlight_pattern(terms) else {
        return window(&normalized, 0, SNIPPET_CHARS);
    };

    let Some(first) = pattern.find(&normalized) else {
        return window(&normalized, 0, SNIPPET_CHARS);
    };

    let start = char_boundary_before(&normalized, first.start().saturating_sub(CONTEXT_BEFORE));
    let mut end = char_boundary_after(&normalized, (start + SNIPPET_CHARS).min(normalized.len()));
    if end < first.end() {
        end = char_boundary_after(&normalized, first.end().min(normalized.len()));
    }
    let slice = &normalized[start..end];

    let highlighted = pattern
        .replace_all(slice, |captures: &regex::Captures| {
            format!("[[{}]]", &captures[0])
        })
        .to_string();

    let mut snippet = String::new();
    if start > 0 {
        snippet.push('…');
    }
    snippet.push_str(&highlighted);
    if end < normalized.len() {
        snippet.push('…');
    }
    snippet
}

fn highlight_pattern(terms: &[String]) -> Option<Regex> {
    let mut unique: Vec<&str> = terms
        .iter()
        .map(String::as_str)
        .filter(|term| !term.is_empty())
        .collect();
    unique.sort_unstable();
    unique.dedup();
    unique.sort_by_key(|term| Reverse(term.len()));

    if unique.is_empty() {
        return None;
    }

    let pattern = unique
        .iter()
        .map(|term| regex::escape(term))
        .collect::<Vec<_>>()
        .join("|");

    RegexBuilder::new(&pattern)
        .case_insensitive(true)
        .build()
        .ok()
}

fn window(text: &str, start: usize, max_chars: usize) -> String {
    let start = char_boundary_before(text, start);
    let end = char_boundary_after(text, (start + max_chars).min(text.len()));
    let mut snippet = String::new();
    if start > 0 {
        snippet.push('…');
    }
    snippet.push_str(&text[start..end]);
    if end < text.len() {
        snippet.push('…');
    }
    snippet
}

fn char_boundary_before(text: &str, mut index: usize) -> usize {
    while index > 0 && !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn char_boundary_after(text: &str, mut index: usize) -> usize {
    while index < text.len() && !text.is_char_boundary(index) {
        index += 1;
    }
    index
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn highlights_all_occurrences_case_insensitively() {
        let snippet = make_snippet(
            "pub fn ParseConfig() { parse_config(); }",
            &["parseconfig".to_string(), "parse_config".to_string()],
        );

        assert!(snippet.contains("[[ParseConfig]]"), "{snippet}");
        assert!(snippet.contains("[[parse_config]]"), "{snippet}");
    }

    #[test]
    fn windows_long_content_with_ellipses() {
        let content = format!("{} needle {}", "x ".repeat(300), "y ".repeat(300));

        let snippet = make_snippet(&content, &["needle".to_string()]);

        assert!(snippet.contains("[[needle]]"));
        assert!(snippet.starts_with('…'));
        assert!(snippet.ends_with('…'));
        assert!(snippet.chars().count() <= SNIPPET_CHARS + 20);
    }

    #[test]
    fn falls_back_when_no_term_matches() {
        let snippet = make_snippet("plain content", &["absent".to_string()]);

        assert_eq!(snippet, "plain content");
    }

    #[test]
    fn handles_empty_content_and_terms() {
        assert_eq!(make_snippet("", &["term".to_string()]), "");
        assert_eq!(make_snippet("content", &[]), "content");
    }

    #[test]
    fn stays_on_utf8_boundaries() {
        let content = "日本語のコンテンツ".repeat(50);

        let snippet = make_snippet(&content, &["コンテンツ".to_string()]);

        assert!(snippet.contains("[[コンテンツ]]"), "{snippet}");
    }
}
