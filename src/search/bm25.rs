//! Safe FTS5 query construction and BM25 retrieval.
//!
//! User text is never interpolated into a MATCH expression. It is reduced to
//! alphanumeric terms, each quoted, and joined with `OR`, so syntax such as
//! `foo::bar()`, `a-b`, or an unterminated quote can never produce an FTS
//! syntax error.

use crate::error::Result;
use crate::storage::{Bm25Candidate, Storage};

const MAX_TERMS: usize = 32;

pub(crate) fn tokenize_query(query: &str) -> Vec<String> {
    let mut terms: Vec<String> = Vec::new();

    for token in query.split(|character: char| !character.is_alphanumeric()) {
        if token.is_empty() {
            continue;
        }

        let term: String = token
            .to_lowercase()
            .chars()
            .filter(|character| character.is_alphanumeric())
            .collect();

        if term.is_empty() || terms.contains(&term) {
            continue;
        }

        terms.push(term);
        if terms.len() >= MAX_TERMS {
            break;
        }
    }

    terms
}

pub(crate) fn match_expression(terms: &[String]) -> Option<String> {
    if terms.is_empty() {
        return None;
    }

    Some(
        terms
            .iter()
            .map(|term| format!("\"{term}\""))
            .collect::<Vec<_>>()
            .join(" OR "),
    )
}

pub(crate) fn retrieve(
    storage: &Storage,
    terms: &[String],
    limit: usize,
) -> Result<Vec<Bm25Candidate>> {
    match match_expression(terms) {
        Some(expression) => storage.bm25_candidates(&expression, limit),
        None => Ok(Vec::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::{ChunkInput, FileRecord};

    fn record() -> FileRecord {
        FileRecord {
            path: "a.rs".to_string(),
            blake3_hash: "hash".to_string(),
            mtime: 1,
            size: 10,
            file_type: "rust".to_string(),
        }
    }

    fn chunk(content: &str) -> ChunkInput {
        ChunkInput {
            chunk_index: 0,
            start_line: 1,
            end_line: 1,
            symbol_name: None,
            content: content.to_string(),
        }
    }

    #[test]
    fn tokenizes_punctuation_heavy_queries_safely() {
        assert_eq!(tokenize_query("foo::bar()"), vec!["foo", "bar"]);
        assert_eq!(tokenize_query("a-b"), vec!["a", "b"]);
        assert_eq!(tokenize_query("\"unterminated"), vec!["unterminated"]);
        assert_eq!(tokenize_query("AND OR NOT"), vec!["and", "or", "not"]);
        assert_eq!(tokenize_query("café"), vec!["café"]);
        assert!(tokenize_query("*** --- !!!").is_empty());
        assert!(tokenize_query("   ").is_empty());
    }

    #[test]
    fn match_expressions_quote_every_term() {
        let expression = match_expression(&["foo".to_string(), "bar".to_string()]).unwrap();

        assert_eq!(expression, "\"foo\" OR \"bar\"");
        assert!(match_expression(&[]).is_none());
    }

    #[test]
    fn fts_special_character_fuzz_never_errors() {
        let mut storage = Storage::open_in_memory().unwrap();
        storage
            .upsert_file(
                &record(),
                &[chunk("foo bar baz alpha beta near and or not")],
            )
            .unwrap();

        let queries = [
            "foo::bar()",
            "a-b",
            "\"unterminated",
            "AND OR NOT",
            "*",
            "-",
            "+",
            "NEAR(foo bar)",
            "^foo",
            "foo:bar",
            "rusty's",
            "日本語",
            "",
            "   ",
            "!!!",
            "((((",
            "foo AND",
            "NOT foo",
            "col:value",
            "a*b?c[d]",
            "foo\0bar",
        ];

        for query in queries {
            let terms = tokenize_query(query);
            let result = retrieve(&storage, &terms, 10);
            assert!(result.is_ok(), "query {query:?} failed: {result:?}");
        }
    }
}
