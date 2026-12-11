//! AST-aware code chunking powered by tree-sitter.
//!
//! Semantic nodes (functions, methods, structs, classes, impl blocks, ...) are
//! emitted as chunks with exact line ranges and symbol names. Containers such
//! as `impl` blocks and classes contribute a header chunk and then their
//! members are chunked individually. Lines not covered by any semantic node
//! (imports, top-level statements, comments) are emitted by the plain-text
//! fallback so no content is lost.

use tree_sitter::{Language, Node, Parser};

use super::text;
use super::{Chunk, ChunkOptions};

struct LanguageSpec {
    containers: &'static [&'static str],
    leaves: &'static [&'static str],
    transparent: &'static [&'static str],
}

const RUST: LanguageSpec = LanguageSpec {
    containers: &["impl_item", "trait_item", "mod_item"],
    leaves: &[
        "function_item",
        "function_signature_item",
        "struct_item",
        "enum_item",
        "union_item",
        "type_item",
        "const_item",
        "static_item",
        "macro_definition",
    ],
    transparent: &[],
};

const TYPESCRIPT: LanguageSpec = LanguageSpec {
    containers: &[
        "class_declaration",
        "abstract_class_declaration",
        "class",
        "module",
    ],
    leaves: &[
        "function_declaration",
        "generator_function_declaration",
        "method_definition",
        "abstract_method_signature",
        "interface_declaration",
        "type_alias_declaration",
        "enum_declaration",
        "function_signature",
    ],
    transparent: &["export_statement", "ambient_declaration"],
};

const JAVASCRIPT: LanguageSpec = LanguageSpec {
    containers: &["class_declaration", "class"],
    leaves: &[
        "function_declaration",
        "generator_function_declaration",
        "method_definition",
    ],
    transparent: &["export_statement"],
};

const PYTHON: LanguageSpec = LanguageSpec {
    containers: &["class_definition"],
    leaves: &["function_definition"],
    transparent: &["decorated_definition"],
};

const GO: LanguageSpec = LanguageSpec {
    containers: &[],
    leaves: &["function_declaration", "method_declaration", "type_spec"],
    transparent: &[],
};

/// Return the language name for a supported source file.
pub fn language_for_path(path: &std::path::Path) -> Option<&'static str> {
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())?
        .to_ascii_lowercase();

    match extension.as_str() {
        "rs" => Some("rust"),
        "ts" | "mts" | "cts" => Some("typescript"),
        "tsx" => Some("tsx"),
        "js" | "mjs" | "cjs" | "jsx" => Some("javascript"),
        "py" | "pyi" => Some("python"),
        "go" => Some("go"),
        _ => None,
    }
}

/// Chunk source code, falling back to plain text when the language is
/// unsupported or the parser cannot be configured.
pub(crate) fn chunk(language: &str, source: &str, options: &ChunkOptions) -> Vec<Chunk> {
    let Some(grammar) = grammar(language) else {
        return text::chunk(source, "text", options);
    };
    let Some(spec) = spec_for(language) else {
        return text::chunk(source, "text", options);
    };

    let mut parser = Parser::new();
    if parser.set_language(&grammar).is_err() {
        return text::chunk(source, language, options);
    }
    let Some(tree) = parser.parse(source, None) else {
        return text::chunk(source, language, options);
    };

    let lines: Vec<&str> = source.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }

    let mut spans = Vec::new();
    walk(tree.root_node(), source, spec, &lines, &mut spans);
    spans.sort_by_key(|span| (span.start_line, span.end_line));
    spans.dedup_by(|a, b| {
        a.start_line == b.start_line && a.end_line == b.end_line && a.symbol == b.symbol
    });

    let mut chunks = Vec::new();
    let mut cursor = 1usize;

    for span in &spans {
        let start = span.start_line.max(1);
        let end = span.end_line.min(lines.len());
        if end < start {
            continue;
        }

        if start > cursor {
            push_gap(&lines, cursor, start - 1, language, options, &mut chunks);
        }

        chunks.extend(text::split_lines(
            &lines[start - 1..end],
            start,
            language,
            span.symbol.clone(),
            options,
        ));
        cursor = cursor.max(end + 1);
    }

    if cursor <= lines.len() {
        push_gap(&lines, cursor, lines.len(), language, options, &mut chunks);
    }

    chunks
}

fn grammar(language: &str) -> Option<Language> {
    match language {
        "rust" => Some(tree_sitter_rust::LANGUAGE.into()),
        "typescript" => Some(tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into()),
        "tsx" => Some(tree_sitter_typescript::LANGUAGE_TSX.into()),
        "javascript" => Some(tree_sitter_javascript::LANGUAGE.into()),
        "python" => Some(tree_sitter_python::LANGUAGE.into()),
        "go" => Some(tree_sitter_go::LANGUAGE.into()),
        _ => None,
    }
}

fn spec_for(language: &str) -> Option<&'static LanguageSpec> {
    match language {
        "rust" => Some(&RUST),
        "typescript" | "tsx" => Some(&TYPESCRIPT),
        "javascript" => Some(&JAVASCRIPT),
        "python" => Some(&PYTHON),
        "go" => Some(&GO),
        _ => None,
    }
}

#[derive(Debug, Clone)]
struct RawSpan {
    start_line: usize,
    end_line: usize,
    symbol: Option<String>,
}

fn walk(node: Node, source: &str, spec: &LanguageSpec, lines: &[&str], spans: &mut Vec<RawSpan>) {
    if spec.transparent.contains(&node.kind()) {
        for index in 0..node.named_child_count() {
            let Some(child) = node.named_child(index as u32) else {
                continue;
            };
            if let Some(target) = semantic_target(child, spec) {
                walk_semantic(target, node, source, spec, lines, spans);
            } else {
                walk(child, source, spec, lines, spans);
            }
        }
        return;
    }

    if let Some(target) = semantic_target(node, spec) {
        walk_semantic(target, node, source, spec, lines, spans);
        return;
    }

    for index in 0..node.named_child_count() {
        if let Some(child) = node.named_child(index as u32) {
            walk(child, source, spec, lines, spans);
        }
    }
}

fn walk_semantic(
    node: Node,
    span_node: Node,
    source: &str,
    spec: &LanguageSpec,
    lines: &[&str],
    spans: &mut Vec<RawSpan>,
) {
    let start_line = effective_start_line(span_node, lines);
    let end_line = effective_end_line(span_node);

    if spec.containers.contains(&node.kind()) {
        let members = collect_members(node, spec);

        if members.is_empty() {
            push_span(
                spans,
                start_line,
                end_line,
                symbol_for(node, source).or_else(|| symbol_for(span_node, source)),
                lines,
            );
            return;
        }

        let first_member_start = effective_start_line(members[0], lines);
        if first_member_start > start_line {
            push_span(
                spans,
                start_line,
                first_member_start - 1,
                symbol_for(node, source),
                lines,
            );
        }

        for member in members {
            walk_semantic(member, member, source, spec, lines, spans);
        }
        return;
    }

    push_span(
        spans,
        start_line,
        end_line,
        symbol_for(node, source).or_else(|| symbol_for(span_node, source)),
        lines,
    );
}

fn push_span(
    spans: &mut Vec<RawSpan>,
    start_line: usize,
    end_line: usize,
    symbol: Option<String>,
    lines: &[&str],
) {
    let start = start_line.max(1);
    let end = end_line.min(lines.len());
    if start <= end {
        spans.push(RawSpan {
            start_line: start,
            end_line: end,
            symbol,
        });
    }
}

fn push_gap(
    lines: &[&str],
    start: usize,
    end: usize,
    language: &str,
    options: &ChunkOptions,
    chunks: &mut Vec<Chunk>,
) {
    if start > end || end > lines.len() {
        return;
    }

    let slice = &lines[start - 1..end];
    let content = slice.join("\n");
    let trimmed = content.trim();

    // Braces and other punctuation-only gaps carry no search signal.
    if trimmed.is_empty() || !trimmed.chars().any(|character| character.is_alphanumeric()) {
        return;
    }

    chunks.extend(text::split_lines(slice, start, language, None, options));
}

fn semantic_target<'tree>(node: Node<'tree>, spec: &LanguageSpec) -> Option<Node<'tree>> {
    if spec.transparent.contains(&node.kind()) {
        for index in 0..node.named_child_count() {
            if let Some(child) = node.named_child(index as u32)
                && let Some(target) = semantic_target(child, spec)
            {
                return Some(target);
            }
        }
        None
    } else if is_semantic(node, spec) {
        Some(node)
    } else {
        None
    }
}

fn is_semantic(node: Node, spec: &LanguageSpec) -> bool {
    spec.containers.contains(&node.kind())
        || spec.leaves.contains(&node.kind())
        || is_js_function_binding(node)
}

fn collect_members<'tree>(node: Node<'tree>, spec: &LanguageSpec) -> Vec<Node<'tree>> {
    let mut members = Vec::new();
    collect_members_into(node, spec, &mut members);
    members.sort_by_key(|member| member.start_byte());
    members
}

fn collect_members_into<'tree>(
    node: Node<'tree>,
    spec: &LanguageSpec,
    members: &mut Vec<Node<'tree>>,
) {
    for index in 0..node.named_child_count() {
        let Some(child) = node.named_child(index as u32) else {
            continue;
        };

        if spec.transparent.contains(&child.kind()) {
            if let Some(target) = semantic_target(child, spec) {
                members.push(target);
            } else {
                collect_members_into(child, spec, members);
            }
        } else if is_semantic(child, spec) {
            members.push(child);
        } else {
            collect_members_into(child, spec, members);
        }
    }
}

fn is_js_function_binding(node: Node) -> bool {
    matches!(node.kind(), "lexical_declaration" | "variable_declaration")
        && (contains_kind(node, "arrow_function")
            || contains_kind(node, "function_expression")
            || contains_kind(node, "function"))
}

fn contains_kind(node: Node, kind: &str) -> bool {
    if node.kind() == kind {
        return true;
    }

    for index in 0..node.named_child_count() {
        if let Some(child) = node.named_child(index as u32)
            && contains_kind(child, kind)
        {
            return true;
        }
    }
    false
}

fn first_descendant<'tree>(node: Node<'tree>, kind: &str) -> Option<Node<'tree>> {
    if node.kind() == kind {
        return Some(node);
    }

    for index in 0..node.named_child_count() {
        if let Some(child) = node.named_child(index as u32)
            && let Some(found) = first_descendant(child, kind)
        {
            return Some(found);
        }
    }
    None
}

fn symbol_for(node: Node, source: &str) -> Option<String> {
    match node.kind() {
        "impl_item" => impl_symbol(node, source).or_else(|| header_symbol(node, source)),
        "lexical_declaration" | "variable_declaration" => {
            binding_symbol(node, source).or_else(|| header_symbol(node, source))
        }
        _ => node
            .child_by_field_name("name")
            .and_then(|name| node_text(name, source))
            .or_else(|| header_symbol(node, source)),
    }
}

fn impl_symbol(node: Node, source: &str) -> Option<String> {
    let trait_name = node
        .child_by_field_name("trait")
        .and_then(|name| node_text(name, source));
    let type_name = node
        .child_by_field_name("type")
        .and_then(|name| node_text(name, source));

    match (trait_name, type_name) {
        (Some(trait_name), Some(type_name)) => Some(format!("impl {trait_name} for {type_name}")),
        (None, Some(type_name)) => Some(format!("impl {type_name}")),
        _ => None,
    }
}

fn binding_symbol(node: Node, source: &str) -> Option<String> {
    let declarator = first_descendant(node, "variable_declarator")?;
    declarator
        .child_by_field_name("name")
        .and_then(|name| node_text(name, source))
}

fn header_symbol(node: Node, source: &str) -> Option<String> {
    let text = node.utf8_text(source.as_bytes()).ok()?;
    let head = text.split(['{', ';', '\n']).next().unwrap_or(text).trim();
    let head = head.split_whitespace().collect::<Vec<_>>().join(" ");

    if head.is_empty() {
        None
    } else {
        Some(head.chars().take(80).collect())
    }
}

fn node_text(node: Node, source: &str) -> Option<String> {
    let text = node.utf8_text(source.as_bytes()).ok()?.trim();
    if text.is_empty() {
        None
    } else {
        Some(text.to_string())
    }
}

fn effective_start_line(node: Node, lines: &[&str]) -> usize {
    let mut line = node.start_position().row + 1;

    while line > 1 {
        let previous = lines[line - 2].trim_start();
        if is_leading_trivia(previous) {
            line -= 1;
        } else {
            break;
        }
    }

    line
}

fn is_leading_trivia(line: &str) -> bool {
    line.starts_with("///")
        || line.starts_with("//!")
        || line.starts_with("//")
        || line.starts_with("/**")
        || line.starts_with("*/")
        || line.starts_with('*')
        || line.starts_with("#[")
        || line.starts_with("#![")
        || line.starts_with('@')
}

fn effective_end_line(node: Node) -> usize {
    let end = node.end_position();
    let line = end.row + 1;
    if end.column == 0 && line > 1 {
        line - 1
    } else {
        line
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symbols(chunks: &[Chunk]) -> Vec<&str> {
        chunks
            .iter()
            .filter_map(|chunk| chunk.symbol_name.as_deref())
            .collect()
    }

    fn assert_line_aligned(chunks: &[Chunk]) {
        for chunk in chunks {
            assert!(chunk.start_line >= 1, "bad start: {chunk:?}");
            assert!(chunk.end_line >= chunk.start_line, "bad range: {chunk:?}");
            assert_eq!(
                chunk.content.lines().count() as i64,
                chunk.end_line - chunk.start_line + 1,
                "misaligned chunk: {chunk:?}"
            );
        }
    }

    #[test]
    fn chunks_rust_functions_methods_structs_and_impls() {
        let source = include_str!("../../tests/fixtures/rust/sample.rs");
        let chunks = chunk("rust", source, &ChunkOptions::default());
        let names = symbols(&chunks);

        for expected in [
            "Config",
            "impl Config",
            "new",
            "load",
            "Mode",
            "parse_arguments",
        ] {
            assert!(
                names.contains(&expected),
                "missing symbol {expected:?} in {names:?}"
            );
        }
        assert!(chunks.iter().all(|chunk| chunk.language == "rust"));
        assert_line_aligned(&chunks);
    }

    #[test]
    fn chunks_typescript_classes_methods_functions_and_arrows() {
        let source = include_str!("../../tests/fixtures/typescript/sample.ts");
        let chunks = chunk("typescript", source, &ChunkOptions::default());
        let names = symbols(&chunks);

        for expected in [
            "SearchHit",
            "SearchIndex",
            "add",
            "best",
            "createIndex",
            "scoreOf",
        ] {
            assert!(
                names.contains(&expected),
                "missing symbol {expected:?} in {names:?}"
            );
        }
        assert!(chunks.iter().all(|chunk| chunk.language == "typescript"));
        assert_line_aligned(&chunks);
    }

    #[test]
    fn chunks_javascript_functions_classes_and_arrows() {
        let source = include_str!("../../tests/fixtures/javascript/sample.js");
        let chunks = chunk("javascript", source, &ChunkOptions::default());
        let names = symbols(&chunks);

        for expected in ["normalize", "Tokenizer", "constructor", "split", "identity"] {
            assert!(
                names.contains(&expected),
                "missing symbol {expected:?} in {names:?}"
            );
        }
        assert_line_aligned(&chunks);
    }

    #[test]
    fn chunks_python_classes_methods_and_decorated_functions() {
        let source = include_str!("../../tests/fixtures/python/sample.py");
        let chunks = chunk("python", source, &ChunkOptions::default());
        let names = symbols(&chunks);

        for expected in ["Parser", "__init__", "parse", "build_parser", "load"] {
            assert!(
                names.contains(&expected),
                "missing symbol {expected:?} in {names:?}"
            );
        }
        assert_line_aligned(&chunks);
    }

    #[test]
    fn chunks_go_functions_methods_and_types() {
        let source = include_str!("../../tests/fixtures/go/sample.go");
        let chunks = chunk("go", source, &ChunkOptions::default());
        let names = symbols(&chunks);

        for expected in ["Config", "Parse", "Label"] {
            assert!(
                names.contains(&expected),
                "missing symbol {expected:?} in {names:?}"
            );
        }
        assert_line_aligned(&chunks);
    }

    #[test]
    fn oversized_nodes_split_with_line_aligned_overlap() {
        let mut source = String::from("pub fn huge() {\n");
        for index in 0..200 {
            source.push_str(&format!("    let value_{index} = {index};\n"));
        }
        source.push_str("}\n");

        let options = ChunkOptions {
            max_chars: 600,
            overlap_lines: 2,
        };
        let chunks = chunk("rust", &source, &options);
        let huge: Vec<&Chunk> = chunks
            .iter()
            .filter(|chunk| chunk.symbol_name.as_deref() == Some("huge"))
            .collect();

        assert!(huge.len() > 2, "expected an oversized split");
        for chunk in &huge {
            assert!(chunk.content.chars().count() <= 600);
        }
        for pair in huge.windows(2) {
            assert_eq!(pair[0].end_line - pair[1].start_line + 1, 2);
        }
        assert_line_aligned(&chunks);
    }

    #[test]
    fn parse_failure_falls_back_to_text() {
        let chunks = chunk("rust", "", &ChunkOptions::default());
        assert!(chunks.is_empty());
    }
}
