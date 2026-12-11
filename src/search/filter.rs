//! Structured result filters: file extensions and path prefix/glob matching.

use std::path::Path;

use globset::{GlobBuilder, GlobMatcher};

use crate::error::{Error, Result};

/// Raw filters supplied by the CLI or API.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SearchFilters {
    /// Allowed file extensions, with or without a leading dot.
    pub extensions: Vec<String>,
    /// Project-relative path prefix or glob.
    pub path: Option<String>,
}

impl SearchFilters {
    /// Whether any filter is configured.
    pub fn is_active(&self) -> bool {
        !self.extensions.is_empty()
            || self
                .path
                .as_deref()
                .is_some_and(|path| !path.trim().is_empty())
    }
}

#[derive(Debug, Clone)]
pub(crate) struct CompiledFilters {
    extensions: Vec<String>,
    path: Option<PathMatcher>,
}

#[derive(Debug, Clone)]
enum PathMatcher {
    Prefix(String),
    Glob {
        matcher: GlobMatcher,
        match_basename: bool,
    },
}

impl CompiledFilters {
    pub(crate) fn compile(filters: &SearchFilters) -> Result<Self> {
        let extensions = filters
            .extensions
            .iter()
            .map(|extension| {
                extension
                    .trim()
                    .trim_start_matches('.')
                    .to_ascii_lowercase()
            })
            .filter(|extension| !extension.is_empty())
            .collect();

        let path = filters
            .path
            .as_deref()
            .map(str::trim)
            .filter(|path| !path.is_empty())
            .map(compile_path)
            .transpose()?;

        Ok(Self { extensions, path })
    }

    pub(crate) fn is_active(&self) -> bool {
        !self.extensions.is_empty() || self.path.is_some()
    }

    pub(crate) fn matches(&self, path: &str) -> bool {
        if !self.extensions.is_empty() {
            let extension = Path::new(path)
                .extension()
                .and_then(|extension| extension.to_str())
                .map(|extension| extension.to_ascii_lowercase());
            let Some(extension) = extension else {
                return false;
            };
            if !self.extensions.contains(&extension) {
                return false;
            }
        }

        match &self.path {
            Some(matcher) => matcher.matches(path),
            None => true,
        }
    }
}

impl PathMatcher {
    fn matches(&self, path: &str) -> bool {
        match self {
            Self::Prefix(prefix) => {
                path == prefix
                    || path
                        .strip_prefix(prefix)
                        .is_some_and(|rest| rest.starts_with('/'))
            }
            Self::Glob {
                matcher,
                match_basename,
            } => {
                matcher.is_match(path)
                    || (*match_basename
                        && Path::new(path)
                            .file_name()
                            .is_some_and(|name| matcher.is_match(name)))
            }
        }
    }
}

fn compile_path(raw: &str) -> Result<PathMatcher> {
    let normalized = raw
        .trim()
        .replace('\\', "/")
        .trim_start_matches("./")
        .trim_end_matches('/')
        .to_string();

    if normalized.is_empty() {
        return Err(Error::Search("path filter cannot be empty".to_string()));
    }

    if normalized.contains(['*', '?', '[']) {
        let glob = GlobBuilder::new(&normalized)
            .literal_separator(true)
            .build()
            .map_err(|error| Error::Search(format!("invalid path glob {raw:?}: {error}")))?;
        Ok(PathMatcher::Glob {
            matcher: glob.compile_matcher(),
            match_basename: !normalized.contains('/'),
        })
    } else {
        Ok(PathMatcher::Prefix(normalized))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extension_filters_are_case_insensitive() {
        let filters = CompiledFilters::compile(&SearchFilters {
            extensions: vec![".RS".to_string(), "Md".to_string()],
            path: None,
        })
        .unwrap();

        assert!(filters.matches("src/lib.rs"));
        assert!(filters.matches("docs/GUIDE.MD"));
        assert!(!filters.matches("docs/guide.pdf"));
        assert!(!filters.matches("Makefile"));
    }

    #[test]
    fn prefix_filters_respect_component_boundaries() {
        let filters = CompiledFilters::compile(&SearchFilters {
            extensions: Vec::new(),
            path: Some("./src/".to_string()),
        })
        .unwrap();

        assert!(filters.matches("src/lib.rs"));
        assert!(filters.matches("src/nested/mod.rs"));
        assert!(!filters.matches("srcs/lib.rs"));
        assert!(!filters.matches("docs/src/lib.rs"));
    }

    #[test]
    fn glob_filters_support_recursive_and_basename_patterns() {
        let recursive = CompiledFilters::compile(&SearchFilters {
            extensions: Vec::new(),
            path: Some("src/**/*.rs".to_string()),
        })
        .unwrap();
        assert!(recursive.matches("src/lib.rs"));
        assert!(recursive.matches("src/nested/mod.rs"));
        assert!(!recursive.matches("docs/lib.rs"));

        let basename = CompiledFilters::compile(&SearchFilters {
            extensions: Vec::new(),
            path: Some("*.md".to_string()),
        })
        .unwrap();
        assert!(basename.matches("docs/guide.md"));
        assert!(!basename.matches("docs/guide.rs"));
    }

    #[test]
    fn invalid_globs_are_reported() {
        let error = CompiledFilters::compile(&SearchFilters {
            extensions: Vec::new(),
            path: Some("src/[".to_string()),
        })
        .unwrap_err();

        assert!(matches!(error, Error::Search(_)));
    }
}
