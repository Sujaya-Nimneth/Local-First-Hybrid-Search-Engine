//! Filesystem scanning and incremental diffing.
//!
//! Traversal uses the `ignore` crate so `.gitignore`, hidden files, and custom
//! exclude globs are respected. Each candidate file is sniffed for null bytes
//! and hashed with BLAKE3. The hash is compared with the stored index to
//! produce exact `Added`, `Modified`, `Unchanged`, and `Deleted` sets.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use ignore::WalkBuilder;
use ignore::overrides::{Override, OverrideBuilder};

use crate::chunker::{ChunkOptions, chunk_file};
use crate::error::{Error, Result};
use crate::storage::{ChunkInput, FileRecord, Storage};

/// Number of leading bytes inspected for null bytes before hashing.
const SNIFF_BYTES: usize = 8 * 1024;

/// Directories that are never indexed, even if hidden-file filtering is
/// bypassed.
const BUILTIN_EXCLUDES: &[&str] = &[".sift/**", ".git/**"];

/// A file discovered during a scan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredFile {
    /// Project-relative path with `/` separators.
    pub path: String,
    /// Absolute path on disk.
    pub abs_path: PathBuf,
    /// BLAKE3 hash of the contents.
    pub blake3_hash: String,
    /// Modification time in seconds since the Unix epoch.
    pub mtime: i64,
    /// Size in bytes.
    pub size: i64,
    /// Coarse file type derived from the extension.
    pub file_type: String,
}

/// A non-fatal error encountered while scanning one entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScanError {
    /// Project-relative path, or an empty string when unavailable.
    pub path: String,
    /// Human-readable failure.
    pub message: String,
}

/// Exact result of comparing the filesystem against the index.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ScanDiff {
    /// Files present on disk but absent from the index.
    pub added: Vec<DiscoveredFile>,
    /// Files whose content hash changed.
    pub modified: Vec<DiscoveredFile>,
    /// Files whose content hash is unchanged.
    pub unchanged: Vec<DiscoveredFile>,
    /// Indexed paths that no longer exist on disk.
    pub deleted: Vec<String>,
    /// Files skipped because they contain null bytes.
    pub skipped_binary: Vec<String>,
    /// Per-entry failures that did not abort the scan.
    pub errors: Vec<ScanError>,
}

/// Options controlling a scan.
#[derive(Debug, Clone)]
pub struct ScanOptions {
    /// Canonical project root. Indexed paths are stored relative to it.
    pub project_root: PathBuf,
    /// Additional exclude globs, relative to the project root.
    pub excludes: Vec<String>,
}

impl ScanOptions {
    /// Create options for a project root with no custom excludes.
    pub fn new(project_root: impl Into<PathBuf>) -> Self {
        Self {
            project_root: project_root.into(),
            excludes: Vec::new(),
        }
    }
}

/// Statistics returned by [`apply`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ApplyStats {
    /// Files written to the index.
    pub indexed: usize,
    /// Files removed from the index.
    pub deleted: usize,
}

/// Walk `scan_root` and diff it against `index`.
///
/// `scan_root` must live inside [`ScanOptions::project_root`]. Deletion is
/// scoped to the scanned subtree so scanning a subdirectory never removes
/// index entries outside it.
pub fn scan(
    scan_root: &Path,
    options: &ScanOptions,
    index: &HashMap<String, FileRecord>,
) -> Result<ScanDiff> {
    let project_root = canonical_dir(&options.project_root)?;
    let scan_root = canonical_dir(scan_root)?;

    if !scan_root.starts_with(&project_root) {
        return Err(Error::InvalidPath(format!(
            "{} is outside the project root {}",
            scan_root.display(),
            project_root.display()
        )));
    }

    let mut builder = WalkBuilder::new(&scan_root);
    builder
        .hidden(true)
        .git_ignore(true)
        .git_global(true)
        .git_exclude(true)
        .require_git(false)
        .follow_links(false)
        .parents(true)
        .overrides(build_overrides(&project_root, &options.excludes)?);

    let mut diff = ScanDiff::default();
    let mut seen = HashSet::new();

    for result in builder.build() {
        let entry = match result {
            Ok(entry) => entry,
            Err(err) => {
                diff.errors.push(ScanError {
                    path: String::new(),
                    message: err.to_string(),
                });
                continue;
            }
        };

        if entry.depth() == 0
            || !entry
                .file_type()
                .is_some_and(|file_type| file_type.is_file())
        {
            continue;
        }

        let absolute = entry.path();
        let relative = match absolute.strip_prefix(&project_root) {
            Ok(relative) => normalize_path(relative),
            Err(_) => continue,
        };

        if is_builtin_excluded(&relative) {
            continue;
        }

        let metadata = match entry.metadata() {
            Ok(metadata) => metadata,
            Err(err) => {
                diff.errors.push(ScanError {
                    path: relative,
                    message: err.to_string(),
                });
                continue;
            }
        };

        let (blake3_hash, size) = match hash_file(absolute) {
            Ok(Some(value)) => value,
            Ok(None) => {
                diff.skipped_binary.push(relative);
                continue;
            }
            Err(err) => {
                diff.errors.push(ScanError {
                    path: relative,
                    message: err.to_string(),
                });
                continue;
            }
        };

        let discovered = DiscoveredFile {
            path: relative.clone(),
            abs_path: absolute.to_path_buf(),
            blake3_hash,
            mtime: mtime_secs(&metadata),
            size: size as i64,
            file_type: file_type_for(absolute).to_string(),
        };

        seen.insert(relative.clone());

        match index.get(&relative) {
            None => diff.added.push(discovered),
            Some(existing) if existing.blake3_hash != discovered.blake3_hash => {
                diff.modified.push(discovered);
            }
            Some(_) => diff.unchanged.push(discovered),
        }
    }

    let scan_prefix = scan_root
        .strip_prefix(&project_root)
        .map(normalize_path)
        .unwrap_or_default();
    let deletion_filter = build_overrides(&project_root, &options.excludes)?;

    for path in index.keys() {
        if seen.contains(path)
            || !under_prefix(path, &scan_prefix)
            || is_builtin_excluded(path)
            || is_hidden(path)
        {
            continue;
        }
        if deletion_filter.matched(Path::new(path), false).is_ignore() {
            continue;
        }
        diff.deleted.push(path.clone());
    }

    diff.added.sort_by(|a, b| a.path.cmp(&b.path));
    diff.modified.sort_by(|a, b| a.path.cmp(&b.path));
    diff.unchanged.sort_by(|a, b| a.path.cmp(&b.path));
    diff.deleted.sort();
    diff.skipped_binary.sort();
    diff.errors.sort_by(|a, b| a.path.cmp(&b.path));

    Ok(diff)
}

/// Persist the added and modified files, then remove deleted ones. Each file is
/// written in its own transaction, so a failure leaves the index consistent.
pub fn apply(storage: &mut Storage, diff: &ScanDiff) -> Result<ApplyStats> {
    let mut stats = ApplyStats::default();

    for discovered in diff.added.iter().chain(diff.modified.iter()) {
        let bytes = fs::read(&discovered.abs_path)?;
        let chunks = chunk_file(&discovered.abs_path, &bytes, &ChunkOptions::default())
            .map_err(|error| Error::Scan(format!("{}: {error}", discovered.path)))?;
        let chunks: Vec<ChunkInput> = chunks
            .into_iter()
            .enumerate()
            .map(|(index, chunk)| ChunkInput {
                chunk_index: index as i64,
                start_line: chunk.start_line,
                end_line: chunk.end_line,
                symbol_name: chunk.symbol_name,
                content: chunk.content,
            })
            .collect();

        let record = FileRecord {
            path: discovered.path.clone(),
            blake3_hash: discovered.blake3_hash.clone(),
            mtime: discovered.mtime,
            size: discovered.size,
            file_type: discovered.file_type.clone(),
        };

        storage.upsert_file(&record, &chunks)?;
        stats.indexed += 1;
    }

    for path in &diff.deleted {
        if storage.delete_file(path)? {
            stats.deleted += 1;
        }
    }

    Ok(stats)
}

/// Reusable matcher for the built-in and custom exclude globs used by the
/// scanner. The watcher uses it to discard events that could never be indexed.
pub struct ExclusionFilter {
    overrides: Override,
}

impl ExclusionFilter {
    /// Build a filter rooted at the project root.
    pub fn new(project_root: &Path, excludes: &[String]) -> Result<Self> {
        Ok(Self {
            overrides: build_overrides(project_root, excludes)?,
        })
    }

    /// Whether a project-relative path is excluded.
    pub fn is_excluded(&self, relative: &Path) -> bool {
        self.overrides.matched(relative, false).is_ignore()
    }
}

/// Coarse file type used for display and future language-aware chunking.
pub fn file_type_for(path: &Path) -> &'static str {
    let Some(extension) = path.extension().and_then(|extension| extension.to_str()) else {
        return "text";
    };

    match extension.to_ascii_lowercase().as_str() {
        "rs" => "rust",
        "py" => "python",
        "js" | "mjs" | "cjs" => "javascript",
        "ts" | "mts" | "cts" => "typescript",
        "tsx" => "tsx",
        "jsx" => "jsx",
        "go" => "go",
        "java" => "java",
        "c" | "h" => "c",
        "cc" | "cpp" | "cxx" | "hpp" | "hh" => "cpp",
        "cs" => "csharp",
        "rb" => "ruby",
        "php" => "php",
        "swift" => "swift",
        "kt" | "kts" => "kotlin",
        "md" | "markdown" => "markdown",
        "toml" => "toml",
        "yaml" | "yml" => "yaml",
        "json" => "json",
        "sql" => "sql",
        "sh" | "bash" | "zsh" => "shell",
        "html" | "htm" => "html",
        "css" => "css",
        "scss" | "sass" => "scss",
        "pdf" => "pdf",
        "txt" => "text",
        _ => "text",
    }
}

/// Read up to [`SNIFF_BYTES`] and return `None` when a null byte is present.
/// On success returns the BLAKE3 hex digest and the byte count.
fn hash_file(path: &Path) -> Result<Option<(String, u64)>> {
    let mut file = fs::File::open(path)?;
    let mut buffer = vec![0u8; SNIFF_BYTES];
    let mut filled = 0usize;

    while filled < buffer.len() {
        match file.read(&mut buffer[filled..])? {
            0 => break,
            read => filled += read,
        }
    }
    buffer.truncate(filled);

    // PDFs are binary documents that still belong in the index.
    if buffer.contains(&0) && !looks_like_pdf(path, &buffer) {
        return Ok(None);
    }

    let mut hasher = blake3::Hasher::new();
    hasher.update(&buffer);
    let rest = io::copy(&mut file, &mut hasher)?;

    Ok(Some((
        hasher.finalize().to_hex().to_string(),
        filled as u64 + rest,
    )))
}

fn looks_like_pdf(path: &Path, buffer: &[u8]) -> bool {
    let extension_is_pdf = path
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("pdf"));

    extension_is_pdf || buffer.starts_with(b"%PDF-")
}

fn build_overrides(root: &Path, excludes: &[String]) -> Result<Override> {
    let mut builder = OverrideBuilder::new(root);

    for glob in BUILTIN_EXCLUDES
        .iter()
        .copied()
        .chain(excludes.iter().map(String::as_str))
    {
        let glob = glob.trim();
        if glob.is_empty() {
            continue;
        }
        let pattern = format!("!{glob}");
        builder
            .add(&pattern)
            .map_err(|err| Error::Scan(format!("invalid exclude glob {glob:?}: {err}")))?;
    }

    builder
        .build()
        .map_err(|err| Error::Scan(format!("invalid exclude globs: {err}")))
}

fn canonical_dir(path: &Path) -> Result<PathBuf> {
    let canonical = path
        .canonicalize()
        .map_err(|err| Error::InvalidPath(format!("{}: {err}", path.display())))?;
    if !canonical.is_dir() {
        return Err(Error::InvalidPath(format!(
            "{} is not a directory",
            canonical.display()
        )));
    }
    Ok(canonical)
}

fn normalize_path(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

fn under_prefix(path: &str, prefix: &str) -> bool {
    if prefix.is_empty() {
        return true;
    }
    path.strip_prefix(prefix)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
}

fn is_builtin_excluded(path: &str) -> bool {
    path == ".sift" || path.starts_with(".sift/") || path == ".git" || path.starts_with(".git/")
}

fn is_hidden(path: &str) -> bool {
    path.split('/').any(|component| component.starts_with('.'))
}

fn mtime_secs(metadata: &fs::Metadata) -> i64 {
    metadata
        .modified()
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map(|duration| duration.as_secs() as i64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_sniffing_detects_null_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let text = dir.path().join("text.txt");
        let binary = dir.path().join("binary.bin");
        let pdf = dir.path().join("document.pdf");
        fs::write(&text, b"hello world").unwrap();
        fs::write(&binary, [b'a', 0, b'b']).unwrap();
        fs::write(&pdf, [b'%', b'P', b'D', b'F', b'-', 0, 1, 2]).unwrap();

        assert!(hash_file(&text).unwrap().is_some());
        assert!(hash_file(&binary).unwrap().is_none());
        assert!(
            hash_file(&pdf).unwrap().is_some(),
            "PDFs must not be skipped as binary"
        );
    }

    #[test]
    fn hashes_are_content_addressed() {
        let dir = tempfile::tempdir().unwrap();
        let first = dir.path().join("first.txt");
        let second = dir.path().join("second.txt");
        let different = dir.path().join("different.txt");
        fs::write(&first, b"same contents").unwrap();
        fs::write(&second, b"same contents").unwrap();
        fs::write(&different, b"other contents").unwrap();

        let first_hash = hash_file(&first).unwrap().unwrap().0;
        let second_hash = hash_file(&second).unwrap().unwrap().0;
        let different_hash = hash_file(&different).unwrap().unwrap().0;

        assert_eq!(first_hash, second_hash);
        assert_ne!(first_hash, different_hash);
    }

    #[test]
    fn maps_extensions_to_file_types() {
        assert_eq!(file_type_for(Path::new("src/main.rs")), "rust");
        assert_eq!(file_type_for(Path::new("README.md")), "markdown");
        assert_eq!(file_type_for(Path::new("Makefile")), "text");
    }

    #[test]
    fn exclusion_filter_matches_custom_and_builtin_rules() {
        let root = std::path::Path::new("/tmp/project");
        let filter =
            ExclusionFilter::new(root, &["*.log".to_string(), "target/**".to_string()]).unwrap();

        assert!(filter.is_excluded(Path::new("debug.log")));
        assert!(filter.is_excluded(Path::new("target/debug/sift")));
        assert!(filter.is_excluded(Path::new(".sift/index.db")));
        assert!(!filter.is_excluded(Path::new("src/lib.rs")));
    }

    #[test]
    fn deletion_scope_respects_prefix_boundaries() {
        assert!(under_prefix("src/main.rs", "src"));
        assert!(under_prefix("src", "src"));
        assert!(!under_prefix("srcs/main.rs", "src"));
        assert!(under_prefix("anything", ""));
    }
}
