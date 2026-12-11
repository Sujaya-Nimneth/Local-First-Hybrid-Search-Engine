//! Live directory watching with debounced, coalesced re-indexing.
//!
//! Events are filtered with the same built-in/custom exclude rules as the
//! scanner, then coalesced by `notify-debouncer-mini`. A quiet window drains
//! any additional batches before a full scanner diff is applied, so editor
//! atomic saves, renames, and large checkout bursts converge to one index run.

use std::collections::HashSet;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::{Duration, Instant};

use notify::RecursiveMode;
use notify_debouncer_mini::{DebouncedEventBatch, new_debouncer};

use crate::embedder::Embedder;
use crate::error::{Error, Result};
use crate::indexer::{self, IndexOptions, IndexReport};
use crate::scanner::ExclusionFilter;
use crate::storage::Storage;
use crate::vector_index::VectorIndex;

mod lock;
pub use lock::{WatchLock, holder_pid};

/// Options for a watch session.
#[derive(Clone)]
pub struct WatchOptions {
    /// Debounce window for coalescing events.
    pub debounce: Duration,
    /// Indexing options, including scan root and excludes.
    pub index: IndexOptions,
    /// Directories registered for watching.
    pub watch_paths: Vec<PathBuf>,
}

/// Summary of one indexing pass.
#[derive(Debug, Clone)]
pub struct WatchBatch {
    /// True for the startup scan.
    pub initial: bool,
    /// Number of deduplicated event paths that triggered this pass.
    pub triggered_paths: usize,
    /// Indexing report for the pass.
    pub report: IndexReport,
}

/// Aggregate watch statistics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WatchReport {
    /// Number of indexing passes, including the initial scan.
    pub batches: usize,
    /// File rows written.
    pub files_written: usize,
    /// Chunk rows written.
    pub chunks_written: usize,
    /// Vector rows written.
    pub vectors_written: usize,
    /// File rows deleted.
    pub files_deleted: usize,
    /// Vector rows removed.
    pub vectors_removed: usize,
    /// Skipped files plus non-fatal scan errors.
    pub errors: usize,
}

/// A blocking watcher over an initialized project.
pub struct Watcher<'a> {
    storage: &'a mut Storage,
    vectors: Option<&'a VectorIndex>,
    embedder: Option<&'a dyn Embedder>,
    project_root: PathBuf,
    options: WatchOptions,
    exclusion: Arc<ExclusionFilter>,
}

impl<'a> Watcher<'a> {
    /// Create a watcher. Watch paths must be existing directories inside the
    /// project root.
    pub fn new(
        storage: &'a mut Storage,
        vectors: Option<&'a VectorIndex>,
        embedder: Option<&'a dyn Embedder>,
        project_root: PathBuf,
        mut options: WatchOptions,
    ) -> Result<Self> {
        let root = project_root
            .canonicalize()
            .map_err(|error| Error::InvalidPath(format!("{}: {error}", project_root.display())))?;

        if options.watch_paths.is_empty() {
            return Err(Error::InvalidPath(
                "at least one watch path is required".to_string(),
            ));
        }

        let mut canonical_paths = Vec::new();
        for path in &options.watch_paths {
            let canonical = path
                .canonicalize()
                .map_err(|error| Error::InvalidPath(format!("{}: {error}", path.display())))?;
            if !canonical.starts_with(&root) {
                return Err(Error::InvalidPath(format!(
                    "{} is outside the project root {}",
                    canonical.display(),
                    root.display()
                )));
            }
            if !canonical.is_dir() {
                return Err(Error::InvalidPath(format!(
                    "{} is not a directory",
                    canonical.display()
                )));
            }
            if !canonical_paths.contains(&canonical) {
                canonical_paths.push(canonical);
            }
        }

        options.watch_paths = canonical_paths;
        options.index.scan.project_root = root.clone();

        let exclusion = Arc::new(ExclusionFilter::new(&root, &options.index.scan.excludes)?);

        Ok(Self {
            storage,
            vectors,
            embedder,
            project_root: root,
            options,
            exclusion,
        })
    }

    /// Watch until `shutdown` is set. Pending changes are flushed with one
    /// final full scan, and the vector index is saved atomically before return.
    pub fn run(
        &mut self,
        shutdown: Arc<AtomicBool>,
        on_batch: &mut dyn FnMut(WatchBatch),
    ) -> Result<WatchReport> {
        let (sender, receiver) = mpsc::channel();
        let root = self.project_root.clone();
        let exclusion = Arc::clone(&self.exclusion);

        let mut debouncer = new_debouncer(self.options.debounce, move |result| {
            let paths = match result {
                Ok(DebouncedEventBatch::Events(events)) => events
                    .into_iter()
                    .filter_map(|event| {
                        let relative = event.path.strip_prefix(&root).ok()?;
                        should_trigger(relative, &exclusion).then_some(event.path)
                    })
                    .collect(),
                // Missed events or an explicit rescan request: index the root.
                _ => vec![root.clone()],
            };
            let _ = sender.send(paths);
        })
        .map_err(|error| Error::Config(format!("failed to start watcher: {error}")))?;

        for path in &self.options.watch_paths {
            debouncer
                .watcher()
                .watch(path, RecursiveMode::Recursive)
                .map_err(|error| {
                    Error::Config(format!("failed to watch {}: {error}", path.display()))
                })?;
        }

        let mut report = WatchReport::default();
        let mut pending: HashSet<PathBuf> = HashSet::new();
        // Reconciliation scans catch events the OS watcher drops under load.
        // They stop once a scan observes no changes.
        let reconcile_interval = self.options.debounce.max(Duration::from_millis(500));
        let mut dirty = true;
        let mut last_scan = Instant::now();

        // Startup scan. Events that arrive during it stay queued.
        self.index_once(0, true, &mut report, on_batch)?;

        loop {
            if shutdown.load(Ordering::SeqCst) {
                // A final full scan also covers changes still inside the
                // debouncer, so no event can be lost on shutdown.
                self.index_once(pending.len(), false, &mut report, on_batch)?;
                pending.clear();
                break;
            }

            match receiver.recv_timeout(Duration::from_millis(100)) {
                Ok(paths) => pending.extend(paths),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }

            if !pending.is_empty() {
                // Quiet window: drain further batches before indexing.
                let deadline = Instant::now() + self.options.debounce;
                while Instant::now() < deadline {
                    if shutdown.load(Ordering::SeqCst) {
                        break;
                    }
                    let remaining = deadline
                        .saturating_duration_since(Instant::now())
                        .min(Duration::from_millis(100));
                    match receiver.recv_timeout(remaining) {
                        Ok(paths) => pending.extend(paths),
                        Err(RecvTimeoutError::Timeout) => break,
                        Err(RecvTimeoutError::Disconnected) => break,
                    }
                }

                let triggered_paths = pending.len();
                pending.clear();
                self.index_once(triggered_paths, false, &mut report, on_batch)?;
                // Keep reconciling after every batch: a burst may still be
                // in progress, and events may have been dropped.
                dirty = true;
                last_scan = Instant::now();
                continue;
            }

            if dirty && last_scan.elapsed() >= reconcile_interval {
                dirty = self.index_once(0, false, &mut report, on_batch)?;
                last_scan = Instant::now();
            }
        }

        if let Some(vectors) = self.vectors {
            vectors.save_atomic()?;
        }

        Ok(report)
    }

    fn index_once(
        &mut self,
        triggered_paths: usize,
        initial: bool,
        totals: &mut WatchReport,
        on_batch: &mut dyn FnMut(WatchBatch),
    ) -> Result<bool> {
        let report = match (self.embedder, self.vectors) {
            (Some(embedder), Some(vectors)) => indexer::index_with_embeddings(
                self.storage,
                &self.project_root,
                &self.options.index,
                embedder,
                vectors,
            )?,
            _ => indexer::index(self.storage, &self.project_root, &self.options.index)?,
        };

        totals.batches += 1;
        totals.files_written += report.files_written;
        totals.chunks_written += report.chunks_written;
        totals.vectors_written += report.vectors_written;
        totals.files_deleted += report.deleted;
        totals.vectors_removed += report.vectors_removed;
        totals.errors += report.scan_errors.len() + report.skipped.len();
        let changed = report.added + report.modified + report.deleted > 0;

        on_batch(WatchBatch {
            initial,
            triggered_paths,
            report,
        });

        Ok(changed)
    }
}

fn should_trigger(relative: &Path, exclusion: &ExclusionFilter) -> bool {
    for component in relative.components() {
        let Component::Normal(name) = component else {
            continue;
        };
        let Some(name) = name.to_str() else {
            continue;
        };

        if name == ".sift" || name == ".git" {
            return false;
        }
        // Hidden paths are not indexed. `.gitignore`/`.ignore` are the
        // exception: changing them changes what the scanner will include.
        if name.starts_with('.') && name != ".gitignore" && name != ".ignore" {
            return false;
        }
    }

    !exclusion.is_excluded(relative)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn filter() -> ExclusionFilter {
        ExclusionFilter::new(Path::new("/tmp/project"), &["*.log".to_string()]).unwrap()
    }

    #[test]
    fn ignores_internal_and_hidden_paths() {
        let filter = filter();

        assert!(!should_trigger(Path::new(".sift/index.db"), &filter));
        assert!(!should_trigger(Path::new(".git/HEAD"), &filter));
        assert!(!should_trigger(Path::new("src/.cache/data"), &filter));
        assert!(should_trigger(Path::new(".gitignore"), &filter));
        assert!(should_trigger(Path::new("src/.gitignore"), &filter));
    }

    #[test]
    fn ignores_custom_excludes() {
        let filter = filter();

        assert!(!should_trigger(Path::new("debug.log"), &filter));
        assert!(should_trigger(Path::new("src/lib.rs"), &filter));
    }
}
