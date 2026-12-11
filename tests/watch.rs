//! Watcher chaos, lifecycle, and concurrency tests.
//!
//! Each test owns a temporary project and a watcher thread. Assertions use a
//! second SQLite connection, which also exercises WAL reader behavior while
//! the watcher is writing.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

use sift::config::Config;
use sift::embedder::{Embedder, MockEmbedder};
use sift::error::Result;
use sift::indexer::IndexOptions;
use sift::scanner::{self, ScanOptions};
use sift::storage::Storage;
use sift::vector_index::VectorIndex;
use sift::watcher::{WatchBatch, WatchOptions, WatchReport, Watcher};

struct SlowEmbedder {
    inner: MockEmbedder,
    delay: Duration,
}

impl Embedder for SlowEmbedder {
    fn dimensions(&self) -> usize {
        self.inner.dimensions()
    }

    fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        std::thread::sleep(self.delay);
        self.inner.embed_batch(texts)
    }
}

struct Harness {
    _dir: tempfile::TempDir,
    config: Config,
    db_path: PathBuf,
    vector_path: PathBuf,
    shutdown: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<Result<WatchReport>>>,
    batches: Receiver<WatchBatch>,
}

impl Harness {
    fn start(embed: bool) -> Self {
        let embedder: Option<Box<dyn Embedder>> = if embed {
            Some(Box::new(MockEmbedder::new(8)))
        } else {
            None
        };
        Self::start_with_embedder(embedder)
    }

    fn start_with_embedder(embedder: Option<Box<dyn Embedder>>) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let config = Config::init(dir.path()).unwrap();
        let db_path = config.db_path.clone();
        let vector_path = config.vector_path();
        let mut storage = Storage::open(&db_path).unwrap();

        let mut options = IndexOptions::new(&config.root);
        options.batch_size = 16;
        options.micro_batch_size = 4;

        let dimensions = embedder.as_ref().map(|embedder| embedder.dimensions());
        let (sender, batches) = mpsc::channel();
        let shutdown = Arc::new(AtomicBool::new(false));
        let thread_shutdown = Arc::clone(&shutdown);
        let root = config.root.clone();
        let thread_vector_path = vector_path.clone();

        let handle = std::thread::spawn(move || -> Result<WatchReport> {
            let vectors = dimensions
                .map(|dimensions| VectorIndex::open(&thread_vector_path, dimensions).unwrap());
            let embedder_ref: Option<&dyn Embedder> = embedder.as_deref();
            let watch_options = WatchOptions {
                debounce: Duration::from_millis(50),
                index: options,
                watch_paths: vec![root.clone()],
            };
            let mut watcher = Watcher::new(
                &mut storage,
                vectors.as_ref(),
                embedder_ref,
                root,
                watch_options,
            )?;
            let mut on_batch = |batch: WatchBatch| {
                let _ = sender.send(batch);
            };
            watcher.run(thread_shutdown, &mut on_batch)
        });

        Self {
            _dir: dir,
            config,
            db_path,
            vector_path,
            shutdown,
            handle: Some(handle),
            batches,
        }
    }

    fn wait_initial(&self) {
        let batch = self
            .recv(Duration::from_secs(20))
            .expect("timed out waiting for initial scan");
        assert!(batch.initial, "first batch was not the initial scan");
    }

    fn wait_batch(&self) {
        let batch = self
            .recv(Duration::from_secs(20))
            .expect("timed out waiting for an event batch");
        assert!(!batch.initial, "expected a non-initial batch");
    }

    fn recv(&self, timeout: Duration) -> Option<WatchBatch> {
        match self.batches.recv_timeout(timeout) {
            Ok(batch) => Some(batch),
            Err(RecvTimeoutError::Timeout) | Err(RecvTimeoutError::Disconnected) => None,
        }
    }

    fn write(&self, relative: &str, contents: &str) {
        let path = self.config.root.join(relative);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, contents).unwrap();
    }

    fn remove(&self, relative: &str) {
        std::fs::remove_file(self.config.root.join(relative)).unwrap();
    }

    fn reader(&self) -> Storage {
        Storage::open(&self.db_path).unwrap()
    }

    fn stop(&mut self) -> WatchReport {
        self.shutdown.store(true, Ordering::SeqCst);
        self.handle
            .take()
            .expect("watcher already stopped")
            .join()
            .expect("watcher thread panicked")
            .expect("watcher failed")
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            self.shutdown.store(true, Ordering::SeqCst);
            let _ = handle.join();
        }
    }
}

fn disk_state(root: &Path) -> HashMap<String, String> {
    let options = ScanOptions::new(root);
    let diff = scanner::scan(root, &options, &HashMap::new()).unwrap();
    diff.added
        .into_iter()
        .map(|file| (file.path, file.blake3_hash))
        .collect()
}

fn index_state(storage: &Storage) -> HashMap<String, String> {
    storage
        .load_index()
        .unwrap()
        .into_iter()
        .map(|(path, record)| (path, record.blake3_hash))
        .collect()
}

fn wait_for_consistency(root: &Path, db_path: &Path) {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let disk = disk_state(root);
        let storage = Storage::open(db_path).unwrap();
        let index = index_state(&storage);

        if disk == index {
            // Require the state to stay stable for a short quiet window.
            std::thread::sleep(Duration::from_millis(150));
            let storage = Storage::open(db_path).unwrap();
            if disk_state(root) == index_state(&storage) {
                return;
            }
        }

        assert!(
            Instant::now() < deadline,
            "index did not converge; disk={disk:?} index={index:?}"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[test]
fn five_hundred_filesystem_operations_converge() {
    let mut harness = Harness::start(false);
    harness.wait_initial();

    for index in 0..250 {
        harness.write(
            &format!("bulk/file_{index}.txt"),
            &format!("content {index}\n"),
        );
    }
    for index in 0..150 {
        harness.write(
            &format!("bulk/file_{index}.txt"),
            &format!("updated content {index}\n"),
        );
    }
    for index in 0..100 {
        harness.remove(&format!("bulk/file_{index}.txt"));
    }

    harness.wait_batch();
    wait_for_consistency(&harness.config.root, &harness.db_path);
    let report = harness.stop();
    assert!(report.batches >= 2);
    wait_for_consistency(&harness.config.root, &harness.db_path);
}

#[test]
fn deletions_during_indexing_converge() {
    let mut harness = Harness::start(false);
    harness.wait_initial();

    for index in 0..200 {
        harness.write(
            &format!("race/file_{index}.txt"),
            &format!("race content {index}\n"),
        );
    }
    for index in 0..100 {
        harness.remove(&format!("race/file_{index}.txt"));
    }

    harness.wait_batch();
    wait_for_consistency(&harness.config.root, &harness.db_path);
    harness.stop();
    wait_for_consistency(&harness.config.root, &harness.db_path);
}

#[cfg(unix)]
#[test]
fn unreadable_files_and_symlinks_do_not_break_watching() {
    use std::os::unix::fs::{PermissionsExt, symlink};

    let mut harness = Harness::start(false);
    harness.wait_initial();

    harness.write("good.txt", "good content\n");
    let unreadable = harness.config.root.join("unreadable.txt");
    std::fs::write(&unreadable, "secret\n").unwrap();
    std::fs::set_permissions(&unreadable, std::fs::Permissions::from_mode(0o000)).unwrap();

    symlink(
        harness.config.root.join("good.txt"),
        harness.config.root.join("good-link.txt"),
    )
    .unwrap();
    symlink(
        harness.config.root.join("missing.txt"),
        harness.config.root.join("broken-link.txt"),
    )
    .unwrap();

    wait_for_consistency(&harness.config.root, &harness.db_path);

    let storage = harness.reader();
    let index = storage.load_index().unwrap();
    assert!(index.contains_key("good.txt"));
    assert!(!index.contains_key("good-link.txt"));
    assert!(!index.contains_key("broken-link.txt"));

    // The watcher keeps running after the unreadable entry and symlinks.
    harness.write("after.txt", "after content\n");
    wait_for_consistency(&harness.config.root, &harness.db_path);
    harness.stop();

    let _ = std::fs::set_permissions(&unreadable, std::fs::Permissions::from_mode(0o600));
}

#[test]
fn shutdown_flushes_pending_changes_and_saves_vectors() {
    let mut harness = Harness::start(true);
    harness.wait_initial();

    harness.write("late.txt", "late content\n");
    // Stop immediately, before the debounce window can deliver the event.
    let report = harness.stop();

    assert!(report.batches >= 2);
    wait_for_consistency(&harness.config.root, &harness.db_path);
    assert!(harness.vector_path.exists());

    let storage = harness.reader();
    let vectors = VectorIndex::open(&harness.vector_path, 8).unwrap();
    let check = sift::doctor::check(&storage, &vectors).unwrap();
    assert!(check.consistent, "{check:?}");
}

#[test]
fn concurrent_reads_succeed_during_indexing() {
    let mut harness = Harness::start_with_embedder(Some(Box::new(SlowEmbedder {
        inner: MockEmbedder::new(8),
        delay: Duration::from_millis(3),
    })));
    harness.wait_initial();

    for index in 0..300 {
        harness.write(
            &format!("load/file_{index}.txt"),
            &format!("load content {index}\n"),
        );
    }

    let db_path = harness.db_path.clone();
    let vector_path = harness.vector_path.clone();
    let reader = std::thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut reads = 0usize;

        while Instant::now() < deadline {
            let started = Instant::now();

            let storage = Storage::open(&db_path).unwrap();
            let _ = storage.search_chunks("load", 10).unwrap();
            let _ = storage.load_index().unwrap();

            if vector_path.exists() {
                let vectors = VectorIndex::open(&vector_path, 8).unwrap();
                let _ = vectors.search(&[0.1; 8], 5).unwrap();
            }

            assert!(
                started.elapsed() < Duration::from_secs(5),
                "read blocked for {:?}",
                started.elapsed()
            );
            reads += 1;
            std::thread::sleep(Duration::from_millis(5));
        }

        reads
    });

    let reads = reader.join().unwrap();
    assert!(reads > 0);
    wait_for_consistency(&harness.config.root, &harness.db_path);
    harness.stop();
    wait_for_consistency(&harness.config.root, &harness.db_path);
}
