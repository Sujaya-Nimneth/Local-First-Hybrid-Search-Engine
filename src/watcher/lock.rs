//! Single-watcher guard for an index directory.
//!
//! The lock is an advisory file lock (released by the OS on crash) plus an
//! in-process registry, so two watchers cannot write the same index. The file
//! also records the holder PID for diagnostics.

use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use fs2::FileExt;

use crate::error::{Error, Result};

const LOCK_FILE: &str = "watch.lock";

/// Held for the lifetime of a watcher.
pub struct WatchLock {
    path: PathBuf,
    file: File,
}

fn active_locks() -> &'static Mutex<HashSet<PathBuf>> {
    static ACTIVE: OnceLock<Mutex<HashSet<PathBuf>>> = OnceLock::new();
    ACTIVE.get_or_init(|| Mutex::new(HashSet::new()))
}

impl WatchLock {
    /// Acquire the watch lock inside `.sift/`.
    pub fn acquire(sift_dir: &Path) -> Result<Self> {
        let path = sift_dir.join(LOCK_FILE);

        {
            let mut active = active_locks()
                .lock()
                .map_err(|_| Error::Config("watch lock registry is poisoned".to_string()))?;
            if !active.insert(path.clone()) {
                return Err(Error::Config(format!(
                    "another watcher is already running for {}",
                    sift_dir.display()
                )));
            }
        }

        match Self::acquire_file(&path) {
            Ok(lock) => Ok(lock),
            Err(error) => {
                if let Ok(mut active) = active_locks().lock() {
                    active.remove(&path);
                }
                Err(error)
            }
        }
    }

    fn acquire_file(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }

        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?;

        file.try_lock_exclusive().map_err(|_| {
            let holder = holder_pid(path)
                .map(|pid| format!(" (pid {pid})"))
                .unwrap_or_default();
            Error::Config(format!(
                "another watcher already holds {}{holder}; stop it first",
                path.display()
            ))
        })?;

        file.set_len(0)?;
        file.seek(SeekFrom::Start(0))?;
        write!(file, "{}", std::process::id())?;
        file.sync_all()?;

        Ok(Self {
            path: path.to_path_buf(),
            file,
        })
    }

    /// Path of the lock file.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for WatchLock {
    fn drop(&mut self) {
        if let Ok(mut active) = active_locks().lock() {
            active.remove(&self.path);
        }

        // Keep the file in place: unlinking it can race another process that
        // already opened the same inode. The advisory lock is what matters.
        let _ = self.file.unlock();
    }
}

/// PID recorded in a lock file, if readable.
pub fn holder_pid(path: &Path) -> Option<u32> {
    let mut text = String::new();
    File::open(path).ok()?.read_to_string(&mut text).ok()?;
    text.trim().parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prevents_a_second_watcher_and_allows_reacquisition() {
        let directory = tempfile::tempdir().unwrap();

        let lock = WatchLock::acquire(directory.path()).unwrap();
        let second = WatchLock::acquire(directory.path());
        assert!(second.is_err());

        drop(lock);
        let _reacquired = WatchLock::acquire(directory.path()).unwrap();
    }

    #[test]
    fn records_the_holder_pid() {
        let directory = tempfile::tempdir().unwrap();
        let lock = WatchLock::acquire(directory.path()).unwrap();

        assert_eq!(holder_pid(lock.path()), Some(std::process::id()));
    }

    #[test]
    fn replaces_a_stale_lock_file() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(LOCK_FILE);
        fs::write(&path, "999999").unwrap();

        let lock = WatchLock::acquire(directory.path()).unwrap();

        assert_eq!(holder_pid(lock.path()), Some(std::process::id()));
    }
}
