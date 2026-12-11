//! Command-line interface.

use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use clap::{Parser, Subcommand};

use crate::config::Config;
use crate::error::{Error, Result};
use crate::scanner::{self, ScanOptions};
use crate::storage::Storage;

/// Local-first hybrid search engine.
#[derive(Debug, Parser)]
#[command(name = "sift", version, about = "Local-first hybrid search engine")]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

/// Available commands.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Initialize a sift index in a directory.
    Init {
        /// Directory to initialize (defaults to the current directory).
        #[arg(default_value = ".")]
        path: PathBuf,
    },
    /// Show index statistics.
    Status,
    /// Scan a directory and update the index.
    Scan {
        /// Directory to scan. Must be inside the initialized project.
        path: PathBuf,
        /// Additional exclude glob, relative to the project root. Repeatable.
        #[arg(long = "exclude", value_name = "GLOB")]
        exclude: Vec<String>,
    },
}

/// Parse arguments and run the requested command.
pub fn run() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Command::Init { path } => cmd_init(&path),
        Command::Status => cmd_status(),
        Command::Scan { path, exclude } => cmd_scan(&path, &exclude),
    }
}

fn cmd_init(path: &Path) -> Result<()> {
    let config = Config::init(path)?;
    let storage = Storage::open(&config.db_path)?;
    let stats = storage.stats()?;

    println!("Initialized sift index");
    println!("  project:  {}", config.root.display());
    println!("  database: {}", config.db_path.display());
    println!("  files:    {}", stats.files);
    Ok(())
}

fn cmd_status() -> Result<()> {
    let cwd = std::env::current_dir()?;
    let config = Config::discover(&cwd)?;
    let storage = Storage::open(&config.db_path)?;
    let stats = storage.stats()?;

    println!("sift status");
    println!("  project:      {}", config.root.display());
    println!("  database:     {}", config.db_path.display());
    println!("  files:        {}", stats.files);
    println!("  chunks:       {}", stats.chunks);
    match stats.last_indexed_at {
        Some(timestamp) => println!("  last indexed: {}", relative_time(timestamp)),
        None => println!("  last indexed: never"),
    }
    Ok(())
}

fn cmd_scan(path: &Path, extra_excludes: &[String]) -> Result<()> {
    let cwd = std::env::current_dir()?;
    let config = Config::discover(&cwd)?;

    let candidate = if path.is_absolute() {
        path.to_path_buf()
    } else {
        cwd.join(path)
    };
    let scan_root = candidate
        .canonicalize()
        .map_err(|err| Error::InvalidPath(format!("{}: {err}", candidate.display())))?;
    if !scan_root.starts_with(&config.root) {
        return Err(Error::InvalidPath(format!(
            "{} is outside the project root {}",
            scan_root.display(),
            config.root.display()
        )));
    }

    let mut excludes = config.exclude.clone();
    excludes.extend(extra_excludes.iter().cloned());

    let started = Instant::now();
    let mut storage = Storage::open(&config.db_path)?;
    let index = storage.load_index()?;
    let options = ScanOptions {
        project_root: config.root.clone(),
        excludes,
    };
    let diff = scanner::scan(&scan_root, &options, &index)?;

    println!("Scanning {}", scan_root.display());
    println!("  added:     {}", diff.added.len());
    println!("  modified:  {}", diff.modified.len());
    println!("  unchanged: {}", diff.unchanged.len());
    println!("  deleted:   {}", diff.deleted.len());
    println!("  binary:    {}", diff.skipped_binary.len());

    for error in &diff.errors {
        if error.path.is_empty() {
            eprintln!("warning: {}", error.message);
        } else {
            eprintln!("warning: {}: {}", error.path, error.message);
        }
    }

    let applied = scanner::apply(&mut storage, &diff)?;
    println!(
        "Indexed {} file(s), removed {} in {:.2?}",
        applied.indexed,
        applied.deleted,
        started.elapsed()
    );
    Ok(())
}

fn relative_time(timestamp: i64) -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs() as i64)
        .unwrap_or(timestamp);
    let seconds = now.saturating_sub(timestamp);

    if seconds < 60 {
        format!("{seconds}s ago")
    } else if seconds < 3_600 {
        format!("{}m ago", seconds / 60)
    } else if seconds < 86_400 {
        format!("{}h ago", seconds / 3_600)
    } else {
        format!("{}d ago", seconds / 86_400)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_relative_times() {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64;

        assert_eq!(relative_time(now), "0s ago");
        assert_eq!(relative_time(now - 90), "1m ago");
        assert_eq!(relative_time(now - 7_200), "2h ago");
        assert_eq!(relative_time(now - 172_800), "2d ago");
    }
}
