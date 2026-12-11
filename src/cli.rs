//! Command-line interface.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use clap::{Parser, Subcommand};

use crate::config::Config;
use crate::error::{Error, Result};
use crate::indexer::{self, IndexOptions};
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
    #[command(alias = "scan")]
    Index {
        /// Directory to index. Must be inside the initialized project.
        path: PathBuf,
        /// Additional exclude glob, relative to the project root. Repeatable.
        #[arg(long = "exclude", value_name = "GLOB")]
        exclude: Vec<String>,
        /// Maximum files per SQLite write transaction.
        #[arg(long, default_value_t = 64, value_name = "N")]
        batch_size: usize,
    },
}

/// Parse arguments and run the requested command.
pub fn run() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Command::Init { path } => cmd_init(&path),
        Command::Status => cmd_status(),
        Command::Index {
            path,
            exclude,
            batch_size,
        } => cmd_index(&path, &exclude, batch_size),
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

fn cmd_index(path: &Path, extra_excludes: &[String], batch_size: usize) -> Result<()> {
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

    let mut storage = Storage::open(&config.db_path)?;
    let mut options = IndexOptions::new(&config.root);
    options.scan.excludes = excludes;
    options.batch_size = batch_size;
    let report = indexer::index(&mut storage, &scan_root, &options)?;

    println!("Indexing {}", scan_root.display());
    println!("  added:     {}", report.added);
    println!("  modified:  {}", report.modified);
    println!("  unchanged: {}", report.unchanged);
    println!("  deleted:   {}", report.deleted);
    println!("  skipped:   {}", report.skipped.len());
    println!("  binary:    {}", report.binary);

    for error in &report.scan_errors {
        if error.path.is_empty() {
            eprintln!("warning: {}", error.message);
        } else {
            eprintln!("warning: {}: {}", error.path, error.message);
        }
    }

    for skipped in &report.skipped {
        let warning = serde_json::json!({
            "event": "skipped_file",
            "path": skipped.path,
            "kind": skipped.kind,
            "reason": skipped.reason,
        });
        eprintln!("{warning}");
    }

    println!(
        "Indexed {} file(s) ({} chunk(s)), removed {} in {:.2?}",
        report.files_written, report.chunks_written, report.deleted, report.elapsed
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
