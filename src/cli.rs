//! Command-line interface.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use clap::{Parser, Subcommand};
use indicatif::{ProgressBar, ProgressStyle};

use crate::config::Config;
use crate::doctor;
use crate::embedder::{self, Embedder, EmbedderConfig, Model, OnnxEmbedder};
use crate::error::{Error, Result};
use crate::indexer::{self, IndexOptions};
use crate::storage::Storage;
use crate::vector_index::VectorIndex;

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
        /// Maximum texts per embedding micro-batch.
        #[arg(long, default_value_t = 32, value_name = "N")]
        embed_batch_size: usize,
        /// Never access the network; fail if the model is not cached.
        #[arg(long)]
        offline: bool,
        /// Skip embedding and vector indexing (full-text only).
        #[arg(long)]
        no_embed: bool,
    },
    /// Manage local embedding models.
    Model {
        #[command(subcommand)]
        command: ModelCommand,
    },
    /// Check or repair drift between SQLite chunks and the vector index.
    Doctor {
        /// Rebuild the vector index from SQLite chunk content.
        #[arg(long)]
        repair: bool,
        /// Never access the network when repairing.
        #[arg(long)]
        offline: bool,
    },
}

/// Model management commands.
#[derive(Debug, Subcommand)]
pub enum ModelCommand {
    /// Download and cache the quantized ONNX model.
    Download {
        /// Model identifier. Defaults to the built-in quantized model.
        #[arg(long, value_name = "MODEL")]
        model: Option<String>,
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
            embed_batch_size,
            offline,
            no_embed,
        } => cmd_index(
            &path,
            &exclude,
            batch_size,
            embed_batch_size,
            offline,
            no_embed,
        ),
        Command::Model { command } => match command {
            ModelCommand::Download { model } => cmd_model_download(model.as_deref()),
        },
        Command::Doctor { repair, offline } => cmd_doctor(repair, offline),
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

fn cmd_index(
    path: &Path,
    extra_excludes: &[String],
    batch_size: usize,
    embed_batch_size: usize,
    offline: bool,
    no_embed: bool,
) -> Result<()> {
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
    options.micro_batch_size = embed_batch_size;

    let report = if no_embed {
        indexer::index(&mut storage, &scan_root, &options)?
    } else {
        let embedder_config = EmbedderConfig {
            offline,
            micro_batch_size: embed_batch_size,
            ..EmbedderConfig::default()
        };
        let embedder = OnnxEmbedder::load(&embedder_config)?;
        let vectors = VectorIndex::open(config.vector_path(), embedder.dimensions())?;

        let progress = ProgressBar::new(0);
        progress.set_style(
            ProgressStyle::with_template("{spinner:.green} {msg} [{bar:40.cyan/blue}] {pos}/{len}")
                .unwrap_or_else(|_| ProgressStyle::default_bar()),
        );
        options.progress = Some(progress);

        indexer::index_with_embeddings(&mut storage, &scan_root, &options, &embedder, &vectors)?
    };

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

    if no_embed {
        println!("Embeddings: disabled");
    } else {
        println!(
            "Embedded {} chunk(s), removed {} vector(s)",
            report.vectors_written, report.vectors_removed
        );
    }
    Ok(())
}

fn parse_model(name: &str) -> Result<Model> {
    match name.to_ascii_lowercase().as_str() {
        "bgesmallenv15q" | "bge-small-en-v15-q" => Ok(Model::BgeSmallEnV15Q),
        "allminilml6v2q" | "all-minilm-l6-v2-q" => Ok(Model::AllMiniLmL6V2Q),
        _ => Err(Error::Config(format!(
            "unknown model {name:?}; supported: BGESmallENV15Q, AllMiniLML6V2Q"
        ))),
    }
}

fn cmd_model_download(name: Option<&str>) -> Result<()> {
    let model = match name {
        Some(name) => parse_model(name)?,
        None => Model::default(),
    };
    let config = EmbedderConfig {
        model,
        ..EmbedderConfig::default()
    };

    let cache = embedder::download_model(&config)?;
    println!("Cached model {} in {}", model.id(), cache.display());
    Ok(())
}

fn cmd_doctor(repair: bool, offline: bool) -> Result<()> {
    let cwd = std::env::current_dir()?;
    let config = Config::discover(&cwd)?;
    let storage = Storage::open(&config.db_path)?;
    let stats = storage.stats()?;
    let vector_path = config.vector_path();

    println!("sift doctor");
    println!("  project:       {}", config.root.display());
    println!("  sqlite chunks: {}", stats.chunks);
    println!("  vector index:  {}", vector_path.display());

    if !vector_path.exists() {
        println!("  vectors:       0");
        println!("  missing:       {}", stats.chunks);
        println!("  orphans:       0");
        if stats.chunks == 0 {
            println!("  status:        CONSISTENT");
        } else {
            println!("  status:        INCONSISTENT (vector index missing)");
        }

        if repair {
            let embedder_config = EmbedderConfig {
                offline,
                ..EmbedderConfig::default()
            };
            let embedder = OnnxEmbedder::load(&embedder_config)?;
            let written = doctor::rebuild(
                &storage,
                &embedder,
                &vector_path,
                embedder_config.micro_batch_size,
            )?;
            let repaired = VectorIndex::open(&vector_path, embedder.dimensions())?;
            let check = doctor::check(&storage, &repaired)?;
            println!(
                "  repaired:      {written} vector(s), consistent={}",
                check.consistent
            );
        }
        return Ok(());
    }

    let metadata = VectorIndex::metadata(&vector_path)?;
    let vectors = VectorIndex::open(&vector_path, metadata.dimensions)?;
    let report = doctor::check(&storage, &vectors)?;

    println!("  vectors:       {}", report.vector_entries);
    println!("  missing:       {}", report.missing_count());
    println!("  orphans:       {}", report.orphans);
    if report.consistent {
        println!("  status:        CONSISTENT");
    } else {
        println!("  status:        INCONSISTENT");
    }

    if repair {
        let embedder_config = EmbedderConfig {
            offline,
            ..EmbedderConfig::default()
        };
        let embedder = OnnxEmbedder::load(&embedder_config)?;
        drop(vectors);
        let written = doctor::rebuild(
            &storage,
            &embedder,
            &vector_path,
            embedder_config.micro_batch_size,
        )?;
        let repaired = VectorIndex::open(&vector_path, embedder.dimensions())?;
        let check = doctor::check(&storage, &repaired)?;
        println!(
            "  repaired:      {written} vector(s), consistent={}",
            check.consistent
        );
    }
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
