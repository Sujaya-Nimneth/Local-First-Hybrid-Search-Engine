//! Command-line interface.

use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use clap::{Args, Parser, Subcommand, ValueEnum};
use indicatif::{ProgressBar, ProgressStyle};
use serde::Serialize;

use crate::config::Config;
use crate::doctor;
use crate::embedder::{self, Embedder, EmbedderConfig, Model, OnnxEmbedder};
use crate::error::{Error, Result};
use crate::indexer::{self, IndexOptions};
use crate::search::{
    SearchFilters, SearchMode, SearchOptions, SearchResponse, SearchResult, SearchTimings, Searcher,
};
use crate::storage::Storage;
use crate::vector_index::VectorIndex;
use crate::watcher::{WatchBatch, WatchLock, WatchOptions, Watcher};

/// Local-first hybrid search engine.
#[derive(Debug, Parser)]
#[command(
    name = "sift",
    version,
    about = "Local-first hybrid search engine",
    args_conflicts_with_subcommands = true
)]
pub struct Cli {
    #[command(flatten)]
    pub shorthand: QueryArgs,
    #[command(subcommand)]
    pub command: Option<Command>,
}

/// Available commands.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Search the index.
    Query(QueryArgs),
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
    /// Watch directories and re-index on changes.
    Watch {
        /// Directories to watch. Defaults to the current directory.
        #[arg(value_name = "PATH", default_value = ".")]
        paths: Vec<PathBuf>,
        /// Debounce window in milliseconds.
        #[arg(long, default_value_t = 300)]
        debounce_ms: u64,
        /// Maximum files per SQLite write transaction.
        #[arg(long, default_value_t = 64)]
        batch_size: usize,
        /// Maximum texts per embedding micro-batch.
        #[arg(long, default_value_t = 32)]
        embed_batch_size: usize,
        /// Never access the network; fail if the model is not cached.
        #[arg(long)]
        offline: bool,
        /// Skip embedding and vector indexing (full-text only).
        #[arg(long)]
        no_embed: bool,
        /// Additional exclude glob, relative to the project root. Repeatable.
        #[arg(long = "exclude", value_name = "GLOB")]
        exclude: Vec<String>,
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

/// Query options, shared by `sift query` and the `sift "<text>"` shorthand.
#[derive(Debug, Clone, Args)]
pub struct QueryArgs {
    /// Query text. Multiple words are joined with spaces.
    #[arg(value_name = "TEXT")]
    pub text: Vec<String>,
    /// Retrieval mode.
    #[arg(long, value_enum, default_value_t = ModeArg::Hybrid)]
    pub mode: ModeArg,
    /// Maximum number of results.
    #[arg(long, default_value_t = 10)]
    pub limit: usize,
    /// Allowed file extensions, comma-separated (for example `rs,md,pdf`).
    #[arg(long = "ext", value_delimiter = ',', value_name = "EXT")]
    pub ext: Vec<String>,
    /// Path prefix or glob, relative to the project root.
    #[arg(long, value_name = "PREFIX_OR_GLOB")]
    pub path: Option<String>,
    /// RRF rank constant.
    #[arg(long, default_value_t = 60.0, value_name = "K")]
    pub k: f32,
    /// Weight for the BM25 fusion term.
    #[arg(long, default_value_t = 1.0, value_name = "W")]
    pub bm25_weight: f32,
    /// Weight for the vector fusion term.
    #[arg(long, default_value_t = 1.0, value_name = "W")]
    pub vector_weight: f32,
    /// Include BM25/vector ranks and raw scores.
    #[arg(long)]
    pub explain: bool,
    /// Emit structured JSON.
    #[arg(long)]
    pub json: bool,
    /// Print per-stage latencies.
    #[arg(long)]
    pub timing: bool,
    /// Never access the network when loading the embedding model.
    #[arg(long)]
    pub offline: bool,
}

/// CLI retrieval mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ModeArg {
    /// BM25 plus vector retrieval fused with RRF.
    Hybrid,
    /// Lexical retrieval only.
    #[value(name = "bm25")]
    Bm25,
    /// Semantic retrieval only.
    Vector,
}

impl From<ModeArg> for SearchMode {
    fn from(mode: ModeArg) -> Self {
        match mode {
            ModeArg::Hybrid => Self::Hybrid,
            ModeArg::Bm25 => Self::Bm25,
            ModeArg::Vector => Self::Vector,
        }
    }
}

/// Parse arguments and run the requested command.
pub fn run() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Some(Command::Query(args)) => cmd_query(args),
        Some(Command::Init { path }) => cmd_init(&path),
        Some(Command::Status) => cmd_status(),
        Some(Command::Index {
            path,
            exclude,
            batch_size,
            embed_batch_size,
            offline,
            no_embed,
        }) => cmd_index(
            &path,
            &exclude,
            batch_size,
            embed_batch_size,
            offline,
            no_embed,
        ),
        Some(Command::Model { command }) => match command {
            ModelCommand::Download { model } => cmd_model_download(model.as_deref()),
        },
        Some(Command::Doctor { repair, offline }) => cmd_doctor(repair, offline),
        Some(Command::Watch {
            paths,
            debounce_ms,
            batch_size,
            embed_batch_size,
            offline,
            no_embed,
            exclude,
        }) => cmd_watch(
            &paths,
            debounce_ms,
            batch_size,
            embed_batch_size,
            offline,
            no_embed,
            &exclude,
        ),
        None => {
            if cli.shorthand.text.is_empty() {
                return Err(Error::Config(
                    "no query or command provided; try `sift query \"...\"`".to_string(),
                ));
            }
            cmd_query(cli.shorthand)
        }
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

fn cmd_query(args: QueryArgs) -> Result<()> {
    if args.text.is_empty() {
        return Err(Error::Config("query text is required".to_string()));
    }

    let query = args.text.join(" ");
    let query = query.trim();
    let mode: SearchMode = args.mode.into();

    if query.is_empty() {
        let response = SearchResponse {
            results: Vec::new(),
            timings: SearchTimings::default(),
        };
        return print_response(query, mode, &response, &args);
    }

    let cwd = std::env::current_dir()?;
    let config = Config::discover(&cwd)?;
    let storage = Storage::open(&config.db_path)?;

    let vectors: Option<VectorIndex>;
    let embedder: Option<OnnxEmbedder>;

    if mode == SearchMode::Bm25 {
        vectors = None;
        embedder = None;
    } else {
        let vector_path = config.vector_path();
        if !vector_path.exists() {
            return Err(Error::Search(format!(
                "vector index not found at {}; run `sift index` or use --mode bm25",
                vector_path.display()
            )));
        }

        let embedder_config = EmbedderConfig {
            offline: args.offline,
            ..EmbedderConfig::default()
        };
        let loaded = OnnxEmbedder::load(&embedder_config)?;
        let metadata = VectorIndex::metadata(&vector_path)?;
        if metadata.dimensions != loaded.dimensions() {
            return Err(Error::Search(format!(
                "vector index has {} dimensions but the embedder produces {}; run `sift doctor --repair`",
                metadata.dimensions,
                loaded.dimensions()
            )));
        }

        vectors = Some(VectorIndex::open(&vector_path, loaded.dimensions())?);
        embedder = Some(loaded);
    }

    let options = SearchOptions {
        mode,
        limit: args.limit,
        k: args.k,
        bm25_weight: args.bm25_weight,
        vector_weight: args.vector_weight,
        filters: SearchFilters {
            extensions: args.ext.clone(),
            path: args.path.clone(),
        },
        explain: args.explain,
    };

    let embedder_ref: Option<&dyn Embedder> =
        embedder.as_ref().map(|embedder| embedder as &dyn Embedder);
    let searcher = Searcher::new(&storage, &config.db_path, vectors.as_ref(), embedder_ref);
    let response = searcher.search(query, &options)?;

    print_response(query, mode, &response, &args)
}

fn print_response(
    query: &str,
    mode: SearchMode,
    response: &SearchResponse,
    args: &QueryArgs,
) -> Result<()> {
    if args.json {
        #[derive(Serialize)]
        struct QueryJson<'a> {
            query: &'a str,
            mode: SearchMode,
            results: &'a [SearchResult],
            #[serde(skip_serializing_if = "Option::is_none")]
            timings: Option<&'a SearchTimings>,
        }

        let payload = QueryJson {
            query,
            mode,
            results: &response.results,
            timings: args.timing.then_some(&response.timings),
        };
        let json = serde_json::to_string_pretty(&payload)
            .map_err(|error| Error::Search(error.to_string()))?;
        println!("{json}");
        return Ok(());
    }

    let color = std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none();
    println!(
        "{} {} {}",
        paint("Query:", "1", color),
        paint(&format!("\"{query}\""), "1;37", color),
        paint(
            &format!("({}, {} result(s))", mode.as_str(), response.results.len()),
            "2",
            color
        ),
    );

    if response.results.is_empty() {
        println!("No results.");
    } else {
        for (index, result) in response.results.iter().enumerate() {
            let location = paint(
                &format!("{}:{}-{}", result.path, result.start_line, result.end_line),
                "1;36",
                color,
            );
            let symbol = result
                .symbol_name
                .as_deref()
                .map(|symbol| format!(" {}", paint(&format!("[{symbol}]"), "33", color)))
                .unwrap_or_default();
            let score = paint(&format!("score={:.6}", result.score), "32", color);
            println!("{}. {location}{symbol} {score}", index + 1);
            println!("   {}", render_snippet(&result.snippet, color));

            if args.explain {
                let bm25 = result
                    .bm25_rank
                    .map(|rank| format!("bm25={rank}"))
                    .unwrap_or_else(|| "bm25=-".to_string());
                let vector = result
                    .vector_rank
                    .map(|rank| format!("vector={rank}"))
                    .unwrap_or_else(|| "vector=-".to_string());
                println!(
                    "   {}",
                    paint(&format!("ranks: {bm25} {vector}"), "2", color)
                );
            }
        }
    }

    if args.timing {
        let timings = &response.timings;
        println!(
            "{} embed={:.2}ms bm25={:.2}ms hnsw={:.2}ms fusion={:.2}ms total={:.2}ms",
            paint("timings:", "2", color),
            timings.embed_ms,
            timings.bm25_ms,
            timings.hnsw_ms,
            timings.fusion_ms,
            timings.total_ms,
        );
    }

    Ok(())
}

fn paint(text: &str, code: &str, color: bool) -> String {
    if color {
        format!("\x1b[{code}m{text}\x1b[0m")
    } else {
        text.to_string()
    }
}

fn render_snippet(snippet: &str, color: bool) -> String {
    if color {
        snippet.replace("[[", "\x1b[1;33m").replace("]]", "\x1b[0m")
    } else {
        snippet.replace("[[", "").replace("]]", "")
    }
}

#[allow(clippy::too_many_arguments)]
fn cmd_watch(
    paths: &[PathBuf],
    debounce_ms: u64,
    batch_size: usize,
    embed_batch_size: usize,
    offline: bool,
    no_embed: bool,
    extra_excludes: &[String],
) -> Result<()> {
    let cwd = std::env::current_dir()?;
    let config = Config::discover(&cwd)?;

    // Install the handler before acquiring the lock so that observing the
    // lock file guarantees a graceful shutdown is wired up.
    let shutdown = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&shutdown);
    ctrlc::set_handler(move || {
        flag.store(true, Ordering::SeqCst);
    })
    .map_err(|error| Error::Config(format!("failed to install signal handler: {error}")))?;

    let mut watch_paths = Vec::new();
    for path in paths {
        let candidate = if path.is_absolute() {
            path.clone()
        } else {
            cwd.join(path)
        };
        let canonical = candidate
            .canonicalize()
            .map_err(|error| Error::InvalidPath(format!("{}: {error}", candidate.display())))?;
        if !canonical.starts_with(&config.root) {
            return Err(Error::InvalidPath(format!(
                "{} is outside the project root {}",
                canonical.display(),
                config.root.display()
            )));
        }
        if !canonical.is_dir() {
            return Err(Error::InvalidPath(format!(
                "{} is not a directory",
                canonical.display()
            )));
        }
        if !watch_paths.contains(&canonical) {
            watch_paths.push(canonical);
        }
    }

    let _lock = WatchLock::acquire(&config.sift_dir)?;
    let mut storage = Storage::open(&config.db_path)?;

    let mut options = IndexOptions::new(&config.root);
    let mut excludes = config.exclude.clone();
    excludes.extend(extra_excludes.iter().cloned());
    options.scan.excludes = excludes;
    options.batch_size = batch_size;
    options.micro_batch_size = embed_batch_size;
    options.progress = None;

    let vectors: Option<VectorIndex>;
    let embedder: Option<OnnxEmbedder>;

    if no_embed {
        vectors = None;
        embedder = None;
    } else {
        let embedder_config = EmbedderConfig {
            offline,
            micro_batch_size: embed_batch_size,
            ..EmbedderConfig::default()
        };
        let loaded = OnnxEmbedder::load(&embedder_config)?;
        let vector_path = config.vector_path();

        if vector_path.exists() {
            let metadata = VectorIndex::metadata(&vector_path)?;
            if metadata.dimensions != loaded.dimensions() {
                return Err(Error::Search(format!(
                    "vector index has {} dimensions but the embedder produces {}; run `sift doctor --repair`",
                    metadata.dimensions,
                    loaded.dimensions()
                )));
            }
        }

        vectors = Some(VectorIndex::open(&vector_path, loaded.dimensions())?);
        embedder = Some(loaded);
    }

    println!(
        "Watching {} path(s) with a {}ms debounce",
        watch_paths.len(),
        debounce_ms.max(1)
    );

    let watch_options = WatchOptions {
        debounce: Duration::from_millis(debounce_ms.max(1)),
        index: options,
        watch_paths,
    };
    let embedder_ref: Option<&dyn Embedder> =
        embedder.as_ref().map(|embedder| embedder as &dyn Embedder);
    let mut watcher = Watcher::new(
        &mut storage,
        vectors.as_ref(),
        embedder_ref,
        config.root.clone(),
        watch_options,
    )?;

    let mut on_batch = |batch: WatchBatch| {
        let report = &batch.report;
        let label = if batch.initial {
            "initial".to_string()
        } else {
            format!("{} path(s)", batch.triggered_paths)
        };
        println!(
            "[{label}] +{} ~{} -{} ({} chunk(s), {} vector(s))",
            report.added,
            report.modified,
            report.deleted,
            report.chunks_written,
            report.vectors_written
        );

        for skipped in &report.skipped {
            let warning = serde_json::json!({
                "event": "skipped_file",
                "path": skipped.path,
                "kind": skipped.kind,
                "reason": skipped.reason,
            });
            eprintln!("{warning}");
        }
    };

    let report = watcher.run(shutdown, &mut on_batch)?;

    println!(
        "Stopped after {} batch(es): {} file(s) written, {} deleted, {} vector(s) written",
        report.batches, report.files_written, report.files_deleted, report.vectors_written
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
