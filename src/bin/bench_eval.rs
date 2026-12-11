//! Reproducible indexing, latency, memory, and retrieval-quality benchmark.
//!
//! Generates a deterministic mixed code/document corpus, indexes it with the
//! configured embedder, and prints Markdown tables suitable for the README.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use clap::Parser;

use sift::config::Config;
use sift::embedder::{Embedder, EmbedderConfig, MockEmbedder, OnnxEmbedder};
use sift::error::{Error, Result};
use sift::indexer::{self, IndexOptions, IndexReport};
use sift::search::{SearchMode, SearchOptions, Searcher};
use sift::storage::Storage;
use sift::vector_index::VectorIndex;

#[derive(Debug, Parser)]
#[command(
    name = "bench_eval",
    about = "sift benchmark and retrieval-quality harness"
)]
struct Args {
    /// Target number of chunks (files contain ten chunks each).
    #[arg(long, default_value_t = 10_000)]
    chunks: usize,
    /// Embedding backend: `onnx` or `mock`.
    #[arg(long, default_value = "onnx")]
    embedder: String,
    /// Keep the generated corpus and index.
    #[arg(long)]
    keep: bool,
    /// Markdown report path.
    #[arg(long, default_value = "target/bench-report.md")]
    report: PathBuf,
}

struct Topic {
    name: &'static str,
    terms: [&'static str; 4],
    query: &'static str,
}

const TOPICS: &[Topic] = &[
    Topic {
        name: "authentication",
        terms: ["login", "session", "credential", "token"],
        query: "verify a person's sign-in identity",
    },
    Topic {
        name: "encryption",
        terms: ["cipher", "secret", "key", "rotation"],
        query: "protect stored data with cryptographic material",
    },
    Topic {
        name: "database",
        terms: ["sql", "query", "connection", "transaction"],
        query: "store records in a relational system",
    },
    Topic {
        name: "network",
        terms: ["socket", "packet", "latency", "throughput"],
        query: "move bytes between machines quickly",
    },
    Topic {
        name: "cache",
        terms: ["memoize", "eviction", "ttl", "warm"],
        query: "reuse computed results to avoid repeated effort",
    },
    Topic {
        name: "scheduler",
        terms: ["cron", "interval", "timer", "queue"],
        query: "run jobs at fixed times",
    },
    Topic {
        name: "search",
        terms: ["index", "token", "rank", "passage"],
        query: "find relevant text in a corpus",
    },
    Topic {
        name: "parser",
        terms: ["grammar", "syntax", "lexer", "ast"],
        query: "understand program structure from source text",
    },
    Topic {
        name: "logging",
        terms: ["trace", "span", "event", "level"],
        query: "record what happened for later inspection",
    },
    Topic {
        name: "metrics",
        terms: ["counter", "gauge", "histogram", "sample"],
        query: "measure how a system behaves over time",
    },
    Topic {
        name: "storage",
        terms: ["disk", "block", "sector", "write"],
        query: "persist bytes on physical media",
    },
    Topic {
        name: "compression",
        terms: ["gzip", "deflate", "ratio", "stream"],
        query: "shrink data before sending it",
    },
    Topic {
        name: "concurrency",
        terms: ["thread", "mutex", "atomic", "lock"],
        query: "coordinate work across parallel execution",
    },
    Topic {
        name: "serialization",
        terms: ["json", "encode", "decode", "schema"],
        query: "convert objects to a wire format",
    },
    Topic {
        name: "routing",
        terms: ["path", "handler", "route", "request"],
        query: "direct incoming calls to the right function",
    },
    Topic {
        name: "validation",
        terms: ["check", "rule", "invalid", "constraint"],
        query: "reject malformed input early",
    },
    Topic {
        name: "pagination",
        terms: ["page", "offset", "cursor", "limit"],
        query: "return large result sets in small pieces",
    },
    Topic {
        name: "retry",
        terms: ["backoff", "attempt", "failure", "jitter"],
        query: "try an operation again after it fails",
    },
    Topic {
        name: "replication",
        terms: ["replica", "leader", "follower", "sync"],
        query: "copy data across multiple machines",
    },
    Topic {
        name: "compaction",
        terms: ["merge", "segment", "tombstone", "rewrite"],
        query: "combine small files into fewer larger ones",
    },
];

struct GeneratedFile {
    path: String,
    topic: usize,
    identifiers: Vec<String>,
    is_code: bool,
}

struct Corpus {
    files: Vec<GeneratedFile>,
    source_bytes: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum QueryKind {
    Identifier,
    NaturalLanguage,
}

struct EvalQuery {
    text: String,
    kind: QueryKind,
    relevant: HashSet<String>,
}

#[derive(Default, Clone, Copy)]
struct Metrics {
    recall: f64,
    mrr: f64,
    count: usize,
}

impl Metrics {
    fn add(&mut self, recall: f64, mrr: f64) {
        self.recall += recall;
        self.mrr += mrr;
        self.count += 1;
    }

    fn averages(&self) -> (f64, f64) {
        if self.count == 0 {
            (0.0, 0.0)
        } else {
            (
                self.recall / self.count as f64,
                self.mrr / self.count as f64,
            )
        }
    }
}

struct EvalResult {
    all: Metrics,
    identifier: Metrics,
    natural: Metrics,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let target_chunks = args.chunks.max(20);
    let workdir = std::env::temp_dir().join(format!(
        "sift-bench-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0)
    ));
    fs::create_dir_all(&workdir)?;

    eprintln!("Generating corpus in {}...", workdir.display());
    let corpus = generate_corpus(&workdir, target_chunks)?;

    let config = Config::init(&workdir)?;
    let mut storage = Storage::open(&config.db_path)?;

    let embedder: Box<dyn Embedder> = match args.embedder.as_str() {
        "onnx" => Box::new(OnnxEmbedder::load(&EmbedderConfig::default())?),
        "mock" => Box::new(MockEmbedder::new(384)),
        other => {
            return Err(Error::Config(format!(
                "unknown embedder {other:?}; use `onnx` or `mock`"
            )));
        }
    };
    let vectors = VectorIndex::open(config.vector_path(), embedder.dimensions())?;

    let mut index_options = IndexOptions::new(&config.root);
    index_options.batch_size = 64;
    index_options.micro_batch_size = 32;

    eprintln!("Cold indexing...");
    let (cold, cold_elapsed) = timed_index(
        &mut storage,
        &config,
        &index_options,
        embedder.as_ref(),
        &vectors,
    )?;

    eprintln!("Incremental indexing...");
    let modified = modify_subset(&config.root, &corpus)?;
    let (incremental, incremental_elapsed) = timed_index(
        &mut storage,
        &config,
        &index_options,
        embedder.as_ref(),
        &vectors,
    )?;

    eprintln!("No-op re-index...");
    let (noop, noop_elapsed) = timed_index(
        &mut storage,
        &config,
        &index_options,
        embedder.as_ref(),
        &vectors,
    )?;

    let queries = build_eval(&corpus);
    let searcher = Searcher::new(
        &storage,
        &config.db_path,
        Some(&vectors),
        Some(embedder.as_ref()),
    );

    eprintln!("Measuring retrieval quality...");
    let bm25_eval = evaluate(&searcher, &queries, SearchMode::Bm25)?;
    let vector_eval = evaluate(&searcher, &queries, SearchMode::Vector)?;
    let hybrid_eval = evaluate(&searcher, &queries, SearchMode::Hybrid)?;

    eprintln!("Measuring query latency...");
    let bm25_latency = measure_latency(&searcher, &queries, SearchMode::Bm25);
    let vector_latency = measure_latency(&searcher, &queries, SearchMode::Vector);
    let hybrid_latency = measure_latency(&searcher, &queries, SearchMode::Hybrid);

    let peak_rss = peak_rss_bytes();
    let index_bytes = dir_size(&config.sift_dir);
    let machine = machine_info();
    let embedder_label = match args.embedder.as_str() {
        "onnx" => "onnx (BGESmallENV15Q, quantized)".to_string(),
        _ => "mock (384-dim deterministic; retrieval quality is not meaningful)".to_string(),
    };

    let markdown = build_report(
        &machine,
        &embedder_label,
        &corpus,
        &cold,
        cold_elapsed,
        &incremental,
        incremental_elapsed,
        modified,
        &noop,
        noop_elapsed,
        &bm25_eval,
        &vector_eval,
        &hybrid_eval,
        bm25_latency,
        vector_latency,
        hybrid_latency,
        peak_rss,
        index_bytes,
        target_chunks,
    );

    if let Some(parent) = args.report.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&args.report, &markdown)?;
    println!("{markdown}");
    eprintln!("Report written to {}", args.report.display());

    if !args.keep {
        let _ = fs::remove_dir_all(&workdir);
    } else {
        eprintln!("Kept corpus at {}", workdir.display());
    }

    Ok(())
}

fn generate_corpus(root: &Path, target_chunks: usize) -> Result<Corpus> {
    let file_count = (target_chunks / 10).max(2);
    let mut files = Vec::with_capacity(file_count);
    let mut source_bytes = 0u64;

    for file_index in 0..file_count {
        let topic_index = file_index % TOPICS.len();
        let topic = &TOPICS[topic_index];
        let is_code = file_index % 3 != 0;
        let relative = if is_code {
            format!("src/gen_{file_index}.rs")
        } else {
            format!("docs/gen_{file_index}.md")
        };
        let path = root.join(&relative);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }

        let mut content = String::new();
        let mut identifiers = Vec::with_capacity(10);

        for slot in 0..10 {
            let a = topic.terms[slot % 4];
            let b = topic.terms[(slot + 1) % 4];
            let c = topic.terms[(slot + 2) % 4];
            let identifier = format!("id{file_index:06x}{slot:04x}");

            if is_code {
                let name = format!("handle_{}_{}_{}", topic.name, file_index, slot);
                writeln!(content, "pub fn {name}() {{").unwrap();
                writeln!(content, "    let value = \"{a} {b} {c}\";").unwrap();
                writeln!(content, "    // {} {identifier}", topic.name).unwrap();
                writeln!(content, "}}").unwrap();
            } else {
                writeln!(content, "## {} section {slot}", topic.name).unwrap();
                writeln!(content).unwrap();
                writeln!(content, "{a} {b} {c} {identifier}.").unwrap();
                writeln!(content).unwrap();
            }

            identifiers.push(identifier);
        }

        fs::write(&path, &content)?;
        source_bytes += content.len() as u64;
        files.push(GeneratedFile {
            path: relative,
            topic: topic_index,
            identifiers,
            is_code,
        });
    }

    Ok(Corpus {
        files,
        source_bytes,
    })
}

fn modify_subset(root: &Path, corpus: &Corpus) -> Result<usize> {
    let count = (corpus.files.len() / 100).max(10).min(corpus.files.len());

    for (index, file) in corpus.files.iter().take(count).enumerate() {
        let path = root.join(&file.path);
        let mut content = fs::read_to_string(&path)?;
        if file.is_code {
            content = content.replacen("{\n", &format!("{{\n    // bench update {index}\n"), 1);
        } else {
            content.push_str(&format!("\nBench update {index}.\n"));
        }
        fs::write(path, content)?;
    }

    Ok(count)
}

fn timed_index(
    storage: &mut Storage,
    config: &Config,
    options: &IndexOptions,
    embedder: &dyn Embedder,
    vectors: &VectorIndex,
) -> Result<(IndexReport, Duration)> {
    let started = Instant::now();
    let report = indexer::index_with_embeddings(storage, &config.root, options, embedder, vectors)?;
    Ok((report, started.elapsed()))
}

fn build_eval(corpus: &Corpus) -> Vec<EvalQuery> {
    let mut queries = Vec::with_capacity(30);
    let file_count = corpus.files.len();

    for step in 0..15 {
        let file_index = (step * file_count / 15).min(file_count - 1);
        let file = &corpus.files[file_index];
        let slot = step % 10;
        let identifier = file.identifiers[slot].clone();
        queries.push(EvalQuery {
            text: identifier,
            kind: QueryKind::Identifier,
            relevant: HashSet::from([file.path.clone()]),
        });
    }

    for topic_index in 0..15 {
        let topic_index = topic_index % TOPICS.len();
        let topic = &TOPICS[topic_index];
        let relevant: HashSet<String> = corpus
            .files
            .iter()
            .filter(|file| file.topic == topic_index)
            .map(|file| file.path.clone())
            .collect();
        queries.push(EvalQuery {
            text: topic.query.to_string(),
            kind: QueryKind::NaturalLanguage,
            relevant,
        });
    }

    queries
}

fn evaluate(
    searcher: &Searcher<'_>,
    queries: &[EvalQuery],
    mode: SearchMode,
) -> Result<EvalResult> {
    let options = SearchOptions {
        mode,
        limit: 10,
        ..SearchOptions::default()
    };
    let mut result = EvalResult {
        all: Metrics::default(),
        identifier: Metrics::default(),
        natural: Metrics::default(),
    };

    for query in queries {
        let response = searcher.search(&query.text, &options)?;
        let rank = response
            .results
            .iter()
            .position(|result| query.relevant.contains(&result.path))
            .map(|position| position + 1);
        let recall = if rank.is_some() { 1.0 } else { 0.0 };
        let mrr = rank.map(|rank| 1.0 / rank as f64).unwrap_or(0.0);

        result.all.add(recall, mrr);
        match query.kind {
            QueryKind::Identifier => result.identifier.add(recall, mrr),
            QueryKind::NaturalLanguage => result.natural.add(recall, mrr),
        }
    }

    Ok(result)
}

fn measure_latency(
    searcher: &Searcher<'_>,
    queries: &[EvalQuery],
    mode: SearchMode,
) -> (f64, f64, f64) {
    let options = SearchOptions {
        mode,
        limit: 10,
        ..SearchOptions::default()
    };

    for query in queries.iter().take(5) {
        let _ = searcher.search(&query.text, &options);
    }

    let mut samples = Vec::with_capacity(queries.len() * 5);
    for _ in 0..5 {
        for query in queries {
            let started = Instant::now();
            let _ = searcher.search(&query.text, &options).unwrap();
            samples.push(started.elapsed().as_secs_f64() * 1_000.0);
        }
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    (
        percentile(&samples, 0.50),
        percentile(&samples, 0.95),
        percentile(&samples, 0.99),
    )
}

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let index = (((sorted.len() - 1) as f64) * fraction).round() as usize;
    sorted[index.min(sorted.len() - 1)]
}

#[allow(clippy::too_many_arguments)]
fn build_report(
    machine: &str,
    embedder: &str,
    corpus: &Corpus,
    cold: &IndexReport,
    cold_elapsed: Duration,
    incremental: &IndexReport,
    incremental_elapsed: Duration,
    modified: usize,
    noop: &IndexReport,
    noop_elapsed: Duration,
    bm25_eval: &EvalResult,
    vector_eval: &EvalResult,
    hybrid_eval: &EvalResult,
    bm25_latency: (f64, f64, f64),
    vector_latency: (f64, f64, f64),
    hybrid_latency: (f64, f64, f64),
    peak_rss: u64,
    index_bytes: u64,
    target_chunks: usize,
) -> String {
    let mut out = String::new();
    let source_mib = corpus.source_bytes as f64 / (1024.0 * 1024.0);
    let index_mib = index_bytes as f64 / (1024.0 * 1024.0);
    let ratio = if corpus.source_bytes == 0 {
        0.0
    } else {
        index_bytes as f64 / corpus.source_bytes as f64
    };

    writeln!(out, "# sift benchmark report\n").unwrap();
    writeln!(out, "- machine: {machine}").unwrap();
    writeln!(
        out,
        "- corpus: {} files, {} chunks, {:.2} MiB source (target {target_chunks})",
        corpus.files.len(),
        cold.chunks_written,
        source_mib
    )
    .unwrap();
    writeln!(out, "- embedder: {embedder}\n").unwrap();

    writeln!(out, "## Indexing\n").unwrap();
    writeln!(
        out,
        "| phase | files | chunks | seconds | files/s | chunks/s |"
    )
    .unwrap();
    writeln!(out, "|---|---:|---:|---:|---:|---:|").unwrap();
    write_index_row(&mut out, "cold", cold, cold_elapsed);
    write_index_row(&mut out, "incremental", incremental, incremental_elapsed);
    write_index_row(&mut out, "no-op", noop, noop_elapsed);
    writeln!(out, "\nIncremental changed {modified} file(s).\n").unwrap();

    writeln!(out, "## Query latency\n").unwrap();
    writeln!(out, "| mode | p50 (ms) | p95 (ms) | p99 (ms) |").unwrap();
    writeln!(out, "|---|---:|---:|---:|").unwrap();
    write_latency_row(&mut out, "bm25", bm25_latency);
    write_latency_row(&mut out, "vector", vector_latency);
    write_latency_row(&mut out, "hybrid", hybrid_latency);
    writeln!(
        out,
        "\nLatency includes query embedding for vector and hybrid modes.\n"
    )
    .unwrap();

    writeln!(out, "## Retrieval quality\n").unwrap();
    writeln!(
        out,
        "| mode | Recall@10 | MRR@10 | Recall@10 (identifier) | MRR@10 (identifier) | Recall@10 (NL) | MRR@10 (NL) |"
    )
    .unwrap();
    writeln!(out, "|---|---:|---:|---:|---:|---:|---:|").unwrap();
    write_eval_row(&mut out, "bm25", bm25_eval);
    write_eval_row(&mut out, "vector", vector_eval);
    write_eval_row(&mut out, "hybrid", hybrid_eval);
    writeln!(
        out,
        "\n30 labeled queries: 15 exact identifiers and 15 natural-language paraphrases. Relevance is file-level; NL queries treat every file of the target topic as relevant.\n"
    )
    .unwrap();

    writeln!(out, "## Memory and disk\n").unwrap();
    writeln!(out, "| metric | value |").unwrap();
    writeln!(out, "|---|---:|").unwrap();
    writeln!(
        out,
        "| peak RSS | {:.1} MiB |",
        peak_rss as f64 / (1024.0 * 1024.0)
    )
    .unwrap();
    writeln!(out, "| index size | {index_mib:.2} MiB |").unwrap();
    writeln!(out, "| source size | {source_mib:.2} MiB |").unwrap();
    writeln!(out, "| index / source | {ratio:.2}x |").unwrap();

    writeln!(
        out,
        "\nReproduce with `cargo run --release --bin bench_eval -- --chunks {target_chunks}`."
    )
    .unwrap();

    out
}

fn write_index_row(out: &mut String, phase: &str, report: &IndexReport, elapsed: Duration) {
    let seconds = elapsed.as_secs_f64();
    let files_per_sec = if seconds > 0.0 {
        report.files_written as f64 / seconds
    } else {
        0.0
    };
    let chunks_per_sec = if seconds > 0.0 {
        report.chunks_written as f64 / seconds
    } else {
        0.0
    };
    writeln!(
        out,
        "| {phase} | {} | {} | {seconds:.2} | {files_per_sec:.1} | {chunks_per_sec:.1} |",
        report.files_written, report.chunks_written
    )
    .unwrap();
}

fn write_latency_row(out: &mut String, mode: &str, latency: (f64, f64, f64)) {
    writeln!(
        out,
        "| {mode} | {:.2} | {:.2} | {:.2} |",
        latency.0, latency.1, latency.2
    )
    .unwrap();
}

fn write_eval_row(out: &mut String, mode: &str, eval: &EvalResult) {
    let all = eval.all.averages();
    let identifier = eval.identifier.averages();
    let natural = eval.natural.averages();
    writeln!(
        out,
        "| {mode} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} |",
        all.0, all.1, identifier.0, identifier.1, natural.0, natural.1
    )
    .unwrap();
}

fn peak_rss_bytes() -> u64 {
    #[cfg(unix)]
    {
        let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
        let result = unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
        if result != 0 {
            return 0;
        }
        #[cfg(target_os = "macos")]
        {
            usage.ru_maxrss as u64
        }
        #[cfg(not(target_os = "macos"))]
        {
            (usage.ru_maxrss as u64) * 1024
        }
    }
    #[cfg(not(unix))]
    {
        0
    }
}

fn dir_size(path: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(path) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            total += dir_size(&path);
        } else if let Ok(metadata) = entry.metadata() {
            total += metadata.len();
        }
    }
    total
}

fn machine_info() -> String {
    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;
    let version = if cfg!(target_os = "macos") {
        command_output("sw_vers", &["-productVersion"])
    } else {
        None
    };
    let cpu = if cfg!(target_os = "macos") {
        command_output("sysctl", &["-n", "machdep.cpu.brand_string"])
    } else {
        linux_cpu_model()
    };
    let memory = total_memory_gb();

    let mut info = format!("{os} {arch}");
    if let Some(version) = version {
        info.push(' ');
        info.push_str(&version);
    }
    if let Some(cpu) = cpu.filter(|cpu| !cpu.is_empty()) {
        info.push_str(" | ");
        info.push_str(&cpu);
    }
    if let Some(memory) = memory {
        write!(info, " | {memory:.0} GiB").unwrap();
    }
    info
}

fn command_output(program: &str, args: &[&str]) -> Option<String> {
    let output = std::process::Command::new(program)
        .args(args)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

fn linux_cpu_model() -> Option<String> {
    let contents = fs::read_to_string("/proc/cpuinfo").ok()?;
    contents
        .lines()
        .find(|line| line.starts_with("model name"))
        .and_then(|line| line.split(':').nth(1))
        .map(|value| value.trim().to_string())
}

fn total_memory_gb() -> Option<f64> {
    if cfg!(target_os = "macos") {
        command_output("sysctl", &["-n", "hw.memsize"])?
            .parse::<f64>()
            .ok()
            .map(|bytes| bytes / (1024.0 * 1024.0 * 1024.0))
    } else {
        let contents = fs::read_to_string("/proc/meminfo").ok()?;
        let kib = contents
            .lines()
            .find(|line| line.starts_with("MemTotal"))
            .and_then(|line| line.split_whitespace().nth(1))?
            .parse::<f64>()
            .ok()?;
        Some(kib / (1024.0 * 1024.0))
    }
}
