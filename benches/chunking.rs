//! Criterion microbenchmarks for AST and Markdown chunking.

use std::hint::black_box;
use std::path::Path;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use sift::chunker::{ChunkOptions, chunk_file};

fn rust_source(functions: usize) -> String {
    (0..functions)
        .map(|index| {
            format!("pub fn generated_{index}(value: usize) -> usize {{\n    value + {index}\n}}\n")
        })
        .collect()
}

fn markdown_source(sections: usize) -> String {
    (0..sections)
        .map(|index| format!("# Section {index}\n\nbody text for section {index}\n"))
        .collect()
}

fn bench_chunking(c: &mut Criterion) {
    let options = ChunkOptions::default();
    let rust = rust_source(500);
    let markdown = markdown_source(500);

    let mut group = c.benchmark_group("chunking");
    group.sample_size(30);

    group.throughput(Throughput::Bytes(rust.len() as u64));
    group.bench_function("rust_500_functions", |bencher| {
        bencher.iter(|| {
            chunk_file(Path::new("bench.rs"), black_box(rust.as_bytes()), &options).unwrap()
        });
    });

    group.throughput(Throughput::Bytes(markdown.len() as u64));
    group.bench_function("markdown_500_sections", |bencher| {
        bencher.iter(|| {
            chunk_file(
                Path::new("bench.md"),
                black_box(markdown.as_bytes()),
                &options,
            )
            .unwrap()
        });
    });

    group.finish();
}

criterion_group!(benches, bench_chunking);
criterion_main!(benches);
