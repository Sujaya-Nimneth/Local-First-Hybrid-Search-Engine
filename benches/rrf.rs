//! Criterion microbenchmark for Reciprocal Rank Fusion.

use std::hint::black_box;

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use sift::search::rrf::{Candidate, FusionOptions, fuse};

fn candidates(count: usize, prefix: &str) -> Vec<Candidate> {
    (0..count)
        .map(|index| Candidate {
            chunk_id: index as i64,
            path: format!("{prefix}/file_{index}.rs"),
            start_line: 1,
            end_line: 10,
            symbol_name: Some(format!("symbol_{index}")),
            content: format!("content {index}"),
            score: index as f32,
        })
        .collect()
}

fn bench_rrf(c: &mut Criterion) {
    let bm25 = candidates(100, "bm25");
    let vector = candidates(100, "vector");
    let options = FusionOptions {
        k: 60.0,
        bm25_weight: 1.0,
        vector_weight: 1.0,
        explain: true,
        limit: 50,
    };

    let mut group = c.benchmark_group("rrf");
    group.bench_function("fuse_100_bm25_100_vector", |bencher| {
        bencher.iter_batched(
            || (bm25.clone(), vector.clone()),
            |(bm25, vector)| fuse(black_box(bm25), black_box(vector), black_box(&options)),
            BatchSize::SmallInput,
        );
    });
    group.finish();
}

criterion_group!(benches, bench_rrf);
criterion_main!(benches);
