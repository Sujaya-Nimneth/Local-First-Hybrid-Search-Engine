//! Real ONNX model integration test. Ignored by default because it downloads
//! the quantized model on first run.

mod common;

use common::TestProject;
use sift::embedder::{Embedder, EmbedderConfig, OnnxEmbedder};
use sift::indexer::IndexOptions;
use sift::vector_index::VectorIndex;

#[test]
#[ignore = "downloads and runs the quantized ONNX model"]
fn real_model_embeds_and_ranks_chunks() {
    let mut project = TestProject::new();
    project.write("hello.md", "# Hello\n\nhello world greetings\n");
    project.write(
        "physics.md",
        "# Physics\n\nquantum mechanics and elementary particles\n",
    );

    let embedder = OnnxEmbedder::load(&EmbedderConfig::default()).expect("load model");
    let options = IndexOptions::new(project.root());
    let vectors = VectorIndex::open(project.vector_path(), embedder.dimensions()).unwrap();

    let report = project.index_embedded(&options, &embedder, &vectors);
    assert!(report.vectors_written > 0);

    let query = embedder.embed_query("hello world").unwrap();
    let hits = vectors.search(&query, 5).unwrap();
    assert!(!hits.is_empty(), "expected at least one vector hit");

    let path = project
        .storage()
        .chunk_path(hits[0].chunk_id)
        .unwrap()
        .expect("top hit should map to a file");
    assert_eq!(path, "hello.md");
}
