//! End-to-end embedding and vector-index tests using the deterministic mock.

mod common;

use common::TestProject;
use sift::doctor;
use sift::embedder::{Embedder, MockEmbedder};
use sift::indexer::IndexOptions;
use sift::vector_index::VectorIndex;

fn setup() -> (TestProject, MockEmbedder) {
    let project = TestProject::new();
    project.write("src/lib.rs", "pub fn alpha() {}\npub fn beta() {}\n");
    project.write("guide.md", "# Guide\n\nInstall and scan.\n");
    (project, MockEmbedder::new(16))
}

#[test]
fn vectors_persist_and_reload_consistently() {
    let (mut project, embedder) = setup();
    let options = IndexOptions::new(project.root());
    let vectors = VectorIndex::open(project.vector_path(), embedder.dimensions()).unwrap();

    let report = project.index_embedded(&options, &embedder, &vectors);

    assert_eq!(report.vectors_written, report.chunks_written);
    assert_eq!(report.vectors_removed, 0);
    let check = doctor::check(project.storage(), &vectors).unwrap();
    assert!(check.consistent, "{check:?}");
    assert_eq!(check.vector_entries, report.chunks_written);
    drop(vectors);

    let reopened = VectorIndex::open(project.vector_path(), embedder.dimensions()).unwrap();
    let check = doctor::check(project.storage(), &reopened).unwrap();
    assert!(check.consistent, "{check:?}");
    assert_eq!(check.vector_entries, report.chunks_written);
}

#[test]
fn reindexing_writes_no_vectors() {
    let (mut project, embedder) = setup();
    let options = IndexOptions::new(project.root());
    let vectors = VectorIndex::open(project.vector_path(), embedder.dimensions()).unwrap();

    let first = project.index_embedded(&options, &embedder, &vectors);
    assert!(first.vectors_written > 0);

    let second = project.index_embedded(&options, &embedder, &vectors);

    assert_eq!(second.files_written, 0);
    assert_eq!(second.chunks_written, 0);
    assert_eq!(second.vectors_written, 0);
    assert_eq!(second.vectors_removed, 0);
    assert!(
        doctor::check(project.storage(), &vectors)
            .unwrap()
            .consistent
    );
}

#[test]
fn deletions_and_edits_remove_stale_vectors() {
    let (mut project, embedder) = setup();
    let options = IndexOptions::new(project.root());
    let vectors = VectorIndex::open(project.vector_path(), embedder.dimensions()).unwrap();
    project.index_embedded(&options, &embedder, &vectors);

    let old_ids = project
        .storage()
        .chunk_ids_for_paths(&["src/lib.rs".to_string()])
        .unwrap()
        .remove("src/lib.rs")
        .unwrap_or_default();
    assert!(!old_ids.is_empty());

    project.write("src/lib.rs", "pub fn gamma() {}\n");
    let report = project.index_embedded(&options, &embedder, &vectors);

    assert!(report.vectors_removed >= old_ids.len());
    for chunk_id in &old_ids {
        assert!(!vectors.contains(*chunk_id), "stale vector {chunk_id}");
    }
    assert!(
        doctor::check(project.storage(), &vectors)
            .unwrap()
            .consistent
    );

    let guide_ids = project
        .storage()
        .chunk_ids_for_paths(&["guide.md".to_string()])
        .unwrap()
        .remove("guide.md")
        .unwrap_or_default();
    assert!(!guide_ids.is_empty());

    project.remove("guide.md");
    let report = project.index_embedded(&options, &embedder, &vectors);

    assert!(report.vectors_removed >= guide_ids.len());
    for chunk_id in &guide_ids {
        assert!(!vectors.contains(*chunk_id), "stale vector {chunk_id}");
    }
    assert!(
        doctor::check(project.storage(), &vectors)
            .unwrap()
            .consistent
    );
}

#[test]
fn interrupted_save_leaves_the_previous_index_intact() {
    let (mut project, embedder) = setup();
    let options = IndexOptions::new(project.root());

    {
        let vectors = VectorIndex::open(project.vector_path(), embedder.dimensions()).unwrap();
        project.index_embedded(&options, &embedder, &vectors);
    }

    // Simulate a crash midway through a later save.
    let temp = project.vector_path().with_file_name("vectors.usearch.tmp");
    std::fs::write(&temp, b"partial garbage").unwrap();

    let vectors = VectorIndex::open(project.vector_path(), embedder.dimensions()).unwrap();

    assert!(
        doctor::check(project.storage(), &vectors)
            .unwrap()
            .consistent
    );

    vectors.save_atomic().unwrap();
    assert!(
        !temp.exists(),
        "the next atomic save replaces the temp file"
    );
}

#[test]
fn doctor_repair_restores_missing_vectors() {
    let (mut project, embedder) = setup();
    let options = IndexOptions::new(project.root());
    let vectors = VectorIndex::open(project.vector_path(), embedder.dimensions()).unwrap();
    project.index_embedded(&options, &embedder, &vectors);

    let first = project.storage().all_chunk_ids().unwrap()[0];
    vectors.remove(first).unwrap();
    vectors.save_atomic().unwrap();

    let drift = doctor::check(project.storage(), &vectors).unwrap();
    assert!(!drift.consistent);
    assert_eq!(drift.missing, vec![first as u64]);
    drop(vectors);

    let written = doctor::rebuild(project.storage(), &embedder, &project.vector_path(), 4).unwrap();
    assert_eq!(written, project.storage().stats().unwrap().chunks as usize);

    let repaired = VectorIndex::open(project.vector_path(), embedder.dimensions()).unwrap();
    let check = doctor::check(project.storage(), &repaired).unwrap();
    assert!(check.consistent, "{check:?}");
}
