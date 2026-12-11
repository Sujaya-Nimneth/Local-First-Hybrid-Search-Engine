//! Incremental diffing across add, edit, rename, and delete.

mod common;

use common::TestProject;
use sift::scanner::{DiscoveredFile, ScanOptions};

fn paths(files: &[DiscoveredFile]) -> Vec<String> {
    files.iter().map(|file| file.path.clone()).collect()
}

#[test]
fn add_edit_rename_and_delete_are_detected_exactly() {
    let mut project = TestProject::new();
    project.write("src/lib.rs", "pub fn alpha() {}\n");
    project.write("README.md", "# Project\n");

    // Initial scan: both files are new.
    let diff = project.scan_and_apply();
    assert_eq!(paths(&diff.added), vec!["README.md", "src/lib.rs"]);
    assert!(diff.modified.is_empty());
    assert!(diff.unchanged.is_empty());
    assert!(diff.deleted.is_empty());
    assert_eq!(project.index_paths(), vec!["README.md", "src/lib.rs"]);

    // A second scan is a no-op.
    let diff = project.scan();
    assert!(diff.added.is_empty());
    assert!(diff.modified.is_empty());
    assert_eq!(paths(&diff.unchanged), vec!["README.md", "src/lib.rs"]);
    assert!(diff.deleted.is_empty());

    // Editing a file reports exactly one modification.
    project.write("src/lib.rs", "pub fn beta() {}\n");
    let diff = project.scan_and_apply();
    assert!(diff.added.is_empty());
    assert_eq!(paths(&diff.modified), vec!["src/lib.rs"]);
    assert_eq!(paths(&diff.unchanged), vec!["README.md"]);
    assert!(diff.deleted.is_empty());

    // Chunks are replaced, not appended.
    let stats = project.storage().stats().unwrap();
    assert_eq!(stats.files, 2);
    assert!(project.search("alpha").is_empty());
    assert_eq!(project.search("beta"), vec!["src/lib.rs"]);

    // Renaming content is an add plus a delete in a content-addressed index.
    project.rename("src/lib.rs", "src/renamed.rs");
    let diff = project.scan_and_apply();
    assert_eq!(paths(&diff.added), vec!["src/renamed.rs"]);
    assert_eq!(diff.deleted, vec!["src/lib.rs"]);
    assert!(diff.modified.is_empty());
    assert_eq!(project.index_paths(), vec!["README.md", "src/renamed.rs"]);
    assert_eq!(project.search("beta"), vec!["src/renamed.rs"]);

    // Deleting removes both the file row and its FTS rows.
    project.remove("README.md");
    let diff = project.scan_and_apply();
    assert!(diff.added.is_empty());
    assert!(diff.modified.is_empty());
    assert_eq!(diff.deleted, vec!["README.md"]);
    assert_eq!(project.index_paths(), vec!["src/renamed.rs"]);
    assert!(project.search("Project").is_empty());
}

#[test]
fn skips_binary_hidden_gitignored_and_excluded_files() {
    let project = TestProject::new();
    project.write(".gitignore", "ignored.txt\n");
    project.write("kept.txt", "keep me\n");
    project.write("ignored.txt", "ignore me\n");
    project.write(".hidden.txt", "hidden\n");
    project.write("debug.log", "log line\n");
    project.write("image.bin", [0u8, 1, 2, 3]);

    let diff = project.scan_with_excludes(&["*.log"]);

    assert_eq!(paths(&diff.added), vec!["kept.txt"]);
    assert_eq!(diff.skipped_binary, vec!["image.bin"]);
    assert!(diff.added.iter().all(|file| file.path != "ignored.txt"));
    assert!(diff.added.iter().all(|file| file.path != ".hidden.txt"));
    assert!(diff.added.iter().all(|file| file.path != "debug.log"));
}

#[test]
fn excluded_files_are_not_deleted_from_the_index() {
    let mut project = TestProject::new();
    project.write("keep.txt", "keep\n");
    project.write("skip.log", "skip\n");
    project.scan_and_apply();
    assert_eq!(project.index_paths(), vec!["keep.txt", "skip.log"]);

    let diff = project.scan_with_excludes(&["*.log"]);

    assert!(diff.deleted.is_empty());
    assert_eq!(paths(&diff.unchanged), vec!["keep.txt"]);
    assert_eq!(project.index_paths(), vec!["keep.txt", "skip.log"]);
}

#[test]
fn subdirectory_scan_only_deletes_within_that_subtree() {
    let mut project = TestProject::new();
    project.write("src/a.rs", "fn a() {}\n");
    project.write("docs/b.md", "# B\n");
    project.scan_and_apply();

    project.remove("src/a.rs");
    let index = project.storage().load_index().unwrap();
    let options = ScanOptions::new(project.root());
    let diff = sift::scanner::scan(&project.root().join("src"), &options, &index).unwrap();

    assert_eq!(diff.deleted, vec!["src/a.rs"]);
    assert!(diff.added.is_empty());
    assert!(project.index_paths().contains(&"docs/b.md".to_string()));
}
