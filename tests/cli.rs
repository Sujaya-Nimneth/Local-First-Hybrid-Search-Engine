//! End-to-end smoke tests for the binary.

use std::fs;
use std::process::Command;

fn sift() -> Command {
    Command::new(env!("CARGO_BIN_EXE_sift"))
}

#[test]
fn init_scan_and_status_work_end_to_end() {
    let dir = tempfile::tempdir().unwrap();

    let init = sift().current_dir(dir.path()).arg("init").output().unwrap();
    assert!(
        init.status.success(),
        "init failed: {}",
        String::from_utf8_lossy(&init.stderr)
    );
    assert!(dir.path().join(".sift/index.db").is_file());

    fs::write(dir.path().join("hello.txt"), "hello sift\n").unwrap();

    let scan = sift()
        .current_dir(dir.path())
        .args(["scan", "."])
        .output()
        .unwrap();
    assert!(
        scan.status.success(),
        "scan failed: {}",
        String::from_utf8_lossy(&scan.stderr)
    );
    let scan_stdout = String::from_utf8_lossy(&scan.stdout);
    assert!(
        scan_stdout.contains("added:     1"),
        "unexpected scan output: {scan_stdout}"
    );
    assert!(
        scan_stdout.contains("Indexed 1 file(s)"),
        "unexpected scan output: {scan_stdout}"
    );

    let status = sift()
        .current_dir(dir.path())
        .arg("status")
        .output()
        .unwrap();
    assert!(
        status.status.success(),
        "status failed: {}",
        String::from_utf8_lossy(&status.stderr)
    );
    let status_stdout = String::from_utf8_lossy(&status.stdout);
    assert!(
        status_stdout.contains("files:        1"),
        "unexpected status output: {status_stdout}"
    );
    assert!(
        status_stdout.contains("chunks:       1"),
        "unexpected status output: {status_stdout}"
    );
}

#[test]
fn index_reports_structured_pdf_warnings_and_is_idempotent() {
    let dir = tempfile::tempdir().unwrap();

    let init = sift().current_dir(dir.path()).arg("init").output().unwrap();
    assert!(init.status.success());

    fs::write(dir.path().join("good.md"), "# Good\n\nsearchable\n").unwrap();
    fs::write(dir.path().join("broken.pdf"), b"%PDF-1.4\nbroken").unwrap();

    let first = sift()
        .current_dir(dir.path())
        .args(["index", "."])
        .output()
        .unwrap();
    assert!(
        first.status.success(),
        "index failed: {}",
        String::from_utf8_lossy(&first.stderr)
    );
    let stdout = String::from_utf8_lossy(&first.stdout);
    assert!(
        stdout.contains("skipped:   1"),
        "unexpected stdout: {stdout}"
    );
    let stderr = String::from_utf8_lossy(&first.stderr);
    assert!(
        stderr.contains("\"event\":\"skipped_file\""),
        "unexpected stderr: {stderr}"
    );
    assert!(
        stderr.contains("\"kind\":\"pdf\""),
        "unexpected stderr: {stderr}"
    );

    let second = sift()
        .current_dir(dir.path())
        .args(["index", "."])
        .output()
        .unwrap();
    assert!(second.status.success());
    let stdout = String::from_utf8_lossy(&second.stdout);
    assert!(
        stdout.contains("skipped:   0"),
        "unexpected stdout: {stdout}"
    );
    assert!(
        stdout.contains("Indexed 0 file(s)"),
        "unexpected stdout: {stdout}"
    );
}

#[test]
fn status_without_init_fails_with_guidance() {
    let dir = tempfile::tempdir().unwrap();

    let status = sift()
        .current_dir(dir.path())
        .arg("status")
        .output()
        .unwrap();

    assert!(!status.status.success());
    let stderr = String::from_utf8_lossy(&status.stderr);
    assert!(
        stderr.contains("run `sift init` first"),
        "unexpected error: {stderr}"
    );
}
