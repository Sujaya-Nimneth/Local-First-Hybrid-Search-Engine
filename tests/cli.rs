//! End-to-end smoke tests for the binary.

use std::fs;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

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
        .args(["scan", ".", "--no-embed"])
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
        .args(["index", ".", "--no-embed"])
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
        .args(["index", ".", "--no-embed"])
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

#[test]
fn offline_index_without_cached_model_fails_with_guidance() {
    let dir = tempfile::tempdir().unwrap();
    let model_dir = tempfile::tempdir().unwrap();

    let init = sift().current_dir(dir.path()).arg("init").output().unwrap();
    assert!(init.status.success());
    fs::write(dir.path().join("hello.txt"), "hello\n").unwrap();

    let output = sift()
        .current_dir(dir.path())
        .env("SIFT_MODEL_DIR", model_dir.path())
        .args(["index", ".", "--offline"])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("sift model download"),
        "unexpected error: {stderr}"
    );
}

fn setup_query_project() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();

    let init = sift().current_dir(dir.path()).arg("init").output().unwrap();
    assert!(init.status.success());

    fs::create_dir_all(dir.path().join("docs")).unwrap();
    fs::write(
        dir.path().join("hello.rs"),
        "pub fn hello_world() { println!(\"hello\"); }\n",
    )
    .unwrap();
    fs::write(
        dir.path().join("docs/guide.md"),
        "# Guide\n\nhello world and parse_config\n",
    )
    .unwrap();
    fs::write(dir.path().join("notes.txt"), "unrelated notes\n").unwrap();

    let index = sift()
        .current_dir(dir.path())
        .args(["index", ".", "--no-embed"])
        .output()
        .unwrap();
    assert!(
        index.status.success(),
        "index failed: {}",
        String::from_utf8_lossy(&index.stderr)
    );

    dir
}

#[test]
fn query_json_reports_results_ranks_and_timings() {
    let dir = setup_query_project();

    let output = sift()
        .current_dir(dir.path())
        .args([
            "query",
            "hello",
            "--mode",
            "bm25",
            "--json",
            "--explain",
            "--timing",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "query failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let value: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(value["mode"], "bm25");
    let results = value["results"].as_array().unwrap();
    assert!(!results.is_empty());
    assert!(results.iter().any(|result| result["path"] == "hello.rs"));
    assert!(results[0]["bm25_rank"].is_number());
    assert!(value["timings"]["total_ms"].is_number());
}

#[test]
fn query_shorthand_and_special_characters_work() {
    let dir = setup_query_project();

    let shorthand = sift()
        .current_dir(dir.path())
        .args(["hello", "--mode", "bm25"])
        .output()
        .unwrap();
    assert!(
        shorthand.status.success(),
        "shorthand failed: {}",
        String::from_utf8_lossy(&shorthand.stderr)
    );
    let stdout = String::from_utf8_lossy(&shorthand.stdout);
    assert!(stdout.contains("hello.rs"), "unexpected output: {stdout}");

    let special = sift()
        .current_dir(dir.path())
        .args(["query", "hello::world()", "--mode", "bm25", "--json"])
        .output()
        .unwrap();
    assert!(
        special.status.success(),
        "special-character query failed: {}",
        String::from_utf8_lossy(&special.stderr)
    );
    let value: serde_json::Value = serde_json::from_slice(&special.stdout).unwrap();
    assert!(!value["results"].as_array().unwrap().is_empty());
}

#[test]
fn query_filters_and_empty_queries_are_handled() {
    let dir = setup_query_project();

    let by_extension = sift()
        .current_dir(dir.path())
        .args(["query", "hello", "--mode", "bm25", "--json", "--ext", "md"])
        .output()
        .unwrap();
    assert!(by_extension.status.success());
    let value: serde_json::Value = serde_json::from_slice(&by_extension.stdout).unwrap();
    let results = value["results"].as_array().unwrap();
    assert!(!results.is_empty());
    assert!(
        results
            .iter()
            .all(|result| result["path"].as_str().unwrap().ends_with(".md"))
    );

    let by_path = sift()
        .current_dir(dir.path())
        .args([
            "query", "hello", "--mode", "bm25", "--json", "--path", "docs",
        ])
        .output()
        .unwrap();
    assert!(by_path.status.success());
    let value: serde_json::Value = serde_json::from_slice(&by_path.stdout).unwrap();
    let results = value["results"].as_array().unwrap();
    assert!(!results.is_empty());
    assert!(
        results
            .iter()
            .all(|result| result["path"].as_str().unwrap().starts_with("docs/"))
    );

    let empty = sift()
        .current_dir(dir.path())
        .args(["query", "", "--mode", "bm25", "--json"])
        .output()
        .unwrap();
    assert!(empty.status.success());
    let value: serde_json::Value = serde_json::from_slice(&empty.stdout).unwrap();
    assert!(value["results"].as_array().unwrap().is_empty());

    let missing = sift()
        .current_dir(dir.path())
        .args(["query"])
        .output()
        .unwrap();
    assert!(!missing.status.success());
    assert!(String::from_utf8_lossy(&missing.stderr).contains("query text is required"));
}

#[cfg(unix)]
#[test]
fn watch_lock_rejects_a_second_watcher_and_sigint_stops_gracefully() {
    let dir = tempfile::tempdir().unwrap();

    let init = sift().current_dir(dir.path()).arg("init").output().unwrap();
    assert!(init.status.success());
    fs::write(dir.path().join("hello.txt"), "hello\n").unwrap();

    let mut first = sift()
        .current_dir(dir.path())
        .args(["watch", ".", "--no-embed", "--debounce-ms", "50"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();

    let lock = dir.path().join(".sift/watch.lock");
    let deadline = Instant::now() + Duration::from_secs(15);
    while !lock.exists() {
        assert!(
            Instant::now() < deadline,
            "watcher did not create its lock file"
        );
        std::thread::sleep(Duration::from_millis(20));
    }

    let second = sift()
        .current_dir(dir.path())
        .args(["watch", ".", "--no-embed"])
        .output()
        .unwrap();
    assert!(!second.status.success());
    let stderr = String::from_utf8_lossy(&second.stderr);
    assert!(
        stderr.contains("another watcher"),
        "unexpected stderr: {stderr}"
    );

    let pid = first.id().to_string();
    let signal = Command::new("kill").args(["-INT", &pid]).status().unwrap();
    assert!(signal.success());

    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        if let Some(status) = first.try_wait().unwrap() {
            assert!(status.success(), "watcher exited with {status}");
            break;
        }
        assert!(
            Instant::now() < deadline,
            "watcher did not stop after SIGINT"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[test]
fn doctor_reports_missing_vectors_for_fts_only_index() {
    let dir = tempfile::tempdir().unwrap();

    let init = sift().current_dir(dir.path()).arg("init").output().unwrap();
    assert!(init.status.success());
    fs::write(dir.path().join("hello.txt"), "hello world\n").unwrap();

    let index = sift()
        .current_dir(dir.path())
        .args(["index", ".", "--no-embed"])
        .output()
        .unwrap();
    assert!(
        index.status.success(),
        "index failed: {}",
        String::from_utf8_lossy(&index.stderr)
    );

    let doctor = sift()
        .current_dir(dir.path())
        .arg("doctor")
        .output()
        .unwrap();
    assert!(
        doctor.status.success(),
        "doctor failed: {}",
        String::from_utf8_lossy(&doctor.stderr)
    );

    let stdout = String::from_utf8_lossy(&doctor.stdout);
    assert!(
        stdout.contains("sqlite chunks: 1"),
        "unexpected doctor output: {stdout}"
    );
    assert!(
        stdout.contains("INCONSISTENT (vector index missing)"),
        "unexpected doctor output: {stdout}"
    );
}
