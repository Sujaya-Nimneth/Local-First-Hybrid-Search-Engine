fn main() {
    if let Err(err) = sift::cli::run() {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}
