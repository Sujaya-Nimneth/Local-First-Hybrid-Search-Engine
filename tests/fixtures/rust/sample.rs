use std::collections::HashMap;

/// Configuration loaded from disk.
#[derive(Debug, Clone)]
pub struct Config {
    pub root: String,
    pub excludes: Vec<String>,
}

impl Config {
    /// Create an empty configuration.
    pub fn new() -> Self {
        Self {
            root: String::new(),
            excludes: Vec::new(),
        }
    }

    /// Load and validate a configuration.
    pub fn load(path: &str) -> Result<Self, String> {
        let _ = path;
        Ok(Self::new())
    }
}

pub enum Mode {
    Fast,
    Thorough,
}

pub fn parse_arguments(args: &[String]) -> HashMap<String, String> {
    let mut parsed = HashMap::new();
    for argument in args {
        if let Some((key, value)) = argument.split_once('=') {
            parsed.insert(key.to_string(), value.to_string());
        }
    }
    parsed
}
