//! What the extension may export: the binding's methods are the host's allowlist
//! (`areneon_loop::host::EXPORTS`) and nothing else, it names no engine log, channel or candidate text, and the pure
//! core never touches Python. Each scan has a negative control.

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

use areneon_loop::host::EXPORTS;

fn source(name: &str) -> String {
    fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("src")
            .join(name),
    )
    .expect("a source file")
}

/// The code of a source: everything before a `//`, line by line.
fn code(text: &str) -> String {
    text.lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n")
}

/// The methods of the `#[pymethods]` block: functions indented one level.
fn methods(text: &str) -> BTreeSet<String> {
    code(text)
        .lines()
        .filter_map(|l| {
            let rest = l.strip_prefix("    ")?;
            let rest = rest.strip_prefix("pub ").unwrap_or(rest);
            let rest = rest.strip_prefix("fn ")?;
            Some(rest.split(['(', '<']).next()?.to_owned())
        })
        .collect()
}

#[test]
fn the_binding_exports_exactly_the_hosts_allowlist() {
    let want: BTreeSet<String> = EXPORTS.iter().map(|s| (*s).to_owned()).collect();
    assert_eq!(methods(&source("python.rs")), want);
}

/// A block of method signatures, one per name.
fn listing<'a>(names: impl Iterator<Item = &'a str>) -> String {
    let mut out = String::new();
    for name in names {
        out.push_str("    fn ");
        out.push_str(name);
        out.push_str("(&self) {}\n");
    }
    out
}

#[test]
fn the_method_scan_flags_an_extra_and_a_missing_method() {
    let want: BTreeSet<String> = EXPORTS.iter().map(|s| (*s).to_owned()).collect();
    let mut text = listing(EXPORTS.iter().copied());
    assert_eq!(methods(&text), want);
    text.push_str("    pub fn channel(&self) {}\n");
    assert_ne!(methods(&text), want);
    let fewer = listing(EXPORTS.iter().skip(1).copied());
    assert_ne!(methods(&fewer), want);
}

/// Names the binding may not use: the engine's logs and viewers, a seat's channel and the candidate text.
const FORBIDDEN: [&str; 7] = [
    "Viewer",
    "LogEntry",
    "omniscient",
    ".channel(",
    ".lines",
    "Candidate",
    "request_hashes",
];

fn forbidden_uses(text: &str) -> Vec<&'static str> {
    let code = code(text);
    FORBIDDEN
        .iter()
        .copied()
        .filter(|t| code.to_lowercase().contains(&t.to_lowercase()))
        .collect()
}

#[test]
fn the_binding_names_no_log_channel_or_candidate_text() {
    assert_eq!(forbidden_uses(&source("python.rs")), Vec::<&str>::new());
}

#[test]
fn the_forbidden_name_scan_flags_a_plant() {
    assert_eq!(
        forbidden_uses("let c = host.engine.channel(0, seat);"),
        vec![".channel("]
    );
    assert!(forbidden_uses("// the channel stays in the engine").is_empty());
}

#[test]
fn the_core_is_free_of_python() {
    assert!(!code(&source("core.rs")).contains("pyo3"));
    assert!(!code(&source("lib.rs")).contains("pyo3"));
}

/// What the worker may not name: the engine's logs and viewers, a seat's channel, the engine's candidate type (the
/// candidate text) and a game's request hashes. A row's candidate *count* (`row.candidates`) is not text.
const WORKER_FORBIDDEN: [&str; 7] = [
    "Viewer",
    "LogEntry",
    "omniscient",
    ".channel(",
    ".lines",
    "engine::Candidate",
    "request_hashes",
];

fn worker_forbidden_uses(text: &str) -> Vec<&'static str> {
    let code = code(text).to_lowercase();
    WORKER_FORBIDDEN
        .iter()
        .copied()
        .filter(|t| code.contains(&t.to_lowercase()))
        .collect()
}

#[test]
fn the_worker_is_free_of_python_and_names_no_log_channel_or_candidate_text() {
    for name in [
        "worker/mod.rs",
        "worker/request.rs",
        "worker/policy.rs",
        "worker/driver.rs",
        "worker/events.rs",
        "worker/ring.rs",
        "worker/ring_layout.rs",
        "worker/ring_sys.rs",
    ] {
        let text = source(name);
        assert!(!code(&text).to_lowercase().contains("pyo3"), "{name}");
        // the unit tests below the `#[cfg(test)]` line may build records; the worker proper may not name these
        let proper = text.split("#[cfg(test)]").next().unwrap_or("");
        assert_eq!(worker_forbidden_uses(proper), Vec::<&str>::new(), "{name}");
    }
}

#[test]
fn the_worker_scan_flags_a_plant_and_passes_a_candidate_count() {
    assert_eq!(
        worker_forbidden_uses("use areneon_loop::engine::Candidate;"),
        vec!["engine::Candidate"]
    );
    assert_eq!(
        worker_forbidden_uses("let c = engine.channel(slot, seat);"),
        vec![".channel("]
    );
    assert!(
        worker_forbidden_uses("let n = row.candidates; // candidate text stays in the engine")
            .is_empty()
    );
}

/// Whether a source has `unsafe` code: the word as a token, outside comments and strings of one line.
fn has_unsafe(text: &str) -> bool {
    code(text)
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .any(|word| word == "unsafe")
}

#[test]
fn unsafe_code_is_confined_to_the_ring_sys_module() {
    for name in [
        "worker/mod.rs",
        "worker/request.rs",
        "worker/policy.rs",
        "worker/driver.rs",
        "worker/events.rs",
        "worker/ring.rs",
        "worker/ring_layout.rs",
    ] {
        assert!(!has_unsafe(&source(name)), "{name}");
    }
    assert!(has_unsafe(&source("worker/ring_sys.rs")));
    assert!(has_unsafe("let x = unsafe { f() };"));
    assert!(!has_unsafe("let unsafe_count = 1; // unsafe"));
}
