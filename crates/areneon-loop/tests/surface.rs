//! What the loop crate must not do and may export (ADR-032 section 5 items 1 and 2, ADR-033 section 2):
//! no omniscient log is ever requested, only `seat_log` touches the validator's stream, the host's public
//! methods are the documented allowlist, and the dependency graph keeps the observation crates away from the
//! engine and the loop away from CUDA, torch and the network. Each scan has a negative control.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use areneon_loop::host::EXPORTS;
use serde_json::{Value, json};

fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// The crate's sources, `(file name, text)`.
fn sources() -> Vec<(String, String)> {
    let mut out = Vec::new();
    for entry in fs::read_dir(crate_dir().join("src")).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|e| e == "rs") {
            out.push((
                path.file_name().unwrap().to_string_lossy().into_owned(),
                fs::read_to_string(&path).unwrap(),
            ));
        }
    }
    out.sort();
    out
}

/// The code of a source: everything before a `//`, line by line.
fn code(text: &str) -> String {
    text.lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Names a source may not use: the engine's per-viewer log, its omniscient view and its split entries.
const OMNISCIENT: [&str; 6] = [
    "omniscient",
    "log_for",
    "log_lines",
    "LogEntry",
    "Viewer",
    ".render(",
];

fn omniscient_uses(files: &[(String, String)]) -> Vec<String> {
    let mut out = Vec::new();
    for (name, text) in files {
        let lower = code(text).to_lowercase();
        for token in OMNISCIENT {
            if lower.contains(&token.to_lowercase()) {
                out.push(format!("{name}: {token}"));
            }
        }
    }
    out
}

#[test]
fn no_source_of_the_loop_requests_the_omniscient_log() {
    let files = sources();
    assert!(files.len() >= 10);
    assert_eq!(omniscient_uses(&files), Vec::<String>::new());
}

#[test]
fn the_omniscient_scan_flags_a_planted_call() {
    let plant = |text: &str| vec![("x.rs".to_owned(), text.to_owned())];
    for text in [
        "let log = battle.log_for(Viewer::Omniscient);",
        "let lines = engine.log_lines();",
        "battle.render(&mut out);",
        "match entry { LogEntry::Split { .. } => {} }",
        "let omniscient = true;",
    ] {
        assert!(!omniscient_uses(&plant(text)).is_empty(), "{text}");
    }
    // a comment that names it is documentation, not a call
    assert!(omniscient_uses(&plant("// never the omniscient log")).is_empty());
}

/// Names of the validator's stream types: only `seat_log.rs` may mention them. The token's name is built here so
/// that the workspace scan for brand constructors (in `areneon-observe`) does not find it in this file.
fn stream_names() -> [String; 4] {
    [
        "SeatStream".to_owned(),
        "PlayerStream".to_owned(),
        "ValidatedChannel".to_owned(),
        ["Validator", "Token"].concat(),
    ]
}

fn stream_uses(files: &[(String, String)]) -> Vec<String> {
    let mut out = Vec::new();
    for (name, text) in files {
        if name == "seat_log.rs" {
            continue;
        }
        let squeezed: String = code(text).chars().filter(|c| !c.is_whitespace()).collect();
        for token in stream_names() {
            if squeezed.contains(&token) {
                out.push(format!("{name}: {token}"));
            }
        }
    }
    out
}

#[test]
fn only_seat_log_touches_the_validators_stream() {
    let files = sources();
    assert!(
        files
            .iter()
            .any(|(n, t)| n == "seat_log.rs" && t.contains("SeatStream"))
    );
    assert_eq!(stream_uses(&files), Vec::<String>::new());
    // negative control
    let planted = vec![(
        "wave.rs".to_owned(),
        "use areneon_observe::player_view::PlayerStream;".to_owned(),
    )];
    assert_eq!(stream_uses(&planted), ["wave.rs: PlayerStream"]);
}

/// The public methods of the host (four spaces of indentation: the `impl` block's).
fn exported(text: &str) -> Vec<(String, String)> {
    let code = code(text);
    let mut out = Vec::new();
    let mut rest = code.as_str();
    while let Some(at) = rest.find("\n    pub ") {
        rest = &rest[at + "\n    pub ".len()..];
        rest = rest.strip_prefix("const ").unwrap_or(rest);
        let Some(after) = rest.strip_prefix("fn ") else {
            continue;
        };
        rest = after;
        let name: String = rest
            .chars()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect();
        let end = rest.find('{').unwrap_or(rest.len());
        out.push((name, rest[..end].to_owned()));
    }
    out
}

/// Words that must appear in no exported name, and types in no exported signature.
const NAME_WORDS: [&str; 7] = [
    "engine",
    "omniscient",
    "team",
    "verdict",
    "log",
    "channel",
    "state",
];
const SIGNATURE_TYPES: [&str; 6] = [
    "Engine",
    "Channel",
    "Request",
    "Candidate",
    "Half",
    "Replay",
];

fn surface_violations(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let names: Vec<String> = exported(text).into_iter().map(|(n, _)| n).collect();
    let mut sorted = names.clone();
    sorted.sort();
    let mut allowed: Vec<String> = EXPORTS.iter().map(|s| (*s).to_owned()).collect();
    allowed.sort();
    if sorted != allowed {
        out.push(format!("exports {sorted:?} are not the allowlist"));
    }
    for (name, signature) in exported(text) {
        for word in NAME_WORDS {
            if name.contains(word) {
                out.push(format!("{name}: name has {word}"));
            }
        }
        for ty in SIGNATURE_TYPES {
            if signature.contains(ty) {
                out.push(format!("{name}: signature has {ty}"));
            }
        }
    }
    out
}

#[test]
fn the_host_exports_exactly_the_allowlist_and_none_returns_engine_state() {
    let text = fs::read_to_string(crate_dir().join("src/host.rs")).unwrap();
    assert_eq!(exported(&text).len(), EXPORTS.len());
    assert_eq!(surface_violations(&text), Vec::<String>::new());
}

#[test]
fn the_surface_scan_flags_an_extra_export_a_leaking_name_and_a_leaking_type() {
    let text = fs::read_to_string(crate_dir().join("src/host.rs")).unwrap();
    for plant in [
        "    pub fn engine_state(&self) -> u8 {",
        "    pub fn rows_of_team(&self) -> u8 {",
        "    pub fn peek(&self) -> Vec<Candidate> {",
        "    pub fn channels(&self) -> Vec<String> {",
    ] {
        let doctored = format!("{text}\n{plant}\n        0\n    }}\n");
        assert!(!surface_violations(&doctored).is_empty(), "{plant}");
    }
    // a method taken out of the file is a different surface too
    let without = text.replace("    pub const fn stats(", "    const fn stats(");
    assert!(!surface_violations(&without).is_empty());
}

fn metadata() -> Value {
    let manifest = crate_dir().join("Cargo.toml");
    let out = Command::new(env!("CARGO"))
        .args([
            "metadata",
            "--format-version",
            "1",
            "--locked",
            "--manifest-path",
        ])
        .arg(manifest)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

/// The package names `root` reaches through normal dependency edges, itself included.
fn closure(meta: &Value, root: &str) -> BTreeSet<String> {
    let nodes = meta["resolve"]["nodes"].as_array().unwrap();
    let packages = meta["packages"].as_array().unwrap();
    let name_of = |id: &str| -> String {
        packages.iter().find(|p| p["id"] == id).unwrap()["name"]
            .as_str()
            .unwrap()
            .to_owned()
    };
    let start = packages.iter().find(|p| p["name"] == root).unwrap()["id"]
        .as_str()
        .unwrap()
        .to_owned();
    let mut seen = BTreeSet::new();
    let mut todo = vec![start];
    while let Some(id) = todo.pop() {
        if !seen.insert(id.clone()) {
            continue;
        }
        let node = nodes.iter().find(|n| n["id"] == id.as_str()).unwrap();
        for dep in node["deps"].as_array().unwrap() {
            if dep["dep_kinds"]
                .as_array()
                .unwrap()
                .iter()
                .any(|k| k["kind"].is_null())
            {
                todo.push(dep["pkg"].as_str().unwrap().to_owned());
            }
        }
    }
    seen.iter().map(|id| name_of(id)).collect()
}

/// A name in a closure that the crate may not reach.
fn reaches(names: &BTreeSet<String>, banned: &[&str]) -> Vec<String> {
    names
        .iter()
        .filter(|n| banned.iter().any(|b| n.contains(b)))
        .cloned()
        .collect()
}

#[test]
fn the_observation_crates_do_not_reach_the_engine_and_the_loop_reaches_no_gpu_or_network_crate() {
    let meta = metadata();
    for root in ["areneon-observe-core", "areneon-observe"] {
        let names = closure(&meta, root);
        assert_eq!(
            reaches(
                &names,
                &[
                    "areneon-loop",
                    "ninjask",
                    "showdown",
                    "pyo3",
                    "cuda",
                    "torch"
                ]
            ),
            Vec::<String>::new(),
            "{root}"
        );
    }
    let loop_names = closure(&meta, "areneon-loop");
    assert!(loop_names.contains("areneon-observe") && loop_names.contains("areneon-observe-core"));
    assert_eq!(
        reaches(
            &loop_names,
            &[
                "pyo3", "cuda", "torch", "tokio", "reqwest", "hyper", "ureq", "ninjask"
            ]
        ),
        Vec::<String>::new()
    );
}

#[test]
fn the_dependency_check_sees_a_planted_engine_edge() {
    let package = |name: &str| json!({"id": name, "name": name});
    let graph = json!({
        "packages": [package("areneon-observe"), package("ninjask")],
        "resolve": {"nodes": [
            {"id": "areneon-observe", "deps": [{"pkg": "ninjask", "dep_kinds": [{"kind": null}]}]},
            {"id": "ninjask", "deps": []},
        ]},
    });
    let names = closure(&graph, "areneon-observe");
    assert_eq!(reaches(&names, &["ninjask"]), ["ninjask"]);
}
