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

use areneon_loop::host::{EXPORTS, WORKER_ONLY};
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

/// `text` without comments, keeping string literals whole: a `//` inside a string is not a comment.
#[allow(clippy::too_many_lines)]
fn clean(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::new();
    let mut at = 0;
    let mut block = 0_usize;
    while at < chars.len() {
        let c = chars[at];
        let next = chars.get(at + 1).copied();
        if block > 0 {
            if c == '*' && next == Some('/') {
                block -= 1;
                at += 2;
            } else if c == '/' && next == Some('*') {
                block += 1;
                at += 2;
            } else {
                if c == '\n' {
                    out.push('\n');
                }
                at += 1;
            }
        } else if c == '/' && next == Some('*') {
            block = 1;
            at += 2;
        } else if c == '/' && next == Some('/') {
            while at < chars.len() && chars[at] != '\n' {
                at += 1;
            }
        } else if c == '"' {
            out.push(c);
            at += 1;
            while at < chars.len() && chars[at] != '"' {
                if chars[at] == '\\' {
                    out.push(chars[at]);
                    at += 1;
                }
                if let Some(escaped) = chars.get(at) {
                    out.push(*escaped);
                }
                at += 1;
            }
            out.push('"');
            at += 1;
        } else if c == '\'' && chars.get(at + 2) == Some(&'\'') {
            out.extend(&chars[at..at + 3]);
            at += 3;
        } else {
            out.push(c);
            at += 1;
        }
    }
    out
}

/// A `pub` item of the host source: what it is, its name, its indentation and its signature.
struct Item {
    kind: String,
    name: String,
    indent: usize,
    signature: String,
}

fn ident(text: &str) -> String {
    text.chars()
        .take_while(|c| c.is_alphanumeric() || *c == '_')
        .collect()
}

/// Every `pub` item of a source, however it is qualified: `pub`, then any of `const`, `async`, `unsafe` and
/// `extern "ABI"`, then `fn` or another item keyword; or a `pub` field.
#[allow(clippy::too_many_lines)]
fn pub_items(text: &str) -> Vec<Item> {
    let cleaned = clean(text);
    let lines: Vec<&str> = cleaned.lines().collect();
    let mut out = Vec::new();
    for (n, line) in lines.iter().enumerate() {
        let trimmed = line.trim_start();
        let indent = line.len() - trimmed.len();
        let Some(rest) = trimmed.strip_prefix("pub") else {
            continue;
        };
        if !(rest.starts_with(' ') || rest.starts_with('(')) {
            continue;
        }
        let mut rest = rest.trim_start();
        if rest.starts_with('(') {
            out.push(Item {
                kind: "pub(restricted)".to_owned(),
                name: String::new(),
                indent,
                signature: String::new(),
            });
            continue;
        }
        let mut qualified_const = false;
        loop {
            if let Some(r) = rest.strip_prefix("const ") {
                qualified_const = true;
                rest = r;
            } else if let Some(r) = rest
                .strip_prefix("async ")
                .or_else(|| rest.strip_prefix("unsafe "))
            {
                rest = r;
            } else if let Some(r) = rest.strip_prefix("extern ") {
                rest = r
                    .strip_prefix('"')
                    .map_or(r, |q| q.split_once("\" ").map_or(q, |(_, after)| after));
            } else {
                break;
            }
        }
        if let Some(after) = rest.strip_prefix("fn ") {
            // the signature runs to the first `{` or `;`, over as many lines as it takes
            let mut signature = after.to_owned();
            let mut k = n;
            while !signature.contains('{') && !signature.contains(';') && k + 1 < lines.len() {
                k += 1;
                signature.push(' ');
                signature.push_str(lines[k].trim());
            }
            let end = signature.find(['{', ';']).unwrap_or(signature.len());
            out.push(Item {
                kind: "fn".to_owned(),
                name: ident(after),
                indent,
                signature: signature[..end].to_owned(),
            });
            continue;
        }
        let word = ident(rest);
        let keyword = [
            "struct", "enum", "type", "trait", "static", "use", "mod", "union", "macro",
        ]
        .contains(&word.as_str());
        if qualified_const && !keyword {
            out.push(Item {
                kind: "const".to_owned(),
                name: word,
                indent,
                signature: String::new(),
            });
        } else if keyword {
            let name = ident(rest[word.len()..].trim_start());
            out.push(Item {
                kind: word,
                name,
                indent,
                signature: String::new(),
            });
        } else if let Some((name, ty)) = rest.split_once(':') {
            out.push(Item {
                kind: "field".to_owned(),
                name: name.trim().to_owned(),
                indent,
                signature: ty.to_owned(),
            });
        } else {
            out.push(Item {
                kind: format!("pub {rest}"),
                name: String::new(),
                indent,
                signature: String::new(),
            });
        }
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
/// The public types and the one constant the host file may define, and its one free driver function.
const PUBLIC_TYPES: [&str; 5] = ["HostError", "RowInfo", "Waited", "BufferHandle", "Host"];
const FREE_FUNCTIONS: [&str; 1] = ["run_with_policy"];

fn surface_violations(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let items = pub_items(text);
    let mut methods: Vec<String> = items
        .iter()
        .filter(|i| i.kind == "fn" && i.indent > 0)
        .map(|i| i.name.clone())
        .collect();
    methods.sort();
    let mut allowed: Vec<String> = EXPORTS
        .iter()
        .chain(WORKER_ONLY.iter())
        .map(|s| (*s).to_owned())
        .collect();
    allowed.sort();
    if methods != allowed {
        out.push(format!("exports {methods:?} are not the allowlist"));
    }
    for item in &items {
        let what = format!("{} {}", item.kind, item.name);
        match item.kind.as_str() {
            "fn" if item.indent == 0 => {
                if !FREE_FUNCTIONS.contains(&item.name.as_str()) {
                    out.push(format!("{what}: a free function that is not allowed"));
                }
            }
            "struct" | "enum" => {
                if !PUBLIC_TYPES.contains(&item.name.as_str()) {
                    out.push(format!("{what}: a public type that is not allowed"));
                }
            }
            "const" => {
                if item.name != "EXPORTS" && item.name != "WORKER_ONLY" {
                    out.push(format!("{what}: a public constant that is not allowed"));
                }
            }
            "fn" | "field" => {}
            _ => out.push(format!("{what}: a public item that is not allowed")),
        }
        if item.indent > 0 && (item.kind == "fn" || item.kind == "field") {
            for word in NAME_WORDS {
                if item.name.contains(word) {
                    out.push(format!("{what}: name has {word}"));
                }
            }
            for ty in SIGNATURE_TYPES {
                if item.signature.contains(ty) {
                    out.push(format!("{what}: signature has {ty}"));
                }
            }
        }
    }
    out
}

#[test]
fn the_host_exports_exactly_the_allowlist_and_none_returns_engine_state() {
    let text = fs::read_to_string(crate_dir().join("src/host.rs")).unwrap();
    let methods = pub_items(&text)
        .iter()
        .filter(|i| i.kind == "fn" && i.indent > 0)
        .count();
    assert_eq!(methods, EXPORTS.len() + WORKER_ONLY.len());
    assert_eq!(surface_violations(&text), Vec::<String>::new());
}

#[test]
fn comments_are_dropped_and_string_literals_are_kept_whole() {
    let cleaned = clean("let a = \"x//y\"; // gone\n/* pub fn hidden() {} */ let b = 1;\n");
    assert!(cleaned.contains("\"x//y\""));
    assert!(!cleaned.contains("gone") && !cleaned.contains("hidden"));
    let text = "    // pub fn engine_state(&self) {}\n    /// pub fn log(&self) {}\n";
    assert!(pub_items(text).is_empty());
    assert_eq!(pub_items("    pub const unsafe fn tweak(&self) {").len(), 1);
}

#[test]
fn the_surface_scan_flags_every_kind_of_extra_public_item() {
    let text = fs::read_to_string(crate_dir().join("src/host.rs")).unwrap();
    for plant in [
        "    pub fn engine_state(&self) -> u8 {",
        "    pub fn rows_of_team(&self) -> u8 {",
        "    pub fn peek(&self) -> Vec<Candidate> {",
        "    pub fn channels(&self) -> Vec<String> {",
        "    pub async fn extra(&self) {",
        "    pub unsafe fn peek_raw(&self) {",
        "    pub const unsafe fn tweak(&self) {",
        "    pub extern \"C\" fn hook(&self) {",
        "pub use crate::engine::Engine;",
        "pub static X: u8 = 0;",
        "pub type Alias = u8;",
        "pub trait Peek {}",
        "pub struct Leak {",
        "pub enum Hidden {",
        "pub const OTHER: u8 = 0;",
        "pub fn other_driver() {",
        "    pub secret: Vec<Candidate>,",
        "    pub verdicts: u8,",
        "pub(crate) use crate::wave::Half;",
    ] {
        let doctored = format!("{text}\n{plant}\n    0\n}}\n");
        assert!(!surface_violations(&doctored).is_empty(), "{plant}");
    }
    // a method taken out of the file is a different surface too
    let without = text.replace("    pub const fn stats(", "    const fn stats(");
    assert!(!surface_violations(&without).is_empty());
    // an item that appears only in a comment or a string is not one
    let quiet = format!("{text}\n    // pub fn engine_state(&self) {{}}\n/* pub use x; */\n");
    assert_eq!(surface_violations(&quiet), Vec::<String>::new());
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
