//! The producer rule of ADR-033 section 2 (#1593), as it holds in the crates that link the engine: nothing asks the
//! engine for its per-viewer log, its omniscient view or its split entries, because `clippy.toml` disallows them
//! (`disallowed-types`: `Viewer`, `LogEntry`; `disallowed-methods`: `render`, `log_lines` and the secret health
//! text), and the lints cannot be turned off from the side. The only module that may allow them is
//! `areneon_loop::seat_log`. This test refuses any other `allow` of a disallowed lint, any `#[expect]`, a
//! crate-level `allow` of one, a blanket allow of the lint groups, and a hand-formatted protocol line in the
//! sources that touch the engine. Each scan has a negative control.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

fn crates_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("the crate is in crates/")
        .to_path_buf()
}

/// The `.rs` files under `dir`, `(path relative to crates/, text)`, skipping this file.
fn rust_files(dir: &Path, out: &mut Vec<(String, String)>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries {
        let path = entry.expect("a directory entry").path();
        if path.is_dir() {
            if path.file_name().is_some_and(|n| n != "target") {
                rust_files(&path, out);
            }
        } else if path.extension().is_some_and(|e| e == "rs")
            && path.file_name().is_some_and(|n| n != "producer_rule.rs")
        {
            let name = path
                .strip_prefix(crates_dir())
                .expect("under crates/")
                .to_string_lossy()
                .into_owned();
            out.push((name, fs::read_to_string(&path).expect("a source file")));
        }
    }
}

/// Every source of the crates that produce or consume a channel.
fn sources() -> Vec<(String, String)> {
    let mut out = Vec::new();
    for dir in [
        "areneon-loop/src",
        "areneon-loop/tests",
        "areneon-loop/examples",
        "areneon-loop-ninjask/src",
        "areneon-loop-ninjask/examples",
        "areneon-loop-py/src",
        "areneon-loop-py/tests",
    ] {
        rust_files(&crates_dir().join(dir), &mut out);
    }
    out.sort();
    out
}

/// The text with every `//` comment cut off, line by line.
fn code(text: &str) -> String {
    text.lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n")
}

/// The attributes of a source as `(is crate level, name, text inside the parentheses)`.
fn attributes(text: &str) -> Vec<(bool, String, String)> {
    let code = code(text);
    let bytes = code.as_bytes();
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(found) = code[at..].find('#') {
        let start = at + found;
        at = start + 1;
        let mut i = start + 1;
        let crate_level = bytes.get(i) == Some(&b'!');
        if crate_level {
            i += 1;
        }
        if bytes.get(i) != Some(&b'[') {
            continue;
        }
        i += 1;
        let name_start = i;
        while bytes
            .get(i)
            .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
        {
            i += 1;
        }
        let name = code[name_start..i].to_owned();
        let mut depth = 1;
        let body_start = i;
        while let Some(&b) = bytes.get(i) {
            match b {
                b'[' | b'(' => depth += 1,
                b']' | b')' => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                _ => {}
            }
            i += 1;
        }
        let body: String = code[body_start..i.min(code.len())]
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect();
        out.push((crate_level, name, body));
    }
    out
}

/// The only module that may allow a disallowed lint.
const MAY_ALLOW: &str = "seat_log.rs";

/// Lints whose blanket allow would switch the disallowed lints off.
const BLANKET: [&str; 4] = [
    "clippy::all",
    "clippy::style",
    "clippy::restriction",
    "warnings",
];

fn offences(files: &[(String, String)]) -> Vec<String> {
    let mut out = Vec::new();
    for (name, text) in files {
        let in_seat_log = name.ends_with(&format!("/{MAY_ALLOW}"));
        for (crate_level, attr, body) in attributes(text) {
            let disallowed = body.contains("disallowed_");
            if attr == "expect" {
                out.push(format!("{name}: an expect attribute: {body}"));
            } else if matches!(attr.as_str(), "allow" | "cfg_attr") {
                if disallowed && (crate_level || !in_seat_log) {
                    out.push(format!("{name}: an allow of a disallowed lint: {body}"));
                }
                if BLANKET.iter().any(|b| body.contains(b)) {
                    out.push(format!("{name}: a blanket allow: {body}"));
                }
            }
        }
    }
    out
}

#[test]
fn only_seat_log_may_allow_a_disallowed_lint_and_nothing_is_expected() {
    let files = sources();
    assert!(files.len() >= 20, "the scan found {} files", files.len());
    assert!(
        files.iter().any(|(n, _)| n.ends_with("/seat_log.rs")),
        "the one allowed module is scanned too"
    );
    assert_eq!(offences(&files), Vec::<String>::new());
}

#[test]
fn the_attribute_scan_flags_each_plant_and_passes_the_allowed_forms() {
    let plant = |name: &str, text: &str| vec![(name.to_owned(), text.to_owned())];
    let flagged = |name: &str, text: &str| !offences(&plant(name, text)).is_empty();
    assert!(flagged(
        "areneon-loop/src/x.rs",
        "#[allow(clippy::disallowed_methods)]\nfn f() {}"
    ));
    assert!(flagged(
        "areneon-loop/src/x.rs",
        "#[allow(\n    clippy::unwrap_used,\n    clippy::disallowed_types,\n)]\nfn f() {}"
    ));
    assert!(flagged(
        "areneon-loop/src/x.rs",
        "#![allow(clippy::disallowed_methods)]"
    ));
    // a crate-level allow is refused even in seat_log
    assert!(flagged(
        "areneon-loop/src/seat_log.rs",
        "#![allow(clippy::disallowed_methods)]"
    ));
    assert!(flagged(
        "areneon-loop/src/x.rs",
        "#[expect(clippy::needless_return)]\nfn f() {}"
    ));
    assert!(flagged(
        "areneon-loop/src/x.rs",
        "#[cfg_attr(test, allow(clippy::disallowed_types))]\nfn f() {}"
    ));
    assert!(flagged("areneon-loop/src/x.rs", "#![allow(clippy::all)]"));
    assert!(flagged(
        "areneon-loop/src/x.rs",
        "#[allow(warnings)]\nfn f() {}"
    ));
    // allowed forms
    assert!(!flagged(
        "areneon-loop/src/seat_log.rs",
        "#[allow(clippy::disallowed_methods)]\nfn f() {}"
    ));
    assert!(!flagged(
        "areneon-loop/src/x.rs",
        "#![allow(\n    clippy::unwrap_used,\n    clippy::expect_used\n)]"
    ));
    assert!(!flagged(
        "areneon-loop/src/x.rs",
        "#[derive(Debug)]\nstruct S;"
    ));
    // a comment is not an attribute
    assert!(!flagged(
        "areneon-loop/src/x.rs",
        "// #[allow(clippy::disallowed_methods)]\nfn f() {}"
    ));
}

/// The entries `clippy.toml` must keep in the crates that link the engine.
const REQUIRED: [&str; 5] = [
    "ninjask::battle::log::Viewer",
    "ninjask::battle::log::LogEntry",
    "ninjask::battle::log::LogEntry::render",
    "ninjask::battle::Battle::log_lines",
    "ninjask::battle::log::secret_health",
];

fn missing(clippy_toml: &str) -> Vec<&'static str> {
    let mut gone = Vec::new();
    for path in REQUIRED {
        let quoted = format!("\"{path}\"");
        let live = clippy_toml
            .lines()
            .filter(|l| !l.trim_start().starts_with('#'))
            .any(|l| l.contains(&quoted));
        if !live {
            gone.push(path);
        }
    }
    gone
}

#[test]
fn the_engine_linked_crates_disallow_the_viewer_log_and_its_split_entries() {
    for krate in ["areneon-loop-py", "areneon-loop-ninjask"] {
        let text = fs::read_to_string(crates_dir().join(krate).join("clippy.toml"))
            .expect("a clippy.toml");
        assert_eq!(missing(&text), Vec::<&str>::new(), "{krate}");
    }
}

#[test]
fn the_clippy_config_scan_flags_a_removed_or_commented_entry() {
    assert_eq!(missing("disallowed-types = []"), REQUIRED.to_vec());
    let mut all = String::new();
    for path in REQUIRED {
        writeln!(all, "    {{ path = \"{path}\" }},").unwrap();
    }
    assert!(missing(&all).is_empty());
    let commented = all.replace(
        "    { path = \"ninjask::battle::Battle::log_lines\" },",
        "# gone",
    );
    assert_eq!(
        missing(&commented),
        vec!["ninjask::battle::Battle::log_lines"]
    );
}

/// A string literal that starts a protocol line (`"|`): the channel text comes from the engine, never typed by hand.
fn hand_formatted(files: &[(String, String)]) -> Vec<String> {
    files
        .iter()
        .filter(|(name, _)| {
            name.starts_with("areneon-loop-py/src/")
                || name.starts_with("areneon-loop-ninjask/src/")
        })
        .filter(|(_, text)| code(text).contains("\"|"))
        .map(|(name, _)| format!("{name}: a protocol line typed by hand"))
        .collect()
}

#[test]
fn no_source_that_touches_the_engine_formats_a_protocol_line() {
    let files = sources();
    assert!(
        files
            .iter()
            .any(|(n, _)| n == "areneon-loop-py/src/core.rs")
    );
    assert_eq!(hand_formatted(&files), Vec::<String>::new());
}

#[test]
fn the_protocol_literal_scan_flags_a_plant() {
    let plant = vec![(
        "areneon-loop-py/src/x.rs".to_owned(),
        "let line = \"|move|p1a: A|Tackle\";".to_owned(),
    )];
    assert_eq!(hand_formatted(&plant).len(), 1);
    let elsewhere = vec![("areneon-loop/src/x.rs".to_owned(), "\"|turn|1\"".to_owned())];
    assert!(hand_formatted(&elsewhere).is_empty());
}
