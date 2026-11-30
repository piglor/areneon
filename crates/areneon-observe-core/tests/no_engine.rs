//! ADR-033 section 1: the core is `no_std`, has no `unsafe` and no engine dependency, checked on the resolved dependency graph.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::Command;

use serde_json::Value;

fn metadata() -> Value {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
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

/// The names of every package `root` reaches, itself included.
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
        todo.extend(
            node["deps"]
                .as_array()
                .unwrap()
                .iter()
                .map(|d| d["pkg"].as_str().unwrap().to_owned()),
        );
    }
    seen.iter().map(|id| name_of(id)).collect()
}

#[test]
fn the_core_depends_on_no_engine_no_std_shell_and_no_network_or_gpu_crate() {
    let meta = metadata();
    let names = closure(&meta, "areneon-observe-core");
    // ADR-033 section 1 allows `arrayvec` (no default features) and nothing else for the core; A0 needs none.
    // (serde_json and its closure are the dev-dependency of this very test.)
    let dev: BTreeSet<String> = closure(&meta, "serde_json");
    let allowed: BTreeSet<String> = ["areneon-observe-core", "arrayvec"]
        .into_iter()
        .map(str::to_owned)
        .chain(dev)
        .collect();
    let extra: Vec<_> = names.difference(&allowed).collect();
    assert!(extra.is_empty(), "the core reaches {extra:?}");
}

#[test]
fn no_crate_of_the_workspace_reaches_the_engine() {
    let meta = metadata();
    for root in ["areneon-observe-core", "areneon-observe"] {
        for name in closure(&meta, root) {
            for engine in [
                "ninjask",
                "showdown",
                "pyo3",
                "cuda",
                "torch",
                "areneon-loop",
            ] {
                assert!(!name.contains(engine), "{root} reaches {name}");
            }
        }
    }
}

#[test]
fn the_core_is_no_std_and_forbids_unsafe_and_both_crates_carry_the_panic_lints() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let lib = std::fs::read_to_string(dir.join("src/lib.rs")).unwrap();
    assert!(lib.contains("#![no_std]"));
    for manifest in ["Cargo.toml", "../areneon-observe/Cargo.toml"] {
        let text = std::fs::read_to_string(dir.join(manifest)).unwrap();
        assert!(text.contains("unsafe_code = \"forbid\""), "{manifest}");
        for lint in ["unwrap_used", "expect_used", "panic", "indexing_slicing"] {
            assert!(
                text.contains(&format!("{lint} = \"deny\"")),
                "{manifest} {lint}"
            );
        }
    }
}
