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

use serde_json::{Value, json};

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

/// The names of every package `root` reaches through NORMAL dependency edges (dev and build edges are not the crate's
/// own code), itself included.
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
            let normal = dep["dep_kinds"]
                .as_array()
                .unwrap()
                .iter()
                .any(|k| k["kind"].is_null());
            if normal {
                todo.push(dep["pkg"].as_str().unwrap().to_owned());
            }
        }
    }
    seen.iter().map(|id| name_of(id)).collect()
}

/// What `closure` of the core may contain: ADR-033 section 1 allows `arrayvec` (no default features) and nothing else.
fn forbidden(names: &BTreeSet<String>) -> Vec<String> {
    let allowed = ["areneon-observe-core", "arrayvec"];
    names
        .iter()
        .filter(|n| !allowed.contains(&n.as_str()))
        .cloned()
        .collect()
}

/// A resolve graph with the core, `serde_json` as a dev edge or a normal edge, and `memchr` below it.
fn graph(serde_json_kind: &Value) -> Value {
    let package = |name: &str| json!({"id": name, "name": name});
    json!({
        "packages": [package("areneon-observe-core"), package("serde_json"), package("memchr")],
        "resolve": {"nodes": [
            {"id": "areneon-observe-core", "deps": [{"pkg": "serde_json", "dep_kinds": [{"kind": serde_json_kind.clone()}]}]},
            {"id": "serde_json", "deps": [{"pkg": "memchr", "dep_kinds": [{"kind": null}]}]},
            {"id": "memchr", "deps": []},
        ]},
    })
}

#[test]
fn the_core_depends_on_no_engine_no_std_shell_and_no_network_or_gpu_crate() {
    let names = closure(&metadata(), "areneon-observe-core");
    assert!(
        forbidden(&names).is_empty(),
        "the core reaches {:?}",
        forbidden(&names)
    );
    assert!(names.contains("areneon-observe-core"));
}

#[test]
fn the_check_sees_a_forbidden_normal_dependency_and_ignores_a_dev_one() {
    // negative control: serde_json (and with it memchr) moved into the core's normal dependencies
    let normal = closure(&graph(&Value::Null), "areneon-observe-core");
    assert_eq!(
        forbidden(&normal),
        ["memchr".to_owned(), "serde_json".to_owned()]
    );
    // the same crate as a dev dependency is not the core's code
    let dev = closure(&graph(&Value::from("dev")), "areneon-observe-core");
    assert!(forbidden(&dev).is_empty());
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
fn the_core_forbids_unsafe_and_both_crates_carry_the_panic_lints() {
    // `no_std` itself is checked by compiling for a target with no std (`make rust`: thumbv7em-none-eabi).
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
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
