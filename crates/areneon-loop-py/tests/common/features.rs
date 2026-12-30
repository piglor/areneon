//! The `features` member of an encoder configuration, over the committed files and the TypeScript services.

use std::fmt::Write;
use std::path::PathBuf;

use areneon_loop::native_probe::LEDGER_SUFFIX;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

pub fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn sha256(path: &str) -> String {
    Sha256::digest(std::fs::read(root().join(path)).unwrap())
        .iter()
        .fold(String::new(), |mut hex, b| {
            write!(hex, "{b:02x}").unwrap();
            hex
        })
}

fn service(script: &str, more: &[&str]) -> Value {
    let mut args = vec![root().join(script).to_string_lossy().into_owned()];
    args.extend(more.iter().map(|&a| a.to_owned()));
    json!({"program": "node", "args": args})
}

/// The `features` member over the committed files of the active format, with the pinned probe's ledger at `ledger` (under the root; the
/// one of every query kind without it).
pub fn member(dex: &str, ledger: Option<&str>, processes: u64) -> Value {
    let format = areneon_loop::active::format_id().unwrap();
    let shared = format!("config/backends/{format}.native-probe.admission.{LEDGER_SUFFIX}.jsonl");
    let ledger = ledger.unwrap_or(&shared);
    let forms = format!("fixtures/showdown/{format}/form-table.json");
    let mechanics = format!("config/mechanics/{format}.json");
    let text = std::fs::read_to_string(root().join(ledger)).unwrap();
    let header: Value = serde_json::from_str(text.lines().next().unwrap()).unwrap();
    json!({
        "ledger": ledger, "form_table": forms, "mechanics": mechanics,
        "sha256": {
            "ledger": sha256(ledger), "form_table": sha256(&forms), "mechanics": sha256(&mechanics),
        },
        "probe_commit": header["header"]["backend"]["backend_commit"],
        "showdown_commit": header["header"]["showdown_commit"],
        "probe_dex": dex,
        "pinned": service("packages/showdown-bridge/scripts/probe-service.ts", &["--whole"]),
        "legality": service("packages/showdown-bridge/scripts/legality-service.ts", &[]),
        "pinned_processes": processes,
    })
}
