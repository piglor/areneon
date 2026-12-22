//! The damage feature rows of an encoder configuration: its `features` member, read into the run's [`FeatureServing`].
//!
//! The member names the files the rows are built with, each by the SHA-256 of its bytes, the pins they are checked for, and the two
//! services that answer what the native layer doesn't: the pinned probe and the engine's validator. A process builds the serving once
//! for as long as its configuration stays the same, so the services start once per run and what they answered is kept.

use std::fmt::Write as _;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use areneon_loop::damage_seat::{LazyLine, LazyService, SharedSource, SharedTransport};
use areneon_loop::features::{FeatureServing, RowServices};
use areneon_loop::native_probe::{LedgerAdmission, read_ko_blockers};
use areneon_loop::row_probe::{NativePool, PooledNative};
use areneon_loop::wire::Transport;
use areneon_loop_ninjask::probe::in_process_probe;
use ninjask::Dex;
use serde_json::Value;
use sha2::{Digest, Sha256};

/// The members of `features`.
const KEYS: [&str; 10] = [
    "ledger",
    "form_table",
    "mechanics",
    "sha256",
    "probe_commit",
    "showdown_commit",
    "probe_dex",
    "pinned",
    "legality",
    "pinned_processes",
];

/// The files `sha256` names, each by the member with its path under the engine-data root.
const FILES: [&str; 3] = ["ledger", "form_table", "mechanics"];

/// The most pinned probe processes one worker may start.
pub const MAX_PINNED: u64 = 16;

/// The time one batch of the validator may take.
const SERVICE_TIMEOUT: Duration = Duration::from_mins(2);

/// The time one query of the pinned probe may take, its process's start included. An answer takes milliseconds: a process silent for
/// this long hangs, and while it does the seats that need it wait.
const PROBE_TIMEOUT: Duration = Duration::from_mins(1);

/// At most this many servings are held by a process (a run has one, for closed and open games alike).
const HELD: usize = 2;

type Held = (String, Arc<FeatureServing>);

static SERVINGS: Mutex<Vec<Held>> = Mutex::new(Vec::new());

fn hex(bytes: impl AsRef<[u8]>) -> String {
    bytes
        .as_ref()
        .iter()
        .fold(String::with_capacity(64), |mut out, byte| {
            let _ = write!(out, "{byte:02x}");
            out
        })
}

fn exactly(value: &Value, keys: &[&str]) -> bool {
    value
        .as_object()
        .is_some_and(|map| map.len() == keys.len() && keys.iter().all(|k| map.contains_key(*k)))
}

fn text<'v>(of: &'v Value, key: &str) -> Result<&'v str, String> {
    of[key]
        .as_str()
        .ok_or_else(|| format!("config features {key} is a string"))
}

fn service(of: &Value, key: &str) -> Result<(String, Vec<String>), String> {
    let shape = || format!("config features {key} is a program and its arguments");
    let service = &of[key];
    if !exactly(service, &["program", "args"]) {
        return Err(shape());
    }
    let args = service["args"].as_array().ok_or_else(shape)?;
    let args: Option<Vec<String>> = args.iter().map(|a| a.as_str().map(str::to_owned)).collect();
    let program = service["program"].as_str().ok_or_else(shape)?;
    Ok((program.to_owned(), args.ok_or_else(shape)?))
}

/// The serving of `features` for the encoder option's `feature_set` and its hash.
///
/// # Errors
/// The rule that the member breaks, never a path or a value of it.
pub fn feature_serving(
    root: &Path,
    features: &Value,
    feature_set: &str,
    feature_set_hash: &str,
) -> Result<Arc<FeatureServing>, String> {
    if !exactly(features, &KEYS) {
        return Err("config features holds exactly its known keys".to_owned());
    }
    let hashes = &features["sha256"];
    if !exactly(hashes, &FILES) {
        return Err("config features sha256 names exactly the files read".to_owned());
    }
    let processes = features["pinned_processes"]
        .as_u64()
        .filter(|n| (1..=MAX_PINNED).contains(n))
        .ok_or_else(|| format!("config features pinned_processes is from 1 to {MAX_PINNED}"))?;
    let mut whole = Sha256::new();
    let mut part = |bytes: &[u8]| whole.update(Sha256::digest(bytes));
    part(root.to_string_lossy().as_bytes());
    part(features.to_string().as_bytes());
    part(feature_set.as_bytes());
    part(feature_set_hash.as_bytes());
    for file in FILES {
        let bytes = std::fs::read(root.join(text(features, file)?))
            .map_err(|_| format!("the features' {file} cannot be read"))?;
        if hex(Sha256::digest(&bytes)) != text(hashes, file)? {
            return Err(format!(
                "the features' {file} is not the file the configuration names"
            ));
        }
        part(&bytes);
    }
    let export = std::fs::read_to_string(text(features, "probe_dex")?)
        .map_err(|_| "the features' format export cannot be read".to_owned())?;
    part(export.as_bytes());
    let key = hex(whole.finalize());

    // held while building: two requests of one configuration at once build it once
    let mut held = SERVINGS.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((_, serving)) = held.iter().find(|(known, _)| *known == key) {
        return Ok(Arc::clone(serving));
    }
    let services = services(root, features, &export, processes)?;
    let serving = FeatureServing::new(root, feature_set, feature_set_hash.to_owned(), services)
        .map(Arc::new)
        .map_err(|e| e.to_string())?;
    if held.len() == HELD {
        held.remove(0);
    }
    held.push((key, Arc::clone(&serving)));
    Ok(serving)
}

fn services(
    root: &Path,
    features: &Value,
    export: &str,
    processes: u64,
) -> Result<RowServices, String> {
    let engine = text(features, "showdown_commit")?;
    let admission = LedgerAdmission::read(
        &root.join(text(features, "ledger")?),
        text(features, "probe_commit")?,
        engine,
    )
    .map_err(|_| {
        "the features' ledger does not verify for the fork's commit and the pinned engine"
            .to_owned()
    })?;
    // the ledger in force is the one the run names, read again just now
    if admission.sha256() != text(&features["sha256"], "ledger")? {
        return Err("the features' ledger is not the file the configuration names".to_owned());
    }
    let admission = admission
        .with_form_table(&root.join(text(features, "form_table")?), engine)
        .map_err(|_| "the features' form table does not read for the pinned engine".to_owned())?;
    let blockers = read_ko_blockers(&root.join(text(features, "mechanics")?))
        .map_err(|_| "the features' mechanics config cannot be read".to_owned())?;
    let dex = Arc::new(
        Dex::from_json(export).map_err(|_| "the features' format export is not one".to_owned())?,
    );
    let (probe, probe_args) = service(features, "pinned")?;
    let (legality, legality_args) = service(features, "legality")?;
    let pinned = (0..processes)
        .map(|_| {
            let line = LazyLine::new(probe.clone(), probe_args.clone(), PROBE_TIMEOUT);
            Box::new(line) as Box<dyn Transport + Send>
        })
        .collect();
    Ok(RowServices {
        native: Arc::new(NativePool::new(Box::new(move || -> PooledNative {
            Box::new(in_process_probe(Arc::clone(&dex), blockers.clone()))
        }))),
        admission: Arc::new(admission),
        pinned: SharedTransport::over(pinned),
        legality: SharedSource::new(Box::new(LazyService::new(
            legality,
            legality_args,
            root.to_path_buf(),
            SERVICE_TIMEOUT,
        ))),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn root() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    /// A member whose three files are this crate's manifest: readable and of the hash named, and none of them what it should be.
    fn member() -> Value {
        let file = "crates/areneon-loop-py/Cargo.toml";
        let hash = hex(Sha256::digest(std::fs::read(root().join(file)).unwrap()));
        let service = json!({"program": "node", "args": ["a.ts"]});
        json!({
            "ledger": file, "form_table": file, "mechanics": file,
            "sha256": {"ledger": hash, "form_table": hash, "mechanics": hash},
            "probe_commit": "a", "showdown_commit": "b",
            "probe_dex": root().join(file),
            "pinned": service, "legality": service, "pinned_processes": 1,
        })
    }

    fn refused(mend: impl FnOnce(&mut Value)) -> String {
        let mut features = member();
        mend(&mut features);
        let hash = "0".repeat(64);
        feature_serving(&root(), &features, "probe-damage/1", &hash)
            .err()
            .expect("the member is refused")
    }

    #[test]
    fn a_member_is_exactly_its_keys_with_the_files_it_names_and_no_message_says_a_path() {
        let known = "config features holds exactly its known keys";
        assert_eq!(refused(|f| *f = json!(3)), known);
        assert_eq!(refused(|f| f["more"] = json!(1)), known);
        assert_eq!(
            refused(|f| f["sha256"] = json!({"ledger": "x"})),
            "config features sha256 names exactly the files read"
        );
        for count in [json!(0), json!(MAX_PINNED + 1), json!("2")] {
            assert_eq!(
                refused(|f| f["pinned_processes"] = count),
                "config features pinned_processes is from 1 to 16"
            );
        }
        assert_eq!(
            refused(|f| f["ledger"] = json!(1)),
            "config features ledger is a string"
        );
        assert_eq!(
            refused(|f| f["mechanics"] = json!("no/such")),
            "the features' mechanics cannot be read"
        );
        assert_eq!(
            refused(|f| f["sha256"]["form_table"] = json!("0")),
            "the features' form_table is not the file the configuration names"
        );
        assert_eq!(
            refused(|f| f["probe_dex"] = json!("no/such")),
            "the features' format export cannot be read"
        );
        // every file is the one named, and the ledger is none
        assert_eq!(
            refused(|_| {}),
            "the features' ledger does not verify for the fork's commit and the pinned engine"
        );
    }

    #[test]
    fn a_service_is_a_program_and_its_arguments() {
        let (program, args) = service(&member(), "pinned").unwrap();
        assert_eq!((program.as_str(), args.len()), ("node", 1));
        let rule = "config features pinned is a program and its arguments";
        for bad in [
            json!("node"),
            json!({"program": "node"}),
            json!({"program": 1, "args": []}),
            json!({"program": "node", "args": "a"}),
            json!({"program": "node", "args": [1]}),
        ] {
            assert_eq!(service(&json!({"pinned": bad}), "pinned"), Err(rule.into()));
        }
    }
}
