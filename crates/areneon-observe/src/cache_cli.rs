//! `legality-cache`: prewarm and verify a run root's legality cache from the command line.
//!
//! ```text
//! legality-cache prewarm --root DIR --sets FILE --vocabulary-hash HEX -- PROGRAM [ARG...]
//!                                  ask the service (the program and its arguments, as given after `--`, never split)
//!                                  about every set of FILE (from `legality-tool.ts prewarm-sets`) the cache of DIR does
//!                                  not hold, in batches, and append the answers
//! legality-cache verify --root DIR --format ID --commit HEX --vocabulary-hash HEX
//!                                  load the cache file of DIR and check it by hash
//! legality-cache repair --root DIR --format ID --commit HEX --vocabulary-hash HEX
//!                                  drop a torn tail (bytes after the last newline) when everything before it verifies
//! ```
//!
//! Each prints one JSON line (`repair`: `dropped_bytes`; the others counts). Exit codes: 0 fine, 1 refused, 2 usage.

use std::io::Write;
use std::path::Path;
use std::time::Duration;

use serde_json::{Value, json};

use crate::cache::{LegalityCache, LegalityError, Limits};
use crate::service::ProcessClient;
use crate::store;

const USAGE: &str = "usage: legality-cache prewarm --root DIR --sets FILE --vocabulary-hash HEX -- PROGRAM [ARG...] | verify|repair --root DIR --format ID --commit HEX --vocabulary-hash HEX";

/// How long one service call may take.
const SERVICE_TIMEOUT: Duration = Duration::from_secs(300);

/// Sets asked about per service call.
const BATCH: usize = 64;

fn flag_values(args: &[String], names: &[&str]) -> Result<Vec<String>, String> {
    let mut found: Vec<Option<String>> = vec![None; names.len()];
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        let slot = names
            .iter()
            .position(|n| *n == arg)
            .ok_or_else(|| format!("unknown flag {arg}"))?;
        let value = iter.next().ok_or_else(|| format!("{arg} needs a value"))?;
        let cell = found.get_mut(slot).ok_or("flag slot")?;
        if cell.replace(value.clone()).is_some() {
            return Err(format!("{arg} given twice"));
        }
    }
    names
        .iter()
        .zip(found)
        .map(|(name, value)| value.ok_or_else(|| format!("{name} is required")))
        .collect()
}

fn counts_line(cache: &LegalityCache, extra: &Value) -> String {
    let counts = cache.counts();
    json!({
        "entries": cache.len(),
        "service_calls": counts.service_calls,
        "service_sets": counts.service_sets,
        "detail": extra,
    })
    .to_string()
}

fn prewarm(values: &[String], service: &[String], cwd: &Path) -> Result<String, String> {
    let [root, sets_path, vocabulary_hash] = values else {
        return Err("flags".to_owned());
    };
    let text =
        std::fs::read_to_string(sets_path).map_err(|e| format!("{sets_path}: {}", e.kind()))?;
    let file: Value =
        serde_json::from_str(&text).map_err(|_| "the sets file is not JSON".to_owned())?;
    let object = file
        .as_object()
        .filter(|o| o.len() == 4)
        .ok_or("the sets file is exactly data_class, format_id, showdown_commit and sets")?;
    let get = |name: &str| {
        object
            .get(name)
            .ok_or("the sets file is exactly data_class, format_id, showdown_commit and sets")
    };
    let format_id = get("format_id")?.as_str().ok_or("format_id is text")?;
    let commit = get("showdown_commit")?
        .as_str()
        .ok_or("showdown_commit is text")?;
    let sets = get("sets")?.as_array().ok_or("sets is a list")?;
    let (program, args) = service
        .split_first()
        .ok_or("a service program is required after --")?;
    let mut cache = LegalityCache::open(
        Path::new(root),
        format_id,
        commit,
        vocabulary_hash,
        Limits::default(),
    )
    .map_err(|e| e.to_string())?;
    let held = cache.len();
    let mut client = ProcessClient::spawn(program, args, cwd, Limits::default(), SERVICE_TIMEOUT)
        .map_err(|e| e.to_string())?;
    for chunk in sets.chunks(BATCH) {
        cache
            .fill(chunk, &mut client)
            .map_err(|e: LegalityError| e.to_string())?;
    }
    Ok(counts_line(
        &cache,
        &json!({"held_before": held, "sets": sets.len()}),
    ))
}

fn verify(values: &[String]) -> Result<String, String> {
    let [root, format_id, commit, vocabulary_hash] = values else {
        return Err("flags".to_owned());
    };
    let cache = LegalityCache::open(
        Path::new(root),
        format_id,
        commit,
        vocabulary_hash,
        Limits::default(),
    )
    .map_err(|e| e.to_string())?;
    Ok(counts_line(&cache, &Value::Null))
}

fn repair(values: &[String]) -> Result<String, String> {
    let [root, format_id, commit, vocabulary_hash] = values else {
        return Err("flags".to_owned());
    };
    let dropped = store::repair(
        Path::new(root),
        format_id,
        commit,
        vocabulary_hash,
        &Limits::default(),
    )
    .map_err(|e| e.to_string())?;
    Ok(json!({"dropped_bytes": dropped}).to_string())
}

/// Run the command line `args` (without the program name) with `cwd` as the service's working directory.
pub fn run(args: &[String], cwd: &Path, out: &mut dyn Write, err: &mut dyn Write) -> u8 {
    let Some((command, rest)) = args.split_first() else {
        let _ = writeln!(err, "{USAGE}");
        return 2;
    };
    let result = match command.as_str() {
        "prewarm" => {
            let (flags, service) = match rest.iter().position(|a| a == "--") {
                Some(at) => (
                    rest.get(..at).unwrap_or(&[]),
                    rest.get(at + 1..).unwrap_or(&[]),
                ),
                None => (rest, &[][..]),
            };
            flag_values(flags, &["--root", "--sets", "--vocabulary-hash"])
                .and_then(|v| prewarm(&v, service, cwd))
        }
        "repair" => flag_values(
            rest,
            &["--root", "--format", "--commit", "--vocabulary-hash"],
        )
        .and_then(|v| repair(&v)),
        "verify" => flag_values(
            rest,
            &["--root", "--format", "--commit", "--vocabulary-hash"],
        )
        .and_then(|v| verify(&v)),
        other => Err(format!("unknown command {other}")),
    };
    match result {
        Ok(line) => {
            let _ = writeln!(out, "{line}");
            0
        }
        Err(message) => {
            let _ = writeln!(err, "{message}\n{USAGE}");
            // A usage mistake is 2; a refusal of the cache or the service is 1.
            if message.starts_with("legality:") {
                1
            } else {
                2
            }
        }
    }
}
