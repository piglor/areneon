//! The network's input from real `probe-damage/4` and `probe-damage-sheet/1` rows: the Rust encoder against the Python one.
//!
//! The rows are the TypeScript builders' over the committed battles (`native-rows-ref.ts --field-state`, made in CI into
//! `ARENEON_FIELD_STATE_REF`), which `damage_rows.rs` holds the Rust builders to. `scripts/native_state_rows_reference.py` encodes each
//! request with them and writes the whole-query digests; this test runs it, encodes the same queries and holds every digest equal, in
//! closed-sheet and open-sheet games. The sheet set's queries carry an `opponent_sheet` block too, as in a run that names it.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use areneon_observe::encoder_driver::{EncoderData, Mode, OwnedQuery, queries_records};
use areneon_observe::encoder_options::config_with;
use areneon_observe_core::encoder::Config;
use serde_json::Value;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn read(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// The directory of the rows, or `None` where the reference is not made.
fn rows_dir() -> Option<PathBuf> {
    let dir = std::env::var_os("ARENEON_FIELD_STATE_REF").map(PathBuf::from);
    assert!(
        dir.is_some() || std::env::var("ARENEON_REQUIRE_ROWS_REF").as_deref() != Ok("1"),
        "the rows reference is required"
    );
    dir
}

/// The Python encoder's digests of the rows in `dir`.
fn reference(dir: &Path) -> Value {
    let temp = std::env::var_os("RUNNER_TEMP").map_or_else(std::env::temp_dir, PathBuf::from);
    let out = temp.join("state-rows-reference.json");
    let run = Command::new("uv")
        .current_dir(root())
        .args(["run", "--locked", "python", "-m"])
        .arg("scripts.native_state_rows_reference")
        .arg("--rows")
        .arg(dir)
        .arg("--out")
        .arg(&out)
        .output()
        .expect("uv is required beside the rows reference");
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    read(&out)
}

fn texts(list: &Value) -> Vec<String> {
    let list = list.as_array().unwrap().iter();
    list.map(|v| v.as_str().unwrap().to_owned()).collect()
}

/// The queries of one file under `set`, each with the builders' rows and the block the reference read.
fn queries(set: &str, file: &Value, wanted: &[Value]) -> Vec<OwnedQuery> {
    let battle = read(&root().join(file["file"].as_str().unwrap()));
    let player = file["seat"].as_str().unwrap();
    let lines = texts(&battle["channels"][player]["lines"]);
    let candidates: BTreeMap<u64, Vec<String>> = file["requests"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| (r["index"].as_u64().unwrap(), texts(&r["candidates"])))
        .collect();
    let rows = file["records"].as_array().unwrap().iter();
    let rows: Vec<&Value> = rows.filter(|r| r.get("refusal").is_none()).collect();
    assert_eq!(rows.len(), wanted.len());
    rows.iter()
        .zip(wanted)
        .map(|(record, want)| {
            let index = record["index"].as_u64().unwrap();
            assert_eq!(want[0].as_u64(), Some(index));
            let block = &want[2];
            OwnedQuery {
                player: player.to_owned(),
                team: battle["teams"][player].as_array().unwrap().clone(),
                kind: "battle".to_owned(),
                log: lines[..=usize::try_from(index).unwrap()].to_vec(),
                candidates: candidates[&index]
                    .iter()
                    .map(|choice| (choice.clone(), false))
                    .collect(),
                features_sent: true,
                features: Some(record["value"][set].clone()),
                sheet_sent: !block.is_null(),
                sheet: (!block.is_null()).then(|| block.clone()),
            }
        })
        .collect()
}

/// The first row of the query with a number that is not zero.
fn numbered(query: &OwnedQuery) -> Option<usize> {
    let rows = query.features.as_ref()?["rows"].as_array()?;
    rows.iter()
        .position(|row| row["kind"] == "computed" && row["min_ppm"] != 0)
}

#[test]
fn real_rows_of_the_state_on_the_field_give_the_python_encoders_input() {
    let Some(dir) = rows_dir() else { return };
    let reference = reference(&dir);
    let harness = Config::new(4, 4, 4, 6, 4, 500.0, 100.0).unwrap();
    let mode = Mode {
        value_only: false,
        query_digest: true,
    };
    for set in ["probe-damage/4", "probe-damage-sheet/1"] {
        let wanted = &reference["sets"][set];
        let config = config_with(harness, &wanted["options"]).unwrap();
        let data = EncoderData::load(&root(), config).unwrap();
        let mut compared = BTreeMap::from([("closed", 0), ("open", 0)]);
        let mut numbers = 0;
        for (name, want) in wanted["jobs"].as_object().unwrap() {
            let file = read(&dir.join(name));
            let want = want.as_array().unwrap();
            let asked = queries(set, &file, want);
            let got = queries_records(&data, &asked, mode).unwrap();
            assert_eq!(got.len(), want.len(), "{set} {name}");
            for (record, want) in got.iter().zip(want) {
                let value: Value = serde_json::from_str(&record.jcs).unwrap();
                let digest = value["value"]["query_sha256"].as_str();
                assert!(digest.is_some(), "{set} {name}: {}", record.jcs);
                assert_eq!(digest, want[1].as_str(), "{set} {name} line {}", want[0]);
                *compared
                    .get_mut(file["team_sheets"].as_str().unwrap())
                    .unwrap() += 1;
            }
            // The control: another number in one row is another input.
            let Some(position) = asked.iter().position(|query| numbered(query).is_some()) else {
                continue;
            };
            numbers += 1;
            if numbers == 1 {
                let mut query = asked[position].clone();
                let at = numbered(&query).unwrap();
                query.features.as_mut().unwrap()["rows"][at]["min_ppm"] = Value::from(0);
                let other = queries_records(&data, &[query], mode).unwrap();
                let value: Value = serde_json::from_str(&other[0].jcs).unwrap();
                assert_ne!(
                    value["value"]["query_sha256"], want[position][1],
                    "a changed row would pass unseen"
                );
            }
        }
        println!("{set}: {compared:?} equal inputs, {numbers} files with numbers");
        assert!(numbers > 0);
        assert!(compared.values().all(|n| *n > 50), "{compared:?}");
    }
}
