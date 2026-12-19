//! The `opponent_sheet` gate of the native encoder: the Rust encoder under the sheet option against the Python
//! `Encoder` (through `scripts/native_encoder_subset.py`), bit for bit, on the decision jobs (the A1 and A2 pairs and
//! the golden choice corpus, each with the block of `sheet/blocks.json`, which `scripts/native_encoder_sheet.py`
//! builds from the query's own channel) and the hand-written cases of `sheet/cases/` (every refusal of the encoder and
//! of the block reader). `sheet/<set>.json` holds the SHA-256 of the JCS record (per-tensor SHA-256 and whole-query
//! digest) of each query, plain and read as a value-only query.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::collections::BTreeMap;
use std::path::PathBuf;

use areneon_observe::corpus;
use areneon_observe::encoder_driver::{
    EncoderData, Mode, OwnedQuery, case_queries, choice_query, pair_queries, queries_records,
};
use areneon_observe::encoder_options::config_with;
use areneon_observe::history_driver::Record;
use areneon_observe::jcs::canonicalize;
use areneon_observe_core::encoder::{Config, Layout};
use serde_json::Value;
use sha2::{Digest, Sha256};

const GATE: &str = "fixtures/native-observation/encoder-view";
/// The hand-written cases of `sheet/cases/`: a new case is an edit to this count and to the fixtures.
const SHEET_CASES: usize = 10;
/// The sets of `sheet/`: a new set is an edit to this list and to the fixtures.
const SHEET_SETS: [&str; 3] = [
    "matchup-target-recent-history-damage-2-sheet",
    "matchup-target-recent-history-sheet",
    "sheet",
];
const DAMAGE_2: &str = "probe-damage/2";
const ARRAYS: [&str; 4] = ["threats", "speeds", "own_priorities", "foe_priorities"];

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

/// The corpus directory of the live format, named by the active regulation record.
fn format_dir() -> String {
    let active = read("config/regulation/active.json");
    let id = active["format_id"].as_str().expect("the active format id");
    format!("fixtures/showdown/{id}")
}

fn read(path: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(root().join(path)).unwrap()).unwrap()
}

fn harness() -> Config {
    Config::new(4, 4, 4, 6, 4, 500.0, 100.0).unwrap()
}

fn json_files(dir: &str) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(root().join(dir))
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|n| {
            std::path::Path::new(n)
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("json"))
        })
        .collect();
    names.sort();
    names
}

fn digest(record: &Record) -> String {
    let parsed: Value = serde_json::from_str(&record.jcs).unwrap();
    assert_eq!(canonicalize(&parsed).unwrap(), record.jcs, "not canonical");
    corpus::hex(&Sha256::digest(record.jcs.as_bytes()))
}

type Jobs = Vec<(String, Vec<Record>)>;
type Digests = BTreeMap<String, Vec<(i64, String)>>;

fn lists(value: &Value) -> Digests {
    value
        .as_object()
        .unwrap()
        .iter()
        .map(|(key, list)| {
            let pairs = list
                .as_array()
                .unwrap()
                .iter()
                .map(|p| (p[0].as_i64().unwrap(), p[1].as_str().unwrap().to_owned()))
                .collect();
            (key.clone(), pairs)
        })
        .collect()
}

/// A row with the reason `history_unknown` (which the damage sets lack) given `random_effect`.
fn without_history_unknown(row: &Value) -> Value {
    let mut row = row.clone();
    if row["reason"] == "history_unknown" {
        row["reason"] = Value::from("random_effect");
    }
    row
}

/// `for_set(features, "probe-damage/2")` of `scripts/native_encoder_features.py`.
fn damage_2(features: &Value) -> Value {
    let rows_of = |name: &str| -> Value {
        Value::from(
            features[name]
                .as_array()
                .unwrap()
                .iter()
                .map(without_history_unknown)
                .collect::<Vec<_>>(),
        )
    };
    let mut out = serde_json::json!({
        "feature_set": DAMAGE_2,
        "feature_set_hash": features["feature_set_hash"],
        "rows": rows_of("rows"),
    });
    for name in ARRAYS {
        out[name] = rows_of(name);
    }
    out
}

/// `queries` with the blocks of `blocks` (a null for a query the reference has no block for) and, with `rows`, the
/// `probe-damage/2` rows.
fn with_blocks(
    mut queries: Vec<OwnedQuery>,
    blocks: &Value,
    rows: Option<&Value>,
) -> Vec<OwnedQuery> {
    let blocks = blocks.as_array().unwrap();
    assert_eq!(queries.len(), blocks.len());
    for (at, (query, found)) in queries.iter_mut().zip(blocks).enumerate() {
        if !found.is_null() {
            query.sheet_sent = true;
            query.sheet = Some(found.clone());
        }
        if let Some(rows) = rows {
            let found = &rows.as_array().unwrap()[at];
            if !found.is_null() {
                query.features_sent = true;
                query.features = Some(damage_2(found));
            }
        }
    }
    queries
}

/// Every job of the sheet gate under a set in `mode`: the decision jobs with their blocks (and rows, under a set with
/// `candidate_features`) and, under the other sets, the hand-written cases.
fn run_jobs(config: Config, with_rows: bool, mode: Mode) -> Jobs {
    let data = EncoderData::load(&root(), config).unwrap();
    let blocks = read(&format!("{GATE}/sheet/blocks.json"));
    let blocks = &blocks["blocks"];
    let rows = read(&format!("{GATE}/features/rows.json"));
    let rows = &rows["rows"];
    let mut jobs: Jobs = Vec::new();
    let format_dir = format_dir();
    let pairs_path = format!("{format_dir}/a2-pairs.json");
    let pairs = read(&pairs_path);
    for side in ["a1", "a2"] {
        let key = format!("pairs-{side}");
        let forms = with_blocks(
            pair_queries(&pairs, side).unwrap(),
            &blocks[&key],
            with_rows.then(|| &rows[&key]),
        );
        jobs.push((
            format!("{pairs_path}|{side}"),
            queries_records(&data, &forms, mode).unwrap(),
        ));
    }
    let channel_lines = read(&format!("{format_dir}/choice-channels/channels.json"));
    for name in json_files(&format!("{format_dir}/choices")) {
        let path = format!("{format_dir}/choices/{name}");
        let case = read(&path);
        let query = choice_query(&case, &channel_lines[&name]["lines"]).unwrap();
        let seat = case["player"].as_str().unwrap();
        let key = format!("choice-{}", name.strip_suffix(".json").unwrap());
        let forms = with_blocks(vec![query], &blocks[&key], with_rows.then(|| &rows[&key]));
        jobs.push((
            format!("{path}|{seat}"),
            queries_records(&data, &forms, mode).unwrap(),
        ));
    }
    if !with_rows {
        let case_files = json_files(&format!("{GATE}/sheet/cases"));
        assert_eq!(
            case_files.len(),
            SHEET_CASES,
            "the cases of the sheet gate are in the gate"
        );
        for name in &case_files {
            let path = format!("{GATE}/sheet/cases/{name}");
            let cases = case_queries(&read(&path)).unwrap();
            jobs.push((
                format!("{path}|q"),
                queries_records(&data, &cases, mode).unwrap(),
            ));
        }
    }
    jobs
}

fn mismatches(jobs: &Jobs, want: &Digests) -> Vec<String> {
    let mut keys: Vec<&String> = jobs.iter().map(|(key, _)| key).collect();
    keys.sort();
    let wanted: Vec<&String> = want.keys().collect();
    assert_eq!(
        keys, wanted,
        "the jobs of the gate are the fixtures' entries"
    );
    let mut found = Vec::new();
    for (key, got) in jobs {
        let reference = &want[key];
        if got.len() != reference.len() {
            found.push(format!(
                "{key}: {} records, the reference has {}",
                got.len(),
                reference.len()
            ));
        }
        for (rust, (index, hash)) in got.iter().zip(reference) {
            if i64::try_from(rust.index).ok() != Some(*index) || &digest(rust) != hash {
                let shown: String = rust.jcs.chars().take(1500).collect();
                found.push(format!("{key} record {index}: {shown}"));
                break;
            }
        }
    }
    found
}

fn sets() -> Vec<(String, Value)> {
    let names = json_files(&format!("{GATE}/sheet"));
    let stems: Vec<&str> = names
        .iter()
        .filter(|n| *n != "blocks.json")
        .map(|n| n.strip_suffix(".json").unwrap())
        .collect();
    assert_eq!(stems, SHEET_SETS, "the sheet sets of the gate");
    stems
        .iter()
        .map(|stem| {
            (
                (*stem).to_owned(),
                read(&format!("{GATE}/sheet/{stem}.json")),
            )
        })
        .collect()
}

fn has_rows(set: &Value) -> bool {
    set["options"].get("candidate_features").is_some()
}

#[test]
fn a_sheet_set_has_the_references_identity() {
    let data = EncoderData::load(&root(), harness()).unwrap();
    for (name, set) in sets() {
        let config = config_with(harness(), &set["options"]).unwrap();
        let layout = Layout::of(&data.complete(config)).unwrap();
        let widths = [
            layout.mon_cat,
            layout.mon_num,
            layout.field_cat,
            layout.field_num,
            layout.cand_cat,
            layout.cand_num,
            layout.cand_tok,
        ];
        let want: Vec<usize> = set["layout"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| usize::try_from(w.as_u64().unwrap()).unwrap())
            .collect();
        assert_eq!(widths.to_vec(), want, "{name}");
        assert_eq!(
            set["encoder_version"],
            data.version_of(&config).unwrap(),
            "{name}"
        );
    }
}

#[test]
fn every_sheet_set_equals_the_reference_on_every_job() {
    let plain = Mode {
        value_only: false,
        query_digest: true,
    };
    let only = Mode {
        value_only: true,
        query_digest: true,
    };
    let mut compared = 0;
    let mut values = 0;
    let mut found = Vec::new();
    for (name, set) in sets() {
        let config = config_with(harness(), &set["options"]).unwrap();
        let rows = has_rows(&set);
        let jobs = run_jobs(config, rows, plain);
        compared += jobs.iter().map(|(_, got)| got.len()).sum::<usize>();
        values += jobs
            .iter()
            .flat_map(|(_, got)| got)
            .filter(|r| r.jcs.contains("\"value\""))
            .count();
        found.extend(
            mismatches(&jobs, &lists(&set["records"]))
                .into_iter()
                .map(|m| format!("{name}: {m}")),
        );
        let jobs = run_jobs(config, rows, only);
        compared += jobs.iter().map(|(_, got)| got.len()).sum::<usize>();
        found.extend(
            mismatches(&jobs, &lists(&set["value_only"]))
                .into_iter()
                .map(|m| format!("{name} value-only: {m}")),
        );
        // A value-only query under the option is refused by the reference's message: the sheet is read into token
        // columns.
        assert!(
            jobs.iter().flat_map(|(_, got)| got).any(|r| r.jcs.contains(
                "this encoder fills token or field columns from candidate_features or opponent_sheet"
            )),
            "{name}: a value-only query under opponent_sheet is refused"
        );
    }
    let shown: Vec<&String> = found.iter().take(3).collect();
    assert!(
        found.is_empty(),
        "{} mismatches, first: {shown:#?}",
        found.len()
    );
    assert!(compared > 900, "{compared} records compared");
    assert!(values > 300, "{values} values compared");
}

/// A planted one-digit difference in the reference's digests is found, so a passing gate is not an empty comparison.
#[test]
fn a_planted_difference_in_a_sheet_record_is_caught() {
    let (_, set) = sets().pop().unwrap();
    let config = config_with(harness(), &set["options"]).unwrap();
    let mode = Mode {
        value_only: false,
        query_digest: true,
    };
    let jobs = run_jobs(config, false, mode);
    let mut want = lists(&set["records"]);
    want.retain(|key, _| jobs.iter().any(|(job, _)| job == key));
    assert!(mismatches(&jobs, &want).is_empty());
    let planted = want
        .values_mut()
        .flat_map(|list| list.iter_mut())
        .map(|(_, hash)| hash)
        .next()
        .unwrap();
    let flipped = if planted.starts_with('0') { "1" } else { "0" };
    planted.replace_range(..1, flipped);
    assert_eq!(mismatches(&jobs, &want).len(), 1);
}

/// A block of a query is read only under the option, and an encoder with the option needs one.
#[test]
fn the_block_is_read_only_under_the_option() {
    let case = read(&format!(
        "{GATE}/sheet/cases/a-block-the-encoder-refuses.json"
    ));
    let queries = case_queries(&case).unwrap();
    let with = EncoderData::load(
        &root(),
        config_with(
            harness(),
            &serde_json::json!({
                "opponent_sheet": {
                    "feature_set": "opponent-sheet/1",
                    "feature_set_hash": "c0ba696100000000000000000000000000000000000000000000000000000000"
                }
            }),
        )
        .unwrap(),
    )
    .unwrap();
    let records = queries_records(&with, &queries, Mode::default()).unwrap();
    assert!(
        records[0].jcs.contains("which this encoder needs"),
        "{}",
        records[0].jcs
    );
    assert!(records[10].jcs.contains("\"value\""), "{}", records[10].jcs);
    let without = EncoderData::load(&root(), harness()).unwrap();
    let records = queries_records(&without, &queries, Mode::default()).unwrap();
    assert!(
        records[10].jcs.contains("opponent_sheet") && records[10].jcs.contains("refusal"),
        "{}",
        records[10].jcs
    );
}
