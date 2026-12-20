//! The `candidate_features` gate of ADR-033 steps A6 and A5b: the Rust encoder under `probe-outcome/1` and
//! `probe-damage/1` and `/2` against the Python
//! `Encoder` (through `scripts/native_encoder_subset.py`), bit for bit, on every decision of every channel corpus
//! (a query with no candidates and empty rows), the A1 and A2 pairs and the golden choice corpus (each with the rows of
//! `features/rows.json`, which `scripts/native_encoder_features.py` builds from the query's own channel) and the
//! hand-written cases of `features/cases/` (every refusal of the reader). `features/<set>.json` holds the SHA-256 of
//! the JCS record (per-tensor SHA-256 and whole-query digest) of each query, plain and read as a value-only query.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::collections::BTreeMap;
use std::path::PathBuf;

use areneon_observe::corpus::{self, Kind};
use areneon_observe::encoder_driver::{
    EncoderData, Mode, OwnedQuery, case_queries, choice_query, file_records, pair_queries,
    queries_records,
};
use areneon_observe::encoder_options::config_with;
use areneon_observe::history_driver::Record;
use areneon_observe::jcs::canonicalize;
use areneon_observe_core::View;
use areneon_observe_core::encoder::{Config, Layout};
use serde_json::Value;
use sha2::{Digest, Sha256};

const GATE: &str = "fixtures/native-observation/encoder-view";
/// The active format's golden directory, relative to the repository root.
static FORMAT_DIR: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
    format!(
        "fixtures/showdown/{}",
        areneon_observe::active::format_id().unwrap()
    )
});
/// The hand-written cases of `features/cases/` (the `probe-outcome/1` sets): a new case is an edit to this count and
/// to the fixtures.
const FEATURE_CASES: usize = 32;
/// The hand-written cases of `features/cases-damage/` (the `probe-damage/1` and `/2` sets).
const DAMAGE_CASES: usize = 16;
/// The sets of `features/`: a new set is an edit to this list and to the fixtures.
const FEATURE_SETS: [&str; 6] = [
    "damage-1",
    "damage-2",
    "matchup-recent-history-outcome",
    "matchup-target-recent-history-damage-2",
    "matchup-target-recent-history-outcome",
    "outcome",
];
const OUTCOME_SET: &str = "probe-outcome/1";
const ARRAYS: [&str; 4] = ["threats", "speeds", "own_priorities", "foe_priorities"];

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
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

/// `for_set` of `scripts/native_encoder_features.py`: the `probe-outcome/1` object of a query as the object of the
/// feature set `set` (`probe-damage/1`: the rows; `/2`: and the four arrays; neither has outcomes).
fn for_set(features: &Value, set: &str) -> Value {
    if set == OUTCOME_SET || features.is_null() {
        return features.clone();
    }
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
        "feature_set": set,
        "feature_set_hash": features["feature_set_hash"],
        "rows": rows_of("rows"),
    });
    if set == "probe-damage/2" {
        for name in ARRAYS {
            out[name] = rows_of(name);
        }
    }
    out
}

/// `queries` with the rows of `rows` under `set` (a list with a null for a query the reference has no rows for).
fn with_rows(mut queries: Vec<OwnedQuery>, rows: &Value, set: &str) -> Vec<OwnedQuery> {
    let rows = rows.as_array().unwrap();
    assert_eq!(queries.len(), rows.len());
    for (query, found) in queries.iter_mut().zip(rows) {
        if !found.is_null() {
            query.features_sent = true;
            query.features = Some(for_set(found, set));
        }
    }
    queries
}

/// Every job of the feature gate under the feature set `feature_set` in `mode`: the channel corpora (`channels`) and the jobs
/// with queries of their own.
fn run_jobs(config: Config, feature_set: &str, mode: Mode, channels: bool, queries: bool) -> Jobs {
    let files = corpus::list(&root()).unwrap();
    let data = EncoderData::load(&root(), config).unwrap();
    let mut jobs: Jobs = Vec::new();
    if channels {
        for job in corpus::jobs(&files, &[View::Reducer], None)
            .iter()
            .filter(|j| j.corpus != "reduced")
        {
            assert!(
                files
                    .iter()
                    .any(|f| f.path == job.file && f.kind == Kind::Channels)
            );
            let records = file_records(&data, &root().join(&job.file), &job.seat, mode).unwrap();
            jobs.push((format!("{}|{}", job.file, job.seat), records));
        }
    }
    if !queries {
        return jobs;
    }
    let rows = read(&format!("{GATE}/features/rows.json"));
    let rows = &rows["rows"];
    let pairs_path = format!("{}/a2-pairs.json", FORMAT_DIR.as_str());
    let pairs = read(&pairs_path);
    for side in ["a1", "a2"] {
        let forms = with_rows(
            pair_queries(&pairs, side).unwrap(),
            &rows[format!("pairs-{side}")],
            feature_set,
        );
        jobs.push((
            format!("{pairs_path}|{side}"),
            queries_records(&data, &forms, mode).unwrap(),
        ));
    }
    let channel_lines = read(&format!(
        "{}/choice-channels/channels.json",
        FORMAT_DIR.as_str()
    ));
    for name in json_files(&format!("{}/choices", FORMAT_DIR.as_str())) {
        let path = format!("{}/choices/{name}", FORMAT_DIR.as_str());
        let case = read(&path);
        let query = choice_query(&case, &channel_lines[&name]["lines"]).unwrap();
        let seat = case["player"].as_str().unwrap();
        let stem = name.strip_suffix(".json").unwrap();
        let forms = with_rows(vec![query], &rows[format!("choice-{stem}")], feature_set);
        jobs.push((
            format!("{path}|{seat}"),
            queries_records(&data, &forms, mode).unwrap(),
        ));
    }
    let (cases_dir, case_count) = if feature_set == OUTCOME_SET {
        ("cases", FEATURE_CASES)
    } else {
        ("cases-damage", DAMAGE_CASES)
    };
    let case_files = json_files(&format!("{GATE}/features/{cases_dir}"));
    assert_eq!(
        case_files.len(),
        case_count,
        "the cases of the feature sets are in the gate"
    );
    for name in &case_files {
        let path = format!("{GATE}/features/{cases_dir}/{name}");
        let cases = case_queries(&read(&path)).unwrap();
        jobs.push((
            format!("{path}|q"),
            queries_records(&data, &cases, mode).unwrap(),
        ));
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

/// The feature set a set of the gate names.
fn set_name(set: &Value) -> String {
    set["options"]["candidate_features"]["feature_set"]
        .as_str()
        .unwrap()
        .to_owned()
}

fn sets() -> Vec<(String, Value)> {
    let names = json_files(&format!("{GATE}/features"));
    let stems: Vec<&str> = names
        .iter()
        .filter(|n| *n != "rows.json")
        .map(|n| n.strip_suffix(".json").unwrap())
        .collect();
    assert_eq!(stems, FEATURE_SETS, "the feature sets of the gate");
    stems
        .iter()
        .map(|stem| {
            (
                (*stem).to_owned(),
                read(&format!("{GATE}/features/{stem}.json")),
            )
        })
        .collect()
}

#[test]
fn a_feature_set_has_the_references_identity() {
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
fn every_feature_set_equals_the_reference_on_every_job() {
    let plain = Mode {
        value_only: false,
        query_digest: true,
    };
    let only = Mode {
        value_only: true,
        query_digest: true,
    };
    let mut compared = 0;
    let mut found = Vec::new();
    for (name, set) in sets() {
        let config = config_with(harness(), &set["options"]).unwrap();
        let feature_set = set_name(&set);
        let jobs = run_jobs(config, &feature_set, plain, true, true);
        compared += jobs.iter().map(|(_, got)| got.len()).sum::<usize>();
        found.extend(
            mismatches(&jobs, &lists(&set["records"]))
                .into_iter()
                .map(|m| format!("{name}: {m}")),
        );
        let jobs = run_jobs(config, &feature_set, only, false, true);
        compared += jobs.iter().map(|(_, got)| got.len()).sum::<usize>();
        found.extend(
            mismatches(&jobs, &lists(&set["value_only"]))
                .into_iter()
                .map(|m| format!("{name} value-only: {m}")),
        );
        // A value-only query under the option is refused by the reference's message, for every query with rows: the
        // sets with the four arrays put rows on the tokens, `probe-damage/1` refuses the rows it carries.
        let message = if feature_set == "probe-damage/1" {
            "a value-only query carries no candidates, candidate_features or opponent_sheet"
        } else {
            "this encoder fills token or field columns from candidate_features or opponent_sheet"
        };
        assert!(
            jobs.iter()
                .flat_map(|(_, got)| got)
                .any(|r| r.jcs.contains(message)),
            "{name}: a value-only query under candidate_features is refused"
        );
    }
    let shown: Vec<&String> = found.iter().take(3).collect();
    assert!(
        found.is_empty(),
        "{} mismatches, first: {shown:#?}",
        found.len()
    );
    assert!(compared > 20000, "{compared} records compared");
}

/// A planted one-digit difference in the reference's digests is found, so a passing gate is not an empty comparison.
#[test]
fn a_planted_difference_in_a_feature_record_is_caught() {
    let (_, set) = sets().remove(0);
    let config = config_with(harness(), &set["options"]).unwrap();
    let mode = Mode {
        value_only: false,
        query_digest: true,
    };
    let jobs = run_jobs(config, &set_name(&set), mode, false, true);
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

/// Rows of a query that carries none under the option are refused, and an option-less encoder takes no rows.
#[test]
fn the_rows_are_read_only_under_the_option() {
    let case = read(&format!("{GATE}/features/cases/the-synthesized-rows.json"));
    let queries = case_queries(&case).unwrap();
    let (_, set) = sets()
        .into_iter()
        .find(|(name, _)| name == "outcome")
        .unwrap();
    let with =
        EncoderData::load(&root(), config_with(harness(), &set["options"]).unwrap()).unwrap();
    let records = queries_records(&with, &queries, Mode::default()).unwrap();
    assert!(records[0].jcs.contains("\"value\""), "{}", records[0].jcs);
    let without = EncoderData::load(&root(), harness()).unwrap();
    let records = queries_records(&without, &queries, Mode::default()).unwrap();
    assert!(
        records[0].jcs.contains("candidate_features") && records[0].jcs.contains("refusal"),
        "{}",
        records[0].jcs
    );
}
