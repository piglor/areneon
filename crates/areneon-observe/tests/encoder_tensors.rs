//! The encoder-view gate row of ADR-033 section 8 (step A3): the Rust encoder against the Python `Encoder` /
//! `EncoderSession` (through `scripts/native_encoder_subset.py`) on every decision of every channel corpus, the
//! A1 and A2 pairs, the golden choice corpus and the hand-written cases, without Python.
//! `fixtures/native-observation/encoder-view/` holds the reference's data and the SHA-256 of the JCS bytes of each
//! record it gives (`scripts/native_encoder_gate.py`, held fresh by a pytest test); a record carries the SHA-256 of each
//! tensor's exact bytes, so the comparison is bit for bit.
//!
//! Step A3b adds, beside `expected.json` (unchanged): `expected-query.json` (the whole-query digest of every record, and
//! the records of the jobs with candidates read as `value_only`), `option-sets.json` (the encoder option sets, their
//! refusals or layout and `encoder_version`) and `digest-vectors.json` (the digest of tensors given as bytes).
//!
//! Step A3c adds `options/<set>.json`, one file per option set the native encoder takes besides the option-less one
//! (`candidate_matchup`, `candidate_target`, `recent_history`, singly and combined): the set's `encoder_version` and
//! widths, and the digest of the record (per-tensor SHA-256 and whole-query digest) of every query of every job, plain
//! and read as `value_only`.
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
    EncoderData, Mode, case_queries, choice_query, encoder_version, file_records, pair_queries,
    queries_records,
};
use areneon_observe::encoder_options::config_with;
use areneon_observe::history_driver::Record;
use areneon_observe::jcs::canonicalize;
use areneon_observe::query_digest::{Data, DigestError, Tensor, query_digest};
use areneon_observe_core::View;
use areneon_observe_core::encoder::options::Options;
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
/// The hand-written case files of the gate: a new case is an edit to this count and to the fixtures.
const HAND_WRITTEN_CASES: usize = 44;
/// The hand-written cases of the options' own columns (`option-cases/`), read under an option set only.
const OPTION_CASES: usize = 6;
/// The option sets of `options/`: a new set is an edit to this list and to the fixtures.
const PORTED_SETS: [&str; 10] = [
    "history",
    "matchup",
    "matchup-recent",
    "matchup-recent-history",
    "matchup-target",
    "matchup-target-recent",
    "matchup-target-recent-history",
    "recent",
    "target",
    "target-recent",
];

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn read(path: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(root().join(path)).unwrap()).unwrap()
}

/// The option-less configuration of the harness (`HARNESS_CONFIG` of `scripts/native_encoder_subset.py`).
fn harness() -> Config {
    Config::new(4, 4, 4, 6, 4, 500.0, 100.0).unwrap()
}

fn expected() -> BTreeMap<String, Vec<(i64, String)>> {
    let value = read(&format!("{GATE}/expected.json"));
    value["records"]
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

/// The digest of a record's JCS bytes; the bytes must already be canonical.
fn digest(record: &Record) -> String {
    let parsed: Value = serde_json::from_str(&record.jcs).unwrap();
    assert_eq!(canonicalize(&parsed).unwrap(), record.jcs, "not canonical");
    corpus::hex(&Sha256::digest(record.jcs.as_bytes()))
}

/// The digest of a record's JCS bytes without its `query_sha256`, and that whole-query digest (None for a refusal).
fn split(record: &Record) -> (String, Option<String>) {
    let mut parsed: Value = serde_json::from_str(&record.jcs).unwrap();
    assert_eq!(canonicalize(&parsed).unwrap(), record.jcs, "not canonical");
    let query = parsed
        .get_mut("value")
        .and_then(Value::as_object_mut)
        .and_then(|value| value.remove("query_sha256"))
        .map(|found| found.as_str().unwrap().to_owned());
    let bytes = canonicalize(&parsed).unwrap();
    (corpus::hex(&Sha256::digest(bytes.as_bytes())), query)
}

/// The `[index, text or null]` lists of a file by job key.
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
                .map(|p| (p[0].as_i64().unwrap(), p[1].as_str().map(str::to_owned)))
                .collect();
            (key.clone(), pairs)
        })
        .collect()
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

#[test]
fn the_data_pins_the_reference_identity() {
    let data = read(&format!("{GATE}/data.json"));
    let encoder = EncoderData::load(&root(), harness()).unwrap();
    assert_eq!(data["encoder_version"], encoder.version().unwrap());
    assert_eq!(
        data["attribute_digest"],
        areneon_observe::encoder_driver::attribute_digest(encoder.table()).unwrap()
    );
    let table = std::fs::read(root().join(FORMAT_DIR.as_str()).join("engine-data-2.json")).unwrap();
    assert_eq!(
        data["engine_data_sha256"],
        corpus::hex(&Sha256::digest(&table))
    );
    let reducer =
        std::fs::read(root().join("fixtures/native-observation/reducer-view/data.json")).unwrap();
    assert_eq!(
        data["reducer_view_data_sha256"],
        corpus::hex(&Sha256::digest(&reducer))
    );
    assert_eq!(
        data["encoder_format"],
        areneon_observe::encoder_driver::ENCODER_FORMAT
    );
}

/// The release identity's `encoder_version` of the harness configuration over the active format's table.
#[test]
fn the_harness_encoder_version_is_the_committed_one() {
    let table = read(&format!("{}/engine-data-2.json", FORMAT_DIR.as_str()));
    let want = read("config/native-observation/bit-equality.json");
    assert_eq!(
        want["encoder_versions"]["harness-default"],
        encoder_version(&table, &harness(), None).unwrap()
    );
}

type Jobs = Vec<(String, Vec<Record>)>;
/// `[index, text or null]` per record of each job.
type Digests = BTreeMap<String, Vec<(i64, Option<String>)>>;

/// Every job of the gate in `mode`: the channel corpora (`channels`) and the jobs with queries of their own (`queries`).
fn run_jobs(config: Config, mode: Mode, channels: bool, queries: bool) -> Jobs {
    let files = corpus::list(&root()).unwrap();
    let mut jobs: Jobs = Vec::new();
    let data = EncoderData::load(&root(), config).unwrap();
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
    // The A1 and A2 forms of the pairs file.
    let pairs_path = format!("{}/a2-pairs.json", FORMAT_DIR.as_str());
    let pairs = read(&pairs_path);
    for side in ["a1", "a2"] {
        let forms = pair_queries(&pairs, side).unwrap();
        jobs.push((
            format!("{pairs_path}|{side}"),
            queries_records(&data, &forms, mode).unwrap(),
        ));
    }
    // The golden choice corpus: the player's channel up to the request and every candidate.
    let channel_lines = read(&format!(
        "{}/choice-channels/channels.json",
        FORMAT_DIR.as_str()
    ));
    for name in json_files(&format!("{}/choices", FORMAT_DIR.as_str())) {
        let path = format!("{}/choices/{name}", FORMAT_DIR.as_str());
        let case = read(&path);
        let query = choice_query(&case, &channel_lines[&name]["lines"]).unwrap();
        let seat = case["player"].as_str().unwrap();
        jobs.push((
            format!("{path}|{seat}"),
            queries_records(&data, &[query], mode).unwrap(),
        ));
    }
    // The hand-written cases.
    let case_files = json_files(&format!("{GATE}/cases"));
    assert_eq!(
        case_files.len(),
        HAND_WRITTEN_CASES,
        "the hand-written cases are in the gate"
    );
    for name in &case_files {
        let path = format!("{GATE}/cases/{name}");
        let cases = case_queries(&read(&path)).unwrap();
        jobs.push((
            format!("{path}|q"),
            queries_records(&data, &cases, mode).unwrap(),
        ));
    }
    if config.options == Options::default() {
        return jobs;
    }
    let option_files = json_files(&format!("{GATE}/option-cases"));
    assert_eq!(
        option_files.len(),
        OPTION_CASES,
        "the cases of the options are in the gate"
    );
    for name in &option_files {
        let path = format!("{GATE}/option-cases/{name}");
        let cases = case_queries(&read(&path)).unwrap();
        jobs.push((
            format!("{path}|q"),
            queries_records(&data, &cases, mode).unwrap(),
        ));
    }
    jobs
}

/// The jobs whose records differ from `want` (`(index, digest)` per record, both directions of the keys).
fn mismatches(
    jobs: &Jobs,
    want: &Digests,
    pick: impl Fn(&Record) -> Option<String>,
) -> Vec<String> {
    let mut keys: Vec<&String> = jobs.iter().map(|(key, _)| key).collect();
    keys.sort();
    let wanted: Vec<&String> = want.keys().collect();
    assert_eq!(
        keys, wanted,
        "the jobs of the gate are the entries of the gate fixtures"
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
            if i64::try_from(rust.index).ok() != Some(*index) || pick(rust) != *hash {
                let shown: String = rust.jcs.chars().take(1500).collect();
                found.push(format!("{key} record {index}: {shown}"));
                break;
            }
        }
    }
    found
}

#[test]
fn the_rust_encoder_equals_the_reference_on_every_job() {
    let want: Digests = expected()
        .into_iter()
        .map(|(key, list)| {
            let pairs = list.into_iter().map(|(i, hash)| (i, Some(hash))).collect();
            (key, pairs)
        })
        .collect();
    // The records are the A3a ones and carry the whole-query digest beside them.
    let mode = Mode {
        value_only: false,
        query_digest: true,
    };
    let jobs = run_jobs(harness(), mode, true, true);
    let found = mismatches(&jobs, &want, |record| Some(split(record).0));
    let records: usize = jobs.iter().map(|(_, got)| got.len()).sum();
    assert!(records > 3000, "{records} records compared");
    let shown: Vec<&String> = found.iter().take(3).collect();
    assert!(
        found.is_empty(),
        "{} mismatches, first: {shown:#?}",
        found.len()
    );
}

#[test]
fn the_whole_query_digest_equals_the_reference_on_every_record() {
    let want = lists(&read(&format!("{GATE}/expected-query.json"))["digests"]);
    let mode = Mode {
        value_only: false,
        query_digest: true,
    };
    let jobs = run_jobs(harness(), mode, true, true);
    let found = mismatches(&jobs, &want, |record| split(record).1);
    let shown: Vec<&String> = found.iter().take(3).collect();
    assert!(
        found.is_empty(),
        "{} mismatches, first: {shown:#?}",
        found.len()
    );
    let digests: usize = jobs
        .iter()
        .flat_map(|(_, got)| got)
        .filter(|record| split(record).1.is_some())
        .count();
    assert!(digests > 3000, "{digests} whole-query digests compared");
}

/// A planted one-digit difference in the reference's digests is found, so a passing gate is not an empty comparison.
#[test]
fn a_planted_difference_in_a_query_digest_is_caught() {
    let mut want = lists(&read(&format!("{GATE}/expected-query.json"))["digests"]);
    let mode = Mode {
        value_only: false,
        query_digest: true,
    };
    let jobs = run_jobs(harness(), mode, false, true);
    want.retain(|key, _| jobs.iter().any(|(job, _)| job == key));
    assert!(mismatches(&jobs, &want, |record| split(record).1).is_empty());
    let planted = want
        .values_mut()
        .flat_map(|list| list.iter_mut())
        .find_map(|(_, hash)| hash.as_mut())
        .unwrap();
    let flipped = if planted.starts_with('0') { "1" } else { "0" };
    planted.replace_range(..1, flipped);
    assert_eq!(mismatches(&jobs, &want, |record| split(record).1).len(), 1);
}

#[test]
fn a_value_only_query_equals_the_reference_on_every_job() {
    let value_only = Mode {
        value_only: true,
        query_digest: true,
    };
    // A job with candidates, read as a value-only query.
    let want = lists(&read(&format!("{GATE}/expected-query.json"))["value_only"]);
    let jobs = run_jobs(harness(), value_only, false, true);
    let found = mismatches(&jobs, &want, |record| Some(digest(record)));
    let shown: Vec<&String> = found.iter().take(3).collect();
    assert!(
        found.is_empty(),
        "{} mismatches, first: {shown:#?}",
        found.len()
    );
    assert!(
        jobs.iter().flat_map(|(_, got)| got).any(|record| record
            .jcs
            .contains("a value-only query carries no candidates")),
        "a value-only query that carries candidates is refused"
    );
    // A channel job has no candidates: value-only changes nothing.
    let plain = run_jobs(harness(), Mode::default(), true, false);
    let only = run_jobs(
        harness(),
        Mode {
            value_only: true,
            query_digest: false,
        },
        true,
        false,
    );
    assert_eq!(plain.len(), only.len());
    for ((key, a), (_, b)) in plain.iter().zip(&only) {
        let same = a
            .iter()
            .map(|r| r.jcs.clone())
            .eq(b.iter().map(|r| r.jcs.clone()));
        assert!(same, "{key}: a value-only channel query differs");
    }
}

/// What differs between the option sets of `document` and what Rust gives them; the names of the sets taken.
fn option_set_mismatches(document: &Value) -> (Vec<String>, Vec<String>) {
    let sets = document["sets"].as_array().unwrap();
    let data = EncoderData::load(&root(), harness()).unwrap();
    let (mut taken, mut found) = (Vec::new(), Vec::new());
    for set in sets {
        let name = set["name"].as_str().unwrap();
        match config_with(harness(), &set["options"]) {
            Ok(config) => {
                taken.push(name.to_owned());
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
                if set.get("refusal").is_some() || widths.to_vec() != want {
                    found.push(format!("{name}: the widths or the refusal"));
                }
                if set["encoder_version"] != data.version_of(&config).unwrap() {
                    found.push(format!("{name}: encoder_version"));
                }
            }
            Err(refusal) => {
                if refusal.record() != set["refusal"] || set.get("ok").is_some() {
                    found.push(format!("{name}: the refusal"));
                }
            }
        }
    }
    (taken, found)
}

#[test]
fn the_option_sets_are_refused_or_laid_out_as_the_reference_states() {
    let document = read(&format!("{GATE}/option-sets.json"));
    let sets = document["sets"].as_array().unwrap();
    assert!(sets.len() >= 40, "{} option sets", sets.len());
    let (taken, found) = option_set_mismatches(&document);
    assert!(found.is_empty(), "{found:#?}");
    let mut taken = taken;
    taken.sort();
    assert_eq!(
        taken,
        [
            "candidate_matchup",
            "candidate_matchup+candidate_target",
            "candidate_matchup+candidate_target+recent_history",
            "candidate_matchup+candidate_target+recent_history+history_facts",
            "candidate_matchup+recent_history",
            "candidate_matchup+recent_history+history_facts",
            "candidate_target",
            "candidate_target+recent_history",
            "default",
            "history_facts",
            "history_facts+recent_history",
            "lineage-combination",
            "lineage-combination-damage-2",
            "lineage-combination-damage-2-sheet",
            "lineage-combination-sheet",
            "opponent_sheet",
            "probe-damage/1",
            "probe-damage/2",
            "probe-outcome/1",
            "recent_history",
            "sheet-with-the-outcome-set",
        ],
        "the option-less set and the ported options are taken"
    );
    // The default's version is the data file's.
    assert_eq!(
        sets[0]["encoder_version"],
        read(&format!("{GATE}/data.json"))["encoder_version"]
    );
}

/// The set named `name` of an option-sets document.
fn named<'v>(document: &'v mut Value, name: &str) -> &'v mut Value {
    document["sets"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|set| set["name"] == name)
        .unwrap()
}

/// A planted difference in an option set record, in a refusal and in a taken set, is found.
#[test]
fn a_planted_difference_in_an_option_set_is_caught() {
    let mut document = read(&format!("{GATE}/option-sets.json"));
    named(&mut document, "exact_volatiles")["refusal"]["message"] =
        Value::String("a planted message".to_owned());
    let (_, found) = option_set_mismatches(&document);
    assert_eq!(found, ["exact_volatiles: the refusal"]);
    named(&mut document, "exact_volatiles")["refusal"]["message"] = Value::String(
        "encoder option exact_volatiles is not ported by the native encoder yet".to_owned(),
    );
    named(&mut document, "default")["layout"][0] = Value::from(99);
    let (_, found) = option_set_mismatches(&document);
    assert_eq!(found, ["default: the widths or the refusal"]);
    // A planted widths difference and a planted version difference of a ported option are found too.
    named(&mut document, "default")["layout"][0] = Value::from(13);
    let matchup = named(&mut document, "candidate_matchup");
    matchup["layout"][4] = Value::from(5);
    matchup["encoder_version"] = Value::String("enc1:planted".to_owned());
    let (_, found) = option_set_mismatches(&document);
    assert_eq!(
        found,
        [
            "candidate_matchup: the widths or the refusal",
            "candidate_matchup: encoder_version"
        ]
    );
}

/// A planted flipped digest in the `value_only` records of `expected-query.json` is found.
#[test]
fn a_planted_difference_in_a_value_only_record_is_caught() {
    let mode = Mode {
        value_only: true,
        query_digest: true,
    };
    let jobs = run_jobs(harness(), mode, false, true);
    let mut want = lists(&read(&format!("{GATE}/expected-query.json"))["value_only"]);
    assert!(mismatches(&jobs, &want, |record| Some(digest(record))).is_empty());
    let planted = want
        .values_mut()
        .flat_map(|list| list.iter_mut())
        .find_map(|(_, hash)| hash.as_mut())
        .unwrap();
    let flipped = if planted.starts_with('0') { "1" } else { "0" };
    planted.replace_range(..1, flipped);
    assert_eq!(
        mismatches(&jobs, &want, |record| Some(digest(record))).len(),
        1
    );
}

#[test]
fn an_option_set_that_is_refused_has_no_encoder_version_or_layout_here() {
    let data = EncoderData::load(&root(), harness()).unwrap();
    let options = areneon_observe::encoder_options::read_options(
        &serde_json::json!({"exact_volatiles": true}),
    )
    .unwrap();
    let config = Config {
        options,
        ..harness()
    };
    let why = data.version_of(&config).unwrap_err();
    assert_eq!(
        why,
        "encoder option exact_volatiles is not ported by the native encoder yet"
    );
    assert!(Layout::of(&config).is_err());
    assert!(
        EncoderData::load(&root(), config)
            .unwrap()
            .run(|_| ())
            .is_err()
    );
}

/// The option sets of `options/`: the file, its options and the identity the reference states.
fn ported_sets() -> Vec<(String, Value)> {
    let names = json_files(&format!("{GATE}/options"));
    let stems: Vec<&str> = names
        .iter()
        .map(|n| n.strip_suffix(".json").unwrap())
        .collect();
    let mut sorted = stems.clone();
    sorted.sort_unstable();
    let mut want = PORTED_SETS;
    want.sort_unstable();
    assert_eq!(sorted, want, "the option sets of the gate");
    names
        .iter()
        .map(|name| (name.clone(), read(&format!("{GATE}/options/{name}"))))
        .collect()
}

/// The `[index, digest]` lists of one of a set's two maps.
fn digests_of(set: &Value, key: &str) -> Digests {
    lists(&set[key])
}

fn widths_of(layout: &Layout) -> Vec<usize> {
    vec![
        layout.mon_cat,
        layout.mon_num,
        layout.field_cat,
        layout.field_num,
        layout.cand_cat,
        layout.cand_num,
        layout.cand_tok,
    ]
}

#[test]
fn a_ported_option_set_has_the_references_identity() {
    let data = EncoderData::load(&root(), harness()).unwrap();
    for (name, set) in ported_sets() {
        let config = config_with(harness(), &set["options"]).unwrap();
        let want: Vec<usize> = set["layout"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| usize::try_from(w.as_u64().unwrap()).unwrap())
            .collect();
        assert_eq!(
            widths_of(&Layout::of(&data.complete(config)).unwrap()),
            want,
            "{name}"
        );
        assert_eq!(
            set["encoder_version"],
            data.version_of(&config).unwrap(),
            "{name}"
        );
        // The version differs from the option-less one and from every other set's.
        assert_ne!(
            set["encoder_version"],
            read(&format!("{GATE}/data.json"))["encoder_version"]
        );
    }
    let versions: std::collections::BTreeSet<String> = ported_sets()
        .iter()
        .map(|(_, set)| set["encoder_version"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(versions.len(), PORTED_SETS.len());
}

/// The jobs whose records differ from the reference's for one ported option set, plain and as value-only queries,
/// and the number of records compared.
fn ported_mismatches(name: &str, set: &Value) -> (Vec<String>, usize) {
    let config = config_with(harness(), &set["options"]).unwrap();
    let mode = Mode {
        value_only: false,
        query_digest: true,
    };
    let jobs = run_jobs(config, mode, true, true);
    let mut compared: usize = jobs.iter().map(|(_, got)| got.len()).sum();
    let mut found: Vec<String> =
        mismatches(&jobs, &digests_of(set, "records"), |r| Some(digest(r)))
            .into_iter()
            .map(|m| format!("{name}: {m}"))
            .collect();
    let only = Mode {
        value_only: true,
        query_digest: true,
    };
    let jobs = run_jobs(config, only, false, true);
    compared += jobs.iter().map(|(_, got)| got.len()).sum::<usize>();
    found.extend(
        mismatches(&jobs, &digests_of(set, "value_only"), |r| Some(digest(r)))
            .into_iter()
            .map(|m| format!("{name} value-only: {m}")),
    );
    // A channel job has no candidates: value-only changes nothing.
    let plain = run_jobs(config, Mode::default(), true, false);
    let same = run_jobs(
        config,
        Mode {
            value_only: true,
            query_digest: false,
        },
        true,
        false,
    );
    assert_eq!(plain.len(), same.len());
    for ((key, a), (_, b)) in plain.iter().zip(&same) {
        let equal = a
            .iter()
            .map(|r| r.jcs.clone())
            .eq(b.iter().map(|r| r.jcs.clone()));
        assert!(equal, "{name} {key}: a value-only channel query differs");
    }
    (found, compared)
}

#[test]
fn every_ported_option_set_equals_the_reference_on_every_job() {
    let mut compared = 0;
    let mut found = Vec::new();
    for (name, set) in ported_sets() {
        let (more, count) = ported_mismatches(&name, &set);
        found.extend(more);
        compared += count;
    }
    assert!(
        compared > PORTED_SETS.len() * 7000,
        "{compared} records compared"
    );
    let shown: Vec<&String> = found.iter().take(3).collect();
    assert!(
        found.is_empty(),
        "{} mismatches, first: {shown:#?}",
        found.len()
    );
}

/// A planted flipped digest in an option set's records, and in its value-only records, is found.
#[test]
fn a_planted_difference_in_an_option_set_run_is_caught() {
    let (name, mut set) = ported_sets().into_iter().next().unwrap();
    assert!(ported_mismatches(&name, &set).0.is_empty());
    for key in ["records", "value_only"] {
        let job = set[key].as_object().unwrap().keys().next().unwrap().clone();
        let text = set[key][job.as_str()][0][1].as_str().unwrap().to_owned();
        let flipped = if text.starts_with('0') { "1" } else { "0" };
        let rest: String = text.chars().skip(1).collect();
        set[key][job.as_str()][0][1] = Value::String(format!("{flipped}{rest}"));
        let (found, _) = ported_mismatches(&name, &set);
        assert_eq!(found.len(), 1, "{key}: {found:#?}");
        assert!(found[0].starts_with(&name));
        // Restore it for the next key.
        set[key][job.as_str()][0][1] = Value::String(text);
    }
}

fn bytes_of(hex: &str) -> Vec<u8> {
    hex.as_bytes()
        .chunks(2)
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}

#[test]
fn the_digest_of_the_vectors_is_the_references() {
    let document = read(&format!("{GATE}/digest-vectors.json"));
    let vectors = document["vectors"].as_array().unwrap();
    assert!(vectors.len() >= 8);
    let mut seen = std::collections::BTreeSet::new();
    for vector in vectors {
        let name = vector["name"].as_str().unwrap();
        let mut ints: Vec<Vec<i64>> = Vec::new();
        let mut floats: Vec<Vec<f32>> = Vec::new();
        let mut shapes: Vec<Vec<usize>> = Vec::new();
        let listed = vector["tensors"].as_array().unwrap();
        for tensor in listed {
            let bytes = bytes_of(tensor["hex"].as_str().unwrap());
            shapes.push(
                tensor["shape"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|d| usize::try_from(d.as_u64().unwrap()).unwrap())
                    .collect(),
            );
            if tensor["dtype"] == "int64" {
                ints.push(
                    bytes
                        .chunks(8)
                        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                        .collect(),
                );
                floats.push(Vec::new());
            } else {
                floats.push(
                    bytes
                        .chunks(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect(),
                );
                ints.push(Vec::new());
            }
        }
        let tensors: Vec<Tensor<'_>> = listed
            .iter()
            .enumerate()
            .map(|(i, tensor)| Tensor {
                name: tensor["name"].as_str().unwrap(),
                shape: &shapes[i],
                data: if tensor["dtype"] == "int64" {
                    Data::I64(&ints[i])
                } else {
                    Data::F32(&floats[i])
                },
            })
            .collect();
        match query_digest(&tensors) {
            Ok(found) => {
                assert_eq!(vector["digest"], found, "{name}");
                seen.insert(found);
            }
            Err(error @ DigestError::NotANumber(_)) => {
                assert_eq!(vector["refusal"], error.to_string(), "{name}");
            }
            Err(other) => panic!("{name}: {other}"),
        }
    }
    // One digest per distinct content, in whatever order the tensors were given.
    let refused = vectors
        .iter()
        .filter(|v| v.get("refusal").is_some())
        .count();
    assert!(refused >= 3, "{refused} refusals");
    assert!(seen.len() + 1 >= vectors.len() - refused, "digests collide");
}
