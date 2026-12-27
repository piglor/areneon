//! What the worker writes: the records held to the plan, the counters and stages, the stdout lines, and the
//! `inference-env.json` of the attempt. The shapes and the bytes are those of `wave_host.py` (`checked_records`,
//! `split_stats`, `events_of`, `write_environment`), but for the order of the records, which come as their games end: the generation's wave backend reads both the same.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::io::Write;
use std::path::Path;

use areneon_loop::json::Json;
use areneon_loop::record::{Forfeit, NativeGameRecord, RefusedGame};
use areneon_loop::wave::{Skip, SkipCause, Stats};
use serde_json::Value;

use super::request::WaveRequest;

pub const FINGERPRINT_FILE: &str = "inference-env.json";
const MAX_STATS: usize = 64;
const EXTRA_STATS: usize = 2; // policy_rows and replays
const STAGE_KEYS: [&str; 4] = ["engine_ns", "reducer_encoder_ns", "policy_ns", "sampler_ns"];

/// A record, stat or environment the worker cannot write; the message states the rule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContractError(pub String);

impl fmt::Display for ContractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ContractError {}

fn contract<T>(rule: &str) -> Result<T, ContractError> {
    Err(ContractError(rule.to_owned()))
}

/// A JSON value as the integers-only [`Json`] of the contracts. Any float is refused.
///
/// # Errors
/// A number that is not an integer of 64 bits.
pub fn json_of(value: &Value) -> Result<Json, ContractError> {
    Ok(match value {
        Value::Null => Json::Null,
        Value::Bool(b) => Json::Bool(*b),
        Value::Number(n) => match n.as_i64() {
            Some(i) => Json::Int(i),
            None => return contract("a number in a hashed document is an integer"),
        },
        Value::String(s) => Json::Str(s.clone()),
        Value::Array(items) => Json::Arr(items.iter().map(json_of).collect::<Result<_, _>>()?),
        Value::Object(map) => Json::Obj(
            map.iter()
                .map(|(k, v)| Ok((k.clone(), json_of(v)?)))
                .collect::<Result<_, ContractError>>()?,
        ),
    })
}

fn int(n: u64) -> Result<Json, ContractError> {
    i64::try_from(n)
        .map(Json::Int)
        .map_err(|_| ContractError("a counter is a whole number of 63 bits".to_owned()))
}

/// Holds the attempt's records to the plan (every game once, none it did not ask for) as they come, and maps each
/// record's dense team numbers (the host's pool is the request's teams in order) back to the request's pool indices.
/// Only [`RecordCheck::finish`] says that the attempt is whole.
pub struct RecordCheck {
    pool: Vec<u64>,
    games: BTreeSet<u32>,
    seen: BTreeSet<u32>,
}

impl RecordCheck {
    #[must_use]
    pub fn new(request: &WaveRequest) -> Self {
        Self {
            pool: request.teams.iter().map(|t| t.index).collect(),
            games: request.entries.iter().map(|e| e.game).collect(),
            seen: BTreeSet::new(),
        }
    }

    fn first(&mut self, plan_index: u32) -> bool {
        self.games.contains(&plan_index) && self.seen.insert(plan_index)
    }

    /// The record as the request names its teams.
    ///
    /// # Errors
    /// A record the plan did not ask for, or twice, or one naming a team the request does not carry.
    pub fn take(
        &mut self,
        mut record: NativeGameRecord,
    ) -> Result<NativeGameRecord, ContractError> {
        if !self.first(record.plan_index) {
            return contract("the host returned a record the plan did not ask for, or twice");
        }
        for team in &mut record.team_indices {
            let Some(index) = self.pool.get(*team).and_then(|i| usize::try_from(*i).ok()) else {
                return contract("a record names a team the request does not carry");
            };
            *team = index;
        }
        Ok(record)
    }

    /// The end of the attempt. A game the host skipped (`skipped`) or a seat forfeited (`forfeits`) has no record and
    /// counts as accounted for: every game of the plan has exactly one of the three. Returns the number of records.
    ///
    /// # Errors
    /// A skip or forfeit the plan did not ask for, or twice, or of a game with a record; a game with none of the three.
    pub fn finish(
        mut self,
        skipped: &[Skip],
        forfeits: &[Forfeit],
    ) -> Result<usize, ContractError> {
        let records = self.seen.len();
        for skip in skipped {
            if !self.first(skip.plan_index) {
                return contract(
                    "the host skipped a game the plan did not ask for, or twice, or one it returned a record for",
                );
            }
        }
        for lost in forfeits {
            if !self.first(lost.plan_index) {
                return contract(
                    "the host forfeited a game the plan did not ask for, or twice, or one it returned a record for",
                );
            }
        }
        if self.seen != self.games {
            return contract(
                "the host did not return a record or a skip for every game of the plan",
            );
        }
        Ok(records)
    }
}

/// The host's counters (every stat but the three stage timers, plus the policy rows and replays) and the four
/// stages in nanoseconds (`policy_ns` is measured by the loop).
///
/// # Errors
/// A counter beyond 63 bits.
pub fn split_stats(
    stats: &Stats,
    policy_rows: u64,
    replays: u64,
    policy_ns: u64,
) -> Result<(Json, Json), ContractError> {
    let counters = vec![
        ("games_started".to_owned(), int(stats.games_started)?),
        ("games_finished".to_owned(), int(stats.games_finished)?),
        ("policy_decisions".to_owned(), int(stats.policy_decisions)?),
        (
            "scripted_decisions".to_owned(),
            int(stats.scripted_decisions)?,
        ),
        ("refusals".to_owned(), int(stats.refusals)?),
        ("advances".to_owned(), int(stats.advances)?),
        ("live_slots".to_owned(), int(stats.live_slots)?),
        ("total_slots".to_owned(), int(stats.total_slots)?),
        (
            "advances_under_quarter".to_owned(),
            int(stats.advances_under_quarter)?,
        ),
        ("policy_rows".to_owned(), int(policy_rows)?),
        ("replays".to_owned(), int(replays)?),
        // Not a stage: the time of the sheet blocks is inside the reducer and encoder step.
        ("sheet_build_ns".to_owned(), int(stats.sheet_build_ns)?),
    ];
    let by_name: BTreeMap<&str, u64> = BTreeMap::from([
        ("engine_ns", stats.engine_ns),
        ("reducer_encoder_ns", stats.reducer_encoder_ns),
        ("policy_ns", policy_ns),
        ("sampler_ns", stats.sampler_ns),
    ]);
    let stages = STAGE_KEYS
        .iter()
        .map(|k| Ok(((*k).to_owned(), int(by_name.get(k).copied().unwrap_or(0))?)))
        .collect::<Result<Vec<_>, ContractError>>()?;
    check_counters(&counters)?;
    Ok((Json::Obj(counters), Json::Obj(stages)))
}

/// The counters as the Python host holds them: at most 64 (the host's, plus the two the loop adds), each a lowercase
/// name (`[a-z][a-z0-9_]*`) with a whole number.
///
/// # Errors
/// More counters than that, a name outside the pattern or a value that is not a non-negative integer.
pub fn check_counters(counters: &[(String, Json)]) -> Result<(), ContractError> {
    let named = |name: &str| {
        let mut chars = name.chars();
        chars.next().is_some_and(|c| c.is_ascii_lowercase())
            && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
    };
    if counters.len() > MAX_STATS - EXTRA_STATS
        || !counters
            .iter()
            .all(|(k, v)| named(k) && matches!(v, Json::Int(n) if *n >= 0))
    {
        return contract("the host's stats are whole numbers under lowercase names, at most 64");
    }
    Ok(())
}

/// What a finished attempt reports besides its records.
pub struct Report {
    pub stats: Json,
    pub stages: Json,
    /// Each damage-aware seat's report; empty unless a damage-aware seat played.
    pub seats: Vec<Json>,
    /// The games the host skipped, in plan order; empty for nearly every wave.
    pub skipped: Vec<Skip>,
    /// What is left of the games skipped for a refused choice; each is in its game's `skipped` line.
    pub refused_games: Vec<RefusedGame>,
    /// The games a seat forfeited, in plan order; empty without a feature set.
    pub forfeits: Vec<Forfeit>,
}

/// The counters with the games skipped added, one counter for each counted cause that skipped any ([`SkipCause::counter`]);
/// unchanged when none was, so a wave that skipped nothing keeps its bytes.
///
/// # Errors
/// The counters then break the Python host's rules (too many counters).
pub fn with_skips(stats: Json, skipped: &[Skip]) -> Result<Json, ContractError> {
    if skipped.is_empty() {
        return Ok(stats);
    }
    let Json::Obj(mut pairs) = stats else {
        return contract("the host's stats are whole numbers under lowercase names, at most 64");
    };
    let mut counts = BTreeMap::new();
    for counter in skipped.iter().filter_map(|s| s.cause.counter()) {
        *counts.entry(counter).or_insert(0) += 1;
    }
    for (counter, count) in counts {
        pairs.push((counter.to_owned(), int(count)?));
    }
    check_counters(&pairs)?;
    Ok(Json::Obj(pairs))
}

fn any_stage(stages: &Json) -> bool {
    matches!(stages, Json::Obj(pairs) if pairs.iter().any(|(_, v)| *v != Json::Int(0)))
}

/// The stdout line of a record.
#[must_use]
pub fn record_line(record: &NativeGameRecord) -> String {
    Json::obj([("kind", Json::str("record")), ("record", record.to_json())]).jcs()
}

/// The stdout lines that end an attempt, after those of its `records` records: one `skipped` line for each game the host skipped, with
/// its cause, and one `forfeit` line for each game a seat forfeited, then `done` last (its `games` counts all
/// three). `stats` and `stages` are in
/// `done` only when there are any, and `seat_reports` only when a damage-aware seat played, so every other wave keeps
/// its bytes.
#[must_use]
pub fn end_lines(records: usize, report: Option<&Report>) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    let skipped: &[Skip] = report.map_or(&[], |r| r.skipped.as_slice());
    let refused_games: &[RefusedGame] = report.map_or(&[], |r| r.refused_games.as_slice());
    lines.extend(skipped.iter().map(|skip| {
        let plan_index = Json::Int(i64::from(skip.plan_index));
        let mut said = vec![
            ("cause".to_owned(), Json::str(skip.cause.word())),
            ("plan_index".to_owned(), plan_index),
        ];
        if let SkipCause::FeatureRows(why) = &skip.cause {
            said.push(("detail".to_owned(), Json::str(why)));
        }
        let mut left = refused_games.iter();
        if let Some(game) = left.find(|game| game.plan_index == skip.plan_index) {
            said.push(("refused".to_owned(), game.to_json()));
        }
        Json::obj([("kind", Json::str("skipped")), ("skipped", Json::Obj(said))]).jcs()
    }));
    let forfeits: &[Forfeit] = report.map_or(&[], |r| r.forfeits.as_slice());
    lines.extend(forfeits.iter().map(|lost| {
        Json::obj([("kind", Json::str("forfeit")), ("forfeit", lost.to_json())]).jcs()
    }));
    let games = i64::try_from(records + skipped.len() + forfeits.len()).unwrap_or(i64::MAX);
    let mut done = vec![
        ("kind".to_owned(), Json::str("done")),
        ("games".to_owned(), Json::Int(games)),
    ];
    if let Some(report) = report {
        let has_stats = matches!(&report.stats, Json::Obj(p) if !p.is_empty());
        if has_stats || any_stage(&report.stages) {
            done.push(("stats".to_owned(), report.stats.clone()));
            done.push(("stages".to_owned(), report.stages.clone()));
        }
        if !report.seats.is_empty() {
            done.push(("seat_reports".to_owned(), Json::Arr(report.seats.clone())));
        }
    }
    lines.push(Json::Obj(done).jcs());
    lines
}

fn without_r_inv(document: &Json) -> Json {
    match document {
        Json::Obj(pairs) => Json::Obj(
            pairs
                .iter()
                .filter(|(k, _)| k != "r_inv")
                .cloned()
                .collect(),
        ),
        other => other.clone(),
    }
}

/// `inference-env.json` at the request's path; an attempt rerun must find it the same (the R-inv entry is an outcome,
/// not part of the environment).
///
/// # Errors
/// The path does not name the file, an existing file cannot be read or differs, or the file cannot be written.
pub fn write_environment(path: &str, document: &Json) -> Result<(), ContractError> {
    let target = Path::new(path);
    if target.file_name().and_then(|n| n.to_str()) != Some(FINGERPRINT_FILE) {
        return Err(ContractError(format!(
            "the inference_env_path names {FINGERPRINT_FILE}"
        )));
    }
    let unwritable = |_| ContractError("the inference environment cannot be written".to_owned());
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent).map_err(unwritable)?;
    }
    // Workers of one generation start together and write the same file: the content goes to a private temporary file
    // of the same directory and is linked into place, which fails if the file exists (no half-written file is ever
    // visible, and exactly one writer wins). A loser reads the winner's file and holds it to its own document.
    let temporary = target.with_file_name(format!(
        ".{FINGERPRINT_FILE}.{}.{}.tmp",
        std::process::id(),
        TEMPORARY.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(unwritable)?;
    let written = file
        .write_all(format!("{}\n", document.jcs()).as_bytes())
        .and_then(|()| file.sync_all());
    let linked = written.and_then(|()| fs::hard_link(&temporary, target));
    let _ = fs::remove_file(&temporary);
    match linked {
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            same_environment(target, document)
        }
        other => other.map_err(unwritable),
    }
}

/// The existing file holds this document's environment (the R-inv entry is an outcome, not part of it).
fn same_environment(target: &Path, document: &Json) -> Result<(), ContractError> {
    let found = fs::read_to_string(target)
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .and_then(|v| json_of(&v).ok())
        .ok_or_else(|| {
            ContractError("the generation's inference environment cannot be read".to_owned())
        })?;
    if without_r_inv(&found).jcs() != without_r_inv(document).jcs() {
        return contract("the inference environment differs from the generation's own");
    }
    Ok(())
}

static TEMPORARY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::worker::policy::fake_environment;
    use crate::worker::request::tests_support::request_value;
    use serde_json::json;

    fn request() -> WaveRequest {
        crate::worker::request::parse_request(&request_value().to_string()).unwrap()
    }

    fn record(game: u32, teams: [usize; 2]) -> NativeGameRecord {
        NativeGameRecord {
            plan_index: game,
            seed: "s".to_owned(),
            attempt: 0,
            ledger_hash: "l".to_owned(),
            team_indices: teams,
            channels: [Vec::new(), Vec::new()],
            team_hashes: ["a".to_owned(), "b".to_owned()],
            request_hashes: [Vec::new(), Vec::new()],
            choices: Vec::new(),
            decisions: Vec::new(),
            forced_lists: Vec::new(),
            winner: None,
            turns: 1,
            feature_state: None,
        }
    }

    /// A whole attempt through the check: its records by plan index.
    fn checked_records(
        request: &WaveRequest,
        records: Vec<NativeGameRecord>,
        skipped: &[Skip],
        forfeits: &[Forfeit],
    ) -> Result<Vec<Json>, ContractError> {
        let mut check = RecordCheck::new(request);
        let mut taken = records
            .into_iter()
            .map(|record| check.take(record))
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(check.finish(skipped, forfeits)?, taken.len());
        taken.sort_by_key(|record| record.plan_index);
        Ok(taken.iter().map(NativeGameRecord::to_json).collect())
    }

    /// The lines of a whole attempt whose records are these documents.
    fn events_of(records: &[Json], report: Option<&Report>) -> Vec<String> {
        let mut lines: Vec<String> = records
            .iter()
            .map(|r| Json::obj([("kind", Json::str("record")), ("record", r.clone())]).jcs())
            .collect();
        lines.extend(end_lines(records.len(), report));
        lines
    }

    #[test]
    fn a_record_is_one_line_of_its_own() {
        let one = record(4, [3, 5]);
        assert_eq!(
            record_line(&one),
            events_of(&[one.to_json()], None)[0],
            "the line is the one a finished attempt had"
        );
    }

    #[test]
    fn json_keeps_integers_and_refuses_floats() {
        let v = json!({"b": [1, -2, null, true, "x"], "a": {"c": 3}});
        assert_eq!(
            json_of(&v).unwrap().jcs(),
            r#"{"a":{"c":3},"b":[1,-2,null,true,"x"]}"#
        );
        assert!(json_of(&json!(1.5)).unwrap_err().0.contains("integer"));
        assert!(json_of(&json!(u64::MAX)).is_err());
    }

    #[test]
    fn records_are_mapped_back_to_the_pool() {
        let request = request();
        // the request's teams are 3 and 5: dense 1 is team 5
        let out = checked_records(
            &request,
            vec![record(1, [1, 0]), record(0, [0, 1])],
            &[],
            &[],
        )
        .unwrap();
        let games: Vec<String> = out.iter().map(Json::jcs).collect();
        assert!(
            games[0].contains(r#""plan_index":0"#)
                && games[0].contains(r#""team_indices":{"p1":3,"p2":5}"#)
        );
        assert!(games[1].contains(r#""team_indices":{"p1":5,"p2":3}"#));
    }

    #[test]
    fn records_are_held_to_the_plan() {
        let request = request();
        let rule = |records| checked_records(&request, records, &[], &[]).unwrap_err().0;
        assert!(rule(vec![record(0, [0, 1]), record(0, [0, 1])]).contains("or twice"));
        assert!(rule(vec![record(7, [0, 1])]).contains("did not ask for"));
        assert!(rule(vec![record(0, [0, 9])]).contains("names a team"));
        assert!(rule(vec![record(0, [0, 1])]).contains("every game"));
    }

    const fn full(plan_index: u32) -> Skip {
        Skip {
            plan_index,
            cause: SkipCause::ReaderCapacity,
        }
    }
    const fn refused(plan_index: u32) -> Skip {
        Skip {
            plan_index,
            cause: SkipCause::RefusedChoice,
        }
    }
    fn unfeatured(plan_index: u32) -> Skip {
        Skip {
            plan_index,
            cause: SkipCause::FeatureRows("a rule".to_owned()),
        }
    }

    #[test]
    fn a_skipped_game_accounts_for_its_place_in_the_plan() {
        let request = request();
        // game 1 is skipped: game 0 alone is a record, and nothing else is missing
        let out = checked_records(&request, vec![record(0, [0, 1])], &[full(1)], &[]).unwrap();
        // a forfeited game is accounted for in the same way, and never beside a record or a skip
        let lost = |plan_index| Forfeit {
            plan_index,
            loser: areneon_loop::sampler::Player::P1,
            request_seq: 1,
            code: "reader_flagged",
            turns: 1,
            feature_state: None,
        };
        let one = checked_records(&request, vec![record(0, [0, 1])], &[], &[lost(1)]).unwrap();
        assert_eq!(one.len(), 1);
        for (records, skipped, forfeits) in [
            (vec![record(0, [0, 1])], vec![full(1)], vec![lost(1)]),
            (
                vec![record(0, [0, 1]), record(1, [1, 0])],
                Vec::new(),
                vec![lost(1)],
            ),
            (vec![record(0, [0, 1])], Vec::new(), vec![lost(9)]),
        ] {
            assert!(checked_records(&request, records, &skipped, &forfeits).is_err());
        }
        assert_eq!(out.len(), 1);
        let rule = |records, skipped: &[Skip]| {
            checked_records(&request, records, skipped, &[])
                .unwrap_err()
                .0
        };
        assert!(rule(vec![record(0, [0, 1])], &[full(7)]).contains("skipped a game the plan"));
        assert!(rule(vec![record(0, [0, 1])], &[full(1), refused(1)]).contains("or twice"));
        assert!(rule(vec![record(0, [0, 1]), record(1, [1, 0])], &[full(1)]).contains("skipped"));
        assert!(rule(vec![], &[full(1)]).contains("record or a skip for every game"));
    }

    #[test]
    fn skips_are_counted_in_the_stats_only_when_there_are_some() {
        let stats = Json::Obj(vec![("games_started".to_owned(), Json::Int(2))]);
        assert_eq!(with_skips(stats.clone(), &[]).unwrap().jcs(), stats.jcs());
        assert_eq!(
            with_skips(stats.clone(), &[full(1)]).unwrap().jcs(),
            r#"{"games_started":2,"reader_capacity_skips":1}"#
        );
        // each cause has a counter of its own
        assert_eq!(
            with_skips(stats.clone(), &[refused(0)]).unwrap().jcs(),
            r#"{"games_started":2,"refused_choice_skips":1}"#
        );
        // a game that is played again elsewhere is not counted
        assert_eq!(
            with_skips(stats.clone(), &[unfeatured(0)]).unwrap().jcs(),
            stats.jcs()
        );
        assert_eq!(
            with_skips(stats, &[refused(0), full(1), refused(2)])
                .unwrap()
                .jcs(),
            r#"{"games_started":2,"reader_capacity_skips":1,"refused_choice_skips":2}"#
        );
        assert!(with_skips(Json::Int(1), &[full(1)]).is_err());
    }

    #[test]
    fn a_skip_is_a_line_after_the_records_and_counts_in_the_done_lines_games() {
        let records = vec![Json::obj([("plan_index", Json::Int(0))])];
        let (counters, stages) = split_stats(&Stats::default(), 0, 0, 0).unwrap();
        let report = Report {
            stats: counters,
            stages,
            seats: Vec::new(),
            skipped: vec![full(1), refused(3), unfeatured(4)],
            refused_games: vec![RefusedGame {
                plan_index: 3,
                turn: 4,
                choices: Vec::new(),
                forced_lists: Vec::new(),
                refusals: Vec::new(),
            }],
            forfeits: vec![Forfeit {
                plan_index: 2,
                loser: areneon_loop::sampler::Player::P2,
                request_seq: 4,
                code: "assumed_set",
                turns: 3,
                feature_state: None,
            }],
        };
        let lines = events_of(&records, Some(&report));
        assert_eq!(lines.len(), 6);
        assert_eq!(lines[0], r#"{"kind":"record","record":{"plan_index":0}}"#);
        assert_eq!(
            lines[1],
            r#"{"kind":"skipped","skipped":{"cause":"reader_capacity","plan_index":1}}"#
        );
        assert_eq!(
            lines[2],
            r#"{"kind":"skipped","skipped":{"cause":"refused_choice","plan_index":3,"refused":{"choices":[],"refusals":[],"turn":4}}}"#
        );
        assert_eq!(
            lines[3],
            r#"{"kind":"skipped","skipped":{"cause":"feature_rows","detail":"a rule","plan_index":4}}"#
        );
        assert_eq!(
            lines[4],
            r#"{"forfeit":{"cause":"crash","detail":"no candidate features: assumed_set","loser":"p2","plan_index":2,"request_seq":4,"turns":3,"winner":"p1"},"kind":"forfeit"}"#
        );
        assert!(
            lines[5].starts_with(r#"{"games":5,"kind":"done""#),
            "{}",
            lines[5]
        );
    }

    #[test]
    fn stats_split_into_counters_and_four_stages() {
        let stats = Stats {
            games_started: 2,
            engine_ns: 5,
            sampler_ns: 7,
            sheet_build_ns: 13,
            ..Stats::default()
        };
        let (counters, stages) = split_stats(&stats, 9, 3, 11).unwrap();
        assert_eq!(
            counters.jcs(),
            r#"{"advances":0,"advances_under_quarter":0,"games_finished":0,"games_started":2,"live_slots":0,"policy_decisions":0,"policy_rows":9,"refusals":0,"replays":3,"scripted_decisions":0,"sheet_build_ns":13,"total_slots":0}"#
        );
        assert_eq!(
            stages.jcs(),
            r#"{"engine_ns":5,"policy_ns":11,"reducer_encoder_ns":0,"sampler_ns":7}"#
        );
        let too_big = Stats {
            games_started: u64::MAX,
            ..Stats::default()
        };
        assert!(split_stats(&too_big, 0, 0, 0).is_err());
    }

    #[test]
    fn counters_are_held_to_the_python_hosts_rules() {
        let ok = vec![("games_started".to_owned(), Json::Int(1))];
        assert!(check_counters(&ok).is_ok());
        for bad in [
            vec![("Games".to_owned(), Json::Int(1))],
            vec![("1x".to_owned(), Json::Int(1))],
            vec![(String::new(), Json::Int(1))],
            vec![("x-y".to_owned(), Json::Int(1))],
            vec![("x".to_owned(), Json::Int(-1))],
            vec![("x".to_owned(), Json::str("1"))],
        ] {
            assert!(check_counters(&bad).is_err());
        }
        let many: Vec<(String, Json)> = (0..63).map(|i| (format!("c{i}"), Json::Int(0))).collect();
        assert!(check_counters(&many).is_err());
        assert!(check_counters(&many[..62]).is_ok());
    }

    #[test]
    fn done_comes_last_and_carries_only_what_there_is() {
        let records = vec![Json::obj([("plan_index", Json::Int(0))])];
        let empty = events_of(&[], None);
        assert_eq!(empty, [r#"{"games":0,"kind":"done"}"#]);
        let stats = Stats::default();
        let (counters, stages) = split_stats(&stats, 0, 0, 0).unwrap();
        let report = Report {
            stats: counters,
            stages,
            seats: vec![Json::obj([("seat", Json::str("p2"))])],
            skipped: Vec::new(),
            refused_games: Vec::new(),
            forfeits: Vec::new(),
        };
        let lines = events_of(&records, Some(&report));
        assert_eq!(lines[0], r#"{"kind":"record","record":{"plan_index":0}}"#);
        assert!(
            lines[1].starts_with(
                r#"{"games":1,"kind":"done","seat_reports":[{"seat":"p2"}],"stages":"#
            )
        );
        // no stats, no stages and no seats: the bare done line
        let bare = Report {
            stats: Json::Obj(Vec::new()),
            stages: Json::Obj(vec![("engine_ns".to_owned(), Json::Int(0))]),
            seats: Vec::new(),
            skipped: Vec::new(),
            refused_games: Vec::new(),
            forfeits: Vec::new(),
        };
        assert_eq!(
            events_of(&records, Some(&bare))[1],
            r#"{"games":1,"kind":"done"}"#
        );
    }

    #[test]
    fn concurrent_writers_all_succeed_and_leave_one_complete_file() {
        let dir = std::env::temp_dir().join(format!("areneon-env-race-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let path = dir.join(FINGERPRINT_FILE).to_str().unwrap().to_owned();
        let document = fake_environment();
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(8));
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let (path, document, barrier) = (path.clone(), document.clone(), barrier.clone());
                std::thread::spawn(move || {
                    barrier.wait();
                    write_environment(&path, &document)
                })
            })
            .collect();
        for handle in handles {
            handle.join().unwrap().unwrap();
        }
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            format!("{}\n", document.jcs())
        );
        let left: Vec<_> = fs::read_dir(&dir).unwrap().collect();
        assert_eq!(left.len(), 1, "no temporary file is left behind");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_environment_is_written_once_and_a_rerun_must_find_it_the_same() {
        let dir = std::env::temp_dir().join(format!("areneon-env-{}", std::process::id()));
        let path = dir.join("nested").join(FINGERPRINT_FILE);
        let path = path.to_str().unwrap();
        let document = fake_environment();
        write_environment(path, &document).unwrap();
        let text = fs::read_to_string(path).unwrap();
        assert_eq!(text, format!("{}\n", document.jcs()));
        // a rerun: the same environment passes whatever its R-inv outcome
        let mut rerun = fake_environment();
        if let Json::Obj(pairs) = &mut rerun {
            pairs.retain(|(k, _)| k != "r_inv");
        }
        write_environment(path, &rerun).unwrap();
        // a different environment, a different file name and an unreadable file are refused
        let mut other = fake_environment();
        if let Json::Obj(pairs) = &mut other {
            pairs[0].1 = Json::str("gpu");
        }
        assert!(
            write_environment(path, &other)
                .unwrap_err()
                .0
                .contains("differs")
        );
        assert!(
            write_environment("/x/other.json", &document)
                .unwrap_err()
                .0
                .contains(FINGERPRINT_FILE)
        );
        fs::write(path, "not json").unwrap();
        assert!(
            write_environment(path, &document)
                .unwrap_err()
                .0
                .contains("cannot be read")
        );
        fs::remove_dir_all(&dir).unwrap();
        // a path that cannot be created
        assert!(
            write_environment("/proc/nope/inference-env.json", &document)
                .unwrap_err()
                .0
                .contains("cannot be written")
        );
    }
}
