//! The native `damage-aware@v3` seat with the REAL native probe against the TypeScript actor (ADR-032 L4b-2b-ii, #1588).
//!
//! The games records (`games.json` and `replaced-terrain.json` of `fixtures/loop/<format>/damage-aware-v3/`, or the files named by `ARENEON_NATIVE_SEAT_GAMES`, a comma-separated
//! list of fresh records from `packages/team-dataset/scripts/differential-native-seat.ts record`) holds seeded battles played by the
//! TypeScript actor with the pinned probe. Here the same decisions are made by the native seat whose probe is `Routed`: the fork's
//! `ninjask-probe` process where the ledger admits a query and it models it, the recorded answers of the pinned probe for the rest.
//!
//! * every probe query the two probes both answer gives equal answers (`Cross`: the per-query differential);
//! * choices, the nine counts and the queries asked equal the TypeScript actor's at every request;
//! * the shadow hook (`ShadowedSeat`) at 100% finds no difference and never changes a choice.
//!
//! The probe process comes from `ARENEON_NINJASK_PROBE` (the binary) and `ARENEON_NINJASK_DATA` (the directory `make ninjask`
//! writes); without them the tests skip, and with `ARENEON_REQUIRE_NINJASK=1` (the `ninjask` CI job) they fail instead.
//! `ARENEON_NINJASK_COMMIT` and `ARENEON_SHOWDOWN_COMMIT` name the fork commit (the gitlink) and the pinned engine the committed ledger is verified against; the tests route by that ledger (required with `ARENEON_REQUIRE_NINJASK=1`).

#![allow(clippy::pedantic)]

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use areneon_loop::native_port::{Probe, ProbeFailure, ProbeQuery, ProbeResult, Routed};
use areneon_loop::native_probe::{
    LEDGER_SUFFIX, LedgerAdmission, NativeProbeProcess, ProcessSpec, START_TIMEOUT,
    read_ko_blockers,
};
use areneon_loop::observed::SeatTables;
use areneon_loop::replay::{
    Cross, RecordedTransport, Shared, mismatches, play_game, play_game_shadowed, read_games,
};
use areneon_loop::shadow::ShadowPolicy;
use areneon_loop::wire::WireProbe;
use serde_json::Value;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A file of the active format's `damage-aware-v3` golden record, under `fixtures/loop/<format>/`.
fn loop_fixture(name: &str) -> PathBuf {
    root().join(format!(
        "fixtures/loop/{}/damage-aware-v3/{name}",
        areneon_loop::active::format_id().unwrap()
    ))
}

/// Runs a test body on a thread with a stack of its own: the observation tables are large fixed-capacity values.
fn on_a_worker(body: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(body)
        .expect("a worker thread")
        .join()
        .expect("the test body passed");
}

fn records() -> Vec<Value> {
    let files = std::env::var("ARENEON_NATIVE_SEAT_GAMES").unwrap_or_default();
    let paths: Vec<PathBuf> = if files.is_empty() {
        // the second is one game whose first terrain another one replaced: both readers keep it
        vec![
            loop_fixture("games.json"),
            loop_fixture("replaced-terrain.json"),
        ]
    } else {
        files.split(',').map(PathBuf::from).collect()
    };
    paths
        .iter()
        .map(|path| read_games(path).expect("a games record"))
        .collect()
}

/// The mechanics config's KO blockers: item ids and ability ids.
type Blockers = (Vec<String>, Vec<String>);

/// The probe process, or `None` where there is none (a skip) and none is required.
fn process() -> Option<(ProcessSpec, Blockers)> {
    let (bin, data) = (
        std::env::var("ARENEON_NINJASK_PROBE"),
        std::env::var("ARENEON_NINJASK_DATA"),
    );
    let (Ok(bin), Ok(data)) = (bin, data) else {
        assert!(
            std::env::var("ARENEON_REQUIRE_NINJASK").as_deref() != Ok("1"),
            "the native probe process is required here (ARENEON_NINJASK_PROBE, ARENEON_NINJASK_DATA)"
        );
        eprintln!("skipped: no native probe process");
        return None;
    };
    let format_id = areneon_loop::active::format_id().unwrap();
    let spec = ProcessSpec {
        bin: PathBuf::from(bin),
        prefix: Vec::new(),
        dex: PathBuf::from(data).join(format!("format/{format_id}.json")),
        timeout: Duration::from_secs(120),
        start: START_TIMEOUT,
    };
    let blockers = read_ko_blockers(&root().join(format!("config/mechanics/{format_id}.json")))
        .expect("the mechanics config's ko blockers");
    Some((spec, blockers))
}

fn ledger_path() -> PathBuf {
    let format_id = areneon_loop::active::format_id().unwrap();
    root().join(format!(
        "config/backends/{format_id}.native-probe.admission.{LEDGER_SUFFIX}.jsonl"
    ))
}

/// The committed ledger of the vendored fork, verified against its commit and the pinned engine. With `ARENEON_REQUIRE_NINJASK=1`
/// the two commits must be given (the `ninjask` CI job does); without them the ledger is left out (a local skip).
///
/// The committed ledger (`.27c735b6`, rebuilt at the pins of #1636) is verified against the pins its own header names, which are the live
/// ones (`native-ledger-commit.test.ts` holds that on the TypeScript side); this test only holds the routing (which queries go native)
/// over its admissions. The ledger of the pins before stays beside it as history.
fn ledger_pins(path: &Path) -> (String, String) {
    let text = fs::read_to_string(path).expect("the ledger");
    let header: Value = serde_json::from_str(text.lines().next().unwrap()).unwrap();
    (
        header["header"]["backend"]["backend_commit"]
            .as_str()
            .unwrap()
            .to_string(),
        header["header"]["showdown_commit"]
            .as_str()
            .unwrap()
            .to_string(),
    )
}

fn ledger(path: &Path) -> Option<LedgerAdmission> {
    let (commit, engine) = (
        std::env::var("ARENEON_NINJASK_COMMIT"),
        std::env::var("ARENEON_SHOWDOWN_COMMIT"),
    );
    let (Ok(commit), Ok(engine)) = (commit, engine) else {
        assert!(
            std::env::var("ARENEON_REQUIRE_NINJASK").as_deref() != Ok("1"),
            "the vendored fork's and the pinned engine's commits are required here (ARENEON_NINJASK_COMMIT, ARENEON_SHOWDOWN_COMMIT)"
        );
        return None;
    };
    let _ = (commit, engine);
    let (commit, engine) = ledger_pins(path);
    let format_id = areneon_loop::active::format_id().unwrap();
    // with the engine's form table, as a run has it: a declared Mega Evolution is named and goes native where the ledger admits it
    let forms = root().join(format!("fixtures/showdown/{format_id}/form-table.json"));
    Some(
        LedgerAdmission::read(path, &commit, &engine)
            .expect("the committed ledger for the vendored fork")
            .with_form_table(&forms, &engine)
            .expect("the engine's form table"),
    )
}

fn games(record: &Value) -> &Vec<Value> {
    record["games"].as_array().expect("games")
}

#[test]
fn the_native_probe_answers_every_query_it_models_as_the_pinned_probe_did() {
    let Some((spec, blockers)) = process() else {
        return;
    };
    on_a_worker(move || {
        let tables = SeatTables::shared(&root()).expect("the seat tables");
        let (mut checked, mut abstained) = (0, 0);
        for record in records() {
            for game in games(&record) {
                let reference = WireProbe::new(RecordedTransport::new(&record).unwrap());
                let native = NativeProbeProcess::new(spec.clone(), blockers.clone());
                let cross = Shared::new(Cross::new(native, reference));
                let played = play_game(&record, tables, game, cross.clone()).expect("a game");
                let cross = cross.get();
                assert_eq!(cross.differences, Vec::<String>::new());
                assert_eq!(mismatches(game, &played), Vec::<String>::new());
                checked += cross.checked;
                abstained += cross.abstained;
            }
        }
        eprintln!("native probe: {checked} queries compared, {abstained} left to the pinned probe");
        assert!(checked > 0, "the native probe answered nothing");
    });
}

/// Plays every game with `Routed(native, recorded, ledger)` and returns (decisions, native answers, left to the pinned probe).
fn routed_run(
    spec: &ProcessSpec,
    blockers: &Blockers,
    ledger: &LedgerAdmission,
) -> (usize, u64, u64) {
    let tables = SeatTables::shared(&root()).expect("the seat tables");
    let (mut decisions, mut native, mut unadmitted) = (0, 0, 0);
    for record in records() {
        for game in games(&record) {
            let fallback = WireProbe::new(RecordedTransport::new(&record).unwrap());
            let process = NativeProbeProcess::new(spec.clone(), blockers.clone());
            let routed = Shared::new(Routed::new(process, fallback, ledger));
            let played = play_game(&record, tables, game, routed.clone()).expect("a game");
            assert_eq!(mismatches(game, &played), Vec::<String>::new());
            decisions += played.len();
            native += routed.get().counts().native;
            unadmitted += routed.get().counts().unadmitted;
        }
    }
    (decisions, native, unadmitted)
}

/// Every query a recorded game asks, in order (the seat plays on the recorded probe alone).
struct Recording<P>(P, std::rc::Rc<std::cell::RefCell<Vec<ProbeQuery>>>);
impl<P: Probe> Probe for Recording<P> {
    fn ask(&mut self, query: &ProbeQuery) -> Result<ProbeResult, ProbeFailure> {
        self.1.borrow_mut().push(query.clone());
        self.0.ask(query)
    }
}

/// The committed ledger's header with one fresh corpus, and an entity line per id the recorded queries name, each admitted by its
/// counts (30 fresh exercising items, all equal; co-exercised with every kind 9 times), no listed pair: a ledger that admits the
/// recorded content, to show what routing does when the ledger admits.
fn admitting_ledger(real: &Path) -> String {
    let text = fs::read_to_string(real).expect("the ledger");
    let header: Value = serde_json::from_str(text.lines().next().unwrap()).unwrap();
    let fresh = header["header"]["corpora"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["kind"] == "fresh")
        .unwrap()["id"]
        .clone();
    let mut ids = std::collections::BTreeSet::new();
    for record in records() {
        for game in games(&record) {
            let queries = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
            let tables = SeatTables::shared(&root()).expect("the seat tables");
            let probe = Recording(
                WireProbe::new(RecordedTransport::new(&record).unwrap()),
                queries.clone(),
            );
            play_game(&record, tables, game, probe).expect("a game");
            for query in queries.borrow().iter() {
                ids.extend(LedgerAdmission::entities(query).into_iter().flatten());
            }
        }
    }
    let mut out = vec![header.to_string()];
    for id in ids {
        let kinds: Vec<Value> = if id.starts_with("kind:") {
            Vec::new()
        } else {
            ["kind:damage", "kind:speed_order", "kind:stats"]
                .iter()
                .map(|k| serde_json::json!({"kind": k, "co_exercised": 9, "co_equal": 9}))
                .collect()
        };
        out.push(
            serde_json::json!({"entity": {
                "id": id, "admitted": true, "kinds": kinds,
                "counts": [{"corpus": fresh, "present": 30, "exercised": 30, "equal": 30, "differing": 0}],
            }})
            .to_string(),
        );
    }
    out.join("\n") + "\n"
}

#[test]
fn the_routed_seat_gives_every_choice_and_count_of_the_typescript_actor() {
    let Some((spec, blockers)) = process() else {
        return;
    };
    on_a_worker(move || {
        let Some(ledger) = ledger(&ledger_path()) else {
            return;
        };
        let (decisions, native, unadmitted) = routed_run(&spec, &blockers, &ledger);
        // What the committed ledger does not admit (every entity of a query must be admitted and co-exercised with its kind, and no
        // listed pair among them) goes to the pinned probe, and the choices still equal the TypeScript actor's. How much that is
        // depends on the ledger's size; the next test plants a refusal.
        eprintln!(
            "routed seat, committed ledger: {decisions} decisions equal, {native} native answers, {unadmitted} routed to the pinned probe by the ledger"
        );
        assert!(decisions > 0 && native > 0);
    });
}

#[test]
fn a_ledger_that_admits_the_content_sends_it_native_and_one_without_a_kind_does_not() {
    let Some((spec, blockers)) = process() else {
        return;
    };
    on_a_worker(move || {
        let path = ledger_path();
        if ledger(&path).is_none() {
            return;
        }
        let (commit, engine) = ledger_pins(&path);
        let text = admitting_ledger(&path);
        let dir = std::env::temp_dir().join(format!("areneon-admitting-{}", std::process::id()));
        fs::create_dir_all(&dir).expect("a directory");
        let read = |name: &str, text: &str| {
            let file = dir.join(name);
            fs::write(&file, text).expect("a ledger");
            LedgerAdmission::read(&file, &commit, &engine).expect("a verifying ledger")
        };
        let admitting = read("admitting.jsonl", &text);
        // plant an unadmitted entity: the same ledger without its `kind:damage` entity admits no damage query
        let planted: String = text
            .lines()
            .filter(|l| !l.contains("\"id\":\"kind:damage\""))
            .map(|l| format!("{l}\n"))
            .collect();
        assert_ne!(
            planted.len(),
            text.len(),
            "the kind:damage entity line was not found"
        );
        let planted = read("planted.jsonl", &planted);
        let (_, native, unadmitted) = routed_run(&spec, &blockers, &admitting);
        let (_, native_planted, unadmitted_planted) = routed_run(&spec, &blockers, &planted);
        eprintln!(
            "admitting ledger: {native} native, {unadmitted} unadmitted; without kind:damage: {native_planted} native, {unadmitted_planted} unadmitted"
        );
        assert!(
            native > 0,
            "no query was answered natively under a ledger that admits them"
        );
        assert!(
            unadmitted_planted > unadmitted,
            "{unadmitted_planted} against {unadmitted}"
        );
        assert!(native_planted < native, "{native_planted} against {native}");
        let _ = fs::remove_dir_all(&dir);
    });
}

#[test]
fn the_shadow_hook_finds_no_difference_and_changes_no_choice() {
    let Some((spec, blockers)) = process() else {
        return;
    };
    on_a_worker(move || {
        let Some(ledger) = ledger(&ledger_path()) else {
            return;
        };
        let tables = SeatTables::shared(&root()).expect("the seat tables");
        let policy = ShadowPolicy::new("fedc210b07b5ce31", 1_000_000).unwrap();
        let (mut sampled, mut native, mut unadmitted) = (0, 0, 0);
        for record in records() {
            for (number, game) in games(&record).iter().enumerate() {
                let fallback = WireProbe::new(RecordedTransport::new(&record).unwrap());
                let process = NativeProbeProcess::new(spec.clone(), blockers.clone());
                let primary = Shared::new(Routed::new(process, fallback, &ledger));
                let reference = WireProbe::new(RecordedTransport::new(&record).unwrap());
                let (played, report) = play_game_shadowed(
                    &record,
                    tables,
                    game,
                    (primary.clone(), reference),
                    policy.clone(),
                    number as u64,
                )
                .expect("a shadowed game");
                assert_eq!(mismatches(game, &played), Vec::<String>::new());
                assert_eq!(report.differences, Vec::new());
                assert_eq!(report.reference_errors, 0);
                sampled += report.sampled;
                native += primary.get().counts().native;
                unadmitted += primary.get().counts().unadmitted;
            }
        }
        eprintln!("shadow: {sampled} sampled, {native} native, {unadmitted} routed by the ledger");
        assert!(sampled > 0 && native > 0);
    });
}
