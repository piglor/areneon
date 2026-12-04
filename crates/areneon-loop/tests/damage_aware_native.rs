//! The native `damage-aware@v3` seat with the REAL native probe against the TypeScript actor (ADR-032 L4b-2b-ii, #1588).
//!
//! The games record (`fixtures/loop/damage-aware-v3/games.json`, or the files named by `ARENEON_NATIVE_SEAT_GAMES`, a comma-separated
//! list of fresh records from `packages/team-dataset/scripts/native-seat-admission.ts record`) holds seeded battles played by the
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

use areneon_loop::native_port::Routed;
use areneon_loop::native_probe::{
    LedgerAdmission, NativeProbeProcess, ProcessSpec, START_TIMEOUT, read_ko_blockers,
};
use areneon_loop::observed::SeatTables;
use areneon_loop::replay::{
    Cross, RecordedTransport, Shared, mismatches, play_game, play_game_shadowed, read_games,
};
use areneon_loop::shadow::ShadowPolicy;
use areneon_loop::wire::WireProbe;
use serde_json::Value;

const FORMAT: &str = "gen9championsvgc2026regmc";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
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
        vec![root().join("fixtures/loop/damage-aware-v3/games.json")]
    } else {
        files.split(',').map(PathBuf::from).collect()
    };
    paths
        .iter()
        .map(|path| read_games(path).expect("a games record"))
        .collect()
}

/// The probe process, or `None` where there is none (a skip) and none is required.
fn process() -> Option<(ProcessSpec, (Vec<String>, Vec<String>))> {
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
    let spec = ProcessSpec {
        bin: PathBuf::from(bin),
        prefix: Vec::new(),
        dex: PathBuf::from(data).join(format!("format/{FORMAT}.json")),
        timeout: Duration::from_secs(120),
        start: START_TIMEOUT,
    };
    let blockers = read_ko_blockers(&root().join(format!("config/mechanics/{FORMAT}.json")))
        .expect("the mechanics config's ko blockers");
    Some((spec, blockers))
}

fn ledger_path() -> PathBuf {
    root().join(format!(
        "config/backends/{FORMAT}.native-probe.admission.jsonl"
    ))
}

/// The committed ledger of the vendored fork, verified against its commit and the pinned engine. With `ARENEON_REQUIRE_NINJASK=1`
/// the two commits must be given (the `ninjask` CI job does); without them the ledger is left out (a local skip).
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
    Some(
        LedgerAdmission::read(path, &commit, &engine)
            .expect("the committed ledger for the vendored fork"),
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
    blockers: &(Vec<String>, Vec<String>),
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
        eprintln!(
            "routed seat: {decisions} decisions equal, {native} native answers, {unadmitted} routed to the pinned probe by the ledger"
        );
        assert!(native > 0, "no query was answered natively");
        assert!(
            unadmitted > 0,
            "the ledger admitted every query: an over-admitting ledger would look like this"
        );
    });
}

#[test]
fn a_ledger_without_a_query_kind_routes_that_kind_to_the_pinned_probe() {
    let Some((spec, blockers)) = process() else {
        return;
    };
    on_a_worker(move || {
        let path = ledger_path();
        let Some(real) = ledger(&path) else {
            return;
        };
        // plant an unadmitted entity: the real ledger without its `kind:damage` entity admits no damage query
        let text = fs::read_to_string(&path).expect("the ledger");
        let planted: String = text
            .lines()
            .filter(|l| {
                !l.starts_with("{\"entity\":{\"admitted\":true,\"counts\":")
                    || !l.contains("\"id\":\"kind:damage\"")
            })
            .map(|l| format!("{l}\n"))
            .collect();
        assert_ne!(
            planted.len(),
            text.len(),
            "the kind:damage entity line was not found"
        );
        let dir = std::env::temp_dir().join(format!("areneon-planted-{}", std::process::id()));
        fs::create_dir_all(&dir).expect("a directory");
        let file = dir.join("ledger.jsonl");
        fs::write(&file, planted).expect("the planted ledger");
        let planted = ledger(&file).expect("a planted ledger");
        let (_, native_real, unadmitted_real) = routed_run(&spec, &blockers, &real);
        let (_, native, unadmitted) = routed_run(&spec, &blockers, &planted);
        assert!(
            unadmitted > unadmitted_real,
            "{unadmitted} against {unadmitted_real}"
        );
        assert!(native < native_real, "{native} against {native_real}");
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
        assert!(sampled > 0 && native > 0 && unadmitted > 0);
    });
}
