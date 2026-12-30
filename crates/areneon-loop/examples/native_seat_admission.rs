//! The native `damage-aware@v3` seat's admission run (ADR-032 L4b-2b-ii, ADR-031 `admission/1`, #1588).
//!
//! ```text
//! cargo run --release --locked -p areneon-loop --example native_seat_admission -- \
//!   --games SHARD0.json,SHARD1.json,... --bin $ARENEON_NINJASK_PROBE --dex $ARENEON_NINJASK_DATA/format/<format>.json \
//!   --mechanics config/mechanics/<format>.json --ledger config/backends/<format>.native-probe.admission.<suffix>.jsonl \
//!   --ninjask-commit <gitlink sha> --showdown-commit <pinned engine sha> --backend-commit <areneon sha of the code under test> --out RECORD.json \
//!   [--forms fixtures/showdown/<format>/form-table.json] [--shadow-ppm 10000] [--min-decisions 200000] [--root .]
//! ```
//!
//! The games are fresh records from `packages/team-dataset/scripts/differential-native-seat.ts record`: seeded battles of the
//! backend version's fresh draw (`freshSeed`, `differential-fresh/1`) played by the TypeScript `damage-aware@v3` actor, with every
//! probe answer it met. Two passes over every game:
//!
//! 1. the shadowed native seat: the real native probe where the committed ledger admits a query, the recorded answers of the pinned
//!    probe for every other; choices, the nine counts and the queries asked are compared with the TypeScript actor's at every
//!    decision, and a sample of the decisions (`--shadow-ppm`) is also decided with every query answered by the pinned probe
//!    (the ADR-031 shadow hook), which never changes a choice;
//! 2. the per-query comparison: every admitted query the record holds is asked of the native probe and the answers are compared with
//!    the pinned probe's.
//!
//! The result is one JSON line `{record, record_hash}` (`record_hash` is SHA-256 of the record's canonical JSON); the record names the
//! ledger it was made under by the SHA-256 of its bytes (`ledger_sha256`; the ledger itself is checked on reading: its commit, the
//! pinned engine, its evidence floor and every entity's flag recomputed from its counts). The run is admitted only with zero differences
//! of any kind, at least `--min-decisions` decisions, and evidence that the native probe took part: queries compared, queries answered
//! natively and decisions shadowed all above zero, at least half of the queries the ledger admitted answered natively (the rest
//! abstained at the layer) and `native:process` abstentions (the probe never started or died) under 1% of them. The exit code is 1 on any difference (a smoke
//! run with fewer decisions than the floor is "not admitted" and still exits 0).

#![allow(clippy::pedantic)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use areneon_loop::damage_seat::{MAX_PROCESS_FAILURE_PPM, MIN_NATIVE_SHARE_PPM};
use areneon_loop::native_port::Routed;
use areneon_loop::native_probe::{
    Gated, LedgerAdmission, NativeProbeProcess, ProcessSpec, START_TIMEOUT, read_ko_blockers,
};
use areneon_loop::observed::{SeatTables, seat_tables_sha256};
use areneon_loop::replay::{
    Cross, RecordedTransport, Shared, mismatches, play_game, play_game_shadowed, read_games,
};
use areneon_loop::shadow::ShadowPolicy;
use areneon_loop::wire::WireProbe;
use areneon_observe::jcs::canonicalize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn flags() -> Result<BTreeMap<String, String>, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut out = BTreeMap::new();
    let mut at = 0;
    while at < args.len() {
        let name = args[at]
            .strip_prefix("--")
            .ok_or_else(|| format!("{} is not a flag", args[at]))?;
        let value = args
            .get(at + 1)
            .ok_or_else(|| format!("--{name} needs a value"))?;
        out.insert(name.to_string(), value.clone());
        at += 2;
    }
    Ok(out)
}

#[derive(Default)]
struct Totals {
    games: u64,
    decisions: u64,
    scored: u64,
    choice: u64,
    counts: u64,
    queries_asked: u64,
    structure: u64,
    examples: Vec<String>,
    compared: u64,
    abstained: u64,
    differing: u64,
    differing_keys: Vec<String>,
    native: u64,
    unadmitted: u64,
    /// `unadmitted` by reason (a diagnostic on stderr; the record does not hold it).
    unadmitted_by: BTreeMap<String, u64>,
    routed_abstained: BTreeMap<String, u64>,
    sampled: u64,
    equal: u64,
    shadow_differences: u64,
    reference_errors: u64,
}

impl Totals {
    fn note(&mut self, found: Vec<String>) {
        for line in found {
            if line.contains("the choice differs") {
                self.choice += 1;
            } else if line.contains("the counts differ") {
                self.counts += 1;
            } else if line.contains("the queries asked differ") {
                self.queries_asked += 1;
            } else {
                self.structure += 1;
            }
            if self.examples.len() < 20 {
                self.examples.push(line);
            }
        }
    }

    fn differences(&self) -> u64 {
        self.choice
            + self.counts
            + self.queries_asked
            + self.structure
            + self.differing
            + self.shadow_differences
    }
}

fn run() -> Result<ExitCode, String> {
    let flags = flags()?;
    let flag = |name: &str| -> Result<&String, String> {
        flags
            .get(name)
            .ok_or_else(|| format!("--{name} is required"))
    };
    let number = |name: &str, fallback: u64| -> Result<u64, String> {
        flags.get(name).map_or(Ok(fallback), |v| {
            v.parse().map_err(|_| format!("--{name} is a number"))
        })
    };
    let root = PathBuf::from(flags.get("root").map_or(".", String::as_str));
    let spec = ProcessSpec {
        bin: PathBuf::from(flag("bin")?),
        prefix: Vec::new(),
        dex: PathBuf::from(flag("dex")?),
        timeout: Duration::from_secs(120),
        start: START_TIMEOUT,
    };
    let mechanics = Path::new(flag("mechanics")?);
    let blockers = read_ko_blockers(mechanics)?;
    let tables_sha256 = seat_tables_sha256(&root, mechanics).map_err(|e| e.to_string())?;
    let ninjask_commit = flag("ninjask-commit")?.clone();
    let backend_commit = flag("backend-commit")?.clone();
    let showdown_commit = flag("showdown-commit")?.clone();
    let mut ledger = LedgerAdmission::read(
        Path::new(flag("ledger")?),
        &ninjask_commit,
        &showdown_commit,
    )?;
    // the engine's forme table (`--forms`): a declared Mega Evolution is named by its Mega forme and answered natively where admitted
    if let Some(forms) = flags.get("forms") {
        ledger = ledger.with_form_table(Path::new(forms), &showdown_commit)?;
    }
    let shadow_ppm = number("shadow-ppm", 10_000)?;
    let min_decisions = number("min-decisions", 200_000)?;
    let tables = SeatTables::shared(&root).map_err(|e| e.to_string())?;
    let mut totals = Totals::default();
    let mut fresh = Value::Null;
    let started = Instant::now();
    for file in flag("games")?.split(',') {
        let record = read_games(Path::new(file))?;
        if totals.games == 0 {
            fresh = record["fresh"].clone();
        } else if record["fresh"] != fresh {
            return Err("the shards are not of one fresh draw".to_string());
        }
        let seed = fresh["seed"].as_str().unwrap_or("00").to_string();
        let policy = ShadowPolicy::new(&seed, shadow_ppm)?;
        for game in record["games"].as_array().ok_or("a record has no games")? {
            let fallback =
                || WireProbe::new(RecordedTransport::new(&record).expect("a probe table"));
            let native = || NativeProbeProcess::new(spec.clone(), blockers.clone());
            // pass 1: the routed seat, shadowed
            let routed = Shared::new(Routed::new(native(), fallback(), &ledger));
            let (played, shadow) = play_game_shadowed(
                &record,
                tables,
                game,
                (routed.clone(), fallback()),
                policy.clone(),
                totals.games,
            )?;
            totals.note(mismatches(game, &played));
            totals.sampled += shadow.sampled;
            totals.equal += shadow.equal;
            totals.shadow_differences += shadow.differences.len() as u64;
            totals.reference_errors += shadow.reference_errors;
            let counts = routed.get().counts().clone();
            totals.native += counts.native;
            totals.unadmitted += counts.unadmitted;
            for (reason, n) in counts.unadmitted_by {
                *totals.unadmitted_by.entry(reason).or_default() += n;
            }
            for (entity, n) in counts.abstained {
                *totals.routed_abstained.entry(entity).or_default() += n;
            }
            // pass 2: the native probe against the pinned probe, query by query, on the admitted content
            let cross = Shared::new(Cross::new(Gated::new(native(), &ledger), fallback()));
            play_game(&record, tables, game, cross.clone())?;
            let cross = cross.get();
            totals.compared += cross.checked;
            totals.abstained += cross.abstained;
            totals.differing += cross.differences.len() as u64;
            for key in &cross.differences {
                if totals.differing_keys.len() < 5 {
                    totals
                        .differing_keys
                        .push(hex(&Sha256::digest(key.as_bytes())));
                }
            }
            totals.games += 1;
            totals.decisions += played.len() as u64;
            totals.scored += game["counts"]["scored_decisions"].as_u64().unwrap_or(0);
        }
        eprintln!(
            "{file}: {} decisions, {} differences so far, {:.0} s",
            totals.decisions,
            totals.differences(),
            started.elapsed().as_secs_f64()
        );
    }
    // the pinned probe's share of the seat's queries, by the ledger's reason (the entity or pair it lacks; `mega` is a declared
    // Mega Evolution): the top 25, with the decisions they were asked over
    let mut why: Vec<(&String, &u64)> = totals.unadmitted_by.iter().collect();
    why.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    eprintln!(
        "pinned queries: {} not admitted ({:.2} per decision) of {} decisions, {} answered natively",
        totals.unadmitted,
        totals.unadmitted as f64 / totals.decisions.max(1) as f64,
        totals.decisions,
        totals.native
    );
    for (reason, n) in why.into_iter().take(25) {
        eprintln!("  unadmitted {n:>9} {reason}");
    }
    let differences = totals.differences();
    let attempted: u64 = totals.native + totals.routed_abstained.values().sum::<u64>();
    let process_failures = totals
        .routed_abstained
        .get("native:process")
        .copied()
        .unwrap_or(0);
    let participated = totals.compared > 0
        && totals.native > 0
        && totals.sampled > 0
        && u128::from(totals.native) * 1_000_000
            >= u128::from(attempted) * u128::from(MIN_NATIVE_SHARE_PPM)
        && u128::from(process_failures) * 1_000_000
            <= u128::from(attempted) * u128::from(MAX_PROCESS_FAILURE_PPM);
    let admitted =
        differences == 0 && totals.decisions >= min_decisions && fresh.is_object() && participated;
    let mut record = json!({
        "schema_version": 1,
        "kind": "native-seat-admission",
        "rule": "admission/1",
        "policy_id": "damage-aware@v3",
        "backend": {
            "kind": "native-damage-aware",
            "backend_format": 1,
            "backend_commit": backend_commit,
            "probe_commit": ninjask_commit,
        },
        "ledger_sha256": ledger.sha256(),
        "seat_tables_sha256": tables_sha256,
        "showdown_commit": showdown_commit,
        "fresh": fresh,
        "games": totals.games,
        "decisions": totals.decisions,
        "scored_decisions": totals.scored,
        "choice_differences": totals.choice,
        "count_differences": totals.counts,
        "query_sequence_differences": totals.queries_asked,
        "structure_differences": totals.structure,
        "examples": totals.examples,
        "queries": {
            "compared": totals.compared,
            "abstained": totals.abstained,
            "differing": totals.differing,
            "differing_key_hashes": totals.differing_keys,
        },
        "routing": {
            "native": totals.native,
            "unadmitted": totals.unadmitted,
            "abstained": totals.routed_abstained,
        },
        "shadow": {
            "rate_ppm": shadow_ppm,
            "sampled": totals.sampled,
            "equal": totals.equal,
            "differences": totals.shadow_differences,
            "reference_errors": totals.reference_errors,
        },
        "min_decisions": min_decisions,
        "admitted": admitted,
    });
    if !ledger.forms_sha256().is_empty() {
        record["form_table_sha256"] = json!(ledger.forms_sha256());
    }
    let hash = hex(&Sha256::digest(
        canonicalize(&record)
            .map_err(|e| format!("{e:?}"))?
            .as_bytes(),
    ));
    let line = canonicalize(&json!({"record": record, "record_hash": hash}))
        .map_err(|e| format!("{e:?}"))?;
    std::fs::write(flag("out")?, format!("{line}\n")).map_err(|e| e.to_string())?;
    eprintln!(
        "{} games, {} decisions, {} differences, admitted: {admitted}, {:.0} s",
        totals.games,
        totals.decisions,
        differences,
        started.elapsed().as_secs_f64()
    );
    Ok(if differences == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn main() -> ExitCode {
    // the observation tables are large fixed-capacity values: a stack of its own
    let worker = std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(run)
        .map_err(|e| e.to_string())
        .and_then(|handle| handle.join().map_err(|_| "the run panicked".to_string()))
        .and_then(|result| result);
    match worker {
        Ok(code) => code,
        Err(why) => {
            eprintln!("native_seat_admission: {why}");
            ExitCode::from(2)
        }
    }
}
