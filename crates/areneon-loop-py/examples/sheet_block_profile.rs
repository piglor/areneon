//! What the `opponent_sheet` block costs the native loop per decision: each request of the committed corpora encoded by the
//! production row encoder on the real engine, with the block and without it.
//!
//! `cargo run --release --example sheet_block_profile -- <dex.json> <open-dex.json> <repeats>`
//!
//! One line per regime and kind of request (a move, a forced switch, Team Preview): the rows, those the encoder refused, and the
//! median, mean and 99th percentile microseconds the block adds to a row (the row with it, built, encoded and hashed, the
//! trapping check on the engine included, less the same row without it), of the row without it, and of the channel's new lines read. One thread. It is a measurement of this machine at this time: nothing it prints enters a record or a hash.

use std::fmt::Write;
use std::path::PathBuf;
use std::time::Instant;

use areneon_loop::encode::{RowArena, RowEncoder, SeatRows};
use areneon_loop::routing::{BATTLE_LEDGER_SUFFIX, ledger_path};
use areneon_loop_py::core::{EncoderSetup, row_encoder_on};
use areneon_observe::encoder_driver::decision_kind;
use areneon_observe::player_view::Regime;
use areneon_observe_core::encoder::MAX_CANDIDATES;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("the repository root")
}

fn bytes(path: &str) -> Vec<u8> {
    std::fs::read(root().join(path)).unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn read(path: &str) -> Value {
    serde_json::from_slice(&bytes(path)).unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn sha256(path: &str) -> String {
    Sha256::digest(bytes(path))
        .iter()
        .fold(String::new(), |mut hex, b| {
            let _ = write!(hex, "{b:02x}");
            hex
        })
}

/// The production encoder of a regime, with the block (built from the live files, as a run's configuration names them) or without.
fn encoder(format: &str, prior: &str, regime: Regime, dex: &str, with_sheet: bool) -> RowEncoder {
    let mut config = json!({
        "volatile_buckets": 4, "condition_buckets": 4, "max_moves": 4, "max_team": 6, "max_picks": 4,
        "stat_scale": 500.0, "turn_scale": 100.0,
    });
    if with_sheet {
        let hash = "d".repeat(64);
        let prior = format!("config/opponent-model/{format}/{prior}");
        let vocabulary = format!("fixtures/showdown/{format}/team-vocabulary.json");
        let shown = format!("fixtures/showdown/{format}/shown-species.json");
        let belief = format!("config/opponent-model/{format}/belief.v2.json");
        let ledger = ledger_path(&PathBuf::new(), format, BATTLE_LEDGER_SUFFIX);
        let ledger = ledger.to_str().expect("a text path");
        config["options"] = json!({"opponent_sheet": {
            "feature_set": "opponent-sheet/1", "feature_set_hash": hash,
        }});
        config["sheet"] = json!({
            "prior": prior, "vocabulary": vocabulary, "belief_config": belief,
            "features_hash": hash, "routing_ledger": ledger,
            "sha256": {
                "prior": sha256(&prior), "vocabulary": sha256(&vocabulary),
                "shown_species": sha256(&shown), "belief_config": sha256(&belief),
                "routing_ledger": sha256(ledger),
            },
        });
    }
    let setup = EncoderSetup {
        root: root().to_string_lossy().into_owned(),
        config: config.to_string(),
        team_sets: "[]".to_owned(),
        candidate_budget: 4096,
    };
    row_encoder_on(&setup, regime, 0, Some(dex)).unwrap_or_else(|e| panic!("{e}"))
}


/// Every request of the folder's games: the whole row, timed, and the SHA-256 over the blocks' hashes.
fn bench(name: &str, reference: &str, folder: &str, regime: Regime, dex: &str, repeats: usize) {
    let active = read("config/regulation/active.json");
    let closed = active["format_id"].as_str().expect("a format id");
    let format = match regime {
        Regime::Closed => closed,
        Regime::Open => active["open_format_id"].as_str().expect("a format id"),
    };
    let reference = read(reference);
    let prior = reference["prior"].as_str().expect("a prior");
    let with = encoder(closed, prior, regime, dex, true);
    let mut arena = RowArena::new(&with, 1, MAX_CANDIDATES);
    let mut files: Vec<PathBuf> = std::fs::read_dir(root().join(format!("fixtures/showdown/{format}/{folder}")))
        .expect("a folder").map(|e| e.expect("an entry").path())
        .filter(|p| p.extension().is_some_and(|e| e == "json")).collect();
    files.sort();
    for pass in 0..repeats {
        let (mut ns, mut refused, mut hash) = (Vec::new(), 0, Sha256::new());
        for path in &files {
            let file: Value = serde_json::from_slice(&std::fs::read(path).expect("a file")).expect("json");
            for player in ["p1", "p2"] {
                let Some(team) = file["teams"][player].as_array().cloned() else { continue };
                let Some(lines) = file["channels"][player]["lines"].as_array() else { continue };
                let lines: Vec<String> = lines.iter().map(|l| l.as_str().expect("a line").to_owned()).collect();
                let mut seat = SeatRows::open(&with, player, &team).expect("a seat");
                for (at, raw) in lines.iter().enumerate() {
                    let Some(kind) = decision_kind(raw) else { continue };
                    if seat.sync(&lines[..=at]).is_err() { break; }
                    let since = Instant::now();
                    let found = seat.encode(&with, kind, &[], &mut arena, 0, 0);
                    let took = since.elapsed().as_nanos();
                    match found {
                        Ok(row) => { ns.push(took); hash.update(row.sheet_sha256.unwrap_or_default()); }
                        Err(_) => refused += 1,
                    }
                }
            }
        }
        ns.sort_unstable();
        let at = |p: usize| ns[(ns.len() - 1) * p / 1000] / 1000;
        let mean = ns.iter().sum::<u128>() / ns.len() as u128 / 1000;
        let hex: String = hash.finalize().iter().take(8).map(|b| format!("{b:02x}")).collect();
        println!("{name} pass {pass}: memo so far {:?}", with.sheet_memo());
        println!("{name} pass {pass}: n {} refused {refused} mean {mean} us p50 {} p90 {} p99 {} blocks {hex}", ns.len(), at(500), at(900), at(990));
    }
}

fn rss_kib() -> u64 {
    let text = std::fs::read_to_string("/proc/self/status").expect("a status");
    let line = text.lines().find(|l| l.starts_with("VmRSS")).expect("a line");
    line.split_whitespace().nth(1).expect("a number").parse().expect("a number")
}

/// 512 games at once, both seats: every seat's six Pokemon asked in turn while the battle reveals more of them.
fn memory() {
    use areneon_loop::belief::prior::{BeliefConfig, UsagePrior};
    use areneon_loop::belief::solve::{BeliefSolver, KEPT_LIMIT, OpponentMon, Records};
    use areneon_loop::belief::slot::SlotEvidence;
    use areneon_loop::belief::vocab::BeliefVocabulary;
    let format = "gen9championsvgc2026regmd";
    let prior = UsagePrior::read(&read(&format!("config/opponent-model/{format}/generator-matched.mixture-r-v1.a2eddd7d.json"))).expect("a prior");
    let vocabulary = BeliefVocabulary::read(&read(&format!("fixtures/showdown/{format}/team-vocabulary.json")), &read(&format!("fixtures/showdown/{format}/shown-species.json"))).expect("a vocabulary");
    let config = BeliefConfig::read(&read(&format!("config/opponent-model/{format}/belief.v2.json"))).expect("a config");
    for limit in [KEPT_LIMIT, 1 << 20] {
        let solver = BeliefSolver::new(Records { prior: prior.clone(), vocabulary: vocabulary.clone(), config: config.clone() }, limit);
        let mut state = 7u64;
        let mut below = |n: usize| { state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (state >> 33) as usize % n };
        let mut seats: Vec<Vec<OpponentMon>> = (0..1024).map(|_| {
            let mut at: Vec<usize> = Vec::new();
            while at.len() < 6 { let k = below(prior.species.len()); if !at.contains(&k) { at.push(k); } }
            at.into_iter().map(|k| { let id = prior.species[k].id.clone(); OpponentMon { base_species: id.clone(), species: Some(id.clone()), phantom: false, sheet: None, evidence: SlotEvidence { shown: Some(id), level: Some(50), ..SlotEvidence::default() } } }).collect()
        }).collect();
        let before = rss_kib();
        let (mut asked, mut ok) = (0u32, 0u32);
        let since = Instant::now();
        for turn in 0..12 {
            for mons in &mut seats {
                let who = below(4);
                let ev = &mut mons[who].evidence;
                ev.settled = true;
                if turn % 2 == 0 && ev.moves.len() < 4 {
                    let shown = ev.shown.clone().expect("a species");
                    let entry = vocabulary.roster.iter().find(|r| r.id == shown).expect("an entry");
                    let m = entry.moves[below(entry.moves.len())].clone();
                    if !ev.moves.contains(&m) { ev.moves.push(m); }
                }
                asked += 1;
                ok += u32::from(solver.values(mons, None).is_ok());
            }
        }
        let us = since.elapsed().as_micros() / u128::from(asked);
        println!("memory: limit {limit}: {} works held after {asked} requests ({ok} beliefs) of 1024 seats, {us} us each, resident +{} KiB", solver.memo().held, rss_kib().saturating_sub(before));
    }
}


/// `threads` threads over one encoder, each playing every seat of the closed corpus from its own offset.
fn threads(dex: &str, count: usize) {
    let active = read("config/regulation/active.json");
    let format = active["format_id"].as_str().expect("a format id");
    let reference = read("fixtures/native-loop/belief-blocks.json");
    let with = encoder(format, reference["prior"].as_str().expect("a prior"), Regime::Closed, dex, true);
    let mut seats: Vec<(&str, Vec<Value>, Vec<String>)> = Vec::new();
    let mut files: Vec<PathBuf> = std::fs::read_dir(root().join(format!("fixtures/showdown/{format}/random"))).expect("a folder").map(|e| e.expect("an entry").path()).filter(|p| p.extension().is_some_and(|e| e == "json")).collect();
    files.sort();
    for path in &files {
        let file: Value = serde_json::from_slice(&std::fs::read(path).expect("a file")).expect("json");
        for player in ["p1", "p2"] {
            let Some(team) = file["teams"][player].as_array().cloned() else { continue };
            let Some(lines) = file["channels"][player]["lines"].as_array() else { continue };
            seats.push((player, team, lines.iter().map(|l| l.as_str().expect("a line").to_owned()).collect()));
        }
    }
    let since = Instant::now();
    let rows: usize = std::thread::scope(|scope| {
        let hands: Vec<_> = (0..count).map(|t| {
            let (seats, with) = (&seats, &with);
            std::thread::Builder::new().stack_size(16 << 20).spawn_scoped(scope, move || {
                let mut arena = RowArena::new(with, 1, MAX_CANDIDATES);
                let mut rows = 0;
                for (player, team, lines) in seats.iter().cycle().skip(t * 7).take(seats.len()) {
                    let mut seat = SeatRows::open(with, player, team).expect("a seat");
                    for (at, raw) in lines.iter().enumerate() {
                        let Some(kind) = decision_kind(raw) else { continue };
                        if seat.sync(&lines[..=at]).is_err() { break; }
                        rows += usize::from(seat.encode(with, kind, &[], &mut arena, 0, 0).is_ok());
                    }
                }
                rows
            }).expect("a thread")
        }).collect();
        hands.into_iter().map(|h| h.join().expect("a thread ended well")).sum()
    });
    let us = since.elapsed().as_micros() as f64;
    println!("threads {count}: {rows} rows, {:.0} rows/s", rows as f64 / us * 1e6);
}

fn main() {
    let first = std::env::args().nth(1).unwrap_or_default();
    if first == "threads" {
        let dex = std::env::args().nth(2).expect("a dex");
        for count in [1, 4, 14] { threads(&dex, count); }
        return;
    }
    if first == "session" {
        let (closed, open) = (std::env::args().nth(2).expect("a dex"), std::env::args().nth(3).expect("a dex"));
        let active = read("config/regulation/active.json");
        let format = active["format_id"].as_str().expect("a format id");
        let reference = read("fixtures/native-loop/belief-blocks.json");
        let prior = reference["prior"].as_str().expect("a prior");
        let start = rss_kib();
        for request in 1..=200 {
            let since = Instant::now();
            let pair = [encoder(format, prior, Regime::Closed, &closed, true), encoder(format, prior, Regime::Open, &open, true)];
            let ms = since.elapsed().as_millis();
            if [1, 2, 10, 50, 100, 200].contains(&request) {
                println!("session request {request}: two encoders in {ms} ms, resident +{} KiB, (built, held) {:?}", rss_kib().saturating_sub(start), areneon_loop::encode::serving_counts());
            }
            drop(pair);
        }
        return;
    }
    if std::env::args().nth(1).as_deref() == Some("memory") {
        memory();
        return;
    }
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [closed, open, repeats] = args.as_slice() else {
        eprintln!("usage: sheet_block_profile <dex.json> <open-dex.json> <repeats>");
        std::process::exit(2);
    };
    let repeats: usize = repeats.parse().expect("a repeat count");
    let (closed, open) = (closed.clone(), open.clone());
    // The worker's own threads have a stack of this size.
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(move || {
            let of = |name: &str| format!("fixtures/native-loop/{name}.json");
            bench(
                "closed",
                &of("belief-blocks"),
                "random",
                Regime::Closed,
                &closed,
                repeats,
            );
            bench(
                "open",
                &of("open-blocks"),
                "open-regime",
                Regime::Open,
                &open,
                repeats,
            );
        })
        .expect("a thread")
        .join()
        .expect("the profile ran");
}
