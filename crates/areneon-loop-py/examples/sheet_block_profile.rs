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

/// Median, mean and 99th percentile, in microseconds.
fn summary(mut ns: Vec<u128>) -> String {
    if ns.is_empty() {
        return "none".to_owned();
    }
    ns.sort_unstable();
    let at = |permille: usize| ns[(ns.len() - 1) * permille / 1000] / 1000;
    let mean = ns.iter().sum::<u128>() / ns.len() as u128 / 1000;
    format!("median {} mean {mean} p99 {}", at(500), at(990))
}


use areneon_loop::belief::prof;
use std::collections::{BTreeMap, HashSet};

fn spread(mut v: Vec<u64>) -> String {
    if v.is_empty() { return "none".to_owned(); }
    v.sort_unstable();
    let at = |p: usize| v[(v.len() - 1) * p / 1000];
    format!("n {} p50 {} p90 {} p99 {} max {}", v.len(), at(500), at(900), at(990), at(1000))
}

fn profile(name: &str, reference: &str, folder: &str, regime: Regime, dex: &str, repeats: usize) {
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
    let (mut plain, mut kinds) = (Vec::new(), [0usize; 3]);
    let mut totals: BTreeMap<usize, (u64, u64)> = BTreeMap::new();
    let (mut rows, mut refused, mut beliefs) = (0u64, 0u64, 0u64);
    let (mut slot_seen, mut slot_same_prev, mut slot_new_game, mut block_same_prev, mut block_new_game, mut changed) = (0u64, 0u64, 0u64, 0u64, 0u64, [0u64; 7]);
    let mut corpus: HashSet<String> = HashSet::new();
    let mut slowest: Vec<u64> = Vec::new();
    for path in &files {
        let file: Value = serde_json::from_slice(&std::fs::read(path).expect("a file")).expect("json");
        if file.get("channels").is_none() || file.get("teams").is_none() { continue; }
        for player in ["p1", "p2"] {
            let Some(team) = file["teams"][player].as_array().cloned() else { continue };
            let Some(lines) = file["channels"][player]["lines"].as_array() else { continue };
            let lines: Vec<String> = lines.iter().map(|l| l.as_str().expect("a line").to_owned()).collect();
            for pass in 0..=repeats {
                // The last pass is instrumented, the others only timed.
                let timed = pass < repeats;
                prof::ON.set(!timed);
                let mut a = SeatRows::open(&with, player, &team).expect("a seat");
                let mut last: Vec<String> = Vec::new();
                let mut game: HashSet<String> = HashSet::new();
                let mut blocks: HashSet<String> = HashSet::new();
                for (at, raw) in lines.iter().enumerate() {
                    let Some(kind) = decision_kind(raw) else { continue };
                    if a.sync(&lines[..=at]).is_err() { break; }
                    prof::SLOTS.with(|s| s.borrow_mut().clear());
                    let since = Instant::now();
                    let found = a.encode(&with, kind, &[], &mut arena, 0, 0);
                    let took = since.elapsed().as_nanos();
                    if timed {
                        if found.is_ok() { plain.push(took); slowest.push(took as u64 / 1000); }
                        continue;
                    }
                    kinds[usize::from(raw.contains("\"forceSwitch\":")) + 2 * usize::from(raw.contains("\"teamPreview\":true"))] += 1;
                    rows += 1;
                    if found.is_err() { refused += 1; }
                    let slots = prof::SLOTS.with(|s| std::mem::take(&mut *s.borrow_mut()));
                    if slots.is_empty() { continue; }
                    beliefs += 1;
                    let key: Vec<String> = slots.iter().map(|s| s.split('\u{1}').next().expect("a part").to_owned()).collect();
                    let mut differ = 0;
                    for (i, k) in key.iter().enumerate() {
                        slot_seen += 1;
                        if last.get(i).map(|l| l.split('\u{1}').next().expect("a part")) == Some(k.as_str()) { slot_same_prev += 1; } else { differ += 1; }
                        if game.insert(k.clone()) { slot_new_game += 1; }
                        corpus.insert(k.splitn(2, '|').nth(1).expect("a part").to_owned());
                    }
                    changed[differ] += 1;
                    if last == slots { block_same_prev += 1; }
                    if blocks.insert(slots.join("/")) { block_new_game += 1; }
                    last = slots;
                }
            }
        }
    }
    prof::ON.set(false);
    println!("== {name}: {} files, {rows} rows (move, switch, preview: {kinds:?}), {refused} refused, {beliefs} beliefs", files.len());
    println!("us per row, not instrumented: {}", summary(plain));
    println!("us spread: {}", spread(slowest));
    for (i, span) in prof::NAMES.iter().enumerate() {
        let ns = prof::NS.with(|n| n[i].replace(0));
        let calls = prof::CALLS.with(|n| n[i].replace(0));
        totals.insert(i, (ns, calls));
        println!("  {span:22} {:10.1} us/row {:10.1} calls/row", ns as f64 / 1000.0 / rows as f64, calls as f64 / rows as f64);
    }
    prof::BITS.with(|b| for (k, v) in std::mem::take(&mut *b.borrow_mut()) { println!("  size {k}: {}", spread(v)); });
    println!("  slots {slot_seen}: same as the decision before {slot_same_prev}, new in the game {slot_new_game}, distinct in the corpus {}", corpus.len());
    println!("  blocks: same inputs as the decision before {block_same_prev}, new in the game {block_new_game}; slots changed per decision (0..6) {changed:?}");
}

fn main() {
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
            profile(
                "closed",
                &of("belief-blocks"),
                "random",
                Regime::Closed,
                &closed,
                repeats,
            );
            profile(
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
