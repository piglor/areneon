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

/// The timings of one kind of request.
#[derive(Default)]
struct Kind {
    refused: usize,
    block: Vec<u128>,
    bare: Vec<u128>,
    read: Vec<u128>,
}

/// The kind of a request line that has a row: its position in [`KINDS`].
const KINDS: [&str; 3] = ["move", "forced switch", "team preview"];

fn kind_of(raw: &str) -> usize {
    if raw.contains("\"teamPreview\":true") {
        2
    } else {
        usize::from(raw.contains("\"forceSwitch\":"))
    }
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
    let without = encoder(closed, prior, regime, dex, false);
    let mut arena = RowArena::new(&with, 1, MAX_CANDIDATES);
    let mut bare = RowArena::new(&without, 1, MAX_CANDIDATES);
    let mut kinds: [Kind; 3] = std::array::from_fn(|_| Kind::default());
    for battle in reference["battles"].as_array().expect("battles") {
        let id = battle["id"].as_str().expect("a battle id");
        let file = read(&format!("fixtures/showdown/{format}/{folder}/{id}.json"));
        for player in ["p1", "p2"] {
            let team = file["teams"][player].as_array().expect("a team").clone();
            let lines: Vec<String> = file["channels"][player]["lines"]
                .as_array()
                .expect("lines")
                .iter()
                .map(|l| l.as_str().expect("a line").to_owned())
                .collect();
            for _ in 0..repeats {
                let mut a = SeatRows::open(&with, player, &team).expect("a seat");
                let mut b = SeatRows::open(&without, player, &team).expect("a seat");
                for (at, raw) in lines.iter().enumerate() {
                    let Some(kind) = decision_kind(raw) else {
                        continue;
                    };
                    let since = Instant::now();
                    a.sync(&lines[..=at]).expect("the channel is read");
                    let read = since.elapsed().as_nanos();
                    b.sync(&lines[..=at]).expect("the channel is read");
                    let since = Instant::now();
                    let found = a.encode(&with, kind, &[], &mut arena, 0, 0);
                    let took = since.elapsed().as_nanos();
                    let since = Instant::now();
                    b.encode(&without, kind, &[], &mut bare, 0, 0)
                        .expect("a row without the block");
                    let plain = since.elapsed().as_nanos();
                    let of = &mut kinds[kind_of(raw)];
                    if found.is_err() {
                        of.refused += 1;
                        continue;
                    }
                    of.block.push(took.saturating_sub(plain));
                    of.bare.push(plain);
                    of.read.push(read);
                }
            }
        }
    }
    for (kind, of) in KINDS.iter().zip(kinds) {
        println!(
            "{name}, {kind}: {} rows, {} refused; us per decision: the block adds {}; the row without it {}; new lines read {}",
            of.block.len(),
            of.refused,
            summary(of.block),
            summary(of.bare),
            summary(of.read),
        );
    }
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
