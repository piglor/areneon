//! What the damage feature rows cost a whole worker: real games with a uniform policy, set up as a worker sets them up.
//!
//! `cargo run --release --example feature_worker_profile -- <dex.json> <teams.txt> <team-sets.json> <ledger, under the root>
//! <feature set, or none> <games> <slots> <threads> <pinned processes>`
//!
//! One line: the policy decisions per second, and the CPU milliseconds per decision of this process and of its services. The policy is
//! uniform, so no time of a network is in it. A measurement of this machine at this time: nothing it prints enters a record.

#![allow(clippy::cast_precision_loss)] // timings and ratios only

#[path = "../tests/common/features.rs"]
mod member;

use std::time::Instant;

use areneon_loop::host::run_with_policy;
use areneon_loop::policy::NullPolicy;
use areneon_loop_py::core::{EncoderSetup, Setup};
use areneon_loop_py::features_config::feature_serving;
use member::root;
use serde_json::json;
use sha2::{Digest, Sha256};

const HASH: &str = "c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0";
/// The clock ticks of `/proc` in a second, the same on every Linux this runs on.
const TICKS: f64 = 100.0;

/// The parent and the CPU seconds of the process `/proc/<pid>` is of.
fn cpu_of(pid: &str) -> Option<(u32, f64)> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let fields: Vec<&str> = stat.rsplit_once(')')?.1.split_whitespace().collect();
    let ticks = |at: usize| fields.get(at)?.parse::<f64>().ok();
    let parent = fields.get(1)?.parse().ok()?;
    Some((parent, (ticks(11)? + ticks(12)?) / TICKS))
}

/// The CPU seconds of this process, of its pinned probes and of its validator.
fn cpu() -> [f64; 3] {
    let own = cpu_of("self").map_or(0.0, |(_, seconds)| seconds);
    let mut out = [own, 0.0, 0.0];
    let entries = std::fs::read_dir("/proc").into_iter().flatten();
    for pid in entries.filter_map(|entry| entry.ok()?.file_name().into_string().ok()) {
        let Some((parent, seconds)) = cpu_of(&pid) else {
            continue;
        };
        if parent == std::process::id() {
            let line = std::fs::read_to_string(format!("/proc/{pid}/cmdline")).unwrap_or_default();
            out[1 + usize::from(line.contains("legality-service"))] += seconds;
        }
    }
    out
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [
        dex,
        teams,
        sets,
        ledger,
        set,
        games,
        slots,
        threads,
        processes,
    ] = args.as_slice()
    else {
        panic!("nine arguments, see the head of this file");
    };
    let read = |path: &str| std::fs::read_to_string(path).expect("a readable file");
    let count = |text: &str| text.parse::<u32>().expect("a number");
    let teams: Vec<String> = read(teams).lines().map(str::to_owned).collect();
    let mut config = json!({
        "volatile_buckets": 4, "condition_buckets": 4, "max_moves": 4, "max_team": 6, "max_picks": 4,
        "stat_scale": 500.0, "turn_scale": 100.0,
    });
    if set != "none" {
        config["options"] =
            json!({"candidate_features": {"feature_set": set, "feature_set_hash": HASH}});
        config["features"] = member::member(dex, Some(ledger), u64::from(count(processes)));
    }
    let run = |games: u32, first: u32| {
        let plan = (0..games).map(|i| {
            let pair = [i as usize % teams.len(), (i as usize * 7 + 1) % teams.len()];
            let seed = format!("sodium,{:032x}", u128::from(first + i) * 0x9E37_79B9 + 1);
            let names = pair.map(|t| format!("team-{t}"));
            (i, seed, 0, "ledger".to_owned(), pair, names, [0, 0], None)
        });
        let mut host = Setup {
            priors_dir: None,
            dex_path: dex.clone(),
            teams: teams.clone(),
            plan: plan.collect(),
            slots: count(slots) as usize,
            threads: count(threads) as usize,
            max_turns: 100,
            policy_id: "policy:profile".to_owned(),
            record: "closed".to_owned(),
            argmax: false,
            truncation_min_ppm: None,
            buckets: None,
            encoder: Some(EncoderSetup {
                root: root().to_string_lossy().into_owned(),
                config: config.to_string(),
                team_sets: read(sets),
                candidate_budget: 400_000,
            }),
        }
        .build()
        .expect("the host")
        .skipping();
        let mut records = run_with_policy(&mut host, &mut NullPolicy).expect("the games");
        records.sort_by_key(|r| r.plan_index);
        let whole = Sha256::digest(format!("{records:?}").as_bytes());
        let hash: String = whole.iter().map(|b| format!("{b:02x}")).collect();
        println!("  records {hash}");
        let skipped = host.skipped().len();
        (
            records.iter().map(|r| r.decisions.len()).sum::<usize>(),
            skipped,
        )
    };
    // the services start and the first queries are answered before the clock does
    run(8, 1_000_000);
    let (before, started) = (cpu(), Instant::now());
    let (decisions, skipped) = run(count(games), 0);
    let (seconds, after) = (started.elapsed().as_secs_f64(), cpu());
    let per = |at: usize| (after[at] - before[at]) * 1000.0 / decisions as f64;
    println!(
        "{set} threads {threads} pinned {processes}: {decisions} decisions of {games} games ({skipped} skipped), {:.0} decisions/s, CPU ms/decision: worker {:.2}, probe {:.2}, validator {:.2}",
        decisions as f64 / seconds,
        per(0),
        per(1),
        per(2),
    );
    // who answered the queries of all the games, the warm-up's included: the serving is the process's, found again by its configuration
    if let Some(features) = config.get("features") {
        let serving = feature_serving(&root(), features, set, HASH).expect("the serving");
        println!("  {:?}", serving.counts());
    }
}
