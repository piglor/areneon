//! Gate G-a of ADR-032: the loop's overhead on the real engine, with a null observation and a null policy.
//!
//! `cargo run --release --example gate_a -- <dex.json> <teams.txt> <threads> [games-per-thread] [slots] [repeats] [games]`
//!
//! Three measurements on the same pool of N slots and the same Showdown-seeded games, each inside a rayon
//! pool of `threads` workers:
//!
//! * `baseline`: Ninjask's own batch API as `examples/batch_bench.rs` of the fork drives it (`observe` then
//!   `step`, random picks): the rate ADR-032 names (40k to 48k decisions/s per thread).
//! * `raw`: the same API calls the loop makes, with no scheduler: `pending`, candidates (in parallel),
//!   `choose_candidates`, restart a finished slot at once. It isolates the engine's candidate path from the loop.
//! * `loop`: `areneon_loop::wave::run` on two half-waves with the null observer and null policy, sampling with
//!   the real sampler (SHA-256 `u` per decision), records without channels.
//!
//! Output is one line per measurement and repeat; the gate reads the medians.

use std::sync::Arc;
use std::time::Instant;

use areneon_loop::plan::{PlanEntry, SeatKind};
use areneon_loop::policy::{DEFAULT_BUCKETS, NullObserver, NullPolicy};
use areneon_loop::policy_id::Bucket;
use areneon_loop::wave::{Config, RecordMode, SamplingMode, run, run_split};
use areneon_loop_ninjask::{IndexedEngine, NinjaskEngine};
use ninjask::Dex;
use ninjask::batch::Batch;
use ninjask::rng::{Rng, Seed};

fn cpu_seconds() -> f64 {
    // utime + stime of this process, in clock ticks (100 per second on Linux).
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap();
    let rest = &stat[stat.rfind(')').unwrap() + 2..];
    let f: Vec<&str> = rest.split(' ').collect();
    (f[11].parse::<f64>().unwrap() + f[12].parse::<f64>().unwrap()) / 100.0
}

fn seed_of(n: usize) -> String {
    format!("sodium,{:032x}", (n as u128 + 1) * 0x9e37_79b9_7f4a_7c15)
}

fn teams_of(n: usize, pool: usize) -> [usize; 2] {
    [(7 * n) % pool, (7 * n + 3) % pool]
}

struct Result {
    name: &'static str,
    games: usize,
    decisions: u64,
    secs: f64,
    cpu: f64,
}

fn baseline(dex: &Arc<Dex>, teams: &[String], slots: usize, games: usize) -> Result {
    let mut batch = Batch::new(dex.clone(), slots);
    batch.turn_limit = 100;
    let mut started = 0;
    let mut start = |b: &mut Batch, i: usize| {
        let [a, c] = teams_of(started, teams.len());
        b.reset_seeded(
            i,
            [&teams[a], &teams[c]],
            &Seed::Showdown(seed_of(started)),
            None,
        )
        .unwrap();
        started += 1;
    };
    for i in 0..slots {
        start(&mut batch, i);
    }
    let mut rng = Rng::new(1);
    let (mut finished, mut decisions) = (0, 0_u64);
    let (t0, c0) = (Instant::now(), cpu_seconds());
    while finished < games {
        let o = batch.observe();
        let m = o.offsets.len() - 1;
        decisions += m as u64;
        let picks: Vec<(usize, usize, usize)> = (0..m)
            .map(|k| {
                let count = o.offsets[k + 1] - o.offsets[k];
                (
                    o.who[2 * k] as usize,
                    o.who[2 * k + 1] as usize,
                    rng.random(count) as usize,
                )
            })
            .collect();
        batch.step(&picks).unwrap();
        for i in 0..slots {
            if batch.done(i) {
                finished += 1;
                start(&mut batch, i);
            }
        }
    }
    Result {
        name: "baseline",
        games: finished,
        decisions,
        secs: t0.elapsed().as_secs_f64(),
        cpu: cpu_seconds() - c0,
    }
}

fn raw(dex: &Arc<Dex>, teams: &[String], slots: usize, games: usize) -> Result {
    use rayon::prelude::*;
    let mut batch = Batch::new(dex.clone(), slots);
    batch.turn_limit = 100;
    let mut started = 0;
    let mut start = |b: &mut Batch, i: usize| {
        let [a, c] = teams_of(started, teams.len());
        b.reset_seeded(
            i,
            [&teams[a], &teams[c]],
            &Seed::Showdown(seed_of(started)),
            None,
        )
        .unwrap();
        started += 1;
    };
    for i in 0..slots {
        start(&mut batch, i);
    }
    let mut rng = Rng::new(1);
    let (mut finished, mut decisions) = (0, 0_u64);
    let (t0, c0) = (Instant::now(), cpu_seconds());
    while finished < games {
        let pending = batch.pending();
        let counts: Vec<usize> = pending
            .par_iter()
            .map(|(i, s)| batch.battle(*i).unwrap().candidates(*s).unwrap().len())
            .collect();
        decisions += pending.len() as u64;
        let picks: Vec<(usize, usize, usize)> = pending
            .iter()
            .zip(&counts)
            .map(|((i, s), n)| (*i, *s, rng.random(*n as u32) as usize))
            .collect();
        batch.choose_candidates(&picks).unwrap();
        for i in 0..slots {
            if batch.done(i) {
                finished += 1;
                start(&mut batch, i);
            }
        }
    }
    Result {
        name: "raw",
        games: finished,
        decisions,
        secs: t0.elapsed().as_secs_f64(),
        cpu: cpu_seconds() - c0,
    }
}

#[allow(clippy::too_many_arguments)]
fn the_loop(
    name: &'static str,
    indexed: bool,
    halves: Option<&[rayon::ThreadPool; 2]>,
    pool: &rayon::ThreadPool,
    dex: &Arc<Dex>,
    teams: &Arc<Vec<String>>,
    slots: usize,
    games: usize,
) -> Result {
    let plan: Vec<Arc<PlanEntry>> = (0..games)
        .map(|n| {
            let t = teams_of(n, teams.len());
            Arc::new(PlanEntry {
                index: n as u32,
                seed: seed_of(n),
                attempt: 0,
                ledger_hash: String::new(),
                team_indices: t,
                team_hashes: [String::new(), String::new()],
                seats: [SeatKind::Policy, SeatKind::Policy],
            })
        })
        .collect();
    let cfg = Arc::new(Config {
        policy_id: "policy:gate-a".to_owned(),
        sampling: SamplingMode::Sample {
            truncation_min_ppm: None,
        },
        // The default buckets plus one above them: a doubles move request can list more than 384 candidates
        // (450 seen), which the default buckets refuse (an attempt failure).
        buckets: DEFAULT_BUCKETS
            .iter()
            .copied()
            .chain([Bucket {
                max_candidates: 1024,
                rows: 128,
            }])
            .collect(),
        record: RecordMode::Null,
        observer: Arc::new(NullObserver),
    });
    let (t0, c0) = (Instant::now(), cpu_seconds());
    let result = if let (true, Some(pools)) = (indexed, halves) {
        run_split(
            [&pools[0], &pools[1]],
            &cfg,
            &plan,
            slots,
            |n| IndexedEngine::new(dex.clone(), teams.clone(), n).unwrap(),
            &mut NullPolicy,
        )
    } else if indexed {
        run(
            pool,
            &cfg,
            &plan,
            slots,
            |n| IndexedEngine::new(dex.clone(), teams.clone(), n).unwrap(),
            &mut NullPolicy,
        )
    } else {
        run(
            pool,
            &cfg,
            &plan,
            slots,
            |n| NinjaskEngine::new(dex.clone(), teams.clone(), n, false).unwrap(),
            &mut NullPolicy,
        )
    }
    .unwrap();
    if std::env::var_os("GATE_A_BUCKETS").is_some() {
        for ((role, max), stat) in &result.stats.replays {
            eprintln!("bucket {role:?} <= {max}: rows {}", stat.rows);
        }
    }
    Result {
        name,
        games: result.records.len(),
        decisions: result.stats.policy_decisions,
        secs: t0.elapsed().as_secs_f64(),
        cpu: cpu_seconds() - c0,
    }
}

/// `S` independent loops (`--game-processes S` of the ADR, here as threads of one process), each with its own pool
/// of `threads / S` workers and `games / S` games: how a generation uses many cores when its plan is small.
fn sharded(
    shards: usize,
    threads: usize,
    dex: &Arc<Dex>,
    teams: &Arc<Vec<String>>,
    games: usize,
) -> Result {
    let (t0, c0) = (Instant::now(), cpu_seconds());
    let handles: Vec<_> = (0..shards)
        .map(|k| {
            let (dex, teams) = (dex.clone(), teams.clone());
            let width = threads / shards + usize::from(k < threads % shards);
            let share = games / shards + usize::from(k < games % shards);
            std::thread::spawn(move || {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(width.max(1))
                    .build()
                    .unwrap();
                the_loop("shard", true, None, &pool, &dex, &teams, share, share)
            })
        })
        .collect();
    let parts: Vec<Result> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    Result {
        name: "loop-sharded",
        games: parts.iter().map(|p| p.games).sum(),
        decisions: parts.iter().map(|p| p.decisions).sum(),
        secs: t0.elapsed().as_secs_f64(),
        cpu: cpu_seconds() - c0,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dex = Arc::new(Dex::from_json(&std::fs::read_to_string(&args[1]).unwrap()).unwrap());
    let teams: Arc<Vec<String>> = Arc::new(
        std::fs::read_to_string(&args[2])
            .unwrap()
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(String::from)
            .collect(),
    );
    let threads: usize = args[3].parse().unwrap();
    let per_thread: usize = args.get(4).and_then(|x| x.parse().ok()).unwrap_or(1500);
    let slots: usize = args.get(5).and_then(|x| x.parse().ok()).unwrap_or(4096);
    let repeats: usize = args.get(6).and_then(|x| x.parse().ok()).unwrap_or(3);
    // A seventh argument fixes the plan size (768 is a generation of the main lineage, all in flight at once).
    let games: usize = args
        .get(7)
        .and_then(|x| x.parse().ok())
        .unwrap_or(per_thread * threads);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    // One pool per half-wave, half the threads each (the `loop-split` measurement).
    let split = [0, 1].map(|i| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(
                threads.div_ceil(2).max(1) - usize::from(i == 1 && threads % 2 == 1 && threads > 1),
            )
            .build()
            .unwrap()
    });
    for rep in 0..repeats {
        for which in [
            "baseline",
            "raw",
            "loop-indexed",
            "loop-split",
            "loop-sharded",
            "loop-strings",
        ] {
            if std::env::var("GATE_A_ONLY").is_ok_and(|only| !only.split(',').any(|o| o == which)) {
                continue;
            }
            let r = match which {
                "baseline" => pool.install(|| baseline(&dex, &teams, slots, games)),
                "raw" => pool.install(|| raw(&dex, &teams, slots, games)),
                "loop-indexed" => the_loop(
                    "loop-indexed",
                    true,
                    None,
                    &pool,
                    &dex,
                    &teams,
                    slots,
                    games,
                ),
                "loop-sharded" => sharded(
                    std::env::var("GATE_A_SHARDS")
                        .ok()
                        .and_then(|x| x.parse().ok())
                        .unwrap_or_else(|| (threads / 4).max(1)),
                    threads,
                    &dex,
                    &teams,
                    games,
                ),
                "loop-split" => the_loop(
                    "loop-split",
                    true,
                    Some(&split),
                    &pool,
                    &dex,
                    &teams,
                    slots,
                    games,
                ),
                _ => the_loop(
                    "loop-strings",
                    false,
                    None,
                    &pool,
                    &dex,
                    &teams,
                    slots,
                    games,
                ),
            };
            println!(
                "{} threads={threads} rep={rep} slots={slots} games={} decisions={} secs={:.2} dec/s={:.0} dec/s/thread={:.0} cpu_s={:.1} dec/cpu_s={:.0}",
                r.name,
                r.games,
                r.decisions,
                r.secs,
                r.decisions as f64 / r.secs,
                r.decisions as f64 / r.secs / threads as f64,
                r.cpu,
                r.decisions as f64 / r.cpu,
            );
        }
    }
}
