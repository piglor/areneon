//! Where the wave host's engine stage goes (ADR-034 C-7): the production call pattern on the real engine with the
//! engine port timed call by call.
//!
//! `cargo run --release --example engine_profile -- <dex.json> <teams.txt> <team-sets.json> <games> <slots> <threads>`
//!
//! Three plays of the same plan with a uniform policy (the policy is not under test), each over `Setup::build_wrapped`
//! with a [`Timed`] engine that adds the wall-clock nanoseconds of each `Engine` call to a counter shared by the
//! host's two halves:
//!
//! * `null`: no channels, no encoder (the engine's candidate path alone, the G-a `loop-strings` shape);
//! * `closed`: channels kept and validated, records branded, no encoder;
//! * `closed+rows`: the production host (channels, branded records and the row encoder).
//!
//! One line per play: decisions, the host's own stage clocks (`engine_ns`, `reducer_encoder_ns`) and the engine
//! port's calls, each in microseconds per decision, with the call count and the channel lines and bytes the port
//! returned. `loop-side` is the engine stage minus the port's calls: what the wave does inside its engine timer
//! (the pending filter, the record, the channel validation at the end of a game). Timers never enter a record.

#![allow(clippy::cast_precision_loss)] // timings and ratios only: the counts are far below 2^52

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use areneon_loop::engine::{
    Channel, Engine, EngineError, Outcome, Picked, Request, Slot, Start, Tail,
};
use areneon_loop::host::run_with_policy;
use areneon_loop::policy::NullPolicy;
use areneon_loop::sampler::Player;
use areneon_loop_py::core::{EncoderSetup, PlanRow, Setup, stats_pairs};

const CALLS: [&str; 6] = [
    "start", "pending", "requests", "choose", "outcome", "channel",
];

#[derive(Default)]
struct Counters {
    ns: [AtomicU64; 7],
    calls: [AtomicU64; 7],
    channel_lines: AtomicU64,
    channel_bytes: AtomicU64,
    candidates: AtomicU64,
}

struct Timed<E> {
    inner: E,
    counters: Arc<Counters>,
}

impl<E> Timed<E> {
    fn note(&self, which: usize, since: Instant) {
        let ns = u64::try_from(since.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.counters.ns[which].fetch_add(ns, Ordering::Relaxed);
        self.counters.calls[which].fetch_add(1, Ordering::Relaxed);
    }
}

impl<E: Engine> Engine for Timed<E> {
    fn start(&mut self, starts: &[Start<'_>]) -> Result<(), EngineError> {
        let t = Instant::now();
        let out = self.inner.start(starts);
        self.note(0, t);
        out
    }

    fn pending(&self) -> Vec<(Slot, Player)> {
        let t = Instant::now();
        let out = self.inner.pending();
        self.note(1, t);
        out
    }

    fn requests(&mut self, which: &[(Slot, Player)]) -> Result<Vec<Request>, EngineError> {
        let t = Instant::now();
        let out = self.inner.requests(which);
        self.note(2, t);
        if let Ok(list) = &out {
            let n: usize = list.iter().map(|r| r.candidates.len()).sum();
            self.counters
                .candidates
                .fetch_add(n as u64, Ordering::Relaxed);
        }
        out
    }

    fn choose(&mut self, picks: &[(Slot, Player, usize)]) -> Result<Vec<Picked>, EngineError> {
        let t = Instant::now();
        let out = self.inner.choose(picks);
        self.note(3, t);
        out
    }

    fn outcome(&self, slot: Slot) -> Option<Outcome> {
        let t = Instant::now();
        let out = self.inner.outcome(slot);
        self.note(4, t);
        out
    }

    fn channel(&mut self, slot: Slot, seat: Player) -> Result<Channel, EngineError> {
        let t = Instant::now();
        let out = self.inner.channel(slot, seat);
        self.note(5, t);
        if let Ok(channel) = &out {
            let bytes: usize = channel.lines.iter().map(String::len).sum();
            self.counters
                .channel_lines
                .fetch_add(channel.lines.len() as u64, Ordering::Relaxed);
            self.counters
                .channel_bytes
                .fetch_add(bytes as u64, Ordering::Relaxed);
        }
        out
    }

    fn channel_from(
        &mut self,
        slot: Slot,
        seat: Player,
        start: usize,
    ) -> Result<Tail, EngineError> {
        let t = Instant::now();
        let out = self.inner.channel_from(slot, seat, start);
        self.note(6, t);
        if let Ok(tail) = &out {
            let bytes: usize = tail.lines.iter().map(String::len).sum();
            self.counters
                .channel_lines
                .fetch_add(tail.lines.len() as u64, Ordering::Relaxed);
            self.counters
                .channel_bytes
                .fetch_add(bytes as u64, Ordering::Relaxed);
        }
        out
    }
}

fn plan(games: u32, pool: usize) -> Vec<PlanRow> {
    (0..games)
        .map(|i| {
            let (a, b) = (i as usize % pool, (i as usize + 1) % pool);
            let seed = format!("sodium,{:032x}", u128::from(i) * 0x9E37_79B9_7F4A_7C15 + 1);
            (
                i,
                seed,
                0,
                format!("ledger-{i}"),
                [a, b],
                [format!("team-{a}"), format!("team-{b}")],
                [0, 0],
                None,
            )
        })
        .collect()
}

const ENCODER: &str = r#"{"volatile_buckets":4,"condition_buckets":4,"max_moves":4,"max_team":6,"max_picks":4,"stat_scale":500.0,"turn_scale":100.0}"#;

struct Inputs {
    dex: String,
    teams: Vec<String>,
    sets: String,
    games: u32,
    slots: usize,
    threads: usize,
}

fn play(inputs: &Inputs, label: &str, record: &str, rows: bool) {
    let setup = Setup {
        priors_dir: None,
        dex_path: inputs.dex.clone(),
        teams: inputs.teams.clone(),
        plan: plan(inputs.games, inputs.teams.len()),
        slots: inputs.slots,
        threads: inputs.threads,
        max_turns: 100,
        policy_id: "policy:profile".to_owned(),
        record: record.to_owned(),
        argmax: true,
        truncation_min_ppm: None,
        buckets: None,
        encoder: rows.then(|| EncoderSetup {
            root: concat!(env!("CARGO_MANIFEST_DIR"), "/../..").to_owned(),
            config: ENCODER.to_owned(),
            team_sets: inputs.sets.clone(),
            candidate_budget: 4_000_000,
        }),
    };
    let counters = Arc::new(Counters::default());
    let shared = counters.clone();
    let mut host = setup
        .build_wrapped(None, move |inner| Timed {
            inner,
            counters: shared.clone(),
        })
        .expect("the host builds");
    let t = Instant::now();
    let records = run_with_policy(&mut host, &mut NullPolicy).expect("the plan plays");
    let wall = t.elapsed();
    let stats = stats_pairs(host.stats());
    let get = |name: &str| {
        stats
            .iter()
            .find(|(n, _)| *n == name)
            .map_or(0, |(_, v)| *v)
    };
    let count = get("policy_decisions").max(1);
    let decisions = count as f64;
    let us = |ns: u64| ns as f64 / 1e3 / decisions;
    let engine = get("engine_ns");
    let port: u64 = counters.ns.iter().map(|n| n.load(Ordering::Relaxed)).sum();
    println!(
        "{label}: games {} decisions {} wall_us/dec {:.1} engine_us/dec {:.1} reducer_encoder_us/dec {:.1} \
         port_us/dec {:.1} loop-side_us/dec {:.1} games/s {:.0}",
        records.len(),
        count,
        wall.as_secs_f64() * 1e6 / decisions,
        us(engine),
        us(get("reducer_encoder_ns")),
        us(port),
        us(engine.saturating_sub(port)),
        records.len() as f64 / wall.as_secs_f64(),
    );
    for (k, name) in CALLS.iter().enumerate() {
        let calls = counters.calls[k].load(Ordering::Relaxed);
        println!(
            "  {name}: {:.1} us/dec, {calls} calls",
            us(counters.ns[k].load(Ordering::Relaxed))
        );
    }
    let reads = (counters.calls[5].load(Ordering::Relaxed)
        + counters.calls[6].load(Ordering::Relaxed))
    .max(1) as f64;
    println!(
        "  candidates/dec {:.1}, channel lines/read {:.1}, channel bytes/read {:.0}",
        counters.candidates.load(Ordering::Relaxed) as f64 / decisions,
        counters.channel_lines.load(Ordering::Relaxed) as f64 / reads,
        counters.channel_bytes.load(Ordering::Relaxed) as f64 / reads,
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let read = |i: usize| std::fs::read_to_string(&args[i]).expect("an input file");
    let inputs = Inputs {
        dex: args[1].clone(),
        teams: read(2)
            .lines()
            .filter(|l| !l.is_empty())
            .map(str::to_owned)
            .collect(),
        sets: read(3),
        games: args[4].parse().expect("games"),
        slots: args[5].parse().expect("slots"),
        threads: args[6].parse().expect("threads"),
    };
    println!(
        "games {} slots {} threads {}",
        inputs.games, inputs.slots, inputs.threads
    );
    play(&inputs, "null", "null", false);
    play(&inputs, "closed", "closed", false);
    play(&inputs, "closed+rows", "closed", true);
}
