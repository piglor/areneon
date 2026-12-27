//! What the damage feature rows cost the native loop per decision: the committed battles' move requests built by the production path,
//! the native layer in this process where the ledger admits a query and the pinned probe's service for the rest.
//!
//! `cargo run --release --example damage_rows_profile -- <rows reference dir> <dex.json> <ledger.jsonl> <threads> <repeats>`
//!
//! It also says how much of a decision's time goes to the native layer, the pinned probe and the validator.
//!
//! The reference directory is `native-rows-ref.ts`'s: it gives the candidates, and the rows built here must equal its rows. Two figures:
//! the time of one decision on one thread (the wait for the service included, so it is the CPU of both), and the decisions per second of
//! `threads` threads that share one pinned service and one validator, as the seats of a worker do. A measurement of this machine at this
//! time: nothing it prints enters a record or a hash.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use areneon_loop::damage_seat::{LazyLine, LazyService, SharedSource, SharedTransport};
use areneon_loop::features::{FeatureServing, RowServices, SeatFeatures};
use areneon_loop::native_port::{NativeFailure, ProbeQuery};
use areneon_loop::native_probe::{LedgerAdmission, read_ko_blockers};
use areneon_loop::row_probe::{NativeOutcome, NativePool, PooledNative};
use areneon_loop::wire::{Transport, TransportError};
use areneon_loop_ninjask::probe::in_process_probe;
use areneon_observe::cache::{LegalityError, Outcome, Source};
use ninjask::Dex;
use rayon::prelude::*;
use serde_json::Value;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("the repository root")
}

fn read(path: &Path) -> Value {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// One seat of one battle: its channel, its team and the requests with their candidates and rows.
struct Seat {
    name: String,
    lines: Vec<String>,
    team: Vec<Value>,
    requests: Vec<(usize, Vec<String>)>,
    rows: Vec<Option<Value>>,
}

fn seats(dir: &Path) -> (Vec<Seat>, String) {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .expect("the reference directory")
        .map(|e| e.expect("an entry").path())
        .collect();
    paths.sort();
    let mut hash = String::new();
    let strings = |list: &Value| -> Vec<String> {
        list.as_array()
            .expect("a list")
            .iter()
            .map(|v| v.as_str().expect("a string").to_owned())
            .collect()
    };
    let seats = paths
        .iter()
        .map(|path| {
            let file = read(path);
            file["hashes"]["probe-damage/1"]
                .as_str()
                .expect("a hash")
                .clone_into(&mut hash);
            let battle = read(&root().join(file["file"].as_str().expect("a file")));
            let name = file["seat"].as_str().expect("a seat").to_owned();
            Seat {
                lines: strings(&battle["channels"][&name]["lines"]),
                team: battle["teams"][&name].as_array().expect("a team").clone(),
                requests: file["requests"]
                    .as_array()
                    .expect("requests")
                    .iter()
                    .map(|r| {
                        let index = r["index"].as_u64().expect("an index");
                        (
                            usize::try_from(index).expect("a line"),
                            strings(&r["candidates"]),
                        )
                    })
                    .collect(),
                rows: file["records"]
                    .as_array()
                    .expect("records")
                    .iter()
                    .map(|r| r.get("value").map(|value| value["probe-damage/1"].clone()))
                    .collect(),
                name,
            }
        })
        .collect();
    (seats, hash)
}

/// The time a part of the path took, its calls and the queries or sets in them.
#[derive(Default)]
struct Clock {
    ns: AtomicU64,
    calls: AtomicU64,
}

impl Clock {
    fn time<R>(&self, work: impl FnOnce() -> R) -> R {
        let started = Instant::now();
        let done = work();
        let ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.ns.fetch_add(ns, Ordering::Relaxed);
        self.calls.fetch_add(1, Ordering::Relaxed);
        done
    }

    /// Milliseconds and calls so far, and start again.
    fn take(&self) -> (f64, u64) {
        let ns = Duration::from_nanos(self.ns.swap(0, Ordering::Relaxed));
        (
            ns.as_secs_f64() * 1000.0,
            self.calls.swap(0, Ordering::Relaxed),
        )
    }
}

/// The parts that leave the builder: the native layer, the pinned probe's service and the validator's.
#[derive(Default)]
struct Parts {
    native: Clock,
    pinned: Clock,
    legality: Clock,
}

struct Timed<T>(T, Arc<Parts>);

impl<T: NativeOutcome> NativeOutcome for Timed<T> {
    fn outcome(&mut self, query: &ProbeQuery) -> Result<Value, NativeFailure> {
        self.1.native.time(|| self.0.outcome(query))
    }
}

impl<T: Transport> Transport for Timed<T> {
    fn call(&mut self, query: &Value) -> Result<Value, TransportError> {
        self.1.pinned.time(|| self.0.call(query))
    }
}

impl<T: Source> Source for Timed<T> {
    fn resolve(
        &mut self,
        format_id: &str,
        commit: &str,
        sets: &[Value],
    ) -> Result<Vec<Outcome>, LegalityError> {
        self.1
            .legality
            .time(|| self.0.resolve(format_id, commit, sets))
    }
}

fn service(script: &str, more: &[&str]) -> (String, Vec<String>) {
    let mut args = vec![root().join(script).to_string_lossy().into_owned()];
    args.extend(more.iter().map(|&a| a.to_owned()));
    ("node".to_owned(), args)
}

fn serving(hash: &str, dex: &Arc<Dex>, ledger: &Path, parts: &Arc<Parts>) -> FeatureServing {
    let root = root();
    let format = areneon_loop::active::format_id().expect("the active format");
    let header: Value = serde_json::from_str(
        std::fs::read_to_string(ledger)
            .expect("the ledger")
            .lines()
            .next()
            .expect("a header"),
    )
    .expect("a header");
    let pin = |value: &Value| value.as_str().expect("a commit").to_owned();
    let engine = pin(&header["header"]["showdown_commit"]);
    let admission = LedgerAdmission::read(
        ledger,
        &pin(&header["header"]["backend"]["backend_commit"]),
        &engine,
    )
    .and_then(|ledger| {
        let forms = format!("fixtures/showdown/{format}/form-table.json");
        ledger.with_form_table(&root.join(forms), &engine)
    })
    .expect("the ledger verifies");
    let blockers = read_ko_blockers(&root.join(format!("config/mechanics/{format}.json")))
        .expect("the mechanics config");
    let dex = Arc::clone(dex);
    let (probe, probe_args) = service(
        "packages/showdown-bridge/scripts/probe-service.ts",
        &["--whole"],
    );
    let (legality, legality_args) =
        service("packages/showdown-bridge/scripts/legality-service.ts", &[]);
    let timed = Arc::clone(parts);
    FeatureServing::new(
        &root,
        "probe-damage/1",
        hash.to_owned(),
        RowServices {
            native: Arc::new(NativePool::new(Box::new(move || -> PooledNative {
                let probe = in_process_probe(Arc::clone(&dex), blockers.clone());
                Box::new(Timed(probe, Arc::clone(&timed)))
            }))),
            admission: Arc::new(admission),
            pinned: SharedTransport::new(Box::new(Timed(
                LazyLine::new(probe, probe_args, Duration::from_mins(2)),
                Arc::clone(parts),
            ))),
            legality: SharedSource::new(Box::new(Timed(
                LazyService::new(
                    legality,
                    legality_args,
                    root.clone(),
                    Duration::from_mins(2),
                ),
                Arc::clone(parts),
            ))),
        },
    )
    .expect("the serving")
}

/// Build the seat's rows and hold them to the reference; the time of each decision.
fn play(seat: &Seat, serving: &FeatureServing) -> Vec<Duration> {
    let mut features = SeatFeatures::open(serving, &seat.name).expect("a seat");
    let mut times = Vec::new();
    for ((index, candidates), want) in seat.requests.iter().zip(&seat.rows) {
        let started = Instant::now();
        let got = features.next(
            serving,
            &seat.lines[..=*index],
            &seat.team,
            candidates.clone(),
        );
        times.push(started.elapsed());
        match (got, want) {
            (Ok(rows), Some(want)) => assert_eq!(&rows, want, "a row differs"),
            (Err(_), None) => break,
            (got, _) => panic!("another outcome than the reference's: {got:?}"),
        }
    }
    times
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [dir, dex, ledger, threads, repeats] = args.as_slice() else {
        panic!(
            "usage: damage_rows_profile <rows dir> <dex.json> <ledger.jsonl> <threads> <repeats>"
        );
    };
    let threads: usize = threads.parse().expect("a thread count");
    let repeats: usize = repeats.parse().expect("a repeat count");
    let dex = Arc::new(
        Dex::from_json(&std::fs::read_to_string(dex).expect("the format export"))
            .expect("the format export"),
    );
    let (seats, hash) = seats(Path::new(dir));
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("a pool");
    let parts = Arc::new(Parts::default());
    for repeat in 0..repeats {
        // a serving of its own each time: the pinned service's memo must not carry the answers of the run before
        let one = serving(&hash, &dex, Path::new(ledger), &parts);
        play(&seats[0], &one); // starts the services
        let before = one.counts();
        parts.native.take();
        parts.pinned.take();
        parts.legality.take();
        let started = Instant::now();
        let mut times: Vec<Duration> = seats[1..].iter().flat_map(|s| play(s, &one)).collect();
        let wall = started.elapsed();
        let counts = one.counts();
        times.sort();
        let ms = |t: Duration| t.as_secs_f64() * 1000.0;
        let n = times.len();
        let mean = ms(times.iter().sum()) / f64::from(u32::try_from(n).expect("a count"));
        let native = counts.native - before.native;
        let unadmitted = counts.unadmitted - before.unadmitted;
        let abstained: u64 =
            counts.abstained.values().sum::<u64>() - before.abstained.values().sum::<u64>();
        println!(
            "run {repeat}, one thread: {n} decisions; ms per decision mean {mean:.3}, median {:.3}, p95 {:.3}, p99 {:.3}; \
             queries: {native} native, {unadmitted} not admitted, {abstained} abstained; wall {:.1} s",
            ms(times[n / 2]),
            ms(times[n * 95 / 100]),
            ms(times[n * 99 / 100]),
            wall.as_secs_f64(),
        );
        let per = |(ms, calls): (f64, u64)| {
            let n = f64::from(u32::try_from(n).expect("a count"));
            let calls = f64::from(u32::try_from(calls).expect("a count"));
            format!("{:.3} ms in {:.2} calls", ms / n, calls / n)
        };
        println!(
            "run {repeat}, one thread, per decision: native layer {}; pinned probe {}; validator {}; the rest is the builder's",
            per(parts.native.take()),
            per(parts.pinned.take()),
            per(parts.legality.take()),
        );
        let all = serving(&hash, &dex, Path::new(ledger), &parts);
        play(&seats[0], &all);
        let started = Instant::now();
        let built: usize = pool.install(|| {
            seats[1..]
                .par_iter()
                .with_max_len(1)
                .map(|s| play(s, &all).len())
                .sum()
        });
        let wall = started.elapsed().as_secs_f64();
        println!(
            "run {repeat}, {threads} threads, one pinned service: {built} decisions in {wall:.1} s, {:.0} per second",
            f64::from(u32::try_from(built).expect("a count")) / wall,
        );
    }
}
