//! The Python-free game worker: `wave-request/1` on stdin, records on stdout.
//!
//! The process does what `python -m areneon_ml.native_play.wave_host` does, byte for byte but for the order of the
//! records (they come as their games end, not by plan index), with the policy behind a
//! port ([`policy::PolicyPort`]) instead of torch: it reads one request line, builds the host over the request's plan
//! (the ADR-033 encoder on, so every parked policy row is encoded into the host's row arena), plays the whole plan with
//! the issuing loop ([`driver`]), and writes one `record` event per game, then `done` with the counters and the four
//! stages in nanoseconds. It has no `PyO3`, CUDA, torch or network dependency.
//!
//! Fail closed. A malformed request exits with code 2, any other failure with code 1, the message a rule sentence
//! (never a value of the request). Each record is checked against the plan and written as soon as its game has ended, so
//! an attempt that fails later has written records too; `done` comes last, only after the whole attempt finished with
//! every game of the plan accounted for, so a stream without `done` is never a complete wave and its records are not used.
//! A thread of its own turns the records into lines and writes them, so a slow reader never holds up the play; what waits
//! for it is at most the request's games.
//!
//! `--requests single` (the default) serves one request line and requires the input to end after it. `--requests
//! session` serves request lines until the input ends: the policy (for a ring worker, the mapped and validated ring
//! and its liveness watch) is set up once before the first request, then each line is played, its events and `done`
//! written and flushed, and the process exits 0 at the end of the input. A malformed or failed request ends the
//! session with its exit code after the output of the requests before it. The host, the engine threads and the
//! environment file are per request; the ring's sequence numbers go on across requests.

pub mod driver;
pub mod events;
pub mod policy;
pub mod request;
pub mod ring;
pub mod ring_layout;
pub mod ring_sys;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::io::{BufRead, Write};
use std::sync::{Arc, mpsc};

use areneon_loop::host::Host;
use areneon_loop::json::Json;
use areneon_loop::policy_id::Bucket;
use areneon_loop::record::NativeGameRecord;
use rayon::ThreadPool;
use serde_json::Value;

use crate::core::{EncoderSetup, PlanRow, PortEngine, Setup, worker_pool};
use events::{
    ContractError, RecordCheck, Report, end_lines, record_line, split_stats, with_skips,
    write_environment,
};
use policy::{FakePolicy, PolicyPort};
use request::{
    Entry, RequestError, SEAT_DAMAGE_AWARE, SEAT_RANDOM_LEGAL, WaveRequest, parse_request,
};

pub const EXIT_REQUEST: i32 = 2;
pub const EXIT_FAILURE: i32 = 1;
const DEFAULT_SLOTS: usize = 64;
const HALVES: usize = 2;
const PREFIX: &str = "areneon wave host";
/// The candidate widths of the default buckets (ADR-032 section 2 and erratum A1): one table with the rows.
const DEFAULT_WIDTHS: [u32; 6] = [16, 32, 64, 128, 384, 1024];

/// Why the worker did not play: a request it does not serve (exit 2) or a failure (exit 1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fail {
    Request(String),
    Failure(String),
}

impl Fail {
    #[must_use]
    pub const fn code(&self) -> i32 {
        match self {
            Self::Request(_) => EXIT_REQUEST,
            Self::Failure(_) => EXIT_FAILURE,
        }
    }
}

impl fmt::Display for Fail {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Request(m) | Self::Failure(m) => f.write_str(m),
        }
    }
}

impl From<RequestError> for Fail {
    fn from(e: RequestError) -> Self {
        Self::Request(e.0)
    }
}

impl From<ContractError> for Fail {
    fn from(e: ContractError) -> Self {
        Self::Failure(e.0)
    }
}

fn failure(rule: &str) -> Fail {
    Fail::Failure(rule.to_owned())
}

/// The process's arguments: where the engine data and the encoder's configuration are, and how to play. The request
/// carries what is played; the arguments carry the rest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Args {
    /// The format export (`dex.json`) the host reads.
    pub dex: String,
    /// The open format's export, for the entries of a request that name the open regime; `None` refuses such an entry.
    pub open_dex: Option<String>,
    /// The root of the engine data.
    pub root: String,
    /// The encoder's configuration (a JSON file: `core::encoder_config`).
    pub encoder_config: String,
    pub policy: PolicyKind,
    /// One row count for every bucket; `None` is the defaults.
    pub rows: Option<u32>,
    pub slots: usize,
    /// One request per process, or many.
    pub requests: RequestMode,
    pub regime: String,
    /// Whether the closed and the open games of a request are played at the same time, or one regime after the other. The
    /// games are the same; together takes fewer calls of the policy and more memory.
    pub regimes_together: bool,
    /// Whether every game of a request may be in flight at once (up to `slots`), or half of them.
    pub all_in_flight: bool,
    /// Whether a half-wave goes on by itself after its choices ([`Host::going_on`]).
    pub halves_go_on: bool,
    pub damage_aware_config: Option<String>,
    /// The ring client's arguments, exactly when the policy is [`PolicyKind::Ring`].
    pub ring: Option<RingArgs>,
}

/// How many request lines a process serves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequestMode {
    /// One line, then the input must end.
    Single,
    /// Lines until the input ends.
    Session,
}

/// What the inference service tells a worker it spawned (`docs/architecture/native-inference-ring.md`, start-up).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RingArgs {
    /// The ring's memfd, inherited from the service (sealed against resizing).
    pub ring_fd: i32,
    pub req_fd: i32,
    pub done_fd: i32,
    pub service_pid: i32,
    /// The encoder's version string, `enc<format>:<64 hex>`: the ring header must carry its parts.
    pub encoder_version: String,
    /// The environment document (`inference-env.json` content) of the service, a JSON file.
    pub environment: String,
}

/// Where the probabilities come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolicyKind {
    /// [`policy::FakePolicy`]: no network, for tests and the protocol's own checks.
    Fake,
    /// [`ring::RingPolicy`]: the per-GPU inference service over the `ring/1` shared-memory object.
    Ring,
}

/// The names [`parse_args`] takes.
const KNOWN_ARGUMENTS: [&str; 19] = [
    "dex",
    "open-dex",
    "root",
    "encoder-config",
    "policy",
    "rows",
    "slots",
    "requests",
    "regime",
    "regimes",
    "in-flight",
    "halves",
    "damage-aware-config",
    "ring-fd",
    "ring-req-fd",
    "ring-done-fd",
    "service-pid",
    "encoder-version",
    "environment",
];

/// The arguments of the command line (`--name value` pairs).
///
/// # Errors
/// [`Fail::Request`] for an unknown or repeated argument, a missing value or a value that does not parse.
pub fn parse_args(argv: &[String]) -> Result<Args, Fail> {
    let usage = |m: &str| Fail::Request(m.to_owned());
    let mut found: BTreeMap<&str, &str> = BTreeMap::new();
    let mut rest = argv.iter();
    while let Some(name) = rest.next() {
        let Some(key) = name.strip_prefix("--") else {
            return Err(usage("arguments are --name value pairs"));
        };
        let Some(value) = rest.next() else {
            return Err(usage("every argument has a value"));
        };
        if found.insert(key, value).is_some() {
            return Err(usage("an argument is given once"));
        }
    }
    if found.keys().any(|k| !KNOWN_ARGUMENTS.contains(k)) {
        return Err(usage("an argument is not one this worker takes"));
    }
    let need = |key: &str| {
        found
            .get(key)
            .map(|v| (*v).to_owned())
            .ok_or_else(|| usage("give --dex, --root, --encoder-config and --policy"))
    };
    let number = |key: &str| -> Result<Option<usize>, Fail> {
        found
            .get(key)
            .map(|v| {
                v.parse::<usize>()
                    .ok()
                    .filter(|n| *n >= 1)
                    .ok_or_else(|| usage("--rows and --slots are whole numbers of at least 1"))
            })
            .transpose()
    };
    let policy = match need("policy")?.as_str() {
        "fake" => PolicyKind::Fake,
        "ring" => PolicyKind::Ring,
        _ => return Err(usage("--policy is fake or ring")),
    };
    let ring = if policy == PolicyKind::Ring {
        let fd = |key: &str| {
            need(key)?
                .parse::<i32>()
                .map_err(|_| usage("the ring descriptors and the service pid are whole numbers"))
        };
        Some(RingArgs {
            ring_fd: fd("ring-fd")?,
            req_fd: fd("ring-req-fd")?,
            done_fd: fd("ring-done-fd")?,
            service_pid: fd("service-pid")?,
            encoder_version: need("encoder-version")?,
            environment: need("environment")?,
        })
    } else {
        None
    };
    let regime = found.get("regime").copied().unwrap_or("closed");
    if !matches!(regime, "closed" | "open") {
        return Err(usage("--regime is closed or open"));
    }
    let regimes_together = match found.get("regimes").copied().unwrap_or("apart") {
        "apart" => false,
        "together" => true,
        _ => return Err(usage("--regimes is apart or together")),
    };
    let all_in_flight = match found.get("in-flight").copied().unwrap_or("half") {
        "half" => false,
        "all" => true,
        _ => return Err(usage("--in-flight is half or all")),
    };
    let halves_go_on = match found.get("halves").copied().unwrap_or("turn") {
        "turn" => false,
        "go-on" => true,
        _ => return Err(usage("--halves is turn or go-on")),
    };
    let requests = match found.get("requests").copied().unwrap_or("single") {
        "single" => RequestMode::Single,
        "session" => RequestMode::Session,
        _ => return Err(usage("--requests is single or session")),
    };
    Ok(Args {
        dex: need("dex")?,
        open_dex: found.get("open-dex").map(|v| (*v).to_owned()),
        root: need("root")?,
        encoder_config: need("encoder-config")?,
        policy,
        rows: number("rows")?
            .map(|n| u32::try_from(n).map_err(|_| usage("--rows is at most 4294967295")))
            .transpose()?,
        slots: number("slots")?.unwrap_or(DEFAULT_SLOTS),
        requests,
        regime: regime.to_owned(),
        regimes_together,
        all_in_flight,
        halves_go_on,
        damage_aware_config: found.get("damage-aware-config").map(|v| (*v).to_owned()),
        ring,
    })
}

/// The games in flight, of both half-waves together: at most `limit`, and at most half of the games, or `all` of them.
/// With half of them each slot plays one game after another, so a wave has more and smaller steps.
#[must_use]
pub fn slots_for(games: usize, limit: usize, all: bool) -> usize {
    let most = if all { games } else { games.div_ceil(HALVES) };
    limit.min(most).max(1)
}

/// The buckets: the default widths, each with `rows` rows (512, and 128 for the widest, without).
#[must_use]
pub fn buckets_with(rows: Option<u32>) -> Vec<Bucket> {
    DEFAULT_WIDTHS
        .iter()
        .map(|&max_candidates| Bucket {
            max_candidates,
            rows: rows.unwrap_or(if max_candidates >= 1024 { 128 } else { 512 }),
        })
        .collect()
}

fn read_text(path: &str, rule: &str) -> Result<String, Fail> {
    fs::read_to_string(path).map_err(|_| failure(rule))
}

/// The damage-aware seat's configuration text, required exactly when the plan seats it. Fail closed: a plan that seats
/// the native damage-aware without a configuration naming its admission record is refused here, before a host is
/// built or an engine started. The host then checks the record itself.
fn damage_aware_config(request: &WaveRequest, args: &Args) -> Result<Option<Value>, Fail> {
    if !request
        .entries
        .iter()
        .any(|e| e.seats.contains(&SEAT_DAMAGE_AWARE))
    {
        return Ok(None);
    }
    let Some(path) = &args.damage_aware_config else {
        return Err(failure(
            "a damage-aware seat needs --damage-aware-config naming its admission record: \
             no admitted record, no seat",
        ));
    };
    let text = fs::read_to_string(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            failure("the damage-aware configuration does not exist: no admitted record, no seat")
        } else {
            failure("the damage-aware configuration is a readable JSON object")
        }
    })?;
    let Ok(Value::Object(mut config)) = serde_json::from_str::<Value>(&text) else {
        return Err(failure(
            "the damage-aware configuration is a readable JSON object",
        ));
    };
    if config.contains_key("team_sets") {
        return Err(failure(
            "the damage-aware configuration is a JSON object; the request carries the team sets",
        ));
    }
    // the pool's teams as sets are the request's; a seat reads its own team's by index
    config.insert(
        "team_sets".to_owned(),
        Value::Array(
            request
                .teams
                .iter()
                .map(|t| Value::Array(t.sets.clone()))
                .collect(),
        ),
    );
    Ok(Some(Value::Object(config)))
}

fn plan_rows(request: &WaveRequest) -> Result<Vec<PlanRow>, Fail> {
    let dense: BTreeMap<u64, usize> = request
        .teams
        .iter()
        .enumerate()
        .map(|(i, t)| (t.index, i))
        .collect();
    let hashes: BTreeMap<u64, &str> = request
        .teams
        .iter()
        .map(|t| (t.index, t.hash.as_str()))
        .collect();
    let unknown = || failure("an entry names a team the request does not carry");
    request
        .entries
        .iter()
        .map(|e| {
            let [a, b] = e.teams;
            let place = |t: u64| dense.get(&t).copied().ok_or_else(unknown);
            let hash = |t: u64| hashes.get(&t).map(|h| (*h).to_owned()).ok_or_else(unknown);
            // the baseline seed goes to the host exactly when a seat is 2 (random-legal)
            let baseline = e
                .seats
                .contains(&SEAT_RANDOM_LEGAL)
                .then_some(e.baseline_seed);
            Ok((
                e.game,
                e.seed.clone(),
                request.attempt,
                request.ledger_hash.clone(),
                [place(a)?, place(b)?],
                [hash(a)?, hash(b)?],
                e.seats,
                baseline,
            ))
        })
        .collect()
}

/// `enc<format>:<64 hex>` as the ring header carries it.
fn parse_encoder_version(text: &str) -> Option<(u32, [u8; 32])> {
    let (format, hex) = text.strip_prefix("enc")?.split_once(':')?;
    if hex.len() != 64
        || !hex
            .chars()
            .all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c))
    {
        return None;
    }
    let mut digest = [0_u8; 32];
    for (i, byte) in digest.iter_mut().enumerate() {
        *byte = u8::from_str_radix(hex.get(2 * i..2 * i + 2)?, 16).ok()?;
    }
    Some((format.parse().ok()?, digest))
}

/// The liveness rule and the eventfds of a ring worker, taken first thing: before any request is read.
fn open_wakes(args: &Args) -> Result<Option<ring_sys::Eventfds>, Fail> {
    let Some(ring) = &args.ring else {
        return Ok(None);
    };
    let rule = || {
        failure("the ring descriptors and the service are not what the inference service passed")
    };
    let mut wakes = ring_sys::Eventfds::adopt(ring.req_fd, ring.done_fd).map_err(|_| rule())?;
    wakes.watch_service(ring.service_pid).map_err(|_| rule())?;
    Ok(Some(wakes))
}

/// The environment document of the inference service (a JSON file), read as it is now.
fn read_environment(path: &str) -> Result<Json, Fail> {
    let value: Value = serde_json::from_str(&read_text(
        path,
        "the environment document is a readable file",
    )?)
    .map_err(|_| failure("the environment document is JSON"))?;
    Ok(events::json_of(&value)?)
}

fn ring_policy(
    args: &Args,
    ring: &RingArgs,
    buckets: &[Bucket],
    wakes: ring_sys::Eventfds,
) -> Result<Box<dyn PolicyPort>, Fail> {
    if ring.ring_fd == ring.req_fd || ring.ring_fd == ring.done_fd {
        return Err(failure(
            "the ring, req and done descriptors are three descriptors",
        ));
    }
    let Some((encoder_format, encoder_digest)) = parse_encoder_version(&ring.encoder_version)
    else {
        return Err(failure(
            "the encoder version is enc<format>:<64 lower-case hex digits>",
        ));
    };
    let config: Value = serde_json::from_str(&read_text(
        &args.encoder_config,
        "the encoder configuration is a readable file",
    )?)
    .map_err(|_| failure("the encoder configuration is JSON"))?;
    let max_picks = config
        .get("max_picks")
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| failure("the encoder configuration has a max_picks"))?;
    let environment = read_environment(&ring.environment)?;
    let object = ring_sys::adopt_ring(ring.ring_fd)
        .map_err(|_| failure("the ring descriptor is not a sealed inherited memfd"))?;
    let to_u32 = |n: usize| u32::try_from(n).map_err(|_| failure("a ring parameter is too large"));
    let params = ring_layout::RingParams {
        encoder_format,
        encoder_digest,
        halves: to_u32(HALVES)?,
        buckets: buckets.iter().map(|b| (b.max_candidates, b.rows)).collect(),
        max_picks,
        max_rows: to_u32(areneon_observe_core::encoder::MAX_ROWS)?,
        slots: to_u32(areneon_observe_core::encoder::SLOTS)?,
        strides: vec![0; ring_layout::N_TENSORS],
    };
    Ok(Box::new(ring::RingPolicy::new(
        object,
        wakes,
        params,
        environment,
    )))
}

fn make_policy(
    args: &Args,
    buckets: &[Bucket],
    wakes: Option<ring_sys::Eventfds>,
) -> Result<Box<dyn PolicyPort>, Fail> {
    match (args.policy, &args.ring, wakes) {
        (PolicyKind::Ring, Some(ring), Some(wakes)) => ring_policy(args, ring, buckets, wakes),
        (PolicyKind::Ring, _, _) => Err(failure("a ring policy needs its ring arguments")),
        (PolicyKind::Fake, _, _) => Ok(Box::new(FakePolicy::new(buckets))),
    }
}

/// The request's `inference_env_path` names `inference-env.json` (a request error, as in the Python host).
fn check_environment_name(path: &str) -> Result<(), Fail> {
    if std::path::Path::new(path)
        .file_name()
        .and_then(|n| n.to_str())
        == Some(events::FINGERPRINT_FILE)
    {
        Ok(())
    } else {
        Err(Fail::Request(format!(
            "the inference_env_path names {}",
            events::FINGERPRINT_FILE
        )))
    }
}

/// What takes each checked record when its game has ended; an error (the output is closed) fails the attempt.
type SendRecord<'a> = dyn FnMut(NativeGameRecord) -> Result<(), String> + 'a;
const UNWRITTEN: &str = "the events cannot be written";

/// One attempt over a request: its records go to `send`, and the stdout lines that end the wave are returned.
///
/// # Errors
/// [`Fail`]: nothing is committed.
fn play(
    request: &WaveRequest,
    args: &Args,
    wakes: Option<ring_sys::Eventfds>,
    send: &mut SendRecord<'_>,
) -> Result<Vec<String>, Fail> {
    let damage = damage_aware_config(request, args)?;
    check_environment_name(&request.inference_env_path)?;
    let buckets = buckets_with(args.rows);
    let mut policy = make_policy(args, &buckets, wakes)?;
    play_on(request, args, damage, policy.as_mut(), send)
}

/// One attempt over a request on a policy that may already have played: as [`play`]. The policy's replay counter is read as a difference, so the counters are this request's.
///
/// # Errors
/// [`Fail`]: nothing is committed.
fn play_request(
    request: &WaveRequest,
    args: &Args,
    policy: &mut dyn PolicyPort,
    send: &mut SendRecord<'_>,
) -> Result<Vec<String>, Fail> {
    let damage = damage_aware_config(request, args)?;
    check_environment_name(&request.inference_env_path)?;
    play_on(request, args, damage, policy, send)
}

fn play_on(
    request: &WaveRequest,
    args: &Args,
    damage: Option<Value>,
    policy: &mut dyn PolicyPort,
    send: &mut SendRecord<'_>,
) -> Result<Vec<String>, Fail> {
    let any_open = request.entries.iter().any(|e| e.open);
    // Checked before anything is written: an open entry without the open format's export plays nothing.
    let open_dex = if any_open {
        Some(args.open_dex.as_deref().ok_or_else(|| {
            failure("an open-sheet entry needs --open-dex naming the open format's export")
        })?)
    } else {
        None
    };
    policy
        .accepts_temperature(request.sampling.temperature_ppm)
        .map_err(|e| Fail::Failure(e.0))?;
    write_environment(
        &request.inference_env_path,
        &policy.environment().map_err(|e| Fail::Failure(e.0))?,
    )?;
    if !any_open {
        let group = make_group(request, args, (&args.dex, &args.regime), damage, None)?;
        let (records, report) = play_groups(vec![group], request, policy, send)?;
        return Ok(end_lines(records, Some(&report)));
    }
    // An open-sheet entry is played on the open format's export, recorded and validated as open: the entries of each
    // regime are one host of their own. The hosts play one after the other, or at the same time on the same threads; the
    // policy is the same, and the attempt reports their sum.
    let (open, closed): (Vec<Entry>, Vec<Entry>) =
        request.entries.iter().cloned().partition(|e| e.open);
    let pool = if args.regimes_together {
        let threads = worker_pool(request.threads)
            .map_err(|_| failure("the threads of the engine cannot be started"))?;
        Some(Arc::new(threads))
    } else {
        None
    };
    let mut records = 0;
    let mut total: Option<Report> = None;
    let mut play_now = |groups: Vec<Group>| -> Result<(), Fail> {
        let (found, report) = play_groups(groups, request, policy, send)?;
        records += found;
        total = Some(sum_reports(total.take(), report));
        Ok(())
    };
    let mut waiting = Vec::new();
    for (entries, is_open) in [(closed, false), (open, true)] {
        if entries.is_empty() {
            continue;
        }
        let used: BTreeSet<u64> = entries.iter().flat_map(|e| e.teams).collect();
        let sub = WaveRequest {
            teams: request
                .teams
                .iter()
                .filter(|t| used.contains(&t.index))
                .cloned()
                .collect(),
            entries,
            ..request.clone()
        };
        let regime = if is_open {
            (open_dex.unwrap_or_default(), "open")
        } else {
            (args.dex.as_str(), args.regime.as_str())
        };
        let group_damage = damage_aware_config(&sub, args)?;
        let group = make_group(&sub, args, regime, group_damage, pool.clone())?;
        if args.regimes_together {
            waiting.push(group);
        } else {
            play_now(vec![group])?;
        }
    }
    if !waiting.is_empty() {
        play_now(waiting)?;
    }
    Ok(end_lines(records, total.as_ref()))
}

/// The report of two plays: the sum of their counters, and what each says of its games.
fn sum_reports(total: Option<Report>, more: Report) -> Report {
    let Some(mut sum) = total else {
        return more;
    };
    add_counts(&mut sum.stats, &more.stats);
    add_counts(&mut sum.stages, &more.stages);
    sum.seats.extend(more.seats);
    sum.skipped.extend(more.skipped);
    sum.refused_games.extend(more.refused_games);
    sum.forfeits.extend(more.forfeits);
    sum
}

/// Add the whole-number counters of `more` to those of `total`, by name (a name `total` lacks is added).
fn add_counts(total: &mut Json, more: &Json) {
    let (Json::Obj(into), Json::Obj(from)) = (total, more) else {
        return;
    };
    for (name, value) in from {
        if !into.iter().any(|entry| &entry.0 == name) {
            into.push((name.clone(), value.clone()));
            continue;
        }
        if let (Some((_, Json::Int(have))), Json::Int(add)) =
            (into.iter_mut().find(|entry| &entry.0 == name), value)
        {
            *have = have.saturating_add(*add);
        }
    }
}

/// A host over the entries of one regime, and the check its records go through.
type Group = (Host<PortEngine>, RecordCheck);

/// The host over `request`'s entries, all of one regime (`dex_path`, and the name its games are recorded under), on `pool`
/// (`None`: threads of its own).
fn make_group(
    request: &WaveRequest,
    args: &Args,
    (dex_path, record): (&str, &str),
    damage: Option<Value>,
    pool: Option<Arc<ThreadPool>>,
) -> Result<Group, Fail> {
    let buckets = buckets_with(args.rows);
    let slots = slots_for(request.entries.len(), args.slots, args.all_in_flight);
    let widest = buckets.last().map_or(0, |b| b.max_candidates as usize);
    let team_sets: Vec<Value> = request
        .teams
        .iter()
        .map(|t| Value::Array(t.sets.clone()))
        .collect();
    let setup = Setup {
        dex_path: dex_path.to_owned(),
        teams: request.teams.iter().map(|t| t.packed.clone()).collect(),
        plan: plan_rows(request)?,
        slots,
        threads: request.threads,
        max_turns: request.max_turns,
        policy_id: request.policy_id.clone(),
        record: record.to_owned(),
        argmax: request.sampling.argmax,
        truncation_min_ppm: Some(request.sampling.truncation_min_ppm).filter(|n| *n != 0),
        buckets: Some(buckets.iter().map(|b| (b.max_candidates, b.rows)).collect()),
        encoder: Some(EncoderSetup {
            root: args.root.clone(),
            config: read_text(
                &args.encoder_config,
                "the encoder configuration is a readable file",
            )?,
            team_sets: Value::Array(team_sets).to_string(),
            candidate_budget: HALVES * slots * widest,
        }),
        priors_dir: Some(request.priors_dir()),
    };
    let damage_text = damage.map(|v| v.to_string());
    let mut host = setup
        .build_on(damage_text.as_deref(), pool, |engine| engine)
        .map_err(|e| Fail::Failure(format!("the host cannot be set up: {e}")))?
        .skipping();
    if args.halves_go_on {
        host = host.going_on();
    }
    Ok((host, RecordCheck::new(request)))
}

/// Play the groups at the same time: their checked records go to `send`; how many there were and the sum of the groups'
/// counters are returned. The policy's replay counter is read as a difference, so the counters are this play's;
/// the forward passes are shared, so they count once, with the first group's.
fn play_groups(
    groups: Vec<Group>,
    request: &WaveRequest,
    policy: &mut dyn PolicyPort,
    send: &mut SendRecord<'_>,
) -> Result<(usize, Report), Fail> {
    let (mut hosts, mut checks): (Vec<_>, Vec<_>) = groups.into_iter().unzip();
    let replays_before = policy.replays();
    let played = driver::play(
        &mut hosts,
        &mut *policy,
        request.sampling.temperature_ppm,
        &mut |place, record| {
            checks[place]
                .take(record)
                .map_err(|e| e.0)
                .and_then(&mut *send)
        },
    )
    .map_err(|e| Fail::Failure(e.to_string()))?;
    let mut shared = (
        policy.replays().saturating_sub(replays_before),
        played.policy_ns,
    );
    let mut records = 0;
    let mut total: Option<Report> = None;
    for ((host, check), found) in hosts.iter().zip(checks).zip(played.hosts) {
        records += check.finish(&found.skipped, &found.forfeits)?;
        let (replays, policy_ns) = std::mem::take(&mut shared);
        let (stats, stages) = split_stats(host.stats(), found.rows, replays, policy_ns)?;
        let report = Report {
            stats: with_skips(stats, &found.skipped)?,
            stages,
            seats: host
                .seat_reports()
                .iter()
                .map(areneon_loop::damage_seat::GameReport::to_json)
                .collect(),
            skipped: found.skipped,
            refused_games: found.refused_games,
            forfeits: found.forfeits,
        };
        total = Some(sum_reports(total, report));
    }
    let report = total.ok_or_else(|| failure("a play has at least one group"))?;
    Ok((records, report))
}

/// Write one event and flush it; whether the output took it.
fn emit(line: &str, stdout: &mut dyn Write) -> bool {
    stdout
        .write_all(format!("{line}\n").as_bytes())
        .and_then(|()| stdout.flush())
        .is_ok()
}

/// Play one request with `work`: a thread writes each record it sends at once, then the lines it returns, which end the
/// wave, are written. The output has nothing after the records of an attempt that failed.
fn write_wave(
    stdout: &mut (dyn Write + Send),
    work: impl FnOnce(&mut SendRecord<'_>) -> Result<Vec<String>, Fail>,
) -> Result<(), Fail> {
    let out = &mut *stdout;
    let ended = std::thread::scope(|scope| {
        let (sender, records) = mpsc::channel::<NativeGameRecord>();
        // It ends when every record was written or the output is closed; a send then fails, and with it the attempt.
        let writer = scope.spawn(move || records.iter().all(|r| emit(&record_line(&r), out)));
        let ended = work(&mut |record| sender.send(record).map_err(|_| UNWRITTEN.to_owned()));
        drop(sender);
        if writer.join().unwrap_or(false) {
            ended
        } else {
            Err(failure(UNWRITTEN))
        }
    })?;
    if ended.iter().all(|line| emit(line, stdout)) {
        Ok(())
    } else {
        Err(failure(UNWRITTEN))
    }
}

fn report(fail: &Fail, stderr: &mut dyn Write) -> i32 {
    let _ = writeln!(stderr, "{PREFIX}: {fail}");
    fail.code()
}

fn read_line(buf: &mut String, input: &mut dyn BufRead) -> Result<usize, Fail> {
    input
        .read_line(buf)
        .map_err(|_| Fail::Request("the wave request is one JSON object on one line".to_owned()))
}

/// What plays one non-empty request of a session on the session's policy.
type PlayRequest<'a> = dyn FnMut(
        &WaveRequest,
        &Args,
        &mut dyn PolicyPort,
        &mut SendRecord<'_>,
    ) -> Result<Vec<String>, Fail>
    + 'a;

/// Read the request lines of a session and play each one on `policy`, writing its records as they come.
/// `play` is what plays one non-empty request; before it the environment file of a ring worker is read again, so a
/// changed file is the environment of the next request.
fn serve(
    args: &Args,
    policy: &mut dyn PolicyPort,
    stdin: &mut dyn BufRead,
    stdout: &mut (dyn Write + Send),
    stderr: &mut dyn Write,
    play: &mut PlayRequest<'_>,
) -> i32 {
    loop {
        let mut line = String::new();
        let outcome = read_line(&mut line, stdin).and_then(|read| {
            if read == 0 {
                return Ok(false);
            }
            let request = parse_request(&line)?;
            write_wave(stdout, |send| {
                if request.entries.is_empty() {
                    return Ok(end_lines(0, None));
                }
                if let Some(ring) = &args.ring {
                    policy.set_environment(read_environment(&ring.environment)?);
                }
                play(&request, args, policy, send)
            })?;
            Ok(true)
        });
        match outcome {
            Ok(false) => return 0,
            Ok(true) => {}
            Err(fail) => return report(&fail, stderr),
        }
    }
}

/// A session: the policy is built before the first request is read, then the requests are served until the input ends.
fn run_session(
    args: &Args,
    stdin: &mut dyn BufRead,
    stdout: &mut (dyn Write + Send),
    stderr: &mut dyn Write,
) -> i32 {
    let built =
        open_wakes(args).and_then(|wakes| make_policy(args, &buckets_with(args.rows), wakes));
    match built {
        Ok(mut policy) => serve(
            args,
            policy.as_mut(),
            stdin,
            stdout,
            stderr,
            &mut play_request,
        ),
        Err(fail) => report(&fail, stderr),
    }
}

/// Read the request lines and play them, one process per request (`--requests single`) or all in one process
/// (`--requests session`); the process's exit code is 0, 1 (failed) or 2 (bad request).
pub fn run(
    argv: &[String],
    stdin: &mut dyn BufRead,
    stdout: &mut (dyn Write + Send),
    stderr: &mut dyn Write,
) -> i32 {
    let parsed_args = match parse_args(argv) {
        Ok(found) => found,
        Err(fail) => return report(&fail, stderr),
    };
    if parsed_args.requests == RequestMode::Session {
        return run_session(&parsed_args, stdin, stdout, stderr);
    }
    let outcome = (|| {
        // the ring worker's liveness rule comes first, before any request is read
        let wakes = open_wakes(&parsed_args)?;
        let mut first = String::new();
        let mut second = String::new();
        read_line(&mut first, stdin)?;
        let request = parse_request(&first)?;
        read_line(&mut second, stdin)?;
        if !second.trim().is_empty() {
            return Err(Fail::Request(
                "the wave request is one line: nothing follows it".to_owned(),
            ));
        }
        write_wave(stdout, |send| {
            if request.entries.is_empty() {
                Ok(end_lines(0, None))
            } else {
                play(&request, &parsed_args, wakes, send)
            }
        })
    })();
    match outcome {
        Ok(()) => 0,
        Err(fail) => report(&fail, stderr),
    }
}

/// All that stderr says of a panic: the engine's own message can hold a set. The caller of the job says what failed.
pub const PANICKED: &str = "areneon-wave-worker: a job panicked";

/// From now on a panic of this process prints [`PANICKED`] and nothing of its message.
pub fn quiet_panics() {
    std::panic::set_hook(Box::new(|_| eprintln!("{PANICKED}")));
}

/// The process: arguments, stdin, stdout and stderr of the operating system.
#[must_use]
pub fn run_process() -> i32 {
    quiet_panics();
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let stdin = std::io::stdin();
    run(
        &argv,
        &mut stdin.lock(),
        &mut std::io::stdout(),
        &mut std::io::stderr().lock(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use request::tests_support::request_value;

    fn argv(extra: &[&str]) -> Vec<String> {
        [
            "--dex",
            "d",
            "--root",
            "r",
            "--encoder-config",
            "e",
            "--policy",
            "fake",
        ]
        .iter()
        .chain(extra)
        .map(|s| (*s).to_owned())
        .collect()
    }

    fn run_with(args: &[String], input: &str) -> (i32, String, String) {
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let code = run(args, &mut input.as_bytes(), &mut out, &mut err);
        (
            code,
            String::from_utf8(out).unwrap(),
            String::from_utf8(err).unwrap(),
        )
    }

    #[test]
    fn the_arguments_are_parsed_and_refused() {
        let a = parse_args(&argv(&["--rows", "3", "--slots", "8", "--regime", "open"])).unwrap();
        assert_eq!(
            (a.rows, a.slots, a.regime.as_str(), a.policy),
            (Some(3), 8, "open", PolicyKind::Fake)
        );
        let a = parse_args(&argv(&["--damage-aware-config", "c"])).unwrap();
        assert_eq!(
            (a.rows, a.slots, a.damage_aware_config.as_deref()),
            (None, 64, Some("c"))
        );
        let refused = |extra: &[&str]| parse_args(&argv(extra)).unwrap_err();
        assert_eq!(refused(&["--rows", "0"]).code(), EXIT_REQUEST);
        assert!(
            refused(&["--slots", "x"])
                .to_string()
                .contains("whole numbers")
        );
        assert!(!a.regimes_together);
        let together = |value| parse_args(&argv(&["--regimes", value])).map(|a| a.regimes_together);
        assert_eq!(together("together"), Ok(true));
        assert_eq!(together("apart"), Ok(false));
        assert!(!a.all_in_flight && !a.halves_go_on);
        let speed = |extra: &[&str]| {
            parse_args(&argv(extra)).map(|a| (a.all_in_flight, a.halves_go_on))
        };
        assert_eq!(speed(&["--in-flight", "all"]), Ok((true, false)));
        assert_eq!(speed(&["--halves", "go-on"]), Ok((false, true)));
        assert_eq!(
            speed(&["--in-flight", "half", "--halves", "turn"]),
            Ok((false, false))
        );
        assert!(
            refused(&["--in-flight", "most"])
                .to_string()
                .contains("half or all")
        );
        assert!(
            refused(&["--halves", "both"])
                .to_string()
                .contains("turn or go-on")
        );
        assert!(
            refused(&["--regimes", "mixed"])
                .to_string()
                .contains("apart or together")
        );
        assert!(
            refused(&["--regime", "half"])
                .to_string()
                .contains("closed or open")
        );
        assert!(
            refused(&["--other", "1"])
                .to_string()
                .contains("not one this worker takes")
        );
        assert!(
            refused(&["--rows", "1", "--rows", "2"])
                .to_string()
                .contains("once")
        );
        assert!(refused(&["--rows"]).to_string().contains("has a value"));
        assert!(
            parse_args(&["x".to_owned()])
                .unwrap_err()
                .to_string()
                .contains("pairs")
        );
        assert!(
            parse_args(&[])
                .unwrap_err()
                .to_string()
                .contains("give --dex")
        );
        let mut bad = argv(&[]);
        bad[7] = "torch".to_owned();
        assert!(
            parse_args(&bad)
                .unwrap_err()
                .to_string()
                .contains("--policy")
        );
    }

    #[test]
    fn rows_beyond_32_bits_are_refused_and_a_bad_environment_name_is_a_request_error() {
        let refused = parse_args(&argv(&["--rows", "4294967296"])).unwrap_err();
        assert_eq!(refused.code(), EXIT_REQUEST);
        assert!(refused.to_string().contains("--rows"));
        let ok = parse_args(&argv(&["--rows", "4294967295"])).unwrap();
        assert_eq!(ok.rows, Some(u32::MAX));
        assert!(check_environment_name("/x/inference-env.json").is_ok());
        let e = check_environment_name("/x/env.json").unwrap_err();
        assert_eq!(
            (e.code(), e.to_string().contains("inference-env.json")),
            (EXIT_REQUEST, true)
        );
    }

    fn ring_argv(extra: &[&str]) -> Vec<String> {
        let mut args = argv(&[]);
        args[7] = "ring".to_owned();
        args.extend(
            [
                "--ring-fd",
                "986",
                "--ring-req-fd",
                "987",
                "--ring-done-fd",
                "988",
                "--service-pid",
                "77",
                "--encoder-version",
                "enc1:00",
                "--environment",
                "env.json",
            ]
            .iter()
            .chain(extra)
            .map(|s| (*s).to_owned()),
        );
        args
    }

    #[test]
    fn the_ring_arguments_come_with_the_ring_policy_and_the_descriptors_are_numbers() {
        let args = parse_args(&ring_argv(&[])).unwrap();
        let ring = args.ring.unwrap();
        assert_eq!(
            (args.policy, ring.req_fd, ring.done_fd, ring.service_pid),
            (PolicyKind::Ring, 987, 988, 77)
        );
        assert_eq!(ring.ring_fd, 986);
        assert!(parse_args(&argv(&[])).unwrap().ring.is_none());
        let mut missing = ring_argv(&[]);
        missing.truncate(missing.len() - 2);
        assert!(
            parse_args(&missing)
                .unwrap_err()
                .to_string()
                .contains("give --dex")
        );
        let mut bad = ring_argv(&[]);
        bad[11] = "x".to_owned();
        assert!(
            parse_args(&bad)
                .unwrap_err()
                .to_string()
                .contains("whole numbers")
        );
        let mut bad = ring_argv(&[]);
        bad[9] = "x".to_owned();
        assert!(
            parse_args(&bad)
                .unwrap_err()
                .to_string()
                .contains("whole numbers")
        );
        let mut named = ring_argv(&[]);
        named[8] = "--ring-name".to_owned();
        assert!(parse_args(&named).is_err());
    }

    #[test]
    fn the_encoder_version_string_is_parsed_into_the_headers_parts() {
        let hex = "7c8c2167d9b2af7d960a9fc088aab76de651f87b45ba2fee49a0b490dfc08d71";
        let (format, digest) = parse_encoder_version(&format!("enc7:{hex}")).unwrap();
        assert_eq!((format, digest[0], digest[31]), (7, 0x7c, 0x71));
        for bad in [
            "",
            "enc1",
            "enc1:ab",
            "encx:",
            &format!("enc1:{}", hex.to_uppercase()),
            &format!("v1:{hex}"),
            &format!("enc1:{hex}00"),
        ] {
            assert!(parse_encoder_version(bad).is_none(), "{bad}");
        }
    }

    #[test]
    fn a_ring_worker_that_was_not_spawned_by_the_service_refuses_before_reading_a_request() {
        // descriptors 987 and 988 are not open in the test process, and 77 is not its parent
        let (code, out, err) = run_with(&ring_argv(&[]), "");
        assert_eq!((code, out.as_str()), (EXIT_FAILURE, ""));
        assert!(err.contains("not what the inference service passed"));
    }

    #[test]
    fn slots_and_buckets_follow_the_python_host() {
        assert_eq!(
            [
                slots_for(1, 64, false),
                slots_for(2, 64, false),
                slots_for(3, 64, false),
                slots_for(500, 64, false)
            ],
            [1, 1, 2, 64]
        );
        assert_eq!(slots_for(0, 64, false), 1);
        let all = [0, 1, 2, 3, 63, 500].map(|games| slots_for(games, 64, true));
        assert_eq!(all, [1, 1, 2, 3, 63, 64]);
        let defaults = buckets_with(None);
        assert_eq!(
            defaults
                .iter()
                .map(|b| (b.max_candidates, b.rows))
                .collect::<Vec<_>>(),
            areneon_loop::policy::DEFAULT_BUCKETS
                .iter()
                .map(|b| (b.max_candidates, b.rows))
                .collect::<Vec<_>>()
        );
        assert!(buckets_with(Some(1)).iter().all(|b| b.rows == 1));
    }

    #[test]
    fn an_empty_wave_writes_only_done_and_a_bad_request_writes_nothing() {
        let mut empty = request_value();
        empty["entries"] = serde_json::json!([]);
        empty["teams"] = serde_json::json!([]);
        let (code, out, _) = run_with(&argv(&[]), &format!("{empty}\n"));
        assert_eq!(
            (code, out.as_str()),
            (0, "{\"games\":0,\"kind\":\"done\"}\n")
        );
        let (code, out, err) = run_with(&argv(&[]), "{\n");
        assert_eq!((code, out.as_str()), (EXIT_REQUEST, ""));
        assert!(err.starts_with("areneon wave host: the wave request is one JSON object"));
        let (code, out, err) = run_with(&argv(&[]), &format!("{empty}\n{empty}\n"));
        assert_eq!((code, out.as_str()), (EXIT_REQUEST, ""));
        assert!(err.contains("nothing follows"));
        let (code, _, _) = run_with(&["--nope".to_owned()], "");
        assert_eq!(code, EXIT_REQUEST);
    }

    fn parsed() -> WaveRequest {
        parse_request(&request_value().to_string()).unwrap()
    }

    #[test]
    fn the_plan_rows_carry_dense_teams_and_the_baseline_seed_only_for_random_legal() {
        let rows = plan_rows(&parsed()).unwrap();
        assert_eq!(rows[0].4, [0, 1]);
        assert_eq!(rows[0].5, ["h3".to_owned(), "h5".to_owned()]);
        assert_eq!((rows[0].6, rows[0].7), ([0, 2], Some(7)));
        assert_eq!((rows[1].4, rows[1].7), ([1, 0], None));
    }

    #[test]
    fn a_damage_aware_seat_needs_its_configuration_and_never_a_value_in_the_message() {
        let request = parsed(); // entry 1 seats the damage-aware
        let mut args = parse_args(&argv(&[])).unwrap();
        let refused = |args: &Args| damage_aware_config(&request, args).unwrap_err().to_string();
        assert!(refused(&args).contains("no admitted record, no seat"));
        args.damage_aware_config = Some("/nonexistent/damage.json".to_owned());
        let message = refused(&args);
        assert!(message.contains("does not exist") && !message.contains("/nonexistent"));
        let dir = std::env::temp_dir().join(format!("areneon-da-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("c.json");
        for (text, rule) in [
            ("[1]", "readable JSON object"),
            ("{\"team_sets\":[]}", "carries the team sets"),
        ] {
            std::fs::write(&path, text).unwrap();
            args.damage_aware_config = Some(path.to_str().unwrap().to_owned());
            assert!(refused(&args).contains(rule), "{text}");
        }
        args.damage_aware_config = Some(dir.to_str().unwrap().to_owned());
        assert!(refused(&args).contains("readable JSON object"));
        std::fs::write(&path, "{\"root\":\"x\"}").unwrap();
        args.damage_aware_config = Some(path.to_str().unwrap().to_owned());
        let config = damage_aware_config(&request, &args).unwrap().unwrap();
        assert_eq!(config["team_sets"].as_array().unwrap().len(), 2);
        let mut plain = request_value();
        plain["entries"][1]["seats"]["p2"] = serde_json::json!(0);
        let request = parse_request(&plain.to_string()).unwrap();
        assert!(damage_aware_config(&request, &args).unwrap().is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A policy with a settable environment, over the fake policy's rows.
    struct EnvPolicy {
        inner: FakePolicy,
        environment: Json,
    }

    impl EnvPolicy {
        fn new() -> Self {
            Self {
                inner: FakePolicy::new(&buckets_with(None)),
                environment: Json::Null,
            }
        }
    }

    impl PolicyPort for EnvPolicy {
        fn environment(&mut self) -> Result<Json, policy::PortError> {
            Ok(self.environment.clone())
        }

        fn set_environment(&mut self, environment: Json) {
            self.environment = environment;
        }

        fn infer(&mut self, batch: &mut policy::Batch<'_>) -> Result<(), policy::PortError> {
            self.inner.infer(batch)
        }

        fn replays(&self) -> u64 {
            self.inner.replays()
        }
    }

    /// Plays no game: states the request's first game, the policy's environment and the replays this request added
    /// (one forward pass over one row), so a session's output shows what the policy carried from one request to the next.
    fn stand_in(
        request: &WaveRequest,
        _: &Args,
        policy: &mut dyn PolicyPort,
        _: &mut SendRecord<'_>,
    ) -> Result<Vec<String>, Fail> {
        let before = policy.replays();
        let rows = [areneon_loop::host::RowInfo {
            role: areneon_loop::engine::Role::Battle,
            bucket: 16,
            slot: 0,
            seat: areneon_loop::sampler::Player::P1,
            request_seq: 1,
            candidates: 2,
            offset: 0,
            row: None,
        }];
        let mut answers = [0.0_f32; 2];
        policy
            .infer(&mut policy::Batch::new(
                0,
                1_000_000,
                &rows,
                &[],
                &mut answers,
            ))
            .map_err(|e| Fail::Failure(e.0))?;
        let environment = policy.environment().map_err(|e| Fail::Failure(e.0))?;
        Ok(vec![
            format!(
                "game {} attempt {} env {} replays {}",
                request.entries[0].game,
                request.attempt,
                environment.jcs(),
                policy.replays() - before
            ),
            "done".to_owned(),
        ])
    }

    fn line(attempt: u64) -> String {
        let mut value = request_value();
        value["attempt"] = serde_json::json!(attempt);
        format!("{value}\n")
    }

    fn session(args: &Args, policy: &mut dyn PolicyPort, input: &str) -> (i32, String, String) {
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let code = serve(
            args,
            policy,
            &mut input.as_bytes(),
            &mut out,
            &mut err,
            &mut stand_in,
        );
        (
            code,
            String::from_utf8(out).unwrap(),
            String::from_utf8(err).unwrap(),
        )
    }

    fn fresh(input: &str) -> (i32, String, String) {
        let args = parse_args(&argv(&["--requests", "session"])).unwrap();
        session(&args, &mut EnvPolicy::new(), input)
    }

    #[test]
    fn the_requests_argument_is_single_by_default_and_session_by_name() {
        assert_eq!(
            parse_args(&argv(&[])).unwrap().requests,
            RequestMode::Single
        );
        assert_eq!(
            parse_args(&argv(&["--requests", "single"]))
                .unwrap()
                .requests,
            RequestMode::Single
        );
        assert_eq!(
            parse_args(&argv(&["--requests", "session"]))
                .unwrap()
                .requests,
            RequestMode::Session
        );
        let refused = parse_args(&argv(&["--requests", "many"])).unwrap_err();
        assert_eq!(refused.code(), EXIT_REQUEST);
        assert!(refused.to_string().contains("single or session"));
    }

    #[test]
    fn two_requests_in_one_session_are_the_output_of_two_runs() {
        let (a, b) = (line(1), line(2));
        let (code_a, out_a, _) = fresh(&a);
        let (code_b, out_b, _) = fresh(&b);
        let (code, out, err) = fresh(&format!("{a}{b}"));
        assert_eq!((code_a, code_b, code, err.as_str()), (0, 0, 0, ""));
        assert_eq!(out, format!("{out_a}{out_b}"));
        assert!(out_a.contains("attempt 1") && out_b.contains("attempt 2"));
        // the replays of the second request are its own, not the first's carried over
        assert_eq!(out.matches("replays 1").count(), 2);
    }

    #[test]
    fn the_same_request_twice_gives_the_same_output_twice() {
        let a = line(3);
        let (_, once, _) = fresh(&a);
        let (code, twice, _) = fresh(&format!("{a}{a}"));
        assert_eq!(code, 0);
        assert_eq!(twice, format!("{once}{once}"));
    }

    #[test]
    fn a_malformed_second_request_exits_2_after_the_first_ones_full_output() {
        let a = line(1);
        let (_, first, _) = fresh(&a);
        let (code, out, err) = fresh(&format!("{a}{{\n"));
        assert_eq!((code, out.as_str()), (EXIT_REQUEST, first.as_str()));
        assert!(err.starts_with("areneon wave host: the wave request is one JSON object"));
        // a blank line is not a request either, and a request is not played after a failed one
        let (code, out, _) = fresh(&format!("{a}\n{a}"));
        assert_eq!((code, out), (EXIT_REQUEST, first));
    }

    #[test]
    fn the_end_of_the_input_ends_a_session_and_an_empty_wave_is_only_done() {
        assert_eq!(fresh(""), (0, String::new(), String::new()));
        let mut empty = request_value();
        empty["entries"] = serde_json::json!([]);
        empty["teams"] = serde_json::json!([]);
        let (code, out, _) = fresh(&format!("{empty}\n{empty}"));
        assert_eq!(
            (code, out.as_str()),
            (
                0,
                "{\"games\":0,\"kind\":\"done\"}\n{\"games\":0,\"kind\":\"done\"}\n"
            )
        );
    }

    #[test]
    fn a_failed_request_ends_the_session_with_its_code_and_a_broken_output_is_a_failure() {
        struct Closed;
        impl Write for Closed {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
                Err(std::io::ErrorKind::BrokenPipe.into())
            }

            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let a = line(1);
        let args = parse_args(&argv(&[])).unwrap();
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let mut broken =
            |_: &WaveRequest,
             _: &Args,
             _: &mut dyn PolicyPort,
             _: &mut SendRecord<'_>|
             -> Result<Vec<String>, Fail> { Err(Fail::Failure("a rule".to_owned())) };
        let code = serve(
            &args,
            &mut EnvPolicy::new(),
            &mut format!("{a}{a}").as_bytes(),
            &mut out,
            &mut err,
            &mut broken,
        );
        assert_eq!((code, out.is_empty()), (EXIT_FAILURE, true));
        assert_eq!(
            String::from_utf8(err).unwrap(),
            "areneon wave host: a rule\n"
        );
        let mut err = Vec::new();
        let code = serve(
            &args,
            &mut EnvPolicy::new(),
            &mut a.as_bytes(),
            &mut Closed,
            &mut err,
            &mut stand_in,
        );
        assert_eq!(code, EXIT_FAILURE);
        assert!(
            String::from_utf8(err)
                .unwrap()
                .contains("cannot be written")
        );
    }

    fn ended_game(plan_index: u32) -> NativeGameRecord {
        NativeGameRecord {
            plan_index,
            seed: "s".to_owned(),
            attempt: 0,
            ledger_hash: "l".to_owned(),
            team_indices: [0, 1],
            channels: [Vec::new(), Vec::new()],
            team_hashes: ["a".to_owned(), "b".to_owned()],
            request_hashes: [Vec::new(), Vec::new()],
            choices: Vec::new(),
            decisions: Vec::new(),
            forced_lists: Vec::new(),
            winner: None,
            turns: 1,
            feature_state: None,
        }
    }

    /// An output another thread can read while it is written, which closes after `left` writes.
    #[derive(Clone)]
    struct Shared {
        text: std::sync::Arc<std::sync::Mutex<Vec<u8>>>,
        left: usize,
    }

    impl Shared {
        fn new(left: usize) -> Self {
            Self {
                text: std::sync::Arc::default(),
                left,
            }
        }
        fn text(&self) -> String {
            String::from_utf8(self.text.lock().unwrap().clone()).unwrap()
        }
    }

    impl Write for Shared {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            if self.left == 0 {
                return Err(std::io::ErrorKind::BrokenPipe.into());
            }
            self.left -= 1;
            self.text.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// Waits for what another thread does; fails after ten seconds.
    fn until(mut what: impl FnMut() -> bool) {
        let start = std::time::Instant::now();
        while !what() {
            assert!(start.elapsed().as_secs() < 10, "it did not happen");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    #[test]
    fn a_record_is_written_while_the_attempt_goes_on_and_done_comes_last() {
        let out = Shared::new(9);
        let wave = write_wave(&mut out.clone(), |send| {
            for game in [2, 0] {
                send(ended_game(game)).map_err(Fail::Failure)?;
                until(|| {
                    out.text()
                        .ends_with(&format!("{}\n", record_line(&ended_game(game))))
                });
            }
            Ok(end_lines(2, None))
        });
        assert_eq!(wave, Ok(()));
        let lines = [
            record_line(&ended_game(2)),
            record_line(&ended_game(0)),
            r#"{"games":2,"kind":"done"}"#.to_owned(),
        ];
        assert_eq!(out.text(), format!("{}\n", lines.join("\n")));
    }

    #[test]
    fn an_attempt_that_fails_after_a_record_has_no_done_line() {
        let mut out = Vec::new();
        let wave = write_wave(&mut out, |send| {
            send(ended_game(1)).map_err(Fail::Failure)?;
            Err(failure("a rule"))
        });
        assert_eq!(wave, Err(failure("a rule")));
        let text = String::from_utf8(out).unwrap();
        assert_eq!(text, format!("{}\n", record_line(&ended_game(1))));
    }

    #[test]
    fn an_output_that_closes_during_the_play_fails_the_attempt_at_its_next_record() {
        let mut sent = 0;
        let wave = write_wave(&mut Shared::new(1), |send| {
            until(|| send(ended_game(1)).inspect(|()| sent += 1).is_err());
            Err(failure("the play stopped"))
        });
        assert_eq!(wave, Err(failure(UNWRITTEN)));
        assert!(sent >= 2);
    }

    #[test]
    fn an_environment_change_between_requests_is_picked_up() {
        let dir = std::env::temp_dir().join(format!("areneon-env-change-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("env.json");
        std::fs::write(&path, "{\"gpu\":1}").unwrap();
        let mut args = parse_args(&argv(&["--requests", "session"])).unwrap();
        args.ring = Some(RingArgs {
            ring_fd: 0,
            req_fd: 0,
            done_fd: 0,
            service_pid: 0,
            encoder_version: "enc1:00".to_owned(),
            environment: path.to_str().unwrap().to_owned(),
        });
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let rewrite = path.clone();
        let mut plays = 0;
        let mut play =
            |request: &WaveRequest, a: &Args, p: &mut dyn PolicyPort, send: &mut SendRecord<'_>| {
                plays += 1;
                let lines = stand_in(request, a, p, send);
                // the service rewrites its environment after the first request was played
                std::fs::write(&rewrite, "{\"gpu\":2}").unwrap();
                lines
            };
        let code = serve(
            &args,
            &mut EnvPolicy::new(),
            &mut format!("{}{}", line(1), line(2)).as_bytes(),
            &mut out,
            &mut err,
            &mut play,
        );
        let out = String::from_utf8(out).unwrap();
        assert_eq!((code, plays), (0, 2));
        assert!(out.contains("env {\"gpu\":1}") && out.contains("env {\"gpu\":2}"));
        assert!(out.find("\"gpu\":1").unwrap() < out.find("\"gpu\":2").unwrap());
        // an unreadable environment file is a failure of that request, after the output before it
        std::fs::remove_file(&path).unwrap();
        let (code, out, err) = session(&args, &mut EnvPolicy::new(), &line(3));
        assert_eq!((code, out.as_str()), (EXIT_FAILURE, ""));
        assert!(err.contains("the environment document is a readable file"));
        // without ring arguments the file is not read: the policy's own environment stands
        args.ring = None;
        let (code, out, _) = session(&args, &mut EnvPolicy::new(), &line(3));
        assert_eq!(code, 0);
        assert!(out.contains("env null"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_session_is_run_through_the_process_entry_and_single_mode_still_refuses_trailing_data() {
        let mut empty = request_value();
        empty["entries"] = serde_json::json!([]);
        empty["teams"] = serde_json::json!([]);
        let session_argv = argv(&["--requests", "session"]);
        let (code, out, _) = run_with(&session_argv, &format!("{empty}\n{empty}\n"));
        assert_eq!(
            (code, out.as_str()),
            (
                0,
                "{\"games\":0,\"kind\":\"done\"}\n{\"games\":0,\"kind\":\"done\"}\n"
            )
        );
        let (code, out, err) = run_with(&session_argv, &format!("{empty}\n{{\n"));
        assert_eq!(
            (code, out.as_str()),
            (EXIT_REQUEST, "{\"games\":0,\"kind\":\"done\"}\n")
        );
        assert!(err.contains("one JSON object"));
        let (code, out, err) = run_with(&argv(&[]), &format!("{empty}\n{empty}\n"));
        assert_eq!((code, out.as_str()), (EXIT_REQUEST, ""));
        assert!(err.contains("nothing follows"));
        // a ring session that the service did not spawn refuses before it reads a request
        let (code, out, err) = run_with(
            &ring_argv(&["--requests", "session"]),
            &format!("{empty}\n"),
        );
        assert_eq!((code, out.as_str()), (EXIT_FAILURE, ""));
        assert!(err.contains("not what the inference service passed"));
    }

    #[test]
    fn a_request_on_a_standing_policy_is_checked_like_a_single_one() {
        let args = parse_args(&argv(&["--requests", "session"])).unwrap();
        let mut bad = request_value();
        bad["inference_env_path"] = serde_json::json!("/x/env.json");
        bad["entries"][1]["seats"]["p2"] = serde_json::json!(0);
        let request = parse_request(&bad.to_string()).unwrap();
        let refused =
            play_request(&request, &args, &mut EnvPolicy::new(), &mut |_| Ok(())).unwrap_err();
        assert_eq!(refused.code(), EXIT_REQUEST);
        assert!(refused.to_string().contains("inference-env.json"));
        // the damage-aware seat needs its record here as in a single run
        let request = parse_request(&request_value().to_string()).unwrap();
        let refused =
            play_request(&request, &args, &mut EnvPolicy::new(), &mut |_| Ok(())).unwrap_err();
        assert!(refused.to_string().contains("no admitted record, no seat"));
    }

    #[test]
    fn an_open_entry_needs_the_open_export() {
        let args = parse_args(&argv(&["--requests", "session"])).unwrap();
        assert_eq!(args.open_dex, None);
        let with = parse_args(&argv(&["--open-dex", "/d/open.json"])).unwrap();
        assert_eq!(with.open_dex.as_deref(), Some("/d/open.json"));
        let mut open = request_value();
        open["entries"][1]["seats"]["p2"] = serde_json::json!(0);
        open["entries"][1]["regime"] = serde_json::json!("open");
        let request = parse_request(&open.to_string()).unwrap();
        let refused =
            play_request(&request, &args, &mut EnvPolicy::new(), &mut |_| Ok(())).unwrap_err();
        assert!(refused.to_string().contains("needs --open-dex"));
    }

    #[test]
    fn counters_of_two_hosts_add_by_name() {
        let mut total = Json::obj([("a", Json::Int(2)), ("b", Json::Int(5))]);
        add_counts(
            &mut total,
            &Json::obj([("b", Json::Int(1)), ("c", Json::Int(7))]),
        );
        assert_eq!(
            total,
            Json::obj([
                ("a", Json::Int(2)),
                ("b", Json::Int(6)),
                ("c", Json::Int(7))
            ])
        );
        let mut other = Json::Int(1);
        add_counts(&mut other, &Json::Int(2));
        assert_eq!(other, Json::Int(1));
    }
}
