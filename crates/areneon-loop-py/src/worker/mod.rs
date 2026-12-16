//! The Python-free game worker (ADR-034 section 1, step I3): `wave-request/1` on stdin, records on stdout.
//!
//! The process does what `python -m areneon_ml.native_play.wave_host` does, byte for byte, with the policy behind a
//! port ([`policy::PolicyPort`]) instead of torch: it reads one request line, builds the host over the request's plan
//! (the ADR-033 encoder on, so every parked policy row is encoded into the host's row arena), plays the whole plan with
//! the issuing loop ([`driver`]), and writes one `record` event per game, then `done` with the counters and the four
//! stages in nanoseconds. It has no `PyO3`, CUDA, torch or network dependency.
//!
//! Fail closed. A malformed request exits with code 2, any other failure with code 1, the message a rule sentence
//! (never a value of the request); nothing is written to stdout in either case. The records are written only after the
//! whole attempt finished and every record was checked against the plan, then `done` last, so a stream without `done`
//! is never a complete wave.

pub mod driver;
pub mod events;
pub mod policy;
pub mod request;
pub mod ring;
pub mod ring_layout;
pub mod ring_sys;

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io::{BufRead, Write};

use areneon_loop::json::Json;
use areneon_loop::policy_id::Bucket;
use serde_json::Value;

use crate::core::{EncoderSetup, PlanRow, Setup};
use events::{ContractError, Report, checked_records, events_of, split_stats, write_environment};
use policy::{FakePolicy, PolicyPort};
use request::{RequestError, SEAT_DAMAGE_AWARE, SEAT_RANDOM_LEGAL, WaveRequest, parse_request};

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
    /// The root of the engine data.
    pub root: String,
    /// The encoder's configuration (a JSON file: `core::encoder_config`).
    pub encoder_config: String,
    pub policy: PolicyKind,
    /// One row count for every bucket; `None` is the defaults.
    pub rows: Option<u32>,
    pub slots: usize,
    pub regime: String,
    pub damage_aware_config: Option<String>,
    /// The ring client's arguments, exactly when the policy is [`PolicyKind::Ring`].
    pub ring: Option<RingArgs>,
}

/// What the inference service tells a worker it spawned (`docs/architecture/native-inference-ring.md`, start-up).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RingArgs {
    /// `/areneon-ring-<run id>-<worker index>`.
    pub name: String,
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
    let known = [
        "dex",
        "root",
        "encoder-config",
        "policy",
        "rows",
        "slots",
        "regime",
        "damage-aware-config",
        "ring-name",
        "ring-req-fd",
        "ring-done-fd",
        "service-pid",
        "encoder-version",
        "environment",
    ];
    if found.keys().any(|k| !known.contains(k)) {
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
            name: need("ring-name")?,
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
    Ok(Args {
        dex: need("dex")?,
        root: need("root")?,
        encoder_config: need("encoder-config")?,
        policy,
        rows: number("rows")?
            .map(|n| u32::try_from(n).map_err(|_| usage("--rows is at most 4294967295")))
            .transpose()?,
        slots: number("slots")?.unwrap_or(DEFAULT_SLOTS),
        regime: regime.to_owned(),
        damage_aware_config: found.get("damage-aware-config").map(|v| (*v).to_owned()),
        ring,
    })
}

/// The games in flight: at most `limit`, and no more than the two half-waves can use.
#[must_use]
pub fn slots_for(games: usize, limit: usize) -> usize {
    limit.min(games.div_ceil(HALVES)).max(1)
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

/// The ring's run-scoped name: `/areneon-ring-<lowercase hex, at most 32>-<decimal index>`.
fn ring_name_ok(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("/areneon-ring-") else {
        return false;
    };
    let Some((run, index)) = rest.split_once('-') else {
        return false;
    };
    (1..=32).contains(&run.len())
        && run
            .chars()
            .all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c))
        && !index.is_empty()
        && index.chars().all(|c| c.is_ascii_digit())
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

fn ring_policy(
    args: &Args,
    ring: &RingArgs,
    buckets: &[Bucket],
    wakes: ring_sys::Eventfds,
) -> Result<Box<dyn PolicyPort>, Fail> {
    if !ring_name_ok(&ring.name) {
        return Err(failure(
            "the ring name is /areneon-ring-<run id>-<worker index>",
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
    let environment: Value = serde_json::from_str(&read_text(
        &ring.environment,
        "the environment document is a readable file",
    )?)
    .map_err(|_| failure("the environment document is JSON"))?;
    let object = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(format!("/dev/shm/{}", ring.name.trim_start_matches('/')))
        .map_err(|_| failure("the ring object cannot be opened"))?;
    let object =
        ring_sys::Mapping::map(&object).map_err(|_| failure("the ring object cannot be mapped"))?;
    let to_u32 = |n: usize| u32::try_from(n).map_err(|_| failure("a ring parameter is too large"));
    let params = ring_layout::RingParams {
        encoder_format,
        encoder_digest,
        halves: to_u32(HALVES)?,
        buckets: buckets.iter().map(|b| (b.max_candidates, b.rows)).collect(),
        max_picks,
        max_rows: to_u32(areneon_observe_core::encoder::MAX_ROWS)?,
        slots: to_u32(areneon_observe_core::encoder::SLOTS)?,
        strides: [0; ring_layout::N_TENSORS],
    };
    Ok(Box::new(ring::RingPolicy::new(
        object,
        wakes,
        params,
        events::json_of(&environment)?,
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

/// One attempt over a request: the stdout lines of the finished wave.
///
/// # Errors
/// [`Fail`]: nothing is committed.
pub fn play(
    request: &WaveRequest,
    args: &Args,
    wakes: Option<ring_sys::Eventfds>,
) -> Result<Vec<String>, Fail> {
    let damage = damage_aware_config(request, args)?;
    check_environment_name(&request.inference_env_path)?;
    let buckets = buckets_with(args.rows);
    let mut policy = make_policy(args, &buckets, wakes)?;
    policy
        .accepts_temperature(request.sampling.temperature_ppm)
        .map_err(|e| Fail::Failure(e.0))?;
    write_environment(
        &request.inference_env_path,
        &policy.environment().map_err(|e| Fail::Failure(e.0))?,
    )?;
    let slots = slots_for(request.entries.len(), args.slots);
    let widest = buckets.last().map_or(0, |b| b.max_candidates as usize);
    let team_sets: Vec<Value> = request
        .teams
        .iter()
        .map(|t| Value::Array(t.sets.clone()))
        .collect();
    let setup = Setup {
        dex_path: args.dex.clone(),
        teams: request.teams.iter().map(|t| t.packed.clone()).collect(),
        plan: plan_rows(request)?,
        slots,
        threads: request.threads,
        max_turns: request.max_turns,
        policy_id: request.policy_id.clone(),
        record: args.regime.clone(),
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
        .build_with(damage_text.as_deref())
        .map_err(|e| Fail::Failure(format!("the host cannot be set up: {e}")))?;
    let played = driver::play(&mut host, policy.as_mut(), request.sampling.temperature_ppm)
        .map_err(|e| Fail::Failure(e.to_string()))?;
    let records = checked_records(request, played.records)?;
    let (stats, stages) = split_stats(
        host.stats(),
        played.rows,
        policy.replays(),
        played.policy_ns,
    )?;
    let per_seat = host
        .seat_reports()
        .iter()
        .map(areneon_loop::damage_seat::GameReport::to_json)
        .collect::<Vec<Json>>();
    Ok(events_of(
        &records,
        Some(&Report {
            stats,
            stages,
            seats: per_seat,
        }),
    ))
}

/// Read one request line, play it, write the events; the process's exit code is 0, 1 (failed) or 2 (bad request).
pub fn run(
    argv: &[String],
    stdin: &mut dyn BufRead,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> i32 {
    let lines = (|| {
        let parsed_args = parse_args(argv)?;
        // the ring worker's liveness rule comes first, before any request is read
        let wakes = open_wakes(&parsed_args)?;
        let mut first = String::new();
        let mut second = String::new();
        let read = |buf: &mut String, input: &mut dyn BufRead| {
            input.read_line(buf).map_err(|_| {
                Fail::Request("the wave request is one JSON object on one line".to_owned())
            })
        };
        read(&mut first, stdin)?;
        let request = parse_request(&first)?;
        read(&mut second, stdin)?;
        if !second.trim().is_empty() {
            return Err(Fail::Request(
                "the wave request is one line: nothing follows it".to_owned(),
            ));
        }
        if request.entries.is_empty() {
            Ok(events_of(&[], None))
        } else {
            play(&request, &parsed_args, wakes)
        }
    })();
    match lines {
        Ok(lines) => {
            let mut body = String::new();
            for text in &lines {
                body.push_str(text);
                body.push('\n');
            }
            if stdout
                .write_all(body.as_bytes())
                .and_then(|()| stdout.flush())
                .is_err()
            {
                let _ = writeln!(stderr, "{PREFIX}: the events cannot be written");
                return EXIT_FAILURE;
            }
            0
        }
        Err(fail) => {
            let _ = writeln!(stderr, "{PREFIX}: {fail}");
            fail.code()
        }
    }
}

/// The process: arguments, stdin, stdout and stderr of the operating system.
#[must_use]
pub fn run_process() -> i32 {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let stdin = std::io::stdin();
    run(
        &argv,
        &mut stdin.lock(),
        &mut std::io::stdout().lock(),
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
                "--ring-name",
                "/areneon-ring-ab12-0",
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
    fn the_ring_arguments_come_with_the_ring_policy_and_the_names_are_checked() {
        let args = parse_args(&ring_argv(&[])).unwrap();
        let ring = args.ring.unwrap();
        assert_eq!(
            (args.policy, ring.req_fd, ring.done_fd, ring.service_pid),
            (PolicyKind::Ring, 987, 988, 77)
        );
        assert_eq!(ring.name, "/areneon-ring-ab12-0");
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
        for ok in [
            "/areneon-ring-0-0",
            "/areneon-ring-abcdef0123456789abcdef0123456789-12",
        ] {
            assert!(ring_name_ok(ok), "{ok}");
        }
        for bad in [
            "areneon-ring-ab-0",
            "/areneon-ring--0",
            "/areneon-ring-AB-0",
            "/areneon-ring-ab-",
            "/areneon-ring-ab",
            "/areneon-ring-ab-x",
            "/areneon-ring-abcdef0123456789abcdef0123456789a-0",
            "/other-ab-0",
            "/areneon-ring-ab-0/../x",
        ] {
            assert!(!ring_name_ok(bad), "{bad}");
        }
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
                slots_for(1, 64),
                slots_for(2, 64),
                slots_for(3, 64),
                slots_for(500, 64)
            ],
            [1, 1, 2, 64]
        );
        assert_eq!(slots_for(0, 64), 1);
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
}
