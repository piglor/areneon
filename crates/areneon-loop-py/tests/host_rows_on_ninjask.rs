//! The extension's own setup with an encoder (`core::Setup::encoder`, ADR-032 L3c, #1538) on the real Ninjask engine:
//! the host hands out the 8 row buffers and each parked row's place, the records carry the whole-query digest of
//! the seat's own channel and candidates (held equal to the observation crates' for the same channel, which the
//! engine's own channel and requests are captured for), and an option set the encoder does not take is refused.

mod common;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use areneon_loop::engine::{Channel, Engine, EngineError, Outcome, Picked, Request, Slot, Start};
use areneon_loop::host::{Host, run_with_policy};
use areneon_loop::plan::PlanEntry;
use areneon_loop::policy::{DEFAULT_BUCKETS, NULL_DIGEST, NullPolicy};
use areneon_loop::sampler::Player;
use areneon_loop::wave::{Config, RecordMode, SamplingMode};
use areneon_loop_py::core::{
    EncoderSetup, PlanRow, PortEngine, Setup, SetupError, row_encoder, row_tuple,
};
use areneon_observe::encoder_driver::{
    EncoderData, Mode, OwnedQuery, decision_kind, queries_records,
};
use areneon_observe::player_view::Regime;
use areneon_observe_core::encoder::Config as EncoderConfig;
use ninjask::Dex;
use serde_json::Value;

const CONFIG: &str = r#"{"volatile_buckets":4,"condition_buckets":4,"max_moves":4,"max_team":6,"max_picks":4,"stat_scale":500.0,"turn_scale":100.0}"#;

/// Runs a test body on a thread with a stack of its own: the observation tables are large fixed-capacity values.
fn on_a_worker(body: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(body)
        .expect("a worker thread")
        .join()
        .expect("the test body passed");
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn encoder(inputs: &common::Inputs, config: &str) -> EncoderSetup {
    EncoderSetup {
        root: root().to_string_lossy().into_owned(),
        config: config.to_owned(),
        team_sets: inputs.team_sets.clone(),
        candidate_budget: 40_000,
    }
}

/// Every seat plays the policy, so every seat's channel is read at each of its parks.
fn plan(games: u32, pool: usize) -> Vec<PlanRow> {
    (0..games)
        .map(|i| {
            let (a, b) = (i as usize % pool, (i as usize + 1) % pool);
            (
                i,
                common::seed(i),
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

fn setup(inputs: &common::Inputs, games: u32, config: &str) -> Setup {
    Setup {
        priors_dir: None,
        dex_path: inputs.dex_path.clone(),
        teams: inputs.teams.clone(),
        plan: plan(games, inputs.teams.len()),
        slots: 4,
        threads: 2,
        max_turns: 100,
        policy_id: "policy:test".to_owned(),
        record: "closed".to_owned(),
        argmax: true,
        truncation_min_ppm: None,
        buckets: None,
        encoder: Some(encoder(inputs, config)),
    }
}

#[test]
fn the_host_hands_out_eight_buffers_and_each_parked_rows_place() {
    on_a_worker(|| {
        let Some(inputs) = common::inputs() else {
            return;
        };
        let mut host = setup(&inputs, 4, CONFIG).build().unwrap();
        for half in 0..2 {
            let tensors = host.row_tensors(half).unwrap();
            assert_eq!(tensors.len(), 8);
            assert!(tensors.iter().all(|t| t.address != 0 && t.capacity > 0));
        }
        assert!(host.advance(0).unwrap());
        let waited = host.wait(0).unwrap();
        assert!(waited.rows > 0, "the first step parks rows");
        let rows = host.rows(0).unwrap();
        assert_eq!(rows.len(), waited.rows);
        for (n, info) in rows.iter().enumerate() {
            let place = info.row.expect("every parked row has a place");
            assert!(place.mon_rows > 0 && place.n_own > 0 && place.ordinal == n);
            assert!(place.preview, "the first decision is Team Preview");
            let tuple = row_tuple(info);
            assert_eq!(tuple.7, Some((n, place.mon_rows, place.n_own, true)));
        }
        // the same host without an encoder encodes no rows
        let mut plain = Setup {
            encoder: None,
            ..setup(&inputs, 4, CONFIG)
        }
        .build()
        .unwrap();
        assert!(plain.row_tensors(0).is_err());
        assert!(plain.advance(0).unwrap());
        plain.wait(0).unwrap();
        assert!(plain.rows(0).unwrap().iter().all(|r| r.row.is_none()));
    });
}

/// What one park showed a seat: the game it was in, its own team, the engine's channel (ending in the request) and
/// the request's candidates.
struct Seen {
    team: usize,
    lines: Vec<String>,
    candidates: Vec<(String, bool)>,
}

type Sessions = BTreeMap<(Slot, usize, usize), Vec<Seen>>;

/// The port engine, with each park's channel and request kept for a reference digest computed by other crates.
struct Recording {
    inner: PortEngine,
    seen: Arc<Mutex<Sessions>>,
    game: Vec<usize>,
    teams: Vec<[usize; 2]>,
    last: BTreeMap<(Slot, usize), Vec<(String, bool)>>,
}

impl Engine for Recording {
    fn start(&mut self, starts: &[Start<'_>]) -> Result<(), EngineError> {
        for start in starts {
            self.game[start.slot] += 1;
            self.teams[start.slot] = start.entry.team_indices;
        }
        self.inner.start(starts)
    }

    fn pending(&self) -> Vec<(Slot, Player)> {
        self.inner.pending()
    }

    fn requests(&mut self, which: &[(Slot, Player)]) -> Result<Vec<Request>, EngineError> {
        let out = self.inner.requests(which)?;
        for ((slot, seat), request) in which.iter().zip(&out) {
            let candidates = request
                .candidates
                .iter()
                .map(|c| (c.choice.clone(), c.pending))
                .collect();
            self.last.insert((*slot, seat.index()), candidates);
        }
        Ok(out)
    }

    fn choose(&mut self, picks: &[(Slot, Player, usize)]) -> Result<Vec<Picked>, EngineError> {
        self.inner.choose(picks)
    }

    fn outcome(&self, slot: Slot) -> Option<Outcome> {
        self.inner.outcome(slot)
    }

    fn channel(&mut self, slot: Slot, seat: Player) -> Result<Channel, EngineError> {
        let channel = self.inner.channel(slot, seat)?;
        // a channel is read when its seat parks, with its request just taken; the end of a game has none left
        if let Some(candidates) = self.last.remove(&(slot, seat.index())) {
            self.seen
                .lock()
                .unwrap()
                .entry((slot, self.game[slot], seat.index()))
                .or_default()
                .push(Seen {
                    team: self.teams[slot][seat.index()],
                    lines: channel.lines.clone(),
                    candidates,
                });
        }
        Ok(channel)
    }
}

fn encoder_config() -> EncoderConfig {
    EncoderConfig::new(4, 4, 4, 6, 4, 500.0, 100.0).unwrap()
}

/// The digests the observation crates give each park of one seat's game, in order (one session).
fn expected(data: &EncoderData, teams: &[Vec<Value>], seat: usize, parks: &[Seen]) -> Vec<String> {
    let queries: Vec<OwnedQuery> = parks
        .iter()
        .map(|seen| OwnedQuery {
            player: Player::BOTH[seat].wire().to_owned(),
            team: teams[seen.team].clone(),
            kind: decision_kind(seen.lines.last().unwrap())
                .expect("a channel ends in a decision request")
                .to_owned(),
            log: seen.lines.clone(),
            candidates: seen.candidates.clone(),
            features_sent: false,
            features: None,
            sheet_sent: false,
            sheet: None,
        })
        .collect();
    let mode = Mode {
        value_only: false,
        query_digest: true,
    };
    queries_records(data, &queries, mode)
        .unwrap()
        .iter()
        .map(|record| {
            let parsed: Value = serde_json::from_str(&record.jcs).unwrap();
            parsed["value"]["query_sha256"]
                .as_str()
                .unwrap_or_else(|| panic!("a refusal: {}", record.jcs))
                .to_owned()
        })
        .collect()
}

#[test]
fn the_records_carry_the_digest_of_the_engines_own_channel_and_candidates() {
    on_a_worker(|| {
        let Some(inputs) = common::inputs() else {
            return;
        };
        // through the extension's own setup: a digest is neither the null digest nor missing
        let mut host = setup(&inputs, 4, CONFIG).build().unwrap();
        let records = run_with_policy(&mut host, &mut NullPolicy).unwrap();
        assert_eq!(records.len(), 4);
        let mut found: Vec<String> = records
            .iter()
            .flat_map(|r| r.decisions.iter().map(|d| d.tensor_sha256.clone()))
            .collect();
        assert!(found.len() > 8, "every game has decisions");
        assert!(found.iter().all(|d| d != NULL_DIGEST));

        // the reference: the same plan on the same engine with each park's channel and request kept
        let spec = encoder(&inputs, CONFIG);
        let observer = Arc::new(row_encoder(&spec, Regime::Closed, inputs.teams.len()).unwrap());
        let cfg = Arc::new(Config {
            policy_id: "policy:test".to_owned(),
            sampling: SamplingMode::Argmax,
            buckets: DEFAULT_BUCKETS.to_vec(),
            record: RecordMode::Branded(Regime::Closed),
            observer,
        });
        let dex =
            Arc::new(Dex::from_json(&std::fs::read_to_string(&inputs.dex_path).unwrap()).unwrap());
        let pool = Arc::new(inputs.teams.clone());
        let seen: Arc<Mutex<Sessions>> = Arc::default();
        let kept = seen.clone();
        let entries: Vec<Arc<PlanEntry>> =
            areneon_loop_py::core::plan_of(plan(4, inputs.teams.len()), inputs.teams.len())
                .unwrap();
        let threads = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .stack_size(16 << 20)
                .build()
                .unwrap(),
        );
        let mut reference = Host::new(threads, &cfg, entries, 4, move |n| Recording {
            inner: PortEngine::new(&dex, &pool, n, true, 100),
            seen: kept.clone(),
            game: vec![0; n],
            teams: vec![[0, 0]; n],
            last: BTreeMap::new(),
        })
        .unwrap();
        let replay = run_with_policy(&mut reference, &mut NullPolicy).unwrap();
        let again: Vec<String> = replay
            .iter()
            .flat_map(|r| r.decisions.iter().map(|d| d.tensor_sha256.clone()))
            .collect();
        let sets: Vec<Vec<Value>> = serde_json::from_str(&inputs.team_sets).unwrap();
        let data = EncoderData::load(&root(), encoder_config()).unwrap();
        let mut wanted: Vec<String> = seen
            .lock()
            .unwrap()
            .iter()
            .flat_map(|((_, _, seat), parks)| expected(&data, &sets, *seat, parks))
            .collect();
        found.sort();
        wanted.sort();
        assert_eq!(
            found.len(),
            again.len(),
            "the same plan, the same decisions"
        );
        assert_eq!(found, wanted, "the digests of the observation crates");
    });
}

#[test]
fn a_candidate_feature_set_is_refused() {
    let Some(inputs) = common::inputs() else {
        return;
    };
    let hash = "0".repeat(64);
    let config = CONFIG.replace(
        "\"turn_scale\":100.0}",
        &format!(
            "\"turn_scale\":100.0,\"options\":{{\"candidate_features\":{{\"feature_set\":\"probe-outcome/1\",\"feature_set_hash\":\"{hash}\"}}}}}}"
        ),
    );
    let error = setup(&inputs, 1, &config).build().err().expect("a refusal");
    assert!(matches!(error, SetupError::Encoder(_)), "{error:?}");
    assert!(error.to_string().contains("probe-outcome/1"));
}

#[test]
fn rows_need_validated_channels() {
    let Some(inputs) = common::inputs() else {
        return;
    };
    let null = Setup {
        record: "null".to_owned(),
        ..setup(&inputs, 1, CONFIG)
    };
    assert!(matches!(
        null.build().err().expect("a refusal"),
        SetupError::Encoder(_)
    ));
}
