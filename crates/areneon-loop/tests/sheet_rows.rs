//! The rows of the loop with the `opponent_sheet` option: each request's block is built from the seat's own channel, in the
//! regime's way, and the row is encoded over it. The blocks themselves are held equal to the TypeScript builders by
//! `belief_blocks` and `open_blocks`; this test holds the wiring: the option's hash is the blocks' source hash, a block that
//! cannot be served is a typed error (never a row without it), a probe that declines fails the row, and a game is routed by the
//! native routing ledger before it starts.
#![allow(
    clippy::pedantic,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use areneon_loop::belief::prior::{BeliefConfig, UsagePrior};
use areneon_loop::belief::recent::MemoCounts;
use areneon_loop::belief::sheet::{BeliefSetup, SHEET_K};
use areneon_loop::belief::trapping::{TrapCandidate, TrapInput, TrapLevel, TrapProbe};
use areneon_loop::belief::vocab::BeliefVocabulary;
use areneon_loop::encode::{EncodeError, RowArena, RowEncoder, SeatRows, SheetServing};
use areneon_loop::routing::{BATTLE_LEDGER_SUFFIX, RoutingLedger, ledger_path};
use areneon_observe::encoder_driver::decision_kind;
use areneon_observe::player_view::Regime;
use areneon_observe_core::encoder::options::hash_of;
use areneon_observe_core::encoder::{Config, MAX_CANDIDATES};
use serde_json::Value;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn read(path: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(root().join(path)).unwrap()).unwrap()
}

fn setup(reference: &Value) -> BeliefSetup {
    let format = read("config/regulation/active.json")["format_id"]
        .as_str()
        .unwrap()
        .to_owned();
    BeliefSetup {
        prior: UsagePrior::read(&read(&format!(
            "config/opponent-model/{format}/{}",
            reference["prior"].as_str().unwrap()
        )))
        .unwrap(),
        vocabulary: BeliefVocabulary::read(
            &read(&format!("fixtures/showdown/{format}/team-vocabulary.json")),
            &read(&format!("fixtures/showdown/{format}/shown-species.json")),
        )
        .unwrap(),
        config: BeliefConfig::read(&read(&format!(
            "config/opponent-model/{format}/{}",
            reference["config"].as_str().unwrap()
        )))
        .unwrap(),
        features_hash: reference["block_hash"].as_str().unwrap().to_owned(),
        k: SHEET_K,
    }
}

fn levels(list: &Value) -> Vec<TrapLevel> {
    list.as_array()
        .unwrap()
        .iter()
        .map(|n| match n.as_u64().unwrap() {
            0 => TrapLevel::No,
            1 => TrapLevel::Maybe,
            _ => TrapLevel::Trapped,
        })
        .collect()
}

/// A probe over the recorded answers of the request being encoded (set before each row), or one that cannot model the own side.
#[derive(Clone)]
struct Recorded {
    shows: Arc<Mutex<Value>>,
    decline: bool,
}

impl TrapProbe for Recorded {
    fn unmodelled(&self, _: &TrapInput) -> bool {
        self.decline
    }

    fn shows(&self, input: &TrapInput, c: &TrapCandidate) -> Option<Vec<TrapLevel>> {
        if self.decline {
            return None;
        }
        let key = format!(
            "{}|{}|{}",
            c.species,
            c.ability,
            c.item.clone().unwrap_or_default()
        );
        let table = self.shows.lock().unwrap();
        // A question about more own actives than the reference judged has no recorded answer: told that all may be trapped, the block asks
        // again about those the shared reader's state leaves.
        let told = table
            .get(&key)
            .map(levels)
            .filter(|told| told.len() == input.indices.len());
        Some(told.unwrap_or_else(|| vec![TrapLevel::Maybe; input.indices.len()]))
    }
}

/// The live native battle routing ledger of the active format.
fn ledger_file() -> PathBuf {
    let active: Value = serde_json::from_str(
        &std::fs::read_to_string(root().join("config/regulation/active.json")).unwrap(),
    )
    .unwrap();
    ledger_path(
        &root(),
        active["format_id"].as_str().unwrap(),
        BATTLE_LEDGER_SUFFIX,
    )
}

fn ledger() -> RoutingLedger {
    RoutingLedger::read_file(&ledger_file()).unwrap()
}

struct Built {
    encoder: RowEncoder,
    plain: RowEncoder,
    shows: Arc<Mutex<Value>>,
}

fn build(reference: &Value, regime: Regime, decline: bool, teams: Vec<Vec<Value>>) -> Built {
    let shows = Arc::new(Mutex::new(Value::Null));
    let serving = SheetServing::new(
        setup(reference),
        Box::new(Recorded {
            shows: shows.clone(),
            decline,
        }),
        ledger(),
    );
    let mut config = Config::new(4, 4, 4, 6, 4, 500.0, 100.0).unwrap();
    let plain = RowEncoder::load(&root(), config, teams.clone(), regime, 0).unwrap();
    config.options.opponent_sheet = hash_of(reference["block_hash"].as_str().unwrap());
    let encoder = RowEncoder::load(&root(), config, teams, regime, 0)
        .unwrap()
        .with_sheets(serving)
        .unwrap();
    Built {
        encoder,
        plain,
        shows,
    }
}

/// One request of a corpus: the battle's id, the seat, its team, its channel and the recorded outcome.
type Request = (String, String, Vec<Value>, Vec<String>, Value);

/// Every request of the corpus's seats: `(id, player, team, lines, outcome)`.
fn requests(path: &str, dir: &str) -> (Value, Vec<Request>) {
    let reference = read(path);
    let format = read("config/regulation/active.json");
    let format = format[dir].as_str().unwrap().to_owned();
    let folder = if dir == "format_id" {
        "random"
    } else {
        "open-regime"
    };
    let mut out = Vec::new();
    for battle in reference["battles"].as_array().unwrap() {
        let id = battle["id"].as_str().unwrap();
        let file = read(&format!("fixtures/showdown/{format}/{folder}/{id}.json"));
        for seat in battle["seats"].as_array().unwrap() {
            let player = seat["player"].as_str().unwrap();
            let team = file["teams"][player].as_array().unwrap().clone();
            let lines: Vec<String> = file["channels"][player]["lines"]
                .as_array()
                .unwrap()
                .iter()
                .map(|l| l.as_str().unwrap().to_owned())
                .collect();
            for want in seat["outcomes"].as_array().unwrap() {
                out.push((
                    id.to_owned(),
                    player.to_owned(),
                    team.clone(),
                    lines.clone(),
                    want.clone(),
                ));
            }
        }
    }
    (reference, out)
}

fn run(path: &str, dir: &str, regime: Regime) {
    let (reference, list) = requests(path, dir);
    let built = build(&reference, regime, false, Vec::new());
    let mut arena = RowArena::new(&built.encoder, 1, MAX_CANDIDATES);
    let (mut served, mut loud, mut differs, mut declined, mut waits) = (0, 0, 0, 0, 0);
    let mut last: Option<(String, String)> = None;
    let refusing = build(&reference, regime, true, Vec::new());
    let mut spare = RowArena::new(&refusing.encoder, 1, MAX_CANDIDATES);
    let mut seat: Option<SeatRows> = None;
    let mut plain: Option<SeatRows> = None;
    for (id, player, team, lines, want) in &list {
        if last.as_ref() != Some(&(id.clone(), player.clone())) {
            seat = Some(SeatRows::open(&built.encoder, player, team).unwrap());
            plain = Some(SeatRows::open(&built.plain, player, team).unwrap());
            last = Some((id.clone(), player.clone()));
        }
        let (seat, plain) = (seat.as_mut().unwrap(), plain.as_mut().unwrap());
        let line = want["line"].as_u64().unwrap() as usize;
        seat.sync(&lines[..=line]).unwrap();
        plain.sync(&lines[..=line]).unwrap();
        // A wait request has no row to encode (the reference records its block, which the builders' own tests compare).
        let Some(kind) = decision_kind(&lines[line]) else {
            waits += 1;
            continue;
        };
        let at = format!("{id} {player} line {line}");
        *built.shows.lock().unwrap() = if want["trap"].is_null() {
            Value::Null
        } else {
            want["trap"]["shows"].clone()
        };
        let found = seat.encode(&built.encoder, kind, &[], &mut arena, 0, 0);
        if want.get("error").is_some() {
            // The builder refuses this channel: the row is a typed error, never one without the block.
            assert!(
                matches!(found, Err(EncodeError::Sheet(_))),
                "{at}: {found:?}"
            );
            loud += 1;
            continue;
        }
        let found = found.unwrap_or_else(|e| panic!("{at}: {e}"));
        // The hash the record will name is the recorded TypeScript block's own.
        assert_eq!(
            found.sheet_sha256.as_deref(),
            want["sha256"].as_str(),
            "{at}"
        );
        let bare = plain
            .encode(&built.plain, kind, &[], &mut arena, 0, 0)
            .unwrap();
        assert_eq!(bare.sheet_sha256, None, "{at}");
        // The time of the block is measured where there is one, and nowhere else.
        assert!(found.sheet_ns > 0, "{at}");
        assert_eq!(bare.sheet_ns, 0, "{at}");
        if found.digest != bare.digest {
            differs += 1;
        }
        served += 1;
        // A probe that cannot model the own side fails the row of a request the check informs.
        if !want["trap"].is_null() && !want["trap"]["shows"].as_object().unwrap().is_empty() {
            let mut other = SeatRows::open(&refusing.encoder, player, team).unwrap();
            other.sync(&lines[..=line]).unwrap();
            let found = other.encode(&refusing.encoder, kind, &[], &mut spare, 0, 0);
            assert!(
                matches!(found, Err(EncodeError::Sheet(_))),
                "{at}: {found:?}"
            );
            declined += 1;
        }
    }
    assert!(served >= 100, "{served} {loud}");
    // Only the wait requests are left out: every other recorded request was encoded.
    assert_eq!(served + loud + waits, list.len());
    // The block is part of the row: it changes the digest of the requests it describes.
    assert!(differs * 10 >= served * 9, "{differs} of {served}");
    assert!(declined >= 1, "no request asked the probe anything");
}

#[test]
fn the_closed_regimes_rows_carry_the_belief_block() {
    run(
        "fixtures/native-loop/belief-blocks.json",
        "format_id",
        Regime::Closed,
    );
}

#[test]
fn the_open_regimes_rows_carry_the_engine_sheet_with_the_belief_share() {
    run(
        "fixtures/native-loop/open-blocks.json",
        "open_format_id",
        Regime::Open,
    );
}

#[test]
fn an_encoder_with_the_option_and_no_belief_fails_every_row_by_rule() {
    let (reference, list) = requests("fixtures/native-loop/belief-blocks.json", "format_id");
    let built = build(&reference, Regime::Closed, false, Vec::new());
    let mut config = Config::new(4, 4, 4, 6, 4, 500.0, 100.0).unwrap();
    config.options.opponent_sheet = hash_of(reference["block_hash"].as_str().unwrap());
    let bare = RowEncoder::load(&root(), config, Vec::new(), Regime::Closed, 0).unwrap();
    assert!(!bare.serves_sheets());
    assert!(built.encoder.serves_sheets());
    let (_, player, team, lines, want) = &list[0];
    let mut seat = SeatRows::open(&bare, player, team).unwrap();
    let line = want["line"].as_u64().unwrap() as usize;
    seat.sync(&lines[..=line]).unwrap();
    let mut arena = RowArena::new(&bare, 1, MAX_CANDIDATES);
    let found = seat.encode(
        &bare,
        decision_kind(&lines[line]).unwrap(),
        &[],
        &mut arena,
        0,
        0,
    );
    assert!(matches!(found, Err(EncodeError::Sheet(_))), "{found:?}");
}

#[test]
fn the_option_must_name_the_sheet_beliefs_feature_set_hash() {
    let (reference, _) = requests("fixtures/native-loop/belief-blocks.json", "format_id");
    let serving = |decline| {
        SheetServing::new(
            setup(&reference),
            Box::new(Recorded {
                shows: Arc::default(),
                decline,
            }),
            ledger(),
        )
    };
    let mut config = Config::new(4, 4, 4, 6, 4, 500.0, 100.0).unwrap();
    // No option at all.
    let none = RowEncoder::load(&root(), config, Vec::new(), Regime::Closed, 0).unwrap();
    assert!(matches!(
        none.with_sheets(serving(false)),
        Err(EncodeError::Options(_))
    ));
    // Both regimes take the belief's own hash; the derived hash of the open blocks is not the option's.
    config.options.opponent_sheet = hash_of(reference["block_hash"].as_str().unwrap());
    let open = RowEncoder::load(&root(), config, Vec::new(), Regime::Open, 0).unwrap();
    assert!(open.with_sheets(serving(false)).is_ok());
    config.options.opponent_sheet = hash_of(&serving(false).source_hash(Regime::Open).unwrap());
    let derived = RowEncoder::load(&root(), config, Vec::new(), Regime::Open, 0).unwrap();
    assert!(matches!(
        derived.with_sheets(serving(false)),
        Err(EncodeError::Options(_))
    ));
    config.options.opponent_sheet = hash_of(reference["block_hash"].as_str().unwrap());
    // A closed encoder takes the belief's hash.
    let closed = RowEncoder::load(&root(), config, Vec::new(), Regime::Closed, 0).unwrap();
    // The memo's counts are a diagnostic of an encoder with blocks: nothing asked yet.
    assert_eq!(closed.sheet_memo(), None);
    let closed = closed.with_sheets(serving(false)).unwrap();
    assert_eq!(closed.sheet_memo(), Some(MemoCounts::default()));
}

#[test]
fn a_game_is_routed_by_the_ledger_before_it_starts() {
    let (reference, list) = requests("fixtures/native-loop/belief-blocks.json", "format_id");
    let teams: Vec<Vec<Value>> = {
        let mut seen: Vec<Vec<Value>> = Vec::new();
        for (_, _, team, _, _) in &list {
            if !seen.contains(team) {
                seen.push(team.clone());
            }
        }
        seen
    };
    assert!(teams.len() >= 2);
    let built = build(&reference, Regime::Closed, false, teams.clone());
    // The plain encoder builds no block, so every game is servable.
    assert_eq!(built.plain.unadmitted(0, 1), Ok(None));
    assert!(matches!(
        built.plain.unadmitted(0, 99),
        Err(EncodeError::Team(99))
    ));
    let mut admitted = 0;
    let mut gaps = 0;
    for own in 0..teams.len() {
        for foe in 0..teams.len() {
            match built.encoder.unadmitted(own, foe) {
                Ok(None) => admitted += 1,
                Ok(Some(entity)) => {
                    assert!(entity.contains(':'), "{entity}");
                    assert!(!ledger().admitted(&entity));
                    gaps += 1;
                }
                Err(EncodeError::Unrouted(_)) => gaps += 1,
                Err(other) => panic!("{other}"),
            }
        }
    }
    assert!(admitted >= 1, "{admitted} {gaps}");
    // A ledger that admits nothing the teams need names a gap for every game.
    let empty = RoutingLedger::read(
        "{\"header\":{\"form\":\"routing/1\",\"schema_version\":1}}\n{\"entity\":{\"admitted\":true,\"exercised\":1,\"id\":\"species:none\"}}\n",
    )
    .unwrap();
    let shows = Arc::default();
    let serving = SheetServing::new(
        setup(&reference),
        Box::new(Recorded {
            shows,
            decline: false,
        }),
        empty,
    );
    let mut config = Config::new(4, 4, 4, 6, 4, 500.0, 100.0).unwrap();
    config.options.opponent_sheet = hash_of(reference["block_hash"].as_str().unwrap());
    let strict = RowEncoder::load(&root(), config, teams, Regime::Closed, 0)
        .unwrap()
        .with_sheets(serving)
        .unwrap();
    let gap = strict
        .unadmitted(0, 1)
        .unwrap()
        .expect("nothing is admitted");
    assert!(
        gap.starts_with("ability:")
            || gap.starts_with("item:")
            || gap.starts_with("move:")
            || gap.starts_with("species:"),
        "{gap}"
    );
}

/// A ledger of `routing/1` that admits exactly `ids`.
fn admitting(ids: &[String]) -> RoutingLedger {
    let mut text = String::from("{\"header\":{\"form\":\"routing/1\",\"schema_version\":1}}\n");
    // A ledger lists at least one entity (the reader refuses an empty one): an unadmitted placeholder no game names.
    text.push_str(
        "{\"entity\":{\"id\":\"species:placeholder\",\"admitted\":false,\"exercised\":0}}\n",
    );
    for id in ids {
        text.push_str(&format!(
            "{}\n",
            serde_json::json!({"entity": {"id": id, "admitted": true, "exercised": 1}})
        ));
    }
    RoutingLedger::read(&text).unwrap()
}

/// The TypeScript router's screen lists the same entities: per case of the shared file, a ledger admitting exactly them
/// guarantees the game, and a ledger lacking one of them names it; a species the belief's data lacks is not guaranteed.
#[test]
fn the_screen_names_what_the_shared_fixture_lists() {
    let (reference, _) = requests("fixtures/native-loop/belief-blocks.json", "format_id");
    let shared = read("fixtures/native-loop/sheet-route.json");
    let cases = shared["cases"].as_array().unwrap();
    assert!(cases.len() > 10);
    let serving = |ledger| {
        SheetServing::new(
            setup(&reference),
            Box::new(Recorded {
                shows: Arc::default(),
                decline: false,
            }),
            ledger,
        )
    };
    let sets = |value: &Value| value.as_array().unwrap().clone();
    for case in cases {
        let (own, foe) = (sets(&case["own"]), sets(&case["foe"]));
        let Some(listed) = case["entities"].as_array() else {
            let unknown = serving(admitting(&[])).first_unadmitted(&own, &foe);
            assert!(
                matches!(unknown, Err(EncodeError::Unrouted(_))),
                "{unknown:?}"
            );
            continue;
        };
        let listed: Vec<String> = listed
            .iter()
            .map(|e| e.as_str().unwrap().to_owned())
            .collect();
        let all = serving(admitting(&listed)).first_unadmitted(&own, &foe);
        assert_eq!(all.unwrap(), None);
        for (at, entity) in listed.iter().enumerate() {
            let mut without = listed.clone();
            without.remove(at);
            let named = serving(admitting(&without)).first_unadmitted(&own, &foe);
            assert_eq!(named.unwrap().as_deref(), Some(entity.as_str()));
        }
    }
}
