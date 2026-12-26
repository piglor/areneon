//! The own request's trapping check answered by Ninjask, against the TypeScript check on the pinned Showdown.
//!
//! `fixtures/native-loop/belief-blocks.json` (made by `packages/showdown-bridge/scripts/native-belief-block-ref.ts`) holds, per
//! request of the first closed-regime battles, the TypeScript check's observation and every answer it gave per candidate
//! foe, and two sweeps over the whole roster. This test builds the same scenario on the real engine
//! (`areneon_loop_ninjask::trap::NinjaskTrap`) and holds
//!
//! 1. the observation of the own request equal,
//! 2. every recorded answer equal (a candidate Ninjask cannot judge shows what was observed, as the check does), the sweeps'
//!    whole roster included, and
//! 3. the block of every request, built with the engine's check, bit-equal to the TypeScript block.
//!
//! All mismatches are collected and named in one failure. Absent inputs skip the test unless `ARENEON_REQUIRE_NINJASK=1`.

mod common;

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::fmt::Write;
use std::path::PathBuf;
use std::sync::Arc;

use areneon_loop::belief::prior::{BeliefConfig, UsagePrior};
use areneon_loop::belief::sheet::{BeliefSetup, SHEET_K, SheetBelief};
use areneon_loop::belief::trapping::{TrapCandidate, TrapInput, TrapLevel, TrapProbe};
use areneon_loop::belief::vocab::BeliefVocabulary;
use areneon_loop::encode::{RowEncoder, SeatRows};
use areneon_loop_ninjask::trap::NinjaskTrap;
use areneon_observe::jcs::canonicalize;
use areneon_observe::player_view::Regime;
use areneon_observe_core::encoder::Config;
use ninjask::Dex;
use serde_json::Value;
use sha2::{Digest, Sha256};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn read(path: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(root().join(path)).unwrap()).unwrap()
}

fn levels(list: &Value) -> Vec<TrapLevel> {
    list.as_array()
        .unwrap()
        .iter()
        .map(|n| match n.as_u64().unwrap() {
            0 => TrapLevel::No,
            1 => TrapLevel::Maybe,
            2 => TrapLevel::Trapped,
            other => panic!("a trapping level {other}"),
        })
        .collect()
}

fn sha(block: &Value) -> String {
    Sha256::digest(canonicalize(block).unwrap().as_bytes())
        .iter()
        .fold(String::new(), |mut hex, b| {
            write!(hex, "{b:02x}").unwrap();
            hex
        })
}

/// The candidate a table key (`species|ability|item`) names.
fn candidate(key: &str) -> TrapCandidate {
    let mut parts = key.split('|');
    let species = parts.next().unwrap().to_owned();
    let ability = parts.next().unwrap().to_owned();
    let item = parts.next().filter(|i| !i.is_empty()).map(str::to_owned);
    TrapCandidate {
        species,
        ability,
        item,
    }
}

/// What the probe says of a candidate as the belief reads it: an unjudged candidate shows what was observed.
fn shown(probe: &dyn TrapProbe, input: &TrapInput, key: &str) -> Vec<TrapLevel> {
    probe
        .shows(input, &candidate(key))
        .unwrap_or_else(|| input.observed.clone())
}

/// Every answer of a recorded table against the probe's, the mismatches named.
fn compare(
    probe: &dyn TrapProbe,
    input: &TrapInput,
    table: &Value,
    at: &str,
    out: &mut Vec<String>,
) -> usize {
    let mut checked = 0;
    for (key, want) in table.as_object().unwrap() {
        checked += 1;
        let got = shown(probe, input, key);
        if got != levels(want) {
            out.push(format!("{at} {key}: Showdown {want}, Ninjask {got:?}"));
        }
    }
    checked
}

/// The engine's answers, kept per (own side, candidate): the own side repeats across a game's requests, the answer is a function
/// of the two, and the debug build of the engine is slow.
type Answers = HashMap<(String, TrapCandidate), Option<Vec<TrapLevel>>>;

struct Kept<'a> {
    probe: &'a NinjaskTrap<'a>,
    answers: RefCell<Answers>,
    engine_calls: Cell<usize>,
}

impl TrapProbe for Kept<'_> {
    fn shows(&self, input: &TrapInput, candidate: &TrapCandidate) -> Option<Vec<TrapLevel>> {
        let key = (format!("{input:?}"), candidate.clone());
        if let Some(hit) = self.answers.borrow().get(&key) {
            return hit.clone();
        }
        self.engine_calls.set(self.engine_calls.get() + 1);
        let found = self.probe.shows(input, candidate);
        self.answers.borrow_mut().insert(key, found.clone());
        found
    }

    fn unmodelled(&self, input: &TrapInput) -> bool {
        self.probe.unmodelled(input)
    }
}

fn on_a_worker(body: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(body)
        .expect("a worker thread")
        .join()
        .expect("the test body passed");
}

/// The reference: the corpus battles, then the scenes played for states the corpus does not reach (they hold their channels).
fn reference() -> Value {
    let mut all = read("fixtures/native-loop/belief-blocks.json");
    let scenes = read("fixtures/native-loop/trap-scenes.json");
    // Throwaway: the scenes hold belief.v1 blocks, so a belief.v2 reference is compared alone.
    if all["config"] != scenes["config"] {
        println!("SCENES left out: the reference has {}", all["config"]);
        return all;
    }
    for key in ["prior", "config", "block_hash"] {
        assert_eq!(all[key], scenes[key], "{key}");
    }
    let more = scenes["battles"].as_array().unwrap().clone();
    assert!(more.len() >= 6);
    all["battles"].as_array_mut().unwrap().extend(more);
    all
}

/// The teams and channels of a battle of the reference.
fn played(battle: &Value, format: &str) -> Value {
    if battle.get("channels").is_some() {
        return battle.clone();
    }
    let id = battle["id"].as_str().unwrap();
    read(&format!("fixtures/showdown/{format}/random/{id}.json"))
}

/// A seat's own team and its channel's lines.
fn seat_of(file: &Value, player: &str) -> (Vec<Value>, Vec<String>) {
    let lines = file["channels"][player]["lines"].as_array().unwrap();
    (
        file["teams"][player].as_array().unwrap().clone(),
        lines
            .iter()
            .map(|l| l.as_str().unwrap().to_owned())
            .collect(),
    )
}

#[test]
fn ninjask_answers_the_trapping_check_as_showdown_does() {
    let Some(inputs) = common::inputs() else {
        return;
    };
    on_a_worker(move || {
        let reference = reference();
        let active = read("config/regulation/active.json");
        let format = active["format_id"].as_str().unwrap();
        let vocabulary = BeliefVocabulary::read(
            &read(&format!("fixtures/showdown/{format}/team-vocabulary.json")),
            &read(&format!("fixtures/showdown/{format}/shown-species.json")),
        )
        .unwrap();
        let setup = BeliefSetup {
            prior: UsagePrior::read(&read(&format!(
                "config/opponent-model/{format}/{}",
                reference["prior"].as_str().unwrap()
            )))
            .unwrap(),
            vocabulary: vocabulary.clone(),
            config: BeliefConfig::read(&read(&format!(
                "config/opponent-model/{format}/{}",
                reference["config"].as_str().unwrap()
            )))
            .unwrap(),
            features_hash: reference["block_hash"].as_str().unwrap().to_owned(),
            k: SHEET_K,
        };
        let belief = SheetBelief::new(setup);
        let dex =
            Arc::new(Dex::from_json(&std::fs::read_to_string(&inputs.dex_path).unwrap()).unwrap());
        let engine = NinjaskTrap::new(dex, &vocabulary);
        let probe = Kept {
            probe: &engine,
            answers: RefCell::new(HashMap::new()),
            engine_calls: Cell::new(0),
        };
        let encoder = RowEncoder::load(
            &root(),
            Config::new(4, 4, 4, 6, 4, 500.0, 100.0).unwrap(),
            Vec::new(),
            Regime::Closed,
            0,
        )
        .unwrap();

        let (mut read_ns, mut blocks_ns) = (Vec::new(), [Vec::new(), Vec::new()]);
        let (mut mismatches, mut answers, mut requests, mut swept) = (Vec::new(), 0, 0, 0);
        for battle in reference["battles"].as_array().unwrap() {
            let id = battle["id"].as_str().unwrap();
            let file = played(battle, format);
            for seat in battle["seats"].as_array().unwrap() {
                let player = seat["player"].as_str().unwrap();
                let (team, lines) = seat_of(&file, player);
                let mut rows = SeatRows::open(&encoder, player, &team).unwrap();
                for want in seat["outcomes"].as_array().unwrap() {
                    let line = usize::try_from(want["line"].as_u64().unwrap()).unwrap();
                    let at = format!("{id} {player} line {line}");
                    rows.sync(&lines[..=line]).unwrap();
                    let clock = std::time::Instant::now();
                    let _ = rows.belief_sheet(&belief, Some(&probe));
                    let block_ns = clock.elapsed().as_nanos();
                    let clock = std::time::Instant::now();
                    let read = rows.trap_input().unwrap().is_some();
                    if read {
                        read_ns.push(clock.elapsed().as_nanos());
                    }
                    if lines[line].contains("\"active\":[") {
                        blocks_ns[usize::from(read)].push(block_ns);
                    }
                    match rows.belief_sheet(&belief, Some(&probe)) {
                        Ok(block) if sha(&block) == want["sha256"].as_str().unwrap() => {}
                        Ok(_) => mismatches
                            .push(format!("{at}: the block differs from the TypeScript block")),
                        Err(e) => mismatches.push(format!("{at}: the block is not served: {e:?}")),
                    }
                    requests += 1;
                    let asked = rows.trap_input().unwrap();
                    if asked.is_some() == want["trap"].is_null() {
                        mismatches.push(format!("{at}: one side asks the check, the other not"));
                        continue;
                    }
                    let Some(input) = asked else {
                        continue;
                    };
                    if input.observed != levels(&want["trap"]["observed"]) {
                        mismatches.push(format!("{at}: the observation differs"));
                    }
                    answers +=
                        compare(&probe, &input, &want["trap"]["shows"], &at, &mut mismatches);
                    // The sweeps are at one request each: the whole roster there.
                    let sweeps = reference["sweeps"].as_array().unwrap().iter();
                    for sweep in sweeps
                        .filter(|s| s["battle"] == id && s["player"] == player && s["line"] == line)
                    {
                        let at = format!("{at} (sweep)");
                        swept += compare(&probe, &input, &sweep["shows"], &at, &mut mismatches);
                    }
                }
            }
        }
        for (what, list) in [("the reader alone", &mut read_ns)].into_iter().chain(
            ["block, not judged", "block, judged"]
                .into_iter()
                .zip(blocks_ns.iter_mut()),
        ) {
            list.sort_unstable();
            let at = |p: usize| list.get(list.len() * p / 100).map_or(0, |n| n / 1000);
            println!(
                "TIMES {what}: n {} median {} us p90 {} p99 {} mean {}",
                list.len(),
                at(50),
                at(90),
                at(99),
                list.iter().sum::<u128>() / 1000 / (list.len().max(1) as u128)
            );
        }
        assert!(
            mismatches.is_empty(),
            "{} mismatches over {requests} requests, {answers} answers, {swept} swept, {} engine calls:\n{}",
            mismatches.len(),
            probe.engine_calls.get(),
            mismatches.join("\n")
        );
        println!(
            "COMPARED {requests} requests, {answers} answers, {swept} swept, config {}",
            reference["config"]
        );
        assert!(answers >= 100 && swept >= 1000, "{answers} {swept}");
    });
}

/// A Mega forme's ability that re-runs on arrival (Trace copies a foe's ability): the own Pokemon then holds another ability than
/// the request shows, so the scenario is not the real state. The TypeScript check declines (shows what was observed), and the
/// native probe must too, while a Pokemon whose ability is not changed is judged.
#[test]
fn an_own_ability_changed_by_the_scenarios_start_is_declined_as_the_check_declines_it() {
    use areneon_loop::belief::trapping::OwnMon;

    let Some(inputs) = common::inputs() else {
        return;
    };
    on_a_worker(move || {
        let format = read("config/regulation/active.json")["format_id"]
            .as_str()
            .unwrap()
            .to_owned();
        let vocabulary = BeliefVocabulary::read(
            &read(&format!("fixtures/showdown/{format}/team-vocabulary.json")),
            &read(&format!("fixtures/showdown/{format}/shown-species.json")),
        )
        .unwrap();
        let dex =
            Arc::new(Dex::from_json(&std::fs::read_to_string(&inputs.dex_path).unwrap()).unwrap());
        let probe = NinjaskTrap::new(dex, &vocabulary);
        let own = |species: &str, name: &str, item: &str, ability: &str| OwnMon {
            set: serde_json::json!({
                "name": name, "species": name, "nature": "Serious", "level": 50,
                "moves": ["Psychic"],
                "evs": {"hp": 0, "atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
            }),
            gender: Some("F".to_owned()),
            item: item.to_owned(),
            ability: ability.to_owned(),
            species: species.to_owned(),
            fainted: false,
        };
        let input = |first: OwnMon| TrapInput {
            seat: 0,
            own: vec![first, own("meowsticf", "Meowstic-F", "", "keeneye")],
            indices: vec![0],
            observed: vec![TrapLevel::No],
        };
        let candidate = TrapCandidate {
            species: "gengarmega".to_owned(),
            ability: "shadowtag".to_owned(),
            item: Some("gengarite".to_owned()),
        };
        let traced = input(own("meowsticfmega", "Meowstic-F", "meowsticite", "trace"));
        assert_eq!(probe.shows(&traced, &candidate), None);
        // An ability the Mega traced from a foe that has left, or was given by a swap: Showdown's scenario evolves the brought
        // forme, which gives the Mega forme its own ability back, so the check declines there, on the bench too.
        let mega = |ability: &str| own("meowsticfmega", "Meowstic-F", "meowsticite", ability);
        assert_eq!(probe.shows(&input(mega("blaze")), &candidate), None);
        let swapped = own("clefablemega", "Clefable", "clefablite", "unaware");
        assert_eq!(probe.shows(&input(swapped), &candidate), None);
        let mut benched = input(own("meowsticf", "Meowstic-F", "", "keeneye"));
        benched.own.push(mega("blaze"));
        assert_eq!(probe.shows(&benched, &candidate), None);
        // The controls: a Mega forme with its own ability, active and (where nothing traces) on the bench, and a fallen Mega,
        // which Showdown's scenario does not evolve.
        let plain_mega = own("clefablemega", "Clefable", "clefablite", "magicbounce");
        assert!(probe.shows(&input(plain_mega), &candidate).is_some());
        benched.own[2] = mega("trace");
        assert!(probe.shows(&benched, &candidate).is_some());
        benched.own[2] = mega("blaze");
        benched.own[2].fainted = true;
        assert!(probe.shows(&benched, &candidate).is_some());
        // A Mega that traces the candidate's ability and shows that very ability is judged: Showdown's scenario traces it back.
        let mut again = input(own("snorlax", "Snorlax", "", "thickfat"));
        again.own[1] = mega("shadowtag");
        again
            .own
            .push(own("clefable", "Clefable", "", "magicguard"));
        (again.indices, again.observed) = (vec![0, 1], vec![TrapLevel::No; 2]);
        assert_eq!(
            probe.shows(&again, &candidate),
            Some(vec![TrapLevel::Trapped, TrapLevel::No])
        );
        // The same Mega holding another ability than the candidate's is not.
        again.own[1] = mega("thickfat");
        assert_eq!(probe.shows(&again, &candidate), None);
        // A state of a played battle: a contact move into Mummy gave both own actives that ability, the Mega and its partner. The
        // partner alone is judged; the Mega's scenario has its forme's own ability back, so the request is not.
        let mummies = |second: OwnMon| {
            let mut state = input(own("emolga", "Emolga", "psychicseed", "mummy"));
            state.own[1] = second;
            state.own.push(own("torkoal", "Torkoal", "", "drought"));
            (state.indices, state.observed) = (vec![0, 1], vec![TrapLevel::No, TrapLevel::Maybe]);
            state
        };
        let mega = mummies(own("gyaradosmega", "Gyarados", "gyaradosite", "mummy"));
        assert_eq!(probe.shows(&mega, &candidate), None);
        let brought = mummies(own("gyarados", "Gyarados", "gyaradosite", "mummy"));
        assert_eq!(
            probe.shows(&brought, &candidate),
            Some(vec![TrapLevel::Trapped, TrapLevel::Maybe])
        );
        // The control: an ability the start leaves alone is judged.
        let plain = input(own("meowsticf", "Meowstic-F", "", "keeneye"));
        assert!(probe.shows(&plain, &candidate).is_some());
    });
}

/// A fainted own active is settled by the engine's own faint step and its living partner judged: held where a flag can show (a
/// living Pokemon on the bench) and where none can (the bench is down too), so the answer is the engine's and not a constant.
#[test]
fn a_fainted_own_active_is_settled_and_its_partner_is_judged() {
    use areneon_loop::belief::trapping::OwnMon;

    let Some(inputs) = common::inputs() else {
        return;
    };
    on_a_worker(move || {
        let format = read("config/regulation/active.json")["format_id"]
            .as_str()
            .unwrap()
            .to_owned();
        let vocabulary = BeliefVocabulary::read(
            &read(&format!("fixtures/showdown/{format}/team-vocabulary.json")),
            &read(&format!("fixtures/showdown/{format}/shown-species.json")),
        )
        .unwrap();
        let dex =
            Arc::new(Dex::from_json(&std::fs::read_to_string(&inputs.dex_path).unwrap()).unwrap());
        let probe = NinjaskTrap::new(dex, &vocabulary);
        let own = |name: &str, ability: &str, fainted: bool| OwnMon {
            set: serde_json::json!({
                "name": name, "species": name, "nature": "Serious", "level": 50,
                "moves": ["Protect"],
                "evs": {"hp": 0, "atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
            }),
            gender: Some("F".to_owned()),
            item: String::new(),
            ability: ability.to_owned(),
            species: name.to_lowercase(),
            fainted,
        };
        let input = |seat: usize, bench_down: bool| TrapInput {
            seat,
            own: vec![
                own("Clefable", "magicguard", true),
                own("Snorlax", "thickfat", false),
                own("Umbreon", "synchronize", bench_down),
            ],
            indices: vec![1],
            observed: vec![TrapLevel::No],
        };
        let trapper = TrapCandidate {
            species: "gengarmega".to_owned(),
            ability: "shadowtag".to_owned(),
            item: Some("gengarite".to_owned()),
        };
        for seat in [0, 1] {
            let (living, down) = (input(seat, false), input(seat, true));
            assert!(!probe.unmodelled(&living) && !probe.unmodelled(&down));
            assert_eq!(
                probe.shows(&living, &trapper),
                Some(vec![TrapLevel::Maybe]),
                "seat {seat}"
            );
            assert_eq!(
                probe.shows(&down, &trapper),
                Some(vec![TrapLevel::No]),
                "seat {seat}"
            );
            // The last own Pokemon down ends the game: there is no request to read.
            let mut over = down.clone();
            over.own[1].fainted = true;
            assert_eq!(probe.shows(&over, &trapper), None, "seat {seat}");
        }
    });
}

/// Routing is what keeps an own Pokemon the probe cannot build out of a native game: every team of the pool whose entities the live
/// ledger admits is modelled, standing or with a fainted active, so no such request can come up in the middle of an attempt.
#[test]
fn every_own_team_the_live_ledger_admits_is_modelled() {
    use areneon_loop::belief::trapping::OwnMon;
    use areneon_loop::routing::{BATTLE_LEDGER_SUFFIX, RoutingLedger, ledger_path, to_id};

    let Some(inputs) = common::inputs() else {
        return;
    };
    on_a_worker(move || {
        let format = read("config/regulation/active.json")["format_id"]
            .as_str()
            .unwrap()
            .to_owned();
        let vocabulary = BeliefVocabulary::read(
            &read(&format!("fixtures/showdown/{format}/team-vocabulary.json")),
            &read(&format!("fixtures/showdown/{format}/shown-species.json")),
        )
        .unwrap();
        let dex =
            Arc::new(Dex::from_json(&std::fs::read_to_string(&inputs.dex_path).unwrap()).unwrap());
        let probe = NinjaskTrap::new(dex, &vocabulary);
        let ledger =
            RoutingLedger::read_file(&ledger_path(&root(), &format, BATTLE_LEDGER_SUFFIX)).unwrap();
        let teams: Vec<Vec<Value>> = serde_json::from_str(&inputs.team_sets).unwrap();
        let (mut routed, mut refused) = (0, Vec::new());
        for (at, team) in teams.iter().enumerate() {
            let id = |set: &Value, key: &str| to_id(set[key].as_str().unwrap_or(""));
            let own: Vec<OwnMon> = team
                .iter()
                .map(|set| OwnMon {
                    set: set.clone(),
                    gender: None,
                    item: id(set, "item"),
                    ability: id(set, "ability"),
                    species: id(set, "species"),
                    fainted: false,
                })
                .collect();
            let mut input = TrapInput {
                seat: 0,
                own,
                indices: vec![1],
                observed: vec![TrapLevel::No],
            };
            let mut entities = input.entities();
            for set in team {
                for name in set["moves"].as_array().unwrap() {
                    entities.insert(format!("move:{}", to_id(name.as_str().unwrap())));
                }
            }
            if !entities.iter().all(|entity| ledger.admitted(entity)) {
                continue;
            }
            routed += 1;
            let standing = probe.unmodelled(&input);
            input.own[0].fainted = true;
            if standing || probe.unmodelled(&input) {
                refused.push(at);
            }
        }
        assert!(refused.is_empty(), "teams {refused:?} of {routed} admitted");
        assert!(routed >= 1, "no team of the pool is admitted");
    });
}

/// The probe over an own side whose first Pokemon has a set that lacks what the scenario needs.
struct Bare<'a>(&'a NinjaskTrap<'a>);

impl Bare<'_> {
    fn stripped(input: &TrapInput) -> TrapInput {
        let mut bare = input.clone();
        bare.own[0].set = serde_json::json!({"species": "x"});
        bare
    }
}

impl TrapProbe for Bare<'_> {
    fn unmodelled(&self, input: &TrapInput) -> bool {
        self.0.unmodelled(&Self::stripped(input))
    }

    fn shows(&self, input: &TrapInput, candidate: &TrapCandidate) -> Option<Vec<TrapLevel>> {
        self.0.shows(&Self::stripped(input), candidate)
    }
}

/// Where the TypeScript check answers and the probe cannot, the block is not served: an own Pokemon the probe cannot build makes
/// the own side unmodelled, and a block under it is `Unserved` (never a block that shows less). A side with a fainted active is
/// modelled.
#[test]
fn an_unbuildable_own_pokemon_is_unmodelled_and_the_block_is_unserved() {
    use areneon_loop::encode::BlockError;

    let Some(inputs) = common::inputs() else {
        return;
    };
    on_a_worker(move || {
        let reference = reference();
        let active = read("config/regulation/active.json");
        let format = active["format_id"].as_str().unwrap();
        let vocabulary = BeliefVocabulary::read(
            &read(&format!("fixtures/showdown/{format}/team-vocabulary.json")),
            &read(&format!("fixtures/showdown/{format}/shown-species.json")),
        )
        .unwrap();
        let setup = BeliefSetup {
            prior: UsagePrior::read(&read(&format!(
                "config/opponent-model/{format}/{}",
                reference["prior"].as_str().unwrap()
            )))
            .unwrap(),
            vocabulary: vocabulary.clone(),
            config: BeliefConfig::read(&read(&format!(
                "config/opponent-model/{format}/{}",
                reference["config"].as_str().unwrap()
            )))
            .unwrap(),
            features_hash: reference["block_hash"].as_str().unwrap().to_owned(),
            k: SHEET_K,
        };
        let belief = SheetBelief::new(setup);
        let dex =
            Arc::new(Dex::from_json(&std::fs::read_to_string(&inputs.dex_path).unwrap()).unwrap());
        let engine = NinjaskTrap::new(dex, &vocabulary);
        let bare = Bare(&engine);
        let encoder = RowEncoder::load(
            &root(),
            Config::new(4, 4, 4, 6, 4, 500.0, 100.0).unwrap(),
            Vec::new(),
            Regime::Closed,
            0,
        )
        .unwrap();
        let (mut checked, mut unserved) = (0, 0);
        for battle in reference["battles"].as_array().unwrap() {
            let id = battle["id"].as_str().unwrap();
            let file = played(battle, format);
            for seat in battle["seats"].as_array().unwrap() {
                let player = seat["player"].as_str().unwrap();
                let (team, lines) = seat_of(&file, player);
                let mut rows = SeatRows::open(&encoder, player, &team).unwrap();
                for want in seat["outcomes"].as_array().unwrap() {
                    let line = usize::try_from(want["line"].as_u64().unwrap()).unwrap();
                    rows.sync(&lines[..=line]).unwrap();
                    let Some(input) = rows.trap_input().unwrap() else {
                        continue;
                    };
                    checked += 1;
                    assert!(!engine.unmodelled(&input), "{id} {player} line {line}");
                    assert!(bare.unmodelled(&input), "{id} {player} line {line}");
                    if matches!(
                        rows.belief_sheet(&belief, Some(&bare)),
                        Err(BlockError::Unserved(_))
                    ) {
                        unserved += 1;
                    }
                }
            }
        }
        assert!(checked >= 20, "{checked}");
        assert!(unserved >= 1, "{unserved} of {checked}");
    });
}
