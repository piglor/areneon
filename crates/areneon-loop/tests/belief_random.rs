//! The native belief on seeded random evidence against what the TypeScript belief gave before either was made faster.
//!
//! `fixtures/native-loop/belief-random.json` (made by `packages/showdown-bridge/scripts/native-belief-random-ref.ts` with the
//! code of the commit it names) holds teams part shown, contradictions, unsettled disguises and trapping answers, over a prior
//! with few kinds of item and one with many. The whole belief (exact ratios), the refusal codes, the block and the candidates the
//! trapping check is asked about must be the recorded ones.
#![allow(
    clippy::pedantic,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::path::PathBuf;

use areneon_loop::belief::prior::{BeliefConfig, UsagePrior};
use areneon_loop::belief::sheet::{
    BeliefSetup, SHEET_K, SheetBelief, closed_block, refusal_of, refused_block,
};
use areneon_loop::belief::slot::{SheetEntry, SlotEvidence};
use areneon_loop::belief::solve::{
    BeliefSolver, Marginal, OpponentMon, Outcome, Records, SlotBelief, Trapping,
};
use areneon_loop::belief::trapping::{TrapCandidate, TrapCheck, TrapLevel, TrapMon};
use areneon_loop::belief::vocab::BeliefVocabulary;
use areneon_observe::jcs::canonicalize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn read(path: &str) -> Value {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    serde_json::from_str(&std::fs::read_to_string(root.join(path)).unwrap()).unwrap()
}

fn sha(text: &str) -> String {
    Sha256::digest(text.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn text(value: &Value) -> Option<String> {
    value.as_str().map(str::to_owned)
}

fn strings(value: &Value) -> Vec<String> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|s| text(s).unwrap())
        .collect()
}

fn mons_of(case: &Value) -> Vec<OpponentMon> {
    let entries = case["mons"].as_array().unwrap();
    entries
        .iter()
        .enumerate()
        .map(|(at, m)| {
            let e = &m[3];
            OpponentMon {
                base_species: text(&m[0]).unwrap(),
                species: text(&m[1]),
                phantom: m[2].as_bool().unwrap(),
                evidence: SlotEvidence {
                    shown: text(&m[1]),
                    settled: e[0].as_bool().unwrap(),
                    item: text(&e[1]),
                    ability: text(&e[2]),
                    moves: strings(&e[3]),
                    transformed: e[4].as_bool().unwrap(),
                    mega: e[5].as_bool().unwrap(),
                    mega_stone: text(&e[6]),
                    level: e[7].as_i64(),
                    gender: text(&e[8]),
                },
                sheet: case.get("sheet").map(|list| {
                    let s = &list[at];
                    SheetEntry {
                        species: text(&s[0]).unwrap(),
                        item: text(&s[1]),
                        ability: text(&s[2]).unwrap(),
                        moves: strings(&s[3]),
                        nature: text(&s[4]),
                        gender: text(&s[5]),
                        level: s[6].as_i64().unwrap(),
                    }
                }),
            }
        })
        .collect()
}

fn foes_of(case: &Value) -> Vec<TrapMon> {
    let entries = case["mons"].as_array().unwrap();
    entries
        .iter()
        .map(|m| TrapMon {
            active: m[4][0].as_bool().unwrap(),
            species: text(&m[4][1]),
            own_ability: m[4][2].as_bool().unwrap(),
        })
        .collect()
}

/// The recorded trapping check of a case: a candidate it was not asked about is a failure.
struct Recorded {
    observed: Vec<TrapLevel>,
    shows: Value,
    asked: RefCell<BTreeSet<String>>,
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

impl TrapCheck for Recorded {
    fn observed(&self) -> &[TrapLevel] {
        &self.observed
    }
    fn shows(&self, c: &TrapCandidate) -> Vec<TrapLevel> {
        let item = c.item.as_deref().unwrap_or("");
        let key = format!("{}|{}|{item}", c.species, c.ability);
        let found = self
            .shows
            .get(&key)
            .unwrap_or_else(|| panic!("the reference never asked about {key}"));
        self.asked.borrow_mut().insert(key);
        levels(found)
    }
}

fn marginal<T>(m: &Marginal<T>, id: impl Fn(&T) -> Value) -> Value {
    m.iter()
        .map(|(k, p)| json!([id(k), p.to_string()]))
        .collect()
}

fn slot_value(slot: &SlotBelief) -> Value {
    json!([
        slot.species,
        slot.settled,
        slot.p_brought.to_string(),
        slot.formes
            .iter()
            .map(|(id, mega, p)| json!([id, mega, p.to_string()]))
            .collect::<Vec<_>>(),
        marginal(&slot.abilities, |k| json!(k)),
        marginal(&slot.items, |k| json!(k)),
        marginal(&slot.moves, |k| json!(k)),
        marginal(&slot.spreads, |k| json!(k)),
    ])
}

fn whole(outcome: &Outcome) -> Value {
    match outcome {
        Outcome::Slots(slots) => slots.iter().map(slot_value).collect(),
        Outcome::Mixture(list) => list
            .iter()
            .map(|a| {
                json!([
                    a.moved,
                    a.weight.to_string(),
                    a.p.to_string(),
                    a.normaliser.to_string(),
                    a.required,
                    a.slots.iter().map(slot_value).collect::<Vec<_>>(),
                ])
            })
            .collect(),
    }
}

#[test]
fn the_belief_is_the_recorded_one_on_random_evidence() {
    let reference = read("fixtures/native-loop/belief-random.json");
    let hash = text(&reference["block_hash"]).unwrap();
    let (mut normal, mut mixed, mut refused, mut trapped) = (0, 0, 0, 0);
    for group in reference["groups"].as_array().unwrap() {
        let format = text(&group["format"]).unwrap();
        let prior_name = text(&group["prior"]).unwrap();
        let vocabulary = BeliefVocabulary::read(
            &read(&format!("fixtures/showdown/{format}/team-vocabulary.json")),
            &read(&format!("fixtures/showdown/{format}/shown-species.json")),
        )
        .unwrap();
        let prior = UsagePrior::read(&read(&format!(
            "config/opponent-model/{format}/{prior_name}"
        )))
        .unwrap();
        // One pair of solvers per config for all of the group's cases: each case meets what the ones before it left. The whole
        // belief comes from one that holds next to nothing, the block from one that holds everything.
        let setups = [None, Some(10)].map(|support_floor_ppm| BeliefSetup {
            prior: prior.clone(),
            vocabulary: vocabulary.clone(),
            config: BeliefConfig {
                identity_hiding_abilities: strings(&reference["hiding"]),
                max_legality_redraws: 32,
                max_disguise_assignments: 64,
                support_floor_ppm,
            },
            features_hash: hash.clone(),
            k: SHEET_K,
        });
        let few = setups.clone().map(|s| {
            let records = Records {
                prior: s.prior,
                vocabulary: s.vocabulary,
                config: s.config,
            };
            BeliefSolver::new(records, 3)
        });
        let sheets = setups.map(SheetBelief::new);
        for (at, case) in group["cases"].as_array().unwrap().iter().enumerate() {
            let name = format!("{format} case {at}");
            let config = usize::from(case["floor"].as_i64().unwrap() == 10);
            let (mons, foes) = (mons_of(case), foes_of(case));
            let check = case.get("trap").map(|t| Recorded {
                observed: levels(&t["observed"]),
                shows: t["shows"].clone(),
                asked: RefCell::default(),
            });
            let trapping = check.as_ref().map(|check| Trapping { check, mons: &foes });
            let got = few[config].belief(&mons, trapping);
            if let Some(check) = &check {
                let recorded: BTreeSet<String> =
                    check.shows.as_object().unwrap().keys().cloned().collect();
                assert_eq!(*check.asked.borrow(), recorded, "{name}: what was asked");
                trapped += 1;
            }
            // The block is built from the values alone, as the loop builds it.
            let trapping = check.as_ref().map(|check| Trapping { check, mons: &foes });
            let values = sheets[config].solver.values(&mons, trapping);
            assert_eq!(values.as_ref().err(), got.as_ref().err(), "{name}");
            let block = match &values {
                Ok(outcome) => sheets[config].block(outcome, &mons),
                Err(e) => refused_block(&mons, refusal_of(*e).unwrap(), &hash),
            };
            if let Ok(outcome) = &got {
                // The block of the ratios in lowest terms is the same.
                assert_eq!(
                    block,
                    closed_block(outcome, &mons, &hash, SHEET_K),
                    "{name}"
                );
            }
            match &got {
                Err(e) => {
                    assert_eq!(Some(e.code()), case["error"].as_str(), "{name}");
                    refused += 1;
                }
                Ok(outcome) => {
                    assert_eq!(case.get("error"), None, "{name} is a refusal");
                    let is_mixture = matches!(outcome, Outcome::Mixture(_));
                    assert_eq!(is_mixture, case.get("mixed").is_some(), "{name}");
                    let digest = sha(&serde_json::to_string(&whole(outcome)).unwrap());
                    assert_eq!(Some(digest.as_str()), case["belief"].as_str(), "{name}");
                    if is_mixture {
                        mixed += 1;
                    } else {
                        normal += 1;
                    }
                }
            }
            let bytes = canonicalize(&block).unwrap();
            assert_eq!(Some(sha(&bytes).as_str()), case["block"].as_str(), "{name}");
        }
        // The group of ties has no case with a floor.
        assert!(few.iter().all(|s| matches!(s.memo().held, 0 | 3)));
        assert!(sheets[0].solver.memo().held > 20 && few[0].memo().held == 3);
    }
    let all = normal + mixed + refused;
    assert!(
        normal * 2 >= all && mixed >= 10 && refused >= 50 && trapped >= 100,
        "{normal} normal, {mixed} mixed, {refused} refused, {trapped} trapped"
    );
}

/// Several threads may ask one solver: each gets the block it would get alone.
#[test]
fn one_solver_answers_several_threads_at_once() {
    let reference = read("fixtures/native-loop/belief-random.json");
    let group = &reference["groups"][0];
    let format = text(&group["format"]).unwrap();
    let setup = BeliefSetup {
        prior: UsagePrior::read(&read(&format!(
            "config/opponent-model/{format}/{}",
            text(&group["prior"]).unwrap()
        )))
        .unwrap(),
        vocabulary: BeliefVocabulary::read(
            &read(&format!("fixtures/showdown/{format}/team-vocabulary.json")),
            &read(&format!("fixtures/showdown/{format}/shown-species.json")),
        )
        .unwrap(),
        config: BeliefConfig {
            identity_hiding_abilities: strings(&reference["hiding"]),
            max_legality_redraws: 32,
            max_disguise_assignments: 64,
            support_floor_ppm: Some(10),
        },
        features_hash: text(&reference["block_hash"]).unwrap(),
        k: SHEET_K,
    };
    let sheets = SheetBelief::new(setup);
    let cases: Vec<&Value> = group["cases"].as_array().unwrap().iter().collect();
    let cases: Vec<&Value> = cases
        .into_iter()
        .filter(|c| c["floor"] == 10 && c.get("trap").is_none() && c.get("error").is_none())
        .take(60)
        .collect();
    assert_eq!(cases.len(), 60);
    std::thread::scope(|scope| {
        for offset in [0, 1, 30, 59] {
            let (cases, sheets) = (&cases, &sheets);
            scope.spawn(move || {
                for case in cases.iter().cycle().skip(offset).take(cases.len()) {
                    let mons = mons_of(case);
                    let block = sheets.block(&sheets.solver.values(&mons, None).unwrap(), &mons);
                    let bytes = canonicalize(&block).unwrap();
                    assert_eq!(Some(sha(&bytes).as_str()), case["block"].as_str());
                }
            });
        }
    });
}
