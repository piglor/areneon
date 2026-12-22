//! The native closed-regime belief against the TypeScript one over seeded previews and evidence.
//!
//! `fixtures/native-loop/belief-cases.json` (made by `packages/showdown-bridge/scripts/native-belief-ref.ts`) holds, per
//! case, the per-slot evidence and what `belief` of `@areneon/opponent-model` gave: a digest of each slot's marginals (exact
//! ratios), a refusal code, or the mark of a disguise mixture. The Rust belief must give the same digests and codes.
#![allow(
    clippy::pedantic,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::collections::HashMap;
use std::path::PathBuf;

use areneon_loop::belief::prior::{
    BeliefConfig, Forme, IdList, MoveList, Species, SpreadList, UsagePrior,
};
use areneon_loop::belief::sheet::{SHEET_K, closed_block, refusal_of, refused_block};
use areneon_loop::belief::slot::{BeliefError, SheetEntry, SlotEvidence};
use areneon_loop::belief::solve::{
    BeliefSolver, KEPT_LIMIT, Marginal, OpponentMon, Outcome, Records, SlotBelief, Trapping,
    slot_species,
};
use areneon_loop::belief::trapping::{TrapCandidate, TrapCheck, TrapLevel, TrapMon};
use areneon_loop::belief::vocab::BeliefVocabulary;
use areneon_observe::jcs::canonicalize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

/// A solver over copies of the records.
fn solver(
    prior: &UsagePrior,
    vocabulary: &BeliefVocabulary,
    config: &BeliefConfig,
) -> BeliefSolver {
    let records = Records {
        prior: prior.clone(),
        vocabulary: vocabulary.clone(),
        config: config.clone(),
    };
    BeliefSolver::new(records, KEPT_LIMIT)
}

/// The belief at one request, from a solver of its own.
fn belief(
    prior: &UsagePrior,
    vocabulary: &BeliefVocabulary,
    config: &BeliefConfig,
    mons: &[OpponentMon],
    trapping: Option<Trapping<'_>>,
) -> Result<Outcome, BeliefError> {
    solver(prior, vocabulary, config).belief(mons, trapping)
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn read(path: &PathBuf) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn text(value: &Value) -> Option<String> {
    value.as_str().map(str::to_owned)
}

fn evidence(value: &Value) -> SlotEvidence {
    SlotEvidence {
        shown: text(&value["shown"]),
        settled: value["settled"].as_bool().unwrap(),
        item: text(&value["item"]),
        ability: text(&value["ability"]),
        moves: value["moves"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m.as_str().unwrap().to_owned())
            .collect(),
        transformed: value["transformed"].as_bool().unwrap(),
        mega: value["mega"].as_bool().unwrap(),
        mega_stone: text(&value["megaStone"]),
        level: value["level"].as_i64(),
        gender: text(&value["gender"]),
    }
}

fn sheet_entry(value: &Value) -> SheetEntry {
    SheetEntry {
        species: text(&value["species"]).unwrap(),
        item: text(&value["item"]),
        ability: text(&value["ability"]).unwrap(),
        moves: value["moves"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m.as_str().unwrap().to_owned())
            .collect(),
        nature: text(&value["nature"]),
        gender: text(&value["gender"]),
        level: value["level"].as_i64().unwrap(),
    }
}

/// The preview entries of a case: its evidence, and the sheet entry of each slot when it has a sheet.
fn mons_of(case: &Value) -> Vec<OpponentMon> {
    let sheets = case.get("sheet").map(|s| s.as_array().unwrap());
    case["species"]
        .as_array()
        .unwrap()
        .iter()
        .zip(case["evidence"].as_array().unwrap())
        .enumerate()
        .map(|(at, (s, e))| OpponentMon {
            base_species: s["base_species"].as_str().unwrap().to_owned(),
            species: text(&s["species"]),
            phantom: false,
            evidence: evidence(e),
            sheet: sheets.map(|list| sheet_entry(&list[at])),
        })
        .collect()
}

fn marginal<T: Clone>(m: &Marginal<T>, id: impl Fn(&T) -> Value) -> Value {
    Value::Array(
        m.iter()
            .map(|(k, p)| json!([id(k), p.to_string()]))
            .collect(),
    )
}

fn digest(slot: &SlotBelief) -> String {
    let whole = json!([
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
    ]);
    Sha256::digest(serde_json::to_string(&whole).unwrap().as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[test]
fn the_belief_is_the_bridges_on_every_case() {
    let root = root();
    let active = read(&root.join("config/regulation/active.json"));
    let format = active["format_id"].as_str().unwrap();
    let reference = read(&root.join("fixtures/native-loop/belief-cases.json"));
    let vocabulary_hash = read(
        &root
            .join("fixtures/showdown")
            .join(format)
            .join("team-vocabulary.summary.json"),
    )["vocabulary_hash"]
        .as_str()
        .unwrap()
        .to_owned();
    let vocabulary = BeliefVocabulary::read(
        &read(
            &root
                .join("fixtures/showdown")
                .join(format)
                .join("team-vocabulary.json"),
        ),
        &read(
            &root
                .join("fixtures/showdown")
                .join(format)
                .join("shown-species.json"),
        ),
    )
    .unwrap();
    // The hash is computed from the record, and is the one the engine export names.
    assert_eq!(vocabulary.vocabulary_hash, vocabulary_hash);
    let prior = UsagePrior::read(&read(
        &root
            .join("config/opponent-model")
            .join(format)
            .join(reference["prior"].as_str().unwrap()),
    ))
    .unwrap();
    let (mut ok, mut refused, mut mixed) = (0, 0, 0);
    let every = reference["cases"]
        .as_array()
        .unwrap()
        .iter()
        .chain(reference["sheet_cases"].as_array().unwrap());
    let mut sheeted = 0;
    // One solver per config for all cases, as a run has.
    let mut solvers = HashMap::new();
    for (at, case) in every.enumerate() {
        let floor = case["floor"].as_i64().unwrap();
        let config = BeliefConfig {
            identity_hiding_abilities: case["hiding"]
                .as_array()
                .unwrap()
                .iter()
                .map(|a| a.as_str().unwrap().to_owned())
                .collect(),
            max_legality_redraws: 32,
            max_disguise_assignments: 64,
            support_floor_ppm: (floor != 0).then_some(floor),
        };
        let mons = mons_of(case);
        sheeted += usize::from(case.get("sheet").is_some());
        let key = (floor, config.identity_hiding_abilities.clone());
        let solver = solvers
            .entry(key)
            .or_insert_with(|| solver(&prior, &vocabulary, &config));
        let got = solver.belief(&mons, None);
        // The block of the belief, or the refused block of its refusal, has the bridge's bytes.
        let hash = "c".repeat(64);
        let block = match &got {
            Ok(outcome) => closed_block(outcome, &mons, &hash, SHEET_K),
            Err(e) => refused_block(&mons, refusal_of(*e).unwrap(), &hash),
        };
        let bytes = canonicalize(&block).unwrap();
        let sha: String = Sha256::digest(bytes.as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(sha, case["block"].as_str().unwrap(), "block of case {at}");
        if let Some(wanted) = case.get("assignments") {
            let Outcome::Mixture(list) = got.unwrap_or_else(|e| panic!("case {at}: {}", e.code()))
            else {
                panic!("case {at} is not a mixture");
            };
            let wanted = wanted.as_array().unwrap();
            assert_eq!(list.len(), wanted.len(), "case {at}");
            for (k, (a, w)) in list.iter().zip(wanted).enumerate() {
                let pairs: Vec<Value> = a.moved.iter().map(|(p, s)| json!([p, s])).collect();
                assert_eq!(Value::Array(pairs), w["moved"], "case {at} assignment {k}");
                assert_eq!(a.weight.to_string(), w["weight"].as_str().unwrap());
                assert_eq!(a.p.to_string(), w["p"].as_str().unwrap());
                assert_eq!(a.normaliser.to_string(), w["normaliser"].as_str().unwrap());
                assert_eq!(json!(a.required), w["required"], "case {at} assignment {k}");
                for (i, (slot, ws)) in a
                    .slots
                    .iter()
                    .zip(w["slots"].as_array().unwrap())
                    .enumerate()
                {
                    assert_eq!(
                        digest(slot),
                        ws["sha256"].as_str().unwrap(),
                        "case {at} assignment {k} slot {i}"
                    );
                }
            }
            mixed += 1;
        } else if let Some(code) = case.get("error") {
            assert_eq!(got.unwrap_err().code(), code.as_str().unwrap(), "case {at}");
            refused += 1;
        } else {
            let Outcome::Slots(slots) = got.unwrap_or_else(|e| panic!("case {at}: {}", e.code()))
            else {
                panic!("case {at} is unserved");
            };
            let want = case["slots"].as_array().unwrap();
            assert_eq!(slots.len(), want.len(), "case {at}");
            for (i, (slot, w)) in slots.iter().zip(want).enumerate() {
                assert_eq!(slot.species, w["species"].as_str().unwrap());
                assert_eq!(slot.settled, w["settled"].as_bool().unwrap());
                assert_eq!(slot.p_brought.to_string(), w["p_brought"].as_str().unwrap());
                assert_eq!(
                    digest(slot),
                    w["sha256"].as_str().unwrap(),
                    "case {at} slot {i}"
                );
            }
            ok += 1;
        }
    }
    assert!(
        ok >= 100 && refused >= 50 && mixed >= 5 && sheeted == 150,
        "{ok} {refused} {mixed} {sheeted}"
    );
    // The reference holds slots shown as a species with a hidden forme: the native belief admits that forme too.
    let hidden: Vec<&str> = vocabulary
        .shown_species
        .iter()
        .filter(|(id, shown)| prior.species_of(id).is_some() && prior.species_of(shown).is_some())
        .map(|(_, shown)| shown.as_str())
        .collect();
    assert!(!hidden.is_empty());
    assert!(reference["cases"].as_array().unwrap().iter().any(|c| {
        c["species"][0]["base_species"]
            .as_str()
            .is_some_and(|s| hidden.contains(&s))
            && c.get("slots").is_some()
    }));
}

fn forme(id: &str, weight: i64) -> Forme {
    let list = IdList {
        denominator: 1,
        entries: vec![],
        no_item: None,
        residual: 1,
        unmapped: 0,
    };
    Forme {
        id: id.to_owned(),
        weight,
        abilities: list.clone(),
        holder_abilities: None,
        items: IdList {
            no_item: Some(0),
            ..list
        },
        spreads: SpreadList {
            denominator: 1,
            entries: vec![],
            residual: 1,
            unmapped: 0,
        },
        moves: MoveList {
            denominator: 1,
            slots: 4,
            entries: vec![],
            empty_slots: 0,
            residual: 4,
            unmapped: 0,
        },
    }
}

/// `slot_species` is the TypeScript `slotSpecies`: the shown species unchanged without a hidden one, else every candidate's formes
/// on `lcm(denominators) * candidates`, each species an equal share; refused without a candidate, for a shared forme and past
/// the safe integers.
#[test]
fn a_slot_reads_its_hidden_formes_beside_the_shown_species() {
    let beta = Species {
        id: "beta".to_owned(),
        denominator: 4,
        formes: vec![forme("beta", 3), forme("betamega", 1)],
    };
    let bond = Species {
        id: "betabond".to_owned(),
        denominator: 1,
        formes: vec![forme("betabond", 1)],
    };
    assert_eq!(slot_species("beta", Some(&beta), &[]).unwrap(), beta);
    let merged = slot_species("beta", Some(&beta), &[&bond]).unwrap();
    assert_eq!(merged.id, "beta");
    assert_eq!(merged.denominator, 8);
    assert_eq!(
        merged
            .formes
            .iter()
            .map(|f| (f.id.as_str(), f.weight))
            .collect::<Vec<_>>(),
        [("beta", 3), ("betamega", 1), ("betabond", 4)]
    );
    let alone = slot_species("beta", None, &[&bond]).unwrap();
    assert_eq!((alone.id.as_str(), alone.denominator), ("beta", 1));
    assert_eq!(
        slot_species("beta", None, &[]).unwrap_err(),
        BeliefError::SpeciesNotInPrior
    );
    let shared = Species {
        formes: vec![forme("beta", 1)],
        ..bond.clone()
    };
    assert_eq!(
        slot_species("beta", Some(&beta), &[&shared]).unwrap_err(),
        BeliefError::FormeNotInPrior
    );
    let wide = Species {
        denominator: (1 << 52) - 1,
        ..beta.clone()
    };
    let huge = Species {
        denominator: (1 << 52) + 1,
        ..bond
    };
    assert_eq!(
        slot_species("beta", Some(&wide), &[&huge]).unwrap_err(),
        BeliefError::SpeciesNotInPrior
    );
}

/// The vocabulary is read with the shown-species table of its own format, and refuses any other.
#[test]
fn a_vocabulary_refuses_a_shown_species_table_of_another_shape_or_format() {
    let root = root();
    let active = read(&root.join("config/regulation/active.json"));
    let format = active["format_id"].as_str().unwrap();
    let dir = root.join("fixtures/showdown").join(format);
    let record = read(&dir.join("team-vocabulary.json"));
    let table = read(&dir.join("shown-species.json"));
    let vocabulary = BeliefVocabulary::read(&record, &table).unwrap();
    assert_eq!(
        vocabulary
            .shown_species
            .get("greninjabond")
            .map(String::as_str),
        Some("greninja")
    );
    let edit = |change: &dyn Fn(&mut Value)| {
        let mut t = table.clone();
        change(&mut t);
        BeliefVocabulary::read(&record, &t).is_err()
    };
    assert!(edit(&|t| t["format_id"] = json!("another")));
    assert!(edit(&|t| t["schema_version"] = json!(2)));
    assert!(edit(&|t| t["extra"] = json!(1)));
    assert!(edit(&|t| t["shown_as"] = json!([])));
    assert!(edit(&|t| t["shown_as"]["x"] = json!(1)));
    assert!(edit(&|t| t["shown_as"]["x"] = json!("x")));
    assert!(edit(&|t| *t = json!([])));
}

#[test]
fn a_belief_refuses_what_it_should_without_evidence_of_a_world() {
    let root = root();
    let active = read(&root.join("config/regulation/active.json"));
    let format = active["format_id"].as_str().unwrap();
    let reference = read(&root.join("fixtures/native-loop/belief-cases.json"));
    let hash = read(
        &root
            .join("fixtures/showdown")
            .join(format)
            .join("team-vocabulary.summary.json"),
    )["vocabulary_hash"]
        .as_str()
        .unwrap()
        .to_owned();
    let mut vocabulary = BeliefVocabulary::read(
        &read(
            &root
                .join("fixtures/showdown")
                .join(format)
                .join("team-vocabulary.json"),
        ),
        &read(
            &root
                .join("fixtures/showdown")
                .join(format)
                .join("shown-species.json"),
        ),
    )
    .unwrap();
    let prior = UsagePrior::read(&read(
        &root
            .join("config/opponent-model")
            .join(format)
            .join(reference["prior"].as_str().unwrap()),
    ))
    .unwrap();
    let config = BeliefConfig {
        identity_hiding_abilities: vec![],
        max_legality_redraws: 32,
        max_disguise_assignments: 64,
        support_floor_ppm: None,
    };
    // The first case the reference serves (neither refused nor a mixture): the refusals below start from it.
    let case = reference["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| {
            c.get("error").is_none() && c.get("assignments").is_none() && c.get("mixture").is_none()
        })
        .unwrap();
    let mons = mons_of(case);
    let mut phantom = mons.clone();
    phantom[0].phantom = true;
    assert_eq!(
        belief(&prior, &vocabulary, &config, &phantom, None).unwrap_err(),
        BeliefError::ReaderFlagged
    );
    assert_eq!(
        belief(&prior, &vocabulary, &config, &mons[..5], None).unwrap_err(),
        BeliefError::TeamSize
    );
    let mut unknown = mons.clone();
    unknown[0].base_species = "notaspecies".to_owned();
    unknown[0].species = None;
    assert_eq!(
        belief(&prior, &vocabulary, &config, &unknown, None).unwrap_err(),
        BeliefError::SpeciesNotInPrior
    );
    let mut crowd = mons.clone();
    for m in &mut crowd[..5] {
        m.evidence.settled = true;
    }
    assert_eq!(
        belief(&prior, &vocabulary, &config, &crowd, None).unwrap_err(),
        BeliefError::BroughtExceedsPicked
    );
    vocabulary.vocabulary_hash = "0".repeat(64);
    assert_eq!(
        belief(&prior, &vocabulary, &config, &mons, None).unwrap_err(),
        BeliefError::FormatMismatch
    );
    vocabulary.vocabulary_hash = hash;
    vocabulary.natures = None;
    vocabulary.item_clause = Some(2);
    assert_eq!(
        belief(&prior, &vocabulary, &config, &mons, None).unwrap_err(),
        BeliefError::ItemClauseUnsupported
    );
}

/// The belief's input has no field for a sheet or a reader flag: these are what the caller refuses before calling it (see the
/// documentation of `belief`; the own request's trapping check is a separate argument). A new field breaks this test and must be argued for.
#[test]
fn the_belief_input_carries_no_sheet_or_flag_field() {
    let mon = OpponentMon {
        base_species: String::new(),
        species: None,
        phantom: false,
        evidence: SlotEvidence::default(),
        sheet: None,
    };
    let OpponentMon {
        base_species: _,
        species: _,
        phantom: _,
        evidence,
        sheet,
    } = mon;
    let _: Option<SheetEntry> = sheet;
    let SlotEvidence {
        shown: _,
        settled: _,
        item: _,
        ability: _,
        moves: _,
        transformed: _,
        mega: _,
        mega_stone: _,
        level: _,
        gender: _,
    } = evidence;
}

/// A check that shows `Maybe` for one ability while the request showed nothing.
struct Flags {
    observed: Vec<TrapLevel>,
    shows_maybe: String,
}

impl TrapCheck for Flags {
    fn observed(&self) -> &[TrapLevel] {
        &self.observed
    }
    fn shows(&self, candidate: &TrapCandidate) -> Vec<TrapLevel> {
        vec![if candidate.ability == self.shows_maybe {
            TrapLevel::Maybe
        } else {
            TrapLevel::No
        }]
    }
}

#[test]
fn an_ability_the_own_trapping_flags_exclude_leaves_the_slots_marginal_and_a_misshapen_input_is_refused()
 {
    let root = root();
    let active = read(&root.join("config/regulation/active.json"));
    let format = active["format_id"].as_str().unwrap();
    let reference = read(&root.join("fixtures/native-loop/belief-cases.json"));
    let vocabulary = BeliefVocabulary::read(
        &read(
            &root
                .join("fixtures/showdown")
                .join(format)
                .join("team-vocabulary.json"),
        ),
        &read(
            &root
                .join("fixtures/showdown")
                .join(format)
                .join("shown-species.json"),
        ),
    )
    .unwrap();
    let prior = UsagePrior::read(&read(
        &root
            .join("config/opponent-model")
            .join(format)
            .join(reference["prior"].as_str().unwrap()),
    ))
    .unwrap();
    let config = BeliefConfig {
        identity_hiding_abilities: vec![],
        max_legality_redraws: 32,
        max_disguise_assignments: 64,
        support_floor_ppm: None,
    };
    // The first served case (neither refused nor a mixture) with a previewed species that lists several abilities: the first of
    // them is excluded.
    let (mons, slot, ability) = reference["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| {
            c.get("error").is_none() && c.get("assignments").is_none() && c.get("mixture").is_none()
        })
        .find_map(|case| {
            let mons: Vec<OpponentMon> = mons_of(case)
                .into_iter()
                .map(|m| OpponentMon {
                    evidence: SlotEvidence {
                        ability: None,
                        ..m.evidence
                    },
                    ..m
                })
                .collect();
            let (slot, ability) = mons.iter().enumerate().find_map(|(i, m)| {
                let entry = vocabulary
                    .roster
                    .iter()
                    .find(|r| Some(&r.id) == m.species.as_ref())?;
                (entry.abilities.len() > 1).then(|| (i, entry.abilities[0].clone()))
            })?;
            Some((mons, slot, ability))
        })
        .expect("a served case with a previewed species with several abilities");
    let flags = Flags {
        observed: vec![TrapLevel::No],
        shows_maybe: ability.clone(),
    };
    let foes: Vec<TrapMon> = mons
        .iter()
        .enumerate()
        .map(|(i, m)| TrapMon {
            active: i == slot,
            species: m.species.clone(),
            own_ability: true,
        })
        .collect();
    let marginal_of = |trapping: Option<Trapping<'_>>| -> Marginal<String> {
        match belief(&prior, &vocabulary, &config, &mons, trapping).unwrap() {
            Outcome::Slots(slots) => slots[slot].abilities.clone(),
            Outcome::Mixture(_) => panic!("a mixture"),
        }
    };
    let free = marginal_of(None);
    assert!(free.iter().any(|(id, _)| *id == ability));
    let cut = marginal_of(Some(Trapping {
        check: &flags,
        mons: &foes,
    }));
    assert!(cut.iter().all(|(id, _)| *id != ability));
    assert!(!cut.is_empty());
    // A check with nothing observed is no information.
    let nothing = Flags {
        observed: vec![],
        shows_maybe: ability,
    };
    assert_eq!(
        marginal_of(Some(Trapping {
            check: &nothing,
            mons: &foes,
        })),
        free
    );
    // One entry per previewed Pokemon.
    assert_eq!(
        belief(
            &prior,
            &vocabulary,
            &config,
            &mons,
            Some(Trapping {
                check: &flags,
                mons: &foes[..5],
            })
        )
        .unwrap_err(),
        BeliefError::TrapCheckShape
    );
}
