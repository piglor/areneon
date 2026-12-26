//! The trapping check of the own move request, answered by Ninjask (the native belief's [`TrapProbe`]).
//!
//! The TypeScript check builds a scenario battle of the pinned Showdown (the own team as the request shows it, and both foe
//! actives the candidate), runs the engine's own turn rollover and reads the `trapped` / `maybeTrapped` flags of the own
//! request. This asks the native engine the same question: the same scenario, started through `Battle::from_sets`, read from the
//! engine's own request. It adds no mechanics: no ability, item, move or type is named here; the flags are the engine's.
//!
//! What the scenario holds, and where it declines (answers `None`, so the candidate shows what was observed and constrains
//! nothing), mirroring the TypeScript check:
//!
//! * the own side is the request's Pokemon in the request's order, with the item, ability and forme the request shows now (a
//!   Pokemon that has Mega Evolved is built as its Mega forme); a fainted active is built, faints through the engine's own
//!   faint step and turn rollover (`Battle::settle_faints`), with every other fainted own Pokemon, and its living partner is
//!   judged; with no fainted active, a fainted Pokemon on the bench is left out (the flags of the actives read only whether a
//!   living Pokemon can switch in);
//! * both foe actives (and the foe's bench) are the candidate: its forme, an ability, the item the forme requires, the
//!   vocabulary's first move, first nature and adjusted level, no Stat Points;
//! * a switch-in effect of the start that changed an ability or an item that the request or the candidate declares declines;
//! * so does a living own Pokemon in another forme than it was brought in whose ability after the start is not the one the
//!   request shows. The TypeScript check changes the forme in its scenario, which gives the forme's own ability back, so the
//!   forme is started with that one here too: a Mega that traced a foe's ability is judged only where it traces the same again.
//!   An ability that cannot be suppressed stays through a change that is no Mega Evolution (the engine's own rule);
//! * and a living own Pokemon that the start puts in another forme than the request shows (a weather the candidate brings).
//!
//! Where the TypeScript check answers and this cannot, the block is not served ([`TrapProbe::unmodelled`]): an own Pokemon this
//! probe cannot build (a set lacking Stat Points, nature, moves or level, or a name the dex lacks).
//!
//! A known limit: a non-Mega forme the request shows is built directly by Ninjask, where the TypeScript check's forme change may
//! refuse it.

use std::borrow::Cow;
use std::sync::Arc;

use areneon_loop::belief::trapping::{OwnMon, TrapCandidate, TrapInput, TrapLevel, TrapProbe};
use areneon_loop::belief::vocab::BeliefVocabulary;
use ninjask::Dex;
use ninjask::battle::Battle;
use ninjask::dex::team::MonSet;
use ninjask::dex::types::AbilityId;
use serde_json::Value;

/// The own side of a scenario.
struct OwnSide {
    /// The Pokemon as the start builds them.
    sets: Vec<MonSet>,
    /// The ability the request shows of each.
    held: Vec<AbilityId>,
    /// The positions of those the engine must faint.
    down: Vec<usize>,
}

/// The scenario seed: the draws the start makes (a gender, a speed tie) never reach a flag.
const SEED: u64 = 0;

/// The probe over a loaded format and the belief's vocabulary.
pub struct NinjaskTrap<'a> {
    dex: Arc<Dex>,
    vocabulary: Cow<'a, BeliefVocabulary>,
}

impl<'a> NinjaskTrap<'a> {
    #[must_use]
    pub const fn new(dex: Arc<Dex>, vocabulary: &'a BeliefVocabulary) -> Self {
        Self {
            dex,
            vocabulary: Cow::Borrowed(vocabulary),
        }
    }

    /// A probe that owns its vocabulary, for one a run keeps for its whole life (the encoder's sheet belief).
    #[must_use]
    pub fn owned(dex: Arc<Dex>, vocabulary: BeliefVocabulary) -> NinjaskTrap<'static> {
        NinjaskTrap {
            dex,
            vocabulary: Cow::Owned(vocabulary),
        }
    }

    /// The level of the format: the engine's own when it fixes one, else `fallback`.
    fn level(&self, fallback: Option<u8>) -> Option<u8> {
        self.dex.format.level.or(fallback)
    }

    /// The foe: the candidate as both active foes are built.
    fn foe(&self, candidate: &TrapCandidate) -> Option<MonSet> {
        let entry = self
            .vocabulary
            .roster
            .iter()
            .find(|r| r.id == candidate.species)?;
        let nature = self.vocabulary.natures.as_ref()?.first()?;
        let item = match &candidate.item {
            None => None,
            Some(id) => Some(self.dex.item_id(id)?),
        };
        Some(MonSet {
            nickname: String::new(),
            species: self.dex.species_id(&candidate.species)?,
            item,
            ability: self.dex.ability_id(&candidate.ability)?,
            moves: vec![self.dex.move_id(entry.moves.first()?)?],
            nature: nature.clone(),
            points: [0; 6],
            gender: String::new(),
            level: self.level(u8::try_from(self.vocabulary.adjust_level).ok())?,
            shiny: false,
        })
    }

    /// One own Pokemon as the request shows it; a fainted one in the forme it was brought in, as the TypeScript check builds it.
    fn own(&self, mon: &OwnMon) -> Option<MonSet> {
        let set = &mon.set;
        let text = |key: &str| set.get(key).and_then(Value::as_str);
        let species: &str = if mon.fainted {
            text("species")?
        } else {
            &mon.species
        };
        let points = {
            let evs = set.get("evs")?;
            let mut points = [0_u16; 6];
            for (slot, stat) in points
                .iter_mut()
                .zip(["hp", "atk", "def", "spa", "spd", "spe"])
            {
                *slot = u16::try_from(evs.get(stat).and_then(Value::as_u64).unwrap_or(0)).ok()?;
            }
            points
        };
        let mut moves = Vec::new();
        for name in set.get("moves")?.as_array()? {
            moves.push(self.dex.move_id(name.as_str()?)?);
        }
        Some(MonSet {
            nickname: String::new(),
            species: self.dex.species_id(species)?,
            item: if mon.item.is_empty() {
                None
            } else {
                Some(self.dex.item_id(&mon.item)?)
            },
            ability: self.dex.ability_id(&mon.ability)?,
            moves,
            nature: text("nature")?.to_owned(),
            points,
            gender: mon
                .gender
                .clone()
                .or_else(|| text("gender").map(str::to_owned))
                .unwrap_or_default(),
            level: self.level(
                set.get("level")
                    .and_then(Value::as_u64)
                    .and_then(|l| u8::try_from(l).ok()),
            )?,
            shiny: false,
        })
    }

    /// The own side of the scenario: the request's Pokemon in order, and the positions of those the engine must faint. A side
    /// with a fainted active holds every Pokemon, so the positions are the request's; with none, the fainted bench is left out.
    fn own_side(&self, input: &TrapInput) -> Option<OwnSide> {
        let active = if self.dex.format.doubles { 2 } else { 1 };
        let settles = input.own.iter().take(active).any(|mon| mon.fainted);
        let mut sets = Vec::with_capacity(input.own.len());
        let (mut held, mut down) = (Vec::new(), Vec::new());
        for (at, mon) in input.own.iter().enumerate() {
            if mon.fainted {
                if !settles {
                    continue;
                }
                down.push(at);
            }
            let mut set = self.own(mon)?;
            held.push(set.ability);
            set.ability = self.started_with(mon, &set);
            sets.push(set);
        }
        Some(OwnSide { sets, held, down })
    }

    /// The ability a living own Pokemon starts the scenario with: the request's, or, in another forme than it was brought in,
    /// the forme's first, which is what Showdown's `formeChange` sets in the TypeScript scenario. It leaves an ability that
    /// cannot be suppressed alone unless the forme is a Mega's.
    fn started_with(&self, mon: &OwnMon, set: &MonSet) -> AbilityId {
        let brought = mon.set.get("species").and_then(Value::as_str);
        if mon.fainted || brought.and_then(|name| self.dex.species_id(name)) == Some(set.species) {
            return set.ability;
        }
        let forme = self.dex.species(set.species);
        if !forme.is_mega && self.dex.ability(set.ability).cant_suppress {
            return set.ability;
        }
        forme
            .abilities
            .iter()
            .find(|(slot, _)| slot == "0")
            .and_then(|(_, name)| self.dex.ability_id(name))
            .unwrap_or(set.ability)
    }
}

/// What a flag of the engine's request is.
fn level_of(entry: &Value) -> TrapLevel {
    if entry.get("trapped") == Some(&Value::Bool(true)) {
        TrapLevel::Trapped
    } else if entry.get("maybeTrapped") == Some(&Value::Bool(true)) {
        TrapLevel::Maybe
    } else {
        TrapLevel::No
    }
}

impl TrapProbe for NinjaskTrap<'_> {
    fn unmodelled(&self, input: &TrapInput) -> bool {
        self.own_side(input).is_none()
    }

    fn shows(&self, input: &TrapInput, candidate: &TrapCandidate) -> Option<Vec<TrapLevel>> {
        let OwnSide {
            sets: own,
            held,
            down,
        } = self.own_side(input)?;
        let foes = vec![self.foe(candidate)?; own.len()];
        let seat = input.seat;
        let teams: [&[MonSet]; 2] = if seat == 0 {
            [&own, &foes]
        } else {
            [&foes, &own]
        };
        // A team the engine does not simulate is refused by `from_sets`: the scenario is then unmodelled.
        let Ok(mut battle) = Battle::from_sets(Arc::clone(&self.dex), teams, ["p1", "p2"], SEED)
        else {
            return None;
        };
        for side in 0..2 {
            let size = battle.sides[side].mons.len();
            battle.choose_team(side, (0..size).collect());
        }
        if battle.ended {
            return None;
        }
        // A switch-in effect of the start (Trace, Neutralizing Gas, an item that swaps) may have changed an ability or an item that
        // the request or the candidate declares: the scenario is then not the real state. Of an own Pokemon that is the ability
        // the request shows, which a changed forme did not start with. Its forme may have changed too: the check sets the forme the
        // request shows again, and the same effect changes it once more.
        for (side, sets) in teams.iter().enumerate() {
            let present = &battle.sides[side].mons;
            let changed = present
                .iter()
                .zip(*sets)
                .enumerate()
                .any(|(at, (mon, set))| {
                    let own = side == seat;
                    let ability = if own { held[at] } else { set.ability };
                    let moved = own && !down.contains(&at) && mon.species != set.species;
                    mon.ability != ability || mon.item != set.item || moved
                });
            if present.len() != sets.len() || changed {
                return None;
            }
        }
        // The start above has run with every Pokemon standing, as the TypeScript scenario's does; the fallen ones faint now.
        if !down.is_empty() {
            battle.settle_faints(seat, &down).ok()?;
            if battle.ended {
                return None;
            }
        }
        let request = battle.request_json(seat)?;
        let actives = request.get("active")?.as_array()?;
        input
            .indices
            .iter()
            .map(|&index| actives.get(index).map(level_of))
            .collect()
    }
}
