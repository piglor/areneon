//! The opponent belief of a closed-regime channel (`belief` of `@areneon/opponent-model`): for every preview slot a
//! distribution over its forme, ability, item, spread and move set, coupled across slots only by the Item Clause and the
//! brought set. Exact arithmetic throughout.
//!
//! Served here: a channel with no engine-sent sheet, no trapping flags and no damage or speed evidence, and no disguise
//! mixture (an identity-hiding member unsettled while a position is shown is [`Outcome::Unserved`] until the mixture is
//! ported).
//!
//! # What the caller refuses first
//!
//! [`belief`] takes only what the closed regime may give it: the preview entries and the evidence of each ([`OpponentMon`]
//! has no field for a sheet, a reader flag or a trapping flag). The caller MUST therefore, before calling it, refuse
//! (with the TypeScript belief's own outcome, never by calling this function)
//!
//! * a channel the reader flagged a line of (`reader_flagged`),
//! * an opponent half that carries an engine-sent sheet (the open regime has its own builder), and
//! * a request whose own trapping flags the belief would read (those runs stay on Showdown).
//!
//! `tests/belief_cases.rs` pins the input type to exactly these fields.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::Zero;

use super::fields::Dist;
use super::item_clause::{ClauseWeights, solve_item_clause};
use super::prior::{BeliefConfig, Forme, Species, UsagePrior};
use super::ratio::{Ratio, integerise};
use super::slot::{BeliefError, Context, FormeWork, SlotEvidence, slot_work};
use super::vocab::BeliefVocabulary;

/// One opponent preview entry as the belief reads it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpponentMon {
    /// The reader's base species of the preview entry.
    pub base_species: String,
    /// The species the entry is shown as, if shown.
    pub species: Option<String>,
    /// An Illusion twin the reader holds.
    pub phantom: bool,
    pub evidence: SlotEvidence,
}

/// What the native belief gives: a belief, or the answer that this channel is not served natively.
///
/// [`Outcome::Unserved`] is not a refusal of the block: it means the run plays this channel on Showdown, and nothing of it may
/// ever be written as a refusal code of the `opponent_sheet` contract.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    Slots(Vec<SlotBelief>),
    Unserved(Unserved),
}

/// Why a channel is not served natively.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unserved {
    /// An identity-hiding member is unsettled while a position is shown: the disguise mixture is not ported.
    Mixture,
}

/// A marginal: an id with its probability.
pub type Marginal<T> = Vec<(T, Ratio)>;

/// One slot's belief.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotBelief {
    pub index: usize,
    /// The preview species id (the prior's species entry).
    pub species: String,
    /// In the brought set for sure.
    pub settled: bool,
    pub p_brought: Ratio,
    /// The formes the slot may hold: id, Mega or not, probability.
    pub formes: Vec<(String, bool, Ratio)>,
    pub abilities: Marginal<String>,
    pub items: Marginal<Option<String>>,
    pub moves: Marginal<String>,
    pub spreads: Marginal<String>,
}

/// A marginal as the sorted list of the options with a positive probability.
fn marginal_list<T: Ord>(totals: BTreeMap<T, Ratio>) -> Marginal<T> {
    totals.into_iter().filter(|(_, p)| !p.is_zero()).collect()
}

fn ratio(num: BigInt, den: BigInt) -> Result<Ratio, BeliefError> {
    Ratio::new(num, den).ok_or(BeliefError::EmptyDistribution)
}

struct Solved {
    slots: Vec<SlotBelief>,
}

/// One (forme, item) cell of a slot with its integer weight.
struct Cell {
    forme: String,
    item: Option<String>,
    weight: BigInt,
}

fn share(d: &Dist<String>) -> Result<Vec<(String, Ratio)>, BeliefError> {
    d.options
        .iter()
        .map(|o| Ok((o.id.clone(), ratio(o.weight.clone(), d.total.clone())?)))
        .collect()
}

/// The Item Clause joint over the slots' works and the marginals it gives, or `None` when no world has weight.
#[allow(clippy::too_many_lines)]
fn solve(
    species: &[&Species],
    works: &[Vec<FormeWork>],
    required: &BTreeSet<usize>,
    picked: usize,
    clause: bool,
) -> Result<Option<Solved>, BeliefError> {
    let n = works.len();
    // Each slot's cells on one integer scale, then the Item Clause DP over all slots.
    let mut cells: Vec<Vec<Cell>> = Vec::with_capacity(n);
    for work in works {
        let mut raw = Vec::new();
        for w in work {
            for (item, p) in &w.items {
                let weight = w.weight.mul(p);
                if !weight.is_zero() {
                    raw.push((w.id.clone(), item.clone(), weight));
                }
            }
        }
        let (_, weights) = integerise(&raw.iter().map(|(_, _, p)| p.clone()).collect::<Vec<_>>());
        cells.push(
            raw.into_iter()
                .zip(weights)
                .map(|((forme, item, _), weight)| Cell {
                    forme,
                    item,
                    weight,
                })
                .collect(),
        );
    }
    let item_ids: Vec<String> = cells
        .iter()
        .flat_map(|slot| slot.iter().filter_map(|c| c.item.clone()))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let weight = |slot: &[Cell], item: Option<&String>| -> BigInt {
        slot.iter()
            .filter(|c| c.item.as_ref() == item)
            .fold(BigInt::zero(), |s, c| s + &c.weight)
    };
    let solved = solve_item_clause(
        &ClauseWeights {
            items: cells
                .iter()
                .map(|slot| item_ids.iter().map(|id| weight(slot, Some(id))).collect())
                .collect(),
            none: cells.iter().map(|slot| weight(slot, None)).collect(),
        },
        clause,
    )
    .map_err(|_| BeliefError::EvidenceHasNoSupport)?;
    let z = solved.normaliser.clone();
    if z.is_zero() {
        return Ok(None);
    }

    let mut slots = Vec::with_capacity(n);
    for (i, work) in works.iter().enumerate() {
        let slot_cells = &cells[i];
        let joint = |item: Option<&String>| -> BigInt {
            match item {
                None => solved.none[i].clone(),
                Some(id) => item_ids
                    .iter()
                    .position(|x| x == id)
                    .map_or_else(BigInt::zero, |at| solved.items[i][at].clone()),
            }
        };
        // Items whose columns agree in every slot (the residual options) have equal joints: reduce each distinct one once.
        let mut reduced: HashMap<BigInt, Ratio> = HashMap::new();
        let mut over_z = |j: BigInt| -> Result<Ratio, BeliefError> {
            if let Some(r) = reduced.get(&j) {
                return Ok(r.clone());
            }
            let r = ratio(j.clone(), z.clone())?;
            reduced.insert(j, r.clone());
            Ok(r)
        };
        let mut item_p: BTreeMap<Option<String>, Ratio> = BTreeMap::new();
        item_p.insert(None, over_z(joint(None))?);
        for id in &item_ids {
            item_p.insert(Some(id.clone()), over_z(joint(Some(id)))?);
        }
        // The weight of each item over the slot's cells: the cells of one item split its joint in proportion to their weights.
        let mut item_weight: BTreeMap<Option<&String>, BigInt> = BTreeMap::new();
        for c in slot_cells {
            *item_weight.entry(c.item.as_ref()).or_default() += &c.weight;
        }
        let mut formes: Vec<(String, bool, Ratio, &FormeWork)> = Vec::new();
        for w in work {
            let mut p = Ratio::zero();
            for c in slot_cells.iter().filter(|c| c.forme == w.id) {
                let total = item_weight
                    .get(&c.item.as_ref())
                    .ok_or(BeliefError::EmptyDistribution)?;
                let item_p = item_p.get(&c.item).ok_or(BeliefError::EmptyDistribution)?;
                p = p.add(&item_p.mul(&ratio(c.weight.clone(), total.clone())?));
            }
            if !p.is_zero() {
                formes.push((w.id.clone(), w.mega, p, w));
            }
        }
        let mut abilities: BTreeMap<String, Ratio> = BTreeMap::new();
        let mut spreads: BTreeMap<String, Ratio> = BTreeMap::new();
        let mut moves: BTreeMap<String, Ratio> = BTreeMap::new();
        for (_, _, p, w) in &formes {
            for (id, q) in share(&w.abilities)? {
                let at = abilities.remove(&id).unwrap_or_else(Ratio::zero);
                abilities.insert(id, at.add(&p.mul(&q)));
            }
            for (id, q) in share(&w.spreads)? {
                let at = spreads.remove(&id).unwrap_or_else(Ratio::zero);
                spreads.insert(id, at.add(&p.mul(&q)));
            }
            for (id, q) in &w.moves.inclusion {
                let at = moves.remove(id).unwrap_or_else(Ratio::zero);
                moves.insert(id.clone(), at.add(&p.mul(q)));
            }
        }
        let settled = required.contains(&i);
        let p_brought = if settled {
            Ratio::one()
        } else {
            ratio(
                BigInt::from(picked - required.len()),
                BigInt::from(n - required.len()),
            )?
        };
        slots.push(SlotBelief {
            index: i,
            species: species[i].id.clone(),
            settled,
            p_brought,
            // Sorted by id, as the TypeScript belief's slot (its mixture of assignments) lists them: a slot read with its
            // hidden formes holds them after its own, out of id order.
            formes: {
                let mut out: Vec<(String, bool, Ratio)> =
                    formes.into_iter().map(|(id, m, p, _)| (id, m, p)).collect();
                out.sort_by(|(a, _, _), (b, _, _)| a.cmp(b));
                out
            },
            abilities: marginal_list(abilities),
            items: marginal_list(item_p),
            moves: marginal_list(moves),
            spreads: marginal_list(spreads),
        });
    }
    Ok(Some(Solved { slots }))
}

/// The prior species the engine announces as another species, grouped by the species they are shown as (prior order).
fn hidden_species<'p>(
    prior: &'p UsagePrior,
    shown: &'p BTreeMap<String, String>,
) -> BTreeMap<&'p str, Vec<&'p Species>> {
    let mut out: BTreeMap<&'p str, Vec<&'p Species>> = BTreeMap::new();
    for s in &prior.species {
        if let Some(shown_as) = shown.get(&s.id).filter(|a| **a != s.id) {
            out.entry(shown_as.as_str()).or_default().push(s);
        }
    }
    out
}

/// The largest integer the TypeScript belief holds exactly (`Number.MAX_SAFE_INTEGER`): the merged prior entry stays within it.
const SAFE_INTEGER: i64 = (1 << 53) - 1;

/// The prior entry a preview slot reads (`slotSpecies` of the TypeScript belief, #1757). The engine announces a hidden forme as
/// another species until a reveal (a Greninja-Bond is shown as Greninja), so a slot shown as `id` may hold the shown species
/// (`own`, when the prior has it) or any prior species shown as it (`hidden`). With no hidden species the slot reads `own`
/// unchanged. Otherwise it reads one entry named `id` whose formes are those of every candidate, each candidate species holding
/// an equal share: a forme's weight over its species' denominator, on the common denominator `lcm(denominators) * candidates`.
///
/// # Errors
/// [`BeliefError::SpeciesNotInPrior`] for a slot with no candidate or a common scale past the safe integers, and
/// [`BeliefError::FormeNotInPrior`] for a forme two candidates share.
pub fn slot_species(
    id: &str,
    own: Option<&Species>,
    hidden: &[&Species],
) -> Result<Species, BeliefError> {
    let parts: Vec<&Species> = own.into_iter().chain(hidden.iter().copied()).collect();
    let Some(first) = parts.first() else {
        return Err(BeliefError::SpeciesNotInPrior);
    };
    if hidden.is_empty() {
        return Ok((*first).clone());
    }
    let mut ids = BTreeSet::new();
    for f in parts.iter().flat_map(|p| &p.formes) {
        if !ids.insert(f.id.as_str()) {
            return Err(BeliefError::FormeNotInPrior);
        }
    }
    let mut common: i64 = 1;
    for p in &parts {
        common = (common / common.gcd(&p.denominator))
            .checked_mul(p.denominator)
            .ok_or(BeliefError::SpeciesNotInPrior)?;
    }
    let count = i64::try_from(parts.len()).map_err(|_| BeliefError::SpeciesNotInPrior)?;
    let denominator = common
        .checked_mul(count)
        .filter(|d| *d <= SAFE_INTEGER)
        .ok_or(BeliefError::SpeciesNotInPrior)?;
    let mut formes = Vec::new();
    for p in &parts {
        let scale = common / p.denominator;
        for f in &p.formes {
            let weight = f
                .weight
                .checked_mul(scale)
                .filter(|w| *w <= SAFE_INTEGER)
                .ok_or(BeliefError::SpeciesNotInPrior)?;
            formes.push(Forme {
                weight,
                ..f.clone()
            });
        }
    }
    Ok(Species {
        id: id.to_owned(),
        denominator,
        formes,
    })
}

/// The belief at a request of a closed-regime channel. The caller refuses reader flags, a present sheet and trapping flags first
/// (see the module documentation).
///
/// # Errors
/// A [`BeliefError`] for a prior, vocabulary or team the belief refuses, evidence that leaves no world, or a disguise mixture
/// (not served yet).
pub fn belief(
    prior: &UsagePrior,
    vocabulary: &BeliefVocabulary,
    config: &BeliefConfig,
    mons: &[OpponentMon],
) -> Result<Outcome, BeliefError> {
    if prior.format_id != vocabulary.format_id
        || prior.engine_data_hash != vocabulary.engine_data_hash
        || prior.vocabulary_hash != vocabulary.vocabulary_hash
    {
        return Err(BeliefError::FormatMismatch);
    }
    let clause = match vocabulary.item_clause {
        None => false,
        Some(1) => true,
        Some(_) => return Err(BeliefError::ItemClauseUnsupported),
    };
    let picked = vocabulary.picked_team_size;
    if mons.iter().any(|m| m.phantom) {
        return Err(BeliefError::ReaderFlagged);
    }
    let count = i64::try_from(mons.len()).map_err(|_| BeliefError::TeamSize)?;
    if count < vocabulary.min_team_size
        || count > vocabulary.max_team_size
        || picked < 1
        || picked > count
    {
        return Err(BeliefError::TeamSize);
    }
    let picked = usize::try_from(picked).map_err(|_| BeliefError::TeamSize)?;
    let ctx = Context::new(vocabulary, config.support_floor_ppm.unwrap_or(0));
    let hiding: BTreeSet<&str> = config
        .identity_hiding_abilities
        .iter()
        .map(String::as_str)
        .collect();

    let hidden_by = hidden_species(prior, &vocabulary.shown_species);
    let mut chosen: Vec<(Species, bool)> = Vec::with_capacity(mons.len());
    for mon in mons {
        let own = prior
            .species_of(&mon.base_species)
            .or_else(|| mon.species.as_deref().and_then(|s| prior.species_of(s)));
        let id = own.map_or(mon.base_species.as_str(), |s| s.id.as_str());
        let hidden = hidden_by.get(id).map(Vec::as_slice).unwrap_or_default();
        let species = slot_species(id, own, hidden)?;
        let hides = std::iter::once(species.id.as_str())
            .chain(species.formes.iter().map(|f| f.id.as_str()))
            .any(|id| {
                ctx.roster
                    .get(id)
                    .is_some_and(|r| r.abilities.iter().any(|a| hiding.contains(a.as_str())))
            });
        chosen.push((species, hides));
    }

    let shown: Vec<usize> = mons
        .iter()
        .enumerate()
        .filter(|(_, m)| m.evidence.settled)
        .map(|(i, _)| i)
        .collect();
    if shown.len() > picked {
        return Err(BeliefError::BroughtExceedsPicked);
    }
    let unsettled = chosen
        .iter()
        .enumerate()
        .any(|(i, (_, hides))| *hides && !mons[i].evidence.settled);
    if unsettled && !shown.is_empty() {
        return Ok(Outcome::Unserved(Unserved::Mixture));
    }

    let mut works = Vec::with_capacity(mons.len());
    for (mon, (species, _)) in mons.iter().zip(&chosen) {
        works.push(slot_work(species, &mon.evidence, &ctx, None)?);
    }
    let species: Vec<&Species> = chosen.iter().map(|(s, _)| s).collect();
    let required: BTreeSet<usize> = shown.into_iter().collect();
    solve(&species, &works, &required, picked, clause)?
        .map(|s| Outcome::Slots(s.slots))
        .ok_or(BeliefError::EvidenceHasNoSupport)
}
