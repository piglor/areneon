//! The opponent belief of a closed-regime channel (`belief` of `@areneon/opponent-model`): for every preview slot a
//! distribution over its forme, ability, item, spread and move set, coupled across slots only by the Item Clause and the
//! brought set. Exact arithmetic throughout.
//!
//! Served here: a channel with no damage or speed evidence; the own request's trapping flags are an optional input
//! ([`Trapping`]), and so is the opponent's engine-sent team sheet ([`OpponentMon::sheet`], the open regime: the sheet is held as
//! hard evidence). A disguise mixture (an identity-hiding member unsettled while a position is shown) is
//! [`Outcome::Mixture`]: the assignments and their weights, which the opponent sheet block refuses (`disguise_unsettled`).
//!
//! # What the caller refuses first
//!
//! [`belief`] takes only what the player's own channel gives: the preview entries, the evidence of each and the engine-sent
//! sheet entry of each ([`OpponentMon`] has no field for a reader flag), and the own request's trapping check. The caller MUST
//! therefore, before calling it, refuse (with the TypeScript belief's own outcome, never by calling this function)
//!
//! * a channel the reader flagged a line of (`reader_flagged`), and
//! * a sheet that does not list one Pokemon per previewed slot (the open regime's block builder refuses it first).
//!
//! `tests/belief_cases.rs` pins the input type to exactly these fields.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::rc::Rc;

use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::Zero;

use super::disguise::{enumerate, has_matching};
use super::fields::Dist;
use super::item_clause::{ClauseWeights, solve_item_clause};
use super::prior::{BeliefConfig, Forme, Species, UsagePrior};
use super::ratio::{Ratio, integerise, lcm};
use super::slot::{BeliefError, Context, FormeWork, SheetEntry, SlotEvidence, slot_work};
use super::trapping::{TrapCheck, TrapMon, TrapSlot, trap_exclusions, trap_slot};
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
    /// The entry of the opponent's engine-sent team sheet for this slot (the open regime), `None` in the closed regime. Either
    /// every slot has one or none has: the caller refuses a sheet that does not list the previewed team.
    pub sheet: Option<SheetEntry>,
}

/// The own request's trapping flags as the belief reads them: the engine's check and, per preview slot, what the reader holds of
/// the opponent Pokemon (`trapEvidence`'s input).
#[derive(Clone, Copy)]
pub struct Trapping<'a> {
    pub check: &'a dyn TrapCheck,
    pub mons: &'a [TrapMon],
}

/// What the native belief gives.
///
/// [`Outcome::Mixture`] is the belief while an identity-hiding member is unsettled and a position is shown: one entry per
/// disguise assignment. The opponent sheet block refuses such a belief (`disguise_unsettled`); the marginals mixed over the
/// assignments are not computed here because nothing reads them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    Slots(Vec<SlotBelief>),
    Mixture(Vec<Assignment>),
}

/// One disguise assignment: where each shown position's evidence goes, its weight and its slots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Assignment {
    /// The positions whose evidence is attributed to another slot: `(position, slot)`.
    pub moved: Vec<(usize, usize)>,
    /// The assignment's integer weight on the common scale of the mixture.
    pub weight: BigInt,
    /// `weight / total`.
    pub p: Ratio,
    /// The Item Clause DP total of the assignment.
    pub normaliser: BigInt,
    /// Roster slots in the brought set under this assignment, ascending.
    pub required: Vec<usize>,
    pub slots: Vec<SlotBelief>,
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
    /// The Item Clause DP total over the integer cells.
    normaliser: BigInt,
    /// The product of the slots' integerising scales: the joint weight is `normaliser / scale`.
    scale: BigInt,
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
    works: &[&[FormeWork]],
    required: &BTreeSet<usize>,
    picked: usize,
    clause: bool,
) -> Result<Option<Solved>, BeliefError> {
    crate::prof!("solve");
    let n = works.len();
    let cells_span = super::prof::span(const { super::prof::id("cells_integerise") });
    // Each slot's cells on one integer scale, then the Item Clause DP over all slots.
    let mut cells: Vec<Vec<Cell>> = Vec::with_capacity(n);
    let mut scale = BigInt::from(1);
    for work in works {
        let mut raw = Vec::new();
        for w in *work {
            for (item, p) in &w.items {
                let weight = w.weight.mul(p);
                if !weight.is_zero() {
                    raw.push((w.id.clone(), item.clone(), weight));
                }
            }
        }
        let (factor, weights) =
            integerise(&raw.iter().map(|(_, _, p)| p.clone()).collect::<Vec<_>>());
        scale *= factor;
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
    drop(cells_span);
    let columns_span = super::prof::span(const { super::prof::id("clause_columns") });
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
    let clause_weights = 
        ClauseWeights {
            items: cells
                .iter()
                .map(|slot| item_ids.iter().map(|id| weight(slot, Some(id))).collect())
                .collect(),
            none: cells.iter().map(|slot| weight(slot, None)).collect(),
        };
    drop(columns_span);
    super::prof::bits("items", item_ids.len() as u64);
    super::prof::bits("distinct_columns", (0..item_ids.len()).map(|j| clause_weights.items.iter().map(|r| r[j].clone()).collect::<Vec<_>>()).collect::<BTreeSet<_>>().len() as u64);
    for r in clause_weights.items.iter() { super::prof::bits("clause_weight_bits", r.iter().map(BigInt::bits).max().unwrap_or(0)); }
    let solved = solve_item_clause(&clause_weights, clause)
    .map_err(|_| BeliefError::EvidenceHasNoSupport)?;
    let z = solved.normaliser.clone();
    super::prof::bits("normaliser_bits", z.bits());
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
        let over_span = super::prof::span(const { super::prof::id("over_z") });
        let mut item_p: BTreeMap<Option<String>, Ratio> = BTreeMap::new();
        item_p.insert(None, over_z(joint(None))?);
        for id in &item_ids {
            item_p.insert(Some(id.clone()), over_z(joint(Some(id)))?);
        }
        drop(over_span);
        let forme_span = super::prof::span(const { super::prof::id("forme_p") });
        // The weight of each item over the slot's cells: the cells of one item split its joint in proportion to their weights.
        let mut item_weight: BTreeMap<Option<&String>, BigInt> = BTreeMap::new();
        for c in slot_cells {
            *item_weight.entry(c.item.as_ref()).or_default() += &c.weight;
        }
        let mut formes: Vec<(String, bool, Ratio, &FormeWork)> = Vec::new();
        for w in *work {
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
        drop(forme_span);
        super::prof::bits("formes_live", formes.len() as u64);
        crate::prof!("marginals");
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
            formes: formes.into_iter().map(|(id, m, p, _)| (id, m, p)).collect(),
            abilities: marginal_list(abilities),
            items: marginal_list(item_p),
            moves: marginal_list(moves),
            spreads: marginal_list(spreads),
        });
    }
    Ok(Some(Solved {
        slots,
        normaliser: z,
        scale,
    }))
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

/// The prior entry a preview slot reads (`slotSpecies` of the TypeScript belief). The engine announces a hidden forme as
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

/// The belief at a request of a closed-regime channel. The caller refuses reader flags and a present sheet first (see the module
/// documentation). `trapping` is the own request's trapping check (`None`: no information), applied only when no disguise
/// mixture is in play.
///
/// # Errors
/// A [`BeliefError`] for a prior, vocabulary or team the belief refuses, evidence that leaves no world, a trapping check that
/// answers with another shape than its observation, or a disguise mixture (not served yet).
#[allow(clippy::too_many_lines)]
pub fn belief(
    prior: &UsagePrior,
    vocabulary: &BeliefVocabulary,
    config: &BeliefConfig,
    mons: &[OpponentMon],
    trapping: Option<Trapping<'_>>,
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
    let ctx = { crate::prof!("context"); Context::new(vocabulary, config.support_floor_ppm.unwrap_or(0)) };
    let hiding: BTreeSet<&str> = config
        .identity_hiding_abilities
        .iter()
        .map(String::as_str)
        .collect();

    let species_span = super::prof::span(const { super::prof::id("species") });
    let hidden_by = hidden_species(prior, &vocabulary.shown_species);
    let mut chosen: Vec<(Species, bool)> = Vec::with_capacity(mons.len());
    for mon in mons {
        let own = prior
            .species_of(&mon.base_species)
            .or_else(|| mon.species.as_deref().and_then(|s| prior.species_of(s)));
        let id = own.map_or(mon.base_species.as_str(), |s| s.id.as_str());
        let hidden = hidden_by.get(id).map(Vec::as_slice).unwrap_or_default();
        let species = slot_species(id, own, hidden)?;
        let hides = match &mon.sheet {
            // With a sheet the ability the Pokemon was built with decides whether it can hide its identity.
            Some(sheet) => {
                check_entry(&species, sheet, &ctx, vocabulary)?;
                hiding.contains(sheet.ability.as_str())
            }
            None => std::iter::once(species.id.as_str())
                .chain(species.formes.iter().map(|f| f.id.as_str()))
                .any(|id| {
                    ctx.roster
                        .get(id)
                        .is_some_and(|r| r.abilities.iter().any(|a| hiding.contains(a.as_str())))
                }),
        };
        chosen.push((species, hides));
    }

    drop(species_span);
    let own: Vec<SlotEvidence> = mons.iter().map(|m| m.evidence.clone()).collect();
    let shown: Vec<usize> = own
        .iter()
        .enumerate()
        .filter(|(_, e)| e.settled)
        .map(|(i, _)| i)
        .collect();
    if shown.len() > picked {
        return Err(BeliefError::BroughtExceedsPicked);
    }
    let unsettled: Vec<usize> = chosen
        .iter()
        .enumerate()
        .filter(|(i, (_, hides))| *hides && !own[*i].settled)
        .map(|(i, _)| i)
        .collect();
    let mixed = !unsettled.is_empty() && !shown.is_empty();
    let known: Option<BTreeSet<String>> = mixed.then(|| {
        vocabulary
            .roster
            .iter()
            .flat_map(|r| r.moves.iter().cloned())
            .collect()
    });
    let species: Vec<&Species> = chosen.iter().map(|(s, _)| s).collect();

    // The own request's trapping flags. Not under a disguise mixture: the shown foe may be another member.
    let mut traps: Vec<Option<BTreeSet<String>>> = vec![None; mons.len()];
    if let Some(found) = trapping
        && !found.check.observed().is_empty()
    {
        crate::prof!("trap_exclusions");
        if found.mons.len() != mons.len() {
            return Err(BeliefError::TrapCheckShape);
        }
        let slots: Vec<TrapSlot> = found
            .mons
            .iter()
            .enumerate()
            .map(|(i, mon)| trap_slot(i, mon, &ctx.roster, !mixed))
            .collect();
        for (i, excluded) in trap_exclusions(found.check, &slots)? {
            traps[i] = Some(excluded);
        }
    }

    for (i, mon) in mons.iter().enumerate() {
        let settled = mon.evidence.settled;
        let ev = SlotEvidence { settled: false, ..mon.evidence.clone() };
        super::prof::slot(|| format!("{}|{}|{:?}|{:?}|{:?}|{mixed}\u{1}{settled}", i, species[i].id, ev, traps[i], mon.sheet));
    }
    let mut memo = Memo::default();
    let work_of = |memo: &mut Memo, i: usize, ev: &SlotEvidence| {
        memo.work(
            (species[i], mons[i].sheet.as_ref()),
            &ctx,
            known.as_ref(),
            i,
            ev,
            traps[i].as_ref(),
        )
    };

    // Which slot each shown position may belong to: itself, or an unsettled hiding member, when the evidence can sit there.
    let mut targets: Vec<Vec<usize>> = vec![shown.clone()];
    if mixed {
        let mut options: Vec<Vec<usize>> = Vec::with_capacity(shown.len());
        for &p in &shown {
            let mut list = Vec::new();
            for &s in std::iter::once(&p).chain(&unsettled) {
                let evs = attribute(&own, &[p], &[s]);
                if work_of(&mut memo, s, &evs[s]).is_ok() {
                    list.push(s);
                }
            }
            options.push(list);
        }
        if !has_matching(&options) {
            return Err(BeliefError::EvidenceHasNoSupport);
        }
        let hiding: BTreeSet<usize> = unsettled.iter().copied().collect();
        let limit = usize::try_from(config.max_disguise_assignments)
            .map_err(|_| BeliefError::DisguiseAssignmentsExceeded)?;
        targets =
            enumerate(&options, &hiding, limit).ok_or(BeliefError::DisguiseAssignmentsExceeded)?;
    }

    let mut solved: Vec<(Vec<usize>, Solved)> = Vec::new();
    let mut first_error: Option<BeliefError> = None;
    for target in targets {
        let evs = attribute(&own, &shown, &target);
        let attempt = (|| -> Result<Option<Solved>, BeliefError> {
            let mut works = Vec::with_capacity(evs.len());
            for (i, ev) in evs.iter().enumerate() {
                works.push(work_of(&mut memo, i, ev)?);
            }
            let slices: Vec<&[FormeWork]> = works.iter().map(|w| w.as_slice()).collect();
            let required: BTreeSet<usize> = target.iter().copied().collect();
            solve(&species, &slices, &required, picked, clause)
        })();
        match attempt {
            Ok(Some(result)) => solved.push((target, result)),
            Ok(None) => {}
            // With one candidate the refusal is the belief's; among several, an assignment the evidence rules out is dropped.
            Err(e)
                if mixed
                    && matches!(
                        e,
                        BeliefError::EvidenceHasNoSupport | BeliefError::FormeNotInPrior
                    ) =>
            {
                first_error.get_or_insert(e);
            }
            Err(e) => return Err(e),
        }
    }
    if solved.is_empty() {
        return Err(first_error.unwrap_or(BeliefError::EvidenceHasNoSupport));
    }
    if !mixed {
        let (_, only) = solved.remove(0);
        return Ok(Outcome::Slots(only.slots));
    }

    // Integer weights on one scale: an assignment's joint weight is normaliser / scale, so multiply by lcm(scales) / scale.
    let common = solved
        .iter()
        .fold(BigInt::from(1), |l, (_, s)| lcm(&l, &s.scale));
    let weights: Vec<BigInt> = solved
        .iter()
        .map(|(_, s)| &s.normaliser * (&common / &s.scale))
        .collect();
    let total = weights.iter().fold(BigInt::zero(), |a, w| a + w);
    let mut assignments = Vec::with_capacity(solved.len());
    for ((target, result), weight) in solved.into_iter().zip(weights) {
        let mut required = target.clone();
        required.sort_unstable();
        assignments.push(Assignment {
            moved: shown
                .iter()
                .zip(&target)
                .filter(|(position, slot)| position != slot)
                .map(|(&position, &slot)| (position, slot))
                .collect(),
            p: ratio(weight.clone(), total.clone())?,
            weight,
            normaliser: result.normaliser,
            required,
            slots: result.slots,
        });
    }
    Ok(Outcome::Mixture(assignments))
}

/// The sheet entry of a slot must be of the slot's species, of an item and a nature of the format.
fn check_entry(
    species: &Species,
    sheet: &SheetEntry,
    ctx: &Context<'_>,
    vocabulary: &BeliefVocabulary,
) -> Result<(), BeliefError> {
    let named = sheet.species == species.id || species.formes.iter().any(|f| f.id == sheet.species);
    let item = sheet
        .item
        .as_ref()
        .is_none_or(|i| ctx.items.contains(i.as_str()));
    let nature = match (&sheet.nature, &vocabulary.natures) {
        (Some(n), Some(natures)) => natures.contains(n),
        _ => true,
    };
    if named && item && nature {
        Ok(())
    } else {
        Err(BeliefError::EvidenceHasNoSupport)
    }
}

/// The evidence of every slot when the shown positions `shown` are assigned to the slots `target` (aligned): the shown forme
/// stays with the position; the moves, item, ability, Transform and Mega evidence go to the assigned slot.
fn attribute(own: &[SlotEvidence], shown: &[usize], target: &[usize]) -> Vec<SlotEvidence> {
    let source: BTreeMap<usize, usize> =
        target.iter().copied().zip(shown.iter().copied()).collect();
    own.iter()
        .enumerate()
        .map(|(s, e)| match source.get(&s) {
            Some(&from) if from == s => e.clone(),
            Some(&from) => {
                let f = &own[from];
                SlotEvidence {
                    settled: true,
                    item: f.item.clone(),
                    ability: f.ability.clone(),
                    moves: f.moves.clone(),
                    transformed: f.transformed,
                    mega: f.mega,
                    mega_stone: f.mega_stone.clone(),
                    ..e.clone()
                }
            }
            None if !e.settled => e.clone(),
            None => SlotEvidence {
                settled: false,
                item: None,
                ability: None,
                moves: Vec::new(),
                transformed: false,
                mega: false,
                mega_stone: None,
                ..e.clone()
            },
        })
        .collect()
}

/// One slot's evidence work, or the refusal it led to, per (slot, evidence): the work is shared across assignments (a slot's
/// trapping exclusions are fixed for the whole belief, so they are not part of the key).
type Shared = Result<Rc<Vec<FormeWork>>, BeliefError>;

#[derive(Default)]
struct Memo {
    map: HashMap<(usize, SlotEvidence), Shared>,
}

impl Memo {
    fn work(
        &mut self,
        who: (&Species, Option<&SheetEntry>),
        ctx: &Context<'_>,
        known: Option<&BTreeSet<String>>,
        i: usize,
        ev: &SlotEvidence,
        trap: Option<&BTreeSet<String>>,
    ) -> Shared {
        let (species, sheet) = who;
        let key = (
            i,
            SlotEvidence {
                settled: false,
                ..ev.clone()
            },
        );
        if let Some(hit) = self.map.get(&key) {
            return hit.clone();
        }
        let made = slot_work(species, ev, ctx, known, trap, sheet).map(Rc::new);
        self.map.insert(key, made.clone());
        made
    }
}
