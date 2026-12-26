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
//! [`BeliefSolver::belief`] takes only what the player's own channel gives: the preview entries, the evidence of each and the engine-sent
//! sheet entry of each ([`OpponentMon`] has no field for a reader flag), and the own request's trapping check. The caller MUST
//! therefore, before calling it, refuse (with the TypeScript belief's own outcome, never by calling this function)
//!
//! * a channel the reader flagged a line of (`reader_flagged`), and
//! * a sheet that does not list one Pokemon per previewed slot (the open regime's block builder refuses it first).
//!
//! `tests/belief_cases.rs` pins the input type to exactly these fields.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::Zero;

use super::disguise::{enumerate, has_matching};
use super::names::Names;
use super::prior::{BeliefConfig, Forme, Species, UsagePrior};
use super::ratio::{Ratio, lcm};
use super::recent::{MemoCounts, Recent};
use super::slot::{BeliefError, Context, Index, SheetEntry, SlotEvidence, slot_work};
use super::slot_plan::{Shares, SlotPlan, Terms, joint_scale, solve_joint};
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
pub enum Outcome<S = SlotBelief> {
    Slots(Vec<S>),
    Mixture(Vec<Assignment<S>>),
}

/// One disguise assignment: where each shown position's evidence goes, its weight and its slots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Assignment<S = SlotBelief> {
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
    pub slots: Vec<S>,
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

fn ratio(num: BigInt, den: BigInt) -> Result<Ratio, BeliefError> {
    Ratio::new(num, den).ok_or(BeliefError::EmptyDistribution)
}

/// One slot's belief as the solver finds it: options by their number, and one ratio for all options of equal weight.
#[derive(Clone, Debug)]
pub struct SlotShares {
    pub species: String,
    pub settled: bool,
    pub p_brought: Ratio,
    formes: Vec<(String, bool, Ratio)>,
    pub abilities: Shares,
    pub items: Shares,
    pub moves: Shares,
    pub spreads: Shares,
}

struct Solved {
    slots: Vec<SlotShares>,
    /// The sum of the joint weights over the integer cells.
    normaliser: BigInt,
    /// The product of the slots' integerising scales: the joint weight is `normaliser / scale`.
    scale: BigInt,
}

/// The Item Clause joint over the slots' plans and the marginals it gives, or `None` when no world has weight.
fn solve(
    species: &[&str],
    plans: &[Arc<SlotPlan>],
    required: &BTreeSet<usize>,
    picked: usize,
    clause: bool,
    terms: Terms,
) -> Result<Option<Solved>, BeliefError> {
    let n = plans.len();
    let Some(joint) = solve_joint(plans, clause, terms)? else {
        return Ok(None);
    };
    let z = joint.normaliser;
    let mut slots = Vec::with_capacity(n);
    for (i, found) in joint.slots.into_iter().enumerate() {
        let plan = &plans[i];
        let mut formes = Vec::with_capacity(plan.formes.len());
        for ((id, mega), weight) in plan.formes.iter().zip(&found.formes) {
            if !weight.is_zero() {
                formes.push((id.clone(), *mega, terms.make(weight.clone(), &z)?));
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
        slots.push(SlotShares {
            species: species[i].to_owned(),
            settled,
            p_brought,
            formes,
            abilities: plan.abilities.marginal(&found.formes, &z, terms)?,
            items: found.items,
            moves: plan.moves.marginal(&found.formes, &z, terms)?,
            spreads: plan.spreads.marginal(&found.formes, &z, terms)?,
        });
    }
    Ok(Some(Solved {
        slots,
        normaliser: z,
        scale: joint_scale(plans),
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

fn context<'a>(records: &'a Records, index: &'a Index) -> Context<'a> {
    Context {
        vocabulary: &records.vocabulary,
        index,
        floor: records.config.support_floor_ppm.unwrap_or(0),
    }
}

/// Whether the config names the ability as one that hides its holder's identity.
fn is_hiding(config: &BeliefConfig, ability: &str) -> bool {
    config
        .identity_hiding_abilities
        .iter()
        .any(|a| a == ability)
}

/// Everything a slot's work is made from besides the solver's records. The work is made from this value and nothing else of the
/// request, and it is the key the result is held under: what is not in the key cannot be read.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct WorkInput {
    /// The id of the slot's prior entry.
    species: String,
    /// The slot's evidence, `settled` always false: whether the Pokemon is in the brought set for sure is no part of its work.
    evidence: SlotEvidence,
    /// An identity-hiding member may sit in the slot.
    mixed: bool,
    /// The abilities the own request's trapping flags exclude.
    trap: Option<BTreeSet<String>>,
    sheet: Option<SheetEntry>,
}

/// A slot's work as the joint reads it, or the refusal it led to.
type Work = Result<Arc<SlotPlan>, BeliefError>;

/// The prior entry a previewed slot reads, and whether the species (or one of its formes) has an identity-hiding ability.
struct Entry {
    species: Found,
    hides: bool,
}

/// A species as the prior has it, by its place there, or one made of several prior entries (`slot_species`).
enum Found {
    Listed(usize),
    Made(Species),
}

/// At most this many slots' works are held by one solver, whatever the number of games it is asked about.
pub const KEPT_LIMIT: usize = 8192;

/// What a belief is computed over.
#[derive(Clone, Debug)]
pub struct Records {
    pub prior: UsagePrior,
    pub vocabulary: BeliefVocabulary,
    pub config: BeliefConfig,
}

/// The belief over one prior, vocabulary and config, which it owns. It holds the work of the Pokemon it has seen, which never
/// changes a result; it may be asked from several threads.
pub struct BeliefSolver {
    records: Records,
    index: Index,
    names: Names,
    /// Per id that decides a slot's prior entry: the entry, or why there is none.
    entries: BTreeMap<String, Result<Entry, BeliefError>>,
    /// Every move of the vocabulary.
    moves: BTreeSet<String>,
    kept: Recent<WorkInput, Work>,
}

impl BeliefSolver {
    /// A solver that holds at most `limit` slots' works.
    #[must_use]
    pub fn new(records: Records, limit: usize) -> Self {
        let Records {
            prior,
            vocabulary,
            config,
        } = &records;
        let index = Index::new(vocabulary);
        let ctx = context(&records, &index);
        let hides = |id: &str| {
            let entry = ctx.roster(id);
            entry.is_some_and(|r| r.abilities.iter().any(|a| is_hiding(config, a)))
        };
        let hidden_by = hidden_species(prior, &vocabulary.shown_species);
        let mut entries = BTreeMap::new();
        for (at, own) in prior.species.iter().enumerate() {
            // The first entry of an id is the one the prior gives for it.
            entries
                .entry(own.id.as_str())
                .or_insert((Some((at, own)), &[][..]));
        }
        for (id, hidden) in &hidden_by {
            entries.entry(*id).or_insert((None, &[][..])).1 = hidden.as_slice();
        }
        let entries = entries
            .into_iter()
            .map(|(id, (own, hidden))| {
                let species = match (own, hidden) {
                    (Some((at, _)), []) => Ok(Found::Listed(at)),
                    (own, hidden) => slot_species(id, own.map(|(_, s)| s), hidden).map(Found::Made),
                };
                let entry = species.map(|species| {
                    let formes = match &species {
                        Found::Listed(at) => &prior.species[*at].formes,
                        Found::Made(made) => &made.formes,
                    };
                    Entry {
                        hides: hides(id) || formes.iter().any(|f| hides(&f.id)),
                        species,
                    }
                });
                (id.to_owned(), entry)
            })
            .collect();
        let names = Names::new(prior, vocabulary);
        let roster = vocabulary.roster.iter();
        let moves = roster.flat_map(|r| r.moves.iter().cloned()).collect();
        Self {
            index,
            names,
            entries,
            moves,
            kept: Recent::new(limit),
            records,
        }
    }

    /// What the solver's beliefs are computed over.
    #[must_use]
    pub const fn records(&self) -> &Records {
        &self.records
    }

    /// The ids the solver's [`Shares`] number.
    #[must_use]
    pub const fn names(&self) -> &Names {
        &self.names
    }

    /// How often a slot's work was asked for and made (a diagnostic).
    #[must_use]
    pub fn memo(&self) -> MemoCounts {
        self.kept.counts()
    }

    /// The belief at a request of a closed-regime channel, every probability in lowest terms. The caller refuses reader flags and a
    /// present sheet first (see the module documentation). `trapping` is the own request's trapping check (`None`: no information),
    /// applied only when no disguise mixture is in play.
    ///
    /// # Errors
    /// A [`BeliefError`] for a prior, vocabulary or team the belief refuses, evidence that leaves no world, or a trapping check that
    /// answers with another shape than its observation.
    pub fn belief(
        &self,
        mons: &[OpponentMon],
        trapping: Option<Trapping<'_>>,
    ) -> Result<Outcome, BeliefError> {
        let of = |slots: Vec<SlotShares>| -> Vec<SlotBelief> {
            let slots = slots.into_iter().enumerate();
            slots.map(|(index, s)| self.slot_belief(index, s)).collect()
        };
        Ok(match self.believe(mons, trapping, Terms::Lowest)? {
            Outcome::Slots(slots) => Outcome::Slots(of(slots)),
            Outcome::Mixture(list) => Outcome::Mixture(
                list.into_iter()
                    .map(|a| Assignment {
                        moved: a.moved,
                        weight: a.weight,
                        p: a.p,
                        normaliser: a.normaliser,
                        required: a.required,
                        slots: of(a.slots),
                    })
                    .collect(),
            ),
        })
    }

    /// The same belief with ratios that need not be in lowest terms: every probability has the value [`BeliefSolver::belief`] gives
    /// it. For a reader of values only, as the opponent sheet block is (it rounds, compares with zero and one, and sorts what it
    /// rounded); never for one that prints a ratio.
    ///
    /// # Errors
    /// Those of [`BeliefSolver::belief`].
    pub fn values(
        &self,
        mons: &[OpponentMon],
        trapping: Option<Trapping<'_>>,
    ) -> Result<Outcome<SlotShares>, BeliefError> {
        self.believe(mons, trapping, Terms::AsMade)
    }

    fn slot_belief(&self, index: usize, slot: SlotShares) -> SlotBelief {
        let named = |shares: &Shares| -> Marginal<String> {
            let list = shares.iter();
            list.map(|(n, p)| (self.names.id(n).to_owned(), p.clone()))
                .collect()
        };
        let items = slot.items.iter();
        SlotBelief {
            index,
            species: slot.species,
            settled: slot.settled,
            p_brought: slot.p_brought,
            formes: slot.formes,
            abilities: named(&slot.abilities),
            items: items
                .map(|(n, p)| (self.names.item(n).map(str::to_owned), p.clone()))
                .collect(),
            moves: named(&slot.moves),
            spreads: named(&slot.spreads),
        }
    }

    /// The prior entry the id decides, and whether it can hide its identity.
    fn entry(&self, id: &str) -> Result<(&Species, bool), BeliefError> {
        let entry = self.entries.get(id);
        let entry = entry.map_or(Err(BeliefError::SpeciesNotInPrior), |found| {
            found.as_ref().map_err(|e| *e)
        })?;
        let species = match &entry.species {
            Found::Listed(at) => &self.records.prior.species[*at],
            Found::Made(made) => made,
        };
        Ok((species, entry.hides))
    }

    /// The work of a slot, held or made.
    fn work(&self, input: WorkInput) -> Work {
        self.kept.of(input, |input| {
            let (species, _) = self.entry(&input.species)?;
            let work = slot_work(
                species,
                &input.evidence,
                &context(&self.records, &self.index),
                input.mixed.then_some(&self.moves),
                input.trap.as_ref(),
                input.sheet.as_ref(),
            )?;
            SlotPlan::new(&work, &self.names).map(Arc::new)
        })
    }

    #[allow(clippy::too_many_lines)]
    fn believe(
        &self,
        mons: &[OpponentMon],
        trapping: Option<Trapping<'_>>,
        terms: Terms,
    ) -> Result<Outcome<SlotShares>, BeliefError> {
        let Records {
            prior,
            vocabulary,
            config,
        } = &self.records;
        let ctx = &context(&self.records, &self.index);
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
        let mut chosen: Vec<(&Species, bool)> = Vec::with_capacity(mons.len());
        for mon in mons {
            let own = prior
                .species_of(&mon.base_species)
                .or_else(|| mon.species.as_deref().and_then(|s| prior.species_of(s)));
            let id = own.map_or(mon.base_species.as_str(), |s| s.id.as_str());
            let (species, hides) = self.entry(id)?;
            let hides = match &mon.sheet {
                // With a sheet the ability the Pokemon was built with decides whether it can hide its identity.
                Some(sheet) => {
                    check_entry(species, sheet, ctx, vocabulary)?;
                    is_hiding(config, &sheet.ability)
                }
                None => hides,
            };
            chosen.push((species, hides));
        }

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
        let species: Vec<&str> = chosen.iter().map(|(s, _)| s.id.as_str()).collect();

        // The own request's trapping flags. Not under a disguise mixture: the shown foe may be another member.
        let mut traps: Vec<Option<BTreeSet<String>>> = vec![None; mons.len()];
        if let Some(found) = trapping
            && !found.check.observed().is_empty()
        {
            if found.mons.len() != mons.len() {
                return Err(BeliefError::TrapCheckShape);
            }
            let slots: Vec<TrapSlot> = found
                .mons
                .iter()
                .enumerate()
                .map(|(i, mon)| trap_slot(i, mon, |id: &str| ctx.roster(id), !mixed))
                .collect();
            for (i, excluded) in trap_exclusions(found.check, &slots)? {
                traps[i] = Some(excluded);
            }
        }

        let work_of = |i: usize, ev: &SlotEvidence| {
            self.work(WorkInput {
                species: species[i].to_owned(),
                evidence: SlotEvidence {
                    settled: false,
                    ..ev.clone()
                },
                mixed,
                trap: traps[i].clone(),
                sheet: mons[i].sheet.clone(),
            })
        };

        // Which slot each shown position may belong to: itself, or an unsettled hiding member, when the evidence can sit there.
        let mut targets: Vec<Vec<usize>> = vec![shown.clone()];
        if mixed {
            let mut options: Vec<Vec<usize>> = Vec::with_capacity(shown.len());
            for &p in &shown {
                let mut list = Vec::new();
                for &s in std::iter::once(&p).chain(&unsettled) {
                    let evs = attribute(&own, &[p], &[s]);
                    if work_of(s, &evs[s]).is_ok() {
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
            targets = enumerate(&options, &hiding, limit)
                .ok_or(BeliefError::DisguiseAssignmentsExceeded)?;
        }

        let mut solved: Vec<(Vec<usize>, Solved)> = Vec::new();
        let mut first_error: Option<BeliefError> = None;
        for target in targets {
            let evs = attribute(&own, &shown, &target);
            let attempt = (|| -> Result<Option<Solved>, BeliefError> {
                let mut plans = Vec::with_capacity(evs.len());
                for (i, ev) in evs.iter().enumerate() {
                    plans.push(work_of(i, ev)?);
                }
                let required: BTreeSet<usize> = target.iter().copied().collect();
                solve(&species, &plans, &required, picked, clause, terms)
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
}

/// The sheet entry of a slot must be of the slot's species, of an item and a nature of the format.
fn check_entry(
    species: &Species,
    sheet: &SheetEntry,
    ctx: &Context<'_>,
    vocabulary: &BeliefVocabulary,
) -> Result<(), BeliefError> {
    let named = sheet.species == species.id || species.formes.iter().any(|f| f.id == sheet.species);
    let item = sheet.item.as_ref().is_none_or(|i| ctx.has_item(i));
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
