//! One slot's evidence and the forme-and-item weights it leaves (`slotEvidence` of `evidence.ts` and `slotWork` of
//! `belief.ts`), for a channel with no engine-sent sheet, no trapping flags and no damage or speed evidence: the closed
//! regime the native path serves.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_traits::Zero;

use super::fields::{
    Dist, Floor, ability_dist, item_dist, only, spread_dist, uniform_dist, weight_of,
};
use super::moves::{MoveModel, move_model};
use super::prior::{Forme, Species};
use super::ratio::Ratio;
use super::vocab::{BeliefVocabulary, RosterEntry};

/// Why a belief was refused (the codes of `BeliefError`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BeliefError {
    ReaderFlagged,
    FormatMismatch,
    ItemClauseUnsupported,
    TeamSize,
    SpeciesNotInPrior,
    FormeNotInPrior,
    BroughtExceedsPicked,
    EvidenceHasNoSupport,
    EmptyDistribution,
    DisguiseAssignmentsExceeded,
    /// An identity-hiding member is unsettled while a position is shown: the mixture is not served natively yet.
    Mixture,
}

impl BeliefError {
    /// The code `BeliefError.code` carries.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::ReaderFlagged => "reader_flagged",
            Self::FormatMismatch => "format_mismatch",
            Self::ItemClauseUnsupported => "item_clause_unsupported",
            Self::TeamSize => "team_size",
            Self::SpeciesNotInPrior => "species_not_in_prior",
            Self::FormeNotInPrior => "forme_not_in_prior",
            Self::BroughtExceedsPicked => "brought_exceeds_picked",
            Self::EvidenceHasNoSupport => "evidence_has_no_support",
            Self::EmptyDistribution => "empty_distribution",
            Self::DisguiseAssignmentsExceeded => "disguise_assignments_exceeded",
            Self::Mixture => "mixture",
        }
    }
}

/// What the belief reads of one opponent Pokemon (`SlotEvidence`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SlotEvidence {
    /// The forme the Pokemon is shown as, `None` while the preview hides it.
    pub shown: Option<String>,
    /// Known to be in the brought set: it has been in play.
    pub settled: bool,
    /// The item revealed on the Pokemon itself.
    pub item: Option<String>,
    pub ability: Option<String>,
    /// Moves the Pokemon chose, empty while it is transformed.
    pub moves: Vec<String>,
    pub transformed: bool,
    pub mega: bool,
    pub mega_stone: Option<String>,
}

/// What a slot's work reads of the vocabulary and the config.
pub struct Context<'a> {
    pub vocabulary: &'a BeliefVocabulary,
    pub roster: BTreeMap<&'a str, &'a RosterEntry>,
    pub items: BTreeSet<&'a str>,
    /// `BeliefConfig.support_floor_ppm`, 0 when none.
    pub floor: i64,
}

impl<'a> Context<'a> {
    #[must_use]
    pub fn new(vocabulary: &'a BeliefVocabulary, floor: i64) -> Self {
        Self {
            vocabulary,
            roster: vocabulary
                .roster
                .iter()
                .map(|r| (r.id.as_str(), r))
                .collect(),
            items: vocabulary.items.iter().map(String::as_str).collect(),
            floor,
        }
    }

    fn floor_of(&self, denominator: i64) -> Option<Floor> {
        (self.floor != 0).then_some(Floor {
            denominator,
            ppm: self.floor,
        })
    }

    fn entry(&self, id: &str) -> Result<&'a RosterEntry, BeliefError> {
        self.roster
            .get(id)
            .copied()
            .ok_or(BeliefError::FormeNotInPrior)
    }
}

/// A forme of a slot that survived the evidence, before the Item Clause.
#[derive(Clone, Debug)]
pub struct FormeWork {
    pub id: String,
    pub mega: bool,
    /// `w_f / D` times the likelihood of the ability and move evidence: everything but the item.
    pub weight: Ratio,
    pub abilities: Dist<String>,
    pub spreads: Dist<String>,
    pub moves: MoveModel,
    /// `P(item | forme)` with the item evidence, for every item with a positive probability (`None`: no item).
    pub items: BTreeMap<Option<String>, Ratio>,
}

/// A Mega forme of the preview species: a forme the entry makes by a required item and that is not the species itself.
fn is_mega(species: &Species, forme: &Forme, entry: &RosterEntry) -> bool {
    entry.required_item.is_some() && forme.id != species.id
}

/// The formes the shown forme and a Mega Evolution leave possible.
fn consistent_formes<'s>(
    species: &'s Species,
    ev: &SlotEvidence,
    ctx: &Context<'_>,
) -> Result<Vec<&'s Forme>, BeliefError> {
    let mega =
        |f: &Forme| -> Result<bool, BeliefError> { Ok(is_mega(species, f, ctx.entry(&f.id)?)) };
    if ev.mega {
        let mut kept = Vec::new();
        for f in &species.formes {
            let entry = ctx.entry(&f.id)?;
            if mega(f)?
                && ev.shown.as_deref() == Some(f.id.as_str())
                && ev
                    .mega_stone
                    .as_ref()
                    .is_none_or(|s| entry.required_item.as_ref() == Some(s))
            {
                kept.push(f);
            }
        }
        if kept.is_empty() {
            return Err(BeliefError::FormeNotInPrior);
        }
        return Ok(kept);
    }
    // Before the Evolution a stone holder is shown as the preview species.
    let mut kept = Vec::new();
    for f in &species.formes {
        let shown = ev.shown.as_deref();
        if shown.is_none()
            || shown == Some(f.id.as_str())
            || (mega(f)? && shown == Some(species.id.as_str()))
        {
            kept.push(f);
        }
    }
    if kept.is_empty() {
        // A forme the prior has no entry for that is not a Mega adds no forme constraint: the belief stays wider.
        return Ok(species.formes.iter().collect());
    }
    Ok(kept)
}

fn ratio(num: &BigInt, den: &BigInt) -> Result<Ratio, BeliefError> {
    Ratio::new(num.clone(), den.clone()).ok_or(BeliefError::EmptyDistribution)
}

/// What the revealed ability says about a forme's ability list.
#[derive(PartialEq, Eq, Clone, Copy)]
enum Verdict {
    Free,
    Ambiguous,
    Fixed,
    Excluded,
}

/// A forme with the ability list in force and the verdict of the revealed ability.
struct Listed<'f> {
    f: &'f Forme,
    mega: bool,
    dist: Dist<String>,
    verdict: Verdict,
}

/// The forme-and-item weights of one slot, after the ability, item and move evidence.
///
/// `known` is the set of moves the vocabulary knows when an identity-hiding member may sit in the slot (the mixture), else
/// `None`.
///
/// # Errors
/// The evidence leaves no forme with a positive weight, or the prior or vocabulary lacks a forme of the slot.
#[allow(clippy::too_many_lines)]
pub fn slot_work(
    species: &Species,
    ev: &SlotEvidence,
    ctx: &Context<'_>,
    known: Option<&BTreeSet<String>>,
) -> Result<Vec<FormeWork>, BeliefError> {
    let mega_of =
        |f: &Forme| -> Result<bool, BeliefError> { Ok(is_mega(species, f, ctx.entry(&f.id)?)) };
    let formes = consistent_formes(species, ev, ctx)?;
    if formes.is_empty() {
        return Err(BeliefError::EvidenceHasNoSupport);
    }
    let species_entry = ctx.entry(&species.id)?;
    let mut stones: BTreeSet<String> = BTreeSet::new();
    for f in &species.formes {
        if mega_of(f)?
            && let Some(stone) = &ctx.entry(&f.id)?.required_item
        {
            stones.insert(stone.clone());
        }
    }
    let base = species.formes.iter().find(|f| f.id == species.id);
    let base_abilities: Dist<String> = match base {
        None => uniform_dist(&species_entry.abilities),
        Some(b) => ability_dist(
            &b.abilities.entries,
            b.abilities.residual,
            &species_entry.abilities,
            ctx.floor_of(b.abilities.denominator),
        ),
    };
    let pre_abilities: BTreeSet<&str> =
        species_entry.abilities.iter().map(String::as_str).collect();

    // Moves the Pokemon chose: a move no consistent forme can hold (Struggle, a copied move) adds no evidence.
    let pool_of = |id: &str| -> Result<BTreeSet<&str>, BeliefError> {
        Ok(ctx.entry(id)?.moves.iter().map(String::as_str).collect())
    };
    let mut pools: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for f in &formes {
        pools.insert(f.id.as_str(), pool_of(&f.id)?);
    }
    let placeable: Vec<String> = ev
        .moves
        .iter()
        .filter(|m| pools.values().any(|pool| pool.contains(m.as_str())))
        .cloned()
        .collect();
    // Under a possible disguise a real move that no consistent forme can hold belongs to another member.
    if let Some(known) = known
        && ev
            .moves
            .iter()
            .any(|m| !placeable.contains(m) && known.contains(m))
    {
        return Err(BeliefError::EvidenceHasNoSupport);
    }

    // The ability list in force per forme, and what the revealed ability says about each.
    let mut abilities_of = Vec::with_capacity(formes.len());
    for f in &formes {
        let entry = ctx.entry(&f.id)?;
        let mega = is_mega(species, f, entry);
        let evolved = mega && (ev.mega || ev.shown.as_deref() == Some(f.id.as_str()));
        let dist = if mega && !evolved {
            match &f.holder_abilities {
                None => base_abilities.clone(),
                Some(h) => ability_dist(
                    &h.entries,
                    h.residual,
                    &species_entry.abilities,
                    ctx.floor_of(h.denominator),
                ),
            }
        } else {
            ability_dist(
                &f.abilities.entries,
                f.abilities.residual,
                &entry.abilities,
                ctx.floor_of(f.abilities.denominator),
            )
        };
        let verdict = match &ev.ability {
            None => Verdict::Free,
            Some(a) if evolved && pre_abilities.contains(a.as_str()) => Verdict::Ambiguous,
            Some(a) if weight_of(&dist, a) > BigInt::zero() => Verdict::Fixed,
            Some(_) => Verdict::Excluded,
        };
        abilities_of.push(Listed {
            f,
            mega,
            dist,
            verdict,
        });
    }
    let usable =
        ev.ability.is_some() && abilities_of.iter().any(|a| a.verdict != Verdict::Excluded);
    let item_usable = ev
        .item
        .as_ref()
        .is_some_and(|i| ctx.items.contains(i.as_str()));

    let mut work: Vec<FormeWork> = Vec::new();
    for Listed {
        f,
        mega,
        dist,
        verdict,
    } in abilities_of
    {
        let entry = ctx.entry(&f.id)?;
        let pool = pools
            .get(f.id.as_str())
            .ok_or(BeliefError::FormeNotInPrior)?;
        if dist.total.is_zero() {
            continue;
        }
        if placeable.iter().any(|m| !pool.contains(m.as_str())) {
            continue;
        }
        if usable && verdict == Verdict::Excluded {
            continue;
        }
        let pool_list: Vec<String> = pool.iter().map(|m| (*m).to_owned()).collect();
        let Some(found) = move_model(&f.moves, &pool_list, &placeable, None, ctx.floor) else {
            continue;
        };

        // The ability the forme is in the revealed state of: a point mass when the evidence fixes it.
        let claim = if usable && verdict == Verdict::Fixed {
            ev.ability.clone()
        } else {
            None
        };
        let ability_likelihood = match &claim {
            Some(c) => ratio(&weight_of(&dist, c), &dist.total)?,
            None => Ratio::one(),
        };
        let abilities = claim.map_or(dist, only);

        let stone = entry.required_item.clone();
        let full: Dist<Option<String>> = match stone {
            Some(s) => only(Some(s)),
            None => item_dist(
                &f.items.entries,
                f.items.no_item.unwrap_or(0),
                f.items.residual,
                &ctx.vocabulary.items,
                &stones,
                ctx.floor_of(f.items.denominator),
            ),
        };
        if full.total.is_zero() {
            return Err(BeliefError::EmptyDistribution);
        }
        let mut items = BTreeMap::new();
        for o in &full.options {
            if item_usable && o.id != ev.item {
                continue;
            }
            items.insert(o.id.clone(), ratio(&o.weight, &full.total)?);
        }
        if items.is_empty() {
            continue;
        }
        let spreads = spread_dist(
            &f.spreads.entries,
            f.spreads.residual,
            ctx.floor_of(f.spreads.denominator),
        );
        let share = Ratio::new(BigInt::from(f.weight), BigInt::from(species.denominator))
            .ok_or(BeliefError::EmptyDistribution)?;
        let weight = share.mul(&ability_likelihood).mul(&found.likelihood);
        work.push(FormeWork {
            id: f.id.clone(),
            mega,
            weight,
            abilities,
            spreads,
            moves: found.model,
            items,
        });
    }
    if work.is_empty() {
        return Err(BeliefError::EvidenceHasNoSupport);
    }
    Ok(work)
}
