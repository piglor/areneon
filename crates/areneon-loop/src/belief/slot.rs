//! One slot's evidence and the forme-and-item weights it leaves (`slotEvidence` of `evidence.ts` and `slotWork` of
//! `belief.ts`), for a channel with no damage or speed evidence: the own request's trapping flags and the opponent's
//! engine-sent team sheet (the open regime) are optional inputs.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use num_bigint::BigInt;
use num_traits::Zero;

use super::fields::{
    Dist, Floor, ability_dist, item_dist, nature_spreads, only, restrict, spread_dist,
    uniform_dist, weight_of,
};
use super::moves::{MoveFit, MoveModel, move_model};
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
    /// The trapping check answered with another shape than its observation: a defect of the run, never a refused block.
    TrapCheckShape,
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
            Self::TrapCheckShape => "trap_check_shape",
        }
    }
}

/// What the belief reads of one opponent Pokemon (`SlotEvidence`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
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
    /// The level the Pokemon is shown at (the sheet's must agree).
    pub level: Option<i64>,
    /// The gender it is shown with (the sheet's must agree).
    pub gender: Option<String>,
}

/// One Pokemon of the engine-sent team sheet as the belief reads it (`PublicSheetMon`): the team as built.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SheetEntry {
    pub species: String,
    pub item: Option<String>,
    pub ability: String,
    pub moves: Vec<String>,
    pub nature: Option<String>,
    pub gender: Option<String>,
    pub level: i64,
}

/// Where a vocabulary's roster entries are, and its items: what is looked up by id.
#[derive(Clone, Debug)]
pub struct Index {
    roster: BTreeMap<String, usize>,
    items: BTreeSet<String>,
}

impl Index {
    #[must_use]
    pub fn new(vocabulary: &BeliefVocabulary) -> Self {
        let roster = vocabulary.roster.iter().enumerate();
        Self {
            roster: roster.map(|(at, r)| (r.id.clone(), at)).collect(),
            items: vocabulary.items.iter().cloned().collect(),
        }
    }
}

/// What a slot's work reads of the vocabulary and the config.
#[derive(Clone, Copy)]
pub struct Context<'a> {
    pub vocabulary: &'a BeliefVocabulary,
    /// The index of `vocabulary`.
    pub index: &'a Index,
    /// `BeliefConfig.support_floor_ppm`, 0 when none.
    pub floor: i64,
}

impl<'a> Context<'a> {
    fn floor_of(&self, denominator: i64) -> Option<Floor> {
        (self.floor != 0).then_some(Floor {
            denominator,
            ppm: self.floor,
        })
    }

    /// The roster entry of a species or forme, if the vocabulary has one.
    #[must_use]
    pub fn roster(&self, id: &str) -> Option<&'a RosterEntry> {
        let at = self.index.roster.get(id)?;
        self.vocabulary.roster.get(*at)
    }

    /// Whether the format has the item.
    #[must_use]
    pub fn has_item(&self, id: &str) -> bool {
        self.index.items.contains(id)
    }

    fn entry(&self, id: &str) -> Result<&'a RosterEntry, BeliefError> {
        self.roster(id).ok_or(BeliefError::FormeNotInPrior)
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
    // Before the Evolution a stone holder is shown as the preview species, and a hidden forme as the species the engine announces
    // it as.
    let mut kept = Vec::new();
    for f in &species.formes {
        let shown = ev.shown.as_deref();
        if shown.is_none()
            || shown == Some(f.id.as_str())
            || ctx.vocabulary.shown_species.get(&f.id).map(String::as_str) == shown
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

/// The formes the engine-sent sheet leaves possible. The sheet is the team as built: a Pokemon that holds the stone of one of the
/// species' Mega formes is that Mega forme before the Evolution (the sheet shows the preview species with the stone), any other
/// item means a forme that is not a Mega (the one the sheet names, else the preview species' own).
fn sheet_formes<'s>(
    species: &Species,
    formes: &[&'s Forme],
    sheet: &SheetEntry,
    ctx: &Context<'_>,
) -> Result<Vec<&'s Forme>, BeliefError> {
    let mut holders = Vec::new();
    let mut plain = Vec::new();
    for &f in formes {
        let entry = ctx.entry(&f.id)?;
        if is_mega(species, f, entry) {
            if entry.required_item.is_some() && entry.required_item == sheet.item {
                holders.push(f);
            }
        } else {
            plain.push(f);
        }
    }
    if !holders.is_empty() {
        return Ok(holders);
    }
    let named: Vec<&Forme> = plain
        .iter()
        .copied()
        .filter(|f| f.id == sheet.species)
        .collect();
    if !named.is_empty() {
        return Ok(named);
    }
    Ok(plain.into_iter().filter(|f| f.id == species.id).collect())
}

/// The reveals of the battle must agree with the sheet: a consumed item is no reveal. An ability that differs from the sheet's is no
/// reveal either (see [`changed_ability`]).
fn check_sheet(
    ev: &SlotEvidence,
    sheet: &SheetEntry,
    known: Option<&BTreeSet<String>>,
    placeable: &[String],
) -> Result<(), BeliefError> {
    let disagrees = ev
        .item
        .as_ref()
        .is_some_and(|i| Some(i) != sheet.item.as_ref())
        || ev
            .mega_stone
            .as_ref()
            .is_some_and(|s| Some(s) != sheet.item.as_ref())
        || matches!((&ev.gender, &sheet.gender), (Some(a), Some(b)) if a != b)
        || ev.level.is_some_and(|l| l != sheet.level)
        || ev.moves.iter().any(|m| {
            !sheet.moves.contains(m)
                && (placeable.contains(m) || known.is_some_and(|k| k.contains(m)))
        });
    if disagrees {
        Err(BeliefError::EvidenceHasNoSupport)
    } else {
        Ok(())
    }
}

/// Whether the ability the Pokemon shows is another than the one the sheet says it was built with, before any Mega Evolution: an
/// effect of the battle changed it, which is no contradiction and no evidence of the set (the built ability stays the sheet's).
fn changed_ability(ev: &SlotEvidence, sheet: Option<&SheetEntry>, evolved: bool) -> bool {
    sheet.is_some_and(|s| !evolved && ev.ability.as_ref().is_some_and(|a| *a != s.ability))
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
    /// The share of the listed abilities' mass the own request's trapping flags leave.
    share: Ratio,
    /// The ability the engine-sent sheet says the forme was built with (not yet Evolved), else `None`.
    built: Option<String>,
}

/// The forme-and-item weights of one slot, after the ability, item and move evidence.
///
/// `known` is the set of moves the vocabulary knows when an identity-hiding member may sit in the slot (the mixture), else
/// `None`. `trap` is the abilities the own request's trapping flags exclude for the slot (`None` when none): they get weight 0
/// and a forme's weight is scaled by the share left. `sheet` is the slot's entry of the engine-sent team sheet (the open
/// regime): the item, ability, nature and exact move set are then facts.
///
/// # Errors
/// The evidence leaves no forme with a positive weight, or the prior or vocabulary lacks a forme of the slot.
#[allow(clippy::too_many_lines)]
pub fn slot_work(
    species: &Species,
    ev: &SlotEvidence,
    ctx: &Context<'_>,
    known: Option<&BTreeSet<String>>,
    trap: Option<&BTreeSet<String>>,
    sheet: Option<&SheetEntry>,
) -> Result<Vec<FormeWork>, BeliefError> {
    let mega_of =
        |f: &Forme| -> Result<bool, BeliefError> { Ok(is_mega(species, f, ctx.entry(&f.id)?)) };
    // An ability that differs from the sheet's is the battle's change, not the set's: it is no evidence and the own request's
    // trapping flags (which read the ability in force) say nothing of the built one.
    let mut evolved_now = ev.mega;
    if !evolved_now && let Some(shown) = &ev.shown {
        for f in &species.formes {
            if f.id == *shown && mega_of(f)? {
                evolved_now = true;
            }
        }
    }
    let changed = changed_ability(ev, sheet, evolved_now);
    let changed_ev;
    let (ev, trap) = if changed {
        changed_ev = SlotEvidence {
            ability: None,
            ..ev.clone()
        };
        (&changed_ev, None)
    } else {
        (ev, trap)
    };
    let mut formes = consistent_formes(species, ev, ctx)?;
    if let Some(sheet) = sheet {
        formes = sheet_formes(species, &formes, sheet, ctx)?;
    }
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
    if let Some(sheet) = sheet {
        check_sheet(ev, sheet, known, &placeable)?;
    }
    // Under a possible disguise a real move that no consistent forme can hold belongs to another member.
    if let Some(known) = known
        && ev
            .moves
            .iter()
            .any(|m| !placeable.contains(m) && known.contains(m))
    {
        return Err(BeliefError::EvidenceHasNoSupport);
    }

    // An ability the Pokemon showed itself that the own request's flags rule out: the flags and the reveal cannot both hold.
    if let (Some(trap), Some(shown)) = (trap, &ev.ability)
        && trap.contains(shown)
    {
        return Err(BeliefError::EvidenceHasNoSupport);
    }

    // The ability list in force per forme, and what the revealed ability says about each.
    let mut abilities_of = Vec::with_capacity(formes.len());
    for f in &formes {
        let entry = ctx.entry(&f.id)?;
        let mega = is_mega(species, f, entry);
        let evolved = mega && (ev.mega || ev.shown.as_deref() == Some(f.id.as_str()));
        let listed = if mega && !evolved {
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
        // The own request's trapping flags: abilities the engine says the shown foe cannot hold get weight 0.
        let (dist, share) = match trap {
            None => (listed, Ratio::one()),
            Some(excluded) => {
                let kept = restrict(&listed, excluded);
                let share = if kept.total == listed.total {
                    Ratio::one()
                } else {
                    ratio(&kept.total, &listed.total)?
                };
                (kept, share)
            }
        };
        let verdict = match &ev.ability {
            None => Verdict::Free,
            Some(a) if evolved && pre_abilities.contains(a.as_str()) => Verdict::Ambiguous,
            Some(a) if weight_of(&dist, a) > BigInt::zero() => Verdict::Fixed,
            Some(_) => Verdict::Excluded,
        };
        // The sheet's ability is the one the Pokemon was built with: before the Evolution it is the (holder) list's, a hard fact.
        let built = match sheet {
            Some(s) if !evolved => Some(s.ability.clone()),
            _ => None,
        };
        abilities_of.push(Listed {
            f,
            mega,
            dist,
            verdict,
            share,
            built,
        });
    }
    let usable =
        ev.ability.is_some() && abilities_of.iter().any(|a| a.verdict != Verdict::Excluded);
    let item_usable = ev.item.as_ref().is_some_and(|i| ctx.has_item(i));

    // With a sheet the move set is known; the count's prior is a factor of each forme's weight. When any forme's prior is silent on
    // the sheet's count that factor is not comparable between formes (a silent one would outweigh the others), so it is left out
    // of all of them.
    let mut exact: Option<BTreeMap<&str, MoveFit>> = None;
    if let Some(sheet) = sheet {
        let size = sheet.moves.iter().collect::<BTreeSet<_>>().len();
        let mut found = BTreeMap::new();
        for a in &abilities_of {
            let pool = pools
                .get(a.f.id.as_str())
                .ok_or(BeliefError::FormeNotInPrior)?;
            if sheet.moves.iter().all(|m| pool.contains(m.as_str())) {
                let pool_list: Vec<String> = pool.iter().map(|m| (*m).to_owned()).collect();
                if let Some(fit) =
                    move_model(&a.f.moves, &pool_list, &sheet.moves, Some(size), ctx.floor)
                {
                    found.insert(a.f.id.as_str(), fit);
                }
            }
        }
        exact = Some(found);
    }
    let uniform_count = exact
        .as_ref()
        .is_some_and(|found| found.values().any(|fit| !fit.count_listed));

    let mut work: Vec<FormeWork> = Vec::new();
    for Listed {
        f,
        mega,
        dist,
        verdict,
        share: trapped_share,
        built,
    } in abilities_of
    {
        let entry = ctx.entry(&f.id)?;
        let pool = pools
            .get(f.id.as_str())
            .ok_or(BeliefError::FormeNotInPrior)?;
        if dist.total.is_zero() {
            continue;
        }
        let moves_fit = match sheet {
            Some(sheet) => sheet.moves.iter().all(|m| pool.contains(m.as_str())),
            None => placeable.iter().all(|m| pool.contains(m.as_str())),
        };
        if !moves_fit {
            continue;
        }
        let skipped = match &built {
            Some(b) => weight_of(&dist, b).is_zero(),
            None => usable && verdict == Verdict::Excluded,
        };
        if skipped {
            continue;
        }
        // The sheet lists exactly the set's moves; otherwise the revealed ones are in it.
        let found = if let Some(found) = &exact {
            found.get(f.id.as_str()).cloned()
        } else {
            let pool_list: Vec<String> = pool.iter().map(|m| (*m).to_owned()).collect();
            move_model(&f.moves, &pool_list, &placeable, None, ctx.floor)
        };
        let Some(found) = found else {
            continue;
        };
        let likelihood = if uniform_count {
            found
                .likelihood
                .div(&found.count_mass)
                .ok_or(BeliefError::EmptyDistribution)?
        } else {
            found.likelihood.clone()
        };

        // The ability the forme is in the revealed (or built) state of: a point mass when the evidence fixes it.
        let claim = built.clone().or_else(|| {
            if usable && verdict == Verdict::Fixed {
                ev.ability.clone()
            } else {
                None
            }
        });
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
        let mut shares: HashMap<&BigInt, Ratio> = HashMap::new();
        for o in &full.options {
            let skip = match sheet {
                Some(sheet) => o.id != sheet.item,
                None => item_usable && o.id != ev.item,
            };
            if skip {
                continue;
            }
            // The options of a list mostly share a few weights.
            let share = match shares.get(&o.weight) {
                Some(share) => share.clone(),
                None => ratio(&o.weight, &full.total)?,
            };
            shares.insert(&o.weight, share.clone());
            items.insert(o.id.clone(), share);
        }
        if items.is_empty() {
            continue;
        }
        // The sheet's nature is a hard fact (the engine sends the nature, not the Stat Points): the named spreads of the other
        // natures go, and the forme's weight carries the share left.
        let listed = spread_dist(
            &f.spreads.entries,
            f.spreads.residual,
            ctx.floor_of(f.spreads.denominator),
        );
        let (spreads, nature_share) = match sheet.and_then(|s| s.nature.as_deref()) {
            None => (listed, Ratio::one()),
            Some(nature) => {
                let (dist, share) = nature_spreads(
                    &listed,
                    nature,
                    ctx.vocabulary.natures.as_ref().map_or(1, Vec::len),
                );
                if dist.total.is_zero() {
                    continue;
                }
                (dist, share)
            }
        };
        let share = Ratio::new(BigInt::from(f.weight), BigInt::from(species.denominator))
            .ok_or(BeliefError::EmptyDistribution)?;
        let weight = share
            .mul(&ability_likelihood)
            .mul(&trapped_share)
            .mul(&likelihood)
            .mul(&nature_share);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::belief::prior::{IdList, MoveList, SpreadList, Weighted};

    fn context<'a>(vocabulary: &'a BeliefVocabulary, index: &'a Index) -> Context<'a> {
        Context {
            vocabulary,
            index,
            floor: 0,
        }
    }

    fn weighted(id: &str, weight: i64) -> Weighted {
        Weighted {
            id: id.to_owned(),
            weight,
        }
    }

    fn forme(id: &str, items: IdList) -> Forme {
        Forme {
            id: id.to_owned(),
            weight: 1,
            abilities: IdList {
                denominator: 1,
                entries: vec![weighted("a1", 1)],
                no_item: None,
                residual: 1,
                unmapped: 0,
            },
            holder_abilities: None,
            items,
            spreads: SpreadList {
                denominator: 1,
                entries: vec![],
                residual: 1,
                unmapped: 0,
            },
            moves: MoveList {
                denominator: 1,
                slots: 4,
                entries: ["m1", "m2", "m3", "m4"]
                    .iter()
                    .map(|m| weighted(m, 1))
                    .collect(),
                empty_slots: 0,
                residual: 0,
                unmapped: 0,
            },
        }
    }

    fn items(entries: &[(&str, i64)], none: i64) -> IdList {
        IdList {
            denominator: 1,
            entries: entries.iter().map(|(i, w)| weighted(i, *w)).collect(),
            no_item: Some(none),
            residual: 0,
            unmapped: 0,
        }
    }

    fn species() -> Species {
        Species {
            id: "alpha".to_owned(),
            denominator: 2,
            formes: vec![
                forme("alpha", items(&[("x1", 1), ("x2", 1)], 0)),
                forme("alphamega", items(&[], 0)),
            ],
        }
    }

    fn vocabulary() -> BeliefVocabulary {
        let entry = |id: &str, abilities: &[&str], stone: Option<&str>| RosterEntry {
            id: id.to_owned(),
            abilities: abilities.iter().map(|a| (*a).to_owned()).collect(),
            moves: ["m1", "m2", "m3", "m4"].map(str::to_owned).to_vec(),
            required_item: stone.map(str::to_owned),
        };
        BeliefVocabulary {
            format_id: "f".to_owned(),
            engine_data_hash: String::new(),
            vocabulary_hash: String::new(),
            adjust_level: 50,
            min_team_size: 6,
            max_team_size: 6,
            picked_team_size: 4,
            item_clause: Some(1),
            items: ["alphite", "x1", "x2"].map(str::to_owned).to_vec(),
            natures: None,
            roster: vec![
                entry("alpha", &["a1", "a2"], None),
                entry("alphamega", &["am"], Some("alphite")),
            ],
            shown_species: BTreeMap::new(),
        }
    }

    fn work(ev: &SlotEvidence) -> Result<Vec<FormeWork>, BeliefError> {
        let vocabulary = vocabulary();
        slot_work(
            &species(),
            ev,
            &context(&vocabulary, &Index::new(&vocabulary)),
            None,
            None,
            None,
        )
    }

    fn seen(shown: &str) -> SlotEvidence {
        SlotEvidence {
            shown: Some(shown.to_owned()),
            settled: true,
            ..SlotEvidence::default()
        }
    }

    #[test]
    fn a_mega_evolution_needs_a_mega_forme_with_that_stone() {
        let mega = |shown: &str, stone: Option<&str>| SlotEvidence {
            mega: true,
            mega_stone: stone.map(str::to_owned),
            ..seen(shown)
        };
        // Shown as the species itself: no Mega forme explains it.
        assert_eq!(
            work(&mega("alpha", None)).unwrap_err(),
            BeliefError::FormeNotInPrior
        );
        // The wrong stone.
        assert_eq!(
            work(&mega("alphamega", Some("x1"))).unwrap_err(),
            BeliefError::FormeNotInPrior
        );
        let kept = work(&mega("alphamega", Some("alphite"))).unwrap();
        assert_eq!(kept.len(), 1);
        assert!(kept[0].mega);
        // An unknown stone (the line did not name it) keeps the Mega forme.
        assert_eq!(work(&mega("alphamega", None)).unwrap().len(), 1);
    }

    #[test]
    fn a_forme_the_prior_does_not_list_keeps_every_forme() {
        let kept = work(&seen("zzz")).unwrap();
        assert_eq!(kept.len(), 2);
        // Before the Evolution a stone holder is shown as the species: both formes stay.
        assert_eq!(work(&seen("alpha")).unwrap().len(), 2);
        assert_eq!(work(&seen("alphamega")).unwrap().len(), 1);
    }

    #[test]
    fn a_vocabulary_without_a_forme_of_the_prior_is_refused() {
        let mut vocabulary = vocabulary();
        vocabulary.roster.pop();
        let result = slot_work(
            &species(),
            &SlotEvidence::default(),
            &context(&vocabulary, &Index::new(&vocabulary)),
            None,
            None,
            None,
        );
        assert_eq!(result.unwrap_err(), BeliefError::FormeNotInPrior);
    }

    #[test]
    fn a_real_move_no_forme_can_hold_is_evidence_against_the_slot_under_a_disguise() {
        let vocabulary = vocabulary();
        let index = Index::new(&vocabulary);
        let ctx = context(&vocabulary, &index);
        let ev = SlotEvidence {
            moves: vec!["m1".to_owned(), "elsewhere".to_owned()],
            ..seen("alpha")
        };
        // Without a possible disguise the move adds nothing (Struggle, a copied move).
        assert!(slot_work(&species(), &ev, &ctx, None, None, None).is_ok());
        let known: BTreeSet<String> = ["m1", "elsewhere"].map(str::to_owned).into();
        assert_eq!(
            slot_work(&species(), &ev, &ctx, Some(&known), None, None).unwrap_err(),
            BeliefError::EvidenceHasNoSupport
        );
        let known: BTreeSet<String> = ["m1"].map(str::to_owned).into();
        assert!(slot_work(&species(), &ev, &ctx, Some(&known), None, None).is_ok());
    }

    #[test]
    fn an_item_list_with_no_mass_is_an_empty_distribution() {
        let vocabulary = BeliefVocabulary {
            items: vec![],
            ..vocabulary()
        };
        let lone = Species {
            id: "alpha".to_owned(),
            denominator: 1,
            formes: vec![forme("alpha", items(&[], 0))],
        };
        let result = slot_work(
            &lone,
            &SlotEvidence::default(),
            &context(&vocabulary, &Index::new(&vocabulary)),
            None,
            None,
            None,
        );
        assert_eq!(result.unwrap_err(), BeliefError::EmptyDistribution);
    }

    #[test]
    fn a_revealed_item_keeps_only_that_item_and_an_unknown_one_none() {
        let keys = |ev: &SlotEvidence| -> Vec<Option<String>> {
            work(ev).unwrap()[0].items.keys().cloned().collect()
        };
        let with = |item: &str| SlotEvidence {
            item: Some(item.to_owned()),
            ..seen("alpha")
        };
        assert_eq!(keys(&with("x1")), [Some("x1".to_owned())]);
        // An item outside the vocabulary is no evidence.
        assert_eq!(
            keys(&with("nothing")),
            [Some("x1".to_owned()), Some("x2".to_owned())]
        );
        // A stone only the Mega forme can hold: the species' own forme is left out.
        let stone = work(&with("alphite")).unwrap();
        assert_eq!(stone.len(), 1);
        assert!(stone[0].mega);
        // An item no consistent forme can hold leaves the slot with no support.
        let lone = SlotEvidence {
            item: Some("x1".to_owned()),
            ..seen("alphamega")
        };
        assert_eq!(work(&lone).unwrap_err(), BeliefError::EvidenceHasNoSupport);
    }

    #[test]
    fn a_revealed_ability_fixes_excludes_or_stays_ambiguous() {
        let with = |shown: &str, ability: &str| SlotEvidence {
            ability: Some(ability.to_owned()),
            ..seen(shown)
        };
        let fixed = work(&with("alpha", "a1")).unwrap();
        assert!(fixed.iter().all(|w| w.abilities.options.len() == 1));
        // No forme lists it: the reveal is skipped and the lists stay.
        let skipped = work(&with("alpha", "unlisted")).unwrap();
        assert!(skipped.iter().any(|w| w.abilities.options.len() > 1));
        // An evolved Mega with an ability of the species' own list: ambiguous, not excluded.
        let mega = SlotEvidence {
            mega: true,
            mega_stone: Some("alphite".to_owned()),
            ..with("alphamega", "a1")
        };
        assert_eq!(work(&mega).unwrap().len(), 1);
    }

    #[test]
    fn the_codes_are_the_belief_errors() {
        use BeliefError::{
            BroughtExceedsPicked, DisguiseAssignmentsExceeded, EmptyDistribution,
            EvidenceHasNoSupport, FormatMismatch, FormeNotInPrior, ItemClauseUnsupported,
            ReaderFlagged, SpeciesNotInPrior, TeamSize, TrapCheckShape,
        };
        let codes: Vec<&str> = [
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
            TrapCheckShape,
        ]
        .iter()
        .map(|e| e.code())
        .collect();
        assert_eq!(codes.len(), 11);
        assert!(!codes.contains(&"mixture"));
    }

    fn trapped(ev: &SlotEvidence, excluded: &[&str]) -> Result<Vec<FormeWork>, BeliefError> {
        let vocabulary = vocabulary();
        let excluded: BTreeSet<String> = excluded.iter().map(|a| (*a).to_owned()).collect();
        slot_work(
            &species(),
            ev,
            &context(&vocabulary, &Index::new(&vocabulary)),
            None,
            Some(&excluded),
            None,
        )
    }

    #[test]
    fn a_trapping_exclusion_zeroes_the_ability_and_scales_the_forme_by_the_share_left() {
        let plain = work(&seen("alpha")).unwrap();
        let cut = trapped(&seen("alpha"), &["a2"]).unwrap();
        assert_eq!(plain.len(), cut.len());
        for (before, after) in plain.iter().zip(&cut) {
            assert_eq!(after.id, before.id);
            let left = weight_of(&after.abilities, &"a1".to_owned());
            assert!(after.abilities.options.iter().all(|o| o.id != "a2"));
            let share = Ratio::new(left, before.abilities.total.clone()).unwrap();
            assert_eq!(after.weight, before.weight.mul(&share));
        }
        // An exclusion that names no listed ability changes nothing.
        let same = trapped(&seen("alpha"), &["elsewhere"]).unwrap();
        assert_eq!(
            same.iter().map(|w| &w.weight).collect::<Vec<_>>(),
            plain.iter().map(|w| &w.weight).collect::<Vec<_>>()
        );
    }

    #[test]
    fn every_ability_of_every_forme_excluded_leaves_no_support() {
        assert_eq!(
            trapped(&seen("alpha"), &["a1", "a2"]).unwrap_err(),
            BeliefError::EvidenceHasNoSupport
        );
        // An evolved Mega lists its own ability: the species' exclusion does not reach it.
        let mega = SlotEvidence {
            mega: true,
            mega_stone: Some("alphite".to_owned()),
            ..seen("alphamega")
        };
        assert_eq!(trapped(&mega, &["a1", "a2"]).unwrap().len(), 1);
    }

    #[test]
    fn a_revealed_ability_the_flags_exclude_contradicts_them_and_one_they_leave_stays_fixed() {
        let with = |ability: &str| SlotEvidence {
            ability: Some(ability.to_owned()),
            ..seen("alpha")
        };
        assert_eq!(
            trapped(&with("a2"), &["a2"]).unwrap_err(),
            BeliefError::EvidenceHasNoSupport
        );
        let fixed = trapped(&with("a1"), &["a2"]).unwrap();
        assert!(fixed.iter().all(|w| w.abilities.options.len() == 1));
    }
}
