//! What the Item Clause joint and the marginals read of one slot's evidence work, in whole numbers on one denominator
//! (`slot-plan.ts` of `@areneon/opponent-model`).
//!
//! A slot's formes, items and field shares are fractions. Here each family is put on the least common denominator of its members
//! once, so everything after it is sums and products of integers, and each result is one fraction whose denominator is known.
//! Options that every forme weighs alike (most items and moves of a list with a residual or a floor) are one class and are
//! computed once. A plan is a pure function of the slot's work.

use std::collections::{BTreeMap, HashMap};
use std::hash::Hash;
use std::sync::Arc;

use num_bigint::BigInt;
use num_traits::{One, Zero};

use super::fields::Dist;
use super::item_clause::{ItemColumn, solve_columns};
use super::names::{NO_ITEM, Names};
use super::ratio::{Ratio, integerise};
use super::slot::{BeliefError, FormeWork};

/// How a probability is made from its numerator and its positive denominator: in lowest terms, or as it is. The value is the
/// same; rounding, a comparison and "is it zero" or "is it one" read only the value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Terms {
    Lowest,
    AsMade,
}

impl Terms {
    /// # Errors
    /// The denominator is zero.
    pub fn make(self, num: BigInt, den: &BigInt) -> Result<Ratio, BeliefError> {
        match self {
            Self::Lowest => Ratio::new(num, den.clone()),
            Self::AsMade => Ratio::unreduced(num, den.clone()),
        }
        .ok_or(BeliefError::EmptyDistribution)
    }
}

/// Numbers equal keys by first appearance.
struct Classes<K> {
    seen: HashMap<K, u32>,
    keys: Vec<K>,
}

impl<K: Clone + Eq + Hash> Classes<K> {
    fn new() -> Self {
        Self {
            seen: HashMap::new(),
            keys: Vec::new(),
        }
    }

    fn of(&mut self, key: K) -> u32 {
        if let Some(at) = self.seen.get(&key) {
            return *at;
        }
        // One number per distinct key of a list of at most a few hundred.
        let at = u32::try_from(self.keys.len()).unwrap_or(u32::MAX);
        self.seen.insert(key.clone(), at);
        self.keys.push(key);
        at
    }
}

/// The probabilities of a field's options: the options (numbers of [`Names`], ascending) each with the place of its ratio, which
/// options of equal weight share.
#[derive(Clone, Debug)]
pub struct Shares {
    options: Vec<(u32, u32)>,
    values: Vec<Ratio>,
}

impl Shares {
    /// The options with a positive probability.
    pub fn iter(&self) -> impl Iterator<Item = (u32, &Ratio)> {
        self.options.iter().filter_map(|(option, at)| {
            let p = self.values.get(*at as usize)?;
            (!p.is_zero()).then_some((*option, p))
        })
    }
}

/// One field (abilities, spreads or moves) of a slot over its formes.
pub struct FieldPlan {
    /// The options (numbers of [`Names`], ascending), each with its class.
    options: Vec<(u32, u32)>,
    /// Per class: each forme's integer weight of one of its options, in the order of the work.
    classes: Vec<Vec<BigInt>>,
    /// The denominator of every weight.
    scale: BigInt,
    /// Per class: the share in each forme as the forme's own list has it, in lowest terms.
    shares: Vec<Vec<Ratio>>,
}

impl FieldPlan {
    fn new(formes: usize, lists: Vec<Vec<(u32, Ratio)>>) -> Self {
        let mut rows: BTreeMap<u32, Vec<Ratio>> = BTreeMap::new();
        for (k, list) in lists.into_iter().enumerate() {
            for (id, p) in list {
                rows.entry(id)
                    .or_insert_with(|| vec![Ratio::zero(); formes])[k] = p;
            }
        }
        let flat: Vec<Ratio> = rows.values().flatten().cloned().collect();
        let (scale, weights) = integerise(&flat);
        let mut classes = Classes::new();
        let mut shares = Vec::new();
        let mut options = Vec::with_capacity(rows.len());
        for ((id, row), own) in rows.into_iter().zip(weights.chunks(formes.max(1))) {
            let at = classes.of(own.to_vec());
            if at as usize == shares.len() {
                shares.push(row);
            }
            options.push((id, at));
        }
        Self {
            options,
            classes: classes.keys,
            scale,
            shares,
        }
    }

    /// The field's marginal over the formes: each forme's share times its joint weight, summed, over the normaliser.
    ///
    /// # Errors
    /// The normaliser is zero.
    pub fn marginal(
        &self,
        formes: &[BigInt],
        normaliser: &BigInt,
        terms: Terms,
    ) -> Result<Shares, BeliefError> {
        // A forme that holds all the weight gives its own list.
        let sure = formes.iter().position(|w| w == normaliser);
        let den = normaliser * &self.scale;
        let values = self
            .classes
            .iter()
            .zip(&self.shares)
            .map(|(weights, shares)| match sure {
                Some(k) => Ok(shares[k].clone()),
                None => terms.make(
                    weights
                        .iter()
                        .zip(formes)
                        .fold(BigInt::zero(), |sum, (w, forme)| sum + w * forme),
                    &den,
                ),
            })
            .collect::<Result<_, _>>()?;
        Ok(Shares {
            options: self.options.clone(),
            values,
        })
    }
}

/// The items a slot weighs alike: the slot's integer weight of one of them and each forme's part of it.
struct ItemClass {
    total: BigInt,
    formes: Vec<BigInt>,
}

/// A slot's work as the joint and the marginals read it.
pub struct SlotPlan {
    /// The scale that made the (forme, item) weights integers.
    pub scale: BigInt,
    /// The items with a positive weight (numbers of [`Names`], ascending: "no item" first), each with its class.
    items: Vec<(u32, u32)>,
    classes: Vec<ItemClass>,
    /// The formes: id, Mega or not.
    pub formes: Vec<(String, bool)>,
    pub abilities: FieldPlan,
    pub spreads: FieldPlan,
    pub moves: FieldPlan,
}

/// An id of a prior or vocabulary list has a number; one without is of a list of other records.
fn number(names: &Names, id: &str) -> Result<u32, BeliefError> {
    names.number(id).ok_or(BeliefError::FormatMismatch)
}

fn shares(dist: &Dist<String>, names: &Names) -> Result<Vec<(u32, Ratio)>, BeliefError> {
    dist.options
        .iter()
        .map(|o| {
            let share = Ratio::new(o.weight.clone(), dist.total.clone())
                .ok_or(BeliefError::EmptyDistribution)?;
            Ok((number(names, &o.id)?, share))
        })
        .collect()
}

impl SlotPlan {
    /// The plan of a slot's work.
    ///
    /// # Errors
    /// A forme with an ability or spread list without mass, or work over other records than `names`.
    pub fn new(work: &[FormeWork], names: &Names) -> Result<Self, BeliefError> {
        let formes = work.len();
        let mut raw: Vec<(usize, u32)> = Vec::new();
        let mut weights: Vec<Ratio> = Vec::new();
        for (k, w) in work.iter().enumerate() {
            // The items of a list mostly share a few shares: each product is reduced once.
            let mut made: HashMap<&Ratio, Ratio> = HashMap::new();
            for (item, p) in &w.items {
                let weight = made.entry(p).or_insert_with(|| w.weight.mul(p)).clone();
                if !weight.is_zero() {
                    let item = item.as_ref();
                    raw.push((k, item.map_or(Ok(NO_ITEM), |id| number(names, id))?));
                    weights.push(weight);
                }
            }
        }
        let (scale, weights) = integerise(&weights);
        let mut parts: BTreeMap<u32, Vec<BigInt>> = BTreeMap::new();
        for ((k, item), weight) in raw.into_iter().zip(weights) {
            parts
                .entry(item)
                .or_insert_with(|| vec![BigInt::zero(); formes])[k] = weight;
        }
        let mut classes = Classes::new();
        let items = parts
            .into_iter()
            .map(|(item, part)| (item, classes.of(part)))
            .collect();
        let abilities = work
            .iter()
            .map(|w| shares(&w.abilities, names))
            .collect::<Result<Vec<_>, _>>()?;
        let spreads = work
            .iter()
            .map(|w| shares(&w.spreads, names))
            .collect::<Result<Vec<_>, _>>()?;
        let moves = work
            .iter()
            .map(|w| {
                let list = w.moves.inclusion.iter();
                list.map(|(id, p)| Ok((number(names, id)?, p.clone())))
                    .collect()
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            scale,
            items,
            classes: classes
                .keys
                .into_iter()
                .map(|formes| ItemClass {
                    total: formes.iter().sum(),
                    formes,
                })
                .collect(),
            formes: work.iter().map(|w| (w.id.clone(), w.mega)).collect(),
            abilities: FieldPlan::new(formes, abilities),
            spreads: FieldPlan::new(formes, spreads),
            moves: FieldPlan::new(formes, moves),
        })
    }
}

/// What the Item Clause joint of all slots says of one slot.
pub struct SlotJoint {
    pub items: Shares,
    /// Per forme of the work: its joint weight, over the normaliser.
    pub formes: Vec<BigInt>,
}

/// The joint of all slots.
pub struct Joint {
    pub normaliser: BigInt,
    pub slots: Vec<SlotJoint>,
}

/// The joint of the slots under the Item Clause (`enforce`) or without it, or `None` when no world has weight.
///
/// # Errors
/// More slots than the joint is built for.
pub fn solve_joint(
    plans: &[Arc<SlotPlan>],
    enforce: bool,
    terms: Terms,
) -> Result<Option<Joint>, BeliefError> {
    // The items every slot weighs alike are one column: per slot, the class of its items or none when it cannot hold them.
    let mut held: BTreeMap<u32, Vec<Option<u32>>> = BTreeMap::new();
    for (i, plan) in plans.iter().enumerate() {
        for (item, class) in &plan.items {
            held.entry(*item).or_insert_with(|| vec![None; plans.len()])[i] = Some(*class);
        }
    }
    let bare = held
        .remove(&NO_ITEM)
        .unwrap_or_else(|| vec![None; plans.len()]);
    let mut keys = Classes::new();
    let mut counts: Vec<usize> = Vec::new();
    let mut column_of: HashMap<u32, u32> = HashMap::with_capacity(held.len());
    for (item, classes) in held {
        let at = keys.of(classes);
        if at as usize == counts.len() {
            counts.push(0);
        }
        counts[at as usize] += 1;
        column_of.insert(item, at);
    }
    let total = |i: usize, class: Option<u32>| {
        class.map_or_else(BigInt::zero, |c| plans[i].classes[c as usize].total.clone())
    };
    let columns: Vec<ItemColumn> = keys
        .keys
        .iter()
        .zip(&counts)
        .map(|(classes, count)| ItemColumn {
            weights: (0..plans.len()).map(|i| total(i, classes[i])).collect(),
            count: *count,
        })
        .collect();
    let none: Vec<BigInt> = (0..plans.len()).map(|i| total(i, bare[i])).collect();
    let solved =
        solve_columns(&columns, &none, enforce).map_err(|_| BeliefError::EvidenceHasNoSupport)?;
    let normaliser = solved.normaliser;
    if normaliser.is_zero() {
        return Ok(None);
    }
    let mut slots = Vec::with_capacity(plans.len());
    for (i, plan) in plans.iter().enumerate() {
        // What the other slots leave this one: with an item of each column, and with no item.
        let (rest, rest_none) = (&solved.items[i], &solved.none[i]);
        let mut values = columns
            .iter()
            .zip(rest)
            .map(|(c, r)| terms.make(&c.weights[i] * r, &normaliser))
            .collect::<Result<Vec<Ratio>, _>>()?;
        // The share of "no item" comes after those of the columns.
        let last = u32::try_from(values.len()).unwrap_or(u32::MAX);
        values.push(terms.make(&none[i] * rest_none, &normaliser)?);
        let mut formes = vec![BigInt::zero(); plan.formes.len()];
        let mut add = |class: Option<u32>, times: &BigInt| {
            if let Some(class) = class {
                for (sum, own) in formes.iter_mut().zip(&plan.classes[class as usize].formes) {
                    *sum += own * times;
                }
            }
        };
        add(bare[i], rest_none);
        for ((classes, count), r) in keys.keys.iter().zip(&counts).zip(rest) {
            add(classes[i], &(r * *count));
        }
        let place = |item: &u32| column_of.get(item).copied().unwrap_or(last);
        let options = plan.items.iter().map(|(item, _)| (*item, place(item)));
        let items = Shares {
            options: options.collect(),
            values,
        };
        slots.push(SlotJoint { items, formes });
    }
    Ok(Some(Joint { normaliser, slots }))
}

/// The product of the slots' scales: the joint weight of an assignment is its normaliser over it.
#[must_use]
pub fn joint_scale(plans: &[Arc<SlotPlan>]) -> BigInt {
    plans.iter().fold(BigInt::one(), |all, p| all * &p.scale)
}
