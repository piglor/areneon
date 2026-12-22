//! What the Item Clause joint and the marginals read of one slot's evidence work, in whole numbers on one denominator
//! (`slot-plan.ts` of `@areneon/opponent-model`).
//!
//! A slot's formes, items and field shares are fractions. Here each family is put on the least common denominator of its members
//! once, so everything after it is sums and products of integers, and each result is one fraction whose denominator is known.
//! Options that every forme weighs alike (most items and moves of a list with a residual or a floor) are one class and are
//! computed once. A plan is a pure function of the slot's work.

use std::collections::{BTreeMap, HashMap};
use std::hash::Hash;

use num_bigint::BigInt;
use num_traits::{One, Zero};

use super::fields::Dist;
use super::item_clause::{ItemColumn, solve_columns};
use super::ratio::{Ratio, integerise};
use super::slot::{BeliefError, FormeWork};
use super::solve::Marginal;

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
    seen: HashMap<K, usize>,
    keys: Vec<K>,
}

impl<K: Clone + Eq + Hash> Classes<K> {
    fn new() -> Self {
        Self {
            seen: HashMap::new(),
            keys: Vec::new(),
        }
    }

    fn of(&mut self, key: K) -> usize {
        if let Some(at) = self.seen.get(&key) {
            return *at;
        }
        self.seen.insert(key.clone(), self.keys.len());
        self.keys.push(key);
        self.keys.len() - 1
    }
}

/// One field (abilities, spreads or moves) of a slot over its formes.
pub struct FieldPlan {
    /// The options, sorted by id, each with its class.
    options: Vec<(String, usize)>,
    /// Per class: each forme's integer weight of one of its options, in the order of the work.
    classes: Vec<Vec<BigInt>>,
    /// The denominator of every weight.
    scale: BigInt,
    /// Per class: the share in each forme as the forme's own list has it, in lowest terms.
    shares: Vec<Vec<Ratio>>,
}

impl FieldPlan {
    fn new<'a>(formes: usize, lists: impl Iterator<Item = Vec<(&'a str, Ratio)>>) -> Self {
        let mut rows: BTreeMap<&str, Vec<Ratio>> = BTreeMap::new();
        for (k, list) in lists.enumerate() {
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
            if at == shares.len() {
                shares.push(row);
            }
            options.push((id.to_owned(), at));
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
    ) -> Result<Marginal<String>, BeliefError> {
        // A forme that holds all the weight gives its own list.
        let sure = formes.iter().position(|w| w == normaliser);
        let den = normaliser * &self.scale;
        let found = self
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
            .collect::<Result<Vec<Ratio>, _>>()?;
        Ok(self
            .options
            .iter()
            .filter(|(_, at)| !found[*at].is_zero())
            .map(|(id, at)| (id.clone(), found[*at].clone()))
            .collect())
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
    /// The items with a positive weight ("no item" first, then by id), each with its class.
    items: Vec<(Option<String>, usize)>,
    classes: Vec<ItemClass>,
    formes: usize,
    pub abilities: FieldPlan,
    pub spreads: FieldPlan,
    pub moves: FieldPlan,
}

fn shares(dist: &Dist<String>) -> Result<Vec<(&str, Ratio)>, BeliefError> {
    dist.options
        .iter()
        .map(|o| {
            let share = Ratio::new(o.weight.clone(), dist.total.clone())
                .ok_or(BeliefError::EmptyDistribution)?;
            Ok((o.id.as_str(), share))
        })
        .collect()
}

impl SlotPlan {
    /// The plan of a slot's work.
    ///
    /// # Errors
    /// A forme with an ability or spread list without mass.
    pub fn new(work: &[FormeWork]) -> Result<Self, BeliefError> {
        let formes = work.len();
        let mut raw: Vec<(usize, &Option<String>)> = Vec::new();
        let mut weights: Vec<Ratio> = Vec::new();
        for (k, w) in work.iter().enumerate() {
            // The items of a list with a residual have one share between them: their product is reduced once.
            let mut last: Option<(&Ratio, Ratio)> = None;
            for (item, p) in &w.items {
                let weight = match &last {
                    Some((share, weight)) if *share == p => weight.clone(),
                    _ => w.weight.mul(p),
                };
                last = Some((p, weight.clone()));
                if !weight.is_zero() {
                    raw.push((k, item));
                    weights.push(weight);
                }
            }
        }
        let (scale, weights) = integerise(&weights);
        let mut parts: BTreeMap<&Option<String>, Vec<BigInt>> = BTreeMap::new();
        for ((k, item), weight) in raw.into_iter().zip(weights) {
            parts
                .entry(item)
                .or_insert_with(|| vec![BigInt::zero(); formes])[k] = weight;
        }
        let mut classes = Classes::new();
        let items = parts
            .into_iter()
            .map(|(item, part)| (item.clone(), classes.of(part)))
            .collect();
        let abilities = work
            .iter()
            .map(|w| shares(&w.abilities))
            .collect::<Result<Vec<_>, _>>()?;
        let spreads = work
            .iter()
            .map(|w| shares(&w.spreads))
            .collect::<Result<Vec<_>, _>>()?;
        let moves = work.iter().map(|w| {
            let list = w.moves.inclusion.iter();
            list.map(|(id, p)| (id.as_str(), p.clone())).collect()
        });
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
            formes,
            abilities: FieldPlan::new(formes, abilities.into_iter()),
            spreads: FieldPlan::new(formes, spreads.into_iter()),
            moves: FieldPlan::new(formes, moves),
        })
    }
}

/// What the Item Clause joint of all slots says of one slot.
pub struct SlotJoint {
    pub items: Marginal<Option<String>>,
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
    plans: &[SlotPlan],
    enforce: bool,
    terms: Terms,
) -> Result<Option<Joint>, BeliefError> {
    // The items every slot weighs alike are one column: per slot, the class of its items or none when it cannot hold them.
    let mut held: BTreeMap<&str, Vec<Option<usize>>> = BTreeMap::new();
    let mut bare: Vec<Option<usize>> = vec![None; plans.len()];
    for (i, plan) in plans.iter().enumerate() {
        for (item, class) in &plan.items {
            match item {
                None => bare[i] = Some(*class),
                Some(id) => {
                    held.entry(id).or_insert_with(|| vec![None; plans.len()])[i] = Some(*class);
                }
            }
        }
    }
    let mut keys = Classes::new();
    let mut counts: Vec<usize> = Vec::new();
    let mut column_of: HashMap<&str, usize> = HashMap::with_capacity(held.len());
    for (id, classes) in held {
        let at = keys.of(classes);
        if at == counts.len() {
            counts.push(0);
        }
        counts[at] += 1;
        column_of.insert(id, at);
    }
    let total = |i: usize, class: Option<usize>| {
        class.map_or_else(BigInt::zero, |c| plans[i].classes[c].total.clone())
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
        let shares = columns
            .iter()
            .zip(rest)
            .map(|(c, r)| terms.make(&c.weights[i] * r, &normaliser))
            .collect::<Result<Vec<Ratio>, _>>()?;
        let none_share = terms.make(&none[i] * rest_none, &normaliser)?;
        let mut formes = vec![BigInt::zero(); plan.formes];
        let mut add = |class: Option<usize>, times: &BigInt| {
            if let Some(class) = class {
                for (sum, own) in formes.iter_mut().zip(&plan.classes[class].formes) {
                    *sum += own * times;
                }
            }
        };
        add(bare[i], rest_none);
        for ((classes, count), r) in keys.keys.iter().zip(&counts).zip(rest) {
            add(classes[i], &(r * *count));
        }
        let mut items = Vec::with_capacity(plan.items.len());
        for (item, _) in &plan.items {
            let p = match item {
                None => &none_share,
                Some(id) => &shares[column_of[id.as_str()]],
            };
            if !p.is_zero() {
                items.push((item.clone(), p.clone()));
            }
        }
        slots.push(SlotJoint { items, formes });
    }
    Ok(Some(Joint { normaliser, slots }))
}

/// The product of the slots' scales: the joint weight of an assignment is its normaliser over it.
#[must_use]
pub fn joint_scale(plans: &[SlotPlan]) -> BigInt {
    plans.iter().fold(BigInt::one(), |all, p| all * &p.scale)
}
