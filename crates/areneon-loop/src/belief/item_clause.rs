//! The Item Clause joint (`item-clause.ts`): the slots couple only through the rule that no two of them hold the same item,
//! and "no item" is exempt. With integer weights `a[i][x]` for slot `i` holding item `x`, the joint weight of an assignment
//! is the product of the `a[i][x_i]` over assignments in which no item appears twice. The joint is summed by inclusion and
//! exclusion over the ways to group the slots, with the items that every slot weighs alike as one column ([`solve_columns`]);
//! [`clause_tables`] is the DP over the items one by one that the sampler of the bridge draws from, and what the tests hold the
//! sums to.

// The DP and the Poisson design are written in the papers' notation (`e`, `w`, `m`, `k`).
#![allow(clippy::many_single_char_names)]

use std::collections::HashMap;

use num_bigint::BigInt;
use num_traits::{One, Zero};

/// The most slots the subset DP is built for (2^N states); the format has six.
pub const MAX_CLAUSE_SLOTS: usize = 10;

/// The weights of the joint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClauseWeights {
    /// `items[i][j]`: the weight of slot `i` holding item `j` (the items in one fixed order for every slot).
    pub items: Vec<Vec<BigInt>>,
    /// `none[i]`: the weight of slot `i` holding no item.
    pub none: Vec<BigInt>,
}

/// The joint's solution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClauseResult {
    /// The sum of the joint weights of all allowed assignments.
    pub normaliser: BigInt,
    /// `items[i][j]`: the joint weight of the assignments in which slot `i` holds item `j`.
    pub items: Vec<Vec<BigInt>>,
    /// `none[i]`: the same for slot `i` holding no item.
    pub none: Vec<BigInt>,
}

/// More slots than the DP is built for, or weights that do not agree in shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClauseError;

/// Slot `i`'s weight of item `j`.
fn at(w: &ClauseWeights, i: usize, j: usize) -> Result<&BigInt, ClauseError> {
    w.items.get(i).and_then(|row| row.get(j)).ok_or(ClauseError)
}

/// Items that every slot gives the same weights as one another: the weight each slot gives one of them, and how many they are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ItemColumn {
    pub weights: Vec<BigInt>,
    pub count: usize,
}

/// The joint over columns of equal items.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColumnResult {
    /// The sum of the joint weights of all allowed assignments.
    pub normaliser: BigInt,
    /// `items[i][g]`: the weight the other slots leave when slot `i` holds one item of column `g`; times the slot's own weight
    /// it is that item's joint.
    pub items: Vec<Vec<BigInt>>,
    /// `none[i]`: the same when slot `i` holds no item.
    pub none: Vec<BigInt>,
}

/// Without the clause the slots are independent: the other slots leave the product of their totals.
fn independent(columns: &[ItemColumn], none: &[BigInt]) -> ColumnResult {
    let totals: Vec<BigInt> = none
        .iter()
        .enumerate()
        .map(|(i, n)| {
            columns
                .iter()
                .fold(n.clone(), |s, c| s + &c.weights[i] * c.count)
        })
        .collect();
    let rest: Vec<BigInt> = (0..totals.len())
        .map(|i| {
            totals
                .iter()
                .enumerate()
                .filter(|(l, _)| *l != i)
                .fold(BigInt::one(), |p, (_, t)| p * t)
        })
        .collect();
    ColumnResult {
        normaliser: totals.iter().fold(BigInt::one(), |p, t| p * t),
        items: rest
            .iter()
            .map(|r| vec![r.clone(); columns.len()])
            .collect(),
        none: rest,
    }
}

/// The subsets of `mask`, `mask` itself first and the empty one last.
fn subsets(mask: usize) -> impl Iterator<Item = usize> {
    let mut next = Some(mask);
    std::iter::from_fn(move || {
        let sub = next?;
        next = (sub != 0).then(|| (sub - 1) & mask);
        Some(sub)
    })
}

/// The joint over columns of equal items (`solveColumns`). The assignments in which no two slots hold one item are counted by
/// inclusion and exclusion over the ways to group the slots: a group `B` of slots that hold one common item weighs
/// `(-1)^(|B|-1) (|B|-1)!` times the sum over the items of the product of the slots' weights, and a slot alone also has its
/// "no item" weight. `open[S]` is that sum over the slots of `S`, so `open` of every slot is the normaliser, and what the other
/// slots leave slot `i` with item `x` is the sum over the groups `B` with `i` of the same factor, the product of the others'
/// weights of `x` and `open` of the slots outside `B`. The sums are exact integers, equal to those of the subset DP; equal
/// items are summed once and multiplied by their number.
///
/// # Errors
/// More slots than the joint is built for, or a column with another number of weights than there are slots.
pub fn solve_columns(
    columns: &[ItemColumn],
    none: &[BigInt],
    enforce: bool,
) -> Result<ColumnResult, ClauseError> {
    let slots = none.len();
    if columns.iter().any(|c| c.weights.len() != slots) {
        return Err(ClauseError);
    }
    if !enforce {
        return Ok(independent(columns, none));
    }
    if slots > MAX_CLAUSE_SLOTS {
        return Err(ClauseError);
    }
    let size = 1usize << slots;
    let full = size - 1;
    // factor[B] = (-1)^(|B|-1) (|B|-1)!, at most 9! for ten slots.
    let mut factor = vec![1i64; size];
    for mask in 1..size {
        let others = mask & (mask - 1);
        if others != 0 {
            factor[mask] = factor[others] * (1 - i64::from(mask.count_ones()));
        }
    }
    let lowest = |mask: usize| mask.trailing_zeros() as usize;
    // Per column the product of the weights of the slots of B.
    let products: Vec<Vec<BigInt>> = columns
        .iter()
        .map(|c| {
            let mut of = vec![BigInt::one()];
            for mask in 1..size {
                let next = &of[mask & (mask - 1)] * &c.weights[lowest(mask)];
                of.push(next);
            }
            of
        })
        .collect();
    let mut group = vec![BigInt::zero()];
    for mask in 1..size {
        let mut total = BigInt::zero();
        for (c, of) in columns.iter().zip(&products) {
            if !of[mask].is_zero() {
                total += &of[mask] * c.count;
            }
        }
        total *= factor[mask];
        if mask & (mask - 1) == 0 {
            total += &none[lowest(mask)];
        }
        group.push(total);
    }
    let mut open = vec![BigInt::one()];
    for mask in 1..size {
        let others = mask & (mask - 1);
        let first = mask ^ others;
        let total = subsets(others).fold(BigInt::zero(), |sum, sub| {
            sum + &group[sub | first] * &open[others ^ sub]
        });
        open.push(total);
    }
    let items = (0..slots)
        .map(|i| {
            let others = full ^ (1 << i);
            products
                .iter()
                .map(|of| {
                    subsets(others)
                        .filter(|sub| !of[*sub].is_zero())
                        .fold(BigInt::zero(), |sum, sub| {
                            sum + &of[sub] * &open[others ^ sub] * factor[sub | (1 << i)]
                        })
                })
                .collect()
        })
        .collect();
    Ok(ColumnResult {
        normaliser: open[full].clone(),
        items,
        none: (0..slots).map(|i| open[full ^ (1 << i)].clone()).collect(),
    })
}

/// The DP tables: `forward[k][mask]` is the weight of giving items `0..k` to the slots of `mask`, one item each, and
/// `backward[k][open]` the weight of giving items `k..m` to some of the open slots, the rest taking no item.
pub struct ClauseTables {
    pub slots: usize,
    pub forward: Vec<Vec<BigInt>>,
    pub backward: Vec<Vec<BigInt>>,
}

/// # Errors
/// More slots than the DP is built for, or weights of different shapes.
pub fn clause_tables(w: &ClauseWeights) -> Result<ClauseTables, ClauseError> {
    let slots = w.none.len();
    if slots > MAX_CLAUSE_SLOTS || w.items.len() != slots {
        return Err(ClauseError);
    }
    let m = w.items.first().map_or(0, Vec::len);
    if w.items.iter().any(|row| row.len() != m) {
        return Err(ClauseError);
    }
    let size = 1usize << slots;
    let mut first = vec![BigInt::zero(); size];
    if let Some(start) = first.first_mut() {
        *start = BigInt::one();
    }
    let mut forward = vec![first];
    for k in 0..m {
        let before = forward.get(k).ok_or(ClauseError)?.clone();
        let mut next = before.clone();
        for mask in 1..size {
            for i in 0..slots {
                if mask & (1 << i) != 0 {
                    let from = before.get(mask & !(1 << i)).ok_or(ClauseError)?;
                    let add = from * at(w, i, k)?;
                    *next.get_mut(mask).ok_or(ClauseError)? += add;
                }
            }
        }
        forward.push(next);
    }
    let mut backward: Vec<Vec<BigInt>> = vec![Vec::new(); m + 1];
    let last = (0..size)
        .map(|open| {
            let mut product = BigInt::one();
            for (i, none) in w.none.iter().enumerate() {
                if open & (1 << i) != 0 {
                    product *= none;
                }
            }
            product
        })
        .collect();
    *backward.get_mut(m).ok_or(ClauseError)? = last;
    for k in (0..m).rev() {
        let after = backward.get(k + 1).ok_or(ClauseError)?.clone();
        let mut row = after.clone();
        for open in 1..size {
            for i in 0..slots {
                if open & (1 << i) != 0 {
                    let from = after.get(open & !(1 << i)).ok_or(ClauseError)?;
                    let add = from * at(w, i, k)?;
                    *row.get_mut(open).ok_or(ClauseError)? += add;
                }
            }
        }
        *backward.get_mut(k).ok_or(ClauseError)? = row;
    }
    Ok(ClauseTables {
        slots,
        forward,
        backward,
    })
}

/// The joint under the clause (`enforce`) or without it, item by item.
///
/// # Errors
/// More slots than the joint is built for, or weights of different shapes.
pub fn solve_item_clause(w: &ClauseWeights, enforce: bool) -> Result<ClauseResult, ClauseError> {
    let m = w.items.first().map_or(0, Vec::len);
    if w.items.len() != w.none.len() || w.items.iter().any(|row| row.len() != m) {
        return Err(ClauseError);
    }
    let mut seen: HashMap<Vec<&BigInt>, usize> = HashMap::new();
    let mut columns: Vec<ItemColumn> = Vec::new();
    let mut column_of = Vec::with_capacity(m);
    for j in 0..m {
        let weights: Vec<&BigInt> = w.items.iter().map(|row| &row[j]).collect();
        let at = *seen.entry(weights).or_insert_with_key(|weights| {
            columns.push(ItemColumn {
                weights: weights.iter().map(|x| (*x).clone()).collect(),
                count: 0,
            });
            columns.len() - 1
        });
        columns[at].count += 1;
        column_of.push(at);
    }
    let found = solve_columns(&columns, &w.none, enforce)?;
    Ok(ClauseResult {
        normaliser: found.normaliser,
        items: w
            .items
            .iter()
            .zip(&found.items)
            .map(|(row, rest)| {
                row.iter()
                    .zip(&column_of)
                    .map(|(x, g)| x * &rest[*g])
                    .collect()
            })
            .collect(),
        none: w
            .none
            .iter()
            .zip(&found.none)
            .map(|(x, rest)| x * rest)
            .collect(),
    })
}
