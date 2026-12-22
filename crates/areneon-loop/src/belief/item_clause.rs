//! The Item Clause joint (`item-clause.ts`): the slots couple only through the rule that no two of them hold the same item,
//! and "no item" is exempt. With integer weights `a[i][x]` for slot `i` holding item `x`, the joint weight of an assignment
//! is the product of the `a[i][x_i]` over assignments in which no item appears twice. An exact DP over the items, with the
//! subset of slots that already hold an item as its state, gives the normaliser, and a forward and a backward table give
//! every marginal.

// The DP and the Poisson design are written in the papers' notation (`e`, `w`, `m`, `k`).
#![allow(clippy::many_single_char_names)]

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

fn at(w: &ClauseWeights, i: usize, j: usize) -> Result<&BigInt, ClauseError> {
    w.items.get(i).and_then(|row| row.get(j)).ok_or(ClauseError)
}

fn cell(table: &[Vec<BigInt>], k: usize, mask: usize) -> Result<&BigInt, ClauseError> {
    table
        .get(k)
        .and_then(|row| row.get(mask))
        .ok_or(ClauseError)
}

/// Without the clause the slots are independent: the normaliser is the product of the slot totals.
fn independent(w: &ClauseWeights) -> Result<ClauseResult, ClauseError> {
    let mut totals = Vec::with_capacity(w.none.len());
    for (i, none) in w.none.iter().enumerate() {
        let row = w.items.get(i).ok_or(ClauseError)?;
        totals.push(row.iter().fold(none.clone(), |s, x| s + x));
    }
    let normaliser = totals.iter().fold(BigInt::one(), |p, t| p * t);
    let others = |i: usize| {
        totals
            .iter()
            .enumerate()
            .filter(|(l, _)| *l != i)
            .fold(BigInt::one(), |p, (_, t)| p * t)
    };
    Ok(ClauseResult {
        normaliser,
        items: w
            .items
            .iter()
            .enumerate()
            .map(|(i, row)| row.iter().map(|x| x * others(i)).collect())
            .collect(),
        none: w
            .none
            .iter()
            .enumerate()
            .map(|(i, n)| n * others(i))
            .collect(),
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
    crate::prof!("clause_tables");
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

/// The joint under the clause (`enforce`) or without it.
///
/// # Errors
/// More slots than the DP is built for, or weights of different shapes.
pub fn solve_item_clause(w: &ClauseWeights, enforce: bool) -> Result<ClauseResult, ClauseError> {
    if !enforce {
        return independent(w);
    }
    let tables = clause_tables(w)?;
    crate::prof!("clause_marginals");
    let slots = tables.slots;
    let m = w.items.first().map_or(0, Vec::len);
    let size = 1usize << slots;
    let full = size - 1;
    let normaliser = cell(&tables.backward, 0, full)?.clone();
    let mut items = Vec::with_capacity(slots);
    for i in 0..slots {
        let mut row = Vec::with_capacity(m);
        for k in 0..m {
            let mut total = BigInt::zero();
            for mask in 0..size {
                if mask & (1 << i) != 0 {
                    continue;
                }
                let before = cell(&tables.forward, k, mask)?;
                let after = cell(&tables.backward, k + 1, full & !mask & !(1 << i))?;
                total += before * at(w, i, k)? * after;
            }
            row.push(total);
        }
        items.push(row);
    }
    let none = items
        .iter()
        .map(|row| row.iter().fold(normaliser.clone(), |rest, x| rest - x))
        .collect();
    Ok(ClauseResult {
        normaliser,
        items,
        none,
    })
}
