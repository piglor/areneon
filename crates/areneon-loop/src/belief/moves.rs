//! The move model of one forme (`moves.ts`): conditional Poisson with exact rational odds.
//!
//! A Pokemon carries `k` moves. Forced moves (inclusion 1) fill slots first; the other moves are drawn by the conditional
//! Poisson design, `P(S)` proportional to the product of the odds `p / (1 - p)` over the subsets `S` of the remaining
//! candidates of a fixed size. The normalising constants are the elementary symmetric polynomials of the odds, computed by
//! an exact integer DP (the odds are scaled to integers by their common denominator, which cancels in every ratio).
//! Conditioning on revealed moves is the same DP over the remaining candidates and slots. The count `k` comes from the
//! empty-slot mass by the two-point rule, never below the forced moves, never above the number of moves that can be drawn.

// The DP and the Poisson design are written in the papers' notation (`e`, `w`, `m`, `k`).
#![allow(clippy::many_single_char_names)]

use std::collections::{BTreeMap, BTreeSet, HashMap};

use num_bigint::BigInt;
use num_traits::{One, Zero};

use super::prior::MoveList;
use super::ratio::{Ratio, integerise};

/// The posterior probability of a count of moves, given the revealed moves.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoveOutcome {
    /// The number of moves the set holds (forced and revealed ones included).
    pub size: usize,
    pub weight: Ratio,
}

/// The model of one forme.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoveModel {
    /// Moves every set holds (inclusion 1), sorted.
    pub forced: Vec<String>,
    /// Revealed moves that are not forced, sorted.
    pub revealed: Vec<String>,
    /// The candidates the design draws the remaining slots from, sorted, with their integer odds.
    pub candidates: Vec<(String, BigInt)>,
    pub outcomes: Vec<MoveOutcome>,
    /// `P(move in the set)` for every move with a positive probability, sorted by id.
    pub inclusion: Vec<(String, Ratio)>,
}

/// The result of [`move_model`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoveFit {
    pub likelihood: Ratio,
    pub model: MoveModel,
    pub count_mass: Ratio,
    pub count_listed: bool,
}

/// `e_0 .. e_degree` of the weights: `e_m` is the sum over `m`-subsets of the product of their weights.
#[must_use]
pub fn elementary(weights: &[BigInt], degree: usize) -> Vec<BigInt> {
    let mut e = vec![BigInt::zero(); degree + 1];
    if let Some(first) = e.first_mut() {
        *first = BigInt::one();
    }
    for w in weights {
        for m in (1..=degree).rev() {
            let add = w * &e[m - 1];
            e[m] += add;
        }
    }
    e
}

/// `e_0 .. e_degree` of the weights without one of them (weight `w`), by the exact recurrence `e_m - w e'_(m-1)`.
#[must_use]
pub fn elementary_without(e: &[BigInt], w: &BigInt, degree: usize) -> Vec<BigInt> {
    let mut out = vec![BigInt::one()];
    for m in 1..=degree {
        let next = &e[m] - w * &out[m - 1];
        out.push(next);
    }
    out
}

/// One candidate move: its inclusion probability `a / b`.
struct Inclusion {
    id: String,
    a: BigInt,
    b: BigInt,
}

/// The inclusion of every pool move: named moves as given, the residual spread equally over the unnamed ones; with a
/// support floor every pool move is included with at least that share.
fn inclusions(list: &MoveList, pool: &[String], floor_ppm: i64) -> Vec<Inclusion> {
    let named: BTreeMap<&str, BigInt> = list
        .entries
        .iter()
        .map(|e| (e.id.as_str(), BigInt::from(e.weight)))
        .collect();
    let d = BigInt::from(list.denominator);
    let unnamed = pool
        .iter()
        .filter(|id| !named.contains_key(id.as_str()))
        .count();
    let factor = if floor_ppm == 0 {
        BigInt::one()
    } else {
        BigInt::from(1_000_000)
    };
    let ppm = BigInt::from(floor_ppm);
    let raised = |a: &BigInt, b: &BigInt| {
        if floor_ppm == 0 || a * &factor >= b * &ppm {
            a * &factor
        } else {
            b * &ppm
        }
    };
    let mut ids: Vec<&String> = pool.iter().collect();
    ids.sort();
    ids.into_iter()
        .map(|id| {
            let a = named.get(id.as_str());
            let b = if a.is_none() {
                BigInt::from(unnamed) * &d
            } else {
                d.clone()
            };
            let a = raised(
                &a.cloned().unwrap_or_else(|| BigInt::from(list.residual)),
                &b,
            );
            Inclusion {
                id: id.clone(),
                a,
                b: b * &factor,
            }
        })
        .collect()
}

fn size_of(value: i64) -> Option<usize> {
    usize::try_from(value).ok()
}

/// The model of one forme given its revealed moves, or `None` when the revealed moves cannot all be in a set (more than
/// `slots`, or a move with no probability at all). `revealed` holds pool moves only. The likelihood is
/// `P(all revealed moves are in the set | forme)`.
///
/// With `exact_size` the set is KNOWN: `revealed` is the whole set and `exact_size` its size (an engine-sent team sheet).
/// The likelihood is then `P(the set is exactly these moves | forme)`; a count the prior gives no mass takes mass 1
/// (`count_listed` false), and a forced move outside the set makes the result `None`.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn move_model(
    list: &MoveList,
    pool: &[String],
    revealed: &[String],
    exact_size: Option<usize>,
    floor_ppm: i64,
) -> Option<MoveFit> {
    let all = inclusions(list, pool, floor_ppm);
    let forced: Vec<String> = all
        .iter()
        .filter(|m| m.a >= m.b && m.b > BigInt::zero())
        .map(|m| m.id.clone())
        .collect();
    let forced_set: BTreeSet<&str> = forced.iter().map(String::as_str).collect();
    // Odds a / (b - a) as fractions, scaled to integers by their common denominator.
    let open: Vec<&Inclusion> = all
        .iter()
        .filter(|m| !forced_set.contains(m.id.as_str()) && m.a > BigInt::zero())
        .collect();
    let mut known: HashMap<(&BigInt, &BigInt), Ratio> = HashMap::new();
    let mut odds: Vec<Ratio> = Vec::with_capacity(open.len());
    for m in &open {
        let made = match known.get(&(&m.a, &m.b)) {
            Some(made) => made.clone(),
            None => Ratio::new(m.a.clone(), &m.b - &m.a)?,
        };
        known.insert((&m.a, &m.b), made.clone());
        odds.push(made);
    }
    let (_, weights) = integerise(&odds);
    let weight_of: BTreeMap<&str, &BigInt> = open
        .iter()
        .zip(&weights)
        .map(|(m, w)| (m.id.as_str(), w))
        .collect();

    let revealed_set: BTreeSet<&String> = revealed.iter().collect();
    let targets: Vec<&String> = revealed_set
        .into_iter()
        .filter(|id| !forced_set.contains(id.as_str()))
        .collect();
    if targets
        .iter()
        .any(|id| !weight_of.contains_key(id.as_str()))
    {
        return None;
    }
    let minimum = forced.len() + targets.len();
    let slots = size_of(list.slots)?;
    if minimum > slots {
        return None;
    }
    let highest = slots.min(forced.len() + open.len());

    // The two-point count: the mean number of empty slots is empty_slots / denominator.
    let d = BigInt::from(list.denominator);
    let empty = BigInt::from(list.empty_slots);
    let whole = i64::try_from(&empty / &d).ok()?;
    let lower = Ratio::new(&empty % &d, d.clone())?;
    let mut counts: Vec<(i64, Ratio)> = Vec::new();
    if !lower.is_zero() {
        counts.push((list.slots - whole - 1, lower.clone()));
    }
    counts.push((
        list.slots - whole,
        if lower.is_zero() {
            Ratio::one()
        } else {
            Ratio::one().add(&lower.mul(&Ratio::from_int(BigInt::from(-1))))
        },
    ));

    let rest: Vec<&&Inclusion> = open
        .iter()
        .filter(|m| !targets.iter().any(|t| t.as_str() == m.id))
        .collect();
    let rest_weights: Vec<BigInt> = rest
        .iter()
        .filter_map(|m| weight_of.get(m.id.as_str()).map(|w| (*w).clone()))
        .collect();
    // Moves of equal odds have equal inclusions: each distinct weight is worked out once.
    let mut distinct: Vec<&BigInt> = Vec::new();
    let mut seen: HashMap<&BigInt, usize> = HashMap::new();
    let class_of: Vec<usize> = rest_weights
        .iter()
        .map(|w| {
            *seen.entry(w).or_insert_with(|| {
                distinct.push(w);
                distinct.len() - 1
            })
        })
        .collect();
    let target_weight = targets.iter().fold(BigInt::one(), |product, id| {
        weight_of
            .get(id.as_str())
            .map_or(product.clone(), |w| product * *w)
    });
    // A count below the revealed moves is impossible given them (conditioned away); when every count is, the count is the
    // minimum (never below).
    let mut sizes: BTreeMap<usize, Ratio> = BTreeMap::new();
    for (size, p) in &counts {
        let clamped = usize::try_from((*size).max(i64::try_from(forced.len()).ok()?)).ok()?;
        let clamped = clamped.min(highest);
        if clamped >= minimum {
            let seen = sizes.remove(&clamped).unwrap_or_else(Ratio::zero);
            sizes.insert(clamped, seen.add(p));
        }
    }
    let mut count_mass = Ratio::one();
    let mut count_listed = true;
    if let Some(exact) = exact_size {
        if minimum != exact {
            return None;
        }
        let listed = sizes.get(&exact).cloned();
        count_listed = listed.is_some();
        count_mass = listed.unwrap_or_else(Ratio::one);
        sizes.clear();
        sizes.insert(exact, count_mass.clone());
    } else if sizes.is_empty() {
        sizes.insert(minimum, Ratio::one());
    }

    // For each distinct size: P(targets in the set | size) and the inclusion of every other candidate given it.
    let open_weights: Vec<BigInt> = open
        .iter()
        .filter_map(|m| weight_of.get(m.id.as_str()).map(|w| (*w).clone()))
        .collect();
    let full = elementary(&open_weights, highest - forced.len());
    // Per size: its weight, and the inclusion of a candidate of each distinct weight.
    let mut draws: Vec<(Ratio, Vec<Ratio>)> = Vec::new();
    for (size, prior) in &sizes {
        let r = size - forced.len();
        let t = targets.len();
        let e_rest = elementary(&rest_weights, r - t);
        let given = Ratio::new(&target_weight * &e_rest[r - t], full[r].clone())?;
        let mut chosen = Vec::with_capacity(distinct.len());
        for w in distinct.iter().copied() {
            if r - t == 0 {
                chosen.push(Ratio::zero());
                continue;
            }
            let without = elementary_without(&e_rest, w, r - t - 1);
            chosen.push(Ratio::new(w * &without[r - t - 1], e_rest[r - t].clone())?);
        }
        draws.push((prior.mul(&given), chosen));
    }
    let likelihood = draws
        .iter()
        .fold(Ratio::zero(), |s, (weight, _)| s.add(weight));

    let mut outcomes = Vec::with_capacity(draws.len());
    for ((size, _), (weight, _)) in sizes.iter().zip(&draws) {
        outcomes.push(MoveOutcome {
            size: *size,
            weight: weight.div(&likelihood)?,
        });
    }
    let mut inclusion: Vec<(String, Ratio)> = forced
        .iter()
        .cloned()
        .chain(targets.iter().map(|t| (*t).clone()))
        .collect::<BTreeSet<String>>()
        .into_iter()
        .map(|id| (id, Ratio::one()))
        .collect();
    let mut included = vec![Ratio::zero(); distinct.len()];
    for (weight, chosen) in &draws {
        let share = weight.div(&likelihood)?;
        for (p, given) in included.iter_mut().zip(chosen) {
            *p = p.add(&share.mul(given));
        }
    }
    for (m, class) in rest.iter().zip(&class_of) {
        let p = included.get(*class)?;
        if !p.is_zero() {
            inclusion.push((m.id.clone(), p.clone()));
        }
    }
    inclusion.sort_by(|a, b| a.0.cmp(&b.0));
    Some(MoveFit {
        likelihood,
        count_mass,
        count_listed,
        model: MoveModel {
            forced,
            revealed: targets.iter().map(|t| (*t).clone()).collect(),
            candidates: open
                .iter()
                .filter_map(|m| {
                    weight_of
                        .get(m.id.as_str())
                        .map(|w| (m.id.clone(), (*w).clone()))
                })
                .collect(),
            outcomes,
            inclusion,
        },
    })
}
