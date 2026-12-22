//! The ability, item and spread marginals of one forme with the residual expanded (`fields.ts`): a list's residual mass is
//! spread equally over every option the vocabulary allows for that field and the list does not name, so a revealed fact
//! outside the truncated list never empties the belief. Unmapped mass is dropped. Integers only.

use std::collections::BTreeSet;

use num_bigint::BigInt;
use num_traits::{One, Zero};

use super::prior::{Spread, Weighted};
use super::ratio::Ratio;

/// A weight of an option.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Opt<T> {
    pub id: T,
    pub weight: BigInt,
}

/// Relative integer weights over a field's options (positive weights only, sorted by id, `None` first).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dist<T> {
    pub total: BigInt,
    pub options: Vec<Opt<T>>,
}

/// The support floor of one list: every legal option has at least `ppm` millionths of the list's mass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Floor {
    pub denominator: i64,
    pub ppm: i64,
}

/// The factor weights are multiplied by (a million under a floor) and the floor's weight for a list of `mass`.
fn floored(floor: Option<Floor>, mass: i64) -> (BigInt, BigInt) {
    match floor {
        None => (BigInt::one(), BigInt::zero()),
        Some(f) => (
            BigInt::from(1_000_000),
            BigInt::from(mass) * BigInt::from(f.ppm),
        ),
    }
}

fn total_of<T>(options: &[Opt<T>]) -> BigInt {
    options.iter().fold(BigInt::zero(), |s, o| s + &o.weight)
}

fn expand<T: Ord + Clone>(
    named: Vec<(T, BigInt)>,
    residual: i64,
    targets: &[T],
    floor: Option<Floor>,
) -> Dist<T> {
    let scale = i64::try_from(targets.len().max(1)).unwrap_or(i64::MAX);
    let (factor, least) = floored(
        floor,
        floor.map_or(0, |f| f.denominator).saturating_mul(scale),
    );
    let scale = BigInt::from(scale);
    let at_least = |weight: BigInt| {
        if weight < least {
            least.clone()
        } else {
            weight
        }
    };
    let mut options: Vec<Opt<T>> = named
        .into_iter()
        .map(|(id, w)| Opt {
            id,
            weight: at_least(w * &scale * &factor),
        })
        .collect();
    if residual > 0 || least > BigInt::zero() {
        for id in targets {
            options.push(Opt {
                id: id.clone(),
                weight: at_least(BigInt::from(residual) * &factor),
            });
        }
    }
    options.retain(|o| o.weight > BigInt::zero());
    options.sort_by(|a, b| a.id.cmp(&b.id));
    Dist {
        total: total_of(&options),
        options,
    }
}

fn unique(list: &[String]) -> Vec<String> {
    let mut seen = BTreeSet::new();
    list.iter()
        .filter(|id| seen.insert((*id).clone()))
        .cloned()
        .collect()
}

/// An ability list: named abilities, the residual over the rest of `pool`.
#[must_use]
pub fn ability_dist(
    entries: &[Weighted],
    residual: i64,
    pool: &[String],
    floor: Option<Floor>,
) -> Dist<String> {
    let named: BTreeSet<&str> = entries.iter().map(|e| e.id.as_str()).collect();
    let targets: Vec<String> = unique(pool)
        .into_iter()
        .filter(|id| !named.contains(id.as_str()))
        .collect();
    expand(
        entries
            .iter()
            .map(|e| (e.id.clone(), BigInt::from(e.weight)))
            .collect(),
        residual,
        &targets,
        floor,
    )
}

/// The abilities of a forme that has no usage entry: uniform over the vocabulary's list.
#[must_use]
pub fn uniform_dist(pool: &[String]) -> Dist<String> {
    let ids: BTreeSet<&String> = pool.iter().collect();
    let options: Vec<Opt<String>> = ids
        .into_iter()
        .map(|id| Opt {
            id: id.clone(),
            weight: BigInt::one(),
        })
        .collect();
    Dist {
        total: BigInt::from(options.len()),
        options,
    }
}

/// An item list. `none` (holds no item) is a named option of its own; the residual goes to every item of the format that
/// the list does not name and that is not in `left_out`.
#[must_use]
pub fn item_dist(
    entries: &[Weighted],
    none: i64,
    residual: i64,
    items: &[String],
    left_out: &BTreeSet<String>,
    floor: Option<Floor>,
) -> Dist<Option<String>> {
    let named: BTreeSet<&str> = entries.iter().map(|e| e.id.as_str()).collect();
    let targets: Vec<Option<String>> = unique(items)
        .into_iter()
        .filter(|id| !named.contains(id.as_str()) && !left_out.contains(id))
        .map(Some)
        .collect();
    let mut all: Vec<(Option<String>, BigInt)> = entries
        .iter()
        .map(|e| (Some(e.id.clone()), BigInt::from(e.weight)))
        .collect();
    all.push((None, BigInt::from(none)));
    expand(all, residual, &targets, floor)
}

/// A single option with all the weight: a Mega forme's stone, or a fact the evidence fixes.
#[must_use]
pub fn only<T>(id: T) -> Dist<T> {
    Dist {
        total: BigInt::one(),
        options: vec![Opt {
            id,
            weight: BigInt::one(),
        }],
    }
}

/// The weight of one option.
#[must_use]
pub fn weight_of<T: PartialEq>(dist: &Dist<T>, id: &T) -> BigInt {
    dist.options
        .iter()
        .find(|o| &o.id == id)
        .map_or_else(BigInt::zero, |o| o.weight.clone())
}

/// The options of a distribution that are not in `excluded` (the whole distribution when none is).
#[must_use]
pub fn restrict(dist: &Dist<String>, excluded: &BTreeSet<String>) -> Dist<String> {
    let options: Vec<Opt<String>> = dist
        .options
        .iter()
        .filter(|o| !excluded.contains(&o.id))
        .cloned()
        .collect();
    if options.len() == dist.options.len() {
        return dist.clone();
    }
    Dist {
        total: total_of(&options),
        options,
    }
}

/// The key of every spread the list does not name, taken as one entry.
pub const OTHER_SPREAD: &str = "other";

/// A spread's key: its nature and the six Stat Points in stat order.
#[must_use]
pub fn spread_key(spread: &Spread) -> String {
    let p = spread.stat_points;
    format!(
        "{}:{}-{}-{}-{}-{}-{}",
        spread.nature, p[0], p[1], p[2], p[3], p[4], p[5]
    )
}

/// A spread list: each named spread under its key, and the rest as one `other` entry.
#[must_use]
pub fn spread_dist(entries: &[Spread], residual: i64, floor: Option<Floor>) -> Dist<String> {
    let (factor, least) = floored(floor, floor.map_or(0, |f| f.denominator));
    let rest = BigInt::from(residual) * &factor;
    let other = if rest < least { least } else { rest };
    let mut options: Vec<Opt<String>> = entries
        .iter()
        .map(|s| Opt {
            id: spread_key(s),
            weight: BigInt::from(s.weight) * &factor,
        })
        .collect();
    if other > BigInt::zero() {
        options.push(Opt {
            id: OTHER_SPREAD.to_owned(),
            weight: other,
        });
    }
    options.sort_by(|a, b| a.id.cmp(&b.id));
    Dist {
        total: total_of(&options),
        options,
    }
}

/// A spread list given the nature the engine-sent sheet names (`natureSpreads`): the named spreads of that nature and the "other
/// spread" entry (its nature is the sheet's), with the probability of the nature under the list.
///
/// The "other" entry holds ONE nature of `natures` (1 when the vocabulary lists none), so against the named spreads it counts for
/// `1 / natures` of its weight: the named weights are scaled by `natures` to stay integers, which makes the returned weights the
/// posterior's and `share` their sum over `total * natures`. The share is zero when nothing is left.
#[must_use]
pub fn nature_spreads(
    listed: &Dist<String>,
    nature: &str,
    natures: usize,
) -> (Dist<String>, Ratio) {
    let scale = BigInt::from(natures);
    let options: Vec<Opt<String>> = listed
        .options
        .iter()
        .filter_map(|o| {
            if o.id == OTHER_SPREAD {
                Some(o.clone())
            } else if super::sheet::nature_of(&o.id) == Some(nature) {
                Some(Opt {
                    id: o.id.clone(),
                    weight: &o.weight * &scale,
                })
            } else {
                None
            }
        })
        .collect();
    let total = total_of(&options);
    // A listed total of zero leaves no total either (the numerator is a part of it), so the share is zero there too.
    let share = Ratio::new(total.clone(), &listed.total * &scale).unwrap_or_else(Ratio::zero);
    (Dist { total, options }, share)
}
