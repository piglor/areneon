//! The opponent sheet block of the closed regime (`sheet.ts` of `@areneon/opponent-model`): what the belief makes probable
//! about each opponent preview slot, as the integers of the `OpponentSheet` contract.
//!
//! Rounding: every ppm is the exact rational times 10^6, rounded half up, each entry alone; `other_ppm` is
//! `max(0, 10^6 - the sum of the kept entries)`. Entries sort by ppm descending then id ascending (a null item id last), a
//! rounded zero is dropped before the cut to the top `k`.

use std::collections::BTreeMap;

use serde_json::{Value, json};

use super::prior::{BeliefConfig, UsagePrior};
use super::ratio::Ratio;
use super::slot::BeliefError;
use super::solve::{OpponentMon, Outcome, SlotBelief};
use super::vocab::BeliefVocabulary;

const PPM: i64 = 1_000_000;

/// The reviewed `k` values of the first feature set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SheetK {
    pub item: usize,
    pub ability: usize,
    pub nature: usize,
    pub moves: usize,
}

/// What a run configures the closed block with: the committed prior and belief config, the vocabulary, and the feature set
/// hash the block's `source.hash` names (computed by the run's configuration, never here).
#[derive(Clone, Debug)]
pub struct BeliefSetup {
    pub prior: UsagePrior,
    pub vocabulary: BeliefVocabulary,
    pub config: BeliefConfig,
    pub features_hash: String,
    pub k: SheetK,
}

/// `SHEET_K`.
pub const SHEET_K: SheetK = SheetK {
    item: 4,
    ability: 3,
    nature: 3,
    moves: 8,
};

/// The fixed code of a refused block for a belief error, or the error itself when it is a defect of the run (a prior of
/// another format, an Item Clause the engine does not have: those propagate, they are never a refused block).
///
/// # Errors
/// The defects.
pub const fn refusal_of(error: BeliefError) -> Result<&'static str, BeliefError> {
    match error {
        BeliefError::FormatMismatch
        | BeliefError::ItemClauseUnsupported
        | BeliefError::TrapCheckShape => Err(error),
        other => Ok(other.code()),
    }
}

fn ppm(p: &Ratio) -> i64 {
    p.round_ppm().unwrap_or(0)
}

/// The entries of a field: rounded alone, zeros dropped, sorted, cut to `k`.
fn top<T: Ord + Clone>(
    marginals: &[(T, Ratio)],
    k: usize,
    null_last: impl Fn(&T) -> bool,
) -> Vec<(T, i64)> {
    // Options the belief weighs alike hold the same ratio: it is rounded once.
    let mut rounded: Vec<(&Ratio, i64)> = Vec::new();
    let mut kept: Vec<(&T, i64)> = Vec::with_capacity(marginals.len());
    for (id, p) in marginals {
        let known = rounded.iter().rev().find(|(r, _)| *r == p);
        let value = known.map_or_else(|| ppm(p), |(_, v)| *v);
        if known.is_none() {
            rounded.push((p, value));
        }
        if value > 0 {
            kept.push((id, value));
        }
    }
    kept.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| null_last(a.0).cmp(&null_last(b.0)))
            .then_with(|| a.0.cmp(b.0))
    });
    kept.truncate(k);
    kept.into_iter().map(|(id, v)| (id.clone(), v)).collect()
}

fn other_of<T>(entries: &[(T, i64)]) -> i64 {
    (PPM - entries.iter().map(|(_, v)| v).sum::<i64>()).max(0)
}

/// A fact is revealed when the reader shows it and the belief has it, alone among the options with a positive probability,
/// at probability exactly 1.
fn is_revealed<T: PartialEq>(marginals: &[(T, Ratio)], fact: Option<&T>) -> bool {
    let live: Vec<&(T, Ratio)> = marginals.iter().filter(|(_, p)| !p.is_zero()).collect();
    match (fact, live.as_slice()) {
        (Some(f), [(id, p)]) => id == f && p.is_one(),
        _ => false,
    }
}

fn source(revealed: bool) -> &'static str {
    if revealed { "revealed" } else { "predicted" }
}

fn id_field(marginals: &[(String, Ratio)], k: usize, revealed: Option<&String>) -> Value {
    let kept = top(marginals, k, |_| false);
    if kept.is_empty() {
        return json!({"source": "unknown", "entries": [], "other_ppm": 0});
    }
    json!({
        "source": source(is_revealed(marginals, revealed)),
        "entries": kept.iter().map(|(id, v)| json!({"id": id, "ppm": v})).collect::<Vec<_>>(),
        "other_ppm": other_of(&kept),
    })
}

fn item_field(marginals: &[(Option<String>, Ratio)], k: usize, revealed: Option<&String>) -> Value {
    let kept = top(marginals, k, Option::is_none);
    if kept.is_empty() {
        return json!({"source": "unknown", "entries": [], "other_ppm": 0});
    }
    let fact = revealed.map(|r| Some(r.clone()));
    json!({
        "source": source(is_revealed(marginals, fact.as_ref())),
        "entries": kept.iter().map(|(id, v)| json!({"id": id, "ppm": v})).collect::<Vec<_>>(),
        "other_ppm": other_of(&kept),
    })
}

/// The nature a spread key spells, `None` for the "other spread" entry (`parseSpreadKey`).
pub(crate) fn nature_of(key: &str) -> Option<&str> {
    let (nature, points) = key.split_once(':')?;
    if nature.is_empty()
        || !nature
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
    {
        return None;
    }
    let parts: Vec<&str> = points.split('-').collect();
    (parts.len() == 6
        && parts
            .iter()
            .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit())))
    .then_some(nature)
}

/// The nature marginal of a slot: the named spreads' natures summed.
fn nature_marginals(spreads: &[(String, Ratio)]) -> Vec<(String, Ratio)> {
    let mut sums: BTreeMap<String, Ratio> = BTreeMap::new();
    for (key, p) in spreads {
        if let Some(nature) = nature_of(key) {
            let had = sums.remove(nature).unwrap_or_else(Ratio::zero);
            sums.insert(nature.to_owned(), had.add(p));
        }
    }
    sums.into_iter().collect()
}

fn move_field(marginals: &[(String, Ratio)], k: usize, revealed: &[String]) -> Value {
    let kept = top(marginals, k, |_| false);
    if kept.is_empty() {
        return json!({"source": "unknown", "entries": [], "slots_known": 0});
    }
    // Only a revealed move the belief holds is known evidence: one it does not place is skipped, as the belief skips it.
    let placed: Vec<&String> = kept
        .iter()
        .filter(|(_, v)| *v == PPM)
        .map(|(id, _)| id)
        .collect();
    let mut seen: Vec<&String> = revealed.iter().filter(|m| placed.contains(m)).collect();
    seen.sort();
    seen.dedup();
    let known = seen.len().min(4);
    json!({
        "source": source(known == 4),
        "entries": kept.iter().map(|(id, v)| json!({"id": id, "inclusion_ppm": v})).collect::<Vec<_>>(),
        "slots_known": known,
    })
}

/// The block of a refused belief: every field unknown, with the fixed code.
#[must_use]
pub fn refused_block(mons: &[OpponentMon], code: &str, hash: &str) -> Value {
    let unknown = json!({"source": "unknown", "entries": [], "other_ppm": 0});
    let slots: Vec<Value> = mons
        .iter()
        .map(|mon| {
            json!({
                "species": mon.base_species,
                "brought_ppm": 0,
                "brought_source": "unknown",
                "item": unknown,
                "ability": unknown,
                "nature": unknown,
                "moves": {"source": "unknown", "entries": [], "slots_known": 0},
            })
        })
        .collect();
    json!({"source": {"kind": "belief", "hash": hash, "refusal": code}, "slots": slots})
}

fn slot_block(slot: &SlotBelief, mon: &OpponentMon, k: SheetK) -> Value {
    let ev = &mon.evidence;
    let stone = if ev.mega {
        ev.mega_stone.as_ref()
    } else {
        None
    };
    json!({
        "species": slot.species,
        "brought_ppm": ppm(&slot.p_brought),
        "brought_source": if slot.settled { "revealed" } else { "predicted" },
        "item": item_field(&slot.items, k.item, ev.item.as_ref().or(stone)),
        "ability": id_field(&slot.abilities, k.ability, ev.ability.as_ref()),
        "nature": id_field(&nature_marginals(&slot.spreads), k.nature, None),
        "moves": move_field(&slot.moves, k.moves, &ev.moves),
    })
}

/// The block of a belief at a request: the closed-regime `OpponentSheet`. A disguise mixture is refused with the fixed code
/// `disguise_unsettled`, as the bridge refuses it.
#[must_use]
pub fn closed_block(outcome: &Outcome, mons: &[OpponentMon], hash: &str, k: SheetK) -> Value {
    match outcome {
        Outcome::Mixture(_) => refused_block(mons, "disguise_unsettled", hash),
        Outcome::Slots(slots) => json!({
            "source": {"kind": "belief", "hash": hash},
            "slots": slots.iter().zip(mons).map(|(s, m)| slot_block(s, m, k)).collect::<Vec<_>>(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_defect_is_not_a_refusal() {
        assert_eq!(
            refusal_of(BeliefError::FormatMismatch),
            Err(BeliefError::FormatMismatch)
        );
        assert_eq!(
            refusal_of(BeliefError::ItemClauseUnsupported),
            Err(BeliefError::ItemClauseUnsupported)
        );
        assert_eq!(
            refusal_of(BeliefError::TrapCheckShape),
            Err(BeliefError::TrapCheckShape)
        );
        assert_eq!(refusal_of(BeliefError::TeamSize), Ok("team_size"));
    }

    #[test]
    fn a_spread_key_names_a_nature_only_in_its_own_shape() {
        assert_eq!(nature_of("adamant:0-32-0-0-2-32"), Some("adamant"));
        assert_eq!(nature_of("other"), None);
        assert_eq!(nature_of("adamant:0-32-0-0-2"), None);
        assert_eq!(nature_of("adamant:0-x-0-0-2-3"), None);
        assert_eq!(nature_of(":1-1-1-1-1-1"), None);
        assert_eq!(nature_of("Adamant:1-1-1-1-1-1"), None);
    }

    fn p(n: i64, d: i64) -> Ratio {
        Ratio::new(n.into(), d.into()).unwrap()
    }

    #[test]
    fn the_entries_sort_by_ppm_then_id_and_no_item_goes_last() {
        let marginals = vec![
            (None, p(1, 4)),
            (Some("b".to_owned()), p(1, 4)),
            (Some("a".to_owned()), p(1, 4)),
            (Some("c".to_owned()), p(1, 4_000_000)),
        ];
        let field = item_field(&marginals, 8, None);
        let ids: Vec<&Value> = field["entries"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| &e["id"])
            .collect();
        assert_eq!(ids, [&json!("a"), &json!("b"), &Value::Null]);
        assert_eq!(field["other_ppm"], 250_000);
        assert_eq!(field["source"], "predicted");
        // The cut keeps the first `k`.
        assert_eq!(
            item_field(&marginals, 1, None)["entries"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn a_fact_is_revealed_only_alone_and_certain() {
        let sure = vec![("a".to_owned(), Ratio::one())];
        assert_eq!(
            id_field(&sure, 3, Some(&"a".to_owned()))["source"],
            "revealed"
        );
        assert_eq!(
            id_field(&sure, 3, Some(&"b".to_owned()))["source"],
            "predicted"
        );
        assert_eq!(id_field(&sure, 3, None)["source"], "predicted");
        assert_eq!(id_field(&[], 3, None)["source"], "unknown");
        let split = vec![("a".to_owned(), p(1, 2)), ("b".to_owned(), p(1, 2))];
        assert_eq!(
            id_field(&split, 3, Some(&"a".to_owned()))["source"],
            "predicted"
        );
    }

    #[test]
    fn a_move_field_counts_only_the_revealed_moves_it_holds_at_certainty() {
        let marginals: Vec<(String, Ratio)> = ["a", "b", "c", "d"]
            .iter()
            .map(|m| ((*m).to_owned(), Ratio::one()))
            .chain([("e".to_owned(), p(1, 2))])
            .collect();
        let revealed: Vec<String> = ["a", "b", "c", "d", "e", "struggle"]
            .map(str::to_owned)
            .to_vec();
        let field = move_field(&marginals, 8, &revealed);
        assert_eq!(field["slots_known"], 4);
        assert_eq!(field["source"], "revealed");
        let few = move_field(&marginals, 8, &revealed[..2]);
        assert_eq!(few["slots_known"], 2);
        assert_eq!(few["source"], "predicted");
        assert_eq!(move_field(&[], 8, &[])["source"], "unknown");
    }
}
