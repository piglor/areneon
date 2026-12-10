//! The `candidate_features` object of a query, read into the core's typed rows (ADR-033 step A6).
//!
//! The shape is the contract's (`packages/schema/contracts/v1/policy-query.schema.json`, `CandidateFeatures` and its
//! row definitions) and is closed: an unknown or missing field, a value of another type, a value outside its range,
//! a reason the row's enum lacks, an array past its bound or a `probe-damage/3` array on a `probe-outcome/1` object is
//! refused (the query becomes the crash refusal of the encoder, as the reference's subset states it:
//! `scripts/native_encoder_features.py`). A message names a rule, never a value.

use areneon_observe_core::encoder::features::{
    Action, Answer, Damage, DamageRow, Features, FoePriorityRow, MAX_FEATURE_ROWS,
    MAX_FOE_PRIORITIES, MAX_OUTCOMES, MAX_OWN_PRIORITIES, MAX_SPEEDS, MAX_THREATS, OutcomeRow,
    OwnPriorityRow, Precondition, Reason, Relation, SpeedRow, Success, ThreatRow,
};
use serde_json::{Map, Value};

type Row = Map<String, Value>;

/// The reasons of a damage row, a threat row and an outcome row.
const DAMAGE_REASONS: [Reason; 4] = [
    Reason::QueryKind,
    Reason::RandomEffect,
    Reason::ScenarioRuleTable,
    Reason::HistoryUnknown,
];

/// The reasons of a speed row and a priority row.
const ALL_REASONS: [Reason; 6] = [
    Reason::QueryKind,
    Reason::RandomEffect,
    Reason::ScenarioRuleTable,
    Reason::Unqueueable,
    Reason::FractionalPriority,
    Reason::HistoryUnknown,
];

/// The most a ppm value can be.
const PPM_MAX: i64 = 1_000_000;

/// A `candidate_features` object as the core reads it, borrowing the move ids from the JSON it was read from.
#[derive(Debug)]
pub struct Parsed<'v> {
    feature_set: &'v str,
    hash: &'v str,
    rows: Vec<DamageRow>,
    threats: Option<Vec<ThreatRow<'v>>>,
    speeds: Option<Vec<SpeedRow>>,
    own_priorities: Option<Vec<OwnPriorityRow>>,
    foe_priorities: Option<Vec<FoePriorityRow<'v>>>,
    outcomes: Option<Vec<OutcomeRow<'v>>>,
}

impl Parsed<'_> {
    /// The rows as the core's input.
    #[must_use]
    pub fn features(&self) -> Features<'_> {
        Features {
            feature_set: self.feature_set,
            hash: self.hash,
            rows: &self.rows,
            threats: self.threats.as_deref(),
            speeds: self.speeds.as_deref(),
            own_priorities: self.own_priorities.as_deref(),
            foe_priorities: self.foe_priorities.as_deref(),
            outcomes: self.outcomes.as_deref(),
        }
    }
}

fn object(value: &Value) -> Result<&Row, String> {
    value
        .as_object()
        .ok_or_else(|| "a candidate_features row is not an object".to_owned())
}

/// The row has exactly these keys.
fn exact(row: &Row, keys: &[&str]) -> Result<(), String> {
    if row.len() == keys.len() && keys.iter().all(|key| row.contains_key(*key)) {
        Ok(())
    } else {
        Err("a candidate_features row has other fields than its kind's".to_owned())
    }
}

fn int(row: &Row, key: &str, low: i64, high: i64) -> Result<i64, String> {
    row.get(key)
        .and_then(Value::as_i64)
        .filter(|n| (low..=high).contains(n))
        .ok_or_else(|| format!("a candidate_features field {key} is not an integer in range"))
}

fn flag(row: &Row, key: &str) -> Result<bool, String> {
    row.get(key)
        .and_then(Value::as_bool)
        .ok_or_else(|| format!("a candidate_features field {key} is not a boolean"))
}

/// A move id: `^[a-z0-9]+$`, at most 64 bytes.
fn word(value: &Value) -> Option<&str> {
    value.as_str().filter(|text| {
        (1..=64).contains(&text.len())
            && text
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
    })
}

fn name<'v>(row: &'v Row, key: &str) -> Result<&'v str, String> {
    row.get(key)
        .and_then(word)
        .ok_or_else(|| format!("a candidate_features field {key} is not a move id"))
}

/// The row's answer: `kind` is `computed` (the shared fields and `values`, read by `read`) or `unsupported` (the
/// shared fields and a `reason` of `reasons`).
fn answer<T>(
    row: &Row,
    shared: &[&str],
    values: &[&str],
    reasons: &[Reason],
    read: impl Fn(&Row) -> Result<T, String>,
) -> Result<Answer<T>, String> {
    let kind = row.get("kind").and_then(Value::as_str);
    let mut keys: Vec<&str> = shared.to_vec();
    keys.push("kind");
    if kind == Some("computed") {
        keys.extend_from_slice(values);
        exact(row, &keys)?;
        return Ok(Answer::Computed(read(row)?));
    }
    if kind != Some("unsupported") {
        return Err("a candidate_features row has no known kind".to_owned());
    }
    keys.push("reason");
    exact(row, &keys)?;
    let reason = row
        .get("reason")
        .and_then(Value::as_str)
        .and_then(Reason::parse)
        .filter(|found| reasons.contains(found))
        .ok_or("a candidate_features row has a reason its kind lacks")?;
    Ok(Answer::Unsupported(reason))
}

fn damage(row: &Row) -> Result<Damage, String> {
    let ohko_rolls = match row.get("ohko_rolls") {
        Some(Value::Null) => None,
        _ => Some(int(row, "ohko_rolls", 0, 16)?),
    };
    Ok(Damage {
        mean_ppm: int(row, "mean_ppm", 0, PPM_MAX)?,
        max_ppm: int(row, "max_ppm", 0, PPM_MAX)?,
        min_ppm: int(row, "min_ppm", 0, PPM_MAX)?,
        ohko_rolls,
    })
}

const DAMAGE_FIELDS: [&str; 4] = ["mean_ppm", "max_ppm", "min_ppm", "ohko_rolls"];

fn damage_row(value: &Value) -> Result<DamageRow, String> {
    let row = object(value)?;
    Ok(DamageRow {
        slot: int(row, "slot", 0, 3)?,
        index: int(row, "move", 1, 9)?,
        target: int(row, "target", 1, 9)?,
        mega: flag(row, "mega")?,
        answer: answer(
            row,
            &["slot", "move", "target", "mega"],
            &DAMAGE_FIELDS,
            &DAMAGE_REASONS,
            damage,
        )?,
    })
}

fn threat_row(value: &Value) -> Result<ThreatRow<'_>, String> {
    let row = object(value)?;
    Ok(ThreatRow {
        own: int(row, "own", 0, 5)?,
        mega: flag(row, "mega")?,
        foe: int(row, "foe", 1, 9)?,
        name: name(row, "move")?,
        answer: answer(
            row,
            &["own", "mega", "foe", "move"],
            &DAMAGE_FIELDS,
            &DAMAGE_REASONS,
            damage,
        )?,
    })
}

fn relation(row: &Row) -> Result<Relation, String> {
    row.get("relation")
        .and_then(Value::as_str)
        .and_then(Relation::parse)
        .ok_or_else(|| "a candidate_features field relation is not a relation".to_owned())
}

fn speed_row(value: &Value) -> Result<SpeedRow, String> {
    let row = object(value)?;
    Ok(SpeedRow {
        own: int(row, "own", 0, 5)?,
        mega: flag(row, "mega")?,
        foe: int(row, "foe", 1, 9)?,
        answer: answer(
            row,
            &["own", "mega", "foe"],
            &["relation"],
            &ALL_REASONS,
            relation,
        )?,
    })
}

fn priority(row: &Row) -> Result<i64, String> {
    int(row, "priority", -9999, 9999)
}

fn own_priority_row(value: &Value) -> Result<OwnPriorityRow, String> {
    let row = object(value)?;
    Ok(OwnPriorityRow {
        slot: int(row, "slot", 0, 3)?,
        index: int(row, "move", 1, 9)?,
        mega: flag(row, "mega")?,
        answer: answer(
            row,
            &["slot", "move", "mega"],
            &["priority"],
            &ALL_REASONS,
            priority,
        )?,
    })
}

fn foe_priority_row(value: &Value) -> Result<FoePriorityRow<'_>, String> {
    let row = object(value)?;
    Ok(FoePriorityRow {
        foe: int(row, "foe", 1, 9)?,
        name: name(row, "move")?,
        answer: answer(row, &["foe", "move"], &["priority"], &ALL_REASONS, priority)?,
    })
}

fn success(row: &Row) -> Result<Success, String> {
    int(row, "precondition_ppm", 0, PPM_MAX)?;
    int(row, "hit_ppm", 0, PPM_MAX)?;
    Ok(Success {
        precondition: row
            .get("precondition")
            .and_then(Value::as_str)
            .and_then(Precondition::parse)
            .ok_or("a candidate_features field precondition is not a precondition")?,
        success_ppm: int(row, "success_ppm", 0, PPM_MAX)?,
    })
}

fn outcome_row(value: &Value) -> Result<OutcomeRow<'_>, String> {
    let row = object(value)?;
    let action = match row.get("action").and_then(Value::as_str) {
        Some("switch") => Action::Switch,
        Some("move") => Action::Move,
        _ => return Err("a candidate_features field action is not an action".to_owned()),
    };
    let foe_move = match row.get("foe_move") {
        Some(Value::Null) => None,
        Some(other) => Some(
            word(other)
                .ok_or_else(|| "a candidate_features field foe_move is not a move id".to_owned())?,
        ),
        None => return Err("a candidate_features row has no foe_move".to_owned()),
    };
    Ok(OutcomeRow {
        slot: int(row, "slot", 0, 3)?,
        index: int(row, "move", 1, 9)?,
        target: int(row, "target", -9, 9)?,
        mega: flag(row, "mega")?,
        action,
        foe_move,
        assumed: flag(row, "assumed")?,
        answer: answer(
            row,
            &[
                "slot", "move", "target", "mega", "action", "foe_move", "assumed",
            ],
            &["precondition", "precondition_ppm", "hit_ppm", "success_ppm"],
            &DAMAGE_REASONS,
            success,
        )?,
    })
}

/// The rows of one array, at most `max` of them.
fn array<'v, T>(
    top: &'v Row,
    key: &str,
    max: usize,
    read: impl Fn(&'v Value) -> Result<T, String>,
) -> Result<Option<Vec<T>>, String> {
    let Some(value) = top.get(key) else {
        return Ok(None);
    };
    let list = value
        .as_array()
        .filter(|list| list.len() <= max)
        .ok_or_else(|| {
            format!("a candidate_features array {key} is not a list within its bound")
        })?;
    list.iter()
        .map(read)
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
}

/// The `candidate_features` object of a `probe-outcome/1` query.
///
/// # Errors
/// A message that names the rule the object breaks (never a value of it).
pub fn parse(value: &Value) -> Result<Parsed<'_>, String> {
    let top = object(value)?;
    let known = [
        "feature_set",
        "feature_set_hash",
        "rows",
        "threats",
        "speeds",
        "own_priorities",
        "foe_priorities",
        "outcomes",
    ];
    if top.keys().any(|key| !known.contains(&key.as_str())) {
        return Err("candidate_features has a field the feature set lacks".to_owned());
    }
    let text = |key: &str| {
        top.get(key)
            .and_then(Value::as_str)
            .ok_or_else(|| format!("candidate_features has no text field {key}"))
    };
    let hash = text("feature_set_hash")?;
    if hash.len() != 64 || !hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err(
            "candidate_features.feature_set_hash is not 64 lowercase hex digits".to_owned(),
        );
    }
    Ok(Parsed {
        feature_set: text("feature_set")?,
        hash,
        rows: array(top, "rows", MAX_FEATURE_ROWS, damage_row)?
            .ok_or("candidate_features has no rows")?,
        threats: array(top, "threats", MAX_THREATS, threat_row)?,
        speeds: array(top, "speeds", MAX_SPEEDS, speed_row)?,
        own_priorities: array(top, "own_priorities", MAX_OWN_PRIORITIES, own_priority_row)?,
        foe_priorities: array(top, "foe_priorities", MAX_FOE_PRIORITIES, foe_priority_row)?,
        outcomes: array(top, "outcomes", MAX_OUTCOMES, outcome_row)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const HASH: &str = "c0ba696100000000000000000000000000000000000000000000000000000000";

    fn computed_damage() -> Value {
        json!({"kind": "computed", "slot": 0, "move": 1, "target": 1, "mega": false,
               "mean_ppm": 5, "max_ppm": 9, "min_ppm": 1, "ohko_rolls": null})
    }

    fn object_with(extra: &[(&str, Value)]) -> Value {
        let mut base = json!({"feature_set": "probe-outcome/1", "feature_set_hash": HASH,
                              "rows": []});
        for (key, value) in extra {
            base[*key] = value.clone();
        }
        base
    }

    fn full() -> Value {
        object_with(&[
            ("rows", json!([computed_damage()])),
            (
                "threats",
                json!([{"kind": "unsupported", "own": 0, "mega": true, "foe": 2,
                        "move": "tackle", "reason": "history_unknown"}]),
            ),
            (
                "speeds",
                json!([{"kind": "computed", "own": 1, "mega": false, "foe": 1,
                        "relation": "tie"},
                       {"kind": "unsupported", "own": 1, "mega": true, "foe": 1,
                        "reason": "unqueueable"}]),
            ),
            (
                "own_priorities",
                json!([{"kind": "computed", "slot": 0, "move": 2, "mega": false,
                        "priority": -7}]),
            ),
            (
                "foe_priorities",
                json!([{"kind": "unsupported", "foe": 1, "move": "tackle",
                        "reason": "fractional_priority"}]),
            ),
            (
                "outcomes",
                json!([{"kind": "computed", "slot": 0, "move": 1, "target": -1, "mega": false,
                        "action": "switch", "foe_move": null, "assumed": false,
                        "precondition": "chance", "precondition_ppm": 500_000,
                        "hit_ppm": 900_000, "success_ppm": 450_000},
                       {"kind": "unsupported", "slot": 0, "move": 1, "target": 0, "mega": true,
                        "action": "move", "foe_move": "protect", "assumed": true,
                        "reason": "random_effect"}]),
            ),
        ])
    }

    #[test]
    fn a_full_object_is_read_into_the_cores_rows() {
        let value = full();
        let parsed = parse(&value).unwrap();
        let features = parsed.features();
        assert_eq!(features.feature_set, "probe-outcome/1");
        assert_eq!(features.hash, HASH);
        assert_eq!(features.rows.len(), 1);
        assert_eq!(features.threats.unwrap().len(), 1);
        assert_eq!(features.speeds.unwrap().len(), 2);
        assert_eq!(features.own_priorities.unwrap().len(), 1);
        assert_eq!(features.foe_priorities.unwrap().len(), 1);
        let outcomes = features.outcomes.unwrap();
        assert_eq!(outcomes.len(), 2);
        assert_eq!(outcomes[0].foe_move, None);
        assert_eq!(outcomes[1].foe_move, Some("protect"));
        assert_eq!(
            outcomes[1].answer,
            Answer::Unsupported(Reason::RandomEffect)
        );
    }

    #[test]
    fn the_arrays_are_optional_but_the_rows_are_not() {
        let value = object_with(&[]);
        let parsed = parse(&value).unwrap();
        let features = parsed.features();
        assert!(features.threats.is_none() && features.outcomes.is_none());
        let mut bare = object_with(&[]);
        bare.as_object_mut().unwrap().remove("rows");
        assert_eq!(parse(&bare).unwrap_err(), "candidate_features has no rows");
    }

    fn refused(value: &Value) -> String {
        parse(value).unwrap_err()
    }

    #[test]
    fn the_top_level_is_closed() {
        assert_eq!(
            refused(&json!([])),
            "a candidate_features row is not an object"
        );
        for key in ["belief_threats", "belief_threats_refused", "extra"] {
            let value = object_with(&[(key, json!([]))]);
            assert_eq!(
                refused(&value),
                "candidate_features has a field the feature set lacks"
            );
        }
        let mut bare = object_with(&[]);
        bare.as_object_mut().unwrap().remove("feature_set");
        assert_eq!(
            refused(&bare),
            "candidate_features has no text field feature_set"
        );
        let upper = HASH.to_uppercase();
        let long = format!("{HASH}0");
        for hash in ["abc", upper.as_str(), long.as_str()] {
            let mut value = object_with(&[]);
            value["feature_set_hash"] = json!(hash);
            assert_eq!(
                refused(&value),
                "candidate_features.feature_set_hash is not 64 lowercase hex digits"
            );
        }
        let mut value = object_with(&[]);
        value["feature_set_hash"] = json!(5);
        assert_eq!(
            refused(&value),
            "candidate_features has no text field feature_set_hash"
        );
    }

    #[test]
    fn an_array_is_a_list_within_its_bound() {
        let value = object_with(&[("rows", json!(5))]);
        assert_eq!(
            refused(&value),
            "a candidate_features array rows is not a list within its bound"
        );
        let many = vec![computed_damage(); MAX_FEATURE_ROWS + 1];
        let value = object_with(&[("rows", Value::Array(many))]);
        assert_eq!(
            refused(&value),
            "a candidate_features array rows is not a list within its bound"
        );
        let at_the_bound = vec![computed_damage(); MAX_FEATURE_ROWS];
        let value = object_with(&[("rows", Value::Array(at_the_bound))]);
        assert!(parse(&value).is_ok());
    }

    fn one_row(mutate: impl Fn(&mut Value)) -> String {
        let mut row = computed_damage();
        mutate(&mut row);
        refused(&object_with(&[("rows", json!([row]))]))
    }

    #[test]
    fn a_row_is_closed_typed_and_in_range() {
        assert_eq!(
            one_row(|r| *r = json!(3)),
            "a candidate_features row is not an object"
        );
        assert_eq!(
            one_row(|r| r["extra"] = json!(1)),
            "a candidate_features row has other fields than its kind's"
        );
        assert_eq!(
            one_row(|r| {
                r.as_object_mut().unwrap().remove("min_ppm");
            }),
            "a candidate_features row has other fields than its kind's"
        );
        assert_eq!(
            one_row(|r| r["kind"] = json!("guess")),
            "a candidate_features row has no known kind"
        );
        assert_eq!(
            one_row(|r| r["slot"] = json!(4)),
            "a candidate_features field slot is not an integer in range"
        );
        assert_eq!(
            one_row(|r| r["slot"] = json!(1.0)),
            "a candidate_features field slot is not an integer in range"
        );
        assert_eq!(
            one_row(|r| r["mega"] = json!(1)),
            "a candidate_features field mega is not a boolean"
        );
        assert_eq!(
            one_row(|r| r["mean_ppm"] = json!(1_000_001)),
            "a candidate_features field mean_ppm is not an integer in range"
        );
        assert_eq!(
            one_row(|r| r["ohko_rolls"] = json!(17)),
            "a candidate_features field ohko_rolls is not an integer in range"
        );
        assert!(parse(&object_with(&[("rows", json!([{"kind": "unsupported", "slot": 0, "move": 1, "target": 1, "mega": false, "reason": "history_unknown"}]))])).is_ok());
    }

    #[test]
    fn an_unsupported_row_has_a_reason_of_its_enum() {
        let bad = |reason: Value| {
            refused(&object_with(&[(
                "rows",
                json!([{"kind": "unsupported", "slot": 0, "move": 1, "target": 1,
                        "mega": false, "reason": reason}]),
            )]))
        };
        let message = "a candidate_features row has a reason its kind lacks";
        assert_eq!(bad(json!("unqueueable")), message);
        assert_eq!(bad(json!("nonsense")), message);
        assert_eq!(bad(json!(4)), message);
    }

    fn array_row(key: &str, row: &Value) -> String {
        refused(&object_with(&[(key, json!([row]))]))
    }

    #[test]
    fn the_other_arrays_are_checked_like_the_rows() {
        let threat = |mutate: &dyn Fn(&mut Value)| {
            let mut row = json!({"kind": "computed", "own": 0, "mega": false, "foe": 1,
                "move": "tackle", "mean_ppm": 1, "max_ppm": 2, "min_ppm": 0, "ohko_rolls": 3});
            mutate(&mut row);
            array_row("threats", &row)
        };
        assert_eq!(
            threat(&|r| r["move"] = json!("Tackle")),
            "a candidate_features field move is not a move id"
        );
        assert_eq!(
            threat(&|r| r["move"] = json!("")),
            "a candidate_features field move is not a move id"
        );
        assert_eq!(
            threat(&|r| r["move"] = json!("a".repeat(65))),
            "a candidate_features field move is not a move id"
        );
        assert_eq!(
            threat(&|r| r["own"] = json!(6)),
            "a candidate_features field own is not an integer in range"
        );
        let speed = |mutate: &dyn Fn(&mut Value)| {
            let mut row = json!({"kind": "computed", "own": 0, "mega": false, "foe": 1,
                "relation": "tie"});
            mutate(&mut row);
            array_row("speeds", &row)
        };
        assert_eq!(
            speed(&|r| r["relation"] = json!("later")),
            "a candidate_features field relation is not a relation"
        );
        let own = |mutate: &dyn Fn(&mut Value)| {
            let mut row =
                json!({"kind": "computed", "slot": 0, "move": 1, "mega": false, "priority": 0});
            mutate(&mut row);
            array_row("own_priorities", &row)
        };
        assert_eq!(
            own(&|r| r["priority"] = json!(10000)),
            "a candidate_features field priority is not an integer in range"
        );
        let foe = |mutate: &dyn Fn(&mut Value)| {
            let mut row = json!({"kind": "computed", "foe": 1, "move": "tackle", "priority": 0});
            mutate(&mut row);
            array_row("foe_priorities", &row)
        };
        assert_eq!(
            foe(&|r| r["foe"] = json!(0)),
            "a candidate_features field foe is not an integer in range"
        );
    }

    #[test]
    fn an_outcome_row_is_closed_and_typed() {
        let outcome = |mutate: &dyn Fn(&mut Value)| {
            let mut row = json!({"kind": "computed", "slot": 0, "move": 1, "target": 1,
                "mega": false, "action": "move", "foe_move": "protect", "assumed": false,
                "precondition": "passes", "precondition_ppm": 1_000_000, "hit_ppm": 1_000_000,
                "success_ppm": 1_000_000});
            mutate(&mut row);
            array_row("outcomes", &row)
        };
        assert_eq!(
            outcome(&|r| r["action"] = json!("wait")),
            "a candidate_features field action is not an action"
        );
        assert_eq!(
            outcome(&|r| r["foe_move"] = json!(7)),
            "a candidate_features field foe_move is not a move id"
        );
        assert_eq!(
            outcome(&|r| {
                r.as_object_mut().unwrap().remove("foe_move");
            }),
            "a candidate_features row has no foe_move"
        );
        assert_eq!(
            outcome(&|r| r["precondition"] = json!("maybe")),
            "a candidate_features field precondition is not a precondition"
        );
        assert_eq!(
            outcome(&|r| r["precondition_ppm"] = json!(-1)),
            "a candidate_features field precondition_ppm is not an integer in range"
        );
        assert_eq!(
            outcome(&|r| r["hit_ppm"] = json!(2_000_000)),
            "a candidate_features field hit_ppm is not an integer in range"
        );
        assert_eq!(
            outcome(&|r| r["target"] = json!(-10)),
            "a candidate_features field target is not an integer in range"
        );
    }
}
