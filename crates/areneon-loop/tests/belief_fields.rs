//! The native belief's field marginals, move model and Item Clause joint against the TypeScript ones.
//!
//! `fixtures/native-loop/belief-fields.json` (made by `packages/showdown-bridge/scripts/native-belief-fields-ref.ts`) holds
//! what `@areneon/opponent-model` gives for seeded inputs; every result must print the same, integer for integer.
#![allow(
    clippy::pedantic,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::collections::BTreeSet;
use std::path::PathBuf;

use areneon_loop::belief::fields::{
    Dist, Floor, ability_dist, item_dist, only, spread_dist, uniform_dist, weight_of,
};
use areneon_loop::belief::item_clause::{
    ClauseWeights, ItemColumn, clause_tables, solve_columns, solve_item_clause,
};
use areneon_loop::belief::moves::move_model;
use areneon_loop::belief::prior::{MoveList, Spread, Weighted};
use num_bigint::BigInt;
use serde_json::Value;

fn fixture() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/native-loop/belief-fields.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn int(value: &Value) -> i64 {
    value.as_i64().unwrap()
}

fn big(value: &Value) -> BigInt {
    value.as_str().unwrap().parse().unwrap()
}

fn strings(value: &Value) -> Vec<String> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_str().unwrap().to_owned())
        .collect()
}

fn weighted(value: &Value) -> Vec<Weighted> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|e| Weighted {
            id: e["id"].as_str().unwrap().to_owned(),
            weight: int(&e["weight"]),
        })
        .collect()
}

fn floor(case: &Value) -> Option<Floor> {
    let ppm = int(&case["floor_ppm"]);
    (ppm != 0).then(|| Floor {
        denominator: int(&case["denominator"]),
        ppm,
    })
}

fn shown<T: Clone>(dist: &Dist<T>, id: impl Fn(&T) -> Value) -> Value {
    serde_json::json!({
        "total": dist.total.to_string(),
        "options": dist.options.iter().map(|o| serde_json::json!([id(&o.id), o.weight.to_string()])).collect::<Vec<_>>(),
    })
}

#[test]
fn the_distributions_are_the_bridges() {
    let cases = fixture()["distributions"].as_array().unwrap().clone();
    assert!(cases.len() >= 100);
    for (at, case) in cases.iter().enumerate() {
        let got = match case["kind"].as_str().unwrap() {
            "ability" => shown(
                &ability_dist(
                    &weighted(&case["entries"]),
                    int(&case["residual"]),
                    &strings(&case["pool"]),
                    floor(case),
                ),
                |id| Value::from(id.clone()),
            ),
            "item" => shown(
                &item_dist(
                    &case["entries"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|e| Weighted {
                            id: e["id"].as_str().unwrap().to_owned(),
                            weight: int(&e["weight"]),
                        })
                        .collect::<Vec<_>>(),
                    int(&case["none"]),
                    int(&case["residual"]),
                    &strings(&case["items"]),
                    &strings(&case["left_out"])
                        .into_iter()
                        .collect::<BTreeSet<_>>(),
                    floor(case),
                ),
                |id| id.clone().map_or(Value::Null, Value::from),
            ),
            "spread" => {
                let spreads: Vec<Spread> = case["entries"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|e| {
                        let p = &e["stat_points"];
                        Spread {
                            nature: e["nature"].as_str().unwrap().to_owned(),
                            stat_points: ["hp", "atk", "def", "spa", "spd", "spe"]
                                .map(|k| int(&p[k])),
                            weight: int(&e["weight"]),
                        }
                    })
                    .collect();
                shown(
                    &spread_dist(&spreads, int(&case["residual"]), floor(case)),
                    |id| Value::from(id.clone()),
                )
            }
            "uniform" => shown(&uniform_dist(&strings(&case["pool"])), |id| {
                Value::from(id.clone())
            }),
            other => panic!("kind {other}"),
        };
        assert_eq!(got, case["result"], "distribution {at}");
    }
}

#[test]
fn a_single_option_holds_all_the_weight() {
    let d = only("x".to_owned());
    assert_eq!(d.total, BigInt::from(1));
    assert_eq!(weight_of(&d, &"x".to_owned()), BigInt::from(1));
    assert_eq!(weight_of(&d, &"y".to_owned()), BigInt::from(0));
}

#[test]
fn the_move_models_are_the_bridges() {
    let cases = fixture()["moves"].as_array().unwrap().clone();
    assert!(cases.len() >= 50);
    let mut nulls = 0;
    for (at, case) in cases.iter().enumerate() {
        let m = &case["moves"];
        let list = MoveList {
            denominator: int(&m["denominator"]),
            slots: int(&m["slots"]),
            entries: m["entries"]
                .as_array()
                .unwrap()
                .iter()
                .map(|e| Weighted {
                    id: e["id"].as_str().unwrap().to_owned(),
                    weight: int(&e["inclusion"]),
                })
                .collect(),
            empty_slots: int(&m["empty_slots"]),
            residual: int(&m["residual"]),
            unmapped: 0,
        };
        let exact = case["exact_size"].as_u64().map(|n| n as usize);
        let got = move_model(
            &list,
            &strings(&case["pool"]),
            &strings(&case["revealed"]),
            exact,
            int(&case["floor_ppm"]),
        );
        let want = &case["result"];
        let Some(fit) = got else {
            assert!(want.is_null(), "move case {at} is null here only");
            nulls += 1;
            continue;
        };
        assert_eq!(
            fit.likelihood.to_string(),
            want["likelihood"],
            "likelihood {at}"
        );
        assert_eq!(
            fit.count_mass.to_string(),
            want["count_mass"],
            "count mass {at}"
        );
        assert_eq!(fit.count_listed, want["count_listed"], "count listed {at}");
        assert_eq!(
            serde_json::json!(fit.model.forced),
            want["forced"],
            "forced {at}"
        );
        assert_eq!(
            serde_json::json!(fit.model.revealed),
            want["revealed"],
            "revealed {at}"
        );
        assert_eq!(
            serde_json::json!(
                fit.model
                    .candidates
                    .iter()
                    .map(|(id, w)| serde_json::json!([id, w.to_string()]))
                    .collect::<Vec<_>>()
            ),
            want["candidates"],
            "candidates {at}"
        );
        assert_eq!(
            serde_json::json!(
                fit.model
                    .outcomes
                    .iter()
                    .map(|o| serde_json::json!([o.size, o.weight.to_string()]))
                    .collect::<Vec<_>>()
            ),
            want["outcomes"],
            "outcomes {at}"
        );
        assert_eq!(
            serde_json::json!(
                fit.model
                    .inclusion
                    .iter()
                    .map(|(id, p)| serde_json::json!([id, p.to_string()]))
                    .collect::<Vec<_>>()
            ),
            want["inclusion"],
            "inclusion {at}"
        );
    }
    assert!(nulls > 0, "the fixture holds impossible reveals");
}

#[test]
fn the_item_clause_joint_is_the_bridges() {
    let cases = fixture()["clause"].as_array().unwrap().clone();
    assert!(cases.len() >= 30);
    for (at, case) in cases.iter().enumerate() {
        let rows = |v: &Value| -> Vec<Vec<BigInt>> {
            v.as_array()
                .unwrap()
                .iter()
                .map(|row| row.as_array().unwrap().iter().map(big).collect())
                .collect()
        };
        let w = ClauseWeights {
            items: rows(&case["items"]),
            none: case["none"].as_array().unwrap().iter().map(big).collect(),
        };
        let got = solve_item_clause(&w, case["enforce"].as_bool().unwrap()).unwrap();
        assert_eq!(got.normaliser, big(&case["normaliser"]), "normaliser {at}");
        assert_eq!(got.items, rows(&case["result_items"]), "items {at}");
        assert_eq!(
            got.none,
            case["result_none"]
                .as_array()
                .unwrap()
                .iter()
                .map(big)
                .collect::<Vec<_>>(),
            "none {at}"
        );
    }
}

/// The sums over columns of equal items are those of the DP over the items one by one, whatever the items share.
#[test]
fn equal_items_as_one_column_give_the_sums_of_the_tables() {
    let mut state = 7u64;
    let mut below = |n: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % n
    };
    for case in 0..60 {
        let slots = usize::try_from(1 + below(7)).unwrap();
        let m = usize::try_from(below(25)).unwrap();
        // Few values make many equal items and zeros; large ones make every item its own column.
        let span = [2, 3, 1 << 30][case % 3];
        let mut draw = |n: usize| -> Vec<BigInt> {
            (0..n)
                .map(|_| BigInt::from(below(span)) * BigInt::from(below(span)))
                .collect()
        };
        let w = ClauseWeights {
            items: (0..slots).map(|_| draw(m)).collect(),
            none: draw(slots),
        };
        let tables = clause_tables(&w).unwrap();
        let got = solve_item_clause(&w, true).unwrap();
        let full = (1usize << slots) - 1;
        assert_eq!(got.normaliser, tables.backward[0][full], "case {case}");
        for i in 0..slots {
            let mut held = BigInt::from(0);
            for k in 0..m {
                let joint: BigInt = (0..=full)
                    .filter(|mask| mask & (1 << i) == 0)
                    .map(|mask| {
                        &tables.forward[k][mask]
                            * &w.items[i][k]
                            * &tables.backward[k + 1][full & !mask & !(1 << i)]
                    })
                    .sum();
                assert_eq!(got.items[i][k], joint, "case {case} slot {i} item {k}");
                held += joint;
            }
            assert_eq!(got.none[i], &got.normaliser - held, "case {case} slot {i}");
        }
    }
}

#[test]
fn an_oversized_or_ragged_joint_is_refused() {
    let one = BigInt::from(1);
    let too_many = ClauseWeights {
        items: vec![vec![one.clone()]; 11],
        none: vec![one.clone(); 11],
    };
    assert!(clause_tables(&too_many).is_err());
    assert!(solve_item_clause(&too_many, true).is_err());
    let ragged = ClauseWeights {
        items: vec![vec![one.clone(), one.clone()], vec![one.clone()]],
        none: vec![one.clone(); 2],
    };
    assert!(solve_item_clause(&ragged, true).is_err());
    let short = ClauseWeights {
        items: vec![vec![one.clone()]],
        none: vec![one.clone(); 2],
    };
    assert!(solve_item_clause(&short, false).is_err());
    let column = ItemColumn {
        weights: vec![one.clone()],
        count: 1,
    };
    assert!(solve_columns(&[column], &[one.clone(), one], true).is_err());
}
