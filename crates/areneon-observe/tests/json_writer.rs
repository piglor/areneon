//! The core's streaming JCS writer against the std crate's JCS writer, which the shared vectors hold equal to
//! `canonical-json.ts` and Python (ADR-033 section 7): the bytes of a state tree are the same either way.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use areneon_observe::jcs::canonicalize;
use areneon_observe_core::json::JsonWriter;
use serde_json::{Value, json};

/// Write `value` with the core writer, keys in the order `canonicalize` sorts them (the callers' duty).
fn write(value: &Value, w: &mut JsonWriter<'_, String>) {
    match value {
        Value::Null => w.null().unwrap(),
        Value::Bool(b) => w.boolean(*b).unwrap(),
        Value::Number(n) => w.integer(n.as_i64().unwrap()).unwrap(),
        Value::String(s) => w.string(s).unwrap(),
        Value::Array(list) => {
            w.begin_array().unwrap();
            for item in list {
                write(item, w);
            }
            w.end_array().unwrap();
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            w.begin_object().unwrap();
            for key in keys {
                w.key(key).unwrap();
                write(&map[key], w);
            }
            w.end_object().unwrap();
        }
    }
}

#[test]
fn the_core_writer_equals_the_std_jcs_writer() {
    let docs = [
        json!(null),
        json!(true),
        json!(-9_007_199_254_740_991_i64),
        json!("a\"b\\c\u{8}\u{c}\n\r\t\u{1}\u{1f}\u{7f}\u{2028}\u{2029}\u{e9}\u{1f600}"),
        json!([]),
        json!({}),
        json!({"b": [1, 2, {"z": null, "a": "x"}], "a": {"y": false, "x": []}, "B": 0, "_": "u", "a1": 1}),
        json!({"turn": 3, "own": {"active": [null, "p1a"], "moves_revealed": ["protect", "fakeout"]}}),
    ];
    for doc in &docs {
        let mut out = String::new();
        {
            let mut w = JsonWriter::new(&mut out);
            write(doc, &mut w);
            w.finish().unwrap();
        }
        assert_eq!(out, canonicalize(doc).unwrap(), "{doc}");
    }
}
