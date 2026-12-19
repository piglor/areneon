//! The `opponent_sheet` block of a query, read into the core's typed slots.
//!
//! The shape is the contract's (`packages/schema/contracts/v1/opponent-sheet.schema.json`) and is closed: an unknown or
//! missing field, a value of another type, a value outside its range, a word the contract's enums lack or an array past
//! its bound is refused (the query becomes the crash refusal of the encoder, as the reference's subset states it:
//! `scripts/native_encoder_subset.py`). A block with fewer slots than the opponent has previewed is no shape problem:
//! it is the encoder's own refusal. A message names a rule, never a value.

use areneon_observe_core::encoder::options::hash_of;
use areneon_observe_core::encoder::sheet::{
    REFUSALS, SOURCES, Sheet, SheetEntry, SheetField, SheetSlot,
};
use serde_json::{Map, Value};

type Row = Map<String, Value>;

/// The most slots a block holds (the contract's `maxItems`).
pub const MAX_SLOTS: usize = 8;
/// The most entries a field holds.
pub const MAX_ENTRIES: usize = 8;
/// The longest entry id.
const MAX_ID: usize = 55;
/// The longest species id (the contract's bound).
const MAX_WORD: usize = 64;
/// The most a ppm value can be.
const PPM_MAX: i64 = 1_000_000;
/// The sources a slot's `brought_source` may be (`sheet` is for the fields).
const BROUGHT_SOURCES: [&str; 3] = ["revealed", "predicted", "unknown"];
/// The kinds of a block's source.
const KINDS: [&str; 4] = [
    "engine-sheet",
    "belief",
    "revealed-only",
    "oracle-diagnostic",
];

/// One field as read: its source, entries and `other` share.
#[derive(Debug)]
struct RawField<'v> {
    source: usize,
    entries: Vec<SheetEntry<'v>>,
    other_ppm: i64,
}

impl RawField<'_> {
    fn field(&self) -> SheetField<'_> {
        SheetField {
            source: self.source,
            entries: &self.entries,
            other_ppm: self.other_ppm,
        }
    }
}

/// One slot as read.
#[derive(Debug)]
struct RawSlot<'v> {
    species: &'v str,
    brought_ppm: i64,
    brought_source: usize,
    /// Item, ability, nature, moves.
    fields: [RawField<'v>; 4],
}

/// An `opponent_sheet` block as the core reads it, borrowing the ids from the JSON it was read from.
#[derive(Debug)]
pub struct Parsed<'v> {
    hash: &'v str,
    refusal: Option<usize>,
    slots: Vec<RawSlot<'v>>,
}

impl Parsed<'_> {
    /// The slots as the core's input; [`Parsed::sheet`] borrows them.
    #[must_use]
    pub fn slots(&self) -> Vec<SheetSlot<'_>> {
        self.slots
            .iter()
            .map(|slot| {
                let [item, ability, nature, moves] = &slot.fields;
                SheetSlot {
                    species: slot.species,
                    brought_ppm: slot.brought_ppm,
                    brought_source: slot.brought_source,
                    item: item.field(),
                    ability: ability.field(),
                    nature: nature.field(),
                    moves: moves.field(),
                }
            })
            .collect()
    }

    /// The block as the core's input, over the slots [`Parsed::slots`] gave.
    #[must_use]
    pub fn sheet<'s>(&'s self, slots: &'s [SheetSlot<'s>]) -> Sheet<'s> {
        Sheet {
            hash: self.hash,
            refusal: self.refusal,
            slots,
        }
    }
}

fn object(value: &Value) -> Result<&Row, String> {
    value
        .as_object()
        .ok_or_else(|| "an opponent_sheet part is not an object".to_owned())
}

/// The object has exactly these keys.
fn exact(row: &Row, keys: &[&str]) -> Result<(), String> {
    if row.len() == keys.len() && keys.iter().all(|key| row.contains_key(*key)) {
        Ok(())
    } else {
        Err("an opponent_sheet part has other fields than its kind's".to_owned())
    }
}

fn int(row: &Row, key: &str, low: i64, high: i64) -> Result<i64, String> {
    row.get(key)
        .and_then(Value::as_i64)
        .filter(|n| (low..=high).contains(n))
        .ok_or_else(|| format!("an opponent_sheet field {key} is not an integer in range"))
}

/// An id of at most `longest` bytes: `^[a-z0-9]+$`.
fn id_of(value: &Value, longest: usize) -> Option<&str> {
    value.as_str().filter(|text| {
        (1..=longest).contains(&text.len())
            && text
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
    })
}

/// A species id: at most 64 bytes (the contract's bound; a species is never hashed).
fn word(value: &Value) -> Option<&str> {
    id_of(value, MAX_WORD)
}

/// An entry id: at most 55 bytes (the native hash of a nature takes no more).
fn entry_word(value: &Value) -> Option<&str> {
    id_of(value, MAX_ID)
}

/// The position of the word `value` among `list`.
fn choice(value: Option<&Value>, list: &[&str], key: &str) -> Result<usize, String> {
    value
        .and_then(Value::as_str)
        .and_then(|text| list.iter().position(|known| *known == text))
        .ok_or_else(|| format!("an opponent_sheet field {key} is not a word of its enum"))
}

/// The source word of a field, as an index into the core's [`SOURCES`].
fn source_of(row: &Row, key: &str, allowed: &[&str]) -> Result<usize, String> {
    let at = choice(row.get(key), allowed, key)?;
    let text = allowed.get(at).copied().unwrap_or_default();
    SOURCES
        .iter()
        .position(|known| *known == text)
        .ok_or_else(|| format!("an opponent_sheet field {key} is not a word of its enum"))
}

fn entries<'v>(
    field: &'v Row,
    weight: &str,
    nullable: bool,
) -> Result<Vec<SheetEntry<'v>>, String> {
    let list = field
        .get("entries")
        .and_then(Value::as_array)
        .filter(|list| list.len() <= MAX_ENTRIES)
        .ok_or_else(|| {
            "an opponent_sheet field entries is not a list within its bound".to_owned()
        })?;
    list.iter()
        .map(|entry| {
            let row = object(entry)?;
            exact(row, &["id", weight])?;
            let id = match row.get("id") {
                Some(Value::Null) if nullable => None,
                Some(found) => Some(
                    entry_word(found)
                        .ok_or_else(|| "an opponent_sheet entry id is not an id".to_owned())?,
                ),
                None => return Err("an opponent_sheet entry has no id".to_owned()),
            };
            Ok(SheetEntry {
                id,
                ppm: int(row, weight, 1, PPM_MAX)?,
            })
        })
        .collect()
}

/// One entry field: `name` is `moves` for the move field (inclusion shares and `slots_known`, no `other` share).
fn field<'v>(slot: &'v Row, name: &str) -> Result<RawField<'v>, String> {
    let row = slot
        .get(name)
        .ok_or_else(|| "an opponent_sheet slot has no such field".to_owned())
        .and_then(object)?;
    let moves = name == "moves";
    exact(
        row,
        &[
            "source",
            "entries",
            if moves { "slots_known" } else { "other_ppm" },
        ],
    )?;
    let other_ppm = if moves {
        int(row, "slots_known", 0, 4)?;
        0
    } else {
        int(row, "other_ppm", 0, PPM_MAX)?
    };
    Ok(RawField {
        source: source_of(row, "source", &SOURCES)?,
        entries: entries(
            row,
            if moves { "inclusion_ppm" } else { "ppm" },
            name == "item",
        )?,
        other_ppm,
    })
}

fn slot(value: &Value) -> Result<RawSlot<'_>, String> {
    let row = object(value)?;
    exact(
        row,
        &[
            "species",
            "brought_ppm",
            "brought_source",
            "item",
            "ability",
            "nature",
            "moves",
        ],
    )?;
    Ok(RawSlot {
        species: row
            .get("species")
            .and_then(word)
            .ok_or_else(|| "an opponent_sheet slot species is not an id".to_owned())?,
        brought_ppm: int(row, "brought_ppm", 0, PPM_MAX)?,
        brought_source: source_of(row, "brought_source", &BROUGHT_SOURCES)?,
        fields: [
            field(row, "item")?,
            field(row, "ability")?,
            field(row, "nature")?,
            field(row, "moves")?,
        ],
    })
}

/// The block of a query.
///
/// # Errors
/// The block is not of the contract's closed shape.
pub fn parse(value: &Value) -> Result<Parsed<'_>, String> {
    let block = object(value)?;
    exact(block, &["source", "slots"])?;
    let source = block.get("source").ok_or("no source").and_then(|v| {
        v.as_object()
            .ok_or("an opponent_sheet source is not an object")
    })?;
    let allowed = |key: &str| ["kind", "hash", "refusal"].contains(&key);
    if !source.keys().all(|key| allowed(key)) {
        return Err("an opponent_sheet source has other fields than its kind's".to_owned());
    }
    choice(source.get("kind"), &KINDS, "kind")?;
    let hash = source
        .get("hash")
        .and_then(Value::as_str)
        .filter(|text| hash_of(text).is_some())
        .ok_or("an opponent_sheet source hash is not a feature set hash")?;
    let refusal = match source.get("refusal") {
        None => None,
        Some(found) => Some(choice(Some(found), &REFUSALS, "refusal")?),
    };
    let slots = block
        .get("slots")
        .and_then(Value::as_array)
        .filter(|list| list.len() <= MAX_SLOTS)
        .ok_or("an opponent_sheet slots is not a list within its bound")?;
    Ok(Parsed {
        hash,
        refusal,
        slots: slots.iter().map(slot).collect::<Result<_, _>>()?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    type Change = Box<dyn Fn(&mut Value)>;

    const HASH: &str = "c0ba696100000000000000000000000000000000000000000000000000000000";

    fn slot() -> Value {
        json!({
            "species": "altaria",
            "brought_ppm": 500_000,
            "brought_source": "predicted",
            "item": {"source": "sheet", "entries": [{"id": null, "ppm": 5}, {"id": "leftovers", "ppm": 4}], "other_ppm": 7},
            "ability": {"source": "revealed", "entries": [{"id": "intimidate", "ppm": 1_000_000}], "other_ppm": 0},
            "nature": {"source": "unknown", "entries": [], "other_ppm": 0},
            "moves": {"source": "predicted", "entries": [{"id": "surf", "inclusion_ppm": 9}], "slots_known": 2},
        })
    }

    fn block() -> Value {
        json!({"source": {"kind": "belief", "hash": HASH}, "slots": [slot()]})
    }

    #[test]
    fn a_block_of_the_contracts_shape_is_read() {
        let value = block();
        let parsed = parse(&value).unwrap();
        let slots = parsed.slots();
        let sheet = parsed.sheet(&slots);
        assert_eq!(sheet.hash, HASH);
        assert_eq!(sheet.refusal, None);
        assert_eq!(sheet.slots.len(), 1);
        let first = sheet.slots[0];
        assert_eq!(first.species, "altaria");
        assert_eq!(first.brought_source, 2);
        assert_eq!(first.item.source, 0);
        assert_eq!(first.item.entries.len(), 2);
        assert_eq!(first.item.entries[0].id, None);
        assert_eq!(first.item.other_ppm, 7);
        assert_eq!(first.moves.entries[0].ppm, 9);
        let mut refused = block();
        refused["source"]["refusal"] = json!("team_size");
        refused["slots"] = json!([]);
        let parsed = parse(&refused).unwrap();
        assert_eq!(parsed.sheet(&[]).refusal, Some(1));
    }

    #[test]
    fn an_id_of_55_bytes_is_read_and_one_of_56_is_not() {
        let mut value = block();
        value["slots"][0]["nature"]["entries"] = json!([{"id": "n".repeat(55), "ppm": 1}]);
        assert!(parse(&value).is_ok());
        value["slots"][0]["nature"]["entries"] = json!([{"id": "n".repeat(56), "ppm": 1}]);
        assert!(parse(&value).is_err());
        // A species is not hashed: its bound is the contract's 64.
        let mut value = block();
        value["slots"][0]["species"] = json!("s".repeat(64));
        assert!(parse(&value).is_ok());
        value["slots"][0]["species"] = json!("s".repeat(65));
        assert!(parse(&value).is_err());
    }

    #[test]
    fn every_other_shape_is_refused() {
        let broken: Vec<Change> = vec![
            Box::new(|b| *b = json!([])),
            Box::new(|b| b["extra"] = json!(1)),
            Box::new(|b| {
                b.as_object_mut().unwrap().remove("slots");
            }),
            Box::new(|b| b["source"] = json!([])),
            Box::new(|b| b["source"]["kind"] = json!("other")),
            Box::new(|b| b["source"]["kind"] = json!(5)),
            Box::new(|b| b["source"]["hash"] = json!("AB")),
            Box::new(|b| b["source"]["hash"] = json!(5)),
            Box::new(|b| b["source"]["refusal"] = json!("nope")),
            Box::new(|b| b["source"]["refusal"] = json!(null)),
            Box::new(|b| b["source"]["extra"] = json!(1)),
            Box::new(|b| {
                b["source"].as_object_mut().unwrap().remove("hash");
            }),
            Box::new(|b| b["slots"] = json!("none")),
            Box::new(|b| b["slots"] = json!(vec![slot(); 9])),
            Box::new(|b| b["slots"][0] = json!(7)),
            Box::new(|b| b["slots"][0]["species"] = json!("Altaria")),
            Box::new(|b| b["slots"][0]["species"] = json!("")),
            Box::new(|b| b["slots"][0]["species"] = json!(5)),
            Box::new(|b| b["slots"][0]["brought_ppm"] = json!(1_000_001)),
            Box::new(|b| b["slots"][0]["brought_ppm"] = json!(true)),
            Box::new(|b| b["slots"][0]["brought_ppm"] = json!(1.5)),
            Box::new(|b| b["slots"][0]["brought_source"] = json!("sheet")),
            Box::new(|b| b["slots"][0]["brought_source"] = json!(1)),
            Box::new(|b| b["slots"][0]["extra"] = json!(1)),
            Box::new(|b| b["slots"][0]["nature"] = json!(null)),
            Box::new(|b| {
                b["slots"][0].as_object_mut().unwrap().remove("item");
            }),
            Box::new(|b| b["slots"][0]["item"]["source"] = json!("other")),
            Box::new(|b| b["slots"][0]["item"]["other_ppm"] = json!(-1)),
            Box::new(|b| b["slots"][0]["item"]["entries"] = json!("none")),
            Box::new(|b| {
                b["slots"][0]["item"]["entries"] = json!(vec![json!({"id": "x", "ppm": 1}); 9]);
            }),
            Box::new(|b| b["slots"][0]["item"]["entries"] = json!([7])),
            Box::new(|b| {
                b["slots"][0]["nature"]["entries"] = json!([{"id": "n".repeat(56), "ppm": 1}]);
            }),
            Box::new(|b| b["slots"][0]["item"]["entries"] = json!([{"id": "x"}])),
            Box::new(|b| b["slots"][0]["item"]["entries"] = json!([{"ppm": 1}])),
            Box::new(|b| b["slots"][0]["item"]["entries"] = json!([{"id": "X", "ppm": 1}])),
            Box::new(|b| b["slots"][0]["item"]["entries"] = json!([{"id": "x", "ppm": 0}])),
            Box::new(|b| b["slots"][0]["ability"]["entries"] = json!([{"id": null, "ppm": 5}])),
            Box::new(|b| b["slots"][0]["moves"]["slots_known"] = json!(5)),
            Box::new(|b| b["slots"][0]["moves"]["entries"] = json!([{"id": "surf", "ppm": 5}])),
            Box::new(|b| b["slots"][0]["moves"]["other_ppm"] = json!(0)),
        ];
        for (at, change) in broken.iter().enumerate() {
            let mut value = block();
            change(&mut value);
            assert!(parse(&value).is_err(), "shape {at}");
        }
    }
}
