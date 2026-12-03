//! The Rust twin of the world-facts reference (ADR-033 step A2c): the records the TypeScript driver writes (the facts
//! before each `|request|` line, or the reader's refusal, the stream ending at the first one), made by the core's
//! [`WorldReader`].

#![allow(clippy::result_large_err)]

use crate::history_driver::Record;
use areneon_observe_core::json::JsonWriter;
use areneon_observe_core::world::{FactsError, WorldData, WorldReader};
use serde_json::{Value, json};

/// The reviewed engine data of the reference (`data.json` of the world-facts gate fixtures), owned.
#[derive(Debug, Clone)]
pub struct OwnedWorldData {
    value: Value,
}

/// Where the gate's engine data lives, relative to the repository root.
pub const DATA_FILE: &str = "fixtures/native-observation/world-facts/data.json";
/// The same, as the driver loads it.
pub const WORLD_DATA_FILE: &str = DATA_FILE;

/// The reference's `toId`.
fn to_id(text: &str) -> String {
    text.chars()
        .flat_map(char::to_lowercase)
        .filter(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        .collect()
}

fn refs(list: &[String]) -> Vec<&str> {
    list.iter().map(String::as_str).collect()
}

impl OwnedWorldData {
    /// Read the data from its JSON document.
    ///
    /// # Errors
    /// A field is missing or not of the shape the reference's `WorldFactsData` has.
    pub fn new(value: Value) -> Result<Self, String> {
        let data = OwnedWorldData { value };
        data.with(|_| ())?;
        Ok(data)
    }

    fn strings(&self, key: &str, optional: bool) -> Result<Vec<String>, String> {
        let Some(found) = self.value.get(key) else {
            return if optional {
                Ok(Vec::new())
            } else {
                Err(format!("data: no {key}"))
            };
        };
        found
            .as_array()
            .ok_or_else(|| format!("data: {key} is not a list"))?
            .iter()
            .map(|v| {
                v.as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| format!("data: {key} holds a non-string"))
            })
            .collect()
    }

    /// Run `f` with the borrowed form of the data.
    ///
    /// # Errors
    /// The data is malformed.
    pub fn with<R>(&self, f: impl FnOnce(&WorldData<'_>) -> R) -> Result<R, String> {
        let stall = self.strings("stall_moves", false)?;
        let terrains = self.strings("terrains", false)?;
        let swap = self.strings("swap_side_conditions", false)?;
        let actions: Vec<String> = self
            .strings("action_sources", false)?
            .iter()
            .map(|s| to_id(s))
            .collect();
        let partial = self.strings("partial_trap_moves", false)?;
        let ally = self.strings("ally_side_moves", true)?;
        let toxic = self
            .value
            .get("toxic_stage_max")
            .and_then(Value::as_i64)
            .ok_or("data: toxic_stage_max is not an integer")?;
        let data = WorldData {
            stall_moves: &refs(&stall),
            terrains: &refs(&terrains),
            swap_side_conditions: &refs(&swap),
            toxic_stage_max: toxic,
            action_source_ids: &refs(&actions),
            partial_trap_moves: &refs(&partial),
            ally_side_moves: &refs(&ally),
        };
        Ok(f(&data))
    }
}

fn refusal_record(index: usize, class: &str, message: &str, line: Option<usize>) -> Record {
    let value =
        json!({"index": index, "refusal": {"class": class, "message": message, "line": line}});
    Record {
        index,
        jcs: crate::jcs::canonicalize(&value).unwrap_or_default(),
    }
}

/// The records the reference driver gives for `seat`'s `lines`.
#[must_use]
pub fn records(seat: &str, lines: &[String], data: &WorldData<'_>) -> Vec<Record> {
    // `ownChannel`: a seat other than p1 or p2 is refused first, at line 0 with no line of its own.
    let player = match seat {
        "p1" => 0,
        "p2" => 1,
        _ => 2,
    };
    let Ok(mut reader) = WorldReader::new(player, data) else {
        return vec![refusal_record(
            0,
            "WorldFactsError",
            "world-facts: bad_player",
            None,
        )];
    };
    // `ownChannel`: every line starts with `|` and none is a `|split` marker.
    for (index, line) in lines.iter().enumerate() {
        let code = if !line.starts_with('|') {
            Some("malformed_line")
        } else if line == "|split" || line.starts_with("|split|") {
            Some("secret_marker")
        } else {
            None
        };
        if let Some(code) = code {
            let message = format!("world-facts: {code} at line {index}");
            return vec![refusal_record(
                index,
                "WorldFactsError",
                &message,
                Some(index),
            )];
        }
    }
    let mut out = Vec::new();
    for (index, line) in lines.iter().enumerate() {
        if line.starts_with("|request|") {
            let mut text = String::new();
            let result = {
                let mut writer = JsonWriter::new(&mut text);
                reader
                    .write_facts(&mut writer)
                    .and_then(|()| writer.finish().map_err(FactsError::Write))
            };
            match result {
                Ok(()) => {
                    out.push(Record {
                        index,
                        jcs: format!("{{\"index\":{index},\"value\":{text}}}"),
                    });
                }
                Err(FactsError::Refused(refusal)) => {
                    out.push(refusal_record(
                        index,
                        refusal.class,
                        refusal.message(),
                        Some(refusal.line),
                    ));
                    return out;
                }
                Err(FactsError::Write(error)) => {
                    let message = format!("world-facts writer: {error:?}");
                    out.push(refusal_record(index, "WriterError", &message, Some(index)));
                    return out;
                }
            }
        }
        reader.feed(line);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn data() -> OwnedWorldData {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let text = std::fs::read_to_string(root.join(DATA_FILE)).unwrap();
        OwnedWorldData::new(serde_json::from_str(&text).unwrap()).unwrap()
    }

    fn run(seat: &str, list: &[&str]) -> Vec<Value> {
        let lines: Vec<String> = list.iter().map(|l| (*l).to_owned()).collect();
        data()
            .with(|d| records(seat, &lines, d))
            .unwrap()
            .iter()
            .map(Record::value)
            .collect()
    }

    #[test]
    fn a_seat_other_than_p1_or_p2_is_refused_at_line_zero_with_no_line() {
        let got = run("p3", &["no bar", "|split|p1"]);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0]["index"], 0);
        assert_eq!(got[0]["refusal"]["class"], "WorldFactsError");
        assert_eq!(got[0]["refusal"]["message"], "world-facts: bad_player");
        assert!(got[0]["refusal"]["line"].is_null());
    }

    #[test]
    fn the_channel_check_refuses_a_line_without_a_bar_or_a_split_marker() {
        let got = run("p1", &["|turn|1", "no bar"]);
        assert_eq!(
            got[0]["refusal"]["message"],
            "world-facts: malformed_line at line 1"
        );
        let got = run("p2", &["|split|p1"]);
        assert_eq!(
            got[0]["refusal"]["message"],
            "world-facts: secret_marker at line 0"
        );
    }

    #[test]
    fn facts_before_each_request_and_a_refusal_ends_the_stream() {
        let got = run(
            "p1",
            &[
                "|switch|p1a: A|x",
                "|switch|p2a: B|x",
                "|turn|1",
                "|move|p1a: A|Tackle|p2a: B",
                "|request|{}",
                "|replace|p2a: B|x",
                "|request|{}",
                "|request|{}",
            ],
        );
        assert_eq!(got.len(), 2);
        assert_eq!(got[0]["value"]["own"]["active"]["a"]["last_move"], "tackle");
        assert_eq!(got[0]["value"]["world_facts_format"], "world-facts/5");
        assert_eq!(
            got[1]["refusal"]["message"],
            "world-facts: illusion_replace at line 5"
        );
        let got = run(
            "p1",
            &[
                "|switch|p1a: A|x",
                "|move|p1a: A|Protect|p1a: A",
                "|request|{}",
            ],
        );
        assert_eq!(
            got[0]["refusal"]["message"],
            "world-facts: stall_unresolved at line 1"
        );
    }

    #[test]
    fn the_data_reader_refuses_a_malformed_document() {
        assert!(OwnedWorldData::new(json!({})).is_err());
        assert!(OwnedWorldData::new(json!({"stall_moves": [1]})).is_err());
        assert!(OwnedWorldData::new(json!({"stall_moves": "x"})).is_err());
    }
}
