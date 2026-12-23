//! The Rust twin of the history-facts reference (ADR-033 step A2b): the records the TypeScript driver writes
//! (`{"index", "value"}` before each `|request|` line, or the reader's refusal, the stream ending at the first one),
//! made by the core's [`HistoryReader`]. The `|request|` JSON is parsed here (the core has no JSON parser) and only the
//! move ids of each position reach the reader, as `#request` in the reference reads them.

#![allow(clippy::result_large_err)]

use areneon_observe_core::history::{
    FactsError, HistoryData, HistoryReader, SlotCondition, StallCounter,
};
use areneon_observe_core::json::JsonWriter;
use serde_json::{Value, json};

/// The reviewed engine data of the reference (`data.json` of the gate fixtures), owned.
#[derive(Debug, Clone)]
pub struct OwnedData {
    value: Value,
}

/// Borrow every string of a list.
fn refs(list: &[String]) -> Vec<&str> {
    list.iter().map(String::as_str).collect()
}

/// The reference's `toId`.
fn to_id(text: &str) -> String {
    text.chars()
        .flat_map(char::to_lowercase)
        .filter(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        .collect()
}

impl OwnedData {
    /// Read the data from its JSON document.
    ///
    /// # Errors
    /// A field is missing or not of the shape the reference's `HistoryFactsData` has.
    pub fn new(value: Value) -> Result<Self, String> {
        let data = OwnedData { value };
        data.strings("stall_moves")?;
        data.with(|_| ())?;
        Ok(data)
    }

    /// A list of strings that the document may leave out (a format without such moves keeps its bytes).
    fn optional_strings(&self, key: &str) -> Result<Vec<String>, String> {
        if self.value.get(key).is_none() {
            return Ok(Vec::new());
        }
        self.strings(key)
    }

    /// The moves that check their accuracy on each hit, with the most hits each makes; the document may leave the list out.
    fn multiaccuracy(&self) -> Result<Vec<(String, i64)>, String> {
        self.counted("multiaccuracy_moves", "move", "hits")
    }

    /// The moves that take volatiles off their user (`{move, volatiles}` entries); the document may leave the list out.
    fn overwrites(&self) -> Result<Vec<(String, Vec<String>)>, String> {
        self.volatile_lists("volatile_overwrites", "move")
    }

    /// The field conditions whose start takes volatiles off the field (`{id, volatiles}` entries); the document may leave the list out.
    fn field_removals(&self) -> Result<Vec<(String, Vec<String>)>, String> {
        self.volatile_lists("field_removals", "id")
    }

    /// A list of `{name_key, volatiles}` entries that the document may leave out.
    fn volatile_lists(
        &self,
        key: &str,
        name_key: &str,
    ) -> Result<Vec<(String, Vec<String>)>, String> {
        let Some(list) = self.value.get(key) else {
            return Ok(Vec::new());
        };
        list.as_array()
            .ok_or_else(|| format!("data: {key} is not a list"))?
            .iter()
            .map(|entry| {
                let name = entry
                    .get(name_key)
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("data: an entry of {key} has no {name_key}"))?;
                let ids = entry
                    .get("volatiles")
                    .and_then(Value::as_array)
                    .ok_or_else(|| format!("data: an entry of {key} has no volatiles"))?
                    .iter()
                    .map(|v| {
                        v.as_str()
                            .map(str::to_owned)
                            .ok_or_else(|| format!("data: a volatile of {key} is not a string"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok((name.to_owned(), ids))
            })
            .collect()
    }

    /// A list of `{name_key, count_key}` entries that the document may leave out (a format without them keeps its bytes).
    fn counted(
        &self,
        key: &str,
        name_key: &str,
        count_key: &str,
    ) -> Result<Vec<(String, i64)>, String> {
        let Some(list) = self.value.get(key) else {
            return Ok(Vec::new());
        };
        let list = list
            .as_array()
            .ok_or_else(|| format!("data: {key} is not a list"))?;
        list.iter()
            .map(|entry| {
                let name = entry
                    .get(name_key)
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("data: an entry of {key} has no {name_key}"))?;
                let count = entry
                    .get(count_key)
                    .and_then(Value::as_i64)
                    .ok_or_else(|| format!("data: an entry of {key} has no {count_key}"))?;
                Ok((name.to_owned(), count))
            })
            .collect()
    }

    pub(crate) fn strings(&self, key: &str) -> Result<Vec<String>, String> {
        let list = self
            .value
            .get(key)
            .and_then(Value::as_array)
            .ok_or_else(|| format!("data: {key} is not a list"))?;
        list.iter()
            .map(|v| {
                v.as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| format!("data: {key} holds a non-string"))
            })
            .collect()
    }

    fn number(&self, path: &[&str]) -> Result<i64, String> {
        let mut at = &self.value;
        for key in path {
            at = at.get(key).ok_or_else(|| format!("data: no {key}"))?;
        }
        at.as_i64()
            .ok_or_else(|| format!("data: {path:?} is not an integer"))
    }

    /// Run `f` with the borrowed form of the data.
    ///
    /// # Errors
    /// The data is malformed.
    #[allow(clippy::too_many_lines)]
    pub fn with<R>(&self, f: impl FnOnce(&HistoryData<'_>) -> R) -> Result<R, String> {
        let ids = |key: &str| -> Result<Vec<String>, String> {
            Ok(self.strings(key)?.iter().map(|s| to_id(s)).collect())
        };
        let stall_moves = self.strings("stall_moves")?;
        let ally = self.strings("ally_side_moves")?;
        let action = ids("action_sources")?;
        let external = ids("external_action_sources")?;
        let eat = self.strings("eat_tags")?;
        let steal = self.strings("steal_eat_tags")?;
        let gem = self.strings("gem_tags")?;
        let direct = self.strings("direct_end_items")?;
        let berries = self.strings("eaten_berries")?;
        let restorers = ids("last_item_restorers")?;
        let takers = ids("last_item_takers")?;
        let item_use = ids("item_use_sources")?;
        let null_cant = self.strings("null_cant_reasons")?;
        let breakers = self.strings("protect_breaker_moves")?;
        let not_copied = self.strings("volatile_not_copied")?;
        let shed = self.strings("shed_tail_copies")?;
        let smart = self.optional_strings("smart_target_moves")?;
        let multi = self.multiaccuracy()?;
        let multi_refs: Vec<(&str, i64)> = multi.iter().map(|(m, n)| (m.as_str(), *n)).collect();
        let protocol = self.optional_strings("protocol_starts")?;
        let overwrites = self.overwrites()?;
        let overwrite_lists: Vec<Vec<&str>> = overwrites.iter().map(|(_, ids)| refs(ids)).collect();
        let overwrite_refs: Vec<(&str, &[&str])> = overwrites
            .iter()
            .zip(&overwrite_lists)
            .map(|((m, _), ids)| (m.as_str(), ids.as_slice()))
            .collect();
        let removals = self.field_removals()?;
        let removal_lists: Vec<Vec<&str>> = removals.iter().map(|(_, ids)| refs(ids)).collect();
        let removal_refs: Vec<(&str, &[&str])> = removals
            .iter()
            .zip(&removal_lists)
            .map(|((m, _), ids)| (m.as_str(), ids.as_slice()))
            .collect();
        let fields = self.counted("field_activations", "id", "duration")?;
        let field_refs: Vec<(&str, i64)> = fields.iter().map(|(m, n)| (m.as_str(), *n)).collect();
        let conditions = self
            .value
            .get("slot_conditions")
            .and_then(Value::as_array)
            .ok_or("data: slot_conditions is not a list")?;
        let mut cond_ids = Vec::new();
        let mut cond_moves = Vec::new();
        let mut cond_turns = Vec::new();
        for c in conditions {
            cond_ids.push(
                c.get("id")
                    .and_then(Value::as_str)
                    .ok_or("data: slot condition without id")?
                    .to_owned(),
            );
            let moves: Vec<String> = c
                .get("moves")
                .and_then(Value::as_array)
                .ok_or("data: slot condition without moves")?
                .iter()
                .filter_map(|m| m.as_str().map(str::to_owned))
                .collect();
            cond_moves.push(moves);
            cond_turns.push(
                c.get("residual_turns")
                    .and_then(Value::as_i64)
                    .ok_or("data: slot condition without residual_turns")?,
            );
        }
        let move_refs: Vec<Vec<&str>> = cond_moves.iter().map(|m| refs(m)).collect();
        let slot_conditions: Vec<SlotCondition<'_>> = cond_ids
            .iter()
            .zip(&move_refs)
            .zip(&cond_turns)
            .map(|((id, moves), turns)| SlotCondition {
                id,
                moves,
                residual_turns: *turns,
            })
            .collect();
        let data = HistoryData {
            stall_moves: &refs(&stall_moves),
            ally_side_moves: &refs(&ally),
            stall_counter: StallCounter {
                start: self.number(&["stall_counter", "start"])?,
                factor: self.number(&["stall_counter", "factor"])?,
                max: self.number(&["stall_counter", "max"])?,
            },
            action_source_ids: &refs(&action),
            external_action_source_ids: &refs(&external),
            eat_tags: &refs(&eat),
            steal_eat_tags: &refs(&steal),
            gem_tags: &refs(&gem),
            direct_end_items: &refs(&direct),
            eaten_berries: &refs(&berries),
            last_item_restorer_ids: &refs(&restorers),
            last_item_taker_ids: &refs(&takers),
            item_use_source_ids: &refs(&item_use),
            slot_conditions: &slot_conditions,
            null_cant_reasons: &refs(&null_cant),
            protect_breaker_moves: &refs(&breakers),
            volatile_not_copied: &refs(&not_copied),
            shed_tail_copies: &refs(&shed),
            smart_target_moves: &refs(&smart),
            multiaccuracy_moves: &multi_refs,
            field_activations: &field_refs,
            protocol_starts: &refs(&protocol),
            volatile_overwrites: &overwrite_refs,
            field_removals: &removal_refs,
        };
        Ok(f(&data))
    }
}

/// The move ids (with a PP count) each of the first three positions of an own request lists; `None` for a position
/// the request does not list, and all `None` for a body that is not JSON or has no `active` array.
fn request_moves(body: &str) -> [Option<Vec<String>>; 3] {
    let mut out: [Option<Vec<String>>; 3] = [None, None, None];
    let Ok(parsed) = serde_json::from_str::<Value>(body) else {
        return out;
    };
    let Some(active) = parsed.get("active").and_then(Value::as_array) else {
        return out;
    };
    for (slot, entry) in out.iter_mut().zip(active) {
        let Some(moves) = entry.get("moves").and_then(Value::as_array) else {
            continue;
        };
        *slot = Some(
            moves
                .iter()
                .filter_map(|m| {
                    let id = m.get("id").and_then(Value::as_str)?;
                    (m.get("maxpp").is_some_and(Value::is_number) && !id.is_empty())
                        .then(|| id.to_owned())
                })
                .collect(),
        );
    }
    out
}

/// One record of the stream: its line index and its JCS bytes. A value record's bytes are the core writer's own output
/// wrapped as `{"index":N,"value":...}`, so the gate digests what the writer wrote and not a serde round trip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Record {
    pub index: usize,
    pub jcs: String,
}

impl Record {
    /// The record as a parsed value.
    #[must_use]
    pub fn value(&self) -> Value {
        serde_json::from_str(&self.jcs).unwrap_or(Value::Null)
    }
}

pub(crate) fn refusal_record(index: usize, class: &str, message: &str, line: usize) -> Record {
    let value =
        json!({"index": index, "refusal": {"class": class, "message": message, "line": line}});
    Record {
        index,
        jcs: crate::jcs::canonicalize(&value).unwrap_or_default(),
    }
}

/// The records the reference driver gives for `seat`'s `lines`.
#[must_use]
pub fn records(seat: &str, lines: &[String], data: &HistoryData<'_>) -> Vec<Record> {
    // `ownHistoryChannel`: every line starts with `|` and none is a `|split` marker.
    for (index, line) in lines.iter().enumerate() {
        let code = if !line.starts_with('|') {
            Some("malformed_line")
        } else if line == "|split" || line.starts_with("|split|") {
            Some("secret_marker")
        } else {
            None
        };
        if let Some(code) = code {
            let message = format!("history-facts: {code} at line {index}");
            return vec![refusal_record(index, "HistoryFactsError", &message, index)];
        }
    }
    let player = usize::from(seat == "p2");
    let Ok(mut reader) = HistoryReader::new(player, data) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (index, line) in lines.iter().enumerate() {
        if let Some(body) = line.strip_prefix("|request|") {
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
                        refusal.line,
                    ));
                    return out;
                }
                Err(FactsError::Write(error)) => {
                    let message = format!("history-facts writer: {error:?}");
                    out.push(refusal_record(index, "WriterError", &message, index));
                    return out;
                }
            }
            let moves = request_moves(body);
            let refs: Vec<Option<Vec<&str>>> = moves
                .iter()
                .map(|m| {
                    m.as_ref()
                        .map(|ids| ids.iter().map(String::as_str).collect())
                })
                .collect();
            let slices = [
                refs.first().and_then(|m| m.as_deref()),
                refs.get(1).and_then(|m| m.as_deref()),
                refs.get(2).and_then(|m| m.as_deref()),
            ];
            reader.feed_request(slices);
        } else {
            reader.feed(line);
        }
    }
    out
}

/// The Rust slot of the harness: the ported views answer, the others are still the stub.
pub struct RustDriver {
    root: std::path::PathBuf,
    data: OwnedData,
    world: crate::world_driver::OwnedWorldData,
    public: crate::public_driver::OwnedPublicData,
    reducer: std::sync::OnceLock<Result<crate::reducer_driver::ReducerData, String>>,
}

/// Where the gate's engine data lives, relative to the repository root.
pub const DATA_FILE: &str = "fixtures/native-observation/history-facts/data.json";

impl RustDriver {
    /// A driver over the repository at `root`.
    ///
    /// # Errors
    /// The data file cannot be read or is malformed.
    pub fn load(root: &std::path::Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(root.join(DATA_FILE))
            .map_err(|e| format!("{DATA_FILE}: {e}"))?;
        let value = serde_json::from_str(&text).map_err(|e| format!("{DATA_FILE}: {e}"))?;
        let world_text = std::fs::read_to_string(root.join(crate::world_driver::WORLD_DATA_FILE))
            .map_err(|e| format!("{}: {e}", crate::world_driver::WORLD_DATA_FILE))?;
        let world_value =
            serde_json::from_str(&world_text).map_err(|e| format!("world data: {e}"))?;
        let public_text = std::fs::read_to_string(root.join(crate::public_driver::DATA_FILE))
            .map_err(|e| format!("{}: {e}", crate::public_driver::DATA_FILE))?;
        let public_value =
            serde_json::from_str(&public_text).map_err(|e| format!("public data: {e}"))?;
        Ok(RustDriver {
            root: root.to_path_buf(),
            data: OwnedData::new(value)?,
            world: crate::world_driver::OwnedWorldData::new(world_value)?,
            public: crate::public_driver::OwnedPublicData::new(&public_value)?,
            reducer: std::sync::OnceLock::new(),
        })
    }
}

/// The lines of `seat`'s channel in a battle corpus file.
///
/// # Errors
/// The file is unreadable or has no such channel.
pub fn channel_lines(path: &std::path::Path, seat: &str) -> Result<Vec<String>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let value: Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    value
        .get("channels")
        .and_then(|c| c.get(seat))
        .and_then(|c| c.get("lines"))
        .and_then(Value::as_array)
        .ok_or_else(|| format!("{}: no channel for seat {seat}", path.display()))?
        .iter()
        .map(|l| {
            l.as_str()
                .map(str::to_owned)
                .ok_or_else(|| "a line is not a string".to_owned())
        })
        .collect()
}

impl crate::harness::Driver for RustDriver {
    fn name(&self) -> String {
        "rust".to_owned()
    }

    fn run(&self, job: &crate::harness::Job) -> Result<String, crate::harness::HarnessError> {
        use areneon_observe_core::View;
        let driver = |why: String| crate::harness::HarnessError::Driver(why);
        if job.view == View::Reducer && job.corpus != "reduced" {
            let data = self
                .reducer
                .get_or_init(|| crate::reducer_driver::ReducerData::load(&self.root))
                .as_ref()
                .map_err(|why| driver(why.clone()))?;
            let records = data
                .file_records(&self.root.join(&job.file), &job.seat)
                .map_err(driver)?;
            let mut out = String::new();
            for record in records {
                out.push_str(&record.jcs);
                out.push('\n');
            }
            return Ok(out);
        }
        if job.view != View::HistoryFacts
            && job.view != View::WorldFacts
            && job.view != View::Public
        {
            return crate::harness::StubDriver.run(job);
        }
        if job.view == View::Public {
            let records = crate::public_driver::file_records(
                &self.root.join(&job.file),
                &job.seat,
                &self.public,
            )
            .map_err(driver)?;
            let mut out = String::new();
            for record in records {
                out.push_str(&record.jcs);
                out.push('\n');
            }
            return Ok(out);
        }
        let lines = channel_lines(&self.root.join(&job.file), &job.seat).map_err(driver)?;
        let records = if job.view == View::WorldFacts {
            self.world
                .with(|data| crate::world_driver::records(&job.seat, &lines, data))
                .map_err(driver)?
        } else {
            self.data
                .with(|data| records(&job.seat, &lines, data))
                .map_err(driver)?
        };
        let mut out = String::new();
        for record in records {
            out.push_str(&record.jcs);
            out.push('\n');
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::{Driver, HarnessError, Job};
    use areneon_observe_core::View;
    use std::path::{Path, PathBuf};

    fn root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    fn data() -> OwnedData {
        let text = std::fs::read_to_string(root().join(DATA_FILE)).unwrap();
        OwnedData::new(serde_json::from_str(&text).unwrap()).unwrap()
    }

    fn lines(list: &[&str]) -> Vec<String> {
        list.iter().map(|l| (*l).to_owned()).collect()
    }

    fn run(seat: &str, list: &[&str]) -> Vec<Value> {
        data()
            .with(|d| records(seat, &lines(list), d))
            .unwrap()
            .iter()
            .map(Record::value)
            .collect()
    }

    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("areneon-history-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn the_channel_check_refuses_a_line_without_a_bar_or_a_split_marker() {
        let got = run("p1", &["|turn|1", "no bar", "|request|{}"]);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0]["index"], 1);
        assert_eq!(
            got[0]["refusal"]["message"],
            "history-facts: malformed_line at line 1"
        );
        let got = run("p2", &["|split|p1", "|turn|1"]);
        assert_eq!(
            got[0]["refusal"]["message"],
            "history-facts: secret_marker at line 0"
        );
        let got = run("p2", &["|turn|1", "|split"]);
        assert_eq!(got[0]["refusal"]["line"], 1);
    }

    #[test]
    fn records_are_the_facts_before_each_request_point_and_stop_at_a_refusal() {
        let got = run(
            "p1",
            &[
                "|switch|p1a: A|x",
                "|request|{\"active\":[{\"moves\":[{\"id\":\"tackle\",\"maxpp\":1}]}]}",
                "|request",
                "|turn|x",
                "|request|",
            ],
        );
        assert_eq!(got.len(), 2);
        assert_eq!(got[0]["index"], 1);
        assert_eq!(got[0]["value"]["own"]["active"]["a"]["name"], "A");
        assert_eq!(got[1]["index"], 4);
        assert_eq!(got[1]["refusal"]["class"], "HistoryFactsError");
        assert_eq!(got[1]["refusal"]["line"], 3);
        // an unresolved stall is refused where the request stands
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
            "history-facts: stall_unresolved at line 1"
        );
    }

    #[test]
    fn request_moves_reads_the_first_three_positions_like_the_reference() {
        assert_eq!(request_moves("not json"), [None, None, None]);
        assert_eq!(request_moves("null"), [None, None, None]);
        assert_eq!(request_moves("{\"active\":5}"), [None, None, None]);
        let got = request_moves(
            "{\"active\":[{\"moves\":[{\"id\":\"a\",\"maxpp\":5},{\"id\":\"b\"},{\"id\":\"\",\"maxpp\":1},null,{\"maxpp\":1}]},null,{\"moves\":5},{\"moves\":[]}]}",
        );
        assert_eq!(got, [Some(vec!["a".to_owned()]), None, None]);
    }

    #[test]
    fn the_data_is_checked_for_shape() {
        let good: Value =
            serde_json::from_str(&std::fs::read_to_string(root().join(DATA_FILE)).unwrap())
                .unwrap();
        assert!(OwnedData::new(good.clone()).is_ok());
        for key in [
            "stall_moves",
            "ally_side_moves",
            "slot_conditions",
            "eaten_berries",
        ] {
            let mut broken = good.clone();
            broken.as_object_mut().unwrap().remove(key);
            assert!(OwnedData::new(broken).is_err(), "{key}");
        }
        let mut broken = good.clone();
        broken["stall_moves"] = serde_json::json!([1]);
        assert!(OwnedData::new(broken).is_err());
        // the two hit-loop lists may be left out, and are refused when they have the wrong shape
        let mut left_out = good.clone();
        left_out
            .as_object_mut()
            .unwrap()
            .remove("smart_target_moves");
        left_out
            .as_object_mut()
            .unwrap()
            .remove("multiaccuracy_moves");
        left_out
            .as_object_mut()
            .unwrap()
            .remove("field_activations");
        left_out.as_object_mut().unwrap().remove("protocol_starts");
        left_out
            .as_object_mut()
            .unwrap()
            .remove("volatile_overwrites");
        left_out.as_object_mut().unwrap().remove("field_removals");
        assert!(OwnedData::new(left_out).is_ok());
        for (key, edit) in [
            ("smart_target_moves", serde_json::json!([1])),
            ("multiaccuracy_moves", serde_json::json!(5)),
            ("multiaccuracy_moves", serde_json::json!([{"hits": 3}])),
            ("multiaccuracy_moves", serde_json::json!([{"move": "x"}])),
            ("protocol_starts", serde_json::json!([1])),
            ("volatile_overwrites", serde_json::json!({})),
            (
                "volatile_overwrites",
                serde_json::json!([{"volatiles": []}]),
            ),
            ("volatile_overwrites", serde_json::json!([{"move": "x"}])),
            (
                "volatile_overwrites",
                serde_json::json!([{"move": "x", "volatiles": [1]}]),
            ),
            ("field_removals", serde_json::json!({})),
            ("field_removals", serde_json::json!([{"volatiles": []}])),
            ("field_removals", serde_json::json!([{"id": "x"}])),
            (
                "field_removals",
                serde_json::json!([{"id": "x", "volatiles": [1]}]),
            ),
            ("field_activations", serde_json::json!({})),
            ("field_activations", serde_json::json!([{"id": "x"}])),
            ("field_activations", serde_json::json!([{"duration": 2}])),
        ] {
            let mut broken = good.clone();
            broken[key] = edit;
            assert!(OwnedData::new(broken).is_err(), "{key}");
        }
        let mut broken = good.clone();
        broken["stall_counter"] = serde_json::json!({"start": "x"});
        assert!(OwnedData::new(broken).is_err());
        for edit in [
            serde_json::json!([{"moves": [], "residual_turns": 1}]),
            serde_json::json!([{"id": "x", "residual_turns": 1}]),
            serde_json::json!([{"id": "x", "moves": []}]),
        ] {
            let mut broken = good.clone();
            broken["slot_conditions"] = edit;
            assert!(OwnedData::new(broken).is_err());
        }
    }

    #[test]
    fn the_driver_answers_history_jobs_and_leaves_the_other_views_to_the_stub() {
        let dir = scratch("driver");
        std::fs::create_dir_all(dir.join("fixtures/native-observation/history-facts")).unwrap();
        std::fs::copy(root().join(DATA_FILE), dir.join(DATA_FILE)).unwrap();
        let world_file = crate::world_driver::WORLD_DATA_FILE;
        std::fs::create_dir_all(dir.join(world_file).parent().unwrap()).unwrap();
        std::fs::copy(root().join(world_file), dir.join(world_file)).unwrap();
        let public_file = crate::public_driver::DATA_FILE;
        std::fs::create_dir_all(dir.join(public_file).parent().unwrap()).unwrap();
        std::fs::copy(root().join(public_file), dir.join(public_file)).unwrap();
        let battle =
            serde_json::json!({"channels": {"p1": {"lines": ["|switch|p1a: A|x", "|request|{}"]}}});
        std::fs::write(dir.join("battle.json"), battle.to_string()).unwrap();
        let driver = RustDriver::load(&dir).unwrap();
        assert_eq!(driver.name(), "rust");
        let job = |view, seat: &str| Job {
            view,
            corpus: "x".to_owned(),
            file: "battle.json".to_owned(),
            seat: seat.to_owned(),
        };
        let out = driver.run(&job(View::HistoryFacts, "p1")).unwrap();
        assert_eq!(out.lines().count(), 1);
        assert!(out.starts_with("{\"index\":1,\"value\":"), "{out}");
        let world = driver.run(&job(View::WorldFacts, "p1")).unwrap();
        assert!(world.starts_with("{\"index\":"), "{world}");
        let public = driver.run(&job(View::Public, "p1")).unwrap();
        assert_eq!(public.lines().count(), 2, "{public}");
        assert!(public.starts_with("{\"index\":1,\"value\":"), "{public}");
        assert!(matches!(
            driver.run(&job(View::Public, "p2")),
            Err(HarnessError::Driver(_))
        ));
        // a golden reducer file is not ported; a channel needs the reducer data, which the scratch root lacks
        let golden = Job {
            view: View::Reducer,
            corpus: "reduced".to_owned(),
            file: "battle.json".to_owned(),
            seat: "-".to_owned(),
        };
        assert!(matches!(
            driver.run(&golden),
            Err(HarnessError::NotPorted(View::Reducer))
        ));
        assert!(matches!(
            driver.run(&job(View::Reducer, "p1")),
            Err(HarnessError::Driver(_))
        ));
        assert!(matches!(
            driver.run(&job(View::HistoryFacts, "p2")),
            Err(HarnessError::Driver(_))
        ));
        assert!(channel_lines(&dir.join("missing.json"), "p1").is_err());
        std::fs::write(dir.join("bad.json"), "{").unwrap();
        assert!(channel_lines(&dir.join("bad.json"), "p1").is_err());
        std::fs::write(
            dir.join("num.json"),
            "{\"channels\":{\"p1\":{\"lines\":[1]}}}",
        )
        .unwrap();
        assert!(channel_lines(&dir.join("num.json"), "p1").is_err());
        assert!(RustDriver::load(Path::new("/nowhere")).is_err());
        std::fs::write(dir.join(DATA_FILE), "{").unwrap();
        assert!(RustDriver::load(&dir).is_err());
        std::fs::write(dir.join(DATA_FILE), "{}").unwrap();
        assert!(RustDriver::load(&dir).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
