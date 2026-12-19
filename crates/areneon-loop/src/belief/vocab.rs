//! The part of the engine's team vocabulary the belief reads (`BeliefVocabulary` of `@areneon/opponent-model`): the rule
//! values, the items, the natures and each roster entry's abilities, moves and required item.

use serde_json::Value;

use super::prior::PriorError;

/// One roster entry (a forme the format allows).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RosterEntry {
    pub id: String,
    pub abilities: Vec<String>,
    pub moves: Vec<String>,
    /// The item the forme requires (a Mega stone), if any.
    pub required_item: Option<String>,
}

/// The vocabulary as the belief reads it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BeliefVocabulary {
    pub format_id: String,
    pub engine_data_hash: String,
    /// The SHA-256 of the whole vocabulary's JCS, as the prior's `vocabulary_hash` names it (given by the caller).
    pub vocabulary_hash: String,
    pub adjust_level: i64,
    pub min_team_size: i64,
    pub max_team_size: i64,
    pub picked_team_size: i64,
    /// `rules.item_clause`, absent when the rule table has none.
    pub item_clause: Option<i64>,
    pub items: Vec<String>,
    pub natures: Vec<String>,
    pub roster: Vec<RosterEntry>,
}

fn text(value: &Value, rule: &'static str) -> Result<String, PriorError> {
    value
        .as_str()
        .map(str::to_owned)
        .ok_or(PriorError::Shape(rule))
}

fn texts(value: &Value, rule: &'static str) -> Result<Vec<String>, PriorError> {
    value
        .as_array()
        .ok_or(PriorError::Shape(rule))?
        .iter()
        .map(|v| text(v, rule))
        .collect()
}

fn number(value: &Value, rule: &'static str) -> Result<i64, PriorError> {
    value.as_i64().ok_or(PriorError::Shape(rule))
}

impl BeliefVocabulary {
    /// Read a team vocabulary record. `vocabulary_hash` is the hash of the record the caller holds.
    ///
    /// # Errors
    /// [`PriorError::Shape`] for a record that lacks a field the belief reads.
    pub fn read(value: &Value, vocabulary_hash: &str) -> Result<Self, PriorError> {
        let rule = "a vocabulary lacks a field the belief reads";
        let rules = &value["rules"];
        let roster = value["roster"]
            .as_array()
            .ok_or(PriorError::Shape(rule))?
            .iter()
            .map(|entry| {
                Ok(RosterEntry {
                    id: text(&entry["id"], rule)?,
                    abilities: texts(&entry["abilities"], rule)?,
                    moves: texts(&entry["moves"], rule)?,
                    required_item: match entry.get("required_item") {
                        None => None,
                        Some(item) => Some(text(item, rule)?),
                    },
                })
            })
            .collect::<Result<Vec<_>, PriorError>>()?;
        let natures = value["natures"]
            .as_array()
            .ok_or(PriorError::Shape(rule))?
            .iter()
            .map(|n| text(&n["id"], rule))
            .collect::<Result<Vec<_>, PriorError>>()?;
        Ok(Self {
            format_id: text(&value["format_id"], rule)?,
            engine_data_hash: text(&value["engine_data_hash"], rule)?,
            vocabulary_hash: vocabulary_hash.to_owned(),
            adjust_level: number(&rules["adjust_level"], rule)?,
            min_team_size: number(&rules["min_team_size"], rule)?,
            max_team_size: number(&rules["max_team_size"], rule)?,
            picked_team_size: number(&rules["picked_team_size"], rule)?,
            item_clause: match rules.get("item_clause") {
                None => None,
                Some(n) => Some(number(n, rule)?),
            },
            items: texts(&value["items"], rule)?,
            natures,
            roster,
        })
    }
}
