//! The open regime's `engine-sheet/1` block, built from the seat's own channel (ADR-027 section 2 and 5).
//!
//! In an open-sheet format the engine sends each side's team as a `|showteam|` line; the reducer keeps the opponent's
//! beside its preview roster, and this module turns the two into the block `sheetFromChannel` of the TypeScript bridge
//! builds: every item, ability, nature and move field at source `sheet` and at 1000000 ppm, the brought share unknown.
//! The block is a pure function of the reader's opponent half (the player's own view); the seat's team, an omniscient log
//! and the seed have no parameter. A channel with no sheet (a closed-format channel), a sheet that does not list one
//! Pokémon per preview slot, a Pokémon with no nature and a move list that is not one to four distinct moves have no
//! block, and the refusal is a fixed text that names a rule and quotes no value.

use areneon_observe_core::reducer::state::Side;
use serde_json::{Value, json};

/// The source hash of the block (`ENGINE_SHEET_HASH` of the bridge: the SHA-256 of the JCS of
/// `{feature_set: "engine-sheet/1", sheet_builders_format: "sheet-builders/1"}`).
pub const ENGINE_SHEET_HASH: &str =
    "bee995bef113369a0b2fe725fd70451854a62e449fe82542825d1b418224c9e5";
/// The feature set the block is of.
pub const ENGINE_SHEET_FEATURE_SET: &str = "engine-sheet/1";
/// A probability of 1 in parts per million.
const FULL: i64 = 1_000_000;
/// The most moves a Pokémon has.
const MAX_MOVES: usize = 4;

/// A channel this builder cannot give a block for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SheetBuildError(&'static str);

impl SheetBuildError {
    pub(crate) const fn new(message: &'static str) -> Self {
        Self(message)
    }

    /// The rule that was broken, in the words of the bridge's `SheetBuildError`.
    #[must_use]
    pub const fn message(&self) -> &'static str {
        self.0
    }
}

impl core::fmt::Display for SheetBuildError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for SheetBuildError {}

/// One slot of the block: the engine-sent set of a previewed opponent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenSlot {
    /// The base species of the preview entry.
    pub species: String,
    /// The item id, `None` for a Pokémon that holds none.
    pub item: Option<String>,
    pub ability: String,
    pub nature: String,
    /// One to four distinct move ids, sorted.
    pub moves: Vec<String>,
}

/// The `engine-sheet/1` block of a request: one slot per previewed opponent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineSheet {
    pub slots: Vec<OpenSlot>,
}

impl EngineSheet {
    /// The block as the contract states it (`OpponentSheet`): integers only.
    #[must_use]
    pub fn to_json(&self) -> Value {
        let id_field = |id: Option<&str>| {
            json!({
                "source": "sheet",
                "entries": [{"id": id, "ppm": FULL}],
                "other_ppm": 0,
            })
        };
        let slots: Vec<Value> = self
            .slots
            .iter()
            .map(|slot| {
                let moves: Vec<Value> = slot
                    .moves
                    .iter()
                    .map(|id| json!({"id": id, "inclusion_ppm": FULL}))
                    .collect();
                json!({
                    "species": slot.species,
                    "brought_ppm": 0,
                    "brought_source": "unknown",
                    "item": id_field(slot.item.as_deref()),
                    "ability": id_field(Some(&slot.ability)),
                    "nature": id_field(Some(&slot.nature)),
                    "moves": {"source": "sheet", "entries": moves, "slots_known": slot.moves.len()},
                })
            })
            .collect();
        json!({
            "source": {"kind": "engine-sheet", "hash": ENGINE_SHEET_HASH},
            "slots": slots,
        })
    }
}

/// `engineSheetOf`: the block of the reader's opponent half.
///
/// # Errors
/// The opponent has no sheet, the sheet does not list one Pokémon per preview slot, a preview entry has no species, a
/// Pokémon has no nature, or its moves are not one to four distinct ones.
pub fn engine_sheet_of(opponent: &Side) -> Result<EngineSheet, SheetBuildError> {
    let Some(sheet) = &opponent.sheet else {
        return Err(SheetBuildError::new(
            "the channel holds no opponent team sheet",
        ));
    };
    let roster = opponent.roster.as_slice();
    let listed = sheet.as_slice();
    if roster.len() != listed.len() {
        return Err(SheetBuildError::new(
            "the opponent sheet does not list one Pokemon per preview slot",
        ));
    }
    let mut slots = Vec::with_capacity(listed.len());
    for (mon, entry) in listed.iter().zip(roster) {
        let species = entry.base_species.as_str();
        if species.is_empty() {
            return Err(SheetBuildError::new("a sheet Pokemon has no preview entry"));
        }
        let Some(nature) = &mon.nature else {
            return Err(SheetBuildError::new("a sheet Pokemon has no nature"));
        };
        let mut moves: Vec<String> = Vec::with_capacity(MAX_MOVES);
        for id in mon.moves.as_slice() {
            moves.push(id.as_str().to_owned());
        }
        let listed_count = moves.len();
        moves.sort();
        moves.dedup();
        if moves.len() != listed_count || moves.is_empty() || moves.len() > MAX_MOVES {
            return Err(SheetBuildError::new(
                "a sheet Pokemon holds one to four distinct moves",
            ));
        }
        slots.push(OpenSlot {
            species: species.to_owned(),
            item: mon.item.as_ref().map(|i| i.as_str().to_owned()),
            ability: mon.ability.as_str().to_owned(),
            nature: nature.as_str().to_owned(),
            moves,
        });
    }
    Ok(EngineSheet { slots })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    fn the_source_hash_names_the_feature_set_and_the_builders_format() {
        let text = format!(
            "{{\"feature_set\":\"{ENGINE_SHEET_FEATURE_SET}\",\"sheet_builders_format\":\"sheet-builders/1\"}}"
        );
        let hex: String = Sha256::digest(text.as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(hex, ENGINE_SHEET_HASH);
    }

    #[test]
    fn a_side_without_a_sheet_has_no_block_and_the_error_prints_its_rule() {
        let side = Side::new("p2");
        let error = engine_sheet_of(&side).unwrap_err();
        assert_eq!(
            error.to_string(),
            "the channel holds no opponent team sheet"
        );
        assert_eq!(error.message(), "the channel holds no opponent team sheet");
    }

    #[test]
    fn a_slot_is_written_in_the_contracts_shape() {
        let sheet = EngineSheet {
            slots: vec![OpenSlot {
                species: "altaria".to_owned(),
                item: None,
                ability: "naturalcure".to_owned(),
                nature: "adamant".to_owned(),
                moves: vec!["protect".to_owned(), "surf".to_owned()],
            }],
        };
        let value = sheet.to_json();
        let slot = &value["slots"][0];
        assert_eq!(slot["item"]["entries"][0]["id"], Value::Null);
        assert_eq!(slot["ability"]["entries"][0]["ppm"], 1_000_000);
        assert_eq!(slot["moves"]["slots_known"], 2);
        assert_eq!(slot["brought_source"], "unknown");
    }
}
