//! The opposing sets of an open-sheet game, read from the sheet the engine sent this player (`probe-damage-sheet/1`; the Rust twin of
//! `sheet-assumed-set.ts`).
//!
//! The only source is the opponent's `|showteam|` line of the player's own channel, which the seat's reader hands on in the request. A
//! closed-sheet game has none, and [`SheetSets`] then answers with the assumed sets. What the battle has shown since beats the sheet (the
//! item now held or lost, a form that exists only in battle); the Stat Points and IVs, which no sheet shows, follow the reviewed record.
//! A Pokemon without a set is named with its cause; no assumed set takes its place.

#![allow(clippy::indexing_slicing)]

use areneon_observe_core::assumed::{Data, MonFacts, Named};
use areneon_observe_core::fixed::FixedStr;
use serde_json::{Value, json};

use crate::assumed_driver::{AssumedError, Oracle};
use crate::cache::Verdict;
use crate::rows_driver::{
    AssumedSets, FoeFacts, FoeRequest, FoeSet, FoeSets, RowsEnv, battle_form,
};
use crate::shown_state::{Unpriced, to_id};

/// One Pokemon of the opponent's sheet, as built.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SheetEntry {
    pub species: String,
    pub item: Option<String>,
    pub ability: String,
    pub moves: Vec<String>,
    pub nature: Option<String>,
    pub gender: Option<String>,
    pub level: i64,
}

/// The `|`-separated fields of one Pokemon.
const FIELDS: usize = 12;
/// A sanity bound on the list, not a team size rule.
const MAX_POKEMON: usize = 24;
const MAX_LEVEL: i64 = 100;
const NATURE_LETTERS: usize = 16;

/// The Pokemon of a packed team sheet (`parseSheet` of the shared reader). It holds no vocabulary: the ids come from the names. That the
/// sheet lists the preview's Pokemon is not checked here: the seat's reducer, which takes every line first in play, refuses one that does not.
///
/// # Errors
/// The rule the sheet breaks.
pub fn parse_sheet(packed: &str) -> Result<Vec<SheetEntry>, &'static str> {
    if packed.split(']').count() > MAX_POKEMON {
        return Err("a sheet lists between one and 24 Pokemon");
    }
    packed.split(']').map(entry).collect()
}

fn entry(text: &str) -> Result<SheetEntry, &'static str> {
    let fields: Vec<&str> = text.split('|').collect();
    let Ok(
        [
            name,
            nickname,
            item,
            ability,
            moves,
            nature,
            points,
            gender,
            ivs,
            shiny,
            level,
            extras,
        ],
    ) = <[&str; FIELDS]>::try_from(fields)
    else {
        return Err("a sheet Pokemon has 12 fields");
    };
    if [nickname, points, ivs, shiny, extras]
        .iter()
        .any(|field| !field.is_empty())
    {
        return Err("a sheet shows no nickname, Stat Points, IVs, shiny flag or extra fields");
    }
    if !matches!(gender, "" | "M" | "F") {
        return Err("unknown sheet gender");
    }
    if nature.len() > NATURE_LETTERS || !nature.bytes().all(|b| b.is_ascii_alphabetic()) {
        return Err("a sheet nature is a name");
    }
    let level = if level.is_empty() {
        MAX_LEVEL
    } else {
        level
            .parse()
            .ok()
            .filter(|n| level.bytes().all(|b| b.is_ascii_digit()) && (1..=MAX_LEVEL).contains(n))
            .ok_or("a sheet level is a number from 1 to 100")?
    };
    let (species, ability) = (to_id(name), to_id(ability));
    let moves: Vec<String> = moves.split(',').map(to_id).collect();
    if species.is_empty() || ability.is_empty() || moves.iter().any(String::is_empty) {
        return Err("a sheet Pokemon lacks its species, ability or moves");
    }
    let given = |id: String| Some(id).filter(|id| !id.is_empty());
    Ok(SheetEntry {
        species,
        item: given(to_id(item)),
        ability,
        moves,
        nature: given(to_id(nature)),
        gender: given(gender.to_owned()),
        level,
    })
}

/// The source of `probe-damage-sheet/1`: the opponent's sheet where the request has one, and the assumed sets where it has none.
pub struct SheetSets<'s> {
    pub assumed: AssumedSets<'s>,
    pub env: &'s RowsEnv,
}

impl FoeSets for SheetSets<'_> {
    fn sets(
        &mut self,
        request: &FoeRequest<'_>,
        blocked: &mut dyn Oracle,
    ) -> Result<Vec<FoeSet>, AssumedError> {
        let Some(sheet) = request.sheet else {
            return self.assumed.sets(request, blocked);
        };
        let opponent = &request.state["opponent"];
        let mut out: Vec<FoeSet> = Vec::new();
        let mut asked: Vec<(usize, &MonFacts, &SheetEntry)> = Vec::new();
        let mut sets: Vec<Value> = Vec::new();
        for (letter, facts) in request.actives {
            // The sheet lists the team in the order of the preview, which is the roster's; an Illusion twin the reader added comes after it.
            let index = opponent["slots"][letter.to_string()]
                .as_u64()
                .and_then(|index| usize::try_from(index).ok())
                .ok_or_else(|| AssumedError::Data("an active is not in the state".to_owned()))?;
            let mut unpriced = Some(Unpriced::NoSheetEntry);
            if let Some(entry) = sheet.get(index) {
                unpriced = Some(Unpriced::NoLegalSet);
                let mon = &opponent["roster"][index];
                if let Some(set) = self.sheet_set(mon, facts, entry)? {
                    asked.push((out.len(), facts, entry));
                    sets.push(set);
                }
            }
            out.push(FoeSet {
                slot: *letter,
                set: None,
                unpriced,
            });
        }
        if sets.is_empty() {
            return Ok(out);
        }
        let outcomes = self
            .assumed
            .cache
            .resolve_batch(&sets, &mut *self.assumed.source)?;
        for ((at, facts, entry), outcome) in asked.into_iter().zip(outcomes) {
            let (Verdict::Legal, true, Some(paste)) =
                (outcome.verdict, outcome.round_trip_ok, outcome.paste)
            else {
                continue;
            };
            if let Some(found) = out.get_mut(at) {
                found.unpriced = None;
                found.set = Some(FoeFacts {
                    paste,
                    mega: facts.mega,
                    shown_hp_percent: facts.hp_num,
                    moves: entry.moves.clone(),
                    ability: entry.ability.clone(),
                    status_unchecked: true,
                });
            }
        }
        Ok(out)
    }
}

/// The name of an id in one of the exported tables.
fn name_of<'t>(table: &[Named<'t>], id: &str, what: &str) -> Result<&'t str, AssumedError> {
    table
        .iter()
        .find(|entry| entry.id == id)
        .map(|entry| entry.name)
        .ok_or_else(|| {
            AssumedError::Data(format!("{what} of a sheet is not in the exported names"))
        })
}

fn stats(table: &[i64; 6]) -> Value {
    let [hp, atk, def, spa, spd, spe] = table;
    json!({"hp": hp, "atk": atk, "def": def, "spa": spa, "spd": spd, "spe": spe})
}

impl SheetSets<'_> {
    /// The set before the validator judges it, or `None` when the sheet and the battle give none (`buildSheetSet`).
    fn sheet_set(
        &self,
        mon: &Value,
        facts: &MonFacts,
        entry: &SheetEntry,
    ) -> Result<Option<Value>, AssumedError> {
        let data: &Data<'_> = self.assumed.data;
        if facts.hp_num.is_some() && facts.hp_den != Some(100) {
            return Ok(None);
        }
        let form = battle_form(self.env, mon).map_err(|e| AssumedError::Data(e.to_string()))?;
        let shown = form.as_deref().unwrap_or(&entry.species);
        let species = [
            (!facts.mega).then_some(shown),
            Some(facts.base_species.as_str()),
        ]
        .into_iter()
        .flatten()
        .find(|id| data.roster.iter().any(|listed| listed.id == *id));
        let Some(species) = species else {
            return Ok(None);
        };
        let nature = entry.nature.as_deref().unwrap_or(data.rule.nature);
        let Some(nature) = data.natures.iter().find(|one| one.id == nature) else {
            return Ok(None);
        };
        let held = if facts.mega {
            facts.mega_stone.as_ref().map(FixedStr::as_str)
        } else if facts.item_known {
            facts.item.as_ref().map(FixedStr::as_str)
        } else {
            entry.item.as_deref()
        };
        let item = held
            .filter(|id| !id.is_empty())
            .map(|id| name_of(data.items, id, "an item"))
            .transpose()?;
        let moves = entry
            .moves
            .iter()
            .map(|id| name_of(data.moves, id, "a move"))
            .collect::<Result<Vec<_>, _>>()?;
        let gender = facts
            .gender
            .map(String::from)
            .or_else(|| entry.gender.clone());
        Ok(Some(json!({
            "name": "",
            "species": name_of(data.species, species, "a species")?,
            "item": item.unwrap_or(""),
            // The one it was built with: another one in force is declared beside the set.
            "ability": name_of(data.abilities, &entry.ability, "an ability")?,
            "moves": moves,
            "nature": nature.name,
            "gender": gender.unwrap_or_default(),
            "evs": stats(&data.rule.stat_points),
            "ivs": stats(&data.ivs),
            "level": facts.level.unwrap_or(entry.level),
        })))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HELIOLISK: &str = "Heliolisk||Scolipite|DrySkin|Surf,DragonTail|Serious||M|||50|";

    #[test]
    fn a_sheet_is_read_into_ids() {
        let sheet = parse_sheet(&format!("{HELIOLISK}]Rotom-Fan|||Levitate|Thief|||||||")).unwrap();
        let ids = |list: &[&str]| list.iter().map(|id| (*id).to_owned()).collect::<Vec<_>>();
        assert_eq!(
            sheet,
            [
                SheetEntry {
                    species: "heliolisk".to_owned(),
                    item: Some("scolipite".to_owned()),
                    ability: "dryskin".to_owned(),
                    moves: ids(&["surf", "dragontail"]),
                    nature: Some("serious".to_owned()),
                    gender: Some("M".to_owned()),
                    level: 50,
                },
                SheetEntry {
                    species: "rotomfan".to_owned(),
                    item: None,
                    ability: "levitate".to_owned(),
                    moves: ids(&["thief"]),
                    nature: None,
                    gender: None,
                    level: 100,
                },
            ]
        );
    }

    #[test]
    fn a_sheet_of_another_shape_is_refused() {
        let with = |at: usize, value: &str| {
            let mut fields: Vec<&str> = HELIOLISK.split('|').collect();
            fields[at] = value;
            parse_sheet(&fields.join("|"))
        };
        assert!(with(0, "Heliolisk").is_ok());
        for (at, value) in [
            (0, ""),
            (1, "Nick"),
            (3, ""),
            (4, ""),
            (4, "Surf,,Thief"),
            (5, "Serious1"),
            (5, "Abcdefghijklmnopq"),
            (6, "4"),
            (7, "N"),
            (8, "0"),
            (9, "S"),
            (10, "0"),
            (10, "101"),
            (10, "+50"),
            (11, "x"),
        ] {
            assert!(with(at, value).is_err(), "field {at}: {value}");
        }
        assert!(parse_sheet("Heliolisk|x").is_err());
        assert!(parse_sheet(&[HELIOLISK; 25].join("]")).is_err());
    }
}
