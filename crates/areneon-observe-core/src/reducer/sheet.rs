//! The engine-sent team sheet of an open-format game (`sheet.py`, ADR-027 section 5): one packed team per side, read
//! with the reference's rules and refused with its typed errors. The sheet carries no nickname, Stat Points, IVs or
//! extras; any of those present is refused, as is any other shape.

use crate::error::Field;
use crate::fixed::FixedVec;

use super::state::{SHEET, SheetMon};
use super::text::{Class, Id, Repr, Res, put, refuse, to_id};
use super::vocab::Vocab;

/// The `|`-separated fields of one sheet Pokemon.
const FIELDS: usize = 12;
/// The highest level.
const MAX_LEVEL: i64 = 100;
/// A sanity bound on the list, not a team size rule (`sheet.py` `MAX_POKEMON`; a test holds the two equal).
pub const MAX_POKEMON: usize = 24;
/// The longest nature name.
const NATURE_LETTERS: usize = 16;

/// `parse_sheet`: the Pokemon of a packed sheet, or a typed refusal.
pub fn parse_sheet(packed: &str, vocab: &Vocab<'_>) -> Res<FixedVec<SheetMon, SHEET>> {
    if packed.split(']').count() > MAX_POKEMON {
        return refuse(
            Class::Malformed,
            format_args!("a sheet lists between one and 24 Pokemon"),
        );
    }
    let mut out: FixedVec<SheetMon, SHEET> = FixedVec::new();
    for entry in packed.split(']') {
        let mon = pokemon(entry, vocab)?;
        // Unreachable: the list was bounded by `MAX_POKEMON`, which is `SHEET`'s capacity.
        out.push(Field::Roster, mon)
            .map_err(|_| super::text::Fail::Cap(Field::Roster))?;
    }
    Ok(out)
}

/// `^[A-Za-z]{1,16}$`.
fn nature_shaped(text: &str) -> bool {
    !text.is_empty()
        && text.len() <= NATURE_LETTERS
        && text.bytes().all(|b| b.is_ascii_alphabetic())
}

/// `^\d{1,3}$` and `1 <= int <= 100`.
fn level_of(text: &str) -> Option<i64> {
    if text.is_empty() || text.len() > 3 || !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    text.parse::<i64>()
        .ok()
        .filter(|n| (1..=MAX_LEVEL).contains(n))
}

fn pokemon(entry: &str, vocab: &Vocab<'_>) -> Res<SheetMon> {
    let mut fields = [""; FIELDS];
    let mut count = 0usize;
    for part in entry.split('|') {
        if let Some(slot) = fields.get_mut(count) {
            *slot = part;
        }
        count += 1;
    }
    if count != FIELDS {
        return refuse(
            Class::Malformed,
            format_args!("a sheet Pokemon has {FIELDS} fields, not {count}"),
        );
    }
    let [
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
    ] = fields;
    if !nickname.is_empty() {
        return refuse(
            Class::UnknownField,
            format_args!("a sheet shows no nickname"),
        );
    }
    if !points.is_empty() || !ivs.is_empty() {
        return refuse(
            Class::UnknownField,
            format_args!("a sheet shows no Stat Points and no IVs"),
        );
    }
    if !shiny.is_empty() || !extras.is_empty() {
        return refuse(
            Class::UnknownField,
            format_args!("a sheet carries no shiny flag and no extra fields"),
        );
    }
    if name.is_empty() || ability.is_empty() || moves.is_empty() {
        return refuse(
            Class::Malformed,
            format_args!("a sheet Pokemon lacks its species, ability or moves"),
        );
    }
    if !matches!(gender, "" | "M" | "F") {
        return refuse(
            Class::UnknownField,
            format_args!("unknown sheet gender {}", Repr(gender)),
        );
    }
    if !nature.is_empty() && !nature_shaped(nature) {
        return refuse(Class::Malformed, format_args!("a sheet nature is a name"));
    }
    let level = if level.is_empty() {
        MAX_LEVEL
    } else if let Some(found) = level_of(level) {
        found
    } else {
        return refuse(
            Class::Malformed,
            format_args!("a sheet level is a number from 1 to 100"),
        );
    };
    if moves.split(',').any(str::is_empty) {
        return refuse(
            Class::Malformed,
            format_args!("a sheet move list has an empty move"),
        );
    }
    let species = vocab.species(name)?;
    let item = if item.is_empty() {
        None
    } else {
        Some(vocab.item(item)?)
    };
    let ability = vocab.ability(ability)?;
    let mut kept: FixedVec<Id, { crate::capacity::MOVES }> = FixedVec::new();
    for given in moves.split(',') {
        let id = vocab.move_(given)?;
        kept.push(Field::Moves, id)
            .map_err(|_| super::text::Fail::Cap(Field::Moves))?;
    }
    let nature = to_id(nature)?;
    Ok(SheetMon {
        species,
        item,
        ability,
        moves: kept,
        nature: if nature.is_empty() {
            None
        } else {
            Some(nature)
        },
        gender: if gender.is_empty() {
            None
        } else {
            Some(put::<4>(gender, Field::Text)?)
        },
        level,
    })
}

#[cfg(test)]
mod tests {
    extern crate std;

    use std::string::String;
    use std::vec;

    use super::*;
    use crate::reducer::text::Fail;

    const SPECIES: [(&str, &str); 2] = [("a", "a"), ("b", "b")];
    const MOVES: [&str; 3] = ["m01", "m02", "m03"];
    const ITEMS: [&str; 1] = ["leftovers"];
    const ABILITIES: [&str; 1] = ["pressure"];

    fn vocab() -> Vocab<'static> {
        Vocab {
            species: &SPECIES,
            moves: &MOVES,
            items: &ITEMS,
            abilities: &ABILITIES,
            statuses: &[],
            weathers: &[],
            terrains: &[],
            types: &[],
            conditions: None,
            not_copied: None,
            shed_tail_copies: None,
            stall_moves: None,
            ally_side_moves: &[],
            form_abilities: &[],
            history: None,
        }
    }

    /// The fields of a minimal valid Pokemon: species, nickname, item, ability, moves, nature, Stat Points, gender,
    /// IVs, shiny, level, extras.
    const BASE: [&str; 12] = ["a", "", "", "pressure", "m01", "", "", "", "", "", "", ""];

    fn entry(at: usize, value: &str) -> String {
        let mut fields = BASE;
        if let Some(slot) = fields.get_mut(at) {
            *slot = value;
        }
        fields.join("|")
    }

    fn refused(packed: &str) -> (Class, String) {
        match parse_sheet(packed, &vocab()) {
            Err(Fail::Refuse(class, message)) => (class, message.as_str().into()),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_sheet_is_read_into_ids() {
        let mut fields = BASE;
        fields[2] = "Leftovers";
        fields[4] = "m01,m02";
        fields[5] = "Adamant";
        fields[7] = "M";
        fields[10] = "50";
        let packed = [fields.join("|"), BASE.join("|")].join("]");
        let sheet = parse_sheet(&packed, &vocab()).unwrap();
        assert_eq!(sheet.len(), 2);
        let first = sheet.as_slice().first().unwrap();
        assert_eq!(first.species.as_str(), "a");
        assert_eq!(first.item.unwrap().as_str(), "leftovers");
        assert_eq!(first.nature.unwrap().as_str(), "adamant");
        assert_eq!(first.gender.unwrap().as_str(), "M");
        assert_eq!((first.level, first.moves.len()), (50, 2));
        let second = sheet.as_slice().get(1).unwrap();
        assert_eq!(
            (second.item, second.nature, second.gender, second.level),
            (None, None, None, 100)
        );
    }

    #[test]
    fn every_refusal_has_the_reference_words() {
        let (class, message) = refused("a||||m01|");
        assert_eq!(class, Class::Malformed);
        assert_eq!(message, "a sheet Pokemon has 12 fields, not 6");
        let cases: [(usize, &str, Class, &str); 16] = [
            (1, "n", Class::UnknownField, "a sheet shows no nickname"),
            (
                6,
                "1",
                Class::UnknownField,
                "a sheet shows no Stat Points and no IVs",
            ),
            (
                8,
                "1",
                Class::UnknownField,
                "a sheet shows no Stat Points and no IVs",
            ),
            (
                9,
                "S",
                Class::UnknownField,
                "a sheet carries no shiny flag and no extra fields",
            ),
            (
                11,
                "x",
                Class::UnknownField,
                "a sheet carries no shiny flag and no extra fields",
            ),
            (
                0,
                "",
                Class::Malformed,
                "a sheet Pokemon lacks its species, ability or moves",
            ),
            (
                3,
                "",
                Class::Malformed,
                "a sheet Pokemon lacks its species, ability or moves",
            ),
            (
                4,
                "",
                Class::Malformed,
                "a sheet Pokemon lacks its species, ability or moves",
            ),
            (7, "N", Class::UnknownField, "unknown sheet gender 'N'"),
            (5, "Ad4m", Class::Malformed, "a sheet nature is a name"),
            (
                5,
                "Abcdefghijklmnopq",
                Class::Malformed,
                "a sheet nature is a name",
            ),
            (
                10,
                "101",
                Class::Malformed,
                "a sheet level is a number from 1 to 100",
            ),
            (
                10,
                "0",
                Class::Malformed,
                "a sheet level is a number from 1 to 100",
            ),
            (
                10,
                "1000",
                Class::Malformed,
                "a sheet level is a number from 1 to 100",
            ),
            (
                10,
                "x",
                Class::Malformed,
                "a sheet level is a number from 1 to 100",
            ),
            (
                4,
                "m01,,m02",
                Class::Malformed,
                "a sheet move list has an empty move",
            ),
        ];
        for (at, value, class, words) in cases {
            let got = refused(&entry(at, value));
            assert_eq!((got.0, got.1.as_str()), (class, words), "{at} {value}");
        }
        let many = vec!["a"; 25].join("]");
        assert_eq!(refused(&many).1, "a sheet lists between one and 24 Pokemon");
        for at in [0, 2, 3, 4] {
            assert_eq!(refused(&entry(at, "zz")).0, Class::Vocabulary, "{at}");
        }
    }

    #[test]
    fn the_capacities_refuse_and_never_truncate() {
        let one = BASE.join("|");
        // a sheet holds as many Pokemon as the reference accepts (24), beyond the roster's twelve
        let thirteen = vec![one.clone(); 13].join("]");
        assert_eq!(parse_sheet(&thirteen, &vocab()).unwrap().len(), 13);
        let full = vec![one.clone(); MAX_POKEMON].join("]");
        assert_eq!(parse_sheet(&full, &vocab()).unwrap().len(), MAX_POKEMON);
        let over = vec![one; MAX_POKEMON + 1].join("]");
        assert_eq!(
            refused(&over),
            (
                Class::Malformed,
                "a sheet lists between one and 24 Pokemon".into()
            )
        );
        let nine = entry(4, &["m01"; 9].join(","));
        assert!(matches!(
            parse_sheet(&nine, &vocab()),
            Err(Fail::Cap(Field::Moves))
        ));
        let eight = entry(4, &["m01"; 8].join(","));
        assert_eq!(parse_sheet(&eight, &vocab()).unwrap().len(), 1);
    }
}
