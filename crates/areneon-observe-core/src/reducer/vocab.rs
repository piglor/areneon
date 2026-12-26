//! The pinned engine's vocabularies as the reducer indexes them (`vocab.py`): sorted id lists borrowed from the
//! caller, looked up by binary search. No list of game content is written here; the std driver builds the lists from
//! the hashed engine-data export and the reviewed data files.

use crate::error::Field;
use crate::fixed::FixedVec;
use crate::history::HistoryData;

use super::text::{Class, Fail, ID_BYTES, Id, Repr, Res, cap, put, refuse, to_id};

/// `-start` / `-end` words the engine prints that are no condition id and no name of a move, ability or item.
pub const PROTOCOL_VOLATILES: [&str; 4] = ["fallen", "perish", "typeadd", "typechange"];
/// The stat ids a derived volatile name may end in.
const STAT_SUFFIXES: [&str; 5] = ["atk", "def", "spa", "spd", "spe"];

/// The id lists of one engine-data export (every list sorted by id, unique) and the committed data tables.
#[derive(Clone, Copy, Debug)]
pub struct Vocab<'a> {
    /// `(species id, base species id)`.
    pub species: &'a [(&'a str, &'a str)],
    pub moves: &'a [&'a str],
    pub items: &'a [&'a str],
    pub abilities: &'a [&'a str],
    pub statuses: &'a [&'a str],
    pub weathers: &'a [&'a str],
    pub terrains: &'a [&'a str],
    pub types: &'a [&'a str],
    /// The condition ids (engine-data version 2); `None` for a version 1 table.
    pub conditions: Option<&'a [&'a str]>,
    /// The volatile-copy rule: what a Baton Pass does not hand over, what a Shed Tail does.
    pub not_copied: Option<&'a [&'a str]>,
    pub shed_tail_copies: Option<&'a [&'a str]>,
    /// The moves that add the engine's `stall` volatile.
    pub stall_moves: Option<&'a [&'a str]>,
    /// The stalling moves whose target is the user's own side.
    pub ally_side_moves: &'a [&'a str],
    /// `(form id, ability id)` of the formes that have exactly one ability, sorted by form: every Mega form is among them,
    /// which is what the held facts read it for.
    pub form_abilities: &'a [(&'a str, &'a str)],
    /// The history-facts data; `None` leaves the history out of the state.
    pub history: Option<&'a HistoryData<'a>>,
}

/// Whether the sorted list `list` holds `id`.
#[must_use]
pub fn has(list: &[&str], id: &str) -> bool {
    list.binary_search(&id).is_ok()
}

/// `_DERIVED_SUFFIX.sub("", id)`: the id without a trailing number or stat suffix.
#[must_use]
pub fn strip_derived(id: &str) -> &str {
    if id.bytes().last().is_some_and(|b| b.is_ascii_digit()) {
        return id.trim_end_matches(|c: char| c.is_ascii_digit());
    }
    for suffix in STAT_SUFFIXES {
        if let Some(stripped) = id.strip_suffix(suffix) {
            return stripped;
        }
    }
    id
}

fn id_of(text: &str) -> Res<Id> {
    put::<ID_BYTES>(text, Field::Id)
}

fn unknown<T>(kind: &str, name: &str) -> Res<T> {
    refuse(
        Class::Vocabulary,
        format_args!("unknown {kind} {}", Repr(name)),
    )
}

impl<'a> Vocab<'a> {
    fn check(kind: &str, name: &str, list: &[&str]) -> Res<Id> {
        let found = to_id(name)?;
        if has(list, found.as_str()) {
            Ok(found)
        } else {
            unknown(kind, name)
        }
    }

    /// `species(name)`: the id of a species name.
    pub fn species(&self, name: &str) -> Res<Id> {
        let found = to_id(name)?;
        if self.base_of(found.as_str()).is_some() {
            Ok(found)
        } else {
            unknown("species", name)
        }
    }

    fn base_of(&self, id: &str) -> Option<&'a str> {
        self.species
            .binary_search_by(|(key, _)| (*key).cmp(id))
            .ok()
            .and_then(|at| self.species.get(at))
            .map(|(_, base)| *base)
    }

    /// `base_species(id)`.
    pub fn base_species(&self, id: &str) -> Res<Id> {
        match self.base_of(id) {
            Some(base) => id_of(base),
            None => unknown("species", id),
        }
    }

    pub fn move_(&self, name: &str) -> Res<Id> {
        Self::check("move", name, self.moves)
    }

    pub fn item(&self, name: &str) -> Res<Id> {
        Self::check("item", name, self.items)
    }

    pub fn ability(&self, name: &str) -> Res<Id> {
        Self::check("ability", name, self.abilities)
    }

    pub fn type_(&self, name: &str) -> Res<Id> {
        Self::check("type", name, self.types)
    }

    pub fn status(&self, name: &str) -> Res<Id> {
        Self::check("status", name, self.statuses)
    }

    pub fn weather(&self, name: &str) -> Res<Id> {
        Self::check("weather", name, self.weathers)
    }

    /// `volatile(found, kind)`: checked against the condition ids of a version 2 table only.
    pub fn volatile(&self, found: &str, kind: Option<&str>) -> Res {
        if self.conditions.is_some() {
            self.resolve_volatile(found, kind)?;
        }
        Ok(())
    }

    /// `resolve_volatile`: the id itself, or the id without its derived number or stat suffix.
    pub fn resolve_volatile(&self, found: &str, kind: Option<&str>) -> Res<Id> {
        let Some(conditions) = self.conditions else {
            return refuse(
                Class::Vocabulary,
                format_args!(
                    "cannot resolve volatile {} without a condition list",
                    Repr(found)
                ),
            );
        };
        let stripped = strip_derived(found);
        if has(conditions, found) || PROTOCOL_VOLATILES.contains(&found) {
            return id_of(found);
        }
        if has(conditions, stripped) || PROTOCOL_VOLATILES.contains(&stripped) {
            return id_of(stripped);
        }
        let named = match kind {
            Some("move") => has(self.moves, found),
            Some("ability") => has(self.abilities, found),
            Some("item") => has(self.items, found),
            _ => has(self.moves, found) || has(self.abilities, found) || has(self.items, found),
        };
        if named {
            id_of(found)
        } else {
            refuse(
                Class::Vocabulary,
                format_args!("unknown volatile {}", Repr(found)),
            )
        }
    }

    /// `passed_volatiles(cause, held)`: the volatiles a `batonpass` or `shedtail` switch hands over.
    pub fn passed_volatiles<const N: usize>(
        &self,
        cause: &str,
        held: &[Id],
    ) -> Res<FixedVec<Id, N>> {
        let (Some(not_copied), Some(shed)) = (self.not_copied, self.shed_tail_copies) else {
            return refuse(
                Class::Vocabulary,
                format_args!("no volatile-copy table for this engine and format"),
            );
        };
        let mut out: FixedVec<Id, N> = FixedVec::new();
        for id in held {
            let kept = if cause == "shedtail" {
                has(shed, id.as_str())
            } else {
                !has(not_copied, id.as_str()) && !has(not_copied, strip_derived(id.as_str()))
            };
            if kept && out.push(Field::Volatiles, *id).is_err() {
                return cap(Field::Volatiles);
            }
        }
        Ok(out)
    }

    /// Whether `Fail` is the capacity refusal (a helper for the callers' tests).
    #[must_use]
    pub const fn is_cap(fail: &Fail) -> bool {
        matches!(fail, Fail::Cap(_))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPECIES: [(&str, &str); 3] = [("a", "a"), ("amega", "a"), ("b", "b")];
    const MOVES: [&str; 2] = ["firespin", "tackle"];
    const ITEMS: [&str; 1] = ["leftovers"];
    const ABILITIES: [&str; 1] = ["illusion"];
    const STATUSES: [&str; 2] = ["brn", "par"];
    const WEATHERS: [&str; 1] = ["sunnyday"];
    const TERRAINS: [&str; 1] = ["grassyterrain"];
    const TYPES: [&str; 2] = ["fire", "water"];
    const CONDITIONS: [&str; 3] = ["protosynthesis", "stockpile", "taunt"];
    const NOT_COPIED: [&str; 2] = ["stockpile", "taunt"];
    const SHED: [&str; 1] = ["substitute"];

    fn vocab(conditions: bool) -> Vocab<'static> {
        Vocab {
            species: &SPECIES,
            moves: &MOVES,
            items: &ITEMS,
            abilities: &ABILITIES,
            statuses: &STATUSES,
            weathers: &WEATHERS,
            terrains: &TERRAINS,
            types: &TYPES,
            conditions: conditions.then_some(&CONDITIONS[..]),
            not_copied: Some(&NOT_COPIED),
            shed_tail_copies: Some(&SHED),
            stall_moves: None,
            ally_side_moves: &[],
            form_abilities: &[],
            history: None,
        }
    }

    #[test]
    fn derived_suffixes_follow_the_regular_expression() {
        assert_eq!(strip_derived("stockpile2"), "stockpile");
        assert_eq!(strip_derived("protosynthesisatk"), "protosynthesis");
        assert_eq!(strip_derived("protosynthesisspe"), "protosynthesis");
        assert_eq!(strip_derived("taunt"), "taunt");
        assert_eq!(strip_derived("a12"), "a");
        assert_eq!(strip_derived("12spe"), "12");
        assert_eq!(strip_derived(""), "");
    }

    #[test]
    fn names_resolve_through_the_lists_and_unknown_ones_are_vocabulary_errors() {
        let v = vocab(true);
        assert_eq!(v.species("A-Mega").unwrap().as_str(), "amega");
        assert_eq!(v.base_species("amega").unwrap().as_str(), "a");
        assert_eq!(v.move_("Fire Spin").unwrap().as_str(), "firespin");
        assert!(matches!(
            v.item("Nothing"),
            Err(Fail::Refuse(Class::Vocabulary, m)) if m.as_str() == "unknown item 'Nothing'"
        ));
        assert!(matches!(
            v.species("zz"),
            Err(Fail::Refuse(Class::Vocabulary, _))
        ));
        assert!(matches!(
            v.base_species("zz"),
            Err(Fail::Refuse(Class::Vocabulary, _))
        ));
        assert_eq!(v.status("brn").unwrap().as_str(), "brn");
        assert_eq!(v.weather("SunnyDay").unwrap().as_str(), "sunnyday");
        assert_eq!(v.type_("Fire").unwrap().as_str(), "fire");
        assert_eq!(v.ability("Illusion").unwrap().as_str(), "illusion");
        assert!(Vocab::is_cap(&Fail::Cap(Field::Id)));
    }

    #[test]
    fn volatiles_resolve_as_conditions_derived_names_protocol_words_or_named_things() {
        let v = vocab(true);
        assert_eq!(v.resolve_volatile("taunt", None).unwrap().as_str(), "taunt");
        assert_eq!(
            v.resolve_volatile("stockpile2", None).unwrap().as_str(),
            "stockpile"
        );
        assert_eq!(
            v.resolve_volatile("typechange", None).unwrap().as_str(),
            "typechange"
        );
        assert_eq!(
            v.resolve_volatile("fallen3", None).unwrap().as_str(),
            "fallen"
        );
        assert_eq!(
            v.resolve_volatile("firespin", Some("move"))
                .unwrap()
                .as_str(),
            "firespin"
        );
        assert!(v.resolve_volatile("firespin", Some("item")).is_err());
        assert!(v.resolve_volatile("leftovers", Some("item")).is_ok());
        assert!(v.resolve_volatile("illusion", Some("ability")).is_ok());
        assert!(v.resolve_volatile("firespin", None).is_ok());
        assert!(v.resolve_volatile("leftovers", None).is_ok());
        assert!(v.resolve_volatile("illusion", None).is_ok());
        assert!(matches!(
            v.resolve_volatile("nope", None),
            Err(Fail::Refuse(Class::Vocabulary, m)) if m.as_str() == "unknown volatile 'nope'"
        ));
        assert!(v.volatile("nope", None).is_err());
        let v1 = vocab(false);
        assert!(v1.volatile("nope", None).is_ok());
        assert!(v1.resolve_volatile("nope", None).is_err());
    }

    #[test]
    fn a_passing_switch_keeps_what_the_table_says() {
        let v = vocab(true);
        let held = [
            to_id("taunt").unwrap(),
            to_id("substitute").unwrap(),
            to_id("stockpile2").unwrap(),
            to_id("other").unwrap(),
        ];
        let baton: FixedVec<Id, 4> = v.passed_volatiles("batonpass", &held).unwrap();
        let names: [&str; 2] = [
            baton.as_slice().first().map_or("", Id::as_str),
            baton.as_slice().get(1).map_or("", Id::as_str),
        ];
        assert_eq!(baton.len(), 2);
        assert_eq!(names, ["substitute", "other"]);
        let shed: FixedVec<Id, 4> = v.passed_volatiles("shedtail", &held).unwrap();
        assert_eq!(shed.len(), 1);
        let small: Result<FixedVec<Id, 1>, Fail> = v.passed_volatiles("batonpass", &held);
        assert!(matches!(small, Err(Fail::Cap(Field::Volatiles))));
        let mut none = vocab(true);
        none.not_copied = None;
        let missing: Result<FixedVec<Id, 4>, Fail> = none.passed_volatiles("batonpass", &held);
        assert!(matches!(missing, Err(Fail::Refuse(Class::Vocabulary, _))));
    }
}
