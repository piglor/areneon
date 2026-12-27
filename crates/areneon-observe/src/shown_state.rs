//! What a Pokemon on the field is now, where that differs from its set, on either side: the Rust twin of `shown-state.ts`, which
//! `probe-damage/4` and `probe-damage-sheet/1` read. Everything here comes from the player's own channel and the reader's state of it. No
//! form, move or ability is named: which forms exist only in battle is the engine's word (`form-table.json`, read by `rows_driver`).

// `Value["key"]` of serde_json never panics (a missing key is `Null`), which is what the indexing lint cannot see.
#![allow(clippy::indexing_slicing)]

use serde_json::Value;

/// What the probe is asked to put in the place of a suppressed ability.
pub const NO_ABILITY: &str = "noability";

/// Why a Pokemon has no number: its own state, or a sheet that gives no set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Unpriced {
    Transformed,
    ChangedTypes,
    NoSheetEntry,
    NoLegalSet,
    StatusBlocked,
}

impl Unpriced {
    /// The name a run counts the cause under.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Unpriced::Transformed => "transformed",
            Unpriced::ChangedTypes => "changed_types",
            Unpriced::NoSheetEntry => "no_sheet_entry",
            Unpriced::NoLegalSet => "no_legal_set",
            Unpriced::StatusBlocked => "status_blocked",
        }
    }
}

/// The id the engine gives a name (`toID`): lowercase letters and digits.
#[must_use]
pub fn to_id(name: &str) -> String {
    name.chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// A Pokemon that is transformed, or whose types were changed or added to.
#[must_use]
pub fn unpriced_state(mon: &Value) -> Option<Unpriced> {
    let has = |id: &str| {
        mon["volatiles"]
            .as_array()
            .is_some_and(|list| list.iter().any(|v| v == id))
    };
    if has("transform") {
        return Some(Unpriced::Transformed);
    }
    (has("typechange") || has("typeadd")).then_some(Unpriced::ChangedTypes)
}

/// What a query declares for a Pokemon whose set gives `given` and for which the player sees `shown` (`None`: nothing says).
#[must_use]
pub fn ability_to_declare(given: &str, shown: Option<&str>, suppressed: bool) -> Option<String> {
    if suppressed {
        return Some(NO_ABILITY.to_owned());
    }
    shown.filter(|ability| *ability != given).map(str::to_owned)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_state_without_a_number_has_its_cause() {
        let state = |ids: Value| unpriced_state(&json!({"volatiles": ids}));
        assert_eq!(
            state(json!(["typeadd", "transform"])),
            Some(Unpriced::Transformed)
        );
        assert_eq!(state(json!(["typeadd"])), Some(Unpriced::ChangedTypes));
        assert_eq!(state(json!(["typechange"])), Some(Unpriced::ChangedTypes));
        assert_eq!(state(json!(["confusion"])), None);
        let names: Vec<&str> = [
            Unpriced::Transformed,
            Unpriced::ChangedTypes,
            Unpriced::NoSheetEntry,
            Unpriced::NoLegalSet,
            Unpriced::StatusBlocked,
        ]
        .into_iter()
        .map(Unpriced::name)
        .collect();
        assert_eq!(
            names,
            [
                "transformed",
                "changed_types",
                "no_sheet_entry",
                "no_legal_set",
                "status_blocked"
            ]
        );
    }

    #[test]
    fn an_ability_is_declared_only_where_the_set_does_not_give_it() {
        assert_eq!(ability_to_declare("blaze", Some("blaze"), false), None);
        assert_eq!(ability_to_declare("blaze", None, false), None);
        let levitate = Some("levitate");
        assert_eq!(
            ability_to_declare("blaze", levitate, false),
            Some("levitate".to_owned())
        );
        assert_eq!(
            ability_to_declare("blaze", levitate, true),
            Some(NO_ABILITY.to_owned())
        );
    }
}
