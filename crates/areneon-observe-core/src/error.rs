//! The typed failures of the core. No panic path: every one is a value.

use crate::view::View;

/// The capacity rows an overflow can name (the margin rows of ADR-033 section 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Field {
    Volatiles,
    Moves,
    Roster,
    SideConditions,
    FieldConditions,
    Derived,
    Nickname,
    Lines,
    Id,
    Text,
    Labels,
    Flags,
    Reason,
    Caption,
    Stats,
    Pp,
    Tags,
    Number,
    Candidates,
    Actives,
    Buffer,
    Abilities,
}

impl Field {
    /// The name a fallback count carries.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Field::Volatiles => "volatiles",
            Field::Moves => "moves",
            Field::Roster => "roster",
            Field::SideConditions => "side_conditions",
            Field::FieldConditions => "field_conditions",
            Field::Derived => "derived",
            Field::Nickname => "nickname",
            Field::Lines => "lines",
            Field::Id => "id",
            Field::Text => "text",
            Field::Labels => "labels",
            Field::Flags => "flags",
            Field::Reason => "reason",
            Field::Caption => "caption",
            Field::Stats => "stats",
            Field::Pp => "pp",
            Field::Tags => "tags",
            Field::Number => "number",
            Field::Candidates => "candidates",
            Field::Actives => "actives",
            Field::Buffer => "buffer",
            Field::Abilities => "abilities",
        }
    }
}

/// A refusal of the native reader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoreError {
    /// A margin row overflowed: an observation fallback for the game, never a truncation.
    Overflow(Field),
    /// The view is not ported yet (A0 holds the skeleton only).
    NotPorted(View),
}

impl CoreError {
    /// A fixed message that quotes no input.
    #[must_use]
    pub const fn message(self) -> &'static str {
        match self {
            CoreError::Overflow(_) => "a fixed capacity was exceeded",
            CoreError::NotPorted(_) => "the view is not ported yet",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_quote_nothing_and_names_are_stable() {
        assert_eq!(
            CoreError::Overflow(Field::Lines).message(),
            "a fixed capacity was exceeded"
        );
        assert_eq!(
            CoreError::NotPorted(View::Rows).message(),
            "the view is not ported yet"
        );
        let names = [
            Field::Volatiles,
            Field::Moves,
            Field::Roster,
            Field::SideConditions,
            Field::FieldConditions,
            Field::Derived,
            Field::Nickname,
            Field::Lines,
            Field::Id,
            Field::Text,
            Field::Labels,
            Field::Flags,
            Field::Reason,
            Field::Caption,
            Field::Stats,
            Field::Pp,
            Field::Tags,
            Field::Number,
            Field::Candidates,
            Field::Actives,
            Field::Buffer,
            Field::Abilities,
        ]
        .map(Field::name);
        assert_eq!(
            names,
            [
                "volatiles",
                "moves",
                "roster",
                "side_conditions",
                "field_conditions",
                "derived",
                "nickname",
                "lines",
                "id",
                "text",
                "labels",
                "flags",
                "reason",
                "caption",
                "stats",
                "pp",
                "tags",
                "number",
                "candidates",
                "actives",
                "buffer",
                "abilities"
            ]
        );
    }
}
