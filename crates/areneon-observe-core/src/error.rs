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
                "lines"
            ]
        );
    }
}
