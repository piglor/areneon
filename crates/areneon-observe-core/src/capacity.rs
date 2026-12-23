//! Fixed capacities (ADR-033 section 1). Where the engine's data or a format rule bounds a field the capacity is
//! that bound, read at table load; elsewhere it is twice the measured maximum over the committed channels.

use crate::error::{CoreError, Field};

/// Volatiles per Pokemon (measured 3, no engine bound).
pub const VOLATILES: usize = 16;
/// Moves of an own Pokemon or a sheet entry (four slots).
pub const MOVES: usize = 8;
/// Moves a Pokemon has shown. The most is 9: four of its own, four of an Illusion user shown as it, and Struggle.
pub const MOVES_REVEALED: usize = 16;
/// Roster entries per side, phantoms included (measured 7).
pub const ROSTER: usize = 12;
/// Derived suffixes per Pokemon (measured 1).
pub const DERIVED: usize = 4;
/// Nickname bytes: the validator's 18 UTF-16 units, at most 3 UTF-8 bytes each, a surrogate pair being 4 bytes for 2 units.
pub const NICKNAME_BYTES: usize = 54;

/// The two capacities the engine's data bounds, counted from the hashed condition export at table load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineBound {
    /// Side-condition ids of the format's mod.
    pub side_conditions: usize,
    /// Pseudo-weather ids of the format's mod.
    pub field_conditions: usize,
}

impl EngineBound {
    /// The bounds from the export's counts. An empty list is a refusal: a table with no side condition is not the engine's.
    ///
    /// # Errors
    /// [`CoreError::Overflow`] naming the field when a count is zero.
    pub const fn new(side_conditions: usize, field_conditions: usize) -> Result<Self, CoreError> {
        if side_conditions == 0 {
            return Err(CoreError::Overflow(Field::SideConditions));
        }
        if field_conditions == 0 {
            return Err(CoreError::Overflow(Field::FieldConditions));
        }
        Ok(Self {
            side_conditions,
            field_conditions,
        })
    }

    /// Whether `count` side conditions fit (each id is held at most once, so they always do when the table is right).
    ///
    /// # Errors
    /// [`CoreError::Overflow`] when `count` exceeds the bound.
    pub const fn check_side_conditions(&self, count: usize) -> Result<(), CoreError> {
        if count > self.side_conditions {
            Err(CoreError::Overflow(Field::SideConditions))
        } else {
            Ok(())
        }
    }

    /// Whether `count` field conditions fit.
    ///
    /// # Errors
    /// [`CoreError::Overflow`] when `count` exceeds the bound.
    pub const fn check_field_conditions(&self, count: usize) -> Result<(), CoreError> {
        if count > self.field_conditions {
            Err(CoreError::Overflow(Field::FieldConditions))
        } else {
            Ok(())
        }
    }
}

/// A margin row's check: `count` against `capacity`, a typed refusal naming `field` (an observation fallback, never a truncation).
///
/// # Errors
/// [`CoreError::Overflow`] when `count` exceeds `capacity`.
pub const fn fits(field: Field, count: usize, capacity: usize) -> Result<(), CoreError> {
    if count > capacity {
        Err(CoreError::Overflow(field))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn margin_rows_refuse_exactly_past_the_capacity() {
        assert_eq!(fits(Field::Volatiles, VOLATILES, VOLATILES), Ok(()));
        assert_eq!(
            fits(Field::Volatiles, VOLATILES + 1, VOLATILES),
            Err(CoreError::Overflow(Field::Volatiles))
        );
        assert_eq!(
            fits(Field::Moves, MOVES + 1, MOVES),
            Err(CoreError::Overflow(Field::Moves))
        );
    }

    #[test]
    fn engine_bounds_come_from_the_table_and_an_empty_table_is_refused() {
        let bound = EngineBound::new(16, 8).unwrap();
        assert_eq!(bound.check_side_conditions(16), Ok(()));
        assert_eq!(
            bound.check_side_conditions(17),
            Err(CoreError::Overflow(Field::SideConditions))
        );
        assert_eq!(bound.check_field_conditions(8), Ok(()));
        assert_eq!(
            bound.check_field_conditions(9),
            Err(CoreError::Overflow(Field::FieldConditions))
        );
        assert_eq!(
            EngineBound::new(0, 8),
            Err(CoreError::Overflow(Field::SideConditions))
        );
        assert_eq!(
            EngineBound::new(16, 0),
            Err(CoreError::Overflow(Field::FieldConditions))
        );
    }

    #[test]
    fn the_capacities_are_the_adr_table() {
        assert_eq!(
            (
                VOLATILES,
                MOVES,
                MOVES_REVEALED,
                ROSTER,
                DERIVED,
                NICKNAME_BYTES
            ),
            (16, 8, 16, 12, 4, 54)
        );
    }
}
