//! The opponent belief of the closed regime, natively (ADR-025 section 3, ADR-027): a port of `@areneon/opponent-model`,
//! built from the seat's own channel, the hashed prior and the engine data only. Exact arithmetic throughout: no float.

pub mod disguise;
pub mod fields;
pub mod item_clause;
pub mod moves;
pub mod names;
pub mod prior;
pub mod ratio;
pub mod recent;
pub mod sheet;
pub mod slot;
pub mod slot_plan;
pub mod solve;
pub mod trapping;
pub mod vocab;
