//! The native reducer (ADR-033 section 3, step A2e): a port of the Python log-to-state reducer
//! (`ml/areneon_ml/reducer/`). One player's own channel and own team go in, the reduced state comes out as the
//! canonical JSON of `state.to_dict()`, with the reference's typed refusals. The Illusion machinery (`|replace|`, the
//! settle of a disguise, the phantom entries) and the engine team sheet (`|showteam|`) are ported with it.

#![allow(
    clippy::too_many_lines,
    clippy::struct_excessive_bools,
    clippy::large_enum_variant,
    clippy::large_stack_arrays,
    clippy::large_types_passed_by_value,
    clippy::result_large_err,
    clippy::type_complexity,
    clippy::needless_pass_by_value,
    clippy::unused_self,
    clippy::similar_names,
    clippy::match_same_arms,
    clippy::single_match_else,
    clippy::missing_errors_doc,
    clippy::collapsible_if,
    clippy::collapsible_else_if
)]

pub mod feed;
pub mod request;
pub mod sheet;
pub mod state;
pub mod text;
pub mod vocab;

pub use feed::{CRASH, Reducer, StateError, TeamSet};
pub use request::{ReqActive, ReqKind, ReqMon, ReqMove, RequestInput};
pub use text::{Class, Fail};
pub use vocab::Vocab;
