//! The native training loop's deterministic core (ADR-032, step L0).
//!
//! This crate holds what must be bit-equal to the Python worker and the TypeScript harness before any
//! loop exists: the draw `u` and the choice among candidates ([`sampler`]), and the `policy:` identity
//! with the `native-wave` inference member ([`policy_id`]). It has no engine, no GPU, no torch and no
//! network dependency, and it decides nothing about mechanics or legality.

pub mod json;
pub mod policy_id;
pub mod sampler;
