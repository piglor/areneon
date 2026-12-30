//! The Python host extension of the native training loop (ADR-032 section 3, step L3b).
//!
//! [`core`] is everything that is not Python: the setup of a [`areneon_loop::host::Host`] over the Ninjask engine
//! port, and the plain-tuple views the extension returns. `python` (feature `python`) is the thin binding of the
//! methods in [`areneon_loop::host::EXPORTS`] and nothing else; `tests/surface.rs` holds it to that list.
//!
//! [`worker`] is the same host driven by a Rust process instead of Python (ADR-034 section 1, step I3): the
//! `wave-request/1` protocol, the issuing loop, the policy behind a port and the events, with no Python.

pub mod core;
pub mod features_config;
pub mod worker;

#[cfg(feature = "python")]
mod python;
