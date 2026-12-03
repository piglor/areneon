//! The native observation std shell (ADR-033 section 1), step A0.
//!
//! A0 holds what must exist before any port code: the JCS writer ([`jcs`]), the bit-equality harness that
//! compares the references with each other and, later, with the Rust twin ([`harness`]), the corpora list
//! ([`corpus`]) and the release identity: `bit-equality.json`, its staleness check and the `commit`
//! derivation with its checkout rules ([`identity`]). No reader, encoder or port is here.

#![cfg_attr(
    test,
    allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

pub mod cli;
pub mod corpus;
pub mod harness;
pub mod history_driver;
pub mod identity;
pub mod jcs;
pub mod player_view;
pub mod public_driver;
pub mod reducer_driver;
pub mod references;
pub mod world_driver;
