//! The native observation std shell (ADR-033 section 1), step A0.
//!
//! A0 holds what must exist before any port code: the JCS writer ([`jcs`]), the bit-equality harness that
//! compares the references with each other and, later, with the Rust twin ([`harness`]), the corpora list
//! ([`corpus`]) and the release identity: `bit-equality.json`, its staleness check and the `commit`
//! derivation with its checkout rules ([`identity`]). No reader, encoder or port is here.
//!
//! A4 adds the legality cache of section 5: [`cache`] (`LegalityCache`, its key and outcome), [`store`] (the append-only,
//! hash-chained file of a run root), [`service`] (the client of the Node legality service) and [`cache_cli`] (prewarm and verify).

#![cfg_attr(
    test,
    allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

pub mod active;
pub mod assumed_driver;
pub mod cache;
pub mod cache_cli;
pub mod cli;
pub mod corpus;
pub mod encoder_driver;
pub mod encoder_options;
pub mod feature_rows;
pub mod harness;
pub mod history_driver;
pub mod identity;
pub mod jcs;
pub mod player_view;
pub mod public_driver;
pub mod query_digest;
pub mod reducer_driver;
pub mod references;
pub mod rows_driver;
pub mod service;
pub mod sheet_block;
pub mod sheet_sets;
pub mod shown_state;
pub mod store;
pub mod world_driver;
