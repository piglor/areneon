//! The native observation core (ADR-033 section 1), step A0: the skeleton.
//!
//! `no_std`, fixed capacity, no `unsafe`, no engine dependency (a `cargo metadata` test), and no panic
//! path: every failure is a typed [`CoreError`], because a panic in the PTX build is a message-less trap.
//! The reader, the encoder and the assumed sets are ports of later steps; A0 holds the views they will
//! fill, the capacities and a [`Stub`] that refuses every view as not ported, which the bit-equality
//! harness uses as the Rust slot.

#![no_std]
#![cfg_attr(
    test,
    allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

pub mod assumed;
pub mod capacity;
pub mod encoder;
pub mod error;
pub mod features;
pub mod fixed;
pub mod held_facts;
pub mod history;
pub mod json;
pub mod line;
pub mod player_view;
pub mod public;
pub mod reducer;
pub mod refusal;
pub mod session;
pub mod stub;
pub mod view;
pub mod world;

pub use error::CoreError;
pub use player_view::{PlayerView, ValidatedRequest, ValidatorToken};
pub use stub::Stub;
pub use view::View;
