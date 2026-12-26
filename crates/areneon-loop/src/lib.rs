//! The native training loop's core (ADR-032, steps L0 and L2).
//!
//! L0 holds what must be bit-equal to the Python worker and the TypeScript harness before any loop
//! exists: the draw `u` and the choice among candidates ([`sampler`]), and the `policy:` identity with
//! the `native-wave` inference member ([`policy_id`]). L2 adds the wave scheduler ([`wave`]): slots in two
//! half-waves, the policy-row buffer by role and candidate bucket ([`policy`]), refill in plan order
//! ([`plan`]), inline scripted seats, `[Unavailable choice]` refusals, the asynchronous advance, wait and
//! apply, and the `NativeGameRecord` ([`record`]). The engine is a port ([`engine`]); [`fake`] is the
//! exact test double. L3 adds the per-seat channel ([`seat_log`]: a seat's stream is recorded only through
//! the `PlayerView` validator) and the play host ([`host`]: the calls the Python extension exports, with a
//! pinned answer buffer per half-wave). L3c adds the encoder rows ([`encode`]: each parked policy request is
//! encoded from the seat's own validated channel into a pinned arena, with the whole-query digest). The crate
//! has no CUDA, torch or network dependency and decides nothing about mechanics or legality.

pub mod active;
pub mod belief;
pub mod damage_aware;
pub mod damage_seat;
pub mod encode;
pub mod engine;
pub mod fake;
pub mod features;
pub mod held_facts;
pub mod host;
pub mod json;
pub mod native_port;
pub mod native_probe;
pub mod observed;
pub mod plan;
pub mod policy;
pub mod policy_id;
pub mod priors;
pub mod record;
pub mod replay;
pub mod routing;
pub mod row_probe;
pub mod sampler;
pub mod seat_log;
pub mod shadow;
pub mod sheet_open;
pub mod wave;
pub mod wire;
