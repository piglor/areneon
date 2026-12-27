//! The policy port of the worker (ADR-034 section 1) and the deterministic fake policy.
//!
//! The worker owns the slots, the encoder, the sampler and the scripted seats; what it asks of a policy is one thing:
//! probabilities for the parked rows of a half-wave, written in place into the half-wave's answer buffer. The port is
//! what the ring client implements (`ring/1`); [`FakePolicy`] is the implementation for tests, so the protocol and the
//! records are checked without a GPU. A policy sees the encoder's rows of a player's own view and nothing else.

use std::fmt;

use areneon_loop::encode::RowTensor;
use areneon_loop::engine::Role;
use areneon_loop::host::RowInfo;
use areneon_loop::json::Json;
use areneon_loop::policy_id::Bucket;

/// The policy could not answer; the attempt fails as a whole. The message states a rule, never a value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortError(pub String);

impl fmt::Display for PortError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PortError {}

/// The parked rows of one half-wave, as the host describes them, with the half-wave's row buffers and its answer buffer.
///
/// Only the worker's issuing loop builds one (the constructor is private to the worker), from the host it holds
/// mutably borrowed: `answers` is that borrow of the host's answer buffer, so a `Batch<'h>` cannot outlive the host's
/// arena the tensors point into, and the host cannot be advanced or applied while a batch exists. That lifetime is what
/// makes the ring client's views of the arena sound (`ring_sys::views`). A compile-fail doc test of "a batch outlives
/// its host" is not feasible: the constructor is crate-private, so no doc test (an external crate) can name it, and
/// the in-crate tests are all compiled, not failing; the loop's own borrow of `host.answers` enforces it.
pub struct Batch<'h> {
    pub(super) half: usize,
    pub(super) temperature_ppm: u32,
    pub(super) rows: &'h [RowInfo],
    pub(super) tensors: &'h [RowTensor],
    /// Where the probabilities go: `answer_len` values, row after row.
    pub(super) answers: &'h mut [f32],
}

impl<'h> Batch<'h> {
    pub(super) const fn new(
        half: usize,
        temperature_ppm: u32,
        rows: &'h [RowInfo],
        tensors: &'h [RowTensor],
        answers: &'h mut [f32],
    ) -> Self {
        Self {
            half,
            temperature_ppm,
            rows,
            tensors,
            answers,
        }
    }

    /// The answer buffer to fill: the sum of the rows' candidates, in the rows' order.
    pub fn answers_mut(&mut self) -> &mut [f32] {
        self.answers
    }

    /// The half-wave.
    #[must_use]
    pub const fn half(&self) -> usize {
        self.half
    }

    /// The request's sampling temperature in parts per million (1 to 1,000,000): the policy tempers its softmax with it
    /// (the fake policy ignores it).
    #[must_use]
    pub const fn temperature_ppm(&self) -> u32 {
        self.temperature_ppm
    }

    /// The rows in answer-buffer order: row after row, each row's candidates contiguous from its `offset`.
    #[must_use]
    pub const fn rows(&self) -> &[RowInfo] {
        self.rows
    }

    /// The encoder's buffers of the half-wave (fixed for the host's life); the rows' places index them.
    #[must_use]
    pub const fn tensors(&self) -> &[RowTensor] {
        self.tensors
    }
}

/// Probabilities for parked rows.
pub trait PolicyPort {
    /// The environment document written as `inference-env.json` (the fingerprint, ADR-032 section 4): an
    /// attempt rerun must find it the same, apart from the R-inv entry.
    ///
    /// # Errors
    /// The policy cannot state its environment.
    fn environment(&mut self) -> Result<Json, PortError>;

    /// Replace the environment document a later [`PolicyPort::environment`] states: a worker that plays many requests
    /// re-reads its environment file before each one. A policy whose environment is fixed ignores it.
    fn set_environment(&mut self, _environment: Json) {}

    /// Whether this policy can play at the request's sampling temperature (parts per million), asked once before any
    /// game starts. A policy whose temperature is not the request's to set refuses here.
    ///
    /// # Errors
    /// The policy cannot play at this temperature.
    fn accepts_temperature(&self, _temperature_ppm: u32) -> Result<(), PortError> {
        Ok(())
    }

    /// Called once, before the first game starts, with the encoder's buffers of the first half-wave (empty when the host
    /// encodes no rows): a port that holds a shared object checks its layout against them and waits for its peer here.
    ///
    /// # Errors
    /// The peer is not what this worker was built for, or is not ready in time.
    fn ready(&mut self, _tensors: &[RowTensor]) -> Result<(), PortError> {
        Ok(())
    }

    /// Write each row's probabilities over its candidates into `answers` at the row's offset
    /// (`answers.len()` is the sum of the rows' candidates).
    ///
    /// # Errors
    /// The forward pass failed or the policy's reply broke its contract.
    fn infer(&mut self, batch: &mut Batch<'_>) -> Result<(), PortError>;

    /// As [`PolicyPort::infer`] for several parked half-waves, of different hosts, at once. A row's answer is the one it
    /// gets alone; a port whose forward pass can hold rows of all of them overrides this.
    ///
    /// # Errors
    /// As [`PolicyPort::infer`].
    fn infer_together(&mut self, batches: &mut [Batch<'_>]) -> Result<(), PortError> {
        batches.iter_mut().try_for_each(|batch| self.infer(batch))
    }

    /// The forward passes issued so far (one per replay of a (role, bucket) graph).
    fn replays(&self) -> u64;
}

/// The integer weights of the fake policy for one row: a function of the row's own counts and ids only, so the
/// Python twin of the parity test (`tests/ml/native_play/test_rust_worker_parity.py`) computes the same values.
#[must_use]
pub fn fake_weights(row: &RowInfo) -> Vec<u32> {
    let role: u64 = match row.role {
        Role::Preview => 0,
        Role::Battle => 1,
    };
    let seat = row.seat.index() as u64;
    let seq = u64::from(row.request_seq);
    let n = row.candidates as u64;
    (0..n)
        .map(|i| {
            let mixed = i * 31 + seat * 17 + seq * 13 + n * 7 + role * 5;
            1 + u32::try_from(mixed % 8).unwrap_or(0)
        })
        .collect()
}

/// A deterministic policy with no network: each row's probabilities are its [`fake_weights`] over their sum, in
/// `f32`. It counts replays as a graph runner would: rows of one (role, bucket) go in chunks of the bucket's rows.
pub struct FakePolicy {
    buckets: Vec<Bucket>,
    replays: u64,
}

impl FakePolicy {
    #[must_use]
    pub fn new(buckets: &[Bucket]) -> Self {
        Self {
            buckets: buckets.to_vec(),
            replays: 0,
        }
    }
}

/// The environment of the fake policy: the fingerprint's fields, all stated as absent.
#[must_use]
pub fn fake_environment() -> Json {
    let fields = [
        "gpu_name",
        "sm_count",
        "compute_capability",
        "driver_version",
        "cuda_runtime_version",
        "cublas_version",
        "cudnn_version",
        "torch_version",
        "cublas_workspace_config",
        "matmul_allow_tf32",
        "cudnn_allow_tf32",
        "float32_matmul_precision",
        "torch_compile",
        "graph_config_hash",
    ];
    let mut pairs: Vec<(String, Json)> = fields
        .iter()
        .map(|f| ((*f).to_owned(), Json::Null))
        .collect();
    pairs.push((
        "r_inv".to_owned(),
        Json::obj([
            ("result", Json::str("passed")),
            ("queries", Json::Int(0)),
            ("report_sha256", Json::str(&"0".repeat(64))),
        ]),
    ));
    Json::Obj(pairs)
}

impl PolicyPort for FakePolicy {
    fn environment(&mut self) -> Result<Json, PortError> {
        Ok(fake_environment())
    }

    #[allow(clippy::cast_precision_loss)] // weights are at most 8 and sums far below 2^24
    fn infer(&mut self, batch: &mut Batch<'_>) -> Result<(), PortError> {
        let rows = batch.rows;
        let answers = &mut *batch.answers;
        let mut graphs = std::collections::BTreeMap::<(Role, u32), u64>::new();
        for row in rows {
            let weights = fake_weights(row);
            let total: u32 = weights.iter().sum();
            let out = answers
                .get_mut(row.offset..row.offset + row.candidates)
                .ok_or_else(|| PortError("a row lies outside the answer buffer".to_owned()))?;
            for (slot, weight) in out.iter_mut().zip(&weights) {
                *slot = *weight as f32 / total as f32;
            }
            *graphs.entry((row.role, row.bucket)).or_default() += 1;
        }
        for ((_, width), rows) in graphs {
            let capacity = self
                .buckets
                .iter()
                .find(|b| b.max_candidates == width)
                .map(|b| u64::from(b.rows))
                .filter(|n| *n > 0)
                .ok_or_else(|| {
                    PortError("a row names a bucket the policy does not hold".to_owned())
                })?;
            self.replays += rows.div_ceil(capacity);
        }
        Ok(())
    }

    fn replays(&self) -> u64 {
        self.replays
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use areneon_loop::sampler::Player;

    fn row(
        seat: Player,
        seq: u32,
        candidates: usize,
        offset: usize,
        bucket: u32,
        role: Role,
    ) -> RowInfo {
        RowInfo {
            role,
            bucket,
            slot: 0,
            seat,
            request_seq: seq,
            candidates,
            offset,
            row: None,
        }
    }

    fn buckets() -> Vec<Bucket> {
        vec![
            Bucket {
                max_candidates: 4,
                rows: 2,
            },
            Bucket {
                max_candidates: 8,
                rows: 1,
            },
        ]
    }

    #[test]
    fn the_weights_are_the_documented_integers() {
        // i * 31 + seat * 17 + seq * 13 + n * 7 + role * 5, mod 8, plus 1
        assert_eq!(
            fake_weights(&row(Player::P1, 1, 3, 0, 4, Role::Battle)),
            vec![
                1 + (13 + 21 + 5) % 8,
                1 + (31 + 13 + 21 + 5) % 8,
                1 + (62 + 13 + 21 + 5) % 8
            ]
        );
        assert_ne!(
            fake_weights(&row(Player::P1, 1, 3, 0, 4, Role::Battle)),
            fake_weights(&row(Player::P2, 1, 3, 0, 4, Role::Preview))
        );
    }

    #[test]
    fn rows_get_probabilities_and_replays_count_chunks_of_the_bucket() {
        let rows = [
            row(Player::P1, 1, 3, 0, 4, Role::Battle),
            row(Player::P2, 1, 2, 3, 4, Role::Battle),
            row(Player::P1, 2, 4, 5, 4, Role::Battle),
            row(Player::P1, 1, 6, 9, 8, Role::Preview),
        ];
        let mut policy = FakePolicy::new(&buckets());
        let mut answers = vec![0.0_f32; 15];
        policy
            .infer(&mut Batch::new(0, 1_000_000, &rows, &[], &mut answers))
            .unwrap();
        for r in &rows {
            let total: f32 = answers[r.offset..r.offset + r.candidates].iter().sum();
            assert!((total - 1.0).abs() < 1e-6);
        }
        // three rows of the width-4 bucket in chunks of 2, one of width 8 in chunks of 1
        assert_eq!(policy.replays(), 2 + 1);
        assert!(policy.environment().unwrap().jcs().contains("\"r_inv\""));
    }

    #[test]
    fn a_row_outside_the_buffer_or_a_bucket_is_refused() {
        let mut policy = FakePolicy::new(&buckets());
        let rows = [row(Player::P1, 1, 3, 0, 4, Role::Battle)];
        let mut short = vec![0.0_f32; 2];
        assert!(
            policy
                .infer(&mut Batch::new(0, 1_000_000, &rows, &[], &mut short))
                .unwrap_err()
                .0
                .contains("outside")
        );
        let rows = [row(Player::P1, 1, 3, 0, 5, Role::Battle)];
        let mut answers = vec![0.0_f32; 3];
        assert!(
            policy
                .infer(&mut Batch::new(0, 1_000_000, &rows, &[], &mut answers))
                .unwrap_err()
                .0
                .contains("bucket")
        );
    }
}
