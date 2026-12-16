//! The policy-row buffer and the policy port (ADR-032 section 2, bucketing).
//!
//! Rows are grouped by role and by candidate count into fixed buckets; each (role, bucket) has a fixed
//! row count per graph replay, and unused rows are padding. The loop gives the policy one
//! [`Replay`] at a time; what a row holds beyond its candidates (the observation) is in the half-wave's arena
//! ([`crate::encode`], step L3c).

use std::fmt::{self, Write};

use sha2::{Digest, Sha256};

use crate::damage_seat::SeatMaker;
use crate::encode::RowEncoder;
use crate::engine::{Candidate, Request, Role, Slot};
use crate::policy_id::Bucket;
use crate::priors::PriorsSink;
use crate::sampler::Player;

/// The default buckets of ADR-032 section 2 and erratum A1 (E4, #1602): candidate counts 16, 32, 64, 128 and
/// 384 with 512 rows each, and 1024 with 128 rows (the same candidate cells per replay, a quarter less).
///
/// A doubles move request lists at most the product of two slots' choices: per slot at most 4 moves times
/// 3 targets times 2 for a Mega or Terastallization variant, plus 2 switches, so 26 and at most 676 joint
/// choices, under 1024; 450 is the most seen (L2, PR #443). A request above 1024 stays an attempt failure
/// (`AttemptError::NoBucket`), never a silent truncation.
pub const DEFAULT_BUCKETS: [Bucket; 6] = [
    Bucket {
        max_candidates: 16,
        rows: 512,
    },
    Bucket {
        max_candidates: 32,
        rows: 512,
    },
    Bucket {
        max_candidates: 64,
        rows: 512,
    },
    Bucket {
        max_candidates: 128,
        rows: 512,
    },
    Bucket {
        max_candidates: 384,
        rows: 512,
    },
    Bucket {
        max_candidates: 1024,
        rows: 128,
    },
];

/// The index of the smallest bucket that holds `candidates`.
#[must_use]
pub fn bucket_for(buckets: &[Bucket], candidates: usize) -> Option<usize> {
    buckets
        .iter()
        .position(|b| candidates <= b.max_candidates as usize)
}

/// One policy row of a replay.
#[derive(Clone, Copy, Debug)]
pub struct ReplayRow<'a> {
    pub slot: Slot,
    pub seat: Player,
    pub request_seq: u32,
    pub candidates: &'a [Candidate],
    /// Where this row's probabilities start in the half-wave's answer buffer.
    pub offset: usize,
}

/// The rows of one graph replay: one role, one bucket, at most `bucket.rows` rows.
#[derive(Clone, Debug)]
pub struct Replay<'a> {
    pub role: Role,
    pub bucket: Bucket,
    pub rows: Vec<ReplayRow<'a>>,
}

impl Replay<'_> {
    /// The number of probabilities the policy writes: the sum of the rows' candidate counts.
    #[must_use]
    pub fn total(&self) -> usize {
        self.rows.iter().map(|r| r.candidates.len()).sum()
    }

    /// Padding rows of the replay (the graph always runs `bucket.rows`).
    #[must_use]
    pub fn padding(&self) -> usize {
        self.bucket.rows as usize - self.rows.len()
    }
}

/// The policy failed; the attempt fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PolicyError(pub String);

impl fmt::Display for PolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "policy: {}", self.0)
    }
}

impl std::error::Error for PolicyError {}

/// Probabilities for the rows of a replay.
pub trait Policy {
    /// Write each row's probabilities over its real candidates into `out`, row after row in the
    /// replay's order (`out.len() == replay.total()`).
    ///
    /// # Errors
    /// The forward pass failed.
    fn infer(&mut self, replay: &Replay<'_>, out: &mut [f32]) -> Result<(), PolicyError>;
}

/// A policy that spreads the mass equally: the null policy of gate G-a.
#[derive(Clone, Copy, Debug, Default)]
pub struct NullPolicy;

impl Policy for NullPolicy {
    #[allow(clippy::cast_precision_loss)] // a candidate count is far below 2^24
    fn infer(&mut self, replay: &Replay<'_>, out: &mut [f32]) -> Result<(), PolicyError> {
        let mut at = 0;
        for row in &replay.rows {
            let n = row.candidates.len();
            out[at..at + n].fill(1.0 / n as f32);
            at += n;
        }
        Ok(())
    }
}

/// The digest of what the policy was shown, recorded per decision (`tensor_sha256`). The null observation
/// digests nothing; [`crate::encode::RowEncoder`] is the real one (step L3c).
pub trait Observer: Send + Sync {
    fn digest(&self, request: &Request, seat: Player) -> String;

    /// The encoder of the rows (ADR-032 step L3c) when this observer encodes them: the wave then encodes each
    /// parked policy request into the half-wave's arena and records the row's whole-query digest in place of
    /// [`Observer::digest`]'s. `None` (the default) leaves the wave without rows.
    fn rows(&self) -> Option<&RowEncoder> {
        None
    }

    /// The maker of the native `damage-aware@v3` seat (ADR-032 L4b, #1588) when this run seats it. `None` (the default) means no
    /// plan entry may: a plan that seats it fails closed at its start (`damage_seat::check_plan`).
    fn damage_aware(&self) -> Option<&dyn SeatMaker> {
        None
    }

    /// The file of played priors this run leaves for its re-score (`crate::priors`) when it keeps one. `None` (the default) leaves none.
    fn priors(&self) -> Option<&PriorsSink> {
        None
    }
}

/// SHA-256 of the empty string, hex: the digest of a null observation.
pub const NULL_DIGEST: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

/// The null observation of gate G-a.
#[derive(Clone, Copy, Debug, Default)]
pub struct NullObserver;

impl Observer for NullObserver {
    fn digest(&self, _request: &Request, _seat: Player) -> String {
        NULL_DIGEST.to_owned()
    }
}

/// Lower-case hex of a SHA-256 over the parts.
#[must_use]
pub fn sha256_hex(parts: &[&[u8]]) -> String {
    let mut hasher = Sha256::new();
    for part in parts {
        hasher.update(part);
    }
    hasher.finalize().iter().fold(String::new(), |mut out, b| {
        let _ = write!(out, "{b:02x}");
        out
    })
}

#[cfg(test)]
mod tests {
    use super::{DEFAULT_BUCKETS, NULL_DIGEST, bucket_for, sha256_hex};

    #[test]
    fn buckets_take_the_smallest_that_fits() {
        let at = |n| bucket_for(&DEFAULT_BUCKETS, n);
        assert_eq!(
            (at(1), at(16), at(17), at(32), at(33)),
            (Some(0), Some(0), Some(1), Some(1), Some(2))
        );
        assert_eq!(
            (at(128), at(129), at(360), at(384), at(385)),
            (Some(3), Some(4), Some(4), Some(4), Some(5))
        );
    }

    #[test]
    fn a_doubles_request_above_384_candidates_has_a_bucket() {
        // ADR-032 erratum A1 (E4, #1602): 450 candidates were observed in a doubles move request.
        assert_eq!(bucket_for(&DEFAULT_BUCKETS, 450), Some(5));
        assert_eq!(bucket_for(&DEFAULT_BUCKETS, 1024), Some(5));
        assert_eq!(bucket_for(&DEFAULT_BUCKETS, 1025), None);
        let widths: Vec<u32> = DEFAULT_BUCKETS.iter().map(|b| b.max_candidates).collect();
        assert_eq!(widths, [16, 32, 64, 128, 384, 1024]);
        assert_eq!(DEFAULT_BUCKETS[5].rows, 128);
        assert!(DEFAULT_BUCKETS[..5].iter().all(|b| b.rows == 512));
    }

    #[test]
    fn the_null_digest_is_sha256_of_nothing() {
        assert_eq!(sha256_hex(&[]), NULL_DIGEST);
        assert_eq!(sha256_hex(&[b"a", b"bc"]), sha256_hex(&[b"abc"]));
    }
}
