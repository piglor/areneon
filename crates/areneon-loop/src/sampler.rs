//! The deterministic draw (ADR-032 section 4), bit-equal to `ml/areneon_ml/worker/sampler.py` and
//! to `sampleU` of `packages/showdown-bridge/src/policy-actor.ts`.
//!
//! * `u` is the first 53 bits of SHA-256 over the JCS of `{seed, game, player, policy_id, request_seq}`.
//! * A threshold truncation (ADR-023, ADR-010 erratum A6) keeps the first highest probability, zeroes
//!   every probability below `min_ppm / 10^6`, and renormalises: float32 values over their float64
//!   sum, rounded to float32.
//! * The draw is the float64 cumulative sum of the float32 probabilities, in canonical order: the
//!   first candidate whose sum exceeds `u / 2^53`.

use std::fmt;

use sha2::{Digest, Sha256};

use crate::json::Json;

/// `u` is an integer in `[0, 2^53 - 1]`.
pub const U_BITS: u32 = 53;
const U_SCALE: f64 = 9_007_199_254_740_992.0; // 2^53

/// A seat of the battle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Player {
    P1,
    P2,
}

impl Player {
    /// Both seats, `P1` first.
    pub const BOTH: [Self; 2] = [Self::P1, Self::P2];

    /// 0 for `P1`, 1 for `P2`.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::P1 => 0,
            Self::P2 => 1,
        }
    }

    /// The seat's wire name, `p1` or `p2`.
    #[must_use]
    pub const fn wire(self) -> &'static str {
        match self {
            Self::P1 => "p1",
            Self::P2 => "p2",
        }
    }
}

/// The scorer returned probabilities that cannot be sampled from, or the request is malformed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SamplerError {
    /// The number of probabilities differs from the number of candidates.
    Length { got: usize, want: usize },
    /// A probability is not finite and non-negative, or they are all zero.
    NotSamplable,
    /// There is no candidate.
    Empty,
    /// `u` is not below `2^53`.
    UOutOfRange,
    /// `min_ppm` is outside 1 to 999,999.
    BadThreshold,
}

impl fmt::Display for SamplerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Length { got, want } => write!(f, "{got} probabilities for {want} candidates"),
            Self::NotSamplable => {
                f.write_str("probabilities must be finite, non-negative and not all zero")
            }
            Self::Empty => f.write_str("no candidate to choose from"),
            Self::UOutOfRange => f.write_str("u must be below 2^53"),
            Self::BadThreshold => f.write_str("min_ppm must be 1 to 999999"),
        }
    }
}

impl std::error::Error for SamplerError {}

/// The draw `u` of one decision: the first 53 bits of the SHA-256 of the JCS of the stream label.
#[must_use]
pub fn sample_u(seed: &str, game: u32, player: Player, policy_id: &str, request_seq: u32) -> u64 {
    let label = Json::obj([
        ("seed", Json::str(seed)),
        ("game", Json::Int(i64::from(game))),
        ("player", Json::str(player.wire())),
        ("policy_id", Json::str(policy_id)),
        ("request_seq", Json::Int(i64::from(request_seq))),
    ]);
    let digest = Sha256::digest(label.jcs().as_bytes());
    let mut head = [0_u8; 8];
    head.copy_from_slice(&digest[..8]);
    u64::from_be_bytes(head) >> (64 - U_BITS)
}

fn check_probabilities(probabilities: &[f32]) -> Result<(), SamplerError> {
    if probabilities.is_empty() {
        return Err(SamplerError::Empty);
    }
    if !probabilities.iter().all(|p| p.is_finite() && *p >= 0.0) {
        return Err(SamplerError::NotSamplable);
    }
    let mut total = 0.0_f64;
    for p in probabilities {
        total += f64::from(*p);
    }
    if total <= 0.0 {
        return Err(SamplerError::NotSamplable);
    }
    Ok(())
}

/// The first highest probability's index.
fn first_highest(probabilities: &[f32]) -> usize {
    let mut top = 0;
    for (i, p) in probabilities.iter().enumerate() {
        if *p > probabilities[top] {
            top = i;
        }
    }
    top
}

/// The probabilities after a threshold truncation: those below `min_ppm / 10^6` become 0 except the
/// first highest, then float32 values over their float64 sum, rounded to float32.
///
/// # Errors
/// [`SamplerError::BadThreshold`] outside 1 to 999,999; the probability checks of [`select`].
pub fn truncate(probabilities: &[f32], min_ppm: u32) -> Result<Vec<f32>, SamplerError> {
    if !(1..1_000_000).contains(&min_ppm) {
        return Err(SamplerError::BadThreshold);
    }
    check_probabilities(probabilities)?;
    let top = first_highest(probabilities);
    let limit = f64::from(min_ppm);
    let kept: Vec<f64> = probabilities
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let p = f64::from(*p);
            if i == top || p * 1_000_000.0 >= limit {
                p
            } else {
                0.0
            }
        })
        .collect();
    let mut total = 0.0_f64;
    for p in &kept {
        total += *p;
    }
    #[allow(clippy::cast_possible_truncation)] // the rounding to float32 is the rule
    Ok(kept.iter().map(|p| (p / total) as f32).collect())
}

/// How a decision is taken from the probabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sampling {
    /// The first highest probability.
    Argmax,
    /// A draw: `u` below `2^53`, and an optional threshold truncation in ppm.
    Sample {
        u: u64,
        truncation_min_ppm: Option<u32>,
    },
}

/// The chosen candidate's index.
///
/// Padding is the caller's: pass only the real candidates' probabilities, or pad with zeros (a zero
/// is never chosen while any candidate has mass).
///
/// # Errors
/// An empty, non-finite, negative or all-zero input; a `u` of `2^53` or more; a bad threshold.
pub fn select(probabilities: &[f32], sampling: Sampling) -> Result<usize, SamplerError> {
    check_probabilities(probabilities)?;
    match sampling {
        Sampling::Argmax => Ok(first_highest(probabilities)),
        Sampling::Sample {
            u,
            truncation_min_ppm,
        } => {
            if u >> U_BITS != 0 {
                return Err(SamplerError::UOutOfRange);
            }
            let truncated;
            let probabilities = if let Some(min_ppm) = truncation_min_ppm {
                truncated = truncate(probabilities, min_ppm)?;
                truncated.as_slice()
            } else {
                probabilities
            };
            #[allow(clippy::cast_precision_loss)] // u < 2^53 converts exactly
            let threshold = u as f64 / U_SCALE;
            let mut total = 0.0_f64;
            for (index, p) in probabilities.iter().enumerate() {
                total += f64::from(*p);
                if total > threshold {
                    return Ok(index);
                }
            }
            // The sum fell short of a threshold near 1: the last candidate that has any mass.
            Ok(probabilities.iter().rposition(|p| *p > 0.0).unwrap_or(0))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Player, SamplerError, Sampling, sample_u, select, truncate};

    const TOP: u64 = (1 << 53) - 1;

    fn sample(u: u64) -> Sampling {
        Sampling::Sample {
            u,
            truncation_min_ppm: None,
        }
    }

    #[test]
    fn u_is_below_2_pow_53_and_depends_on_every_label_field() {
        let base = sample_u("sodium,00", 3, Player::P1, "random-legal@v1", 5);
        assert!(base <= TOP);
        assert_ne!(
            base,
            sample_u("sodium,01", 3, Player::P1, "random-legal@v1", 5)
        );
        assert_ne!(
            base,
            sample_u("sodium,00", 4, Player::P1, "random-legal@v1", 5)
        );
        assert_ne!(
            base,
            sample_u("sodium,00", 3, Player::P2, "random-legal@v1", 5)
        );
        assert_ne!(
            base,
            sample_u("sodium,00", 3, Player::P1, "actor-rule@v1", 5)
        );
        assert_ne!(
            base,
            sample_u("sodium,00", 3, Player::P1, "random-legal@v1", 6)
        );
    }

    #[test]
    fn a_single_candidate_is_always_chosen() {
        for u in [0, 1, TOP] {
            assert_eq!(select(&[1.0], sample(u)), Ok(0));
        }
        assert_eq!(select(&[0.3], sample(TOP)), Ok(0)); // the sum falls short of u: the last with mass
    }

    #[test]
    fn a_tie_at_the_boundary_goes_to_the_next_candidate() {
        // The sum 0.5 does not exceed 0.5.
        assert_eq!(select(&[0.5, 0.5], sample(1 << 52)), Ok(1));
        assert_eq!(select(&[0.5, 0.5], sample((1 << 52) - 1)), Ok(0));
    }

    #[test]
    fn zero_probabilities_and_padding_are_never_chosen() {
        let p = [0.0, 0.0, 1.0, 0.0, 0.0];
        for u in [0, 1 << 40, TOP] {
            assert_eq!(select(&p, sample(u)), Ok(2));
        }
        // The short sum falls back to the last candidate with mass, never to trailing padding.
        assert_eq!(select(&[0.4, 0.3, 0.0, 0.0], sample(TOP)), Ok(1));
    }

    #[test]
    fn argmax_is_the_first_highest() {
        assert_eq!(select(&[0.2, 0.4, 0.4], Sampling::Argmax), Ok(1));
        assert_eq!(select(&[0.0, 0.0, 1.0], Sampling::Argmax), Ok(2));
    }

    #[test]
    fn truncation_keeps_the_first_highest_and_renormalises() {
        let p = [0.1_f32, 0.4, 0.4, 0.1];
        let t = truncate(&p, 150_000).expect("truncate");
        assert_eq!(t, vec![0.0, 0.5, 0.5, 0.0]);
        // Nothing but the top survives a threshold above every probability; the first of a tie.
        assert_eq!(
            truncate(&[0.3, 0.3, 0.4], 999_999).expect("t"),
            vec![0.0, 0.0, 1.0]
        );
        assert_eq!(truncate(&[0.5, 0.5], 999_999).expect("t"), vec![1.0, 0.0]);
        // A probability exactly at the threshold is kept (the comparison is `<`).
        let at = truncate(&[0.25, 0.75], 250_000).expect("t");
        assert!(at[0] > 0.0);
    }

    #[test]
    fn truncation_applies_before_the_draw() {
        let p = [0.05_f32, 0.9, 0.05];
        let s = Sampling::Sample {
            u: 0,
            truncation_min_ppm: Some(100_000),
        };
        assert_eq!(select(&p, s), Ok(1)); // without it, u = 0 picks the first
        assert_eq!(select(&p, sample(0)), Ok(0));
    }

    #[test]
    fn malformed_input_is_refused() {
        assert_eq!(select(&[], Sampling::Argmax), Err(SamplerError::Empty));
        assert_eq!(
            select(&[0.0, 0.0], Sampling::Argmax),
            Err(SamplerError::NotSamplable)
        );
        assert_eq!(
            select(&[f32::NAN, 1.0], Sampling::Argmax),
            Err(SamplerError::NotSamplable)
        );
        assert_eq!(
            select(&[f32::INFINITY], Sampling::Argmax),
            Err(SamplerError::NotSamplable)
        );
        assert_eq!(
            select(&[-0.5, 1.0], Sampling::Argmax),
            Err(SamplerError::NotSamplable)
        );
        assert_eq!(
            select(&[1.0], sample(1 << 53)),
            Err(SamplerError::UOutOfRange)
        );
        for bad in [0, 1_000_000] {
            let s = Sampling::Sample {
                u: 0,
                truncation_min_ppm: Some(bad),
            };
            assert_eq!(select(&[1.0], s), Err(SamplerError::BadThreshold));
        }
        assert!(
            SamplerError::Length { got: 1, want: 2 }
                .to_string()
                .contains("1 probabilities for 2")
        );
        for e in [
            SamplerError::NotSamplable,
            SamplerError::Empty,
            SamplerError::UOutOfRange,
            SamplerError::BadThreshold,
        ] {
            assert!(!e.to_string().is_empty());
        }
    }
}
