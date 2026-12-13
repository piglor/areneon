//! The ADR-031 shadow hook of the native `damage-aware@v3` seat (ADR-032 step L4b-2b-ii, #1588).
//!
//! A [`ShadowedSeat`] plays a game with its primary seat (the probe the loop uses: the admitted native probe, the pinned probe for the
//! rest) and, at a deterministic sample of its decisions, asks a reference seat of the same game the same question with every probe
//! query answered by the pinned TypeScript probe. The two choices are compared and counted; **the primary's choice is always the
//! one returned**, so a shadow can never change a game, and a reference that fails is counted and ignored.
//!
//! The sample follows `packages/differential/src/shadow.ts` (ADR-030 rule 4): an item's key is the first eight bytes (big endian) of
//! `SHA-256` over the canonical JSON `{key: <stable key>, purpose: "differential-shadow/1"}`, and the sample is the items with the
//! smallest keys. A decision's stable key is `{game, request_seq, seed}`. [`shadow_sample`] is the batch rule (bottom-k, the size
//! rule a parameter, equal to the TypeScript function). A game in flight does not know how many decisions the generation will hold, so
//! [`ShadowPolicy`] takes the decisions whose key is below a threshold of `rate_ppm` parts per million of the key space, which is
//! the bottom-k rule's expected sample for that share. A rerun shadows the same decisions. The reference seat reads the channel only up
//! to the decisions it is asked about, so its own counts are not a game's counts; what is compared is the choice. The whole-game
//! comparison with the TypeScript actor (choices and the nine counts at every decision) is the admission's,
//! `examples/native_seat_admission.rs`.

#![allow(clippy::pedantic)]

use areneon_observe::cache::{LegalityCache, Source};
use sha2::{Digest, Sha256};

use crate::native_port::Probe;
use crate::observed::{DamageAwareSeat, SeatError};
use crate::seat_log::SeatChannel;

/// The purpose string of the shadow key (`SHADOW_PURPOSE` of the differential package).
pub const SHADOW_PURPOSE: &str = "differential-shadow/1";

/// The key of an item with the stable key `stable_jcs` (its canonical JSON).
#[must_use]
pub fn shadow_key(stable_jcs: &str) -> u64 {
    let preimage = format!("{{\"key\":{stable_jcs},\"purpose\":\"{SHADOW_PURPOSE}\"}}");
    let digest = Sha256::digest(preimage.as_bytes());
    let mut head = [0_u8; 8];
    head.copy_from_slice(&digest[..8]);
    u64::from_be_bytes(head)
}

/// How many of `n` answers the sample holds: the share rounded up, at least `min`, at most `n`.
#[must_use]
pub fn shadow_size(n: usize, share_ppm: u64, min: usize) -> usize {
    let share = (n as u128 * u128::from(share_ppm)).div_ceil(1_000_000);
    n.min(min.max(usize::try_from(share).unwrap_or(usize::MAX)))
}

/// The positions of the sampled items: the `shadow_size` smallest keys (ties by position), in ascending position order.
#[must_use]
pub fn shadow_sample(keys: &[u64], share_ppm: u64, min: usize) -> Vec<usize> {
    let mut keyed: Vec<(u64, usize)> = keys.iter().copied().zip(0..).collect();
    keyed.sort_unstable();
    let mut sample: Vec<usize> = keyed
        .into_iter()
        .take(shadow_size(keys.len(), share_ppm, min))
        .map(|(_, position)| position)
        .collect();
    sample.sort_unstable();
    sample
}

/// The key of the decision at `request_seq` of `game` in the run named by `seed`.
///
/// # Errors
/// `seed` is not lower-case hexadecimal (it is written into the canonical key as it is).
pub fn decision_key(seed: &str, game: u64, request_seq: u64) -> Result<u64, String> {
    if seed.is_empty()
        || !seed
            .chars()
            .all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c))
    {
        return Err("a shadow seed is lower-case hexadecimal".to_string());
    }
    Ok(shadow_key(&format!(
        "{{\"game\":{game},\"request_seq\":{request_seq},\"seed\":\"{seed}\"}}"
    )))
}

/// Which decisions are shadowed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShadowPolicy {
    seed: String,
    rate_ppm: u64,
}

impl ShadowPolicy {
    /// # Errors
    /// A seed that is not lower-case hexadecimal, or a rate above 10^6 parts per million.
    pub fn new(seed: &str, rate_ppm: u64) -> Result<Self, String> {
        decision_key(seed, 0, 0)?;
        if rate_ppm > 1_000_000 {
            return Err("a shadow rate is at most 1,000,000 parts per million".to_string());
        }
        Ok(Self {
            seed: seed.to_string(),
            rate_ppm,
        })
    }

    /// Whether the decision at `request_seq` of `game` is shadowed.
    #[must_use]
    pub fn sampled(&self, game: u64, request_seq: u64) -> bool {
        decision_key(&self.seed, game, request_seq)
            .is_ok_and(|key| u128::from(key) * 1_000_000 < (u128::from(self.rate_ppm) << 64))
    }
}

/// One decision whose two choices differ.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Difference {
    pub game: u64,
    pub request_seq: u64,
    /// The primary seat's choice: the one that was played.
    pub played: String,
    pub reference: String,
}

/// What a shadowed game counts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ShadowReport {
    pub decisions: u64,
    pub sampled: u64,
    pub equal: u64,
    /// Sampled decisions the reference seat could not answer (a defect of its own, ignored).
    pub reference_errors: u64,
    pub differences: Vec<Difference>,
}

/// One game's seat with its shadow. The reference seat has its own legality cache and verdict source, so nothing the primary
/// memoised can reach it (and the reverse): the two answer from the same channel and nothing else they share.
pub struct ShadowedSeat<'t, 's, P, R> {
    primary: DamageAwareSeat<'t, P>,
    reference: DamageAwareSeat<'t, R>,
    reference_cache: LegalityCache,
    reference_source: Box<dyn Source + Send + 's>,
    policy: ShadowPolicy,
    game: u64,
    report: ShadowReport,
}

impl<'t, 's, P: Probe, R: Probe> ShadowedSeat<'t, 's, P, R> {
    #[must_use]
    pub fn new(
        primary: DamageAwareSeat<'t, P>,
        reference: DamageAwareSeat<'t, R>,
        reference_backing: (LegalityCache, Box<dyn Source + Send + 's>),
        policy: ShadowPolicy,
        game: u64,
    ) -> Self {
        Self {
            primary,
            reference,
            reference_cache: reference_backing.0,
            reference_source: reference_backing.1,
            policy,
            game,
            report: ShadowReport {
                decisions: 0,
                sampled: 0,
                equal: 0,
                reference_errors: 0,
                differences: Vec::new(),
            },
        }
    }

    /// The primary seat (its counts are the game's).
    #[must_use]
    pub const fn primary(&self) -> &DamageAwareSeat<'t, P> {
        &self.primary
    }

    #[must_use]
    pub const fn report(&self) -> &ShadowReport {
        &self.report
    }

    /// Answer the request `channel` ends in at its first `upto` lines, as [`DamageAwareSeat::decide`] does, and shadow it when the
    /// policy samples `request_seq`. The choice returned is the primary seat's.
    ///
    /// # Errors
    /// The primary seat's own: a defect of the run. The reference seat's are counted, not returned.
    #[allow(clippy::too_many_arguments)]
    pub fn decide(
        &mut self,
        request_seq: u64,
        channel: &SeatChannel,
        upto: usize,
        choices: &[String],
        pending: &[String],
        cache: &mut LegalityCache,
        source: &mut dyn Source,
    ) -> Result<String, SeatError> {
        let played = self
            .primary
            .decide(channel, upto, choices, pending, cache, source)?;
        self.report.decisions += 1;
        if self.policy.sampled(self.game, request_seq) {
            self.report.sampled += 1;
            match self.reference.decide(
                channel,
                upto,
                choices,
                pending,
                &mut self.reference_cache,
                &mut *self.reference_source,
            ) {
                Ok(reference) if reference == played => self.report.equal += 1,
                Ok(reference) => self.report.differences.push(Difference {
                    game: self.game,
                    request_seq,
                    played: played.clone(),
                    reference,
                }),
                Err(_) => self.report.reference_errors += 1,
            }
        }
        Ok(played)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SEED: &str = "fedc210b07b5ce31";
    /// `shadowSample` of the same 1000 stable keys (see `the_batch_rule_is_the_typescript_bottom_k`).
    const TYPESCRIPT_SAMPLE: [usize; 50] = [
        10, 39, 49, 53, 65, 96, 102, 107, 143, 158, 160, 176, 183, 210, 231, 250, 266, 268, 292,
        312, 321, 331, 357, 370, 383, 384, 402, 403, 470, 482, 491, 521, 522, 564, 645, 665, 667,
        674, 693, 700, 760, 813, 845, 900, 903, 927, 970, 971, 986, 987,
    ];

    #[test]
    fn the_keys_are_the_differential_packages() {
        // computed with `shadowKey` of packages/differential/src/shadow.ts
        assert_eq!(decision_key(SEED, 3, 7), Ok(15_520_952_228_080_187_116));
        assert_eq!(decision_key(SEED, 0, 0), Ok(14_938_447_404_665_643_969));
        assert_ne!(decision_key(SEED, 3, 7), decision_key(SEED, 3, 8));
        for bad in ["", "XYZ", "ABC", "a b", "\""] {
            assert!(decision_key(bad, 0, 0).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn the_batch_rule_is_the_typescript_bottom_k() {
        // `shadowSample` over the keys of 1000 decisions {game: i / 10, request_seq: i % 10}, share 5%, at least 10
        let keys: Vec<u64> = (0..1000_u64)
            .map(|i| decision_key(SEED, i / 10, i % 10).unwrap())
            .collect();
        assert_eq!(shadow_size(1000, 50_000, 10), 50);
        assert_eq!(shadow_size(100, 50_000, 10), 10);
        assert_eq!(shadow_size(4, 50_000, 10), 4);
        assert_eq!(shadow_size(0, 50_000, 10), 0);
        let sample = shadow_sample(&keys, 50_000, 10);
        assert_eq!(sample.len(), 50);
        assert!(sample.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(sample, TYPESCRIPT_SAMPLE);
    }

    #[test]
    fn the_sample_is_deterministic_and_near_its_rate() {
        let policy = ShadowPolicy::new(SEED, 100_000).unwrap();
        let again = ShadowPolicy::new(SEED, 100_000).unwrap();
        let hits = (0..20_000)
            .filter(|n| policy.sampled(n / 20, n % 20))
            .count();
        assert!((1_500..2_500).contains(&hits), "{hits} of 20000 at 10%");
        for n in 0..200 {
            assert_eq!(policy.sampled(n, 5), again.sampled(n, 5));
        }
        let never = ShadowPolicy::new(SEED, 0).unwrap();
        let always = ShadowPolicy::new(SEED, 1_000_000).unwrap();
        assert!((0..500).all(|n| !never.sampled(0, n) && always.sampled(0, n)));
        assert!(ShadowPolicy::new(SEED, 1_000_001).is_err());
        assert!(ShadowPolicy::new("nope!", 1).is_err());
    }
}
