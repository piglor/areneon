//! The integers of a damage row: `rollsValue` of `damage-aware-score.ts` (with no KO weight) and the `damageValues` shares of
//! `candidate-features.ts`. Every value is an integer in parts per million and every division floors, so a row is the same
//! bytes on every machine.

/// Parts per million.
pub const PPM: i64 = 1_000_000;
/// The rolls of a damage vector.
pub const ROLLS: usize = 16;

/// The ppm values of one damage vector against `hp` current hit points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Values {
    pub mean_ppm: i64,
    pub max_ppm: i64,
    pub min_ppm: i64,
}

/// The reference's `RangeError` words: a vector has 16 rolls and the target at least 1 hit point.
pub const RANGE: &str = "a damage vector has 16 rolls and the target has at least 1 hit point";

/// `floor(value * PPM / hp)`; `None` for a non-positive `hp` or a product past `i64`.
fn share(value: i64, hp: i64) -> Option<i64> {
    if hp < 1 {
        return None;
    }
    value.checked_mul(PPM)?.checked_div(hp)
}

/// The mean, the maximum and the minimum roll as shares of `hp` (each roll capped at `hp`), or `None` outside the
/// reference's range (not 16 rolls, or fewer than 1 hit point, or a negative roll).
#[must_use]
pub fn values(rolls: &[i64], hp: i64) -> Option<Values> {
    if rolls.len() != ROLLS || hp < 1 || rolls.iter().any(|roll| *roll < 0) {
        return None;
    }
    let mut dealt: i64 = 0;
    let mut highest = i64::MIN;
    let mut lowest = i64::MAX;
    for roll in rolls {
        dealt = dealt.checked_add((*roll).min(hp))?;
        highest = highest.max(*roll);
        lowest = lowest.min(*roll);
    }
    let all = hp.checked_mul(i64::try_from(ROLLS).ok()?)?;
    Some(Values {
        mean_ppm: dealt.checked_mul(PPM)?.checked_div(all)?,
        max_ppm: share(highest.min(hp), hp)?,
        min_ppm: share(lowest.min(hp), hp)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(n: i64) -> [i64; 16] {
        [n; 16]
    }

    #[test]
    fn shares_floor_and_cap_at_the_hit_points() {
        let got = values(&flat(50), 100).unwrap();
        assert_eq!(
            (got.mean_ppm, got.max_ppm, got.min_ppm),
            (500_000, 500_000, 500_000)
        );
        let over = values(&flat(250), 100).unwrap();
        assert_eq!((over.mean_ppm, over.max_ppm, over.min_ppm), (PPM, PPM, PPM));
        let mut spread = flat(10);
        spread[0] = 1;
        spread[15] = 30;
        let got = values(&spread, 30).unwrap();
        // dealt = 14 * 10 + 1 + 30 = 171; 171 * 1e6 / 480 = 356250
        assert_eq!(got.mean_ppm, 356_250);
        assert_eq!(got.max_ppm, PPM);
        assert_eq!(got.min_ppm, 33_333);
    }

    #[test]
    fn a_vector_outside_the_range_has_no_value() {
        assert_eq!(values(&flat(5), 0), None);
        assert_eq!(values(&flat(5)[..15], 10), None);
        assert_eq!(values(&flat(-1), 10), None);
        assert_eq!(values(&[i64::MAX; 16], i64::MAX), None);
        assert!(!RANGE.is_empty());
    }
}
