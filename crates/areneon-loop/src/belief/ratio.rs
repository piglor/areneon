//! Exact rational arithmetic for the belief (`ratio.ts` of `@areneon/opponent-model`): every probability is a reduced
//! [`Ratio`] and every normaliser an integer, with no floating point. A `Ratio` is always in lowest terms with a positive
//! denominator, so two equal values are the same value and print the same text (`num/den`).

use std::collections::HashMap;

use num_bigint::{BigInt, BigUint};
use num_integer::Integer;
use num_traits::{One, Zero};

/// A reduced fraction with a positive denominator (`Ratio` of the bridge).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Ratio {
    num: BigInt,
    den: BigInt,
}

/// A text that is not `num/den` of two integers with a non-zero denominator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadRatio;

impl Ratio {
    /// 0.
    #[must_use]
    pub fn zero() -> Self {
        Self {
            num: BigInt::zero(),
            den: BigInt::one(),
        }
    }

    /// 1.
    #[must_use]
    pub fn one() -> Self {
        Self {
            num: BigInt::one(),
            den: BigInt::one(),
        }
    }

    /// `num / den` in lowest terms (`ratio`); `None` for a zero denominator.
    #[must_use]
    #[allow(clippy::needless_pass_by_value)]
    pub fn new(num: BigInt, den: BigInt) -> Option<Self> {
        if den.is_zero() {
            return None;
        }
        let g = num.gcd(&den);
        if g.is_zero() {
            return Some(Self::zero());
        }
        let sign = if den < BigInt::zero() {
            -BigInt::one()
        } else {
            BigInt::one()
        };
        Some(Self {
            num: &sign * &num / &g,
            den: &sign * &den / &g,
        })
    }

    /// `num / den` as it is, not in lowest terms; `None` for a denominator that is not positive. Its value is [`Ratio::new`]'s:
    /// for a reader of values ([`Ratio::round_ppm`], [`Ratio::is_zero`], [`Ratio::is_one`], [`Ratio::greater`]), never for one
    /// that prints a ratio or compares two with `==`.
    #[must_use]
    pub fn unreduced(num: BigInt, den: BigInt) -> Option<Self> {
        (den > BigInt::zero()).then_some(Self { num, den })
    }

    /// The integer `n` as a ratio.
    #[must_use]
    pub fn from_int(n: BigInt) -> Self {
        Self {
            num: n,
            den: BigInt::one(),
        }
    }

    /// `num/den` in decimal, as the bridge prints it in the reference files.
    ///
    /// # Errors
    /// The text is not two decimal integers around a `/`, or the denominator is zero.
    pub fn parse(text: &str) -> Result<Self, BadRatio> {
        let (num, den) = text.split_once('/').ok_or(BadRatio)?;
        let num: BigInt = num.parse().map_err(|_| BadRatio)?;
        let den: BigInt = den.parse().map_err(|_| BadRatio)?;
        Self::new(num, den).ok_or(BadRatio)
    }

    #[must_use]
    pub fn num(&self) -> &BigInt {
        &self.num
    }

    #[must_use]
    pub fn den(&self) -> &BigInt {
        &self.den
    }

    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.num.is_zero()
    }

    /// Whether the value is exactly 1 (`num === den`).
    #[must_use]
    pub fn is_one(&self) -> bool {
        self.num == self.den
    }

    /// `a + b`.
    #[must_use]
    pub fn add(&self, other: &Self) -> Self {
        if self.num.is_zero() {
            return other.clone();
        }
        if other.num.is_zero() {
            return self.clone();
        }
        // The sum of two reduced ratios, reduced: `new` cannot fail on a positive denominator.
        Self::reduced(
            &self.num * &other.den + &other.num * &self.den,
            &self.den * &other.den,
        )
    }

    /// `a * b`.
    #[must_use]
    pub fn mul(&self, other: &Self) -> Self {
        if self.num.is_zero() || other.num.is_zero() {
            return Self::zero();
        }
        Self::reduced(&self.num * &other.num, &self.den * &other.den)
    }

    /// `a / b`, or `None` when `b` is zero.
    #[must_use]
    pub fn div(&self, other: &Self) -> Option<Self> {
        if other.num.is_zero() {
            return None;
        }
        Self::new(&self.num * &other.den, &self.den * &other.num)
    }

    /// Strictly greater, by cross-multiplication.
    #[must_use]
    pub fn greater(&self, other: &Self) -> bool {
        &self.num * &other.den > &other.num * &self.den
    }

    /// `round half up of self * 10^6`, exact (`roundPpm`; the value is non-negative): `floor(self * 10^6 + 1/2)`. It is a
    /// function of the value: a common factor of the numerator and the denominator is one of both sides of the division below, so
    /// a ratio that is not in lowest terms rounds alike, a tie included.
    #[must_use]
    pub fn round_ppm(&self) -> Option<i64> {
        let ppm = BigInt::from(1_000_000);
        let two = BigInt::from(2);
        let rounded = (&two * &self.num * ppm + &self.den) / (&two * &self.den);
        i64::try_from(rounded).ok()
    }

    /// The sum of a list.
    #[must_use]
    pub fn sum(values: &[Self]) -> Self {
        values.iter().fold(Self::zero(), |all, one| all.add(one))
    }

    fn reduced(num: BigInt, den: BigInt) -> Self {
        let g = num.gcd(&den);
        if g.is_zero() || g.is_one() {
            return Self { num, den };
        }
        Self {
            num: num / &g,
            den: den / &g,
        }
    }
}

impl core::fmt::Display for Ratio {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}/{}", self.num, self.den)
    }
}

/// `lcm` of two non-negative integers (0 when either is 0).
#[must_use]
pub fn lcm(a: &BigInt, b: &BigInt) -> BigInt {
    if a.is_zero() || b.is_zero() {
        return BigInt::zero();
    }
    a.lcm(b)
}

/// `integerise`: the values scaled by the lcm of their denominators, as integers in the same proportion.
#[must_use]
pub fn integerise(values: &[Ratio]) -> (BigInt, Vec<BigInt>) {
    // Most values of a list share a few denominators: what each is multiplied by is worked out once.
    let mut times: HashMap<&BigInt, BigInt> = HashMap::new();
    let mut scale = BigInt::one();
    for v in values {
        times.entry(&v.den).or_insert_with(|| {
            scale = lcm(&scale, &v.den);
            BigInt::zero()
        });
    }
    for (den, by) in &mut times {
        *by = &scale / *den;
    }
    let weights = values.iter().map(|v| &v.num * &times[&v.den]).collect();
    (scale, weights)
}

/// The unsigned magnitude of an integer, for callers that count subsets (never negative).
#[must_use]
pub fn magnitude(n: &BigInt) -> BigUint {
    n.magnitude().clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(text: &str) -> Ratio {
        Ratio::parse(text).unwrap()
    }

    #[test]
    fn a_ratio_is_reduced_with_a_positive_denominator() {
        assert_eq!(r("6/-4").to_string(), "-3/2");
        assert_eq!(r("0/7"), Ratio::zero());
        assert_eq!(Ratio::new(BigInt::one(), BigInt::zero()), None);
        assert_eq!(Ratio::parse("1"), Err(BadRatio));
        assert_eq!(Ratio::parse("a/2"), Err(BadRatio));
        assert_eq!(Ratio::parse("1/0"), Err(BadRatio));
        assert!(Ratio::one().is_one());
        assert_eq!(Ratio::from_int(BigInt::from(3)).to_string(), "3/1");
    }

    #[test]
    fn the_operations_are_exact() {
        assert_eq!(r("1/3").add(&r("1/6")).to_string(), "1/2");
        assert_eq!(Ratio::zero().add(&r("1/3")), r("1/3"));
        assert_eq!(r("1/3").add(&Ratio::zero()), r("1/3"));
        assert_eq!(r("2/3").mul(&r("3/4")).to_string(), "1/2");
        assert_eq!(r("2/3").mul(&Ratio::zero()), Ratio::zero());
        assert_eq!(r("2/3").div(&r("4/3")).unwrap().to_string(), "1/2");
        assert!(r("2/3").div(&Ratio::zero()).is_none());
        assert_eq!(r("1/2").div(&r("-1/3")).unwrap().to_string(), "-3/2");
        assert_eq!(r("-1/2").div(&r("-1/3")).unwrap().to_string(), "3/2");
        assert_eq!(r("-1/2").div(&r("1/3")).unwrap().to_string(), "-3/2");
        assert!(r("2/3").greater(&r("1/2")));
        assert!(!r("1/2").greater(&r("1/2")));
        assert!(r("0/1").is_zero());
        assert_eq!(Ratio::sum(&[r("1/3"), r("1/3"), r("1/3")]), Ratio::one());
        assert_eq!(r("1/3").num(), &BigInt::one());
        assert_eq!(r("1/3").den(), &BigInt::from(3));
    }

    #[test]
    fn rounding_reads_the_value_alone_ties_included() {
        let near = BigInt::from(10).pow(30);
        let half = BigInt::from(2_000_000);
        for factor in [BigInt::one(), BigInt::from(6), &near + BigInt::from(7)] {
            let ppm = |num: BigInt, den: &BigInt| {
                Ratio::unreduced(num * &factor, den * &factor)
                    .unwrap()
                    .round_ppm()
            };
            for n in [0i64, 1, 7812, 333_333, 999_999] {
                // (2 n + 1) / 2000000 is exactly n + 1/2 ppm: up; a value just beside it goes to its own side.
                let odd = BigInt::from(2 * n + 1);
                assert_eq!(ppm(odd.clone(), &half), Some(n + 1));
                let wide = &half * &near;
                assert_eq!(ppm(&odd * &near - 1, &wide), Some(n));
                assert_eq!(ppm(&odd * &near + 1, &wide), Some(n + 1));
            }
            let one = Ratio::unreduced(factor.clone(), factor.clone()).unwrap();
            assert!(one.is_one() && !one.is_zero());
        }
        assert!(Ratio::unreduced(BigInt::one(), BigInt::zero()).is_none());
        assert!(Ratio::unreduced(BigInt::one(), BigInt::from(-1)).is_none());
    }

    #[test]
    fn the_scale_and_weights_keep_the_proportion() {
        let (scale, weights) = integerise(&[r("1/2"), r("1/3"), r("1/6")]);
        assert_eq!(scale, BigInt::from(6));
        assert_eq!(weights, [BigInt::from(3), BigInt::from(2), BigInt::one()]);
        assert_eq!(lcm(&BigInt::zero(), &BigInt::from(4)), BigInt::zero());
        assert_eq!(magnitude(&BigInt::from(-5)), BigUint::from(5u8));
    }
}
