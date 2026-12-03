//! SHA-256 of one short message, for the bucket of an engine-owned id (`bucket()` of the reference: the first four
//! bytes of the digest, big endian). A name is at most [`crate::reducer::text::ID_BYTES`] bytes, so one block holds it.
//! The round constants are not typed in: they are the first 32 bits of the fractional parts of the cube roots of the
//! first 64 primes (FIPS 180-4 section 4.2.2), computed at compile time in integers, so a wrong digit cannot be copied
//! in; a test holds the digests equal to the `sha2` crate's and to the standard's own test vector.

/// The longest message one block takes (the padding needs one byte and eight bytes of length).
pub const MAX_BYTES: usize = 55;

/// The integer cube root of `n` (the largest `x` with `x * x * x <= n`), for `n < 2^105`.
const fn icbrt(n: u128) -> u128 {
    let (mut low, mut high) = (0u128, 1u128 << 36);
    while low < high {
        let mid = low + (high - low).div_ceil(2);
        if mid * mid * mid <= n {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    low
}

/// The integer square root of `n`, for `n < 2^66`.
const fn isqrt(n: u128) -> u128 {
    let (mut low, mut high) = (0u128, 1u128 << 33);
    while low < high {
        let mid = low + (high - low).div_ceil(2);
        if mid * mid <= n {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    low
}

/// The first 64 primes.
#[allow(clippy::indexing_slicing)] // evaluated at compile time: an index out of range would not build
const fn primes() -> [u32; 64] {
    let mut out = [0u32; 64];
    let (mut found, mut candidate) = (0usize, 2u32);
    while found < 64 {
        let mut prime = true;
        let mut divisor = 2u32;
        while divisor * divisor <= candidate {
            if candidate % divisor == 0 {
                prime = false;
                break;
            }
            divisor += 1;
        }
        if prime {
            out[found] = candidate;
            found += 1;
        }
        candidate += 1;
    }
    out
}

/// `K`: floor(frac(cbrt(p)) * 2^32) = floor(cbrt(p * 2^96)) mod 2^32.
#[allow(
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    clippy::cast_lossless
)] // compile time; the cast keeps the low 32 bits
const fn round_constants() -> [u32; 64] {
    let list = primes();
    let mut out = [0u32; 64];
    let mut at = 0;
    while at < 64 {
        out[at] = (icbrt((list[at] as u128) << 96) & 0xffff_ffff) as u32;
        at += 1;
    }
    out
}

const K: [u32; 64] = round_constants();

/// `H0[0]`: floor(frac(sqrt(2)) * 2^32) = floor(sqrt(2 * 2^64)) mod 2^32.
#[allow(clippy::cast_possible_truncation)] // the cast keeps the low 32 bits
const H0: u32 = (isqrt(2u128 << 64) & 0xffff_ffff) as u32;

fn at(words: &[u32], index: usize) -> u32 {
    words.get(index).copied().unwrap_or(0)
}

/// The first four bytes of SHA-256 of `text` as a big-endian integer, or `None` past [`MAX_BYTES`] bytes.
#[must_use]
#[allow(clippy::many_single_char_names)] // the FIPS 180-4 working variables
pub fn first4(text: &str) -> Option<u32> {
    let bytes = text.as_bytes();
    if bytes.len() > MAX_BYTES {
        return None;
    }
    let mut block = [0u8; 64];
    for (slot, byte) in block.iter_mut().zip(bytes) {
        *slot = *byte;
    }
    if let Some(slot) = block.get_mut(bytes.len()) {
        *slot = 0x80;
    }
    let bits = u64::try_from(bytes.len()).ok()?.checked_mul(8)?;
    for (slot, byte) in block.iter_mut().skip(56).zip(bits.to_be_bytes()) {
        *slot = byte;
    }
    let mut w = [0u32; 64];
    for (word, chunk) in w.iter_mut().zip(block.chunks_exact(4)) {
        *word = u32::from_be_bytes(<[u8; 4]>::try_from(chunk).unwrap_or([0; 4]));
    }
    for t in 16..64 {
        let x = at(&w, t - 15);
        let y = at(&w, t - 2);
        let s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
        let s1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
        let value = at(&w, t - 16)
            .wrapping_add(s0)
            .wrapping_add(at(&w, t - 7))
            .wrapping_add(s1);
        if let Some(slot) = w.get_mut(t) {
            *slot = value;
        }
    }
    let (mut a, mut b, mut c, mut d) = (H0, 0xbb67_ae85u32, 0x3c6e_f372u32, 0xa54f_f53au32);
    let (mut e, mut f, mut g, mut h) = (
        0x510e_527fu32,
        0x9b05_688cu32,
        0x1f83_d9abu32,
        0x5be0_cd19u32,
    );
    for (k, word) in K.iter().zip(w.iter()) {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ (!e & g);
        let t1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(*k)
            .wrapping_add(*word);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    Some(H0.wrapping_add(a))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_constants_are_the_standards_first_and_last() {
        assert_eq!(H0, 0x6a09_e667);
        assert_eq!(K[0], 0x428a_2f98);
        assert_eq!(K[1], 0x7137_4491);
        assert_eq!(K[63], 0xc671_78f2);
        assert_eq!(primes()[63], 311);
    }

    #[test]
    fn the_constant_derivation_runs_at_run_time_too() {
        assert_eq!(round_constants(), K);
        assert_eq!(isqrt(2u128 << 64) & 0xffff_ffff, u128::from(H0));
        assert_eq!(icbrt(27), 3);
        assert_eq!(icbrt(26), 2);
        assert_eq!(isqrt(15), 3);
        assert_eq!(isqrt(16), 4);
        assert_eq!(at(&[1, 2], 1), 2);
        assert_eq!(at(&[1, 2], 2), 0);
    }

    #[test]
    fn the_digest_of_abc_is_the_standards_test_vector() {
        assert_eq!(first4("abc"), Some(0xba78_16bf));
        assert_eq!(first4(""), Some(0xe3b0_c442));
    }

    #[test]
    fn a_message_past_one_block_is_refused() {
        assert!(first4(&"a".repeat(MAX_BYTES)).is_some());
        assert_eq!(first4(&"a".repeat(MAX_BYTES + 1)), None);
    }
}
