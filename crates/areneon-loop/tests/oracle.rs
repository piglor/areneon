//! 10^6 draws of the Rust sampler against `ml/areneon_ml/worker/sampler.py` (ADR-032 section 4).
//!
//! The cases come from splitmix64, written the same way in `tests/ml/native/sampler_reference.py`;
//! Python prints its choices, Rust recomputes them. Needs `python3` (the sampler is standard library
//! only). Without it the test skips, unless `ARENEON_REQUIRE_PYTHON=1` (CI), where it fails.

#![allow(clippy::float_cmp)]

use std::process::Command;

use areneon_loop::sampler::{Sampling, select};

const CASES: usize = 1_000_000;
const SEED: u64 = 0x0A12_E0E0_2026_1130;

struct SplitMix(u64);

impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn case_probabilities(rng: &mut SplitMix) -> Vec<f32> {
    let count = (1 + rng.next() % 24) as usize;
    let mut weights: Vec<u64> = (0..count)
        .map(|_| {
            if rng.next().is_multiple_of(5) {
                0
            } else {
                1 + rng.next() % 1000
            }
        })
        .collect();
    if rng.next().is_multiple_of(7) {
        let first = (rng.next() % count as u64) as usize;
        weights[first] = 1000;
        let second = (rng.next() % count as u64) as usize;
        weights[second] = 1000;
    }
    if weights.iter().all(|w| *w == 0) {
        let at = (rng.next() % count as u64) as usize;
        weights[at] = 1;
    }
    let total = weights.iter().sum::<u64>() as f64;
    weights.iter().map(|w| (*w as f64 / total) as f32).collect()
}

#[test]
fn a_million_draws_equal_the_python_worker() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
    let run = Command::new("python3")
        .current_dir(root)
        .env("PYTHONPATH", ".")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .args([
            "tests/ml/native/sampler_oracle.py",
            &CASES.to_string(),
            &SEED.to_string(),
        ])
        .output();
    let output = match run {
        Ok(output) => output,
        Err(error) => {
            assert!(
                std::env::var_os("ARENEON_REQUIRE_PYTHON").is_none(),
                "python3 is required: {error}"
            );
            eprintln!("skipped: no python3 ({error})");
            return;
        }
    };
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let expected = String::from_utf8(output.stdout).expect("utf8");
    let mut rng = SplitMix(SEED);
    let mut lines = expected.lines();
    let (mut truncated, mut ties) = (0_usize, 0_usize);
    for case in 0..CASES {
        let probabilities = case_probabilities(&mut rng);
        let u = rng.next() >> 11;
        let draw = rng.next();
        let truncation_min_ppm = draw
            .is_multiple_of(2)
            .then(|| u32::try_from(1 + (draw >> 1) % 999_999).expect("ppm"));
        truncated += usize::from(truncation_min_ppm.is_some());
        let top = probabilities.iter().copied().fold(0.0_f32, f32::max);
        ties += usize::from(probabilities.iter().filter(|p| **p == top).count() > 1);
        let chosen = select(
            &probabilities,
            Sampling::Sample {
                u,
                truncation_min_ppm,
            },
        )
        .expect("select");
        let want: usize = lines
            .next()
            .expect("a line per case")
            .parse()
            .expect("an index");
        assert_eq!(chosen, want, "case {case}");
    }
    assert!(lines.next().is_none());
    assert!(
        truncated > CASES / 3 && ties > CASES / 50,
        "the cases must cover truncation and ties"
    );
}
