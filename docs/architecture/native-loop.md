# Native training loop crate (`crates/areneon-loop`, ADR-032)

Step L0 of the native training loop: the deterministic core that must be bit-equal to the Python worker and the
TypeScript harness before any loop exists. No engine, GPU, torch or network dependency; Rust never decides mechanics
or legality.

- `sampler`: `sample_u` (first 53 bits of SHA-256 over the JCS of `{seed, game, player, policy_id, request_seq}`),
  `truncate` (the A6 threshold rule: first highest kept, float32 values over their float64 sum, rounded to float32) and
  `select` (float64 cumulative sum of float32 probabilities, first candidate whose sum exceeds `u / 2^53`; `argmax`).
  Equal to `ml/areneon_ml/worker/sampler.py` and `sampleU`.
- `policy_id`: the `policy:` id with the `native-wave` inference member, added only when set, so every earlier id is
  unchanged. The ADR vector `policy:09f04d0d...` is pinned in Rust, `policyId` (TS) and `policy_id` (Python).
- `json`: a minimal RFC 8785 serialiser (integers only) for the values hashed above.

Tests: `fixtures/native-loop/sampler-vectors.json` (written by `tests/ml/native/make_sampler_vectors.py` from Python
`hashlib` and `sampler.py`; a Python test requires it fresh) and `tests/oracle.rs`, 10^6 cases against `sampler.py`
(needs `python3`; `ARENEON_REQUIRE_PYTHON=1` makes its absence a failure).

Gates: `make rust` (fmt, clippy `-D warnings`, `cargo llvm-cov` at least 90% lines) and `make rust-deny`; the `rust` CI
job runs both with checksum-pinned binaries. The root workspace excludes `vendor/`: the vendored Ninjask fork is its own
package with its own lock and toolchain (`make ninjask`).
