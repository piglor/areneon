//! The `policy:` identity of a frozen pair, with the `native-wave` inference member (ADR-032 section 4).
//!
//! `policy:` + SHA-256 of the JCS of `{preview, battle, mode, temperature | temperature_ppm, precision,
//! [truncation], [features], [preview_solve], [search], [inference]}`, each optional member only when
//! set, so every earlier id is unchanged. The same value is computed by `policyId`
//! (`packages/showdown-bridge/src/policy-protocol.ts`) and `policy_id`
//! (`ml/areneon_ml/loop/records.py`).

use std::fmt::{self, Write};

use sha2::{Digest, Sha256};

use crate::json::Json;

/// `sample` or `argmax`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Sample,
    Argmax,
}

/// A refusal to build an identity; the message names the rule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdentityError(pub &'static str);

impl fmt::Display for IdentityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for IdentityError {}

/// One candidate-count bucket of the native forward pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bucket {
    pub max_candidates: u32,
    pub rows: u32,
}

/// The `native-wave` inference member. `kind`, `device`, `precision` and `tf32` are fixed words.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeWave {
    /// Ascending by `max_candidates`, strictly.
    pub buckets: Vec<Bucket>,
    /// The observation crate's commit: 40 lowercase hex digits.
    pub commit: String,
    /// The bit-equality corpus hash: 64 lowercase hex digits.
    pub corpus_sha256: String,
}

/// The inputs of a policy id. `None` members are absent from the preimage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PolicyId {
    pub preview: String,
    pub battle: String,
    pub mode: Mode,
    /// 1 to 999,999 (sample mode only); absent is temperature 1.
    pub temperature_ppm: Option<u32>,
    /// Threshold truncation, `min_ppm` 1 to 999,999 (sample mode only).
    pub truncation_min_ppm: Option<u32>,
    pub features: Option<String>,
    pub search: Option<String>,
    pub preview_solve: Option<String>,
    pub inference: Option<NativeWave>,
}

fn is_hex(value: &str, len: usize) -> bool {
    value.len() == len
        && value
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

impl NativeWave {
    fn wire(&self) -> Result<Json, IdentityError> {
        if self.buckets.is_empty() {
            return Err(IdentityError("inference buckets: at least one"));
        }
        let mut last = 0;
        let mut buckets = Vec::new();
        for b in &self.buckets {
            if b.max_candidates == 0 || b.rows == 0 || b.max_candidates <= last {
                return Err(IdentityError(
                    "inference buckets: positive sizes, strictly ascending by max_candidates",
                ));
            }
            last = b.max_candidates;
            buckets.push(Json::obj([
                ("max_candidates", Json::Int(i64::from(b.max_candidates))),
                ("rows", Json::Int(i64::from(b.rows))),
            ]));
        }
        if !is_hex(&self.commit, 40) || !is_hex(&self.corpus_sha256, 64) {
            return Err(IdentityError(
                "native_observation: commit is 40 and corpus_sha256 is 64 lowercase hex digits",
            ));
        }
        Ok(Json::obj([
            ("kind", Json::str("native-wave")),
            ("device", Json::str("cuda")),
            ("precision", Json::str("fp32")),
            ("tf32", Json::Bool(false)),
            ("buckets", Json::Arr(buckets)),
            (
                "native_observation",
                Json::obj([
                    ("commit", Json::str(&self.commit)),
                    ("corpus_sha256", Json::str(&self.corpus_sha256)),
                ]),
            ),
        ]))
    }
}

impl PolicyId {
    /// The `policy:<hex>` id.
    ///
    /// # Errors
    /// A hash that is not 64 lowercase hex digits, a temperature or truncation outside 1 to 999,999,
    /// either of them with `argmax`, or an invalid inference member.
    pub fn id(&self) -> Result<String, IdentityError> {
        let mut body = vec![
            ("preview".to_owned(), Json::str(&self.preview)),
            ("battle".to_owned(), Json::str(&self.battle)),
            (
                "mode".to_owned(),
                Json::str(match self.mode {
                    Mode::Sample => "sample",
                    Mode::Argmax => "argmax",
                }),
            ),
            ("temperature".to_owned(), Json::Int(1)),
            ("precision".to_owned(), Json::str("float32")),
        ];
        for (key, value) in [
            ("preview_solve", &self.preview_solve),
            ("search", &self.search),
            ("features", &self.features),
        ] {
            if let Some(hash) = value {
                if !is_hex(hash, 64) {
                    return Err(IdentityError("an identity hash is 64 lowercase hex digits"));
                }
                body.push((key.to_owned(), Json::str(hash)));
            }
        }
        if let Some(inference) = &self.inference {
            body.push(("inference".to_owned(), inference.wire()?));
        }
        if self.temperature_ppm.is_some() || self.truncation_min_ppm.is_some() {
            if self.mode != Mode::Sample {
                return Err(IdentityError(
                    "a temperature or a truncation applies to sample mode only",
                ));
            }
            if let Some(ppm) = self.temperature_ppm {
                if !(1..1_000_000).contains(&ppm) {
                    return Err(IdentityError(
                        "temperature_ppm must be 1 to 999999; the default is omitted",
                    ));
                }
                body.retain(|(k, _)| k != "temperature");
                body.push(("temperature_ppm".to_owned(), Json::Int(i64::from(ppm))));
            }
            if let Some(ppm) = self.truncation_min_ppm {
                if !(1..1_000_000).contains(&ppm) {
                    return Err(IdentityError("min_ppm must be 1 to 999999"));
                }
                body.push((
                    "truncation".to_owned(),
                    Json::obj([
                        ("kind", Json::str("threshold")),
                        ("min_ppm", Json::Int(i64::from(ppm))),
                    ]),
                ));
            }
        }
        let digest = Sha256::digest(Json::Obj(body).jcs().as_bytes());
        let mut id = String::from("policy:");
        for byte in digest {
            let _ = write!(id, "{byte:02x}");
        }
        Ok(id)
    }
}

#[cfg(test)]
mod tests {
    use super::{Bucket, IdentityError, Mode, NativeWave, PolicyId};

    fn base() -> PolicyId {
        PolicyId {
            preview: "a".repeat(64),
            battle: "b".repeat(64),
            mode: Mode::Sample,
            temperature_ppm: None,
            truncation_min_ppm: None,
            features: None,
            search: None,
            preview_solve: None,
            inference: None,
        }
    }

    fn wave() -> NativeWave {
        NativeWave {
            buckets: vec![
                Bucket {
                    max_candidates: 16,
                    rows: 512,
                },
                Bucket {
                    max_candidates: 32,
                    rows: 512,
                },
            ],
            commit: "d".repeat(40),
            corpus_sha256: "e".repeat(64),
        }
    }

    fn refused(id: &PolicyId) -> bool {
        matches!(id.id(), Err(IdentityError(_)))
    }

    #[test]
    fn native_wave_changes_the_id_and_nothing_else_does_without_it() {
        let plain = base().id().expect("id");
        assert_eq!(
            plain,
            "policy:27d845e5bfc0f2d3abfec63197dd7c491189bf77578348114f087f3f532d31c2"
        );
        let with = PolicyId {
            inference: Some(wave()),
            ..base()
        };
        assert_ne!(with.id().expect("id"), plain);
    }

    #[test]
    fn identity_hashes_must_be_lowercase_hex() {
        for field in 0..3 {
            let mut id = base();
            let bad = Some("A".repeat(64));
            match field {
                0 => id.features = bad,
                1 => id.search = bad,
                _ => id.preview_solve = bad,
            }
            assert!(refused(&id));
        }
        let full = PolicyId {
            features: Some("1".repeat(64)),
            search: Some("2".repeat(64)),
            preview_solve: Some("3".repeat(64)),
            ..base()
        };
        assert!(full.id().is_ok());
    }

    #[test]
    fn play_settings_apply_to_sample_mode_within_range() {
        assert!(refused(&PolicyId {
            mode: Mode::Argmax,
            temperature_ppm: Some(5),
            ..base()
        }));
        assert!(refused(&PolicyId {
            mode: Mode::Argmax,
            truncation_min_ppm: Some(5),
            ..base()
        }));
        for bad in [0, 1_000_000] {
            assert!(refused(&PolicyId {
                temperature_ppm: Some(bad),
                ..base()
            }));
            assert!(refused(&PolicyId {
                truncation_min_ppm: Some(bad),
                ..base()
            }));
        }
        let ok = PolicyId {
            temperature_ppm: Some(1),
            truncation_min_ppm: Some(999_999),
            ..base()
        };
        assert!(ok.id().is_ok());
        assert!(
            PolicyId {
                mode: Mode::Argmax,
                ..base()
            }
            .id()
            .is_ok()
        );
    }

    #[test]
    fn native_wave_members_are_checked() {
        let with = |w: NativeWave| PolicyId {
            inference: Some(w),
            ..base()
        };
        assert!(refused(&with(NativeWave {
            buckets: vec![],
            ..wave()
        })));
        assert!(refused(&with(NativeWave {
            buckets: vec![Bucket {
                max_candidates: 0,
                rows: 1
            }],
            ..wave()
        })));
        assert!(refused(&with(NativeWave {
            buckets: vec![Bucket {
                max_candidates: 8,
                rows: 0
            }],
            ..wave()
        })));
        let twice = vec![
            Bucket {
                max_candidates: 8,
                rows: 1,
            },
            Bucket {
                max_candidates: 8,
                rows: 1,
            },
        ];
        assert!(refused(&with(NativeWave {
            buckets: twice,
            ..wave()
        })));
        assert!(refused(&with(NativeWave {
            commit: "d".repeat(39),
            ..wave()
        })));
        assert!(refused(&with(NativeWave {
            corpus_sha256: "E".repeat(64),
            ..wave()
        })));
        assert_eq!(IdentityError("x").to_string(), "x");
    }
}
