//! The encoder options (`ml/areneon_ml/model/options.py`, scope `encoder`) and the native refusal predicate.
//!
//! The native encoder reads the option-less configuration only (ADR-033 step A3b). Every option set outside it is
//! refused when the encoder is built, never when a query is read, with a [`BadConfig`](super::BadConfig) whose message
//! the Python gate states the same (`scripts/native_encoder_options.py`):
//!
//! * ADR-032 section 7's predicate refuses `opponent_sheet` and the `probe-damage-belief/1` feature set for
//!   `native-wave` runs, and the plan of record refuses `probe-damage/3` (it needs the belief's threats);
//! * every other option changes the layout and its columns arrive in a later slice of step A3: it is refused as not
//!   ported yet.
//!
//! The first option by name decides, in the reference's own order (`sorted(source)`): `candidate_features`,
//! `candidate_matchup`, `candidate_target`, `exact_volatiles`, `history_facts`, `opponent_sheet`, `recent_history`.

/// Length of a feature set hash, 64 lowercase hex digits.
pub const HASH_LEN: usize = 64;

/// A feature set hash as the ASCII bytes of its hex digits.
pub type Hash = [u8; HASH_LEN];

/// The message of an `opponent_sheet` option (ADR-032 section 7).
pub const SHEET_REFUSED: &str =
    "encoder option opponent_sheet is refused for native-wave runs (ADR-032 section 7)";
/// The message of the `probe-damage-belief/1` feature set (ADR-032 section 7).
pub const BELIEF_REFUSED: &str =
    "feature set probe-damage-belief/1 is refused for native-wave runs (ADR-032 section 7)";
/// The message of the `probe-damage/3` feature set.
pub const NOT_SERVED: &str = "feature set probe-damage/3 is not served natively";

/// `FEATURE_SETS`: the feature sets `candidate_features` may name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeatureSetId {
    Damage1,
    Damage2,
    Damage3,
    DamageBelief1,
    Outcome1,
}

impl FeatureSetId {
    /// Every feature set, in the reference's order.
    pub const ALL: [FeatureSetId; 5] = [
        FeatureSetId::Damage1,
        FeatureSetId::Damage2,
        FeatureSetId::Damage3,
        FeatureSetId::DamageBelief1,
        FeatureSetId::Outcome1,
    ];

    /// The set's id (`probe-damage/1`).
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            FeatureSetId::Damage1 => "probe-damage/1",
            FeatureSetId::Damage2 => "probe-damage/2",
            FeatureSetId::Damage3 => "probe-damage/3",
            FeatureSetId::DamageBelief1 => "probe-damage-belief/1",
            FeatureSetId::Outcome1 => "probe-outcome/1",
        }
    }

    /// The feature set named `name`.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|id| id.name() == name)
    }
}

/// The value of `candidate_features`: a feature set and its identity hash.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FeatureSet {
    pub id: FeatureSetId,
    pub hash: Hash,
}

/// The id of the one feature set `opponent_sheet` may name.
pub const SHEET_SET: &str = "opponent-sheet/1";

/// Whether `text` is 64 lowercase hex digits (`[0-9a-f]{64}`), and those bytes.
#[must_use]
pub fn hash_of(text: &str) -> Option<Hash> {
    let mut hash = [0_u8; HASH_LEN];
    if text.len() != HASH_LEN || !text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    hash.copy_from_slice(text.as_bytes());
    Some(hash)
}

/// The encoder options of a configuration. An absent option is `false` or `None`: a boolean option is present only
/// as `true`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Options {
    pub candidate_features: Option<FeatureSet>,
    pub candidate_matchup: bool,
    pub candidate_target: bool,
    pub exact_volatiles: bool,
    pub history_facts: bool,
    /// The hash of `opponent_sheet` (its set is [`SHEET_SET`]).
    pub opponent_sheet: Option<Hash>,
    pub recent_history: bool,
}

impl Options {
    /// Why the native encoder refuses these options, or `None` when it takes them (no option set).
    #[must_use]
    pub fn refusal(&self) -> Option<&'static str> {
        if let Some(set) = &self.candidate_features {
            return Some(match set.id {
                FeatureSetId::DamageBelief1 => BELIEF_REFUSED,
                FeatureSetId::Damage3 => NOT_SERVED,
                _ => "encoder option candidate_features is not ported by the native encoder yet",
            });
        }
        if self.candidate_matchup {
            return Some(
                "encoder option candidate_matchup is not ported by the native encoder yet",
            );
        }
        if self.candidate_target {
            return Some("encoder option candidate_target is not ported by the native encoder yet");
        }
        if self.exact_volatiles {
            return Some("encoder option exact_volatiles is not ported by the native encoder yet");
        }
        if self.history_facts {
            return Some("encoder option history_facts is not ported by the native encoder yet");
        }
        if self.opponent_sheet.is_some() {
            return Some(SHEET_REFUSED);
        }
        if self.recent_history {
            return Some("encoder option recent_history is not ported by the native encoder yet");
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HASH: &str = "c0ba696100000000000000000000000000000000000000000000000000000000";
    const UPPER: &str = "C0BA696100000000000000000000000000000000000000000000000000000000";
    const TOO_LONG: &str = "c0ba6961000000000000000000000000000000000000000000000000000000000";
    const TOO_SHORT: &str = "c0ba69610000000000000000000000000000000000000000000000000000000";
    const NOT_HEX: &str = "g0ba696100000000000000000000000000000000000000000000000000000000";

    fn set(id: FeatureSetId) -> Option<FeatureSet> {
        Some(FeatureSet {
            id,
            hash: hash_of(HASH).unwrap(),
        })
    }

    #[test]
    fn no_option_is_taken() {
        assert_eq!(Options::default().refusal(), None);
    }

    #[test]
    fn the_feature_sets_have_the_references_ids() {
        let names: [&str; 5] = [
            "probe-damage/1",
            "probe-damage/2",
            "probe-damage/3",
            "probe-damage-belief/1",
            "probe-outcome/1",
        ];
        for (id, name) in FeatureSetId::ALL.iter().zip(names) {
            assert_eq!(id.name(), name);
            assert_eq!(FeatureSetId::parse(name), Some(*id));
        }
        assert_eq!(FeatureSetId::parse("probe-damage/9"), None);
        assert_eq!(FeatureSetId::parse(""), None);
    }

    #[test]
    fn a_hash_is_sixty_four_lowercase_hex_digits() {
        assert!(hash_of(HASH).is_some());
        for bad in [UPPER, TOO_LONG, TOO_SHORT, NOT_HEX, ""] {
            assert!(hash_of(bad).is_none(), "{bad}");
        }
    }

    #[test]
    fn the_refusals_of_each_option_are_the_gates() {
        let one = |o: Options| o.refusal();
        let d = Options::default;
        assert_eq!(
            one(Options {
                candidate_matchup: true,
                ..d()
            }),
            Some("encoder option candidate_matchup is not ported by the native encoder yet")
        );
        assert_eq!(
            one(Options {
                candidate_target: true,
                ..d()
            }),
            Some("encoder option candidate_target is not ported by the native encoder yet")
        );
        assert_eq!(
            one(Options {
                exact_volatiles: true,
                ..d()
            }),
            Some("encoder option exact_volatiles is not ported by the native encoder yet")
        );
        assert_eq!(
            one(Options {
                history_facts: true,
                ..d()
            }),
            Some("encoder option history_facts is not ported by the native encoder yet")
        );
        assert_eq!(
            one(Options {
                recent_history: true,
                ..d()
            }),
            Some("encoder option recent_history is not ported by the native encoder yet")
        );
        assert_eq!(
            one(Options {
                opponent_sheet: hash_of(HASH),
                ..d()
            }),
            Some(SHEET_REFUSED)
        );
        for id in FeatureSetId::ALL {
            let want = match id {
                FeatureSetId::DamageBelief1 => BELIEF_REFUSED,
                FeatureSetId::Damage3 => NOT_SERVED,
                _ => "encoder option candidate_features is not ported by the native encoder yet",
            };
            assert_eq!(
                one(Options {
                    candidate_features: set(id),
                    ..d()
                }),
                Some(want)
            );
        }
    }

    #[test]
    fn the_first_option_by_name_decides() {
        let both = Options {
            recent_history: true,
            candidate_matchup: true,
            ..Options::default()
        };
        assert!(
            both.refusal()
                .is_some_and(|m| m.contains("candidate_matchup"))
        );
        let with_sheet = Options {
            opponent_sheet: hash_of(HASH),
            ..both
        };
        assert!(
            with_sheet
                .refusal()
                .is_some_and(|m| m.contains("candidate_matchup"))
        );
        let sheet_first = Options {
            candidate_matchup: false,
            ..with_sheet
        };
        assert_eq!(sheet_first.refusal(), Some(SHEET_REFUSED));
        let features_first = Options {
            candidate_features: set(FeatureSetId::Damage3),
            ..sheet_first
        };
        assert_eq!(features_first.refusal(), Some(NOT_SERVED));
    }
}
