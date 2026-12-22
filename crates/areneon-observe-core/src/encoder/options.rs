//! The encoder options (`ml/areneon_ml/model/options.py`, scope `encoder`) and the native refusal predicate.
//!
//! The native encoder reads the option-less configuration and the options `candidate_matchup`, `candidate_target`,
//! `recent_history`, `history_facts` (ADR-033 steps A3b, A3c and A3d), `opponent_sheet` and `candidate_features` with `probe-outcome/1`
//! (step A6) and with `probe-damage/1` and `/2` (step A5b). Every other option set is refused when the encoder is built, never when
//! a query is read, with a [`BadConfig`](super::BadConfig) whose message the Python gate states the same
//! (`scripts/native_encoder_options.py`):
//!
//! * ADR-032 section 7's predicate refuses the `probe-damage-belief/1` feature set for `native-wave` runs, and the
//!   plan of record refuses `probe-damage/3` (it needs the belief's threats);
//! * every other option (`exact_volatiles`) changes the layout and its columns arrive in a later slice of step A3: it is refused as not
//!   ported yet.
//!
//! The first refused option by name decides, in the reference's own order (`sorted(source)`): `candidate_features`,
//! `candidate_matchup`, `candidate_target`, `exact_volatiles`, `history_facts`, `opponent_sheet`, `recent_history`; a
//! ported option never refuses.

/// Length of a feature set hash, 64 lowercase hex digits.
pub const HASH_LEN: usize = 64;

/// A feature set hash as the ASCII bytes of its hex digits.
pub type Hash = [u8; HASH_LEN];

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
    /// `/1`'s rows with each Pokemon as it is on the field now.
    Damage4,
    /// `/4` with the opponent's sheet in an open-sheet game.
    DamageSheet1,
    DamageBelief1,
    Outcome1,
}

impl FeatureSetId {
    /// Every feature set, in the reference's order.
    pub const ALL: [FeatureSetId; 7] = [
        FeatureSetId::Damage1,
        FeatureSetId::Damage2,
        FeatureSetId::Damage3,
        FeatureSetId::Damage4,
        FeatureSetId::DamageSheet1,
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
            FeatureSetId::Damage4 => "probe-damage/4",
            FeatureSetId::DamageSheet1 => "probe-damage-sheet/1",
            FeatureSetId::DamageBelief1 => "probe-damage-belief/1",
            FeatureSetId::Outcome1 => "probe-outcome/1",
        }
    }

    /// Whether the set carries the four arrays beside `rows` (`rows_of.reads_arrays`: `/2`, `/3` and
    /// `probe-outcome/1`; `/4`, the sheet and the belief set read `/1`'s rows only, as the reference's `array_names` states).
    #[must_use]
    pub const fn reads_arrays(self) -> bool {
        matches!(
            self,
            FeatureSetId::Damage2 | FeatureSetId::Damage3 | FeatureSetId::Outcome1
        )
    }

    /// Whether the set also carries `outcomes` (`rows_of.reads_outcomes`: `probe-outcome/1`).
    #[must_use]
    pub const fn reads_outcomes(self) -> bool {
        matches!(self, FeatureSetId::Outcome1)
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
    if !text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    Hash::try_from(text.as_bytes()).ok()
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
    /// Why the native encoder refuses these options, or `None` when it takes them (no option, or only the ported
    /// `candidate_matchup`, `candidate_target`, `recent_history`, `history_facts` and `candidate_features` with
    /// `probe-damage/1`, `/2`, `/4`, `probe-damage-sheet/1` or `probe-outcome/1`).
    #[must_use]
    pub fn refusal(&self) -> Option<&'static str> {
        if let Some(set) = &self.candidate_features {
            match set.id {
                FeatureSetId::DamageBelief1 => return Some(BELIEF_REFUSED),
                FeatureSetId::Damage3 => return Some(NOT_SERVED),
                FeatureSetId::Damage1
                | FeatureSetId::Damage2
                | FeatureSetId::Damage4
                | FeatureSetId::DamageSheet1
                | FeatureSetId::Outcome1 => {}
            }
        }
        if self.exact_volatiles {
            return Some("encoder option exact_volatiles is not ported by the native encoder yet");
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

    fn set(id: FeatureSetId) -> FeatureSet {
        FeatureSet {
            id,
            hash: hash_of(HASH).unwrap(),
        }
    }

    #[test]
    fn no_option_and_the_ported_options_are_taken() {
        assert_eq!(Options::default().refusal(), None);
        let ported = Options {
            candidate_matchup: true,
            candidate_target: true,
            recent_history: true,
            history_facts: true,
            ..Options::default()
        };
        assert_eq!(ported.refusal(), None);
    }

    #[test]
    fn the_feature_sets_have_the_references_ids() {
        let names: [&str; 7] = [
            "probe-damage/1",
            "probe-damage/2",
            "probe-damage/3",
            "probe-damage/4",
            "probe-damage-sheet/1",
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
    fn the_sets_that_read_arrays_and_outcomes_are_the_references() {
        let reads = |id: FeatureSetId| (id.reads_arrays(), id.reads_outcomes());
        assert_eq!(reads(FeatureSetId::Damage1), (false, false));
        assert_eq!(reads(FeatureSetId::Damage2), (true, false));
        assert_eq!(reads(FeatureSetId::Damage3), (true, false));
        assert_eq!(reads(FeatureSetId::Damage4), (false, false));
        assert_eq!(reads(FeatureSetId::DamageSheet1), (false, false));
        assert_eq!(reads(FeatureSetId::DamageBelief1), (false, false));
        assert_eq!(reads(FeatureSetId::Outcome1), (true, true));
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
                exact_volatiles: true,
                ..d()
            }),
            Some("encoder option exact_volatiles is not ported by the native encoder yet")
        );
        assert_eq!(
            one(Options {
                opponent_sheet: hash_of(HASH),
                ..d()
            }),
            None
        );
        for id in FeatureSetId::ALL {
            let want = match id {
                FeatureSetId::DamageBelief1 => Some(BELIEF_REFUSED),
                FeatureSetId::Damage3 => Some(NOT_SERVED),
                FeatureSetId::Damage1
                | FeatureSetId::Damage2
                | FeatureSetId::Damage4
                | FeatureSetId::DamageSheet1
                | FeatureSetId::Outcome1 => None,
            };
            assert_eq!(
                one(Options {
                    candidate_features: Some(set(id)),
                    ..d()
                }),
                want
            );
        }
    }

    #[test]
    fn the_first_refused_option_by_name_decides() {
        let ported = Options {
            candidate_matchup: true,
            candidate_target: true,
            recent_history: true,
            ..Options::default()
        };
        let history = Options {
            history_facts: true,
            ..ported
        };
        assert_eq!(history.refusal(), None);
        let exact = Options {
            exact_volatiles: true,
            ..history
        };
        assert_eq!(
            exact.refusal(),
            Some("encoder option exact_volatiles is not ported by the native encoder yet")
        );
        let sheet_after = Options {
            opponent_sheet: hash_of(HASH),
            ..exact
        };
        assert_eq!(
            sheet_after.refusal(),
            Some("encoder option exact_volatiles is not ported by the native encoder yet")
        );
        let sheet_only = Options {
            opponent_sheet: hash_of(HASH),
            ..ported
        };
        assert_eq!(sheet_only.refusal(), None);
        let features_first = Options {
            candidate_features: Some(set(FeatureSetId::Damage3)),
            ..sheet_only
        };
        assert_eq!(features_first.refusal(), Some(NOT_SERVED));
        // A ported feature set refuses nothing by itself: the next option by name decides.
        let outcome = Options {
            candidate_features: Some(set(FeatureSetId::Outcome1)),
            ..ported
        };
        assert_eq!(outcome.refusal(), None);
        let outcome_then_sheet = Options {
            candidate_features: Some(set(FeatureSetId::Outcome1)),
            ..sheet_only
        };
        assert_eq!(outcome_then_sheet.refusal(), None);
    }
}
