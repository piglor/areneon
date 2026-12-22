//! `NativeGameRecord`: what the native loop spills per finished game (ADR-032 section 6), the shape of
//! `packages/showdown-bridge/src/native-episode.ts`. No omniscient log and no hidden verdict.

use std::collections::BTreeMap;

use crate::json::Json;
use crate::sampler::Player;

/// One submitted choice.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChoiceRecord {
    pub player: Player,
    pub request_seq: u32,
    pub choice: String,
    /// The engine's `[Unavailable choice] ...` text when it refused this pending candidate.
    pub refused: Option<String>,
}

/// One policy decision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecisionRecord {
    pub player: Player,
    pub request_seq: u32,
    /// The `candidate_features` object the row was encoded over; `None` for an encoder without a feature set.
    pub rows: Option<Json>,
    pub tensor_sha256: String,
    /// The SHA-256 of the canonical bytes of the `opponent_sheet` block the row was encoded over, lowercase hex; `None` for an
    /// encoder that reads none, and the record then has no such key.
    pub sheet_sha256: Option<String>,
}

/// The damage rows a game's policy seats were given and how many of them have no number, by cause (`StateRowCounts` of the
/// bridge): what a feature set of the state on the field counts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StateRows {
    pub rows: usize,
    pub unpriced: BTreeMap<&'static str, usize>,
}

impl StateRows {
    /// Add one seat's counts.
    pub fn add(&mut self, rows: usize, unpriced: &BTreeMap<&'static str, usize>) {
        self.rows += rows;
        for (cause, count) in unpriced {
            *self.unpriced.entry(cause).or_default() += count;
        }
    }

    fn to_json(&self) -> Json {
        let int = |n: usize| Json::Int(i64::try_from(n).unwrap_or(i64::MAX));
        let causes = self.unpriced.iter();
        let unpriced = causes.map(|(cause, n)| ((*cause).to_owned(), int(*n)));
        Json::obj([
            ("rows", int(self.rows)),
            ("unpriced", Json::Obj(unpriced.collect())),
        ])
    }
}

/// `pairs` with the state counts under `feature_state` when the game has any, so every other game keeps its bytes.
fn with_state<const N: usize>(pairs: [(&str, Json); N], state: Option<&StateRows>) -> Json {
    let state = state.map(|state| ("feature_state", state.to_json()));
    let all = pairs.into_iter().chain(state);
    Json::Obj(all.map(|(name, value)| (name.to_owned(), value)).collect())
}

/// A game a seat forfeited because the feature builder refuses one of its requests, as the policy seat does in the reference
/// (`NativeForfeit` of the bridge): a scored loss with no record and no Episode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Forfeit {
    pub plan_index: u32,
    pub loser: Player,
    pub request_seq: u32,
    /// The code of the builder's refusal.
    pub code: &'static str,
    pub turns: u32,
    /// As [`NativeGameRecord::feature_state`].
    pub feature_state: Option<StateRows>,
}

impl Forfeit {
    /// The forfeit as the TypeScript type reads it.
    #[must_use]
    pub fn to_json(&self) -> Json {
        let winner = match self.loser {
            Player::P1 => Player::P2,
            Player::P2 => Player::P1,
        };
        let pairs = [
            ("plan_index", Json::Int(i64::from(self.plan_index))),
            ("loser", Json::str(self.loser.wire())),
            ("winner", Json::str(winner.wire())),
            ("cause", Json::str("crash")),
            ("request_seq", Json::Int(i64::from(self.request_seq))),
            (
                "detail",
                Json::str(&format!("no candidate features: {}", self.code)),
            ),
            ("turns", Json::Int(i64::from(self.turns))),
        ];
        with_state(pairs, self.feature_state.as_ref())
    }
}

/// A finished game.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeGameRecord {
    pub plan_index: u32,
    pub seed: String,
    pub attempt: u32,
    pub ledger_hash: String,
    pub team_indices: [usize; 2],
    pub channels: [Vec<String>; 2],
    pub team_hashes: [String; 2],
    pub request_hashes: [Vec<String>; 2],
    pub choices: Vec<ChoiceRecord>,
    pub decisions: Vec<DecisionRecord>,
    pub winner: Option<Player>,
    pub turns: u32,
    /// The state counts of the policy seats' feature rows, summed; `None` for an encoder without such a feature set, and the
    /// record then has no such key.
    pub feature_state: Option<StateRows>,
}

fn per_player<T>(pair: &[T; 2], f: impl Fn(&T) -> Json) -> Json {
    Json::obj([("p1", f(&pair[0])), ("p2", f(&pair[1]))])
}

fn strings(items: &[String]) -> Json {
    Json::Arr(items.iter().map(|s| Json::str(s)).collect())
}

impl NativeGameRecord {
    /// The record as the TypeScript type reads it.
    #[must_use]
    pub fn to_json(&self) -> Json {
        let choices = self.choices.iter().map(|c| {
            let mut pairs = vec![
                ("player".to_owned(), Json::str(c.player.wire())),
                (
                    "request_seq".to_owned(),
                    Json::Int(i64::from(c.request_seq)),
                ),
                ("choice".to_owned(), Json::str(&c.choice)),
            ];
            if let Some(text) = &c.refused {
                pairs.push(("refused".to_owned(), Json::str(text)));
            }
            Json::Obj(pairs)
        });
        let decisions = self.decisions.iter().map(|d| {
            let mut pairs = vec![
                ("player".to_owned(), Json::str(d.player.wire())),
                (
                    "request_seq".to_owned(),
                    Json::Int(i64::from(d.request_seq)),
                ),
                ("rows".to_owned(), d.rows.clone().unwrap_or(Json::Null)),
                ("tensor_sha256".to_owned(), Json::str(&d.tensor_sha256)),
            ];
            if let Some(hash) = &d.sheet_sha256 {
                pairs.push(("sheet_sha256".to_owned(), Json::str(hash)));
            }
            Json::Obj(pairs)
        });
        let pairs = [
            ("plan_index", Json::Int(i64::from(self.plan_index))),
            ("seed", Json::str(&self.seed)),
            ("attempt", Json::Int(i64::from(self.attempt))),
            ("ledger_hash", Json::str(&self.ledger_hash)),
            (
                "team_indices",
                per_player(&self.team_indices, |i| {
                    Json::Int(i64::try_from(*i).unwrap_or(i64::MAX))
                }),
            ),
            ("channels", per_player(&self.channels, |l| strings(l))),
            (
                "team_hashes",
                per_player(&self.team_hashes, |h| Json::str(h)),
            ),
            (
                "request_hashes",
                per_player(&self.request_hashes, |h| strings(h)),
            ),
            ("choices", Json::Arr(choices.collect())),
            ("decisions", Json::Arr(decisions.collect())),
            (
                "winner",
                self.winner.map_or(Json::Null, |p| Json::str(p.wire())),
            ),
            ("turns", Json::Int(i64::from(self.turns))),
        ];
        with_state(pairs, self.feature_state.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::{ChoiceRecord, DecisionRecord, Forfeit, Json, NativeGameRecord, StateRows};
    use crate::sampler::Player;
    use std::collections::BTreeMap;

    #[test]
    fn a_record_serialises_to_the_native_game_record_shape() {
        let record = NativeGameRecord {
            plan_index: 3,
            seed: "sodium,00".into(),
            attempt: 0,
            ledger_hash: "l".into(),
            team_indices: [1, 2],
            channels: [vec!["|a".into()], vec![]],
            team_hashes: ["h1".into(), "h2".into()],
            request_hashes: [vec!["r".into()], vec![]],
            choices: vec![
                ChoiceRecord {
                    player: Player::P1,
                    request_seq: 1,
                    choice: "c".into(),
                    refused: Some("e".into()),
                },
                ChoiceRecord {
                    player: Player::P2,
                    request_seq: 1,
                    choice: "d".into(),
                    refused: None,
                },
            ],
            decisions: vec![DecisionRecord {
                player: Player::P1,
                request_seq: 1,
                rows: None,
                tensor_sha256: "t".into(),
                sheet_sha256: None,
            }],
            winner: Some(Player::P2),
            turns: 7,
            feature_state: None,
        };
        assert_eq!(
            record.to_json().jcs(),
            concat!(
                r#"{"attempt":0,"channels":{"p1":["|a"],"p2":[]},"#,
                r#""choices":[{"choice":"c","player":"p1","refused":"e","request_seq":1},"#,
                r#"{"choice":"d","player":"p2","request_seq":1}],"#,
                r#""decisions":[{"player":"p1","request_seq":1,"rows":null,"tensor_sha256":"t"}],"#,
                r#""ledger_hash":"l","plan_index":3,"request_hashes":{"p1":["r"],"p2":[]},"#,
                r#""seed":"sodium,00","team_hashes":{"p1":"h1","p2":"h2"},"#,
                r#""team_indices":{"p1":1,"p2":2},"turns":7,"winner":"p2"}"#
            )
        );
        // A decision played over an opponent sheet block names the block's hash.
        let mut played = record.clone();
        played.decisions[0].sheet_sha256 = Some("s".into());
        assert!(played.to_json().jcs().contains(
            r#""decisions":[{"player":"p1","request_seq":1,"rows":null,"sheet_sha256":"s","tensor_sha256":"t"}]"#
        ));
        // The rows of a feature set are in the record as they were built.
        let mut played = record.clone();
        played.decisions[0].rows = Json::from_value(&serde_json::json!({"rows": [{"slot": 0}]}));
        assert!(played.to_json().jcs().contains(
            r#""decisions":[{"player":"p1","request_seq":1,"rows":{"rows":[{"slot":0}]},"tensor_sha256":"t"}]"#
        ));
        assert_eq!(Json::from_value(&serde_json::json!({"a": [1.5]})), None);
        assert_eq!(
            Json::from_value(&serde_json::json!([null, true, -2, "x"])).map(|v| v.jcs()),
            Some(r#"[null,true,-2,"x"]"#.to_owned())
        );
        let lost = Forfeit {
            plan_index: 7,
            loser: Player::P2,
            request_seq: 3,
            code: "reader_flagged",
            turns: 4,
            feature_state: None,
        };
        assert_eq!(
            lost.to_json().jcs(),
            r#"{"cause":"crash","detail":"no candidate features: reader_flagged","loser":"p2","plan_index":7,"request_seq":3,"turns":4,"winner":"p1"}"#
        );
        let tie = NativeGameRecord {
            winner: None,
            ..record
        };
        assert!(tie.to_json().jcs().contains(r#""winner":null"#));
        // the state counts of both seats, only for a game that has them
        assert!(!tie.to_json().jcs().contains("feature_state"));
        let mut state = StateRows::default();
        state.add(3, &BTreeMap::from([("transformed", 1)]));
        state.add(2, &BTreeMap::from([("transformed", 1), ("types", 1)]));
        let counted = NativeGameRecord {
            feature_state: Some(state.clone()),
            ..tie
        };
        let want = r#""feature_state":{"rows":5,"unpriced":{"transformed":2,"types":1}}"#;
        assert!(counted.to_json().jcs().contains(want));
        let lost = Forfeit {
            plan_index: 1,
            loser: Player::P1,
            request_seq: 2,
            code: "assumed_set",
            turns: 1,
            feature_state: Some(state),
        };
        assert!(lost.to_json().jcs().contains(want));
    }
}
