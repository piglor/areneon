//! The `PlayerView` gate of ADR-033 section 8: every committed channel, the mutation corpus and every committed
//! omniscient log, against the verdicts of `playerChannel` (`fixtures/native-observation/player-view/cases.json`,
//! regenerated and checked by `player-view-cases.test.ts`). Batch equals TypeScript on rule, line and (V2, V3) message;
//! the streaming form refuses exactly what the batch form refuses.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::fs;
use std::path::PathBuf;

use areneon_observe::corpus::{self, Kind};
use areneon_observe::player_view::{
    PlayerStream, Refusal, Regime, Rule, ValidatedChannel, envelope,
};
use serde_json::Value;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn cases() -> Vec<Value> {
    let text =
        fs::read_to_string(root().join("fixtures/native-observation/player-view/cases.json"))
            .unwrap();
    let doc: Value = serde_json::from_str(&text).unwrap();
    doc["cases"].as_array().unwrap().clone()
}

fn regime(case: &Value) -> Regime {
    Regime::parse(case["regime"].as_str().unwrap()).unwrap()
}

/// The streaming verdict: V1 on the envelope, then every line.
fn stream(log: &Value, regime: Regime) -> Result<usize, Refusal> {
    let (seat, lines) = envelope(log)?;
    let mut stream = PlayerStream::new(seat, regime);
    let mut requests = 0;
    for line in &lines {
        if stream.feed(line)?.is_some() {
            requests += 1;
        }
    }
    Ok(requests)
}

fn hex(bytes: &[u8; 32]) -> String {
    use std::fmt::Write;
    bytes.iter().fold(String::new(), |mut out, b| {
        let _ = write!(out, "{b:02x}");
        out
    })
}

#[test]
fn batch_equals_typescript_on_every_case() {
    let list = cases();
    assert!(list.len() >= 30);
    for case in &list {
        let id = case["id"].as_str().unwrap();
        let log = &case["log"];
        let expected = &case["expected"];
        let got = ValidatedChannel::validate(log, regime(case));
        if expected["outcome"] == "ok" {
            let channel = got.unwrap_or_else(|r| panic!("{id}: refused {r:?}"));
            let want: Vec<&str> = expected["request_hashes"]
                .as_array()
                .unwrap()
                .iter()
                .map(|h| h.as_str().unwrap())
                .collect();
            let have: Vec<String> = channel
                .requests()
                .iter()
                .map(|r| hex(r.request_hash()))
                .collect();
            assert_eq!(have, want, "{id}: request hashes");
            assert_eq!(
                channel.view().lines().len(),
                log["lines"].as_array().unwrap().len(),
                "{id}"
            );
            continue;
        }
        let refusal = got.expect_err(id);
        assert_eq!(
            refusal.rule.name(),
            expected["rule"].as_str().unwrap(),
            "{id}: rule"
        );
        assert_eq!(
            refusal.line.map(|n| u64::try_from(n).unwrap()),
            expected["line"].as_u64(),
            "{id}: line"
        );
        match expected.get("message").and_then(Value::as_str) {
            Some(message) => {
                assert_eq!(refusal.compared_message(), Some(message), "{id}: message");
            }
            None => assert_eq!(
                refusal.compared_message(),
                None,
                "{id}: no compared message"
            ),
        }
    }
}

#[test]
fn streaming_refuses_exactly_what_batch_refuses() {
    for case in &cases() {
        let id = case["id"].as_str().unwrap();
        let log = &case["log"];
        let batch = ValidatedChannel::validate(log, regime(case));
        let streamed = stream(log, regime(case));
        assert_eq!(batch.is_err(), streamed.is_err(), "{id}");
        match (&batch, &streamed) {
            (Ok(channel), Ok(requests)) => assert_eq!(channel.requests().len(), *requests, "{id}"),
            (Err(b), Err(s)) if matches!(b.rule, Rule::V3 | Rule::V4) => {
                // One broken rule, or two where V3 or V4 comes first: the same rule at the same line.
                assert_eq!((s.rule, s.line), (b.rule, b.line), "{id}");
            }
            (Err(b), Err(s)) if b.rule == Rule::V1 => assert_eq!(s.rule, Rule::V1, "{id}"),
            _ => {}
        }
    }
}

#[test]
fn every_committed_channel_is_accepted_both_ways() {
    let mut seen = 0;
    for file in corpus::list(&root()).unwrap() {
        if file.kind != Kind::Channels {
            continue;
        }
        let doc: Value =
            serde_json::from_str(&fs::read_to_string(root().join(&file.path)).unwrap()).unwrap();
        for player in ["p1", "p2"] {
            let log = &doc["channels"][player];
            let channel = ValidatedChannel::validate(log, Regime::Closed)
                .unwrap_or_else(|r| panic!("{} {player}: {r:?}", file.path));
            let requests = log["lines"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|l| l.as_str().unwrap().starts_with("|request|"))
                .count();
            assert_eq!(channel.requests().len(), requests, "{} {player}", file.path);
            assert_eq!(
                stream(log, Regime::Closed).unwrap(),
                requests,
                "{} {player}",
                file.path
            );
            seen += 1;
        }
    }
    assert!(seen >= 100, "the corpora shrank: {seen} channels");
}

#[test]
fn only_the_validator_issues_the_token() {
    let mut issuers = Vec::new();
    for dir in [
        "crates/areneon-observe-core/src",
        "crates/areneon-observe/src",
        "crates/areneon-loop/src",
    ] {
        for entry in fs::read_dir(root().join(dir)).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_none_or(|e| e != "rs") {
                continue;
            }
            let text = fs::read_to_string(&path).unwrap();
            if text.contains("ValidatorToken::issue()") {
                issuers.push(path.file_name().unwrap().to_string_lossy().into_owned());
            }
        }
    }
    issuers.sort();
    // The definition's own tests (core) and the validator (std): no other file builds a token.
    assert_eq!(issuers, ["player_view.rs", "player_view.rs"]);
}
