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
    PlayerStream, Refusal, Regime, Rule, SeatStream, ValidatedChannel, envelope,
};
use areneon_observe_core::player_view::Seat;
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

/// What a validator gives for a log: the request hashes, or a refusal.
type Verdict = Result<Vec<String>, Refusal>;

/// The gate: every case of the file against `validate`; the list of mismatches (empty when the validator equals TS).
fn mismatches(validate: &dyn Fn(&Value, Regime) -> Verdict) -> Vec<String> {
    let mut out = Vec::new();
    for case in &cases() {
        let id = case["id"].as_str().unwrap();
        let expected = &case["expected"];
        match validate(&case["log"], regime(case)) {
            Ok(hashes) => {
                if expected["outcome"] != "ok" {
                    out.push(format!("{id}: accepted, TS refused"));
                    continue;
                }
                let want: Vec<&str> = expected["request_hashes"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|h| h.as_str().unwrap())
                    .collect();
                if hashes != want {
                    out.push(format!("{id}: request hashes"));
                }
            }
            Err(refusal) => {
                if expected["outcome"] == "ok" {
                    out.push(format!("{id}: refused {refusal:?}, TS accepted"));
                    continue;
                }
                if refusal.rule.name() != expected["rule"].as_str().unwrap() {
                    out.push(format!("{id}: rule"));
                }
                if refusal.line.map(|n| u64::try_from(n).unwrap()) != expected["line"].as_u64() {
                    out.push(format!("{id}: line"));
                }
                if refusal.compared_message() != expected.get("message").and_then(Value::as_str) {
                    out.push(format!("{id}: message"));
                }
            }
        }
    }
    out
}

fn real(log: &Value, regime: Regime) -> Verdict {
    ValidatedChannel::validate(log, regime)
        .map(|c| c.requests().iter().map(|r| hex(r.request_hash())).collect())
}

#[test]
fn batch_equals_typescript_on_every_case() {
    assert!(cases().len() >= 100);
    let wrong = mismatches(&real);
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn the_gate_fails_against_a_deliberately_wrong_validator() {
    // A validator that lets the opponent's secret through.
    let blind = |log: &Value, regime: Regime| match real(log, regime) {
        Err(r) if r.rule == Rule::V3 => Ok(Vec::new()),
        other => other,
    };
    assert!(
        mismatches(&blind)
            .iter()
            .any(|m| m.contains("accepted, TS refused"))
    );
    // A validator that reports the wrong line.
    let shifted = |log: &Value, regime: Regime| {
        real(log, regime).map_err(|mut r| {
            r.line = r.line.map(|n| n + 1);
            r
        })
    };
    assert!(mismatches(&shifted).iter().any(|m| m.ends_with(": line")));
    // A validator that calls a V3 refusal a V4 one.
    let renamed = |log: &Value, regime: Regime| {
        real(log, regime).map_err(|mut r| {
            if r.rule == Rule::V3 {
                r.rule = Rule::V4;
            }
            r
        })
    };
    assert!(mismatches(&renamed).iter().any(|m| m.ends_with(": rule")));
    // A validator that words V3 differently.
    let reworded = |log: &Value, regime: Regime| {
        real(log, regime).map_err(|mut r| {
            if r.rule == Rule::V3 {
                r.message.push('!');
            }
            r
        })
    };
    assert!(
        mismatches(&reworded)
            .iter()
            .any(|m| m.ends_with(": message"))
    );
    // A validator that hashes nothing.
    let hashless = |log: &Value, regime: Regime| real(log, regime).map(|_| Vec::new());
    assert!(
        mismatches(&hashless)
            .iter()
            .any(|m| m.ends_with("request hashes"))
    );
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
            (Err(b), Err(s)) if b.rule == Rule::V2 => {
                // The streaming form knows the line. A channel that breaks V3 earlier reports that first.
                if id.starts_with("two-rules") {
                    assert_eq!((s.rule, s.line), (Rule::V3, Some(0)), "{id}");
                } else {
                    assert_eq!(s.rule, Rule::V2, "{id}");
                    assert!(s.line.is_some(), "{id}");
                    assert_eq!(s.compared_message(), b.compared_message(), "{id}");
                }
            }
            _ => panic!("{id}: unreachable pairing"),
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
fn a_stream_is_poisoned_by_its_first_refusal() {
    let mut stream = PlayerStream::new(Seat::P1, Regime::Closed);
    stream.feed("|turn|1").unwrap();
    let first = stream.feed("|split|p1").unwrap_err();
    assert_eq!((first.rule, first.line), (Rule::V3, Some(1)));
    // Later lines, even clean ones, are refused with the same refusal.
    assert_eq!(stream.feed("|turn|2").unwrap_err(), first);
    assert_eq!(stream.feed("|split|p1").unwrap_err(), first);
}

#[test]
fn a_seat_stream_keeps_what_it_accepts_and_agrees_with_the_batch_form() {
    let mut seen = 0;
    for file in corpus::list(&root()).unwrap() {
        if file.kind != Kind::Channels || seen >= 6 {
            continue;
        }
        let doc: Value =
            serde_json::from_str(&fs::read_to_string(root().join(&file.path)).unwrap()).unwrap();
        for (player, seat) in [("p1", Seat::P1), ("p2", Seat::P2)] {
            let log = &doc["channels"][player];
            let batch = ValidatedChannel::validate(log, Regime::Closed).unwrap();
            let mut owned = SeatStream::new(seat, Regime::Closed);
            let mut requests = 0;
            for line in log["lines"].as_array().unwrap() {
                if owned.push(line.as_str().unwrap()).unwrap().is_some() {
                    requests += 1;
                }
            }
            assert_eq!(owned.seat(), seat);
            assert_eq!(owned.requests(), batch.requests());
            assert_eq!(owned.requests().len(), requests);
            assert_eq!(owned.view().lines(), batch.view().lines());
            assert_eq!(owned.lines().len(), batch.view().lines().len());
            assert_eq!(owned.view().seat(), seat);
            seen += 1;
        }
    }
    assert!(seen >= 6);
}

#[test]
fn a_seat_stream_does_not_keep_a_refused_line() {
    let mut owned = SeatStream::new(Seat::P1, Regime::Closed);
    owned.push("|turn|1").unwrap();
    let refusal = owned.push("|split|p1").unwrap_err();
    assert_eq!((refusal.rule, refusal.line), (Rule::V3, Some(1)));
    assert_eq!(owned.push("|turn|2").unwrap_err(), refusal);
    assert_eq!(owned.lines(), ["|turn|1"]);
}

/// Files that name a brand constructor outside the two files that may: whitespace is removed first, so `Foo ::\n new (`
/// is found as well.
fn offenders(files: &[(String, String)]) -> Vec<String> {
    const MINTS: [&str; 5] = [
        "ValidatorToken::issue(",
        "ValidatorToken(",
        "ValidatedRequest::new(",
        "PlayerView::new(",
        "ValidatorToken",
    ];
    let mut out = Vec::new();
    for (path, text) in files {
        let squeezed: String = text.chars().filter(|c| !c.is_whitespace()).collect();
        let allowed = path.ends_with("areneon-observe/src/player_view.rs")
            || path.ends_with("areneon-observe-core/src/player_view.rs")
            || path.ends_with("areneon-observe-core/src/lib.rs");
        if !allowed && MINTS.iter().any(|m| squeezed.contains(m)) {
            out.push(path.clone());
        }
    }
    out
}

fn workspace_sources() -> Vec<(String, String)> {
    fn walk(dir: &std::path::Path, out: &mut Vec<(String, String)>) {
        for entry in fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(&path, out);
            } else if path.extension().is_some_and(|e| e == "rs") {
                let text = fs::read_to_string(&path).unwrap();
                out.push((path.to_string_lossy().into_owned(), text));
            }
        }
    }
    let mut out = Vec::new();
    walk(&root().join("crates"), &mut out);
    out
}

#[test]
fn only_the_validator_mints_brands() {
    let files = workspace_sources();
    assert!(files.len() > 20);
    // The two player_view.rs files (definition and validator) and the core's re-export are the only mentions; no test
    // file or other module constructs a token, a validated request or a view.
    let mut named: Vec<String> = files
        .iter()
        .filter(|(p, t)| {
            p.contains("/src/") && p.ends_with("player_view.rs") && t.contains("ValidatorToken")
        })
        .map(|(p, _)| p.rsplit("crates/").next().unwrap().to_owned())
        .collect();
    named.sort();
    assert_eq!(
        named,
        [
            "areneon-observe-core/src/player_view.rs",
            "areneon-observe/src/player_view.rs"
        ]
    );
    // The gate test itself spells the names in its scanner: it is the one other file, so it is scanned apart.
    let others: Vec<(String, String)> = files
        .into_iter()
        .filter(|(p, _)| !p.ends_with("tests/player_view.rs"))
        .collect();
    assert_eq!(offenders(&others), Vec::<String>::new());
}

#[test]
fn the_scan_flags_a_planted_mint() {
    let plant = |text: &str| vec![("crates/areneon-loop/src/x.rs".to_owned(), text.to_owned())];
    for text in [
        "let t = ValidatorToken::issue();",
        "let t = ValidatorToken :: \n issue ( );",
        "PlayerView::new(&t, seat, &lines)",
        "ValidatedRequest\n::new(&t, s, p, h)",
        "use areneon_observe_core::ValidatorToken as T;",
        "let t = ValidatorToken(());",
    ] {
        assert_eq!(offenders(&plant(text)).len(), 1, "{text}");
    }
    assert!(offenders(&plant("let view = other::new();")).is_empty());
    assert!(
        offenders(&[(
            "crates/areneon-observe/src/player_view.rs".to_owned(),
            "ValidatorToken::issue()".to_owned()
        )])
        .is_empty()
    );
}
