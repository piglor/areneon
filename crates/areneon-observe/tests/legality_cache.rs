//! The `LegalityCache`, its store, its service client and its command line (ADR-033 section 5, step A4).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::fs;
use std::io::{self, BufRead, Cursor, Read, Write};
use std::path::{Path, PathBuf};

use areneon_observe::cache::{
    Counts, Key, LegalityCache, LegalityError, Limits, Outcome, Probe, Source, Verdict,
};
use areneon_observe::cache_cli;
use areneon_observe::jcs::canonicalize;
use areneon_observe::service::{ProcessClient, StreamClient};
use areneon_observe::store;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const FORMAT: &str = "gen9championsvgc2026regmc";
const COMMIT: &str = "7244fe8e28fa8bc4d0809ae30d183c608b62bb2b";
const VOCAB: &str = "abababababababababababababababababababababababababababababababab";

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("legality-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn set(level: i64, name: &str) -> Value {
    json!({
        "name": name, "species": "Garchomp", "item": "", "ability": "Rough Skin", "moves": ["Earthquake"],
        "nature": "Adamant", "gender": "",
        "evs": {"hp": 0, "atk": 2, "def": 0, "spa": 0, "spd": 0, "spe": 0},
        "ivs": {"hp": 31, "atk": 31, "def": 31, "spa": 31, "spd": 31, "spe": 31},
        "level": level,
    })
}

/// Legal at level 50, refused otherwise: a pure function of the set, like the engine's verdict.
fn outcome_of(set: &Value) -> Outcome {
    if set["level"] == 50 {
        Outcome {
            verdict: Verdict::Legal,
            problems: vec![],
            paste: Some(format!("paste of {}", set["name"])),
            round_trip_ok: true,
        }
    } else {
        Outcome {
            verdict: Verdict::Refused,
            problems: vec!["bad level".to_owned(), "second reason".to_owned()],
            paste: None,
            round_trip_ok: false,
        }
    }
}

#[derive(Default)]
struct Fake {
    calls: Vec<usize>,
    short: bool,
    fail: bool,
}

impl Source for Fake {
    fn resolve(
        &mut self,
        format_id: &str,
        commit: &str,
        sets: &[Value],
    ) -> Result<Vec<Outcome>, LegalityError> {
        assert_eq!((format_id, commit), (FORMAT, COMMIT));
        self.calls.push(sets.len());
        if self.fail {
            return Err(LegalityError::Service("down".to_owned()));
        }
        let mut out: Vec<Outcome> = sets.iter().map(outcome_of).collect();
        if self.short {
            out.pop();
        }
        Ok(out)
    }
}

fn cache() -> LegalityCache {
    LegalityCache::in_memory(FORMAT, COMMIT, Limits::default()).unwrap()
}

#[test]
fn the_key_is_the_sha256_of_the_jcs_of_format_pin_and_set() {
    let s = set(50, "a");
    let preimage = format!(
        "{{\"format_id\":\"{FORMAT}\",\"set\":{},\"showdown_commit\":\"{COMMIT}\"}}",
        canonicalize(&s).unwrap()
    );
    let want = Sha256::digest(preimage.as_bytes());
    let key = Key::of(FORMAT, COMMIT, &s).unwrap();
    assert_eq!(key.hex(), areneon_observe::corpus::hex(&want));
    // The member order of the set does not matter; any field of the preimage does.
    let reordered: Value = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
    assert_eq!(Key::of(FORMAT, COMMIT, &reordered).unwrap(), key);
    assert_ne!(Key::of(FORMAT, COMMIT, &set(51, "a")).unwrap(), key);
    assert_ne!(Key::of("gen9ou", COMMIT, &s).unwrap(), key);
    assert_ne!(Key::of(FORMAT, &"0".repeat(40), &s).unwrap(), key);
    assert_eq!(Key::from_hex(&key.hex()).unwrap(), key);
}

#[test]
fn a_key_text_is_exactly_64_lower_case_hex_digits() {
    let bad = [
        "",
        "ab",
        &"A".repeat(64),
        &"g".repeat(64),
        &"é".repeat(32),
        &"a".repeat(65),
    ]
    .map(str::to_owned);
    for text in bad {
        assert!(
            matches!(Key::from_hex(&text), Err(LegalityError::Key(_))),
            "{text}"
        );
    }
}

#[test]
fn a_cache_refuses_a_malformed_format_or_pin() {
    let cases = [
        ("", COMMIT.to_owned()),
        ("Gen9", COMMIT.to_owned()),
        ("gen9ou", "abc".to_owned()),
        ("gen9ou", "G".repeat(40)),
    ];
    for (format, commit) in &cases {
        assert!(matches!(
            LegalityCache::in_memory(format, commit, Limits::default()),
            Err(LegalityError::Key(_))
        ));
    }
}

#[test]
fn an_outcome_round_trips_and_is_read_strictly() {
    let limits = Limits::default();
    for o in [outcome_of(&set(50, "x")), outcome_of(&set(1, "x"))] {
        assert_eq!(Outcome::from_value(&o.to_value(), &limits).unwrap(), o);
    }
    // A legal set whose canonical paste does not import back is a legal outcome with round_trip_ok false.
    let legal_bad_round_trip =
        json!({"verdict": "legal", "problems": [], "paste": "p", "round_trip_ok": false});
    assert!(
        !Outcome::from_value(&legal_bad_round_trip, &limits)
            .unwrap()
            .round_trip_ok
    );
    let legal = outcome_of(&set(50, "x")).to_value();
    let refused = outcome_of(&set(1, "x")).to_value();
    let with = |base: &Value, key: &str, value: Value| {
        let mut v = base.clone();
        v[key] = value;
        v
    };
    let mut extra = legal.clone();
    extra["more"] = json!(1);
    let mut missing = legal.clone();
    missing.as_object_mut().unwrap().remove("paste");
    let refusals = [
        json!([]),
        extra,
        missing,
        with(&legal, "verdict", json!("maybe")),
        with(&legal, "verdict", json!(1)),
        with(&legal, "problems", json!("x")),
        with(&legal, "problems", json!([1])),
        with(&legal, "paste", json!(1)),
        with(&legal, "round_trip_ok", json!("yes")),
        // The verdict contradicts the rest.
        with(&legal, "problems", json!(["x"])),
        with(&legal, "paste", Value::Null),
        with(&refused, "paste", json!("p")),
        with(&refused, "problems", json!([])),
        with(&refused, "round_trip_ok", json!(true)),
    ];
    for value in refusals {
        assert!(
            matches!(
                Outcome::from_value(&value, &limits),
                Err(LegalityError::Outcome(_))
            ),
            "{value}"
        );
    }
}

#[test]
fn every_bound_of_an_outcome_refuses_and_never_truncates() {
    let small = Limits {
        max_entries: 4,
        max_problems: 2,
        max_text: 5,
    };
    let refused = |problems: Value| json!({"verdict": "refused", "problems": problems, "paste": null, "round_trip_ok": false});
    assert!(Outcome::from_value(&refused(json!(["12345", "1"])), &small).is_ok());
    assert_eq!(
        Outcome::from_value(&refused(json!(["1", "2", "3"])), &small),
        Err(LegalityError::Capacity("problems"))
    );
    assert_eq!(
        Outcome::from_value(&refused(json!(["123456"])), &small),
        Err(LegalityError::Capacity("text"))
    );
    let long_paste =
        json!({"verdict": "legal", "problems": [], "paste": "123456", "round_trip_ok": true});
    assert_eq!(
        Outcome::from_value(&long_paste, &small),
        Err(LegalityError::Capacity("text"))
    );
}

#[test]
fn a_cold_and_a_warm_cache_give_the_same_outcomes_and_the_source_is_asked_once() {
    let sets = vec![set(50, "a"), set(1, "b"), set(50, "a"), set(50, "c")];
    let mut cold = cache();
    let mut source = Fake::default();
    let first = cold.resolve_batch(&sets, &mut source).unwrap();
    // One call, the three distinct sets in first-seen order; the repeat of `a` is a hit.
    assert_eq!(source.calls, vec![3]);
    assert_eq!(
        cold.counts(),
        Counts {
            lookups: 4,
            hits: 1,
            misses: 3,
            service_calls: 1,
            service_sets: 3
        }
    );
    let warm = cold.resolve_batch(&sets, &mut source).unwrap();
    assert_eq!(source.calls, vec![3]);
    assert_eq!(first, warm);
    assert_eq!(cold.counts().hits, 5);
    // Another cache, filled in another order, in other batches: the same answers.
    let mut other = cache();
    let mut one_by_one = Vec::new();
    for s in sets.iter().rev() {
        one_by_one.push(
            other
                .resolve_batch(std::slice::from_ref(s), &mut Fake::default())
                .unwrap()
                .remove(0),
        );
    }
    one_by_one.reverse();
    assert_eq!(first, one_by_one);
    assert_eq!(
        first.iter().map(|o| o.verdict).collect::<Vec<_>>(),
        vec![
            Verdict::Legal,
            Verdict::Refused,
            Verdict::Legal,
            Verdict::Legal
        ]
    );
    assert_eq!((cold.len(), cold.is_empty()), (3, false));
    assert!(cache().is_empty());
}

#[test]
fn a_lookup_is_a_hit_or_a_miss_and_fill_answers_the_misses_in_one_call() {
    let mut c = cache();
    let a = set(50, "a");
    let b = set(1, "b");
    let Probe::Miss(key) = c.probe(&a).unwrap() else {
        panic!("a miss first")
    };
    assert_eq!(key, c.key_of(&a).unwrap());
    assert!(c.get(&key).is_none());
    let mut source = Fake::default();
    c.fill(&[a.clone(), b.clone(), a.clone()], &mut source)
        .unwrap();
    assert_eq!(source.calls, vec![2]);
    assert_eq!(c.probe(&a).unwrap(), Probe::Hit(outcome_of(&a)));
    assert_eq!(c.get(&key), Some(&outcome_of(&a)));
    // Nothing new to ask: no call.
    c.fill(&[a, b], &mut source).unwrap();
    assert_eq!(source.calls, vec![2]);
    assert_eq!(
        (c.counts().lookups, c.counts().hits, c.counts().misses),
        (2, 1, 1)
    );
}

#[test]
fn a_bad_answer_keeps_nothing() {
    let mut c = cache();
    let sets = [set(50, "a"), set(50, "b")];
    let mut short = Fake {
        short: true,
        ..Fake::default()
    };
    assert!(matches!(
        c.resolve_batch(&sets, &mut short),
        Err(LegalityError::Service(_))
    ));
    assert!(c.is_empty());
    let mut down = Fake {
        fail: true,
        ..Fake::default()
    };
    assert_eq!(
        c.resolve_batch(&sets, &mut down),
        Err(LegalityError::Service("down".to_owned()))
    );
    assert!(c.is_empty());
    assert_eq!(c.counts().service_calls, 1);
}

#[test]
fn the_entry_bound_refuses_the_batch_before_the_service_is_asked() {
    let limits = Limits {
        max_entries: 2,
        ..Limits::default()
    };
    let mut c = LegalityCache::in_memory(FORMAT, COMMIT, limits).unwrap();
    let mut source = Fake::default();
    let three = [set(50, "a"), set(50, "b"), set(50, "c")];
    assert_eq!(
        c.fill(&three, &mut source),
        Err(LegalityError::Capacity("entries"))
    );
    assert_eq!(
        c.resolve_batch(&three, &mut source),
        Err(LegalityError::Capacity("entries"))
    );
    assert!(source.calls.is_empty());
    c.fill(&three[..2], &mut source).unwrap();
    assert_eq!(c.len(), 2);
    // Held keys cost nothing; one more distinct key passes the bound.
    c.fill(&three[..2], &mut source).unwrap();
    assert_eq!(
        c.fill(&three[1..], &mut source),
        Err(LegalityError::Capacity("entries"))
    );
}

#[test]
fn a_run_root_cache_persists_and_a_second_open_answers_without_the_service() {
    let root = scratch("persist");
    let sets = vec![set(50, "a"), set(1, "b")];
    let mut first = LegalityCache::open(&root, FORMAT, COMMIT, VOCAB, Limits::default()).unwrap();
    let answers = first.resolve_batch(&sets, &mut Fake::default()).unwrap();
    drop(first);
    let mut second = LegalityCache::open(&root, FORMAT, COMMIT, VOCAB, Limits::default()).unwrap();
    assert_eq!(second.len(), 2);
    let mut source = Fake::default();
    assert_eq!(second.resolve_batch(&sets, &mut source).unwrap(), answers);
    assert!(source.calls.is_empty());
    // Appending after a reload extends the same chain: a third open sees all three.
    second.fill(&[set(50, "c")], &mut source).unwrap();
    drop(second);
    assert_eq!(
        LegalityCache::open(&root, FORMAT, COMMIT, VOCAB, Limits::default())
            .unwrap()
            .len(),
        3
    );
    // Another pin, format or vocabulary hash is another file.
    let other =
        LegalityCache::open(&root, FORMAT, COMMIT, &"cd".repeat(32), Limits::default()).unwrap();
    assert!(other.is_empty());
    assert_eq!(fs::read_dir(&root).unwrap().count(), 2);
    assert!(matches!(
        LegalityCache::open(&root, FORMAT, COMMIT, "short", Limits::default()),
        Err(LegalityError::Store(_))
    ));
}

fn file_of(root: &Path) -> PathBuf {
    store::path_for(root, FORMAT, COMMIT, VOCAB).unwrap()
}

fn persisted(name: &str) -> (PathBuf, PathBuf, Vec<String>) {
    let root = scratch(name);
    let mut c = LegalityCache::open(&root, FORMAT, COMMIT, VOCAB, Limits::default()).unwrap();
    c.fill(
        &[set(50, "a"), set(1, "b"), set(50, "c")],
        &mut Fake::default(),
    )
    .unwrap();
    drop(c);
    let file = file_of(&root);
    let lines = fs::read_to_string(&file)
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();
    (root, file, lines)
}

fn reopen(root: &Path) -> Result<LegalityCache, LegalityError> {
    LegalityCache::open(root, FORMAT, COMMIT, VOCAB, Limits::default())
}

fn write_lines(file: &Path, lines: &[String]) {
    fs::write(file, format!("{}\n", lines.join("\n"))).unwrap();
}

#[test]
fn a_changed_dropped_reordered_or_repeated_line_is_refused_on_load() {
    let (root, file, lines) = persisted("tamper");
    assert_eq!(reopen(&root).unwrap().len(), 3);
    let store_error = |root: &Path| matches!(reopen(root), Err(LegalityError::Store(_)));
    // Dropped: the first entry, a middle entry (the chain breaks), and the last (a shorter chain is a valid prefix).
    write_lines(
        &file,
        &[lines[0].clone(), lines[2].clone(), lines[3].clone()],
    );
    assert!(store_error(&root));
    write_lines(
        &file,
        &[lines[0].clone(), lines[1].clone(), lines[3].clone()],
    );
    assert!(store_error(&root));
    // Reordered, repeated.
    write_lines(
        &file,
        &[
            lines[0].clone(),
            lines[2].clone(),
            lines[1].clone(),
            lines[3].clone(),
        ],
    );
    assert!(store_error(&root));
    write_lines(
        &file,
        &[lines[0].clone(), lines[1].clone(), lines[1].clone()],
    );
    assert!(store_error(&root));
    // Changed outcome: a legal verdict flipped is refused by the chain (and a changed set by its key).
    write_lines(
        &file,
        &[
            lines[0].clone(),
            lines[1].clone(),
            lines[2].replace("second reason", "other reason"),
            lines[3].clone(),
        ],
    );
    assert!(store_error(&root));
    write_lines(
        &file,
        &[
            lines[0].clone(),
            lines[1].replace("\"level\":50", "\"level\":49"),
            lines[2].clone(),
            lines[3].clone(),
        ],
    );
    assert!(store_error(&root));
    // Restored: loads again.
    write_lines(&file, &lines);
    assert_eq!(reopen(&root).unwrap().len(), 3);
}

#[test]
fn a_file_that_is_not_what_the_cache_wrote_is_refused_with_fixed_words() {
    let (root, file, lines) = persisted("shape");
    let refuse = |content: String| {
        fs::write(&file, content).unwrap();
        match reopen(&root) {
            Err(LegalityError::Store(words)) => words,
            other => panic!("expected a store refusal, got {:?}", other.map(|c| c.len())),
        }
    };
    let whole = format!("{}\n", lines.join("\n"));
    assert_eq!(
        refuse(whole.trim_end().to_owned()),
        "the file does not end in a newline"
    );
    assert_eq!(refuse(String::new()), "the file does not end in a newline");
    assert_eq!(
        refuse(whole.replace('\n', "\r\n")),
        "the file holds a carriage return"
    );
    assert_eq!(
        refuse(format!("{}\n", lines[1..].join("\n"))),
        "the header is not this pin, format and vocabulary"
    );
    assert_eq!(
        refuse(whole.replace(COMMIT, &"1".repeat(40))),
        "the header is not this pin, format and vocabulary"
    );
    assert_eq!(
        refuse(format!("{}\nnot json\n", lines[0])),
        "a line is not JSON"
    );
    assert_eq!(
        refuse(format!("{}\n {}\n", lines[0], lines[1])),
        "a line is not canonical"
    );
    assert_eq!(
        refuse(format!("{}\n{}\n", lines[0], "{\"a\":1}")),
        "an entry is exactly h, key, outcome and set"
    );
}

#[test]
fn an_entry_that_is_not_what_the_cache_wrote_is_refused_with_fixed_words() {
    let (root, file, lines) = persisted("entry");
    let refuse = |content: String| {
        fs::write(&file, content).unwrap();
        match reopen(&root) {
            Err(LegalityError::Store(words)) => words,
            other => panic!("expected a store refusal, got {:?}", other.map(|c| c.len())),
        }
    };
    let entry: Value = serde_json::from_str(&lines[1]).unwrap();
    let mut no_key = entry.clone();
    no_key.as_object_mut().unwrap().remove("key");
    no_key["extra"] = json!(1);
    assert_eq!(
        refuse(format!(
            "{}\n{}\n",
            lines[0],
            canonicalize(&no_key).unwrap()
        )),
        "an entry is exactly h, key, outcome and set"
    );
    let mut numeric_key = entry.clone();
    numeric_key["key"] = json!(1);
    assert_eq!(
        refuse(format!(
            "{}\n{}\n",
            lines[0],
            canonicalize(&numeric_key).unwrap()
        )),
        "a key is text"
    );
    let mut short_key = entry.clone();
    short_key["key"] = json!("ab");
    assert_eq!(
        refuse(format!(
            "{}\n{}\n",
            lines[0],
            canonicalize(&short_key).unwrap()
        )),
        "a key is not 64 hex digits"
    );
    let mut other_key = entry.clone();
    other_key["key"] = json!("00".repeat(32));
    assert_eq!(
        refuse(format!(
            "{}\n{}\n",
            lines[0],
            canonicalize(&other_key).unwrap()
        )),
        "a key is not its set's key"
    );
    let mut bad_chain = entry.clone();
    bad_chain["h"] = json!("00".repeat(32));
    assert_eq!(
        refuse(format!(
            "{}\n{}\n",
            lines[0],
            canonicalize(&bad_chain).unwrap()
        )),
        "the hash chain is broken"
    );
    // An outcome of another shape is the outcome's own refusal, before the chain is asked.
    let mut bad_outcome = entry;
    bad_outcome["outcome"] = json!({"verdict": "legal"});
    fs::write(
        &file,
        format!("{}\n{}\n", lines[0], canonicalize(&bad_outcome).unwrap()),
    )
    .unwrap();
    assert!(matches!(reopen(&root), Err(LegalityError::Outcome(_))));
    fs::write(&file, [0xff_u8, b'\n']).unwrap();
    assert!(matches!(
        reopen(&root),
        Err(LegalityError::Store("the file is not UTF-8"))
    ));
}

#[test]
fn the_entry_bound_applies_on_load_too() {
    let (root, _, _) = persisted("loadcap");
    let small = Limits {
        max_entries: 2,
        ..Limits::default()
    };
    assert!(matches!(
        LegalityCache::open(&root, FORMAT, COMMIT, VOCAB, small),
        Err(LegalityError::Capacity("entries"))
    ));
}

#[test]
fn an_unwritable_root_is_an_io_error() {
    let root = scratch("noroot").join("missing");
    assert!(matches!(
        LegalityCache::open(&root, FORMAT, COMMIT, VOCAB, Limits::default()),
        Err(LegalityError::Io(_))
    ));
}

// The service client.

fn client(response: &[u8], max_line: usize) -> StreamClient<Cursor<Vec<u8>>, Vec<u8>> {
    StreamClient::new(
        Cursor::new(response.to_vec()),
        Vec::new(),
        Limits::default(),
        max_line,
    )
}

fn ask(
    c: &mut StreamClient<Cursor<Vec<u8>>, Vec<u8>>,
    sets: &[Value],
) -> Result<Vec<Outcome>, LegalityError> {
    c.resolve(FORMAT, COMMIT, sets)
}

#[test]
fn the_client_writes_one_canonical_line_and_reads_one_back() {
    let a = set(50, "a");
    let response = format!("{{\"outcomes\":[{}]}}\n", outcome_of(&a).to_value());
    let mut c = client(response.as_bytes(), 1 << 20);
    assert_eq!(
        ask(&mut c, std::slice::from_ref(&a)).unwrap(),
        vec![outcome_of(&a)]
    );
    let sent = String::from_utf8(c.into_writer()).unwrap();
    let want = canonicalize(&json!({"format_id": FORMAT, "showdown_commit": COMMIT, "sets": [a]}))
        .unwrap();
    assert_eq!(sent, format!("{want}\n"));
}

#[test]
fn the_client_refuses_every_answer_that_is_not_the_contract() {
    let a = set(50, "a");
    let one = outcome_of(&a).to_value();
    let sets = [a];
    let cases: Vec<(String, &str)> = vec![
        ("not json\n".to_owned(), "the response is not JSON"),
        (
            "[]\n".to_owned(),
            "the response is exactly one of outcomes and error",
        ),
        (
            "{}\n".to_owned(),
            "the response is exactly one of outcomes and error",
        ),
        (
            "{\"outcomes\":[],\"error\":\"x\"}\n".to_owned(),
            "the response is exactly one of outcomes and error",
        ),
        (
            "{\"other\":[]}\n".to_owned(),
            "the response is exactly one of outcomes and error",
        ),
        (
            "{\"outcomes\":3}\n".to_owned(),
            "the response is exactly one of outcomes and error",
        ),
        (
            "{\"outcomes\":[]}\n".to_owned(),
            "the service answered another number of outcomes than sets",
        ),
        (String::new(), "the service closed the stream"),
        (
            format!("{{\"outcomes\":[{one}]}}"),
            "the service closed the stream mid line",
        ),
    ];
    for (response, words) in cases {
        let mut c = client(response.as_bytes(), 1 << 20);
        assert_eq!(
            ask(&mut c, &sets),
            Err(LegalityError::Service(words.to_owned())),
            "{response}"
        );
    }
    let mut c = client(
        b"{\"error\":\"the pin is not the service's pin\"}\n",
        1 << 20,
    );
    assert_eq!(
        ask(&mut c, &sets),
        Err(LegalityError::Service(
            "the service refused the batch: the pin is not the service's pin".to_owned()
        ))
    );
    // The service's words are cut at 200 characters and a non-text error has none.
    let long = format!("{{\"error\":\"{}\"}}\n", "x".repeat(300));
    let Err(LegalityError::Service(words)) = ask(&mut client(long.as_bytes(), 1 << 20), &sets)
    else {
        panic!()
    };
    assert_eq!(words.len(), "the service refused the batch: ".len() + 200);
    assert_eq!(
        ask(&mut client(b"{\"error\":3}\n", 1 << 20), &sets),
        Err(LegalityError::Service(
            "the service refused the batch: ".to_owned()
        ))
    );
    // An outcome inside the answer is read as strictly as a stored one.
    let bad = b"{\"outcomes\":[{\"verdict\":\"legal\"}]}\n";
    assert!(matches!(
        ask(&mut client(bad, 1 << 20), &sets),
        Err(LegalityError::Outcome(_))
    ));
}

#[test]
fn a_response_line_past_the_bound_is_a_capacity_refusal() {
    let line = format!("{{\"outcomes\":[],\"pad\":\"{}\"}}\n", "x".repeat(100));
    let mut c = client(line.as_bytes(), 50);
    assert_eq!(
        ask(&mut c, &[]),
        Err(LegalityError::Capacity("response line"))
    );
    // Exactly at the bound is read (the newline is not counted).
    let exact = "{\"outcomes\":[]}";
    let mut c = client(format!("{exact}\n").as_bytes(), exact.len());
    assert_eq!(ask(&mut c, &[]), Ok(vec![]));
}

struct FailingWriter;
impl Write for FailingWriter {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        Err(io::Error::new(io::ErrorKind::BrokenPipe, "x"))
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct FailingReader;
impl Read for FailingReader {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
        Err(io::Error::new(io::ErrorKind::TimedOut, "x"))
    }
}
impl BufRead for FailingReader {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        Err(io::Error::new(io::ErrorKind::TimedOut, "x"))
    }
    fn consume(&mut self, _: usize) {}
}

#[test]
fn a_failing_pipe_is_an_io_error() {
    let mut c = StreamClient::new(
        Cursor::new(Vec::new()),
        FailingWriter,
        Limits::default(),
        100,
    );
    assert_eq!(
        c.resolve(FORMAT, COMMIT, &[]),
        Err(LegalityError::Io("broken pipe".to_owned()))
    );
    let mut c = StreamClient::new(FailingReader, Vec::new(), Limits::default(), 100);
    assert_eq!(
        c.resolve(FORMAT, COMMIT, &[]),
        Err(LegalityError::Io("timed out".to_owned()))
    );
}

#[test]
fn a_process_client_speaks_to_a_child_and_a_dead_child_is_an_error() {
    let cwd = scratch("proc");
    let script = cwd.join("svc.sh");
    fs::write(
        &script,
        "while IFS= read -r line; do printf '%s\\n' '{\"outcomes\":[]}'; done\n",
    )
    .unwrap();
    let mut p = ProcessClient::spawn(
        "sh",
        &[script.to_string_lossy().into_owned()],
        &cwd,
        Limits::default(),
    )
    .unwrap();
    assert_eq!(p.resolve(FORMAT, COMMIT, &[]), Ok(vec![]));
    assert_eq!(p.resolve(FORMAT, COMMIT, &[]), Ok(vec![]));
    drop(p);
    let mut dead = ProcessClient::spawn(
        "sh",
        &["-c".to_owned(), "exit 0".to_owned()],
        &cwd,
        Limits::default(),
    )
    .unwrap();
    assert!(dead.resolve(FORMAT, COMMIT, &[]).is_err());
    assert!(matches!(
        ProcessClient::spawn(
            "/nonexistent/legality-service",
            &[],
            &cwd,
            Limits::default()
        ),
        Err(LegalityError::Io(_))
    ));
}

#[test]
fn errors_display_their_class() {
    for (error, start) in [
        (LegalityError::Key("x".to_owned()), "legality: bad key"),
        (LegalityError::Outcome("x"), "legality: bad outcome"),
        (LegalityError::Capacity("x"), "legality: capacity overflow"),
        (LegalityError::Service("x".to_owned()), "legality: service"),
        (LegalityError::Store("x"), "legality: store"),
        (LegalityError::Io("x".to_owned()), "legality: io"),
        (
            LegalityError::Poisoned,
            "legality: store: an earlier write failed",
        ),
    ] {
        assert!(error.to_string().starts_with(start), "{error}");
    }
}

// The command line.

fn run_cli(args: &[&str], cwd: &Path) -> (u8, String, String) {
    let args: Vec<String> = args.iter().map(|s| (*s).to_owned()).collect();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let code = cache_cli::run(&args, cwd, &mut out, &mut err);
    (
        code,
        String::from_utf8(out).unwrap(),
        String::from_utf8(err).unwrap(),
    )
}

#[test]
fn prewarm_asks_the_service_once_and_verify_reads_the_file_back() {
    let dir = scratch("cli");
    let root = dir.join("root");
    fs::create_dir_all(&root).unwrap();
    let answer = json!({"outcomes": [outcome_of(&set(50, "a")).to_value()]});
    fs::write(
        dir.join("svc.sh"),
        format!("while IFS= read -r line; do printf '%s\\n' '{answer}'; done\n"),
    )
    .unwrap();
    let sets = dir.join("sets.json");
    let doc = json!({"data_class": "synthetic", "format_id": FORMAT, "showdown_commit": COMMIT, "sets": [set(50, "a")]});
    fs::write(&sets, doc.to_string()).unwrap();
    let service = format!("sh {}", dir.join("svc.sh").display());
    let args = [
        "prewarm",
        "--root",
        root.to_str().unwrap(),
        "--sets",
        sets.to_str().unwrap(),
        "--vocabulary-hash",
        VOCAB,
        "--service",
        service.as_str(),
    ];
    let (code, out, err) = run_cli(&args, &dir);
    assert_eq!((code, err.as_str()), (0, ""), "{err}");
    let line: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(
        (line["entries"].as_u64(), line["service_calls"].as_u64()),
        (Some(1), Some(1))
    );
    // A second prewarm finds it held and asks nothing.
    let (code, out, _) = run_cli(&args, &dir);
    let line: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(
        (
            code,
            line["service_calls"].as_u64(),
            line["detail"]["held_before"].as_u64()
        ),
        (0, Some(0), Some(1))
    );
    let (code, out, _) = run_cli(
        &[
            "verify",
            "--root",
            root.to_str().unwrap(),
            "--format",
            FORMAT,
            "--commit",
            COMMIT,
            "--vocabulary-hash",
            VOCAB,
        ],
        &dir,
    );
    assert_eq!(code, 0);
    assert_eq!(
        serde_json::from_str::<Value>(out.trim()).unwrap()["entries"],
        1
    );
    // A broken file is a refusal (1), not a usage error.
    let file = file_of(&root);
    let text = fs::read_to_string(&file).unwrap();
    fs::write(&file, text.trim_end()).unwrap();
    let (code, _, err) = run_cli(
        &[
            "verify",
            "--root",
            root.to_str().unwrap(),
            "--format",
            FORMAT,
            "--commit",
            COMMIT,
            "--vocabulary-hash",
            VOCAB,
        ],
        &dir,
    );
    assert_eq!(code, 1);
    assert!(err.contains("legality: store"));
}

#[test]
fn the_command_line_refuses_misuse_with_the_usage_line() {
    let dir = scratch("cli-usage");
    let sets = dir.join("sets.json");
    let write_sets = |value: Value| fs::write(&sets, value.to_string()).unwrap();
    let r = dir.to_str().unwrap();
    for args in [
        vec![],
        vec!["bogus"],
        vec!["prewarm"],
        vec!["prewarm", "--root"],
        vec!["prewarm", "--nope", "x"],
        vec!["prewarm", "--root", r, "--root", r],
        vec!["verify", "--root", r],
    ] {
        let (code, _, err) = run_cli(&args, &dir);
        assert_eq!(code, 2, "{args:?}");
        assert!(err.contains("usage:"));
    }
    let s = sets.to_str().unwrap().to_owned();
    let with_service = |sets_path: &str, service: &str| -> u8 {
        run_cli(
            &[
                "prewarm",
                "--root",
                r,
                "--sets",
                sets_path,
                "--vocabulary-hash",
                VOCAB,
                "--service",
                service,
            ],
            &dir,
        )
        .0
    };
    assert_eq!(with_service("/nonexistent/sets.json", "sh"), 2);
    fs::write(&sets, "not json").unwrap();
    assert_eq!(with_service(&s, "sh"), 2);
    write_sets(json!({"format_id": FORMAT}));
    assert_eq!(with_service(&s, "sh"), 2);
    write_sets(
        json!({"data_class": "synthetic", "format_id": 1, "showdown_commit": COMMIT, "sets": []}),
    );
    assert_eq!(with_service(&s, "sh"), 2);
    write_sets(
        json!({"data_class": "synthetic", "format_id": FORMAT, "showdown_commit": 1, "sets": []}),
    );
    assert_eq!(with_service(&s, "sh"), 2);
    write_sets(
        json!({"data_class": "synthetic", "format_id": FORMAT, "showdown_commit": COMMIT, "sets": 1}),
    );
    assert_eq!(with_service(&s, "sh"), 2);
    write_sets(
        json!({"data_class": "synthetic", "format_id": FORMAT, "showdown_commit": COMMIT, "sets": []}),
    );
    assert_eq!(with_service(&s, " "), 2);
    // A malformed pin reaches the cache: a refusal (1). So does a service that cannot start (an Io refusal).
    write_sets(
        json!({"data_class": "synthetic", "format_id": FORMAT, "showdown_commit": "abc", "sets": []}),
    );
    assert_eq!(with_service(&s, "sh"), 1);
    write_sets(
        json!({"data_class": "synthetic", "format_id": FORMAT, "showdown_commit": COMMIT, "sets": [set(50, "a")]}),
    );
    assert_eq!(with_service(&s, "/nonexistent/service"), 1);
}

#[test]
fn the_binary_runs_the_command_line_from_areneon_root() {
    let dir = scratch("bin");
    let run = |args: &[&str]| {
        std::process::Command::new(env!("CARGO_BIN_EXE_legality-cache"))
            .args(args)
            .env("ARENEON_ROOT", &dir)
            .output()
            .unwrap()
    };
    let none = run(&[]);
    assert_eq!(none.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&none.stderr).contains("usage:"));
    let root = dir.to_str().unwrap();
    let args = [
        "verify",
        "--root",
        root,
        "--format",
        FORMAT,
        "--commit",
        COMMIT,
        "--vocabulary-hash",
        VOCAB,
    ];
    // The first verify creates an empty cache file, the second reads it back.
    for _ in 0..2 {
        let out = run(&args);
        assert_eq!(out.status.code(), Some(0));
        assert!(String::from_utf8_lossy(&out.stdout).contains("\"entries\":0"));
    }
}
