//! `wave-request/1`: the one JSON line the generation's wave backend writes on stdin, checked field by field.
//!
//! The rules and their words are those of `parse_request` in `ml/areneon_ml/native_play/wave_host.py`: a refusal
//! states the rule, never a value of the request. The request carries what the worker plays (teams, seats,
//! sampling, the environment path) and nothing else.

use std::collections::BTreeSet;
use std::fmt;

use serde_json::{Map, Value};

pub const REQUEST_FORMAT: &str = "wave-request/1";
pub const SEAT_POLICY: u8 = 0;
pub const SEAT_ACTOR_RULE: u8 = 1;
pub const SEAT_RANDOM_LEGAL: u8 = 2;
pub const SEAT_DAMAGE_AWARE: u8 = 3;
const MAX_TEMPERATURE_PPM: u64 = 1_000_000;
const MAX_TRUNCATION_PPM: u64 = 999_999;
/// What a request without `max_turns` plays: the limit of requests written before the field
/// (`WAVE_DEFAULT_MAX_TURNS` in `packages/team-dataset/src/native-wave-request.ts`, `DEFAULT_MAX_TURNS` in
/// `ml/areneon_ml/native_play/wave_host.py`).
pub const DEFAULT_MAX_TURNS: u32 = 100;

/// The request is not a `wave-request/1` this worker serves; the message states the rule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestError(pub String);

impl fmt::Display for RequestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for RequestError {}

fn refuse<T>(rule: &str) -> Result<T, RequestError> {
    Err(RequestError(rule.to_owned()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sampling {
    pub argmax: bool,
    pub temperature_ppm: u32,
    pub truncation_min_ppm: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Team {
    pub index: u64,
    pub hash: String,
    pub packed: String,
    pub sets: Vec<Value>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub game: u32,
    pub seed: String,
    pub teams: [u64; 2],
    pub seats: [u8; 2],
    pub baseline_seed: u32,
    /// The entry names the open-sheet regime (`"regime": "open"`); an entry without the field is closed, as every request was before it.
    pub open: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct WaveRequest {
    pub generation: u64,
    pub attempt: u32,
    pub ledger_hash: String,
    pub policy_id: String,
    pub threads: usize,
    pub sampling: Sampling,
    pub inference_env_path: String,
    pub max_turns: u32,
    pub teams: Vec<Team>,
    pub entries: Vec<Entry>,
}

impl WaveRequest {
    /// The attempt's `rescore-priors/<attempt>/` directory beside `inference-env.json` (`priorsDir` of `native-rescore-priors.ts`, and
    /// the Python host's own path), where the host leaves the probabilities its policy played with for the re-score.
    #[must_use]
    pub fn priors_dir(&self) -> String {
        std::path::Path::new(&self.inference_env_path)
            .parent()
            .unwrap_or_else(|| std::path::Path::new(""))
            .join("rescore-priors")
            .join(self.attempt.to_string())
            .to_string_lossy()
            .into_owned()
    }
}

fn count(value: &Value) -> Option<u64> {
    value.as_u64()
}

fn text(value: &Value) -> Option<&str> {
    value.as_str().filter(|s| !s.is_empty())
}

/// The value as an object with exactly `keys`.
fn closed<'v>(
    what: &str,
    value: &'v Value,
    keys: &[&str],
) -> Result<&'v Map<String, Value>, RequestError> {
    let Value::Object(map) = value else {
        return Err(RequestError(format!("{what} is an object")));
    };
    let want: BTreeSet<&str> = keys.iter().copied().collect();
    let have: BTreeSet<&str> = map.keys().map(String::as_str).collect();
    if want != have {
        return Err(RequestError(format!(
            "{what} has exactly the fields {}",
            keys.join(", ")
        )));
    }
    Ok(map)
}

fn field<'v>(map: &'v Map<String, Value>, key: &str) -> &'v Value {
    // `closed` checked that every key is there
    map.get(key).unwrap_or(&Value::Null)
}

fn sampling(value: &Value) -> Result<Sampling, RequestError> {
    let found = closed(
        "the sampling",
        value,
        &["mode", "temperature_ppm", "truncation_min_ppm"],
    )?;
    let rule = "the sampling is a mode, a temperature_ppm of 1 to 1000000 \
                and a truncation_min_ppm of 0 to 999999";
    let mode = field(found, "mode").as_str();
    let (Some(temperature), Some(truncation)) = (
        count(field(found, "temperature_ppm")),
        count(field(found, "truncation_min_ppm")),
    ) else {
        return refuse(rule);
    };
    if !matches!(mode, Some("sample" | "argmax"))
        || !(1..=MAX_TEMPERATURE_PPM).contains(&temperature)
        || truncation > MAX_TRUNCATION_PPM
    {
        return refuse(rule);
    }
    let argmax = mode == Some("argmax");
    if argmax && (temperature != MAX_TEMPERATURE_PPM || truncation != 0) {
        return refuse("the sampling in argmax mode has no temperature or truncation");
    }
    // both are at most 10^6, so they fit
    Ok(Sampling {
        argmax,
        temperature_ppm: u32::try_from(temperature).unwrap_or(u32::MAX),
        truncation_min_ppm: u32::try_from(truncation).unwrap_or(u32::MAX),
    })
}

fn team(value: &Value) -> Result<Team, RequestError> {
    let found = closed("a team", value, &["index", "hash", "packed", "sets"])?;
    let sets = match field(found, "sets") {
        Value::Array(sets) if !sets.is_empty() && sets.iter().all(Value::is_object) => sets,
        _ => return refuse("a team has an index, a hash, its packed form and its sets"),
    };
    match (
        count(field(found, "index")),
        text(field(found, "hash")),
        text(field(found, "packed")),
    ) {
        (Some(index), Some(hash), Some(packed)) => Ok(Team {
            index,
            hash: hash.to_owned(),
            packed: packed.to_owned(),
            sets: sets.clone(),
        }),
        _ => refuse("a team has an index, a hash, its packed form and its sets"),
    }
}

fn entry(value: &Value, held: &BTreeSet<u64>) -> Result<Entry, RequestError> {
    let mut keys = vec!["game", "seed", "teams", "seats", "baseline_seed"];
    // optional: absent, the entry is what it was before the field
    if value.as_object().is_some_and(|o| o.contains_key("regime")) {
        keys.push("regime");
    }
    let found = closed("an entry", value, &keys)?;
    let open = match found.get("regime") {
        None => false,
        Some(regime) if regime.as_str() == Some("open") => true,
        Some(_) => return refuse("an entry's regime is open (a closed entry names none)"),
    };
    let (Some(game), Some(seed), Some(baseline)) = (
        count(field(found, "game")).and_then(|n| u32::try_from(n).ok()),
        text(field(found, "seed")),
        count(field(found, "baseline_seed")).and_then(|n| u32::try_from(n).ok()),
    ) else {
        return refuse("an entry has a game, a seed and a 32-bit baseline_seed");
    };
    let teams = closed("an entry's teams", field(found, "teams"), &["p1", "p2"])?;
    let seats = closed("an entry's seats", field(found, "seats"), &["p1", "p2"])?;
    let team_of = |seat: &str| count(field(teams, seat)).filter(|t| held.contains(t));
    let (Some(p1), Some(p2)) = (team_of("p1"), team_of("p2")) else {
        return refuse("an entry names a team the request does not carry");
    };
    let seat_of = |seat: &str| {
        count(field(seats, seat))
            .and_then(|n| u8::try_from(n).ok())
            .filter(|n| *n <= SEAT_DAMAGE_AWARE)
    };
    let (Some(s1), Some(s2)) = (seat_of("p1"), seat_of("p2")) else {
        return refuse(
            "a seat code is 0 (policy), 1 (actor-rule), 2 (random-legal) or 3 (damage-aware)",
        );
    };
    Ok(Entry {
        game,
        seed: seed.to_owned(),
        teams: [p1, p2],
        seats: [s1, s2],
        baseline_seed: baseline,
        open,
    })
}

/// The checked request of one stdin line.
///
/// # Errors
/// A [`RequestError`] naming the rule the line breaks.
pub fn parse_request(line: &str) -> Result<WaveRequest, RequestError> {
    let Ok(value) = serde_json::from_str::<Value>(line) else {
        return refuse("the wave request is one JSON object on one line");
    };
    if value
        .as_object()
        .is_some_and(|o| o.get("request_format").and_then(Value::as_str) != Some(REQUEST_FORMAT))
    {
        return Err(RequestError(format!(
            "the request_format of a wave request is {REQUEST_FORMAT}"
        )));
    }
    let mut keys = vec![
        "request_format",
        "generation",
        "attempt",
        "ledger_hash",
        "policy_id",
        "threads",
        "sampling",
        "inference_env_path",
        "teams",
        "entries",
    ];
    // optional: absent, the request is what it was before the field
    if value
        .as_object()
        .is_some_and(|o| o.contains_key("max_turns"))
    {
        keys.push("max_turns");
    }
    let found = closed("a wave request", &value, &keys)?;
    let (Some(generation), Some(attempt)) = (
        count(field(found, "generation")),
        count(field(found, "attempt")).and_then(|n| u32::try_from(n).ok()),
    ) else {
        return refuse("the generation and the attempt are whole numbers");
    };
    let (Some(ledger_hash), Some(policy_id), Some(env_path)) = (
        text(field(found, "ledger_hash")),
        text(field(found, "policy_id")),
        text(field(found, "inference_env_path")),
    ) else {
        return refuse("the ledger_hash, the policy_id and the inference_env_path are text");
    };
    let Some(threads) = count(field(found, "threads"))
        .filter(|n| *n >= 1)
        .and_then(|n| usize::try_from(n).ok())
    else {
        return refuse("the threads are a whole number of at least 1");
    };
    let max_turns = match found.get("max_turns") {
        None => Some(DEFAULT_MAX_TURNS),
        Some(raw) => count(raw)
            .filter(|n| *n >= 1)
            .and_then(|n| u32::try_from(n).ok()),
    };
    let Some(max_turns) = max_turns else {
        return refuse("the max_turns are a 32-bit whole number of at least 1");
    };
    let (Value::Array(raw_teams), Value::Array(raw_entries)) =
        (field(found, "teams"), field(found, "entries"))
    else {
        return refuse("a wave request carries its teams and its entries as lists");
    };
    let teams = raw_teams.iter().map(team).collect::<Result<Vec<_>, _>>()?;
    if teams.windows(2).any(|w| w[1].index <= w[0].index) {
        return refuse("the teams are sorted by index and unique");
    }
    let held: BTreeSet<u64> = teams.iter().map(|t| t.index).collect();
    let entries = raw_entries
        .iter()
        .map(|e| entry(e, &held))
        .collect::<Result<Vec<_>, _>>()?;
    if entries
        .iter()
        .map(|e| e.game)
        .collect::<BTreeSet<_>>()
        .len()
        != entries.len()
    {
        return refuse("the entries name each game once");
    }
    let used: BTreeSet<u64> = entries.iter().flat_map(|e| e.teams).collect();
    if held != used {
        return refuse("the request carries exactly the teams its entries use");
    }
    Ok(WaveRequest {
        generation,
        attempt,
        ledger_hash: ledger_hash.to_owned(),
        policy_id: policy_id.to_owned(),
        threads,
        sampling: sampling(field(found, "sampling"))?,
        inference_env_path: env_path.to_owned(),
        max_turns,
        teams,
        entries,
    })
}

/// The test requests, shared with the sibling modules' tests.
#[cfg(test)]
pub mod tests_support {
    use serde_json::{Value, json};

    #[must_use]
    pub fn request_value() -> Value {
        json!({
            "request_format": "wave-request/1",
            "generation": 1,
            "attempt": 2,
            "ledger_hash": "ledger",
            "policy_id": "policy:test",
            "threads": 2,
            "sampling": {"mode": "argmax", "temperature_ppm": 1_000_000, "truncation_min_ppm": 0},
            "inference_env_path": "/x/inference-env.json",
            "teams": [
                {"index": 3, "hash": "h3", "packed": "p3", "sets": [{"species": "a"}]},
                {"index": 5, "hash": "h5", "packed": "p5", "sets": [{"species": "b"}]},
            ],
            "entries": [
                {"game": 0, "seed": "s0", "teams": {"p1": 3, "p2": 5}, "seats": {"p1": 0, "p2": 2}, "baseline_seed": 7},
                {"game": 1, "seed": "s1", "teams": {"p1": 5, "p2": 3}, "seats": {"p1": 1, "p2": 3}, "baseline_seed": 0},
            ],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::tests_support::request_value as request;
    use super::*;
    use serde_json::json;

    #[test]
    fn the_priors_directory_is_the_attempts_beside_the_environment_file() {
        let parsed = parse_request(&request().to_string()).unwrap();
        assert_eq!(
            parsed.priors_dir(),
            format!("/x/rescore-priors/{}", parsed.attempt)
        );
        let bare = WaveRequest {
            inference_env_path: "inference-env.json".to_owned(),
            ..parsed
        };
        assert!(bare.priors_dir().starts_with("rescore-priors/"));
        let rootless = WaveRequest {
            inference_env_path: String::new(),
            ..bare
        };
        assert!(rootless.priors_dir().starts_with("rescore-priors/"));
    }

    fn rule(value: &Value) -> String {
        parse_request(&value.to_string()).unwrap_err().0
    }

    #[test]
    fn a_good_request_parses() {
        let parsed = parse_request(&request().to_string()).unwrap();
        assert_eq!(parsed.attempt, 2);
        assert_eq!(
            parsed.teams.iter().map(|t| t.index).collect::<Vec<_>>(),
            [3, 5]
        );
        assert_eq!(parsed.entries[0].seats, [0, 2]);
        assert_eq!(parsed.entries[0].baseline_seed, 7);
        assert!(parsed.sampling.argmax);
        assert_eq!(parsed.threads, 2);
    }

    #[test]
    fn max_turns_is_optional_and_checked() {
        let parsed = parse_request(&request().to_string()).unwrap();
        assert_eq!(parsed.max_turns, DEFAULT_MAX_TURNS);
        assert_eq!(DEFAULT_MAX_TURNS, 100);
        let mut r = request();
        r["max_turns"] = json!(40);
        assert_eq!(parse_request(&r.to_string()).unwrap().max_turns, 40);
        r["max_turns"] = json!(4_294_967_295_u64);
        assert_eq!(parse_request(&r.to_string()).unwrap().max_turns, u32::MAX);
        for bad in [
            json!(0),
            json!(4_294_967_296_u64),
            json!(-1),
            json!(1.5),
            json!("40"),
            json!(null),
        ] {
            let mut r = request();
            r["max_turns"] = bad;
            assert!(rule(&r).contains("max_turns are a 32-bit whole number"));
        }
        let mut r = request();
        r["max_turns"] = json!(40);
        r["extra"] = json!(1);
        assert!(rule(&r).contains("exactly the fields"));
    }

    #[test]
    fn an_entry_regime_is_optional_and_open_only() {
        let parsed = parse_request(&request().to_string()).unwrap();
        assert!(parsed.entries.iter().all(|e| !e.open));
        let mut r = request();
        r["entries"][0]["regime"] = json!("open");
        let parsed = parse_request(&r.to_string()).unwrap();
        assert!(parsed.entries[0].open);
        assert!(!parsed.entries[1].open);
        for bad in [json!("closed"), json!(1), json!(null)] {
            let mut r = request();
            r["entries"][0]["regime"] = bad;
            assert!(rule(&r).contains("regime is open"));
        }
    }

    #[test]
    fn each_rule_is_stated_by_its_own_sentence() {
        assert!(
            parse_request("{")
                .unwrap_err()
                .0
                .contains("one JSON object")
        );
        assert!(parse_request("[1]").unwrap_err().0.contains("is an object"));
        let mut r = request();
        r["request_format"] = json!("wave-request/2");
        assert!(rule(&r).contains("request_format"));
        let mut r = request();
        r["extra"] = json!(1);
        assert!(rule(&r).contains("exactly the fields"));
        let mut r = request();
        r["generation"] = json!(-1);
        assert!(rule(&r).contains("whole numbers"));
        let mut r = request();
        r["policy_id"] = json!("");
        assert!(rule(&r).contains("are text"));
        let mut r = request();
        r["threads"] = json!(0);
        assert!(rule(&r).contains("at least 1"));
        let mut r = request();
        r["teams"] = json!({});
        assert!(rule(&r).contains("as lists"));
    }

    #[test]
    fn teams_and_entries_are_held_to_their_rules() {
        let mut r = request();
        r["teams"][0]["sets"] = json!([]);
        assert!(rule(&r).contains("a team has an index"));
        let mut r = request();
        r["teams"][0]["hash"] = json!("");
        assert!(rule(&r).contains("a team has an index"));
        let mut r = request();
        r["teams"][1]["index"] = json!(3);
        assert!(rule(&r).contains("sorted by index"));
        let mut r = request();
        r["entries"][0]["teams"]["p1"] = json!(9);
        assert!(rule(&r).contains("a team the request does not carry"));
        let mut r = request();
        r["entries"][0]["seats"]["p2"] = json!(4);
        assert!(rule(&r).contains("a seat code is 0"));
        let mut r = request();
        r["entries"][0]["baseline_seed"] = json!(4_294_967_296_u64);
        assert!(rule(&r).contains("32-bit baseline_seed"));
        let mut r = request();
        r["entries"][1]["game"] = json!(0);
        assert!(rule(&r).contains("each game once"));
        let mut r = request();
        r["entries"][1]["teams"] = json!({"p1": 3, "p2": 3});
        r["entries"][0]["teams"] = json!({"p1": 3, "p2": 3});
        assert!(rule(&r).contains("exactly the teams its entries use"));
        let mut r = request();
        r["entries"][0]["teams"] = json!({"p1": 3});
        assert!(rule(&r).contains("an entry's teams has exactly"));
    }

    #[test]
    fn the_sampling_is_held_to_its_rules() {
        let mut r = request();
        r["sampling"]["mode"] = json!("sample");
        r["sampling"]["temperature_ppm"] = json!(500_000);
        r["sampling"]["truncation_min_ppm"] = json!(10);
        let parsed = parse_request(&r.to_string()).unwrap();
        assert_eq!(
            parsed.sampling,
            Sampling {
                argmax: false,
                temperature_ppm: 500_000,
                truncation_min_ppm: 10
            }
        );
        for (mode, t, k) in [
            ("greedy", 1_000_000, 0),
            ("sample", 0, 0),
            ("sample", 1_000_001, 0),
            ("sample", 5, 1_000_000),
        ] {
            let mut r = request();
            r["sampling"] = json!({"mode": mode, "temperature_ppm": t, "truncation_min_ppm": k});
            assert!(
                rule(&r).contains("temperature_ppm of 1 to 1000000"),
                "{mode} {t} {k}"
            );
        }
        let mut r = request();
        r["sampling"]["temperature_ppm"] = json!("x");
        assert!(rule(&r).contains("temperature_ppm of 1 to 1000000"));
        let mut r = request();
        r["sampling"]["truncation_min_ppm"] = json!(1);
        assert!(rule(&r).contains("argmax mode has no temperature"));
    }

    #[test]
    fn a_refusal_never_carries_a_value_of_the_request() {
        let mut r = request();
        r["teams"][0]["packed"] = json!("SECRET-PASTE");
        r["teams"][0]["hash"] = json!("");
        assert!(!rule(&r).contains("SECRET-PASTE"));
    }
}
