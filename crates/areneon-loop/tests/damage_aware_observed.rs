//! The native `damage-aware@v3` seat with its REAL view, assumer and reader against the TypeScript actor (ADR-032 L4b-2b, #1588).
//!
//! `fixtures/loop/<format>/damage-aware-v3/games.json` (`packages/showdown-bridge/test/support/damage-aware-games-cli.ts`) holds seeded battles
//! played by the TypeScript `damage-aware@v3` actor: each seat's validated channel, its own team, every request's legal set, the
//! actor's choice and counts, the validator's verdict of every set the actor asked about and every probe answer. Here the native
//! seat reads the same channel through the observation reader, builds the foes through the assumed-set machine over the legality
//! cache and asks the probe; choices and counts must equal the TypeScript actor's at every request. The probe answers are the
//! recorded ones (the pinned probe is not run here), so what is under test is the reading of the channel and the building of
//! the queries: a query that differs by one byte finds no answer.
//!
//! Invariance: two battles of a pair differ only in the opponent's unrevealed fields; at every request whose channel prefix is
//! equal the native seat asks the same queries and makes the same choice. The negative control feeds the assumer one real
//! opponent item and requires the queries to change.

use std::cell::{Cell, RefCell};
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use areneon_loop::native_port::{
    AssumeFail, Assumed, Assumer, Probe, ProbeAnswer, ProbeFailure, ProbeQuery, ProbeResult,
};
use areneon_loop::observed::{DamageAwareSeat, Legality, SeatTables};
use areneon_loop::seat_log::SeatChannel;
use areneon_loop::wire::{probe_result, query_key};
use areneon_observe::cache::{Key, LegalityCache, LegalityError, Limits, Outcome, Source, Verdict};
use areneon_observe::player_view::Regime;
use areneon_observe_core::player_view::Seat;
use serde_json::Value;

/// Runs a test body on a thread with a stack of its own: the observation tables are large fixed-capacity values.
fn on_a_worker(body: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(body)
        .expect("a worker thread")
        .join()
        .expect("the test body passed");
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A file of the active format's `damage-aware-v3` golden record, under `fixtures/loop/<format>/`.
fn loop_fixture(name: &str) -> PathBuf {
    root().join(format!(
        "fixtures/loop/{}/damage-aware-v3/{name}",
        areneon_loop::active::format_id().unwrap()
    ))
}

fn load() -> Value {
    read("games.json")
}

fn read(name: &str) -> Value {
    let path = loop_fixture(name);
    serde_json::from_slice(&fs::read(path).expect("the games fixture")).expect("valid JSON")
}

fn text(value: &Value) -> String {
    value.as_str().expect("a string").to_string()
}

fn list(value: &Value) -> &Vec<Value> {
    value.as_array().expect("an array")
}

fn uint(value: &Value) -> u64 {
    value.as_u64().expect("an unsigned integer")
}

/// Answers each query with its recorded answer and remembers what was asked, in order.
struct Recorded<'f> {
    answers: &'f serde_json::Map<String, Value>,
    /// Answers a query the record never met with "unsupported" (the negative control's leaked pastes are such queries).
    permissive: bool,
    asked: RefCell<Vec<String>>,
}

impl Probe for &Recorded<'_> {
    fn ask(&mut self, query: &ProbeQuery) -> Result<ProbeResult, ProbeFailure> {
        let key = query_key(query).expect("a canonical query");
        self.asked.borrow_mut().push(key.clone());
        match self.answers.get(&key) {
            Some(answer) => probe_result(answer),
            None if self.permissive => Ok(match query {
                ProbeQuery::Stats { .. } => ProbeResult::Computed(ProbeAnswer::Stats { hp: 200 }),
                _ => ProbeResult::Unsupported,
            }),
            None => Err(ProbeFailure::Defect(
                "the recorded actor never asked this query".to_string(),
            )),
        }
    }
}

/// Answers the validator's verdicts from the recorded ones.
struct Verdicts<'f> {
    outcomes: &'f serde_json::Map<String, Value>,
}

impl Source for Verdicts<'_> {
    fn resolve(
        &mut self,
        format_id: &str,
        commit: &str,
        sets: &[Value],
    ) -> Result<Vec<Outcome>, LegalityError> {
        sets.iter()
            .map(|set| {
                let key = Key::of(format_id, commit, set)?.hex();
                let recorded = self.outcomes.get(&key).ok_or_else(|| {
                    LegalityError::Service(format!("no recorded verdict for set {key}"))
                })?;
                Ok(Outcome {
                    verdict: if recorded["verdict"] == "legal" {
                        Verdict::Legal
                    } else {
                        Verdict::Refused
                    },
                    problems: list(&recorded["problems"]).iter().map(text).collect(),
                    paste: recorded["paste"].as_str().map(ToString::to_string),
                    round_trip_ok: recorded["round_trip_ok"].as_bool().expect("round trip"),
                })
            })
            .collect()
    }
}

/// An assumer that reads the real opponent: every assumed paste gets the real item of the opponent's first set that holds one.
struct Leaking<A> {
    inner: A,
    items: Vec<String>,
    injected: Rc<Cell<usize>>,
}

fn items_of(opponent: &Value) -> Vec<String> {
    list(opponent)
        .iter()
        .filter_map(|set| set["item"].as_str())
        .filter(|item| !item.is_empty())
        .map(ToString::to_string)
        .collect()
}

impl<A: Assumer> Assumer for Leaking<A> {
    fn assume(&mut self, roster: usize, ruled_out: &[String]) -> Result<Assumed, AssumeFail> {
        let mut assumed = self.inner.assume(roster, ruled_out)?;
        if let Some(item) = self.items.get(roster % self.items.len().max(1)) {
            self.injected.set(self.injected.get() + 1);
            let (head, rest) = assumed
                .paste
                .split_once('\n')
                .unwrap_or((&assumed.paste, ""));
            let name = head.split(" @ ").next().unwrap_or(head).trim_end();
            assumed.paste = format!("{name} @ {item}  \n{rest}");
        }
        Ok(assumed)
    }
}

struct Played {
    chosen: Vec<String>,
    counts: Vec<Value>,
    asked: Vec<Vec<String>>,
    channel_lens: Vec<usize>,
    lines: Vec<String>,
    injected: usize,
}

fn counts_json(counts: &areneon_loop::damage_aware::Counts) -> Value {
    serde_json::json!({
        "decisions": counts.decisions,
        "preview_decisions": counts.preview_decisions,
        "scored_decisions": counts.scored_decisions,
        "queries": counts.queries,
        "probe_runs": counts.probe_runs,
        "unsupported_queries": counts.unsupported_queries,
        "reader_fallbacks": counts.reader_fallbacks,
        "assumed_set_fallbacks": counts.assumed_set_fallbacks,
        "epsilon_plays": counts.epsilon_plays,
        "probe_refusals": counts.probe_refusals,
    })
}

/// Play one recorded game with the native seat. `team` is the own team; `leak` hands the assumer's output the real opponent's items.
fn play(
    fixture: &Value,
    tables: &SeatTables,
    game: &Value,
    team: &Value,
    leak: Option<&Value>,
) -> Result<Played, String> {
    let injected = Rc::new(Cell::new(0));
    let seat = if game["seat"] == "p1" {
        Seat::P1
    } else {
        Seat::P2
    };
    let mut channel = Box::new(SeatChannel::open(seat, Regime::Closed));
    for line in list(&game["channel"]) {
        channel
            .push(line.as_str().expect("a line"))
            .map_err(|e| e.to_string())?;
    }
    let recorded = Recorded {
        answers: fixture["probe"].as_object().expect("probe answers"),
        permissive: leak.is_some(),
        asked: RefCell::new(Vec::new()),
    };
    let mut source = Verdicts {
        outcomes: fixture["legality"].as_object().expect("verdicts"),
    };
    let mut cache = LegalityCache::in_memory(
        &text(&fixture["format_id"]),
        &text(&fixture["engine_commit"]),
        Limits::default(),
    )
    .map_err(|e| e.to_string())?;
    let mut native = DamageAwareSeat::new(tables, seat, list(team).clone(), &recorded)
        .map_err(|e| e.to_string())?;
    let mut out = Played {
        chosen: Vec::new(),
        counts: Vec::new(),
        asked: Vec::new(),
        channel_lens: Vec::new(),
        lines: channel.lines().to_vec(),
        injected: 0,
    };
    for record in list(&game["decisions"]) {
        let choices: Vec<String> = list(&record["choices"]).iter().map(text).collect();
        let pending: Vec<String> = list(&record["pending"]).iter().map(text).collect();
        let upto = usize::try_from(uint(&record["channel_len"])).expect("a length");
        let before = recorded.asked.borrow().len();
        let chosen = match leak {
            None => native
                .decide(&channel, upto, &choices, &pending, &mut cache, &mut source)
                .map_err(|e| e.to_string())?,
            Some(opponent) => {
                let observation = native.observe(&channel, upto).map_err(|e| e.to_string())?;
                let legality = RefCell::new(Legality {
                    cache: &mut cache,
                    source: &mut source,
                });
                native
                    .decide_with(&observation, &choices, &pending, &legality, |assumer| {
                        Box::new(Leaking {
                            inner: assumer,
                            items: items_of(opponent),
                            injected: Rc::clone(&injected),
                        })
                    })
                    .map_err(|e| e.to_string())?
            }
        };
        out.chosen.push(chosen);
        out.counts.push(counts_json(native.counts()));
        out.asked.push(recorded.asked.borrow()[before..].to_vec());
        out.channel_lens.push(upto);
    }
    out.injected = injected.get();
    Ok(out)
}

#[test]
fn native_seat_reproduces_every_choice_and_count_of_the_typescript_actor() {
    on_a_worker(|| {
        // the second is one game whose first terrain another one replaced: both readers keep it; the third has a cosmetic form on
        // both sides, which the engine data has no row for
        let fixtures = [
            load(),
            read("replaced-terrain.json"),
            read("cosmetic-forms.json"),
        ];
        let tables = SeatTables::shared(&root()).expect("the seat tables");
        let mut decisions = 0;
        let mut scored = 0;
        for (fixture, game) in fixtures.iter().flat_map(|fixture| {
            list(&fixture["games"])
                .iter()
                .map(move |game| (fixture, game))
        }) {
            let at = format!("{}/{}", text(&game["corpus"]), text(&game["battle"]));
            let played = play(fixture, tables, game, &game["team"], None)
                .unwrap_or_else(|e| panic!("{at}: {e}"));
            for (i, record) in list(&game["decisions"]).iter().enumerate() {
                decisions += 1;
                let seq = uint(&record["request_seq"]);
                assert_eq!(
                    played.chosen[i],
                    text(&record["choice"]),
                    "{at} request {seq}"
                );
                assert_eq!(played.counts[i], record["counts"], "{at} request {seq}");
                let keys: Vec<String> = list(&record["probe_keys"]).iter().map(text).collect();
                assert_eq!(
                    played.asked[i], keys,
                    "{at} request {seq}: the probe queries asked"
                );
            }
            scored += uint(&game["counts"]["scored_decisions"]);
        }
        assert!(
            decisions == 219 && scored == 176,
            "{decisions} decisions, {scored} scored"
        );
    });
}

fn shared_prefix(one: &Played, at: usize, two: &Played, to: usize) -> bool {
    let (len, other) = (one.channel_lens[at], two.channel_lens[to]);
    len == other && one.lines[..len] == two.lines[..other]
}

fn pairs(fixture: &Value) -> Vec<(&Value, &Value)> {
    let games = list(&fixture["games"]);
    let mut out = Vec::new();
    for (at, first) in games.iter().enumerate() {
        if first["pair"].is_null() {
            continue;
        }
        for second in &games[at + 1..] {
            if first["pair"] == second["pair"] && first["seat"] == second["seat"] {
                out.push((first, second));
            }
        }
    }
    out
}

#[test]
fn opponents_that_differ_only_in_unrevealed_fields_change_nothing() {
    on_a_worker(|| {
        let fixture = load();
        let tables = SeatTables::shared(&root()).expect("the seat tables");
        let mut compared = 0;
        for (first, second) in pairs(&fixture) {
            let one = play(&fixture, tables, first, &first["team"], None).expect("game one");
            let two = play(&fixture, tables, second, &second["team"], None).expect("game two");
            for at in 0..one.chosen.len() {
                for to in 0..two.chosen.len() {
                    if shared_prefix(&one, at, &two, to) {
                        compared += 1;
                        assert_eq!(one.chosen[at], two.chosen[to]);
                        assert_eq!(one.asked[at], two.asked[to]);
                        assert_eq!(one.counts[at], two.counts[to]);
                    }
                }
            }
        }
        // measured on the committed record (three pairs): the equal-channel requests are the preview, the opening and the lines
        // before the first unrevealed difference shows. A different number means the record or the reader changed.
        assert_eq!(
            compared, 11,
            "{compared} equal-channel requests compared (eleven measured)"
        );
    });
}

#[test]
fn an_assumer_that_reads_the_real_opponent_asks_other_questions() {
    on_a_worker(|| {
        let fixture = load();
        let tables = SeatTables::shared(&root()).expect("the seat tables");
        let mut differs = 0;
        let mut injected = 0;
        for (game, _) in pairs(&fixture) {
            let honest = play(&fixture, tables, game, &game["team"], None).expect("honest");
            // the leaked pastes are queries the record never met: the probe answers them "unsupported", so the game goes on
            // and only the queries differ
            let leaked = play(
                &fixture,
                tables,
                game,
                &game["team"],
                Some(&game["opponent_team"]),
            )
            .expect("a leaking game is played to its end");
            injected += leaked.injected;
            if leaked.asked != honest.asked {
                differs += 1;
            }
        }
        assert!(injected > 0, "no real item was injected");
        assert!(differs > 0, "a leaking assumer was not noticed");
    });
}

#[test]
fn a_seat_needs_no_big_stack() {
    // the default stack of a worker thread is 2 MB: a whole game, reader and machine included, is played on one
    std::thread::Builder::new()
        .stack_size(2 << 20)
        .spawn(|| {
            let fixture = load();
            let tables = SeatTables::shared(&root()).expect("the seat tables");
            let game = &list(&fixture["games"])[0];
            let played = play(&fixture, tables, game, &game["team"], None).expect("a game");
            assert_eq!(played.chosen.len(), list(&game["decisions"]).len());
        })
        .expect("a thread")
        .join()
        .expect("no stack overflow, no failure");
}

/// What the seat's worker-stack spawns cost next to a decision (#1588 review of #557): the reader is built once per seat and the
/// assumed-set machine once per opposing Pokemon asked about, each on a thread with a 32 MB stack (`on_big_stack`). The bound is
/// loose on purpose (a shared CI machine); the figures are printed, and the finding is on the ticket.
#[test]
fn the_big_stack_spawns_are_cheap_next_to_a_decision() {
    on_a_worker(|| {
        let spawn = || {
            let started = std::time::Instant::now();
            std::thread::scope(|scope| {
                std::thread::Builder::new()
                    .stack_size(32 << 20)
                    .spawn_scoped(scope, || 0_u8)
                    .expect("a thread")
                    .join()
                    .expect("joined");
            });
            started.elapsed()
        };
        let spawns: Vec<_> = (0..200).map(|_| spawn()).collect();
        let per_spawn = spawns.iter().sum::<std::time::Duration>() / 200;
        let fixture = load();
        let tables = SeatTables::shared(&root()).expect("the seat tables");
        let started = std::time::Instant::now();
        let mut decisions = 0_u32;
        for game in list(&fixture["games"]).iter().take(6) {
            let played = play(&fixture, tables, game, &game["team"], None).expect("a game");
            decisions += u32::try_from(played.chosen.len()).expect("a count");
        }
        let per_decision = started.elapsed() / decisions;
        eprintln!(
            "big-stack spawn {per_spawn:?}; decision {per_decision:?} ({decisions} decisions)"
        );
        assert!(
            per_spawn < per_decision * 2,
            "a spawn costs {per_spawn:?} against a decision's {per_decision:?}"
        );
    });
}
