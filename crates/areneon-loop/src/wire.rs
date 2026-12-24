//! The probe's wire form (ADR-032 step L4b-2b, #1588): a [`ProbeQuery`] as the `MechanicsQuery.query` object the pinned
//! TypeScript probe and the native probe's declared layer read, and the answer back as a [`ProbeResult`] or a failure.
//!
//! The TypeScript actor keys its probe answers by the canonical JSON of that object, so [`query_key`] is the one string both
//! sides can compare: the recorded games of `fixtures/loop/<format>/damage-aware-v3/games.json` answer by it, and a real transport sends
//! the object itself. [`WireProbe`] is the [`Probe`] over any [`Transport`]: it sends the query, reads the outcome (or the refusal
//! or limit the pinned probe raised) and maps it, deciding nothing itself. The process transports (the native probe's pipes, the
//! pinned probe's service) are implementations of [`Transport`] in the host that owns the processes.

#![allow(clippy::pedantic)]

use std::fmt;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc;
use std::time::Duration;

use areneon_observe::jcs::{JcsError, canonicalize};
use serde_json::{Value, json};

use crate::damage_aware::{CritChance, DamageAnswer, SpeedOrder};
use crate::native_port::{
    Field, Fighter, Probe, ProbeAnswer, ProbeFailure, ProbeQuery, ProbeResult, Refusal,
};

fn combatant(fighter: &Fighter) -> Value {
    let [atk, def, spa, spd, spe] = fighter.boosts;
    let mut out = json!({
        "set": fighter.paste,
        "boosts": {"atk": atk, "def": def, "spa": spa, "spd": spd, "spe": spe},
        "status": fighter.status,
        "hp": fighter.hp,
        "mega": fighter.mega,
    });
    if let Some(ability) = &fighter.ability {
        out["ability"] = json!(ability);
    }
    out
}

fn state(field: &Field) -> Value {
    let side = |flags: &[bool; 4]| {
        json!({
            "aurora_veil": flags[0],
            "light_screen": flags[1],
            "reflect": flags[2],
            "tailwind": flags[3],
        })
    };
    json!({
        "weather": field.weather,
        "terrain": field.terrain,
        "trick_room": field.trick_room,
        "sides": [side(&field.sides[0]), side(&field.sides[1])],
    })
}

fn fighter_of(value: &Value) -> Option<Fighter> {
    let boost = |name: &str| value["boosts"][name].as_i64();
    Some(Fighter {
        paste: value["set"].as_str()?.to_string(),
        hp: value["hp"].as_i64(),
        status: value["status"].as_str().map(str::to_string),
        boosts: [
            boost("atk")?,
            boost("def")?,
            boost("spa")?,
            boost("spd")?,
            boost("spe")?,
        ],
        mega: value["mega"].as_bool()?,
        ability: value["ability"].as_str().map(str::to_string),
    })
}

fn field_of(value: &Value) -> Option<Field> {
    let side = |value: &Value| -> Option<[bool; 4]> {
        Some([
            value["aurora_veil"].as_bool()?,
            value["light_screen"].as_bool()?,
            value["reflect"].as_bool()?,
            value["tailwind"].as_bool()?,
        ])
    };
    let sides = value["sides"].as_array()?;
    Some(Field {
        weather: value["weather"].as_str().map(str::to_string),
        terrain: value["terrain"].as_str().map(str::to_string),
        trick_room: value["trick_room"].as_bool()?,
        sides: [side(sides.first()?)?, side(sides.get(1)?)?],
    })
}

/// Whether a query object carries a `history` member anywhere.
fn holds_history(value: &Value) -> bool {
    match value {
        Value::Object(map) => map.contains_key("history") || map.values().any(holds_history),
        Value::Array(items) => items.iter().any(holds_history),
        _ => false,
    }
}

/// The inverse of [`query_value`]: the query a `MechanicsQuery.query` object states, `None` for any other shape (a history block, a
/// kind the baseline never asks). A query is read whole or not at all: an object with a member this port does not know, or with more
/// Pokemon or actions than it reads, is `None`, so the native layer never answers a question with a part of it left out.
#[must_use]
pub fn query_from_value(value: &Value) -> Option<ProbeQuery> {
    read_query(value).filter(|read| query_value(read) == *value)
}

fn read_query(value: &Value) -> Option<ProbeQuery> {
    // declared history (at the query level, on a side or on a combatant) is applied to the set's move slots and so makes every move of
    // a set matter to the answer (#1614): such a query is never this layer's, whatever else it holds
    if holds_history(value) {
        return None;
    }
    match value["kind"].as_str()? {
        "stats" => Some(ProbeQuery::Stats {
            set: value["set"].as_str()?.to_string(),
        }),
        "damage" => Some(ProbeQuery::Damage {
            attacker: fighter_of(&value["attacker"])?,
            defender: fighter_of(&value["defender"])?,
            mv: value["move"].as_str()?.to_string(),
            field: field_of(&value["state"])?,
            // only `true` is written, so any other value makes the query one this port does not read
            hit_steps: value["hit_steps"] == Value::Bool(true),
        }),
        "speed_order" => {
            let (sides, actions) = (value["sides"].as_array()?, value["actions"].as_array()?);
            // an ability in force is a damage query's alone
            let fighter = |side: usize| {
                fighter_of(sides.get(side)?.as_array()?.first()?).filter(|f| f.ability.is_none())
            };
            Some(ProbeQuery::Speed {
                own: fighter(0)?,
                foe: fighter(1)?,
                own_move: actions.first()?["move"].as_str()?.to_string(),
                own_mega: actions.first()?["mega"].as_bool()?,
                foe_move: actions.get(1)?["move"].as_str()?.to_string(),
                field: field_of(&value["state"])?,
            })
        }
        _ => None,
    }
}

/// The `query` object of the mechanics query the TypeScript actor builds for `query` (no history block: the baseline declares none).
#[must_use]
pub fn query_value(query: &ProbeQuery) -> Value {
    match query {
        ProbeQuery::Stats { set } => json!({"kind": "stats", "set": set}),
        ProbeQuery::Damage {
            attacker,
            defender,
            mv,
            field,
            hit_steps,
        } => {
            let mut value = json!({
                "kind": "damage",
                "attacker": combatant(attacker),
                "defender": combatant(defender),
                "move": mv,
                "state": state(field),
            });
            if *hit_steps {
                value["hit_steps"] = json!(true);
            }
            value
        }
        ProbeQuery::Speed {
            own,
            foe,
            own_move,
            own_mega,
            foe_move,
            field,
        } => json!({
            "kind": "speed_order",
            "sides": [[combatant(own)], [combatant(foe)]],
            "actions": [
                {"side": 0, "position": 0, "move": own_move, "mega": own_mega},
                {"side": 1, "position": 0, "move": foe_move, "mega": false},
            ],
            "state": state(field),
        }),
    }
}

/// The canonical JSON (RFC 8785) of [`query_value`]: the key the recorded answers and the TypeScript memo agree on.
///
/// # Errors
/// [`JcsError`] when a value cannot be canonicalised.
pub fn query_key(query: &ProbeQuery) -> Result<String, JcsError> {
    canonicalize(&query_value(query))
}

fn defect<T>(message: &str) -> Result<T, ProbeFailure> {
    Err(ProbeFailure::Defect(message.to_string()))
}

fn int(value: &Value) -> Result<i64, ProbeFailure> {
    value
        .as_i64()
        .ok_or_else(|| ProbeFailure::Defect("a probe answer holds a non-integer".to_string()))
}

fn ints(value: &Value) -> Result<Vec<i64>, ProbeFailure> {
    value
        .as_array()
        .ok_or_else(|| ProbeFailure::Defect("a probe answer holds a non-list".to_string()))?
        .iter()
        .map(int)
        .collect()
}

fn damage(answer: &Value) -> Result<DamageAnswer, ProbeFailure> {
    let chance = &answer["crit_chance"];
    let crit_chance = match chance["kind"].as_str() {
        Some("never") => CritChance::Never,
        Some("always") => CritChance::Always,
        Some(_) => CritChance::Fraction {
            numerator: int(&chance["numerator"])?,
            denominator: int(&chance["denominator"])?,
        },
        None => return defect("a damage answer has no crit chance"),
    };
    Ok(DamageAnswer {
        no_crit: ints(&answer["no_crit"])?,
        crit: ints(&answer["crit"])?,
        crit_chance,
        hp_current: int(&answer["hp_current"])?,
    })
}

fn speed(answer: &Value) -> Result<SpeedOrder, ProbeFailure> {
    let groups = answer["groups"]
        .as_array()
        .ok_or_else(|| ProbeFailure::Defect("a speed order has no groups".to_string()))?;
    let mut out = Vec::with_capacity(groups.len());
    for group in groups {
        let mut actions = Vec::new();
        for action in ints(group)? {
            actions.push(usize::try_from(action).map_err(|_| {
                ProbeFailure::Defect("a speed order names a negative action".to_string())
            })?);
        }
        out.push(actions);
    }
    Ok(SpeedOrder { groups: out })
}

/// The probe's answer to one query, as the wire carries it: `computed` (with the answer's `kind`), `unsupported`, or what the pinned
/// probe raised instead of answering: `limit` (a speed order it cannot queue) and `refused` (a declared state the engine does not take;
/// `status` is true when it is the declared status). Anything else is a defect of the transport.
///
/// # Errors
/// The [`ProbeFailure`] a refusal or a limit is, and a defect for an answer of a shape the port does not know.
pub fn probe_result(outcome: &Value) -> Result<ProbeResult, ProbeFailure> {
    match outcome["kind"].as_str() {
        Some("unsupported") => Ok(ProbeResult::Unsupported),
        Some("limit") => Err(ProbeFailure::Unqueueable),
        Some("refused") => Err(ProbeFailure::Refused(
            if outcome["status"].as_bool() == Some(true) {
                Refusal::Status
            } else {
                Refusal::Other
            },
        )),
        Some("computed") => {
            let answer = &outcome["answer"];
            Ok(ProbeResult::Computed(match answer["kind"].as_str() {
                Some("stats") => ProbeAnswer::Stats {
                    hp: int(&answer["stats"]["hp"])?,
                },
                Some("damage") => ProbeAnswer::Damage(damage(answer)?),
                Some("speed_order") => ProbeAnswer::Speed(speed(answer)?),
                _ => return defect("a probe answer of a kind the port does not know"),
            }))
        }
        _ => defect("a probe outcome of a kind the port does not know"),
    }
}

/// Why a transport could not answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransportError(pub String);

impl fmt::Display for TransportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "probe transport: {}", self.0)
    }
}

impl std::error::Error for TransportError {}

/// One round trip to a probe: the query object in, the outcome out.
pub trait Transport {
    /// # Errors
    /// The transport cannot answer: the run stops, nothing is guessed.
    fn call(&mut self, query: &Value) -> Result<Value, TransportError>;
}

/// The longest query a [`LineTransport`] writes: below what a pipe holds, so writing never waits for a child that does not read.
const LONGEST_QUERY: usize = 60_000;

/// A [`Transport`] over a child process that answers each line of JSON on its standard input with one line of JSON on its standard
/// output: the pinned TypeScript probe as a service (`packages/showdown-bridge/scripts/probe-service.ts`). A child that ends, stays
/// silent longer than the timeout or answers something that is not JSON is an error (`TransportError`), never a guess. After any
/// error the child is killed and every later call fails: an answer that comes late belongs to an earlier query and is never read.
#[derive(Debug)]
pub struct LineTransport {
    child: Child,
    to: ChildStdin,
    /// The child's lines, read by a thread of their own, which ends with the child's output.
    from: mpsc::Receiver<std::io::Result<String>>,
    timeout: Duration,
    failed: bool,
}

impl LineTransport {
    /// Start `program` with `args`; each call then waits at most `timeout`, the program's start included in the first.
    ///
    /// # Errors
    /// The program could not start.
    pub fn spawn(
        program: &str,
        args: &[String],
        timeout: Duration,
    ) -> Result<Self, TransportError> {
        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| TransportError(format!("the service could not start: {e}")))?;
        let to = child.stdin.take();
        let from = child.stdout.take();
        let (Some(to), Some(from)) = (to, from) else {
            return Err(TransportError("the service has no pipes".to_string()));
        };
        let (lines, read) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(from).lines() {
                let last = line.is_err();
                if lines.send(line).is_err() || last {
                    break;
                }
            }
        });
        Ok(Self {
            child,
            to,
            from: read,
            timeout,
            failed: false,
        })
    }

    fn exchange(&mut self, query: &Value) -> Result<Value, TransportError> {
        let broke = |e: std::io::Error| TransportError(format!("the service's pipe broke: {e}"));
        let said = |why: &str| TransportError(why.to_string());
        let mut line = serde_json::to_string(query).map_err(|e| TransportError(e.to_string()))?;
        line.push('\n');
        if line.len() > LONGEST_QUERY {
            return Err(said("a query is longer than the service is sent"));
        }
        if self.from.try_recv().is_ok() {
            return Err(said("the service answered more than it was asked"));
        }
        self.to.write_all(line.as_bytes()).map_err(broke)?;
        self.to.flush().map_err(broke)?;
        let answer = match self.from.recv_timeout(self.timeout) {
            Ok(answer) => answer.map_err(broke)?,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                return Err(said("the service did not answer in time"));
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => return Err(said("the service ended")),
        };
        serde_json::from_str(&answer)
            .map_err(|_| said("the service answered something that is not JSON"))
    }
}

impl Transport for LineTransport {
    fn call(&mut self, query: &Value) -> Result<Value, TransportError> {
        if self.failed {
            return Err(TransportError("the service has failed".to_string()));
        }
        let answer = self.exchange(query);
        if answer.is_err() {
            self.failed = true;
            let _ = self.child.kill();
        }
        answer
    }
}

impl Drop for LineTransport {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The [`Probe`] over a [`Transport`].
#[derive(Debug)]
pub struct WireProbe<T> {
    transport: T,
}

impl<T: Transport> WireProbe<T> {
    #[must_use]
    pub const fn new(transport: T) -> Self {
        Self { transport }
    }

    /// The transport, for its own counts.
    #[must_use]
    pub const fn transport(&self) -> &T {
        &self.transport
    }
}

impl<T: Transport> Probe for WireProbe<T> {
    fn ask(&mut self, query: &ProbeQuery) -> Result<ProbeResult, ProbeFailure> {
        let outcome = self
            .transport
            .call(&query_value(query))
            .map_err(|error| ProbeFailure::Defect(error.to_string()))?;
        probe_result(&outcome)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fighter(paste: &str) -> Fighter {
        Fighter {
            paste: paste.to_string(),
            hp: Some(50),
            status: Some("par".to_string()),
            boosts: [1, 0, -1, 0, 2],
            mega: true,
            ability: None,
        }
    }

    fn field() -> Field {
        Field {
            weather: Some("raindance".to_string()),
            terrain: None,
            trick_room: true,
            sides: [[true, false, false, true], [false, true, true, false]],
        }
    }

    #[test]
    fn a_query_object_reads_back_to_its_query() {
        let queries = [
            ProbeQuery::Stats {
                set: "A".to_string(),
            },
            ProbeQuery::Damage {
                attacker: fighter("A"),
                defender: Fighter {
                    hp: None,
                    status: None,
                    mega: false,
                    ..fighter("B")
                },
                mv: "hex".to_string(),
                field: field(),
                hit_steps: false,
            },
            ProbeQuery::Speed {
                own: fighter("A"),
                foe: fighter("B"),
                own_move: "aquatail".to_string(),
                own_mega: true,
                foe_move: "facade".to_string(),
                field: field(),
            },
        ];
        for query in queries {
            assert_eq!(query_from_value(&query_value(&query)), Some(query));
        }
        // another kind, a missing field, a short side list
        assert_eq!(query_from_value(&json!({"kind": "move_outcome"})), None);
        assert_eq!(query_from_value(&json!({})), None);
        let ProbeQuery::Damage { .. } = query_from_value(&query_value(&ProbeQuery::Damage {
            attacker: fighter("A"),
            defender: fighter("B"),
            mv: "m".to_string(),
            field: field(),
            hit_steps: false,
        }))
        .unwrap() else {
            unreachable!()
        };
        let mut damaged = query_value(&ProbeQuery::Damage {
            attacker: fighter("A"),
            defender: fighter("B"),
            mv: "m".to_string(),
            field: field(),
            hit_steps: false,
        });
        damaged["state"]["sides"] = json!([{}]);
        assert_eq!(query_from_value(&damaged), None);
        damaged["attacker"]["boosts"] = json!({});
        assert_eq!(query_from_value(&damaged), None);
        let mut speed = query_value(&ProbeQuery::Speed {
            own: fighter("A"),
            foe: fighter("B"),
            own_move: "m".to_string(),
            own_mega: false,
            foe_move: "n".to_string(),
            field: field(),
        });
        speed["sides"] = json!([[]]);
        assert_eq!(query_from_value(&speed), None);
    }

    /// Declared history makes every move of a set matter (`moves_used` against Last Resort, `last_move` against Encore), so a query that
    /// declares any, at the query level, on a combatant or in a side, is not this layer's: the narrowed entities never meet one.
    #[test]
    fn a_query_with_a_member_the_port_does_not_know_is_never_read() {
        let known = query_value(&ProbeQuery::Damage {
            attacker: fighter("A"),
            defender: fighter("B"),
            mv: "tackle".to_string(),
            field: field(),
            hit_steps: false,
        });
        assert!(query_from_value(&known).is_some());
        // an ability received in battle is a member of a Pokemon in a damage query, and only there
        for at in ["/attacker", "/defender"] {
            let mut query = known.clone();
            query.pointer_mut(at).unwrap()["ability"] = json!("levitate");
            let read = query_from_value(&query).expect("a declared ability");
            assert_eq!(query_value(&read), query, "{at}");
            query.pointer_mut(at).unwrap()["ability"] = Value::Null;
            assert_eq!(query_from_value(&query), None, "{at}");
        }
        let mut order = query_value(&ProbeQuery::Speed {
            own: fighter("A"),
            foe: fighter("B"),
            own_move: "m".to_string(),
            own_mega: false,
            foe_move: "n".to_string(),
            field: field(),
        });
        assert!(query_from_value(&order).is_some());
        order["sides"][1][0]["ability"] = json!("levitate");
        assert_eq!(query_from_value(&order), None);
        for at in ["/attacker/boosts", "/state", "/state/sides/1", ""] {
            let mut query = known.clone();
            query.pointer_mut(at).unwrap()["ability"] = json!("levitate");
            assert_eq!(query_from_value(&query), None, "{at}");
            // a null is a member too: it is for the pinned probe to say that it means nothing
            query.pointer_mut(at).unwrap()["ability"] = Value::Null;
            assert_eq!(query_from_value(&query), None, "{at}");
        }
    }

    #[test]
    fn a_query_with_declared_history_is_never_read() {
        let query = ProbeQuery::Damage {
            attacker: fighter("A"),
            defender: fighter("D"),
            mv: "lastresort".to_string(),
            field: field(),
            hit_steps: false,
        };
        let plain = query_value(&query);
        assert!(query_from_value(&plain).is_some());
        let mut on_combatant = plain.clone();
        on_combatant["attacker"]["history"] =
            json!({"moves_used": {"kind": "known", "value": ["tackle"]}});
        assert_eq!(query_from_value(&on_combatant), None);
        let mut encore = plain.clone();
        encore["defender"]["history"] = json!({"last_move": {"kind": "known", "value": "tackle"},
            "volatiles": {"kind": "known", "value": [{"id": "encore"}]}});
        assert_eq!(query_from_value(&encore), None);
        let mut at_query = plain;
        at_query["history"] = json!({"turn": 1});
        assert_eq!(query_from_value(&at_query), None);
    }

    #[test]
    fn a_damage_query_is_the_mechanics_query_object() {
        let query = ProbeQuery::Damage {
            attacker: fighter("A"),
            defender: Fighter {
                hp: None,
                status: None,
                mega: false,
                ..fighter("D")
            },
            mv: "tackle".to_string(),
            field: field(),
            hit_steps: false,
        };
        let key = query_key(&query).unwrap();
        assert_eq!(
            key,
            concat!(
                "{\"attacker\":{\"boosts\":{\"atk\":1,\"def\":0,\"spa\":-1,\"spd\":0,\"spe\":2},\"hp\":50,\"mega\":true,\"set\":\"A\",\"status\":\"par\"},",
                "\"defender\":{\"boosts\":{\"atk\":1,\"def\":0,\"spa\":-1,\"spd\":0,\"spe\":2},\"hp\":null,\"mega\":false,\"set\":\"D\",\"status\":null},",
                "\"kind\":\"damage\",\"move\":\"tackle\",",
                "\"state\":{\"sides\":[{\"aurora_veil\":true,\"light_screen\":false,\"reflect\":false,\"tailwind\":true},",
                "{\"aurora_veil\":false,\"light_screen\":true,\"reflect\":true,\"tailwind\":false}],",
                "\"terrain\":null,\"trick_room\":true,\"weather\":\"raindance\"}}"
            )
        );
    }

    #[test]
    fn the_hit_steps_are_written_only_when_asked_and_no_other_value_is_read() {
        let asked = |hit_steps| ProbeQuery::Damage {
            attacker: fighter("A"),
            defender: fighter("D"),
            mv: "brickbreak".to_string(),
            field: field(),
            hit_steps,
        };
        let plain = query_value(&asked(false));
        assert_eq!(plain.get("hit_steps"), None);
        let steps = query_value(&asked(true));
        let mut expected = plain.clone();
        expected["hit_steps"] = json!(true);
        assert_eq!(steps, expected);
        assert!(
            query_key(&asked(true))
                .unwrap()
                .contains("},\"hit_steps\":true,\"kind\":\"damage\"")
        );
        assert_eq!(query_from_value(&plain), Some(asked(false)));
        assert_eq!(query_from_value(&steps), Some(asked(true)));
        for other in [json!(false), json!(1), json!("true"), Value::Null] {
            let mut bad = plain.clone();
            bad["hit_steps"] = other;
            assert_eq!(query_from_value(&bad), None);
        }
        // a damage query's alone
        let mut speed = query_value(&ProbeQuery::Speed {
            own: fighter("O"),
            foe: fighter("F"),
            own_move: "protect".to_string(),
            own_mega: false,
            foe_move: "tackle".to_string(),
            field: field(),
        });
        assert!(query_from_value(&speed).is_some());
        speed["hit_steps"] = json!(true);
        assert_eq!(query_from_value(&speed), None);
    }

    #[test]
    fn stats_and_speed_queries_have_their_own_shapes() {
        let stats = query_value(&ProbeQuery::Stats {
            set: "S".to_string(),
        });
        assert_eq!(stats, json!({"kind": "stats", "set": "S"}));
        let speed = query_value(&ProbeQuery::Speed {
            own: fighter("O"),
            foe: fighter("F"),
            own_move: "protect".to_string(),
            own_mega: true,
            foe_move: "tackle".to_string(),
            field: field(),
        });
        assert_eq!(speed["kind"], "speed_order");
        assert_eq!(speed["sides"][0][0]["set"], "O");
        assert_eq!(speed["sides"][1][0]["set"], "F");
        assert_eq!(
            speed["actions"],
            json!([
                {"side": 0, "position": 0, "move": "protect", "mega": true},
                {"side": 1, "position": 0, "move": "tackle", "mega": false},
            ])
        );
    }

    #[test]
    fn outcomes_map_to_results_and_failures() {
        let stats = probe_result(
            &json!({"kind": "computed", "answer": {"kind": "stats", "stats": {"hp": 176}}}),
        );
        assert_eq!(
            stats,
            Ok(ProbeResult::Computed(ProbeAnswer::Stats { hp: 176 }))
        );
        let rolls: Vec<i64> = vec![10; 16];
        for (chance, expected) in [
            (json!({"kind": "never"}), CritChance::Never),
            (json!({"kind": "always"}), CritChance::Always),
            (
                json!({"kind": "chance", "numerator": 1, "denominator": 24}),
                CritChance::Fraction {
                    numerator: 1,
                    denominator: 24,
                },
            ),
        ] {
            let damage = probe_result(&json!({"kind": "computed", "answer": {
                "kind": "damage", "no_crit": rolls, "crit": rolls, "crit_chance": chance, "hp_current": 100}}));
            assert_eq!(
                damage,
                Ok(ProbeResult::Computed(ProbeAnswer::Damage(DamageAnswer {
                    no_crit: rolls.clone(),
                    crit: rolls.clone(),
                    crit_chance: expected,
                    hp_current: 100,
                })))
            );
        }
        let order = probe_result(
            &json!({"kind": "computed", "answer": {"kind": "speed_order", "groups": [[1], [0]]}}),
        );
        assert_eq!(
            order,
            Ok(ProbeResult::Computed(ProbeAnswer::Speed(SpeedOrder {
                groups: vec![vec![1], vec![0]]
            })))
        );
        assert_eq!(
            probe_result(&json!({"kind": "unsupported"})),
            Ok(ProbeResult::Unsupported)
        );
        assert_eq!(
            probe_result(&json!({"kind": "limit"})),
            Err(ProbeFailure::Unqueueable)
        );
        assert_eq!(
            probe_result(&json!({"kind": "refused", "status": true})),
            Err(ProbeFailure::Refused(Refusal::Status))
        );
        assert_eq!(
            probe_result(&json!({"kind": "refused", "status": false})),
            Err(ProbeFailure::Refused(Refusal::Other))
        );
    }

    #[test]
    fn a_shape_the_port_does_not_know_is_a_defect() {
        for bad in [
            json!({"kind": "weird"}),
            json!({}),
            json!({"kind": "computed", "answer": {"kind": "weird"}}),
            json!({"kind": "computed", "answer": {"kind": "stats", "stats": {}}}),
            json!({"kind": "computed", "answer": {"kind": "damage", "no_crit": [1], "crit": [1], "hp_current": 1}}),
            json!({"kind": "computed", "answer": {"kind": "damage", "no_crit": "x", "crit": [1],
                "crit_chance": {"kind": "never"}, "hp_current": 1}}),
            json!({"kind": "computed", "answer": {"kind": "damage", "no_crit": [1.5], "crit": [1],
                "crit_chance": {"kind": "never"}, "hp_current": 1}}),
            json!({"kind": "computed", "answer": {"kind": "speed_order", "groups": [[-1]]}}),
            json!({"kind": "computed", "answer": {"kind": "speed_order"}}),
        ] {
            assert!(
                matches!(probe_result(&bad), Err(ProbeFailure::Defect(_))),
                "{bad}"
            );
        }
    }

    struct Fixed(Result<Value, TransportError>, Vec<Value>);

    impl Transport for Fixed {
        fn call(&mut self, query: &Value) -> Result<Value, TransportError> {
            self.1.push(query.clone());
            self.0.clone()
        }
    }

    #[test]
    fn the_wire_probe_sends_the_query_object_and_maps_the_outcome() {
        let mut probe = WireProbe::new(Fixed(Ok(json!({"kind": "unsupported"})), Vec::new()));
        let query = ProbeQuery::Stats {
            set: "S".to_string(),
        };
        assert_eq!(probe.ask(&query), Ok(ProbeResult::Unsupported));
        assert_eq!(probe.transport().1, [query_value(&query)]);
        let mut broken = WireProbe::new(Fixed(Err(TransportError("closed".to_string())), vec![]));
        let Err(ProbeFailure::Defect(message)) = broken.ask(&query) else {
            panic!("expected a defect");
        };
        assert!(message.contains("closed"));
        assert_eq!(
            TransportError("x".to_string()).to_string(),
            "probe transport: x"
        );
    }

    const LONG: Duration = Duration::from_mins(1);

    #[test]
    fn a_line_service_answers_line_by_line() {
        // `cat` answers each line with itself
        let mut echo = LineTransport::spawn("cat", &[], LONG).unwrap();
        let query = json!({"kind": "stats", "set": "A"});
        assert_eq!(echo.call(&query).unwrap(), query);
        assert_eq!(
            echo.call(&json!({"kind": "x"})).unwrap(),
            json!({"kind": "x"})
        );
        // one that ends, one that answers something else, one that is not there
        let mut ended = LineTransport::spawn("sh", &["-c".into(), "exit 0".into()], LONG).unwrap();
        assert!(ended.call(&query).is_err());
        let mut odd =
            LineTransport::spawn("sh", &["-c".into(), "read x; echo nope".into()], LONG).unwrap();
        assert!(odd.call(&query).is_err());
        assert!(odd.call(&query).unwrap_err().0.contains("has failed"));
        // one that says something nobody asked for
        let twice = "read x; echo 1; echo 2; read x; echo 3";
        let mut twice = LineTransport::spawn("sh", &["-c".into(), twice.into()], LONG).unwrap();
        assert_eq!(twice.call(&query).unwrap(), json!(1));
        std::thread::sleep(Duration::from_millis(300));
        assert!(
            twice
                .call(&query)
                .unwrap_err()
                .0
                .contains("more than it was asked")
        );
        let long = json!("x".repeat(LONGEST_QUERY));
        let mut echo = LineTransport::spawn("cat", &[], LONG).unwrap();
        assert!(echo.call(&long).unwrap_err().0.contains("longer than"));
        assert!(LineTransport::spawn("/nonexistent/service", &[], LONG).is_err());
    }
}
