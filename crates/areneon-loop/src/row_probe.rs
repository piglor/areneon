//! The mechanics probe behind the native feature rows in play: the native layer where the ledger admits a query, the pinned probe
//! for every other one, mixed within a decision.
//!
//! The rows read more of an answer than the `damage-aware` scorer does (why a query is unsupported, the counts of a knock out), so
//! this works on the layer's own outcome and not on the scorer's reading of it ([`crate::wire::probe_result`]). Both sides give the
//! same document: the ledger admits only content whose outcomes were byte-equal, so a row never depends on who answered.
//!
//! * [`NativePool`] holds the native layers of a run: a batch takes an idle one and gives it back, so a run has as many as it has
//!   threads asking at once and not one per seat.
//! * [`RowProbe`] is the [`Probe`] of `rows_driver` for one batch at a time. A query of a shape the native port does not read whole
//!   (declared history, more than one opposing Pokemon) is the pinned probe's.
//!
//! No rule of the game is written here.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};

use areneon_observe::rows_driver::{Probe, Query, Refused, Reply};
use serde_json::Value;

use crate::damage_seat::SharedTransport;
use crate::native_port::{Admission, NativeFailure, ProbeFailure, ProbeQuery, RouteCounts};
use crate::native_probe::NativeProbeProcess;
use crate::wire::{Transport, query_from_value};

/// A native layer that gives its outcome as it wrote it.
pub trait NativeOutcome {
    /// The outcome of `query`: `computed` with the whole answer, or `unsupported` with its reason.
    ///
    /// # Errors
    /// An abstention (the pinned probe answers), or a defect of the layer.
    fn outcome(&mut self, query: &ProbeQuery) -> Result<Value, NativeFailure>;
}

impl NativeOutcome for NativeProbeProcess {
    fn outcome(&mut self, query: &ProbeQuery) -> Result<Value, NativeFailure> {
        NativeProbeProcess::outcome(self, query)
    }
}

/// A native layer of a pool.
pub type PooledNative = Box<dyn NativeOutcome + Send>;

/// The native layers of a run, made as they are needed.
pub struct NativePool {
    idle: Mutex<Vec<PooledNative>>,
    make: Box<dyn Fn() -> PooledNative + Send + Sync>,
}

impl NativePool {
    #[must_use]
    pub fn new(make: Box<dyn Fn() -> PooledNative + Send + Sync>) -> Self {
        Self {
            idle: Mutex::new(Vec::new()),
            make,
        }
    }

    /// Run `with` on an idle layer, or on a new one when all are in use.
    fn with<R>(&self, with: impl FnOnce(&mut PooledNative) -> R) -> R {
        let taken = self
            .idle
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop();
        let mut layer = taken.unwrap_or_else(|| (self.make)());
        let done = with(&mut layer);
        self.idle
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(layer);
        done
    }

    /// The layers that are idle now.
    #[must_use]
    pub fn idle(&self) -> usize {
        self.idle
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }
}

/// The routed probe of the feature rows.
pub struct RowProbe {
    native: Arc<NativePool>,
    admission: Arc<dyn Admission + Send + Sync>,
    pinned: SharedTransport,
    counts: RouteCounts,
}

impl RowProbe {
    /// `pinned` must be the pinned probe's service with whole replies (`probe-service.ts --whole`); a scorer's reply is refused.
    #[must_use]
    pub fn new(
        native: Arc<NativePool>,
        admission: Arc<dyn Admission + Send + Sync>,
        pinned: SharedTransport,
    ) -> Self {
        Self {
            native,
            admission,
            pinned,
            counts: RouteCounts::default(),
        }
    }

    /// Who answered so far.
    #[must_use]
    pub const fn counts(&self) -> &RouteCounts {
        &self.counts
    }

    /// The native layer's reply, `None` when the pinned probe has to answer.
    fn native(&mut self, layer: &mut PooledNative, body: &Value) -> Result<Option<Reply>, String> {
        let Some(query) = query_from_value(body) else {
            self.unadmitted("query:shape".to_owned());
            return Ok(None);
        };
        if !self.admission.admitted(&query) {
            self.unadmitted(self.admission.refusal(&query));
            return Ok(None);
        }
        match layer.outcome(&query) {
            Ok(outcome) => {
                self.counts.native += 1;
                reply_of(outcome).map(Some)
            }
            Err(NativeFailure::Abstain(entity)) => {
                *self.counts.abstained.entry(entity).or_default() += 1;
                Ok(None)
            }
            // the layer's own words can hold a part of the query: they are not passed on
            Err(NativeFailure::Failure(ProbeFailure::Defect(_))) => {
                Err("the native probe answered in a form it does not have".to_owned())
            }
            Err(NativeFailure::Failure(_)) => {
                Err("the native probe refused a query it was given".to_owned())
            }
        }
    }

    fn unadmitted(&mut self, why: String) {
        self.counts.unadmitted += 1;
        *self.counts.unadmitted_by.entry(why).or_default() += 1;
    }
}

/// What an outcome says to the rows. An answer without the parts the rows read is an error: a service that gives the scorer's
/// replies would otherwise turn known reasons and counts into empty ones.
fn reply_of(outcome: Value) -> Result<Reply, String> {
    match outcome["kind"].as_str() {
        Some("computed") => {
            let answer = &outcome["answer"];
            if answer["kind"] == "damage" && !answer["ko"].is_object() {
                return Err("a probe's damage answer has no knock-out part".to_owned());
            }
            Ok(Reply::Result(outcome))
        }
        Some("unsupported") => {
            if outcome["reason"].is_string() {
                Ok(Reply::Result(outcome))
            } else {
                Err("a probe's unsupported answer has no reason".to_owned())
            }
        }
        Some("refused") => Ok(Reply::refused(if outcome["status"] == true {
            Refused::Status
        } else {
            Refused::Other
        })),
        Some("limit") => match outcome["limit"].as_str() {
            Some("unqueueable") => Ok(Reply::refused(Refused::Unqueueable)),
            Some("fractional_priority") => Ok(Reply::refused(Refused::Fractional)),
            _ => Err("a probe's limit has no name".to_owned()),
        },
        _ => Err("a probe's outcome is of an unknown kind".to_owned()),
    }
}

impl Probe for RowProbe {
    fn answer(&mut self, queries: &[Query]) -> Result<Vec<Reply>, String> {
        let pool = Arc::clone(&self.native);
        let found: Vec<Option<Reply>> = pool.with(|layer| {
            queries
                .iter()
                .map(|query| self.native(layer, &query.value["query"]))
                .collect::<Result<_, String>>()
        })?;
        found
            .into_iter()
            .zip(queries)
            .map(|(reply, query)| {
                if let Some(reply) = reply {
                    return Ok(reply);
                }
                let outcome = self
                    .pinned
                    .call(&query.value["query"])
                    .map_err(|e| e.to_string())?;
                reply_of(outcome)
            })
            .collect()
    }
}

/// Add `more` to `counts`.
pub fn add_counts(counts: &mut RouteCounts, more: &RouteCounts) {
    let add = |into: &mut BTreeMap<String, u64>, from: &BTreeMap<String, u64>| {
        for (word, n) in from {
            *into.entry(word.clone()).or_default() += n;
        }
    };
    counts.native += more.native;
    counts.unadmitted += more.unadmitted;
    add(&mut counts.unadmitted_by, &more.unadmitted_by);
    add(&mut counts.abstained, &more.abstained);
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::wire::TransportError;
    use serde_json::json;

    /// A pinned service that says what its table says of a query's `set`.
    struct Table(Vec<(Value, Value)>);

    impl Transport for Table {
        fn call(&mut self, query: &Value) -> Result<Value, TransportError> {
            self.0
                .iter()
                .find(|(asked, _)| asked == query)
                .map(|(_, answer)| answer.clone())
                .ok_or_else(|| TransportError("not in the table".to_owned()))
        }
    }

    /// A native layer that gives what it was made with, whatever is asked.
    struct Says(Result<Value, NativeFailure>);

    impl NativeOutcome for Says {
        fn outcome(&mut self, _query: &ProbeQuery) -> Result<Value, NativeFailure> {
            self.0.clone()
        }
    }

    struct Only(bool);

    impl Admission for Only {
        fn admitted(&self, _query: &ProbeQuery) -> bool {
            self.0
        }
    }

    fn stats(set: &str) -> Value {
        json!({"kind": "stats", "set": set})
    }

    fn hp(n: i64) -> Value {
        json!({"kind": "computed", "answer": {"kind": "stats", "stats": {"hp": n}}})
    }

    fn query(body: &Value) -> Query {
        Query {
            hash: body.to_string(),
            value: json!({"schema_version": 1, "query": body}),
        }
    }

    fn probe(
        says: Result<Value, NativeFailure>,
        admits: bool,
        table: Vec<(Value, Value)>,
    ) -> RowProbe {
        RowProbe::new(
            Arc::new(NativePool::new(Box::new(move || -> PooledNative {
                Box::new(Says(says.clone()))
            }))),
            Arc::new(Only(admits)),
            SharedTransport::new(Box::new(Table(table))),
        )
    }

    fn result(reply: &Reply) -> Value {
        match reply {
            Reply::Result(value) => value.clone(),
            Reply::Refused { message } => json!({ "refused": message }),
        }
    }

    #[test]
    fn an_admitted_query_is_the_native_layers_and_any_other_the_pinned_probes() {
        let (a, b) = (stats("A"), stats("B"));
        let table = vec![(a.clone(), hp(1)), (b.clone(), hp(2))];
        let asked = [query(&a), query(&b)];
        let mut native = probe(Ok(hp(9)), true, table.clone());
        let replies = native.answer(&asked).unwrap();
        assert_eq!(
            replies.iter().map(result).collect::<Vec<_>>(),
            [hp(9), hp(9)]
        );
        assert_eq!((native.counts().native, native.counts().unadmitted), (2, 0));
        assert_eq!(native.native.idle(), 1);

        let mut pinned = probe(Ok(hp(9)), false, table.clone());
        let replies = pinned.answer(&asked).unwrap();
        assert_eq!(
            replies.iter().map(result).collect::<Vec<_>>(),
            [hp(1), hp(2)]
        );
        assert_eq!(pinned.counts().unadmitted_by["unadmitted"], 2);

        let gone = Err(NativeFailure::Abstain("native:process".to_owned()));
        let mut abstained = probe(gone, true, table);
        let replies = abstained.answer(&asked).unwrap();
        assert_eq!(
            replies.iter().map(result).collect::<Vec<_>>(),
            [hp(1), hp(2)]
        );
        assert_eq!(abstained.counts().abstained["native:process"], 2);

        let mut sum = RouteCounts::default();
        add_counts(&mut sum, native.counts());
        add_counts(&mut sum, pinned.counts());
        add_counts(&mut sum, abstained.counts());
        assert_eq!((sum.native, sum.unadmitted), (2, 2));
        assert_eq!(sum.abstained["native:process"], 2);
    }

    #[test]
    fn a_query_the_port_does_not_read_whole_is_never_the_native_layers() {
        // the speed orders of `probe-damage/2` name every opposing active: the port reads one, so its reading is not the query
        let side = |set: &str| json!({"set": set, "hp": null, "status": null, "mega": false, "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0}});
        let none = json!({"aurora_veil": false, "light_screen": false, "reflect": false, "tailwind": false});
        let body = json!({
            "kind": "speed_order",
            "sides": [[side("A")], [side("B"), side("C")]],
            "actions": [
                {"side": 0, "position": 0, "move": "tackle", "mega": false},
                {"side": 1, "position": 0, "move": "tackle", "mega": false},
            ],
            "state": {"weather": null, "terrain": null, "trick_room": false, "sides": [none, none]},
        });
        let answer =
            json!({"kind": "computed", "answer": {"kind": "speed_order", "groups": [[0], [1]]}});
        let mut found = probe(Ok(hp(9)), true, vec![(body.clone(), answer.clone())]);
        let replies = found.answer(&[query(&body)]).unwrap();
        assert_eq!(result(&replies[0]), answer);
        assert_eq!(found.counts().unadmitted_by["query:shape"], 1);
        // an ability received in battle is the layer's too, and it is asked with it; one the contract does not have there is not
        let mut changed = json!({"kind": "damage", "attacker": side("A"), "defender": side("B"), "move": "tackle", "state": body["state"]});
        let answer = json!({"kind": "unsupported", "reason": "query_kind"});
        let mut plain = probe(Ok(answer.clone()), true, Vec::new());
        assert!(plain.answer(&[query(&changed)]).is_ok());
        assert_eq!(plain.counts().native, 1);
        changed["defender"]["ability"] = json!("levitate");
        let mut plain = probe(Ok(answer.clone()), true, Vec::new());
        assert!(plain.answer(&[query(&changed)]).is_ok());
        assert_eq!(plain.counts().native, 1);
        changed["defender"]["ability"] = Value::Null;
        let mut found = probe(Ok(hp(9)), true, vec![(changed.clone(), answer.clone())]);
        let replies = found.answer(&[query(&changed)]).unwrap();
        assert_eq!(result(&replies[0]), answer);
        assert_eq!((found.counts().native, found.counts().unadmitted), (0, 1));
    }

    #[test]
    fn an_answer_without_what_the_rows_read_is_an_error() {
        let whole = json!({"kind": "computed", "answer": {"kind": "damage", "no_crit": [1], "hp_current": 5, "ko": {"kind": "unsupported"}}});
        assert!(matches!(reply_of(whole), Ok(Reply::Result(_))));
        for (bad, word) in [
            (
                json!({"kind": "computed", "answer": {"kind": "damage", "no_crit": [1]}}),
                "knock-out",
            ),
            (json!({"kind": "unsupported"}), "no reason"),
            (json!({"kind": "limit"}), "no name"),
            (json!({"kind": "wat"}), "unknown kind"),
        ] {
            assert!(reply_of(bad).unwrap_err().contains(word));
        }
        let words = |outcome: Value| {
            result(&reply_of(outcome).unwrap())["refused"]
                .as_str()
                .map(str::to_owned)
        };
        assert!(
            words(json!({"kind": "refused", "status": true}))
                .unwrap()
                .contains("status")
        );
        assert!(words(json!({"kind": "refused", "status": false})).is_some());
        assert!(
            words(json!({"kind": "limit", "limit": "unqueueable"}))
                .unwrap()
                .contains("Mega Evolution")
        );
        assert!(
            words(json!({"kind": "limit", "limit": "fractional_priority"}))
                .unwrap()
                .contains("whole number")
        );
    }

    #[test]
    fn a_failed_probe_is_an_error_never_a_reply() {
        let asked = [query(&stats("A"))];
        let defect = Err(NativeFailure::Failure(ProbeFailure::Defect(
            "odd".to_owned(),
        )));
        // in fixed words: the layer's own can hold a part of the query
        let words = probe(defect, true, Vec::new()).answer(&asked).unwrap_err();
        assert!(words.contains("a form it does not have"), "{words}");
        let refused = Err(NativeFailure::Failure(ProbeFailure::Unqueueable));
        assert!(probe(refused, true, Vec::new()).answer(&asked).is_err());
        assert!(
            probe(Ok(hp(9)), false, Vec::new())
                .answer(&asked)
                .unwrap_err()
                .contains("not in the table")
        );
    }
}
