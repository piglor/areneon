//! The fork's declared-state layer called in this process, as the loop's link to a native probe ([`Frames`]).
//!
//! The layer serves the same frames as the `ninjask-probe` process (`declared::wire::serve`), so everything above the link, the set
//! numbers and the ledger's gate included, is one code for both. In this process a query costs no pipe and no other process, which is
//! what the feature rows of every policy seat need.
//!
//! A panic of the engine is caught: the link reports itself gone, its layer is dropped with whatever state it was left in, the pinned
//! probe answers the query, and the next query makes a new link. The engine is a value of its own here and shares only the format's
//! tables, which it never writes.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use areneon_loop::native_probe::{Connect, Frames, NativeProbeProcess, response_of};
use ninjask::Dex;
use ninjask::declared::{Prober, wire};
use serde_json::Value;

/// One layer in this process. `None` after a panic.
struct InProcess<S> {
    layer: Option<S>,
    serve: fn(&mut S, &[u8]) -> Vec<u8>,
}

impl<S> Frames for InProcess<S> {
    fn request(&mut self, frame: &Value) -> Result<Value, String> {
        let body = serde_json::to_vec(frame).map_err(|e| format!("the native probe: {e}"))?;
        let mut layer = self.layer.take().ok_or("the native probe is gone")?;
        let serve = self.serve;
        let served = catch_unwind(AssertUnwindSafe(move || {
            let bytes = serve(&mut layer, &body);
            (layer, bytes)
        }));
        let (layer, bytes) = served.map_err(|_| "the native probe's engine panicked")?;
        self.layer = Some(layer);
        response_of(&bytes)
    }
}

/// A native probe over layers in this process, each over the format's shared tables. `blockers` are the mechanics config's
/// `ko_blockers` (items, abilities).
#[must_use]
pub fn in_process_probe(dex: Arc<Dex>, blockers: (Vec<String>, Vec<String>)) -> NativeProbeProcess {
    let connect: Connect = Box::new(move || {
        let layer = InProcess {
            layer: Some(Prober::new(Arc::clone(&dex))),
            serve: wire::serve,
        };
        Ok(Box::new(layer) as Box<dyn Frames + Send>)
    });
    NativeProbeProcess::over(connect, blockers)
}

#[cfg(test)]
mod tests {
    use super::*;
    use areneon_loop::native_port::{NativeFailure, ProbeQuery};
    use serde_json::json;

    /// A layer that counts its frames, answers stats, and panics at its third batch.
    fn brittle(frames: &mut u32, body: &[u8]) -> Vec<u8> {
        let frame: Value = serde_json::from_slice(body).expect("a frame");
        let reply = match frame["op"].as_str() {
            Some("sets") => json!({"failed": []}),
            Some("batch") => {
                *frames += 1;
                assert!(*frames < 3, "planted");
                json!({"results": [{"kind": "computed", "answer": {"kind": "stats", "stats": {"hp": *frames}}}]})
            }
            _ => json!({"ok": true}),
        };
        serde_json::to_vec(&reply).expect("a reply")
    }

    #[test]
    fn a_panic_of_the_engine_is_an_abstention_and_the_next_query_has_a_new_layer() {
        let connect: Connect = Box::new(|| {
            Ok(Box::new(InProcess {
                layer: Some(0_u32),
                serve: brittle,
            }) as Box<dyn Frames + Send>)
        });
        let mut probe = NativeProbeProcess::over(connect, (Vec::new(), Vec::new()));
        let query = ProbeQuery::Stats {
            set: "Garchomp  \nAbility: Rough Skin  \nLevel: 50  \nHardy Nature  \n- Dragon Claw  "
                .to_owned(),
        };
        let mut hp = || {
            probe
                .outcome(&query)
                .map(|o| o["answer"]["stats"]["hp"].as_i64())
        };
        assert_eq!(hp(), Ok(Some(1)));
        assert_eq!(hp(), Ok(Some(2)));
        assert_eq!(
            hp(),
            Err(NativeFailure::Abstain("native:process".to_owned()))
        );
        assert_eq!(hp(), Ok(Some(1)));
        assert_eq!(probe.counts().restarts, 1);
    }
}
