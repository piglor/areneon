//! The played priors of a wave attempt, left for its re-score (`native-priors/2`).
//!
//! For a deterministic sample of its policy decisions the host writes the probabilities the policy answered with, as integer ppm per
//! candidate in canonical order, into a file of the attempt's `rescore-priors/<attempt>/` directory (one file per host process, so
//! writers never interleave). They are the policy's own outputs for its own seats' decisions and nothing else; no record, hash or
//! identity reads them. `packages/team-dataset/src/native-rescore-priors.ts` reads the format: a header line
//! `{"format":"native-priors/2"}`, then one `{"game","player","prior_ppm","request_seq"}` line per decision (keys sorted).
//!
//! **Which decisions.** The TypeScript re-score takes the decisions with the smallest [`rescore_key`]s (1% of them, at least 256).
//! The host cannot know the final count, so a [`Keeper`] writes a decision when its key is among the smallest it has seen so far,
//! within `max(512, 2% of the decisions so far)`. A final sample member's rank among a prefix of a writer's decisions is at most its
//! rank in the whole sample, so the final sample is a subset of what is written when the sample (at most `k = max(256, ceil(N / 100))`
//! keys) fits the floor: that is certain for one writer up to `N = 51,200` decisions (`k <= 512`). Beyond that, and for several
//! writers (each sees a share of the decisions, so its rank for a member is about that share of the member's rank), it holds with
//! overwhelming probability, because the keys are SHA-256 and a member's rank in a writer concentrates well under the 2% bound; the tests
//! show it for a single writer and for an uneven three-writer split of 60,000 decisions. The files stay a small multiple of the sample.
//!
//! On top of these the re-score takes the [`GRAPH_SAMPLE`] smallest keys of each inference graph (role and candidate width), so that a rarely
//! used graph is looked at in every generation. The sink keeps the [`GRAPH_KEEP`] smallest it has seen of each graph for it: twice the
//! sample, because the host also counts a decision whose pick the engine then refused, which the re-score leaves out.

use std::collections::{BTreeMap, BinaryHeap};
use std::fmt::{self, Write as _};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::sync::{Arc, Mutex};

use sha2::{Digest, Sha256};

use crate::damage_seat::SeatMaker;
use crate::encode::RowEncoder;
use crate::engine::{Request, Role};
use crate::json::Json;
use crate::policy::{DEFAULT_BUCKETS, Observer, bucket_for};
use crate::sampler::Player;

/// The first line of every file, as `PRIORS_FORMAT` in `native-rescore-priors.ts`.
pub const PRIORS_FORMAT: &str = "native-priors/2";

/// The domain of the sample's key (`RESCORE_PURPOSE` in `native-rescore.ts`).
pub const RESCORE_PURPOSE: &str = "native-rescore/1";

/// The decisions kept at least, whatever the count.
pub const KEEP_FLOOR: u64 = 512;

/// The share of the decisions seen so far that is kept, in ppm (2%).
pub const KEEP_PPM: u64 = 20_000;

/// The decisions of each inference graph the re-score takes at least (`GRAPH_SAMPLE` in `native-rescore.ts`;
/// `fixtures/native-loop/graph-widths.json` holds both to one value).
pub const GRAPH_SAMPLE: u64 = 32;

/// The decisions of each inference graph kept at least.
pub const GRAPH_KEEP: u64 = 2 * GRAPH_SAMPLE;

/// The sidecar could not be made or written. Carries the rule, never a path or a decision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PriorsError(pub &'static str);

impl fmt::Display for PriorsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "played priors: {}", self.0)
    }
}

impl std::error::Error for PriorsError {}

/// The sampling key of a decision: the first 8 bytes (big endian) of SHA-256 over the JCS of its game's seed, game, seat and request
/// (`rescoreKey` of `native-rescore.ts`; `fixtures/native-loop/rescore-key-vectors.json` holds both languages to the same values).
#[must_use]
pub fn rescore_key(seed: &str, game: u32, player: Player, request_seq: u32) -> u64 {
    let label = Json::obj([
        ("purpose", Json::str(RESCORE_PURPOSE)),
        ("seed", Json::str(seed)),
        ("game", Json::Int(i64::from(game))),
        ("player", Json::str(player.wire())),
        ("request_seq", Json::Int(i64::from(request_seq))),
    ]);
    let digest = Sha256::digest(label.jcs().as_bytes());
    let mut head = [0_u8; 8];
    head.copy_from_slice(&digest[..8]);
    u64::from_be_bytes(head)
}

/// How many keys are kept after `seen` decisions.
#[must_use]
pub fn keep_bound(seen: u64) -> u64 {
    seen.saturating_mul(KEEP_PPM)
        .div_ceil(1_000_000)
        .max(KEEP_FLOOR)
}

/// Hold `key` when it is among the `bound` smallest of `kept` and itself; true when it is.
fn hold(kept: &mut BinaryHeap<u64>, bound: u64, key: u64) -> bool {
    if kept.len() as u64 >= bound && kept.peek().is_some_and(|largest| key >= *largest) {
        return false;
    }
    kept.push(key);
    while kept.len() as u64 > bound {
        kept.pop();
    }
    true
}

/// The smallest keys seen so far, within [`keep_bound`].
#[derive(Debug, Default)]
pub struct Keeper {
    seen: u64,
    kept: BinaryHeap<u64>,
}

impl Keeper {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Count a decision with `key`; true when it is among the smallest seen so far (it is to be written).
    pub fn offer(&mut self, key: u64) -> bool {
        self.seen += 1;
        hold(&mut self.kept, keep_bound(self.seen), key)
    }

    /// The decisions offered so far.
    #[must_use]
    pub const fn seen(&self) -> u64 {
        self.seen
    }

    /// The keys held now.
    #[must_use]
    pub fn held(&self) -> usize {
        self.kept.len()
    }
}

struct State {
    keeper: Keeper,
    /// The smallest keys of each inference graph: the role and the index of its width.
    graphs: BTreeMap<(Role, Option<usize>), BinaryHeap<u64>>,
    out: Box<dyn Write + Send>,
}

/// One host process's file of played priors.
pub struct PriorsSink {
    state: Mutex<State>,
}

/// Integer ppm of a probability.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // clamped to 0 to 1_000_000 first
fn ppm(probability: f32) -> u32 {
    (f64::from(probability) * 1_000_000.0)
        .round()
        .clamp(0.0, 1_000_000.0) as u32
}

impl PriorsSink {
    /// A sink over `out`: the header is written at once.
    ///
    /// # Errors
    /// [`PriorsError`] when the header cannot be written.
    pub fn new(mut out: Box<dyn Write + Send>) -> Result<Self, PriorsError> {
        out.write_all(format!("{{\"format\":\"{PRIORS_FORMAT}\"}}\n").as_bytes())
            .map_err(|_| PriorsError("the file cannot be written"))?;
        Ok(Self {
            state: Mutex::new(State {
                keeper: Keeper::new(),
                graphs: BTreeMap::new(),
                out,
            }),
        })
    }

    /// A new file `<name>.jsonl` in `dir` (made if absent); an existing one is refused, so two writers never share a file.
    ///
    /// # Errors
    /// [`PriorsError`] when the directory or the file cannot be made.
    pub fn create(dir: &Path, name: &str) -> Result<Self, PriorsError> {
        std::fs::create_dir_all(dir).map_err(|_| PriorsError("the directory cannot be made"))?;
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(dir.join(format!("{name}.jsonl")))
            .map_err(|_| PriorsError("the file cannot be created"))?;
        Self::new(Box::new(file))
    }

    /// Offer one decision of a policy seat: `key` is its [`rescore_key`], `role` the network that answered and `probabilities` its
    /// answer for the candidates. Written (in one call to the file) when the keeper keeps it, or it is among the smallest of its graph.
    ///
    /// # Errors
    /// [`PriorsError`] when the line cannot be written, or an earlier writer panicked.
    pub fn record(
        &self,
        key: u64,
        role: Role,
        game: u32,
        player: Player,
        request_seq: u32,
        probabilities: &[f32],
    ) -> Result<(), PriorsError> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| PriorsError("a writer panicked"))?;
        // Each is offered the decision, whatever the other says of it.
        let graph = (role, bucket_for(&DEFAULT_BUCKETS, probabilities.len()));
        let kept = hold(state.graphs.entry(graph).or_default(), GRAPH_KEEP, key);
        if !state.keeper.offer(key) && !kept {
            return Ok(());
        }
        let mut line = format!(
            "{{\"game\":{game},\"player\":\"{}\",\"prior_ppm\":[",
            player.wire()
        );
        for (i, p) in probabilities.iter().enumerate() {
            if i > 0 {
                line.push(',');
            }
            let _ = write!(line, "{}", ppm(*p));
        }
        let _ = writeln!(line, "],\"request_seq\":{request_seq}}}");
        state
            .out
            .write_all(line.as_bytes())
            .map_err(|_| PriorsError("the file cannot be written"))
    }

    /// The decisions offered so far and the keys held.
    ///
    /// # Panics
    /// When a writer panicked.
    #[must_use]
    pub fn counts(&self) -> (u64, usize) {
        let state = self.state.lock().expect("no writer panicked");
        (state.keeper.seen(), state.keeper.held())
    }
}

/// An [`Observer`] that also leaves the played priors: everything else is the inner observer's.
pub struct Priored {
    inner: Arc<dyn Observer>,
    sink: PriorsSink,
}

impl Priored {
    #[must_use]
    pub fn new(inner: Arc<dyn Observer>, sink: PriorsSink) -> Self {
        Self { inner, sink }
    }
}

impl Observer for Priored {
    fn digest(&self, request: &Request, seat: Player) -> String {
        self.inner.digest(request, seat)
    }

    fn rows(&self) -> Option<&RowEncoder> {
        self.inner.rows()
    }

    fn damage_aware(&self) -> Option<&dyn SeatMaker> {
        self.inner.damage_aware()
    }

    fn priors(&self) -> Option<&PriorsSink> {
        Some(&self.sink)
    }
}

#[cfg(test)]
mod tests {
    use std::io;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::*;
    use crate::policy::{NULL_DIGEST, NullObserver};

    fn fixture(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/native-loop")
            .join(name)
    }

    /// A writer whose bytes the test reads back.
    #[derive(Clone, Default)]
    struct Shared(Arc<Mutex<Vec<u8>>>);

    impl Shared {
        fn text(&self) -> String {
            String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
        }
    }

    impl Write for Shared {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    /// A writer that fails once `good` writes were made.
    struct Breaks {
        good: usize,
    }

    impl Write for Breaks {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if self.good == 0 {
                return Err(io::Error::other("full"));
            }
            self.good -= 1;
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn scratch(tag: &str) -> PathBuf {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "areneon-priors-{}-{tag}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    fn player(word: &str) -> Player {
        match word {
            "p1" => Player::P1,
            "p2" => Player::P2,
            other => panic!("a seat, not {other}"),
        }
    }

    #[test]
    fn the_key_is_the_typescript_key_byte_for_byte() {
        let text = std::fs::read_to_string(fixture("rescore-key-vectors.json")).unwrap();
        let document: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(document["purpose"], RESCORE_PURPOSE);
        let vectors = document["vectors"].as_array().unwrap();
        assert!(vectors.len() >= 12);
        for v in vectors {
            let key = rescore_key(
                v["seed"].as_str().unwrap(),
                u32::try_from(v["game"].as_u64().unwrap()).unwrap(),
                player(v["player"].as_str().unwrap()),
                u32::try_from(v["request_seq"].as_u64().unwrap()).unwrap(),
            );
            assert_eq!(format!("{key:016x}"), v["head"].as_str().unwrap());
        }
    }

    #[test]
    fn the_keep_bound_is_two_percent_with_a_floor() {
        assert_eq!(keep_bound(0), 512);
        assert_eq!(keep_bound(25_600), 512);
        assert_eq!(keep_bound(25_601), 513);
        assert_eq!(keep_bound(1_000_000), 20_000);
        assert_eq!(keep_bound(u64::MAX), u64::MAX.div_ceil(1_000_000));
    }

    /// Distinct decisions' keys, in the order a game list would give them.
    fn keys(n: u32) -> Vec<u64> {
        (0..n)
            .map(|i| {
                let seat = if i % 2 == 0 { Player::P1 } else { Player::P2 };
                rescore_key("sodium,00", i / 2, seat, 1)
            })
            .collect()
    }

    #[test]
    fn the_keeper_keeps_everything_under_the_floor_then_only_the_smallest() {
        let mut keeper = Keeper::new();
        let all = keys(600);
        let kept: Vec<bool> = all.iter().map(|k| keeper.offer(*k)).collect();
        assert!(kept[..512].iter().all(|k| *k));
        assert_eq!((keeper.seen(), keeper.held()), (600, 512));
        // Over the floor a key is written only when it is under the largest held.
        assert!(kept[512..].iter().any(|k| !*k));
        let mut smallest = all.clone();
        smallest.sort_unstable();
        let mut inside: Vec<u64> = all
            .iter()
            .zip(&kept)
            .filter(|(_, written)| **written)
            .map(|(key, _)| *key)
            .collect();
        inside.sort_unstable();
        // The 512 smallest of all 600 were each written when they were seen.
        assert!(
            smallest[..512]
                .iter()
                .all(|k| inside.binary_search(k).is_ok())
        );
        // A key above everything held is refused, one below the least is kept.
        assert!(!keeper.offer(u64::MAX));
        assert!(keeper.offer(0));
        assert!(keeper.held() as u64 <= keep_bound(keeper.seen()));
    }

    #[test]
    fn the_final_sample_is_a_subset_of_what_was_written_for_certain_up_to_51200_decisions() {
        // 20,000 decisions: the sample is the 256 smallest (the floor), under the 512 kept from the first decision on, so a prefix's rank
        // of a sample member (at most its final rank) is always inside the bound: written whatever the order. (Certain while
        // ceil(N / 100) <= 512, that is N <= 51,200; beyond it, see the next test.)
        let all = keys(20_000);
        let mut keeper = Keeper::new();
        let written: Vec<u64> = all.iter().copied().filter(|k| keeper.offer(*k)).collect();
        let mut smallest = all;
        smallest.sort_unstable();
        for key in &smallest[..256] {
            assert!(written.contains(key));
        }
        assert!(
            written.len() < 20_000 / 4,
            "the files stay a small multiple of the sample"
        );
        // The same decisions make the same file.
        let mut again = Keeper::new();
        let second: Vec<u64> = keys(20_000)
            .into_iter()
            .filter(|k| again.offer(*k))
            .collect();
        assert_eq!(written, second);
    }

    #[test]
    fn several_uneven_writers_cover_the_global_sample_beyond_51200_decisions() {
        // 60,000 decisions, a sample of 600 (above the 512 floor, so not certain by construction), split 50% / 30% / 20% over three
        // writers that each keep their own keeper: every member of the global sample is written by the writer that saw it.
        let all = keys(60_000);
        let mut keepers = [Keeper::new(), Keeper::new(), Keeper::new()];
        let mut written = Vec::new();
        for (i, key) in all.iter().enumerate() {
            let writer = match i % 10 {
                0..=4 => 0,
                5..=7 => 1,
                _ => 2,
            };
            if keepers[writer].offer(*key) {
                written.push(*key);
            }
        }
        written.sort_unstable();
        let mut smallest = all;
        smallest.sort_unstable();
        assert_eq!(smallest[..600].len(), 600);
        for key in &smallest[..600] {
            assert!(written.binary_search(key).is_ok());
        }
        assert!(written.len() < 60_000 / 4);
    }

    #[test]
    fn ppm_rounds_and_clamps() {
        assert_eq!(
            [0.6_f32, 0.4, 1.0, 0.0, 1.5, -0.5, 0.000_000_4].map(ppm),
            [600_000, 400_000, 1_000_000, 0, 1_000_000, 0, 0]
        );
    }

    #[test]
    fn the_file_is_the_bytes_the_typescript_reader_is_tested_with() {
        let out = Shared::default();
        let sink = PriorsSink::new(Box::new(out.clone())).unwrap();
        sink.record(1, Role::Battle, 3, Player::P2, 5, &[0.6, 0.4])
            .unwrap();
        sink.record(2, Role::Preview, 0, Player::P1, 1, &[1.0])
            .unwrap();
        assert_eq!(sink.counts(), (2, 2));
        let want = std::fs::read_to_string(fixture("rescore-priors-sample.jsonl")).unwrap();
        assert_eq!(out.text(), want);
    }

    #[test]
    fn a_decision_the_keeper_drops_leaves_no_line() {
        let out = Shared::default();
        let sink = PriorsSink::new(Box::new(out.clone())).unwrap();
        for i in 0..512_u64 {
            sink.record(i + 10, Role::Battle, 0, Player::P1, 1, &[1.0])
                .unwrap();
        }
        let before = out.text();
        sink.record(u64::MAX, Role::Battle, 0, Player::P2, 9, &[1.0])
            .unwrap();
        assert_eq!(out.text(), before);
        assert_eq!(sink.counts(), (513, 512));
    }

    #[test]
    fn the_widths_and_the_sample_of_a_graph_are_the_ones_the_re_score_uses() {
        let text = std::fs::read_to_string(fixture("graph-widths.json")).unwrap();
        let document: serde_json::Value = serde_json::from_str(&text).unwrap();
        let widths: Vec<u64> = document["widths"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| w.as_u64().unwrap())
            .collect();
        assert_eq!(
            widths,
            DEFAULT_BUCKETS
                .map(|b| u64::from(b.max_candidates))
                .to_vec()
        );
        assert_eq!(document["graph_sample"], GRAPH_SAMPLE);
    }

    #[test]
    fn the_smallest_keys_of_a_rare_graph_are_written_though_the_keeper_drops_them() {
        let out = Shared::default();
        let sink = PriorsSink::new(Box::new(out.clone())).unwrap();
        // The keeper is full of small keys of one graph, so it takes none of what follows.
        for i in 0..512_u64 {
            sink.record(i, Role::Battle, 0, Player::P1, 1, &[1.0])
                .unwrap();
        }
        // Three graphs that differ in width or in role: each writes its own first decisions, however large their keys are.
        let wide = vec![0.002_f32; 500];
        let rare = [
            (Role::Battle, 1, &wide[..]),
            (Role::Battle, 2, &wide[..20]),
            (Role::Preview, 3, &wide[..20]),
        ];
        for (role, game, probabilities) in rare {
            for i in 0..100_u32 {
                sink.record(
                    1_000_000 - u64::from(i),
                    role,
                    game,
                    Player::P2,
                    i,
                    probabilities,
                )
                .unwrap();
            }
            // Falling keys: each is among the smallest when it is seen. A key above them is not written.
            sink.record(2_000_000, role, game, Player::P2, 100, probabilities)
                .unwrap();
        }
        let text = out.text();
        for game in 1..=3 {
            let lines = text
                .lines()
                .filter(|l| l.starts_with(&format!("{{\"game\":{game},")))
                .count();
            assert_eq!(lines, 100);
        }
        assert_eq!(sink.counts(), (512 + 3 * 101, 512));
    }

    #[test]
    fn a_file_is_made_once_per_writer_and_a_failure_is_a_rule() {
        let dir = scratch("create");
        let sink = PriorsSink::create(&dir.join("attempt"), "host-1").unwrap();
        sink.record(1, Role::Battle, 0, Player::P1, 1, &[1.0])
            .unwrap();
        let text = std::fs::read_to_string(dir.join("attempt/host-1.jsonl")).unwrap();
        assert_eq!(
            text,
            "{\"format\":\"native-priors/2\"}\n{\"game\":0,\"player\":\"p1\",\"prior_ppm\":[1000000],\"request_seq\":1}\n"
        );
        // A second writer of the same name never shares the file.
        let twice = PriorsSink::create(&dir.join("attempt"), "host-1")
            .err()
            .unwrap();
        assert_eq!(
            twice.to_string(),
            "played priors: the file cannot be created"
        );
        // A directory that cannot be made (a file is in the way).
        let blocked = PriorsSink::create(&dir.join("attempt/host-1.jsonl/inside"), "x")
            .err()
            .unwrap();
        assert_eq!(
            blocked.to_string(),
            "played priors: the directory cannot be made"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_write_that_fails_fails_closed() {
        assert_eq!(
            PriorsSink::new(Box::new(Breaks { good: 0 })).err(),
            Some(PriorsError("the file cannot be written"))
        );
        let sink = PriorsSink::new(Box::new(Breaks { good: 1 })).unwrap();
        assert_eq!(
            sink.record(1, Role::Battle, 0, Player::P1, 1, &[1.0]),
            Err(PriorsError("the file cannot be written"))
        );
    }

    #[test]
    fn a_panicked_writer_is_an_error_not_a_hang() {
        let sink = Arc::new(PriorsSink::new(Box::new(Shared::default())).unwrap());
        let held = Arc::clone(&sink);
        let _ = std::thread::spawn(move || {
            let _guard = held.state.lock().unwrap();
            panic!("a writer panics");
        })
        .join();
        assert_eq!(
            sink.record(1, Role::Battle, 0, Player::P1, 1, &[1.0]),
            Err(PriorsError("a writer panicked"))
        );
    }

    #[test]
    fn the_observer_leaves_the_rest_to_the_inner_one() {
        let sink = PriorsSink::new(Box::new(Shared::default())).unwrap();
        let observer = Priored::new(Arc::new(NullObserver), sink);
        let request = Request {
            role: Role::Battle,
            request_seq: 1,
            candidates: Vec::new(),
        };
        assert_eq!(observer.digest(&request, Player::P1), NULL_DIGEST);
        assert!(observer.rows().is_none());
        assert!(observer.damage_aware().is_none());
        assert!(observer.priors().is_some());
        assert!(NullObserver.priors().is_none());
    }
}
