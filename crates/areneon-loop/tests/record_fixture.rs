//! One fake-engine game as a `NativeGameRecord` (a refusal and a scripted seat in it), committed as
//! `fixtures/native-loop/fake-record.json`: the TypeScript reader (`native-episode.ts`) takes its shape
//! from the same file (`native-loop-record.test.ts`). Rewrite with `ARENEON_UPDATE_GOLDEN=1`.

use std::path::PathBuf;
use std::sync::Arc;

use areneon_loop::fake::{FakeEngine, FakePolicy};
use areneon_loop::plan::{PlanEntry, Scripted, SeatKind};
use areneon_loop::policy::{DEFAULT_BUCKETS, NullObserver};
use areneon_loop::wave::{Config, RecordMode, SamplingMode, run};

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/native-loop/fake-record.json")
}

fn the_record() -> String {
    let cfg = Arc::new(Config {
        policy_id: "policy:fixture".to_owned(),
        sampling: SamplingMode::Sample {
            truncation_min_ppm: None,
        },
        buckets: DEFAULT_BUCKETS.to_vec(),
        record: RecordMode::Full,
        observer: Arc::new(NullObserver),
    });
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .stack_size(16 << 20)
        .build()
        .unwrap();
    for index in 0..200_u32 {
        let entry = Arc::new(PlanEntry {
            index,
            seed: format!("sodium,{index:032x}"),
            attempt: 0,
            ledger_hash: "ledger".to_owned(),
            team_indices: [0, 1],
            team_hashes: ["team-a".to_owned(), "team-b".to_owned()],
            seats: [SeatKind::Policy, SeatKind::Scripted(Scripted::ActorRule)],
        });
        let result = run(&pool, &cfg, &[entry], 1, FakeEngine::new, &mut FakePolicy).unwrap();
        let record = &result.records[0];
        if record.choices.iter().any(|c| c.refused.is_some()) {
            return record.to_json().jcs();
        }
    }
    panic!("no fixture game holds a refusal");
}

#[test]
fn the_committed_record_is_the_loops_output() {
    let want = the_record();
    if std::env::var_os("ARENEON_UPDATE_GOLDEN").is_some() {
        std::fs::write(fixture_path(), format!("{want}\n")).unwrap();
    }
    let have = std::fs::read_to_string(fixture_path())
        .expect("run with ARENEON_UPDATE_GOLDEN=1 to write it");
    assert_eq!(have.trim_end(), want);
}
