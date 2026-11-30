//! The harness over the real references (ADR-033 section 8): each reference against itself, and a planted
//! difference in every comparison. These tests need `uv`, `node` and the built Showdown, so they run only when
//! `ARENEON_REQUIRE_REFERENCES=1` (`make native-observation-harness`); the harness logic itself is tested without
//! them in `src/harness.rs`.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::path::PathBuf;

use areneon_observe::corpus::{self, CorpusFile};
use areneon_observe::harness::{
    self, Driver, HarnessError, Job, Outcome, Plant, PlantedDriver, Verdict,
};
use areneon_observe::references;
use areneon_observe_core::View;

fn enabled() -> bool {
    std::env::var("ARENEON_REQUIRE_REFERENCES").is_ok_and(|v| v == "1")
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

struct Recorded(String);

impl Driver for Recorded {
    fn name(&self) -> String {
        "recorded".to_owned()
    }
    fn run(&self, _: &Job) -> Result<String, HarnessError> {
        Ok(self.0.clone())
    }
}

/// A small, representative slice: a random battle, the Illusion and Transform battles, the golden states and the pairs.
fn slice() -> Vec<CorpusFile> {
    let all = corpus::list(&root()).unwrap();
    let mut out: Vec<CorpusFile> = Vec::new();
    for name in ["random", "illusion", "transform", "reduced", "a2-pairs"] {
        out.extend(all.iter().filter(|f| f.corpus == name).take(1).cloned());
    }
    out
}

#[test]
fn every_reference_agrees_with_itself_on_every_view() {
    if !enabled() {
        eprintln!("skipped: ARENEON_REQUIRE_REFERENCES is not 1");
        return;
    }
    let root = root();
    let files = slice();
    for view in View::ALL {
        let jobs = corpus::jobs(&files, &[view], Some(1));
        assert!(!jobs.is_empty(), "no job for {}", view.name());
        let left = references::reference(&root, view);
        let right = references::reference(&root, view);
        let report = harness::run_all(&left, &right, &jobs);
        assert!(report.passed(), "{}: {}", view.name(), report.render());
        assert_eq!(report.not_ported(), 0);
    }
}

#[test]
fn a_planted_difference_is_found_in_every_comparison() {
    if !enabled() {
        eprintln!("skipped: ARENEON_REQUIRE_REFERENCES is not 1");
        return;
    }
    let root = root();
    let files = slice();
    for view in View::ALL {
        let job = corpus::jobs(&files, &[view], Some(1))
            .into_iter()
            .next()
            .unwrap();
        let real = references::reference(&root, view).run(&job).unwrap();
        assert!(real.lines().count() >= 1, "{} gave no record", view.name());
        for plant in [
            Plant::Value,
            Plant::Refusal,
            Plant::Index,
            Plant::AddRecord,
            Plant::DropLast,
        ] {
            // a single-record answer cannot lose "the last record" and still have one to compare against
            if plant == Plant::DropLast && real.lines().count() < 2 {
                continue;
            }
            let outcome = harness::run_job(
                &Recorded(real.clone()),
                &PlantedDriver {
                    inner: &Recorded(real.clone()),
                    plant,
                },
                &job,
            );
            assert!(
                matches!(outcome, Outcome::Compared(Verdict::Differs(_))),
                "{} {plant:?} was not seen: {outcome:?}",
                view.name()
            );
        }
        // and the unplanted answer is equal to itself
        let same = harness::run_job(&Recorded(real.clone()), &Recorded(real), &job);
        assert!(matches!(same, Outcome::Compared(Verdict::Equal { .. })));
    }
}

#[test]
fn the_rust_stub_is_not_ported_for_any_view_so_no_view_passes_by_it() {
    let root = root();
    let files = corpus::list(&root).unwrap();
    let jobs = corpus::jobs(&files, &View::ALL, Some(1));
    let report = harness::run_all(&Recorded(String::new()), &harness::StubDriver, &jobs);
    assert_eq!(report.not_ported(), jobs.len());
    assert!(!report.passed());
}
