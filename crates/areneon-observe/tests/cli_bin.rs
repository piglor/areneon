//! The `bit-equality` binary, run for real in a scratch repository (`ARENEON_ROOT`).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use std::fs;
use std::process::{Command, Output};

use common::{commit_all, git, identity_repo, write};

fn bin(root: &std::path::Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_bit-equality"))
        .args(args)
        .env("ARENEON_ROOT", root)
        .output()
        .unwrap()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

#[test]
fn generate_check_and_commit_follow_the_checkout_rules() {
    let repo = identity_repo("bin");
    // no file yet: check cannot run
    assert_eq!(bin(&repo, &["check", "--offline"]).status.code(), Some(2));
    let made = bin(&repo, &["generate", "--offline"]);
    assert_eq!(made.status.code(), Some(0), "{}", text(&made.stderr));
    assert!(text(&made.stdout).contains("bit-equality.json"));
    let fresh = bin(&repo, &["check", "--offline"]);
    assert_eq!(fresh.status.code(), Some(0));
    assert!(text(&fresh.stdout).contains("is fresh"));
    // the identity file is untracked and dirty: `commit` refuses until it is committed
    let refused = bin(&repo, &["commit"]);
    assert_eq!(refused.status.code(), Some(1));
    assert!(text(&refused.stderr).contains("dirty"));
    let seed = commit_all(&repo, "identity file");
    let ok = bin(&repo, &["commit"]);
    assert_eq!(ok.status.code(), Some(0), "{}", text(&ok.stderr));
    let out = text(&ok.stdout);
    assert!(out.contains("corpus_sha256 "), "{out}");
    // the commit is the last change of the commit set: the seed commit of the crates, not the identity commit
    assert!(!out.contains(&seed));
    // a crate change without regenerating is stale
    write(&repo, "crates/areneon-observe/src/lib.rs", "//changed\n");
    commit_all(&repo, "crate");
    let stale = bin(&repo, &["check", "--offline"]);
    assert_eq!(stale.status.code(), Some(1));
    assert!(text(&stale.stderr).contains("crate_trees differs"));
    // generation refuses a dirty commit set
    write(&repo, "Cargo.lock", "# dirty\n");
    let dirty = bin(&repo, &["generate", "--offline"]);
    assert_eq!(dirty.status.code(), Some(1));
    assert!(text(&dirty.stderr).contains("dirty"));
    git(&repo, &["checkout", "-q", "--", "Cargo.lock"]);
    // unknown commands and flags are usage errors
    assert_eq!(bin(&repo, &["bogus"]).status.code(), Some(2));
    assert_eq!(bin(&repo, &[]).status.code(), Some(2));
    fs::remove_dir_all(&repo).unwrap();
}

#[test]
fn a_full_generate_asks_the_python_reference_and_fails_when_it_cannot_run() {
    let repo = identity_repo("python");
    // the scratch repository has no `scripts/` package, so the reference fails: generation reports it and writes nothing
    let out = bin(&repo, &["generate"]);
    assert_eq!(out.status.code(), Some(1));
    assert!(
        !repo
            .join("config/native-observation/bit-equality.json")
            .exists()
    );
    fs::remove_dir_all(&repo).unwrap();
}

#[test]
fn self_run_reports_a_missing_reference_as_a_failure() {
    let repo = identity_repo("selfrun");
    // the scratch repository links the real corpora, but its references do not exist: the left driver fails, which is a failure, not a pass
    let out = bin(
        &repo,
        &[
            "self-run",
            "--views",
            "reducer",
            "--per-corpus",
            "1",
            "--rust",
        ],
    );
    assert_eq!(out.status.code(), Some(1));
    assert!(text(&out.stdout).contains("reducer: "));
    fs::remove_dir_all(&repo).unwrap();
}
