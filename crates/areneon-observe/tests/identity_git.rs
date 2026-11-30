//! The release identity against real git repositories (ADR-033 section 7): the checkout rules, the first-parent
//! derivation and the generate / check round trip.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::fs;

mod common;
use areneon_observe::identity::{self, Declared, FILE, IdentityError, RealGit};
use common::{commit_all, git, identity_repo, scratch, seeded, write};
use serde_json::json;

#[test]
fn the_commit_is_the_last_change_of_the_commit_set_and_unrelated_commits_do_not_move_it() {
    let repo = seeded("derive");
    let seed = git(&repo, &["rev-parse", "HEAD"]);
    let real = RealGit { repo: repo.clone() };
    assert_eq!(identity::derive_commit(&real).unwrap(), seed);
    write(&repo, "README.md", "changed\n");
    write(&repo, "config/native-observation/bit-equality.json", "{}\n");
    commit_all(&repo, "unrelated");
    assert_eq!(identity::derive_commit(&real).unwrap(), seed);
    write(&repo, "crates/areneon-observe/src/lib.rs", "//std 2\n");
    let changed = commit_all(&repo, "crate");
    assert_eq!(identity::derive_commit(&real).unwrap(), changed);
    fs::remove_dir_all(&repo).unwrap();
}

#[test]
fn a_merged_side_branch_never_names_its_own_commits() {
    let repo = seeded("merge");
    git(&repo, &["checkout", "-q", "-b", "side"]);
    write(&repo, "Cargo.lock", "# lock side\n");
    let side = commit_all(&repo, "side change");
    git(&repo, &["checkout", "-q", "main"]);
    write(&repo, "README.md", "main moves\n");
    commit_all(&repo, "main moves");
    git(
        &repo,
        &["merge", "-q", "--no-ff", "-m", "merge side", "side"],
    );
    let merge = git(&repo, &["rev-parse", "HEAD"]);
    let derived = identity::derive_commit(&RealGit { repo: repo.clone() }).unwrap();
    assert_eq!(derived, merge);
    assert_ne!(derived, side);
    fs::remove_dir_all(&repo).unwrap();
}

#[test]
fn a_dirty_commit_set_or_config_directory_and_a_shallow_clone_are_refused() {
    let repo = seeded("rules");
    let real = RealGit { repo: repo.clone() };
    write(
        &repo,
        "crates/areneon-observe-core/src/new.rs",
        "//untracked\n",
    );
    assert!(matches!(identity::derive_commit(&real), Err(IdentityError::Dirty(l)) if l.len() == 1));
    fs::remove_file(repo.join("crates/areneon-observe-core/src/new.rs")).unwrap();
    write(&repo, "config/native-observation/stale.json", "{}\n");
    assert!(matches!(
        identity::derive_commit(&real),
        Err(IdentityError::Dirty(_))
    ));
    // generation tolerates the config directory being dirty (it writes there), not the commit set
    assert_eq!(identity::ensure_commit_set_clean(&real), Ok(()));
    fs::remove_file(repo.join("config/native-observation/stale.json")).unwrap();
    write(&repo, "Cargo.lock", "# edited\n");
    assert!(matches!(
        identity::ensure_commit_set_clean(&real),
        Err(IdentityError::Dirty(_))
    ));
    git(&repo, &["checkout", "-q", "--", "Cargo.lock"]);
    write(&repo, "README.md", "unrelated edit is fine\n");
    assert!(identity::derive_commit(&real).is_ok());
    // a second commit so a depth-1 clone really is shallow
    commit_all(&repo, "second");
    let shallow = scratch("shallow");
    fs::remove_dir_all(&shallow).unwrap();
    git(
        &repo,
        &[
            "clone",
            "-q",
            "--depth",
            "1",
            &format!("file://{}", repo.display()),
            shallow.to_str().unwrap(),
        ],
    );
    assert_eq!(
        identity::derive_commit(&RealGit {
            repo: shallow.clone()
        }),
        Err(IdentityError::Shallow)
    );
    fs::remove_dir_all(&shallow).unwrap();
    fs::remove_dir_all(&repo).unwrap();
}

#[test]
fn git_failures_are_typed() {
    let nowhere = scratch("nowhere");
    let real = RealGit {
        repo: nowhere.clone(),
    };
    let error = identity::derive_commit(&real).unwrap_err();
    assert!(
        matches!(&error, IdentityError::Git(why) if why.contains("rev-parse")),
        "{error}"
    );
    let missing = RealGit {
        repo: nowhere.join("absent"),
    };
    assert!(matches!(
        identity::derive_commit(&missing),
        Err(IdentityError::Git(_))
    ));
    fs::remove_dir_all(&nowhere).unwrap();
}

#[test]
fn generate_then_check_is_fresh_and_each_kind_of_change_makes_it_stale() {
    let repo = identity_repo("roundtrip");
    let real = RealGit { repo: repo.clone() };
    let declared = Declared {
        encoder_versions: Some(json!({"harness-default": "enc1"})),
    };
    let path = identity::generate(&repo, &real, &declared).unwrap();
    assert_eq!(path, repo.join(FILE));
    let text = fs::read_to_string(&path).unwrap();
    let document: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(
        document["showdown_pin"],
        "1111111111111111111111111111111111111111"
    );
    assert_eq!(
        document["ninjask_commit"],
        "2222222222222222222222222222222222222222"
    );
    assert_eq!(
        document["crate_trees"]["areneon-observe"]
            .as_str()
            .unwrap()
            .len(),
        40
    );
    assert_eq!(document["corpora"].as_array().unwrap().len(), 10);
    assert_eq!(
        identity::check(&repo, &real, &declared).unwrap(),
        Vec::<String>::new()
    );
    // the offline form leaves the encoder versions out and still finds the file fresh
    assert!(
        identity::check(
            &repo,
            &real,
            &Declared {
                encoder_versions: None
            }
        )
        .unwrap()
        .is_empty()
    );
    // the file's identity does not depend on a rewrite of it
    let first = identity::corpus_sha256(&path).unwrap();
    identity::generate(&repo, &real, &declared).unwrap();
    assert_eq!(identity::corpus_sha256(&path).unwrap(), first);
    // committing the file moves no commit-set tree: still fresh
    commit_all(&repo, "identity");
    assert!(identity::check(&repo, &real, &declared).unwrap().is_empty());
    // a crate change committed without regenerating is stale
    write(
        &repo,
        "crates/areneon-observe-core/src/lib.rs",
        "//core 2\n",
    );
    commit_all(&repo, "crate change");
    assert_eq!(
        identity::check(&repo, &real, &declared).unwrap(),
        vec!["crate_trees differs".to_owned()]
    );
    // so is a lock change, and a different encoder version
    identity::generate(&repo, &real, &declared).unwrap();
    commit_all(&repo, "regenerated");
    write(&repo, "Cargo.lock", "# lock 2\n");
    commit_all(&repo, "lock");
    assert_eq!(
        identity::check(&repo, &real, &declared).unwrap(),
        vec!["file_sha256 differs".to_owned()]
    );
    identity::generate(&repo, &real, &declared).unwrap();
    let other = Declared {
        encoder_versions: Some(json!({"harness-default": "enc2"})),
    };
    assert_eq!(
        identity::check(&repo, &real, &other).unwrap(),
        vec!["encoder_versions differs".to_owned()]
    );
    fs::remove_dir_all(&repo).unwrap();
}

#[test]
fn generate_refuses_a_dirty_commit_set_and_check_a_missing_file() {
    let repo = identity_repo("refusals");
    let real = RealGit { repo: repo.clone() };
    let declared = Declared {
        encoder_versions: None,
    };
    assert!(matches!(
        identity::check(&repo, &real, &declared),
        Err(IdentityError::File(_))
    ));
    write(&repo, "crates/areneon-observe/src/lib.rs", "//dirty\n");
    assert!(matches!(
        identity::generate(&repo, &real, &declared),
        Err(IdentityError::Dirty(_))
    ));
    assert!(!repo.join(FILE).exists());
    git(&repo, &["checkout", "-q", "--", "."]);
    write(&repo, FILE, "{");
    assert!(matches!(
        identity::check(&repo, &real, &declared),
        Err(IdentityError::File(_))
    ));
    fs::remove_dir_all(&repo).unwrap();
}
