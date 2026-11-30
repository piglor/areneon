//! Scratch git repositories shared by the identity tests.
#![allow(
    dead_code,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

pub fn git(repo: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .args([
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.org",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "protocol.file.allow=always",
        ])
        .args(args)
        .current_dir(repo)
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_CONFIG_SYSTEM", "/dev/null")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "git {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_owned()
}

pub fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("observe-git-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

pub fn write(repo: &Path, path: &str, text: &str) {
    let full = repo.join(path);
    fs::create_dir_all(full.parent().unwrap()).unwrap();
    fs::write(full, text).unwrap();
}

pub fn commit_all(repo: &Path, message: &str) -> String {
    git(repo, &["add", "-A", "--", ".", ":!vendor", ":!fixtures"]);
    git(repo, &["commit", "-q", "-m", message]);
    git(repo, &["rev-parse", "HEAD"])
}

pub fn seeded(name: &str) -> PathBuf {
    let repo = scratch(name);
    git(&repo, &["init", "-q", "-b", "main"]);
    write(&repo, "Cargo.toml", "[workspace]\n");
    write(&repo, "Cargo.lock", "# lock\n");
    write(&repo, "rust-toolchain.toml", "[toolchain]\n");
    write(&repo, "crates/areneon-observe-core/src/lib.rs", "//core\n");
    write(&repo, "crates/areneon-observe/src/lib.rs", "//std\n");
    write(&repo, "README.md", "x\n");
    commit_all(&repo, "seed")
        .is_empty()
        .then(|| panic!("no commit"));
    repo
}

/// A scratch repository that holds the two crates, the three hashed files and the two gitlink pins, with the
/// repository's committed corpora linked in (untracked: the identity reads their bytes, not their history).
pub fn identity_repo(name: &str) -> PathBuf {
    let repo = seeded(name);
    let real_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap();
    std::os::unix::fs::symlink(real_root.join("fixtures"), repo.join("fixtures")).unwrap();
    for (path, sha) in [
        (
            "vendor/pokemon-showdown",
            "1111111111111111111111111111111111111111",
        ),
        ("vendor/ninjask", "2222222222222222222222222222222222222222"),
    ] {
        git(
            &repo,
            &[
                "update-index",
                "--add",
                "--cacheinfo",
                &format!("160000,{sha},{path}"),
            ],
        );
    }
    git(&repo, &["commit", "-q", "-m", "pins"]);
    repo
}
