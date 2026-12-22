//! The native observation release identity (ADR-033 section 7): the `commit` derivation with the driver's checkout
//! rules, and `config/native-observation/bit-equality.json` with its staleness check.
//!
//! `commit` is the last commit on the first-parent line that changed a path of the commit set. The file lives
//! outside the commit set, so it is not inside the trees whose hashes it lists and the identity has no
//! self-reference. `corpus_sha256` is the SHA-256 of the JCS of that file.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::corpus::{self, CorpusFile, Kind, hex};
use crate::jcs;

/// The paths whose last first-parent change is `commit`.
pub const COMMIT_SET: [&str; 5] = [
    "crates/areneon-observe-core/",
    "crates/areneon-observe/",
    "Cargo.lock",
    "rust-toolchain.toml",
    "Cargo.toml",
];
/// The directory of the identity file, which the checkout rule also keeps clean.
pub const CONFIG_DIR: &str = "config/native-observation";
/// The identity file.
pub const FILE: &str = "config/native-observation/bit-equality.json";
/// The files whose SHA-256 the identity file lists.
pub const HASHED_FILES: [&str; 3] = ["Cargo.lock", "rust-toolchain.toml", "Cargo.toml"];
/// The two crates whose git tree hashes the identity file lists.
pub const CRATES: [&str; 2] = ["crates/areneon-observe-core", "crates/areneon-observe"];

/// Why an identity could not be derived or checked.
#[derive(Debug, PartialEq, Eq)]
pub enum IdentityError {
    /// The tree has uncommitted changes under the commit set or the config directory (the porcelain lines).
    Dirty(Vec<String>),
    /// A shallow clone: its history can give another `git log` answer.
    Shallow,
    /// No commit changed the commit set (or git answered with something else than a commit id).
    NoCommit,
    /// Git could not be run or answered with a failure.
    Git(String),
    /// A corpus problem.
    Corpus(String),
    /// A file is missing or is not what it must be.
    File(String),
}

impl fmt::Display for IdentityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IdentityError::Dirty(lines) => write!(
                f,
                "the tree is dirty over the commit set and {CONFIG_DIR}: {}",
                lines.join("; ")
            ),
            IdentityError::Shallow => {
                f.write_str("a shallow clone cannot name a release: fetch the full history")
            }
            IdentityError::NoCommit => f.write_str("no commit changed the commit set"),
            IdentityError::Git(why) => write!(f, "git: {why}"),
            IdentityError::Corpus(why) => write!(f, "corpus: {why}"),
            IdentityError::File(why) => write!(f, "file: {why}"),
        }
    }
}

impl std::error::Error for IdentityError {}

/// Git, as far as this module needs it. A fake answers in tests; [`RealGit`] runs the binary.
pub trait Git {
    /// The trimmed standard output of `git <args>`.
    ///
    /// # Errors
    /// [`IdentityError::Git`] when git cannot run or fails.
    fn run(&self, args: &[&str]) -> Result<String, IdentityError>;
}

/// `git` run in a repository directory.
pub struct RealGit {
    pub repo: PathBuf,
}

impl Git for RealGit {
    fn run(&self, args: &[&str]) -> Result<String, IdentityError> {
        let output = Command::new("git")
            .args(args)
            .current_dir(&self.repo)
            .output()
            .map_err(|e| IdentityError::Git(e.to_string()))?;
        if !output.status.success() {
            return Err(IdentityError::Git(format!(
                "git {} failed: {}",
                args.join(" "),
                String::from_utf8_lossy(&output.stderr).trim()
            )));
        }
        Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
    }
}

fn is_commit_id(text: &str) -> bool {
    text.len() == 40
        && text
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// The commit set must be clean (generation writes only the config directory, so it checks this much).
///
/// # Errors
/// [`IdentityError::Dirty`] with the porcelain lines, or a git failure.
pub fn ensure_commit_set_clean(git: &dyn Git) -> Result<(), IdentityError> {
    let mut args = vec!["status", "--porcelain", "--"];
    args.extend(COMMIT_SET);
    let out = git.run(&args)?;
    if out.is_empty() {
        Ok(())
    } else {
        Err(IdentityError::Dirty(
            out.lines().map(str::to_owned).collect(),
        ))
    }
}

/// The `commit` of a native observation release, under the driver's checkout rules: no dirty tree over the commit
/// set and the config directory, no shallow clone, and `git log -1 --first-parent` over the commit set.
///
/// # Errors
/// [`IdentityError`] naming the broken rule.
pub fn derive_commit(git: &dyn Git) -> Result<String, IdentityError> {
    if git.run(&["rev-parse", "--is-shallow-repository"])? != "false" {
        return Err(IdentityError::Shallow);
    }
    let mut status = vec!["status", "--porcelain", "--"];
    status.extend(COMMIT_SET);
    status.push(CONFIG_DIR);
    let dirty = git.run(&status)?;
    if !dirty.is_empty() {
        return Err(IdentityError::Dirty(
            dirty.lines().map(str::to_owned).collect(),
        ));
    }
    let mut log = vec!["log", "-1", "--first-parent", "--format=%H", "--"];
    log.extend(COMMIT_SET);
    let commit = git.run(&log)?;
    if is_commit_id(&commit) {
        Ok(commit)
    } else {
        Err(IdentityError::NoCommit)
    }
}

/// SHA-256 of the JCS of the identity file at `path`: the `corpus_sha256` of the policy identity.
///
/// # Errors
/// [`IdentityError::File`] when the file is missing or not canonicalisable.
pub fn corpus_sha256(path: &Path) -> Result<String, IdentityError> {
    let text = fs::read_to_string(path)
        .map_err(|e| IdentityError::File(format!("{}: {e}", path.display())))?;
    let canonical = jcs::canonicalize_str(&text).map_err(|e| IdentityError::File(e.to_string()))?;
    Ok(hex(&Sha256::digest(canonical.as_bytes())))
}

/// What the file lists besides what the tree gives: declared by the harness, not derived.
pub struct Declared {
    /// Option sets and the `encoder_version` of each (None when the Python reference is not asked, `--offline`).
    pub encoder_versions: Option<Value>,
}

/// The corpus entry of the regression recipes (ADR-033 section 3): none until the first recipe exists, so the file is
/// unchanged until then.
fn regression_entry(recipes: &[CorpusFile]) -> Option<Value> {
    if recipes.is_empty() {
        return None;
    }
    let list: Vec<Value> = recipes
        .iter()
        .map(|f| json!({"path": f.path, "sha256": f.sha256}))
        .collect();
    Some(json!({"name": "regressions", "kind": "regression-recipes", "files": list}))
}

/// The identity document of the tree at `root`: corpora, sets, pins, crate tree hashes and file hashes.
///
/// # Errors
/// [`IdentityError`] when a corpus file, a pin or a tree hash cannot be read.
pub fn build(root: &Path, git: &dyn Git, declared: &Declared) -> Result<Value, IdentityError> {
    let files = corpus::list(root).map_err(|e| IdentityError::Corpus(e.to_string()))?;
    let mut corpora = Vec::new();
    for spec in corpus::CORPORA {
        let of: Vec<&CorpusFile> = files.iter().filter(|f| f.corpus == spec.name).collect();
        let kind = match spec.kind {
            Kind::Channels => "channels",
            Kind::Golden => "golden-reduced",
            Kind::Pairs => "a2-pairs",
        };
        let list: Vec<Value> = of
            .iter()
            .map(|f| json!({"path": f.path, "sha256": f.sha256}))
            .collect();
        corpora.push(json!({"name": spec.name, "kind": kind, "files": list}));
    }
    let recipes = corpus::regressions(root).map_err(|e| IdentityError::Corpus(e.to_string()))?;
    corpora.extend(regression_entry(&recipes));
    let mut crates = serde_json::Map::new();
    for name in CRATES {
        let tree = git.run(&["rev-parse", &format!("HEAD:{name}")])?;
        crates.insert(
            (*name).rsplit('/').next().unwrap_or(name).to_owned(),
            Value::from(tree),
        );
    }
    let mut hashed = serde_json::Map::new();
    for name in HASHED_FILES {
        hashed.insert(
            (*name).to_owned(),
            Value::from(
                corpus::file_sha256(&root.join(name))
                    .map_err(|e| IdentityError::File(e.to_string()))?,
            ),
        );
    }
    let mut document = json!({
        "schema_version": 1,
        "adr": "ADR-033",
        "format": corpus::format().map_err(|e| IdentityError::Corpus(e.to_string()))?,
        "corpora": corpora,
        "feature_sets": ["probe-damage/1", "probe-damage/2"],
        "showdown_pin": git.run(&["rev-parse", "HEAD:vendor/pokemon-showdown"])?,
        "ninjask_commit": git.run(&["rev-parse", "HEAD:vendor/ninjask"])?,
        "crate_trees": Value::Object(crates),
        "file_sha256": Value::Object(hashed),
    });
    if let (Some(encoders), Some(map)) = (&declared.encoder_versions, document.as_object_mut()) {
        map.insert("encoder_versions".to_owned(), encoders.clone());
    }
    Ok(document)
}

/// The file's text: pretty printed, keys sorted, a final newline. Its identity is the JCS hash, not these bytes.
///
/// # Errors
/// [`IdentityError::File`] when the value cannot be serialised.
pub fn render(document: &Value) -> Result<String, IdentityError> {
    let sorted: Value = serde_json::from_str(
        &jcs::canonicalize(document).map_err(|e| IdentityError::File(e.to_string()))?,
    )
    .map_err(|e| IdentityError::File(e.to_string()))?;
    let mut text =
        serde_json::to_string_pretty(&sorted).map_err(|e| IdentityError::File(e.to_string()))?;
    text.push('\n');
    Ok(text)
}

fn corpus_paths(document: &Value) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for corpus in document
        .get("corpora")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        for file in corpus
            .get("files")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let path = file
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let sha = file
                .get("sha256")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            out.push((path, sha));
        }
    }
    out
}

/// The reasons the committed `stored` document is stale against a fresh `current` one (none: it is fresh).
/// `encoder_versions` is compared only when both hold it.
#[must_use]
pub fn staleness(stored: &Value, current: &Value) -> Vec<String> {
    let mut reasons = Vec::new();
    let (old, new) = (corpus_paths(stored), corpus_paths(current));
    for (path, sha) in &new {
        match old.iter().find(|(p, _)| p == path) {
            None => reasons.push(format!("corpus file not listed: {path}")),
            Some((_, was)) if was != sha => reasons.push(format!("corpus file changed: {path}")),
            Some(_) => {}
        }
    }
    for (path, _) in &old {
        if !new.iter().any(|(p, _)| p == path) {
            reasons.push(format!("listed corpus file is gone: {path}"));
        }
    }
    for key in [
        "schema_version",
        "adr",
        "format",
        "feature_sets",
        "showdown_pin",
        "ninjask_commit",
        "crate_trees",
        "file_sha256",
    ] {
        if stored.get(key) != current.get(key) {
            reasons.push(format!("{key} differs"));
        }
    }
    if let (Some(a), Some(b)) = (
        stored.get("encoder_versions"),
        current.get("encoder_versions"),
    ) && a != b
    {
        reasons.push("encoder_versions differs".to_owned());
    }
    let names = |v: &Value| {
        v.get("corpora").and_then(Value::as_array).map(|a| {
            a.iter()
                .map(|c| (c.get("name").cloned(), c.get("kind").cloned()))
                .collect::<Vec<_>>()
        })
    };
    if names(stored) != names(current) {
        reasons.push("corpora list differs".to_owned());
    }
    reasons
}

/// Check the committed file against the tree.
///
/// # Errors
/// [`IdentityError::File`] when the file is missing or unreadable; a stale file is `Ok(reasons)`.
pub fn check(
    root: &Path,
    git: &dyn Git,
    declared: &Declared,
) -> Result<Vec<String>, IdentityError> {
    let text = fs::read_to_string(root.join(FILE))
        .map_err(|e| IdentityError::File(format!("{FILE}: {e}")))?;
    let stored: Value =
        serde_json::from_str(&text).map_err(|e| IdentityError::File(format!("{FILE}: {e}")))?;
    let current = build(root, git, declared)?;
    Ok(staleness(&stored, &current))
}

/// Write the identity file for the tree. The commit set must be clean, so the tree hashes name what is written.
///
/// # Errors
/// [`IdentityError`] when the commit set is dirty or a part cannot be read or written.
pub fn generate(root: &Path, git: &dyn Git, declared: &Declared) -> Result<PathBuf, IdentityError> {
    ensure_commit_set_clean(git)?;
    let document = build(root, git, declared)?;
    let path = root.join(FILE);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| IdentityError::File(e.to_string()))?;
    }
    fs::write(&path, render(&document)?).map_err(|e| IdentityError::File(e.to_string()))?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    struct Fake {
        shallow: &'static str,
        status: String,
        log: &'static str,
        asked: RefCell<Vec<String>>,
    }

    impl Git for Fake {
        fn run(&self, args: &[&str]) -> Result<String, IdentityError> {
            self.asked.borrow_mut().push(args.join(" "));
            Ok(match args.first().copied() {
                Some("rev-parse") if args.get(1) == Some(&"--is-shallow-repository") => {
                    self.shallow.to_owned()
                }
                Some("rev-parse") => format!("tree-of-{}", args.get(1).unwrap_or(&"")),
                Some("status") => self.status.clone(),
                Some("log") => self.log.to_owned(),
                _ => return Err(IdentityError::Git("unexpected".to_owned())),
            })
        }
    }

    fn fake(shallow: &'static str, status: &str, log: &'static str) -> Fake {
        Fake {
            shallow,
            status: status.to_owned(),
            log,
            asked: RefCell::new(Vec::new()),
        }
    }

    const SHA: &str = "0123456789abcdef0123456789abcdef01234567";

    #[test]
    fn a_clean_full_clone_names_the_last_first_parent_commit_of_the_commit_set() {
        let git = fake("false", "", SHA);
        assert_eq!(derive_commit(&git).unwrap(), SHA);
        let asked = git.asked.borrow().join("\n");
        assert!(asked.contains("log -1 --first-parent --format=%H -- crates/areneon-observe-core/ crates/areneon-observe/ Cargo.lock rust-toolchain.toml Cargo.toml"));
        // the status check covers the commit set and the config directory
        assert!(asked.contains("status --porcelain -- crates/areneon-observe-core/ crates/areneon-observe/ Cargo.lock rust-toolchain.toml Cargo.toml config/native-observation"));
    }

    #[test]
    fn a_dirty_tree_a_shallow_clone_and_an_empty_history_are_refused_each_with_its_rule() {
        let dirty = derive_commit(&fake(
            "false",
            " M crates/areneon-observe/src/lib.rs\n?? config/native-observation/x",
            SHA,
        ))
        .unwrap_err();
        assert!(matches!(&dirty, IdentityError::Dirty(l) if l.len() == 2));
        assert!(dirty.to_string().contains("dirty"));
        assert_eq!(
            derive_commit(&fake("true", "", SHA)).unwrap_err(),
            IdentityError::Shallow
        );
        assert!(IdentityError::Shallow.to_string().contains("shallow"));
        assert_eq!(
            derive_commit(&fake("false", "", "")).unwrap_err(),
            IdentityError::NoCommit
        );
        assert_eq!(
            derive_commit(&fake("false", "", "not-a-commit")).unwrap_err(),
            IdentityError::NoCommit
        );
        assert_eq!(
            derive_commit(&fake(
                "false",
                "",
                "0123456789ABCDEF0123456789abcdef01234567"
            ))
            .unwrap_err(),
            IdentityError::NoCommit
        );
        // shallow is checked before anything else is asked
        let git = fake("true", " M x", SHA);
        let _ = derive_commit(&git);
        assert_eq!(git.asked.borrow().len(), 1);
    }

    #[test]
    fn generation_needs_only_the_commit_set_clean() {
        assert_eq!(ensure_commit_set_clean(&fake("false", "", SHA)), Ok(()));
        assert!(matches!(
            ensure_commit_set_clean(&fake("false", "?? Cargo.lock", SHA)),
            Err(IdentityError::Dirty(_))
        ));
    }

    #[allow(clippy::needless_pass_by_value)]
    fn doc(extra: Value) -> Value {
        let mut value = json!({
            "schema_version": 1, "adr": "ADR-033", "format": "f", "feature_sets": ["a"], "showdown_pin": "p", "ninjask_commit": "n",
            "crate_trees": {"a": "t"}, "file_sha256": {"Cargo.lock": "h"},
            "corpora": [{"name": "random", "kind": "channels", "files": [{"path": "p1", "sha256": "s1"}, {"path": "p2", "sha256": "s2"}]}],
        });
        if let (Some(map), Some(more)) = (value.as_object_mut(), extra.as_object()) {
            for (k, v) in more {
                map.insert(k.clone(), v.clone());
            }
        }
        value
    }

    #[test]
    fn staleness_names_each_kind_of_change() {
        let base = doc(json!({}));
        assert!(staleness(&base, &base).is_empty());
        let changed = doc(
            json!({"corpora": [{"name": "random", "kind": "channels", "files": [{"path": "p1", "sha256": "OTHER"}, {"path": "p3", "sha256": "s3"}]}]}),
        );
        let reasons = staleness(&base, &changed);
        assert!(reasons.contains(&"corpus file changed: p1".to_owned()));
        assert!(reasons.contains(&"corpus file not listed: p3".to_owned()));
        assert!(reasons.contains(&"listed corpus file is gone: p2".to_owned()));
        for (key, value) in [
            ("crate_trees", json!({"a": "u"})),
            ("file_sha256", json!({})),
            ("showdown_pin", json!("q")),
            ("ninjask_commit", json!("m")),
            ("feature_sets", json!([])),
            ("format", json!("g")),
            ("adr", json!("x")),
            ("schema_version", json!(2)),
        ] {
            assert_eq!(
                staleness(&base, &doc(json!({ key: value }))),
                vec![format!("{key} differs")],
                "{key}"
            );
        }
        let renamed = doc(
            json!({"corpora": [{"name": "other", "kind": "channels", "files": [{"path": "p1", "sha256": "s1"}, {"path": "p2", "sha256": "s2"}]}]}),
        );
        assert_eq!(
            staleness(&base, &renamed),
            vec!["corpora list differs".to_owned()]
        );
    }

    #[test]
    fn the_regression_corpus_is_listed_from_its_first_recipe() {
        assert!(regression_entry(&[]).is_none());
        let recipe = CorpusFile {
            corpus: "regressions",
            kind: Kind::Channels,
            path: "fixtures/native-observation/regressions/s.json".to_owned(),
            sha256: "ab".repeat(32),
        };
        let entry = regression_entry(&[recipe]).unwrap();
        assert_eq!(entry["name"], "regressions");
        assert_eq!(entry["kind"], "regression-recipes");
        assert_eq!(entry["files"][0]["sha256"], "ab".repeat(32));
    }

    #[test]
    fn encoder_versions_are_compared_only_when_both_sides_hold_them() {
        let with = doc(json!({"encoder_versions": {"x": "enc1"}}));
        assert!(staleness(&with, &doc(json!({}))).is_empty());
        assert!(staleness(&doc(json!({})), &with).is_empty());
        assert_eq!(
            staleness(&with, &doc(json!({"encoder_versions": {"x": "enc2"}}))),
            vec!["encoder_versions differs".to_owned()]
        );
    }

    #[test]
    fn the_rendered_file_is_sorted_and_its_identity_is_the_jcs_hash() {
        let text = render(&doc(json!({}))).unwrap();
        assert!(text.ends_with("}\n") && text.contains("\n  \"adr\""));
        assert!(text.find("\"adr\"").unwrap() < text.find("\"corpora\"").unwrap());
        let path =
            std::env::temp_dir().join(format!("observe-identity-{}.json", std::process::id()));
        fs::write(&path, &text).unwrap();
        let canonical = jcs::canonicalize(&doc(json!({}))).unwrap();
        assert_eq!(
            corpus_sha256(&path).unwrap(),
            hex(&Sha256::digest(canonical.as_bytes()))
        );
        // another layout of the same document has the same identity
        fs::write(&path, canonical).unwrap();
        assert_eq!(
            corpus_sha256(&path).unwrap(),
            hex(&Sha256::digest(
                jcs::canonicalize(&doc(json!({}))).unwrap().as_bytes()
            ))
        );
        fs::write(&path, "{").unwrap();
        assert!(matches!(corpus_sha256(&path), Err(IdentityError::File(_))));
        fs::remove_file(&path).unwrap();
        assert!(matches!(corpus_sha256(&path), Err(IdentityError::File(_))));
        assert!(
            IdentityError::Git("x".to_owned())
                .to_string()
                .contains("git: x")
        );
        assert!(
            IdentityError::Corpus("x".to_owned())
                .to_string()
                .contains("corpus: x")
        );
        assert!(IdentityError::NoCommit.to_string().contains("no commit"));
    }
}
