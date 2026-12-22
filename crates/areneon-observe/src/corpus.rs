//! The committed corpora the bit-equality harness feeds (ADR-033 section 8) and the jobs they make.

use std::fmt;
use std::fs;
use std::path::{Component, Path};

use areneon_observe_core::View;
use sha2::{Digest, Sha256};

use crate::harness::Job;

/// The format directory of every corpus: the active format's.
///
/// # Errors
/// The active regulation record is malformed.
pub fn format() -> Result<&'static str, CorpusError> {
    crate::active::format_id().map_err(CorpusError::Io)
}

/// How a corpus is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Battle files (`b<N>.json`, `battle.json`) with both seats' channels and teams.
    Channels,
    /// Golden reduced states (`reduced/*.json`).
    Golden,
    /// The A1/A2 encoder pairs file.
    Pairs,
}

/// A corpus: a name, where it lives under `fixtures/showdown/<format>/`, and how it is read.
#[derive(Clone, Copy, Debug)]
pub struct Spec {
    pub name: &'static str,
    pub dir: &'static str,
    pub kind: Kind,
    /// `Some(true)` keeps only `b<digits>.json`; `Some(false)` keeps only `battle.json`; None keeps every `.json`.
    pub numbered: Option<bool>,
}

/// The corpora of ADR-033 section 8's reducer row, in report order.
pub const CORPORA: [Spec; 10] = [
    Spec {
        name: "random",
        dir: "random",
        kind: Kind::Channels,
        numbered: Some(true),
    },
    Spec {
        name: "unavailable",
        dir: "unavailable",
        kind: Kind::Channels,
        numbered: Some(true),
    },
    Spec {
        name: "illusion",
        dir: "illusion",
        kind: Kind::Channels,
        numbered: Some(false),
    },
    Spec {
        name: "transform",
        dir: "transform",
        kind: Kind::Channels,
        numbered: Some(false),
    },
    Spec {
        name: "baton-pass",
        dir: "baton-pass",
        kind: Kind::Channels,
        numbered: Some(false),
    },
    Spec {
        name: "fling",
        dir: "fling",
        kind: Kind::Channels,
        numbered: Some(false),
    },
    Spec {
        name: "revival",
        dir: "revival",
        kind: Kind::Channels,
        numbered: Some(false),
    },
    Spec {
        name: "search-fidelity",
        dir: "search-fidelity",
        kind: Kind::Channels,
        numbered: Some(true),
    },
    Spec {
        name: "reduced",
        dir: "reduced",
        kind: Kind::Golden,
        numbered: None,
    },
    Spec {
        name: "a2-pairs",
        dir: "",
        kind: Kind::Pairs,
        numbered: None,
    },
];

/// A file of a corpus with its SHA-256.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CorpusFile {
    pub corpus: &'static str,
    pub kind: Kind,
    /// Relative to the repository root, `/` separators.
    pub path: String,
    pub sha256: String,
}

/// Why the corpora could not be listed.
#[derive(Debug)]
pub enum CorpusError {
    /// A corpus directory or file is missing or unreadable.
    Io(String),
    /// A corpus holds no file: the list would silently shrink.
    Empty(&'static str),
}

impl fmt::Display for CorpusError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CorpusError::Io(why) => write!(f, "corpus: {why}"),
            CorpusError::Empty(name) => write!(f, "corpus {name} holds no file"),
        }
    }
}

impl std::error::Error for CorpusError {}

/// SHA-256 of a file's bytes, lower-case hex.
///
/// # Errors
/// [`CorpusError::Io`] when the file cannot be read.
pub fn file_sha256(path: &Path) -> Result<String, CorpusError> {
    let bytes = fs::read(path).map_err(|e| CorpusError::Io(format!("{}: {e}", path.display())))?;
    Ok(hex(&Sha256::digest(bytes)))
}

/// Lower-case hex of bytes.
#[must_use]
pub fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    bytes.iter().fold(String::new(), |mut out, b| {
        let _ = write!(out, "{b:02x}");
        out
    })
}

fn numbered(name: &str) -> bool {
    name.strip_prefix('b')
        .and_then(|rest| rest.strip_suffix(".json"))
        .is_some_and(|d| !d.is_empty() && d.bytes().all(|c| c.is_ascii_digit()))
}

fn wanted(spec: &Spec, name: &str) -> bool {
    if Path::new(name).extension().is_none_or(|e| e != "json") {
        return false;
    }
    match spec.numbered {
        Some(true) => numbered(name),
        Some(false) => name == "battle.json",
        None => true,
    }
}

/// Every file of every corpus, sorted by corpus then path, with its SHA-256.
///
/// # Errors
/// [`CorpusError`] when a directory is missing or a corpus is empty.
pub fn list(root: &Path) -> Result<Vec<CorpusFile>, CorpusError> {
    let format = format()?;
    let base = Path::new("fixtures/showdown").join(format);
    let mut out = Vec::new();
    for spec in CORPORA {
        let mut names: Vec<String> = if spec.kind == Kind::Pairs {
            vec!["a2-pairs.json".to_owned()]
        } else {
            let dir = root.join(&base).join(spec.dir);
            let entries = fs::read_dir(&dir)
                .map_err(|e| CorpusError::Io(format!("{}: {e}", dir.display())))?;
            let mut names = Vec::new();
            for entry in entries {
                let entry = entry.map_err(|e| CorpusError::Io(e.to_string()))?;
                let name = entry.file_name().to_string_lossy().into_owned();
                if wanted(&spec, &name) {
                    names.push(name);
                }
            }
            names
        };
        names.sort();
        if names.is_empty() {
            return Err(CorpusError::Empty(spec.name));
        }
        for name in names {
            let relative = if spec.dir.is_empty() {
                format!("fixtures/showdown/{format}/{name}")
            } else {
                format!("fixtures/showdown/{format}/{}/{name}", spec.dir)
            };
            let sha256 = file_sha256(&root.join(&relative))?;
            out.push(CorpusFile {
                corpus: spec.name,
                kind: spec.kind,
                path: relative,
                sha256,
            });
        }
    }
    Ok(out)
}

/// Where the regression recipes of ADR-033 section 3 live: one `<seed>.json` per fresh battle that once failed a comparison.
pub const REGRESSIONS_DIR: &str = "fixtures/native-observation/regressions";

/// The sorted names of the `.json` files of a directory.
fn json_names(dir: &Path) -> Result<Vec<String>, CorpusError> {
    let entries =
        fs::read_dir(dir).map_err(|e| CorpusError::Io(format!("{}: {e}", dir.display())))?;
    let mut names = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| CorpusError::Io(e.to_string()))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if Path::new(&name).extension().is_some_and(|e| e == "json") {
            names.push(name);
        }
    }
    names.sort();
    Ok(names)
}

/// The recipe files of the regression corpus (none when the directory does not exist yet), with their SHA-256.
///
/// The recipes are replayed by the fresh-battle script, not read by a reference, so they are listed for the release
/// identity only: the corpus file names every one.
///
/// # Errors
/// [`CorpusError::Io`] when the directory exists and cannot be read.
pub fn regressions(root: &Path) -> Result<Vec<CorpusFile>, CorpusError> {
    let dir = root.join(REGRESSIONS_DIR);
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for name in json_names(&dir)? {
        let path = format!("{REGRESSIONS_DIR}/{name}");
        let sha256 = file_sha256(&root.join(&path))?;
        out.push(CorpusFile {
            corpus: "regressions",
            kind: Kind::Channels,
            path,
            sha256,
        });
    }
    Ok(out)
}

/// The battle files of a directory inside the repository (the fresh battles of a sweep), as the corpus `fresh`.
///
/// `relative` is a path below `root` with no `..` and no root of its own, so a job's `file` stays inside the repository.
///
/// # Errors
/// [`CorpusError::Io`] for a path that is not below the root or a directory that cannot be read, and
/// [`CorpusError::Empty`] for a directory with no `.json` file: a sweep of nothing never passes.
pub fn list_dir(root: &Path, relative: &str) -> Result<Vec<CorpusFile>, CorpusError> {
    let mut parts: Vec<String> = Vec::new();
    for component in Path::new(relative).components() {
        match component {
            Component::Normal(part) => parts.push(part.to_string_lossy().into_owned()),
            Component::CurDir => {}
            _ => {
                return Err(CorpusError::Io(
                    "a fresh directory is a path below the repository root".to_owned(),
                ));
            }
        }
    }
    if parts.is_empty() {
        return Err(CorpusError::Io(
            "a fresh directory is a path below the repository root".to_owned(),
        ));
    }
    let relative = parts.join("/");
    let names = json_names(&root.join(&relative))?;
    if names.is_empty() {
        return Err(CorpusError::Empty("fresh"));
    }
    let mut out = Vec::new();
    for name in names {
        let path = format!("{relative}/{name}");
        let sha256 = file_sha256(&root.join(&path))?;
        out.push(CorpusFile {
            corpus: "fresh",
            kind: Kind::Channels,
            path,
            sha256,
        });
    }
    Ok(out)
}

/// The jobs of `files` for `views`, at most `per_corpus` files of each corpus (all when None).
#[must_use]
pub fn jobs(files: &[CorpusFile], views: &[View], per_corpus: Option<usize>) -> Vec<Job> {
    let mut taken: std::collections::BTreeMap<&'static str, usize> =
        std::collections::BTreeMap::new();
    let mut out = Vec::new();
    for file in files {
        let count = taken.entry(file.corpus).or_insert(0);
        *count += 1;
        let count = *count;
        if per_corpus.is_some_and(|limit| count > limit) {
            continue;
        }
        let (applicable, seats): (&[View], &[&str]) = match file.kind {
            Kind::Channels => (
                &[
                    View::Reducer,
                    View::Public,
                    View::WorldFacts,
                    View::HistoryFacts,
                    View::AssumedSets,
                    View::Rows,
                ],
                &["p1", "p2"],
            ),
            Kind::Golden => (&[View::Reducer], &["-"]),
            Kind::Pairs => (&[View::Encoder], &["a1", "a2"]),
        };
        for view in applicable.iter().filter(|v| views.contains(v)) {
            for seat in seats {
                out.push(Job {
                    view: *view,
                    corpus: file.corpus.to_owned(),
                    file: file.path.clone(),
                    seat: (*seat).to_owned(),
                });
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    #[test]
    fn the_committed_corpora_are_all_listed_sorted_and_hashed() {
        let files = list(&root()).unwrap();
        for spec in CORPORA {
            assert!(
                files.iter().any(|f| f.corpus == spec.name),
                "{} is empty",
                spec.name
            );
        }
        let mut sorted = files.clone();
        sorted.sort_by(|a, b| (a.corpus, &a.path).cmp(&(b.corpus, &b.path)));
        let order = |fs: &[CorpusFile]| fs.iter().map(|f| f.path.clone()).collect::<Vec<_>>();
        // Corpora keep the report order and each corpus is sorted by path.
        let per_corpus: Vec<_> = CORPORA
            .iter()
            .map(|s| {
                files
                    .iter()
                    .filter(|f| f.corpus == s.name)
                    .map(|f| f.path.clone())
                    .collect::<Vec<_>>()
            })
            .collect();
        for paths in per_corpus {
            let mut s = paths.clone();
            s.sort();
            assert_eq!(paths, s);
        }
        assert_eq!(order(&files).len(), order(&sorted).len());
        assert!(files.iter().all(|f| f.sha256.len() == 64));
        assert!(
            files
                .iter()
                .all(|f| !f.path.ends_with("manifest.json") && !f.path.contains("targets.json"))
        );
        assert!(files.iter().filter(|f| f.corpus == "random").count() >= 40);
        assert_eq!(files.iter().filter(|f| f.corpus == "a2-pairs").count(), 1);
    }

    #[test]
    fn the_name_filter_keeps_numbered_battles_only() {
        assert!(numbered("b00.json") && numbered("b100.json"));
        assert!(
            !numbered("b.json")
                && !numbered("manifest.json")
                && !numbered("b1x.json")
                && !numbered("b1.txt")
        );
        let spec = CORPORA[0];
        assert!(
            wanted(&spec, "b01.json")
                && !wanted(&spec, "manifest.json")
                && !wanted(&spec, "b01.txt")
        );
        assert!(wanted(&CORPORA[2], "battle.json") && !wanted(&CORPORA[2], "legal.json"));
        assert!(wanted(&CORPORA[8], "p1.json"));
    }

    #[test]
    fn jobs_pair_each_kind_with_its_views_and_seats() {
        let files = list(&root()).unwrap();
        let all = jobs(&files, &View::ALL, Some(1));
        let of = |c: &str| all.iter().filter(|j| j.corpus == c).count();
        assert_eq!(of("random"), 6 * 2);
        assert_eq!(of("reduced"), 1);
        assert_eq!(of("a2-pairs"), 2);
        assert!(
            all.iter()
                .filter(|j| j.view == View::Encoder)
                .all(|j| j.corpus == "a2-pairs")
        );
        let reducer_only = jobs(&files, &[View::Reducer], Some(2));
        assert!(reducer_only.iter().all(|j| j.view == View::Reducer));
        assert_eq!(
            reducer_only.iter().filter(|j| j.corpus == "random").count(),
            4
        );
        assert!(jobs(&files, &[], None).is_empty());
        assert!(
            jobs(&files, &[View::Reducer], None).len()
                > jobs(&files, &[View::Reducer], Some(1)).len()
        );
    }

    #[test]
    fn a_missing_or_empty_corpus_is_an_error_not_a_shorter_list() {
        let scratch = std::env::temp_dir().join(format!("observe-corpus-{}", std::process::id()));
        let _ = fs::remove_dir_all(&scratch);
        assert!(matches!(list(&scratch), Err(CorpusError::Io(_))));
        let base = scratch.join("fixtures/showdown").join(format().unwrap());
        for spec in CORPORA.iter().filter(|s| s.kind != Kind::Pairs) {
            fs::create_dir_all(base.join(spec.dir)).unwrap();
        }
        fs::write(base.join("a2-pairs.json"), "{}").unwrap();
        let Err(error) = list(&scratch) else {
            panic!("listed an empty corpus")
        };
        assert!(matches!(error, CorpusError::Empty("random")));
        assert_eq!(error.to_string(), "corpus random holds no file");
        assert!(
            CorpusError::Io("x".to_owned())
                .to_string()
                .starts_with("corpus: ")
        );
        let _ = fs::remove_dir_all(&scratch);
    }

    #[test]
    fn a_fresh_directory_is_listed_sorted_and_must_be_inside_the_repository() {
        let scratch = root().join(format!("target/observe-fresh-{}", std::process::id()));
        let _ = fs::remove_dir_all(&scratch);
        let relative = format!("target/observe-fresh-{}", std::process::id());
        assert!(matches!(
            list_dir(&root(), &relative),
            Err(CorpusError::Io(_))
        ));
        fs::create_dir_all(&scratch).unwrap();
        assert!(matches!(
            list_dir(&root(), &relative),
            Err(CorpusError::Empty("fresh"))
        ));
        fs::write(scratch.join("b2.json"), "{}").unwrap();
        fs::write(scratch.join("b1.json"), "{}").unwrap();
        fs::write(scratch.join("notes.txt"), "x").unwrap();
        let files = list_dir(&root(), &format!("./{relative}/")).unwrap();
        let paths: Vec<&str> = files.iter().map(|f| f.path.as_str()).collect();
        assert_eq!(
            paths,
            vec![
                format!("{relative}/b1.json").as_str(),
                format!("{relative}/b2.json").as_str()
            ]
        );
        assert!(
            files
                .iter()
                .all(|f| f.corpus == "fresh" && f.sha256.len() == 64)
        );
        for bad in ["", "..", "../x", "/etc", "a/../b"] {
            assert!(
                matches!(list_dir(&root(), bad), Err(CorpusError::Io(_))),
                "{bad}"
            );
        }
        let _ = fs::remove_dir_all(&scratch);
    }

    #[test]
    fn the_regression_recipes_are_listed_when_the_directory_exists() {
        let scratch = std::env::temp_dir().join(format!("observe-regress-{}", std::process::id()));
        let _ = fs::remove_dir_all(&scratch);
        assert!(regressions(&scratch).unwrap().is_empty());
        let dir = scratch.join(REGRESSIONS_DIR);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("seed-b.json"), "{}").unwrap();
        fs::write(dir.join("seed-a.json"), "{}").unwrap();
        fs::write(dir.join("README.md"), "x").unwrap();
        let files = regressions(&scratch).unwrap();
        let paths: Vec<&str> = files.iter().map(|f| f.path.as_str()).collect();
        assert_eq!(
            paths,
            vec![
                "fixtures/native-observation/regressions/seed-a.json",
                "fixtures/native-observation/regressions/seed-b.json"
            ]
        );
        assert!(files.iter().all(|f| f.corpus == "regressions"));
        let _ = fs::remove_dir_all(&scratch);
    }

    #[test]
    fn hex_and_file_hashes() {
        assert_eq!(hex(&[0, 15, 255]), "000fff");
        let path = std::env::temp_dir().join(format!("observe-hash-{}", std::process::id()));
        fs::write(&path, b"abc").unwrap();
        assert_eq!(
            file_sha256(&path).unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        fs::remove_file(&path).unwrap();
        assert!(file_sha256(&path).is_err());
    }
}
