//! `bit-equality`: the release identity and the harness from the command line.
//!
//! ```text
//! bit-equality generate [--offline]      write config/native-observation/bit-equality.json
//! bit-equality check [--offline]         exit 1 when the committed file is stale
//! bit-equality commit                    print the release `commit` and `corpus_sha256` (the driver's start rules)
//! bit-equality self-run [--per-corpus N | --all] [--views a,b] [--rust] [--fresh DIR]... [--shard I/N]
//!                                        run each reference against itself (--rust: against the Rust slot);
//!                                        --all takes every file of every corpus, --fresh adds the battle files of a
//!                                        directory below the repository root as the corpus `fresh` (the sweeps, #1591);
//!                                        --shard I/N runs the jobs whose position is I modulo N, so N runs split a view
//! ```
//!
//! `--offline` leaves the Python reference out (the `encoder_versions` field). Exit codes: 0 fine, 1 refused or
//! stale or a difference found, 2 usage or a failure to run.

use std::io::Write;
use std::path::Path;

use areneon_observe_core::View;

use crate::corpus;
use crate::harness::{self, Driver};
use crate::history_driver::RustDriver;
use crate::identity::{self, Declared, RealGit};
use crate::references;

const USAGE: &str = "usage: bit-equality generate|check [--offline] | commit | self-run [--per-corpus N | --all] [--views a,b] [--rust] [--fresh DIR]... [--shard I/N]";

struct Flags {
    offline: bool,
    rust: bool,
    per_corpus: Option<usize>,
    views: Vec<View>,
    fresh: Vec<String>,
    /// `(index, count)`: only the jobs whose position is `index` modulo `count`.
    shard: Option<(usize, usize)>,
}

fn flags(args: &[String]) -> Result<Flags, String> {
    let mut parsed = Flags {
        offline: false,
        rust: false,
        per_corpus: Some(1),
        views: View::ALL.to_vec(),
        fresh: Vec::new(),
        shard: None,
    };
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--offline" => parsed.offline = true,
            "--rust" => parsed.rust = true,
            "--all" => parsed.per_corpus = None,
            "--shard" => parsed.shard = Some(shard(iter.next().ok_or("--shard needs a value")?)?),
            "--fresh" => parsed
                .fresh
                .push(iter.next().ok_or("--fresh needs a value")?.clone()),
            "--per-corpus" => {
                let value = iter.next().ok_or("--per-corpus needs a value")?;
                parsed.per_corpus = Some(
                    value
                        .parse()
                        .map_err(|_| format!("--per-corpus: not a count: {value}"))?,
                );
            }
            "--views" => {
                parsed.views =
                    references::parse_views(iter.next().ok_or("--views needs a value")?)?;
            }
            other => return Err(format!("unknown flag {other}")),
        }
    }
    Ok(parsed)
}

/// `I/N` with `I < N`.
fn shard(text: &str) -> Result<(usize, usize), String> {
    let bad = || format!("--shard: not I/N with I below N: {text}");
    let (index, count) = text.split_once('/').ok_or_else(bad)?;
    let index: usize = index.parse().map_err(|_| bad())?;
    let count: usize = count.parse().map_err(|_| bad())?;
    if index < count {
        Ok((index, count))
    } else {
        Err(bad())
    }
}

fn declared(root: &Path, offline: bool) -> Result<Declared, String> {
    if offline {
        return Ok(Declared {
            encoder_versions: None,
        });
    }
    references::encoder_versions(root)
        .map(|v| Declared {
            encoder_versions: Some(v),
        })
        .map_err(|e| e.to_string())
}

/// Run the command line `args` (without the program name) in the repository `root`.
pub fn run(args: &[String], root: &Path, out: &mut dyn Write, err: &mut dyn Write) -> u8 {
    let Some((command, rest)) = args.split_first() else {
        let _ = writeln!(err, "{USAGE}");
        return 2;
    };
    let parsed = match flags(rest) {
        Ok(parsed) => parsed,
        Err(why) => {
            let _ = writeln!(err, "{why}\n{USAGE}");
            return 2;
        }
    };
    let git = RealGit {
        repo: root.to_path_buf(),
    };
    match command.as_str() {
        "generate" => match declared(root, parsed.offline)
            .and_then(|d| identity::generate(root, &git, &d).map_err(|e| e.to_string()))
        {
            Ok(path) => {
                let _ = writeln!(out, "wrote {}", path.display());
                0
            }
            Err(why) => {
                let _ = writeln!(err, "{why}");
                1
            }
        },
        "check" => match declared(root, parsed.offline)
            .and_then(|d| identity::check(root, &git, &d).map_err(|e| e.to_string()))
        {
            Ok(reasons) if reasons.is_empty() => {
                let _ = writeln!(out, "{} is fresh", identity::FILE);
                0
            }
            Ok(reasons) => {
                let _ = writeln!(
                    err,
                    "{} is stale; regenerate it with `bit-equality generate`:",
                    identity::FILE
                );
                for reason in reasons {
                    let _ = writeln!(err, "  {reason}");
                }
                1
            }
            Err(why) => {
                let _ = writeln!(err, "{why}");
                2
            }
        },
        "commit" => match identity::derive_commit(&git).and_then(|commit| {
            identity::corpus_sha256(&root.join(identity::FILE)).map(|hash| (commit, hash))
        }) {
            Ok((commit, hash)) => {
                let _ = writeln!(out, "commit {commit}\ncorpus_sha256 {hash}");
                0
            }
            Err(why) => {
                let _ = writeln!(err, "{why}");
                1
            }
        },
        "self-run" => self_run(root, &parsed, out, err, &real_reference),
        other => {
            let _ = writeln!(err, "unknown command {other}\n{USAGE}");
            2
        }
    }
}

/// How a view's reference is made: the real subprocess drivers, or a stand-in in tests.
type MakeReference<'a> = &'a dyn Fn(&Path, View) -> Box<dyn Driver>;

fn real_reference(root: &Path, view: View) -> Box<dyn Driver> {
    Box::new(references::reference(root, view))
}

fn self_run(
    root: &Path,
    flags: &Flags,
    out: &mut dyn Write,
    err: &mut dyn Write,
    reference: MakeReference<'_>,
) -> u8 {
    let mut files = match corpus::list(root) {
        Ok(files) => files,
        Err(why) => {
            let _ = writeln!(err, "{why}");
            return 2;
        }
    };
    for dir in &flags.fresh {
        match corpus::list_dir(root, dir) {
            Ok(fresh) => files.extend(fresh),
            Err(why) => {
                let _ = writeln!(err, "{why}");
                return 2;
            }
        }
    }
    let mut worst = 0;
    for view in &flags.views {
        let mut jobs = corpus::jobs(&files, &[*view], flags.per_corpus);
        if let Some((index, count)) = flags.shard {
            let mut position = 0;
            jobs.retain(|_| {
                let keep = position % count == index;
                position += 1;
                keep
            });
        }
        let left = reference(root, *view);
        let report = if flags.rust {
            match RustDriver::load(root) {
                Ok(rust) => harness::run_all(left.as_ref(), &rust, &jobs),
                Err(why) => {
                    let _ = writeln!(err, "{why}");
                    return 2;
                }
            }
        } else {
            let right = reference(root, *view);
            harness::run_all(left.as_ref(), right.as_ref(), &jobs)
        };
        let _ = write!(out, "{}: {}", view.name(), report.render());
        // A run passes only with at least one equal comparison and no difference or failure, so an
        // all-NotPorted run (the stub, A0) can never exit 0.
        if !report.passed() {
            worst = 1;
        }
    }
    worst
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    fn go(args: &[&str]) -> (u8, String, String) {
        let args: Vec<String> = args.iter().map(|a| (*a).to_owned()).collect();
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let code = run(
            &args,
            &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."),
            &mut out,
            &mut err,
        );
        (
            code,
            String::from_utf8(out).unwrap(),
            String::from_utf8(err).unwrap(),
        )
    }

    #[test]
    fn usage_errors_exit_two_and_say_why() {
        for (args, why) in [
            (vec![], "usage"),
            (vec!["bogus"], "unknown command bogus"),
            (vec!["check", "--bogus"], "unknown flag --bogus"),
            (vec!["self-run", "--per-corpus"], "needs a value"),
            (vec!["self-run", "--per-corpus", "x"], "not a count"),
            (vec!["self-run", "--views"], "needs a value"),
            (vec!["self-run", "--views", "nope"], "unknown view nope"),
            (vec!["self-run", "--fresh"], "--fresh needs a value"),
            (vec!["self-run", "--shard"], "--shard needs a value"),
            (vec!["self-run", "--shard", "2/2"], "not I/N"),
            (vec!["self-run", "--shard", "x"], "not I/N"),
            (vec!["self-run", "--shard", "a/3"], "not I/N"),
            (vec!["self-run", "--shard", "1/b"], "not I/N"),
        ] {
            let (code, _, err) = go(&args);
            assert_eq!(code, 2, "{args:?}");
            assert!(err.contains(why), "{args:?}: {err}");
        }
    }

    #[test]
    fn flags_parse() {
        let parsed = flags(&[
            "--offline".to_owned(),
            "--rust".to_owned(),
            "--per-corpus".to_owned(),
            "3".to_owned(),
            "--views".to_owned(),
            "reducer".to_owned(),
            "--fresh".to_owned(),
            "a/b".to_owned(),
            "--fresh".to_owned(),
            "c".to_owned(),
        ])
        .unwrap();
        assert_eq!(parsed.fresh, vec!["a/b".to_owned(), "c".to_owned()]);
        assert_eq!(parsed.shard, None);
        let sharded = flags(&["--shard".to_owned(), "1/3".to_owned()]).unwrap();
        assert_eq!(sharded.shard, Some((1, 3)));
        assert!(parsed.offline && parsed.rust);
        assert_eq!(
            (parsed.per_corpus, parsed.views),
            (Some(3), vec![View::Reducer])
        );
        assert_eq!(flags(&[]).unwrap().views.len(), 7);
        assert_eq!(flags(&[]).unwrap().per_corpus, Some(1));
        assert_eq!(flags(&["--all".to_owned()]).unwrap().per_corpus, None);
    }

    struct Fixed(&'static str);
    impl Driver for Fixed {
        fn name(&self) -> String {
            "fixed".to_owned()
        }
        fn run(&self, _: &harness::Job) -> Result<String, harness::HarnessError> {
            Ok(self.0.to_owned())
        }
    }

    fn run_self(rust: bool, answer: &'static str) -> (u8, String) {
        let flags = Flags {
            offline: true,
            rust,
            per_corpus: Some(1),
            views: vec![View::Reducer],
            fresh: Vec::new(),
            shard: None,
        };
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let make = move |_: &Path, _: View| -> Box<dyn Driver> { Box::new(Fixed(answer)) };
        let code = self_run(&root, &flags, &mut out, &mut err, &make);
        (code, String::from_utf8(out).unwrap())
    }

    #[test]
    fn self_run_passes_on_equal_answers_and_fails_on_none_or_a_missing_corpus() {
        let (code, out) = run_self(false, "{\"index\":1,\"value\":1}\n");
        assert_eq!(code, 0, "{out}");
        assert!(out.starts_with("reducer: equal "), "{out}");
        // a malformed answer is a difference even against itself
        let (code, out) = run_self(false, "not json\n");
        assert_eq!(code, 1, "{out}");
        // against the stub nothing is ported: that never passes
        let (code, out) = run_self(true, "{\"index\":1,\"value\":1}\n");
        assert_eq!(code, 1);
        assert!(out.contains("not ported "), "{out}");
        let flags = Flags {
            offline: true,
            rust: false,
            per_corpus: Some(1),
            views: vec![View::Reducer],
            fresh: Vec::new(),
            shard: None,
        };
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let make = |_: &Path, _: View| -> Box<dyn Driver> { Box::new(Fixed("")) };
        assert_eq!(
            self_run(Path::new("/nowhere"), &flags, &mut out, &mut err, &make),
            2
        );
    }

    #[test]
    fn a_fresh_directory_adds_its_battles_to_the_run_and_a_bad_one_exits_two() {
        struct Counting(std::rc::Rc<std::cell::RefCell<Vec<String>>>);
        impl Driver for Counting {
            fn name(&self) -> String {
                "counting".to_owned()
            }
            fn run(&self, job: &harness::Job) -> Result<String, harness::HarnessError> {
                self.0.borrow_mut().push(job.file.clone());
                Ok("{\"index\":1,\"value\":1}\n".to_owned())
            }
        }
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let relative = format!("target/observe-cli-fresh-{}", std::process::id());
        let dir = root.join(&relative);
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("f1.json"), "{}").unwrap();
        let seen = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let flags = Flags {
            offline: true,
            rust: false,
            per_corpus: Some(1),
            views: vec![View::Reducer],
            fresh: vec![relative.clone()],
            shard: None,
        };
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let shared = std::rc::Rc::clone(&seen);
        let make = move |_: &Path, _: View| -> Box<dyn Driver> {
            Box::new(Counting(std::rc::Rc::clone(&shared)))
        };
        assert_eq!(self_run(&root, &flags, &mut out, &mut err, &make), 0);
        let wanted = format!("{relative}/f1.json");
        assert!(seen.borrow().contains(&wanted));
        let bad = Flags {
            fresh: vec!["../outside".to_owned()],
            ..flags
        };
        assert_eq!(self_run(&root, &bad, &mut out, &mut err, &make), 2);
        assert!(
            String::from_utf8(err)
                .unwrap()
                .contains("below the repository root")
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn shards_split_a_view_s_jobs_without_overlap_or_loss() {
        struct Recording(std::rc::Rc<std::cell::RefCell<Vec<String>>>);
        impl Driver for Recording {
            fn name(&self) -> String {
                "recording".to_owned()
            }
            fn run(&self, job: &harness::Job) -> Result<String, harness::HarnessError> {
                self.0
                    .borrow_mut()
                    .push(format!("{} {}", job.file, job.seat));
                Ok("{\"index\":1,\"value\":1}\n".to_owned())
            }
        }
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let run_shard = |shard: Option<(usize, usize)>| {
            let seen = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
            let shared = std::rc::Rc::clone(&seen);
            let make = move |_: &Path, _: View| -> Box<dyn Driver> {
                Box::new(Recording(std::rc::Rc::clone(&shared)))
            };
            let flags = Flags {
                offline: true,
                rust: false,
                per_corpus: None,
                views: vec![View::Reducer],
                fresh: Vec::new(),
                shard,
            };
            let (mut out, mut err) = (Vec::new(), Vec::new());
            assert_eq!(self_run(&root, &flags, &mut out, &mut err, &make), 0);
            let mut jobs = seen.borrow().clone();
            jobs.sort();
            jobs
        };
        let whole = run_shard(None);
        let mut parts: Vec<String> = (0..3).flat_map(|i| run_shard(Some((i, 3)))).collect();
        parts.sort();
        assert_eq!(parts, whole);
        assert!(run_shard(Some((0, 3))).len() < whole.len());
    }

    #[test]
    fn offline_declares_nothing() {
        assert!(
            declared(Path::new("/nowhere"), true)
                .unwrap()
                .encoder_versions
                .is_none()
        );
        assert!(declared(Path::new("/nowhere"), false).is_err());
    }
}
