//! `bit-equality`: the release identity and the harness from the command line.
//!
//! ```text
//! bit-equality generate [--offline]      write config/native-observation/bit-equality.json
//! bit-equality check [--offline]         exit 1 when the committed file is stale
//! bit-equality commit                    print the release `commit` and `corpus_sha256` (the driver's start rules)
//! bit-equality self-run [--per-corpus N] [--views a,b] [--rust]
//!                                        run each reference against itself (--rust: against the Rust stub)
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

const USAGE: &str = "usage: bit-equality generate|check [--offline] | commit | self-run [--per-corpus N] [--views a,b] [--rust]";

struct Flags {
    offline: bool,
    rust: bool,
    per_corpus: Option<usize>,
    views: Vec<View>,
}

fn flags(args: &[String]) -> Result<Flags, String> {
    let mut parsed = Flags {
        offline: false,
        rust: false,
        per_corpus: Some(1),
        views: View::ALL.to_vec(),
    };
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--offline" => parsed.offline = true,
            "--rust" => parsed.rust = true,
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
    let files = match corpus::list(root) {
        Ok(files) => files,
        Err(why) => {
            let _ = writeln!(err, "{why}");
            return 2;
        }
    };
    let mut worst = 0;
    for view in &flags.views {
        let jobs = corpus::jobs(&files, &[*view], flags.per_corpus);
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
        ])
        .unwrap();
        assert!(parsed.offline && parsed.rust);
        assert_eq!(
            (parsed.per_corpus, parsed.views),
            (Some(3), vec![View::Reducer])
        );
        assert_eq!(flags(&[]).unwrap().views.len(), 7);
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
        };
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let make = |_: &Path, _: View| -> Box<dyn Driver> { Box::new(Fixed("")) };
        assert_eq!(
            self_run(Path::new("/nowhere"), &flags, &mut out, &mut err, &make),
            2
        );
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
