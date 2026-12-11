//! The bit-equality harness (ADR-033 sections 3 and 8): drivers, records and the comparison.
//!
//! A [`Driver`] answers a [`Job`] (one view over one corpus file and seat) with JSON Lines records, the
//! contract every reference driver and, later, the Rust twin speak:
//!
//! ```text
//! {"index": <line index>, "value": <the view at that point>}
//! {"index": <line index>, "refusal": {"class": "...", "message": "...", "line": <line index or null>}}
//! ```
//!
//! [`compare`] holds two answers equal only when every record has the same index and the same JCS bytes,
//! and every refusal the same class, message and line index; after a refusal a reader stops, so records
//! after one are a difference. A0 has no port: the Rust slot is the [`StubDriver`], which answers
//! [`HarnessError::NotPorted`], and the references are run against themselves.

use std::fmt;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Mutex;

use areneon_observe_core::{CoreError, Stub, View};
use serde_json::Value;

use crate::jcs;

/// One unit of comparison: a view over one corpus file and seat.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Job {
    pub view: View,
    /// The corpus name (`random`, `a2-pairs`, ...).
    pub corpus: String,
    /// The file, relative to the repository root, with `/` separators.
    pub file: String,
    /// `p1` or `p2` for a channel, `a1` or `a2` for an encoder pair file, `-` for a golden file.
    pub seat: String,
}

impl Job {
    /// The job as the one JSON line a driver reads from its standard input.
    #[must_use]
    pub fn to_line(&self, root: &str) -> String {
        let value = serde_json::json!({
            "view": self.view.name(),
            "root": root,
            "corpus": self.corpus,
            "file": self.file,
            "seat": self.seat,
        });
        value.to_string()
    }

    /// A short name for reports.
    #[must_use]
    pub fn label(&self) -> String {
        format!("{} {} {}", self.view.name(), self.file, self.seat)
    }
}

/// Why a driver could not answer. A difference is not an error: it is a [`Verdict`].
#[derive(Debug, PartialEq, Eq)]
pub enum HarnessError {
    /// The driver is the Rust twin and the view is not ported.
    NotPorted(View),
    /// The driver process could not start or exited with failure.
    Driver(String),
}

impl fmt::Display for HarnessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HarnessError::NotPorted(view) => write!(f, "{}: not ported", view.name()),
            HarnessError::Driver(why) => write!(f, "driver failed: {why}"),
        }
    }
}

impl std::error::Error for HarnessError {}

/// Something that answers jobs.
pub trait Driver {
    /// The name in reports.
    fn name(&self) -> String;
    /// The records of `job`, as JSON Lines.
    ///
    /// # Errors
    /// [`HarnessError`] when the driver cannot answer.
    fn run(&self, job: &Job) -> Result<String, HarnessError>;
}

/// A reference run as a child process: the job line on stdin, the records on stdout.
///
/// Two ways to run one. [`SubprocessDriver::new`] starts a child per job and reads it to its end. [`SubprocessDriver::serving`]
/// keeps one child for every job (the reference is given `--serve`): a job is one line in, and the answer is its records
/// followed by `{"done":true}`, or a single `{"error":"..."}` line when the reference cannot answer that job; the child
/// lives on after either. A child that exits or breaks the framing is dropped and the next job starts a new one. The
/// sweeps (#1591) need it: starting the Python reference imports torch, and a sweep has thousands of jobs.
pub struct SubprocessDriver {
    name: String,
    program: String,
    args: Vec<String>,
    cwd: PathBuf,
    serving: bool,
    served: Mutex<Option<Served>>,
}

/// The child of a serving driver and its pipes.
struct Served {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

/// What a serving child answered to one job.
enum Reply {
    Records(String),
    /// The reference could not answer this job; the child is fine.
    JobError(String),
    /// The child is gone or spoke out of frame; it is dropped.
    Lost(String),
}

/// The end of a served answer.
const DONE: &str = "{\"done\":true}";
/// The start of a served refusal to answer (a record never starts so: it starts with its `index`).
const ERROR_PREFIX: &str = "{\"error\":";

impl SubprocessDriver {
    #[must_use]
    pub fn new(name: &str, program: &str, args: &[&str], cwd: PathBuf) -> Self {
        Self {
            name: name.to_owned(),
            program: program.to_owned(),
            args: args.iter().map(|a| (*a).to_owned()).collect(),
            cwd,
            serving: false,
            served: Mutex::new(None),
        }
    }

    /// A driver that keeps one child for all its jobs (see the type's documentation).
    #[must_use]
    pub fn serving(name: &str, program: &str, args: &[&str], cwd: PathBuf) -> Self {
        let mut driver = Self::new(name, program, args, cwd);
        driver.serving = true;
        driver
    }

    fn driver_error(&self, why: &str) -> HarnessError {
        HarnessError::Driver(format!("{}: {why}", self.name))
    }

    fn spawn_served(&self) -> Result<Served, HarnessError> {
        let mut child = Command::new(&self.program)
            .args(&self.args)
            .current_dir(&self.cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| HarnessError::Driver(format!("{}: {e}", self.program)))?;
        let (Some(stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(self.driver_error("no pipes"));
        };
        Ok(Served {
            child,
            stdin,
            stdout: BufReader::new(stdout),
        })
    }

    fn exchange(served: &mut Served, root: &str, job: &Job) -> Reply {
        let line = format!("{}\n", job.to_line(root));
        if let Err(e) = served
            .stdin
            .write_all(line.as_bytes())
            .and_then(|()| served.stdin.flush())
        {
            return Reply::Lost(e.to_string());
        }
        let mut records = String::new();
        loop {
            let mut text = String::new();
            match served.stdout.read_line(&mut text) {
                Ok(0) => return Reply::Lost("the reference exited".to_owned()),
                Err(e) => return Reply::Lost(e.to_string()),
                Ok(_) => {}
            }
            let trimmed = text.trim_end();
            if trimmed == DONE {
                return Reply::Records(records);
            }
            if trimmed.starts_with(ERROR_PREFIX) {
                let message = serde_json::from_str::<Value>(trimmed)
                    .ok()
                    .and_then(|v| v.get("error").and_then(Value::as_str).map(str::to_owned));
                return match message {
                    Some(message) => Reply::JobError(message),
                    None => Reply::Lost("a malformed error line".to_owned()),
                };
            }
            records.push_str(&text);
        }
    }

    fn run_served(&self, job: &Job) -> Result<String, HarnessError> {
        let mut guard = self
            .served
            .lock()
            .map_err(|_| self.driver_error("its child's lock is poisoned"))?;
        if guard.is_none() {
            *guard = Some(self.spawn_served()?);
        }
        let Some(served) = guard.as_mut() else {
            return Err(self.driver_error("no child"));
        };
        match Self::exchange(served, &self.cwd.to_string_lossy(), job) {
            Reply::Records(records) => Ok(records),
            Reply::JobError(message) => Err(self.driver_error(&message)),
            Reply::Lost(why) => {
                if let Some(mut lost) = guard.take() {
                    let _ = lost.child.kill();
                    let _ = lost.child.wait();
                }
                Err(self.driver_error(&why))
            }
        }
    }
}

impl Drop for SubprocessDriver {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.served.lock()
            && let Some(mut served) = guard.take()
        {
            drop(served.stdin);
            let _ = served.child.kill();
            let _ = served.child.wait();
        }
    }
}

impl Driver for SubprocessDriver {
    fn name(&self) -> String {
        self.name.clone()
    }

    fn run(&self, job: &Job) -> Result<String, HarnessError> {
        if self.serving {
            return self.run_served(job);
        }
        let root = self.cwd.to_string_lossy().into_owned();
        let mut child = Command::new(&self.program)
            .args(&self.args)
            .current_dir(&self.cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| HarnessError::Driver(format!("{}: {e}", self.program)))?;
        if let Some(mut stdin) = child.stdin.take() {
            let line = format!("{}\n", job.to_line(&root));
            stdin
                .write_all(line.as_bytes())
                .map_err(|e| HarnessError::Driver(e.to_string()))?;
        }
        let output = child
            .wait_with_output()
            .map_err(|e| HarnessError::Driver(e.to_string()))?;
        if !output.status.success() {
            let tail = String::from_utf8_lossy(&output.stderr);
            let tail: String = tail
                .lines()
                .last()
                .unwrap_or("")
                .chars()
                .take(300)
                .collect();
            return Err(HarnessError::Driver(format!(
                "{} exited with {}: {tail}",
                self.name, output.status
            )));
        }
        String::from_utf8(output.stdout).map_err(|e| HarnessError::Driver(e.to_string()))
    }
}

/// The Rust slot before any port: it feeds nothing and refuses the view as not ported.
pub struct StubDriver;

impl Driver for StubDriver {
    fn name(&self) -> String {
        "rust-stub".to_owned()
    }

    fn run(&self, job: &Job) -> Result<String, HarnessError> {
        match Stub::new().snapshot(job.view) {
            Err(CoreError::NotPorted(view)) => Err(HarnessError::NotPorted(view)),
            Err(other) => Err(HarnessError::Driver(other.message().to_owned())),
            Ok(()) => Ok(String::new()),
        }
    }
}

/// The kinds of difference the harness tells apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiffKind {
    /// A record is not in the driver contract.
    Malformed,
    /// The records at one position name different line indices.
    Index,
    /// Same index, different JCS bytes of the value.
    Value,
    /// One side refused where the other produced a value.
    RefusalVsValue,
    /// Both refused with a different error class.
    RefusalClass,
    /// Both refused with the same class and another message.
    RefusalMessage,
    /// Both refused with the same class and message at another line index.
    RefusalLine,
    /// The right side stopped early.
    MissingRecord,
    /// The right side has records after the left side's end (or after a refusal).
    ExtraRecord,
}

/// The first difference found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Difference {
    /// Position of the record in the stream, from 0.
    pub record: usize,
    pub kind: DiffKind,
    pub left: String,
    pub right: String,
}

/// The result of comparing two answers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    Equal { records: usize },
    Differs(Difference),
}

enum Record {
    Value {
        index: i64,
        bytes: String,
    },
    Refusal {
        index: i64,
        class: String,
        message: String,
        line: Option<i64>,
    },
}

fn parse_record(text: &str) -> Result<Record, String> {
    let value: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let index = value
        .get("index")
        .and_then(Value::as_i64)
        .ok_or("no integer index")?;
    if let Some(refusal) = value.get("refusal") {
        let class = refusal
            .get("class")
            .and_then(Value::as_str)
            .ok_or("refusal without class")?
            .to_owned();
        let message = refusal
            .get("message")
            .and_then(Value::as_str)
            .ok_or("refusal without message")?
            .to_owned();
        let line = match refusal.get("line") {
            Some(Value::Null) | None => None,
            Some(n) => Some(n.as_i64().ok_or("refusal line is not an integer")?),
        };
        return Ok(Record::Refusal {
            index,
            class,
            message,
            line,
        });
    }
    let inner = value.get("value").ok_or("neither value nor refusal")?;
    let bytes = jcs::canonicalize(inner).map_err(|e| e.to_string())?;
    Ok(Record::Value { index, bytes })
}

fn records(text: &str) -> Vec<Result<Record, String>> {
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(parse_record)
        .collect()
}

fn shown(text: &str) -> String {
    text.chars().take(200).collect()
}

fn differs(record: usize, kind: DiffKind, left: &str, right: &str) -> Verdict {
    Verdict::Differs(Difference {
        record,
        kind,
        left: shown(left),
        right: shown(right),
    })
}

/// Compare two answers record by record.
#[must_use]
pub fn compare(left: &str, right: &str) -> Verdict {
    let lefts = records(left);
    let rights = records(right);
    let mut stopped = false;
    for position in 0..lefts.len().max(rights.len()) {
        let pair = match (lefts.get(position), rights.get(position)) {
            (Some(l), Some(r)) if !stopped => (l, r),
            (Some(_), None) => {
                return differs(
                    position,
                    DiffKind::MissingRecord,
                    "a record",
                    "end of stream",
                );
            }
            (None | Some(_), Some(_)) => {
                return differs(position, DiffKind::ExtraRecord, "end of stream", "a record");
            }
            (None, None) => break,
        };
        let (l, r) = match pair {
            (Ok(l), Ok(r)) => (l, r),
            (Err(why), _) | (_, Err(why)) => {
                return differs(position, DiffKind::Malformed, why, why);
            }
        };
        if let Some(difference) = compare_records(position, l, r) {
            return difference;
        }
        stopped = matches!(l, Record::Refusal { .. });
    }
    Verdict::Equal {
        records: lefts.len(),
    }
}

/// The difference between two records at one position, if any (both are values, or both are refusals, or they differ in kind).
fn compare_records(position: usize, left: &Record, right: &Record) -> Option<Verdict> {
    match (left, right) {
        (
            Record::Value {
                index: li,
                bytes: lb,
            },
            Record::Value {
                index: ri,
                bytes: rb,
            },
        ) => {
            if li != ri {
                return Some(differs(
                    position,
                    DiffKind::Index,
                    &li.to_string(),
                    &ri.to_string(),
                ));
            }
            (lb != rb).then(|| differs(position, DiffKind::Value, lb, rb))
        }
        (
            Record::Refusal {
                index: li,
                class: lc,
                message: lm,
                line: ll,
            },
            Record::Refusal {
                index: ri,
                class: rc,
                message: rm,
                line: rl,
            },
        ) => {
            if li != ri {
                Some(differs(
                    position,
                    DiffKind::Index,
                    &li.to_string(),
                    &ri.to_string(),
                ))
            } else if lc != rc {
                Some(differs(position, DiffKind::RefusalClass, lc, rc))
            } else if lm != rm {
                Some(differs(position, DiffKind::RefusalMessage, lm, rm))
            } else {
                (ll != rl).then(|| {
                    differs(
                        position,
                        DiffKind::RefusalLine,
                        &format!("{ll:?}"),
                        &format!("{rl:?}"),
                    )
                })
            }
        }
        (Record::Refusal { class, .. }, Record::Value { .. }) => Some(differs(
            position,
            DiffKind::RefusalVsValue,
            class,
            "a value",
        )),
        (Record::Value { .. }, Record::Refusal { class, .. }) => Some(differs(
            position,
            DiffKind::RefusalVsValue,
            "a value",
            class,
        )),
    }
}

/// What came of one job.
#[derive(Debug, PartialEq, Eq)]
pub enum Outcome {
    Compared(Verdict),
    /// The right driver is the Rust twin and the view is not ported.
    NotPorted,
    /// A driver failed: the comparison did not run.
    Failed(String),
}

/// Run `job` through both drivers and compare.
pub fn run_job(left: &dyn Driver, right: &dyn Driver, job: &Job) -> Outcome {
    let a = match left.run(job) {
        Ok(a) => a,
        Err(HarnessError::NotPorted(_)) => return Outcome::NotPorted,
        Err(e) => return Outcome::Failed(format!("{}: {e}", left.name())),
    };
    match right.run(job) {
        Ok(b) => Outcome::Compared(compare(&a, &b)),
        Err(HarnessError::NotPorted(_)) => Outcome::NotPorted,
        Err(e) => Outcome::Failed(format!("{}: {e}", right.name())),
    }
}

/// The outcomes of a run.
#[derive(Debug, Default)]
pub struct Report {
    pub entries: Vec<(Job, Outcome)>,
}

impl Report {
    /// How many jobs compared equal.
    #[must_use]
    pub fn equal(&self) -> usize {
        self.entries
            .iter()
            .filter(|(_, o)| matches!(o, Outcome::Compared(Verdict::Equal { .. })))
            .count()
    }

    /// The jobs that differed or failed.
    #[must_use]
    pub fn problems(&self) -> Vec<&(Job, Outcome)> {
        self.entries
            .iter()
            .filter(|(_, o)| {
                matches!(
                    o,
                    Outcome::Compared(Verdict::Differs(_)) | Outcome::Failed(_)
                )
            })
            .collect()
    }

    /// How many jobs the right driver could not answer yet.
    #[must_use]
    pub fn not_ported(&self) -> usize {
        self.entries
            .iter()
            .filter(|(_, o)| matches!(o, Outcome::NotPorted))
            .count()
    }

    /// No difference and no failure. Jobs not ported yet do not count against a run, and do not count for it.
    #[must_use]
    pub fn passed(&self) -> bool {
        self.problems().is_empty() && self.equal() > 0
    }

    /// One line per problem and a summary line.
    #[must_use]
    pub fn render(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::new();
        for (job, outcome) in self.problems() {
            let _ = writeln!(out, "{}: {outcome:?}", job.label());
        }
        let _ = writeln!(
            out,
            "equal {} / differing or failed {} / not ported {}",
            self.equal(),
            self.problems().len(),
            self.not_ported()
        );
        out
    }
}

/// Run every job through both drivers.
pub fn run_all(left: &dyn Driver, right: &dyn Driver, jobs: &[Job]) -> Report {
    Report {
        entries: jobs
            .iter()
            .map(|job| (job.clone(), run_job(left, right, job)))
            .collect(),
    }
}

/// A way to plant a difference in a driver's answer (the negative controls).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plant {
    /// Change the first value (a changed JCS byte).
    Value,
    /// Make the first record a refusal of another class than the right side's, or a refusal where there was a value.
    Refusal,
    /// Change the message of the first refusal.
    Message,
    /// Change the line index of the first refusal.
    Line,
    /// Drop the last record.
    DropLast,
    /// Add a record at the end.
    AddRecord,
    /// Change the first record's index.
    Index,
}

/// A driver whose answer is altered: a comparison that cannot see this is blind.
pub struct PlantedDriver<'a> {
    pub inner: &'a dyn Driver,
    pub plant: Plant,
}

fn alter(text: &str, plant: Plant) -> String {
    let mut lines: Vec<String> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(str::to_owned)
        .collect();
    match plant {
        Plant::DropLast => {
            lines.pop();
        }
        Plant::AddRecord => lines.push(r#"{"index":999999,"value":"planted"}"#.to_owned()),
        Plant::Value | Plant::Refusal | Plant::Message | Plant::Line | Plant::Index => {
            let target = match plant {
                Plant::Message | Plant::Line => {
                    lines.iter().position(|l| l.contains("\"refusal\""))
                }
                _ => Some(0),
            };
            if let Some(slot) = target.and_then(|position| lines.get_mut(position)) {
                *slot = alter_record(slot, plant);
            }
        }
    }
    let mut out = lines.join("\n");
    out.push('\n');
    out
}

fn alter_record(line: &str, plant: Plant) -> String {
    let Ok(mut value) = serde_json::from_str::<Value>(line) else {
        return line.to_owned();
    };
    let index = value.get("index").cloned().unwrap_or(Value::Null);
    let Some(map) = value.as_object_mut() else {
        return line.to_owned();
    };
    match plant {
        Plant::Value => {
            map.insert("value".to_owned(), serde_json::json!({"planted": true}));
        }
        Plant::Refusal => {
            map.remove("value");
            map.insert(
                "refusal".to_owned(),
                serde_json::json!({"class": "Planted", "message": "planted", "line": 0}),
            );
        }
        Plant::Message | Plant::Line => {
            if let Some(refusal) = map.get_mut("refusal").and_then(Value::as_object_mut) {
                if plant == Plant::Message {
                    refusal.insert("message".to_owned(), Value::from("planted message"));
                } else {
                    refusal.insert("line".to_owned(), Value::from(424_242));
                }
            }
        }
        Plant::Index => {
            let _ = index;
            map.insert("index".to_owned(), Value::from(777_777));
        }
        Plant::DropLast | Plant::AddRecord => {}
    }
    value.to_string()
}

impl Driver for PlantedDriver<'_> {
    fn name(&self) -> String {
        format!("{}+planted", self.inner.name())
    }

    fn run(&self, job: &Job) -> Result<String, HarnessError> {
        self.inner.run(job).map(|text| alter(&text, self.plant))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixed(String);
    impl Driver for Fixed {
        fn name(&self) -> String {
            "fixed".to_owned()
        }
        fn run(&self, _: &Job) -> Result<String, HarnessError> {
            Ok(self.0.clone())
        }
    }
    struct Broken;
    impl Driver for Broken {
        fn name(&self) -> String {
            "broken".to_owned()
        }
        fn run(&self, _: &Job) -> Result<String, HarnessError> {
            Err(HarnessError::Driver("boom".to_owned()))
        }
    }

    fn job(view: View) -> Job {
        Job {
            view,
            corpus: "random".to_owned(),
            file: "x.json".to_owned(),
            seat: "p1".to_owned(),
        }
    }

    const VALUES: &str =
        "{\"index\":3,\"value\":{\"b\":1,\"a\":[1,2]}}\n{\"index\":9,\"value\":null}\n";
    const REFUSED: &str = "{\"index\":3,\"value\":1}\n{\"index\":5,\"refusal\":{\"class\":\"UnknownLineError\",\"message\":\"m\",\"line\":5}}\n";

    #[test]
    fn key_order_and_whitespace_do_not_matter_bytes_do() {
        let same = "{\"index\":3,\"value\":{\"a\":[1, 2],\"b\":1}}\n\n{\"index\":9,\"value\":null}";
        assert_eq!(compare(VALUES, same), Verdict::Equal { records: 2 });
        let Verdict::Differs(d) = compare(VALUES, &VALUES.replace("[1,2]", "[1,3]")) else {
            panic!("equal")
        };
        assert_eq!((d.record, d.kind), (0, DiffKind::Value));
    }

    #[test]
    fn every_planted_difference_is_a_distinct_kind() {
        let cases = [
            (Plant::Value, VALUES, DiffKind::Value),
            (Plant::Refusal, VALUES, DiffKind::RefusalVsValue),
            (Plant::Message, REFUSED, DiffKind::RefusalMessage),
            (Plant::Line, REFUSED, DiffKind::RefusalLine),
            (Plant::DropLast, VALUES, DiffKind::MissingRecord),
            (Plant::AddRecord, VALUES, DiffKind::ExtraRecord),
            (Plant::Index, VALUES, DiffKind::Index),
        ];
        for (plant, text, kind) in cases {
            let planted = PlantedDriver {
                inner: &Fixed(text.to_owned()),
                plant,
            };
            let outcome = run_job(&Fixed(text.to_owned()), &planted, &job(View::Reducer));
            let Outcome::Compared(Verdict::Differs(d)) = outcome else {
                panic!("{plant:?} was not seen")
            };
            assert_eq!(d.kind, kind, "{plant:?}");
        }
    }

    #[test]
    fn refusal_classes_and_vs_value_are_told_apart() {
        let other = REFUSED.replace("UnknownLineError", "MalformedLineError");
        let Verdict::Differs(d) = compare(REFUSED, &other) else {
            panic!("equal")
        };
        assert_eq!(d.kind, DiffKind::RefusalClass);
        let valued = "{\"index\":3,\"value\":1}\n{\"index\":5,\"value\":2}\n";
        let Verdict::Differs(d) = compare(valued, REFUSED) else {
            panic!("equal")
        };
        assert_eq!(d.kind, DiffKind::RefusalVsValue);
        let Verdict::Differs(d) = compare(REFUSED, valued) else {
            panic!("equal")
        };
        assert_eq!(d.kind, DiffKind::RefusalVsValue);
        assert_eq!(compare(REFUSED, REFUSED), Verdict::Equal { records: 2 });
    }

    #[test]
    fn a_reader_stops_after_a_refusal() {
        let more = format!("{REFUSED}{{\"index\":6,\"value\":1}}\n");
        let Verdict::Differs(d) = compare(REFUSED, &more) else {
            panic!("equal")
        };
        assert_eq!(d.kind, DiffKind::ExtraRecord);
        let Verdict::Differs(d) = compare(&more, REFUSED) else {
            panic!("equal")
        };
        assert_eq!(d.kind, DiffKind::MissingRecord);
    }

    #[test]
    fn a_null_refusal_line_is_a_line() {
        let a = "{\"index\":1,\"refusal\":{\"class\":\"E\",\"message\":\"m\",\"line\":null}}";
        let b = "{\"index\":1,\"refusal\":{\"class\":\"E\",\"message\":\"m\"}}";
        assert_eq!(compare(a, b), Verdict::Equal { records: 1 });
        let c = "{\"index\":1,\"refusal\":{\"class\":\"E\",\"message\":\"m\",\"line\":0}}";
        let Verdict::Differs(d) = compare(a, c) else {
            panic!("equal")
        };
        assert_eq!(d.kind, DiffKind::RefusalLine);
    }

    #[test]
    fn records_outside_the_contract_are_malformed() {
        for bad in [
            "not json",
            "{\"value\":1}",
            "{\"index\":1}",
            "{\"index\":1,\"refusal\":{\"message\":\"m\"}}",
            "{\"index\":1,\"refusal\":{\"class\":\"E\"}}",
            "{\"index\":1,\"refusal\":{\"class\":\"E\",\"message\":\"m\",\"line\":\"x\"}}",
        ] {
            let Verdict::Differs(d) = compare(bad, bad) else {
                panic!("{bad} accepted")
            };
            assert_eq!(d.kind, DiffKind::Malformed, "{bad}");
        }
    }

    #[test]
    fn the_stub_is_not_ported_for_every_view_and_does_not_count_for_a_pass() {
        for view in View::ALL {
            assert_eq!(
                StubDriver.run(&job(view)),
                Err(HarnessError::NotPorted(view))
            );
            assert_eq!(
                run_job(&Fixed(VALUES.to_owned()), &StubDriver, &job(view)),
                Outcome::NotPorted
            );
            assert_eq!(
                run_job(&StubDriver, &Fixed(VALUES.to_owned()), &job(view)),
                Outcome::NotPorted
            );
        }
        assert_eq!(StubDriver.name(), "rust-stub");
        let report = run_all(
            &Fixed(VALUES.to_owned()),
            &StubDriver,
            &[job(View::Reducer)],
        );
        assert_eq!(
            (report.equal(), report.not_ported(), report.passed()),
            (0, 1, false)
        );
    }

    #[test]
    fn a_failing_driver_fails_the_job_on_either_side() {
        let left = run_job(&Broken, &Fixed(String::new()), &job(View::Public));
        assert!(matches!(&left, Outcome::Failed(m) if m.contains("broken") && m.contains("boom")));
        let right = run_job(&Fixed(String::new()), &Broken, &job(View::Public));
        assert!(matches!(right, Outcome::Failed(_)));
        assert_eq!(
            HarnessError::Driver("x".to_owned()).to_string(),
            "driver failed: x"
        );
        assert_eq!(
            HarnessError::NotPorted(View::Rows).to_string(),
            "rows: not ported"
        );
    }

    #[test]
    fn a_report_passes_only_with_a_comparison_and_no_problem() {
        let jobs = [job(View::Reducer), job(View::Public)];
        let ok = run_all(&Fixed(VALUES.to_owned()), &Fixed(VALUES.to_owned()), &jobs);
        assert!(ok.passed());
        assert!(
            ok.render()
                .contains("equal 2 / differing or failed 0 / not ported 0")
        );
        let planted = PlantedDriver {
            inner: &Fixed(VALUES.to_owned()),
            plant: Plant::Value,
        };
        let bad = run_all(&Fixed(VALUES.to_owned()), &planted, &jobs);
        assert!(!bad.passed());
        assert!(bad.render().contains("reducer x.json p1"));
        assert!(!Report::default().passed());
    }

    #[test]
    fn the_job_line_is_what_the_drivers_read() {
        let line = job(View::WorldFacts).to_line("/repo");
        let value: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(value["view"], "world-facts");
        assert_eq!(value["root"], "/repo");
        assert_eq!(
            (
                value["file"].as_str(),
                value["seat"].as_str(),
                value["corpus"].as_str()
            ),
            (Some("x.json"), Some("p1"), Some("random"))
        );
        assert_eq!(job(View::Rows).label(), "rows x.json p1");
    }

    #[test]
    fn a_serving_driver_keeps_one_child_for_every_job_and_survives_a_job_error() {
        let cwd = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        // The child counts its jobs: a new process per job would answer 1 every time.
        let counting = SubprocessDriver::serving(
            "sh-serve",
            "sh",
            &[
                "-c",
                "n=0; while read l; do n=$((n+1)); echo \"{\\\"index\\\":$n,\\\"value\\\":2}\"; echo '{\"done\":true}'; done",
            ],
            cwd.clone(),
        );
        assert_eq!(counting.name(), "sh-serve");
        assert_eq!(
            counting.run(&job(View::Reducer)).unwrap(),
            "{\"index\":1,\"value\":2}\n"
        );
        assert_eq!(
            counting.run(&job(View::Reducer)).unwrap(),
            "{\"index\":2,\"value\":2}\n"
        );
        let refusing = SubprocessDriver::serving(
            "sh-refuse",
            "sh",
            &[
                "-c",
                "while read l; do echo '{\"error\":\"no such view\"}'; done",
            ],
            cwd.clone(),
        );
        for _ in 0..2 {
            let Err(HarnessError::Driver(why)) = refusing.run(&job(View::Reducer)) else {
                panic!("answered")
            };
            assert!(
                why.contains("sh-refuse") && why.contains("no such view"),
                "{why}"
            );
        }
        let malformed = SubprocessDriver::serving(
            "sh-malformed",
            "sh",
            &["-c", "while read l; do echo '{\"error\":7}'; done"],
            cwd,
        );
        let Err(HarnessError::Driver(why)) = malformed.run(&job(View::Reducer)) else {
            panic!("answered")
        };
        assert!(why.contains("malformed error line"), "{why}");
    }

    #[test]
    fn a_serving_child_that_exits_or_breaks_the_framing_is_dropped_and_replaced() {
        let cwd = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let mut kinds = Vec::new();
        for script in ["read l; exit 0", "read l; printf '\\377\\n'", "exit 0"] {
            let driver = SubprocessDriver::serving("sh-lost", "sh", &["-c", script], cwd.clone());
            // twice: the second job starts a new child instead of failing on the dead one's pipes
            for _ in 0..2 {
                kinds.push(matches!(
                    driver.run(&job(View::Reducer)),
                    Err(HarnessError::Driver(_))
                ));
            }
        }
        assert!(kinds.iter().all(|k| *k), "{kinds:?}");
        let missing = SubprocessDriver::serving("nope", "/nonexistent/program", &[], cwd);
        assert!(matches!(
            missing.run(&job(View::Reducer)),
            Err(HarnessError::Driver(_))
        ));
    }

    #[test]
    fn a_subprocess_driver_speaks_the_contract_and_reports_failures() {
        let cwd = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let echo = SubprocessDriver::new(
            "sh-echo",
            "sh",
            &["-c", "cat >/dev/null; echo '{\"index\":1,\"value\":2}'"],
            cwd.clone(),
        );
        assert_eq!(
            echo.run(&job(View::Reducer)).unwrap().trim(),
            "{\"index\":1,\"value\":2}"
        );
        assert_eq!(echo.name(), "sh-echo");
        let failing = SubprocessDriver::new(
            "sh-fail",
            "sh",
            &["-c", "cat >/dev/null; echo oops >&2; exit 3"],
            cwd.clone(),
        );
        let Err(HarnessError::Driver(why)) = failing.run(&job(View::Reducer)) else {
            panic!("ran")
        };
        assert!(why.contains("oops") && why.contains("sh-fail"), "{why}");
        let missing = SubprocessDriver::new("nope", "/nonexistent/program", &[], cwd.clone());
        assert!(matches!(
            missing.run(&job(View::Reducer)),
            Err(HarnessError::Driver(_))
        ));
        let binary =
            SubprocessDriver::new("bin", "sh", &["-c", "cat >/dev/null; printf '\\377'"], cwd);
        assert!(matches!(
            binary.run(&job(View::Reducer)),
            Err(HarnessError::Driver(_))
        ));
    }
}
