//! The client of the Node legality service (ADR-033 section 5): one JSON line out, one JSON line back, in order.
//!
//! The service (`packages/showdown-bridge/scripts/legality-service.ts`) answers `validateSet`, `exportPaste` and the
//! `importPaste` round trip on the pinned engine for a batch of sets. [`StreamClient`] speaks the protocol over any reader and
//! writer; [`ProcessClient`] starts the process, reads its answers on a thread so every call has a timeout, and owns it. A
//! response that is not exactly `{"outcomes": [...]}` with one outcome per set, or that is longer than the bound, is refused;
//! the service's own refusal (`{"error": "..."}`) is carried as words and leaves the client usable. **Any other failure (a
//! write, a read, a timeout, a parse or contract error) poisons the client: every later call fails with
//! [`LegalityError::ClientPoisoned`]**, because the stream's position is no longer known (a late answer to a timed-out request
//! would otherwise be read as the answer to the next one). Nothing is retried and nothing is guessed.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::cache::{LegalityError, Limits, Outcome, Source};
use crate::jcs;

/// The longest response line read (a batch of outcomes with their pastes); a longer line is a capacity refusal.
pub const MAX_LINE: usize = 1 << 28;

/// What a well-formed response line says.
enum Answer {
    Outcomes(Vec<Outcome>),
    Refused(String),
}

const SHAPE: &str = "the response is exactly one of outcomes and error";

fn request_line(format_id: &str, commit: &str, sets: &[Value]) -> Result<String, LegalityError> {
    jcs::canonicalize(&json!({"format_id": format_id, "showdown_commit": commit, "sets": sets}))
        .map(|line| format!("{line}\n"))
        .map_err(|e| LegalityError::Key(e.to_string()))
}

fn parse_response(line: &[u8], sets: &[Value], limits: &Limits) -> Result<Answer, LegalityError> {
    let value: Value = serde_json::from_slice(line)
        .map_err(|_| LegalityError::Service("the response is not JSON".to_owned()))?;
    let object = value
        .as_object()
        .filter(|o| o.len() == 1)
        .ok_or_else(|| LegalityError::Service(SHAPE.to_owned()))?;
    if let Some(words) = object.get("error") {
        let words: String = words.as_str().unwrap_or("").chars().take(200).collect();
        return Ok(Answer::Refused(words));
    }
    let list = object
        .get("outcomes")
        .and_then(Value::as_array)
        .ok_or_else(|| LegalityError::Service(SHAPE.to_owned()))?;
    if list.len() != sets.len() {
        return Err(LegalityError::Service(
            "the service answered another number of outcomes than sets".to_owned(),
        ));
    }
    let outcomes: Result<Vec<Outcome>, LegalityError> = list
        .iter()
        .map(|v| Outcome::from_value(v, limits))
        .collect();
    outcomes.map(Answer::Outcomes)
}

fn io_error(error: &std::io::Error) -> LegalityError {
    LegalityError::Io(error.kind().to_string())
}

/// Read one newline-terminated line of at most `max_line` bytes (the newline is not counted and not returned).
fn read_bounded<R: BufRead>(reader: &mut R, max_line: usize) -> Result<Vec<u8>, LegalityError> {
    let cap = u64::try_from(max_line)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let mut buffer = Vec::new();
    let read = reader
        .take(cap)
        .read_until(b'\n', &mut buffer)
        .map_err(|e| io_error(&e))?;
    if read == 0 {
        return Err(LegalityError::Service(
            "the service closed the stream".to_owned(),
        ));
    }
    if buffer.last() != Some(&b'\n') {
        return if buffer.len() > max_line {
            Err(LegalityError::Capacity("response line"))
        } else {
            Err(LegalityError::Service(
                "the service closed the stream mid line".to_owned(),
            ))
        };
    }
    buffer.pop();
    Ok(buffer)
}

fn finish(answer: Answer) -> Result<Vec<Outcome>, LegalityError> {
    match answer {
        Answer::Outcomes(outcomes) => Ok(outcomes),
        Answer::Refused(words) => Err(LegalityError::Service(format!(
            "the service refused the batch: {words}"
        ))),
    }
}

/// The protocol over a reader and a writer (no timeout: the reader is the caller's).
pub struct StreamClient<R: BufRead, W: Write> {
    reader: R,
    writer: W,
    limits: Limits,
    max_line: usize,
    poisoned: bool,
}

impl<R: BufRead, W: Write> StreamClient<R, W> {
    /// A client; `max_line` bounds one response line.
    #[must_use]
    pub fn new(reader: R, writer: W, limits: Limits, max_line: usize) -> Self {
        Self {
            reader,
            writer,
            limits,
            max_line,
            poisoned: false,
        }
    }

    /// The writer, once the client is done with it.
    #[must_use]
    pub fn into_writer(self) -> W {
        self.writer
    }

    fn exchange(&mut self, request: &str, sets: &[Value]) -> Result<Answer, LegalityError> {
        self.writer
            .write_all(request.as_bytes())
            .and_then(|()| self.writer.flush())
            .map_err(|e| io_error(&e))?;
        let line = read_bounded(&mut self.reader, self.max_line)?;
        parse_response(&line, sets, &self.limits)
    }
}

impl<R: BufRead, W: Write> Source for StreamClient<R, W> {
    fn resolve(
        &mut self,
        format_id: &str,
        commit: &str,
        sets: &[Value],
    ) -> Result<Vec<Outcome>, LegalityError> {
        if self.poisoned {
            return Err(LegalityError::ClientPoisoned);
        }
        let request = request_line(format_id, commit, sets)?;
        match self.exchange(&request, sets) {
            Ok(answer) => finish(answer),
            Err(error) => {
                self.poisoned = true;
                Err(error)
            }
        }
    }
}

/// The service as a child process; it is killed when the client is dropped. A reader thread forwards each response line and a
/// writer thread owns the child's stdin, so one call (the write of the request AND the wait for the answer) is bounded by one
/// `timeout`: a child that never reads its stdin cannot block the caller on a full pipe.
pub struct ProcessClient {
    child: Child,
    requests: Option<Sender<Vec<u8>>>,
    written: Receiver<Result<(), LegalityError>>,
    writer: Option<JoinHandle<()>>,
    lines: Receiver<Result<Vec<u8>, LegalityError>>,
    reader: Option<JoinHandle<()>>,
    limits: Limits,
    timeout: Duration,
    poisoned: bool,
}

impl ProcessClient {
    /// Start `program` with `args` in `cwd` (stdin and stdout piped, stderr inherited); each call waits at most `timeout`.
    ///
    /// # Errors
    /// [`LegalityError::Io`] when the process cannot start.
    pub fn spawn(
        program: &str,
        args: &[String],
        cwd: &Path,
        limits: Limits,
        timeout: Duration,
    ) -> Result<Self, LegalityError> {
        let mut child = Command::new(program)
            .args(args)
            .current_dir(cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| io_error(&e))?;
        let (Some(stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
            let _ = child.kill();
            return Err(LegalityError::Io("no pipes".to_owned()));
        };
        let (sender, lines) = mpsc::channel();
        let reader = std::thread::spawn(move || {
            let mut stdout = BufReader::new(stdout);
            loop {
                let line = read_bounded(&mut stdout, MAX_LINE);
                let ended = line.is_err();
                if sender.send(line).is_err() || ended {
                    break;
                }
            }
        });
        let (requests, inbox) = mpsc::channel::<Vec<u8>>();
        let (done, written) = mpsc::channel();
        let writer = std::thread::spawn(move || {
            let mut stdin: ChildStdin = stdin;
            while let Ok(request) = inbox.recv() {
                let result = stdin
                    .write_all(&request)
                    .and_then(|()| stdin.flush())
                    .map_err(|e| io_error(&e));
                let failed = result.is_err();
                if done.send(result).is_err() || failed {
                    break;
                }
            }
        });
        Ok(Self {
            child,
            requests: Some(requests),
            written,
            writer: Some(writer),
            lines,
            reader: Some(reader),
            limits,
            timeout,
            poisoned: false,
        })
    }

    fn exchange(&mut self, request: &str, sets: &[Value]) -> Result<Answer, LegalityError> {
        let deadline = Instant::now() + self.timeout;
        let closed = || LegalityError::Service("the service closed the stream".to_owned());
        let late = || LegalityError::Service("the service did not answer in time".to_owned());
        self.requests
            .as_ref()
            .ok_or_else(closed)?
            .send(request.as_bytes().to_vec())
            .map_err(|_| closed())?;
        match self
            .written
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
        {
            Ok(result) => result?,
            Err(RecvTimeoutError::Timeout) => return Err(late()),
            Err(RecvTimeoutError::Disconnected) => return Err(closed()),
        }
        let line = match self
            .lines
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
        {
            Ok(line) => line?,
            Err(RecvTimeoutError::Timeout) => return Err(late()),
            Err(RecvTimeoutError::Disconnected) => return Err(closed()),
        };
        parse_response(&line, sets, &self.limits)
    }
}

impl Source for ProcessClient {
    fn resolve(
        &mut self,
        format_id: &str,
        commit: &str,
        sets: &[Value],
    ) -> Result<Vec<Outcome>, LegalityError> {
        if self.poisoned {
            return Err(LegalityError::ClientPoisoned);
        }
        let request = request_line(format_id, commit, sets)?;
        match self.exchange(&request, sets) {
            Ok(answer) => finish(answer),
            Err(error) => {
                self.poisoned = true;
                Err(error)
            }
        }
    }
}

impl Drop for ProcessClient {
    fn drop(&mut self) {
        self.requests.take();
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(writer) = self.writer.take() {
            let _ = writer.join();
        }
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }
}
