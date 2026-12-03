//! The client of the Node legality service (ADR-033 section 5): one JSON line out, one JSON line back, in order.
//!
//! The service (`packages/showdown-bridge/scripts/legality-service.ts`) answers `validateSet`, `exportPaste` and the
//! `importPaste` round trip on the pinned engine for a batch of sets. [`StreamClient`] speaks the protocol over any reader and
//! writer; [`ProcessClient`] starts the process and owns it. A response that is not exactly `{"outcomes": [...]}` with one
//! outcome per set, or that is longer than the bound, is refused; the service's own refusal (`{"error": "..."}`) is carried
//! as words. Nothing is retried and nothing is guessed.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use serde_json::{Value, json};

use crate::cache::{LegalityError, Limits, Outcome, Source};
use crate::jcs;

/// The longest response line read (a batch of outcomes with their pastes); a longer line is a capacity refusal.
pub const MAX_LINE: usize = 1 << 28;

/// The protocol over a reader and a writer.
pub struct StreamClient<R: BufRead, W: Write> {
    reader: R,
    writer: W,
    limits: Limits,
    max_line: usize,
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
        }
    }

    /// The writer, once the client is done with it.
    #[must_use]
    pub fn into_writer(self) -> W {
        self.writer
    }

    fn read_line(&mut self) -> Result<Vec<u8>, LegalityError> {
        let cap = u64::try_from(self.max_line)
            .unwrap_or(u64::MAX)
            .saturating_add(1);
        let mut buffer = Vec::new();
        let read = (&mut self.reader)
            .take(cap)
            .read_until(b'\n', &mut buffer)
            .map_err(|e| LegalityError::Io(e.kind().to_string()))?;
        if read == 0 {
            return Err(LegalityError::Service(
                "the service closed the stream".to_owned(),
            ));
        }
        if buffer.last() != Some(&b'\n') {
            return if buffer.len() > self.max_line {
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
}

impl<R: BufRead, W: Write> Source for StreamClient<R, W> {
    fn resolve(
        &mut self,
        format_id: &str,
        commit: &str,
        sets: &[Value],
    ) -> Result<Vec<Outcome>, LegalityError> {
        let request = jcs::canonicalize(
            &json!({"format_id": format_id, "showdown_commit": commit, "sets": sets}),
        )
        .map_err(|e| LegalityError::Key(e.to_string()))?;
        self.writer
            .write_all(request.as_bytes())
            .and_then(|()| self.writer.write_all(b"\n"))
            .and_then(|()| self.writer.flush())
            .map_err(|e| LegalityError::Io(e.kind().to_string()))?;
        let line = self.read_line()?;
        let value: Value = serde_json::from_slice(&line)
            .map_err(|_| LegalityError::Service("the response is not JSON".to_owned()))?;
        let object = value.as_object().filter(|o| o.len() == 1).ok_or_else(|| {
            LegalityError::Service("the response is exactly one of outcomes and error".to_owned())
        })?;
        if let Some(words) = object.get("error") {
            let words: String = words.as_str().unwrap_or("").chars().take(200).collect();
            return Err(LegalityError::Service(format!(
                "the service refused the batch: {words}"
            )));
        }
        let list = object
            .get("outcomes")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                LegalityError::Service(
                    "the response is exactly one of outcomes and error".to_owned(),
                )
            })?;
        if list.len() != sets.len() {
            return Err(LegalityError::Service(
                "the service answered another number of outcomes than sets".to_owned(),
            ));
        }
        list.iter()
            .map(|v| Outcome::from_value(v, &self.limits))
            .collect()
    }
}

/// The service as a child process; it is killed when the client is dropped.
pub struct ProcessClient {
    child: Child,
    io: StreamClient<BufReader<ChildStdout>, ChildStdin>,
}

impl ProcessClient {
    /// Start `program` with `args` in `cwd` (stdin and stdout piped, stderr inherited).
    ///
    /// # Errors
    /// [`LegalityError::Io`] when the process cannot start.
    pub fn spawn(
        program: &str,
        args: &[String],
        cwd: &Path,
        limits: Limits,
    ) -> Result<Self, LegalityError> {
        let mut child = Command::new(program)
            .args(args)
            .current_dir(cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| LegalityError::Io(e.kind().to_string()))?;
        let (Some(stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
            let _ = child.kill();
            return Err(LegalityError::Io("no pipes".to_owned()));
        };
        Ok(Self {
            child,
            io: StreamClient::new(BufReader::new(stdout), stdin, limits, MAX_LINE),
        })
    }
}

impl Source for ProcessClient {
    fn resolve(
        &mut self,
        format_id: &str,
        commit: &str,
        sets: &[Value],
    ) -> Result<Vec<Outcome>, LegalityError> {
        self.io.resolve(format_id, commit, sets)
    }
}

impl Drop for ProcessClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
