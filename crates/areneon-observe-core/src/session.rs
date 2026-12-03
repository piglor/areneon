//! The incremental reader session (ADR-033 section 3): lines are fed in order, the view's state is written at every
//! `|request|` line and at the end, and after a refusal the reader stops, as `ChannelReducer` does.

#![allow(clippy::result_large_err, clippy::large_enum_variant)] // a Refusal holds its message inline: no allocator in the core

use core::fmt::Write;

use crate::json::{JsonWriter, WriteError};
use crate::line::Line;
use crate::refusal::Refusal;

/// One view's incremental reader: the port each of the four views implements.
pub trait Reader {
    /// Take line `index`.
    ///
    /// # Errors
    /// The reference's refusal, with its class, line index and message.
    fn feed(&mut self, index: usize, line: Line<'_>) -> Result<(), Refusal>;

    /// Write the state as the reference's JSON document.
    ///
    /// # Errors
    /// [`WriteError`] when the output is full or the writer refuses a non-canonical value.
    fn write_state<W: Write>(&self, out: &mut JsonWriter<'_, W>) -> Result<(), WriteError>;
}

/// What a fed line was.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fed {
    /// An ordinary line.
    Line,
    /// A `|request|` line: the point at which the harness compares the state.
    Request,
}

/// A reader with its position and its refusal, if any.
#[derive(Debug)]
pub struct Session<R: Reader> {
    reader: R,
    next: usize,
    requests: usize,
    stopped: Option<Refusal>,
}

impl<R: Reader> Session<R> {
    /// A session at line 0.
    pub const fn new(reader: R) -> Self {
        Session {
            reader,
            next: 0,
            requests: 0,
            stopped: None,
        }
    }

    /// Feed the next line. After a refusal every feed returns that refusal and the reader is not fed again; the refusing line may have left
    /// the reader partly updated, so its state after a refusal is not meaningful.
    ///
    /// # Errors
    /// The reader's [`Refusal`] (the first one, kept).
    pub fn feed(&mut self, raw: &str) -> Result<Fed, Refusal> {
        if let Some(refusal) = &self.stopped {
            return Err(*refusal);
        }
        let line = Line::new(raw);
        if let Err(refusal) = self.reader.feed(self.next, line) {
            self.stopped = Some(refusal);
            return Err(refusal);
        }
        self.next += 1;
        if line.kind() == Some("request") {
            self.requests += 1;
            Ok(Fed::Request)
        } else {
            Ok(Fed::Line)
        }
    }

    /// Write the state of the reader as of the lines fed. A stopped reader has no state to write.
    ///
    /// # Errors
    /// The stored [`Refusal`] when the reader stopped; the [`WriteError`] of the writer otherwise.
    pub fn snapshot<W: Write>(&self, out: &mut W) -> Result<(), SnapshotError> {
        if let Some(refusal) = &self.stopped {
            return Err(SnapshotError::Stopped(*refusal));
        }
        let mut writer = JsonWriter::new(out);
        self.reader
            .write_state(&mut writer)
            .map_err(SnapshotError::Write)?;
        writer.finish().map_err(SnapshotError::Write)
    }

    /// Lines accepted so far.
    #[must_use]
    pub const fn lines(&self) -> usize {
        self.next
    }

    /// `|request|` lines accepted so far.
    #[must_use]
    pub const fn requests(&self) -> usize {
        self.requests
    }

    /// The refusal that stopped the reader, if it stopped.
    #[must_use]
    pub const fn refusal(&self) -> Option<&Refusal> {
        self.stopped.as_ref()
    }

    /// The reader.
    #[must_use]
    pub const fn reader(&self) -> &R {
        &self.reader
    }
}

/// Why a snapshot was not written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapshotError {
    /// The reader refused an earlier line and has stopped.
    Stopped(Refusal),
    /// The state could not be written.
    Write(WriteError),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixed::FixedStr;
    use crate::view::View;

    /// A toy reader: counts `|turn|` lines, refuses a `|bad|` line.
    #[derive(Default, Debug)]
    struct Turns {
        turns: i64,
    }

    impl Reader for Turns {
        fn feed(&mut self, index: usize, line: Line<'_>) -> Result<(), Refusal> {
            match line.kind() {
                Some("bad") => Err(Refusal::new(
                    View::Reducer,
                    "UnknownLineError",
                    index,
                    format_args!("bad line"),
                )),
                Some("turn") => {
                    self.turns += 1;
                    Ok(())
                }
                _ => Ok(()),
            }
        }

        fn write_state<W: Write>(&self, out: &mut JsonWriter<'_, W>) -> Result<(), WriteError> {
            out.begin_object()?;
            out.key("turn")?;
            out.integer(self.turns)?;
            out.end_object()
        }
    }

    #[test]
    fn a_session_counts_lines_and_marks_requests() {
        let mut session = Session::new(Turns::default());
        assert_eq!(session.feed("|turn|1"), Ok(Fed::Line));
        assert_eq!(session.feed("|request|{}"), Ok(Fed::Request));
        assert_eq!(
            (session.lines(), session.requests(), session.reader().turns),
            (2, 1, 1)
        );
        let mut out = FixedStr::<64>::new();
        session.snapshot(&mut out).unwrap();
        assert_eq!(out.as_str(), r#"{"turn":1}"#);
        assert!(session.refusal().is_none());
    }

    #[test]
    fn a_refusal_stops_the_reader_for_good() {
        let mut session = Session::new(Turns::default());
        session.feed("|turn|1").unwrap();
        let first = session.feed("|bad|x").unwrap_err();
        assert_eq!(
            (first.class, first.line, first.message()),
            ("UnknownLineError", 1, "bad line")
        );
        assert_eq!(session.feed("|turn|2"), Err(first));
        assert_eq!(session.lines(), 1);
        assert_eq!(session.reader().turns, 1);
        assert_eq!(session.refusal(), Some(&first));
        let mut out = FixedStr::<64>::new();
        assert_eq!(
            session.snapshot(&mut out),
            Err(SnapshotError::Stopped(first))
        );
    }

    #[test]
    fn a_snapshot_that_does_not_fit_is_a_write_error() {
        let mut session = Session::new(Turns::default());
        session.feed("|turn|1").unwrap();
        let mut tiny = FixedStr::<4>::new();
        assert_eq!(
            session.snapshot(&mut tiny),
            Err(SnapshotError::Write(WriteError::Output))
        );
    }
}
