//! The Rust slot of the bit-equality harness before any port: it counts what it is fed and refuses every view as not ported.

use crate::error::{CoreError, Field};
use crate::view::View;

const REQUEST: &[u8] = b"|request|";

/// What the stub has been fed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stub {
    lines: u32,
    requests: u32,
}

impl Stub {
    /// An empty stub.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            lines: 0,
            requests: 0,
        }
    }

    /// Feed one protocol line, in order.
    ///
    /// # Errors
    /// [`CoreError::Overflow`] when the line counter would wrap.
    pub fn feed(&mut self, line: &[u8]) -> Result<(), CoreError> {
        self.lines = self
            .lines
            .checked_add(1)
            .ok_or(CoreError::Overflow(Field::Lines))?;
        if line.starts_with(REQUEST) {
            self.requests = self
                .requests
                .checked_add(1)
                .ok_or(CoreError::Overflow(Field::Lines))?;
        }
        Ok(())
    }

    /// Lines fed so far.
    #[must_use]
    pub const fn lines(&self) -> u32 {
        self.lines
    }

    /// `|request|` lines fed so far.
    #[must_use]
    pub const fn requests(&self) -> u32 {
        self.requests
    }

    /// The view's state. Nothing is ported in A0, so this is always a refusal naming the view.
    ///
    /// # Errors
    /// [`CoreError::NotPorted`] always.
    pub const fn snapshot(&self, view: View) -> Result<(), CoreError> {
        Err(CoreError::NotPorted(view))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_counts_lines_and_requests() {
        let mut stub = Stub::new();
        stub.feed(b"|turn|1").unwrap();
        stub.feed(b"|request|{}").unwrap();
        assert_eq!((stub.lines(), stub.requests()), (2, 1));
    }

    #[test]
    fn every_view_is_not_ported() {
        let stub = Stub::default();
        for view in View::ALL {
            assert_eq!(stub.snapshot(view), Err(CoreError::NotPorted(view)));
        }
    }

    #[test]
    fn the_counters_refuse_instead_of_wrapping() {
        let mut stub = Stub {
            lines: u32::MAX,
            requests: 0,
        };
        assert_eq!(stub.feed(b"x"), Err(CoreError::Overflow(Field::Lines)));
        let mut stub = Stub {
            lines: 0,
            requests: u32::MAX,
        };
        assert_eq!(
            stub.feed(b"|request|{}"),
            Err(CoreError::Overflow(Field::Lines))
        );
    }

    #[test]
    fn views_have_unique_names_that_parse_back() {
        for view in View::ALL {
            assert_eq!(View::parse(view.name()), Some(view));
        }
        assert_eq!(View::parse("nope"), None);
    }
}
