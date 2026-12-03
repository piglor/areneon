//! A refusal of a reader view: the class name, the line index and the message, as the reference states them.

use core::fmt;

use crate::fixed::FixedStr;
use crate::view::View;

/// The longest message a refusal keeps; a longer one is cut and marked.
pub const MESSAGE_BYTES: usize = 512;

/// A reader refusal: `ReducerError` classes, `WorldFactsError` codes and the like name themselves in `class`, and the
/// harness compares class, line index and message with the reference's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub view: View,
    pub class: &'static str,
    /// The index of the line the reader refused (0 first).
    pub line: usize,
    /// Whether the message did not fit [`MESSAGE_BYTES`] (it then differs from the reference's).
    pub truncated: bool,
    message: FixedStr<MESSAGE_BYTES>,
}

impl Refusal {
    /// A refusal with a formatted message.
    #[must_use]
    pub fn new(view: View, class: &'static str, line: usize, message: fmt::Arguments<'_>) -> Self {
        let mut text = FixedStr::new();
        let truncated = fmt::write(&mut text, message).is_err();
        Refusal {
            view,
            class,
            line,
            truncated,
            message: text,
        }
    }

    /// The message.
    #[must_use]
    pub fn message(&self) -> &str {
        self.message.as_str()
    }
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} at line {}: {}",
            self.class,
            self.line,
            self.message()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refusal_keeps_its_parts() {
        let r = Refusal::new(
            View::Reducer,
            "UnknownLineError",
            7,
            format_args!("unknown {}", "x"),
        );
        assert_eq!(
            (r.view, r.class, r.line, r.truncated, r.message()),
            (View::Reducer, "UnknownLineError", 7, false, "unknown x")
        );
        let mut shown: FixedStr<64> = FixedStr::new();
        fmt::write(&mut shown, format_args!("{r}")).unwrap();
        assert_eq!(shown.as_str(), "UnknownLineError at line 7: unknown x");
    }

    #[test]
    fn a_message_that_does_not_fit_is_marked() {
        let r = Refusal::new(View::Public, "C", 0, format_args!("{:>600}", ""));
        assert!(r.truncated);
    }
}
