//! One protocol line split into its `|` fields, as the readers take it (ADR-033 section 3). A line is
//! `|kind|field|field...`; the empty text before the first `|` is field 0, so the kind is field 1. A line that does not
//! start with `|` has no kind (the readers refuse or keep it as their reference does).

/// A line of the protocol, borrowed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Line<'a> {
    raw: &'a str,
}

impl<'a> Line<'a> {
    /// A line over `raw`.
    #[must_use]
    pub const fn new(raw: &'a str) -> Self {
        Line { raw }
    }

    /// The whole line.
    #[must_use]
    pub const fn raw(&self) -> &'a str {
        self.raw
    }

    /// The fields, with the empty field before the first `|` first (as `line.split("|")` gives them).
    pub fn fields(&self) -> impl Iterator<Item = &'a str> {
        self.raw.split('|')
    }

    /// Field `index` (0 is the text before the first `|`).
    #[must_use]
    pub fn field(&self, index: usize) -> Option<&'a str> {
        self.raw.split('|').nth(index)
    }

    /// How many fields the line has.
    #[must_use]
    pub fn count(&self) -> usize {
        self.raw.split('|').count()
    }

    /// The line kind: the second field of a line that starts with `|`.
    #[must_use]
    pub fn kind(&self) -> Option<&'a str> {
        if self.raw.starts_with('|') {
            self.field(1)
        } else {
            None
        }
    }

    /// The text after `|kind|`, unsplit (the whole of a `|request|` JSON body, `|`s inside it included).
    #[must_use]
    pub fn rest(&self) -> Option<&'a str> {
        let after = self.raw.strip_prefix('|')?;
        let (_, rest) = after.split_once('|')?;
        Some(rest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_splits_like_split_on_the_bar() {
        let line = Line::new("|move|p1a: A|Protect|p1a: A");
        assert_eq!(line.raw(), "|move|p1a: A|Protect|p1a: A");
        let mut fields = line.fields();
        for want in ["", "move", "p1a: A", "Protect", "p1a: A"] {
            assert_eq!(fields.next(), Some(want));
        }
        assert_eq!(fields.next(), None);
        assert_eq!(line.count(), 5);
        assert_eq!(
            (line.field(0), line.field(1), line.field(4), line.field(5)),
            (Some(""), Some("move"), Some("p1a: A"), None)
        );
        assert_eq!(line.kind(), Some("move"));
        assert_eq!(line.rest(), Some("p1a: A|Protect|p1a: A"));
    }

    #[test]
    fn a_line_without_a_leading_bar_has_no_kind() {
        let line = Line::new("plain text|x");
        assert_eq!((line.kind(), line.rest()), (None, None));
        assert_eq!(line.field(0), Some("plain text"));
    }

    #[test]
    fn short_and_empty_lines() {
        assert_eq!(Line::new("").count(), 1);
        assert_eq!(Line::new("").kind(), None);
        assert_eq!(Line::new("|").kind(), Some(""));
        assert_eq!(Line::new("|").rest(), None);
        assert_eq!(Line::new("|upkeep").kind(), Some("upkeep"));
        assert_eq!(Line::new("|upkeep").rest(), None);
        assert_eq!(
            Line::new("|request|{\"a\":\"b|c\"}").rest(),
            Some("{\"a\":\"b|c\"}")
        );
    }
}
