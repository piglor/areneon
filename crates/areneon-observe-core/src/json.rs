//! A streaming JCS writer for the state trees of the views (ADR-033 sections 3 and 7): objects, arrays, strings,
//! integers and booleans written straight to a [`fmt::Write`], in the bytes RFC 8785 gives. The caller writes object
//! keys in ascending UTF-16 code-unit order (what JCS sorts by; nicknames may be non-ASCII) and the writer refuses a key
//! out of order, a value without its key and a key longer than [`KEY_BYTES`]: a view cannot emit non-canonical JSON.
//! The first error poisons the writer: every later call and `finish` return it, so no failure is half applied.

use core::fmt::{self, Write};

use crate::fixed::FixedStr;

/// The deepest nesting a state tree may have.
pub const DEPTH: usize = 12;
/// The longest object key.
pub const KEY_BYTES: usize = 160;
/// The largest integer a JCS number holds exactly (`Number.MAX_SAFE_INTEGER`).
pub const MAX_SAFE: i64 = 9_007_199_254_740_991;

/// Why a write was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriteError {
    /// The output refused the text (it was full).
    Output,
    /// A key that is too long, or does not sort after the previous key of its object (UTF-16 order).
    Key,
    /// A value where a key was due, a key where a value was due, or a closer that does not match.
    State,
    /// Nested deeper than [`DEPTH`].
    Depth,
    /// An integer outside ±(2^53 - 1).
    Number,
}

impl From<fmt::Error> for WriteError {
    fn from(_: fmt::Error) -> Self {
        WriteError::Output
    }
}

/// Whether `a` sorts before `b` by UTF-16 code units, which is how RFC 8785 orders keys.
fn utf16_less(a: &str, b: &str) -> bool {
    a.encode_utf16().lt(b.encode_utf16())
}

#[derive(Clone, Copy, Debug, Default)]
struct Frame {
    object: bool,
    count: usize,
    key_pending: bool,
    last_key: FixedStr<KEY_BYTES>,
}

/// The writer. Create it over an output, write one value, then [`JsonWriter::finish`].
#[derive(Debug)]
pub struct JsonWriter<'w, W: Write> {
    out: &'w mut W,
    stack: [Frame; DEPTH],
    depth: usize,
    done: bool,
    failed: Option<WriteError>,
}

impl<'w, W: Write> JsonWriter<'w, W> {
    /// A writer over `out`.
    pub fn new(out: &'w mut W) -> Self {
        JsonWriter {
            out,
            stack: [Frame::default(); DEPTH],
            depth: 0,
            done: false,
            failed: None,
        }
    }

    /// Run `step`; the first error is kept and returned by every later call.
    fn guard(
        &mut self,
        step: impl FnOnce(&mut Self) -> Result<(), WriteError>,
    ) -> Result<(), WriteError> {
        if let Some(error) = self.failed {
            return Err(error);
        }
        let result = step(self);
        if let Err(error) = result {
            self.failed = Some(error);
        }
        result
    }

    fn top(&mut self) -> Option<&mut Frame> {
        let at = self.depth.checked_sub(1)?;
        self.stack.get_mut(at)
    }

    /// Everything that precedes a value: the comma, and the checks that a value may stand here.
    fn before_value(&mut self) -> Result<(), WriteError> {
        match self.top() {
            None => {
                if self.done {
                    return Err(WriteError::State);
                }
            }
            Some(frame) if frame.object => {
                if !frame.key_pending {
                    return Err(WriteError::State);
                }
                frame.key_pending = false;
            }
            Some(frame) => {
                let comma = frame.count > 0;
                frame.count += 1;
                if comma {
                    self.out.write_char(',')?;
                }
            }
        }
        Ok(())
    }

    fn after_value(&mut self) {
        if self.depth == 0 {
            self.done = true;
        }
    }

    fn open(&mut self, object: bool, bracket: char) -> Result<(), WriteError> {
        if self.depth >= DEPTH {
            return Err(WriteError::Depth);
        }
        self.before_value()?;
        let frame = self.stack.get_mut(self.depth).ok_or(WriteError::Depth)?;
        *frame = Frame {
            object,
            ..Frame::default()
        };
        self.depth += 1;
        self.out.write_char(bracket)?;
        Ok(())
    }

    fn close(&mut self, object: bool, bracket: char) -> Result<(), WriteError> {
        let frame = self.top().ok_or(WriteError::State)?;
        if frame.object != object || frame.key_pending {
            return Err(WriteError::State);
        }
        self.depth -= 1;
        self.out.write_char(bracket)?;
        self.after_value();
        Ok(())
    }

    /// Start an object.
    ///
    /// # Errors
    /// [`WriteError`] when a value may not stand here, the nesting is too deep or the output is full.
    pub fn begin_object(&mut self) -> Result<(), WriteError> {
        self.guard(Self::begin_object_inner)
    }

    fn begin_object_inner(&mut self) -> Result<(), WriteError> {
        self.open(true, '{')
    }

    /// End the object.
    ///
    /// # Errors
    /// [`WriteError::State`] when no object is open or a key has no value.
    pub fn end_object(&mut self) -> Result<(), WriteError> {
        self.guard(Self::end_object_inner)
    }

    fn end_object_inner(&mut self) -> Result<(), WriteError> {
        self.close(true, '}')
    }

    /// Start an array.
    ///
    /// # Errors
    /// As [`JsonWriter::begin_object`].
    pub fn begin_array(&mut self) -> Result<(), WriteError> {
        self.guard(Self::begin_array_inner)
    }

    fn begin_array_inner(&mut self) -> Result<(), WriteError> {
        self.open(false, '[')
    }

    /// End the array.
    ///
    /// # Errors
    /// [`WriteError::State`] when no array is open.
    pub fn end_array(&mut self) -> Result<(), WriteError> {
        self.guard(Self::end_array_inner)
    }

    fn end_array_inner(&mut self) -> Result<(), WriteError> {
        self.close(false, ']')
    }

    /// Write an object key; keys must ascend.
    ///
    /// # Errors
    /// [`WriteError::Key`] for a too long or out-of-order (UTF-16) key, [`WriteError::State`] outside an object or
    /// after another key.
    pub fn key(&mut self, key: &str) -> Result<(), WriteError> {
        self.guard(|w| w.key_inner(key))
    }

    fn key_inner(&mut self, key: &str) -> Result<(), WriteError> {
        let frame = self.top().ok_or(WriteError::State)?;
        if !frame.object || frame.key_pending {
            return Err(WriteError::State);
        }
        if frame.count > 0 && !utf16_less(frame.last_key.as_str(), key) {
            return Err(WriteError::Key);
        }
        let mut next = FixedStr::<KEY_BYTES>::new();
        next.write_str(key).map_err(|_| WriteError::Key)?;
        let comma = frame.count > 0;
        if comma {
            self.out.write_char(',')?;
        }
        self.string_body(key)?;
        self.out.write_char(':')?;
        let frame = self.top().ok_or(WriteError::State)?;
        frame.last_key = next;
        frame.count += 1;
        frame.key_pending = true;
        Ok(())
    }

    fn string_body(&mut self, text: &str) -> Result<(), WriteError> {
        self.out.write_char('"')?;
        for c in text.chars() {
            match c {
                '"' => self.out.write_str("\\\"")?,
                '\\' => self.out.write_str("\\\\")?,
                '\u{8}' => self.out.write_str("\\b")?,
                '\u{c}' => self.out.write_str("\\f")?,
                '\n' => self.out.write_str("\\n")?,
                '\r' => self.out.write_str("\\r")?,
                '\t' => self.out.write_str("\\t")?,
                c if c < ' ' => write!(self.out, "\\u{:04x}", u32::from(c))?,
                c => self.out.write_char(c)?,
            }
        }
        self.out.write_char('"')?;
        Ok(())
    }

    /// Write a string value, escaped as `JSON.stringify` does.
    ///
    /// # Errors
    /// [`WriteError`] when a value may not stand here or the output is full.
    pub fn string(&mut self, text: &str) -> Result<(), WriteError> {
        self.guard(|w| w.string_inner(text))
    }

    fn string_inner(&mut self, text: &str) -> Result<(), WriteError> {
        self.before_value()?;
        self.string_body(text)?;
        self.after_value();
        Ok(())
    }

    /// Write an integer value.
    ///
    /// # Errors
    /// [`WriteError::Number`] outside ±(2^53 - 1), otherwise as [`JsonWriter::string`].
    pub fn integer(&mut self, value: i64) -> Result<(), WriteError> {
        self.guard(|w| w.integer_inner(value))
    }

    fn integer_inner(&mut self, value: i64) -> Result<(), WriteError> {
        if !(-MAX_SAFE..=MAX_SAFE).contains(&value) {
            return Err(WriteError::Number);
        }
        self.before_value()?;
        write!(self.out, "{value}")?;
        self.after_value();
        Ok(())
    }

    /// Write a number of millionths as the decimal JCS gives it (`0.5`, `0.333333`, `1`, `0`): the shortest form of
    /// a float rounded to six places, which is what the reducer's `hp_fraction` is.
    ///
    /// # Errors
    /// [`WriteError::Number`] outside 0..=1,000,000, otherwise as [`JsonWriter::string`].
    pub fn millionths(&mut self, value: i64) -> Result<(), WriteError> {
        self.guard(|w| w.millionths_inner(value))
    }

    fn millionths_inner(&mut self, value: i64) -> Result<(), WriteError> {
        if !(0..=1_000_000).contains(&value) {
            return Err(WriteError::Number);
        }
        self.before_value()?;
        let whole = value / 1_000_000;
        let mut fraction = value % 1_000_000;
        if fraction == 0 {
            write!(self.out, "{whole}")?;
        } else {
            let mut digits = [b'0'; 6];
            for slot in digits.iter_mut().rev() {
                *slot = b'0' + u8::try_from(fraction % 10).unwrap_or(0);
                fraction /= 10;
            }
            let mut end = digits.len();
            while end > 0 && digits.get(end - 1) == Some(&b'0') {
                end -= 1;
            }
            write!(self.out, "{whole}.")?;
            for digit in digits.iter().take(end) {
                self.out.write_char(char::from(*digit))?;
            }
        }
        self.after_value();
        Ok(())
    }

    /// Write a boolean value.
    ///
    /// # Errors
    /// As [`JsonWriter::string`].
    pub fn boolean(&mut self, value: bool) -> Result<(), WriteError> {
        self.guard(|w| w.boolean_inner(value))
    }

    fn boolean_inner(&mut self, value: bool) -> Result<(), WriteError> {
        self.before_value()?;
        self.out.write_str(if value { "true" } else { "false" })?;
        self.after_value();
        Ok(())
    }

    /// Write `null`.
    ///
    /// # Errors
    /// As [`JsonWriter::string`].
    pub fn null(&mut self) -> Result<(), WriteError> {
        self.guard(Self::null_inner)
    }

    fn null_inner(&mut self) -> Result<(), WriteError> {
        self.before_value()?;
        self.out.write_str("null")?;
        self.after_value();
        Ok(())
    }

    /// End the document: one complete value must have been written.
    ///
    /// # Errors
    /// [`WriteError::State`] when nothing was written or a container is still open.
    pub const fn finish(&self) -> Result<(), WriteError> {
        if let Some(error) = self.failed {
            return Err(error);
        }
        if self.done && self.depth == 0 {
            Ok(())
        } else {
            Err(WriteError::State)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixed::FixedStr;

    fn render(
        build: impl FnOnce(&mut JsonWriter<'_, FixedStr<256>>) -> Result<(), WriteError>,
    ) -> Result<FixedStr<256>, WriteError> {
        let mut out = FixedStr::<256>::new();
        {
            let mut w = JsonWriter::new(&mut out);
            build(&mut w)?;
            w.finish()?;
        }
        Ok(out)
    }

    #[test]
    fn millionths_are_the_shortest_decimal() {
        for (value, want) in [
            (0, "0"),
            (1, "0.000001"),
            (500_000, "0.5"),
            (333_333, "0.333333"),
            (7_812, "0.007812"),
            (1_000_000, "1"),
        ] {
            let out = render(|w| w.millionths(value)).unwrap();
            assert_eq!(out.as_str(), want, "{value}");
        }
        assert_eq!(
            render(|w| w.millionths(-1)).unwrap_err(),
            WriteError::Number
        );
        assert_eq!(
            render(|w| w.millionths(1_000_001)).unwrap_err(),
            WriteError::Number
        );
        let in_array = render(|w| {
            w.begin_array()?;
            w.millionths(250_000)?;
            w.millionths(1_000_000)?;
            w.end_array()
        })
        .unwrap();
        assert_eq!(in_array.as_str(), "[0.25,1]");
    }

    #[test]
    fn it_writes_nested_values_in_canonical_form() {
        let out = render(|w| {
            w.begin_object()?;
            w.key("a")?;
            w.begin_array()?;
            w.integer(1)?;
            w.integer(-2)?;
            w.null()?;
            w.boolean(true)?;
            w.string("x")?;
            w.end_array()?;
            w.key("b")?;
            w.begin_object()?;
            w.end_object()?;
            w.key("c")?;
            w.boolean(false)?;
            w.end_object()
        })
        .unwrap();
        assert_eq!(
            out.as_str(),
            r#"{"a":[1,-2,null,true,"x"],"b":{},"c":false}"#
        );
    }

    #[test]
    fn strings_are_escaped_as_json_stringify_does() {
        let out =
            render(|w| w.string("a\"b\\c\u{8}\u{c}\n\r\t\u{1}\u{1f}\u{7f}\u{2028}\u{e9}\u{1f600}"))
                .unwrap();
        assert_eq!(
            out.as_str(),
            "\"a\\\"b\\\\c\\b\\f\\n\\r\\t\\u0001\\u001f\u{7f}\u{2028}\u{e9}\u{1f600}\""
        );
    }

    #[test]
    fn keys_must_ascend_and_be_ascii() {
        let order = render(|w| {
            w.begin_object()?;
            w.key("b")?;
            w.null()?;
            w.key("a")
        });
        assert_eq!(order, Err(WriteError::Key));
        let same = render(|w| {
            w.begin_object()?;
            w.key("a")?;
            w.null()?;
            w.key("a")
        });
        assert_eq!(same, Err(WriteError::Key));
        // Non-ASCII keys (nicknames) are fine, ordered by UTF-16 code units: the astral pair D83D DE00 sorts before U+E000.
        let astral = render(|w| {
            w.begin_object()?;
            w.key("\u{1f600}")?;
            w.null()?;
            w.key("\u{e000}")?;
            w.null()?;
            w.end_object()
        })
        .unwrap();
        assert_eq!(astral.as_str(), "{\"\u{1f600}\":null,\"\u{e000}\":null}");
        let backwards = render(|w| {
            w.begin_object()?;
            w.key("\u{e000}")?;
            w.null()?;
            w.key("\u{1f600}")
        });
        assert_eq!(backwards, Err(WriteError::Key));
        let long = "k".repeat(KEY_BYTES + 1);
        assert_eq!(
            render(|w| {
                w.begin_object()?;
                w.key(&long)
            }),
            Err(WriteError::Key)
        );
    }

    #[test]
    #[allow(clippy::redundant_closure, clippy::redundant_closure_for_method_calls)]
    fn misplaced_values_and_closers_are_refused() {
        assert_eq!(
            render(|w| {
                w.begin_object()?;
                w.null()
            }),
            Err(WriteError::State)
        );
        assert_eq!(
            render(|w| {
                w.begin_object()?;
                w.key("a")?;
                w.end_object()
            }),
            Err(WriteError::State)
        );
        assert_eq!(
            render(|w| {
                w.begin_object()?;
                w.key("a")?;
                w.key("b")
            }),
            Err(WriteError::State)
        );
        assert_eq!(
            render(|w| {
                w.begin_array()?;
                w.key("a")
            }),
            Err(WriteError::State)
        );
        assert_eq!(render(|w| w.key("a")), Err(WriteError::State));
        assert_eq!(render(|w| w.end_object()), Err(WriteError::State));
        assert_eq!(
            render(|w| {
                w.begin_object()?;
                w.end_array()
            }),
            Err(WriteError::State)
        );
        assert_eq!(
            render(|w| {
                w.begin_array()?;
                w.end_object()
            }),
            Err(WriteError::State)
        );
        assert_eq!(
            render(|w| {
                w.null()?;
                w.null()
            }),
            Err(WriteError::State)
        );
        assert_eq!(render(|w| w.begin_array()), Err(WriteError::State));
        assert_eq!(render(|_| Ok(())), Err(WriteError::State));
    }

    #[test]
    fn the_first_error_poisons_the_writer() {
        let mut out = FixedStr::<64>::new();
        let mut w = JsonWriter::new(&mut out);
        w.begin_object().unwrap();
        w.key("b").unwrap();
        w.null().unwrap();
        assert_eq!(w.key("a"), Err(WriteError::Key));
        // Every later call, and finish, return that error, whatever they would have done alone.
        assert_eq!(w.key("c"), Err(WriteError::Key));
        assert_eq!(w.end_object(), Err(WriteError::Key));
        assert_eq!(w.null(), Err(WriteError::Key));
        assert_eq!(w.finish(), Err(WriteError::Key));
        // A refused key leaves no half-written state: nothing of it reached the output.
        assert_eq!(out.as_str(), r#"{"b":null"#);
    }

    #[test]
    fn a_too_deep_open_writes_nothing_and_a_full_output_poisons() {
        let mut out = FixedStr::<64>::new();
        let mut w = JsonWriter::new(&mut out);
        for _ in 0..DEPTH {
            w.begin_array().unwrap();
        }
        assert_eq!(w.begin_array(), Err(WriteError::Depth));
        assert_eq!(w.integer(1), Err(WriteError::Depth));
        assert_eq!(out.len(), DEPTH);
        let mut tiny = FixedStr::<6>::new();
        let mut w = JsonWriter::new(&mut tiny);
        w.begin_object().unwrap();
        assert_eq!(w.key("abcdef"), Err(WriteError::Output));
        assert_eq!(w.end_object(), Err(WriteError::Output));
    }

    #[test]
    fn numbers_and_depth_and_output_are_bounded() {
        assert_eq!(render(|w| w.integer(MAX_SAFE + 1)), Err(WriteError::Number));
        assert_eq!(
            render(|w| w.integer(-MAX_SAFE - 1)),
            Err(WriteError::Number)
        );
        assert_eq!(
            render(|w| w.integer(MAX_SAFE)).unwrap().as_str(),
            "9007199254740991"
        );
        assert_eq!(
            render(|w| {
                for _ in 0..=DEPTH {
                    w.begin_array()?;
                }
                Ok(())
            }),
            Err(WriteError::Depth)
        );
        let mut tiny = FixedStr::<3>::new();
        let mut w = JsonWriter::new(&mut tiny);
        assert_eq!(w.string("abcd"), Err(WriteError::Output));
    }
}
