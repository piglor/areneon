//! Text rules of the reducer: Python's `re` patterns, `repr` and `str.lower` over the supported subset (printable
//! ASCII and the printable letters and quotes of [`char_ok`]), the line splitter and the refusal type.

use core::fmt::{self, Write};

use crate::error::Field;
use crate::fixed::{FixedStr, FixedVec};

/// The longest id (`to_id` output) kept.
pub const ID_BYTES: usize = 40;
/// The longest Pokemon name kept (the validator's 18 UTF-16 units are at most 54 bytes).
pub const NAME_BYTES: usize = 64;
/// The longest free text kept (a username, the format name).
pub const TEXT_BYTES: usize = 96;
/// The longest message a refusal holds before the line's `repr` is appended.
pub const MSG_BYTES: usize = 512;
/// Positional fields of one line kept (the count is exact).
pub const ARGS: usize = 8;
/// Tags on one line.
pub const TAGS: usize = 16;
/// The most digits of an integer field read as one.
const MAX_DIGITS: usize = 15;

pub type Id = FixedStr<ID_BYTES>;
pub type Name = FixedStr<NAME_BYTES>;
pub type Text = FixedStr<TEXT_BYTES>;
pub type Msg = FixedStr<MSG_BYTES>;

/// The `ReducerError` subclasses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    UnknownLine,
    UnknownField,
    Malformed,
    Vocabulary,
    OpponentSecret,
    Illusion,
}

impl Class {
    /// The Python class name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Class::UnknownLine => "UnknownLineError",
            Class::UnknownField => "UnknownFieldError",
            Class::Malformed => "MalformedLineError",
            Class::Vocabulary => "VocabularyError",
            Class::OpponentSecret => "OpponentSecretError",
            Class::Illusion => "IllusionError",
        }
    }
}

/// Why a line was not taken.
#[derive(Clone, Copy, Debug)]
pub enum Fail {
    /// A `ReducerError` of the reference: its class and the message before `: <line repr>`.
    Refuse(Class, Msg),
    /// A fixed capacity was exceeded: a fallback, never a truncation.
    Cap(Field),
    /// A situation outside the supported subset, refused up front with a fixed message.
    Unsupported(&'static str),
}

pub type Res<T = ()> = Result<T, Fail>;

/// A `ReducerError` with a formatted message.
pub fn refuse<T>(class: Class, args: fmt::Arguments<'_>) -> Res<T> {
    let mut message = Msg::new();
    if fmt::write(&mut message, args).is_err() {
        return Err(Fail::Cap(Field::Text));
    }
    Err(Fail::Refuse(class, message))
}

/// A capacity refusal.
pub const fn cap<T>(field: Field) -> Res<T> {
    Err(Fail::Cap(field))
}

/// Copy `text` into a fixed string.
pub fn put<const N: usize>(text: &str, field: Field) -> Res<FixedStr<N>> {
    let mut out = FixedStr::<N>::new();
    out.write_str(text).map_err(|_| Fail::Cap(field))?;
    Ok(out)
}

/// A name (`Pokemon` nickname) as kept.
pub fn name_of(text: &str) -> Res<Name> {
    put(text, Field::Nickname)
}

/// The printable letters, marks and quotes outside ASCII that a line may hold (see the Python subset module).
#[must_use]
pub const fn char_ok(c: char) -> bool {
    matches!(c,
        ' '..='~'
        | '\u{a1}'..='\u{ac}'
        | '\u{ae}'..='\u{ff}'
        | '\u{100}'..='\u{12f}'
        | '\u{131}'..='\u{17f}'
        | '\u{2018}'..='\u{201f}')
}

/// The engine's id of a name: lower case, letters and digits only.
pub fn to_id(text: &str) -> Res<Id> {
    let mut out = Id::new();
    for c in text.chars() {
        for lower in c.to_lowercase() {
            if (lower.is_ascii_lowercase() || lower.is_ascii_digit())
                && out.write_char(lower).is_err()
            {
                return cap(Field::Id);
            }
        }
    }
    Ok(out)
}

/// Python's `repr` of a string of the supported subset.
pub fn repr<W: Write>(out: &mut W, text: &str) -> fmt::Result {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    out.write_char(quote)?;
    for c in text.chars() {
        if c == quote || c == '\\' {
            out.write_char('\\')?;
        }
        out.write_char(c)?;
    }
    out.write_char(quote)
}

/// A value displayed through Python's `repr` (`{text!r}`).
pub struct Repr<'a>(pub &'a str);

impl fmt::Display for Repr<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        repr(f, self.0)
    }
}

/// A list of strings displayed as Python's `repr` of a `list[str]`.
pub struct ReprList<'a, 'b>(pub &'b [&'a str]);

impl fmt::Display for ReprList<'_, '_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_char('[')?;
        for (i, item) in self.0.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            repr(f, item)?;
        }
        f.write_char(']')
    }
}

/// `^\[([a-z]+)\]\s*(.*)$` over one field.
#[must_use]
pub fn tag(part: &str) -> Option<(&str, &str)> {
    let inner = part.strip_prefix('[')?;
    let end = inner
        .find(|c: char| !c.is_ascii_lowercase())
        .unwrap_or(inner.len());
    if end == 0 {
        return None;
    }
    let key = inner.get(..end)?;
    let rest = inner.get(end..)?.strip_prefix(']')?;
    Some((key, rest.trim_start_matches(' ')))
}

/// A parsed `^(p[1-4])([a-d])?: (.+)$`.
#[derive(Clone, Copy, Debug)]
pub struct RefParts<'a> {
    /// The side id (`p1`).
    pub side: &'a str,
    /// The position letter as an index (`a` is 0).
    pub letter: Option<usize>,
    pub name: &'a str,
}

/// `^(p[1-4])([a-d])?: (.+)$`.
#[must_use]
pub fn parse_ref(text: &str) -> Option<RefParts<'_>> {
    let side = side_of(text)?;
    let after = text.get(2..)?;
    let (letter, after) = match after.chars().next() {
        Some(c @ 'a'..='d') if after.get(1..).is_some_and(|r| r.starts_with(": ")) => {
            (Some(usize::from(c as u8 - b'a')), after.get(1..)?)
        }
        _ => (None, after),
    };
    let name = after.strip_prefix(": ")?;
    if name.is_empty() {
        return None;
    }
    Some(RefParts { side, letter, name })
}

/// The `p1`..`p4` at the start of `text`.
fn side_of(text: &str) -> Option<&str> {
    let rest = text.strip_prefix('p')?;
    let digit = rest.chars().next()?;
    if !('1'..='4').contains(&digit) {
        return None;
    }
    text.get(..2)
}

/// `^(p[1-4]): `: the side id of a side argument.
#[must_use]
pub fn side_prefix(text: &str) -> Option<&str> {
    let side = side_of(text)?;
    text.get(2..)?.strip_prefix(": ")?;
    Some(side)
}

/// `^(move|ability|item): (.+)$`.
#[must_use]
pub fn prefixed(text: &str) -> Option<(&str, &str)> {
    for kind in ["move", "ability", "item"] {
        if let Some(rest) = text.strip_prefix(kind).and_then(|r| r.strip_prefix(": ")) {
            if !rest.is_empty() {
                return Some((kind, rest));
            }
        }
    }
    None
}

/// `^(?:(move|ability|item): )?([A-Za-z][A-Za-z0-9 '.-]*)$`: the optional kind and the name.
#[must_use]
pub fn volatile_shape(text: &str) -> Option<(Option<&str>, &str)> {
    let (kind, name) = ["move", "ability", "item"]
        .iter()
        .find_map(|k| {
            text.strip_prefix(*k)
                .and_then(|r| r.strip_prefix(": "))
                .map(|r| (Some(*k), r))
        })
        .unwrap_or((None, text));
    let mut chars = name.chars();
    if !chars.next()?.is_ascii_alphabetic() {
        return None;
    }
    if chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, ' ' | '\'' | '.' | '-')) {
        Some((kind, name))
    } else {
        None
    }
}

/// `^\[(?:Unavailable|Invalid) choice\] \S[^\n\r]*$`.
#[must_use]
pub fn error_text(text: &str) -> bool {
    let Some(rest) = text
        .strip_prefix("[Unavailable choice] ")
        .or_else(|| text.strip_prefix("[Invalid choice] "))
    else {
        return false;
    };
    rest.chars().next().is_some_and(|c| c != ' ') && !rest.contains(['\n', '\r'])
}

/// The decimal digits of `text` as an integer, `None` when it is not all digits (and not empty).
fn digits(text: &str) -> Res<Option<i64>> {
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return Ok(None);
    }
    if text.len() > MAX_DIGITS {
        return cap(Field::Number);
    }
    Ok(text.parse::<i64>().ok())
}

/// The reducer's `_integer`: `-?\d+` then `int`.
pub fn integer(text: &str) -> Res<i64> {
    let body = text.strip_prefix('-').unwrap_or(text);
    let Some(value) = digits(body)? else {
        return refuse(
            Class::Malformed,
            format_args!("{} is not an integer", Repr(text)),
        );
    };
    Ok(if text.starts_with('-') { -value } else { value })
}

/// The leading run of ASCII digits of `text` and what follows it.
fn digit_run(text: &str) -> Option<(&str, &str)> {
    let end = text
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(text.len());
    if end == 0 {
        return None;
    }
    Some((text.get(..end)?, text.get(end..)?))
}

/// `^(\d+)(?:/(\d+)([gyr])?)?$`: the numerator, the denominator and the colour class.
pub fn hp_number(number: &str) -> Res<Option<(i64, Option<i64>, Option<char>)>> {
    let Some((num, rest)) = digit_run(number) else {
        return Ok(None);
    };
    let Some(num) = digits(num)? else {
        return Ok(None);
    };
    if rest.is_empty() {
        return Ok(Some((num, None, None)));
    }
    let Some(after) = rest.strip_prefix('/') else {
        return Ok(None);
    };
    let Some((den, tail)) = digit_run(after) else {
        return Ok(None);
    };
    let Some(den) = digits(den)? else {
        return Ok(None);
    };
    let mut chars = tail.chars();
    let colour = match (chars.next(), chars.next()) {
        (None, _) => None,
        (Some(c @ ('g' | 'y' | 'r')), None) => Some(c),
        _ => return Ok(None),
    };
    Ok(Some((num, Some(den), colour)))
}

/// `^L(\d{1,3})$`.
#[must_use]
pub fn level_of(part: &str) -> Option<i64> {
    let digits = part.strip_prefix('L')?;
    if digits.is_empty() || digits.len() > 3 || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse::<i64>().ok()
}

// ---- one line ----

/// A line split as `_parse_line` does: the kind, the positional fields (the first [`ARGS`] kept, all counted), the
/// tags and, for the free-text kinds, what `"|".join(args)` is.
#[derive(Debug)]
pub struct Parsed<'a> {
    pub raw: &'a str,
    pub kind: &'a str,
    args: [&'a str; ARGS],
    argc: usize,
    tags: FixedVec<(&'a str, &'a str), TAGS>,
    pub free: &'a str,
}

/// The display-only tags of the wire protocol (`KNOWN_TAGS`).
const KNOWN_TAGS: [&str; 33] = [
    "identify",
    "from",
    "of",
    "spread",
    "miss",
    "still",
    "silent",
    "anim",
    "upkeep",
    "eat",
    "msg",
    "weak",
    "weaken",
    "wisher",
    "persistent",
    "fail",
    "notarget",
    "damage",
    "consumed",
    "interrupt",
    "partiallytrapped",
    "move",
    "ability",
    "forme",
    "ohko",
    "heavy",
    "broken",
    "fatigue",
    "premajor",
    "source",
    "fromitem",
    "unidentified",
    "ruleid",
];
/// The tags the engine appends once per call: the last value is kept.
const REPEATABLE_TAGS: [&str; 1] = ["spread"];
/// Lines whose text may hold prose: no tag parsing.
const FREE_TEXT: [&str; 7] = [
    "uhtml",
    "uhtmlchange",
    "-message",
    "-hint",
    "rule",
    "tier",
    "error",
];

impl<'a> Parsed<'a> {
    /// Split `raw`.
    pub fn parse(raw: &'a str) -> Res<Self> {
        let Some(rest) = raw.strip_prefix('|') else {
            return refuse(
                Class::Malformed,
                format_args!("a protocol line starts with '|'"),
            );
        };
        let (kind, tail) = match rest.split_once('|') {
            Some((kind, tail)) => (kind, Some(tail)),
            None => (rest, None),
        };
        let mut parsed = Parsed {
            raw,
            kind,
            args: [""; ARGS],
            argc: 0,
            tags: FixedVec::new(),
            free: "",
        };
        if kind == "request" {
            parsed.push_arg(tail.unwrap_or(""));
            return Ok(parsed);
        }
        if kind == "showteam" {
            // `|showteam|SIDE|PACKED`: the packed team holds `|` itself.
            let body = tail.unwrap_or("");
            match body.split_once('|') {
                Some((side, packed)) => {
                    parsed.push_arg(side);
                    parsed.push_arg(packed);
                }
                None => parsed.push_arg(body),
            }
            return Ok(parsed);
        }
        let free_text = FREE_TEXT.contains(&kind);
        if free_text {
            parsed.free = tail.unwrap_or("");
        }
        for part in tail.into_iter().flat_map(|t| t.split('|')) {
            if free_text {
                parsed.push_arg(part);
                continue;
            }
            let Some((name, value)) = tag(part) else {
                if !parsed.tags.is_empty() {
                    return refuse(
                        Class::Malformed,
                        format_args!("a positional field after a tag"),
                    );
                }
                parsed.push_arg(part);
                continue;
            };
            if !KNOWN_TAGS.contains(&name) {
                return refuse(Class::UnknownField, format_args!("unknown tag [{name}]"));
            }
            parsed.set_tag(name, value)?;
        }
        Ok(parsed)
    }

    fn push_arg(&mut self, text: &'a str) {
        if let Some(slot) = self.args.get_mut(self.argc) {
            *slot = text;
        }
        self.argc += 1;
    }

    fn set_tag(&mut self, name: &'a str, value: &'a str) -> Res {
        if let Some(found) = self.tags.as_mut_slice().iter_mut().find(|t| t.0 == name) {
            if !REPEATABLE_TAGS.contains(&name) && (found.1 != value || !value.is_empty()) {
                return refuse(Class::Malformed, format_args!("duplicate tag [{name}]"));
            }
            found.1 = value;
            return Ok(());
        }
        self.tags
            .push(Field::Tags, (name, value))
            .map_err(|_| Fail::Cap(Field::Tags))
    }

    /// `args[i]`.
    #[must_use]
    pub fn arg(&self, i: usize) -> &'a str {
        self.args.get(i).copied().unwrap_or("")
    }

    /// How many positional fields the line has.
    #[must_use]
    pub const fn argc(&self) -> usize {
        self.argc
    }

    /// `tags.get(key)`.
    #[must_use]
    pub fn tag(&self, key: &str) -> Option<&'a str> {
        self.tags
            .as_slice()
            .iter()
            .find(|t| t.0 == key)
            .map(|t| t.1)
    }

    /// `_arity`.
    pub fn arity(&self, low: usize, high: Option<usize>) -> Res {
        let kind = if self.kind.is_empty() {
            "blank"
        } else {
            self.kind
        };
        if self.argc < low {
            return refuse(
                Class::Malformed,
                format_args!("{kind} needs at least {low} fields"),
            );
        }
        if let Some(high) = high {
            if self.argc > high {
                return refuse(
                    Class::UnknownField,
                    format_args!("{kind} carries more than {high} fields"),
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use std::string::ToString;

    #[test]
    fn ids_lower_case_and_drop_everything_else() {
        assert_eq!(to_id("Mr. Mime-Galar").unwrap().as_str(), "mrmimegalar");
        assert_eq!(to_id("Farfetch\u{2019}d").unwrap().as_str(), "farfetchd");
        assert_eq!(to_id("").unwrap().as_str(), "");
        assert!(matches!(
            to_id("abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz"),
            Err(Fail::Cap(Field::Id))
        ));
    }

    #[test]
    fn repr_follows_python() {
        assert_eq!(Repr("a").to_string(), "'a'");
        assert_eq!(Repr("it's").to_string(), "\"it's\"");
        assert_eq!(Repr("a\\b").to_string(), "'a\\\\b'");
        assert_eq!(Repr("it's \"x\"").to_string(), "'it\\'s \"x\"'");
        assert_eq!(ReprList(&["a", "b'c"]).to_string(), "['a', \"b'c\"]");
        assert_eq!(ReprList(&[]).to_string(), "[]");
    }

    #[test]
    fn the_character_subset_is_the_printable_one() {
        for c in [' ', '~', '\u{e9}', '\u{2019}', '\u{131}', '\u{17f}'] {
            assert!(char_ok(c), "{c:?}");
        }
        for c in [
            '\u{1f}', '\u{7f}', '\u{a0}', '\u{ad}', '\u{130}', '\u{180}', '\u{2017}', '\u{2020}',
        ] {
            assert!(!char_ok(c), "{c:?}");
        }
    }

    #[test]
    fn tags_references_and_prefixes() {
        assert_eq!(
            tag("[from] item: Leftovers"),
            Some(("from", "item: Leftovers"))
        );
        assert_eq!(tag("[still]"), Some(("still", "")));
        assert_eq!(tag("[a1]"), None);
        assert_eq!(tag("[]"), None);
        assert_eq!(tag("plain"), None);
        let r = parse_ref("p1a: Pikachu").unwrap();
        assert_eq!((r.side, r.letter, r.name), ("p1", Some(0), "Pikachu"));
        let r = parse_ref("p2: Nick").unwrap();
        assert_eq!((r.side, r.letter, r.name), ("p2", None, "Nick"));
        let r = parse_ref("p1d: x").unwrap();
        assert_eq!(r.letter, Some(3));
        let r = parse_ref("p1a: a: b").unwrap();
        assert_eq!((r.letter, r.name), (Some(0), "a: b"));
        assert!(parse_ref("p5a: x").is_none());
        assert!(parse_ref("p1a: ").is_none());
        assert!(parse_ref("p1ax: x").is_none());
        assert!(parse_ref("x").is_none());
        assert_eq!(side_prefix("p2: Nick"), Some("p2"));
        assert_eq!(side_prefix("p2a: Nick"), None);
        assert_eq!(prefixed("move: Tackle"), Some(("move", "Tackle")));
        assert_eq!(prefixed("move: "), None);
        assert_eq!(prefixed("other: x"), None);
        assert_eq!(
            volatile_shape("move: Fire Spin"),
            Some((Some("move"), "Fire Spin"))
        );
        assert_eq!(volatile_shape("Taunt"), Some((None, "Taunt")));
        assert_eq!(volatile_shape("1x"), None);
        assert_eq!(volatile_shape("a_b"), None);
        assert_eq!(volatile_shape(""), None);
        assert!(error_text("[Unavailable choice] Can't move"));
        assert!(error_text("[Invalid choice] x"));
        assert!(!error_text("[Invalid choice]  x"));
        assert!(!error_text("[Invalid choice] "));
        assert!(!error_text("other"));
    }

    #[test]
    fn numbers_follow_the_patterns() {
        assert_eq!(integer("12").unwrap(), 12);
        assert_eq!(integer("-3").unwrap(), -3);
        assert!(matches!(
            integer("x"),
            Err(Fail::Refuse(Class::Malformed, _))
        ));
        assert!(matches!(
            integer(""),
            Err(Fail::Refuse(Class::Malformed, _))
        ));
        assert!(matches!(
            integer("1234567890123456"),
            Err(Fail::Cap(Field::Number))
        ));
        assert_eq!(hp_number("5").unwrap(), Some((5, None, None)));
        assert_eq!(hp_number("5/9").unwrap(), Some((5, Some(9), None)));
        assert_eq!(
            hp_number("50/100g").unwrap(),
            Some((50, Some(100), Some('g')))
        );
        assert_eq!(hp_number("5/9x").unwrap(), None);
        assert_eq!(hp_number("5/9gg").unwrap(), None);
        assert_eq!(hp_number("5x").unwrap(), None);
        assert_eq!(hp_number("5/").unwrap(), None);
        assert_eq!(hp_number("x").unwrap(), None);
        assert!(matches!(
            hp_number("1234567890123456"),
            Err(Fail::Cap(Field::Number))
        ));
        assert!(matches!(
            hp_number("5/1234567890123456"),
            Err(Fail::Cap(Field::Number))
        ));
        assert_eq!(level_of("L50"), Some(50));
        assert_eq!(level_of("L1000"), None);
        assert_eq!(level_of("L"), None);
        assert_eq!(level_of("50"), None);
        assert_eq!(level_of("Lx"), None);
    }

    #[test]
    fn a_line_splits_into_kind_fields_and_tags() {
        let p = Parsed::parse("|move|p1a: A|Tackle|p2a: B|[spread] p2a|[spread] p2b").unwrap();
        assert_eq!(
            (p.kind, p.argc(), p.arg(1), p.arg(7)),
            ("move", 3, "Tackle", "")
        );
        assert_eq!(p.tag("spread"), Some("p2b"));
        assert_eq!(p.tag("from"), None);
        let p = Parsed::parse("|request|{\"a\":\"b|c\"}").unwrap();
        assert_eq!((p.kind, p.arg(0)), ("request", "{\"a\":\"b|c\"}"));
        let p = Parsed::parse("|showteam|p1|a|b|c").unwrap();
        assert_eq!((p.argc(), p.arg(0), p.arg(1)), (2, "p1", "a|b|c"));
        let p = Parsed::parse("|showteam|p1").unwrap();
        assert_eq!(p.argc(), 1);
        let p = Parsed::parse("|rule|Species Clause: [x]|y").unwrap();
        assert_eq!(
            (p.argc(), p.free, p.tag("x")),
            (2, "Species Clause: [x]|y", None)
        );
        let p = Parsed::parse("|").unwrap();
        assert_eq!((p.kind, p.argc()), ("", 0));
        let p = Parsed::parse("|upkeep").unwrap();
        assert_eq!((p.kind, p.argc(), p.free), ("upkeep", 0, ""));
        let p = Parsed::parse("|-fail|a|b|c|d|e|f|g|h|i|j").unwrap();
        assert_eq!((p.argc(), p.arg(9)), (10, ""));
        for (raw, class) in [
            ("nope", Class::Malformed),
            ("|x|[from] a|plain", Class::Malformed),
            ("|x|[unknown] a", Class::UnknownField),
            ("|x|[from] a|[from] b", Class::Malformed),
            ("|x|[miss]|[miss] y", Class::Malformed),
        ] {
            assert!(
                matches!(Parsed::parse(raw), Err(Fail::Refuse(c, _)) if c == class),
                "{raw}"
            );
        }
        assert!(Parsed::parse("|x|[miss]|[miss]").is_ok());
        let many = "|x|[from] 1|[of] 2|[spread] 3|[miss] 4|[still] 5|[silent] 6|[anim] 7|[upkeep] 8|[eat] 9|[msg] a|[weak] b|[weaken] c|[wisher] d|[persistent] e|[fail] f|[notarget] g|[damage] h";
        assert!(matches!(Parsed::parse(many), Err(Fail::Cap(Field::Tags))));
    }

    #[test]
    fn arity_names_the_line() {
        let p = Parsed::parse("|turn").unwrap();
        assert!(matches!(
            p.arity(1, Some(1)),
            Err(Fail::Refuse(Class::Malformed, m)) if m.as_str() == "turn needs at least 1 fields"
        ));
        let p = Parsed::parse("|turn|1|2").unwrap();
        assert!(matches!(
            p.arity(1, Some(1)),
            Err(Fail::Refuse(Class::UnknownField, m)) if m.as_str() == "turn carries more than 1 fields"
        ));
        assert!(p.arity(1, None).is_ok());
        let blank = Parsed::parse("|").unwrap();
        assert!(matches!(
            blank.arity(1, None),
            Err(Fail::Refuse(_, m)) if m.as_str() == "blank needs at least 1 fields"
        ));
    }

    #[test]
    fn a_message_that_does_not_fit_is_a_capacity_refusal() {
        let long = "x".repeat(MSG_BYTES + 1);
        assert!(matches!(
            refuse::<()>(Class::Malformed, format_args!("{long}")),
            Err(Fail::Cap(Field::Text))
        ));
        assert!(name_of("short").is_ok());
        assert!(matches!(
            name_of(&"n".repeat(NAME_BYTES + 1)),
            Err(Fail::Cap(Field::Nickname))
        ));
        assert_eq!(Class::Illusion.name(), "IllusionError");
        assert_eq!(Class::UnknownLine.name(), "UnknownLineError");
        assert_eq!(Class::UnknownField.name(), "UnknownFieldError");
        assert_eq!(Class::Vocabulary.name(), "VocabularyError");
        assert_eq!(Class::OpponentSecret.name(), "OpponentSecretError");
    }
}
