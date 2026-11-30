//! The RFC 8785 (JCS) writer of the std shell (ADR-033 section 7).
//!
//! It canonicalises a parsed JSON value to the bytes `canonical-json.ts` (`jcs`) and Python (`areneon_contracts.jcs`)
//! give: keys sorted by UTF-16 code units, strings escaped as ECMAScript's `JSON.stringify` does (U+0000 to U+001F
//! escaped, U+007F, U+2028 and U+2029 raw), numbers as `Number::toString`. A lone surrogate cannot reach it: a Rust
//! string cannot hold one and the JSON parser rejects `\uD800`.

use std::fmt::Write;

use serde_json::{Number, Value};

/// Why a text or value cannot be canonicalised.
#[derive(Debug, PartialEq, Eq)]
pub enum JcsError {
    /// The text is not JSON (a lone surrogate escape included).
    Parse(String),
    /// A number that JCS cannot print (an integer beyond what a double holds exactly is accepted as written; this is a non-finite float, which JSON cannot spell).
    Number,
}

impl std::fmt::Display for JcsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            JcsError::Parse(why) => write!(f, "jcs: not JSON: {why}"),
            JcsError::Number => f.write_str("jcs: unprintable number"),
        }
    }
}

impl std::error::Error for JcsError {}

/// Parse `text` and write its canonical form.
///
/// # Errors
/// [`JcsError::Parse`] when `text` is not JSON.
pub fn canonicalize_str(text: &str) -> Result<String, JcsError> {
    let value: Value = serde_json::from_str(text).map_err(|e| JcsError::Parse(e.to_string()))?;
    canonicalize(&value)
}

/// The canonical form of a value.
///
/// # Errors
/// [`JcsError::Number`] for a number with no finite double value.
pub fn canonicalize(value: &Value) -> Result<String, JcsError> {
    let mut out = String::new();
    write_value(value, &mut out)?;
    Ok(out)
}

fn write_value(value: &Value, out: &mut String) -> Result<(), JcsError> {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&number(n)?),
        Value::String(s) => write_string(s, out),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_value(item, out)?;
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort_by(|a, b| a.encode_utf16().cmp(b.encode_utf16()));
            out.push('{');
            for (i, key) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_string(key, out);
                out.push(':');
                if let Some(item) = map.get(key) {
                    write_value(item, out)?;
                }
            }
            out.push('}');
        }
    }
    Ok(())
}

fn write_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn number(n: &Number) -> Result<String, JcsError> {
    if let Some(i) = n.as_i64() {
        // An integer a double holds exactly prints as written; beyond it the double's own shortest form is what a JS reader holds.
        if i.unsigned_abs() <= (1 << 53) {
            return Ok(i.to_string());
        }
    } else if let Some(u) = n.as_u64()
        && u <= (1 << 53)
    {
        return Ok(u.to_string());
    }
    n.as_f64()
        .filter(|f| f.is_finite())
        .map(es_number)
        .ok_or(JcsError::Number)
}

/// ECMAScript `Number::toString` of a finite double (ECMA-262 section 6.1.6.1.20).
#[must_use]
pub fn es_number(value: f64) -> String {
    if value == 0.0 {
        return "0".to_owned();
    }
    let mut out = String::new();
    if value < 0.0 {
        out.push('-');
    }
    // `{:e}` gives the shortest digits that round-trip, as `d.ddde<exp>`: the digits and exponent ECMAScript's rule starts from.
    let scientific = format!("{:e}", value.abs());
    let (mantissa, exponent) = scientific
        .split_once('e')
        .unwrap_or((scientific.as_str(), "0"));
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let exp: i32 = exponent.parse().unwrap_or(0);
    let k = i32::try_from(digits.len()).unwrap_or(i32::MAX);
    let n = exp + 1;
    if k <= n && n <= 21 {
        out.push_str(&digits);
        out.push_str(&"0".repeat(usize::try_from(n - k).unwrap_or(0)));
    } else if 0 < n && n <= 21 {
        let split = usize::try_from(n).unwrap_or(0);
        out.push_str(digits.get(..split).unwrap_or(""));
        out.push('.');
        out.push_str(digits.get(split..).unwrap_or(""));
    } else if -6 < n && n <= 0 {
        out.push_str("0.");
        out.push_str(&"0".repeat(usize::try_from(-n).unwrap_or(0)));
        out.push_str(&digits);
    } else {
        let sign = if n - 1 < 0 { '-' } else { '+' };
        let magnitude = (n - 1).abs();
        let mut chars = digits.chars();
        if let Some(first) = chars.next() {
            out.push(first);
        }
        let rest: String = chars.collect();
        if !rest.is_empty() {
            out.push('.');
            out.push_str(&rest);
        }
        let _ = write!(out, "e{sign}{magnitude}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escapes_follow_json_stringify() {
        assert_eq!(
            canonicalize_str(r#""a\"b\\c\u0008\u000c\n\r\t\u0001\u001f""#).unwrap(),
            r#""a\"b\\c\b\f\n\r\t\u0001\u001f""#
        );
        // U+007F, U+2028 and U+2029 are raw.
        assert_eq!(
            canonicalize_str("\"\u{7f}\u{2028}\u{2029}\"").unwrap(),
            "\"\u{7f}\u{2028}\u{2029}\""
        );
    }

    #[test]
    fn a_lone_surrogate_is_refused() {
        assert!(matches!(
            canonicalize_str(r#""\ud800""#),
            Err(JcsError::Parse(_))
        ));
        assert!(matches!(
            canonicalize_str(r#"{"\udc00":1}"#),
            Err(JcsError::Parse(_))
        ));
        assert_eq!(canonicalize_str(r#""😀""#).unwrap(), "\"\u{1f600}\"");
    }

    #[test]
    fn keys_sort_by_utf16_code_units() {
        // U+1F600 is the pair D83D DE00, which sorts before U+E000 (a plain code-point sort says the opposite).
        assert_eq!(
            canonicalize_str("{\"\u{e000}\":1,\"\u{1f600}\":2,\"b\":3}").unwrap(),
            "{\"b\":3,\"\u{1f600}\":2,\"\u{e000}\":1}"
        );
    }

    #[test]
    fn numbers_print_the_ecmascript_way() {
        for (input, want) in [
            ("-0.0", "0"),
            ("4.0", "4"),
            ("1e-7", "1e-7"),
            ("0.000001", "0.000001"),
            ("1e21", "1e+21"),
            ("1e20", "100000000000000000000"),
            ("123.456", "123.456"),
            ("-1.5e-10", "-1.5e-10"),
            ("1.5e300", "1.5e+300"),
            ("9007199254740991", "9007199254740991"),
            ("-9007199254740991", "-9007199254740991"),
            ("12345678901234567890", "12345678901234567000"),
            ("-9007199254740993", "-9007199254740992"),
        ] {
            assert_eq!(canonicalize_str(input).unwrap(), want, "{input}");
        }
    }

    #[test]
    fn structures_nest_and_null_prints() {
        assert_eq!(
            canonicalize_str(r#" { "b" : [ true , null , false ] , "a" : { } } "#).unwrap(),
            r#"{"a":{},"b":[true,null,false]}"#
        );
    }

    #[test]
    fn not_json_is_a_parse_error_that_displays() {
        let error = canonicalize_str("{").unwrap_err();
        assert!(error.to_string().starts_with("jcs: not JSON"));
        assert_eq!(JcsError::Number.to_string(), "jcs: unprintable number");
    }
}
