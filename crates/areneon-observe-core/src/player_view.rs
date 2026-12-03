//! `PlayerView` (ADR-033 section 2): what the brand checks, in the core.
//!
//! The core holds the one rule that is a string rule, V3 (the opponent's secret half), and the types the std
//! validator fills: [`PlayerView`] (the validated lines of one seat, private fields, no `Default` and no `From`)
//! and [`ValidatedRequest`] (a decoded request with its `request_hash`). Both are built from a
//! [`ValidatorToken`], which only the std crate's `PlayerView::validate` issues (a source test in the std crate
//! requires that no other file issues one). V1, V2 and V4 need JSON and run in `areneon-observe`.

/// Whose channel a view is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seat {
    P1,
    P2,
}

impl Seat {
    /// The name the protocol uses.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Seat::P1 => "p1",
            Seat::P2 => "p2",
        }
    }

    /// The other seat.
    #[must_use]
    pub const fn opponent(self) -> Seat {
        match self {
            Seat::P1 => Seat::P2,
            Seat::P2 => Seat::P1,
        }
    }

    /// The seat called `name`, if it is `p1` or `p2`.
    #[must_use]
    pub fn parse(name: &str) -> Option<Seat> {
        match name {
            "p1" => Some(Seat::P1),
            "p2" => Some(Seat::P2),
            _ => None,
        }
    }
}

/// The decision a `|request|` asks for (`RequestPhase` in `request.ts`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Preview,
    Move,
    ForceSwitch,
    Wait,
}

/// Proof that the std validator ran: only `areneon-observe`'s `PlayerView::validate` issues it.
#[derive(Debug)]
pub struct ValidatorToken(());

impl ValidatorToken {
    /// Issue a token. Only the std validator calls this; a workspace source test refuses any other mention.
    #[doc(hidden)]
    #[must_use]
    pub const fn issue() -> Self {
        ValidatorToken(())
    }
}

/// A decoded `|request|`: its phase, its player and `request_hash` (the SHA-256 of the canonical JSON without
/// `rqid`). Built only through a [`ValidatorToken`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValidatedRequest {
    seat: Seat,
    phase: Phase,
    request_hash: [u8; 32],
}

impl ValidatedRequest {
    /// A request the std validator decoded and checked against the engine-mirror schema.
    #[doc(hidden)]
    #[must_use]
    pub const fn new(
        _token: &ValidatorToken,
        seat: Seat,
        phase: Phase,
        request_hash: [u8; 32],
    ) -> Self {
        ValidatedRequest {
            seat,
            phase,
            request_hash,
        }
    }

    /// The seat the request is for (the log's own seat, V4 checked it).
    #[must_use]
    pub const fn seat(&self) -> Seat {
        self.seat
    }

    /// The decision the request asks for.
    #[must_use]
    pub const fn phase(&self) -> Phase {
        self.phase
    }

    /// The SHA-256 of the request's identity bytes.
    #[must_use]
    pub const fn request_hash(&self) -> &[u8; 32] {
        &self.request_hash
    }
}

/// The lines of one seat that passed V1 to V4: the only way battle lines reach the reader.
#[derive(Debug)]
pub struct PlayerView<'a, L: AsRef<str>> {
    seat: Seat,
    lines: &'a [L],
}

impl<'a, L: AsRef<str>> PlayerView<'a, L> {
    /// A view over lines the std validator accepted.
    #[doc(hidden)]
    #[must_use]
    pub const fn new(_token: &ValidatorToken, seat: Seat, lines: &'a [L]) -> Self {
        PlayerView { seat, lines }
    }

    /// Whose channel this is.
    #[must_use]
    pub const fn seat(&self) -> Seat {
        self.seat
    }

    /// The channel's lines, in order.
    #[must_use]
    pub const fn lines(&self) -> &'a [L] {
        self.lines
    }
}

/// JavaScript's `\s`: the whitespace of `/^...(?:\s|$)/` in `secretOfOpponent`.
const fn js_space(c: char) -> bool {
    matches!(
        c,
        '\t' | '\n' | '\u{b}' | '\u{c}' | '\r' | ' ' | '\u{a0}' | '\u{1680}' | '\u{2000}'
            ..='\u{200a}'
                | '\u{2028}'
                | '\u{2029}'
                | '\u{202f}'
                | '\u{205f}'
                | '\u{3000}'
                | '\u{feff}'
    )
}

/// `^\d+/(?!100(?:\s|$))\d+(?:\s|$)` on one `|`-field: an HP that is not out of 100.
fn exact_hp(field: &str) -> bool {
    let bytes = field.as_bytes();
    let before = bytes.iter().take_while(|b| b.is_ascii_digit()).count();
    if before == 0 || bytes.get(before) != Some(&b'/') {
        return false;
    }
    let from = before + 1;
    let Some(rest) = field.get(from..) else {
        return false;
    };
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    let Some((number, after)) = rest.split_at_checked(digits) else {
        return false;
    };
    if number.is_empty() || number == "100" {
        return false;
    }
    after.chars().next().is_none_or(js_space)
}

/// A line only the opponent, or the omniscient log, could hold: an unresolved `|split|` marker, or the opponent's
/// exact HP (rule V3, `secretOfOpponent` in `player-channel.ts`).
#[must_use]
pub fn secret_of_opponent(line: &str, seat: Seat) -> bool {
    if line.starts_with("|split|") {
        return true;
    }
    let (a, b) = match seat.opponent() {
        Seat::P1 => ("p1a: ", "p1b: "),
        Seat::P2 => ("p2a: ", "p2b: "),
    };
    let mut named = false;
    let mut hp = false;
    for field in line.split('|') {
        named = named || field.starts_with(a) || field.starts_with(b);
        hp = hp || exact_hp(field);
    }
    named && hp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seats_name_each_other() {
        assert_eq!(Seat::P1.name(), "p1");
        assert_eq!(Seat::P2.name(), "p2");
        assert_eq!(Seat::P1.opponent(), Seat::P2);
        assert_eq!(Seat::P2.opponent(), Seat::P1);
        assert_eq!(Seat::parse("p1"), Some(Seat::P1));
        assert_eq!(Seat::parse("p2"), Some(Seat::P2));
        assert_eq!(Seat::parse("p3"), None);
    }

    #[test]
    fn the_split_marker_is_a_secret() {
        assert!(secret_of_opponent("|split|p1", Seat::P1));
        assert!(secret_of_opponent("|split|p2", Seat::P2));
        assert!(!secret_of_opponent("|splits|p1", Seat::P1));
    }

    #[test]
    fn an_opponent_hp_not_out_of_100_is_a_secret() {
        assert!(secret_of_opponent("|-damage|p2a: A|102/165", Seat::P1));
        assert!(secret_of_opponent("|-heal|p2b: A|1/165 slp", Seat::P1));
        assert!(secret_of_opponent("|-damage|p1a: A|102/165", Seat::P2));
        assert!(!secret_of_opponent("|-damage|p2a: A|62/100", Seat::P1));
        assert!(!secret_of_opponent("|-damage|p2a: A|62/100 par", Seat::P1));
        assert!(!secret_of_opponent("|-damage|p1a: A|120/165", Seat::P1));
        assert!(!secret_of_opponent("|-damage|p2a: A|0 fnt", Seat::P1));
    }

    #[test]
    fn exact_hp_follows_the_javascript_pattern() {
        assert!(exact_hp("10/200"));
        assert!(exact_hp("10/200\u{a0}x"));
        assert!(exact_hp("10/1000"));
        assert!(!exact_hp("10/100"));
        assert!(!exact_hp("10/100 x"));
        assert!(!exact_hp("10/100x"));
        assert!(!exact_hp("/200"));
        assert!(!exact_hp("a/200"));
        assert!(!exact_hp("10/"));
        assert!(!exact_hp("10/x"));
        assert!(!exact_hp("10"));
        assert!(!exact_hp("10/200x"));
        assert!(exact_hp("10/200\u{3000}"));
        assert!(!exact_hp("10/200\u{85}"));
    }

    #[test]
    fn the_javascript_whitespace_set() {
        for c in [
            '\t', '\n', '\u{b}', '\u{c}', '\r', ' ', '\u{a0}', '\u{2003}', '\u{feff}',
        ] {
            assert!(js_space(c));
        }
        assert!(!js_space('\u{85}'));
        assert!(!js_space('x'));
    }

    #[test]
    fn the_view_and_the_request_hold_what_the_validator_gave() {
        let token = ValidatorToken::issue();
        let lines = ["|a", "|b"];
        let view = PlayerView::new(&token, Seat::P2, &lines);
        assert_eq!(view.seat(), Seat::P2);
        assert_eq!(view.lines().len(), 2);
        let request = ValidatedRequest::new(&token, Seat::P1, Phase::Move, [7; 32]);
        assert_eq!(request.seat(), Seat::P1);
        assert_eq!(request.phase(), Phase::Move);
        assert_eq!(request.request_hash(), &[7; 32]);
    }
}
