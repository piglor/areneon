//! The syntax of a candidate choice (`candidates.py`, ADR-006): a Team Preview order or two slot actions, parsed
//! without a regular expression. Only the engine's canonical input syntax is read; any other shape is `None`, which
//! the encoder words as the reference's `UnsupportedCandidate`.

/// The event flags a move may carry, in the order the enumerator appends them (`EVENTS`).
pub const EVENTS: [&str; 4] = ["mega", "megax", "megay", "terastallize"];
/// Slots of a Doubles turn choice.
pub const SLOTS: usize = 2;
/// The most Pokemon a team order names (`[1-9]{1,9}`).
pub const MAX_ORDER: usize = 9;

/// What one active slot does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    Pass,
    /// The team position to switch to (1 to 9).
    Switch(u8),
    /// The move slot (1 to 9), the engine's target location (-9 to 9, never 0) and the index into [`EVENTS`].
    Move {
        index: u8,
        target: Option<i8>,
        event: Option<usize>,
    },
}

/// A parsed candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parsed {
    /// The ordered team positions of a Team Preview choice, distinct.
    Team {
        order: [u8; MAX_ORDER],
        len: usize,
    },
    Joint([Slot; SLOTS]),
}

/// A single digit 1 to 9.
fn digit(token: &str) -> Option<u8> {
    match token.as_bytes() {
        [b @ b'1'..=b'9'] => Some(b - b'0'),
        _ => None,
    }
}

/// `-?[1-9]`.
fn target_token(token: &str) -> Option<i8> {
    let (negative, rest) = token
        .strip_prefix('-')
        .map_or((false, token), |rest| (true, rest));
    let value = i8::try_from(digit(rest)?).ok()?;
    Some(if negative { -value } else { value })
}

fn event_token(token: &str) -> Option<usize> {
    EVENTS.iter().position(|e| *e == token)
}

fn slot(text: &str) -> Option<Slot> {
    if text == "pass" {
        return Some(Slot::Pass);
    }
    let mut parts = text.split(' ');
    match parts.next()? {
        "switch" => {
            let to = digit(parts.next()?)?;
            parts.next().is_none().then_some(Slot::Switch(to))
        }
        "move" => {
            let index = digit(parts.next()?)?;
            let (first, second) = (parts.next(), parts.next());
            if parts.next().is_some() {
                return None;
            }
            let (target, event) = match (first, second) {
                (None, _) => (None, None),
                (Some(a), None) => match (target_token(a), event_token(a)) {
                    (Some(t), _) => (Some(t), None),
                    (None, Some(e)) => (None, Some(e)),
                    (None, None) => return None,
                },
                (Some(a), Some(b)) => (Some(target_token(a)?), Some(event_token(b)?)),
            };
            Some(Slot::Move {
                index,
                target,
                event,
            })
        }
        _ => None,
    }
}

/// `parse_choice`: the parts of a canonical candidate, or `None` for any other shape.
#[must_use]
pub fn parse(choice: &str) -> Option<Parsed> {
    if let Some(rest) = choice.strip_prefix("team ") {
        let digits = rest.as_bytes();
        if digits.is_empty() || digits.len() > MAX_ORDER {
            return None;
        }
        let mut order = [0u8; MAX_ORDER];
        for (at, byte) in digits.iter().enumerate() {
            let value = match byte {
                b'1'..=b'9' => byte - b'0',
                _ => return None,
            };
            if order.iter().take(at).any(|seen| *seen == value) {
                return None;
            }
            *order.get_mut(at)? = value;
        }
        return Some(Parsed::Team {
            order,
            len: digits.len(),
        });
    }
    let mut parts = choice.split(", ");
    let first = slot(parts.next()?)?;
    let second = slot(parts.next()?)?;
    parts
        .next()
        .is_none()
        .then_some(Parsed::Joint([first, second]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn team_orders_are_distinct_digits() {
        assert_eq!(
            parse("team 1234"),
            Some(Parsed::Team {
                order: [1, 2, 3, 4, 0, 0, 0, 0, 0],
                len: 4
            })
        );
        for bad in [
            "team ",
            "team 11",
            "team 0",
            "team 12a",
            "team 1234567891",
            "team  1",
        ] {
            assert_eq!(parse(bad), None, "{bad}");
        }
    }

    #[test]
    fn slots_follow_the_enumerators_syntax() {
        let joint = |a, b| Some(Parsed::Joint([a, b]));
        let mv = |index, target, event| Slot::Move {
            index,
            target,
            event,
        };
        assert_eq!(parse("pass, pass"), joint(Slot::Pass, Slot::Pass));
        assert_eq!(
            parse("switch 3, move 2"),
            joint(Slot::Switch(3), mv(2, None, None))
        );
        assert_eq!(
            parse("move 1 -2, move 4 1 mega"),
            joint(mv(1, Some(-2), None), mv(4, Some(1), Some(0)))
        );
        assert_eq!(
            parse("move 1 megax, move 1 2 terastallize"),
            joint(mv(1, None, Some(1)), mv(1, Some(2), Some(3)))
        );
        for bad in [
            "pass",
            "pass, pass, pass",
            "pass,pass",
            "switch 0, pass",
            "switch 12, pass",
            "switch 1 2, pass",
            "move, pass",
            "move 1 x, pass",
            "move 1 mega 1, pass",
            "move 1 1 1, pass",
            "move 1 1 mega x, pass",
            "move 1 --1, pass",
            "move  1, pass",
            "jump 1, pass",
            "",
            "team",
        ] {
            assert_eq!(parse(bad), None, "{bad}");
        }
    }
}
