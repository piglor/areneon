//! A joint choice string split into its slot parts (ADR-006 syntax: `move 1 2 mega, switch 3`), as `parseJointChoice` of
//! `damage-aware-choice.ts` reads it: the builders need only which move a slot plays at which target. Anything else is a typed
//! refusal with the reference's words, never a guess. This is not the encoder's parser (`encoder::choice`): that one reads the
//! single-digit canonical syntax, this one the reference builders' (positive integers of any length, `mega` only).

/// What one slot does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Pass,
    /// The team position to switch to (from 1).
    Switch(u64),
    /// The move position (from 1), the signed target location (never 0), and whether the slot Mega Evolves.
    Move {
        index: u64,
        target: Option<i64>,
        mega: bool,
    },
}

/// Why a part is not read: the reference's `ChoiceParseError` words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChoiceError {
    Index,
    Targets,
    Target,
    Kind,
}

impl ChoiceError {
    /// The error class both sides write.
    pub const CLASS: &'static str = "ChoiceParseError";

    #[must_use]
    pub const fn message(self) -> &'static str {
        match self {
            ChoiceError::Index => "a choice index is a positive integer",
            ChoiceError::Targets => "a move names at most one target",
            ChoiceError::Target => "a move target is a signed location",
            ChoiceError::Kind => "a slot part is pass, switch or move",
        }
    }
}

/// `^[1-9][0-9]*$` as a number (a value past `u64` is no choice the engine writes: refused as an index).
fn positive(text: Option<&str>) -> Result<u64, ChoiceError> {
    let text = text.ok_or(ChoiceError::Index)?;
    let mut bytes = text.bytes();
    match bytes.next() {
        Some(b'1'..=b'9') => {}
        _ => return Err(ChoiceError::Index),
    }
    if !bytes.all(|b| b.is_ascii_digit()) {
        return Err(ChoiceError::Index);
    }
    text.parse().map_err(|_| ChoiceError::Index)
}

/// `^-?[1-9][0-9]*$` as a number.
fn target(text: &str) -> Result<i64, ChoiceError> {
    let digits = text.strip_prefix('-').unwrap_or(text);
    positive(Some(digits)).map_err(|_| ChoiceError::Target)?;
    text.parse().map_err(|_| ChoiceError::Target)
}

/// One slot part: `pass`, `switch N` or `move N [target] [mega]`.
///
/// # Errors
/// [`ChoiceError`] for any other shape.
pub fn part(text: &str) -> Result<Part, ChoiceError> {
    let mut words = text.split(' ');
    match words.next() {
        Some("pass") if words.next().is_none() => Ok(Part::Pass),
        Some("switch") => {
            let (Some(to), None) = (words.next(), words.next()) else {
                return Err(ChoiceError::Kind);
            };
            Ok(Part::Switch(positive(Some(to))?))
        }
        Some("move") => {
            let index = positive(words.next())?;
            let first = words.next();
            let second = words.next();
            if words.next().is_some() {
                return Err(ChoiceError::Targets);
            }
            let (named, mega) = match (first, second) {
                (None, _) => (None, false),
                (Some("mega"), None) => (None, true),
                (Some(word), None) => (Some(word), false),
                (Some(word), Some("mega")) => (Some(word), true),
                (Some(_), Some(_)) => return Err(ChoiceError::Targets),
            };
            let target = match named {
                Some(word) => Some(target(word)?),
                None => None,
            };
            Ok(Part::Move {
                index,
                target,
                mega,
            })
        }
        _ => Err(ChoiceError::Kind),
    }
}

/// The parts of a joint choice, in slot order (`choice.split(", ")`), each read or refused.
pub fn parts(choice: &str) -> impl Iterator<Item = Result<Part, ChoiceError>> + '_ {
    choice.split(", ").map(part)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_three_kinds_of_part_are_read() {
        assert_eq!(part("pass"), Ok(Part::Pass));
        assert_eq!(part("switch 3"), Ok(Part::Switch(3)));
        assert_eq!(
            part("move 2"),
            Ok(Part::Move {
                index: 2,
                target: None,
                mega: false
            })
        );
        assert_eq!(
            part("move 1 -2 mega"),
            Ok(Part::Move {
                index: 1,
                target: Some(-2),
                mega: true
            })
        );
        assert_eq!(
            part("move 4 mega"),
            Ok(Part::Move {
                index: 4,
                target: None,
                mega: true
            })
        );
        assert_eq!(
            part("move 12 10"),
            Ok(Part::Move {
                index: 12,
                target: Some(10),
                mega: false
            })
        );
    }

    #[test]
    fn a_joint_choice_has_a_part_per_slot() {
        assert_eq!(parts("move 1 1, switch 3").count(), 2);
        assert_eq!(parts("pass, switch 3").last(), Some(Ok(Part::Switch(3))));
    }

    #[test]
    fn every_other_shape_is_refused_with_the_references_words() {
        assert_eq!(part("pass now"), Err(ChoiceError::Kind));
        assert_eq!(part("team 123"), Err(ChoiceError::Kind));
        assert_eq!(part(""), Err(ChoiceError::Kind));
        assert_eq!(part("switch"), Err(ChoiceError::Kind));
        assert_eq!(part("switch 0"), Err(ChoiceError::Index));
        assert_eq!(part("switch 2 3"), Err(ChoiceError::Kind));
        assert_eq!(part("move"), Err(ChoiceError::Index));
        assert_eq!(part("move 01"), Err(ChoiceError::Index));
        assert_eq!(part("move 99999999999999999999"), Err(ChoiceError::Index));
        assert_eq!(part("move 1 0"), Err(ChoiceError::Target));
        assert_eq!(part("move 1 x"), Err(ChoiceError::Target));
        assert_eq!(part("move 1 1 2"), Err(ChoiceError::Targets));
        assert_eq!(part("move 1 1 mega extra"), Err(ChoiceError::Targets));
        assert_eq!(part("move 1 megax"), Err(ChoiceError::Target));
        for error in [
            ChoiceError::Index,
            ChoiceError::Targets,
            ChoiceError::Target,
            ChoiceError::Kind,
        ] {
            assert!(!error.message().is_empty());
        }
        assert_eq!(ChoiceError::CLASS, "ChoiceParseError");
    }
}
