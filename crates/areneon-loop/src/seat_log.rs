//! The per-seat native channel (ADR-032 section 5 item 1, ADR-033 section 2).
//!
//! A seat's stream reaches anything that reads it (the record writer, and later the reader and the encoder)
//! only as a [`SeatChannel`]: a channel built line by line through the `PlayerView` validator, the Rust twin
//! of `playerChannel`. The validator refuses an unresolved split marker, an opponent's exact hit points, a
//! request for the other seat and a malformed request; this module adds the loop's own rule that a line is
//! protocol text (it starts with `|`, and a wall-clock `|t:|` line is not part of a channel). This is the
//! one module of the crate that touches the validator's stream, which the source scan in
//! `tests/surface.rs` requires.

use std::fmt::{self, Write};

use areneon_observe::player_view::{Refusal, Regime, SeatStream};
use areneon_observe_core::player_view::{PlayerView, Seat, ValidatedRequest};

use crate::engine::Channel;
use crate::sampler::Player;

/// The seat of the sampler's `Player`.
#[must_use]
pub const fn seat_of(player: Player) -> Seat {
    match player {
        Player::P1 => Seat::P1,
        Player::P2 => Seat::P2,
    }
}

/// Why a line did not become part of a seat's channel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SeatLogError {
    /// The line is not protocol text of a player's stream.
    NotAProtocolLine { line: usize },
    /// The validator refused it (rule V1 to V4).
    Refused(Refusal),
}

impl fmt::Display for SeatLogError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAProtocolLine { line } => {
                write!(f, "channel line {line} is not protocol text")
            }
            Self::Refused(r) => write!(f, "channel refused by {} at {:?}", r.rule.name(), r.line),
        }
    }
}

impl std::error::Error for SeatLogError {}

/// One seat's channel, every line of which the validator accepted.
#[derive(Debug)]
pub struct SeatChannel {
    inner: SeatStream,
    failed: Option<SeatLogError>,
}

impl SeatChannel {
    /// An empty channel of `seat`.
    #[must_use]
    pub const fn open(seat: Seat, regime: Regime) -> Self {
        Self {
            inner: SeatStream::new(seat, regime),
            failed: None,
        }
    }

    /// Check and keep the next line. After a refusal every later call repeats it.
    ///
    /// # Errors
    /// [`SeatLogError`]: not protocol text, or refused by the validator.
    pub fn push(&mut self, line: &str) -> Result<Option<ValidatedRequest>, SeatLogError> {
        if let Some(error) = &self.failed {
            return Err(error.clone());
        }
        let result = if line.starts_with('|') && !line.starts_with("|t:|") {
            self.inner.push(line).map_err(SeatLogError::Refused)
        } else {
            Err(SeatLogError::NotAProtocolLine {
                line: self.inner.lines().len(),
            })
        };
        if let Err(error) = &result {
            self.failed = Some(error.clone());
        }
        result
    }

    /// Whose channel this is.
    #[must_use]
    pub const fn seat(&self) -> Seat {
        self.inner.seat()
    }

    /// The accepted lines, in order.
    #[must_use]
    pub fn lines(&self) -> &[String] {
        self.inner.lines()
    }

    /// The accepted requests, in order.
    #[must_use]
    pub fn requests(&self) -> &[ValidatedRequest] {
        self.inner.requests()
    }

    /// The `request_hash` of every accepted request, lower-case hex, in order.
    #[must_use]
    pub fn request_hashes(&self) -> Vec<String> {
        self.requests()
            .iter()
            .map(|r| {
                r.request_hash().iter().fold(String::new(), |mut out, b| {
                    let _ = write!(out, "{b:02x}");
                    out
                })
            })
            .collect()
    }

    /// The branded view the reader takes.
    #[must_use]
    pub fn view(&self) -> PlayerView<'_, String> {
        self.inner.view()
    }
}

/// The channel the engine reported for `player`, validated line by line.
///
/// # Errors
/// The first line the channel does not accept.
pub fn admit(
    player: Player,
    regime: Regime,
    channel: &Channel,
) -> Result<SeatChannel, SeatLogError> {
    let mut seat = SeatChannel::open(seat_of(player), regime);
    for line in &channel.lines {
        seat.push(line)?;
    }
    Ok(seat)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wall_clock_or_bare_text_line_is_not_protocol_text() {
        let mut seat = SeatChannel::open(Seat::P1, Regime::Closed);
        assert_eq!(seat.push("|turn|1"), Ok(None));
        assert_eq!(
            seat.push("|t:|1700000000"),
            Err(SeatLogError::NotAProtocolLine { line: 1 })
        );
        // poisoned: even a clean line repeats the refusal, and nothing more is kept
        assert_eq!(
            seat.push("|turn|2"),
            Err(SeatLogError::NotAProtocolLine { line: 1 })
        );
        assert_eq!(seat.lines(), ["|turn|1"]);
        let mut bare = SeatChannel::open(Seat::P2, Regime::Closed);
        assert!(bare.push("plain text").is_err());
        assert_eq!(bare.seat(), Seat::P2);
    }

    #[test]
    fn the_validators_refusals_pass_through_with_their_rule_and_line() {
        let mut seat = SeatChannel::open(Seat::P1, Regime::Closed);
        let error = seat.push("|split|p1").unwrap_err();
        let SeatLogError::Refused(refusal) = &error else {
            panic!("{error:?}");
        };
        assert_eq!(refusal.line, Some(0));
        assert!(error.to_string().contains("V3"));
        assert!(
            SeatLogError::NotAProtocolLine { line: 4 }
                .to_string()
                .contains("line 4")
        );
    }

    #[test]
    fn seats_map_and_empty_channels_have_no_hashes() {
        assert_eq!(seat_of(Player::P1), Seat::P1);
        assert_eq!(seat_of(Player::P2), Seat::P2);
        let seat = SeatChannel::open(Seat::P1, Regime::Closed);
        assert!(seat.request_hashes().is_empty());
        assert!(seat.requests().is_empty());
        assert_eq!(seat.view().lines().len(), 0);
    }
}
