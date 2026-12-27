//! The port to the battle engine (ADR-032 sections 1, 2 and 8).
//!
//! The loop never decides mechanics or legality: it asks the engine which seats have to choose, takes
//! the candidates the engine lists, submits one by index and reads what the engine answers. The real
//! implementation wraps the vendored Ninjask fork's `Batch` (`crates/areneon-loop-ninjask`); the exact
//! tests use [`crate::fake::FakeEngine`].

use std::fmt;

use crate::plan::PlanEntry;
use crate::sampler::Player;

/// A slot of one half-wave's engine.
pub type Slot = usize;

/// One legal choice of a request, in the engine's canonical order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Candidate {
    pub choice: String,
    /// Its legality depends on information the request hides: the engine may refuse it.
    pub pending: bool,
}

/// Team Preview has its own network.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Role {
    Preview,
    Battle,
}

/// One seat's current request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Request {
    pub role: Role,
    /// 1-based position of this request among the requests the seat has been sent.
    pub request_seq: u32,
    pub candidates: Vec<Candidate>,
}

/// What the engine said to one submitted choice.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Picked {
    /// The player-alone `[Unavailable choice] ...` text of a refused pending candidate: the decision
    /// stays pending with a new request (`request_seq` + 1).
    pub refused: Option<String>,
    /// The engine refused a candidate its own list did not call pending: a defect of the list. The choice was not taken
    /// and the game cannot go on.
    pub invalid: bool,
}

/// How a finished game ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Outcome {
    /// `None` is a tie (a turn-cap game included).
    pub winner: Option<Player>,
    pub turns: u32,
}

/// A seat's stream as the loop records it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Channel {
    pub lines: Vec<String>,
    /// `request_hash` of every `|request|` line, in order.
    pub request_hashes: Vec<String>,
}

/// A seat's stream from a line on, with the stream's whole length so a reader can tell a stream that shrank (or an
/// engine that ignored the start) from one with nothing new.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tail {
    /// The lines from the asked line on.
    pub lines: Vec<String>,
    /// The number of lines of the whole stream.
    pub total: usize,
}

/// A game to start in a slot.
#[derive(Clone, Copy, Debug)]
pub struct Start<'a> {
    pub slot: Slot,
    pub entry: &'a PlanEntry,
}

/// The engine refused or failed; the attempt fails (nothing is committed).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineError(pub String);

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "engine: {}", self.0)
    }
}

impl std::error::Error for EngineError {}

/// A batch of battles in slots.
pub trait Engine: Send + 'static {
    /// Start the games in their slots.
    ///
    /// # Errors
    /// The engine cannot build a battle.
    fn start(&mut self, starts: &[Start<'_>]) -> Result<(), EngineError>;

    /// Every (slot, seat) that has to choose, ascending by slot then seat.
    fn pending(&self) -> Vec<(Slot, Player)>;

    /// The current requests of the given decisions, in the order given.
    ///
    /// # Errors
    /// A decision is not pending, or the request holds something the engine's enumerator rejects.
    fn requests(&mut self, which: &[(Slot, Player)]) -> Result<Vec<Request>, EngineError>;

    /// Submit candidate indices; one answer per pick, in order. The battles advance in parallel.
    ///
    /// # Errors
    /// An index out of range or a slot without a battle. A choice the engine calls invalid is an answer ([`Picked::invalid`]).
    fn choose(&mut self, picks: &[(Slot, Player, usize)]) -> Result<Vec<Picked>, EngineError>;

    /// The result of a finished game, `None` while it runs.
    fn outcome(&self, slot: Slot) -> Option<Outcome>;

    /// The seat's own stream of the slot's game; empty when the engine keeps no channels.
    ///
    /// # Errors
    /// The slot holds no game.
    fn channel(&mut self, slot: Slot, seat: Player) -> Result<Channel, EngineError>;

    /// The seat's stream from line `start` on, with the stream's length: `channel(slot, seat)` without its first `start`
    /// lines, so a reader that has taken `start` lines reads each line once. The default cuts the whole stream; an
    /// engine that can read a tail overrides it, and must report the whole length (`start + lines.len() == total`).
    ///
    /// # Errors
    /// The slot holds no game.
    fn channel_from(
        &mut self,
        slot: Slot,
        seat: Player,
        start: usize,
    ) -> Result<Tail, EngineError> {
        let mut channel = self.channel(slot, seat)?;
        let total = channel.lines.len();
        channel.lines.drain(..start.min(total));
        Ok(Tail {
            lines: channel.lines,
            total,
        })
    }
}
