//! Ninjask's `Batch` as the loop's [`Engine`] (ADR-032 sections 1 and 2).
//!
//! The adapter adds no mechanics and no legality: candidates are the fork's own enumeration in its fixed
//! reference order, a choice is submitted by index, and a refusal is the engine's `[Unavailable choice]`.
//! Without channels (the G-a measurement) a seat's `request_seq` is a count of the requests the loop was
//! shown, which equals the channel's numbering only while no seat waits. With channels it is the channel's
//! own numbering: the number of `|request|` lines of the seat's channel (a wait request counts), which is
//! what an Episode's decisions name.

use std::sync::Arc;

use areneon_loop::engine::{
    Candidate, Channel, Engine, EngineError, Outcome, Picked, Request, Role, Slot, Start,
};
use areneon_loop::sampler::Player;
use ninjask::Dex;
use ninjask::batch::{Batch, BatchOptions, Chosen};
use ninjask::rng::Seed;
use rayon::prelude::*;

/// The text of a refusal: the batch API reports that a pick was refused, not the line.
pub const UNAVAILABLE: &str = "[Unavailable choice]";

/// The seats' names in the channels' `|player|` lines: the seat ids themselves, as the Showdown path's runner and the native battle server
/// (`names=("p1", "p2")`) name them, so a replayed channel equals the one the wave recorded.
pub const SEAT_NAMES: [&str; 2] = ["p1", "p2"];

/// What the pinned engine's `>forcetie` writes to every channel (a blank line, then the tie): the engine's own turn limit stops a battle
/// without writing it, so the adapter writes the same two lines when a battle is stopped by the limit, and the channel ends as the Showdown
/// runner's does at its turn cap.
pub const LIMIT_TIE_LINES: [&str; 2] = ["|", "|tie"];

/// The engine's `turn_limit` for a run's `max_turns`: the runner forces the tie as soon as it reads a `|turn|` past `max_turns`, and the
/// engine stops a battle once its turn counter reaches the limit, so the limit is the turn after the last one that is played.
fn engine_limit(max_turns: u32) -> u32 {
    max_turns.saturating_add(1)
}

/// The seats' names in the channels' `|player|` lines: the seat ids themselves, as the Showdown path's runner and the native battle server
/// (`names=("p1", "p2")`) name them, so a replayed channel equals the one the wave recorded.
pub const SEAT_NAMES: [&str; 2] = ["p1", "p2"];

fn err(message: impl Into<String>) -> EngineError {
    EngineError(message.into())
}

/// A batch of Ninjask battles over a shared pool of packed teams.
pub struct NinjaskEngine {
    batch: Batch,
    pool: Arc<Vec<String>>,
    /// Requests shown per (slot, seat) since the game started.
    seen: Vec<[u32; 2]>,
    channels: bool,
}

impl NinjaskEngine {
    /// `slots` empty slots. `channels` keeps each battle's streams (slower; the record's channels). `max_turns` is the
    /// turn after which a game is stopped as a tie: the run config's `max_turns`, carried by the caller.
    ///
    /// # Errors
    /// The format export cannot keep channels.
    pub fn new(
        dex: Arc<Dex>,
        pool: Arc<Vec<String>>,
        slots: usize,
        channels: bool,
        max_turns: u32,
    ) -> Result<Self, EngineError> {
        let options = BatchOptions {
            names: SEAT_NAMES.map(String::from),
            channels,
            ..BatchOptions::default()
        };
        let mut batch = Batch::with_options(dex, slots, options).map_err(err)?;
        batch.turn_limit = engine_limit(max_turns);
        Ok(Self {
            batch,
            pool,
            seen: vec![[0, 0]; slots],
            channels,
        })
    }
}

impl Engine for NinjaskEngine {
    fn start(&mut self, starts: &[Start<'_>]) -> Result<(), EngineError> {
        let pool = &self.pool;
        let team = |i: usize| {
            pool.get(i)
                .map(String::as_str)
                .ok_or_else(|| err("team index outside the pool"))
        };
        let mut list = Vec::with_capacity(starts.len());
        for start in starts {
            let [a, b] = start.entry.team_indices;
            list.push((
                start.slot,
                [team(a)?, team(b)?],
                Seed::Showdown(start.entry.seed.clone()),
            ));
        }
        self.batch.reset_many_seeded(&list).map_err(err)?;
        for start in starts {
            self.seen[start.slot] = [0, 0];
        }
        Ok(())
    }

    fn pending(&self) -> Vec<(Slot, Player)> {
        self.batch
            .pending()
            .into_iter()
            .map(|(slot, side)| (slot, Player::BOTH[side]))
            .collect()
    }

    fn requests(&mut self, which: &[(Slot, Player)]) -> Result<Vec<Request>, EngineError> {
        let batch = &self.batch;
        let lists: Vec<Result<Vec<Candidate>, EngineError>> = if self.channels {
            return self.requests_serial(which);
        } else {
            which
                .par_iter()
                .map(|(slot, seat)| {
                    let battle = batch
                        .battle(*slot)
                        .ok_or_else(|| err("no battle in the slot"))?;
                    let list = battle
                        .candidates(seat.index())
                        .map_err(|e| err(e.to_string()))?;
                    Ok(list
                        .into_iter()
                        .map(|c| Candidate {
                            choice: c.choice,
                            pending: c.pending,
                        })
                        .collect())
                })
                .collect()
        };
        let mut out = Vec::with_capacity(which.len());
        for ((slot, seat), list) in which.iter().zip(lists) {
            let candidates = list?;
            let seq = &mut self.seen[*slot][seat.index()];
            *seq += 1;
            out.push(Request {
                role: role_of(&candidates),
                request_seq: *seq,
                candidates,
            });
        }
        Ok(out)
    }

    fn choose(&mut self, picks: &[(Slot, Player, usize)]) -> Result<Vec<Picked>, EngineError> {
        let list: Vec<(usize, usize, usize)> = picks
            .iter()
            .map(|(slot, seat, i)| (*slot, seat.index(), *i))
            .collect();
        let answers = self.batch.choose_candidates(&list).map_err(err)?;
        answers
            .into_iter()
            .map(|(how, _ended)| match how {
                Chosen::Accepted => Ok(Picked { refused: None }),
                Chosen::Refused => Ok(Picked {
                    refused: Some(UNAVAILABLE.to_owned()),
                }),
                Chosen::Invalid => Err(err("the engine refused a candidate as invalid")),
            })
            .collect()
    }

    fn outcome(&self, slot: Slot) -> Option<Outcome> {
        let battle = self.batch.battle(slot)?;
        if !self.batch.done(slot) {
            return None;
        }
        Some(Outcome {
            winner: battle.winner.map(|s| Player::BOTH[s]),
            turns: battle.turn,
        })
    }

    fn channel(&mut self, slot: Slot, seat: Player) -> Result<Channel, EngineError> {
        if !self.channels {
            return Ok(Channel::default());
        }
        let mut lines = self.batch.channel(slot, seat.index(), 0).map_err(err)?;
        let stopped = self
            .batch
            .battle(slot)
            .is_some_and(|b| !b.ended && self.batch.done(slot));
        if stopped {
            lines.extend(LIMIT_TIE_LINES.map(String::from));
        }
        Ok(Channel {
            lines,
            request_hashes: Vec::new(),
        })
    }
}

impl NinjaskEngine {
    /// With channels the candidates are the channel's own (cached with the request), reached serially.
    fn requests_serial(&mut self, which: &[(Slot, Player)]) -> Result<Vec<Request>, EngineError> {
        let mut out = Vec::with_capacity(which.len());
        for (slot, seat) in which {
            let candidates: Vec<Candidate> = self
                .batch
                .candidates(*slot, seat.index())
                .map_err(|e| err(e.to_string()))?
                .into_iter()
                .map(|c| Candidate {
                    choice: c.choice,
                    pending: c.pending,
                })
                .collect();
            // The channel's numbering, wait requests included: a seat that waited for the other's forced switch
            // was sent a request the loop never showed it.
            let lines = self.batch.channel(*slot, seat.index(), 0).map_err(err)?;
            let requests = lines.iter().filter(|l| is_request_line(l)).count();
            let seq = u32::try_from(requests).map_err(|_| err("too many requests in a channel"))?;
            self.seen[*slot][seat.index()] = seq;
            out.push(Request {
                role: role_of(&candidates),
                request_seq: seq,
                candidates,
            });
        }
        Ok(out)
    }
}

fn role_of(candidates: &[Candidate]) -> Role {
    if candidates
        .first()
        .is_some_and(|c| c.choice.starts_with("team"))
    {
        Role::Preview
    } else {
        Role::Battle
    }
}

/// The engine's own indexed path (`observe`'s lists, `step`): what gate G-a measures the loop's overhead
/// on. Candidates carry no choice text (a decision is a count and an index in the engine's own order, which
/// is not the Showdown order), so a game played this way has no record worth keeping; it is the null
/// observation of the gate, not the engine of a training run.
pub struct IndexedEngine {
    batch: Batch,
    pool: Arc<Vec<String>>,
    seen: Vec<[u32; 2]>,
}

impl IndexedEngine {
    /// `slots` empty slots; a game is stopped as a tie after `max_turns` turns.
    ///
    /// # Errors
    /// The batch cannot be built.
    pub fn new(
        dex: Arc<Dex>,
        pool: Arc<Vec<String>>,
        slots: usize,
        max_turns: u32,
    ) -> Result<Self, EngineError> {
        let mut batch = Batch::with_options(dex, slots, BatchOptions::default()).map_err(err)?;
        batch.turn_limit = engine_limit(max_turns);
        Ok(Self {
            batch,
            pool,
            seen: vec![[0, 0]; slots],
        })
    }
}

impl Engine for IndexedEngine {
    fn start(&mut self, starts: &[Start<'_>]) -> Result<(), EngineError> {
        let pool = &self.pool;
        let team = |i: usize| {
            pool.get(i)
                .map(String::as_str)
                .ok_or_else(|| err("team index outside the pool"))
        };
        let mut list = Vec::with_capacity(starts.len());
        for start in starts {
            let [a, b] = start.entry.team_indices;
            list.push((
                start.slot,
                [team(a)?, team(b)?],
                Seed::Showdown(start.entry.seed.clone()),
            ));
        }
        self.batch.reset_many_seeded(&list).map_err(err)?;
        for start in starts {
            self.seen[start.slot] = [0, 0];
        }
        Ok(())
    }

    fn pending(&self) -> Vec<(Slot, Player)> {
        self.batch
            .pending()
            .into_iter()
            .map(|(slot, side)| (slot, Player::BOTH[side]))
            .collect()
    }

    fn requests(&mut self, which: &[(Slot, Player)]) -> Result<Vec<Request>, EngineError> {
        let batch = &self.batch;
        let counts: Vec<Result<(Role, usize), EngineError>> = which
            .par_iter()
            .map(|(slot, seat)| {
                let battle = batch
                    .battle(*slot)
                    .ok_or_else(|| err("no battle in the slot"))?;
                let (mut preview, mut moves) = (0, 0);
                battle.for_each_team_preview_order(seat.index(), &mut |_| preview += 1);
                battle.for_each_player_choice(seat.index(), &mut |_| moves += 1);
                Ok(if preview > 0 {
                    (Role::Preview, preview)
                } else {
                    (Role::Battle, moves)
                })
            })
            .collect();
        let mut out = Vec::with_capacity(which.len());
        for ((slot, seat), count) in which.iter().zip(counts) {
            let (role, n) = count?;
            let seq = &mut self.seen[*slot][seat.index()];
            *seq += 1;
            let candidates = vec![
                Candidate {
                    choice: String::new(),
                    pending: false
                };
                n
            ];
            out.push(Request {
                role,
                request_seq: *seq,
                candidates,
            });
        }
        Ok(out)
    }

    fn choose(&mut self, picks: &[(Slot, Player, usize)]) -> Result<Vec<Picked>, EngineError> {
        let list: Vec<(usize, usize, usize)> = picks
            .iter()
            .map(|(slot, seat, i)| (*slot, seat.index(), *i))
            .collect();
        Ok(self
            .batch
            .step(&list)
            .map_err(err)?
            .into_iter()
            .map(|r| Picked {
                refused: r.refused.then(|| UNAVAILABLE.to_owned()),
            })
            .collect())
    }

    fn outcome(&self, slot: Slot) -> Option<Outcome> {
        let battle = self.batch.battle(slot)?;
        self.batch.done(slot).then(|| Outcome {
            winner: battle.winner.map(|s| Player::BOTH[s]),
            turns: battle.turn,
        })
    }

    fn channel(&mut self, _slot: Slot, _seat: Player) -> Result<Channel, EngineError> {
        Ok(Channel::default())
    }
}

/// Whether a channel line is a request line: its first protocol field is `request`. The line comes from the
/// engine; nothing here formats one (the producer rule forbids a typed protocol line).
fn is_request_line(line: &str) -> bool {
    let mut fields = line.splitn(3, '|');
    fields.next() == Some("") && fields.next() == Some("request") && fields.next().is_some()
}
