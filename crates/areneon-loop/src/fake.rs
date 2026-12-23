//! A fake engine for exact tests of the loop (ADR-032 section 8): deterministic games whose course
//! depends only on the plan entry's seed and the choices made, with Team Preview, pending candidates the
//! engine refuses, requests that carry a `request_seq`, and per-seat channels.
//!
//! No mechanics: a "game" is a few turns of requests; the winner is a hash of every choice, so a test sees
//! whether a choice changed the game. Nothing here is used outside tests and benches.

use crate::engine::{
    Candidate, Channel, Engine, EngineError, Outcome, Picked, Request, Role, Slot, Start,
};
use crate::plan::PlanEntry;
use crate::policy::{Policy, PolicyError, Replay, sha256_hex};
use crate::sampler::Player;

/// Team Preview lists 360 orders, as the real format does.
pub const PREVIEW_CANDIDATES: usize = 360;

const fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn key_of(entry: &PlanEntry) -> u64 {
    let mut key = u64::from(entry.index);
    for byte in entry.seed.bytes() {
        key = mix(key ^ u64::from(byte));
    }
    key
}

struct FakeGame {
    key: u64,
    turns: u32,
    /// 0 is Team Preview, then 1..=turns.
    turn: u32,
    request_seq: [u32; 2],
    /// Candidates removed after the engine refused them this turn.
    banned: [Vec<usize>; 2],
    chosen: [Option<usize>; 2],
    fold: u64,
    lines: [Vec<String>; 2],
    hashes: [Vec<String>; 2],
    outcome: Option<Outcome>,
}

impl FakeGame {
    fn new(entry: &PlanEntry) -> Self {
        let key = key_of(entry);
        let mut game = Self {
            key,
            turns: 2 + (mix(key) % 5) as u32,
            turn: 0,
            request_seq: [0, 0],
            banned: [Vec::new(), Vec::new()],
            chosen: [None, None],
            fold: key,
            lines: [Vec::new(), Vec::new()],
            hashes: [Vec::new(), Vec::new()],
            outcome: None,
        };
        game.send_requests();
        game
    }

    /// The candidates of the seat's current request: ids, with the banned ones removed.
    fn candidate_ids(&self, seat: usize) -> Vec<usize> {
        let total = if self.turn == 0 {
            PREVIEW_CANDIDATES
        } else {
            2 + (mix(self.key ^ (u64::from(self.turn) << 8) ^ seat as u64) % 40) as usize
        };
        (0..total)
            .filter(|i| !self.banned[seat].contains(i))
            .collect()
    }

    fn pending(&self, seat: usize, id: usize) -> bool {
        self.turn > 0
            && mix(self.key
                ^ 0xA5
                ^ (u64::from(self.turn) << 16)
                ^ ((seat as u64) << 4)
                ^ ((id as u64) << 24))
            .is_multiple_of(4)
    }

    fn refuses(&self, seat: usize, id: usize) -> bool {
        self.pending(seat, id)
            && mix(self.key
                ^ 0x5A
                ^ (u64::from(self.turn) << 16)
                ^ ((seat as u64) << 4)
                ^ ((id as u64) << 24))
            .is_multiple_of(2)
    }

    fn send_request(&mut self, seat: usize) {
        self.request_seq[seat] += 1;
        let line = format!(
            "|request|{{\"seq\":{},\"turn\":{},\"n\":{}}}",
            self.request_seq[seat],
            self.turn,
            self.candidate_ids(seat).len()
        );
        self.hashes[seat].push(sha256_hex(&[&line.as_bytes()["|request|".len()..]]));
        self.lines[seat].push(line);
    }

    fn send_requests(&mut self) {
        self.send_request(0);
        self.send_request(1);
    }

    fn request(&self, seat: usize) -> Request {
        Request {
            role: if self.turn == 0 {
                Role::Preview
            } else {
                Role::Battle
            },
            request_seq: self.request_seq[seat],
            candidates: self
                .candidate_ids(seat)
                .into_iter()
                .map(|id| Candidate {
                    choice: if self.turn == 0 {
                        format!("team {id}")
                    } else {
                        format!("move {id}")
                    },
                    pending: self.pending(seat, id),
                })
                .collect(),
        }
    }

    fn choose(&mut self, seat: usize, index: usize) -> Result<Picked, EngineError> {
        let ids = self.candidate_ids(seat);
        let Some(&id) = ids.get(index) else {
            return Err(EngineError(format!("candidate {index} of {}", ids.len())));
        };
        if self.chosen[seat].is_some() || self.outcome.is_some() {
            return Err(EngineError("the seat is not choosing".into()));
        }
        if self.refuses(seat, id) {
            let text = format!("[Unavailable choice] move {id}");
            self.lines[seat].push(format!("|error|{text}"));
            self.banned[seat].push(id);
            self.send_request(seat);
            return Ok(Picked {
                refused: Some(text),
                invalid: false,
            });
        }
        self.chosen[seat] = Some(id);
        if let [Some(a), Some(b)] = self.chosen {
            // The turn resolves from both choices, whichever seat chose first: the order is no input.
            self.fold = mix(self.fold ^ ((a as u64) << 1) ^ ((b as u64) << 32));
            self.turn += 1;
            self.chosen = [None, None];
            self.banned = [Vec::new(), Vec::new()];
            if self.turn > self.turns {
                let winner = match self.fold % 3 {
                    0 => Some(Player::P1),
                    1 => Some(Player::P2),
                    _ => None,
                };
                for lines in &mut self.lines {
                    lines.push(match winner {
                        Some(p) => format!("|win|{}", p.wire()),
                        None => "|tie".to_owned(),
                    });
                }
                self.outcome = Some(Outcome {
                    winner,
                    turns: self.turns,
                });
            } else {
                for lines in &mut self.lines {
                    lines.push(format!("|turn|{}", self.turn));
                }
                self.send_requests();
            }
        }
        Ok(Picked::default())
    }
}

/// The fake engine: `slots` games at most.
pub struct FakeEngine {
    games: Vec<Option<FakeGame>>,
}

impl FakeEngine {
    #[must_use]
    pub fn new(slots: usize) -> Self {
        Self {
            games: (0..slots).map(|_| None).collect(),
        }
    }

    fn game(&self, slot: Slot) -> Result<&FakeGame, EngineError> {
        self.games
            .get(slot)
            .and_then(Option::as_ref)
            .ok_or_else(|| EngineError(format!("no game in slot {slot}")))
    }
}

impl Engine for FakeEngine {
    fn start(&mut self, starts: &[Start<'_>]) -> Result<(), EngineError> {
        for start in starts {
            let slot = self
                .games
                .get_mut(start.slot)
                .ok_or_else(|| EngineError("slot out of range".into()))?;
            *slot = Some(FakeGame::new(start.entry));
        }
        Ok(())
    }

    fn pending(&self) -> Vec<(Slot, Player)> {
        let mut out = Vec::new();
        for (slot, game) in self.games.iter().enumerate() {
            let Some(game) = game.as_ref().filter(|g| g.outcome.is_none()) else {
                continue;
            };
            for seat in Player::BOTH {
                if game.chosen[seat.index()].is_none() {
                    out.push((slot, seat));
                }
            }
        }
        out
    }

    fn requests(&mut self, which: &[(Slot, Player)]) -> Result<Vec<Request>, EngineError> {
        which
            .iter()
            .map(|(slot, seat)| Ok(self.game(*slot)?.request(seat.index())))
            .collect()
    }

    fn choose(&mut self, picks: &[(Slot, Player, usize)]) -> Result<Vec<Picked>, EngineError> {
        picks
            .iter()
            .map(|(slot, seat, index)| {
                let game = self
                    .games
                    .get_mut(*slot)
                    .and_then(Option::as_mut)
                    .ok_or_else(|| EngineError(format!("no game in slot {slot}")))?;
                game.choose(seat.index(), *index)
            })
            .collect()
    }

    fn outcome(&self, slot: Slot) -> Option<Outcome> {
        self.games.get(slot)?.as_ref()?.outcome
    }

    fn channel(&mut self, slot: Slot, seat: Player) -> Result<Channel, EngineError> {
        let game = self.game(slot)?;
        Ok(Channel {
            lines: game.lines[seat.index()].clone(),
            request_hashes: game.hashes[seat.index()].clone(),
        })
    }
}

/// A policy whose probabilities depend only on a row's candidates and `request_seq`: batch-invariant,
/// so any grouping into replays gives the same answers. Probabilities are never uniform, never zero.
#[derive(Clone, Copy, Debug, Default)]
pub struct FakePolicy;

impl Policy for FakePolicy {
    #[allow(clippy::cast_precision_loss)] // a hash below 2^20 is exact
    fn infer(&mut self, replay: &Replay<'_>, out: &mut [f32]) -> Result<(), PolicyError> {
        let mut at = 0;
        for row in &replay.rows {
            let mut weights = Vec::with_capacity(row.candidates.len());
            for (i, candidate) in row.candidates.iter().enumerate() {
                let mut h = mix(u64::from(row.request_seq) ^ ((i as u64) << 32));
                for byte in candidate.choice.bytes() {
                    h = mix(h ^ u64::from(byte));
                }
                weights.push(1.0 + (h & 0xF_FFFF) as f64 / 65_536.0);
            }
            let total: f64 = weights.iter().sum();
            for (slot, w) in out[at..at + weights.len()].iter_mut().zip(&weights) {
                #[allow(clippy::cast_possible_truncation)]
                {
                    *slot = (w / total) as f32;
                }
            }
            at += weights.len();
        }
        Ok(())
    }
}
