//! The native plan entries and their seed derivation (ADR-032 section 2, `league-seed/1`).
//!
//! A game is a function of its plan entry alone: the battle seed, the teams and the seat kinds. The plan
//! itself (which teams, which opponents) is made by `planGeneration` on the TypeScript side; this crate
//! takes the entries as they are and hands them to the engine in plan order.

use std::fmt::Write;

use sha2::{Digest, Sha256};

use crate::engine::Candidate;
use crate::json::Json;
use crate::sampler::Player;

/// Names the derivation below in every `LeagueRunRecord`.
pub const LEAGUE_SEED_DERIVATION: &str = "league-seed/1";

/// A scripted actor answered inline, with no policy row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scripted {
    /// The first non-pending candidate in canonical order, else the first pending one
    /// (`packages/showdown-bridge/src/actor-rule.ts`).
    ActorRule,
    /// A uniform pick among the non-pending candidates, else among the pending ones, from a Mulberry32
    /// stream started at `seed` (`random-legal.ts`). The stream's state lives with the game, not here.
    RandomLegal { seed: u32 },
}

impl Scripted {
    /// The state of this actor's stream when its game starts (zero for an actor with no stream).
    #[must_use]
    pub const fn initial_state(self) -> u32 {
        match self {
            Self::ActorRule => 0,
            Self::RandomLegal { seed } => seed,
        }
    }

    /// The index of the candidate this actor plays; an empty list has none. `rng` is the seat's stream state,
    /// advanced by the draws this pick consumed (none for the actor rule).
    #[must_use]
    pub fn choose(self, candidates: &[Candidate], rng: &mut u32) -> Option<usize> {
        match self {
            Self::ActorRule => candidates
                .iter()
                .position(|c| !c.pending)
                .or_else(|| (!candidates.is_empty()).then_some(0)),
            Self::RandomLegal { .. } => {
                // `randomLegal`: the pool is the non-pending candidates, else the pending ones.
                let mut pool: Vec<usize> = (0..candidates.len())
                    .filter(|&i| !candidates[i].pending)
                    .collect();
                if pool.is_empty() {
                    pool = (0..candidates.len()).collect();
                }
                if pool.is_empty() {
                    return None;
                }
                let (value, next) = random_below(pool.len() as u64, *rng);
                *rng = next;
                Some(pool[value as usize])
            }
        }
    }
}

/// One step of Mulberry32 (`random-legal.ts`): the next state and a uniform 32-bit output.
#[must_use]
pub const fn mulberry32(state: u32) -> (u32, u32) {
    let next = state.wrapping_add(0x6d2b_79f5);
    let mut t = (next ^ (next >> 15)).wrapping_mul(next | 0x1);
    t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 0x3d));
    (next, t ^ (t >> 14))
}

/// A uniform integer below `n` (1 to 2^32) with rejection of the modulo-biased tail, as `randomBelow`:
/// returns the value and the state after the last draw.
#[must_use]
#[allow(clippy::cast_possible_truncation)] // the remainder is below `n` <= 2^32
pub fn random_below(n: u64, state: u32) -> (u32, u32) {
    let limit = (1_u64 << 32) - ((1_u64 << 32) % n);
    let (mut state, mut value) = mulberry32(state);
    while u64::from(value) >= limit {
        (state, value) = mulberry32(state);
    }
    ((u64::from(value) % n) as u32, state)
}

/// Who plays a seat.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeatKind {
    /// The frozen pair: one policy row per request.
    Policy,
    /// A scripted actor, answered inline.
    Scripted(Scripted),
    /// The native `damage-aware@v3` seat (ADR-032 L4b, #1588), answered inline from the seat's own channel by the seat the
    /// run's `Observer::damage_aware` opens. It has no stream state of its own in the plan: the seat is built per game.
    DamageAware,
}

/// One game of the generation's plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanEntry {
    /// The game's index in the plan (`game` of `league-seed/1`).
    pub index: u32,
    /// The battle seed, `sodium,<32 hex>`.
    pub seed: String,
    pub attempt: u32,
    pub ledger_hash: String,
    /// Index into the pool's teams, per seat.
    pub team_indices: [usize; 2],
    /// `teamHash` of each set array the engine receives.
    pub team_hashes: [String; 2],
    pub seats: [SeatKind; 2],
}

impl PlanEntry {
    /// The kind of `seat`.
    #[must_use]
    pub const fn kind(&self, seat: Player) -> SeatKind {
        self.seats[seat.index()]
    }
}

/// What a league game is built from; all of it comes from one digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GameStreams {
    /// `sodium,<32 hex>`: the digest's first 16 bytes.
    pub seed: String,
    /// Two unsigned 32-bit team draws (bytes 16 to 23).
    pub team_draws: [u32; 2],
    /// A scripted baseline's stream seed (bytes 24 to 27).
    pub baseline_seed: u32,
}

fn be32(bytes: &[u8]) -> u32 {
    u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// SHA-256 over the JCS of `{run_key, generation, game, purpose: "league-game"}` cut into the three
/// values of [`GameStreams`]; equal to `leagueGameStreams` (`league-seed.ts`).
#[must_use]
pub fn league_game_streams(run_key: &str, generation: u32, game: u32) -> GameStreams {
    let label = Json::obj([
        ("run_key", Json::str(run_key)),
        ("generation", Json::Int(i64::from(generation))),
        ("game", Json::Int(i64::from(game))),
        ("purpose", Json::str("league-game")),
    ]);
    let digest = Sha256::digest(label.jcs().as_bytes());
    let mut seed = String::from("sodium,");
    for byte in &digest[..16] {
        let _ = write!(seed, "{byte:02x}");
    }
    GameStreams {
        seed,
        team_draws: [be32(&digest[16..20]), be32(&digest[20..24])],
        baseline_seed: be32(&digest[24..28]),
    }
}

#[cfg(test)]
mod tests {
    use super::{Candidate, PlanEntry, Player, Scripted, SeatKind, league_game_streams};

    // Computed outside this code base (Python hashlib), the vectors of `league-seed.test.ts`.
    type Vector = (&'static str, u32, u32, &'static str, [u32; 2], u32);
    const VECTORS: [Vector; 4] = [
        (
            "tiny-run",
            1,
            0,
            "sodium,b73e6191281f92d07753d42296dfb7c0",
            [3_869_884_051, 1_010_911_428],
            30_648_425,
        ),
        (
            "tiny-run",
            1,
            5,
            "sodium,cb9117ffd3513b4158002651bc9692bb",
            [2_268_974_604, 3_949_729_686],
            3_798_732_311,
        ),
        (
            "tiny-run",
            2,
            0,
            "sodium,bbbfbe1e69918c198699250e57ea85cf",
            [2_286_293_003, 1_004_693_005],
            1_217_926_759,
        ),
        (
            "league-main",
            7,
            31,
            "sodium,ae40cd0b66b292755d3fb44100de3cec",
            [3_169_554_341, 2_084_957_086],
            2_668_631_861,
        ),
    ];

    #[test]
    fn streams_equal_the_pinned_league_seed_vectors() {
        for (run_key, generation, game, seed, teams, baseline) in VECTORS {
            let s = league_game_streams(run_key, generation, game);
            assert_eq!(
                (s.seed.as_str(), s.team_draws, s.baseline_seed),
                (seed, teams, baseline)
            );
        }
    }

    #[test]
    fn the_actor_rule_prefers_a_non_pending_candidate() {
        let c = |pending| Candidate {
            choice: String::new(),
            pending,
        };
        assert_eq!(
            Scripted::ActorRule.choose(&[c(true), c(true), c(false)], &mut 0),
            Some(2)
        );
        assert_eq!(
            Scripted::ActorRule.choose(&[c(true), c(true)], &mut 0),
            Some(0)
        );
        assert_eq!(Scripted::ActorRule.choose(&[], &mut 0), None);
        assert_eq!(Scripted::ActorRule.initial_state(), 0);
    }

    #[test]
    fn random_legal_draws_from_the_non_pending_pool_else_the_pending_one() {
        let c = |pending| Candidate {
            choice: String::new(),
            pending,
        };
        let actor = Scripted::RandomLegal { seed: 7 };
        let mut state = actor.initial_state();
        assert_eq!(state, 7);
        // Only candidate 1 is non-pending: it is the pick, one draw consumed.
        assert_eq!(
            actor.choose(&[c(true), c(false), c(true)], &mut state),
            Some(1)
        );
        assert_eq!(state, super::mulberry32(7).0);
        // All pending: any index. Empty: none, and no draw.
        assert!(actor.choose(&[c(true), c(true)], &mut state).is_some());
        let before = state;
        assert_eq!(actor.choose(&[], &mut state), None);
        assert_eq!(state, before);
    }

    #[test]
    fn an_entry_names_each_seats_kind() {
        let entry = PlanEntry {
            index: 0,
            seed: String::new(),
            attempt: 0,
            ledger_hash: String::new(),
            team_indices: [0, 1],
            team_hashes: [String::new(), String::new()],
            seats: [SeatKind::Policy, SeatKind::Scripted(Scripted::ActorRule)],
        };
        assert_eq!(entry.kind(Player::P1), SeatKind::Policy);
        assert_eq!(
            entry.kind(Player::P2),
            SeatKind::Scripted(Scripted::ActorRule)
        );
    }
}
