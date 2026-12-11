//! The swapped-viewer test of the producer rule (#1593): the validator must refuse every channel that is not the
//! seat's own. Real battles are played on the engine with channels on; each seat's own stream is accepted, the other
//! seat's stream and the omniscient log are refused for either seat. A refused-by-rule check, so a log that slipped
//! through (for instance an opponent whose maximum hit points are exactly 100, which a split line would not hide)
//! is listed by game and seat and fails the test.

mod common;

use std::sync::Arc;

use areneon_loop::engine::Channel;
use areneon_loop::sampler::Player;
use areneon_loop::seat_log::admit;
use areneon_observe::player_view::Regime;
use ninjask::Dex;
use ninjask::batch::{Batch, BatchOptions};
use ninjask::rng::Seed;

const GAMES: u32 = 12;
const ROUNDS: usize = 5000;

fn played(inputs: &common::Inputs) -> Batch {
    let text = std::fs::read_to_string(&inputs.dex_path).unwrap();
    let dex = Arc::new(Dex::from_json(&text).unwrap());
    let options = BatchOptions {
        channels: true,
        ..BatchOptions::default()
    };
    let mut batch = Batch::with_options(dex, GAMES as usize, options).unwrap();
    batch.turn_limit = 100;
    let pool = inputs.teams.len();
    let starts: Vec<(usize, [&str; 2], Seed)> = (0..GAMES)
        .map(|n| {
            let i = n as usize;
            (
                i,
                [
                    inputs.teams[i % pool].as_str(),
                    inputs.teams[(i + 1) % pool].as_str(),
                ],
                Seed::Showdown(common::seed(n)),
            )
        })
        .collect();
    batch.reset_many_seeded(&starts).unwrap();
    for _ in 0..ROUNDS {
        if batch.pending().is_empty() {
            return batch;
        }
        let observed = batch.observe();
        let picks: Vec<(usize, usize, usize)> = observed
            .who
            .chunks(2)
            .map(|w| (w[0] as usize, w[1] as usize, 0))
            .collect();
        batch.step(&picks).unwrap();
    }
    panic!("the games did not finish");
}

fn channel(batch: &Batch, game: usize, viewer: usize) -> Channel {
    Channel {
        lines: batch.channel(game, viewer, 0).unwrap(),
        request_hashes: Vec::new(),
    }
}

#[test]
fn only_a_seats_own_stream_passes_the_validator() {
    let Some(inputs) = common::inputs() else {
        return;
    };
    let batch = played(&inputs);
    let mut accepted_wrongly = Vec::new();
    for game in 0..GAMES as usize {
        let own = [channel(&batch, game, 0), channel(&batch, game, 1)];
        let omniscient = channel(&batch, game, 2);
        assert!(!omniscient.lines.is_empty());
        for (seat, player) in [(0, Player::P1), (1, Player::P2)] {
            assert!(
                admit(player, Regime::Closed, &own[seat]).is_ok(),
                "game {game}: seat {seat}'s own stream is refused"
            );
            if admit(player, Regime::Closed, &own[1 - seat]).is_ok() {
                accepted_wrongly.push(format!(
                    "game {game}: the other seat's stream as seat {seat}"
                ));
            }
            if admit(player, Regime::Closed, &omniscient).is_ok() {
                accepted_wrongly.push(format!("game {game}: the omniscient log as seat {seat}"));
            }
        }
    }
    assert_eq!(accepted_wrongly, Vec::<String>::new());
}
