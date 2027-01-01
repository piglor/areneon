# Battles for the states the search learned to copy

License: CC0 1.0 (see `fixtures/LICENSE`). Every team is synthetic, drawn by the seeded team generator, never a real
team. The channels are each player's own stream; no omniscient log is stored.

| File | What it is |
| --- | --- |
| `targets.json` | The reviewed input: per target the moves and abilities a team must hold, the public channel lines that count as one occurrence, and the turns wanted. |
| `b*.json` | One seeded battle each: seed, both teams, the actors, where each team came from, both players' channels. |
| `manifest.json`, `summary.json` | The battles with their team sources, and the turns each target has. |

The fidelity report (`../search-fidelity/fidelity-report.md`) uses these battles as they are, and in three more replays with both teams
holding items that a switch-in ability of the battle uses up. To capture them again, build the dataset as the
`Migration` workflow does for `search-fidelity-src`, then run
`node packages/showdown-bridge/scripts/capture-search-fidelity-corpus.ts --states --dataset DIR`.
