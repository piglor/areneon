# Checkpoint health check

A read-only check that tells you whether a run's networks have collapsed: a network that gives
every decision the same internal state, so its policy and value no longer depend on the game.
It was written after a Team Preview network collapsed in the first generation of a test run
(the learning rate was too high) and nothing noticed.

It reads a committed generation of a single-lineage run and changes nothing: no run file, no
record, no report and no training step. A population run is refused.

## Usage

```bash
python -m areneon_ml.inspector.checkpoint_health --run-dir <run-dir> --generation <n>
```

Options: `--seed` (the sample seed, default 0), `--engine-data` (default: the committed export of
the run's format), `--json` (one JSON object instead of the text report).

Run it where the other `areneon_ml` commands run (`uv run` in the repository). It needs the
generation's checkpoints (`checkpoints/`, `generations/g<n>/records/`) and the stored decisions
of the generation's stream (`generations/g<n>/stream.jsonl`), so run it before a pruning step
removes that stream. Generation 0 has no stream of its own: its networks are scored on the
decisions of generation 1.

Exit codes: `0` no alarm, or alarms in a warm-started run (see below); `1` an alarm in a fresh
run; `2` the run, generation or stored decisions cannot be checked (the message says why).

## What it measures

For each role, Battle and Preview, it scores a sample of 256 stored decisions: a seeded sample of
the whole stream (one pass, a reservoir, so the stream is never held in memory), so the same seed
on the same run scores the same decisions. Only the stored own-channel observation is used.

| Measure | Meaning | Alarm |
| --- | --- | --- |
| State spread | Mean distance of the state token from the mean state token, over the mean state token norm, after the last block, before the final norm | below 0.03, or below a quarter of the same role's generation 0 value |
| Value standard deviation | Standard deviation of the value head over the sample | below 0.005 |
| Finite values | The state spread, the value, the logits and the generation 0 spread are all finite numbers | any NaN or infinity (`non_finite`): the network has diverged |

For Preview only, as information with no alarm, it also swaps six Pokémon between decisions and
reports how far the policy moves, as the mean total variation of the candidate distribution and
as the share of the logit spread that changes:

- the opponent's six replaced by those of another sampled decision (own team unchanged);
- the own six replaced (the opponent's six unchanged).

A network that has stopped reading the opponent shows a total variation near 0 for the opponent
swap while the own swap stays clearly above it.

The spread is measured on the output of the last transformer block, before the final layer norm.
A run with `shared_trunk` is checked role by role like any other: its two roles share one trunk,
so a collapsed trunk alarms in both. If generation 0's checkpoints have been pruned, only the
comparison with generation 0 is left out, the report says so, and the other checks still run.
In `--json` output a non-finite number is `null`.

## Runs that read the opponent's sheet

A run whose encoder has the `opponent_sheet` option stores a sheet with each decision (the
closed-regime belief, or the engine's sheet in an open game; a run can mix both). The two alarms
need no change: the decisions are scored as stored. For the Preview swaps the opponent's six and
their sheet move together, the stored one and, in an open game, the one the engine shows in the log,
so every swapped row is one the encoder reads as a real decision. The donor must also agree on
whether a sheet is stored and on whether the game is open. A decision that has no such donor, or
whose swapped row is refused, is left out of the swap measure and counted in the report
(`swap_left_out`); a row that does not fit is never scored. If more than one in 100 swapped rows is
refused, or no open game of several has a pair, there is no verdict: the command ends with exit code
2, and the watchdog stops the run with `collapse_unchecked`. This assumes the stored sheet of a
Preview decision depends on the opponent's six and the public evidence, not on the player's own
six.

## By hand after `collapse_unchecked`

    .venv/bin/python -m areneon_ml.inspector.collapse_check --run-dir <run> --generation <n>

makes this check where the watchdog could not, and after an alarm the one of the generation before as well. It writes the figures
and the SHA-256 of both checkpoints to `<run>.watch/collapse-check-g<n>.json`, with exit code `0` also when there is an alarm, and
`2` when the check cannot be made. `scripts/start_run.py --accept-stop` reads that file. Where the stored decisions of a
generation are missing, for example on a new machine, give the command on a full copy of the run and put the file beside the run
here: it is held to the run's key and to the checkpoints.

## Thresholds

The thresholds are the named settings of `Thresholds` in
`ml/areneon_ml/inspector/checkpoint_health.py`: `spread_floor` (0.03), `spread_vs_start` (0.25)
and `value_sd_floor` (0.005). They come from one Regulation M-D generation (a Preview network
that collapsed in generation 1: state spread 0.003, value standard deviation 0.0001, against a
generation 0 spread of 0.14) and one M-C lineage. They are a starting point, not a calibrated
limit; check them against a new format or model size before relying on them.

## Warm-started runs

A run whose configuration has a `warm_start` begins from cloned networks. An M-C warm start sat
below these thresholds until somewhere between generation 20 and 50, so for such a run an alarm
is reported as a `WARNING` and the exit code stays `0`. Read the numbers: a spread that stays
near zero while the generations go on is still a collapse.
