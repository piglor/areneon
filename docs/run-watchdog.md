# Running under declared limits: the watchdog

`python -m areneon_ml.loop.watchdog` starts a training run and stops it on limits written down before it starts. Use it
for every run on a rented machine, in place of `python -m areneon_ml.loop run`. It handles public, single-lineage runs.

## The limits file

One JSON file per run, whole numbers only. Every key is required and there are no defaults.

```json
{
  "format": "run-limits/1",
  "run_key": "<the run config's seeds.run_key>",
  "max_hours": <hours the run may use>,
  "max_generations": <generations the run may reach>,
  "calibration_generation": 2,
  "calibration_seconds": <predicted seconds of one generation>,
  "calibration_permille": 1300,
  "clip_ppm": 300000,
  "kl_ppm": 30000,
  "forfeit_ppm": 20000,
  "collapse_generations": [1],
  "disk_used_permille": 900,
  "max_unpushed_generations": 3,
  "plateau_every": 25,
  "plateau_games": 200,
  "plateau_score_ppm": 520000,
  "plateau_results": 2
}
```

| Stop | When |
| --- | --- |
| `max_hours` | All starts of the run on this machine together have used the hours |
| `disk` | The disk is fuller than `disk_used_permille` |
| `backlog` | More than `max_unpushed_generations` committed generations are not confirmed in the results bucket, by the state file `<run-dir>.push/state.json`. A run whose results are not pushed needs a number above its generations |
| `calibration` | `calibration_generation` took longer than the prediction times `calibration_permille` |
| `clip_fraction`, `approx_kl` | The Battle network's value is above the limit in three generations in a row |
| `non_finite_loss` | A value of the train report is NaN or infinite |
| `forfeits` | More than `forfeit_ppm` of a generation's games were forfeits |
| `collapse` | A network has collapsed at one of `collapse_generations` (`docs/checkpoint-health.md`). A warm-started run is noted, not stopped |
| `collapse_unchecked` | That check could not be made |
| `plateau` | Every `plateau_every` generations the newest pair plays its own pair from as many generations before; `plateau_results` scores in a row are under `plateau_score_ppm` (520000 is 52%) |

The plateau match is played beside the run, on the CPU and at the lowest priority, over `plateau_games` games (an even
number: every team pair from both seats). Its records are ordinary progress records in `<run-dir>.plateau/`. A match
that cannot be played is noted and never stops the run. `plateau_every` above `max_generations` turns it off.

## Start a run

```bash
ml/gpu-env/.venv/bin/python -m areneon_ml.loop.watchdog --limits limits.json \
  --config my-run.json --run-dir .tmp/runs/my-run --generations 200 \
  <the other options of `loop run`, see docs/training-run.md>
```

Add `--check-only` to check the start without starting. A start is refused, with every broken rule listed, when:

- the limits file is incomplete, names another run, changed since the first start, or allows fewer generations;
- the run key is still the placeholder, the lineage is private, the run is a population run, or the team dataset is not
  labelled `synthetic`;
- a credential is on the command line or in the environment: any variable whose name starts with `AWS_`, `R2_`,
  `CLOUDFLARE_`, `CF_API`, `GH_TOKEN`, `GITHUB_TOKEN` or `HF_TOKEN`. A run reads local files only and needs none; start
  it from a clean environment (`env -i PATH="$PATH" HOME="$HOME" ...`) if the shell has one;
- the checkout has changed files, is not at the commit `scripts/setup-run-host.sh` installed, or an installed native
  file or the ledger is not the recorded one;
- the watchdog stopped this run before.

## Keeping the disk free

A generation of 2,304 games takes about 2.4 GB, nearly all of it files no later generation reads. With
`--prune-keep 2` the watchdog deletes those files (the training stream, the learner state's tensors and the Episodes)
from every generation but the newest two, and only from generations the results bucket holds
(`docs/run-results.md`): without a push nothing is ever deleted. A generation still to be judged, or that a plateau
match reads, is kept. `run-archive.ts pull` brings everything back.

The free disk `scripts/setup-run-host.sh` asks for is for a run that is not pruned.

## After a stop

The committed generations are whole; the one in flight is dropped. Pruning apart, the watchdog writes only beside the run directory,
in `<run-dir>.watch/`: `watch.json` (hours used, last generation judged) and `stop.json` (the cause and counts). To go
on after reading why it stopped, move `stop.json` away and start the same command again.

The exit code is 3 after a stop, 2 when the start was refused, and the run's own code otherwise.

The hours are counted on one machine. On a new machine the count starts again, so also set the provider's own maximum
runtime or budget limit.
