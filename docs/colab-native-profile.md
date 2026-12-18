# Profiling and A/B testing the native arm on Colab

`notebooks/native-profile.ipynb` runs the native wave arm and the Showdown arm of the generation window on a rented
Colab machine, so profiling and A/B tests of a change need no idle local machine. It measures CPU per decision on
that one machine for comparing two runs; it is not the official window (that runs on the owner's idle machine and
judges the ratio against the floor). Synthetic data only: nothing private reaches Colab, and the weights it makes
are deleted at the end.

## One-time per commit: publish the native module

The notebook installs the native module, the wave host's extension and the wave worker of one commit from a public
GitHub Release named `native-module-<first 12 digits of the commit>`. A CI workflow builds and publishes it:

1. Actions > "Native module" > Run workflow, on the branch or tag whose head is the commit (about 40 minutes).
   Wait for it to succeed.
2. Actions > "Native module release" > Run workflow, on the same ref (a few minutes). It takes the artifact of
   that run, holds it to the same checks an install from the artifact holds (the exact file set and hashes, the
   clean pinned fork commit, the commit it was built from), and creates the Release with the tarball and a manifest
   holding the tarball's SHA-256. Tick `dry_run` to pack without creating the Release (the files stay as the
   artifact `native-module-release`). It never replaces a Release: delete one by hand to make it again.

Any machine can then install it with no token and no GitHub login:

```bash
python3 -I scripts/native_module_release.py fetch --sha <commit> --root . --dest .tmp/ninjask --mkparent
```

That leaves the module at `.tmp/ninjask` and the extension and worker at `.tmp/loop-py`, as `make native-loop-py`
does. A commit with no Release is reported as such.

## Running the notebook

1. Open `notebooks/native-profile.ipynb` in Colab and pick a GPU runtime with at least 8 vCPUs (an L4 or A100
   high-RAM runtime; a runtime with fewer cores is refused before anything is installed).
2. Set `COMMIT` in the first cell to the full hash of a commit that has a Release (see above): its scripts and its
   module are what run. The default is the commit whose release is `native-module-3521d96be0fc`; to test a
   change, point it at the commit that has the change (publish its Release first, see above).
3. Set the variants. A variant is a set of environment variables the arms' processes run with, for example
   `VARIANTS = {"A": {}, "B": {"SOME_FLAG": "1"}}`. A is the reference; A and B both empty measures the noise
   between two identical runs, which is worth doing once to know what a difference has to exceed. Names the harness
   owns (`PATH`, `NODE_OPTIONS`, the audit and service variables and the like) are refused.
4. Runtime > Run all. About 3 to 5 hours for the default plan: the install, two real generations to make the
   checkpoints A and B, then the runs. The runs are `native-wave` and `showdown`, each one cold and `WARM` warm
   generations of `GAMES` games, the variants interleaved per repeat (A, B, A, B; the Showdown arm runs under A
   only, as the control), then one extra profiled run per arm and variant when `PROFILE` is on.

## What to paste back

The last cells print one line of JSON between `=== RESULT JSON BEGIN ===` and `=== RESULT JSON END ===` and offer it as
`native-profile.json`. Copy the block back. It holds:

- `machine`: GPU, driver, CPU model, vCPUs, memory, torch and CUDA, Node.
- `ms_per_decision`: per arm and variant, the cold and the warm median milliseconds of CPU per decision over the
  timed runs, and how many runs.
- `ratios`: `native_over_showdown_warm` (how many times fewer CPU milliseconds per decision the native arm needs
  than the Showdown control, per variant) and `native_warm_speedup_vs_first_variant` (each later variant against A).
- `runs`: per run and generation, the CPU and wall time of the whole process tree as the launcher measures it, the
  games and decisions, and `roles_ms`, the CPU of each process role read from `/proc` (driver, wave service, wave
  workers, policy workers, standing server, probe and so on); `sampled_permille` is how much of the tree's CPU the
  sampler saw (a process's last fraction of a second before it exits is lost, so expect 950 to 1000).
- `driver_profile`: for the profile runs, the Node processes' own CPU profile as milliseconds by subsystem
  (`showdown_engine`, `showdown_bridge`, `public_state`, `team_dataset`, `canonical_json`, `hashing`, `json`,
  `node_internal`, `gc`, `native_builtin`, `launcher_harness`, `idle` and so on) and the heaviest functions.
  The profiler slows a process, so its run is never in the medians.
- `void`: runs that did not complete, with the reason.

## Limits

- A shared runtime is not idle, so the launcher is told `--shared-machine` and does not ask the idle guard: compare
  runs from one notebook session, never with the owner's window figures.
- The game mix is the public training config's (random-legal and actor-rule baselines), with no damage-aware
  games, because that seat needs an admission record that is not public. The native arm's damage-aware cost is
  therefore not in these figures.
- Runs of one session share a machine whose neighbours can change, so repeat the A and B runs and read the spread
  between the repeats before trusting a small ratio.
