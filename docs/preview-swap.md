# Team Preview swap report

A read-only report that says how much a run's Team Preview network looks at the two teams. It asks
the network about 256 stored Team Preview decisions, then asks again after one side's six Pokémon
were replaced by those of another decision, and says how far the answers move. A network that picks
the same Pokémon whatever the opponent shows has a change near zero for the opponent's six.

## Usage

```bash
.venv/bin/python -m areneon_ml.inspector.preview_swap --run-dir <run-dir> --generation <n>
```

Options:

- `--decisions-of <m>`: ask the stored decisions of generation `m`. Use it when the generation's
  own `stream.jsonl` was deleted, or to compare several generations on the same decisions.
  Default: the generation's own; generation 0 has none and takes those of generation 1.
- `--seed`: which 256 decisions are drawn (default 0). The same seed on the same run draws the same.
- `--json`: one JSON object instead of the text.

It needs the generation's Preview checkpoint and record, and one `stream.jsonl`. It runs on the CPU
and takes well under a minute. A population run is refused.

Exit codes: `0` the report was made; `2` it could not be made, and the message says why. There is no
alarm and no limit: the report judges nothing. For a collapsed network use
`docs/checkpoint-health.md`, whose swap measure is the same.

## What it prints

| Number | Meaning |
| --- | --- |
| probability moves (`total_variation`) | The share of the probability that goes to other choices, as a mean over the decisions: 0% is no change, 100% a complete one |
| another first choice (`top_changed`) | The share of decisions whose most likely choice is another one after the swap |
| value moves by (`value_moved`) | The mean distance the network's value moves |
| value standard deviation (`value_sd`) | How far the network's values lie apart over the decisions as stored |

Each of the first three is given twice: for the opponent's six swapped (own team unchanged) and for
the own six swapped (opponent unchanged). The own swap is the comparison: it shows that the network
answers to what it is given at all. A changed first choice there is expected, because the choices
are places in another team.

Read the changed first choices together with the probability that moves. A network that finds all
choices almost equally likely, such as an untrained one, changes its first choice often although
next to nothing moves.

A decision that has no partner with two other teams is left out and counted (`left_out`).

## Runs on private teams

The report prints numbers only, never a team, a species, a checkpoint or a path, and a failure it
did not foresee is named by its kind alone. In an agent's session it refuses a run directory that is
written, or leads through a link, below a `private-data` directory, and a network whose record says
that it learned on private teams. Run it for such a run in your own terminal.
