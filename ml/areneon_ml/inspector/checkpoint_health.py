"""``python -m areneon_ml.inspector.checkpoint_health``: has a network of a run collapsed?

A read-only check of one generation of a single-lineage run. For each role (Battle, Preview) it
loads the generation's checkpoint and scores a fixed, seeded sample of the decisions the run
stored, then reports:

* the state token's spread at the last layer: the mean distance of the state token from the mean
  state token, divided by the mean norm of the state token (a collapsed network answers every
  decision with the same state);
* the standard deviation of the value head over the sample;
* for Preview only, as information with no alarm, how far the policy moves when the opponent's six
  are swapped for another decision's, and when the own six are (total variation, and the share of
  the logit spread that moves).

A network has collapsed when its spread falls under ``Thresholds.spread_floor`` or under
``Thresholds.spread_vs_start`` of the same role's generation 0 value, or when the value standard
deviation falls under ``Thresholds.value_sd_floor``. The thresholds are settings, documented in
``docs/checkpoint-health.md`` with the evidence they come from.

Nothing is written, and no run, contract, report or training loop is touched. Every input is one
player's own channel (the stored observation), so no opponent hidden information is involved; the
opponent's six are the open Team Preview lines that player already sees.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from areneon_ml.checkpoint.files import CheckpointFileError, load_checkpoint
from areneon_ml.inspector.population_model import run_is_population
from areneon_ml.loop import layout
from areneon_ml.model.batch import collate
from areneon_ml.model.encoder import EncodedQuery, Encoder, EncodingError
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.network import PolicyNetwork
from areneon_ml.reducer.errors import ReducerError
from areneon_ml.regulation import engine_data_path
from areneon_ml.worker.view import encoder_input

ROLES = ("battle", "preview")

#: Decisions scored per role, drawn from the whole stream by one reservoir pass.
SAMPLE_SIZE = 256
DEFAULT_SEED = 0
#: Decisions per forward pass.
BATCH_SIZE = 32
#: The least a sample can hold: a standard deviation and a spread need two decisions.
MIN_DECISIONS = 2
#: The check is not made when more than one in this many swapped rows is refused.
MOST_REFUSED = 100

EXIT_OK = 0
EXIT_ALARM = 1
EXIT_ERROR = 2


class HealthError(ValueError):
    """The run, the generation or its stored decisions cannot be checked: the message says why."""


@dataclass(frozen=True)
class Thresholds:
    """The alarm settings. Their source is in ``docs/checkpoint-health.md``."""

    #: Alarm when the last-layer state spread is under this.
    spread_floor: float = 0.03
    #: Alarm when the spread is under this fraction of the same role's generation 0 spread.
    spread_vs_start: float = 0.25
    #: Alarm when the value's standard deviation over the sample is under this.
    value_sd_floor: float = 0.005


@dataclass(frozen=True)
class Alarm:
    role: str
    check: str
    message: str


@dataclass(frozen=True)
class Sensitivity:
    """How far the policy moves under a swap: mean total variation, and the root-mean-square of
    the (per decision centred) logit change over that of the centred logits."""

    total_variation: float
    logit_share: float


def _number(value: float) -> float | None:
    """A float for JSON: a NaN or infinity is not JSON, so it is reported as null."""
    return value if math.isfinite(value) else None


@dataclass(frozen=True)
class RoleReport:
    role: str
    decisions: int
    state_spread: float
    start_spread: float | None
    value_sd: float
    opponent_swap: Sensitivity | None
    own_swap: Sensitivity | None
    alarms: tuple[Alarm, ...]
    #: Generation 0's checkpoint was not available, so its comparison was left out.
    start_skipped: bool = False
    #: Preview only: sampled decisions left out of the swap measure (no faithful swap existed).
    swap_left_out: int = 0


@dataclass(frozen=True)
class Report:
    generation: int
    seed: int
    warm_started: bool
    roles: tuple[RoleReport, ...]

    @property
    def alarms(self) -> tuple[Alarm, ...]:
        return tuple(alarm for role in self.roles for alarm in role.alarms)

    @property
    def exit_code(self) -> int:
        """An alarm fails a fresh run; a warm-started run only warns."""
        return EXIT_ALARM if self.alarms and not self.warm_started else EXIT_OK

    def as_dict(self) -> dict[str, Any]:
        def sens(value: Sensitivity | None) -> dict[str, float | None] | None:
            if value is None:
                return None
            return {
                "total_variation": _number(value.total_variation),
                "logit_share": _number(value.logit_share),
            }

        return {
            "generation": self.generation,
            "seed": self.seed,
            "warm_started": self.warm_started,
            "status": "ok" if not self.alarms else ("warning" if self.warm_started else "alarm"),
            "roles": {
                r.role: {
                    "decisions": r.decisions,
                    "state_spread": _number(r.state_spread),
                    "start_spread": None if r.start_spread is None else _number(r.start_spread),
                    "start_skipped": r.start_skipped,
                    "swap_left_out": r.swap_left_out,
                    "value_sd": _number(r.value_sd),
                    "opponent_swap": sens(r.opponent_swap),
                    "own_swap": sens(r.own_swap),
                    "alarms": [{"check": a.check, "message": a.message} for a in r.alarms],
                }
                for r in self.roles
            },
        }

    def text(self) -> str:
        kind = "warm-started run" if self.warm_started else "fresh run"
        label = "WARNING" if self.warm_started else "ALARM"
        lines = [f"generation {self.generation} ({kind}), seed {self.seed}"]
        for r in self.roles:
            start = "" if r.start_spread is None else f" (generation 0: {r.start_spread:.4f})"
            lines.append(
                f"{r.role}: {r.decisions} decisions, state spread {r.state_spread:.4f}{start},"
                f" value sd {r.value_sd:.4f}"
            )
            if r.start_skipped:
                lines.append("  generation 0 is not available: its comparison was skipped")
            if r.swap_left_out:
                lines.append(
                    f"  swap measure: {r.swap_left_out} decisions left out (no faithful swap)"
                )
            for name, value in (("opponent", r.opponent_swap), ("own", r.own_swap)):
                if value is not None:
                    lines.append(
                        f"  {name} six swapped: total variation {value.total_variation:.4f},"
                        f" share of logit spread {value.logit_share:.4f}"
                    )
        lines.extend(f"{label} {a.role}: {a.message}" for a in self.alarms)
        if not self.alarms:
            lines.append("no alarm")
        return "\n".join(lines)


# -- the stored decisions ------------------------------------------------------------------------


def read_decisions(path: Path, role: str, size: int, seed: int) -> list[dict[str, Any]]:
    """A seeded sample of ``size`` stored decisions of ``role`` from the whole stream.

    One pass with a reservoir (Algorithm R): only the ``size`` kept lines are held, and only those
    are parsed. The result is in stream order.
    """
    marker = f'"kind":"{role}"'.encode()
    rng = random.Random(seed)
    kept: list[tuple[int, bytes]] = []
    seen = 0
    try:
        with path.open("rb") as stream:
            for raw in stream:
                if marker not in raw:
                    continue
                if len(kept) < size:
                    kept.append((seen, raw))
                elif (slot := rng.randrange(seen + 1)) < size:
                    kept[slot] = (seen, raw)
                seen += 1
    except OSError as exc:
        raise HealthError(f"the generation's stream {path.name} cannot be read") from exc
    found: list[dict[str, Any]] = []
    for _, raw in sorted(kept):
        try:
            line = json.loads(raw)
        except ValueError as exc:
            raise HealthError(f"{path.name}: a stored decision is not JSON") from exc
        observation = line.get("observation") if isinstance(line, dict) else None
        if isinstance(observation, dict) and observation.get("kind") == role:
            found.append(line)
    if len(found) < MIN_DECISIONS:
        raise HealthError(f"the stream holds fewer than two {role} decisions")
    return found


def _foe_side(decision: dict[str, Any]) -> str:
    return {"p1": "p2", "p2": "p1"}[decision["observation"]["player"]]


def foe_details(decision: dict[str, Any]) -> list[str]:
    """The opponent's six as the player's Team Preview log lists them (after ``|poke|side|``)."""
    prefix = f"|poke|{_foe_side(decision)}|"
    found = [
        line[len(prefix) :] for line in decision["observation"]["log"] if line.startswith(prefix)
    ]
    if len(found) != 6:  # noqa: PLR2004 - the format's team size, checked against the log
        raise HealthError("a Team Preview log does not list the opponent's six")
    return found


def _shown_sheet(decision: dict[str, Any]) -> tuple[int, str] | None:
    """The log's ``|showteam|`` line of the opponent (its index and what follows the side): a game
    with open team sheets has one, any other game has none."""
    prefix = f"|showteam|{_foe_side(decision)}|"
    for i, line in enumerate(decision["observation"]["log"]):
        if line.startswith(prefix):
            return i, line[len(prefix) :]
    return None


def with_foes_of(decision: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
    """``decision`` with ``other``'s opponent half: its six lines and, with them, its sheet.

    The ``opponent_sheet`` block and, in a game with open team sheets, the log's ``|showteam|`` line
    name the opponent's six slot by slot, so both move with them: the row stays what a real game
    could have stored. Two games of which only one shows its sheets have no such row and are
    refused. Nothing else of ``decision`` changes.
    """
    mine, theirs = _shown_sheet(decision), _shown_sheet(other)
    if (mine is None) != (theirs is None):
        raise HealthError("only one of the two games shows its team sheets")
    swapped = copy.deepcopy(decision)
    prefix = f"|poke|{_foe_side(decision)}|"
    log = swapped["observation"]["log"]
    at = [i for i, line in enumerate(log) if line.startswith(prefix)]
    for i, text in zip(at, foe_details(other), strict=True):
        log[i] = prefix + text
    if mine is not None and theirs is not None:
        log[mine[0]] = f"|showteam|{_foe_side(decision)}|{theirs[1]}"
    if "opponent_sheet" in other:
        swapped["opponent_sheet"] = copy.deepcopy(other["opponent_sheet"])
    else:
        swapped.pop("opponent_sheet", None)
    return swapped


def _own_signature(decision: dict[str, Any]) -> str:
    return json.dumps(decision["observation"]["team"]["team"], sort_keys=True)


def pick_donors(decisions: Sequence[dict[str, Any]]) -> list[int | None]:
    """For each decision, the next one (cyclically) to swap opponent halves with, else None.

    A donor differs in the own team and in the opposing six, and agrees on whether the decision
    carries an ``opponent_sheet`` and whether its game shows the team sheets, so that no swapped row
    has a sheet where the encoder reads none or none where it needs one. A decision with no donor is
    left out of the swap measure.
    """
    own = [_own_signature(d) for d in decisions]
    foes = [frozenset(foe_details(d)) for d in decisions]
    sheets = [("opponent_sheet" in d, _shown_sheet(d) is not None) for d in decisions]
    donors: list[int | None] = []
    for i in range(len(decisions)):
        donor = None
        for step in range(1, len(decisions)):
            j = (i + step) % len(decisions)
            if own[j] != own[i] and foes[j] != foes[i] and sheets[j] == sheets[i]:
                donor = j
                break
        donors.append(donor)
    return donors


# -- scoring -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Scored:
    logits: tuple[torch.Tensor, ...]  # one vector per decision, padding removed
    value: torch.Tensor  # [n]
    state: torch.Tensor  # [n, d]: the state token after the last block


def score(net: PolicyNetwork, queries: Sequence[EncodedQuery]) -> Scored:
    """Logits, values and last-layer state tokens of ``queries`` (no gradient, eval mode)."""
    net.eval()
    states: list[torch.Tensor] = []
    hook = net.blocks[-1].register_forward_hook(lambda _m, _a, out: states.append(out[:, 0]))
    logits: list[torch.Tensor] = []
    values: list[torch.Tensor] = []
    try:
        with torch.no_grad():
            for start in range(0, len(queries), BATCH_SIZE):
                batch = collate(queries[start : start + BATCH_SIZE])
                out = net(batch)
                logits.extend(
                    row[mask] for row, mask in zip(out.logits, batch.cand_mask, strict=True)
                )
                values.append(out.value)
    finally:
        hook.remove()
    return Scored(tuple(logits), torch.cat(values), torch.cat(states))


def state_spread(state: torch.Tensor) -> float:
    """Mean distance from the mean state token over the mean state token norm."""
    spread = (state - state.mean(0)).norm(dim=-1).mean() / state.norm(dim=-1).mean()
    return float(spread)


def sensitivity(base: Scored, other: Scored) -> Sensitivity:
    """The policy change between two scorings of the same decisions."""
    total, centred, moved = [], [], []
    for a, b in zip(base.logits, other.logits, strict=True):
        if a.shape != b.shape:
            raise HealthError("a swap changed the number of candidates")
        total.append((a.softmax(-1) - b.softmax(-1)).abs().sum() / 2)
        centred.append(a - a.mean())
        change = b - a
        moved.append(change - change.mean())
    spread = torch.cat(centred).pow(2).mean().sqrt()
    share = 0.0 if float(spread) == 0.0 else float(torch.cat(moved).pow(2).mean().sqrt() / spread)
    return Sensitivity(float(torch.stack(total).mean()), share)


def alarms_of(  # noqa: PLR0913, PLR0917
    role: str,
    spread: float,
    start: float | None,
    value_sd: float,
    limits: Thresholds,
    logits_finite: bool = True,
) -> tuple[Alarm, ...]:
    found = []
    # A diverged network gives NaN or infinity, and every comparison with one is false.
    measures = [spread, value_sd] if start is None else [spread, start, value_sd]
    if not logits_finite or not all(math.isfinite(m) for m in measures):
        found.append(
            Alarm(
                role,
                "non_finite",
                "the network gives non-finite values (NaN or infinity): it has diverged",
            )
        )
    if spread < limits.spread_floor:
        found.append(
            Alarm(
                role,
                "state_spread",
                f"state spread {spread:.4f} is under the floor {limits.spread_floor}",
            )
        )
    if start is not None and spread < limits.spread_vs_start * start:
        found.append(
            Alarm(
                role,
                "state_spread_vs_start",
                f"state spread {spread:.4f} is under {limits.spread_vs_start} of the generation 0"
                f" value {start:.4f}",
            )
        )
    if value_sd < limits.value_sd_floor:
        found.append(
            Alarm(
                role,
                "value_sd",
                f"value standard deviation {value_sd:.4f} is under the floor"
                f" {limits.value_sd_floor}",
            )
        )
    return tuple(found)


# -- one run -------------------------------------------------------------------------------------


def _checkpoint(run_dir: Path, generation: int, role: str, game: GameData) -> PolicyNetwork:
    folder = layout.generation_dir(run_dir, generation)
    try:
        record = layout.read_json(folder / "records" / f"{role}.json")
        ident = record["checkpoint_id"]
        data = (run_dir / "checkpoints" / f"{ident}.safetensors").read_bytes()
        return load_checkpoint(data, game, ident, role)
    except (layout.RunDirError, OSError, KeyError, TypeError) as exc:
        raise HealthError(
            f"generation {generation}: the {role} checkpoint cannot be read ({type(exc).__name__})"
        ) from exc
    except CheckpointFileError as exc:
        raise HealthError(f"generation {generation}: the {role} checkpoint: {exc}") from exc


def _format_id(run_dir: Path, generation: int) -> str:
    try:
        record = layout.read_json(
            layout.generation_dir(run_dir, generation) / "records" / "preview.json"
        )
        return str(record["manifest"]["format_id"])
    except (layout.RunDirError, OSError, KeyError, TypeError) as exc:
        raise HealthError(f"generation {generation}: its checkpoint record cannot be read") from exc


def _encode(encoder: Encoder, decisions: Sequence[dict[str, Any]]) -> list[EncodedQuery]:
    try:
        return [encoder.encode(encoder_input(d)) for d in decisions]
    except (EncodingError, ReducerError, KeyError, TypeError, ValueError) as exc:
        raise HealthError(f"a stored decision cannot be encoded ({type(exc).__name__})") from exc


def _warm_started(run_dir: Path) -> bool:
    try:
        raw = layout.read_json(run_dir / layout.CONFIG)
    except (layout.RunDirError, OSError) as exc:
        raise HealthError(f"{layout.CONFIG} cannot be read") from exc
    if not isinstance(raw, dict):
        raise HealthError(f"{layout.CONFIG} is not a run configuration")
    # A run from a stored generation of an earlier one starts from trained networks as well.
    return raw.get("warm_start") is not None or raw.get("start_from") is not None


def _swapped(
    encoder: Encoder, decisions: Sequence[dict[str, Any]]
) -> tuple[list[int], list[EncodedQuery], list[EncodedQuery]]:
    """The decisions that have a faithful swap, with their two swapped queries each.

    The opponent swap puts the donor's opponent half (six and sheet) into the decision; the own
    swap puts the decision's opponent half into the donor. A decision with no donor, or whose
    swapped row the encoder refuses, is left out: an inconsistent row is never scored.
    """
    kept: list[int] = []
    theirs: list[EncodedQuery] = []
    ours: list[EncodedQuery] = []
    for i, j in enumerate(pick_donors(decisions)):
        if j is None:
            continue
        try:
            both = (
                encoder.encode(encoder_input(with_foes_of(decisions[i], decisions[j]))),
                encoder.encode(encoder_input(with_foes_of(decisions[j], decisions[i]))),
            )
        except (EncodingError, ReducerError, KeyError, TypeError, ValueError):
            continue
        kept.append(i)
        theirs.append(both[0])
        ours.append(both[1])
    return kept, theirs, ours


def _require_swaps(decisions: Sequence[dict[str, Any]], kept: Sequence[int]) -> None:
    """Refuse a check whose swapped rows are refused by more than the odd one: then the swap or the
    stored decisions are wrong, and no verdict may hide it. Decisions without a donor are no fault,
    unless no open game at all got a pair."""
    paired = sum(j is not None for j in pick_donors(decisions))
    refused = paired - len(kept)
    if refused * MOST_REFUSED > paired:
        raise HealthError(f"{refused} of {paired} swapped Preview decisions were refused")
    opened = {i for i, d in enumerate(decisions) if _shown_sheet(d) is not None}
    if len(opened) >= MIN_DECISIONS and not opened & set(kept):
        raise HealthError(f"none of {len(opened)} Preview decisions with open sheets has a swap")


def check_role(  # noqa: PLR0913, PLR0917
    run_dir: Path,
    generation: int,
    role: str,
    game: GameData,
    decisions: Sequence[dict[str, Any]],
    limits: Thresholds,
) -> RoleReport:
    """Score one role's checkpoint of ``generation`` on ``decisions``."""
    net = _checkpoint(run_dir, generation, role, game)
    encoder = Encoder(game, net.config.encoder)
    queries = _encode(encoder, decisions)
    scored = score(net, queries)
    spread = state_spread(scored.state)
    start: float | None = None
    skipped = False
    if generation > 0:
        try:
            first = _checkpoint(run_dir, 0, role, game)
        except HealthError:
            skipped = True  # pruned or unreadable: only the comparison with it is left out
        else:
            start = state_spread(
                score(first, _encode(Encoder(game, first.config.encoder), decisions)).state
            )
    value_sd = float(scored.value.std())
    opponent = own = None
    left_out = 0
    if role == "preview":
        kept, theirs, ours = _swapped(encoder, decisions)
        _require_swaps(decisions, kept)
        left_out = len(decisions) - len(kept)
        if kept:
            base = Scored(
                tuple(scored.logits[i] for i in kept), scored.value[kept], scored.state[kept]
            )
            opponent = sensitivity(base, score(net, theirs))
            own = sensitivity(base, score(net, ours))
    return RoleReport(
        role,
        len(decisions),
        spread,
        start,
        value_sd,
        opponent,
        own,
        alarms_of(
            role,
            spread,
            start,
            value_sd,
            limits,
            all(bool(torch.isfinite(row).all()) for row in scored.logits),
        ),
        skipped,
        left_out,
    )


def check_run(  # noqa: PLR0913
    run_dir: Path,
    generation: int,
    *,
    engine_data: Path | None = None,
    seed: int = DEFAULT_SEED,
    size: int = SAMPLE_SIZE,
    limits: Thresholds | None = None,
) -> Report:
    """Check both roles of ``generation``; the run directory is only read."""
    run_dir = run_dir.resolve()
    if run_is_population(run_dir):
        raise HealthError("a population run is not supported")
    if generation < 0:
        raise HealthError("the generation is a number from 0")
    if size < MIN_DECISIONS:
        raise HealthError("the sample is at least two decisions")
    # Generation 0 has no stream of its own: its networks score generation 1's decisions.
    stream = layout.generation_dir(run_dir, max(generation, 1)) / "stream.jsonl"
    format_id = _format_id(run_dir, generation)
    table = engine_data or engine_data_path(format_id)
    try:
        game = GameData.from_table(json.loads(table.read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise HealthError(f"{table.name} is not an engine-data export this check reads") from exc
    roles = tuple(
        check_role(
            run_dir,
            generation,
            role,
            game,
            read_decisions(stream, role, size, seed),
            limits or Thresholds(),
        )
        for role in ROLES
    )
    return Report(generation, seed, _warm_started(run_dir), roles)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m areneon_ml.inspector.checkpoint_health",
        description="Report whether the networks of a run's generation have collapsed.",
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--generation", type=int, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="sample seed")
    parser.add_argument("--engine-data", type=Path, help="default: the format's committed export")
    parser.add_argument("--json", action="store_true", help="print one JSON object")
    args = parser.parse_args(argv)
    try:
        report = check_run(
            args.run_dir, args.generation, engine_data=args.engine_data, seed=args.seed
        )
    except HealthError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    print(json.dumps(report.as_dict(), sort_keys=True) if args.json else report.text())
    return report.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
