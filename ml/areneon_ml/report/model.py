"""What a run's files say, read strictly and read-only (ADR-017 sections 4 and 7, slice 6).

``read_report_model`` reads a run directory, and a progress root when there is one, and returns
plain numbers. It never reads Episode content: an Episode is only counted, through
``generation.json``. Every committed generation's ``manifest.json`` is checked against its files
before anything in it is used; the loop's files are read with closed key sets (an unknown or
missing key is a :class:`ReportError`), the contract readers the loop and the progress command use
check the records, and a run whose checkpoint records or progress records are not of the class its
run config gives is refused. A run with real teams is ``private``; what is read of it holds no
team. A progress record is tied to the generation it names by the SHA-256 of that generation's
manifest.

The page's numbers are these integers (and the training diagnostics' floats, shown as they are
stored); nothing is estimated. A fact the files do not hold (a generation's wall-clock time and
throughput when ``metrics/g<NNNNNN>.json`` is missing, a forfeit's cause in a generation written
before causes were recorded) is ``None`` or ``"not recorded"``, never zero. The metrics files
(ADR-010 erratum A1) sit outside every manifest and hash: they are read through the RunMetrics
reader, tied to the run and the generation, and their SHA-256 is listed among the page's inputs.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from areneon_contracts.contracts import sha256_hex

from areneon_ml.checkpoint.record import RecordError, read_record
from areneon_ml.inspector.model import generation_numbers, read_run_dir_config, refuse_non_public
from areneon_ml.inspector.readers import (
    InspectError,
    PlanEntry,
    closed,
    integer,
    read_generation,
    read_plan,
    refuse_population,
    skip_counts,
)
from areneon_ml.learner.config import RunConfig
from areneon_ml.loop import layout
from areneon_ml.loop.backend_events import EVENT_LOG, OnShowdown, known_events, on_showdown
from areneon_ml.loop.environment_change import (
    ENVIRONMENT_CHANGE,
    EnvironmentChange,
    read_change,
)
from areneon_ml.loop.league import (
    LeagueRecordError,
    LeagueRunRecord,
    check_generation_plan,
    read_league_run_record,
)
from areneon_ml.loop.metrics import METRICS_DIR, MetricsError, metrics_path, read_run_metrics
from areneon_ml.loop.private_refusals import ByOpponentClass, by_opponent_class
from areneon_ml.loop.records import family_label
from areneon_ml.loop.sheet_counts import SheetCounts, read_sheet_counts
from areneon_ml.loop.sheet_counts import total as sheet_total
from areneon_ml.loop.state_rows import StateRows
from areneon_ml.loop.state_rows import total as state_rows_total
from areneon_ml.progress.ablation import ablation_summary
from areneon_ml.progress.gap import play_mode_gap
from areneon_ml.progress.modes import match_extra, match_stem
from areneon_ml.progress.records import (
    ProgressRecordError,
    is_open,
    is_oracle,
    preview_variant,
    read_progress_record,
)
from areneon_ml.progress.run import summary_of
from areneon_ml.progress.team_sheets import team_sheets_view
from areneon_ml.report.dominated import config_file, progress_diagnostics
from areneon_ml.report.move_use import class_files

if TYPE_CHECKING:
    from areneon_ml.report.population import PopulationFacts

NOT_RECORDED = "not recorded"
ROLES = ("battle", "preview")
METRICS = ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction")
STEPS_KEYS = ("steps", "optimiser_steps")
KL_STOP_KEYS = ("epochs_run", "kl_stopped")  # only when ppo.target_kl_micro is set (ADR-010 A1)
VALUE_WARMUP_KEY = "value_warmup"  # only on a value warm-up update (ADR-019 section 4)
ANCHOR_KEYS = ("anchor_kl", "anchor_beta_micro")  # only when ppo.anchor is set (ADR-019 section 4)
#: Battle role only, and only under ppo.anchor.threatened (ADR-010 erratum A11.2).
THREATENED_KEYS = (
    "anchor_threatened_steps",
    "anchor_kl_threatened",
    "anchor_threatened_beta_micro",
)
ENTROPY_SCHEDULE_KEY = "entropy_coef_micro"  # only under a linear ppo.entropy_schedule (ADR-023)
PREVIEW_BOOTSTRAP_KEY = "preview_bootstrap_micro"  # Preview only, when set (A4)
TEMPERATURE_KEY = "temperature_ppm"  # only for a run that declares generation.play (ADR-023)
#: Optional keys that are plain integers, with their minimum.
OPTIONAL_INTEGER_KEYS = (
    (PREVIEW_BOOTSTRAP_KEY, 0),
    (ENTROPY_SCHEDULE_KEY, 0),
    (TEMPERATURE_KEY, 1),
)
#: Battle role only, and only under ppo.search_distill (ADR-026 erratum E2, ADR-010 A10).
SEARCH_KEYS = ("search_labels", "search_kl_before", "search_kl_after")
#: Battle role only, and only under ppo.imitation (ADR-010 erratum A11.3).
IMITATION_KEYS = (
    "imitation_steps",
    "imitation_coef_micro",
    "imitation_ce_before",
    "imitation_ce_after",
    "imitation_top1_ppm",
)
#: Battle role only, and only under ppo.shaping (ADR-010 erratum A11.1).
SHAPING_KEYS = ("shaping_coef_micro", "shaping_mean_abs_micro")
#: Battle role only, and only under ppo.aux_moves (ADR-010 erratum A12.2).
AUX_MOVES_KEYS = ("aux_moves_steps", "aux_moves_loss", "aux_moves_top1", "aux_moves_masked")
#: Battle role only, and only under ppo.uniform_kl (ADR-010 erratum A14.1).
UNIFORM_KL_KEYS = ("uniform_kl", "uniform_kl_coef_micro", "uniform_kl_steps", "uniform_floor_ppm")
#: Battle role only, and only under ppo.aux_opponent (ADR-010 erratum A14.2): per head with a
#: coefficient, its four keys together.
AUX_OPPONENT_HEADS = ("action", "item", "ability")
AUX_OPPONENT_KEYS = tuple(
    f"aux_{head}_{key}"
    for head in AUX_OPPONENT_HEADS
    for key in ("steps", "loss", "top1", "masked")
)
#: Only under ppo.rounds_behind: how much older the pair that played is, and how far apart.
BEHIND_KEYS = ("rounds_behind", "behind_weight", "behind_kl")
VALUE_KEYS = ("explained_variance", "value_calibration")  # value-head diagnostics (ADR-010 A4)
CALIBRATION_BINS = 10
CALIBRATION_KEYS = (frozenset({"count", "mean_value", "mean_score"}), frozenset[str]())
TRAIN_ROLE_KEYS = (
    frozenset({*METRICS, *STEPS_KEYS}),
    frozenset(
        {
            *KL_STOP_KEYS,
            VALUE_WARMUP_KEY,
            *ANCHOR_KEYS,
            ENTROPY_SCHEDULE_KEY,
            PREVIEW_BOOTSTRAP_KEY,
            TEMPERATURE_KEY,
            *SEARCH_KEYS,
            *IMITATION_KEYS,
            *SHAPING_KEYS,
            *THREATENED_KEYS,
            *AUX_MOVES_KEYS,
            *UNIFORM_KL_KEYS,
            *AUX_OPPONENT_KEYS,
            *BEHIND_KEYS,
            *VALUE_KEYS,
        }
    ),
)
TRAIN_KEYS = (frozenset(ROLES), frozenset[str]())
_PROGRESS_DIR = re.compile(r"g(\d{6})")
_METRICS_FILE = re.compile(r"g(\d{6})\.json")


class ReportError(InspectError):
    """A run directory or progress root cannot be reported on: the message says why."""


@dataclass(frozen=True)
class Tally:
    """Counts of the games of one opponent kind in one generation.

    For self-play ``a`` is the games p1 won and ``b`` the games p2 won; against a scripted baseline
    ``a`` is the games the frozen pair won and ``b`` the games the baseline won.
    """

    games: int = 0
    a: int = 0
    b: int = 0
    ties: int = 0
    forfeits: int = 0
    turns: int = 0  # the turns of the played games

    @property
    def played(self) -> int:
        return self.games - self.forfeits


@dataclass(frozen=True)
class TrainFacts:
    """``train-report.json``: per role the diagnostics as stored."""

    roles: dict[str, dict[str, float]]
    # per role, (epochs run, whether the KL stop fired); a role is absent when the run has no target
    kl_stops: dict[str, tuple[int, bool]] = field(default_factory=dict)
    # per role, (mean anchor KL, beta in millionths); a role is absent when the run has no anchor
    anchors: dict[str, tuple[float, int]] = field(default_factory=dict)
    # per role, (explained variance, ten (count, mean value, mean score) bins); absent in a report
    # written before the diagnostics existed
    value_heads: dict[str, tuple[float, tuple[tuple[int, float, float], ...]]] = field(
        default_factory=dict
    )


@dataclass(frozen=True)
class GenerationFacts:
    number: int
    manifest_sha256: str
    pair_policy_id: str | None
    games: int | None
    played: int | None
    forfeits: int | None
    episodes: int | None
    examples: int | None
    self_play: Tally | None
    baselines: dict[str, Tally]
    #: Forfeits by cause over all games (``NOT_RECORDED`` for a forfeit written without a cause);
    #: None for a generation without games.
    forfeit_causes: dict[str, int] | None
    train: TrainFacts | None
    #: The RunMetrics record as stored; None when the generation has no metrics file.
    metrics: dict[str, Any] | None = None
    #: The opponent sheet blocks the pair's seats built in the games, summed (None for a pair that
    #: does not read ``opponent_sheet``), with E4's validity rule (``loop/sheet_counts``).
    sheet: SheetCounts | None = None
    #: The closed-sheet games' counts by the class of the opponent's team (``private`` or
    #: ``synthetic``), summed; None unless a game row carries the split (a pool with a private
    #: component). Numbers only (``loop/private_refusals``).
    sheet_by_opponent: ByOpponentClass | None = None
    #: The games' damage rows and those without a number by cause, summed; None for a feature set
    #: that does not count them (``loop/state_rows``).
    state_rows: StateRows | None = None


@dataclass(frozen=True)
class MatchFacts:
    match_id: str
    mode: str
    opponent_kind: str
    games: int
    wins: int
    ties: int
    losses: int
    score_ppm: int
    low_ppm: int
    high_ppm: int
    turns_total: int
    turn_cap_ties: int
    forfeits: tuple[tuple[str, str, int], ...]
    seen_label: str | None
    #: The candidate's wins, ties and losses by seat it sat in: (seat, wins, ties, losses).
    seats: tuple[tuple[str, int, int, int], ...] = ()
    #: "wilson" (a version 1 record, per game) or "pairs" (version 2, bootstrap over pairs).
    interval_kind: str = "wilson"
    #: Version 2 only: the pairs played (two games each).
    pairs: int = 0
    #: Anchor and previous-generation matches of a version 2 record: the pair score minus 1/2 as
    #: (mean, low, high) in parts per million (the page shows the anchors'); None for the others.
    diff: tuple[int, int, int] | None = None
    #: The generation of an anchor match's opponent; None for every other match.
    anchor_generation: int | None = None
    #: The candidate's Team Preview variant of a Preview ablation match (``learned``, ``random``
    #: or ``g<N>``); None for every other match.
    variant: str | None = None
    #: A damage-aware match (ADR-018): the baseline identity hash and the counts summed over its
    #: games (integers, as the record states them); None for every other match.
    baseline: dict[str, Any] | None = None
    #: A cross-run match (``run-<mode>``): the other run's key and generation; None otherwise.
    versus: tuple[str, int] | None = None
    #: A search match (ADR-026): the search identity hash and the counts summed over its games, and
    #: for a self-no-search match the control's; None for every other match.
    search: dict[str, Any] | None = None
    opponent_search: dict[str, Any] | None = None
    #: The play mode in words (``mode_label``): ``argmax``, ``sample``, ``sample, T 0.5``,
    #: ``sample, T 1, threshold 0.03``. Empty only in a hand-built fact.
    mode_label: str = ""
    #: An extra play mode (a declared temperature or threshold, #1044): the plain modes only are
    #: charted by generation.
    extra_mode: bool = False
    #: The match id without its mode part (``random-legal`` for ``random-legal-sample-t500000``).
    stem: str = ""
    #: Anchor and previous-generation matches: the play-mode gap is not read from them.
    gap_note: str | None = None
    #: A match of a pair that reads ``opponent_sheet``: the candidate seat's block counts summed
    #: over the match (E4 point 5); None for every other match.
    sheet: SheetCounts | None = None
    #: A Team Preview solver match (ADR-029): the solver identity hash and the counts summed over
    #: its games, and for a self-no-solve match the control's; None for every other match.
    solve: dict[str, Any] | None = None
    opponent_solve: dict[str, Any] | None = None
    #: ``open`` for a match played in the engine's open-sheet format (ADR-027 section 5a); the
    #: closed (target) format otherwise. The two are never pooled. ``oracle`` marks the E2
    #: diagnostic (the true opponent sheet in the block): hidden information, never a result.
    team_sheets: str = "closed"
    #: The source of the blocks of a match with sheet counts: ``{kind, hash}``; None otherwise.
    sheet_source: dict[str, str] | None = None


@dataclass(frozen=True)
class ProgressFacts:
    generation: int
    games_per_match: int
    recorded_games_per_match: int
    max_turns: int
    matches: tuple[MatchFacts, ...]
    #: Games in each anchor match (version 2 records that have anchors); None otherwise.
    anchor_games: int | None = None
    #: The Preview ablation (``ablation_summary``: integers only); empty without ablation matches.
    ablation: dict[str, Any] = field(default_factory=dict)
    #: The move-use diagnostic (#1164) over the generation's stored games, as ``move_use`` returns
    #: it; None when the generation stores no game or the repository has no move-class table.
    move_use: dict[str, Any] | None = None
    #: The hash of the other verified dataset the validation teams came from (the eval-dataset
    #: option, ADR-020 E-17.1); None: the validation split of the run's own dataset.
    evaluation_dataset: str | None = None
    #: The evaluation key (#1177) that keyed the pairs and seeds in place of the run key; None:
    #: the run key did.
    evaluation_key: str | None = None
    #: The play-mode gap (``play_mode_gap``: integers only, derived on display, never stored).
    play_mode_gap: dict[str, Any] = field(default_factory=dict)
    #: The statically dominated damaging-move rate (#1025, ADR-022 M2), as ``dominated_rates``
    #: returns it; None when the generation stores no game or the repository has no config.
    dominated: dict[str, Any] | None = None
    #: The closed-versus-open row against the damage-aware baseline (``team_sheets_view``:
    #: integers only, derived on display, never pooled); empty without open matches.
    team_sheets: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ReportModel:
    run_key: str
    lineage_id: str
    format_id: str
    config_hash: str
    generations: tuple[GenerationFacts, ...]
    progress: dict[int, ProgressFacts]
    progress_root: bool
    inputs: dict[str, str] = field(default_factory=dict)
    #: The number of looks at validation results logged so far (None: no progress root given).
    looks: int | None = None
    #: The family label of a pair that reads a candidate feature set (ADR-022 §6); None otherwise.
    family: str | None = None
    #: The situational move-use summary (#1283; ``report.situational.summarise``) given with
    #: ``--situational``; None when none was given. Its file is among ``inputs``.
    situational: dict[str, Any] | None = None
    #: A population run's ladder facts (ADR-021 slice 11, ``report.population``); None for a
    #: single-lineage run, which renders exactly as before.
    population: PopulationFacts | None = None
    #: ``generation.inference.max_batch`` of the run (ADR-028 section 2 F2): None for the default
    #: batch 1. A batched run is not byte-reproducible and the page says so.
    inference_max_batch: int | None = None
    #: ``generation.inference.device`` of the run (ADR-030 step 4): ``"cuda"`` for a GPU worker,
    #: None for the CPU; the page then names the device and shows the workers' device counts.
    inference_device: str | None = None
    #: A population run's progress roots: generation -> the member (``m<k>``) whose frozen pair
    #: the generation's record evaluates (#1335); empty for a single-lineage run.
    progress_members: dict[int, str] = field(default_factory=dict)
    #: A run with a native engine that plays on Showdown: since when and why; None otherwise.
    on_showdown: OnShowdown | None = None
    #: The generations that were the first in another inference environment; empty for most runs.
    environment_changes: dict[int, EnvironmentChange] = field(default_factory=dict)
    #: ``private`` for a run with real teams: its page is never published.
    data_class: str = "synthetic"
    #: What is wrong with the run's backend event log; None when nothing is.
    event_log_warning: str | None = None


def _json(path: Path) -> Any:
    try:
        return layout.read_json(path)
    except (layout.RunDirError, OSError, json.JSONDecodeError) as exc:
        raise ReportError(f"{path.parent.name}/{path.name}: {exc}") from exc


def _number(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ReportError(f"{what} is not a finite number")
    return float(value)


def _calibration(raw: object, role: str) -> tuple[tuple[int, float, float], ...]:
    if not isinstance(raw, list) or len(raw) != CALIBRATION_BINS:
        raise ReportError(f"{role} value_calibration is not {CALIBRATION_BINS} bins")
    bins = []
    for i, entry in enumerate(raw):
        what = f"{role} value_calibration bin {i}"
        body = closed(entry, CALIBRATION_KEYS, what)
        bins.append(
            (
                integer(body["count"], f"{what} count"),
                _number(body["mean_value"], f"{what} mean_value"),
                _number(body["mean_score"], f"{what} mean_score"),
            )
        )
    return tuple(bins)


def _check_search_keys(values: dict[str, Any], role: str) -> None:
    """The search-distillation keys come together, on the Battle role, with sane values."""
    if not set(SEARCH_KEYS) & set(values):
        return
    if set(SEARCH_KEYS) - set(values) or role != "battle":
        raise ReportError(f"{role} search_labels and both search KLs come together (Battle)")
    integer(values["search_labels"], f"{role} search_labels")
    for key in SEARCH_KEYS[1:]:
        if _number(values[key], f"{role} {key}") < 0:
            raise ReportError(f"{role} {key} is a KL divergence and cannot be negative")


def _check_imitation_keys(values: dict[str, Any], role: str) -> None:
    """The imitation keys come together, on the Battle role, with sane values."""
    if not set(IMITATION_KEYS) & set(values):
        return
    if set(IMITATION_KEYS) - set(values) or role != "battle":
        raise ReportError(f"{role} imitation keys come together (Battle)")
    integer(values["imitation_steps"], f"{role} imitation_steps")
    integer(values["imitation_coef_micro"], f"{role} imitation_coef_micro")
    integer(values["imitation_top1_ppm"], f"{role} imitation_top1_ppm")
    for key in ("imitation_ce_before", "imitation_ce_after"):
        if _number(values[key], f"{role} {key}") < 0:
            raise ReportError(f"{role} {key} is a cross-entropy and cannot be negative")


def _check_shaping_keys(values: dict[str, Any], role: str) -> None:
    """The shaping keys come together, on the Battle role, as non-negative integers."""
    if not set(SHAPING_KEYS) & set(values):
        return
    if set(SHAPING_KEYS) - set(values) or role != "battle":
        raise ReportError(f"{role} shaping keys come together (Battle)")
    for key in SHAPING_KEYS:
        integer(values[key], f"{role} {key}")


def _check_aux_moves_keys(values: dict[str, Any], role: str) -> None:
    """The move-reveal keys come together, on the Battle role; the top-1 share is within 0..1."""
    if not set(AUX_MOVES_KEYS) & set(values):
        return
    if set(AUX_MOVES_KEYS) - set(values) or role != "battle":
        raise ReportError(f"{role} aux_moves keys come together (Battle)")
    integer(values["aux_moves_steps"], f"{role} aux_moves_steps")
    integer(values["aux_moves_masked"], f"{role} aux_moves_masked")
    if _number(values["aux_moves_loss"], f"{role} aux_moves_loss") < 0:
        raise ReportError(f"{role} aux_moves_loss is a cross-entropy and cannot be negative")
    if not 0 <= _number(values["aux_moves_top1"], f"{role} aux_moves_top1") <= 1:
        raise ReportError(f"{role} aux_moves_top1 is a share between 0 and 1")


def _check_uniform_kl_keys(values: dict[str, Any], role: str) -> None:
    """The zero-avoiding keys come together, on the Battle role; the KL is not negative."""
    if not set(UNIFORM_KL_KEYS) & set(values):
        return
    if set(UNIFORM_KL_KEYS) - set(values) or role != "battle":
        raise ReportError(f"{role} uniform_kl keys come together (Battle)")
    for key in UNIFORM_KL_KEYS[1:]:
        integer(values[key], f"{role} {key}")
    if _number(values["uniform_kl"], f"{role} uniform_kl") < 0:
        raise ReportError(f"{role} uniform_kl is a KL divergence and cannot be negative")
    if integer(values["uniform_floor_ppm"], f"{role} uniform_floor_ppm") > 1_000_000:  # noqa: PLR2004 - parts per million
        raise ReportError(f"{role} uniform_floor_ppm is a share, at most 1,000,000")


def _check_aux_opponent_keys(values: dict[str, Any], role: str) -> None:
    """Each opponent head's four keys come together, on the Battle role."""
    for head in AUX_OPPONENT_HEADS:
        keys = {f"aux_{head}_{key}" for key in ("steps", "loss", "top1", "masked")}
        if not keys & set(values):
            continue
        if keys - set(values) or role != "battle":
            raise ReportError(f"{role} aux_{head} keys come together (Battle)")
        integer(values[f"aux_{head}_steps"], f"{role} aux_{head}_steps")
        integer(values[f"aux_{head}_masked"], f"{role} aux_{head}_masked")
        if _number(values[f"aux_{head}_loss"], f"{role} aux_{head}_loss") < 0:
            raise ReportError(f"{role} aux_{head}_loss is a cross-entropy and cannot be negative")
        if not 0 <= _number(values[f"aux_{head}_top1"], f"{role} aux_{head}_top1") <= 1:
            raise ReportError(f"{role} aux_{head}_top1 is a share between 0 and 1")


def _check_threatened_keys(values: dict[str, Any], role: str) -> None:
    if not set(THREATENED_KEYS) & set(values):
        return
    if set(THREATENED_KEYS) - set(values) or role != "battle" or "anchor_kl" not in values:
        raise ReportError(
            f"{role} the Threatened anchor keys come together, with the anchor (Battle)"
        )
    integer(values["anchor_threatened_steps"], f"{role} anchor_threatened_steps")
    integer(values["anchor_threatened_beta_micro"], f"{role} anchor_threatened_beta_micro")
    if _number(values["anchor_kl_threatened"], f"{role} anchor_kl_threatened") < 0:
        raise ReportError(f"{role} anchor_kl_threatened is a KL divergence and cannot be negative")


def _check_behind_keys(values: dict[str, Any], role: str) -> None:
    """The figures of ``ppo.rounds_behind``: all three or none, a mean weight of at most 1."""
    if not set(BEHIND_KEYS) & set(values):
        return
    if set(BEHIND_KEYS) - set(values):
        raise ReportError(f"{role} {', '.join(BEHIND_KEYS)} come together")
    integer(values["rounds_behind"], f"{role} rounds_behind")
    _number(values["behind_kl"], f"{role} behind_kl")
    if not 0 <= _number(values["behind_weight"], f"{role} behind_weight") <= 1:
        raise ReportError(f"{role} behind_weight is a mean of weights from 0 to 1")


def read_train_report(raw: object) -> TrainFacts:
    """``train-report.json`` with closed key sets: both roles, each with exactly the known keys."""
    body = closed(raw, TRAIN_KEYS, "train-report.json")
    roles: dict[str, dict[str, float]] = {}
    stops: dict[str, tuple[int, bool]] = {}
    anchors: dict[str, tuple[float, int]] = {}
    value_heads: dict[str, tuple[float, tuple[tuple[int, float, float], ...]]] = {}
    for role in ROLES:
        values = closed(body[role], TRAIN_ROLE_KEYS, f"train-report.json {role}")
        roles[role] = {m: _number(values[m], f"{role} {m}") for m in METRICS}
        for key in STEPS_KEYS:
            roles[role][key] = integer(values[key], f"{role} {key}")
        if set(KL_STOP_KEYS) & set(values):
            fired = values.get("kl_stopped")
            if set(KL_STOP_KEYS) - set(values) or not isinstance(fired, bool):
                raise ReportError(f"{role} epochs_run and kl_stopped come together, a boolean stop")
            stops[role] = (integer(values["epochs_run"], f"{role} epochs_run", 1), fired)
        if VALUE_WARMUP_KEY in values and values[VALUE_WARMUP_KEY] is not True:
            raise ReportError(f"{role} value_warmup is true when present (ADR-019 section 4)")
        for key, minimum in OPTIONAL_INTEGER_KEYS:
            if key in values:
                integer(values[key], f"{role} {key}", minimum)
        _check_search_keys(values, role)
        _check_imitation_keys(values, role)
        _check_shaping_keys(values, role)
        _check_threatened_keys(values, role)
        _check_aux_moves_keys(values, role)
        _check_uniform_kl_keys(values, role)
        _check_aux_opponent_keys(values, role)
        _check_behind_keys(values, role)
        if set(VALUE_KEYS) & set(values):
            if set(VALUE_KEYS) - set(values):
                raise ReportError(f"{role} explained_variance and value_calibration come together")
            value_heads[role] = (
                _number(values["explained_variance"], f"{role} explained_variance"),
                _calibration(values["value_calibration"], role),
            )
        if set(ANCHOR_KEYS) & set(values):
            if set(ANCHOR_KEYS) - set(values):
                raise ReportError(f"{role} anchor_kl and anchor_beta_micro come together")
            kl = _number(values["anchor_kl"], f"{role} anchor_kl")
            if kl < 0:
                raise ReportError(f"{role} anchor_kl is a KL divergence and cannot be negative")
            anchors[role] = (kl, integer(values["anchor_beta_micro"], f"{role} anchor_beta_micro"))
    return TrainFacts(roles, stops, anchors, value_heads)


def _tallies(
    games: tuple[Any, ...], plan: tuple[PlanEntry, ...]
) -> tuple[Tally, dict[str, Tally], dict[str, int]]:
    counts: dict[str, Counter[str]] = {}
    causes: Counter[str] = Counter()
    for row, entry in zip(games, plan, strict=True):
        kind = "self-play" if entry.opponent == "self" else entry.opponent
        if row.outcome == "skipped":
            continue  # a skipped game has no result: it is in no tally
        tally = counts.setdefault(kind, Counter())
        tally["games"] += 1
        if row.outcome == "forfeit":
            tally["forfeits"] += 1
            causes[NOT_RECORDED if row.forfeit is None else row.forfeit.cause] += 1
            continue
        tally["turns"] += row.turns
        if row.winner is None:
            tally["ties"] += 1
        elif kind == "self-play":
            tally["a" if row.winner == "p1" else "b"] += 1
        else:
            tally["a" if row.winner == entry.policy_seat else "b"] += 1
    made = {k: Tally(**dict(v)) for k, v in counts.items()}
    return made.pop("self-play", Tally()), dict(sorted(made.items())), dict(sorted(causes.items()))


def _sheet_total(games: Sequence[Any]) -> SheetCounts | None:
    found = [g.sheet for g in games if g.sheet is not None]
    return sheet_total(found) if found else None


def state_rows_of(games: Sequence[Any]) -> StateRows | None:
    """The rows' ``feature_state`` summed; None when no row carries one."""
    found = [g.state_rows for g in games if g.state_rows is not None]
    return state_rows_total(found) if found else None


def by_opponent_of(games: Sequence[Any]) -> ByOpponentClass | None:
    """The rows' ``sheet_by_opponent`` summed per class; None when no row carries one."""
    found = [g.sheet_by_opponent for g in games if g.sheet_by_opponent is not None]
    return by_opponent_class(found) if found else None


def _played_generation(
    number: int, path: Path, config: RunConfig, manifest_sha: str, inputs: dict[str, str]
) -> GenerationFacts:
    plan_raw = _json(path / "plan.json")
    try:
        refuse_population(plan_raw)
        refuse_population(_json(path / "generation.json"))
    except InspectError as exc:
        raise ReportError(f"g{number:06d}: {exc}") from exc
    try:
        record: LeagueRunRecord = read_league_run_record(_json(path / "league-run.json"), config)
        check_generation_plan(record, plan_raw, config)
    except LeagueRecordError as exc:
        raise ReportError(f"g{number:06d}: {exc}") from exc
    if record.generation != number:
        raise ReportError(f"g{number:06d}: its league-run.json is another generation's")
    file = read_generation(_json(path / "generation.json"), number)
    plan = read_plan(plan_raw)
    if len(file.games) != len(plan):
        raise ReportError(f"g{number:06d}: generation.json and plan.json differ in games")
    for row, entry in zip(file.games, plan, strict=True):
        if row.seed != entry.seed:
            raise ReportError(f"g{number:06d} game {row.game}: the seed differs between files")
    played = sum(1 for g in file.games if g.outcome == "played")
    skipped = skip_counts(file.games)
    forfeits = len(file.games) - played - sum(skipped)
    counted = (record.reader_capacity_skips, record.refused_choice_skips)
    found = (file.forfeits, record.played, record.forfeits, counted)
    if (*found, record.games) != (forfeits, played, forfeits, skipped, len(file.games)):
        raise ReportError(f"g{number:06d}: the game counts of its files differ")
    if record.episodes != len(file.episode_hashes):
        raise ReportError(f"g{number:06d}: the Episode counts of its files differ")
    self_play, baselines, causes = _tallies(file.games, plan)
    if record.raw.get("forfeit_causes") is not None and dict(record.forfeit_causes) != {
        c: n for c, n in causes.items() if c != NOT_RECORDED
    }:
        raise ReportError(f"g{number:06d}: forfeit_causes are not the causes of the game rows")
    report = path / "train-report.json"
    train = read_train_report(_json(report)) if report.exists() else None
    for name in ("plan.json", "generation.json", "league-run.json", "train-report.json"):
        if (path / name).exists():
            inputs[f"generations/g{number:06d}/{name}"] = sha256_hex((path / name).read_bytes())
    return GenerationFacts(
        number,
        manifest_sha,
        record.pair_policy_id,
        record.games,
        record.played,
        record.forfeits,
        record.episodes,
        file.examples,
        self_play,
        baselines,
        causes,
        train,
        sheet=_sheet_total(file.games),
        sheet_by_opponent=by_opponent_of(file.games),
        state_rows=state_rows_of(file.games),
    )


def _check_class(path: Path, number: int, config: RunConfig) -> None:
    """Every checkpoint record is of the run's class; the pair a run starts from is a public one."""
    warm = frozenset(config.warm_start or ()) if number == 0 else frozenset()
    for role in ROLES:
        data_class = "synthetic" if role in warm else config.data_class
        found = path / "records" / f"{role}.json"
        if not found.exists():
            continue
        try:
            record = read_record(layout.read_json(found))
        except (RecordError, layout.RunDirError, OSError, json.JSONDecodeError) as exc:
            raise ReportError(f"g{number:06d}: records/{role}.json: {exc}") from exc
        if record.data_class != data_class:
            raise ReportError(
                f"g{number:06d}: records/{role}.json is not {data_class}, as the run config says"
            )


def _seat_counts(
    rows: list[dict[str, Any]], match_id: str
) -> tuple[tuple[str, int, int, int], ...]:
    """The candidate's results by the seat it sat in, from the match's game rows."""
    out = []
    for seat in ("p1", "p2"):
        won = tied = lost = 0
        for row in rows:
            if row["match_id"] != match_id or row["candidate_seat"] != seat:
                continue
            outcome = row["outcome"]
            who = outcome["loser"] if outcome["kind"] == "forfeit" else outcome["winner"]
            if outcome["kind"] == "forfeit":
                won += who == "opponent"
                lost += who == "candidate"
            else:
                won += who == "candidate"
                tied += who == "tie"
                lost += who == "opponent"
        out.append((seat, won, tied, lost))
    return tuple(out)


def _progress_facts(
    record: dict[str, Any], move_use: dict[str, Any] | None, dominated: dict[str, Any] | None
) -> ProgressFacts:
    by_id = {s["match_id"]: s for s in summary_of(record)}
    matches = []
    for match in record["matches"]:
        summary = by_id[match["match_id"]]
        pairs = "interval_low_ppm" in summary
        matches.append(
            MatchFacts(
                match["match_id"],
                match["mode"],
                match["opponent"]["kind"],
                match["games"],
                match["wins"],
                match["ties"],
                match["losses"],
                summary["score_ppm"],
                summary["interval_low_ppm" if pairs else "wilson_low_ppm"],
                summary["interval_high_ppm" if pairs else "wilson_high_ppm"],
                match["turns_total"],
                match["turn_cap_ties"],
                tuple((f["side"], f["cause"], f["count"]) for f in match["forfeits"]),
                summary.get("comparison"),
                _seat_counts(record["games"], match["match_id"]),
                "pairs" if pairs else "wilson",
                summary.get("pairs", 0),
                (
                    (summary["diff_mean_ppm"], summary["diff_low_ppm"], summary["diff_high_ppm"])
                    if "diff_mean_ppm" in summary
                    else None
                ),
                match["opponent"]["generation"] if match["opponent"]["kind"] == "anchor" else None,
                (
                    preview_variant(match["candidate_preview"])
                    if match.get("candidate_preview") is not None
                    else None
                ),
                match.get("baseline"),
                (
                    (match["opponent"]["run_id"], match["opponent"]["generation"])
                    if match["opponent"]["kind"] == "run"
                    else None
                ),
                match.get("search"),
                match.get("opponent_search"),
                summary["mode"],
                match_extra(match) is not None,
                match_stem(match),
                summary.get("play_mode_gap"),
                read_sheet_counts(match["sheet"]) if "sheet" in match else None,
                match.get("solve"),
                match.get("opponent_solve"),
                "open" if is_open(match) else "oracle" if is_oracle(match) else "closed",
                match.get("sheet_source"),
            )
        )
    plan = record["plan"]
    return ProgressFacts(
        record["generation"],
        plan["games_per_match"],
        plan["recorded_games_per_match"],
        plan["max_turns"],
        tuple(matches),
        plan.get("anchor_games_per_match"),
        ablation_summary(record),
        move_use,
        record["teams"].get("evaluation_dataset_hash"),
        plan.get("evaluation_key"),
        play_mode_gap(record),
        dominated,
        team_sheets_view(record) if any(is_open(m) for m in record["matches"]) else {},
    )


@dataclass
class MemberTie:
    """What ties a population run's progress records to members (#1335).

    ``manifests`` are the run's verified generation manifests; ``found`` is filled with the
    member each progress generation evaluates.
    """

    manifests: dict[int, dict[str, Any]]
    found: dict[int, str] = field(default_factory=dict)


def _member_of(manifest: dict[str, Any], number: int, checkpoints: dict[str, str]) -> str:
    """The member of a population generation whose frozen pair a progress record names.

    The record names the pair by its checkpoint ids (``progress`` writes no member field), and the
    generation's manifest says which member holds them: exactly one must.
    """
    held = manifest.get("members")
    if not isinstance(held, dict) or not all(isinstance(e, dict) for e in held.values()):
        raise ReportError(f"g{number:06d}: its manifest has no well-formed members")
    found = [m for m, entry in held.items() if entry.get("checkpoints") == checkpoints]
    if not found:
        raise ReportError(f"g{number:06d}: the progress record's pair is no member's frozen pair")
    if len(found) > 1:
        raise ReportError(f"g{number:06d}: several members share this frozen pair")
    return str(found[0])


def read_progress_root(
    root: Path,
    config: RunConfig,
    manifest_shas: dict[int, str],
    inputs: dict[str, str],
    tie: MemberTie | None = None,
) -> dict[int, ProgressFacts]:
    """Every committed generation of a progress root, verified against its manifest and the run.

    For a population run pass ``tie``: each record is also tied to the member whose frozen pair of
    that generation it names, stored in ``tie.found`` (#1335).
    """
    found: dict[int, ProgressFacts] = {}
    for path in sorted(root.iterdir()):
        if path.name.startswith("."):
            continue  # the lock and unfinished partials
        match = _PROGRESS_DIR.fullmatch(path.name)
        if match is None or not path.is_dir():
            raise ReportError(f"{path.name} is not a generation of a progress root")
        number = int(match[1])
        if number not in manifest_shas:
            raise ReportError(f"{path.name}: the run has no such generation")
        try:
            manifest = layout.verify_generation(path, number)
            record = read_progress_record(_json(path / "progress.json"), config)
        except (layout.RunDirError, OSError, json.JSONDecodeError, ProgressRecordError) as exc:
            raise ReportError(f"{path.name}: {exc}") from exc
        if manifest.get("run_id") != config.run_key or record["generation"] != number:
            raise ReportError(f"{path.name}: it belongs to another run or generation")
        if record["generation_manifest_sha256"] != manifest_shas[number]:
            raise ReportError(f"{path.name}: its record is not of the run's committed generation")
        for name in ("progress.json", layout.MANIFEST):
            inputs[f"progress/{path.name}/{name}"] = sha256_hex((path / name).read_bytes())
        if tie is not None:
            tie.found[number] = _member_of(tie.manifests[number], number, record["checkpoints"])
        used, rates = progress_diagnostics(root, number, config, record)  # one pass, both
        if used is not None:
            for file in class_files(config.format_id):
                inputs[f"fixtures/showdown/{config.format_id}/{file.name}"] = sha256_hex(
                    file.read_bytes()
                )
        if rates is not None:
            record_file = config_file(config.format_id)
            inputs[f"config/diagnostics/{config.format_id}/{record_file.name}"] = sha256_hex(
                record_file.read_bytes()
            )
            engine_file = class_files(config.format_id)[1]
            inputs[f"fixtures/showdown/{config.format_id}/{engine_file.name}"] = sha256_hex(
                engine_file.read_bytes()
            )
        found[number] = _progress_facts(record, used, rates)
    return found


def read_metrics(
    run_dir: Path,
    config: RunConfig,
    numbers: list[int],
    inputs: dict[str, str],
    *,
    population: bool = False,
) -> dict[int, dict[str, Any]]:
    """The run-metrics record of each generation that has one; none is estimated for the rest.

    The directory may be absent (a run from before the records) or lack a generation (a crash
    between its commit and the write). A file for a generation the run does not hold, a file that
    is not named like a record or one that breaks the contract is refused.
    """
    base = run_dir / METRICS_DIR
    if not base.exists():
        return {}
    if base.is_symlink() or not base.is_dir():
        raise ReportError(f"{METRICS_DIR} is not a directory of the run")
    found: dict[int, dict[str, Any]] = {}
    for path in sorted(base.iterdir()):
        if path.name.startswith("."):
            continue  # a write that was interrupted
        if population and path.name == "members" and path.is_dir() and not path.is_symlink():
            continue  # a population run's per-member counts (report.population reads them)
        match = _METRICS_FILE.fullmatch(path.name)
        if match is None or not path.is_file() or path.is_symlink():
            raise ReportError(f"{METRICS_DIR}/{path.name} is not a metrics file of this run")
        number = int(match[1])
        if number not in numbers:
            raise ReportError(f"{METRICS_DIR}/{path.name}: the run has no such generation")
        try:
            found[number] = read_run_metrics(_json(path), config, number)
        except MetricsError as exc:
            raise ReportError(f"{METRICS_DIR}/{path.name}: {exc}") from exc
        inputs[f"{METRICS_DIR}/{path.name}"] = sha256_hex(
            metrics_path(run_dir, number).read_bytes()
        )
    return found


def read_report_model(
    run_dir: Path, progress_dir: Path | None, *, allow_pruned: bool = False
) -> ReportModel:
    """Read ``run_dir`` (and ``progress_dir`` if given) read-only; refuse anything inconsistent.

    ``allow_pruned`` (``report --allow-pruned``) lets a generation older than the newest lack its
    bulk files (``layout.prunable``). A run rebuilt without its games may lack those that the list
    beside it names; the report reads none of them. Every other file is verified.

    A population run (ADR-021) is read by ``report.population``: the ladder view. A progress root
    (``progress`` on the ladder top or a named member) is accepted for it when each generation's
    record names exactly one member's frozen pair of that generation (#1335).
    """
    if progress_dir is not None and not progress_dir.is_dir():
        raise ReportError("the progress directory does not exist")
    config = read_run_dir_config(run_dir, allow_population=True)
    if config.data_class == "synthetic":
        refuse_non_public(config)  # its lineage may still be named a private one
    population = isinstance(config.raw.get("population"), dict)
    inputs: dict[str, str] = {layout.CONFIG: sha256_hex((run_dir / layout.CONFIG).read_bytes())}
    generations = []
    shas: dict[int, str] = {}
    tie = MemberTie({}) if population else None
    numbers = generation_numbers(run_dir)
    for number in numbers:
        path = layout.generation_dir(run_dir, number)
        try:
            verified = layout.verify_without_games(
                run_dir, number, allow_pruned=allow_pruned and number < numbers[-1]
            )
        except (layout.RunDirError, OSError, json.JSONDecodeError) as exc:
            raise ReportError(str(exc)) from exc
        if tie is not None:
            tie.manifests[number] = verified
        if not population:
            _check_class(path, number, config)
        shas[number] = sha256_hex((path / layout.MANIFEST).read_bytes())
        inputs[f"generations/g{number:06d}/{layout.MANIFEST}"] = shas[number]
        if number == 0:
            generations.append(
                GenerationFacts(
                    0, shas[0], None, None, None, None, None, None, None, {}, None, None
                )
            )
        elif not population:
            generations.append(_played_generation(number, path, config, shas[number], inputs))
    facts = None
    if population:
        from areneon_ml.report.population import read_population_model  # noqa: PLC0415

        built, facts = read_population_model(run_dir, config, numbers, shas, inputs)
        generations = list(built)
    metrics = read_metrics(run_dir, config, sorted(shas), inputs, population=population)
    environment_changes = _environment_changes(run_dir, numbers, inputs)
    progress = (
        {} if progress_dir is None else read_progress_root(progress_dir, config, shas, inputs, tie)
    )
    halted, log_warning = _on_showdown(run_dir, inputs)
    return ReportModel(
        config.run_key,
        config.lineage_id,
        config.format_id,
        config.hash,
        tuple(replace(g, metrics=metrics.get(g.number)) for g in generations),
        progress,
        progress_dir is not None,
        dict(sorted(inputs.items())),
        family=family_label(config),
        population=facts,
        inference_max_batch=config.generation.inference_max_batch,
        inference_device=config.generation.inference_device,
        progress_members=tie.found if tie is not None else {},
        on_showdown=halted,
        event_log_warning=log_warning,
        environment_changes=environment_changes,
        data_class=config.data_class,
    )


def _environment_changes(
    run_dir: Path, numbers: list[int], inputs: dict[str, str]
) -> dict[int, EnvironmentChange]:
    """The generations that were the first in another inference environment."""
    found = {}
    for number in numbers:
        path = layout.generation_dir(run_dir, number)
        try:
            change = read_change(path)
        except ValueError as exc:
            raise ReportError(f"generation {number}: {exc}") from exc
        if change is not None:
            data = (path / ENVIRONMENT_CHANGE).read_bytes()
            inputs[f"generations/g{number:06d}/{ENVIRONMENT_CHANGE}"] = sha256_hex(data)
            found[number] = change
    return found


def _on_showdown(run_dir: Path, inputs: dict[str, str]) -> tuple[OnShowdown | None, str | None]:
    """Since when and why the run plays on Showdown, and what is wrong with its event log."""
    path = run_dir / EVENT_LOG
    if path.exists():
        inputs[EVENT_LOG] = sha256_hex(path.read_bytes())
    try:
        known = known_events(run_dir)
    except ValueError as exc:
        raise ReportError(f"{EVENT_LOG}: {exc}") from exc
    return on_showdown(known.events), known.warning
