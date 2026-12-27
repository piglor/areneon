"""One generation's progress evaluation, and the progress root (ADR-017 sections 2 and 3).

``progress_generation`` reads a committed generation of a run directory (read-only: the run's own
lock is never taken, because only committed generations are read), has the simulator side play the
frozen pair against the scripted baselines on the validation teams, and commits the result into the
progress root ``<run-dir>.progress/`` as ``g<NNNNNN>/``: ``progress.json`` (a
ProgressEvaluationRecord), ``games/<match>-<k>.json`` (ProgressGameRecords) and ``manifest.json``
(SHA-256 of every other file), written last. The directory is built in ``.g<NNNNNN>.partial``,
fsynced, and made real by one ``os.replace``. A committed directory is verified and never rewritten;
a failed evaluation commits nothing and removes its partial directory.

This is a progress view, never the sealed Training gate: nothing here is read back by the loop.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

from areneon_contracts.contracts import jcs, sha256_hex

from areneon_ml.checkpoint.provenance import ProvenanceGraph
from areneon_ml.checkpoint.record import CheckpointRecord, read_record
from areneon_ml.learner.config import RunConfig, read_run_config
from areneon_ml.loop import layout
from areneon_ml.loop.driver import provenance_inputs
from areneon_ml.loop.ladder_write import json_hash
from areneon_ml.loop.play import NodePlayer, PlayError
from areneon_ml.loop.records import features_hash, policy_id
from areneon_ml.loop.sheet_counts import read_sheet_counts
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.options import sheet_set
from areneon_ml.progress import evaluation_key as ekey
from areneon_ml.progress.ablation import ablation_summary, expected_ablation_matches
from areneon_ml.progress.eval_dataset import EvalDataset, EvalDatasetError, validation_teams
from areneon_ml.progress.gap import SAME_MODE_NOTE, play_mode_gap
from areneon_ml.progress.modes import ExtraMode, match_extra, match_stem, mode_label
from areneon_ml.progress.records import (
    CONTROL_LABEL,
    DAMAGE_AWARE_LABEL,
    ORACLE_NOTICE,
    RANDOM_PREVIEW_POLICY,
    SCHEMA_V2,
    SEARCH_EVIDENCE_NOTE,
    SEARCH_LABEL,
    SEARCH_PREFIX,
    SEARCH_PRIOR_LABEL,
    SOLVE_CONTROL_LABEL,
    SOLVE_EVIDENCE_NOTE,
    SOLVE_LABEL,
    SOLVE_LATENCY_INVALID,
    SOLVE_PREFIX,
    SOLVE_PRIOR_LABEL,
    ProgressRecordError,
    check_game_baseline,
    check_game_search,
    check_game_solve,
    game_manifest,
    is_damage_aware,
    is_open,
    is_oracle,
    is_v2,
    read_game_record,
    read_progress_record,
    record_hash,
    solve_latency_invalid,
)
from areneon_ml.progress.seeds import check_not_training_seeds
from areneon_ml.progress.stats import (
    CONDITIONAL_LABEL,
    PAIR_INTERVAL_LABEL,
    PPM,
    bootstrap_stream_key,
    match_pair_scores,
    pair_interval,
    wilson,
)
from areneon_ml.progress.team_sheets import (
    OPEN_LABEL,
    TeamSheetsError,
    check_team_sheets,
    closed_view,
    team_sheets_view,
)

PROGRESS = "progress.json"
GAMES = "games"
SCRIPT = "packages/team-dataset/scripts/progress.ts"
#: Games per baseline match (even: every pair is played from both seats, ADR-017 erratum E2).
DEFAULT_GAMES = 100
DEFAULT_RECORD_GAMES = 8
#: Games per anchor match (even): each of this many / 2 validation pairs from both seats.
DEFAULT_ANCHOR_GAMES = 200
MIN_GAMES = 2
#: ``--all`` evaluates the committed generations whose number is a multiple of this, 0 included.
SCHEDULE_EVERY = 5
#: The working budget for one damage-aware match, in minutes (ADR-018 section 6).
DEFAULT_DAMAGE_AWARE_BUDGET_MINUTES = 30
#: The baseline's policy id (the TS side derives it from ``damageAwarePolicyId("v1")``).
DAMAGE_AWARE_POLICY = "damage-aware@v1"
#: The versions of the baseline an evaluation can play (#1183); v1 is the default and keeps every
#: record's bytes.
DAMAGE_AWARE_VERSIONS = ("v1", "v3", "v4", "v5", "v6", "v7")
#: The damage-aware baseline's match ids.
DAMAGE_AWARE_MATCHES = ("damage-aware-argmax", "damage-aware-sample")


def damage_aware_policy(version: str) -> str:
    """The policy id of the baseline version (the TS side: ``damageAwarePolicyId(version)``)."""
    if version not in DAMAGE_AWARE_VERSIONS:
        raise ProgressError(
            f"--damage-aware-version must be one of {', '.join(DAMAGE_AWARE_VERSIONS)}"
        )
    return f"damage-aware@{version}"


def damage_aware_matches(version: str) -> tuple[str, str]:
    """The match ids of a version: v1's are the original ones, v3's carry the version, so they
    cannot collide (TS ``damageAwareMatchPrefix``)."""
    prefix = "damage-aware" if version == "v1" else f"damage-aware-{version}"
    return (f"{prefix}-argmax", f"{prefix}-sample")


#: Says what a ``previous-*`` row is: the pair's own lineage, so it can cycle (ADR-017 section 2).
SEEN_LABEL = "seen, same-lineage comparison: it can cycle"
#: Says what a ``run-*`` row is: another run's frozen pair (not held-out evidence, not a gate).
CROSS_RUN_LABEL = "cross-run comparison"
#: Games per cross-run match (even): each of this many / 2 validation pairs from both seats.
DEFAULT_RUN_GAMES = 200


#: What the sheet counts of a match say, printed beside them.
SHEET_NOTE = (
    "opponent sheet blocks of the candidate seat; "
    "a refused share above 1% invalidates the experiment"
)


#: The marker of a candidate match whose refused share is above 1% (ADR-025 erratum E4 point 5).
INVALID_SHEET = "INVALID: refused share above 1% of the opponent sheet blocks"


def sheet_status(record: dict[str, Any]) -> dict[str, Any]:
    """The matches of a record whose sheet counts break E4's 1% rule; empty without sheet counts.

    A command that evaluates a sheet pair prints this and a warning on stderr: an invalid match
    invalidates the experiment (the files are kept; discarding the result is the experiment's)."""
    counted = [m for m in record["matches"] if "sheet" in m]
    if not counted:
        return {}
    bad = [m["match_id"] for m in counted if not read_sheet_counts(m["sheet"]).valid]
    return {"sheet_status": {"valid": not bad, "invalid_matches": bad}}


def solve_status(record: dict[str, Any]) -> dict[str, Any]:
    """The solver matches of a record that lost a candidate-seat game to the latency budget;
    empty without solver matches. Shown and warned, never a stop: the files are kept."""
    counted = [m for m in record["matches"] if "solve" in m]
    if not counted:
        return {}
    bad = [m["match_id"] for m in counted if solve_latency_invalid(m)]
    return {"solve_status": {"valid": not bad, "invalid_matches": bad}}


class ProgressError(ValueError):
    """The progress evaluation cannot be made or its files disagree: refused, nothing committed."""


@dataclass(frozen=True)
class PreviousPair:
    """The previous generation's frozen pair, the opponent of the ``previous-*`` matches."""

    preview: str
    battle: str
    policy_id_sample: str
    policy_id_argmax: str


@dataclass(frozen=True)
class AnchorPair:
    """A fixed earlier generation's frozen pair, the opponent of its ``anchor-g<N>-*`` matches."""

    generation: int
    preview: str
    battle: str
    policy_id_sample: str
    policy_id_argmax: str


@dataclass(frozen=True)
class VersusSpec:
    """Another run's committed generation to play against (named by its run directory)."""

    run_dir: Path
    generation: int
    games: int
    #: The other run's encoder version (from its own config): its worker is checked against it.
    encoder_version: str
    #: The other run's engine-data table when its checkpoints were made for another one than the
    #: evaluated run's (#1306); None: the evaluated run's table, and no argument is passed.
    engine_data: Path | None = None
    #: The other run's population member (``m<k>``, ADR-021): None takes the generation's ladder
    #: top. Refused for a single-lineage run.
    member: str | None = None


@dataclass(frozen=True)
class RunPair:
    """Another run's frozen pair, verified, the opponent of the ``run-*`` matches."""

    run_id: str
    run_config_hash: str
    generation: int
    preview: str
    battle: str
    policy_id_sample: str
    policy_id_argmax: str
    run_dir: Path
    team_set: Path
    encoder_version: str
    games: int
    #: The other run's candidate-features hash (None: its pair reads none), for its policy ids.
    features: str | None = None
    #: The other run's own engine-data table (None: the evaluated run's).
    engine_data: Path | None = None
    #: The population member (``m<k>``) of the other run whose pair this is (None: a single run).
    member: str | None = None


@dataclass(frozen=True)
class PlayMode:
    """An extra play mode (ADR-023 section 1, #1044) with the policy ids it is played under: the
    candidate's, and the other run's pair's when a head-to-head is played (both sides sample at the
    same temperature and threshold)."""

    mode: ExtraMode
    policy_id: str
    versus_policy_id: str | None = None


@dataclass(frozen=True)
class AblationSpec:
    """The Preview ablation (#940): this generation's Battle network with its own
    learned Preview, a uniformly random Preview and an earlier generation's Preview."""

    generation: int
    preview: str
    policy_id_argmax: str
    random_policy_id: str


@dataclass(frozen=True)
class ProgressRequest:
    """What the simulator side needs to play one generation's progress evaluation."""

    generation: int
    preview: str
    battle: str
    policy_id_sample: str
    policy_id_argmax: str
    manifest_sha256: str
    team_set: Path
    games: int
    record_games: int
    out_dir: Path
    #: None at generation 0, which has no previous generation (no ``previous-*`` matches then).
    previous: PreviousPair | None = None
    #: Fixed earlier generations to play (each earlier than ``generation``), both seats per pair.
    anchors: tuple[AnchorPair, ...] = ()
    #: Games in each anchor match (even); 0 with no anchors.
    anchor_games: int = 0
    #: The Preview ablation, played instead of the usual matches (no previous, no anchors).
    ablation: AblationSpec | None = None
    #: The most wall-clock milliseconds one damage-aware match may take; None plays no damage-aware
    #: match (ADR-018 slice 4: opt-in, and a match over the budget fails the evaluation).
    damage_aware_budget_ms: int | None = None
    #: Which baseline record plays in those matches (``v1`` or ``v3``, #1183).
    damage_aware_version: str = "v1"
    #: Another run's frozen pair, played as ``run-sample`` and ``run-argmax``.
    versus: RunPair | None = None
    #: Another verified dataset whose validation split supplies the teams (ADR-020 E-17.1).
    eval_dataset: EvalDataset | None = None
    #: Replaces the run key in ``progress-pairing/1`` and ``progress-seed/1`` (#1177).
    evaluation_key: str | None = None
    #: The decision-time search as the candidate (ADR-026): the pair in this one play mode
    #: (``argmax`` or ``sample``) with the committed ``rerank-1`` config, against the baselines and
    #: the control ``self-no-search``; its matches are ``search-<opponent>-<mode>``.
    search_mode: str | None = None
    #: The Team Preview solver as the candidate (ADR-029 section 8): the pair in this one play mode
    #: (``argmax`` or ``sample``) with the committed solver config, against the baselines and the
    #: control ``self-no-solve``; its matches are ``psolve-<opponent>-<mode>``.
    preview_solve_mode: str | None = None
    #: Extra play modes (#1044): samples at a declared temperature and/or threshold, played against
    #: the baselines and the other run's pair beside argmax and sample; empty plays today's matches.
    extra_modes: tuple[PlayMode, ...] = ()
    #: Also play the open twin (``open-<match id>``) of every baseline and cross-run match in the
    #: engine's open-sheet format (ADR-027 section 5a, ADR-017 erratum E4).
    team_sheets_open: bool = False
    #: One of the ordinary matches, played alone; None plays them all.
    only_match: str | None = None


class ProgressPlayer(Protocol):
    def progress(self, request: ProgressRequest) -> dict[str, Any]: ...


class NodeProgressPlayer(NodePlayer):
    """Runs ``packages/team-dataset/scripts/progress.ts`` as a child process."""

    def progress(self, request: ProgressRequest) -> dict[str, Any]:
        previous = request.previous
        more = (
            ()
            if previous is None
            else (
                *("--previous-preview", previous.preview),
                *("--previous-battle", previous.battle),
                *("--previous-policy-id-sample", previous.policy_id_sample),
                *("--previous-policy-id-argmax", previous.policy_id_argmax),
            )
        )
        anchors = tuple(
            arg
            for a in request.anchors
            for arg in (
                "--anchor",
                f"{a.generation},{a.preview},{a.battle},{a.policy_id_sample},{a.policy_id_argmax}",
            )
        ) + (("--anchor-games", str(request.anchor_games)) if request.anchors else ())
        ablation = (
            ()
            if request.ablation is None
            else (
                "--ablation-preview",
                f"{request.ablation.generation},{request.ablation.preview},"
                f"{request.ablation.policy_id_argmax}",
                *("--ablation-random-policy-id", request.ablation.random_policy_id),
            )
        )
        damage = (
            ()
            if request.damage_aware_budget_ms is None
            else (
                "--damage-aware-budget-ms",
                str(request.damage_aware_budget_ms),
                # v1 passes nothing, so a v1 evaluation runs the command it always did.
                *(
                    ()
                    if request.damage_aware_version == "v1"
                    else ("--damage-aware-version", request.damage_aware_version)
                ),
            )
        )
        versus = request.versus
        cross = (
            ()
            if versus is None
            else (
                "--versus",
                f"{versus.run_id},{versus.run_config_hash},{versus.generation},{versus.preview},"
                f"{versus.battle},{versus.policy_id_sample},{versus.policy_id_argmax}",
                *("--versus-dir", str(versus.run_dir)),
                *("--versus-encoder-version", versus.encoder_version),
                *(
                    ()
                    if versus.engine_data is None
                    else ("--versus-engine-data", str(versus.engine_data))
                ),
                *("--versus-team-set", str(versus.team_set)),
                *("--run-games", str(versus.games)),
                *(() if versus.member is None else ("--versus-member", versus.member)),
            )
        )
        out = self._run(
            SCRIPT,
            *("--config", str(self.config_path)),
            *("--generation", str(request.generation)),
            *("--preview", request.preview),
            *("--battle", request.battle),
            *("--policy-id-sample", request.policy_id_sample),
            *("--policy-id-argmax", request.policy_id_argmax),
            *("--generation-manifest-sha256", request.manifest_sha256),
            *("--team-set", str(request.team_set)),
            *("--run-dir", str(self.run_dir)),
            *("--engine-data", str(self.engine_data)),
            *("--encoder-version", self.encoder_version),
            *("--worker-python", self.worker_python),
            *("--games", str(request.games)),
            *("--record-games", str(request.record_games)),
            *("--out", str(request.out_dir)),
            *more,
            *anchors,
            *ablation,
            *damage,
            *cross,
            *(() if request.eval_dataset is None else request.eval_dataset.node_args()),
            *ekey.node_args(request.evaluation_key),
            *(("--team-sheets", "open") if request.team_sheets_open else ()),
            *(() if request.only_match is None else ("--only-match", request.only_match)),
            *(() if request.search_mode is None else ("--search-mode", request.search_mode)),
            *(
                ()
                if request.preview_solve_mode is None
                else ("--preview-solve", request.preview_solve_mode)
            ),
            *(
                arg
                for extra in request.extra_modes
                for arg in (
                    "--extra-mode",
                    ",".join(
                        (
                            extra.mode.name,
                            extra.policy_id,
                            *(() if extra.versus_policy_id is None else (extra.versus_policy_id,)),
                        )
                    ),
                )
            ),
        )
        try:
            found = json.loads(out)
        except json.JSONDecodeError as exc:
            raise PlayError(f"{SCRIPT} did not print a JSON line") from exc
        if not isinstance(found, dict):
            raise PlayError(f"{SCRIPT} did not print an object")
        return found


def progress_root(run_dir: Path, progress_dir: Path | None) -> Path:
    """The progress root: ``--progress-dir``, else ``<run-dir>.progress``; never inside the run."""
    run = run_dir.resolve()
    root = (
        progress_dir if progress_dir is not None else run.with_name(run.name + ".progress")
    ).resolve()
    if root == run or run in root.parents:
        raise ProgressError("the progress root must not be inside the run directory")
    if root in run.parents:
        raise ProgressError("the progress root must not contain the run directory")
    return root


def progress_dir_of(root: Path, generation: int) -> Path:
    return root / layout.generation_name(generation)


def _partial(root: Path, generation: int) -> Path:
    return root / f".{layout.generation_name(generation)}.partial"


@contextmanager
def progress_lock(root: Path) -> Iterator[None]:
    """Hold ``<root>/.lock``: two progress commands never run on one root at once."""
    created = not root.exists()
    root.mkdir(parents=True, exist_ok=True)
    if created:
        layout.sync_dir(root)
        layout.sync_dir(root.parent)
    with (root / ".lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ProgressError(f"another progress command holds {root / '.lock'}") from exc
        yield


def max_pairs(config: RunConfig, eval_dataset: EvalDataset | None = None) -> int:
    """The most disjoint validation pairs the dataset can give: half its validation teams.

    The dataset is the evaluation dataset when one is given, else the run's own. Read from the
    dataset's manifest before anything starts. It is an upper bound (the Node side also drops
    teams with an excluded ability and refuses exactly), so a refusal here is certain.
    """
    directory = eval_dataset.path if eval_dataset else Path(config.raw["team_dataset"]["path"])
    try:
        return validation_teams(directory) // 2
    except EvalDatasetError as exc:
        raise ProgressError(str(exc)) from exc


def refuse_shaped_value(config: RunConfig, consumer: str) -> None:
    """A pair from a run with ``ppo.shaping`` has a value head that estimates the shaped return
    (the score minus Phi), not the score: the consumers that read it as a score refuse it (ADR-010
    erratum A11.1)."""
    if config.ppo.shaping is not None:
        raise ProgressError(
            f"{consumer} reads the value head as a score: the run config names ppo.shaping"
        )


def refuse_shaped_pair(
    config: RunConfig, search_mode: str | None, preview_solve: str | None
) -> None:
    """The search candidate and the Team Preview solver read the value head as a score."""
    if search_mode is not None:
        refuse_shaped_value(config, "the search candidate")
    if preview_solve is not None:
        refuse_shaped_value(config, "the Team Preview solver")


def _read_config(run_dir: Path) -> RunConfig:
    stored = layout.read_json(run_dir / layout.CONFIG)
    config = read_run_config(stored)
    return config


@dataclass(frozen=True)
class _Source:
    """What a committed generation says: its manifest and hash, the frozen pair's ids."""

    generation: int
    manifest: dict[str, Any]
    manifest_sha256: str
    preview: str
    battle: str
    team_set: Path
    version_manifest: dict[str, Any]
    #: ``private`` when either checkpoint record has private ancestry (only with ``allow_private``).
    data_class: str = "synthetic"
    #: The population member whose pair this is (``m<k>``); None for a single-lineage run.
    member: str | None = None


def _source(  # noqa: PLR0913
    run_dir: Path,
    config: RunConfig,
    generation: int,
    *,
    allow_private: bool = False,
    needs_dataset: bool = True,
    member: str | None = None,
    allow_pruned: bool = False,
) -> _Source:
    """Verify the committed generation and its records; refuse a non-synthetic run.

    ``allow_pruned`` is for an OPPONENT's generation only (a previous, anchor or ablation pair,
    under ``--allow-pruned``): it may then lack its bulk files (``layout.prunable``); the
    evaluated generation and the newest are always verified whole.

    The private test (ADR-015 erratum E1) reads a pair with ``allow_private`` and, for a source
    other than the public dataset, ``needs_dataset=False``; it learns the pair's class from
    ``data_class`` and decides where that class may be tested.
    """
    if needs_dataset and not config.team_dataset:
        raise ProgressError(
            "the run config names no team dataset: the interim pool has no validation split"
        )
    newest = layout.latest_complete(run_dir)
    if newest is None or not 0 <= generation <= newest.generation:
        raise ProgressError(f"generation {generation} is not committed in {run_dir}")
    path = layout.generation_dir(run_dir, generation)
    facts = (
        newest.manifest
        if newest.generation == generation
        else layout.verify_generation(path, generation, allow_pruned=allow_pruned)
    )
    if facts.get("run_config_hash") != config.hash:
        raise ProgressError("the generation was committed under another run config")
    records = path / "records"
    if "members" in facts:
        # A population run (ADR-021): the pair is one member's, by default the ladder top.
        member = member or ladder_top(path, facts, generation)
        entry = facts["members"].get(member)
        if not isinstance(entry, dict):
            raise ProgressError(f"generation {generation} has no member {member}")
        checkpoints = entry.get("checkpoints")
        records = path / "members" / member / "records"
    elif member is not None:
        raise ProgressError("--member names a member of a population run: this run has none")
    else:
        checkpoints = facts.get("checkpoints")
    if not isinstance(checkpoints, dict) or set(checkpoints) != {"preview", "battle"}:
        raise ProgressError("the generation's manifest names no frozen pair")
    version_manifest: dict[str, Any] = {}
    data_class = "synthetic"
    for role in ("preview", "battle"):
        record = read_record(layout.read_json(records / f"{role}.json"))
        version_manifest = record.manifest
        if record.data_class != "synthetic":
            if not allow_private:
                raise ProgressError(
                    "a progress evaluation runs on synthetic, public-lineage runs only"
                )
            data_class = "private"
        if record.checkpoint_id != checkpoints[role] or record.role != role:
            raise ProgressError(f"records/{role}.json names another checkpoint than the manifest")
    team_set = newest.path / "team-set.json"
    return _Source(
        generation,
        facts,
        sha256_hex((path / layout.MANIFEST).read_bytes()),
        checkpoints["preview"],
        checkpoints["battle"],
        team_set,
        version_manifest,
        data_class,
        member,
    )


def _own_source(
    run_dir: Path,
    config: RunConfig,
    generation: int,
    *,
    member: str | None = None,
    allow_pruned: bool = False,
) -> _Source:
    """A generation of the evaluated run itself, which may be a run with real teams."""
    return _source(
        run_dir,
        config,
        generation,
        allow_private=config.data_class == "private",
        member=member,
        allow_pruned=allow_pruned,
    )


def ladder_top(path: Path, facts: dict[str, Any], generation: int) -> str:
    """The member with the highest committed strength in the generation's ``ladder.json``.

    Ties go to the lower member index (ADR-021 section 10). The strength is the one the ladder
    fitted for the member's slot in this generation's games; the pair evaluated is the member's
    pair frozen at the end of the generation. Generation 0 has no ladder (only the anchors'
    calibration): name a member there.
    """
    if generation == 0:
        raise ProgressError("generation 0 has no ladder: name the member with --member")
    raw = layout.read_json(path / "ladder.json")
    if facts.get("ladder_hash") != json_hash(raw):
        raise ProgressError(f"generation {generation}: ladder.json differs from its manifest")
    members = raw.get("members")
    if not isinstance(members, list) or not members:
        raise ProgressError(f"generation {generation}: ladder.json lists no members")
    best = min(members, key=lambda m: (-m["strength"]["strength"], int(m["member"][1:])))
    return str(best["member"])


MEMBER_LABEL = (
    "selected by the strength the generation's games gave; the pair evaluated is the member's "
    "pair frozen at the end of the generation"
)


def _member_part(member: str | None) -> dict[str, Any]:
    """The printed member of a population run (a single lineage's result has no such keys)."""
    return {} if member is None else {"member": member, "member_label": MEMBER_LABEL}


def _recorded_member(run_dir: Path, generation: int, checkpoints: dict[str, str]) -> str | None:
    """The member of a population run whose frozen pair a committed record names (else None)."""
    manifest = layout.read_json(layout.generation_dir(run_dir, generation) / layout.MANIFEST)
    held = manifest.get("members") if isinstance(manifest, dict) else None
    if held is None:
        return None
    found = [m for m, entry in held.items() if entry.get("checkpoints") == checkpoints]
    if len(found) != 1:
        raise ProgressError("the record's pair is not exactly one member's frozen pair")
    return str(found[0])


def _check_previous(record: dict[str, Any], previous: PreviousPair | None, *, legacy: bool) -> None:
    """The ``previous-*`` matches are exactly the previous generation's frozen pair in both modes.

    They are opt-in (ADR-017 E2). ``previous`` is None when none were asked for (always at
    generation 0): the record then holds none. Otherwise there are two (sample and argmax),
    naming the checkpoints of the generation before; ``legacy`` is a committed record, which may
    hold none (committed without them), but never a wrong or half set.
    """
    found = {m["match_id"]: m for m in record["matches"] if m["opponent"]["kind"] == "previous"}
    if previous is None:
        if found:
            raise ProgressError("this evaluation asks for no previous-generation matches")
        return
    if not found and legacy:
        return
    if set(found) != {"previous-argmax", "previous-sample"}:
        raise ProgressError("previous-generation matches are previous-sample and previous-argmax")
    ids = {"sample": previous.policy_id_sample, "argmax": previous.policy_id_argmax}
    for match in found.values():
        opponent = match["opponent"]
        if (
            match["match_id"] != f"previous-{match['mode']}"
            or opponent["checkpoints"] != {"preview": previous.preview, "battle": previous.battle}
            or opponent["policy_id"] != ids[match["mode"]]
        ):
            raise ProgressError(
                f"{match['match_id']}: the opponent is not the previous generation's frozen pair"
            )


def _is_search(record: dict[str, Any]) -> bool:
    """Whether the record is a search record: the search candidate's matches, alone."""
    return any("search" in m for m in record["matches"])


def _is_solve(record: dict[str, Any]) -> bool:
    """Whether the record is a solver record: the Team Preview solver candidate's matches, alone."""
    return any("solve" in m for m in record["matches"])


def _bare(match: dict[str, Any]) -> str:
    """The match id without a candidate prefix (``search-`` or ``psolve-``)."""
    name: str = match["match_id"]
    if "search" in match:
        return name.removeprefix(SEARCH_PREFIX)
    return name.removeprefix(SOLVE_PREFIX) if "solve" in match else name


def _modes(record: dict[str, Any]) -> set[str]:
    """The modes a record's matches are played in: the one search or solver mode, else both."""
    if _is_search(record) or _is_solve(record):
        return {m["mode"] for m in record["matches"]}
    return {"argmax", "sample"}


def _check_solve(record: dict[str, Any], asked: str | None, *, legacy: bool) -> None:
    """A solver record (ADR-029 section 8) holds the Team Preview solver candidate's matches alone,
    in the one mode asked for, with the control ``psolve-self-no-solve-<mode>`` (the policy ids and
    the control's pair are tied to the run by the record reader).

    ``asked`` is the mode, or None for no solver; ``legacy`` is a committed record (any one mode).
    """
    solved = _is_solve(record)
    if asked is None and not legacy:
        if solved:
            raise ProgressError("this evaluation asks for no Team Preview solver")
        return
    if not solved:
        if asked is not None:
            raise ProgressError("the record holds no solver matches")
        return
    modes = {m["mode"] for m in record["matches"]}
    if len(modes) != 1 or (asked is not None and modes != {asked}):
        raise ProgressError("a solver record plays the one mode asked for")
    mode = next(iter(modes))
    controls = [
        m["match_id"] for m in record["matches"] if m["opponent"]["kind"] == "self-no-solve"
    ]
    if controls != [f"{SOLVE_PREFIX}self-no-solve-{mode}"]:
        raise ProgressError(f"a solver record holds the control match psolve-self-no-solve-{mode}")


def _check_search(record: dict[str, Any], asked: str | None, *, legacy: bool) -> None:
    """A search record (ADR-026 slice P) holds the search candidate's matches alone, in the one
    mode asked for, with the control ``search-self-no-search-<mode>`` (the policy ids and the
    control's pair are tied to the run by the record reader).

    ``asked`` is the mode, or None for no search; ``legacy`` is a committed record (any one mode).
    """
    searched = _is_search(record)
    if asked is None and not legacy:
        if searched:
            raise ProgressError("this evaluation asks for no search")
        return
    if not searched:
        if asked is not None:
            raise ProgressError("the record holds no search matches")
        return
    modes = {m["mode"] for m in record["matches"]}
    if len(modes) != 1 or (asked is not None and modes != {asked}):
        raise ProgressError("a search record plays the one mode asked for")
    mode = next(iter(modes))
    controls = [
        m["match_id"] for m in record["matches"] if m["opponent"]["kind"] == "self-no-search"
    ]
    if controls != [f"{SEARCH_PREFIX}self-no-search-{mode}"]:
        raise ProgressError(f"a search record holds the control match search-self-no-search-{mode}")


def _check_damage_aware(record: dict[str, Any], asked: str | None, *, legacy: bool) -> None:
    """The damage-aware matches are exactly the two asked for (a fresh evaluation), each naming the
    asked version's policy id (``damage-aware@v1`` or ``@v3``), and share one identity hash (the
    reader checks it).

    ``asked`` is the version, or None for none. ``legacy`` is a committed record, which may hold
    none (committed without them) or one version's two matches, never a wrong or half set.
    """
    found = {
        _bare(m): m
        for m in record["matches"]
        if m["opponent"]["kind"] == "baseline"
        and is_damage_aware(m["opponent"]["policy_id"])
        and match_extra(m) is None
    }
    if asked is None and not legacy:
        if found:
            raise ProgressError("this evaluation asks for no damage-aware matches")
        return
    if not found and legacy:
        return
    version = asked
    if version is None:
        ids = {m["opponent"]["policy_id"] for m in found.values()}
        version = next((v for v in DAMAGE_AWARE_VERSIONS if {damage_aware_policy(v)} == ids), None)
        if version is None:
            raise ProgressError("damage-aware matches of a record name one known baseline version")
    policy = damage_aware_policy(version)
    modes = _modes(record)
    wanted = [w for w in damage_aware_matches(version) if w.rsplit("-", 1)[1] in modes]
    if set(found) != set(wanted):
        raise ProgressError(f"damage-aware matches are {' and '.join(wanted)}")
    for match in found.values():
        if _bare(match) != f"{wanted[0].rsplit('-', 1)[0]}-{match['mode']}" or match[
            "opponent"
        ] != {"kind": "baseline", "policy_id": policy}:
            raise ProgressError(f"{match['match_id']}: the opponent is not {policy}")


def _damage_aware_status(record: dict[str, Any]) -> str:
    """Says what the record holds of the damage-aware matches, in words for the operator."""
    if any(m.get("baseline") is not None for m in record["matches"]):
        return "played"
    return (
        "none: damage-aware matches are opt-in (--damage-aware); a committed generation is never "
        "rewritten, so evaluate into a new --progress-dir to add them"
    )


def _damage_budget_ms(minutes: int | None, preview_ablation: bool, version: str) -> int | None:
    """The wall-clock budget of one damage-aware match in milliseconds, or None for no match.

    An unknown baseline version is refused here, before any work.
    """
    damage_aware_policy(version)
    if minutes is None:
        return None
    if minutes < 1 or preview_ablation:
        raise ProgressError(
            "--damage-aware-budget-minutes must be a whole number of minutes of 1 or more, "
            "and the Preview ablation plays no damage-aware match"
        )
    return minutes * 60_000


def _previous_pair(
    run_dir: Path, config: RunConfig, generation: int, *, allow_pruned: bool = False
) -> PreviousPair | None:
    """The frozen pair of generation ``generation - 1`` (verified), or None at generation 0."""
    if generation == 0 or config.population:
        return None  # a population run has no single previous pair (refused when asked for)
    before = _own_source(run_dir, config, generation - 1, allow_pruned=allow_pruned)
    return PreviousPair(
        before.preview,
        before.battle,
        policy_id(before.preview, before.battle, "sample", features=features_hash(config)),
        policy_id(before.preview, before.battle, "argmax", features=features_hash(config)),
    )


def _anchor_pair(
    run_dir: Path, config: RunConfig, generation: int, *, allow_pruned: bool = False
) -> AnchorPair:
    """The frozen pair of a committed generation (verified), as an opponent."""
    found = _own_source(run_dir, config, generation, allow_pruned=allow_pruned)
    return AnchorPair(
        generation,
        found.preview,
        found.battle,
        policy_id(found.preview, found.battle, "sample", features=features_hash(config)),
        policy_id(found.preview, found.battle, "argmax", features=features_hash(config)),
    )


def _dataset_of(config: RunConfig) -> dict[str, Any]:
    found = config.raw.get("team_dataset")
    if not isinstance(found, dict) or "dataset_hash" not in found:
        raise ProgressError("the run config names no team dataset with a validation split")
    return found


def _versus_pair(
    run_dir: Path,
    config: RunConfig,
    spec: VersusSpec,
    eval_dataset: EvalDataset | None = None,
    *,
    allow_pruned: bool = False,
) -> RunPair:
    """The other run's frozen pair, verified; refuses a run that cannot be compared.

    ``allow_pruned``: an older generation of the other run (an opponent) may lack its bulk files;
    its newest generation is always verified whole.

    Both runs must name the same format and the same team dataset (so the validation split
    is one and the same) unless ``eval_dataset`` supplies the common validation split (the two
    runs may then be trained on different datasets, but the evaluation dataset must not be
    either run's own training dataset), each must have committed the generation, the records must be
    synthetic, and the run keys, run directories and checkpoints must differ. The other run
    is only read (its lock is never taken).
    """
    if config.data_class != "synthetic":
        raise ProgressError(
            "a run with real teams is not compared with another run: leave out --versus-run-dir"
        )
    other_dir = spec.run_dir.resolve()
    if other_dir == run_dir.resolve():
        raise ProgressError("the other run is the evaluated run itself")
    other = _read_config(other_dir)
    if spec.member is not None and not other.population:
        raise ProgressError(
            "--versus-member names a member of a population run: the other has none"
        )
    if other.run_key == config.run_key:
        raise ProgressError("the other run has the same run key as the evaluated one")
    if other.format_id != config.format_id:
        raise ProgressError("the two runs name different formats")
    if eval_dataset is None:
        if _dataset_of(other)["dataset_hash"] != _dataset_of(config)["dataset_hash"]:
            raise ProgressError(
                "the two runs name different team datasets: no common validation split"
            )
    elif eval_dataset.dataset_hash == _dataset_of(other)["dataset_hash"]:
        raise ProgressError(
            "--eval-dataset-hash is the other run's own training dataset: its teams are not "
            "held out from that run"
        )
    found = _source(
        other_dir, other, spec.generation, member=spec.member, allow_pruned=allow_pruned
    )
    return RunPair(
        other.run_key,
        other.hash,
        spec.generation,
        found.preview,
        found.battle,
        policy_id(found.preview, found.battle, "sample", features=features_hash(other)),
        policy_id(found.preview, found.battle, "argmax", features=features_hash(other)),
        other_dir,
        found.team_set,
        spec.encoder_version,
        spec.games,
        features_hash(other),
        spec.engine_data,
        found.member,
    )


RELATED_LABEL = "related lineage: shared start"


def _merged_records(
    mine: list[CheckpointRecord], theirs: list[CheckpointRecord]
) -> list[CheckpointRecord]:
    """Both runs' records, one per checkpoint id: runs with equal initial seeds hold the same
    seeded generation-0 checkpoint, which is one node of the graph. A shared id must have the
    same parent in both runs (a shared start, never a shared later history)."""
    found = {r.checkpoint_id: r for r in mine}
    for record in theirs:
        before = found.get(record.checkpoint_id)
        if before is not None and before.parent != record.parent:
            raise ProgressError("the two runs hold one checkpoint with different ancestry")
        found.setdefault(record.checkpoint_id, record)
    return list(found.values())


def versus_relation(
    run_dir: Path, source: _Source, pair: RunPair, *, allow_pruned: bool = False
) -> dict[str, str]:
    """How the two compared pairs relate, from the C1/C6 checker given both runs' records.

    The comparison is refused when the two frozen pairs share a checkpoint, or when one of
    them is in the other's ancestry (that would be a pair against its own past: self-play).
    A shared older ancestor (the seeded generation-0 pair of runs started from equal seeds, or
    any earlier common generation) is a relation to label, not a refusal: ``independent
    lineage`` when the ancestries are disjoint (C6), else ``related lineage: shared start``.
    Every committed generation of both runs is verified by ``sources_registry``; with
    ``allow_pruned`` (``progress --allow-pruned``) one older than its run's newest may lack its
    bulk files (``layout.prunable``).
    """
    candidate = [source.preview, source.battle]
    opponent = [pair.preview, pair.battle]
    if set(candidate) & set(opponent):
        raise ProgressError("the two compared pairs share a checkpoint: not two different pairs")
    registry: dict[str, list[str]] = {}
    mine = provenance_inputs(run_dir, allow_pruned=allow_pruned)
    theirs = provenance_inputs(pair.run_dir, allow_pruned=allow_pruned)
    for part in (mine[1], theirs[1]):
        for key, generators in part.items():
            registry[key] = sorted({*registry.get(key, []), *generators})
    graph = ProvenanceGraph(_merged_records(mine[0], theirs[0]), registry)
    if set(opponent) & graph.ancestry(candidate).checkpoints or set(candidate) & (
        graph.ancestry(opponent).checkpoints
    ):
        raise ProgressError("one compared pair is in the other's ancestry: a pair against its past")
    verdict = graph.classify(candidate, opponent)
    independence = graph.independent(candidate, opponent)
    return {
        "label": "independent lineage" if independence.independent else RELATED_LABEL,
        "reason": verdict.reason,
    }


def _check_versus(record: dict[str, Any], versus: RunPair | None, *, legacy: bool) -> None:
    """The ``run-*`` matches are exactly the other run's frozen pair in both modes (opt-in)."""
    found = {
        _bare(m): m
        for m in record["matches"]
        if m["opponent"]["kind"] == "run" and match_extra(m) is None
    }
    if versus is None:
        if found and not legacy:
            raise ProgressError("this evaluation asks for no cross-run matches")
        return
    if not found and legacy:
        return
    wanted_runs = {f"run-{mode}" for mode in _modes(record)}
    if set(found) != wanted_runs:
        raise ProgressError(
            f"cross-run matches are {' and '.join(sorted(wanted_runs, reverse=True))}"
        )
    if record["plan"].get("run_games_per_match") != versus.games:
        raise ProgressError("progress.json is not the record asked for")
    ids = {"sample": versus.policy_id_sample, "argmax": versus.policy_id_argmax}
    for match in found.values():
        opponent = match["opponent"]
        if opponent != {
            "kind": "run",
            "run_id": versus.run_id,
            "run_config_hash": versus.run_config_hash,
            "generation": versus.generation,
            "policy_id": ids[match["mode"]],
            "checkpoints": {"preview": versus.preview, "battle": versus.battle},
        } | ({} if versus.member is None else {"member": versus.member}):
            raise ProgressError(f"{match['match_id']}: the opponent is not the other run's pair")


def _extra_id(mode: ExtraMode, pair: RunPair, policy: str | None) -> str:
    """The other run's pair's policy id in an extra mode (its own features, its own checkpoints)."""
    return policy or policy_id(
        pair.preview,
        pair.battle,
        "sample",
        temperature_ppm=mode.temperature_ppm,
        truncation=mode.truncation,
        features=pair.features,
    )


def _check_extra_modes(
    record: dict[str, Any],
    asked: Sequence[PlayMode],
    versus: RunPair | None,
    *,
    legacy: bool,
) -> None:
    """The extra play modes (#1044) are exactly those asked for, each against every opponent that
    plays plain sample (the scripted baselines and the other run's pair), BOTH sides in the mode.

    ``asked`` is empty for none: a fresh evaluation then holds no extra match; ``legacy`` (a
    committed record) may hold any set, but each must still be well formed, its opponent being its
    plain sample sibling's (the other run's pair: its policy id in the mode).
    """
    found = {m["match_id"]: m for m in record["matches"] if match_extra(m) is not None}
    if not asked and not legacy and found:
        raise ProgressError("this evaluation asks for no extra play modes")
    siblings = {
        match_stem(m): m
        for m in record["matches"]
        if m["mode"] == "sample"
        and match_extra(m) is None
        and m["opponent"]["kind"] in ("baseline", "run")
        and "search" not in m
        and "solve" not in m
        and m.get("candidate_preview") is None
    }
    for match in found.values():
        extra = cast(ExtraMode, match_extra(match))
        sibling = siblings.get(match_stem(match))
        if sibling is None:
            raise ProgressError(f"{match['match_id']}: its opponent also plays plain sample")
        opponent = match["opponent"]
        if opponent["kind"] == "run" and versus is not None:
            mine = next((a.versus_policy_id for a in asked if a.mode == extra), None)
            expected = sibling["opponent"] | {"policy_id": _extra_id(extra, versus, mine)}
        elif opponent["kind"] == "run":
            expected = opponent  # another run's pair, not asked for here: its id is not ours
        else:
            expected = sibling["opponent"]
        if opponent != expected:
            raise ProgressError(f"{match['match_id']}: the opponent does not play the same mode")
    if asked:
        wanted = {f"{stem}-sample{a.mode.suffix}" for stem in siblings for a in asked}
        if set(found) != wanted:
            raise ProgressError("the record's extra play modes are not the modes asked for")


def _check_anchors(
    record: dict[str, Any],
    anchors: Sequence[AnchorPair] | None,
    run_dir: Path,
    config: RunConfig,
    *,
    allow_pruned: bool = False,
) -> None:
    """Every anchor match plays exactly its generation's frozen pair, read from its own records.

    ``anchors`` is the set asked for (a fresh evaluation: all of them, both modes); None checks
    only what the record holds (a committed directory may hold any subset of earlier anchors).
    """
    found: dict[int, dict[str, dict[str, Any]]] = {}
    for match in record["matches"]:
        if match["opponent"]["kind"] == "anchor":
            found.setdefault(match["opponent"]["generation"], {})[match["mode"]] = match
    if anchors is not None and set(found) != {a.generation for a in anchors}:
        raise ProgressError("the record's anchor matches are not the anchors asked for")
    for generation, modes in found.items():
        if set(modes) != {"argmax", "sample"}:
            raise ProgressError(f"anchor g{generation}: both sample and argmax must be played")
        pair = _anchor_pair(run_dir, config, generation, allow_pruned=allow_pruned)
        ids = {"sample": pair.policy_id_sample, "argmax": pair.policy_id_argmax}
        for mode, match in modes.items():
            opponent = match["opponent"]
            if (
                opponent["checkpoints"] != {"preview": pair.preview, "battle": pair.battle}
                or opponent["policy_id"] != ids[mode]
            ):
                raise ProgressError(
                    f"{match['match_id']}: the opponent is not generation {generation}'s pair"
                )


def _verify_output(  # noqa: PLR0913, PLR0917
    work: Path,
    config: RunConfig,
    source: _Source,
    games: int,
    record_games: int,
    previous: PreviousPair | None,
    anchors: Sequence[AnchorPair],
    run_dir: Path,
    anchor_games: int,
    ablation: AblationSpec | None = None,
    damage_aware: str | None = None,
    versus: RunPair | None = None,
    eval_dataset: EvalDataset | None = None,
    evaluation_key: str | None = None,
    search_mode: str | None = None,
    extra_modes: Sequence[PlayMode] = (),
    preview_solve: str | None = None,
    team_sheets_open: bool = False,
    *,
    allow_pruned: bool = False,
) -> dict[str, Any]:
    """The simulator side's files are the record's: read both kinds, check every hash and name."""
    record = read_progress_record(layout.read_json(work / PROGRESS), config)
    plan = record["plan"]
    if (
        record["generation"] != source.generation
        or record["generation_manifest_sha256"] != source.manifest_sha256
        or record["checkpoints"] != {"preview": source.preview, "battle": source.battle}
        or plan["games_per_match"] != games
        or plan["recorded_games_per_match"] != record_games
        or record["version_manifest"] != source.version_manifest
    ):
        raise ProgressError("progress.json is not the record asked for")
    if record["schema_version"] != SCHEMA_V2:
        raise ProgressError("a new evaluation is a schema version 2 record")
    _check_team_sheets(record, team_sheets_open, legacy=False)
    closed = closed_view(record)  # the checks below were written for the closed matches
    _check_previous(closed, previous, legacy=False)
    _check_anchors(closed, anchors, run_dir, config, allow_pruned=allow_pruned)
    if plan.get("anchor_games_per_match", 0) != anchor_games:
        raise ProgressError("progress.json is not the record asked for")
    _check_ablation(closed, ablation, run_dir, config, fresh=True, allow_pruned=allow_pruned)
    _check_search(closed, search_mode, legacy=False)
    _check_solve(closed, preview_solve, legacy=False)
    _check_damage_aware(closed, damage_aware, legacy=False)
    _check_versus(closed, versus, legacy=False)
    _check_extra_modes(closed, extra_modes, versus, legacy=False)
    _check_eval_dataset(record, eval_dataset, config, strict=True)
    _check_evaluation_key(record, evaluation_key, strict=True)
    rows = {(r["match_id"], r["game"]): r for r in record["games"]}
    expected = set()
    for match in record["matches"]:
        listed = []
        for game in range(min(record_games, match["games"])):
            name = f"{match['match_id']}-{game}.json"
            expected.add(name)
            stored = read_game_record(layout.read_json(work / GAMES / name), config.data_class)
            if (
                stored["run_id"] != record["run_id"]
                or stored["generation"] != source.generation
                or stored["match_id"] != match["match_id"]
                or stored["game"] != game
                or stored.get("pair") != game // 2
                or stored.get("evaluation_key") != evaluation_key
                or stored["version_manifest"] != game_manifest(record, match)
            ):
                raise ProgressError(f"games/{name} is not the game it is named for")
            try:
                check_game_baseline(stored, match, rows[(match["match_id"], game)])
                check_game_search(stored, match, rows[(match["match_id"], game)])
                check_game_solve(stored, match, rows[(match["match_id"], game)])
            except ProgressRecordError as exc:
                raise ProgressError(f"games/{name}: {exc}") from exc
            listed.append(record_hash(stored))
        if sorted(listed) != match["game_record_hashes"]:
            raise ProgressError(
                f"{match['match_id']}: the stored games differ from game_record_hashes"
            )
    found = {p.name for p in (work / GAMES).glob("*")} if (work / GAMES).is_dir() else set()
    if found != expected:
        raise ProgressError("games/ holds other files than the record lists")
    return record


def _check_eval_dataset(
    record: dict[str, Any],
    eval_dataset: EvalDataset | None,
    config: RunConfig,
    *,
    strict: bool,
) -> None:
    """The record names the evaluation dataset asked for (ADR-020 E-17.1), else the run's own.

    ``strict`` also refuses a record measured on another dataset when none was asked for (a
    committed directory is never rewritten, so the other kind needs a progress directory of its
    own); a lenient check (reading a committed root) only ties a dataset that was asked for.
    """
    teams = record["teams"]
    found = teams.get("evaluation_dataset_hash")
    if eval_dataset is None:
        if strict and found is not None:
            raise ProgressError(
                "the record was measured on another dataset's validation split: pass the same "
                "--eval-dataset-dir and --eval-dataset-hash, or use a progress directory of its own"
            )
        return
    if found != eval_dataset.dataset_hash:
        raise ProgressError(
            "the record's teams are not the evaluation dataset asked for: use a progress "
            "directory of its own for another dataset"
        )
    if teams["dataset_hash"] != _dataset_of(config)["dataset_hash"]:
        raise ProgressError("the record's dataset_hash is not the run's own dataset")


def _check_evaluation_key(
    record: dict[str, Any], evaluation_key: str | None, *, strict: bool
) -> None:
    """The record names the evaluation key asked for (#1177), else keys by its run key.

    ``strict`` also refuses a record keyed by an evaluation key when none was asked for (a
    committed directory is never rewritten, so another key needs a progress directory of its
    own); a lenient check (reading a committed root) only ties a key that was asked for.
    """
    found = record["plan"].get("evaluation_key")
    if evaluation_key is None:
        if strict and found is not None:
            raise ProgressError(
                "the record was keyed by an evaluation key: pass the same --evaluation-key, "
                "or use a progress directory of its own"
            )
        return
    if found != evaluation_key:
        raise ProgressError(
            "the record's plan is not keyed by the evaluation key asked for: use a progress "
            "directory of its own for another key"
        )


def _check_ablation(  # noqa: PLR0913
    record: dict[str, Any],
    ablation: AblationSpec | None,
    run_dir: Path,
    config: RunConfig,
    *,
    fresh: bool,
    allow_pruned: bool = False,
) -> None:
    """The Preview ablation matches are exactly the six asked for (a fresh evaluation), and an
    earlier generation's Preview is that generation's own, read from its records."""
    found = [m for m in record["matches"] if m.get("candidate_preview") is not None]
    if fresh:
        asked = [] if ablation is None else expected_ablation_matches(ablation)
        if sorted(m["match_id"] for m in found) != sorted(asked) or (
            ablation is not None and len(found) != len(record["matches"])
        ):
            raise ProgressError("the record's ablation matches are not the ones asked for")
    for match in found:
        preview = match["candidate_preview"]
        if preview["kind"] == "generation":
            theirs = _own_source(
                run_dir, config, preview["generation"], allow_pruned=allow_pruned
            ).preview
            if preview["checkpoint"] != theirs:
                raise ProgressError(
                    f"{match['match_id']}: the Preview is not generation "
                    f"{preview['generation']}'s own"
                )


def summary_of(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Per match: the counts and the derived score with its interval (never stored).

    A cross-run match is labelled ``cross-run comparison``.

    A version 1 record (one game per pair) gets the per-game Wilson interval. A version 2 record
    plays every pair from both seats, so its games are not independent: it gets the pair-level
    percentile bootstrap of ADR-017 erratum E2 instead (``pairs``, ``interval_low_ppm``,
    ``interval_high_ppm``, no Wilson keys), seeded from the run key; a match against an anchor
    or the previous generation also carries ``diff_*``, the pair score minus 1/2.
    """
    out = []
    pairs_version = record["schema_version"] == SCHEMA_V2
    for match in record["matches"]:
        if pairs_version:
            stats = _pair_stats(record, match)
        else:
            interval = wilson(match["wins"], match["ties"], match["games"])
            stats = {
                "score_ppm": interval.score_ppm,
                "wilson_low_ppm": interval.low_ppm,
                "wilson_high_ppm": interval.high_ppm,
                "interval": CONDITIONAL_LABEL,
            }
        out.append(
            {
                "match_id": match["match_id"],
                "games": match["games"],
                "wins": match["wins"],
                "ties": match["ties"],
                "losses": match["losses"],
            }
            | stats
            | {
                "mode": mode_label(match),
                "opponent": match["opponent"]["kind"],
                "forfeits": sum(f["count"] for f in match["forfeits"]),
                "turn_cap_ties": match["turn_cap_ties"],
            }
            | (
                {"play_mode_gap": SAME_MODE_NOTE}
                if match["opponent"]["kind"] in ("previous", "anchor")
                else {}
            )
            | (
                {"comparison": SEEN_LABEL}
                if match["opponent"]["kind"] in ("previous", "anchor")
                else {"comparison": CROSS_RUN_LABEL}
                if match["opponent"]["kind"] == "run"
                else {}
            )
            | (
                {"comparison": DAMAGE_AWARE_LABEL, "baseline": match["baseline"]}
                if "baseline" in match
                else {}
            )
            | (
                {"comparison": CONTROL_LABEL, "opponent_search": match["opponent_search"]}
                if match["opponent"]["kind"] == "self-no-search"
                else {}
            )
            | (
                {"comparison": SOLVE_CONTROL_LABEL, "opponent_solve": match["opponent_solve"]}
                if match["opponent"]["kind"] == "self-no-solve"
                else {}
            )
            | ({"sheet": _sheet_summary(match["sheet"])} if "sheet" in match else {})
            | ({"sheet_source": match["sheet_source"]} if "sheet_source" in match else {})
            | ({"diagnostic": ORACLE_NOTICE} if is_oracle(match) else {})
            | ({"team_sheets": "open", "format": OPEN_LABEL} if is_open(match) else {})
            | (
                {
                    "solve": {
                        "label": SOLVE_LABEL,
                        "prior_label": SOLVE_PRIOR_LABEL,
                        "note": SOLVE_EVIDENCE_NOTE,
                        "identity_hash": match["solve"]["identity_hash"],
                        "counts": match["solve"]["counts"],
                        "status": SOLVE_LATENCY_INVALID
                        if solve_latency_invalid(match)
                        else "valid",
                    }
                }
                if "solve" in match
                else {}
            )
            | (
                {
                    "search": {
                        "label": SEARCH_LABEL,
                        "prior_label": SEARCH_PRIOR_LABEL,
                        "note": SEARCH_EVIDENCE_NOTE,
                        "identity_hash": match["search"]["identity_hash"],
                        "counts": match["search"]["counts"],
                    }
                }
                if "search" in match
                else {}
            )
        )
    return out


def _sheet_summary(raw: dict[str, Any]) -> dict[str, Any]:
    """The candidate seat's opponent sheet blocks with E4's validity rule: a refused share above
    1% of the requests invalidates the experiment (ADR-025 erratum E4 point 5)."""
    counts = read_sheet_counts(raw)
    return counts.as_dict() | {
        "refused_share_ppm": counts.refused_share_ppm,
        "valid": counts.valid,
        "status": "valid" if counts.valid else INVALID_SHEET,
        "note": SHEET_NOTE,
    }


def _warned(status: dict[str, Any]) -> dict[str, Any]:
    """``status`` itself; an invalid sheet match is also said on stderr, where a reader sees it."""
    bad = status.get("sheet_status", {}).get("invalid_matches", [])
    if bad:
        print(f"progress: {INVALID_SHEET} in {', '.join(bad)}", file=sys.stderr)
    late = status.get("solve_status", {}).get("invalid_matches", [])
    if late:
        print(f"progress: {SOLVE_LATENCY_INVALID} in {', '.join(late)}", file=sys.stderr)
    return status


def _pair_stats(record: dict[str, Any], match: dict[str, Any]) -> dict[str, Any]:
    scores = match_pair_scores(record, match["match_id"])
    interval = pair_interval(
        scores,
        bootstrap_stream_key(record["run_id"], record["generation"], f"match:{match['match_id']}"),
    )
    out: dict[str, Any] = {
        "score_ppm": (2 * match["wins"] + match["ties"]) * PPM // (2 * match["games"]),
        "pairs": interval.pairs,
        "interval_low_ppm": interval.low_ppm,
        "interval_high_ppm": interval.high_ppm,
        "interval": PAIR_INTERVAL_LABEL,
    }
    if match["opponent"]["kind"] in (
        "previous",
        "anchor",
        "run",
        "self-no-search",
        "self-no-solve",
    ):
        # pair score minus 1/2: the same resamples, shifted, so the bounds shift exactly
        out |= {
            "diff_mean_ppm": interval.mean_ppm - PPM // 2,
            "diff_low_ppm": interval.low_ppm - PPM // 2,
            "diff_high_ppm": interval.high_ppm - PPM // 2,
        }
    return out


def verify_progress_dir(  # noqa: PLR0913, PLR0917
    target: Path,
    config: RunConfig,
    run_dir: Path,
    generation: int,
    versus: RunPair | None = None,
    eval_dataset: EvalDataset | None = None,
    *,
    strict_dataset: bool = False,
    evaluation_key: str | None = None,
    allow_pruned: bool = False,
) -> dict[str, Any]:
    """A committed progress directory, checked against its manifest and the run.

    ``allow_pruned``: an opponent's generation (previous, anchor, ablation) may lack its bulk
    files; the evaluated generation is verified whole.
    """
    manifest = layout.verify_generation(target, generation)
    record = read_progress_record(layout.read_json(target / PROGRESS), config)
    source = _own_source(
        run_dir,
        config,
        generation,
        member=_recorded_member(run_dir, generation, record["checkpoints"]),
    )
    if (
        record["generation_manifest_sha256"] != source.manifest_sha256
        or record["generation"] != generation
    ):
        raise ProgressError(f"{target.name}: the record is not of the committed generation")
    _check_team_sheets(record, False, legacy=True)
    closed = closed_view(record)  # the open twins are checked above; the rest read closed matches
    # Previous-generation matches are optional (a record may hold them or not).
    _check_previous(
        closed,
        _previous_pair(run_dir, config, generation, allow_pruned=allow_pruned),
        legacy=True,
    )
    _check_anchors(closed, None, run_dir, config, allow_pruned=allow_pruned)
    _check_ablation(closed, None, run_dir, config, fresh=False, allow_pruned=allow_pruned)
    _check_search(closed, None, legacy=True)
    _check_solve(closed, None, legacy=True)
    # The damage-aware matches are optional (a record may hold them or not), never half a set.
    _check_damage_aware(closed, None, legacy=True)
    _check_versus(closed, versus, legacy=True)
    _check_extra_modes(closed, (), versus, legacy=True)
    _check_eval_dataset(record, eval_dataset, config, strict=strict_dataset)
    _check_evaluation_key(record, evaluation_key, strict=strict_dataset)
    rows = {(r["match_id"], r["game"]): r for r in record["games"]}
    for match in record["matches"]:
        # Exactly `<match_id>-<k>.json`: a prefix glob also takes the games of `x-sample-t300000`
        # for `x-sample` (#1245).
        own = re.compile(re.escape(match["match_id"]) + r"-\d+\.json")
        for name in sorted(
            p.name for p in (target / GAMES).glob("*.json") if own.fullmatch(p.name)
        ):
            stored = read_game_record(layout.read_json(target / GAMES / name), config.data_class)
            if (
                stored["match_id"] != match["match_id"]
                or name != f"{match['match_id']}-{stored['game']}.json"
            ):
                raise ProgressError(f"games/{name} is not the game it is named for")
            if stored.get("evaluation_key") != record["plan"].get("evaluation_key"):
                raise ProgressError(f"games/{name}: its evaluation key is not the record's")
            if is_v2(record) and stored.get("pair") != stored["game"] // 2:
                raise ProgressError(f"games/{name}: a both-seats game must name its pair")
            if is_v2(record) and stored["version_manifest"] != game_manifest(record, match):
                raise ProgressError(f"games/{name}: its version manifest is not its match's")
            if is_v2(record):
                try:
                    check_game_baseline(stored, match, rows[(match["match_id"], stored["game"])])
                    check_game_search(stored, match, rows[(match["match_id"], stored["game"])])
                    check_game_solve(stored, match, rows[(match["match_id"], stored["game"])])
                except (ProgressRecordError, KeyError) as exc:
                    raise ProgressError(f"games/{name}: {exc}") from exc
    owned = {f"{m['match_id']}-{g}.json" for m in record["matches"] for g in range(m["games"])}
    for path in sorted((target / GAMES).glob("*.json")):
        if path.name not in owned:
            raise ProgressError(f"games/{path.name} belongs to no match")
    if manifest.get("run_id") != config.run_key:
        raise ProgressError(f"{target.name}: its manifest names another run")
    return record


def _check_team_sheets(record: dict[str, Any], asked: bool, *, legacy: bool) -> None:
    """The open-sheet matches are the open twins asked for (``asked``) or, for a committed record,
    all of them or none."""
    try:
        check_team_sheets(record, asked, legacy=legacy)
    except TeamSheetsError as exc:
        raise ProgressError(str(exc)) from exc


def _team_sheets_part(record: dict[str, Any]) -> dict[str, Any]:
    """The closed-versus-open row of the generation (ADR-027 section 8), derived; absent without
    an open match against the damage-aware baseline."""
    view = team_sheets_view(record)
    return {"team_sheets": view} if view["rows"] else {}


#: The ordinary matches, one of which ``only_match`` may name.
ORDINARY_MATCHES = tuple(
    f"{actor}-{mode}" for actor in ("actor-rule", "random-legal") for mode in ("argmax", "sample")
)


def _check_only_match(only_match: str | None, *others: object) -> None:
    """Refuse an unknown match, and one match beside an option that adds or changes others."""
    if only_match is None:
        return
    if only_match not in ORDINARY_MATCHES:
        raise ProgressError(f"--only-match must be one of {', '.join(ORDINARY_MATCHES)}")
    if any(others):
        raise ProgressError(
            "--only-match plays that match alone: no option that adds or changes matches"
        )


def _held_alone(record: dict[str, Any]) -> str | None:
    """The one ordinary match a record of ``only_match`` holds; None for any other record."""
    held = [match["match_id"] for match in record["matches"]]
    return held[0] if len(held) == 1 and held[0] in ORDINARY_MATCHES else None


def _check_played(record: dict[str, Any], only_match: str | None) -> None:
    if _held_alone(record) != only_match:
        raise ProgressError("progress.json does not hold the matches asked for")


def _check_asked(  # noqa: PLR0912, PLR0913, PLR0917
    generation: int,
    sizes: tuple[int, int, int],
    asked: tuple[Sequence[int], bool, bool, VersusSpec | None],
    search_mode: str | None = None,
    modes: Sequence[ExtraMode] = (),
    preview_solve: str | None = None,
    team_sheets_open: bool = False,
) -> tuple[list[int], list[int]]:
    """Refuse a request that cannot be played; returns the anchors played and left out."""
    games, record_games, anchor_games = sizes
    anchors, previous_matches, preview_ablation, versus = asked
    if games < MIN_GAMES or games % 2 or record_games < 0 or record_games > games:
        raise ProgressError(
            "--games must be an even number of at least 2 (every pair is played from both seats) "
            "and --record-games between 0 and --games"
        )
    if any(a < 0 for a in anchors):
        raise ProgressError("--anchors must be generation numbers of 0 or more")
    wanted = sorted({a for a in anchors if a < generation})
    dropped = sorted({a for a in anchors if a >= generation})
    if wanted and (anchor_games < MIN_GAMES or anchor_games % 2):
        raise ProgressError("--anchor-games must be an even number of at least 2")
    if search_mode is not None and search_mode not in ("argmax", "sample"):
        raise ProgressError("--search-mode must be argmax or sample")
    if search_mode is not None and (preview_ablation or anchors or previous_matches):
        raise ProgressError(
            "the search candidate is evaluated alone, in one mode: no --preview-ablation, "
            "no --anchors and no --previous-matches (the baselines, the control and "
            "--versus-run-dir are played)"
        )
    if preview_solve is not None and preview_solve not in ("argmax", "sample"):
        raise ProgressError("--preview-solve must be argmax or sample")
    if preview_solve is not None and (
        preview_ablation or anchors or previous_matches or search_mode is not None
    ):
        raise ProgressError(
            "the Team Preview solver candidate is evaluated alone, in one mode: no "
            "--preview-ablation, no --search-mode, no --anchors and no --previous-matches "
            "(the baselines, the control and --versus-run-dir are played)"
        )
    if modes and (preview_ablation or search_mode is not None or preview_solve is not None):
        raise ProgressError(
            "--modes names extra play modes for the baselines and the head-to-head: "
            "not with --preview-ablation, --search-mode or --preview-solve"
        )
    if team_sheets_open and (
        preview_ablation
        or anchors
        or previous_matches
        or search_mode is not None
        or preview_solve is not None
    ):
        raise ProgressError(
            "--team-sheets open plays the scripted baselines and --versus-run-dir in the "
            "open-sheet format: no --preview-ablation, --anchors, --previous-matches, "
            "--search-mode or --preview-solve"
        )
    if len(set(modes)) != len(modes):
        raise ProgressError("an extra play mode is listed once")
    if versus is not None and (versus.games < MIN_GAMES or versus.games % 2):
        raise ProgressError("--run-games must be an even number of at least 2")
    if versus is not None and preview_ablation:
        raise ProgressError("the Preview ablation is played alone (no other run)")
    if preview_ablation and (anchors or previous_matches or generation < 1):
        raise ProgressError(
            "the Preview ablation is played alone, for a generation of 1 or more: "
            "no --anchors and no --previous-matches"
        )
    return ([], []) if preview_ablation else (wanted, dropped)


def progress_generation(  # noqa: PLR0913, PLR0915, PLR0917
    run_dir: Path,
    generation: int,
    root: Path,
    player: ProgressPlayer,
    games: int = DEFAULT_GAMES,
    record_games: int = DEFAULT_RECORD_GAMES,
    anchors: Sequence[int] = (),
    anchor_games: int = DEFAULT_ANCHOR_GAMES,
    previous_matches: bool = False,
    preview_ablation: bool = False,
    damage_aware_budget_minutes: int | None = None,
    versus: VersusSpec | None = None,
    eval_dataset: EvalDataset | None = None,
    evaluation_key: str | None = None,
    damage_aware_version: str = "v1",
    search_mode: str | None = None,
    modes: Sequence[ExtraMode] = (),
    member: str | None = None,
    preview_solve: str | None = None,
    team_sheets_open: bool = False,
    allow_pruned: bool = False,
    only_match: str | None = None,
) -> dict[str, Any]:
    """Evaluate one generation into ``root``; a committed directory is verified and kept.

    ``allow_pruned`` (``--allow-pruned``) lets the head to head's lineage check read runs whose
    generations older than the newest lack their bulk files; the evaluated generation, the other
    run's generation and each run's newest are always verified whole.

    A population run (ADR-021, slice 12) evaluates ONE member's frozen pair: ``member`` (``m<k>``),
    by default the ladder top of the generation (``ladder_top``). The record is the ordinary
    version 2 record of that pair; it names the member by its checkpoints (the generation's
    manifest says which member holds them), and the printed result by ``member``. A population
    run is evaluated against the baselines (and the damage-aware baseline, extra modes) only: no
    anchors, previous-generation matches, Preview ablation, head to head or search, which read a
    single lineage's pair per generation. A progress directory holds one member per generation.

    ``modes`` (ADR-023 section 1, #1044) adds extra play modes, each a sample at a declared
    temperature and/or threshold (``progress/modes.py``), played against every scripted baseline
    and, with ``versus``, against the other run's pair with BOTH sides in the mode, on the same
    pairs, seats and seeds. Anchor and previous-generation matches keep their two modes. The
    matches are ``<opponent>-sample-t<ppm>[-th<ppm>]``; without ``modes`` the bytes are today's.

    ``search_mode`` (ADR-026 slice P) makes the candidate the frozen pair played with decision-time
    search (the committed ``rerank-1`` config, one play mode) instead of the pair itself: its
    matches are ``search-<opponent>-<mode>`` against the baselines, ``--versus`` and the control
    ``self-no-search`` (the same pair, same mode, no search). The record is a search record and
    holds nothing else (use a progress directory of its own); each match carries the search
    identity hash and counts. Labelled "learned pair with decision-time search (one-ply re-rank)";
    search results are never held-out evidence.

    ``team_sheets_open`` (ADR-027 section 5a, ADR-017 erratum E4) also plays the open twin
    (``open-<match id>``, ``team_sheets: "open"``) of every match against a scripted baseline or
    the other run's pair, in the engine's open-sheet variant of the run's format, on the same
    pairs, seeds and seats; the closed matches are unchanged and the regimes are never pooled
    (a generation row puts the damage-aware score closed and open side by side). Not with the
    ablation, search, solver, anchors or previous generation; a committed generation is never
    rewritten.

    ``only_match`` plays one of ``ORDINARY_MATCHES`` and nothing else, with the games the whole
    evaluation plays in it. A committed record of the other kind is refused, never added to.

    ``eval_dataset`` measures on the validation split of another verified dataset than the run's
    own (ADR-020 E-17.1; the same refusals, plus: the dataset is not the run's own training
    dataset, and its hash is the one given). The record names it
    (``teams.evaluation_dataset_hash``).

    ``evaluation_key`` replaces the run key in ``progress-pairing/1`` and ``progress-seed/1`` for
    every match (#1177), so another run evaluated with the same key plays the same pairs, seats,
    seeds and baseline streams. The record names it (``plan.evaluation_key``); a key equal to
    the run's own key is refused (omit it), and the committed-plan seed check applies to it.

    ``versus`` also plays another run's committed frozen pair (``run-sample``, ``run-argmax``,
    ``versus.games`` games each, every pair from both seats; opt-in, off by default). The other
    run is only read. The result then carries ``head_to_head``: its lineage relation to the
    evaluated pair from the C1/C6 checker. Use a progress directory of its own: a committed
    generation is never rewritten.

    ``preview_ablation`` plays the Team Preview ablation (#940) instead of the usual
    matches: this generation's Battle network with its own Preview, a random Preview and
    generation 0's Preview, argmax, against both baselines. It is played alone (no anchors, no
    previous-generation matches) and needs a generation of 1 or more.

    Every pair is played from both seats (version 2 records), so ``games`` is even. ``anchors``
    are fixed earlier generations to play as well (one that is not earlier than ``generation`` is
    left out: a generation is never its own anchor); ``anchor_games`` games per anchor match.
    The previous-generation matches are played only with ``previous_matches`` (and never at
    generation 0, which has no previous generation).
    """
    wanted, dropped = _check_asked(
        generation,
        (games, record_games, anchor_games),
        (anchors, previous_matches, preview_ablation, versus),
        search_mode,
        modes,
        preview_solve,
        team_sheets_open,
    )
    _check_only_match(
        only_match,
        anchors,
        previous_matches,
        preview_ablation,
        damage_aware_budget_minutes is not None,
        versus,
        search_mode,
        modes,
        preview_solve,
        team_sheets_open,
    )
    damage_budget_ms = _damage_budget_ms(
        damage_aware_budget_minutes, preview_ablation, damage_aware_version
    )
    config = _read_config(run_dir)
    if config.population and (
        anchors or previous_matches or preview_ablation or search_mode or preview_solve
    ):
        raise ProgressError(
            "a population run is evaluated against the baselines and --versus-run-dir only: "
            "no --anchors, --previous-matches, --preview-ablation, --search-mode "
            "or --preview-solve"
        )
    refuse_shaped_pair(config, search_mode, preview_solve)
    if preview_solve is not None and sheet_set(config.model.encoder.options) is not None:
        raise ProgressError(
            "the Team Preview solver is not played for a pair that reads the opponent sheet: "
            "the run's config names one"
        )
    modes = _with_run_mode(
        config, modes, preview_ablation or search_mode is not None or preview_solve is not None
    )
    try:
        evaluation_key = ekey.check(evaluation_key, config.run_key)
    except ekey.EvaluationKeyError as exc:
        raise ProgressError(str(exc)) from exc
    if (
        eval_dataset is not None
        and config.team_dataset
        and eval_dataset.dataset_hash == _dataset_of(config)["dataset_hash"]
    ):
        raise ProgressError(
            "--eval-dataset-hash is the run's own training dataset: leave the option out "
            "to evaluate on its validation split"
        )
    if versus is not None:
        progress_root(versus.run_dir, root)  # the root is never inside or above the other run
    with progress_lock(root):
        target = progress_dir_of(root, generation)
        for stale in sorted(root.glob(".g*.partial")):
            shutil.rmtree(stale)
        if target.exists():
            return _skipped(
                target,
                run_dir,
                config,
                generation,
                (wanted, dropped),
                preview_ablation,
                versus,
                eval_dataset,
                evaluation_key,
                search_mode,
                modes,
                member,
                preview_solve,
                team_sheets_open,
                allow_pruned=allow_pruned,
                only_match=only_match,
            )
        source = _own_source(run_dir, config, generation, member=member)
        previous = (
            _previous_pair(run_dir, config, generation, allow_pruned=allow_pruned)
            if previous_matches
            else None
        )
        ablation = (
            _ablation_spec(run_dir, config, source, allow_pruned=allow_pruned)
            if preview_ablation
            else None
        )
        anchor_pairs = tuple(
            _anchor_pair(run_dir, config, a, allow_pruned=allow_pruned) for a in wanted
        )
        played_anchor_games = anchor_games if wanted else 0
        other_pair, relation = _open_versus(
            run_dir, config, source, versus, eval_dataset, allow_pruned=allow_pruned
        )
        played_run_games = 0 if versus is None else versus.games
        extra_modes = _play_modes(modes, source, config, other_pair)
        needed = max(games, played_anchor_games, played_run_games) // 2
        limit = max_pairs(config, eval_dataset)
        if needed > limit:
            raise ProgressError(
                f"--games {games} / --anchor-games {played_anchor_games} / --run-games "
                f"{played_run_games} need {needed} disjoint "
                f"validation team pairs: the dataset gives at most {limit}"
            )
        try:
            plan_key = evaluation_key or config.run_key
            check_not_training_seeds(run_dir, plan_key, needed)
            if other_pair is not None:
                check_not_training_seeds(other_pair.run_dir, plan_key, needed)
        except ValueError as exc:
            raise ProgressError(str(exc)) from exc
        teams = layout.read_json(source.team_set)
        if sha256_hex(jcs(teams)) != layout.read_json(source.team_set.parent / layout.MANIFEST).get(
            "team_set_manifest_hash"
        ):
            raise ProgressError("team-set.json differs from its generation's manifest")
        work = _partial(root, generation)
        work.mkdir()
        try:
            facts = player.progress(
                ProgressRequest(
                    generation=generation,
                    preview=source.preview,
                    battle=source.battle,
                    policy_id_sample=policy_id(
                        source.preview, source.battle, "sample", features=features_hash(config)
                    ),
                    policy_id_argmax=policy_id(
                        source.preview, source.battle, "argmax", features=features_hash(config)
                    ),
                    manifest_sha256=source.manifest_sha256,
                    team_set=source.team_set,
                    games=games,
                    record_games=record_games,
                    out_dir=work,
                    previous=previous,
                    anchors=anchor_pairs,
                    anchor_games=played_anchor_games,
                    ablation=ablation,
                    damage_aware_budget_ms=damage_budget_ms,
                    damage_aware_version=damage_aware_version,
                    versus=other_pair,
                    eval_dataset=eval_dataset,
                    evaluation_key=evaluation_key,
                    search_mode=search_mode,
                    preview_solve_mode=preview_solve,
                    extra_modes=extra_modes,
                    team_sheets_open=team_sheets_open,
                    only_match=only_match,
                )
            )
            record = _verify_output(
                work,
                config,
                source,
                games,
                record_games,
                previous,
                anchor_pairs,
                run_dir,
                played_anchor_games,
                ablation,
                damage_aware_version if damage_aware_budget_minutes is not None else None,
                other_pair,
                eval_dataset,
                evaluation_key,
                search_mode,
                extra_modes,
                preview_solve,
                team_sheets_open,
                allow_pruned=allow_pruned,
            )
            _check_played(record, only_match)
            layout.fsync_tree(work)
            layout.write_json(
                work / layout.MANIFEST,
                {
                    "schema_version": 1,
                    "generation": generation,
                    "run_id": config.run_key,
                    "files": layout.hash_tree(work),
                },
            )
            layout.sync_dir(work)
            os.replace(work, target)
            layout.sync_dir(root)
        except BaseException:
            shutil.rmtree(work, ignore_errors=True)
            raise
        return (
            {
                "generation": generation,
                "skipped": False,
                "previous": _previous_status(record, generation),
                "anchors": _anchor_status(record, wanted, dropped),
                "damage_aware": _damage_aware_status(record),
                "wall_ms": facts.get("wall_ms", {}),
                "game_ms": facts.get("game_ms", {}),
                "matches": summary_of(record),
            }
            | _member_part(source.member)
            | _gap_part(record)
            | _team_sheets_part(record)
            | _ablation_part(record)
            | _versus_part(record, relation, versus)
            | _warned(sheet_status(record) | solve_status(record))
        )


def _skipped(  # noqa: PLR0913, PLR0917
    target: Path,
    run_dir: Path,
    config: RunConfig,
    generation: int,
    anchor_status: tuple[Sequence[int], Sequence[int]],
    preview_ablation: bool,
    versus: VersusSpec | None,
    eval_dataset: EvalDataset | None,
    evaluation_key: str | None = None,
    search_mode: str | None = None,
    modes: Sequence[ExtraMode] = (),
    member: str | None = None,
    preview_solve: str | None = None,
    team_sheets_open: bool = False,
    *,
    allow_pruned: bool = False,
    only_match: str | None = None,
) -> dict[str, Any]:
    """A committed directory is verified and reported, never rewritten."""
    pair = (
        None
        if versus is None
        else _versus_pair(run_dir, config, versus, eval_dataset, allow_pruned=allow_pruned)
    )
    record = verify_progress_dir(
        target,
        config,
        run_dir,
        generation,
        pair,
        eval_dataset,
        strict_dataset=True,
        evaluation_key=evaluation_key,
        allow_pruned=allow_pruned,
    )
    held = None
    kept = _recorded_member(run_dir, generation, record["checkpoints"])
    if member is not None and kept != member:
        raise ProgressError(
            f"{target.name} already holds {kept or 'a single lineage'}'s pair: use a progress "
            f"directory of its own to evaluate {member}"
        )
    if pair is not None and any(m["opponent"]["kind"] == "run" for m in record["matches"]):
        held = versus_relation(
            run_dir, _own_source(run_dir, config, generation), pair, allow_pruned=allow_pruned
        )
    if (search_mode is not None) != _is_search(record) or (
        search_mode is not None and {m["mode"] for m in record["matches"]} != {search_mode}
    ):
        raise ProgressError(
            f"{target.name} already holds "
            f"{'a search record of another kind' if _is_search(record) else 'a normal record'}: "
            "use a progress directory of its own for the other kind"
        )
    if (preview_solve is not None) != _is_solve(record) or (
        preview_solve is not None and {m["mode"] for m in record["matches"]} != {preview_solve}
    ):
        raise ProgressError(
            f"{target.name} already holds "
            f"{'a solver record of another kind' if _is_solve(record) else 'a normal record'}: "
            "use a progress directory of its own for the other kind"
        )
    if (alone := _held_alone(record)) != only_match:
        raise ProgressError(
            f"{target.name} already holds "
            f"{'other matches' if alone is None else f'the match {alone} alone'}: "
            "use a progress directory of its own for the other kind"
        )
    if team_sheets_open != any(is_open(m) for m in record["matches"]):
        raise ProgressError(
            f"{target.name} already holds a record "
            f"{'with' if team_sheets_open is False else 'without'} open-sheet matches: "
            "use a progress directory of its own for the other kind"
        )
    if preview_ablation != bool(ablation_summary(record)):
        raise ProgressError(
            f"{target.name} already holds a "
            f"{'normal' if preview_ablation else 'Preview ablation'} record: "
            "use a progress directory of its own for the other kind"
        )
    return (
        {
            "generation": generation,
            "skipped": True,
            "previous": _previous_status(record, generation),
            "anchors": _anchor_status(record, *anchor_status),
            "damage_aware": _damage_aware_status(record),
            "matches": summary_of(record),
        }
        | _member_part(kept)
        | _gap_part(record)
        | _team_sheets_part(record)
        | _modes_status(closed_view(record), modes)
        | _ablation_part(record)
        | _versus_part(record, held, versus)
        | sheet_status(record)
        | solve_status(record)
    )


def _open_versus(  # noqa: PLR0913
    run_dir: Path,
    config: RunConfig,
    source: _Source,
    versus: VersusSpec | None,
    eval_dataset: EvalDataset | None = None,
    *,
    allow_pruned: bool = False,
) -> tuple[RunPair | None, dict[str, str] | None]:
    """The other run's pair and its lineage relation, with its team set checked; (None, None)
    without ``versus``."""
    if versus is None:
        return None, None
    pair = _versus_pair(run_dir, config, versus, eval_dataset, allow_pruned=allow_pruned)
    relation = versus_relation(run_dir, source, pair, allow_pruned=allow_pruned)
    teams = layout.read_json(pair.team_set)
    manifest = layout.read_json(pair.team_set.parent / layout.MANIFEST)
    if sha256_hex(jcs(teams)) != manifest.get("team_set_manifest_hash"):
        raise ProgressError("the other run's team-set.json differs from its manifest")
    return pair, relation


def _ablation_spec(
    run_dir: Path, config: RunConfig, source: _Source, *, allow_pruned: bool = False
) -> AblationSpec:
    """Generation 0's Preview (verified) with this generation's Battle, and the random Preview."""
    first = _own_source(run_dir, config, 0, allow_pruned=allow_pruned)
    return AblationSpec(
        0,
        first.preview,
        policy_id(first.preview, source.battle, "argmax", features=features_hash(config)),
        policy_id(RANDOM_PREVIEW_POLICY, source.battle, "argmax", features=features_hash(config)),
    )


def _versus_part(
    record: dict[str, Any],
    relation: dict[str, str] | None = None,
    spec: VersusSpec | None = None,
) -> dict[str, Any]:
    """The head-to-head header: the other run, the games, the label and the lineage relation.

    With ``--versus-engine-data`` it also names that table's hash (display only, #1306)."""
    found = [m for m in record["matches"] if m["opponent"]["kind"] == "run"]
    if not found:
        return {}
    opponent = found[0]["opponent"]
    return {
        "head_to_head": {
            "label": CROSS_RUN_LABEL,
            "run_id": opponent["run_id"],
            "generation": opponent["generation"],
            "games_per_match": record["plan"]["run_games_per_match"],
            "lineage": relation,
        }
        | (
            {}
            if spec is None or spec.engine_data is None
            else {
                "engine_data_hash": GameData.from_table(
                    json.loads(spec.engine_data.read_text(encoding="utf-8"))
                ).engine_data_hash
            }
        )
    }


def _with_run_mode(
    config: RunConfig, modes: Sequence[ExtraMode], alone: bool
) -> tuple[ExtraMode, ...]:
    """``modes`` plus the mode the run trains in (ADR-023 section 1, Evaluation).

    A run that declares ``generation.play`` adds the sample at that temperature to argmax and
    sample (temperature 1), with no ``--modes`` flag, unless the evaluation is played alone
    (the Preview ablation and the search candidate take one mode, so none is added) or the
    flag already names it. A run without the field gets exactly the modes asked for.
    """
    tau = config.generation.temperature_ppm
    if tau is None or alone:
        return tuple(modes)
    declared = ExtraMode(temperature_ppm=tau)
    return tuple(modes) if declared in modes else (*modes, declared)


def _play_modes(
    modes: Sequence[ExtraMode], source: _Source, config: RunConfig, other: RunPair | None
) -> tuple[PlayMode, ...]:
    """The extra modes with their policy ids: the candidate's pair and, head to head, the other
    run's pair, each in the mode (the TS side checks nothing: it plays what it is given)."""
    return tuple(
        PlayMode(
            m,
            policy_id(
                source.preview,
                source.battle,
                "sample",
                temperature_ppm=m.temperature_ppm,
                truncation=m.truncation,
                features=features_hash(config),
            ),
            None if other is None else _extra_id(m, other, None),
        )
        for m in modes
    )


def _modes_status(record: dict[str, Any], asked: Sequence[ExtraMode]) -> dict[str, Any]:
    """Says when a committed record lacks extra modes asked for (it is never rewritten)."""
    held = {m for m in map(match_extra, record["matches"]) if m is not None}
    missing = [m.name for m in asked if m not in held]
    if not missing:
        return {}
    return {
        "modes": "missing: " + ", ".join(missing) + " (committed without them; "
        "evaluate into a new --progress-dir to add them)"
    }


def _gap_part(record: dict[str, Any]) -> dict[str, Any]:
    """The play-mode gap rows (ticket #1042), derived: absent for a record with nothing to compare
    (a Preview ablation or a search record plays one mode)."""
    gap = play_mode_gap(record)
    return {"play_mode_gap": gap} if gap.get("rows") or "status" in gap else {}


def _ablation_part(record: dict[str, Any]) -> dict[str, Any]:
    """The Preview ablation's scores and paired differences, when the record is one."""
    found = ablation_summary(record)
    return {"ablation": found} if found else {}


def _previous_status(record: dict[str, Any], generation: int) -> str:
    """Says what the record holds of the previous-generation matches, in words for the operator."""
    if generation == 0:
        return "none: generation 0 has no previous generation"
    if any(m["opponent"]["kind"] == "previous" for m in record["matches"]):
        return "played"
    return (
        "none: previous-generation matches are opt-in (--previous-matches); a committed "
        "generation is never rewritten, so evaluate into a new --progress-dir to add them"
    )


def _anchor_status(
    record: dict[str, Any], wanted: Sequence[int], skipped: Sequence[int] = ()
) -> str:
    """Says which anchors the record holds, and which asked for are missing."""
    held = sorted(
        {
            m["opponent"]["generation"]
            for m in record["matches"]
            if m["opponent"]["kind"] == "anchor"
        }
    )
    missing = [a for a in wanted if a not in held]
    text = "played: " + ", ".join(f"g{a}" for a in held) if held else "none requested or played"
    if missing:
        text += (
            "; missing: "
            + ", ".join(f"g{a}" for a in missing)
            + " (committed without them; evaluate into a new --progress-dir to add them)"
        )
    if skipped:
        text += "; skipped (not earlier than this generation): " + ", ".join(
            f"g{a}" for a in skipped
        )
    return text


def committed_generations(run_dir: Path) -> list[int]:
    newest = layout.latest_complete(run_dir)
    return [] if newest is None else list(range(newest.generation + 1))


def scheduled_generations(run_dir: Path) -> list[int]:
    """The generations ``--all`` evaluates: multiples of ``SCHEDULE_EVERY``, 0 included."""
    return [g for g in committed_generations(run_dir) if g % SCHEDULE_EVERY == 0]


__all__ = [
    "CROSS_RUN_LABEL",
    "DAMAGE_AWARE_LABEL",
    "DAMAGE_AWARE_VERSIONS",
    "DEFAULT_ANCHOR_GAMES",
    "DEFAULT_DAMAGE_AWARE_BUDGET_MINUTES",
    "DEFAULT_RUN_GAMES",
    "RELATED_LABEL",
    "SCHEDULE_EVERY",
    "AblationSpec",
    "AnchorPair",
    "NodeProgressPlayer",
    "ProgressError",
    "ProgressPlayer",
    "ProgressRecordError",
    "ProgressRequest",
    "RunPair",
    "VersusSpec",
    "committed_generations",
    "progress_generation",
    "progress_root",
    "scheduled_generations",
    "summary_of",
    "verify_progress_dir",
    "versus_relation",
]
