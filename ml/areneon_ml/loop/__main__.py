"""``python -m areneon_ml.loop``: the training loop of one run directory.

* ``run``: continue the run in ``--run-dir`` until ``--generations`` generations are
  committed. A directory with committed generations is resumed from the last one; an
  unfinished generation is discarded and replayed. Prints one JCS JSON line.
* ``inspect``: write the training-data inspector's static pages (teams and games) for a run; with
  ``--resimulate G:K``, instead one engine re-simulation page of a played game (omniscient, local).
* ``replay``: write graphical replay pages of training games (each game's two own channels), or
  with ``--progress-dir`` of stored progress games (the omniscient view, for local use).
* ``import-clone``: copy a cloning run's checkpoints and records (``learner clone`` output) into a
  run directory, so a run config with ``warm_start`` can start generation 0 from them (ADR-010
  erratum A2). Never fetched: the clone directory is a local path. Prints the ids by role.
  ``--roles battle`` imports the Battle checkpoint and record alone (a Battle-only warm start).
* ``start-point``: print the ``start_from`` block for a run config that starts from a stored
  generation of an earlier run. ``import-start-point`` copies what that block names into the new
  run directory. The earlier run is only read.
* ``import-teacher``: copy a teacher TrainingSet's ``stream.jsonl`` and ``training-set.json`` into
  ``<run dir>/teacher/<hash>/``, so a run config with ``ppo.imitation`` can read them (ADR-010
  erratum A11.3). Never fetched; checked against the manifest and the config; a rerun is a no-op.
* ``provenance``: write the run's CheckpointRecords and its sources registry into a
  directory, ready for ``python -m areneon_ml.checkpoint classify|independent``.
* ``report``: write the run dashboard (training curves and, with a progress root, the progress
  evaluation) as one offline HTML page.
* ``private-test``: for the owner, or an agent they have allowed it (else refused in an agent
  session, and on non-terminal stdio): one frozen
  pair on the owner's own teams, from both seats, counts and scores only, written under a private
  output root (ADR-015 erratum E1).
* ``progress``: the progress evaluation of a committed generation (ADR-017): its frozen pair
  against the scripted baselines (and, from generation 1, the previous generation's pair and,
  with ``--anchors``, fixed earlier generations) on the validation teams, written to
  ``<run-dir>.progress/``.
  A progress view, never the Training gate; the run directory is only read.

The learner runs in this process (``learner.device`` of the config: ``cpu``, or ``cuda``
from the separate GPU environment); the A1 games run in Node, whose policy worker uses
the Python named by ``--worker-python`` (CPU torch from the shipped closure). Exit 0 ok,
2 usage, 3 a refused configuration, directory or hash, 4 the simulator side failed.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import signal
import sys
import threading
from collections.abc import Iterator
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import Any

from areneon_contracts.backend_event import BackendEventError
from areneon_contracts.contracts import ContractError, jcs
from areneon_contracts.native_check_result import NativeCheckResultError

from areneon_ml.checkpoint.files import CheckpointFileError
from areneon_ml.checkpoint.provenance import ProvenanceError
from areneon_ml.checkpoint.record import RecordError
from areneon_ml.inspector.command import inspect_run
from areneon_ml.inspector.progress_replay_command import replay_progress
from areneon_ml.inspector.readers import InspectError, refuse_population
from areneon_ml.inspector.replay_command import Selection, parse_games, replay_games
from areneon_ml.inspector.resimulate import node_runner
from areneon_ml.inspector.resimulate_command import parse_target, resimulate_game
from areneon_ml.learner.__main__ import MAX_MICRO_BATCH
from areneon_ml.learner.config import RunConfig, RunConfigError, read_run_config
from areneon_ml.learner.data import LearnerDataError
from areneon_ml.learner.early import DEFAULT_LIMIT_MB
from areneon_ml.learner.state import LearnerStateError
from areneon_ml.learner.trainer import LearnerError
from areneon_ml.loop import layout
from areneon_ml.loop.adoption import adoptable, export_run
from areneon_ml.loop.audit_schedule import ProgramFiles, worker_program
from areneon_ml.loop.backend_ledger import load_backend_ledger, routing_of
from areneon_ml.loop.driver import ConfigRefusedError, Loop, LoopError, population_learner_steps
from areneon_ml.loop.games_overlap import CALLS_AHEAD, GamesOverlap
from areneon_ml.loop.learner_profile import LearnerProfileError, warn_of_another_machine
from areneon_ml.loop.learner_profile import read_profile as read_learner_profile
from areneon_ml.loop.machine_sizes import (
    NAMES,
    Found,
    Needs,
    Settled,
    SizesError,
    allowed_memory_mb,
    allowed_processors,
    settle,
)
from areneon_ml.loop.metrics import MetricsError
from areneon_ml.loop.native_check_rule import NativeCheckRuleError
from areneon_ml.loop.native_eligible import native_wave_refusals
from areneon_ml.loop.native_install import (
    NativeInstallError,
    check_service_python,
    check_unit_gpus,
    check_worker_build,
)
from areneon_ml.loop.native_profile import (
    AUTO,
    MACHINE_SIZES,
    NativeProfile,
    ProfileError,
    Start,
    check_seat_shadow,
    machine_differences,
    read_machine,
    read_profile,
    service_record,
    speed_environment,
)
from areneon_ml.loop.native_run import (
    DEFAULT_WRITERS,
    NativeRun,
    NativeStandingError,
    summary_dir,
)
from areneon_ml.loop.native_service import (
    MAX_THREADS,
    MAX_UNITS,
    MAX_WORKERS,
    SERVICE_COMMAND,
    WAVE_HOST_COMMAND,
    ServiceCommandError,
    features_file,
    profiled_flags,
    service_command,
    sheet_flags,
)
from areneon_ml.loop.own_model_check import (
    DROPPED,
    OwnModelCheckError,
    declare_check,
    drop_check,
    record_check,
)
from areneon_ml.loop.play import FEATURES_CONFIG, SHEET_CONFIG, NodePlayer, PlayError
from areneon_ml.loop.population import PopulationLoop
from areneon_ml.loop.records import features_hash
from areneon_ml.loop.share import run_loop_share
from areneon_ml.loop.start_point import StartPointError
from areneon_ml.loop.start_point_import import describe, import_start_point, write_block
from areneon_ml.loop.state_rows import older_set_words
from areneon_ml.loop.switch_backend import SwitchError, switch_backend
from areneon_ml.loop.teacher import import_teacher
from areneon_ml.loop.warm_start import WarmStartError, import_clone
from areneon_ml.model.encoder import encoder_version
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.network import ROLES
from areneon_ml.private.owner_session import OwnerSessionError
from areneon_ml.private.private_root import PrivateRootError
from areneon_ml.private.private_run import (
    PrivateRunError,
    ReportPlaceError,
    guarded_report,
    guarded_run,
    is_private_run,
    play_script,
)
from areneon_ml.private.private_test import PrivateTestRequest, private_test_main
from areneon_ml.progress import evaluation_key as evaluation_key_option
from areneon_ml.progress.best_response import (
    MODES,
    OWN_RULES,
    BestResponseError,
    BestResponseRequest,
    best_response,
)
from areneon_ml.progress.eval_dataset import EvalDatasetError
from areneon_ml.progress.eval_dataset import add_arguments as eval_dataset_arguments
from areneon_ml.progress.eval_dataset import from_values as eval_dataset_from
from areneon_ml.progress.looks import Look, LookError, append_look, looks_path
from areneon_ml.progress.modes import ModeError, parse_modes
from areneon_ml.progress.public_test import SIDES, PublicTestRequest, run_public_test
from areneon_ml.progress.records import ProgressRecordError
from areneon_ml.progress.run import (
    DAMAGE_AWARE_VERSIONS,
    DEFAULT_ANCHOR_GAMES,
    DEFAULT_DAMAGE_AWARE_BUDGET_MINUTES,
    DEFAULT_GAMES,
    DEFAULT_RECORD_GAMES,
    DEFAULT_RUN_GAMES,
    ORDINARY_MATCHES,
    SCHEDULE_EVERY,
    NodeProgressPlayer,
    ProgressError,
    VersusSpec,
    progress_generation,
    progress_root,
    scheduled_generations,
)
from areneon_ml.progress.scripted import ARMS as SCRIPTED_ARMS
from areneon_ml.progress.scripted import ScriptedError, ScriptedRequest, scripted_h2h
from areneon_ml.report.command import report_run
from areneon_ml.report.dominated import progress_diagnostics
from areneon_ml.report.situational import SituationalError
from areneon_ml.report.situational_run import situational_generation

#: The most routed Showdown game processes a native wave run budgets (ADR-032 section 1).
MAX_ROUTED = 8
#: The most parts each check after the games is divided into.
MAX_CHECK_PROCESSES = 8
EXIT_REFUSED = 3
EXIT_PLAY = 4
#: ``run`` only: a fault that is not a refusal of the config, so another try may pass.
EXIT_FAULT = 5
REPO = Path(__file__).resolve().parents[3]


def _workers(text: str) -> int | str:
    """A positive count, or ``auto``."""
    return text if text == "auto" else _positive(text)


def _size(text: str) -> int | str:
    """A count that is checked later, or ``auto``."""
    return text if text == AUTO else int(text)


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _micro_batch(text: str) -> int:
    """1 to the run-metrics contract's cap, so a too-large value fails at parse time."""
    value = _positive(text)
    if value > MAX_MICRO_BATCH:
        raise argparse.ArgumentTypeError(f"must be at most {MAX_MICRO_BATCH}")
    return value


def _add_private_test_parser(
    commands: Any,
) -> None:
    """The ``private-test`` command (owner only)."""
    private = commands.add_parser(
        "private-test",
        help="OWNER ONLY: measure a frozen pair on your own teams (counts and scores only)",
    )
    private.add_argument("--run-dir", type=Path, required=True)
    private.add_argument("--generation", type=int, required=True)
    private.add_argument(
        "--out-root",
        type=Path,
        required=True,
        help="an existing 0700 directory with a private-data path segment: the record goes there",
    )
    private.add_argument("--engine-data", type=Path, required=True)
    private.add_argument("--source", choices=("staging", "snapshot", "dataset"), required=True)
    private.add_argument("--subset", choices=("all", "holdout"), default="all")
    private.add_argument(
        "--teams-dir", type=Path, default=REPO / "private-data" / "teams", help="source staging"
    )
    private.add_argument(
        "--snapshots-dir",
        type=Path,
        default=REPO / "private-data" / "snapshots",
        help="source snapshot: the verified local copies",
    )
    private.add_argument("--snapshot-hash", help="source snapshot: the pinned snapshot hash")
    private.add_argument("--salt-file", help="a salt file of the out root, to repeat a test")
    private.add_argument("--max-pairs", type=_positive, help="play only this many pairs")
    private.add_argument("--damage-aware", action="store_true", help="also play damage-aware@v1")
    private.add_argument("--damage-aware-budget-minutes", type=_positive, default=None)
    private.add_argument("--opponent-run-dir", type=Path, help="another frozen pair as opponent")
    private.add_argument("--opponent-generation", type=int)
    private.add_argument("--node", default="node", help="the node executable")
    private.add_argument("--worker-python", default=sys.executable, help="CPU torch worker python")


def _add_public_test(commands: Any) -> None:
    """The ``public-test`` command."""
    test = commands.add_parser(
        "public-test", help="measure a frozen pair on a snapshot of public tournament teams"
    )
    test.add_argument("--run-dir", type=Path, required=True)
    test.add_argument("--generation", type=int, required=True)
    test.add_argument("--engine-data", type=Path, required=True)
    test.add_argument("--snapshot-hash", required=True)
    test.add_argument("--snapshots-root", type=Path, default=REPO / ".tmp" / "public-teams")
    test.add_argument("--side", choices=SIDES, default="all")
    test.add_argument("--max-pairs", type=_positive, help="at most this many pairs of each part")
    test.add_argument("--opponent-run-dir", type=Path, help="another frozen pair as opponent")
    test.add_argument("--opponent-generation", type=int)
    test.add_argument("--out", type=Path, required=True, help="the record goes there; not public")
    test.add_argument("--node", default="node", help="the node executable")
    test.add_argument("--worker-python", default=sys.executable, help="CPU torch worker python")


def _public_test(args: argparse.Namespace) -> dict[str, object]:
    named = {k: v for k, v in vars(args).items() if k != "command"}
    return run_public_test(PublicTestRequest(**named, repo=REPO))


def _add_beside_checks(run: argparse.ArgumentParser) -> None:
    """What may be done while a generation's last checks still run."""
    run.add_argument(
        "--load-beside-checks",
        action="store_true",
        help="with --early-load-workers: read the generation's stream while its games are still "
        "checked against Showdown and its decisions scored again, not after (operational: nothing "
        "trains before both have passed, and every hash is the same)",
    )
    run.add_argument(
        "--train-beside-checks",
        action="store_true",
        help="with --load-beside-checks: make the learner's update while those checks still run. "
        "Its result stays in memory until they have passed and is thrown away when one fails "
        "(default: off; operational: every hash is the same)",
    )
    run.add_argument(
        "--train-before-stream",
        action="store_true",
        help="with --train-beside-checks: start the update when the generation's last game is "
        "finished, before its stream is written. It is thrown away as well when the stream does "
        "not hold exactly the bytes it was made from (default: off; operational: every hash is "
        "the same)",
    )
    run.add_argument(
        "--hand-over-early",
        action="store_true",
        help="with --train-before-stream: take the early load workers' results over while games "
        "are still played, so that the update starts sooner after the last one (default: off; "
        "operational: every hash is the same)",
    )
    run.add_argument(
        "--keep-loaders",
        action="store_true",
        help="with --early-load-workers: start these workers once and give them one generation "
        "after another, instead of starting new ones for each (default: off; operational: every "
        "hash is the same; workers that did not hand over whole are replaced)",
    )
    run.add_argument(
        "--share-loader-memory",
        action="store_true",
        help="with --early-load-workers: read these workers' results in memory they share with the "
        "learner's process, instead of through a pipe (default: off; operational: every hash is "
        "the same)",
    )
    run.add_argument(
        "--hash-beside-training",
        action="store_true",
        help="flush and hash the generation's files in another process while the learner trains, "
        "so that the commit after the training is short (default: off; operational: every file and "
        "hash is the same; a file that changed since is hashed again)",
    )
    run.add_argument(
        "--learner-ready-actions",
        action="store_true",
        help="with --learner-shared-parts and --learner-resident-mb: find the different slot "
        "actions of every decision once, when the decisions are put on the device, not in each "
        "pass (operational: the weights, checkpoints and reports are the same bytes; takes a part "
        "of the resident memory, and is left out where that does not fit)",
    )


def _add_native_switches(run: argparse.ArgumentParser) -> None:
    """What a native generation may do otherwise with the same outcome."""
    run.add_argument(
        "--work-out-sizes-again",
        action="store_true",
        help="for a run with a size that is auto (--early-load-workers, --check-processes, "
        "--rows-check-threads, or in its --native-profile): work those sizes out from the machine "
        "of this start. Without it a run keeps the ones in native/sizes.json, also on another "
        "machine. They change how fast a run is and nothing it computes",
    )
    run.add_argument(
        "--writer-threads",
        action="store_true",
        help="with --native-wave: write each finished native game on a thread of its writer's own, "
        "not in turns on the thread that plays (operational; the same files are written, the same "
        "things are checked and the same things fail; each thread takes memory; not for a pair "
        "that reads the opponent sheet, and only with one play unit)",
    )
    run.add_argument(
        "--all-games-at-once",
        action="store_true",
        help="with --native-workers: a game worker has all its games in flight at once, up to its "
        "slots, not half of them, so that fewer and larger calls go to the GPU (default: off; "
        "operational: every game and hash is the same; a worker takes more memory)",
    )
    run.add_argument(
        "--halves-go-on",
        action="store_true",
        help="with --native-workers: once every game has started, each half of a worker's games "
        "works out its next questions right after its moves, and does not wait for its turn "
        "(default: off; operational: every game and hash is the same)",
    )
    run.add_argument(
        "--calls-ahead",
        type=int,
        choices=CALLS_AHEAD,
        default=1,
        help="with --native-workers: how many calls are on their way to the GPU at once. With 2 "
        "the service prepares the next one while the GPU works (default: 1; operational: every "
        "answer, game and hash is the same; the service takes more memory)",
    )
    run.add_argument(
        "--keep-writer-threads",
        action="store_true",
        help="with --writer-threads: keep those threads from round to round, so each starts once "
        "in a play session, and let them read the finished games' records themselves (operational; "
        "the same files are written, the same things are checked and the same things fail; their "
        "memory is taken for the whole session)",
    )
    run.add_argument(
        "--early-checks",
        action="store_true",
        help="with --parallel-checks: start the processes that score decisions again, and with "
        "--check-processes above 1 the replays against Showdown, when the last native game is "
        "written, not after the training stream (operational; the same games and decisions are "
        "checked and the same things fail; only with one play unit)",
    )
    run.add_argument(
        "--rescore-every-graph",
        action="store_true",
        help="with --native-wave: score at least 32 decisions of each inference graph a generation "
        "used again, on top of the 1%% of all its decisions (operational; more is checked and "
        "nothing else changes; about 2 to 4 s a generation of 2,304 games on an L4, calculated)",
    )


def _add_run(commands: Any) -> None:  # noqa: PLR0915
    """The ``run`` command and its operational flags."""
    run = commands.add_parser("run", help="play, train and freeze generations")
    run.add_argument("--config", type=Path, required=True, help="a TrainingRunConfig JSON file")
    run.add_argument("--run-dir", type=Path, required=True)
    run.add_argument("--engine-data", type=Path, required=True)
    run.add_argument("--generations", type=int, required=True, help="generations to have committed")
    run.add_argument("--node", default="node", help="the node executable")
    run.add_argument(
        "--worker-python",
        default=sys.executable,
        help="the Python for the policy worker: CPU torch from the shipped closure",
    )
    run.add_argument(
        "--policy-workers",
        type=_positive,
        default=None,
        help="policy worker processes per game process (default 1, or the native profile's; "
        "operational: the generation's files are the same for any number)",
    )
    run.add_argument(
        "--game-processes",
        type=_positive,
        default=1,
        help="Node processes sharing a generation's games, each with --policy-workers workers "
        "(operational: the generation's files are the same for any number)",
    )
    run.add_argument(
        "--max-concurrent-starts",
        type=_positive,
        default=None,
        help="policy workers starting (handshaking) at once across all game processes; passed "
        "to the play script only when given (its default is 2; operational: the generation's "
        "files are the same for any number)",
    )
    run.add_argument(
        "--no-memory-guard",
        action="store_true",
        help="skip the check that the game processes fit the memory available (MemAvailable + "
        "swap against an estimate per process; operational, for experts: see "
        "docs/training-run.md, sizing a run to a machine)",
    )
    run.add_argument(
        "--generation-timeout-minutes",
        type=_positive,
        default=180,
        help="wall-clock limit of one generation's play phase: past it the Node process tree "
        "is killed and the generation fails, nothing committed (operational: the generation's "
        "files are the same for any limit; default 180)",
    )
    run.add_argument(
        "--backend-ledger",
        type=Path,
        default=None,
        help="the root ledger (the admission lines form) of the run's native battle backend: "
        "required exactly when the config declares generation.backends; its hash, backend "
        "version, tier and routing must be what the config says (ADR-031 erratum E31.1)",
    )
    run.add_argument(
        "--journaled-heads",
        type=Path,
        default=None,
        help="the chain heads ({seq, hash} list, JSON) the owner journaled outside the run: "
        "required once the run log holds an owner clear of tainted generations",
    )
    run.add_argument(
        "--native-wave",
        action="store_true",
        help="play the natively routed games of each generation with the batched wave loop "
        "(ADR-032): needs the native battle backend and a run the loop's predicate admits "
        "(no opponent sheet, belief features, sheet regimes, search labels)",
    )
    run.add_argument(
        "--unaudited-experiment",
        action="store_true",
        help="let a run with a native battle backend play without --native-wave, where no tensor "
        "audit compares what the policy saw natively with the reference encoder: for experiments "
        "and comparisons only, no pair of such a run may be adopted",
    )
    run.add_argument(
        "--native-routed",
        type=int,
        default=None,
        help="with --native-wave: the routed Showdown game processes budgeted beside the wave, "
        "0 to 8 (operational; default: the play script's 4)",
    )
    run.add_argument(
        "--parallel-checks",
        action="store_true",
        help="with --native-wave: after each generation's games, run the check against "
        "Showdown, the re-score of a sample of decisions and, for a pair that reads damage rows, "
        "the check of a sample of those rows at the same time, not one after the other "
        "(operational; all must still pass before anything trains)",
    )
    run.add_argument(
        "--early-start-check",
        action="store_true",
        help="with --native-workers: let the inference service load and check the next pair while "
        "the generation that made it is written and committed, not after (operational; no game "
        "starts before the commit and a passed check)",
    )
    run.add_argument(
        "--next-round-early",
        action="store_true",
        help="with --native-workers and ppo.rounds_behind in the run config: play the games of the "
        "next generation while this one is checked and trained on (operational; they are kept "
        "only if this one changed nothing that they were played on, else played again)",
    )
    run.add_argument(
        "--check-processes",
        type=_size,
        default=1,
        help="with --native-wave: how many threads replay the games of the check against Showdown "
        "beside each other, how many processes score the sample of decisions again and how many "
        "threads check the sample of damage rows, for a pair that reads them "
        f"(1 to {MAX_CHECK_PROCESSES}; default 1; operational; the same games and decisions are "
        "checked and the same things fail; each further one takes memory)",
    )
    run.add_argument(
        "--rows-check-threads",
        type=_size,
        default=None,
        help="with --parallel-checks, for a pair that reads damage rows: check the sample of those "
        "rows on this many threads of its own, from the moment the last native game is written, "
        "not after the training stream "
        f"(1 to {MAX_CHECK_PROCESSES}; operational; default: --check-processes threads after the "
        "stream; the same rows are checked and the same things fail; each thread takes memory)",
    )
    _add_native_switches(run)
    run.add_argument(
        "--native-workers",
        type=int,
        default=None,
        help="with --native-wave: play the native games on one inference service and this many "
        "Rust game workers, started once for the run and given each generation's weights "
        f"(1 to {MAX_WORKERS}; operational; ARENEON_WAVE_SERVICE_COMMAND names the service; "
        "default: the in-process wave host)",
    )
    run.add_argument(
        "--native-threads",
        type=int,
        default=None,
        help="with --native-wave: the native engine's threads, shared by the workers "
        f"(1 to {MAX_THREADS}; operational; default: the play script's budget)",
    )
    run.add_argument(
        "--native-units",
        type=int,
        default=1,
        help="with --native-workers: play each native generation with this many play units, each "
        "a process with its own inference service, workers and GPU "
        f"(1 to {MAX_UNITS}; operational: the same bytes for any number, which may differ at "
        "every start; --native-workers and --native-threads are for each unit; default: 1)",
    )
    run.add_argument(
        "--native-profile",
        type=Path,
        default=None,
        help="play the native games on the inference service with the settings of this file "
        "(config/native-play/<name>.json: workers, threads, slots, policy workers), the same file "
        "the throughput launcher reads; instead of --native-workers and --native-threads",
    )
    run.add_argument(
        "--unmeasured-native-settings",
        action="store_true",
        help="allow a --native-wave run whose learner is on a GPU without --native-profile: its "
        "settings are then typed by hand and no speed test describes the run",
    )
    run.add_argument(
        "--switch-native-profile",
        action="store_true",
        help="continue a run on the inference service with another profile than the one that "
        "played its generations: refused without this flag, and recorded in native/profile.json",
    )
    run.add_argument(
        "--switch-play-host",
        action="store_true",
        help="continue a run with another native host than the one that played its generations "
        "(--native-wave, --native-workers and --per-generation-process choose it): refused "
        "without this flag, and recorded in native/host.json with the first generation of the "
        "new host",
    )
    run.add_argument(
        "--load-processes",
        type=_workers,
        default=1,
        help="worker processes that check and encode a generation's stream in the load phase, "
        "or 'auto': sized at each load phase from the usable cores (half, at most 16) and the "
        "memory available at that moment (an estimate), capped by --load-memory-mb (default 1; "
        "operational: the trajectories and every hash are the same for any number; each worker "
        "adds its piece's tensors to memory while it runs, see docs/training-run.md)",
    )
    run.add_argument(
        "--learner-profile",
        type=Path,
        default=None,
        help="train with the settings of this file (config/learner/<name>.json), instead of "
        "--learner-micro-batch, --learner-resident-mb, --learner-shared-parts and "
        "--early-load-workers",
    )
    run.add_argument(
        "--learner-shared-parts",
        action="store_true",
        help="score a Battle minibatch's real candidates alone and compute each different slot "
        "action of a decision once: less work and memory for the same function, but the weights "
        "round differently, as with another micro-batch (default: off; training only; not with "
        "CUDA graphs; recorded in metrics/g*.json)",
    )
    run.add_argument(
        "--switch-learner-path",
        action="store_true",
        help="allow a run that goes on to change --learner-shared-parts",
    )
    run.add_argument(
        "--early-load-workers",
        type=_workers,
        default=0,
        help="encode finished games in this many worker processes while others are still played, "
        "so that the load phase finds them ready (default: off; for a run with natively played "
        "games; operational: the trajectories and every hash are the same; metrics/g*.json "
        "counts what was used and why the rest was not)",
    )
    _add_beside_checks(run)
    run.add_argument(
        "--early-load-mb",
        type=_positive,
        default=DEFAULT_LIMIT_MB,
        help="the memory the results of --early-load-workers may take in all, in MB (each worker "
        "takes up to 400 MB beside it); above it the rest is read in the load phase "
        "(default %(default)s)",
    )
    run.add_argument(
        "--no-teacher-prefetch",
        action="store_true",
        help="fetch the teacher draw of ppo.imitation in the train phase, not while the "
        "generation plays (operational: the files are the same bytes either way; the prefetch "
        "holds the draw of every member, about a quarter more than needed, in memory from the "
        "play on and runs its workers beside the play)",
    )
    run.add_argument(
        "--learner-micro-batch",
        type=_micro_batch,
        default=None,
        help="run each learner minibatch through the network in chunks of at most this many "
        "decisions, accumulating the gradient (operational, not a config field: it bounds the "
        "activation memory, e.g. 64 on a 16 GB card; the gradients equal the single pass's up "
        "to float rounding, so a run is reproducible only for the same value; default: one "
        "pass; recorded in metrics/g*.json)",
    )
    run.add_argument(
        "--keep-records",
        action="store_true",
        help="before each generation, copy the native event log and the run's native records to "
        "<run-dir>.records/, so that a results push that starts late still finds them as they were "
        "(operational: no file of the run changes; the push deletes the copies it has stored)",
    )
    run.add_argument(
        "--learner-cuda-graphs",
        action="store_true",
        help="replay the learner's micro-batch steps and no-gradient scoring passes as CUDA "
        "graphs, as the run config's learner.cuda_graphs does (operational: the weights, "
        "checkpoints and reports are the same bytes as the eager path's, so it may be turned on "
        "for a run in progress; needs learner.device cuda and --learner-micro-batch)",
    )
    run.add_argument(
        "--learner-resident-mb",
        type=_positive,
        default=None,
        help="hold a role's decisions on the learner's device when they fit this many MB and "
        "gather each minibatch there instead of collating and copying it (operational: the "
        "batches, gradients, checkpoints and reports are the same bytes as without it; "
        "a role that does not fit keeps the default path)",
    )
    run.add_argument(
        "--load-memory-mb",
        type=_positive,
        help="cap the memory the load workers may add (about 400 MB each): fewer workers run "
        "when --load-processes would not fit (operational)",
    )
    run.add_argument(
        "--profile",
        action="store_true",
        help="time the phases and the processes of each generation and record the result in "
        "its metrics file, under 'profile' (operational and outside every hash: the "
        "generation's files are the same; docs/training-run.md, P0 measurement)",
    )
    run.add_argument(
        "--batch-seam",
        action="store_true",
        help="advance the games of a wave in lockstep: their feature builds are answered through "
        "one batched mechanics call and their policy queries are issued together (ADR-030 step 1; "
        "operational: the generation's files are the same with it and without it; each game "
        "process writes its batch-size counts to its stderr)",
    )
    run.add_argument(
        "--session-start-minutes",
        type=_positive,
        help="how long the play session may take to print its first line (the run's set-up: "
        "config, engine, team pool); default: --generation-timeout-minutes (operational)",
    )
    run.add_argument(
        "--per-generation-process",
        action="store_true",
        help="start one play process for each generation instead of keeping one play session "
        "for the run (the comparison path; operational: the generation's files are the same "
        "bytes either way; a population run and a GPU-inference run always do)",
    )
    run.add_argument(
        "--inference-worker-python",
        help="for a run whose config says generation.inference.device: the Python of the unshipped "
        "ml/gpu-env environment (CUDA torch) its play workers start from (ADR-030 step 4; the "
        "batch-1 control worker of the divergence measure stays on --worker-python)",
    )
    run.add_argument(
        "--inference-cpu",
        action="store_true",
        help="rollback of a GPU-inference run: its play workers start on their CPU path "
        "(operational: the stated setting and the policy id are unchanged; counted in each "
        "generation's run metrics, under inference_device)",
    )
    run.add_argument(
        "--node-heap-mb",
        type=_positive,
        help="cap each Node game process's heap (--max-old-space-size, MB); 640 keeps a "
        "game process near 0.6 GB (operational: the generation's files are the same; see "
        "docs/training-run.md, sizing a run to a machine)",
    )


def _add_scripted_parser(commands: Any) -> None:
    """The ``scripted-h2h`` command (ADR-025 section 13): two scripted baselines."""
    scripted = commands.add_parser(
        "scripted-h2h",
        help="two scripted baselines against each other on validation pairs, both seats",
    )
    scripted.add_argument(
        "--config",
        type=Path,
        required=True,
        help="a TrainingRunConfig: run key, format, caps, team dataset",
    )
    scripted.add_argument("--arm-a", choices=SCRIPTED_ARMS, required=True)
    scripted.add_argument("--arm-b", choices=SCRIPTED_ARMS, required=True)
    scripted.add_argument(
        "--pairs", type=_positive, required=True, help="validation pairs; 2 x pairs games"
    )
    scripted.add_argument(
        "--out", type=Path, required=True, help="a new directory; never overwritten"
    )
    eval_dataset_arguments(scripted)
    scripted.add_argument(
        "--game-processes",
        type=_positive,
        default=1,
        help="parallel game processes; the result does not depend on it",
    )
    scripted.add_argument(
        "--wall-time-cap-minutes",
        type=_positive,
        help="a run that passes it fails as a gate and commits nothing",
    )
    scripted.add_argument(
        "--looks", type=Path, help="the validation look log (default <out>.looks.jsonl)"
    )
    scripted.add_argument("--node", default="node")


def _add_best_response_parser(commands: Any) -> None:
    """The ``best-response`` command (ADR-029 section 2): BRG, the blind control and the room R."""
    parser = commands.add_parser(
        "best-response",
        help="evaluation-only responder against a frozen pair: best-response gain, the blind "
        "control, the exploitation margin and the room for the table (both seats)",
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--generation", type=int, required=True, help="the committed generation")
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument(
        "--pairs", type=_positive, required=True, help="validation pairs; 2 x pairs games per arm"
    )
    parser.add_argument(
        "--worlds", type=_positive, required=True, help="opponent teams sampled per decision"
    )
    parser.add_argument(
        "--k-own", type=_positive, required=True, help="the responder's own strategies"
    )
    parser.add_argument("--own-rule", choices=OWN_RULES, required=True)
    parser.add_argument(
        "--leaf", required=True, help="first-request or rollout:<turns> (the payoff table's leaf)"
    )
    parser.add_argument(
        "--preview-budget-ms",
        type=_positive,
        default=3_600_000,
        help="the Team Preview latency budget of every game (the table is built inside it; "
        "default 3,600,000)",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="a new directory; never overwritten"
    )
    parser.add_argument("--engine-data", type=Path, required=True)
    parser.add_argument("--node", default="node", help="the node executable")
    parser.add_argument("--worker-python", default=sys.executable, help="CPU torch worker python")
    eval_dataset_arguments(parser)
    evaluation_key_option.add_argument(parser)
    parser.add_argument(
        "--looks", type=Path, help="the validation look log (default <out>.looks.jsonl)"
    )


def _add_owner_and_scripted_parsers(commands: Any) -> None:
    eval_dataset_arguments(commands.choices["progress"])
    evaluation_key_option.add_argument(commands.choices["progress"])
    _add_private_test_parser(commands)
    _add_public_test(commands)
    _add_scripted_parser(commands)
    _add_best_response_parser(commands)


class _WholeNames(argparse.ArgumentParser):
    """A parser, and its commands' parsers, that take no shortened option for the whole one."""

    def __init__(self, *args: Any, **options: Any) -> None:
        super().__init__(*args, **{"allow_abbrev": False, **options})


def _add_start_point_parsers(commands: Any) -> None:
    shown = commands.add_parser(
        "start-point", help="print the start_from block for a stored generation of an earlier run"
    )
    shown.add_argument("--earlier-run-dir", type=Path, required=True)
    shown.add_argument("--generation", type=int, required=True)
    shown.add_argument(
        "--fresh-optimiser",
        action="store_true",
        help="start Adam's moments at zero (default: they go on from the stored state)",
    )
    shown.add_argument(
        "--out",
        type=Path,
        help="write the block to this new file; for a run on your own teams, below private-data",
    )
    copied = commands.add_parser(
        "import-start-point", help="copy the start a run config names into a new run directory"
    )
    copied.add_argument("--earlier-run-dir", type=Path, required=True)
    copied.add_argument("--run-dir", type=Path, required=True)
    copied.add_argument(
        "--config", type=Path, required=True, help="the new run's config, with its start_from"
    )


def _parser() -> argparse.ArgumentParser:  # noqa: PLR0915
    parser = _WholeNames(prog="areneon_ml.loop")
    commands = parser.add_subparsers(dest="command", required=True)
    _add_run(commands)
    share = commands.add_parser(
        "loop-share",
        help="the loop share L of each profiled generation of a run (ADR-028 section 1); "
        "reads the metrics files only",
    )
    share.add_argument("--run-dir", type=Path, required=True)
    share.add_argument(
        "--generation", type=_generation_list, help="only these generations (e.g. 3,4)"
    )
    provenance = commands.add_parser("provenance", help="export the records and sources registry")
    provenance.add_argument("--run-dir", type=Path, required=True)
    provenance.add_argument("--out", type=Path, required=True)
    marking = provenance.add_mutually_exclusive_group()
    marking.add_argument(
        "--mark-refused",
        action="store_true",
        help="for a copy of any run: export it also when its newest pair may not be adopted, "
        "marked as with --not-for-adoption and with a warning; other exports are unchanged",
    )
    marking.add_argument(
        "--not-for-adoption",
        action="store_true",
        help="export a run with natively played games although its newest pair may not be adopted: "
        "the export says so, and is no evidence for adoption",
    )
    imported = commands.add_parser(
        "import-clone", help="copy a cloning run's checkpoints and records into a run directory"
    )
    imported.add_argument("--clone-dir", type=Path, required=True, help="a `learner clone` output")
    imported.add_argument("--run-dir", type=Path, required=True)
    imported.add_argument(
        "--roles",
        choices=("both", "battle"),
        default="both",
        help="`battle` imports only the Battle checkpoint and record, for a Battle-only "
        "warm_start (default: both)",
    )
    _add_start_point_parsers(commands)
    teacher = commands.add_parser(
        "import-teacher",
        help="copy a teacher TrainingSet's stream and manifest into a run directory "
        "(for ppo.imitation)",
    )
    teacher.add_argument("--stream-dir", type=Path, required=True, help="a `teacher-run` output")
    teacher.add_argument("--run-dir", type=Path, required=True)
    inspect = commands.add_parser(
        "inspect", help="write the training-data inspector's static pages"
    )
    inspect.add_argument("--run-dir", type=Path, required=True)
    inspect.add_argument(
        "--out", type=Path, help="default: <run-dir>.inspect/, beside the run directory"
    )
    inspect.add_argument("--node", default="node", help="the node executable")
    inspect.add_argument(
        "--resimulate",
        metavar="G:K",
        help="instead of the pages, re-run game K of generation G on the pinned engine and write "
        "its omniscient page under <out>/resimulations/ if both recorded channels are reproduced",
    )
    inspect.add_argument(
        "--engine-data",
        type=Path,
        help="with --resimulate: default is the committed export for the run's format",
    )
    report = commands.add_parser("report", help="write the run dashboard (one offline HTML page)")
    report.add_argument("--run-dir", type=Path, required=True)
    report.add_argument("--progress-dir", type=Path, help="a progress root (optional)")
    report.add_argument(
        "--out", type=Path, help="a .html file or a directory (default beside the run)"
    )
    report.add_argument("--inspect-dir", type=Path, help="an inspector output to link to")
    report.add_argument(
        "--allow-pruned",
        action="store_true",
        help="read-only: a generation older than the newest may lack its bulk files (stream.jsonl, "
        "learner-<g>.safetensors, episodes/, at the generation root or under members/<m>/), which "
        "the storage rule deletes after a run; every file present must still match its manifest, "
        "and the evaluated and the newest generation are always verified whole",
    )
    report.add_argument(
        "--situational",
        type=Path,
        help="a situational move-use summary (python -m areneon_ml.report.situational --out)",
    )
    switch = commands.add_parser(
        "switch-backend", help="play a run's next generations on Showdown, or natively again"
    )
    switch.add_argument("--run-dir", type=Path, required=True)
    switch.add_argument("--to", choices=("showdown", "native"), required=True)
    switch.add_argument(
        "--journal",
        type=_positive,
        default=None,
        help="the number of the journal note that holds the owner's decision (required with --to "
        "native). It is stored in the run's event log and does not prove who gave the command",
    )
    adopt = commands.add_parser(
        "adoptable", help="may a pair be adopted, as far as the engine that played it goes?"
    )
    adopt.add_argument("--run-dir", type=Path, required=True)
    adopt.add_argument("--generation", type=int, default=None, help="default: the newest")
    declare = commands.add_parser(
        "declare-check", help="say which model plays the check of the run's native engine, and when"
    )
    declare.add_argument("--run-dir", type=Path, required=True)
    declare.add_argument("--generation", type=_positive, required=True)
    declare.add_argument("--first-index", type=_positive, required=True)
    declare.add_argument("--last-index", type=_positive, required=True)
    declare.add_argument(
        "--campaign-commit", required=True, help="the checkout the campaign runs on"
    )
    declare.add_argument("--team-dataset-hash", required=True)
    drop = commands.add_parser(
        "drop-check", help="say why battles that were declared have no result"
    )
    drop.add_argument("--run-dir", type=Path, required=True)
    drop.add_argument("--first-index", type=_positive, required=True)
    drop.add_argument("--why", choices=DROPPED, required=True)
    drop.add_argument(
        "--last-index",
        type=_positive,
        default=None,
        help="the last battle that was played, added ones included (not with never-started)",
    )
    drop.add_argument(
        "--journal", type=_positive, required=True, help="the journal note that says what happened"
    )
    checked = commands.add_parser(
        "record-check", help="record the result of the check that was declared"
    )
    checked.add_argument("--run-dir", type=Path, required=True)
    checked.add_argument("--result", type=Path, required=True)
    progress = commands.add_parser("progress", help="progress evaluation of a committed generation")
    progress.add_argument("--run-dir", type=Path, required=True)
    progress.add_argument(
        "--allow-pruned",
        action="store_true",
        help="read-only: a generation older than the newest may lack its bulk files (stream.jsonl, "
        "learner-<g>.safetensors, episodes/, at the generation root or under members/<m>/), which "
        "the storage rule deletes after a run; every file present must still match its manifest, "
        "and the evaluated and the newest generation are always verified whole"
        + " (used for the head-to-head lineage check of both runs)",
    )
    progress.add_argument(
        "--only-match",
        choices=ORDINARY_MATCHES,
        help="play this match and nothing else, with the games the whole evaluation plays in it: "
        "a quarter of the time when only one result is read; not with an option that adds or "
        "changes matches; use a progress directory of its own",
    )
    progress.add_argument(
        "--situational",
        action="store_true",
        help="also run the situational move-use diagnostic (engine re-simulation of every stored "
        "game, minutes, nice 19): the summary goes to <progress root>.situational/ and its "
        "Protect and switch rates into the printed result. It runs after the generation is "
        "committed: a failure exits 3 with the progress record already in place, "
        "and a rerun is safe",
    )
    progress.add_argument(
        "--situational-history",
        action="store_true",
        help="with --situational, also the history rows (#1345: stall repeats, history-scaled "
        "power, parts that fail in every branch, conditional parts; a second feature build per "
        "decision); the summary is g<N>.history.json",
    )
    progress.add_argument(
        "--situational-max-games",
        type=int,
        help="at most this many stored games per match for --situational (the summary is "
        "g<N>.max<M>.json, so a capped run never overwrites a full one)",
    )
    which = progress.add_mutually_exclusive_group(required=True)
    which.add_argument("--generation", type=int, help="the generation to evaluate")
    which.add_argument(
        "--all",
        action="store_true",
        help=f"every committed generation whose number is a multiple of {SCHEDULE_EVERY} "
        "(0 included)",
    )
    progress.add_argument(
        "--games",
        type=int,
        default=DEFAULT_GAMES,
        help="games per match (even: every pair is played from both seats)",
    )
    progress.add_argument(
        "--record-games",
        type=int,
        help=f"games stored per match (default {DEFAULT_RECORD_GAMES}, at most --games)",
    )
    progress.add_argument(
        "--anchors",
        type=_generation_list,
        default=(),
        help="comma-separated earlier generations to play as fixed anchors, e.g. 0,10,20 "
        "(one that is not earlier than the evaluated generation is left out)",
    )
    progress.add_argument(
        "--anchor-games",
        type=int,
        default=DEFAULT_ANCHOR_GAMES,
        help=f"games per anchor match, even (default {DEFAULT_ANCHOR_GAMES}): "
        "each validation pair from both seats",
    )
    progress.add_argument(
        "--previous-matches",
        action="store_true",
        help="also play the previous generation's frozen pair (previous-sample, previous-argmax): "
        "a seen, same-lineage comparison that can cycle; off by default",
    )
    progress.add_argument(
        "--damage-aware",
        action="store_true",
        help="also play the damage-aware scripted baseline (damage-aware-sample, "
        "damage-aware-argmax; ADR-018): a seen opponent, never held-out evidence, slower than "
        "the other baselines (see docs/training-run.md for the cost); off by default",
    )
    progress.add_argument(
        "--damage-aware-version",
        choices=DAMAGE_AWARE_VERSIONS,
        default=None,
        help="with --damage-aware: which baseline record plays, v1 (default; matches "
        "damage-aware-<mode>) v3 (the corrected scorer, #1180; matches damage-aware-v3-<mode>) "
        "v4 (v3 plus switch and Protect values, #1329; matches damage-aware-v4-<mode>) "
        "v5 (v4 scaled by the engine's success chance, #1344; matches damage-aware-v5-<mode>) "
        "v6 (v5 with a stalling move charged its failure branch, #1380; "
        "matches damage-aware-v6-<mode>) "
        "or v7 (v6 with no failing-chance stall in a tie or the all-zero fallback, #1392; "
        "matches damage-aware-v7-<mode>)",
    )
    progress.add_argument(
        "--member",
        default=None,
        help="a population run only (ADR-021): the member (m<k>) whose frozen pair is evaluated; "
        "the default is the ladder top of the evaluated generation (highest strength, ties by "
        "member index)",
    )
    progress.add_argument(
        "--search-mode",
        choices=("argmax", "sample"),
        default=None,
        help="evaluate the pair played with decision-time search (ADR-026, the committed rerank-1 "
        "config) in this play mode, instead of the pair itself: matches search-<opponent>-<mode> "
        "against the baselines, --versus-run-dir and the control self-no-search (the same pair, "
        "same mode, no search); learned pair with decision-time search (one-ply re-rank), the "
        "belief matched to the synthetic generator: search results are never held-out evidence. "
        "Alone: no --anchors, --previous-matches or --preview-ablation; use a progress directory "
        "of its own",
    )
    progress.add_argument(
        "--preview-solve",
        choices=("argmax", "sample"),
        default=None,
        help="evaluate the pair played with the Team Preview solver (ADR-029, the committed "
        "preview-solve-1 config) in this play mode, instead of the pair itself: matches "
        "psolve-<opponent>-<mode> against the baselines, --versus-run-dir and the control "
        "self-no-solve (the same pair, same mode, without the solver); learned pair with a Team "
        "Preview solver (decision-time, one-shot), the belief matched to the synthetic generator: "
        "solver results are never held-out evidence. Alone: no --anchors, --previous-matches, "
        "--preview-ablation, --search-mode or --modes; use a progress directory of its own",
    )
    progress.add_argument(
        "--modes",
        default=None,
        help="extra play modes (ADR-023, #1044), comma separated: sample at a declared "
        "temperature and/or probability threshold, sample:t<ppm>, sample:th<ppm> or "
        "sample:t<ppm>:th<ppm> (ppm 1 to 999999; argmax and sample are always played and may be "
        "listed). Played against every scripted baseline and, with --versus-run-dir, against the "
        "other run's pair with both sides in the mode, on the same pairs, seats and seeds; "
        "matches <opponent>-sample-t<ppm>[-th<ppm>]. Anchor and previous-generation matches keep "
        "their two modes. Not with --preview-ablation, --search-mode or --preview-solve; use a "
        "progress directory of its own for a generation already committed",
    )
    progress.add_argument(
        "--team-sheets",
        choices=("open",),
        default=None,
        help="also play the open twin (open-<match id>, team_sheets: open) of every match "
        "against a scripted baseline and --versus-run-dir in the engine's open-sheet format "
        "(ADR-027 section 5a, ADR-017 erratum E4), on the same pairs, seeds and seats; the closed "
        "matches are unchanged and the two formats are never pooled (the result's team_sheets "
        "row puts the damage-aware score in both side by side). Not with --preview-ablation, "
        "--anchors, --previous-matches, --search-mode or --preview-solve; use a progress "
        "directory of its own for a generation already committed",
    )
    progress.add_argument(
        "--damage-aware-budget-minutes",
        type=int,
        help="with --damage-aware: the most wall-clock minutes one damage-aware match may take; "
        f"past it the evaluation fails and commits nothing (default "
        f"{DEFAULT_DAMAGE_AWARE_BUDGET_MINUTES})",
    )
    progress.add_argument(
        "--versus-run-dir",
        type=Path,
        help="head to head: another run's directory (read-only), whose frozen pair at "
        "--versus-generation plays this generation's pair as run-sample and run-argmax, every "
        "validation pair from both seats; both runs must name the same format and team "
        "dataset. A cross-run comparison, never a gate result. Use its own --progress-dir",
    )
    progress.add_argument(
        "--versus-generation", type=int, help="the other run's generation (with --versus-run-dir)"
    )
    progress.add_argument(
        "--versus-member",
        help="with --versus-run-dir, when the other run is a population run (ADR-021): the member "
        "(m<k>) whose pair plays (default: the ladder top of --versus-generation, as --member "
        "does for the evaluated run); refused for a single-lineage run",
    )
    progress.add_argument(
        "--versus-engine-data",
        type=Path,
        help="with --versus-run-dir: the other run's engine-data table, when its checkpoints were "
        "made for another one than --engine-data (default: --engine-data)",
    )
    progress.add_argument(
        "--run-games",
        type=int,
        default=DEFAULT_RUN_GAMES,
        help=f"games per cross-run match, even (default {DEFAULT_RUN_GAMES})",
    )
    progress.add_argument(
        "--preview-ablation",
        action="store_true",
        help="instead of the usual matches (#940): the generation's Battle network "
        "with its own learned Preview, a uniformly random Preview and generation 0's Preview, "
        "argmax, against random-legal and actor-rule on the same pairs and seeds, both seats; "
        "needs --generation of 1 or more, and no --anchors or --previous-matches. Use its own "
        "--progress-dir",
    )
    progress.add_argument("--progress-dir", type=Path, help="default: <run-dir>.progress")
    progress.add_argument("--engine-data", type=Path, required=True)
    progress.add_argument("--node", default="node", help="the node executable")
    progress.add_argument("--worker-python", default=sys.executable, help="CPU torch worker python")
    _add_owner_and_scripted_parsers(commands)
    replay = commands.add_parser(
        "replay", help="write replay pages of training games under <out>/replays/"
    )
    replay.add_argument("--run-dir", type=Path, help="the run (required unless --progress-dir)")
    replay.add_argument(
        "--progress-dir",
        type=Path,
        help="replay stored progress games of this progress root instead (omniscient pages)",
    )
    replay.add_argument("--match", help="with --progress-dir: one match, e.g. actor-rule-sample")
    replay.add_argument("--generation", type=int, required=True)
    replay.add_argument(
        "--game",
        help="game numbers, e.g. 3 or 2,5-7 (default: every played game of the generation)",
    )
    replay.add_argument(
        "--member",
        help="a population run: only the games where this learning member (e.g. m1) holds a seat",
    )
    replay.add_argument("--out", type=Path, help="default: <run-dir>.inspect/, beside the run")
    replay.add_argument(
        "--engine-data", type=Path, help="default: the committed export for the run's format"
    )
    replay.add_argument("--node", default="node", help="the node executable (a population run)")
    return parser


def _generation_list(text: str) -> tuple[int, ...]:
    """``0,10,20`` as generation numbers (argparse type)."""
    try:
        return tuple(int(part) for part in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--anchors takes comma-separated integers") from exc


def _versus_spec(args: argparse.Namespace, game: GameData) -> VersusSpec | None:
    """The head-to-head request of the command line (``--versus-*``), or None without one."""
    if (args.versus_run_dir is None) != (args.versus_generation is None):
        raise ProgressError("--versus-run-dir and --versus-generation go together")
    versus = None
    if args.versus_engine_data is not None and args.versus_run_dir is None:
        raise ProgressError("--versus-engine-data needs --versus-run-dir")
    if args.versus_member is not None and args.versus_run_dir is None:
        raise ProgressError("--versus-member needs --versus-run-dir")
    if args.versus_run_dir is not None:
        if args.all:
            raise ProgressError("--versus-run-dir needs --generation, not --all")
        other_dir = args.versus_run_dir.resolve()
        other = read_run_config(layout.read_json(other_dir / layout.CONFIG))
        other_game = game
        if args.versus_engine_data is not None:
            try:
                other_game = GameData.from_table(
                    json.loads(args.versus_engine_data.read_text(encoding="utf-8"))
                )
            except Exception as exc:  # a missing, malformed or off-contract table
                raise ProgressError(
                    "--versus-engine-data is not a readable engine-data table"
                ) from exc
        versus = VersusSpec(
            other_dir,
            args.versus_generation,
            args.run_games,
            encoder_version(other_game, other.model.encoder),
            None if args.versus_engine_data is None else args.versus_engine_data.resolve(),
            args.versus_member,
        )
    return versus


def _progress(args: argparse.Namespace) -> dict[str, object]:
    run_dir = args.run_dir.resolve()
    config = read_run_config(layout.read_json(run_dir / layout.CONFIG))
    if config.data_class != "synthetic" and (args.situational or args.versus_run_dir is not None):
        raise ProgressError("--situational and --versus-run-dir are not for a run with real teams")
    root = progress_root(run_dir, args.progress_dir)
    return guarded_report(config, run_dir, root, lambda: _evaluate(args, run_dir, config, root))


def _evaluate(
    args: argparse.Namespace, run_dir: Path, config: RunConfig, root: Path
) -> dict[str, object]:
    game = GameData.from_table(json.loads(args.engine_data.read_text(encoding="utf-8")))
    player = NodeProgressPlayer(
        repo=REPO,
        node=args.node,
        worker_python=args.worker_python,
        run_dir=run_dir,
        config_path=run_dir / layout.CONFIG,
        engine_data=args.engine_data.resolve(),
        encoder_version=encoder_version(game, config.model.encoder),
    )
    if args.preview_ablation and args.all:
        raise ProgressError("--preview-ablation needs --generation, not --all")
    if args.situational_max_games is not None and not args.situational:
        raise ProgressError("--situational-max-games needs --situational")
    if args.situational_history and not args.situational:
        raise ProgressError("--situational-history needs --situational")
    if args.damage_aware_budget_minutes is not None and not args.damage_aware:
        raise ProgressError("--damage-aware-budget-minutes needs --damage-aware")
    if args.damage_aware_version is not None and not args.damage_aware:
        raise ProgressError("--damage-aware-version needs --damage-aware")
    damage_budget = (
        (
            DEFAULT_DAMAGE_AWARE_BUDGET_MINUTES
            if args.damage_aware_budget_minutes is None
            else args.damage_aware_budget_minutes
        )
        if args.damage_aware
        else None
    )
    versus = _versus_spec(args, game)
    try:
        modes = parse_modes(() if args.modes is None else args.modes.split(","))
    except ModeError as exc:
        raise ProgressError(f"--modes: {exc}") from exc
    eval_dataset = eval_dataset_from(args.eval_dataset_dir, args.eval_dataset_hash)
    record_games = (
        min(DEFAULT_RECORD_GAMES, args.games) if args.record_games is None else args.record_games
    )
    generations = scheduled_generations(run_dir) if args.all else [args.generation]
    done = [
        progress_generation(
            run_dir,
            g,
            root,
            player,
            args.games,
            record_games,
            args.anchors,
            args.anchor_games,
            args.previous_matches,
            args.preview_ablation,
            damage_budget,
            versus,
            eval_dataset,
            args.evaluation_key,
            damage_aware_version=args.damage_aware_version or "v1",
            search_mode=args.search_mode,
            modes=modes,
            member=args.member,
            preview_solve=args.preview_solve,
            team_sheets_open=args.team_sheets == "open",
            allow_pruned=args.allow_pruned,
            only_match=args.only_match,
        )
        for g in generations
    ]
    for result in done:  # the move-use (#1164) and dominated-move (#1025) diagnostics
        number = int(result["generation"])
        # one pass over the stored games, one parsed game alive at a time
        result["move_use"], result["dominated"] = progress_diagnostics(root, number, config)
    if args.situational:  # opt-in (#1286): outside the manifest, never part of a hash
        for result in done:
            try:
                result["situational"] = situational_generation(
                    root,
                    int(result["generation"]),
                    run_dir,
                    repo=REPO,
                    node=args.node,
                    max_games=args.situational_max_games,
                    history=args.situational_history,
                )
            except SituationalError as exc:
                raise ProgressError(f"--situational: {exc}") from exc
    # Everything above succeeded, so a validation result is about to be shown: log the look.
    looks = [
        Look(int(r["generation"]), str(m["match_id"]), int(m["games"]), args.evaluation_key)
        for r in done
        for m in r["matches"]
    ]
    state = append_look(looks_path(root, run_dir), "progress", config.run_key, looks)
    return {"progress_dir": str(root), "generations": done, "looks": state.count}


def gpu_flags_problem(
    config: RunConfig, inference_worker_python: str | None, inference_cpu: bool
) -> str | None:
    """Why the GPU-inference flags do not fit the run's config, or None (ADR-030 step 4).

    They belong to a run whose ``generation.inference`` says ``device``; such a run needs the
    ``ml/gpu-env`` Python for its play workers unless it is rolled back to their CPU path.
    """
    given = inference_worker_python is not None or inference_cpu
    if config.generation.inference_device is None:
        if given:
            return (
                "--inference-worker-python and --inference-cpu are for a run whose "
                "generation.inference says device: cuda"
            )
        return None
    if inference_worker_python is None and not inference_cpu:
        return (
            "a run whose generation.inference says device: cuda needs "
            "--inference-worker-python (the ml/gpu-env Python), or --inference-cpu to roll back "
            "to the CPU path"
        )
    return None


def _automatic_sizes(args: argparse.Namespace, config: RunConfig) -> Settled | None:
    """Put a number in the place of every size that is ``auto``: the one written down for the run,
    or one worked out from this machine. None: the run has no such size."""
    given: dict[str, int] = {}
    names = []
    #: What the files say where nothing is typed, or what holds without either.
    in_files: dict[str, int | str | None] = {"writers": DEFAULT_WRITERS, "policy_workers": 1}
    with suppress(ProfileError, LearnerProfileError):  # said where the file is used
        if args.learner_profile is not None:
            learner = read_learner_profile(args.learner_profile)
            in_files["early_load_workers"] = learner.early_load_workers
        if args.native_profile is not None:
            profile = read_profile(args.native_profile)
            found_here = {name: getattr(profile, name) for name in MACHINE_SIZES}
            in_files |= {name: size for name, size in found_here.items() if size is not None}
            in_files["policy_workers"] = profile.policy_workers
    for name in NAMES:
        asked = getattr(args, name, None) or in_files.get(name) or 0
        if asked == AUTO:
            names.append(name)
        else:
            given[name] = int(asked)
    if not names:
        if args.work_out_sizes_again:
            raise ConfigRefusedError("--work-out-sizes-again: no size of this run is auto")
        return None
    if args.native_units > 1:
        raise ConfigRefusedError("a size that is auto is for a run with one play unit")
    options = config.raw["model"]["encoder"].get("options", {})
    needs = Needs(
        sheet="opponent_sheet" in options,
        writer_threads=args.writer_threads,
        damage_rows=features_hash(config) is not None,
        policy_workers=int(args.policy_workers or in_files["policy_workers"] or 1),
        gpu_policy_workers=(
            config.generation.inference_device is not None and not args.inference_cpu
        ),
        early_load_mb=args.early_load_mb,
        all_games=args.all_games_at_once,
        calls_ahead=args.calls_ahead > 1,
        rounds=2 if args.next_round_early else 1,
        given=given,
    )
    found = Found(allowed_processors(), allowed_memory_mb(), read_machine().gpu_name)
    try:
        settled = settle(
            summary_dir(args.run_dir), names, needs, found, again=args.work_out_sizes_again
        )
    except SizesError as error:
        raise ConfigRefusedError(str(error)) from error
    for name, size in settled.sizes.items():
        if name not in MACHINE_SIZES:
            setattr(args, name, size)
    if settled.said is not None:
        sys.stderr.write(f"areneon loop: {settled.said}\n")
    return settled


def _native_profile(
    args: argparse.Namespace, config: RunConfig, sizes: Settled | None = None
) -> NativeProfile | None:
    """The run's named settings, put in the place of the flags a person would type."""
    if args.native_profile is None:
        if _plays_on_a_gpu(args, config) and not args.unmeasured_native_settings:
            raise ConfigRefusedError(
                "a --native-wave run on a GPU plays with a measured set of settings: give "
                "--native-profile config/native-play/<name>.json, or "
                "--unmeasured-native-settings to type them by hand"
            )
        return None
    if args.unmeasured_native_settings:
        raise ConfigRefusedError(
            "--unmeasured-native-settings is for a run without --native-profile"
        )
    if args.per_generation_process:
        raise ConfigRefusedError(
            "--per-generation-process: a native profile describes a run that keeps one play "
            "session and one inference service"
        )
    try:
        profile = read_profile(args.native_profile)
        flags = profiled_flags(service_command(os.environ, profile.service_slots))
        if "--damage-aware-config" in flags:
            check_seat_shadow(profile, Path(flags["--damage-aware-config"]))
    except (ProfileError, ServiceCommandError) as error:
        raise ConfigRefusedError(f"--native-profile: {error}") from error
    worked_out = {} if sizes is None else sizes.sizes
    here: dict[str, Any] = {name: worked_out[name] for name in MACHINE_SIZES if name in worked_out}
    for name in ("native_workers", "native_threads"):
        if getattr(profile, name) == AUTO and name not in here:
            here[name] = getattr(args, name)  # typed: a number wins over auto
    profile = replace(profile, **here)
    for flag, given, value in (
        ("--native-workers", args.native_workers, profile.native_workers),
        ("--native-threads", args.native_threads, profile.native_threads),
        ("--policy-workers", args.policy_workers, profile.policy_workers),
    ):
        if given not in (None, value):
            raise ConfigRefusedError(
                f"{flag} {given}: the native profile {profile.name} says {value}"
            )
    args.native_wave = True
    args.native_workers = profile.native_workers
    args.native_threads = profile.native_threads
    args.policy_workers = profile.policy_workers
    return profile


def _plays_on_a_gpu(args: argparse.Namespace, config: RunConfig) -> bool:
    """Whether a native run typed by hand uses a GPU, for its learner or for its inference: the
    inference host takes the GPU unless its command says otherwise."""
    if not args.native_wave:
        return False
    command = os.environ.get(
        WAVE_HOST_COMMAND if args.native_workers is None else SERVICE_COMMAND, ""
    )
    # Without a command the run is refused for that, in its own words.
    return config.device == "cuda" or (command != "" and not _on_cpu(command))


def _on_cpu(command: str) -> bool:
    """Whether an inference host's command (its JSON text) keeps it off the GPU."""
    return re.search(r'"--device(=|",\s*")cpu"', command) is not None


def _overlap(args: argparse.Namespace) -> GamesOverlap:
    return GamesOverlap(args.all_games_at_once, args.halves_go_on, args.calls_ahead)


def _start_of(profile: NativeProfile | None, overlap: GamesOverlap) -> Start | None:
    """What this start is on, said when it is not what the profile was made for."""
    if profile is None:
        return None
    machine = read_machine()
    differs = machine_differences(profile, machine)
    if differs:
        sys.stderr.write(
            f"areneon loop: WARNING: the native profile {profile.name} was made for another "
            f"machine: this one has {'; '.join(differs)}. The games are the same, but the speed "
            "measured with the profile does not describe this run.\n"
        )
    command = service_command(os.environ, profile.service_slots, profile.service_rows, overlap)
    return Start(
        machine,
        tuple(differs),
        speed_environment(os.environ, REPO),
        service_record(command, REPO, profile.service_rows, overlap),
    )


def _check_service(args: argparse.Namespace, raw: Any, profile: NativeProfile | None) -> None:
    """The rules of a run on the inference service (``--native-workers``)."""
    if args.switch_native_profile and args.native_workers is None:
        raise ConfigRefusedError("--switch-native-profile is for a run on the inference service")
    if args.native_workers is None:
        return
    if (raw["generation"].get("inference") or {}).get("device") is not None:
        raise ConfigRefusedError(
            "--native-workers: a run whose generation.inference names a device plays each "
            "generation in its own process, without the run's inference service"
        )
    try:
        slots = None if profile is None else profile.service_slots
        command = service_command(os.environ, slots)
        ProgramFiles(worker_program(command), REPO).read()
        # Both refuse what the play would only find out.
        sheet_flags(raw, command, Path(SHEET_CONFIG))
        features_file(raw, command, Path(FEATURES_CONFIG))
        # A run without a native backend is refused for that, in its own words.
        for backend in raw["generation"].get("backends", []):
            if backend["kind"] != "battle-native":
                continue  # the probe for the damage numbers is no game worker
            on_gpu = not _on_cpu(json.dumps(command))
            commit = backend["backend_commit"]
            check_worker_build(worker_program(command), commit, required=on_gpu)
            if on_gpu:
                check_service_python(command)
            if on_gpu and args.native_units > 1:
                check_unit_gpus(command, args.native_units)
    except (ServiceCommandError, NativeInstallError) as error:
        raise ConfigRefusedError(str(error)) from error


def _check_units(args: argparse.Namespace) -> None:
    """Refuses a number of play units this run cannot have, and what needs a single one."""
    for flag, given in (
        ("--early-start-check", args.early_start_check),
        ("--next-round-early", args.next_round_early),
    ):
        if not given or (
            args.native_workers and not args.per_generation_process and args.native_units == 1
        ):
            continue
        raise ConfigRefusedError(
            f"{flag} is for a run with one play unit whose inference service lives "
            "for the run (--native-workers, without --per-generation-process)"
        )
    if not 1 <= args.native_units <= MAX_UNITS:
        raise ConfigRefusedError(f"--native-units is a whole number from 1 to {MAX_UNITS}")
    if args.native_units > 1 and args.parallel_checks:
        raise ConfigRefusedError(
            "--parallel-checks is for a run with one play unit: with --native-units above 1 each "
            "unit checks its own games"
        )
    if args.native_units > 1 and args.check_processes > 1:
        raise ConfigRefusedError(
            "--check-processes is for a run with one play unit: with --native-units above 1 each "
            "unit checks its own games"
        )
    if args.native_units > 1 and (args.native_workers is None or args.per_generation_process):
        raise ConfigRefusedError(
            "--native-units is for a run on the inference service (--native-workers) that keeps "
            "one play session"
        )


def _check_switches(args: argparse.Namespace) -> None:
    """What only the checks after the games of a ``--native-wave`` run can be asked."""
    for name, given in (
        ("--parallel-checks", args.parallel_checks),
        ("--rescore-every-graph", args.rescore_every_graph),
        ("--writer-threads", args.writer_threads),
        ("--early-checks", args.early_checks),
    ):
        if given and not args.native_wave:
            raise ConfigRefusedError(f"{name} is for a --native-wave run")
    if _overlap(args).flags and args.native_workers is None:
        raise ConfigRefusedError(
            "--all-games-at-once, --halves-go-on and --calls-ahead are for a run on the inference "
            "service (--native-workers)"
        )
    if args.writer_threads and args.native_units > 1:
        raise ConfigRefusedError("--writer-threads is for a run with one play unit")
    if args.keep_writer_threads and not args.writer_threads:
        raise ConfigRefusedError("--keep-writer-threads needs --writer-threads")
    if args.keep_writer_threads and args.per_generation_process:
        raise ConfigRefusedError(
            "--keep-writer-threads is for a run that keeps one play session: "
            "--per-generation-process ends the threads with each round"
        )
    if args.early_checks and not args.parallel_checks:
        raise ConfigRefusedError("--early-checks needs --parallel-checks")
    if args.early_checks and args.native_units > 1:
        raise ConfigRefusedError("--early-checks is for a run with one play unit")
    if args.rows_check_threads is not None:
        if not args.parallel_checks:
            raise ConfigRefusedError("--rows-check-threads needs --parallel-checks")
        if not 1 <= args.rows_check_threads <= MAX_CHECK_PROCESSES:
            raise ConfigRefusedError(
                f"--rows-check-threads is a whole number from 1 to {MAX_CHECK_PROCESSES}"
            )


def _check_native_wave(
    args: argparse.Namespace, raw: Any, profile: NativeProfile | None = None
) -> None:
    """The rules of ``--native-wave`` and ``--native-routed`` (ADR-032 sections 1 and 7)."""
    if args.native_wave and args.backend_ledger is None:
        raise ConfigRefusedError(
            "--native-wave needs the native battle backend: give --backend-ledger"
        )
    if args.switch_play_host and args.backend_ledger is None:
        raise ConfigRefusedError("--switch-play-host is for a run with a native battle backend")
    if args.backend_ledger is not None and args.game_processes != 1:
        raise ConfigRefusedError(
            "--game-processes: a run with a native battle backend plays each generation "
            "in one game process (give 1)"
        )
    if args.native_routed is not None and not args.native_wave:
        raise ConfigRefusedError("--native-routed is for a --native-wave run")
    _check_switches(args)
    if not 1 <= args.check_processes <= MAX_CHECK_PROCESSES:
        raise ConfigRefusedError(
            f"--check-processes is a whole number from 1 to {MAX_CHECK_PROCESSES}"
        )
    if args.check_processes > 1 and not args.native_wave:
        raise ConfigRefusedError("--check-processes is for a --native-wave run")
    if args.native_routed is not None and not 0 <= args.native_routed <= MAX_ROUTED:
        raise ConfigRefusedError(f"--native-routed is a whole number from 0 to {MAX_ROUTED}")
    for name, value, most in (
        ("--native-workers", args.native_workers, MAX_WORKERS),
        ("--native-threads", args.native_threads, MAX_THREADS),
    ):
        if value is not None and not args.native_wave:
            raise ConfigRefusedError(f"{name} is for a --native-wave run")
        if value is not None and not 1 <= value <= most:
            raise ConfigRefusedError(f"{name} is a whole number from 1 to {most}")
    _check_units(args)
    _check_service(args, raw, profile)
    refused = native_wave_refusals(raw) if args.native_wave else []
    if refused:
        raise ConfigRefusedError("; ".join(refused))
    _check_audited(args, bool(raw["generation"].get("backends")))


def _check_audited(args: argparse.Namespace, declared: bool) -> None:
    """Every native training generation has a tensor audit (ADR-032 section 5.4), and only the
    wave path has one. ``--generations 0`` plays nothing, and a run whose config declares
    no backend plays nothing natively."""
    if args.unaudited_experiment and (args.native_wave or args.backend_ledger is None):
        raise ConfigRefusedError(
            "--unaudited-experiment is for a run with a native battle backend and without "
            "--native-wave"
        )
    audited = args.native_wave or args.unaudited_experiment
    if declared and args.backend_ledger is not None and args.generations > 0 and not audited:
        raise ConfigRefusedError(
            "a run with a native battle backend needs --native-wave: without it nothing audits "
            "the native games' tensors. For an experiment whose pairs are never adopted, give "
            "--unaudited-experiment"
        )


def _native_settings(
    args: argparse.Namespace, config: RunConfig, sizes: Settled | None = None
) -> NativeProfile | None:
    profile = _native_profile(args, config, sizes)
    _check_native_wave(args, config.raw, profile)
    encoder = config.raw["model"]["encoder"]
    if args.writer_threads and "opponent_sheet" in encoder.get("options", {}):
        raise ConfigRefusedError("--writer-threads is not for a pair that reads opponent sheets")
    return profile


def _cuda_graphs_flag(flag: bool, config: RunConfig) -> bool:
    """``--learner-cuda-graphs``, refused where the learner has no CUDA device."""
    if flag and config.population:
        raise ConfigRefusedError(
            "population: --learner-cuda-graphs does not apply to a population run "
            "(its learner runs on the host)"
        )
    if flag and config.device != "cuda":
        raise ConfigRefusedError(
            "--learner-cuda-graphs needs learner.device cuda in the run config"
        )
    return flag


def _single_run_flags(args: argparse.Namespace) -> None:
    """Refuse the flags a population run would ignore."""
    for flag, given in (
        ("--profile", args.profile),
        ("--early-load-workers", args.early_load_workers),
        ("--keep-loaders", args.keep_loaders),
        ("--share-loader-memory", args.share_loader_memory),
        ("--load-beside-checks", args.load_beside_checks),
        ("--train-beside-checks", args.train_beside_checks),
        ("--train-before-stream", args.train_before_stream),
        ("--hand-over-early", args.hand_over_early),
        ("--hash-beside-training", args.hash_beside_training),
        ("--early-start-check", args.early_start_check),
        ("--next-round-early", args.next_round_early),
        ("--learner-shared-parts", args.learner_shared_parts),
        ("--learner-ready-actions", args.learner_ready_actions),
        ("--switch-learner-path", args.switch_learner_path),
        ("--keep-records", args.keep_records),
        ("--batch-seam", args.batch_seam),
    ):
        if given:
            raise ConfigRefusedError(f"population: {flag} does not apply to a population run")


def _learner_path(loop: Loop, args: argparse.Namespace) -> None:
    """How the learner reads and scores the decisions, as the options say."""
    loop.learner_shared_parts = args.learner_shared_parts
    loop.learner_ready_actions = args.learner_ready_actions
    loop.switch_learner_path = args.switch_learner_path
    loop.early_load_workers, loop.early_load_mb = args.early_load_workers, args.early_load_mb
    loop.keep_loaders = args.keep_loaders
    loop.share_loader_memory = args.share_loader_memory
    loop.load_beside_checks = args.load_beside_checks
    loop.train_beside_checks = args.train_beside_checks
    loop.train_before_stream = args.train_before_stream
    loop.hand_over_early = args.hand_over_early
    loop.hash_beside_training = args.hash_beside_training


def _learner_profile(args: argparse.Namespace, sizes: Settled | None = None) -> None:
    """``--learner-profile``: its settings, as if typed; what was typed beside it has to agree,
    but ``--early-load-workers auto`` is worked out from the machine and not the file's."""
    if args.learner_profile is None:
        return
    try:
        profile = read_learner_profile(args.learner_profile)
    except LearnerProfileError as error:
        raise ConfigRefusedError(f"--learner-profile: {error}") from error
    for flag, name, value in (
        ("--learner-micro-batch", "learner_micro_batch", profile.micro_batch),
        ("--learner-resident-mb", "learner_resident_mb", profile.resident_mb),
        ("--learner-shared-parts", "learner_shared_parts", profile.shared_parts),
        ("--early-load-workers", "early_load_workers", profile.early_load_workers),
    ):
        if sizes is not None and name in sizes.sizes:
            continue
        given = getattr(args, name)
        if given and given != value:
            raise ConfigRefusedError(f"{flag}: the learner profile {profile.name} says otherwise")
        setattr(args, name, value)
    warn_of_another_machine(profile)


def _learner_settings(
    args: argparse.Namespace, declared: bool, sizes: Settled | None = None
) -> None:
    """The learner's options, typed or from ``--learner-profile``, held to the run config."""
    _learner_profile(args, sizes)
    if args.early_load_workers and not declared:
        raise ConfigRefusedError(
            "--early-load-workers: the run config declares no native battle backend, and only "
            "natively played games are written while others are still played"
        )
    if args.keep_loaders and not args.early_load_workers:
        raise ConfigRefusedError("--keep-loaders needs --early-load-workers")
    if args.share_loader_memory and not args.early_load_workers:
        raise ConfigRefusedError("--share-loader-memory needs --early-load-workers")
    if args.load_beside_checks and not args.early_load_workers:
        raise ConfigRefusedError("--load-beside-checks needs --early-load-workers")
    if args.train_beside_checks and not args.load_beside_checks:
        raise ConfigRefusedError("--train-beside-checks needs --load-beside-checks")
    if args.train_before_stream and not args.train_beside_checks:
        raise ConfigRefusedError("--train-before-stream needs --train-beside-checks")
    if args.hand_over_early and not args.train_before_stream:
        raise ConfigRefusedError("--hand-over-early needs --train-before-stream")


def _run(args: argparse.Namespace) -> dict[str, object]:
    raw = json.loads(args.config.read_text(encoding="utf-8"))
    return guarded_run(
        raw if isinstance(raw, dict) else {},
        args.run_dir,
        lambda: _train(args, raw),
        last_round=args.generations,
    )


def _refuse_config(config: RunConfig) -> None:
    """What a valid run config may still not be started with."""
    if config.run_key.startswith("CHANGE-ME"):
        raise RunConfigError(
            "seeds.run_key is still the CHANGE-ME placeholder: give the run its own name"
        )
    older = older_set_words(config.raw)
    if older is not None:
        sys.stderr.write(f"areneon loop: WARNING: {older}\n")


def _train(args: argparse.Namespace, raw: Any) -> dict[str, object]:  # noqa: PLR0915
    config = read_run_config(raw)
    _refuse_config(config)
    problem = gpu_flags_problem(config, args.inference_worker_python, args.inference_cpu)
    if problem is not None:
        raise ConfigRefusedError(problem)
    engine_data = json.loads(args.engine_data.read_text(encoding="utf-8"))
    declared = routing_of(config) is not None
    sizes = _automatic_sizes(args, config)
    profile = _native_settings(args, config, sizes)
    if declared and args.backend_ledger is None:
        raise ConfigRefusedError(
            "the config declares generation.backends: give its root --backend-ledger"
        )
    _learner_settings(args, declared, sizes)
    if args.journaled_heads is not None and not declared:
        raise ConfigRefusedError(
            "--journaled-heads: the run config declares no native battle backend"
        )
    if args.backend_ledger is not None:
        if not declared:
            raise ConfigRefusedError(
                "--backend-ledger: the run config declares no native battle backend"
            )
        pin = engine_data.get("showdown_commit")
        if not isinstance(pin, str):
            raise ConfigRefusedError(
                "--engine-data names no showdown_commit: the ledger's pin cannot be checked"
            )
        native = NativeRun(
            load_backend_ledger(config, args.backend_ledger, pin),
            routing_of(config) or {},
            args.journaled_heads,
            args.native_wave,
            args.native_routed,
            args.switch_play_host,
            args.native_workers,
            args.native_threads,
            args.per_generation_process,
            None
            if args.native_workers is None
            else ProgramFiles(worker_program(service_command(os.environ)), REPO),
            profile,
            args.switch_native_profile,
            _start_of(profile, _overlap(args)),
            parallel_checks=args.parallel_checks,
            check_processes=args.check_processes,
            rows_check_threads=args.rows_check_threads,
            rescore_every_graph=args.rescore_every_graph,
            writer_threads=args.writer_threads,
            keep_writer_threads=args.keep_writer_threads,
            early_checks=args.early_checks,
            overlap=_overlap(args),
            units=args.native_units,
            sizes=sizes,
        )
    else:
        native = None
    game = GameData.from_table(engine_data)
    player = NodePlayer(
        repo=REPO,
        node=args.node,
        worker_python=args.worker_python,
        run_dir=args.run_dir.resolve(),
        config_path=args.run_dir.resolve() / layout.CONFIG,
        engine_data=args.engine_data.resolve(),
        encoder_version=encoder_version(game, config.model.encoder),
        policy_workers=args.policy_workers or 1,
        game_processes=args.game_processes,
        node_heap_mb=args.node_heap_mb,
        max_concurrent_starts=args.max_concurrent_starts,
        memory_guard=not args.no_memory_guard,
        early_load_workers=args.early_load_workers,
        early_load_mb=args.early_load_mb,
        profile=args.profile,
        batch_seam=args.batch_seam,
        session=not args.per_generation_process,
        next_round_early=args.next_round_early,
        session_start_wait_s=(
            None if args.session_start_minutes is None else args.session_start_minutes * 60.0
        ),
        gpu_inference=config.generation.inference_device is not None,
        inference_worker_python=args.inference_worker_python,
        inference_cpu=args.inference_cpu,
        generation_timeout_s=args.generation_timeout_minutes * 60.0,
        play_script=(
            play_script(REPO)
            if is_private_run(config.raw)
            else "packages/team-dataset/scripts/play-generation.ts"
            if config.team_dataset
            else "packages/showdown-bridge/scripts/play-generation.ts"
        ),
    )
    auto = args.load_processes == "auto"
    load_processes = 1 if auto else args.load_processes
    cuda_graphs = _cuda_graphs_flag(args.learner_cuda_graphs, config)
    if config.population:
        _single_run_flags(args)
        pop = PopulationLoop(config, args.run_dir.resolve(), game, player)
        pop.load_processes = load_processes
        pop.load_auto = auto
        pop.load_memory_mb = args.load_memory_mb
        pop.prefetch_teacher = not args.no_teacher_prefetch
        pop.learner_micro_batch = args.learner_micro_batch
        pop.learner_resident_mb = args.learner_resident_mb
        return pop.run(args.generations).as_dict(pop.frozen)
    loop = Loop(config, args.run_dir.resolve(), game, player)
    loop.load_processes = load_processes
    loop.load_auto = auto
    loop.load_memory_mb = args.load_memory_mb
    loop.prefetch_teacher = not args.no_teacher_prefetch
    loop.learner_micro_batch = args.learner_micro_batch
    loop.learner_resident_mb = args.learner_resident_mb
    loop.learner_cuda_graphs = cuda_graphs
    _learner_path(loop, args)
    loop.keep_records = args.keep_records
    loop.profile = args.profile
    loop.native, loop.early_start_check = native, args.early_start_check
    loop.next_round_early = args.next_round_early
    result = loop.run(args.generations)
    return result.as_dict(loop.frozen)


#: Commands that read a run directory with a single lineage's layout. Slice 11 gave the dashboard
#: (``report``) and slice 12b the inspector (``inspect``, ``replay``) their population views, so
#: none is refused as a whole; only the engine re-simulation (``inspect --resimulate``) and the
#: progress-game replay (``replay --progress-dir``) read one lineage's files and are refused.
_SINGLE_LINEAGE_ONLY: tuple[str, ...] = ()


def _single_lineage_command(args: argparse.Namespace) -> bool:
    if args.command in _SINGLE_LINEAGE_ONLY:
        return True
    if args.command == "inspect":
        return bool(args.resimulate is not None)
    return bool(args.command == "replay" and args.progress_dir is not None)


def _refuse_population_dir(args: argparse.Namespace) -> None:
    run_dir: Path | None = getattr(args, "run_dir", None)
    if run_dir is None or not _single_lineage_command(args):
        return
    try:
        stored = json.loads((run_dir / layout.CONFIG).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return  # no readable config: the command reports that in its own words
    refuse_population(stored)


def _private_test(args: argparse.Namespace) -> int:
    if args.damage_aware_budget_minutes is not None and not args.damage_aware:
        _parser().error("--damage-aware-budget-minutes needs --damage-aware")
    minutes = (
        (
            DEFAULT_DAMAGE_AWARE_BUDGET_MINUTES
            if args.damage_aware_budget_minutes is None
            else args.damage_aware_budget_minutes
        )
        if args.damage_aware
        else None
    )
    request = PrivateTestRequest(
        run_dir=args.run_dir,
        generation=args.generation,
        out_root=args.out_root,
        engine_data=args.engine_data.resolve(),
        source=args.source,
        subset=args.subset,
        teams_dir=args.teams_dir,
        snapshots_dir=args.snapshots_dir,
        snapshot_hash=args.snapshot_hash,
        salt_file=args.salt_file,
        max_pairs=args.max_pairs,
        damage_aware_budget_ms=None if minutes is None else minutes * 60_000,
        opponent_run_dir=args.opponent_run_dir,
        opponent_generation=args.opponent_generation,
        node=args.node,
        worker_python=args.worker_python,
        repo=REPO,
    )
    return private_test_main(request)


def _records(args: argparse.Namespace) -> dict[str, object]:
    """``import-clone`` and ``provenance``: the commands that move records, not battles."""
    if args.command == "import-teacher":
        return dict(import_teacher(args.stream_dir, args.run_dir))
    if args.command == "import-clone":
        return {
            "checkpoints": import_clone(
                args.clone_dir, args.run_dir, ("battle",) if args.roles == "battle" else ROLES
            )
        }
    out: dict[str, object] = {
        "sources_hash": export_run(
            args.run_dir,
            args.out,
            not_for_adoption=args.not_for_adoption,
            mark_refused=args.mark_refused,
        )
    }
    steps = population_learner_steps(args.run_dir)
    if steps:  # a population run only: a single lineage's output keeps its bytes
        out["learner_steps"] = steps
    return out


def _scripted(args: argparse.Namespace) -> dict[str, object]:
    return scripted_h2h(
        ScriptedRequest(
            args.config,
            args.arm_a,
            args.arm_b,
            args.pairs,
            args.out,
            eval_dataset_from(args.eval_dataset_dir, args.eval_dataset_hash),
            args.game_processes,
            args.wall_time_cap_minutes,
            args.looks,
        ),
        repo=REPO,
        node=args.node,
    )


def _best_response(args: argparse.Namespace) -> dict[str, object]:
    return best_response(
        BestResponseRequest(
            run_dir=args.run_dir,
            generation=args.generation,
            mode=args.mode,
            pairs=args.pairs,
            worlds=args.worlds,
            k_own=args.k_own,
            own_rule=args.own_rule,
            leaf=args.leaf,
            preview_budget_ms=args.preview_budget_ms,
            out=args.out,
            engine_data=args.engine_data,
            worker_python=args.worker_python,
            eval_dataset=eval_dataset_from(args.eval_dataset_dir, args.eval_dataset_hash),
            evaluation_key=args.evaluation_key,
            looks=args.looks,
        ),
        repo=REPO,
        node=args.node,
    )


def _loop_share(args: argparse.Namespace) -> dict[str, object]:
    return run_loop_share(args.run_dir, args.generation)


def _start_point(args: argparse.Namespace) -> dict[str, object]:
    asked = (
        args.earlier_run_dir,
        args.generation,
        "fresh" if args.fresh_optimiser else "carried",
    )
    if args.out is None:
        return {"start_from": describe(*asked)}
    return write_block(*asked, args.out)


_SIMPLE = {
    "start-point": _start_point,
    "import-start-point": lambda args: import_start_point(
        args.earlier_run_dir,
        args.run_dir,
        read_run_config(json.loads(args.config.read_text(encoding="utf-8"))),
    ),
    "adoptable": lambda args: adoptable(args.run_dir, args.generation),
    "declare-check": lambda args: declare_check(
        args.run_dir,
        args.generation,
        (args.first_index, args.last_index),
        campaign_commit=args.campaign_commit,
        team_dataset_hash=args.team_dataset_hash,
    ),
    "drop-check": lambda args: drop_check(
        args.run_dir, args.first_index, args.why, args.journal, args.last_index
    ),
    "record-check": lambda args: record_check(args.run_dir, args.result),
    "switch-backend": lambda args: switch_backend(args.run_dir, args.to, args.journal),
    "loop-share": _loop_share,
    "progress": _progress,
    "scripted-h2h": _scripted,
    "best-response": _best_response,
    "public-test": _public_test,
}


@contextlib.contextmanager
def _sigterm_as_exit() -> Iterator[None]:
    """SIGTERM ends the driver as ``SystemExit(143)``: the run's cleanup (its play session) runs
    while it unwinds. Only on the main thread and when nothing else handles SIGTERM; the previous
    handler comes back afterwards."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = signal.getsignal(signal.SIGTERM)
    if previous != signal.SIG_DFL:
        yield
        return

    def stop(_signal: int, _frame: object) -> None:
        raise SystemExit(128 + signal.SIGTERM)

    signal.signal(signal.SIGTERM, stop)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def _refusal_code(command: str, error: Exception) -> int:
    refusals = (RunConfigError, ConfigRefusedError, OwnerSessionError, PrivateRootError)
    may_pass = not isinstance(error, refusals)
    return EXIT_FAULT if command == "run" and may_pass else EXIT_REFUSED


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(sys.argv[1:] if argv is None else argv)
    if args.command == "private-test":
        # Its own wrapper: the guard runs first and only fixed words are ever shown.
        return _private_test(args)
    try:
        _refuse_population_dir(args)
        if args.command == "run":
            with _sigterm_as_exit():
                out = _run(args)
        elif args.command == "inspect" and args.resimulate is not None:
            out = resimulate_game(
                args.run_dir,
                args.out,
                parse_target(args.resimulate),
                repo=REPO,
                runner=node_runner(REPO, args.node),
                engine_data=args.engine_data,
            )
        elif args.command == "inspect":
            out = inspect_run(args.run_dir, args.out, repo=REPO, node=args.node)
        elif args.command == "report":
            out = report_run(
                args.run_dir,
                args.progress_dir,
                args.out,
                args.inspect_dir,
                args.situational,
                allow_pruned=args.allow_pruned,
            )
        elif args.command in _SIMPLE:
            out = _SIMPLE[args.command](args)
        elif args.command == "replay" and args.progress_dir is not None:
            out = replay_progress(
                args.progress_dir,
                args.generation,
                args.out,
                repo=REPO,
                match=args.match,
                games=parse_games(args.game),
                run_dir=args.run_dir,
                engine_data=args.engine_data,
            )
        elif args.command == "replay":
            if args.run_dir is None or args.match is not None:
                _parser().error("replay needs --run-dir (and --match only with --progress-dir)")
            out = replay_games(
                args.run_dir,
                args.out,
                Selection(args.generation, parse_games(args.game), args.member),
                repo=REPO,
                engine_data=args.engine_data,
                node=args.node,
            )
        else:
            out = _records(args)
    except (PlayError, PrivateRunError) as exc:
        print(f"areneon_ml.loop: {exc}", file=sys.stderr)
        cause = exc.cause if isinstance(exc, PrivateRunError) else exc
        return EXIT_PLAY if isinstance(cause, PlayError) else _refusal_code(args.command, cause)
    except (
        OwnerSessionError,
        PrivateRootError,
        ReportPlaceError,
        RunConfigError,
        LoopError,
        SwitchError,
        OwnModelCheckError,
        NativeCheckResultError,
        NativeCheckRuleError,
        BackendEventError,
        NativeStandingError,
        StartPointError,
        WarmStartError,
        layout.RunDirError,
        LearnerError,
        LearnerStateError,
        LearnerDataError,
        CheckpointFileError,
        ProvenanceError,
        RecordError,
        ContractError,
        InspectError,
        ProgressError,
        ProgressRecordError,
        ScriptedError,
        BestResponseError,
        EvalDatasetError,
        LookError,
        MetricsError,
        OSError,
        json.JSONDecodeError,
    ) as exc:
        print(f"areneon_ml.loop: {exc}", file=sys.stderr)
        return _refusal_code(args.command, exc)
    sys.stdout.buffer.write(jcs(out) + b"\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
