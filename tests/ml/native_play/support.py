"""Shared inputs of the native inference tests: a tiny seeded pair and the committed queries."""

from __future__ import annotations

import json
import os
import uuid
from functools import cache
from pathlib import Path
from typing import Any

import torch
from areneon_ml.model.encoder import EncodedQuery, Encoder
from areneon_ml.model.network import PolicyNetwork, init_network
from areneon_ml.native_play import queries, setup
from areneon_ml.native_play.inference import BucketedInference

from tests.ml.model.support import TINY_MODEL, game

ROLES = ("preview", "battle")


@cache
def networks() -> dict[str, PolicyNetwork]:
    return {
        role: init_network(role, game(), TINY_MODEL, seed=7 + n) for n, role in enumerate(ROLES)
    }


@cache
def views() -> list[dict[str, Any]]:
    return queries.sample_views() + queries.corpus_views(30)


@cache
def pool() -> list[EncodedQuery]:
    found: list[EncodedQuery] = []
    for role in ROLES:
        encoder = Encoder(game(), networks()[role].config.encoder)
        found += queries.encode_pool(
            encoder, [v for v in views() if v["observation"]["kind"] == role], seed=3
        )
    return found


def inference(rows: int = 4, widths: tuple[int, ...] = (16, 32, 64, 128, 384)) -> BucketedInference:
    return BucketedInference(
        networks(),
        setup.fillers(networks(), game()),
        torch.device("cpu"),
        candidate_widths=widths,
        rows=rows,
    )


def tiny_config(path: Path) -> Path:
    path.write_text(
        json.dumps({"model": TINY_MODEL.as_dict(), "seeds": {"init_preview": 5, "init_battle": 6}}),
        encoding="utf-8",
    )
    return path


TEST_RUN_PREFIX = "7e57"  # hex, so a valid run id; no other process names a ring with it
made_run_ids: list[str] = []  # the run ids this test process made, read by the ring cleanup


def is_ring_fd(fd: int) -> bool:
    """Whether descriptor number ``fd`` of this process is still an open ring memfd."""
    try:
        return os.readlink(f"/proc/self/fd/{fd}").startswith("/memfd:areneon-ring-")
    except OSError:
        return False


def new_run_id() -> str:
    """A run id for a service under test: the test prefix and random hex. It is recorded, so the
    cleanup checks (and removes) the rings of the test's own runs and no other."""
    run_id = TEST_RUN_PREFIX + uuid.uuid4().hex[: 32 - len(TEST_RUN_PREFIX)]
    made_run_ids.append(run_id)
    return run_id
