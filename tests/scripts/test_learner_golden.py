"""The learner's golden updates, and the guards on its precision and production settings.

The golden run is the production learner step of ``scripts.learner_production_benchmark`` on
the tiny model: shared trunk, a frozen anchor, the teacher imitation mix with the teacher cache,
``target_kl``, fp32 on the CPU, two updates at micro-batch 64 and at 256. It runs in a child
process pinned to one thread and to the AVX2 paths of ATen, MKL and oneDNN.

The child's run is accepted in one of two ways. Its exact digest (every minibatch loss, every
gradient, the final weights, Adam's state and the reports, bit for bit) equal to a known digest
of that micro-batch keeps the bit-exact guarantee on the CPU families measured so far: the bits
differ between families (an Intel AVX2 desktop and an AMD EPYC runner give different last bits),
so each has its own digest. On any other CPU the run falls back to a relative tolerance against
``fixtures/learner/golden-updates.json``: every minibatch loss, every optimiser step's gradient
norm, each final weight and Adam state tensor summarised as (L1, L2), and the reports' numbers.
The digest and the CPU are printed, so a new family's digest can be added to ``KNOWN_DIGESTS``.

A change meant to compute the same numbers keeps every known digest. A change that moves the
numbers must rewrite the reference in the same PR (``write_reference()``), replace the known
digests and show the benchmark's equivalence numbers.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import subprocess
import sys
import tempfile
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_ml.learner.config import read_run_config
from areneon_ml.learner.trainer import configure_learner
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.network import ROLES
from areneon_ml.regulation import ACTIVE_FORMAT, engine_data_path

from scripts import learner_production_benchmark as lp

#: The committed reference values of the golden run, per micro-batch.
REFERENCE = lp.ROOT / "fixtures/learner/golden-updates.json"
REFERENCE_FORMAT = 2
MICRO_BATCHES = (64, 256)
#: |found - reference| <= RELATIVE * scale, scale = |reference| (at least ABSOLUTE / RELATIVE),
#: except Adam's first moments, whose scale is the largest first-moment L2 of the reference: a
#: parameter whose gradients nearly cancel has a first moment that is mostly rounding.
RELATIVE = 1e-2
ABSOLUTE = 1e-12
#: The exact digest of the golden run per micro-batch, by CPU family.
KNOWN_DIGESTS = {
    64: {
        "3283a85b32a5270c2b3c6166300dc80366a08f08359a5ae3d8b0238b2d65a5b7": "Intel AVX2",
        "55e6449d2add91764099fbac9d94063ef4a9ba3812477742656a77d3de03f46d": "AMD EPYC",
    },
    256: {
        "f790b60cd1c46facb3ddbf6f0ed956e47bbb436900804396fb632bac6b0af087": "Intel AVX2",
        "5f26dcb2777154a26432e443297b8d1e360aa104b8a65e493630804360d3996c": "AMD EPYC",
    },
}
#: Updates the golden run takes; each is ``epochs`` passes over the decisions in minibatches.
UPDATES = 2
#: The child's pinned numerics: one thread and one instruction-set path for ATen, MKL and oneDNN.
PINNED_ENV = {
    "ATEN_CPU_CAPABILITY": "avx2",
    "MKL_CBWR": "AVX2,STRICT",
    "ONEDNN_MAX_CPU_ISA": "AVX2",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}


def _feed(digest: Any, tensor: torch.Tensor) -> None:
    flat = tensor.detach().contiguous().cpu().reshape(-1)
    digest.update(f"{flat.dtype}:{tuple(tensor.shape)}:".encode())
    digest.update(bytes(flat.view(torch.uint8).tolist()))


def _summary(tensor: torch.Tensor) -> list[float]:
    """(L1, L2) of a tensor, in float64 (no signed sum: it cancels)."""
    wide = tensor.detach().double().reshape(-1)
    return [float(wide.abs().sum()), float(wide.norm())]


def _numbers(value: Any, path: str = "") -> Iterator[tuple[str, float]]:
    """The numeric leaves of a report, by path (booleans as 0/1; text and None left out)."""
    if isinstance(value, dict):
        for key in sorted(value):
            yield from _numbers(value[key], f"{path}.{key}" if path else str(key))
    elif isinstance(value, list | tuple):
        for i, item in enumerate(value):
            yield from _numbers(item, f"{path}[{i}]")
    elif isinstance(value, bool | int | float):
        yield path, float(value)


def golden_record(micro_batch: int, directory: Path) -> dict[str, Any]:
    """``UPDATES`` production learner updates on the tiny model (see the module): their exact
    digest and the values the test compares."""
    torch.use_deterministic_algorithms(True)
    torch.set_flush_denormal(False)
    inputs = lp.build_inputs("tiny", 1, directory, teacher_examples=400)
    inputs.teacher.fetch([0])  # the teacher cache, built once as a run builds it
    config = lp.production_config("tiny", 256, 2, "cpu", inputs.teacher_hash)
    device = configure_learner(config)
    learner = lp.build_learner(config, inputs.game, device, micro_batch, None)
    digest = hashlib.sha256()
    names = {
        id(p): f"{role}.{name}"
        for role in reversed(ROLES)
        for name, p in learner.networks[role].named_parameters()
    }
    losses: list[float] = []
    norms: list[float] = []

    def gradients(optimiser: torch.optim.Optimizer, *_: Any) -> None:
        total = 0.0
        for group in optimiser.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    digest.update(names[id(p)].encode())
                    _feed(digest, p.grad)
                    total += float(p.grad.double().pow(2).sum())
        norms.append(math.sqrt(total))

    backward = torch.autograd.backward

    def recorded(tensors: Any, *args: Any, **kwargs: Any) -> Any:
        losses.append(float(tensors.detach().double()))
        return backward(tensors, *args, **kwargs)

    optimisers = {id(o): o for o in learner.optimisers.values()}
    for optimiser in optimisers.values():
        optimiser.register_step_pre_hook(gradients)
    reports = []
    torch.autograd.backward = recorded
    try:
        for _ in range(UPDATES):
            report = learner.train(inputs.steps, None, inputs.teacher).as_dict()
            digest.update(json.dumps(report, sort_keys=True).encode())
            reports.append(report)
    finally:
        torch.autograd.backward = backward
    weights = {}
    for role in ROLES:
        for name, tensor in sorted(learner.networks[role].state_dict().items()):
            digest.update(f"{role}.{name}".encode())
            _feed(digest, tensor)
            if tensor.is_floating_point():
                weights[f"{role}.{name}"] = _summary(tensor)
    adam = {}
    for key in sorted(optimisers):
        state = optimisers[key].state_dict()["state"]
        for index in sorted(state):
            for name, value in sorted(state[index].items()):
                found = value if isinstance(value, torch.Tensor) else torch.tensor(value)
                digest.update(f"{index}.{name}".encode())
                _feed(digest, found)
                adam[f"{index}.{name}"] = _summary(found)
    digest.update(f"steps:{len(norms)}".encode())
    return {
        "digest": digest.hexdigest(),
        "values": {
            "losses": losses,
            "grad_norms": norms,
            "weights": weights,
            "adam": adam,
            "reports": dict(_numbers(reports)),
        },
    }


def pinned_record(micro_batch: int) -> dict[str, Any]:
    """``golden_record`` in a child process with ``PINNED_ENV`` (read by torch at start-up)."""
    with tempfile.TemporaryDirectory(prefix="learner-golden-") as directory:
        code = (
            "import json, sys; from pathlib import Path;"
            "from tests.scripts.test_learner_golden import golden_record;"
            "print(json.dumps(golden_record(int(sys.argv[1]), Path(sys.argv[2]))))"
        )
        done = subprocess.run(
            [sys.executable, "-c", code, str(micro_batch), directory],
            cwd=lp.ROOT,
            env={**os.environ, **PINNED_ENV},
            capture_output=True,
            text=True,
            check=True,
        )
    found: dict[str, Any] = json.loads(done.stdout.strip().splitlines()[-1])
    return found


def write_reference(path: Path = REFERENCE) -> None:
    """Rewrite the reference from this machine (only with a change meant to move the numbers)."""
    record = {
        "format": REFERENCE_FORMAT,
        "cpu": cpu_model(),
        "micro_batches": {str(mb): pinned_record(mb)["values"] for mb in MICRO_BATCHES},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")


FIRST_MOMENT = ".exp_avg"


def _checks(values: dict[str, Any]) -> dict[str, tuple[float, float]]:
    """Every compared number by name, with the scale its tolerance is relative to."""
    out: dict[str, tuple[float, float]] = {}
    for group in ("losses", "grad_norms"):
        for i, v in enumerate(values[group]):
            out[f"{group}[{i}]"] = (v, abs(v))
    moments = [l2 for name, (_, l2) in values["adam"].items() if name.endswith(FIRST_MOMENT)]
    first = max(moments, default=0.0)
    for group in ("weights", "adam"):
        for name, (l1, l2) in values[group].items():
            whole = group == "adam" and name.endswith(FIRST_MOMENT)
            out[f"{group}.{name}.l1"] = (l1, first if whole else l1)
            out[f"{group}.{name}.l2"] = (l2, first if whole else l2)
    for name, v in values["reports"].items():
        out[f"reports.{name}"] = (v, abs(v))
    return out


def deviations(found: dict[str, Any], reference: dict[str, Any]) -> list[tuple[str, float]]:
    """Each compared number's deviation from the reference, relative to its scale, largest
    first; a number missing on either side is an infinite deviation."""
    mine, theirs = _checks(found), _checks(reference)
    out = []
    for name in sorted(set(mine) | set(theirs)):
        if name not in mine or name not in theirs:
            out.append((name, math.inf))
            continue
        (value, _), (expected, scale) = mine[name], theirs[name]
        out.append((name, abs(value - expected) / max(scale, ABSOLUTE / RELATIVE)))
    return sorted(out, key=lambda item: -item[1])


def test_the_tolerance_catches_a_change_and_a_missing_number() -> None:
    adam: dict[str, list[float]] = {
        "0.exp_avg": [1.0, 0.5],
        "1.exp_avg": [1e-9, 1e-9],
        "1.exp_avg_sq": [1e-6, 1e-6],
    }
    reference: dict[str, Any] = {
        "losses": [1.0, -2.0],
        "grad_norms": [3.0],
        "weights": {"w": [4.0, 2.0]},
        "adam": adam,
        "reports": {"r": 0.0},
    }
    assert all(d == 0.0 for _, d in deviations(reference, reference))
    moved = {**reference, "losses": [1.0 + 2e-4, -2.0]}
    name, found = deviations(moved, reference)[0]
    assert name == "losses[0]"
    assert found == pytest.approx(2e-4)
    # a first moment is measured against the largest first moment (L2 0.5), a second moment
    # against itself
    tiny = {**reference, "adam": {**adam, "1.exp_avg": [2e-9, 1e-9]}}
    name, found = deviations(tiny, reference)[0]
    assert name == "adam.1.exp_avg.l1"
    assert found == pytest.approx(2e-9)
    squared = {**reference, "adam": {**adam, "1.exp_avg_sq": [2e-6, 1e-6]}}
    name, found = deviations(squared, reference)[0]
    assert name == "adam.1.exp_avg_sq.l1"
    assert found == pytest.approx(1.0)
    shorter = {**reference, "grad_norms": []}
    assert deviations(shorter, reference)[0] == ("grad_norms[0]", math.inf)


def verdict(micro_batch: int, found: dict[str, Any], reference: dict[str, Any]) -> str | None:
    """None when the run matches a known digest exactly or stays within the tolerance; else
    the largest deviations."""
    if found["digest"] in KNOWN_DIGESTS[micro_batch]:
        return None
    worst = deviations(found["values"], reference["micro_batches"][str(micro_batch)])
    return None if worst[0][1] <= RELATIVE else f"micro-batch {micro_batch}: {worst[:5]}"


def test_a_known_digest_is_accepted_and_an_unknown_one_is_held_to_the_tolerance() -> None:
    values: dict[str, Any] = {
        "losses": [1.0],
        "grad_norms": [],
        "weights": {},
        "adam": {},
        "reports": {},
    }
    reference = {"micro_batches": {"64": values}}
    known = next(iter(KNOWN_DIGESTS[64]))
    far = {**values, "losses": [2.0]}
    assert verdict(64, {"digest": known, "values": far}, reference) is None
    near = {**values, "losses": [1.0 + RELATIVE / 2]}
    assert verdict(64, {"digest": "0" * 64, "values": near}, reference) is None
    failed = verdict(64, {"digest": "0" * 64, "values": far}, reference)
    assert failed is not None
    assert "losses[0]" in failed


@pytest.mark.parametrize("micro_batch", MICRO_BATCHES)
def test_the_learner_updates_match_the_golden_reference(micro_batch: int) -> None:
    found = pinned_record(micro_batch)
    reference = json.loads(REFERENCE.read_text())
    assert reference["format"] == REFERENCE_FORMAT
    family = KNOWN_DIGESTS[micro_batch].get(found["digest"], "an unknown CPU family")
    name, largest = deviations(found["values"], reference["micro_batches"][str(micro_batch)])[0]
    warnings.warn(
        f"learner golden, micro-batch {micro_batch}: digest {found['digest']} ({family}) on "
        f"{cpu_model()}, largest relative deviation {largest:.3g} ({name}) against the "
        f"reference from {reference['cpu']}",
        stacklevel=1,
    )
    failure = verdict(micro_batch, found, reference)
    assert failure is None, failure


def cpu_model(cpuinfo: Path = Path("/proc/cpuinfo")) -> str:
    """The machine's CPU model name, for the record of which CPU computed a run."""
    if not cpuinfo.exists():
        return "unknown"
    for line in cpuinfo.read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return "unknown"


def test_the_golden_run_takes_optimiser_steps_with_the_anchor_and_the_teacher(
    tmp_path: Path,
) -> None:
    inputs = lp.build_inputs("tiny", 1, tmp_path, teacher_examples=400)
    config = lp.production_config("tiny", 256, 2, "cpu", inputs.teacher_hash)
    learner = lp.build_learner(config, inputs.game, configure_learner(config), 64, None)
    assert learner.anchors
    assert config.ppo.imitation is not None
    assert config.ppo.target_kl is not None
    battle = sum(len(t.steps) for t in inputs.steps if t.role == "battle")
    assert battle > 256  # more than one optimiser step per epoch


# -- the precision guard ------------------------------------------------------------------------


def test_the_learner_runs_fp32_with_tf32_off() -> None:
    matmul = torch.backends.cuda.matmul.allow_tf32
    cudnn = torch.backends.cudnn.allow_tf32
    precision = torch.get_float32_matmul_precision()
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        configure_learner(lp.production_config("tiny", 256, 2, "cpu", "0" * 64))
        assert torch.backends.cuda.matmul.allow_tf32 is False
        assert torch.backends.cudnn.allow_tf32 is False
        assert torch.get_float32_matmul_precision() == "highest"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = matmul
        torch.backends.cudnn.allow_tf32 = cudnn
        torch.set_float32_matmul_precision(precision)


def test_the_benchmarks_default_precision_is_fp32() -> None:
    assert inspect.signature(lp.measure).parameters["precision"].default == "fp32"
    networks = lp.build_learner(
        lp.production_config("tiny", 256, 2, "cpu", "0" * 64),
        GameData.from_table(json.loads((engine_data_path(ACTIVE_FORMAT)).read_text())),
        torch.device("cpu"),
        64,
        None,
    ).networks
    assert all(p.dtype == torch.float32 for n in networks.values() for p in n.parameters())


# -- the settings guard -------------------------------------------------------------------------

#: The production PPO settings the learner benchmark measures (the l1 lineage run's).
PRODUCTION_PPO = {
    "epochs": 2,
    "minibatch_size": 256,
    "learning_rate_micro": 150,
    "discount_micro": 1000000,
    "gae_lambda_micro": 950000,
    "clip_micro": 200000,
    "value_coef_micro": 500000,
    "entropy_coef_micro": 10000,
    "max_grad_norm_micro": 500000,
    "adam_beta1_micro": 900000,
    "adam_beta2_micro": 999000,
    "adam_eps_nano": 10,
    "normalize_advantages": True,
    "value_warmup": {"generations": 2},
    "anchor": {
        "kl_micro": 100000,
        "schedule": {"kind": "linear", "final_micro": 0, "generations": 8},
    },
    "target_kl_micro": 100000,
    "imitation": {
        "coef_micro": 100000,
        "share_ppm": 250000,
        "schedule": {"kind": "constant"},
    },
}
#: The run-config hash of each committed training config.
CONFIG_HASHES = {
    "config/training/public-gpu16.json": (
        "851b861232ee1a3f5694cd478473da44b464b9ec086192a181fb77831d735682"
    ),
    "config/training/public-gpu16-window.json": (
        "c205db69d36f64f22ef08ec11e95c757262f7ab3819cf02d363164b20c42c70b"
    ),
}
#: The hash of the benchmark's production config of the public model (teacher hash all zeros).
PRODUCTION_CONFIG_HASH = "40ea9efc560a9ec1344588545bd8705804be310fba545cbb28b24f201f877363"


def test_the_production_ppo_settings_are_unchanged() -> None:
    assert lp.PRODUCTION_PPO == PRODUCTION_PPO
    assert lp.MICRO_BATCH in MICRO_BATCHES  # an operational default the golden run covers


@pytest.mark.parametrize("path", sorted(CONFIG_HASHES))
def test_the_committed_training_configs_are_unchanged(path: str) -> None:
    config = read_run_config(json.loads((lp.ROOT / path).read_text()))
    assert config.hash == CONFIG_HASHES[path], f"{path}: {config.hash}"
    assert config.ppo.minibatch_size == 256
    assert config.ppo.epochs == 4


def test_the_benchmarks_production_config_hash_is_unchanged() -> None:
    config = lp.production_config("public", 256, 2, "cpu", "0" * 64)
    assert config.hash == PRODUCTION_CONFIG_HASH, config.hash
    assert config.ppo.minibatch_size == 256
    assert config.ppo.epochs == 2
    assert config.ppo.target_kl is not None
