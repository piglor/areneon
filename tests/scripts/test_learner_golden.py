"""The learner's golden updates, and the guards on its precision and production settings.

A learner change that is meant to compute the same numbers (fewer host syncs, fewer kernel
launches, a vectorised loop) must keep these digests. A change that moves the numbers must
update them in the same PR and show the benchmark's equivalence numbers beside the new digests.

The golden run is the production learner step of ``scripts.learner_production_benchmark`` on
the tiny model: shared trunk, a frozen anchor, the teacher imitation mix with the teacher cache,
``target_kl``, fp32 on the CPU, two updates at micro-batch 64 and at 256. It runs in a child
process pinned to one thread, ATen's AVX2 kernels and MKL's AVX2 code path, so the bits do not
depend on which x86 machine runs it.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_ml.learner.config import read_run_config
from areneon_ml.learner.trainer import configure_learner
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.network import ROLES

from scripts import learner_production_benchmark as lp
from tests.ml.model.support import FORMAT_DIR

#: sha256 of every optimiser step's gradients, the final weights and Adam state of both networks
#: and both updates' reports, per micro-batch.
GOLDEN = {
    64: "fc7786f171607931af9944703c079fdb3cd4331a6dca6c6a310028073c774d95",
    256: "6944224082cdfcae97225c94071e1c78990aad9b11e2a250c15b47fd141f10ab",
}
#: Updates the golden run takes; each is ``epochs`` passes over the decisions in minibatches.
UPDATES = 2
#: The child's pinned numerics: one thread and one instruction-set path for ATen and MKL.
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


def golden_digest(micro_batch: int, directory: Path) -> str:
    """The digest of ``UPDATES`` production learner updates on the tiny model (see the module)."""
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
    steps = [0]

    def gradients(optimiser: torch.optim.Optimizer, *_: Any) -> None:
        steps[0] += 1
        for group in optimiser.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    digest.update(names[id(p)].encode())
                    _feed(digest, p.grad)

    optimisers = {id(o): o for o in learner.optimisers.values()}
    for optimiser in optimisers.values():
        optimiser.register_step_pre_hook(gradients)
    for _ in range(UPDATES):
        report = learner.train(inputs.steps, None, inputs.teacher)
        digest.update(json.dumps(report.as_dict(), sort_keys=True).encode())
    for role in ROLES:
        for name, tensor in sorted(learner.networks[role].state_dict().items()):
            digest.update(f"{role}.{name}".encode())
            _feed(digest, tensor)
    for key in sorted(optimisers):
        state = optimisers[key].state_dict()["state"]
        for index in sorted(state):
            for name, value in sorted(state[index].items()):
                digest.update(f"{index}.{name}".encode())
                _feed(digest, value if isinstance(value, torch.Tensor) else torch.tensor(value))
    digest.update(f"steps:{steps[0]}".encode())
    return digest.hexdigest()


def pinned_digest(micro_batch: int) -> str:
    """``golden_digest`` in a child process with ``PINNED_ENV`` (read by torch at start-up)."""
    with tempfile.TemporaryDirectory(prefix="learner-golden-") as directory:
        code = (
            "import sys; from pathlib import Path;"
            "from tests.scripts.test_learner_golden import golden_digest;"
            "print(golden_digest(int(sys.argv[1]), Path(sys.argv[2])))"
        )
        done = subprocess.run(
            [sys.executable, "-c", code, str(micro_batch), directory],
            cwd=lp.ROOT,
            env={**os.environ, **PINNED_ENV},
            capture_output=True,
            text=True,
            check=True,
        )
    return done.stdout.strip().splitlines()[-1]


@pytest.mark.parametrize("micro_batch", sorted(GOLDEN))
def test_the_learner_updates_are_bit_for_bit_the_golden_ones(micro_batch: int) -> None:
    found = pinned_digest(micro_batch)
    cpu = cpu_model()
    warnings.warn(f"learner golden, micro-batch {micro_batch}: {found} on {cpu}", stacklevel=1)
    assert found == GOLDEN[micro_batch], f"micro-batch {micro_batch}: {found} on {cpu}"


def cpu_model(cpuinfo: Path = Path("/proc/cpuinfo")) -> str:
    """The machine's CPU model name, for the record of which CPU computed a digest."""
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
        GameData.from_table(json.loads((FORMAT_DIR / "engine-data.json").read_text())),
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
    assert lp.MICRO_BATCH == 64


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
