"""The pinned requirements of the Colab learner benchmark, read with the standard library only.

The notebook runs this before anything is installed: importing ``scripts.learner_benchmark``
there would fail, because it pulls in ``areneon_ml`` and its dependencies. Keep this module
free of every import outside the standard library (a test runs it under ``python -I -S``).
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ("ml/pyproject.toml", "packages/schema/python/pyproject.toml")


def runtime_requirements(root: Path = ROOT) -> list[str]:
    """The pinned third-party requirements of the learner, read from the repo's own manifests.

    torch is left out on purpose: Colab brings the CUDA build that matches its driver.
    """
    found: list[str] = []
    for manifest in MANIFESTS:
        project = tomllib.loads((root / manifest).read_text())["project"]
        found += [d for d in project["dependencies"] if not d.startswith(("torch", "areneon-"))]
    return sorted(found)
