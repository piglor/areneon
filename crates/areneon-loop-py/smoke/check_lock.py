"""Hold the extension's PyO3 to the vendored fork's own pin (ADR-032 L3b).

    python3 check_lock.py <fork checkout>

The extension uses exactly the fork's dependency: the same version requirement, the stable-ABI
feature of the fork's `python-module`, and in `Cargo.lock` every `pyo3*` crate at the version and
checksum the fork's lock holds.
"""

import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent


def load(path: Path) -> dict[str, object]:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def pyo3_packages(lock: dict[str, object]) -> dict[str, tuple[str, str]]:
    packages = lock["package"]
    assert isinstance(packages, list)
    return {
        p["name"]: (p["version"], p.get("checksum", ""))
        for p in packages
        if p["name"].startswith("pyo3")
    }


def main() -> None:
    fork = Path(sys.argv[1])
    ours, theirs = load(HERE / "Cargo.toml"), load(fork / "Cargo.toml")
    want, have = theirs["dependencies"]["pyo3"], ours["dependencies"]["pyo3"]
    assert have["version"] == want["version"], (have["version"], want["version"])
    assert set(want["features"]) <= set(have["features"]), "the fork's pyo3 features"
    abi = [f.split("/", 1)[1] for f in theirs["features"]["python-module"] if f.startswith("pyo3/")]
    assert abi == ["abi3-py312"], abi
    assert set(abi) <= set(have["features"]), "the fork's stable-ABI feature"
    ours_lock = pyo3_packages(load(HERE / "Cargo.lock"))
    fork_lock = pyo3_packages(load(fork / "Cargo.lock"))
    assert "pyo3" in ours_lock, "the lock holds pyo3"
    assert ours_lock == fork_lock, (ours_lock, fork_lock)
    version, _checksum = ours_lock["pyo3"]
    print(f"pyo3 {version} and its {len(ours_lock) - 1} companion crates equal the fork's lock")


if __name__ == "__main__":
    main()
