"""scripts/sheet_study.py: the helper of the opponent sheet study's notebook."""

# ruff: noqa: PT018
from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.learner.config import read_run_config

from scripts import native_profile as base
from scripts import sheet_study as study
from scripts import speed_test as st

ROOT = Path(__file__).resolve().parents[2]
HASH = "a" * 64
MACHINE = {"vcpus": 2, "ram_gib": 12.7, "disk_free_gib": 60.0}


def cost(p99: float = 60.0, saved: float = 4.0, rebuilt: float = 900.0) -> dict[str, Any]:
    return {
        "belief_features_hash": HASH,
        "requests": {"open": {"n": 50}, "closed": {"n": 50}, "all": {"n": 100, "p99_ms": p99}},
        "refused": 1,
        "load": {
            "examples": 100,
            "saved": {"extra_pct": saved},
            "rebuilt": {"extra_pct": rebuilt},
        },
    }


def test_a_small_machine_is_refused_with_every_limit_it_misses() -> None:
    study.check_machine(MACHINE)
    with pytest.raises(base.Refused, match=r"vCPUs.*memory \(GiB\).*Pick a CPU runtime"):
        study.check_machine({**MACHINE, "vcpus": 1, "ram_gib": 4.0})


def test_the_results_go_to_the_drive_or_stay_here(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def refused() -> Path:
        raise RuntimeError("no")

    assert study.results_root(lambda: tmp_path, tmp_path / "x") == tmp_path / "areneon-sheet-study"
    assert study.results_root(None, tmp_path) == tmp_path
    assert study.results_root(refused, tmp_path) == tmp_path
    assert "Drive is not available (RuntimeError)" in capsys.readouterr().out


def test_the_install_takes_no_gpu_step_no_native_module_and_no_ledger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps = study.install_steps(ROOT, "piglor/areneon", Path("/node/bin"))
    assert [step.name for step in steps][3:] == [
        "uv",
        "the shipped Python closure (CPU torch: the policy workers)",
        "node packages",
        "the pinned Showdown build",
    ]
    monkeypatch.setattr(base, "setup_steps", lambda *_, **__: steps[1:])
    with pytest.raises(base.Refused, match="no longer has the steps"):
        study.install_steps(ROOT, "piglor/areneon", Path("/node/bin"))


def test_a_rerun_on_the_same_runtime_installs_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[str] = []
    monkeypatch.setattr(base, "install_node", lambda *_: tmp_path / "node/bin")
    monkeypatch.setattr(base, "fetch_dataset", lambda *_: ran.append("dataset"))
    monkeypatch.setattr(
        study, "install_steps", lambda *_: [base.Step("one", ("true",)), base.Step("two", ())]
    )
    (tmp_path / ".tmp").mkdir()

    def note(step: base.Step) -> str:
        ran.append(step.name)
        return ""

    for _ in range(2):
        assert study.install(tmp_path, "r", note) == tmp_path / "node/bin"
    assert ran == ["one", "two", "dataset"]


def test_the_dataset_file_is_downloaded_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    urls: list[str] = []

    def read(url: str, _limit: int) -> bytes:
        urls.append(url)
        return b"tar"

    monkeypatch.setattr(base, "read_url", read)
    (tmp_path / ".tmp").mkdir()
    for _ in range(2):
        assert study.tarball(tmp_path, "piglor/areneon").read_bytes() == b"tar"
    assert len(urls) == 1 and urls[0].startswith("https://github.com/piglor/areneon/releases/")


def test_a_command_s_one_document_is_read_with_node_on_the_path(tmp_path: Path) -> None:
    code = "import json, os; print(json.dumps({'path': os.environ['PATH']}))"
    found = study.last_json([sys.executable, "-c", code], tmp_path, Path("/node/bin"))
    assert found["path"].startswith("/node/bin:")


def test_the_quality_command_holds_the_dataset_to_its_pin() -> None:
    argv = study.quality_argv(Path("/t.tar.gz"), 200)
    assert argv[2:4] == ["--games", "200"] and argv[-1] == base.DATASET_TARBALL_SHA256


def test_the_run_config_is_read_by_the_loop_and_plays_half_its_games_closed() -> None:
    raw = study.run_config(ROOT, HASH, study.PLAN)
    config = read_run_config(raw)
    regulation = json.loads((ROOT / base.ACTIVE_REGULATION).read_text())
    assert config.sheet_regimes is not None
    assert config.sheet_regimes.closed_share_ppm == 500_000
    assert raw["format_id"] == regulation["format_id"]
    assert raw["sheet_regimes"]["open_format"] == regulation["open_format_id"]
    assert raw["learner"]["device"] == "cpu" and raw["generation"]["games"] == 64
    read_run_config(study.run_config(ROOT, HASH, study.SMOKE_PLAN))


class Fake:
    """Stands in for the loop, the cost command and the machine's clock."""

    def __init__(self, found: dict[str, Any]) -> None:
        self.found = found
        self.played: list[str] = []
        self.asked: list[list[str]] = []
        self.reads = 0

    def play(self, step: base.Step) -> str:
        self.played.append(step.argv[step.argv.index("--generations") + 1])
        return ""

    def ask(self, argv: Sequence[str], _root: Path, _node: Path) -> dict[str, Any]:
        self.asked.append(list(argv))
        return self.found

    def stat(self) -> str:
        self.reads += 1
        return f"cpu {900 * self.reads} 0 0 0 0 0 0 {100 * self.reads}\n"


def run(tmp_path: Path, store: st.Store, fake: Fake, plan: dict[str, int]) -> None:
    study.measure_cost(
        ROOT,
        store,
        tmp_path / "work/run",
        HASH,
        plan,
        Path("/n"),
        "host",
        play=fake.play,
        ask=fake.ask,
        stat=fake.stat,
    )


def test_each_block_is_played_measured_and_saved_and_a_rerun_goes_on(tmp_path: Path) -> None:
    store, fake = st.Store(tmp_path / "store"), Fake(cost())
    run(tmp_path, store, fake, {**study.PLAN, "blocks": 2})
    assert fake.played == ["1", "2"]
    run(tmp_path, store, fake, dict(study.PLAN))
    assert fake.played == ["1", "2", "3"]
    assert fake.asked[-1][-4:] == ["--episodes", "256", "--repeats", "3"]
    saved = store.load("cost-3")
    assert saved is not None and saved["host"] == "host" and saved["steal_permille"] == 100
    assert json.loads((tmp_path / "work/run.json").read_text())["lineage_id"] == "sheet-study"


NOTHING = {"n": 0, "p99_ms": 0}


@pytest.mark.parametrize(
    ("wrong", "message"),
    [
        ({"belief_features_hash": "b" * 64}, "another belief"),
        ({"requests": {**cost()["requests"], "closed": NOTHING}}, "no decision"),
        ({"requests": {**cost()["requests"], "open": NOTHING}}, "no decision"),
        ({"load": {**cost()["load"], "examples": 0}}, "no decision"),
        ({"refused": 2}, "refused more than 1%"),
    ],
)
def test_a_cost_that_says_nothing_is_refused_and_not_saved(
    tmp_path: Path, wrong: dict[str, Any], message: str
) -> None:
    store = st.Store(tmp_path / "store")
    with pytest.raises(base.Refused, match=message):
        run(tmp_path, store, Fake({**cost(), **wrong}), dict(study.SMOKE_PLAN))
    assert store.names("cost-") == []


def test_a_quality_report_with_an_empty_point_is_refused() -> None:
    study.check_quality({"points": {"preview": 4, "turn-5": 1}})
    for points in ({}, {"preview": 4, "turn-5": 0}):
        with pytest.raises(base.Refused, match="no decision"):
            study.check_quality({"points": points})


@pytest.mark.parametrize(
    ("blocks", "passed"),
    [
        ([cost(), cost(), cost()], True),
        ([cost(200.0, 25.0)] * 3, True),
        ([cost(), cost(p99=200.1), cost()], False),
        ([cost(), cost(), cost(saved=25.1)], False),
    ],
)
def test_the_gate_passes_only_when_every_block_is_within_both_caps(
    blocks: list[dict[str, Any]], passed: bool
) -> None:
    found = study.verdict(blocks, 3)
    assert found["finished"] and found["passed"] is passed
    assert found["highest_extra_load_pct"]["rebuilt"] == 900.0


def test_an_unfinished_study_has_no_verdict() -> None:
    assert study.verdict([cost()], 3) == {"finished": False, "blocks": 1, "planned": 3}


def test_the_result_holds_both_measurements_and_warns(tmp_path: Path) -> None:
    store = st.Store(tmp_path)
    empty = study.summarise(store, study.PLAN, "c")
    assert empty["quality"] == {} and empty["cost"]["verdict"]["finished"] is False
    store.save("quality", {"chosen_k": {"item": {"k": 4}}, "rows": [1], "identity": {}})
    for number, host in enumerate("aab", 1):
        store.save(f"cost-{number}", {**cost(), "host": host, "steal_permille": 5 * number**2})
    store.save("machine-a", MACHINE)
    found = study.summarise(store, study.PLAN, "c")
    assert found["quality"] == {"chosen_k": {"item": {"k": 4}}, "identity": {}}
    assert found["cost"]["verdict"]["passed"] and found["machines"] == [MACHINE]
    assert any("more than one machine" in note for note in found["notes"])
    assert sum("WARNING" in note for note in found["notes"]) == 2
