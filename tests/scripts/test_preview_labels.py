"""The label experiment's steps with a stand-in for the older checkout: what is played, on which teams, and what a later session does."""

# ruff: noqa: E501, PT018
from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from scripts import native_profile as base
from scripts import preview_labels as pl
from scripts import preview_practice as pp
from scripts import speed_test as st
from scripts.preview_practice_analysis import whole_lines

ROOT = Path(__file__).resolve().parents[2]
Json = dict[str, Any]
SIX = [f"Mon{k}, L50, M|" for k in range(6)]


class Checkout:
    """Answers what the older checkout would: makes teams, plays by the design, trains and scores by rule."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.played: list[str] = []
        self.calls: list[str] = []
        self.designs: dict[str, Json] = {}
        self.stop_after: int | None = None
        #: Whether the scored networks know the made-up games' effect of the opponent, and react to its six.
        self.good = {"full": True, "full-2": True, "shuffled": False}
        self.always_wins = False
        #: Label matchups whose first game failed.
        self.broken: set[int] = set()
        monkeypatch.setattr(pp, "play", self.play)

    def call(self, step: base.Step) -> str:
        argv = list(step.argv)
        self.calls.append(step.name)
        if "generate" in argv:
            out = Path(argv[argv.index("--out") + 1])
            out.mkdir(parents=True)
            count = int(argv[argv.index("--validation") + 1])
            assert {"--dev", "--training"} <= set(argv)  # the reader refuses a dataset without them
            names = [hashlib.sha256(f"{out.name}{k}".encode()).hexdigest() for k in range(count)]
            rows = [
                {"canonical_team_hash": n, "paste": "Ability: Illusion" if k == 0 else ""}
                for k, n in enumerate(names)
            ]
            (out / "records.validation.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows)
            )
            (out / "manifest.json").write_text("{}")
            return ""
        job = pp.read_json(Path(argv[-1]))
        answer = self.train(job) if "train" in argv else self.score(job, step.name)
        Path(job["out"]).write_text(json.dumps(answer))
        return ""

    def shell(self, argv: Any) -> str:
        return "hash-" + Path(argv[argv.index("--dir") + 1]).name + "\n"

    def play(self, stage: pp.Stage, _minutes: float, tick: Any, _steps: pp.Steps) -> bool:
        design = pp.read_json(stage.design)
        self.designs[stage.out.stem] = design
        done = {json.loads(line)["id"] for line in whole_lines(stage.out)}
        units = [q["id"] for q in design.get("queries", [])] or [
            f"{'label' if stage.kind == 'labels' else 'match'}-{m}"
            for m in range(len(design["matchups"]))
        ][: stage.units]
        with stage.out.open("a") as out:
            for number, unit in enumerate(u for u in units if u not in done):
                if self.stop_after is not None and number >= self.stop_after:
                    tick()
                    return False
                self.played.append(unit)
                out.write(json.dumps({"id": unit, **self.line(stage.kind, design, unit)}) + "\n")
        tick()
        return True

    def line(self, kind: str, design: Json, unit: str) -> Json:
        m = int(unit.rsplit("-", 1)[1]) if kind != "queries" else 0
        if kind == "queries":
            return {"query": {}}
        half, seat = design["matchups"][m]["half"], design["matchups"][m]["seat"]
        if kind == "matches":
            return {
                "half": half,
                "scores": [2, 2 * (m % 3 > 0 or self.always_wins)],
                "forfeits": 0,
                "incidents": 0,
            }
        foe = "p2" if seat == "p1" else "p1"
        channel = [f"|poke|{seat}|own", *(f"|poke|{foe}|{m}{mon}" for mon in SIX)]
        place = sum(x["half"] == half for x in design["matchups"][:m])
        kept = place % design["kept_back_every"] == design["kept_back_every"] - 1
        return {
            "half": half,
            "kept_back": kept,
            "view": {"seat": seat, "team": [], "channel": channel},
            "choices": [],
            "scores": [2, 0],
            "failed": [m in self.broken, False],
        }

    def train(self, job: Json) -> Json:
        name = f"{job['variant']}-{job['settings']['seed']}-{job.get('matchups', 0)}"
        folder = Path(job["export_dir"]) / "checkpoints"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{name}.safetensors").write_text("weights")
        losses = {
            "untrained_training_loss": 0.7,
            "training_loss": 0.6,
            "constant_training_loss": 0.69,
            "kept_back_loss": 0.65,
        }
        return {
            "matchups": job.get("matchups", 40),
            "passes": 2,
            "best_pass": 1,
            **losses,
            "pair": {"preview": name, "battle": "battle"},
        }

    def score(self, job: Json, step: str) -> Json:
        name = step.removeprefix("score: score-").split("-", 1)[1]
        good = self.good.get(name, False)
        out = {}
        for query, orders in job["wanted"].items():
            rng = random.Random(f"{query.rsplit('-', 1)[0]}" if good else f"{name}{query}")
            wins = [rng.random() for _ in range(len(orders) // 2)]
            shifted = good and query.startswith("shuffled")
            out[query] = {
                "win": [w for w in wins for _ in range(2)],
                "play": [0.2, 0.8] if shifted else [0.8, 0.2],
            }
        return out


class Asked(pp.Steps):
    """Hands every command to the stand-in."""

    def __init__(self, checkout: Checkout, log: Path) -> None:
        super().__init__(log)
        self.checkout = checkout

    def run(self, step: base.Step, _tick: Any = None) -> str:
        return self.checkout.call(step)

    def shell(self, _name: str) -> base.Runner:
        return self.checkout.shell


@pytest.fixture
def checkout(monkeypatch: pytest.MonkeyPatch) -> Checkout:
    monkeypatch.setattr(pp, "worker_python", lambda code: code)
    return Checkout(monkeypatch)


def _design() -> Json:
    design = pp.read_json(ROOT / pl.DESIGN)
    for name, spec in design["datasets"].items():
        spec |= {"teams": 90, "dataset_hash": f"hash-{name}"}
    design["labels"] |= {
        "matchups_per_half": 20,
        "kept_back_every": 5,
        "failures_counted_after": [10, 20],
    }
    design["matches"] = {"g3": 40, "blind": 40}
    return design


def _run(tmp_path: Path, checkout: Checkout, session: str = "one", device: str = "cuda") -> pl.Run:
    work = tmp_path / session
    return pl.Run(
        root=ROOT, code=tmp_path / "code", node_bin=tmp_path, design=_design(), work=work, results=pp.Results(tmp_path / "drive"),
        run_dir=tmp_path / "pair", test_datasets=tmp_path / "test", inputs=work / "inputs", trainer_python=tmp_path / "python", device=device,
        most_processes=2, pause=0, session=session, started=time.monotonic(), units_per_hour=5, max_hours=10, steps=Asked(checkout, work / "session.log"),
    )  # fmt: skip


def _finished_test(run: pl.Run) -> None:
    """A made-up finished test whose games follow the same numbers the good networks predict."""
    pl.make_teams(run)
    pl.smoke_inputs(run)
    plan = pp.read_json(run.inputs / "finished-plan.json")
    games = []
    for own in plan["owns"]:
        for o in range(4):
            rng = random.Random(f"g1-{own['i']}-{o}")
            wins = [rng.random() for _ in range(8)]
            for r in range(40):
                draw = random.Random(f"{own['i']}-{o}-{r}")
                played = [
                    {"score2": 2 * (draw.random() < w), "v1_ppm": draw.randrange(1_000_000)}
                    for w in wins
                ]
                games.append(json.dumps({"id": f"{r}-{own['i']}-{o}", "games": played}))
    (run.inputs / "finished-games.jsonl").write_text("\n".join(games) + "\n")


def test_a_good_network_goes_through_every_gate_on_teams_that_meet_only_once(
    tmp_path: Path, checkout: Checkout
) -> None:
    run = _run(tmp_path, checkout)
    _finished_test(run)
    earlier = whole_lines(run.path("datasets") / "label-uniform/records.validation.jsonl")[5]
    used_before = json.loads(earlier)["canonical_team_hash"]
    (run.inputs / "earlier-teams.txt").write_text(used_before + "\n")
    result = pl.Experiment(run).judge()
    assert result["verdict"] == "pass", result
    assert result["g1"]["full"]["lower_bound"] > 0.15 >= result["g1"]["shuffled"]["lower_bound"]
    assert result["labels"] == {"label_games": 80, "failed_share": 0.0}
    assert result["g2"] == {"moved": 0.6, "original_moved": 0.0, "decisions": 8}
    assert set(result["training"]["kept_back_loss_by_matchups"]) == {"40", "1500", "3000"}
    # No team is in two parts, none was used before, none has Illusion; the driver is told of the parts before.
    parts = [checkout.designs[name] for name in ("labels", "g3", "blind")]
    teams = [{t for m in d["matchups"] for t in (m["own"], m["foe"])} for d in parts]
    test = {t for m in checkout.designs["g1-queries"]["matchups"] for t in (m["own"], m["foe"])}
    assert [len(t) for t in teams] == [80, 80, 80]
    assert not teams[0] & teams[1] and not teams[0] & teams[2] and not teams[1] & teams[2]
    assert not teams[0] & test and used_before not in teams[0]
    illusion = {hashlib.sha256(f"{n}0".encode()).hexdigest() for n in run.design["datasets"]}
    assert not illusion & set().union(*teams)
    assert (
        set(parts[1]["earlier_teams"]) == teams[0]
        and set(parts[2]["earlier_teams"]) == teams[0] | teams[1]
    )
    assert (
        len({d["key"] for d in checkout.designs.values()}) == 4
    )  # labels (and their queries), the finished test, two matches
    # Halves and seats are balanced in every part.
    for d in parts:
        assert {(m["half"], m["seat"]) for m in d["matchups"][:4]} == {
            (h, s) for h in run.design["halves"] for s in ("p1", "p2")
        }
    # The blind pair is shown the first label matchup's six, whoever plays; the original pair is itself.
    assert parts[2]["opponent_pair"]["blind_to"] == [f"0{mon}" for mon in SIX]
    assert (
        parts[1]["opponent_pair"] == run.design["pair"]
        and "blind_to" not in parts[1]["opponent_pair"]
    )
    assert "PASS" in pl.sentences(result) and "over 40 pairs" in pl.sentences(result)


def test_each_variant_is_asked_with_its_own_opponents(tmp_path: Path, checkout: Checkout) -> None:
    run = _run(tmp_path, checkout)
    _finished_test(run)
    _, rows = pl.Experiment(run).labels()
    queries = {q["id"]: q for q in pl.label_queries(rows)}
    assert len(queries) == 3 * 40 and "six" not in queries["full-7"]
    assert {tuple(q["six"]) for name, q in queries.items() if name.startswith("blind")} == {
        tuple(f"0{mon}" for mon in SIX)
    }
    by_number = {int(row["id"].removeprefix("label-")): row for row in rows}
    for m, row in by_number.items():
        other = int(queries[f"shuffled-{m}"]["six"][0].split("Mon")[0])
        assert other != m
        assert [by_number[other][k] for k in ("half", "kept_back")] == [
            row["half"],
            row["kept_back"],
        ]


def test_the_first_failed_gate_ends_it_and_nothing_later_is_played(
    tmp_path: Path, checkout: Checkout
) -> None:
    checkout.good["full"] = False
    run = _run(tmp_path, checkout)
    _finished_test(run)
    result = pl.Experiment(run).judge()
    assert result["verdict"] == "stop at G1"
    assert not {"g3", "blind"} & set(checkout.designs) and "G2" not in pl.sentences(result)
    checkout.good |= {"full": True, "shuffled": True}
    (tmp_path / "two").mkdir()
    run = _run(tmp_path / "two", checkout)
    _finished_test(run)
    assert pl.Experiment(run).judge()["verdict"] == "invalid"


def test_a_later_session_on_another_machine_goes_on_and_repeats_no_game(
    tmp_path: Path, checkout: Checkout
) -> None:
    run = _run(tmp_path, checkout)
    _finished_test(run)
    checkout.stop_after = 15
    with pytest.raises(pl.NotFinished, match="labels"):
        pl.Experiment(run).judge()
    checkout.stop_after = None
    second = _run(tmp_path, checkout, "two")
    shutil.copytree(run.inputs, second.inputs)
    result = pl.Experiment(second).judge()
    assert result["verdict"] == "pass"
    games = [unit for unit in checkout.played if unit.startswith(("label", "match"))]
    assert len(games) == 40 + 40 + 40
    assert (
        len([u for u in games if u.startswith("label")])
        == len({u for u in games if u.startswith("label")})
        == 40
    )
    # A third session finds everything done: it makes the teams again and plays, trains and scores nothing.
    before, calls = len(checkout.played), len(checkout.calls)
    third = _run(tmp_path, checkout, "three")
    shutil.copytree(run.inputs, third.inputs)
    experiment = pl.Experiment(third)
    assert {k: v for k, v in experiment.judge().items() if k != "training"} == {
        k: v for k, v in result.items() if k != "training"
    }
    assert len(checkout.played) == before
    assert all(name.startswith("teams") for name in checkout.calls[calls:])
    assert (
        third.path("trained") / "checkpoints/full-1-0.safetensors"
    ).is_file()  # brought from the results folder
    experiment.forget()
    assert not (tmp_path / "drive/trained").exists() and not third.path("trained").exists()


def test_the_time_and_the_units_of_all_sessions_are_held(
    tmp_path: Path, checkout: Checkout
) -> None:
    run = _run(tmp_path, checkout)
    assert run.minutes() == pytest.approx(600, abs=1)
    _finished_test(run)
    run.results.record_hours("before", 15, 5)
    run.results.record_hours("one", 0.5, 5)  # this session's own note is not counted twice
    assert run.minutes() == pytest.approx(60, abs=1)
    run.results.record_hours("before", 16, 5)
    with pytest.raises(pl.NotFinished, match="no time is left"):
        pl.Experiment(run).labels()


def test_without_a_gpu_the_label_games_are_played_and_the_training_is_refused(
    tmp_path: Path, checkout: Checkout
) -> None:
    run = _run(tmp_path, checkout, device="cpu")
    _finished_test(run)
    with pytest.raises(pl.Refused, match="no GPU to train on"):
        pl.Experiment(run).judge()
    assert (tmp_path / "drive/labels.jsonl").is_file()


def test_lines_that_cannot_be_kept_stop_the_step(
    tmp_path: Path, checkout: Checkout, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run(tmp_path, checkout)
    _finished_test(run)
    monkeypatch.setattr(pp.Keeper, "finish", lambda _self, pause: False)
    with pytest.raises(pl.Refused, match="could not be copied"):
        pl.Experiment(run).labels()
    assert run.unsaved == run.path("labels.jsonl")


def test_wrong_or_too_few_teams_are_refused(tmp_path: Path, checkout: Checkout) -> None:
    run = _run(tmp_path, checkout)
    run.design["datasets"]["match-uniform"]["dataset_hash"] = "other"
    with pytest.raises(pl.Refused, match=r"not the planned ones.*match-uniform"):
        pl.make_teams(run)
    with pytest.raises(pl.Refused, match="usable teams"):
        pl.matchups(run, pl.Pick("label", "x", 50, frozenset()))


def test_the_smoke_runs_every_step_and_expects_a_random_network_to_fail(
    tmp_path: Path, checkout: Checkout
) -> None:
    checkout.good = {}
    run = _run(tmp_path, checkout)
    pair = {**run.design["pair"], "preview": "tiny"}
    run.design = pl.smoke_design(run.design, pair)
    result = pl.smoke(run)
    assert (
        result["steps"] == ["blind", "g1", "g2", "g3", "labels", "training"]
        and result["verdict"] == "stop at G1"
    )
    assert checkout.designs["blind"]["opponent_pair"]["blind_to"]
    played = len(checkout.played)
    assert pl.smoke(run) == result and len(checkout.played) == played
    (tmp_path / "again").mkdir()
    checkout.good, checkout.always_wins = {"full": True, "full-2": True}, True
    lucky = _run(tmp_path / "again", checkout)
    lucky.design = pl.smoke_design(lucky.design, pair)
    _finished_test(lucky)
    with pytest.raises(pl.Refused, match="cannot reach the verdict"):
        pl.smoke(lucky)


# ---- the owner's small file ----


def _owner(tmp_path: Path) -> tuple[Path, Path]:
    test, datasets = tmp_path / "finished", tmp_path / "datasets"
    (test / "full").mkdir(parents=True)
    (test / "plan.json").write_text("{}")
    (test / "full/units.1of2.jsonl").write_text('{"id":"b"}\n')
    (test / "full/units.0of2.jsonl").write_text('{"id":"a"}\n')
    for name in ("train", "eval", "later"):
        (datasets / name).mkdir(parents=True)
        (datasets / name / "records.training.jsonl").write_text(
            json.dumps({"canonical_team_hash": name}) + "\n"
        )
    return test, datasets


def test_the_small_file_is_the_planned_one_or_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    test, datasets = _owner(tmp_path)
    out = tmp_path / "in.zip"
    hashes = pl.pack(test, datasets, ["train", "eval"], out)
    design = {"inputs": hashes, "earlier_datasets": ["train", "eval"]}
    to = pl.unpack(design, out, tmp_path / "to")
    assert (to / "finished-games.jsonl").read_text() == '{"id":"a"}\n{"id":"b"}\n'
    assert (to / "earlier-teams.txt").read_text() == "eval\ntrain\n"
    with pytest.raises(pl.Refused, match="not the file the plan names"):
        pl.unpack({"inputs": {**hashes, "earlier-teams.txt": "0"}}, out, to)
    with pytest.raises(pl.Refused, match=r"is not in the folder .*pack`"):
        pl.unpack(design, tmp_path / "none.zip", to)
    out.write_bytes(b"cut")
    with pytest.raises(pl.Refused, match="cannot be read"):
        pl.unpack(design, out, to)
    with pytest.raises(pl.Refused, match="private folder"):
        pl.pack(tmp_path / "private-data", datasets, [], out)
    monkeypatch.setattr(pp, "read_json", lambda _p: design)
    argv = ["pack", "--finished-test", str(test), "--datasets", str(datasets), "--out", str(out)]
    assert pl.main(argv) == 0 and pl.DRIVE_FOLDER in capsys.readouterr().out
    design["inputs"] = {**hashes, "finished-plan.json": "0"}
    assert (
        pl.main(argv) == 1
        and "not the planned files: finished-plan.json" in capsys.readouterr().err
    )
    assert pl.main([*argv[:2], str(tmp_path / "none"), *argv[3:]]) == 1
    assert "not packed" in capsys.readouterr().err


def test_the_networks_file_may_stay_where_the_practice_experiment_left_it(tmp_path: Path) -> None:
    folder, practice = tmp_path / pl.DRIVE_FOLDER, tmp_path / pp.DRIVE_FOLDER
    folder.mkdir()
    practice.mkdir()
    assert pl.find_network(folder) == folder / pp.PACK_NAME
    (practice / pp.PACK_NAME).touch()
    assert pl.find_network(folder) == practice / pp.PACK_NAME
    (folder / pp.PACK_NAME).touch()
    assert pl.find_network(folder) == folder / pp.PACK_NAME


# ---- the older checkout ----


def test_the_driver_is_the_only_change_and_names_the_run(tmp_path: Path) -> None:
    code = tmp_path / "code"
    (code / "packages/team-dataset/scripts").mkdir(parents=True)
    pl.place_driver(ROOT, code)
    pl.place_driver(ROOT, code)
    placed = {str(p.relative_to(code)) for p in code.rglob("*.ts")}
    assert placed == {
        pp.SCRIPT,
        *(str(p.relative_to(ROOT)) for folder in pl.SOURCES for p in (ROOT / folder).glob("*.ts")),
    }
    clone = tmp_path / "clone"
    for folder in pl.SOURCES:
        shutil.copytree(ROOT / folder, clone / folder)
    for name in (
        pl.DESIGN,
        pl.TRAINER,
        "scripts/preview_labels_gates.py",
        "scripts/preview_labels.py",
    ):
        (clone / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, clone / name)
    assert pl.identity(clone) == pl.identity(ROOT)
    (clone / pl.TRAINER).write_text("changed")
    assert pl.identity(clone) != pl.identity(ROOT)


def test_the_trainer_gets_the_drivers_cuda_or_stays_on_the_cpu(tmp_path: Path) -> None:
    steps: list[base.Step] = []

    class Noted(pp.Steps):
        def run(self, step: base.Step, _tick: Any = None) -> str:
            steps.append(step)
            return ""

    noted = Noted(tmp_path / "log")

    def none(_argv: Any) -> str:
        raise FileNotFoundError("nvidia-smi")

    assert (
        pl.install_trainer(tmp_path, noted, none) == (tmp_path / ".venv/bin/python", "cpu")
        and steps == []
    )
    for name in ("ml/pyproject.toml", "packages/schema/python/pyproject.toml"):
        (tmp_path / name).parent.mkdir(parents=True)
        shutil.copyfile(ROOT / name, tmp_path / name)
    (tmp_path / ".tmp").mkdir()
    for _ in range(2):
        python, device = pl.install_trainer(tmp_path, noted, lambda _argv: "CUDA Version: 99.0")
        assert device == "cuda" and python == tmp_path / ".tmp/gpu-venv/bin/python"
    assert len(steps) == 4
    argv = steps[1].argv
    newest = base.CUDA_INDEXES[0][2]
    assert argv[argv.index("--index-url") + 1] == f"https://download.pytorch.org/whl/{newest}"


def test_the_committed_plan_is_the_accepted_one() -> None:
    design = pp.read_json(ROOT / pl.DESIGN)
    assert design["labels"].pop("failures_counted_after") == [1500, 3000]
    assert design["labels"] == {
        "matchups_per_half": 3000,
        "kept_back_every": 10,
        "choices": {"network": 4, "random": 4},
    }
    assert design["matches"] == {"g3": 1600, "blind": 3400}
    practice = pp.read_json(ROOT / pp.DESIGN)
    for name in ("pair", "code_commit", "showdown_commit", "feature_set_hash", "format_id"):
        assert design[name] == practice[name]
    networks = design["training"]["networks"]
    assert {n: v["variant"] for n, v in networks.items()} == {
        "full": "full",
        "full-2": "full",
        "blind": "blind",
        "shuffled": "shuffled",
        "full-1500": "full",
        "full-3000": "full",
    }
    assert design["training"]["settings"]["learning_rate"] == 3e-5
    # Enough teams for every part, with some to spare for the ones left out.
    assert all(
        spec["teams"] >= 1.05 * (6000 if name.startswith("label") else 5000)
        for name, spec in design["datasets"].items()
    )


def test_too_many_failed_label_games_stop_the_games_there(
    tmp_path: Path, checkout: Checkout
) -> None:
    checkout.broken = {3}  # 1 of the first 20 games
    run = _run(tmp_path, checkout)
    _finished_test(run)
    result = pl.Experiment(run).judge()
    assert result["verdict"] == "invalid" and result["labels"] == {
        "label_games": 20,
        "failed_share": 0.05,
    }
    assert checkout.played == [f"label-{m}" for m in range(10)]
    assert not [name for name in checkout.calls if name.startswith("train")]


def test_no_step_that_costs_time_starts_when_the_time_or_the_units_are_used_up(
    tmp_path: Path, checkout: Checkout
) -> None:
    run = _run(tmp_path, checkout)
    _finished_test(run)
    experiment = pl.Experiment(run)
    experiment.label_games()
    run.results.record_hours("before", 16, 5)  # 80 units
    before = list(checkout.calls)
    with pytest.raises(pl.NotFinished, match="no time is left for: queries"):
        experiment.training()
    with pytest.raises(pl.NotFinished, match="no time is left for: train: x"):
        run.torch("train", "x", {})
    shutil.rmtree(run.path("datasets"))
    with pytest.raises(pl.NotFinished, match="no time is left for: teams"):
        pl.make_teams(run)
    assert checkout.calls == before


def test_a_command_is_ended_when_the_time_is_up(tmp_path: Path) -> None:
    steps = pp.Steps(tmp_path / "log")
    assert pl.timed_step(steps, base.Step("quick", (sys.executable, "-c", "")), 1) == ""
    start = time.monotonic()
    with pytest.raises(pl.NotFinished, match="is up during: slow"):
        pl.timed_step(
            steps, base.Step("slow", (sys.executable, "-c", "import time; time.sleep(60)")), 0.005
        )
    assert time.monotonic() - start < 30


def test_a_step_that_drive_refuses_is_tried_again_and_kept_here_when_it_never_works(
    tmp_path: Path,
    checkout: Checkout,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run = _run(tmp_path, checkout)
    write = pp.write_whole
    refusals = 2

    def write_whole(path: Path, text: str) -> None:
        nonlocal refusals
        if path.is_relative_to(run.results.folder) and refusals > 0:
            refusals -= 1
            raise OSError("Drive is busy")
        write(path, text)

    monkeypatch.setattr(pp, "write_whole", write_whole)
    assert (
        run.kept("one", lambda: {"a": 1})
        == {"a": 1}
        == pp.read_json(run.results.folder / "one.json")
    )
    assert "attempt 2 of 10" in capsys.readouterr().out and run.unsaved is None
    refusals = 1000
    with pytest.raises(pl.Refused, match="the step two could not be saved"):
        run.kept("two", lambda: {"b": 2})
    assert run.unsaved == run.path("steps/two.json")
    assert pp.read_json(run.path("steps/two.json")) == {"b": 2}


def test_the_processes_follow_the_free_memory(
    tmp_path: Path, checkout: Checkout, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run(tmp_path, checkout)
    run.most_processes = 12
    for free in (60.0, 20.0, 8.0, 3.0):
        monkeypatch.setattr(pl, "available_gib", lambda _text, free=free: free)
        for workers, gib in pl.GIB_PER_PROCESS.items():
            assert run.process_count(workers) == max(1, min(12, int((free - pl.GIB_LEFT) / gib)))
    assert run.process_count(1) == 1
    monkeypatch.undo()
    assert (
        pl.available_gib("MemTotal: 9 kB\nMemAvailable:  2097152 kB\n") == 2.0
        and pl.available_gib("") == 0
    )


def test_the_memory_of_all_children_is_counted(tmp_path: Path) -> None:
    for pid, parent, kb in ((1, 0, 9), (10, 1, 1 << 20), (11, 10, 1 << 19), (12, 7, 5)):
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "stat").write_text(f"{pid} (a (b) c) S {parent} 1 1")
        (tmp_path / str(pid) / "smaps_rollup").write_text(
            f"Rss: 1 kB\nPss:   {kb} kB\nPss_Dirty: 7 kB\n"
        )
    (tmp_path / "13").mkdir()
    (tmp_path / "13/stat").write_text("cut")
    (tmp_path / "14").mkdir()
    (tmp_path / "14/stat").write_text("14 (gone) S 1 1 1")
    assert pl.tree_gib(1, tmp_path) == 1.5
    program = "import time; b = bytearray(60_000_000); print(1, flush=True); time.sleep(60)"
    with subprocess.Popen([sys.executable, "-c", program], stdout=subprocess.PIPE) as child:
        assert child.stdout is not None
        child.stdout.readline()
        with pl.MemoryWatch(every=0.05) as watch:
            time.sleep(0.2)
        child.kill()
    assert watch.most > 0.05


def test_every_committed_hash_is_a_whole_hash() -> None:
    design = pp.read_json(ROOT / pl.DESIGN)
    hashes = [spec["dataset_hash"] for spec in design["datasets"].values()]
    hashes += design["inputs"].values()
    assert len(hashes) == 7 and all(re.fullmatch(r"[0-9a-f]{64}", value) for value in hashes)


def test_a_training_step_that_fails_says_why_and_not_what_it_printed_before(
    tmp_path: Path, checkout: Checkout
) -> None:
    run = _run(tmp_path, checkout)
    run.steps = pp.Steps(tmp_path / "log")
    run.trainer_python = Path(sys.executable)
    run.root = tmp_path
    run.code.mkdir()
    trainer = tmp_path / pl.TRAINER
    trainer.parent.mkdir()
    trainer.write_text("print('pass 1')\nraise MemoryError('the GPU is full')\n")
    with pytest.raises(st.CommandFailed, match=r"^MemoryError: the GPU is full") as caught:
        run.torch("train", "train-full", {})
    assert caught.value.name == "train: train-full" and "pass 1" in caught.value.last


def test_label_games_finished_before_a_failure_are_kept_and_not_played_again(
    tmp_path: Path, checkout: Checkout, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run(tmp_path, checkout)
    _finished_test(run)
    play = checkout.play

    def fails(stage: pp.Stage, minutes: float, tick: Any, steps: pp.Steps) -> bool:
        play(
            stage, minutes, lambda: None, steps
        )  # no copy while it plays: only the last one is left
        with stage.out.open("a") as out:
            out.write('{"id": "label-9", "cut sh')
        raise st.CommandFailed("games: labels", 1, 60, "PracticeError: a game process ended (null)")

    checkout.stop_after = 7
    monkeypatch.setattr(pp, "play", fails)
    with pytest.raises(st.CommandFailed):
        pl.Experiment(run).labels()
    assert pp.kept_units(run.results) == {
        "labels.jsonl": 7 - 1
    }  # this stand-in writes no head line
    shutil.rmtree(run.work)  # the runtime is gone
    monkeypatch.setattr(pp, "play", play)
    checkout.stop_after = None
    before = list(checkout.played)
    later = _run(tmp_path, checkout, "two")
    _finished_test(later)
    later.results.restore(later.path("labels.jsonl"))
    assert len(whole_lines(later.path("labels.jsonl"))) == 7
    pl.Experiment(later).labels(7)
    assert checkout.played == before
