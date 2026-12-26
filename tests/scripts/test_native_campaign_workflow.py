"""The native campaign workflow (#1636): the plan bound, pair allow-list and report bar."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]
from areneon_ml.regulation import ACTIVE_FORMAT

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / ".github/workflows/native-campaign.yml"
needs_tools = pytest.mark.skipif(
    shutil.which("jq") is None or shutil.which("bash") is None, reason="needs jq and bash"
)


def doc() -> dict[str, Any]:
    loaded = yaml.safe_load(PATH.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def step(job: str, name_part: str) -> dict[str, Any]:
    for s in doc()["jobs"][job]["steps"]:
        if name_part in s.get("name", ""):
            assert isinstance(s, dict)
            return s
    raise AssertionError(name_part)


HASH = "a" * 64


def pair(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "lineage_id": "lineage-1",
        "run_config_hash": HASH,
        "generation": 3,
        "member": None,
        "checkpoints": {"preview": HASH, "battle": "b" * 64},
        "encoder_version": "enc/1",
        "features_hash": HASH,
        "play": None,
        "policy_id": "policy:" + "c" * 64,
        "mode": "sample",
    }
    base.update(over)
    return base


def plan(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    out = Path(tempfile.mkdtemp()) / "github-output"
    out.write_text("")
    full = {
        "PATH": "/usr/bin:/bin:/usr/local/bin",
        "CAMPAIGN": "probe",
        "SHARDS": "8",
        "GROUPS_IN": "6",
        "COUNT": "1000",
        "TARGETED": "0",
        "LEDGER_SIZE": "100",
        "FEATURE_SETS": "probe-damage/2,probe-outcome/1",
        "FIRST_BATTLE": "0",
        "KNOWN_ERRORS": "",
        "COMMIT": "",
        "SHA": "0" * 40,
        "PAIR": "",
        "PAIR_TESTS": "",
        "GITHUB_OUTPUT": str(out),
    }
    if env.get("PAIR"):
        found = {"format": "pair-tests/1", "policy_id": json.loads(env["PAIR"]).get("policy_id")}
        full["PAIR_TESTS"] = json.dumps(found)
    full.update(env)
    script = step("plan", "the shard plan")["run"]
    return subprocess.run(
        ["bash", "-c", script], env=full, capture_output=True, text=True, check=False
    )


@needs_tools
def test_the_plan_refuses_more_than_three_shards_per_job() -> None:
    result = plan({"SHARDS": "8", "GROUPS_IN": "2"})
    assert result.returncode != 0
    assert "raise groups" in result.stderr


@needs_tools
def test_the_plan_accepts_three_shards_per_job() -> None:
    result = plan({"SHARDS": "8", "GROUPS_IN": "3"})
    assert result.returncode == 0, result.stderr


@needs_tools
def test_the_plan_bound_counts_the_battle_shards_without_the_pairs() -> None:
    # 24 shards, 18 scripted: 6 groups of 3 pass, 5 groups of 4 do not.
    ok = plan({"CAMPAIGN": "battle", "SHARDS": "24", "GROUPS_IN": "6", "PAIR": json.dumps(pair())})
    assert ok.returncode == 0, ok.stderr
    bad = plan({"CAMPAIGN": "battle", "SHARDS": "24", "GROUPS_IN": "5", "PAIR": json.dumps(pair())})
    assert bad.returncode != 0
    assert "raise groups" in bad.stderr


@needs_tools
def test_the_plan_accepts_a_pair_identity() -> None:
    result = plan(
        {"CAMPAIGN": "battle", "SHARDS": "4", "GROUPS_IN": "3", "PAIR": json.dumps(pair())}
    )
    assert result.returncode == 0, result.stderr
    sheet = {"PAIR": json.dumps(pair(sheet_hash=HASH))}
    result = plan({"CAMPAIGN": "battle", "SHARDS": "4", "GROUPS_IN": "3"} | sheet)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "bad",
    [
        pair(extra="x"),
        pair(sheet_hash="x"),
        pair(sheet_hash=None),
        pair(lineage_id="/home/someone/run"),
        pair(lineage_id="C:\\runs\\one"),
        pair(lineage_id="../run"),
        pair(features_hash="~/f"),
        pair(checkpoints={"preview": HASH, "battle": HASH, "path": "x"}),
        pair(play={"temperature_ppm": 1, "weights": "x"}),
        pair(mode="argmax"),
        {k: v for k, v in pair().items() if k != "policy_id"},
    ],
)
@needs_tools
def test_the_plan_refuses_a_pair_identity_that_is_not_the_allow_list(bad: dict[str, Any]) -> None:
    result = plan({"CAMPAIGN": "battle", "SHARDS": "4", "GROUPS_IN": "3", "PAIR": json.dumps(bad)})
    assert result.returncode != 0
    assert "not a pair identity" in result.stderr


@pytest.mark.parametrize(
    "tests",
    [
        "",
        "{}",
        "not json",
        json.dumps({"format": "pair-tests/2", "policy_id": pair()["policy_id"]}),
        json.dumps({"format": "pair-tests/1", "policy_id": "policy:" + "0" * 64}),
        json.dumps({"format": "pair-tests/1", "policy_id": pair()["policy_id"], "path": "/x"}),
    ],
)
@needs_tools
def test_a_campaign_with_a_pair_needs_the_passed_tests_of_that_pair(tests: str) -> None:
    env = {"CAMPAIGN": "battle", "SHARDS": "4", "GROUPS_IN": "3", "PAIR": json.dumps(pair())}
    result = plan(env | {"PAIR_TESTS": tests})
    assert result.returncode != 0
    assert "needs pair_tests: the passed tests of this pair" in result.stderr


def matrix_of(result: subprocess.CompletedProcess[str]) -> list[int]:
    """The shard ids the plan's matrix runs, in order (the matrix is the last stdout line)."""
    groups = json.loads(result.stdout.strip().splitlines()[-1])
    return sorted(int(k) for g in groups for k in g["shards"].split())


@needs_tools
def test_an_empty_pair_runs_every_shard_with_no_shard_set_aside() -> None:
    # Scripted mode: the 3 scripted mixes, so K mod 4 = 3 runs too, any S.
    result = plan({"CAMPAIGN": "battle", "SHARDS": "8", "GROUPS_IN": "3", "PAIR": ""})
    assert result.returncode == 0, result.stderr
    assert matrix_of(result) == list(range(8))


@needs_tools
def test_an_empty_pair_drops_the_multiple_of_four_rule() -> None:
    result = plan({"CAMPAIGN": "battle", "SHARDS": "5", "GROUPS_IN": "2", "PAIR": ""})
    assert result.returncode == 0, result.stderr
    assert matrix_of(result) == [0, 1, 2, 3, 4]


@needs_tools
def test_an_empty_pair_keeps_the_three_shards_per_job_bound() -> None:
    result = plan({"CAMPAIGN": "battle", "SHARDS": "8", "GROUPS_IN": "2", "PAIR": ""})
    assert result.returncode != 0
    assert "raise groups" in result.stderr


@needs_tools
def test_a_pair_sets_aside_the_shards_that_are_the_pairs() -> None:
    env = {"CAMPAIGN": "battle", "SHARDS": "8", "GROUPS_IN": "3", "PAIR": json.dumps(pair())}
    result = plan(env)
    assert result.returncode == 0, result.stderr
    assert matrix_of(result) == [0, 1, 2, 4, 5, 6]


@needs_tools
def test_a_pair_keeps_the_multiple_of_four_rule() -> None:
    env = {"CAMPAIGN": "battle", "SHARDS": "5", "GROUPS_IN": "3", "PAIR": json.dumps(pair())}
    result = plan(env)
    assert result.returncode != 0
    assert "multiple of 4" in result.stderr


@needs_tools
def test_the_targeted_battles_run_alone_or_beside_a_battle_campaign_without_a_pair() -> None:
    env = {"SHARDS": "6", "GROUPS_IN": "2"}
    alone = plan(env | {"CAMPAIGN": "targeted"})
    assert alone.returncode == 0, alone.stderr
    assert matrix_of(alone) == list(range(6))
    beside = plan(env | {"CAMPAIGN": "battle", "TARGETED": "50"})
    assert beside.returncode == 0, beside.stderr
    paired = {"CAMPAIGN": "battle", "SHARDS": "4", "PAIR": json.dumps(pair()), "TARGETED": "50"}
    for refused in ({"CAMPAIGN": "probe", "TARGETED": "50"}, {"TARGETED": "x"}, paired):
        result = plan(env | refused)
        assert result.returncode != 0
        assert "targeted_count" in result.stderr


@needs_tools
@pytest.mark.parametrize(("differences", "passes"), [(0, True), (1, False), (None, False)])
def test_a_targeted_run_fails_on_a_difference(
    differences: int | None, passes: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CAMPAIGN", "targeted")
    report = {} if differences is None else {"differences": differences}
    assert (report_check(report, tmp_path).returncode == 0) is passes


def test_the_ledger_takes_every_targeted_shard() -> None:
    shard = step("shard", "the shards of this group")
    ledger = step("ledger", "the ledger from the shards")
    for s in (shard, ledger):
        assert s["env"]["TARGETED"] == "${{ inputs.targeted_count }}"
    assert "shard --targeted" in shard["run"]
    assert "--targeted-shards" in ledger["run"]
    assert re.search(r'\[\[ -s "targeted/targeted-\$k.jsonl" \]\] \|\| \{.*exit 1', ledger["run"])


def test_the_shard_run_passes_the_pair_identity_only_when_a_pair_is_given() -> None:
    run = step("shard", "the shards of this group")["run"]
    assert re.search(r'-n "\$PAIR" \]\]', run)
    assert "--pair-identity" in run
    assert run.count("--pair-identity") == 1
    assert run.count("--pair-tests") == 1


def test_the_dataset_pins_are_one_marked_env_block_in_the_file() -> None:
    assert doc()["env"] == {
        "DATASET_TAG": "dataset-train-md-v1-4424e6a854a5",
        "DATASET_TARBALL_SHA256": (
            "d51d573e701d94f92d570dddc6f266c32960a3083bb4c6e9796f7091b064bc48"
        ),
        "FORMAT_ID": ACTIVE_FORMAT,
    }
    text = PATH.read_text(encoding="utf-8")
    assert "# ---- Pinned inputs:" in text
    assert "# ---- End of the pinned inputs. ----" in text
    # The pins are not inputs: no dispatch input can change them.
    triggers: dict[Any, Any] = doc()
    inputs = triggers[True]["workflow_dispatch"]["inputs"]  # YAML reads the key `on` as True
    for name in ("dataset", "tag", "sha256", "format"):
        assert not any(name in key for key in inputs)


def report_check(report: dict[str, Any], tmp_path: Path) -> subprocess.CompletedProcess[str]:
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "report.json").write_text(json.dumps(report))
    script = step("ledger", "no difference")["run"]
    return subprocess.run(
        ["bash", "-c", script], cwd=tmp_path, capture_output=True, text=True, check=False
    )


def clean() -> dict[str, Any]:
    return {"fresh": {"differences": 0, "count_mismatches": 0}, "revoked": 0}


@needs_tools
def test_a_clean_report_passes(tmp_path: Path) -> None:
    assert report_check(clean(), tmp_path).returncode == 0


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r["fresh"].update(differences=1),
        lambda r: r["fresh"].update(count_mismatches=2),
        lambda r: r.update(revoked=1),
        lambda r: r.pop("revoked"),
        lambda r: r["fresh"].pop("differences"),
    ],
)
@needs_tools
def test_any_fresh_difference_mismatch_revocation_or_missing_field_fails(
    mutate: Any, tmp_path: Path
) -> None:
    report = clean()
    mutate(report)
    assert report_check(report, tmp_path).returncode != 0


def test_the_report_check_runs_after_the_ledger_artifact_is_uploaded() -> None:
    steps = doc()["jobs"]["ledger"]["steps"]
    names = [s.get("name", "") for s in steps]
    check = names.index(next(n for n in names if "no difference" in n))
    uploads = [
        i
        for i, s in enumerate(steps)
        if str(s.get("uses", "")).startswith("actions/upload-artifact")
    ]
    assert uploads[0] < check


def test_the_shard_upload_keeps_the_evidence_of_a_failed_run() -> None:
    uploads = [
        s
        for s in doc()["jobs"]["shard"]["steps"]
        if str(s.get("uses", "")).startswith("actions/upload-artifact")
    ]
    shards = next(s for s in uploads if "-shards-" in s["with"]["name"])
    assert shards["if"] == "always()"


def test_the_ledger_step_aborts_on_an_empty_shard_in_bash() -> None:
    ledger = step("ledger", "the ledger from the shards")
    assert ledger["shell"] == "bash"
    assert re.search(r"\[\[ -s .* \]\] \|\| \{.*exit 1", ledger["run"])


def test_every_dataset_download_checks_the_manifest_is_synthetic() -> None:
    for job in ("shard", "ledger"):
        data = step(job, "the dataset train-md-v1")
        assert 'data_class")" == "synthetic"' in data["run"], job


@needs_tools
@pytest.mark.parametrize("sets", ["", "probe-damage/2,", "a b", "$(id)"])
def test_the_plan_refuses_feature_sets_that_are_not_a_list_of_ids(sets: str) -> None:
    done = plan({"CAMPAIGN": "probe", "SHARDS": "8", "GROUPS_IN": "8", "FEATURE_SETS": sets})
    assert done.returncode != 0
    assert "feature_sets" in done.stderr


@needs_tools
@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("FIRST_BATTLE", "-1"),
        ("FIRST_BATTLE", "1e6"),
        ("KNOWN_ERRORS", "x"),
        ("KNOWN_ERRORS", "$(id)"),
    ],
)
def test_the_plan_refuses_a_scope_that_is_no_number_or_no_entities(name: str, value: str) -> None:
    done = plan({"CAMPAIGN": "probe", "SHARDS": "8", "GROUPS_IN": "8", name: value})
    assert done.returncode != 0
    assert name.lower() in done.stderr


@needs_tools
def test_the_class_sweep_has_its_shards_and_no_ledger_is_built_without_them() -> None:
    record = "config/native/probe-known-errors.v1.json"
    asked = {"CAMPAIGN": "classes", "SHARDS": "8", "GROUPS_IN": "8", "KNOWN_ERRORS": record}
    done = plan(asked)
    assert done.returncode == 0, done.stderr
    jobs = doc()["jobs"]
    runs = [s["run"] for s in jobs["shard"]["steps"] if "run" in s]
    assert any('--out "shards/shard-$k.jsonl"' in r and '&& class_shard "$k"' in r for r in runs)
    assert any('--classes "$classes"' in s.get("run", "") for s in jobs["ledger"]["steps"])
    assert "inputs.campaign != 'classes'" in jobs["ledger"]["if"]


def test_the_probe_shards_and_ledger_take_the_same_feature_sets() -> None:
    loaded = doc()
    # YAML 1.1 reads the bare key `on` as true.
    triggers: dict[str, Any] = {str(key).lower(): value for key, value in loaded.items()}["true"]
    default = triggers["workflow_dispatch"]["inputs"]["feature_sets"]["default"]
    assert default == "probe-damage/2,probe-outcome/1"
    runs = [s for job in loaded["jobs"].values() for s in job["steps"] if "run" in s]
    using = [s for s in runs if '--feature-sets "$FEATURE_SETS"' in s["run"]]
    assert len(using) == 2
    for s in using:
        assert s["env"]["FEATURE_SETS"] == "${{ inputs.feature_sets }}"
        # The same battles, and the same entities kept out of the evidence.
        assert '--first "$FIRST_BATTLE" --known-errors "$KNOWN_ERRORS"' in s["run"]
        assert s["env"]["FIRST_BATTLE"] == "${{ inputs.first_battle }}"
        assert s["env"]["KNOWN_ERRORS"] == "${{ inputs.known_errors }}"
