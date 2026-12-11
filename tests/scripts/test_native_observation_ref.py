"""The Python reference driver of the native observation harness."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from areneon_ml.model.encoder import EncodingError
from areneon_ml.reducer import Vocabulary

from scripts import native_observation_ref as ref
from scripts.native_reducer_subset import reducer_records

ROOT = Path(__file__).resolve().parents[2]
FORMAT = ROOT / "fixtures" / "showdown" / ref.FORMAT


def job(view: str, corpus: str, file: str, seat: str) -> dict[str, Any]:
    return {"view": view, "root": str(ROOT), "corpus": corpus, "file": file, "seat": seat}


def run(request: dict[str, Any]) -> tuple[int, list[dict[str, Any]]]:
    out = io.StringIO()
    code = ref.main(io.StringIO(json.dumps(request) + "\n"), out)
    return code, [json.loads(line) for line in out.getvalue().splitlines()]


def battle(corpus: str) -> str:
    return str((FORMAT / corpus / "battle.json").relative_to(ROOT))


def test_the_reducer_view_is_the_state_after_each_request_and_at_the_end() -> None:
    code, records = run(job("reducer", "baton-pass", battle("baton-pass"), "p1"))
    document = json.loads((FORMAT / "baton-pass" / "battle.json").read_text(encoding="utf-8"))
    lines = document["channels"]["p1"]["lines"]
    requests = [i for i, line in enumerate(lines) if line.startswith("|request|")]
    assert code == 0
    assert [r["index"] for r in records] == [*requests, len(lines)]
    assert records[-1]["value"]["schema_version"] == 3
    assert all("refusal" not in r for r in records)


def test_a_refusal_is_a_record_that_ends_the_stream() -> None:
    vocab = Vocabulary.from_engine_data(
        json.loads((FORMAT / "engine-data.json").read_text(encoding="utf-8"))
    )
    document = json.loads((FORMAT / "illusion" / "battle.json").read_text(encoding="utf-8"))
    lines = [*document["channels"]["p1"]["lines"][:30], "|nonsense|x", "|turn|9"]
    records = list(reducer_records("p1", lines, document["teams"]["p1"], vocab))
    assert records[-1]["index"] == 30
    refusal = records[-1]["refusal"]
    assert refusal["class"] == "UnknownLineError"
    assert refusal["line"] == 30
    assert "nonsense" in refusal["message"]
    assert len([r for r in records if "refusal" in r]) == 1


def test_the_golden_view_is_the_reduced_file_itself() -> None:
    path = FORMAT / "reduced" / "p1.json"
    code, records = run(job("reducer", "reduced", str(path.relative_to(ROOT)), "-"))
    assert code == 0
    assert records == [{"index": 0, "value": json.loads(path.read_text(encoding="utf-8"))["state"]}]


def test_the_encoder_view_digests_each_decision_of_both_forms() -> None:
    results = {}
    for seat in ("a1", "a2"):
        code, records = run(
            job("encoder", "a2-pairs", str((FORMAT / "a2-pairs.json").relative_to(ROOT)), seat)
        )
        assert code == 0
        results[seat] = records
    assert len(results["a1"]) == len(results["a2"]) > 40
    # ADR-005: the A1 and A2 forms of a decision give the same tensors
    assert results["a1"] == results["a2"]
    first = results["a1"][0]["value"]
    assert first["kind"] == "preview"
    assert all(len(t["sha256"]) == 64 for t in first["tensors"].values())


def test_the_encoder_version_names_the_harness_option_set() -> None:
    code, records = run(job("encoder", "encoder-version", "-", "-"))
    assert code == 0
    assert list(records[0]["value"]) == [ref.OPTION_SET]
    assert records[0]["value"][ref.OPTION_SET].startswith("enc1:")


def test_an_encoding_refusal_is_a_record(monkeypatch: pytest.MonkeyPatch) -> None:
    class Failing:
        def encode(self, query: dict[str, Any]) -> Any:
            raise EncodingError("no")

    document = {
        "streams": {"a1": [["|x|"]]},
        "teams": [[]],
        "decisions": [
            {
                "a1": {"stream": 0, "length": 1},
                "kind": "preview",
                "seat": "p1",
                "team": 0,
                "candidates": [],
            }
        ],
    }
    records = list(ref.encoder_records(document, "a1", Failing()))  # type: ignore[arg-type]
    assert records == [
        {"index": 0, "refusal": {"class": "EncodingError", "message": "no", "line": None}}
    ]


def test_jobs_it_cannot_answer_fail_the_process_not_the_comparison(
    capsys: pytest.CaptureFixture[str],
) -> None:
    for request in (
        job("public", "random", "x", "p1"),
        job("encoder", "a2-pairs", "x", "p1"),
        job("reducer", "random", "x", "a1"),
        job("reducer", "random", "fixtures/does-not-exist.json", "p1"),
    ):
        code, records = run(request)
        assert code == 2
        assert records == []
    assert "native_observation_ref" in capsys.readouterr().err


def test_serve_answers_every_job_line_in_one_process_and_frames_each_answer() -> None:
    good = job("reducer", "baton-pass", battle("baton-pass"), "p1")
    lines = [
        json.dumps(good),
        "   ",
        json.dumps(job("rows", "baton-pass", battle("baton-pass"), "p1")),
        "not json",
        json.dumps(good),
    ]
    out = io.StringIO()
    assert ref.serve(io.StringIO("\n".join(lines) + "\n"), out) == 0
    answers = out.getvalue().splitlines()
    done = answers.index('{"done":true}')
    one_shot_code, one_shot = run(good)
    assert one_shot_code == 0
    assert [json.loads(line) for line in answers[:done]] == one_shot
    errors = [json.loads(line) for line in answers[done + 1 :] if line.startswith('{"error"')]
    assert len(errors) == 2
    assert "does not answer rows" in errors[0]["error"]
    assert errors[1]["error"].startswith("JSONDecodeError")
    assert answers[-1] == '{"done":true}'
    assert answers.count('{"done":true}') == 2


def test_the_command_line_serves_only_with_the_serve_flag() -> None:
    request = json.dumps(job("reducer", "baton-pass", battle("baton-pass"), "p1")) + "\n"
    served, single = io.StringIO(), io.StringIO()
    assert ref.cli(["--serve"], io.StringIO(request), served) == 0
    assert ref.cli([], io.StringIO(request), single) == 0
    assert served.getvalue() == single.getvalue() + '{"done":true}\n'
