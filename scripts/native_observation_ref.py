"""The Python reference driver of the native observation bit-equality harness (ADR-033).

Reads one job as a JSON line on stdin and writes JSON Lines records on stdout (the contract of
``crates/areneon-observe/src/harness.rs``):

    {"index": <line index>, "value": <the view at that point>}
    {"index": <line index>, "refusal": {"class": "...", "message": "...", "line": <int or null>}}

Job: ``{"view", "root", "corpus", "file", "seat"}``. Views answered here: ``reducer`` (the
Python ``ChannelReducer``'s full ``state.to_dict()`` after every ``|request|`` line and at the
end of the channel, or the golden state of a ``reduced/*.json`` file) and ``encoder``
(``Encoder.encode`` of each A1 or A2 decision of the pairs file, as the SHA-256 of each
tensor's bytes, and ``encoder_version``). It reads the committed corpora and decides nothing.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any

import torch
from areneon_ml.model.candidates import UnsupportedCandidate
from areneon_ml.model.encoder import (
    EncodedQuery,
    Encoder,
    EncoderConfig,
    EncodingError,
    encoder_version,
)
from areneon_ml.model.gamedata import GameData
from areneon_ml.reducer import ReducerError, Vocabulary
from areneon_ml.regulation import ACTIVE_FORMAT

from scripts.native_reducer_subset import reducer_records

FORMAT = ACTIVE_FORMAT

# The harness's encoder option set (ADR-033 section 4 gives the main lineage's option sets at A3):
# the small, optionless configuration the encoder tests use. It reaches `bit-equality.json` through
# its `encoder_version`.
HARNESS_ENCODER = EncoderConfig(
    volatile_buckets=4,
    condition_buckets=4,
    max_moves=4,
    max_team=6,
    max_picks=4,
    stat_scale=500.0,
    turn_scale=100.0,
)
OPTION_SET = "harness-default"


class DriverError(Exception):
    """A job this driver cannot answer (an infrastructure failure, not a reference refusal)."""


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _record(index: int, value: Any) -> dict[str, Any]:
    return {"index": index, "value": value}


def _refusal(index: int, error: Exception, line: int | None) -> dict[str, Any]:
    return {
        "index": index,
        "refusal": {"class": type(error).__name__, "message": str(error), "line": line},
    }


def _digest(tensor: torch.Tensor) -> dict[str, Any]:
    flat = tensor.contiguous().reshape(-1)
    data = bytes(flat.view(torch.uint8).tolist()) if flat.numel() else b""
    return {
        "dtype": str(tensor.dtype),
        "shape": list(tensor.shape),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def encoded_value(encoded: EncodedQuery) -> dict[str, Any]:
    return {
        "kind": encoded.kind,
        "tensors": {name: _digest(t) for name, t in sorted(encoded.tensors().items())},
    }


def encoder_records(
    document: dict[str, Any], side: str, encoder: Encoder
) -> Iterator[dict[str, Any]]:
    """Each decision of the pairs file as the encoder sees its A1 (``a1``) or A2 (``a2``) form."""
    for position, decision in enumerate(document["decisions"]):
        shown = decision[side]
        log = document["streams"][side][shown["stream"]][: shown["length"]]
        query = {
            "observation": {
                "kind": decision["kind"],
                "player": decision["seat"],
                "log": log,
                "team": {"team": document["teams"][decision["team"]]},
            },
            "candidates": [{"choice": c, "pending": p} for c, p in decision["candidates"]],
        }
        try:
            yield _record(position, encoded_value(encoder.encode(query)))
        except (EncodingError, ReducerError, UnsupportedCandidate) as error:
            yield _refusal(position, error, None)
            return


def _load_game(root: Path) -> GameData:
    return GameData.from_table(
        _read_json(root / "fixtures" / "showdown" / FORMAT / "engine-data.json")
    )


def answer(job: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """The records of one job."""
    view, root = job["view"], Path(job["root"])
    corpus, file, seat = job["corpus"], job["file"], job["seat"]
    if view == "encoder" and corpus == "encoder-version":
        game = _load_game(root)
        yield _record(0, {OPTION_SET: encoder_version(game, HARNESS_ENCODER)})
    elif view == "encoder" and corpus == "a2-pairs":
        if seat not in ("a1", "a2"):
            raise DriverError("an encoder job names a1 or a2")
        yield from encoder_records(
            _read_json(root / file), seat, Encoder(_load_game(root), HARNESS_ENCODER)
        )
    elif view == "reducer" and corpus == "reduced":
        yield _record(0, _read_json(root / file)["state"])
    elif view == "reducer":
        if seat not in ("p1", "p2"):
            raise DriverError("a reducer job names p1 or p2")
        document = _read_json(root / file)
        vocab = Vocabulary.from_engine_data(
            _read_json(root / "fixtures" / "showdown" / FORMAT / "engine-data-2.json")
        )
        yield from reducer_records(
            seat, document["channels"][seat]["lines"], document["teams"][seat], vocab
        )
    else:
        raise DriverError(f"the Python reference does not answer {view}/{corpus}")


def main(stdin: IO[str], stdout: IO[str]) -> int:
    try:
        job = json.loads(stdin.readline())
        for record in answer(job):
            stdout.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    except (DriverError, KeyError, ValueError, OSError) as error:
        sys.stderr.write(f"native_observation_ref: {type(error).__name__}: {error}\n")
        return 2
    return 0


def serve(stdin: IO[str], stdout: IO[str]) -> int:
    """Answer every job line of ``stdin`` in one process (``--serve``).

    A sweep has thousands of jobs and importing torch costs seconds. A job's records are followed
    by ``{"done":true}``; a job this driver cannot answer gives one ``{"error":...}`` line instead
    (nothing of its records), and the process goes on with the next job.
    """
    for line in stdin:
        if not line.strip():
            continue
        try:
            records = [
                json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                for record in answer(json.loads(line))
            ]
        except (DriverError, KeyError, ValueError, OSError) as error:
            failure = {"error": f"{type(error).__name__}: {error}"}
            stdout.write(json.dumps(failure, ensure_ascii=False, separators=(",", ":")) + "\n")
        else:
            stdout.write("".join(f"{record}\n" for record in records) + '{"done":true}\n')
        stdout.flush()
    return 0


def cli(argv: list[str], stdin: IO[str], stdout: IO[str]) -> int:
    return serve(stdin, stdout) if argv == ["--serve"] else main(stdin, stdout)


if __name__ == "__main__":
    sys.exit(cli(sys.argv[1:], sys.stdin, sys.stdout))
