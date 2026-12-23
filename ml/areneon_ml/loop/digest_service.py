"""The tensor audit's digest service (ADR-032 section 5.4, ADR-033 section 5.4).

``python -m areneon_ml.loop.digest_service --config RUN_CONFIG --engine-data ENGINE_DATA`` is the
process behind the Node writers' audit of a natively played generation. The native loop records,
per policy decision, the whole-query digest of the tensors it fed the network (``tensor_sha256``).
The writers recompute that digest from the written Episode, which holds only the seat's own
channel, and compare. This service is the recomputation: the Python reference ``Encoder`` (the
run config's own encoder) and ``areneon_ml.model.query_digest``.

Protocol, JSON lines over stdio. The service says ``{"kind": "ready", "encoder_version": ...}``,
then answers each request line ``{"id": N, "query": {...}}`` in order with ``{"id": N,
"digest": HEX}`` or, for a query it refuses, ``{"id": N, "error": RULE}``. A line it cannot read
as a request ends the session (exit 2). The comparison with the recorded digest is the writers'
(``auditNativeTensors``): this process holds no record, and a mismatch is found and voids the
attempt there.

Player perspective only (ADR-008 section 5): the query is exactly ``{observation, candidates}``
with ``observation`` exactly ``{kind, player, log, team}`` and ``team`` exactly ``{team}``. For an
encoder that reads it, the query also carries ``opponent_sheet``, the block the writers recompute
from that same view: it passes the contract's reader rules and an ``oracle-diagnostic`` block,
which holds hidden information, is refused. For an encoder with a feature set it carries
``candidate_features``, the rows the decision was played with, as the record holds them: the
digest shows that they are what the network was fed. Whether the rows themselves are right is the
rows shadow's to show, which recomputes a sample with the pinned probe. A key beyond those (an
opponent's team above all) is refused by rule, so the service cannot be handed anything but one
seat's own channel, own team and legal candidates. An error names a rule, never
a value of the query.

A query without the rows its encoder needs, or with rows its encoder does not read, is refused by
the encoder, so the audit fails closed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

from areneon_contracts.models.v1.opponent_sheet import OpponentSheet
from areneon_contracts.opponent_sheet import sheet_problem
from pydantic import ValidationError

from areneon_ml.learner.config import RunConfigError, read_run_config
from areneon_ml.model.encoder import Encoder, EncoderSession, EncodingError
from areneon_ml.model.gamedata import GameData
from areneon_ml.model.query_digest import DigestError, query_digest
from areneon_ml.reducer import ReducerError

EXIT_FRAME = 2
# Channels reduced at once: the writers' concurrent games interleave their queries on this one
# service, and a decision's query continues the channel of that game's previous one.
MAX_CHANNELS = 32

_QUERY_KEYS = frozenset({"observation", "candidates"})
_SHEET = "opponent_sheet"
_FEATURES = "candidate_features"
_OBSERVATION_KEYS = frozenset({"kind", "player", "log", "team"})
_KINDS = frozenset({"preview", "battle"})
_PLAYERS = frozenset({"p1", "p2"})


class DigestRefused(ValueError):
    """A query the audit does not take, or one the encoder refuses (the message is a rule)."""


def _only(found: Mapping[str, Any], allowed: frozenset[str], what: str) -> None:
    if set(found) != allowed:
        raise DigestRefused(f"the {what} holds only {', '.join(sorted(allowed))}")


def _check_sheet(block: Any) -> None:
    # The model generated from the contract's schema: it refuses whatever the schema refuses (a
    # test holds them together) and takes a tenth of the time, which every decision pays.
    try:
        OpponentSheet.model_validate(block, strict=True)
    except ValidationError:
        # The model's own message quotes the block: only the rule is kept.
        raise DigestRefused("the opponent sheet is not of its contract") from None
    if block["source"]["kind"] == "oracle-diagnostic":
        raise DigestRefused("an oracle-diagnostic opponent sheet is hidden information")
    if sheet_problem(block) is not None:
        raise DigestRefused("the opponent sheet breaks a reader rule of its contract")


def _checked(query: object) -> Mapping[str, Any]:
    if not isinstance(query, Mapping):
        raise DigestRefused("the audit query is an object")
    _only(query, _QUERY_KEYS | ({_SHEET, _FEATURES} & query.keys()), "audit query")
    if _SHEET in query:
        _check_sheet(query[_SHEET])
    observation = query["observation"]
    if not isinstance(observation, Mapping):
        raise DigestRefused("the observation is an object")
    _only(observation, _OBSERVATION_KEYS, "observation")
    if not isinstance(observation["kind"], str) or observation["kind"] not in _KINDS:
        raise DigestRefused("the observation kind is preview or battle")
    if not isinstance(observation["player"], str) or observation["player"] not in _PLAYERS:
        raise DigestRefused("the observation player is p1 or p2")
    log = observation["log"]
    if not isinstance(log, list) or not log or not all(isinstance(line, str) for line in log):
        raise DigestRefused("the observation log is a non-empty list of lines")
    team = observation["team"]
    if not isinstance(team, Mapping):
        raise DigestRefused("the observation team is an object")
    _only(team, frozenset({"team"}), "team")
    if not isinstance(team["team"], list):
        raise DigestRefused("the team is a list of sets")
    candidates = query["candidates"]
    if not isinstance(candidates, list) or not all(
        isinstance(c, Mapping)
        and set(c) == {"choice", "pending"}
        and isinstance(c["choice"], str)
        and isinstance(c["pending"], bool)
        for c in candidates
    ):
        raise DigestRefused("the candidates are a list of {choice, pending}")
    return query


class DigestService:
    """The whole-query digest of one seat's own view, by the reference encoder.

    Each query holds a seat's channel up to a request, and a game's queries are growing prefixes
    of one channel. The service keeps a bounded set of encoder sessions (one reduction per
    channel, most recently used first) and hands a query to the one whose channel it extends, so
    a decision costs its new lines only. The tensors, and so the digest, are those of
    ``Encoder.encode`` on the query alone (a session restarts on any log that is not an
    extension); a refusal leaves no state behind.
    """

    def __init__(self, encoder: Encoder) -> None:
        self._encoder = encoder
        self.version = encoder.version
        self._sessions: list[EncoderSession] = []

    def _session_for(self, query: Mapping[str, Any]) -> EncoderSession:
        found = next((s for s in self._sessions if s.continues(query)), None)
        if found is None:
            if len(self._sessions) < MAX_CHANNELS:
                found = self._encoder.session()
            else:
                found = self._sessions.pop()  # the least recently used restarts on this query
        else:
            self._sessions.remove(found)
        self._sessions.insert(0, found)
        return found

    def digest(self, query: object) -> str:
        """The digest of ``query`` (``{observation, candidates}``), or ``DigestRefused``."""
        checked = _checked(query)
        try:
            return query_digest(self._session_for(checked).encode(checked))
        except (
            EncodingError,
            ReducerError,
            DigestError,
            KeyError,
            ValueError,
            TypeError,
            IndexError,
        ) as error:
            # The encoder's own message may quote the channel: only the rule's class is kept.
            raise DigestRefused(
                f"the encoder refused the query ({type(error).__name__})"
            ) from error


def _say(out: TextIO, value: Mapping[str, Any]) -> None:
    out.write(json.dumps(value, separators=(",", ":")) + "\n")
    out.flush()


def serve(service: DigestService, source: TextIO, out: TextIO) -> int:
    """Answer the requests of ``source`` on ``out`` until it ends (2: an unreadable frame)."""
    _say(out, {"kind": "ready", "encoder_version": service.version})
    for line in source:
        try:
            frame = json.loads(line)
        except ValueError:
            return EXIT_FRAME
        number = frame.get("id") if isinstance(frame, dict) else None
        if not isinstance(number, int) or isinstance(number, bool) or "query" not in frame:
            return EXIT_FRAME
        try:
            _say(out, {"id": number, "digest": service.digest(frame["query"])})
        except DigestRefused as refused:
            _say(out, {"id": number, "error": str(refused)})
    return 0


def main(
    argv: Sequence[str] | None = None, stdin: TextIO | None = None, stdout: TextIO | None = None
) -> int:
    parser = argparse.ArgumentParser(prog="digest_service", description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="the run's TrainingRunConfig")
    parser.add_argument("--engine-data", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        config = read_run_config(json.loads(args.config.read_text(encoding="utf-8")))
        game = GameData.from_table(json.loads(args.engine_data.read_text(encoding="utf-8")))
    except (OSError, ValueError, RunConfigError):
        print("digest-service: the run config or the engine data cannot be read", file=sys.stderr)
        return EXIT_FRAME
    service = DigestService(Encoder(game, config.model.encoder))
    return serve(service, stdin or sys.stdin, stdout or sys.stdout)


if __name__ == "__main__":
    raise SystemExit(main())
