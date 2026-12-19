"""The native battle server (ADR-031 N2): the vendored Ninjask fork's batched battles over frames.

``python battle_server.py --dex FORMAT_EXPORT.json --in PIPE --out PIPE [--slots N]`` serves
``start``, ``step`` and ``release`` requests until its input closes. A frame is a 4-byte
little-endian length and that many bytes of JSON. It is the process the TS adapter
(``packages/native-engine-bridge``) talks to; it holds no Areneon rule: teams arrive packed,
choices as Showdown text, and everything it returns is what the engine wrote or answered.

Per battle (one slot of one ``ninjask.Batch``): the start and each step return the lines the two
players' channels gained, the draws the engine made, whether the battle ended, the winner and the
turn, and, for each seat whose current request needs a choice, its candidates with the engine's
verdict on each (a candidate is judged on a copy of the battle, so the real battle is never
touched). ``mode`` ``natural`` lets the engine draw by itself; ``forced`` answers the draws a
trace gives.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from typing import Any, BinaryIO

import ninjask

SEATS = ("p1", "p2")
HEAD = 4
#: The largest frame read: a batch of battles is a few megabytes; more is a fault, not a request.
MAX_FRAME = 256 << 20
#: A battle ends only by its own rules or by a ``forcetie`` command: no engine turn limit.
NO_TURN_LIMIT = 1_000_000
#: What the pinned engine's ``>forcetie`` writes to every channel: a blank line, then the tie.
#: The engine has no forced tie and the runner's turn cap needs one, so the server writes the
#: same two lines and ends the battle (the differential checks it on recorded traces of the cap).
FORCED_TIE_LINES = ["|", "|tie"]

Draws = list[tuple[str, list[str], list[str]]]


# What ninjask's refusal of an unported team starts with (its UNPORTED_REFUSAL_PREFIX).
UNPORTED_REFUSAL_PREFIX = "unsupported "


def draws_out(raw: Draws) -> list[dict[str, Any]]:
    return [{"method": m, "args": list(a), "result": list(r)} for m, a, r in raw]


def draws_in(items: list[dict[str, Any]]) -> Draws:
    return [(d["method"], list(d["args"]), list(d["result"])) for d in items]


class Server:
    def __init__(self, dex: ninjask.Dex, slots: int) -> None:
        self.batch = ninjask.Batch(dex, slots, names=SEATS, channels=True, record_draws=True)
        self.batch.turn_limit = NO_TURN_LIMIT
        self.free = list(range(slots - 1, -1, -1))
        self.handles: dict[str, dict[str, Any]] = {}
        self.next_handle = 0

    # -- what a call returns ----------------------------------------------------------------

    def lines(self, state: dict[str, Any]) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for seat in SEATS:
            got = self.batch.channel(state["slot"], seat, state["cursor"][seat])
            state["cursor"][seat] += len(got)
            out[seat] = got
        return out

    def verdicts(self, slot: int, seat: str, judge: str) -> list[dict[str, Any]] | None:
        """Every candidate of the current request of seat with its verdict (None: a wait)."""
        candidates = self.batch.candidates(slot, seat)
        if not candidates:
            return None
        # "none": candidates as the engine lists them, unjudged (a played game needs no verdict).
        base = None if judge == "none" else self.batch.battle(slot)
        out = []
        for choice, pending in candidates:
            if base is None or (not pending and judge == "pending"):
                out.append({"choice": choice, "pending": pending, "legal": True})
                continue
            try:
                base.copy().choose(seat, choice)
                legal = True
            except ValueError:
                legal = False
            out.append({"choice": choice, "pending": pending, "legal": legal})
        return out

    def output(self, state: dict[str, Any]) -> dict[str, Any]:
        slot = state["slot"]
        channels = self.lines(state)
        draws = draws_out(self.batch.take_draws(slot))
        if state["tied"] and not state["tie_written"]:
            state["tie_written"] = True
            for seat in SEATS:
                channels[seat] = [*channels[seat], *FORCED_TIE_LINES]
        ended = self.batch.done(slot) or state["tied"]
        masks: dict[str, Any] = {}
        hashes: dict[str, Any] = {}
        if not ended:
            for seat in SEATS:
                masks[seat] = self.verdicts(slot, seat, state["judge"])
                hashes[seat] = self.batch.request_hash(slot, seat)
        winner = self.batch.winner(slot) if ended and not state["tied"] else None
        return {
            "channels": channels,
            "draws": draws,
            "ended": ended,
            "winner": winner,
            "turns": self.batch.turn(slot),
            "candidates": masks,
            "request_hash": hashes,
        }

    # -- the requests -----------------------------------------------------------------------

    def start(self, item: dict[str, Any]) -> dict[str, Any]:
        if not self.free:
            raise RuntimeError("no free slot")
        slot = self.free.pop()
        try:
            forced = draws_in(item["draws"]) if item["mode"] == "forced" else None
            teams = item["teams"]
            self.batch.reset(slot, teams["p1"], teams["p2"], item["seed"], forced)
        except BaseException:
            self.free.append(slot)
            raise
        handle = f"{item['battle_id']}#{self.next_handle}"
        self.next_handle += 1
        state = {
            "slot": slot,
            "cursor": {"p1": 0, "p2": 0},
            "mode": item["mode"],
            "judge": item["judge"],
            "tied": False,
            "tie_written": False,
        }
        self.handles[handle] = state
        return {"handle": handle, "output": self.output(state)}

    def step(self, item: dict[str, Any]) -> dict[str, Any]:
        state = self.handles[item["handle"]]
        slot = state["slot"]
        if state["mode"] == "forced":
            self.batch.set_forced_draws(slot, draws_in(item["draws"]))
        for action in item["actions"]:
            if action["kind"] == "choice":
                side = SEATS.index(action["seat"])
                self.batch.choose([(slot, side, action["choice"])])
            elif action["command"] == "forcetie":
                # As the engine's win(): once the battle has ended a tie changes nothing.
                state["tied"] = state["tied"] or not self.batch.done(slot)
            else:
                raise ValueError("unknown command")
        return {"output": self.output(state)}

    def release(self, handles: list[str]) -> None:
        for handle in handles:
            state = self.handles.pop(handle, None)
            if state is not None:
                self.free.append(state["slot"])

    def handle(self, request: dict[str, Any]) -> dict[str, Any]:
        op = request["op"]
        if op == "release":
            self.release(request["handles"])
            return {"items": []}
        run = self.start if op == "start" else self.step
        items = []
        for item in request["items"]:
            try:
                items.append({"ok": True, **run(item)})
            except Exception as error:  # one battle's failure is that battle's outcome
                failed: dict[str, Any] = {"ok": False, "error": type(error).__name__}
                if str(error).startswith(UNPORTED_REFUSAL_PREFIX):
                    # The engine's typed refusal of a team (an ability or item it does not
                    # simulate): its text names the entity, so a caller can leave such teams
                    # out. No other error text leaves the server.
                    failed["refusal"] = str(error)
                items.append(failed)
        return {"items": items}


def read_frame(stream: BinaryIO) -> bytes | None:
    head = stream.read(HEAD)
    if len(head) < HEAD:
        return None
    (length,) = struct.unpack("<I", head)
    if length > MAX_FRAME:
        raise ValueError("a frame is larger than the maximum")
    body = stream.read(length)
    return body if len(body) == length else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dex", required=True)
    parser.add_argument("--in", dest="source")
    parser.add_argument("--out", dest="sink")
    parser.add_argument("--slots", type=int, default=64)
    args = parser.parse_args()
    server = Server(ninjask.Dex.load(args.dex), args.slots)
    source = open(args.source, "rb") if args.source else sys.stdin.buffer  # noqa: SIM115
    sink = open(args.sink, "wb") if args.sink else sys.stdout.buffer  # noqa: SIM115
    while (frame := read_frame(source)) is not None:
        body = json.dumps(server.handle(json.loads(frame)), separators=(",", ":")).encode()
        sink.write(struct.pack("<I", len(body)) + body)
        sink.flush()


if __name__ == "__main__":
    main()
