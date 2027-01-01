"""Plays a sample of the finished games again and compares: first in the loop's own engine against the list, then on the pinned Showdown with text.

  check.py --games RUN/games --out RUN/check [--stop RUN/STOP] [--lanes N] [--once]
A lane is one process of this program and one of node. A difference, or a lane that fails, writes DIFFERENCE.json and the run's STOP file."""  # noqa: E501

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import pathlib
import resource
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
AREN = os.environ.get("AREN", "/home/arceushui/Projects/areneon-next-run")
SHOWDOWN = "a2eddd7d8df75e8b163cebbabb8d187a1c790d16"  # the module's own pin (refsim/SHOWDOWN_COMMIT of the fork)  # noqa: E501
SEATS = ("p1", "p2")
PPM, LEAST = 50_000, 64  # ADR-031: 5%, and at least 64


def key(name, game):
    """The sampling key of differential/src/shadow.ts: first 8 bytes of SHA-256 over the canonical JSON."""  # noqa: E501
    return hashlib.sha256(
        json.dumps(
            {"key": f"{name}/{game}", "purpose": "differential-shadow/1"}, separators=(",", ":")
        ).encode()
    ).digest()[:8]


def sample(name, games, ppm=PPM, least=LEAST):
    n = len(games)
    k = min(n, max(least, (n * ppm + 999_999) // 1_000_000))
    return sorted(sorted(range(n), key=lambda i: key(name, int(games[i])))[:k])


class Differs(Exception):
    def __init__(self, kind, step, seat, where):
        super().__init__(where)
        self.what = dict(kind=kind, step=step, seat=seat, where=where)


class Native:
    """The loop's own module plays the recorded game again, now with text and draws."""

    def __init__(self, loop):
        sys.path[:0] = [str(loop), str(HERE)]
        import envs  # noqa: PLC0415
        import gamelog  # noqa: PLC0415
        import ninjask  # noqa: PLC0415

        self.envs, self.log = envs, gamelog
        self.b = ninjask.Batch(envs.dex(), 1, names=SEATS, channels=True, record_draws=True)
        self.b.turn_limit = envs.TURN_LIMIT
        self.e = envs.Envs.__new__(envs.Envs)
        self.e.b, self.e.decisions = (
            self.b,
            0,
        )  # only its observe(), so the numbers are made as the loop makes them
        self.teams = {}

    def pool(self, sha):
        if sha not in self.teams:
            f = next(
                (
                    f
                    for f in sorted((self.envs.HERE / "teams").glob("*.packed.txt"))
                    if hashlib.sha256(f.read_bytes()).hexdigest() == sha
                ),
                None,
            )
            if f is None:
                raise Differs("list", -1, None, "the team pool of the list is not there")
            self.teams[sha] = f.read_text().split("\n")[:-1]
        return self.teams[sha]

    def output(self, actions):
        b = self.b
        ch = {}
        for s in SEATS:
            got = b.channel(0, s, self.cursor[s])
            self.cursor[s] += len(got)
            ch[s] = got
        copy = b.battle(0)
        ended = copy.ended
        masks = {}
        for s in SEATS:
            masks[s] = None
            if ended or not any(l.startswith("|request|") for l in ch[s]):  # noqa: E741
                continue
            c = b.candidates(0, s)
            if c:
                masks[s] = [
                    (
                        x,
                        "legal"
                        if not p
                        else "pending_legal"
                        if self.takes(copy, s, x)
                        else "pending_illegal",
                    )
                    for x, p in c
                ]
        return dict(
            actions=actions,
            channels=ch,
            masks=masks,
            draws=b.take_draws(0),
            ended=ended,
            winner=copy.winner_side if ended else None,
            turns=b.turn(0),
        ), copy

    @staticmethod
    def takes(battle, seat, choice):
        try:
            battle.copy().choose(seat, choice)
            return True
        except ValueError:
            return False

    def play(self, head, g, rows):
        """-> the game for the oracle. Every number of the list must come out again."""
        pool = self.pool(head["pool"])
        teams = [pool[g["team1"]], pool[g["team2"]]]
        seed = g["seed"].decode()
        self.b.turn_limit = head["turn_limit"]
        self.b.reset(0, *teams, seed)
        self.cursor = dict(p1=0, p2=0)
        out, battle = self.output([])
        steps, z, n = [out], 0, 0
        while not self.b.done(0):
            n += 1
            o = self.e.observe()
            m = len(o["who"])
            r = rows[z : z + m]
            z += m
            if len(r) != m:
                raise Differs("list", n, None, "the list ends before the game does")
            if (r["seat"] != o["who"][:, 1]).any():
                raise Differs("list", n, None, "another player has to decide")
            bad = np.flatnonzero(r["view"] != self.log.view_sum(o))
            if len(bad):
                raise Differs(
                    "list", n, SEATS[r["seat"][bad[0]]], "the network was given other numbers"
                )
            picks = r["row"].astype(np.int64)
            if (picks >= np.diff(o["off"])).any() or (
                o["act"][o["off"][:-1] + picks] != r["act"]
            ).any():
                raise Differs("list", n, None, "the chosen row is another choice")
            text = [battle.legal_choices(SEATS[s])[k] for s, k in zip(r["seat"], picks)]  # noqa: B905
            flags = np.frombuffer(self.b.step(picks.tolist()), np.uint8)
            if (flags != r["flags"]).any():
                raise Differs("list", n, None, "the engine answered the choice otherwise")
            out, battle = self.output(
                [
                    dict(seat=SEATS[s], choice=t, refused=bool(f & 1))
                    for s, t, f in zip(r["seat"], text, flags)  # noqa: B905
                ]
            )
            steps.append(out)
        if z != len(rows):
            raise Differs("list", n, None, "the list goes on after the end of the game")
        w = self.b.winner(0)
        w = -1 if w is None else int(w == "p2")
        if w != g["winner"] or self.b.turn(0) != g["turns"]:
            raise Differs("list", n, None, "another result or number of turns")
        if self.log.end_sum(self.b, 0) != g["end"]:
            raise Differs("list", n, None, "the battle ended otherwise")
        return dict(format=head["format"], seed=seed, teams=dict(zip(SEATS, teams)), steps=steps)  # noqa: B905


class Lane:
    def __init__(self, loop, flags=()):
        self.native = Native(loop)
        self.node = subprocess.Popen(
            ["node", "--max-old-space-size=700", str(HERE / "oracle.mts"), *flags],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=dict(os.environ, AREN=AREN),
        )
        self.node_cpu = None
        if self.answer()["showdown"] != SHOWDOWN:
            raise RuntimeError("another Showdown than the module's")

    def answer(self):
        line = self.node.stdout.readline()
        if not line:
            raise RuntimeError("Showdown's process ended")
        return json.loads(line)

    def game(self, head, g, rows):
        try:
            q = self.native.play(head, g, rows)
        except Differs as d:
            return dict(difference=d.what, steps=0, used=False)
        self.node.stdin.write(
            json.dumps(dict(q, id=f"{head['name']}/{g['game']}"), separators=(",", ":")) + "\n"
        )
        self.node.stdin.flush()
        a = self.answer()
        self.node_cpu = a.pop("cpu")
        return a

    def cpu(self):
        return sum(resource.getrusage(resource.RUSAGE_SELF)[:2]), sum(
            self.node_cpu.values()
        ) / 1e6 if self.node_cpu else 0.0


def write(path, d):
    t = f"{path}.{os.getpid()}.part"
    pathlib.Path(t).write_text(json.dumps(d))
    os.replace(t, path)


def stop(a, d):
    """Names the game, never anything of it."""
    write(pathlib.Path(a.out) / "DIFFERENCE.json", dict(d, at=int(time.time())))
    if a.stop:
        pathlib.Path(a.stop).touch()


def files(folder):
    return sorted(
        pathlib.Path(folder).glob("*.npz"), key=lambda p: (p.stem.rsplit("-", 1)[1], p.stem)
    )


def lane(k, a):
    os.nice(5)
    src, out = pathlib.Path(a.games), pathlib.Path(a.out)
    n = dict(files=0, games=0, sampled=0, steps=0, wall=0.0)
    try:
        L = Lane(pathlib.Path(a.loop))
        import gamelog  # noqa: PLC0415

        while not (out / "DIFFERENCE.json").exists():
            f = None
            for p in files(src):
                try:
                    f = p.rename(p.with_suffix(f".lane{k}"))
                    break
                except FileNotFoundError:
                    continue
            write(out / f"lane{k}.json", dict(n, lane=k, at=time.time(), cpu=L.cpu()))
            if f is None:
                if a.once or (src / "END").exists():
                    break
                time.sleep(0.5)
                continue
            head, games, rows, at = gamelog.read(f)
            t = time.perf_counter()
            for i in sample(head["name"] + "/" + head["seed"], games["game"]):
                r = L.game(head, games[i], rows[at[i] : at[i + 1]])
                n["sampled"] += 1
                n["steps"] += r["steps"]
                if r["difference"] is not None:
                    shutil.move(f, out / (f.stem + ".npz"))
                    stop(
                        a,
                        dict(
                            r["difference"],
                            game=int(games["game"][i]),
                            list=head["name"],
                            file=f.stem,
                        ),
                    )
                    return
                if n["sampled"] % 20 == 0:
                    write(out / f"lane{k}.json", dict(n, lane=k, at=time.time(), cpu=L.cpu()))
            n["files"] += 1
            n["games"] += len(games)
            n["wall"] += time.perf_counter() - t
            f.unlink()
        write(out / f"lane{k}.json", dict(n, lane=k, at=time.time(), cpu=L.cpu(), ended=True))
    except BaseException as e:
        stop(
            a,
            dict(kind="failure", step=-1, seat=None, where=f"lane {k} failed: {type(e).__name__}"),
        )
        raise


def check_ok(out, games, seconds=120, backlog=200):
    """For the loop, between two updates: None, or why it must not go on. Nobody checking is as bad as a difference."""  # noqa: E501
    out = pathlib.Path(out)
    if (out / "DIFFERENCE.json").exists():
        return "a game differs: " + (out / "DIFFERENCE.json").read_text()
    beats = [json.loads(p.read_text())["at"] for p in out.glob("lane*.json")]
    if not beats or time.time() - min(beats) > seconds:
        return "a lane of the check does not answer"
    return (
        "the check is too far behind"
        if len(list(pathlib.Path(games).glob("*.npz"))) > backlog
        else None
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    [
        p.add_argument("--" + x, default=y)
        for x, y in dict(games="", out="", stop="", loop=str(HERE.parent / "fast-loop/v4")).items()
    ]
    p.add_argument("--lanes", type=int, default=1)
    p.add_argument("--once", action="store_true")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.lanes == 1:
        lane(0, a)
    else:
        ps = [mp.get_context("spawn").Process(target=lane, args=(k, a)) for k in range(a.lanes)]
        [q.start() for q in ps]
        while any(q.is_alive() for q in ps):
            time.sleep(1)
            if (
                any(q.exitcode not in (None, 0) for q in ps)
                and not (pathlib.Path(a.out) / "DIFFERENCE.json").exists()
            ):
                stop(a, dict(kind="failure", step=-1, seat=None, where="a lane ended"))
    print(
        json.dumps(
            [json.loads(f.read_text()) for f in sorted(pathlib.Path(a.out).glob("lane*.json"))]
        )
    )
    sys.exit(1 if (pathlib.Path(a.out) / "DIFFERENCE.json").exists() else 0)
