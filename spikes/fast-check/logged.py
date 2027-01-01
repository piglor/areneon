"""The loop's Envs with the list of finished games: shows the calls, and plays games for the tests without a card."""  # noqa: E501

import hashlib
import os
import pathlib
import sys

import numpy as np

LOOP = pathlib.Path(
    os.environ.get("FAST_LOOP", pathlib.Path(__file__).resolve().parent.parent / "fast-loop/v4")
)
sys.path.insert(0, str(LOOP))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import json  # noqa: E402

import envs  # noqa: E402
from gamelog import GameLog  # noqa: E402


def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def head(seed, pool="training"):
    so = next((LOOP / "ninjask-python/ninjask").glob("_core*.so"))
    return dict(
        fork_commit=json.loads((LOOP / "SOURCE.json").read_text())["fork_commit"],
        module=sha(so),
        pool=sha(LOOP / f"teams/{pool}.packed.txt"),
        format=envs.FORMAT,
        turn_limit=envs.TURN_LIMIT,
        seed=seed,
    )


class Logged(envs.Envs):
    def __init__(self, n, teams, seed, folder, name, block=2000, d=None):  # noqa: PLR0913, PLR0917
        self.log = GameLog(folder, name, n, head(seed), block)
        super().__init__(n, teams, seed, d)

    def _start(self, slots):
        first = self.next_game
        super()._start(slots)
        s = [self.spec(g) for g in range(first, self.next_game)]
        self.log.start(
            slots,
            np.arange(first, self.next_game),
            [x[0] for x in s],
            [x[1] for x in s],
            [x[2] for x in s],
        )

    def observe(self):
        self.seen = super().observe()
        return self.seen

    def step(self, picks):
        flags = np.frombuffer(self.b.step(picks.tolist()), np.uint8)
        if (flags & 4).any():
            raise RuntimeError("the engine refused a choice of its own list")
        self.log.decisions(self.seen, picks, flags)
        self.refused += int((flags & 1).sum())
        ended = np.flatnonzero(np.frombuffer(self.b.dones(), np.uint8)).tolist()
        res = []
        for i in ended:
            w = self.b.winner(i)
            res.append((i, -1 if w is None else int(w == "p2")))
            self.turns += self.b.turn(i)
            self.draws += w is None
        self.finished += len(ended)
        if ended:
            self.log.ended(self.b, ended, [w for _, w in res], [self.b.turn(i) for i in ended])
            self._start(ended)
        return res


if __name__ == "__main__":  # logged.py FOLDER GAMES [SEED] : random legal choices
    import time

    folder, games, seed = (
        sys.argv[1],
        int(sys.argv[2]),
        sys.argv[3] if len(sys.argv) > 3 else "slice-c",  # noqa: PLR2004
    )
    e = Logged(min(512, max(8, games // 4)), envs.load_teams(), seed, folder, "w0-g0")
    rng = np.random.default_rng(1)
    own = 0.0
    t0 = time.perf_counter()
    for f in ("start", "decisions", "ended"):

        def timed(*a, f=getattr(e.log, f)):  # noqa: B008
            global own  # noqa: PLW0603
            t = time.perf_counter()
            f(*a)
            own += time.perf_counter() - t

        setattr(e.log, f, timed)
    while e.finished < games:
        o = e.observe()
        e.step((rng.random(len(o["who"])) * np.diff(o["off"])).astype(np.int64))
    e.log.write()
    s = time.perf_counter() - t0
    print(
        json.dumps(
            dict(
                games=e.finished,
                decisions=e.decisions,
                seconds=round(s, 2),
                log_share=round(own / s, 4),
                log_us_a_game=round(own / e.finished * 1e6, 1),
                refused=e.refused,
                draws=e.draws,
            )
        )
    )
