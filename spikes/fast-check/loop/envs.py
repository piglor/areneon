"""The only place that touches the engine and reads its observation. Change it here when the module writes more fields."""  # noqa: E501

import hashlib
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "ninjask-python"))
import ninjask  # noqa: E402

FORMAT = "gen9championsvgc2026regmd"
DATA = HERE / "data"
O, I, A, X = ninjask.OBS_LEN, ninjask.IDS_LEN, ninjask.ACTION_WIDTH, ninjask.FACTS_LEN  # noqa: E741
TURN_LIMIT = 100
NONE = 12  # "nobody there": the row after the twelve Pokemon (the field token)


def dex():
    return ninjask.dex(FORMAT, data_dir=DATA)


def load_teams(name="training"):
    return (HERE / f"teams/{name}.packed.txt").read_text().split("\n")[:-1]


def rows_of(places):
    """places i8 [m,2,6,2] -> pl [m,4]: rows of own left, own right, foe left, foe right; team [m,6]: own row of each team position."""  # noqa: E501
    m = len(places)
    pl, team = np.full((m, 4), NONE, np.uint8), np.full((m, 6), NONE, np.uint8)
    for j, (side, number) in enumerate(((0, -1), (0, -2), (1, 1), (1, 2))):
        k, r = np.nonzero(places[:, side, :, 0] == number)
        pl[k, j] = r + 6 * side
    k, r = np.nonzero(places[:, 0, :, 1] > 0)
    team[k, places[k, 0, r, 1] - 1] = r
    return pl, team


class Envs:
    """n battles on generated teams with Showdown seeds; a finished battle is replaced by the run's next game."""  # noqa: E501

    def __init__(self, n, teams, seed, d=None):
        self.n, self.teams, self.seed = n, teams, seed
        self.b = ninjask.Batch(d or dex(), n)
        self.b.turn_limit = TURN_LIMIT
        self.game = np.zeros(n, np.int64)
        self.next_game = self.finished = self.draws = self.refused = self.decisions = self.turns = 0
        self._start(list(range(n)))

    def spec(self, g):
        """Teams and Showdown seed of game g: a pure function of (run seed, g), so a game can be started again."""  # noqa: E501
        h = hashlib.sha256(f"fast-loop/{self.seed}/{g}".encode()).digest()
        k = len(self.teams)
        return (
            int.from_bytes(h[16:20], "little") % k,
            int.from_bytes(h[20:24], "little") % k,
            "sodium," + h[:16].hex(),
        )

    def _start(self, slots):
        s = []
        for i in slots:
            self.game[i] = self.next_game
            s.append(self.spec(self.next_game))
            self.next_game += 1
        self.b.reset_many(
            slots, [self.teams[x[0]] for x in s], [self.teams[x[1]] for x in s], [x[2] for x in s]
        )

    def observe(self):
        o = self.b.observe()
        f = np.frombuffer
        self.decisions += o["n"]
        pl, team = rows_of(f(o["places"], np.int8).reshape(-1, 2, 6, 2))
        return dict(
            who=f(o["who"], np.uint32).reshape(-1, 2),
            off=f(o["offsets"], np.uint32).astype(np.int64),
            preview=f(o["preview"], np.uint8).astype(bool),
            obs=f(o["obs"], np.float32).reshape(-1, O),
            ids=f(o["ids"], np.int16).reshape(-1, I),
            facts=f(o["facts"], np.int16).reshape(-1, X),
            act=f(o["actions"], np.int8).reshape(-1, A),
            pl=pl,
            team=team,
        )

    def step(self, picks):
        """[(slot, winner)] of the games that ended (winner 0 or 1, -1 for a draw)."""
        flags = np.frombuffer(self.b.step(picks.tolist()), np.uint8)
        if (flags & 4).any():
            raise RuntimeError("the engine refused a choice of its own list")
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
            self._start(ended)
        return res
