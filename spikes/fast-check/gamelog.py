"""The list of finished games (I2, version 1): written by the loop's engine processes, read by check.py.

One GameLog for one Envs (one process and group). It keeps arrays as the loop gives them and writes a file of whole games about every
`block` finished games; decisions of games still running stay in memory. Nothing here looks at a single game or decision in Python."""  # noqa: E501

import json
import os
import time
import zlib

import numpy as np

VERSION = 1
ROW = np.dtype(
    [
        ("slot", "<u4"),
        ("seat", "u1"),
        ("flags", "u1"),
        ("row", "<u2"),
        ("act", "i1", (8,)),
        ("view", "<u4"),
    ]
)  # 20 bytes a decision
GAME = np.dtype(
    [
        ("game", "<i8"),
        ("seed", "S40"),
        ("team1", "<u4"),
        ("team2", "<u4"),
        ("winner", "i1"),
        ("turns", "<u2"),
        ("rows", "<u4"),
        ("end", "<u4"),
    ]
)


_W = np.random.default_rng(20270102).integers(0, 2**31, 4096, np.uint32) | 1


def view_sum(o):
    """One number for each decision over everything the network was given: which inputs, and in which place."""  # noqa: E501
    out, at = np.zeros(len(o["who"]), np.uint32), 0
    for k in ("obs", "ids", "facts", "pl", "team"):
        x = o[k]
        x = x.view(np.uint32) if x.dtype == np.float32 else x.astype(np.uint32)
        w = _W[at : at + x.shape[1]]
        at += x.shape[1]
        out += np.einsum("ij,j->i", x, w)
    return out


def end_sum(batch, i):
    """One number over the last 40 lines of a battle that is over: what the last choices did is in no later view. Players' names are left out."""  # noqa: E501
    b = batch.battle(i)
    return zlib.crc32(
        "\n".join(
            x
            for x in b.log("omniscient", max(0, b.log_len() - 40))
            if not x.startswith(("|win|", "|player|", "|t:|"))
        )
        .replace(": Player 1", ": p1")
        .replace(": Player 2", ": p2")
        .encode()
    )


class GameLog:
    def __init__(self, folder, name, n, head, block=2000):
        """`name`: this process and group. `head`: what identifies the games (fork commit, module, pool, format, turn limit, seed text)."""  # noqa: E501
        self.folder, self.name, self.block, self.head = (
            folder,
            name,
            block,
            dict(head, version=VERSION, name=name),
        )
        os.makedirs(folder, exist_ok=True)
        self.live = np.zeros(n, GAME)
        self.live["game"] = -1  # the game in each slot
        self.rows, self.ids, self.over, self.count, self.number = [], [], [], 0, 0

    def start(self, slots, games, teams1, teams2, seeds):
        g = np.zeros(len(slots), GAME)
        g["game"], g["team1"], g["team2"], g["seed"] = games, teams1, teams2, seeds
        self.live[slots] = g

    def decisions(self, o, picks, flags):
        """All decisions of one step, in the order the engine was given them: what observe() returned, the rows chosen, the engine's answers."""  # noqa: E501
        who, off = o["who"], o["off"]
        r = np.empty(len(picks), ROW)
        r["slot"], r["seat"], r["row"], r["flags"] = who[:, 0], who[:, 1], picks, flags
        r["act"], r["view"] = o["act"][off[:-1] + picks], view_sum(o)
        self.rows.append(r)
        self.ids.append(self.live["game"][who[:, 0]])

    def ended(self, batch, slots, winners, turns):
        """Before the slots are filled again. winner: 0 p1, 1 p2, -1 draw."""
        g = self.live[slots]
        g["winner"], g["turns"], g["end"] = winners, turns, [end_sum(batch, i) for i in slots]
        self.over.append(g)
        self.count += len(g)
        if self.count >= self.block:
            self.write()

    def write(self):
        if not self.count:
            return
        games, rows, ids = (np.concatenate(x) for x in (self.over, self.rows, self.ids))
        games = games[np.argsort(games["game"])]
        at = np.minimum(np.searchsorted(games["game"], ids), len(games) - 1)
        done = games["game"][at] == ids
        order = np.flatnonzero(done)[
            np.argsort(at[done], kind="stable")
        ]  # by game, and in the order played within one
        games["rows"] = np.bincount(at[done], minlength=len(games))
        path = os.path.join(self.folder, f"{self.name}-{self.number:06d}")
        head = dict(self.head, number=self.number, at=int(time.time()))
        with open(path + ".part", "wb") as f:
            np.savez(
                f,
                head=np.frombuffer(json.dumps(head).encode(), np.uint8),
                games=games,
                rows=rows[order],
            )
        os.replace(path + ".part", path + ".npz")
        self.rows, self.ids, self.over, self.count, self.number = (
            [rows[~done]],
            [ids[~done]],
            [],
            0,
            self.number + 1,
        )


def read(path):
    with np.load(path, allow_pickle=False) as z:
        head, games, rows = json.loads(z["head"].tobytes()), z["games"], z["rows"]
    if (
        head["version"] != VERSION
        or games.dtype != GAME
        or rows.dtype != ROW
        or int(games["rows"].sum()) != len(rows)
    ):
        raise ValueError("not a list of finished games of this version")
    return (
        head,
        games,
        rows,
        np.concatenate([np.zeros(1, np.int64), np.cumsum(games["rows"], dtype=np.int64)]),
    )
