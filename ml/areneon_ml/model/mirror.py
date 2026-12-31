"""The equal pictures of a doubles board, as a change of an encoded batch.

A decision looks the same to a player when the two Pokemon of one side trade places and every
action that names a place is renamed with them. A battle therefore has four equal pictures: as it
was played, with the foes' places swapped, with the own places swapped, and with both. A Team
Preview choice has four equal orders: its two leads may trade places, and so may its other two.

``mirrored`` makes one of these pictures from the finished encoding, on the batch's own device.
Candidate i of the new picture is the same action as candidate i of the old one, so the index of
the chosen candidate stays. The columns that speak of a place are found by their names in the
encoder's layout. A layout with a column that may depend on a place and is not known here is
refused: nothing is guessed.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Sequence

import torch

from areneon_ml.model.batch import Batch
from areneon_ml.model.candidates import SLOTS
from areneon_ml.model.encoder import TARGET_OFFSET, Layout

#: (first pair swapped, second pair swapped), in the order the learner's passes use them: the foes'
#: and the own places of a battle, the leads and the other two of a Team Preview order.
PICTURES = ((False, False), (True, False), (False, True), (True, True))

_FOE = re.compile(
    r"^(last_target_opponent_|hist_attacked_by_opponent_|hist_pending_opponent_)([ab])(|_.*)$"
)
_OWN = re.compile(r"^(last_target_own_|hist_attacked_by_own_|hist_pending_own_)([ab])(|_.*)$")
#: A third place, which doubles never fills.
_THIRD = re.compile(r"^(last_target|hist_attacked_by|hist_pending)_(own|opponent)_c(|_.*)$")
_CANDIDATE = re.compile(r"^(matchup_foe_|feature_[a-z_]+_)([12])(|_\d+)$")
#: Numbered columns whose number is no place.
_COUNTED = re.compile(
    r"^(move|pp|hist_used|volatile|field|own_side|opponent_side|field_turns|own_side_turns"
    r"|opponent_side_turns|matchup_ally)_\d+$"
)
_LOOKS_LIKE_A_PLACE = re.compile(r"slot|_([a-z]|\d+)(_|$)")
_HANDLED = ("active_slot", "move_slot")
_PARTNER = {"a": "b", "b": "a", "1": "2", "2": "1"}


class MirrorError(ValueError):
    """This layout, or this batch, has no mirrored picture that is known to be right."""


def _names(columns: Sequence[tuple[str, str]]) -> list[str]:
    return [name for name, _ in columns]


def _order(names: Sequence[str], rule: re.Pattern[str]) -> list[int]:
    """The index list that reads each column ``rule`` matches from its partner."""
    at = {name: i for i, name in enumerate(names)}
    found = [rule.match(name) for name in names]
    return [at[m[1] + _PARTNER[m[2]] + m[3]] if m else i for i, m in enumerate(found)]


class Mirror:
    """Makes the equal pictures of the batches of one encoder layout."""

    def __init__(self, layout: Layout) -> None:
        if layout.thr_cat or layout.thr_num or layout.foe_cat or layout.foe_num:
            raise MirrorError("threat and foe priority rows have no mirrored picture yet")
        mon_cat, cand_cat = _names(layout.mon_cat), _names(layout.cand_cat)
        places = (_FOE, _OWN, _THIRD)
        for names, rules in (
            (mon_cat, ()),
            (layout.mon_num, places),
            (_names(layout.field_cat), ()),
            (layout.field_num, places),
            (cand_cat, (_CANDIDATE,)),
            (layout.cand_num, (_CANDIDATE,)),
        ):
            for name in names:
                if name in _HANDLED or not _LOOKS_LIKE_A_PLACE.search(name):
                    continue
                if not any(rule.match(name) for rule in (_COUNTED, *rules)):
                    raise MirrorError(f"column {name} may depend on a place on the field")
        self._slot = mon_cat.index("active_slot")
        self._target = cand_cat.index("target")
        self._mon_num = {rule: _order(layout.mon_num, rule) for rule in (_FOE, _OWN)}
        self._field_num = {rule: _order(layout.field_num, rule) for rule in (_FOE, _OWN)}
        self._cand_cat = _order(cand_cat, _CANDIDATE)
        self._cand_num = _order(layout.cand_num, _CANDIDATE)

    def mirrored(self, batch: Batch, picture: int) -> Batch:
        """``batch`` in the picture ``PICTURES[picture]``; the very same object for picture 0."""
        first, second = PICTURES[picture]
        if batch.kind == "preview":
            return self._reordered(batch, first, second)
        if first:
            batch = self._swapped(batch, _FOE)
        if second:
            batch = self._swapped(batch, _OWN)
        return batch

    def _reordered(self, batch: Batch, leads: bool, others: bool) -> Batch:
        """Each Team Preview order with its leads, its other two, or both pairs turned round."""
        picks = batch.team_tok.shape[-1]
        if picks != 2 * SLOTS:
            raise MirrorError("a Team Preview order has two leads and two others")
        if not (leads or others):
            return batch
        order = [*((1, 0) if leads else (0, 1)), *((3, 2) if others else (2, 3))]
        return dataclasses.replace(batch, team_tok=batch.team_tok[..., order])

    def _swapped(self, batch: Batch, side: re.Pattern[str]) -> Batch:
        """The battle batch with the two places of the foes (``_FOE``) or of the player swapped."""
        foes = side is _FOE
        mon_cat = batch.mon_cat.clone()
        slot = mon_cat[..., self._slot]
        moved = ((slot == 1) | (slot == 2)) & (batch.own_mask != foes)  # noqa: PLR2004
        mon_cat[..., self._slot] = torch.where(moved, 3 - slot, slot)
        cand_cat, cand_tok, cand_num = batch.cand_cat, batch.cand_tok, batch.cand_num
        if foes:
            cand_cat = cand_cat[..., self._cand_cat]
            cand_num = None if cand_num is None else cand_num[..., self._cand_num]
        else:  # the parts of a joint choice trade places with the Pokemon that act
            cand_cat, cand_tok = cand_cat.flip(2), cand_tok.flip(2)
            cand_num = None if cand_num is None else cand_num.flip(2)
        # The engine counts a foe's location up from 1 and an own one down from -1.
        one, two = (TARGET_OFFSET + sign for sign in ((1, 2) if foes else (-1, -2)))
        target = cand_cat[..., self._target]
        cand_cat = cand_cat.clone()
        cand_cat[..., self._target] = torch.where(
            target == one, two, torch.where(target == two, one, target)
        )
        return dataclasses.replace(
            batch,
            mon_cat=mon_cat,
            mon_num=batch.mon_num[..., self._mon_num[side]],
            field_num=batch.field_num[..., self._field_num[side]],
            cand_cat=cand_cat,
            cand_tok=cand_tok,
            cand_num=cand_num,
        )
