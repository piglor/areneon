"""Padding several ``EncodedQuery`` into one ``Batch`` (training may batch; ADR-010 §2).

Evaluation and sealed runs never batch: they run one query per forward pass,
so a batch of one has no padding and the same tensors as the query itself.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from areneon_ml.model.encoder import EncodedQuery


@dataclass(frozen=True)
class Batch:
    """Queries of one kind, padded to the longest token and candidate lists."""

    kind: str
    token_mask: torch.Tensor  # bool [B, M]: a real Pokémon row
    own_mask: torch.Tensor  # bool [B, M]: a row of the player's own Pokémon
    mon_cat: torch.Tensor  # int64 [B, M, C]
    mon_num: torch.Tensor  # float32 [B, M, F]
    field_cat: torch.Tensor  # int64 [B, K]
    field_num: torch.Tensor  # float32 [B, G]
    cand_mask: torch.Tensor  # bool [B, N]: a real candidate
    cand_cat: torch.Tensor  # int64 [B, N, S, A]
    cand_tok: torch.Tensor  # int64 [B, N, S, 2 or 3], -1 for none; third: targeted Pokémon
    team_tok: torch.Tensor  # int64 [B, N, P], -1 for none
    pending: torch.Tensor  # float32 [B, N]
    cand_num: torch.Tensor | None = None  # float32 [B, N, S, W]; only under candidate_features
    # probe-damage/2 only: the threat rows [B, R, .] and foe priority rows [B, P, .], padded; a
    # padded row has token index -1 (and zero categories and numbers)
    thr_idx: torch.Tensor | None = None  # int64 [B, R, 3]
    thr_cat: torch.Tensor | None = None  # int64 [B, R, X]
    thr_num: torch.Tensor | None = None  # float32 [B, R, Y]
    foe_idx: torch.Tensor | None = None  # int64 [B, P, 1]
    foe_cat: torch.Tensor | None = None  # int64 [B, P, Z]
    foe_num: torch.Tensor | None = None  # float32 [B, P, V]

    @property
    def size(self) -> int:
        return int(self.token_mask.shape[0])


def check_layout(queries: Sequence[EncodedQuery]) -> None:
    """Refuse queries that cannot share a batch: one kind, one candidate feature layout (numbers
    and threat rows all present or all absent) and one candidate token width."""
    kinds = {q.kind for q in queries}
    if len(kinds) != 1:
        raise ValueError(f"a batch holds one kind of query, not {sorted(kinds)}")
    if len({q.cand_num is not None for q in queries}) != 1:
        raise ValueError("a batch holds queries of one candidate feature layout")
    if len({q.thr_idx is not None for q in queries}) != 1:
        raise ValueError("a batch holds queries of one candidate feature layout")
    if len({q.cand_tok.shape[2] for q in queries}) != 1:
        raise ValueError("a batch holds queries of one candidate token layout")


def pad_stack(tensors: Sequence[torch.Tensor], pad_to: Sequence[int], value: float) -> torch.Tensor:
    """``[len(tensors), *pad_to]`` filled with ``value`` (in the first tensor's dtype), tensor
    ``b`` copied into the corner ``[b, :n0, :n1, ...]``: the same bytes as padding each tensor to
    ``pad_to`` and stacking them.

    When every tensor has ``pad_to``'s trailing shape and they concatenate to that dtype (the
    case of every field the encoder makes, whose rows alone vary), the rows go in with one
    concatenation and one indexed copy instead of one indexing per tensor; otherwise each tensor
    is copied into its corner in turn (``pad_stack_each``). Either way every value is the
    tensor's own or the padding, so the result is the same.
    """
    dtype = tensors[0].dtype
    out = torch.full((len(tensors), *pad_to), value, dtype=dtype)
    rest = tuple(pad_to[1:])
    try:
        flat = torch.cat(list(tensors))
    except RuntimeError:  # trailing shapes that differ (or tensors of no rows axis)
        flat = None
    lengths = [int(t.shape[0]) if t.dim() > 0 else -1 for t in tensors]
    if (
        flat is None
        or flat.dtype != dtype
        or tuple(flat.shape[1:]) != rest
        or min(lengths) < 0
        or max(lengths) > pad_to[0]
    ):
        return pad_stack_each(tensors, pad_to, value)
    sizes = torch.tensor(lengths)
    # row j of tensor b goes to row b * pad_to[0] + j of the flattened output
    shift = torch.arange(len(tensors)) * pad_to[0] - (torch.cumsum(sizes, 0) - sizes)
    index = torch.repeat_interleave(shift, sizes) + torch.arange(int(flat.shape[0]))
    out.view(len(tensors) * pad_to[0], *rest).index_copy_(0, index, flat)
    return out


def pad_stack_each(
    tensors: Sequence[torch.Tensor], pad_to: Sequence[int], value: float
) -> torch.Tensor:
    """``pad_stack`` one tensor at a time: each copied into its corner of the filled output."""
    out = torch.full((len(tensors), *pad_to), value, dtype=tensors[0].dtype)
    for b, tensor in enumerate(tensors):
        corner: tuple[int | slice, ...] = (b, *(slice(0, n) for n in tensor.shape))
        out[corner] = tensor
    return out


def _prefix_mask(counts: Sequence[int], width: int) -> torch.Tensor:
    """``[len(counts), width]`` bools, row ``b`` True on ``[:counts[b]]`` with Python's slice
    rules (a count past the width is the whole row, a negative one counts from the end)."""
    given = torch.tensor(list(counts), dtype=torch.long)
    ends = torch.where(given < 0, (given + width).clamp(min=0), given)
    return torch.arange(width) < ends[:, None]


def collate(
    queries: Sequence[EncodedQuery],
    token_rows: int | None = None,
    candidates: int | None = None,
) -> Batch:
    """Pad and stack; the queries must all be Team Preview or all be Battle queries.

    ``token_rows`` and ``candidates`` (the native inference module's fixed shapes, ADR-032 §2)
    widen the padding to at least that many token rows and candidate columns; absent, the batch
    is padded to its longest query exactly as before.
    """
    if not queries:
        raise ValueError("a batch needs at least one query")
    check_layout(queries)
    rows = max(q.mon_cat.shape[0] for q in queries)
    count = max(q.pending.shape[0] for q in queries)
    if token_rows is not None:
        rows = max(rows, token_rows)
    if candidates is not None:
        count = max(count, candidates)

    def stack(name: str, pad_to: Sequence[int], value: float) -> torch.Tensor:
        return pad_stack([getattr(q, name) for q in queries], pad_to, value)

    mon_cat_width = queries[0].mon_cat.shape[1]
    mon_num_width = queries[0].mon_num.shape[1]
    slots, parts = queries[0].cand_cat.shape[1], queries[0].cand_cat.shape[2]
    picks = queries[0].team_tok.shape[1]
    token_mask = _prefix_mask([q.mon_cat.shape[0] for q in queries], rows)
    own_mask = _prefix_mask([q.n_own for q in queries], rows)
    cand_mask = _prefix_mask([q.pending.shape[0] for q in queries], count)
    with_rows = {q.thr_idx is not None for q in queries}
    tok_width = queries[0].cand_tok.shape[2]
    first = queries[0].cand_num
    numbers = stack("cand_num", (count, slots, first.shape[2]), 0.0) if first is not None else None
    return Batch(
        kind=queries[0].kind,
        token_mask=token_mask,
        own_mask=own_mask,
        mon_cat=stack("mon_cat", (rows, mon_cat_width), 0),
        mon_num=stack("mon_num", (rows, mon_num_width), 0.0),
        field_cat=torch.stack([q.field_cat for q in queries]),
        field_num=torch.stack([q.field_num for q in queries]),
        cand_mask=cand_mask,
        cand_cat=stack("cand_cat", (count, slots, parts), 0),
        cand_tok=stack("cand_tok", (count, slots, tok_width), -1),
        team_tok=stack("team_tok", (count, picks), -1),
        pending=stack("pending", (count,), 0.0),
        cand_num=numbers,
        **(_rows(queries, stack) if with_rows == {True} else {}),
    )


def _rows(queries: Sequence[EncodedQuery], stack: Callable[..., torch.Tensor]) -> dict[str, Any]:
    """The padded threat and foe priority rows of ``probe-damage/2`` queries."""
    out: dict[str, Any] = {}
    for prefix in ("thr", "foe"):
        # The rows' fields are all set together (the encoder makes them so); the type says optional.
        parts = {
            name: [getattr(q, f"{prefix}_{name}") for q in queries]
            for name in ("idx", "cat", "num")
        }
        count = max(t.shape[0] for t in parts["idx"])
        for name, fill in (("idx", -1), ("cat", 0), ("num", 0.0)):
            width = parts[name][0].shape[1]
            out[f"{prefix}_{name}"] = stack(f"{prefix}_{name}", (count, width), fill)
    return out


#: The fields whose second dimension follows the widest query of a batch, by what widens it.
_BY_ROWS = ("token_mask", "own_mask", "mon_cat", "mon_num")
_BY_CANDIDATES = ("cand_mask", "cand_cat", "cand_tok", "team_tok", "pending", "cand_num")
_BY_THREATS = ("thr_idx", "thr_cat", "thr_num")
_BY_FOES = ("foe_idx", "foe_cat", "foe_num")
_GROUPS = {
    "rows": _BY_ROWS,
    "candidates": _BY_CANDIDATES,
    "threats": _BY_THREATS,
    "foes": _BY_FOES,
}
#: The padding value of the fields that are not padded with zero (the others are 0 or False).
_FILL = {"cand_tok": -1, "team_tok": -1, "thr_idx": -1, "foe_idx": -1}

#: Queries collated and copied to the device at a time when a store is built.
BUILD_CHUNK = 256


class ResidentBudgetError(ValueError):
    """A resident store would be larger than the budget it was given (nothing was allocated)."""


class ResidentQueries:
    """A set of queries padded once to its widest query and held on one device (#1689).

    ``gather(index)`` is exactly ``collate([queries[i] for i in index])`` (same dtypes, shapes,
    values and contiguity): the rows are picked on the device and each field is cut back to the
    width ``collate`` would pad this minibatch to. The padding the store holds is the padding
    ``collate`` writes (zeros, -1 for token columns, False masks), so the cut is the same bytes.
    It replaces the per-minibatch Python stacking and the host-to-device copy of a minibatch.
    """

    def __init__(
        self,
        queries: Sequence[EncodedQuery],
        device: torch.device,
        max_bytes: int | None = None,
    ) -> None:
        if not queries:
            raise ValueError("a resident store needs at least one query")
        # The checks of every batch, over the whole set (the chunks below see only their own),
        # and the size, before the first allocation.
        check_layout(queries)
        if max_bytes is not None and (size := self.estimate(queries)) > max_bytes:
            raise ResidentBudgetError(
                f"a resident store of {size} bytes does not fit the budget of {max_bytes}"
            )
        self.device = device
        self._widths = {
            "rows": torch.tensor([q.mon_cat.shape[0] for q in queries]),
            "candidates": torch.tensor([q.pending.shape[0] for q in queries]),
        }
        if queries[0].thr_idx is not None:
            self._widths["threats"] = torch.tensor([_count(q.thr_idx) for q in queries])
            self._widths["foes"] = torch.tensor([_count(q.foe_idx) for q in queries])
        # Built chunk by chunk: each chunk is collated (to its own widest query) and copied into
        # a store allocated on the device at the widest query of the set and filled with the
        # padding values, so the host never holds the padded set and a copy is one chunk's size.
        self._fields: dict[str, torch.Tensor] = {}
        for start in range(0, len(queries), BUILD_CHUNK):
            chunk = collate(queries[start : start + BUILD_CHUNK])
            for field in dataclasses.fields(Batch):
                part = getattr(chunk, field.name)
                if field.name == "kind":
                    self.kind = part
                    continue
                if part is None:
                    continue
                if field.name not in self._fields:
                    self._fields[field.name] = torch.full(
                        (len(queries), *self._full_shape(field.name, part)),
                        _FILL.get(field.name, 0),
                        dtype=part.dtype,
                        device=device,
                    )
                corner = (
                    slice(start, start + part.shape[0]),
                    *(slice(0, n) for n in part.shape[1:]),
                )
                self._fields[field.name][corner] = part.to(device)

    @staticmethod
    def estimate(queries: Sequence[EncodedQuery]) -> int:
        """The bytes the store of ``queries`` holds, from their widths alone (no allocation)."""
        first = queries[0]
        wide = {
            "rows": max(q.mon_cat.shape[0] for q in queries),
            "candidates": max(q.pending.shape[0] for q in queries),
        }
        if first.thr_idx is not None:
            wide["threats"] = max(_count(q.thr_idx) for q in queries)
            wide["foes"] = max(_count(q.foe_idx) for q in queries)
        total = len(queries) * (2 * wide["rows"] + wide["candidates"])  # the bool masks
        for name, tensor in first.tensors().items():
            shape = list(tensor.shape)
            for width, names in _GROUPS.items():
                if name in names:
                    shape[0] = wide[width]
            total += len(queries) * math.prod(shape) * tensor.element_size()
        return total

    def _full_shape(self, name: str, part: torch.Tensor) -> tuple[int, ...]:
        """The shape of a field after its first dimension, at the widest query of the set."""
        shape = list(part.shape[1:])
        for width, names in _GROUPS.items():
            if name in names:
                shape[0] = int(self._widths[width].max())
        return tuple(shape)

    def __len__(self) -> int:
        return int(self._widths["rows"].shape[0])

    @property
    def nbytes(self) -> int:
        """Device memory the store holds."""
        return sum(t.numel() * t.element_size() for t in self._fields.values())

    def gather(self, index: Sequence[int]) -> Batch:
        if not index:
            raise ValueError("a batch needs at least one query")
        rows = torch.tensor(list(index))
        pick = rows.to(self.device)
        out: dict[str, Any] = {"kind": self.kind}
        for name, tensor in self._fields.items():
            part = tensor.index_select(0, pick)
            for width, names in _GROUPS.items():
                if name in names:
                    part = part[:, : int(self._widths[width][rows].max())]
            out[name] = part.contiguous()
        return Batch(**out)


def _count(rows: torch.Tensor | None) -> int:
    assert rows is not None  # the threat and foe rows are all set together
    return int(rows.shape[0])
