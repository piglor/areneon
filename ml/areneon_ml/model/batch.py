"""Padding several ``EncodedQuery`` into one ``Batch`` (training may batch; ADR-010 §2).

Evaluation and sealed runs never batch: they run one query per forward pass,
so a batch of one has no padding and the same tensors as the query itself.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch

from areneon_ml.model.encoder import EncodedQuery


@dataclass(frozen=True)
class SlotActions:
    """The different actions of one slot in a batch, each decision's in ascending order, one
    decision after the other, and where each real candidate finds its own."""

    who: torch.Tensor  # int64 [U]: the decision of an action
    cat: torch.Tensor  # int64 [U, A]
    tok: torch.Tensor  # int64 [U, 2 or 3]
    num: torch.Tensor | None  # float32 [U, W]
    back: torch.Tensor  # int64 [R]: the action of each real candidate


@dataclass(frozen=True)
class RealCandidates:
    """A Battle batch's real candidates [R] and their slot actions (``slot_actions``)."""

    flat: torch.Tensor  # int64 [R]: the place in the padded [B * N]
    own: torch.Tensor  # int64 [R]: the decision
    slots: tuple[SlotActions, ...]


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
    # what ``real_candidates`` finds, when a store had it ready (``ResidentQueries.share``)
    real: RealCandidates | None = None

    @property
    def size(self) -> int:
        return int(self.token_mask.shape[0])


def slot_actions(
    own: torch.Tensor, cat: torch.Tensor, tok: torch.Tensor, num: torch.Tensor | None
) -> SlotActions:
    """The different actions of one slot among candidates [R, .] of the decisions ``own`` [R]."""
    keys = [own[:, None], cat, tok]
    if num is not None:  # equal numbers by their bits
        keys.append(num.contiguous().view(torch.int32).long())
    rows, back = torch.unique(torch.cat(keys, 1), dim=0, return_inverse=True)
    who, cat, tok, bits = rows.split(
        [1, cat.shape[1], tok.shape[1], 0 if num is None else num.shape[1]], 1
    )
    return SlotActions(
        who[:, 0], cat, tok, None if num is None else bits.int().view(torch.float32), back
    )


def real_candidates(batch: Batch) -> RealCandidates:
    """The real candidates of a Battle batch and their different slot actions. On a CUDA device the
    host waits here for the device: how many there are is not known before."""
    if batch.real is not None:
        return batch.real
    flat = batch.cand_mask.flatten().nonzero()[:, 0]
    own = flat // batch.cand_mask.shape[1]
    numbers = batch.cand_num
    return RealCandidates(
        flat,
        own,
        tuple(
            slot_actions(
                own,
                batch.cand_cat[:, :, s].flatten(0, 1)[flat],
                batch.cand_tok[:, :, s].flatten(0, 1)[flat],
                None if numbers is None else numbers[:, :, s].flatten(0, 1)[flat],
            )
            for s in range(batch.cand_cat.shape[2])
        ),
    )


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


#: The fields whose rows follow the query, by what they are rows of.
_GROUPS = {
    "rows": ("mon_cat", "mon_num"),
    "candidates": ("cand_cat", "cand_tok", "team_tok", "pending", "cand_num"),
    "threats": ("thr_idx", "thr_cat", "thr_num"),
    "foes": ("foe_idx", "foe_cat", "foe_num"),
}
_GROUP_OF = {name: group for group, names in _GROUPS.items() for name in names}
#: A row's place, a row count and ``n_own`` are int64.
_INDEX_BYTES = 8
#: The padding value of the fields that are not padded with zero (the others are 0 or False).
_FILL = {"cand_tok": -1, "team_tok": -1, "thr_idx": -1, "foe_idx": -1}

#: Queries collated and copied to the device at a time when a store is built.
BUILD_CHUNK = 256


class ResidentBudgetError(ValueError):
    """A resident store would be larger than the budget it was given (nothing was allocated)."""


class ResidentQueries:
    """A set of queries held on one device without padding, and padded as a batch is picked.

    ``gather(index)`` is exactly ``collate([queries[i] for i in index])`` (same dtypes, shapes,
    values and contiguity). A field whose rows follow the query (``_GROUPS``) is one tensor of all
    queries' rows, one query after the other; a batch's rows are picked by where each query's begin,
    and the places past its last row get the padding ``collate`` writes (zeros, -1 for token
    columns, False masks). So the store takes the memory of the rows alone, whatever the widest
    query. It replaces the per-minibatch Python stacking and the host-to-device copy.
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
        self.kind = queries[0].kind
        #: Per group, each query's rows: on the host (a batch's width) and on the device.
        self._widths = {
            group: torch.tensor(counts) for group, counts in _row_counts(queries).items()
        }
        self._counts = {group: rows.to(device) for group, rows in self._widths.items()}
        self._starts = {
            group: (rows.cumsum(0) - rows).to(device) for group, rows in self._widths.items()
        }
        self._own = torch.tensor([q.n_own for q in queries]).to(device)
        self._shared: list[_Shared] = []
        # Chunk by chunk into a tensor allocated on the device, so the host never holds the set
        # twice and a copy is one chunk's size.
        self._fields: dict[str, torch.Tensor] = {}
        filled: dict[str, int] = {}
        for start in range(0, len(queries), BUILD_CHUNK):
            parts = [q.tensors() for q in queries[start : start + BUILD_CHUNK]]
            for name in parts[0]:
                grouped = name in _GROUP_OF
                rows = (torch.cat if grouped else torch.stack)([part[name] for part in parts])
                total = int(self._widths[_GROUP_OF[name]].sum()) if grouped else len(queries)
                filled[name] = self._append(name, rows, filled.get(name, 0), total)

    def _append(self, name: str, rows: torch.Tensor, at: int, total: int) -> int:
        """Copy one chunk's rows of a field behind those before it; where the next ones go."""
        if name not in self._fields:
            self._fields[name] = torch.empty(
                (total, *rows.shape[1:]), dtype=rows.dtype, device=self.device
            )
        end = at + rows.shape[0]
        self._fields[name][at:end] = rows.to(self.device)
        return end

    @staticmethod
    def estimate(queries: Sequence[EncodedQuery]) -> int:
        """The bytes the store of ``queries`` holds, from their rows alone (no allocation)."""
        counts = _row_counts(queries)
        total = (2 * len(counts) + 1) * len(queries) * _INDEX_BYTES
        for name, tensor in queries[0].tensors().items():
            grouped = name in _GROUP_OF
            rows = sum(counts[_GROUP_OF[name]]) if grouped else len(queries)
            row = tensor.shape[1:] if grouped else tensor.shape
            total += rows * math.prod(row) * tensor.element_size()
        return total

    def __len__(self) -> int:
        return int(self._own.shape[0])

    @property
    def nbytes(self) -> int:
        """Device memory the store holds."""
        held = [
            *self._fields.values(),
            *self._counts.values(),
            *self._starts.values(),
            self._own,
            *(t for slot in self._shared for t in slot.held()),
        ]
        return sum(t.numel() * t.element_size() for t in held)

    def share(self, max_bytes: int | None = None) -> bool:
        """Find the different slot actions of every decision now, so that ``gather`` hands them
        over with a batch (``Batch.real``) and nothing has to wait for the device in a step. They
        are the ones ``real_candidates`` finds, in its order: a decision's do not depend on the
        others of its batch. False, with nothing held, when the store would then take more than
        ``max_bytes``."""
        widths = self._widths["candidates"]
        count = len(self)
        found: list[_Shared] = []
        for s in range(self._fields["cand_cat"].shape[1]):
            parts: list[SlotActions] = []
            sizes: list[torch.Tensor] = []
            for first in range(0, count, BUILD_CHUNK):
                lengths = widths[first : first + BUILD_CHUNK]
                total = int(lengths.sum())
                begin = int(widths[:first].sum())
                own = _repeat(lengths.to(self.device), total)
                fields = (self._fields.get(name) for name in ("cand_cat", "cand_tok", "cand_num"))
                cat, tok, num = (None if f is None else f[begin : begin + total, s] for f in fields)
                assert cat is not None  # every store holds the first two
                assert tok is not None
                part = slot_actions(own, cat, tok, num)
                each = torch.bincount(part.who.cpu(), minlength=len(lengths))
                before = (each.cumsum(0) - each).to(self.device)
                # An action's place among its own decision's.
                parts.append(replace(part, back=part.back - before[own]))
                sizes.append(each)
            lengths = torch.cat(sizes)
            found.append(
                _Shared(
                    lengths,
                    lengths.to(self.device),
                    (lengths.cumsum(0) - lengths).to(self.device),
                    torch.cat([p.cat for p in parts]),
                    torch.cat([p.tok for p in parts]),
                    None
                    if parts[0].num is None
                    else torch.cat([p.num for p in parts if p.num is not None]),
                    torch.cat([p.back for p in parts]),
                )
            )
        more = sum(t.numel() * t.element_size() for slot in found for t in slot.held())
        if max_bytes is not None and self.nbytes + more > max_bytes:
            return False
        self._shared = found
        return True

    def _real(self, rows: torch.Tensor, pick: torch.Tensor, width: int) -> RealCandidates | None:
        """``real_candidates`` of the batch of ``rows`` (on the device ``pick``), ``width`` wide."""
        if not self._shared:
            return None
        lengths = self._widths["candidates"][rows]
        total = int(lengths.sum())
        own = _repeat(self._counts["candidates"][pick], total)
        place = torch.arange(total, device=self.device)
        inner = place - (lengths.cumsum(0) - lengths).to(self.device)[own]
        source = self._starts["candidates"][pick][own] + inner
        slots = []
        for held in self._shared:
            sizes = held.sizes[rows]
            number = int(sizes.sum())
            who = _repeat(held.counts[pick], number)
            first = (sizes.cumsum(0) - sizes).to(self.device)
            at = torch.arange(number, device=self.device) - first[who] + held.starts[pick][who]
            slots.append(
                SlotActions(
                    who,
                    held.cat.index_select(0, at),
                    held.tok.index_select(0, at),
                    None if held.num is None else held.num.index_select(0, at),
                    held.back.index_select(0, source) + first[own],
                )
            )
        return RealCandidates(own * width + inner, own, tuple(slots))

    def gather(self, index: Sequence[int]) -> Batch:
        if not index:
            raise ValueError("a batch needs at least one query")
        rows = torch.tensor(list(index))
        pick = rows.to(self.device)
        masks, places = {}, {}
        for group, widths in self._widths.items():
            place = torch.arange(int(widths[rows].max()), device=self.device)
            mask = place < self._counts[group][pick, None]
            masks[group] = mask
            # A padded place reads row 0 and is written over below.
            places[group] = ((self._starts[group][pick, None] + place) * mask).flatten()
        out: dict[str, Any] = {}
        for name, tensor in self._fields.items():
            named = _GROUP_OF.get(name)
            if named is None:
                out[name] = tensor.index_select(0, pick)
                continue
            mask = masks[named]
            shape = (*mask.shape, *tensor.shape[1:])
            if not places[named].numel():
                out[name] = tensor.new_empty(shape)
                continue
            padded = ~mask.view(*mask.shape, *(1 for _ in tensor.shape[1:]))
            found = tensor.index_select(0, places[named]).view(shape)
            out[name] = found.masked_fill_(padded, _FILL.get(name, 0))
        own = torch.arange(masks["rows"].shape[1], device=self.device) < self._own[pick, None]
        return Batch(
            kind=self.kind,
            token_mask=masks["rows"],
            own_mask=own,
            cand_mask=masks["candidates"],
            real=self._real(rows, pick, masks["candidates"].shape[1]),
            **out,
        )


@dataclass(frozen=True)
class _Shared:
    """One slot's different actions of every decision of a store, one decision after the other."""

    sizes: torch.Tensor  # on the host: how many each decision has
    counts: torch.Tensor  # the same on the device
    starts: torch.Tensor
    cat: torch.Tensor
    tok: torch.Tensor
    num: torch.Tensor | None
    back: torch.Tensor  # by candidate: the place among its decision's actions

    def held(self) -> list[torch.Tensor]:
        """What is on the device."""
        found = [self.counts, self.starts, self.cat, self.tok, self.back]
        return found if self.num is None else [*found, self.num]


def _repeat(counts: torch.Tensor, total: int) -> torch.Tensor:
    """``i`` repeated ``counts[i]`` times; the ``total`` is known, so the host does not wait."""
    places = torch.arange(counts.shape[0], device=counts.device)
    return torch.repeat_interleave(places, counts, output_size=total)


def _row_counts(queries: Sequence[EncodedQuery]) -> dict[str, list[int]]:
    """Per group of fields, how many rows each query has."""
    counts = {
        "rows": [q.mon_cat.shape[0] for q in queries],
        "candidates": [q.pending.shape[0] for q in queries],
    }
    if queries[0].thr_idx is not None:
        counts["threats"] = [_count(q.thr_idx) for q in queries]
        counts["foes"] = [_count(q.foe_idx) for q in queries]
    return counts


def _count(rows: torch.Tensor | None) -> int:
    assert rows is not None  # the threat and foe rows are all set together
    return int(rows.shape[0])
