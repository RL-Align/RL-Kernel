# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Checks for DSv4.1-1214 tool-call prefix replay (#1125, row 18).

All positions are absolute input positions. Prediction t scores token t+1.
Physical batch offsets must be removed before comparing a branch to its cold run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

CUTS = (1, 2, 3, 31, 32, 33, 63, 64, 65, 127, 128, 129, 191, 192, 193)


@dataclass(frozen=True)
class Request:
    branch: str
    ids: tuple[int, ...]
    seed: int

    def __post_init__(self) -> None:
        if not self.branch or len(self.ids) < 2 or any(i < 0 or i >= 129280 for i in self.ids):
            raise ValueError("expected a named request with valid 1214 inputs and a target")


@dataclass
class Chunk:
    request: Request
    start: int
    hidden: Tensor
    streams: tuple[Tensor, ...]
    logp: Tensor


def _bits(a: Tensor, b: Tensor, dtype: torch.dtype) -> Tensor:
    if a.dtype != dtype or b.dtype != dtype or a.shape != b.shape or not a.numel():
        raise ValueError(f"expected matching nonempty {dtype} tensors")
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("nonfinite observation")
    width = torch.int16 if dtype == torch.bfloat16 else torch.int32
    return a.contiguous().view(width) != b.contiguous().view(width)


def _first_row(mask: Tensor, start: int) -> int | None:
    indices = mask.reshape(len(mask), -1).any(dim=1).nonzero()
    return start + int(indices[0, 0]) if indices.numel() else None


def compare(cold: Chunk, parts: list[Chunk], prefix: int) -> dict:
    """Require gap-free coverage and order first differences by layer, then position."""
    stop = len(cold.request.ids) - 1
    if cold.start != 0 or not 0 <= prefix < stop or not parts or not cold.streams:
        raise ValueError("expected a full cold run and a nonempty suffix")
    if cold.logp.shape != (stop,) or cold.hidden.ndim != 2 or len(cold.hidden) != stop:
        raise ValueError("invalid cold output")
    ends = []
    cursor = prefix
    for part in parts:
        if part.request != cold.request or part.start != cursor:
            raise ValueError("request, IDs, model seed or logical position mismatch")
        n = len(part.hidden)
        if not n or part.logp.shape != (n,) or len(part.streams) != len(cold.streams):
            raise ValueError("incomplete chunk")
        # torch.cat promotes mixed dtypes, which would hide a reduced-precision chunk.
        if part.logp.dtype != torch.float32:
            raise ValueError("expected float32 logprobs")
        if part.hidden.shape != (n, cold.hidden.shape[1]) or part.hidden.dtype != torch.bfloat16:
            raise ValueError("invalid hidden observations")
        if any(
            s.shape != (n, 4, cold.hidden.shape[1]) or s.dtype != torch.bfloat16
            for s in part.streams
        ):
            raise ValueError("incomplete stream")
        cursor += n
        ends.append(cursor)
    if cursor != stop:
        raise ValueError("suffix does not cover all predictions")

    first = None
    counts = []
    for layer, ref in enumerate(cold.streams):
        if ref.shape != (stop, 4, cold.hidden.shape[1]):
            raise ValueError("invalid cold stream")
        hot = torch.cat([p.streams[layer] for p in parts])
        changed = _bits(ref[prefix:], hot, torch.bfloat16)
        counts.append(int(changed.sum()))
        if first is None and counts[-1]:
            first = {"layer": layer, "position": _first_row(changed, prefix)}

    hidden = _bits(cold.hidden[prefix:], torch.cat([p.hidden for p in parts]), torch.bfloat16)
    a = cold.logp[prefix:]
    b = torch.cat([p.logp for p in parts])
    mismatch = _bits(a, b, torch.float32)
    delta = (a.double() - b.double()).abs()
    return {
        "branch": cold.request.branch,
        "prefix": prefix,
        "chunk_ends": ends,
        "stream_diff_cells": counts,
        "first_stream": first,
        "hidden_diff_cells": int(hidden.sum()),
        "first_hidden": _first_row(hidden, prefix),
        "logp": {
            "n": len(a),
            "mismatch": int(mismatch.sum()),
            "first": _first_row(mismatch, prefix),
            "mean_abs": float(delta.mean()),
            "max_abs": float(delta.max()),
        },
    }


def verify_result(row: dict) -> None:
    """Drift controls need a detectable stream change, independent of the head."""
    control = row["control"]
    logp = row["logp"]
    if control == "none":
        if (
            any(row["stream_diff_cells"])
            or row["hidden_diff_cells"]
            or any(logp[k] for k in ("mismatch", "mean_abs", "max_abs"))
        ):
            raise ValueError(f"strict replay diverged: {row}")
    elif control in ("drop_pair", "drop_history"):
        if row["first_stream"] is None:
            raise ValueError(f"undetected {control}: {row}")
    else:
        raise ValueError(f"unknown control {control}")


def cache_rows(cache: Tensor, table: Tensor, row: int, length: int) -> Tensor:
    """Read valid bytes only. Each physical page stores data and scales separately."""
    block, width = cache.shape[1:]
    if cache.dtype != torch.uint8 or width not in (584, 132) or block not in (32, 64):
        raise ValueError("unexpected cache layout")
    n = (length + block - 1) // block
    if not 0 <= row < len(table) or length < 0 or n > table.shape[1]:
        raise ValueError("invalid request row or length")
    ids = table[row, :n].long()
    if ((ids < 0) | (ids >= len(cache))).any():
        raise ValueError("invalid physical block")
    data = 576 if width == 584 else 128
    pages = cache.view(len(cache), block * width)[ids]
    values = pages[:, : block * data].reshape(-1, data)[:length]
    scales = pages[:, block * data :].reshape(-1, width - data)[:length]
    return torch.cat((values, scales), dim=1)


def prefix_bytes(config: Any, layers: list, row: int, prefix: int) -> dict:
    """Materialize an independent copy, including every KV and index source."""
    saved = {}
    for i, layer in enumerate(layers):
        role = config.layer_role(i)
        saved[i, "swa"] = cache_rows(layer.swa, layer.swa_table, row, prefix)
        if role.ratio and role.kv_source == i:
            for name in ("kv", "idx_k"):
                saved[i, name] = cache_rows(
                    getattr(layer, name), getattr(layer, name + "_table"), row, prefix // role.ratio
                )
    return saved


def check_restore(
    config: Any,
    layers: list,
    snap: Any,
    source: int,
    rows: list[int],
    saved: dict,
    *,
    after: bool = False,
) -> None:
    """Verify read-only pages, private partial tails and the restored pending pair."""
    if len(set([source, *rows])) != 1 + len(rows):
        raise ValueError("duplicate request slot")
    p = snap.prefix_len
    if p <= 0 or p != len(snap.prefix_ids) or len(snap.layers) != len(layers):
        raise ValueError("invalid snapshot")
    for slot in [source, *rows]:
        current = prefix_bytes(config, layers, slot, p)
        if current.keys() != saved.keys():
            raise ValueError("incomplete prefix evidence")
        for key, original in saved.items():
            if not torch.equal(current[key], original):
                raise ValueError(f"prefix bytes changed at {key}, slot {slot}")
    for (i, name), original in saved.items():
        layer = layers[i]
        table = getattr(layer, name + "_table")
        full, tail = divmod(len(original), getattr(layer, name).shape[1])
        blocks = getattr(snap.layers[i], name + "_blocks")
        if blocks is None or len(blocks) != full + bool(tail):
            raise ValueError("invalid snapshot block count")
        if not torch.equal(table[source, : len(blocks)], blocks):
            raise ValueError(f"layer {i} {name}: source block table changed")
        for slot in rows:
            if not torch.equal(table[slot, :full], blocks[:full]):
                raise ValueError(f"layer {i} {name}: full blocks not shared")
        if tail:
            pages = table[[source, *rows], full].tolist()
            if len(set(pages)) != len(pages):
                raise ValueError(f"layer {i} {name}: aliased partial tail")

    for i, state in enumerate(snap.layers):
        layer = layers[i]
        if layer.ring is None:
            continue
        rings = layer.ring_blocks[[source, *rows]].tolist()
        if len(set(rings)) != len(rings) or any(r < 0 or r >= len(layer.ring) for r in rings):
            raise ValueError("invalid or shared ring slot")
        positions = (p - 1,) if p % 2 else ()
        if state.open_pair_positions != positions:
            raise ValueError("wrong pending pair position")
        if not positions:
            if state.open_pair_state is not None:
                raise ValueError("unexpected pending pair at even boundary")
            continue
        if state.open_pair_state is None or len(state.open_pair_state) != 1:
            raise ValueError("missing pending pair")
        # Target ring slots may have advanced by the end of the suffix.
        for ring in rings[:1] if after else rings:
            pair = layer.ring[ring, (p - 1) % layer.ring.shape[1]]
            if _bits(pair, state.open_pair_state[0], torch.float32).any():
                raise ValueError("restored pair differs from snapshot")
