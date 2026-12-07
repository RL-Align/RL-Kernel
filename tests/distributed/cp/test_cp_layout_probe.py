# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CP > 1 layout probe for an orchestrator's packed THD batches, on CPU.

Strict training CP keeps the forward logp independent of CP: Q/K/V are
gathered by the deterministic collective and one no-split-K core sees the
full logical sequence, so the remaining CP-specific contract is the *token
layout*. The orchestrator decides that layout before RL-Kernel sees a tensor:

* how far each packed sequence is padded (the alignment), and
* which tokens each CP rank receives (Megatron's load-balancing zigzag:
  rank ``r`` owns chunks ``r`` and ``2*CP - 1 - r`` of every sequence).

RL-Kernel reads that layout in three places:

* ``_packed_local_sequence_layout``: local THD offsets from global cu_seqlens;
* ``_megatron_zigzag_layout``: the global positions a rank holds;
* ``canonical_cp.packed_gather_indices``: rank-major rows back to unpadded
  logical order, for the opt-in canonical parameter gradients.

``probe_cp_layout`` builds a batch the way an orchestrator with a given
alignment would, and reports which of the three agree with it. VIME pads each
sequence to a multiple of ``2*CP``; AReaL pads to a multiple of
``2*TP*CP`` when CP > 1 (TP alone otherwise). The probe shows the forward
layout agrees for both, while ``packed_gather_indices``, which derives
padding from the true lengths, only matches the ``2*CP`` policy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
import torch

from rl_engine.distributed.algorithms.canonical_cp import packed_gather_indices
from rl_engine.integrations.engines.train.megatron.operators import (
    _megatron_zigzag_layout,
    _packed_local_sequence_layout,
)

CP_SIZES = (1, 2, 4, 8)


def _round_up(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


def vime_alignment(tp: int, cp: int) -> int:
    del tp
    return 2 * cp if cp > 1 else 1


def areal_alignment(tp: int, cp: int) -> int:
    # AReaL preprocess_packed_seqs_context_parallel: tp*cp*2 if cp > 1 else tp.
    return 2 * tp * cp if cp > 1 else tp


def zigzag_rank_positions(padded_length: int, cp: int, rank: int) -> list[int]:
    """Global positions of one padded sequence held by ``rank``, in local order."""

    if cp == 1:
        return list(range(padded_length))
    half = padded_length // (2 * cp)
    second = 2 * cp - 1 - rank
    return list(range(rank * half, (rank + 1) * half)) + list(
        range(second * half, (second + 1) * half)
    )


@dataclass
class CPLayoutReport:
    tp: int
    cp: int
    alignment: int
    true_lengths: tuple[int, ...]
    padded_lengths: tuple[int, ...]
    local_offsets_ok: bool = False
    zigzag_positions_ok: bool = False
    canonical_gather_ok: bool = False
    errors: list[str] = field(default_factory=list)

    @property
    def forward_layout_ok(self) -> bool:
        return self.local_offsets_ok and self.zigzag_positions_ok


def probe_cp_layout(true_lengths: tuple[int, ...], *, tp: int, cp: int, alignment: int) -> CPLayoutReport:
    padded = tuple(_round_up(length, alignment) for length in true_lengths)
    report = CPLayoutReport(tp, cp, alignment, tuple(true_lengths), padded)
    cu = [0]
    for length in padded:
        cu.append(cu[-1] + length)
    # Global token id = (sequence, position) packed; padding marked -1.
    global_ids: list[int] = []
    logical: list[int] = []
    for index, (length, padded_length) in enumerate(zip(true_lengths, padded)):
        for position in range(padded_length):
            token = index * 100_000 + position
            global_ids.append(token if position < length else -1)
            if position < length:
                logical.append(token)
    global_tensor = torch.tensor(global_ids)

    # What each CP rank receives from the orchestrator (rank-major).
    rank_rows: list[list[int]] = []
    for rank in range(cp):
        rows: list[int] = []
        for start, padded_length in zip(cu[:-1], padded):
            rows.extend(start + p for p in zigzag_rank_positions(padded_length, cp, rank))
        rank_rows.append(global_tensor[rows].tolist())
    local_rows = len(rank_rows[0])

    params = SimpleNamespace(
        qkv_format="thd",
        cu_seqlens_q=torch.tensor(cu, dtype=torch.int32),
        cu_seqlens_kv=torch.tensor(cu, dtype=torch.int32),
    )
    try:
        offsets, globals_ = _packed_local_sequence_layout(
            params, cp_world_size=cp, local_query_tokens=local_rows, local_kv_tokens=local_rows
        )
        report.local_offsets_ok = globals_ == padded and offsets[-1] == local_rows
    except RuntimeError as exc:
        report.errors.append(f"local offsets: {exc}")
        offsets = ()

    if report.local_offsets_ok:
        try:
            report.zigzag_positions_ok = all(
                list(
                    _megatron_zigzag_layout(
                        padded_length // cp, cp_rank=rank, cp_world_size=cp
                    )[0]
                )
                == zigzag_rank_positions(padded_length, cp, rank)
                for rank in range(cp)
                for padded_length in padded
            )
        except RuntimeError as exc:
            report.errors.append(f"zigzag: {exc}")

    try:
        order = packed_gather_indices(true_lengths, local_rows, cp)
        gathered = [token for rows in rank_rows for token in rows]
        report.canonical_gather_ok = [gathered[index] for index in order] == logical
    except ValueError as exc:
        report.errors.append(f"canonical gather: {exc}")
    return report


# Mixed lengths: some already aligned, some not, one shorter than 2*CP.
_LENGTHS = (37, 64, 5, 130, 16)


@pytest.mark.parametrize("cp", CP_SIZES)
@pytest.mark.parametrize("tp", (1, 2, 4))
def test_vime_alignment_matches_every_rl_kernel_layout_reader(tp: int, cp: int) -> None:
    report = probe_cp_layout(_LENGTHS, tp=tp, cp=cp, alignment=vime_alignment(tp, cp))
    assert report.forward_layout_ok, report.errors
    assert report.canonical_gather_ok, report.errors


@pytest.mark.parametrize("cp", CP_SIZES)
@pytest.mark.parametrize("tp", (1, 2, 4))
def test_areal_alignment_matches_the_forward_layout(tp: int, cp: int) -> None:
    report = probe_cp_layout(_LENGTHS, tp=tp, cp=cp, alignment=areal_alignment(tp, cp))
    assert report.forward_layout_ok, report.errors


@pytest.mark.parametrize(("tp", "cp"), [(1, 2), (1, 4), (1, 8)])
def test_areal_alignment_at_tp1_matches_canonical_gather(tp: int, cp: int) -> None:
    report = probe_cp_layout(_LENGTHS, tp=tp, cp=cp, alignment=areal_alignment(tp, cp))
    assert report.canonical_gather_ok, report.errors


@pytest.mark.parametrize(("tp", "cp"), [(2, 2), (4, 2), (2, 4)])
def test_areal_extra_tp_padding_breaks_canonical_gather(tp: int, cp: int) -> None:
    # packed_gather_indices derives each sequence's padding from its true
    # length (multiple of 2*CP). AReaL's 2*TP*CP padding adds local rows it
    # does not know about, so the canonical-gradient layout is wrong (or the
    # row bound check fires). An AReaL port of canonical_cp must pass the
    # padded lengths; until then, CP>1 with TP>1 and canonical CP gradients
    # must be refused.
    report = probe_cp_layout(_LENGTHS, tp=tp, cp=cp, alignment=areal_alignment(tp, cp))
    assert report.forward_layout_ok, report.errors
    assert not report.canonical_gather_ok


@pytest.mark.parametrize("cp", (2, 4, 8))
def test_lengths_not_divisible_by_cp_fail_closed(cp: int) -> None:
    # An orchestrator that only aligns to TP (or not at all) must be refused
    # before any attention runs.
    report = probe_cp_layout((cp + 1, 4 * cp), tp=1, cp=cp, alignment=1)
    assert not report.forward_layout_ok
    assert any("divisible by CP size" in error for error in report.errors)


@pytest.mark.parametrize("cp", (2, 4, 8))
def test_odd_local_length_fails_closed(cp: int) -> None:
    # Divisible by CP but not by 2*CP: the zigzag needs two equal halves.
    with pytest.raises(RuntimeError, match="even local sequence length"):
        _megatron_zigzag_layout(3, cp_rank=0, cp_world_size=cp)
    report = probe_cp_layout((3 * cp,), tp=1, cp=cp, alignment=cp)
    assert not report.forward_layout_ok
