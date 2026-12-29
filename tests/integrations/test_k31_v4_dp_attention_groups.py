# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""ARITH v4 row-host LoRA under DP attention: an attention host (sharded over the attention-TP
group) reduces over that group, never over the whole TP group, whose other ranks hold the rows
of other DP groups."""

from __future__ import annotations

import types

import pytest
import torch

from rl_engine.integrations.common import kimi_k31_strict_math as sm
from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict import full_seams


def _coord(world: int, name: str):
    return types.SimpleNamespace(world_size=world, rank_in_group=0, device_group=name)


@pytest.fixture
def used(monkeypatch):
    """The groups the seam reduced over, in call order."""
    calls: list[str] = []

    def reduce(t, group):
        calls.append(group)
        return t

    monkeypatch.setattr(sm, "tp_tree_all_reduce", reduce)
    monkeypatch.setattr(full_seams, "_dense_lora_rows", lambda *a: [])
    return calls


def _run(mode: str, reduce: bool = True, rows: int = 3, **host_attrs):
    """The host as SGLang's ``RowParallelLinear`` builds it: ``tp_group``, no ``tp_size``."""
    host = types.SimpleNamespace(input_is_parallel=True, _rlk_row_mode=mode, **host_attrs)
    base = torch.ones(rows, 4, dtype=torch.bfloat16)
    z = torch.zeros(1, 4, 2)
    return full_seams.strict_forward_with_base(
        None, host, base, lambda: base, z, z, [0, 4], reduce=reduce
    )


MODES = [full_seams.ROW_REDUCE_FIRST, full_seams.ROW_PER_RANK]


# TP32 with attention DP4: attention-TP 8 (the full-checkpoint cell's rollout)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "group, expected",
    [(_coord(8, "attn"), ["attn"]), (_coord(32, "tp"), ["tp"]), (_coord(1, "one"), []), (None, [])],
)
def test_row_host_reduces_over_its_own_group(used, mode, group, expected):
    _run(mode, tp_group=group)
    assert used == expected


def test_attention_output_projection_never_reduces_over_the_tp_group(used):
    """K3's MLA ``o_proj`` leaves its reduce to the layer boundary (``reduce=False``),
    and the seam reduced it over the whole TP group; the idle DP group made no such call and
    every later TP-wide collective was off by one."""
    _run(full_seams.ROW_REDUCE_FIRST, reduce=False, tp_group=_coord(4, "attn"))
    assert used == ["attn"]


@pytest.mark.parametrize("mode", MODES)
def test_host_without_a_group_is_refused(used, mode):
    with pytest.raises(RuntimeError, match="has no tp_group"):
        _run(mode, tp_size=8)
    assert used == []


@pytest.mark.parametrize("mode", MODES)
def test_group_that_cannot_communicate_is_refused(used, mode):
    with pytest.raises(RuntimeError, match="has no device group"):
        _run(mode, tp_group=types.SimpleNamespace(world_size=8, rank_in_group=0))
    assert used == []
