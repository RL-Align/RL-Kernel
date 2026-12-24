# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""vLLM's hybrid KV-cache grouping of Muse Glimmer's 52 layers, as ``MuseStepKV.layer_groups``
must express it: several groups, each of one attention kind and one page size, so each opens its
own ``paged_attention_step``. Skips without vLLM; on the H100 box it runs against the pinned
vLLM and fails loudly if that vLLM changed the grouping API (re-probe the grouping then)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.models.muse_glimmer.paged import MuseStepKV
from rl_engine.models.muse_glimmer.workload import SLIDING_ATTENTION, expected_layer_types

utils = pytest.importorskip("vllm.v1.core.kv_cache_utils")
interface = pytest.importorskip("vllm.v1.kv_cache_interface")


def _vllm_groups(types):
    group_of = getattr(utils, "_get_kv_cache_groups_uniform_page_size", None)
    if group_of is None:
        pytest.fail("this vLLM has no _get_kv_cache_groups_uniform_page_size; re-probe grouping")
    common = dict(block_size=16, num_kv_heads=2, head_size=128, dtype=torch.bfloat16)
    full = interface.FullAttentionSpec(**common)
    sliding = interface.SlidingWindowSpec(**common, sliding_window=2048)
    specs = {
        f"model.layers.{i}.self_attn.attn": sliding if kind == SLIDING_ATTENTION else full
        for i, kind in enumerate(types)
    }
    groups = group_of(specs)
    return [[int(name.split(".")[2]) for name in g.layer_names] for g in groups]


def test_vllm_groups_fit_muse_step_kv():
    types = expected_layer_types()
    groups = _vllm_groups(types)
    assert sorted(i for g in groups for i in g) == list(range(len(types)))
    layer_groups = [0] * len(types)
    for index, layers in enumerate(groups):
        assert len({types[i] for i in layers}) == 1, f"group {index} mixes kinds"
        for i in layers:
            layer_groups[i] = index
    # 13 full layers in one group; the 39 sliding layers in three, sliding[j::3] (vLLM 0.18.1).
    print("vLLM KV-cache groups:", groups)
    cache = torch.zeros(4, 16, 2, 128, dtype=torch.bfloat16)
    step = MuseStepKV(
        layer_types=tuple(types),
        k_caches=[cache] * len(types),
        v_caches=[cache] * len(types),
        tables={g: torch.zeros(1, 1, dtype=torch.int32) for g in range(len(groups))},
        slots={g: torch.zeros(1, dtype=torch.int64) for g in range(len(groups))},
        kv_origin={
            g: torch.zeros(1, dtype=torch.int32)
            for g, layers in enumerate(groups)
            if types[layers[0]] == SLIDING_ATTENTION
        },
        layer_groups=tuple(layer_groups),
    )
    assert sorted(len(v) for v in step._groups().values()) == sorted(len(g) for g in groups)
