# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from rl_engine.integrations.engines.rollout.vllm import operators as vllm_operators
from rl_engine.integrations.engines.rollout.vllm.operators import (
    ASCEND_ATTENTION_BACKEND_ID,
    VllmAttentionOperator,
)


def test_require_attention_accelerator_accepts_npu_device_type():
    from rl_engine.integrations.common.operators import _require_attention_accelerator

    tensor = SimpleNamespace(device=SimpleNamespace(type="npu"))
    assert _require_attention_accelerator(tensor) == "npu"


def test_gather_ascend_paged_kv_token_major_layout():
    # key_cache: [blocks, block_size, Hkv, D]
    block_size = 4
    hkv = 2
    head_size = 8
    key_cache = torch.arange(2 * block_size * hkv * head_size, dtype=torch.bfloat16).reshape(
        2, block_size, hkv, head_size
    )
    value_cache = key_cache + 1000
    block_table_row = torch.tensor([1, 0, -1, -1], dtype=torch.int32)
    seq_len = 6

    key, value = VllmAttentionOperator._gather_ascend_paged_kv(
        key_cache,
        value_cache,
        block_table_row,
        seq_len=seq_len,
        use_bnsd=False,
    )

    assert key.shape == (hkv, seq_len, head_size)
    assert value.shape == (hkv, seq_len, head_size)
    # page1 then page0, truncated to seq_len=6
    expected = torch.cat([key_cache[1], key_cache[0]], dim=0)[:seq_len].permute(1, 0, 2)
    assert torch.equal(key.float(), expected.float())
    assert torch.equal(value.float(), (expected + 1000).float())


def test_npu_attention_calls_reshape_and_cache_then_dense_op(monkeypatch):
    monkeypatch.setattr(vllm_operators, "_npu_available", lambda: True)
    monkeypatch.setattr(
        vllm_operators,
        "_vllm_tp_coordinates",
        lambda: (1, 0, None),
    )

    cache_calls = []

    class Impl:
        num_heads = 4
        num_kv_heads = 2
        head_size = 128
        scale = 0.1
        use_bnsd_kv_cache = False

        def reshape_and_cache(self, query, key, value, kv_cache, attn_metadata, output):
            cache_calls.append((query.shape, key.shape, value.shape))
            return query, key, value, output

    class AscendOp:
        def forward(self, q, k, v, *, causal=True, scale=None, key_padding_mask=None):
            assert causal is True
            assert key_padding_mask is None
            assert q.shape[0] == 1
            # Return zeros shaped like attention out [B, Hq, Sq, D]
            return torch.zeros_like(q)

    operator = VllmAttentionOperator()
    operator._ascend_attention = AscendOp()

    block_size = 16
    num_kv_heads = 2
    head_size = 128
    key_cache = torch.zeros(4, block_size, num_kv_heads, head_size, dtype=torch.bfloat16)
    value_cache = torch.zeros_like(key_cache)
    # Mark page 0 tokens so gather is non-empty structurally.
    key_cache[0] = 1
    value_cache[0] = 2

    query = torch.randn(3, 4, head_size, dtype=torch.bfloat16)
    key = torch.randn(3, num_kv_heads, head_size, dtype=torch.bfloat16)
    value = torch.randn(3, num_kv_heads, head_size, dtype=torch.bfloat16)
    output = torch.full((3, 4 * head_size), 7, dtype=torch.bfloat16)
    attn_metadata = SimpleNamespace(
        num_actual_tokens=3,
        num_decodes=0,
        query_start_loc=torch.tensor([0, 2, 3], dtype=torch.int32),
        seq_lens_list=[2, 1],
        block_tables=torch.tensor([[0, -1], [0, -1]], dtype=torch.int32),
        slot_mapping=torch.arange(3, dtype=torch.int32),
    )

    # Force npu platform without real NPU tensors by patching accelerator check.
    monkeypatch.setattr(
        vllm_operators,
        "_require_attention_accelerator",
        lambda tensor: "npu",
    )
    # Gather/op path still runs on CPU tensors in this unit test.
    result = operator(
        Impl(),
        layer=SimpleNamespace(),
        query=query,
        key=key,
        value=value,
        kv_cache=(key_cache, value_cache),
        attn_metadata=attn_metadata,
        output=output,
    )

    assert result is output
    assert len(cache_calls) == 1
    assert torch.count_nonzero(output) == 0  # AscendOp returned zeros
    assert operator.provenance["runtime_platform"] == "npu"
    assert operator.provenance["operator"] == ASCEND_ATTENTION_BACKEND_ID
    assert operator._last_provenance["dense_kv_materialized"] is True


def test_host_int_list_prefers_cpu_and_rejects_device_only():
    metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),  # CPU
        seq_lens_list=[1],
    )
    assert VllmAttentionOperator._host_int_list(
        metadata, "query_start_loc_cpu", "query_start_loc"
    ) == [0, 1]
    assert VllmAttentionOperator._host_int_list(
        metadata, "seq_lens_cpu", list_attr="seq_lens_list"
    ) == [1]

    device_only = SimpleNamespace(
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
    )
    # Simulate a non-CPU device type without needing a real NPU/CUDA tensor.
    device_only.query_start_loc = device_only.query_start_loc.to("meta")
    with pytest.raises(RuntimeError, match="host-side schedule metadata"):
        VllmAttentionOperator._host_int_list(
            device_only, "_rlk_query_start_loc_cpu", "query_start_loc"
        )


def test_npu_attention_reads_refreshed_cpu_seq_lens(monkeypatch):
    monkeypatch.setattr(vllm_operators, "_npu_available", lambda: True)
    monkeypatch.setattr(vllm_operators, "_vllm_tp_coordinates", lambda: (1, 0, None))
    monkeypatch.setattr(
        vllm_operators,
        "_require_attention_accelerator",
        lambda tensor: "npu",
    )

    seen_seq_lens = []

    class Impl:
        num_heads = 4
        num_kv_heads = 2
        head_size = 8
        scale = 0.1
        use_bnsd_kv_cache = False

        def reshape_and_cache(self, query, key, value, kv_cache, attn_metadata, output):
            return query, key, value, output

    class AscendOp:
        def forward(self, q, k, v, *, causal=True, scale=None, key_padding_mask=None):
            seen_seq_lens.append(int(k.size(2)))
            return torch.zeros_like(q)

    operator = VllmAttentionOperator()
    operator._ascend_attention = AscendOp()
    key_cache = torch.zeros(2, 4, 2, 8, dtype=torch.bfloat16)
    value_cache = torch.zeros_like(key_cache)
    query = torch.randn(1, 4, 8, dtype=torch.bfloat16)
    key = torch.randn(1, 2, 8, dtype=torch.bfloat16)
    value = torch.randn(1, 2, 8, dtype=torch.bfloat16)
    output = torch.zeros(1, 32, dtype=torch.bfloat16)
    seq_lens = torch.tensor([2], dtype=torch.int32)
    attn_metadata = SimpleNamespace(
        num_actual_tokens=1,
        num_decodes=1,
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        _rlk_query_start_loc_cpu=torch.tensor([0, 1], dtype=torch.int32),
        _rlk_seq_lens_cpu=seq_lens,
        seq_lens_list=[2],
        block_tables=torch.tensor([[0, 1]], dtype=torch.int32),
    )

    operator(
        Impl(),
        layer=SimpleNamespace(),
        query=query,
        key=key,
        value=value,
        kv_cache=(key_cache, value_cache),
        attn_metadata=attn_metadata,
        output=output,
    )
    seq_lens[0] = 5
    attn_metadata.seq_lens_list = [2]
    operator(
        Impl(),
        layer=SimpleNamespace(),
        query=query,
        key=key,
        value=value,
        kv_cache=(key_cache, value_cache),
        attn_metadata=attn_metadata,
        output=output,
    )

    assert seen_seq_lens == [2, 5]


def test_npu_attention_rejects_tp_greater_than_one(monkeypatch):
    monkeypatch.setattr(vllm_operators, "_npu_available", lambda: True)
    monkeypatch.setattr(
        vllm_operators,
        "_vllm_tp_coordinates",
        lambda: (2, 0, None),
    )
    operator = VllmAttentionOperator()
    with pytest.raises(RuntimeError, match="TP=1"):
        operator.bind_inference()
