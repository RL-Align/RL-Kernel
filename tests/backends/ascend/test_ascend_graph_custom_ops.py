# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Ascend kernels reached from a compiled region must be registered ops.

vLLM compiles the Qwen3 decoder layer without allowing graph breaks. The
Ascend deterministic GEMM and FFN bottom out in ``rl_engine._C_npu`` pybind
entry points, which Dynamo refuses to trace ("Attempted to call function
marked as skipped"), so the strict projection and FFN paths have to enter the
graph through ``torch.library`` custom ops. These tests run on any host: they
exercise registration, fake kernels and Dynamo capture without an NPU.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from rl_engine.backends.ascend.attention import vllm_paged_dense as ascend_attn_r
from rl_engine.backends.ascend.ffn import ffn as ascend_ffn
from rl_engine.backends.ascend.gemm import det_gemm as ascend_det_gemm

LINEAR_OP = "ascend_det_gemm_linear_inference"
LINEAR_OUT_OP = "ascend_det_gemm_linear_inference_out"
FFN_OP = "qwen3_ffn_packed_inference_ascend"
ATTENTION_OP = "ascend_vllm_attention_r"


@pytest.mark.parametrize("name", [LINEAR_OP, LINEAR_OUT_OP, FFN_OP, ATTENTION_OP])
def test_graph_entry_points_are_registered_custom_ops(name):
    assert hasattr(torch.ops.rl_kernel, name)


@pytest.mark.parametrize(
    "name,shapes,expected",
    [
        # linear: a[4,8] x weight[16,8]^T -> [4,16]
        (LINEAR_OP, ((4, 8), (16, 8)), (4, 16)),
        # packed FFN: hidden[4,8], gate_up[12,8], down[8,6] -> [4,8]
        (FFN_OP, ((4, 8), (12, 8), (8, 6)), (4, 8)),
    ],
)
def test_fake_kernels_give_the_output_shape_without_an_npu(name, shapes, expected):
    args = [torch.empty(*shape, dtype=torch.bfloat16, device="meta") for shape in shapes]

    result = getattr(torch.ops.rl_kernel, name)(*args)

    assert tuple(result.shape) == expected


def test_linear_op_is_captured_by_dynamo_without_a_graph_break():
    """The regression: a raw pybind call aborts vLLM's no-graph-break compile."""

    @torch.compile(fullgraph=True, backend="eager")
    def run(a: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return torch.ops.rl_kernel.ascend_det_gemm_linear_inference(a, weight)

    result = run(
        torch.empty(4, 8, dtype=torch.bfloat16, device="meta"),
        torch.empty(16, 8, dtype=torch.bfloat16, device="meta"),
    )
    assert result.shape == (4, 16)


def test_linear_op_runs_the_native_kernel(monkeypatch):
    """The op body must forward to the same ``_C_npu`` entry point."""

    calls: list[tuple[int, int]] = []

    def native(a: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        calls.append((a.shape[0], weight.shape[0]))
        return a @ weight.t()

    monkeypatch.setattr(
        ascend_det_gemm,
        "_C_npu",
        SimpleNamespace(det_gemm_ascend_fwd_rhs_transposed=native),
    )
    a = torch.randn(4, 8)
    weight = torch.randn(16, 8)

    result = torch.ops.rl_kernel.ascend_det_gemm_linear_inference(a, weight)

    assert calls == [(4, 16)]
    assert torch.equal(result, a @ weight.t())


def test_linear_out_op_writes_into_the_caller_buffer(monkeypatch):
    monkeypatch.setattr(
        ascend_det_gemm,
        "_C_npu",
        SimpleNamespace(det_gemm_ascend_fwd_rhs_transposed=lambda a, w: a @ w.t()),
    )
    a = torch.randn(4, 8)
    weight = torch.randn(16, 8)
    out = torch.zeros(4, 16)

    torch.ops.rl_kernel.ascend_det_gemm_linear_inference_out(a, weight, out)

    assert torch.equal(out, a @ weight.t())


def test_packed_ffn_observer_fires_once_per_registration():
    """The Ascend observer used to be a no-op, so captured FFN left no evidence."""

    fired: list[int] = []
    ascend_ffn.register_packed_inference_observer(lambda: fired.append(1))

    ascend_ffn._notify_packed_inference_observers()
    ascend_ffn._notify_packed_inference_observers()

    assert fired == [1]


def test_packed_ffn_observer_rejects_a_non_callable():
    with pytest.raises(TypeError, match="must be callable"):
        ascend_ffn.register_packed_inference_observer(object())


def test_attention_op_is_captured_by_dynamo_without_a_graph_break():
    """Per-request Python gather must not be inlined into the compiled graph."""

    @torch.compile(fullgraph=True, backend="eager")
    def run(
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        block_tables: torch.Tensor,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        output: torch.Tensor,
    ) -> torch.Tensor:
        torch.ops.rl_kernel.ascend_vllm_attention_r(
            query,
            key_cache,
            value_cache,
            block_tables,
            query_start_loc,
            seq_lens,
            output,
            2,
            4,
            8,
            0.1,
            False,
        )
        return output

    query = torch.empty(2, 4, 8, dtype=torch.bfloat16, device="meta")
    key_cache = torch.empty(1, 16, 2, 8, dtype=torch.bfloat16, device="meta")
    value_cache = torch.empty_like(key_cache)
    block_tables = torch.empty(1, 1, dtype=torch.int32, device="meta")
    query_start_loc = torch.tensor([0, 2], dtype=torch.int64)
    seq_lens = torch.tensor([2], dtype=torch.int64)
    output = torch.empty(2, 32, dtype=torch.bfloat16, device="meta")

    result = run(
        query,
        key_cache,
        value_cache,
        block_tables,
        query_start_loc,
        seq_lens,
        output,
    )
    assert result.shape == (2, 32)


def test_attention_op_body_runs_gather_and_dense_attention(monkeypatch):
    calls: list[tuple[tuple[int, ...], float]] = []

    class FakeAttention:
        def forward(self, q, k, v, *, causal=True, scale=None, key_padding_mask=None):
            assert causal is True
            assert key_padding_mask is None
            calls.append((tuple(q.shape), float(scale)))
            return torch.zeros_like(q)

    monkeypatch.setattr(ascend_attn_r, "_ATTENTION_OP", FakeAttention())

    block_size = 4
    key_cache = torch.arange(2 * block_size * 2 * 8, dtype=torch.bfloat16).reshape(
        2, block_size, 2, 8
    )
    value_cache = key_cache + 1
    query = torch.randn(3, 4, 8, dtype=torch.bfloat16)
    output = torch.full((3, 32), 7, dtype=torch.bfloat16)

    torch.ops.rl_kernel.ascend_vllm_attention_r(
        query,
        key_cache,
        value_cache,
        torch.tensor([[0, -1], [0, -1]], dtype=torch.int32),
        torch.tensor([0, 2, 3], dtype=torch.int64),
        torch.tensor([2, 1], dtype=torch.int64),
        output,
        3,
        4,
        8,
        0.25,
        False,
    )

    assert calls == [((1, 4, 2, 8), 0.25), ((1, 4, 1, 8), 0.25)]
    assert torch.count_nonzero(output) == 0


def test_attention_op_reads_updated_seq_lens_tensor(monkeypatch):
    seen_seq_lens: list[int] = []

    class FakeAttention:
        def forward(self, q, k, v, *, causal=True, scale=None, key_padding_mask=None):
            seen_seq_lens.append(int(k.size(2)))
            return torch.zeros_like(q)

    monkeypatch.setattr(ascend_attn_r, "_ATTENTION_OP", FakeAttention())
    key_cache = torch.zeros(2, 4, 2, 8, dtype=torch.bfloat16)
    value_cache = torch.zeros_like(key_cache)
    query = torch.randn(1, 4, 8, dtype=torch.bfloat16)
    output = torch.zeros(1, 32, dtype=torch.bfloat16)
    seq_lens = torch.tensor([2], dtype=torch.int64)
    args = (
        query,
        key_cache,
        value_cache,
        torch.tensor([[0, 1]], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int64),
        seq_lens,
        output,
        1,
        4,
        8,
        0.25,
        False,
    )

    torch.ops.rl_kernel.ascend_vllm_attention_r(*args)
    seq_lens[0] = 5
    torch.ops.rl_kernel.ascend_vllm_attention_r(*args)

    assert seen_seq_lens == [2, 5]
