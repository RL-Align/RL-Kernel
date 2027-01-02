# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from contextlib import nullcontext

import pytest
import torch

from rl_engine.backends.cuda.logprob.logp import FusedLogpGenericOp
from rl_engine.backends.cuda.logprob.online_memory import (
    check_online_logp_inputs,
    estimate_online_logp_memory,
)


@pytest.mark.parametrize("rows", [8192, 16384, 32768])
def test_materialized_budget(rows):
    plan = estimate_online_logp_memory(rows, 131072, torch.bfloat16, headroom_bytes=123)
    assert plan.logits_bytes == rows * 262144
    assert plan.workspace_bytes == 0
    assert plan.total_bytes == plan.logits_bytes + rows * (8 + 4) + 123
    plan.check_budget(plan.total_bytes)
    with pytest.raises(torch.cuda.OutOfMemoryError, match="123 headroom"):
        plan.check_budget(plan.total_bytes - 1)


def test_indexed_copies_and_full_output():
    plan = estimate_online_logp_memory(
        32,
        17,
        torch.float32,
        indexed_rows=3,
        output_dtype=torch.float16,
        logits_contiguous=False,
        token_ids_contiguous=False,
        indices_contiguous=False,
    )
    inputs = 32 * 17 * 4 + 32 * 8 + 3 * 8
    assert plan.workspace_bytes == inputs
    assert plan.output_bytes == 64
    assert plan.total_bytes == 2 * inputs + 64
    assert estimate_online_logp_memory(0, 17, torch.float64).total_bytes == 0


def test_dense_vs_empty_indexed_workspace():
    dense = estimate_online_logp_memory(
        32, 17, torch.float32, indexed_rows=None, logits_contiguous=False
    )
    empty = estimate_online_logp_memory(
        32, 17, torch.float32, indexed_rows=0, logits_contiguous=False
    )
    assert dense.workspace_bytes == 32 * 17 * 4
    assert empty.workspace_bytes == 0
    assert dense.output_bytes == empty.output_bytes == 128


@pytest.mark.parametrize("rows,vocab", [(-1, 1), (1, 0), (2**31, 1), (1, 2**31)])
def test_dimension_limits(rows, vocab):
    with pytest.raises(ValueError):
        estimate_online_logp_memory(rows, vocab, torch.float16)


def test_checked_products_and_sums():
    limit = 2**31 - 1
    # Legal grid dimensions and over 2**32 elements are allowed.
    plan = estimate_online_logp_memory(limit, 3, torch.float16)
    assert plan.logits_bytes == 6 * limit
    with pytest.raises(OverflowError):
        estimate_online_logp_memory(limit, limit, torch.float64)
    with pytest.raises(OverflowError):
        estimate_online_logp_memory(limit, limit, torch.float16)
    with pytest.raises(ValueError):
        estimate_online_logp_memory(1, 1, torch.float32, indexed_rows=2**31)
    with pytest.raises(ValueError):
        estimate_online_logp_memory(1, 1, torch.float32, headroom_bytes=-1)
    with pytest.raises(TypeError):
        estimate_online_logp_memory(1, 1, torch.int32)


def test_wrapper_rejects_before_copy_or_dispatch():
    op = object.__new__(FusedLogpGenericOp)
    logits = torch.empty(1, device="meta").expand(65536, 32768, 2)
    ids = torch.empty(1, dtype=torch.long, device="meta").expand(2**31)
    with pytest.raises(ValueError, match="grid-x"):
        op.online_fp32(logits, ids)
    with pytest.raises(ValueError, match="grid-x"):
        op.online_indexed_fp32(logits[0, :1], ids[:1], ids)
    with pytest.raises(ValueError, match="vocab"):
        op.online_fp32(torch.empty(3, 0), torch.zeros(3))
    with pytest.raises(ValueError, match="token_ids"):
        op.online_out(torch.empty(2, 3), torch.zeros(1), torch.empty(2))
    with pytest.raises(ValueError, match="output"):
        op.online_indexed_out(torch.empty(2, 3), torch.zeros(2), torch.zeros(1), torch.empty(1))


@pytest.mark.parametrize(
    "rows,vocab,count,reason",
    [(2**31, 1, None, "grid-x"), (1, 2**31, None, "vocab"), (1, 1, 2**31, "grid-x")],
)
def test_preallocated_contiguous_limits(rows, vocab, count, reason):
    logits = torch.empty(rows, vocab, device="meta")
    ids = torch.empty(rows, dtype=torch.long, device="meta")
    indices = None if count is None else torch.empty(count, dtype=torch.long, device="meta")
    output = torch.empty(rows, device="meta")
    with pytest.raises(ValueError, match=reason):
        check_online_logp_inputs(logits, ids, indices, output)


@pytest.mark.parametrize("indexed", [True, False])
@pytest.mark.parametrize("preallocated", [True, False])
def test_online_wrapper_layout(indexed, preallocated):
    logits = torch.randn(3, 2, 5).transpose(0, 1)
    ids = torch.arange(6, dtype=torch.int32).reshape(3, 2).T % 5
    indices = torch.tensor([1, 0, 3, 0], dtype=torch.int32)[::2]
    out = torch.full((2, 3), 17.0)
    method = "online" + ("_indexed" if indexed else "") + ("_out" if preallocated else "_fp32")

    def forward(x, labels, *args):
        assert x.shape == (6, 5)
        assert labels.is_contiguous() and labels.dtype == torch.long
        if indexed:
            assert args[0].is_contiguous() and args[0].dtype == torch.long
            assert args[0].tolist() == [1, 3]
        target = args[-1] if preallocated else torch.zeros(6)
        rows = args[0] if indexed else torch.arange(6)
        target[rows] = x[rows, labels[rows]]
        return target

    op = object.__new__(FusedLogpGenericOp)
    op._backend = type("Backend", (), {"fused_logp_forward_" + method: staticmethod(forward)})
    args = [logits, ids] + ([indices] if indexed else []) + ([out] if preallocated else [])
    actual = getattr(op, method)(*args)
    expected = logits.gather(-1, ids.long().unsqueeze(-1)).squeeze(-1)
    if indexed:
        expected.view(-1)[[0, 2, 4, 5]] = 17 if preallocated else 0
    torch.testing.assert_close(actual, expected)
    if preallocated:
        assert actual.data_ptr() == out.data_ptr()


@pytest.fixture
def mock_cuda_budget(monkeypatch):
    # Simulate CUDA allocator counters without requiring hardware.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 80)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 64)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (8, 128))


@pytest.mark.parametrize("selection", ["dense", "indexed", "empty", "empty_strided"])
def test_output_only_budget(mock_cuda_budget, monkeypatch, selection):
    logits = torch.empty(6, 10, dtype=torch.bfloat16)
    ids = torch.zeros(6, dtype=torch.long)
    indices = None if selection == "dense" else torch.arange(2)
    if selection.startswith("empty"):
        indices = torch.empty(0, dtype=torch.long)
    if selection == "empty_strided":
        logits = logits[:, ::2]

    # FP32 output spans all six rows, even for an empty selection.
    check_online_logp_inputs(logits, ids, indices)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (7, 128))
    with pytest.raises(
        torch.cuda.OutOfMemoryError, match="24 additional bytes including 0 workspace"
    ):
        check_online_logp_inputs(logits, ids, indices)

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: pytest.fail("unexpected query"))
    check_online_logp_inputs(logits, ids, indices, output=torch.empty(6))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    check_online_logp_inputs(logits, ids, indices)


def test_empty_selection_only_charges_wrapper_copies(mock_cuda_budget, monkeypatch):
    ids = torch.zeros(6, dtype=torch.long)
    empty = torch.empty(0, dtype=torch.long)
    # Both inputs are [2, 3, 5] and strided. Only the first can flatten as a view.
    sliced = torch.empty(2, 3, 10)[:, :, ::2]
    transposed = torch.empty(3, 2, 5).transpose(0, 1)
    assert sliced.view(-1, 5).data_ptr() == sliced.data_ptr()
    # 24 bytes cover the FP32 output. Empty selections skip the native copy.
    check_online_logp_inputs(sliced, ids, empty)
    with pytest.raises(torch.cuda.OutOfMemoryError, match="144 additional"):
        check_online_logp_inputs(transposed, ids, empty)
    with pytest.raises(torch.cuda.OutOfMemoryError, match="144 additional"):
        check_online_logp_inputs(sliced, ids)
    # Converting labels still needs 48 bytes even when the logits alias storage.
    with pytest.raises(torch.cuda.OutOfMemoryError, match="72 additional"):
        check_online_logp_inputs(sliced, ids.int(), empty)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (56, 128))
    check_online_logp_inputs(sliced, ids.int(), empty)


def test_free_memory_alone_covers_allocation(mock_cuda_budget, monkeypatch):
    # Eight free bytes cover two FP32 outputs without inspecting the allocator cache.
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: pytest.fail("cache query"))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: pytest.fail("cache query"))
    check_online_logp_inputs(torch.empty(2, 3), torch.zeros(2, dtype=torch.long))


def test_copy_budget_uses_only_incremental_allocations(mock_cuda_budget, monkeypatch):
    logits = torch.empty(3, 2).T
    ids = torch.zeros(2, dtype=torch.long)
    # 24 bytes available, exactly enough for the copy with a supplied output.
    check_online_logp_inputs(logits, ids, output=torch.empty(2))
    with pytest.raises(torch.cuda.OutOfMemoryError, match="32 additional"):
        check_online_logp_inputs(logits, ids)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: pytest.fail("unexpected query"))
    check_online_logp_inputs(logits.contiguous(), ids, output=torch.empty(2))
    check_online_logp_inputs(logits[:0], ids[:0])
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    check_online_logp_inputs(logits, ids)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_native_online_bounds_and_device():
    from rl_engine import _C

    original = torch.cuda.current_device()
    device = torch.device("cuda", (original + 1) % torch.cuda.device_count())
    logits = torch.randn(17, 4, device=device).T
    ids = torch.tensor([0, -1, 17, 3], device=device)
    indices = torch.tensor([-1, 0, 4, 3], device=device)
    expected = torch.log_softmax(logits, -1)
    result = _C.fused_logp_forward_online_indexed_fp32(logits, ids, indices)
    torch.testing.assert_close(result[[0, 3]], expected[[0, 3], [0, 3]])
    assert torch.equal(result[1:3], torch.zeros_like(result[1:3]))
    assert torch.cuda.current_device() == original
    out = torch.full((4,), 7.0, device=device)
    _C.fused_logp_forward_online_indexed_out(logits, ids, indices[:0], out)
    assert (out == 7).all()
    dense = _C.fused_logp_forward_online_fp32(logits, ids)
    torch.testing.assert_close(dense, result)
    with pytest.raises(RuntimeError, match="grid-x"):
        _C.fused_logp_forward_online_fp32(logits[:1, :1].expand(2**31, 1), ids[:1].expand(2**31))
    contiguous = logits.contiguous()
    with pytest.raises(RuntimeError, match="memory location|overlap"):
        _C.fused_logp_forward_online_out(contiguous, ids, contiguous[0, :4])
