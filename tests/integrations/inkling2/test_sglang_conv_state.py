# SPDX-License-Identifier: Apache-2.0
"""One-launch conv-state gather/scatter equals the PyTorch index_select/where/index_copy_ form."""

import pytest
import torch

from rl_engine.integrations.engines.rollout.sglang.inkling2_strict.conv_state import (
    gather_conv_rows,
    scatter_conv_rows,
)


def _reference_gather(buf, rows, keep):
    out = buf.index_select(0, rows)
    if keep is None:
        return out
    return torch.where(keep.view(-1, 1, 1) != 0, out, torch.zeros((), dtype=out.dtype))


def _buffers(device, dtype, strided):
    g = torch.Generator().manual_seed(0)
    full = torch.randn(9, 3, 40, generator=g).to(dtype)
    if strided:  # SGLang hands out views of a larger pool: a column slice is not contiguous
        full = torch.randn(9, 3, 80, generator=g).to(dtype)[:, :, 8:48]
    return full.to(device)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("with_keep", [False, True])
def test_gather_matches_torch_on_cpu(dtype, with_keep):
    buf = _buffers("cpu", dtype, strided=False)
    rows = torch.tensor([5, 2, 7], dtype=torch.int64)
    keep = torch.tensor([1, 0, 1], dtype=torch.int32) if with_keep else None
    got = gather_conv_rows(buf, rows, keep)
    want = _reference_gather(buf, rows, keep)
    assert got.dtype == want.dtype and torch.equal(got, want)
    if with_keep:
        assert not bool(got[1].any())  # a request's first forward reads zeros


def test_scatter_matches_torch_on_cpu():
    buf, ref = _buffers("cpu", torch.bfloat16, False), _buffers("cpu", torch.bfloat16, False)
    rows = torch.tensor([4, 1], dtype=torch.int64)
    value = torch.randn(2, 3, 40).to(torch.bfloat16)
    scatter_conv_rows(buf, rows, value.view(2, -1))  # a flat value is viewed as [S, taps, C]
    ref.index_copy_(0, rows, value)
    assert torch.equal(buf, ref)


def test_scatter_casts_a_foreign_dtype_like_torch():
    buf, ref = _buffers("cpu", torch.bfloat16, False), _buffers("cpu", torch.bfloat16, False)
    rows = torch.tensor([0, 8], dtype=torch.int64)
    value = torch.randn(2, 3, 40)  # fp32 into a bf16 buffer
    scatter_conv_rows(buf, rows, value)
    ref.index_copy_(0, rows, value.to(torch.bfloat16))
    assert torch.equal(buf, ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA and Triton")
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_triton_kernels_are_bitwise_the_torch_form(dtype, strided):
    pytest.importorskip("triton")
    buf = _buffers("cuda", dtype, strided)
    rows = torch.tensor([8, 0, 3, 5], dtype=torch.int64, device="cuda")
    keep = torch.tensor([1, 0, 1, 0], dtype=torch.int32, device="cuda")
    for k in (None, keep):
        got = gather_conv_rows(buf, rows, k)
        assert torch.equal(got, _reference_gather(buf, rows, k).contiguous())
    # NaN/inf in a stale slot must not leak into a masked row
    buf[0, 0, 0], buf[5, 1, 2] = float("nan"), float("inf")
    got = gather_conv_rows(buf, rows, keep)
    assert not bool(got[1].any()) and not bool(got[3].any())
    # scatter: only the named rows change
    ref = buf.clone()
    value = torch.randn(4, 3, 40, device="cuda").to(dtype)
    scatter_conv_rows(buf, rows, value)
    ref.index_copy_(0, rows, value)
    assert torch.equal(buf.nan_to_num(), ref.nan_to_num())


def test_seq_ids_are_computed_once_per_layout_object():
    from rl_engine.backends.shared.triton.inkling2_ws1.conv import _seq_ids
    from rl_engine.models.inkling2.short_conv_triton import _cached_seq_ids

    cu = torch.tensor([0, 2, 3, 6], dtype=torch.int32)
    first = _cached_seq_ids(cu, 6)
    assert _cached_seq_ids(cu, 6) is first
    assert torch.equal(first, _seq_ids(cu, 6))
    other = torch.tensor([0, 1, 4], dtype=torch.int32)
    again = _cached_seq_ids(other, 4)
    assert again is not first and torch.equal(again, _seq_ids(other, 4))
    assert _cached_seq_ids(cu, 6) is not first  # one entry: the old layout is recomputed, not stale
