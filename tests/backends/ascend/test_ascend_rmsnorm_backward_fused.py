# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Fused Ascend C RMSNorm backward: accuracy, determinism and invariance.

The fused kernel is reached through the production wrapper
(``_rms_norm_backward_rows`` / ``_rms_norm_backward``); these tests never call
the extension symbols directly so the wrapper's gating is covered too.

Precision uses the repository gradient contract
(``gradient_accuracy`` / ``reduction``): fp32 atol=rtol=1e-4, bf16
atol=0.1 / rtol=0.02. fp16 is optional in the contract and is covered by the
raw-bit determinism and invariance tests instead of an absolute bound, since a
fp16 ``dw`` is quantized at output and its ULP is larger than atol=1e-3 for
accumulated rows.

Invariance is asserted with ``torch.equal`` on the raw bit patterns: a logical
row's ``dx`` may not depend on batch size, row position, batch composition,
row count above the block cap, or hidden-size tiling.
"""

from __future__ import annotations

import pytest
import torch

try:  # torch_npu registers the npu device on import
    import torch_npu  # noqa: F401

    _HAS_NPU = torch.npu.is_available()
except ImportError:  # pragma: no cover - CPU-only hosts
    _HAS_NPU = False

pytestmark = pytest.mark.skipif(not _HAS_NPU, reason="NPU is unavailable")

if _HAS_NPU:
    from rl_engine.backends.ascend.norm.rmsnorm import (
        _fixed_rstd,
        _rms_norm_backward,
        _rms_norm_backward_rows,
    )

_EPS = 1e-6
# gradient_accuracy / reduction tolerances from the precision contract.
_TOL = {
    torch.float32: (1e-4, 1e-4),
    torch.bfloat16: (0.1, 0.02),
}


def _make_inputs(rows: int, hidden: int, seed: int):
    gen = torch.Generator().manual_seed(seed)
    x_cpu = torch.randn(rows, hidden, generator=gen)
    w_cpu = torch.randn(hidden, generator=gen)
    dy_cpu = torch.randn(rows, hidden, generator=gen)
    return x_cpu, w_cpu, dy_cpu


def _reference_backward(x_cpu: torch.Tensor, w_cpu: torch.Tensor, dy_cpu: torch.Tensor):
    """Independent float64 autograd of the RMSNorm definition."""
    x_ref = x_cpu.double().requires_grad_()
    w_ref = w_cpu.double().requires_grad_()
    y_ref = x_ref * torch.rsqrt(x_ref.square().mean(-1, keepdim=True) + _EPS) * w_ref
    return torch.autograd.grad(y_ref, (x_ref, w_ref), dy_cpu.double())


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(torch.int32 if tensor.dtype == torch.float32 else torch.int16)


@pytest.mark.parametrize(
    ("rows", "hidden"),
    (
        (140, 4096),  # Qwen3-8B post-attention norm rows from the issue
        (270, 4096),  # non-multiple of the 128-block cap
        (140, 5120),  # multi-tile hidden (two-pass kernel path)
        (137, 4095),  # unaligned rows and hidden
        (33, 100),  # small unaligned hidden
        (1, 4096),  # single row
    ),
)
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
@pytest.mark.parametrize("seed", (0, 1, 2))
def test_backward_matches_float64_reference(rows, hidden, dtype, seed):
    atol, rtol = _TOL[dtype]
    x_cpu, w_cpu, dy_cpu = _make_inputs(rows, hidden, seed)
    # The op consumes dtype-quantized inputs, so the reference must too (the
    # quantization error of bf16 inputs would otherwise dominate a row sum).
    x_cpu = x_cpu.to(dtype).float()
    w_cpu = w_cpu.to(dtype).float()
    dy_cpu = dy_cpu.to(dtype).float()

    dx_ref, dw_ref = _reference_backward(x_cpu, w_cpu, dy_cpu)

    x = x_cpu.to("npu", dtype)
    weight = w_cpu.to("npu", dtype)
    dy = dy_cpu.to("npu", dtype)
    rstd = _fixed_rstd(x.float(), _EPS)
    dx, dw = _rms_norm_backward(x, weight, rstd, dy)

    torch.testing.assert_close(dx.float().cpu(), dx_ref.float(), atol=atol, rtol=rtol)
    torch.testing.assert_close(dw.float().cpu(), dw_ref.float(), atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16, torch.float16))
def test_backward_deterministic_over_100_runs(dtype):
    rows, hidden = 140, 4096
    x_cpu, w_cpu, dy_cpu = _make_inputs(rows, hidden, seed=11)
    x = x_cpu.to("npu", dtype)
    weight = w_cpu.to("npu", dtype)
    dy = dy_cpu.to("npu", dtype)
    rstd = _fixed_rstd(x.float(), _EPS)

    from rl_engine import _C_npu

    y0 = _C_npu.rmsnorm_ascend(x, weight, rstd)
    dx0, dw0 = _rms_norm_backward(x, weight, rstd, dy)
    for _ in range(99):
        y = _C_npu.rmsnorm_ascend(x, weight, rstd)
        dx, dw = _rms_norm_backward(x, weight, rstd, dy)
        assert torch.equal(_bits(y), _bits(y0))
        assert torch.equal(_bits(dx), _bits(dx0))
        assert torch.equal(_bits(dw), _bits(dw0))


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16, torch.float16))
@pytest.mark.parametrize(
    ("rows", "hidden"),
    (
        (300, 4096),  # more rows than the 128-block cap (strided ownership)
        (270, 5120),  # multi-tile hidden with several rows
        (137, 4095),  # unaligned hidden tail
        (129, 128),  # aligned short hidden, block cap exceeded
    ),
)
def test_backward_rows_bitwise_invariant_to_partitioning(dtype, rows, hidden):
    x_cpu, w_cpu, dy_cpu = _make_inputs(rows, hidden, seed=rows * 7 + hidden)
    x = x_cpu.to("npu", dtype)
    weight = w_cpu.to("npu", dtype)
    dy = dy_cpu.to("npu", dtype)
    rstd = _fixed_rstd(x.float(), _EPS)

    dx_full, dw_full = _rms_norm_backward(x, weight, rstd, dy)

    # Chunked calls in a permuted order: every logical row must reproduce the
    # full-batch dx bit for bit, regardless of which chunk it came from.
    generator = torch.Generator().manual_seed(rows + hidden)
    permutation = torch.randperm(rows, generator=generator)
    offsets = [0, 1, 5, 16, 64, 127, rows]
    dx_chunked = torch.empty_like(dx_full)
    for start, end in zip(offsets[:-1], offsets[1:], strict=True):
        if start == end:
            continue
        selection = permutation[start:end].to("npu")
        dx_chunk, _ = _rms_norm_backward_rows(
            x[selection].reshape(-1, hidden),
            weight,
            rstd[selection],
            dy[selection].reshape(-1, hidden),
        )
        dx_chunked[selection] = dx_chunk
    assert torch.equal(_bits(dx_chunked), _bits(dx_full))

    # dgamma keeps the exact fp32 left fold of the per-row contributions in
    # row order; compare the fused reduce against the Python fold bit for bit.
    _, rows_fp32 = _rms_norm_backward_rows(x, weight, rstd, dy)
    acc = torch.zeros((hidden,), device="npu", dtype=torch.float32)
    for index in range(rows):
        acc = acc + rows_fp32[index]
    assert torch.equal(_bits(dw_full), _bits(acc.to(weight.dtype)))


def test_backward_single_row_equals_full_batch_with_padding():
    """Padding a batch with extra rows must not move an existing row's dx."""
    rows, hidden = 140, 4096
    x_cpu, w_cpu, dy_cpu = _make_inputs(rows, hidden, seed=97)
    x = x_cpu.to("npu", torch.bfloat16)
    weight = w_cpu.to("npu", torch.bfloat16)
    dy = dy_cpu.to("npu", torch.bfloat16)
    rstd = _fixed_rstd(x.float(), _EPS)

    dx_full, _ = _rms_norm_backward(x, weight, rstd, dy)

    padded_x = torch.cat((x, torch.zeros(13, hidden, device="npu", dtype=x.dtype)))
    padded_dy = torch.cat((dy, torch.zeros(13, hidden, device="npu", dtype=dy.dtype)))
    padded_rstd = torch.cat((rstd, torch.zeros(13, device="npu", dtype=rstd.dtype)))
    dx_padded, _ = _rms_norm_backward(padded_x, weight, padded_rstd, padded_dy)
    assert torch.equal(_bits(dx_padded[:rows]), _bits(dx_full))
