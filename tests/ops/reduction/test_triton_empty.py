# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Exercise empty axes inside a fused Triton kernel, also runnable with TRITON_INTERPRET=1."""

import os
import traceback

import pytest
import torch

pytest.importorskip("triton.runtime.jit")
import triton
import triton.language as tl
from triton.compiler.errors import CompilationError
from triton.runtime.errors import InterpreterError

from benchmarks.operators.reduction.workload import triton_rows
from rl_engine.backends.shared.triton.reduction import ordered

pytestmark = pytest.mark.unit


@triton.jit
def _fused_empty(x, out, AXIS: tl.constexpr, FILL: tl.constexpr, USE_SUM: tl.constexpr):
    offsets = tl.arange(0, 8)
    tile = tl.reshape(tl.load(x + offsets, mask=offsets < 0, other=0), (2, 4))
    if USE_SUM:
        result = ordered.sum(tile, AXIS, empty_value=FILL, axis_is_empty=True)
    else:
        result = ordered.reduce(tile, AXIS, ordered.mul, empty_value=FILL, axis_is_empty=True)
    if AXIS is None:
        tl.store(out, result)
    else:
        tl.store(out + tl.arange(0, result.numel), result)


@pytest.fixture
def device():
    if os.getenv("TRITON_INTERPRET") == "1":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    pytest.skip("requires a GPU or TRITON_INTERPRET=1")


@pytest.mark.parametrize("use_sum", [True, False], ids=["sum", "reduce"])
@pytest.mark.parametrize(
    ("axis", "size", "dtype", "fill"),
    [
        (-1, 2, torch.bfloat16, -0.0),
        (-1, 2, torch.bfloat16, 0.0),
        (0, 4, torch.int64, 2**55 + 1),
        (1, 2, torch.int32, 7.5),
        (None, 1, torch.float64, 1 + 2**-40),
    ],
)
def test_fused_empty_fill(device, use_sum, axis, size, dtype, fill):
    x = torch.empty(0, dtype=dtype, device=device)
    out = x.new_empty(size)
    _fused_empty[(1,)](x, out, axis, fill, use_sum, enable_fp_fusion=False)
    assert torch.equal(out.view(torch.uint8), torch.full_like(out, fill).view(torch.uint8))


def test_fused_empty_requires_fill(device):
    x = torch.empty(0, device=device)
    with pytest.raises((CompilationError, InterpreterError)) as exc:
        _fused_empty[(1,)](x, x.new_empty(2), -1, None, True)
    assert "empty_value is required" in "".join(traceback.format_exception(exc.value))


@triton.jit
def _sub(a, b):
    return a - b


@triton.jit
def _fused_rows(x, lengths, out, USE_SUM: tl.constexpr):
    row = tl.program_id(0)
    n_cols = tl.load(lengths + row)
    columns = tl.arange(0, 4)
    values = tl.load(x + row * 4 + columns, mask=columns < n_cols, other=0)
    squares = values * values
    if USE_SUM:
        total = ordered.sum(squares, empty_value=7, axis_is_empty=n_cols == 0)
    else:
        total = ordered.reduce(squares, 0, _sub, empty_value=7, axis_is_empty=n_cols == 0)
    tl.store(out + row, total)


@pytest.mark.parametrize(("use_sum", "expected"), [(True, [7, 0, 13, 30]), (False, [7, 0, -5, 4])])
def test_fused_runtime_empty_and_nonempty_rows(device, use_sum, expected):
    x = torch.tensor(
        [[5, 9, 11, 13], [0, 0, 0, 0], [2, 3, 11, 13], [1, 2, 3, 4]],
        dtype=torch.float32,
        device=device,
    )
    lengths = torch.tensor([0, 4, 2, 4], dtype=torch.int32, device=device)
    out = x.new_empty(4)
    _fused_rows[(4,)](x, lengths, out, use_sum, enable_fp_fusion=False)
    assert torch.equal(out, x.new_tensor(expected))


@pytest.mark.parametrize("operation", ["sum", "sub"])
def test_empty_row_launcher(device, operation):
    x = torch.empty(2, 0, device=device, requires_grad=True)
    with pytest.raises(ValueError, match="empty_value"):
        triton_rows(x, operation)
    result = triton_rows(x, operation, empty_value=7)
    assert result.tolist() == [7.0, 7.0]
    result.sum().backward()
    assert x.grad is not None and x.grad.shape == x.shape
    assert triton_rows(x.T, operation).shape == (0,)
