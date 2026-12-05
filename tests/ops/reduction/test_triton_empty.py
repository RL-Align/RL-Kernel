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
