# SPDX-License-Identifier: Apache-2.0
"""Triton RMSNorm past 2**31 elements: the row offset ``row * H`` must be int64.

With an int32 ``row`` the address wraps, and rows past the limit are read and
written elsewhere.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

KERNELS = Path(__file__).resolve().parents[3] / "rl_engine/backends/shared/triton/norm/rmsnorm.py"
HIDDEN = 4096
FIRST_BAD_ROW = 2**31 // HIDDEN  # 524,288
TAIL = 64


def test_rmsnorm_row_index_is_int64():
    kernels = [
        node
        for node in ast.walk(ast.parse(KERNELS.read_text()))
        if isinstance(node, ast.FunctionDef)
        and any("jit" in ast.unparse(d) for d in node.decorator_list)
    ]
    assert kernels
    for kernel in kernels:
        rows = [
            ast.unparse(node.value)
            for node in ast.walk(kernel)
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "row"
        ]
        assert rows and all("int64" in value for value in rows), kernel.name


def _with_tail(tail):
    """Zeros up to row 2**31 / H, then ``tail``: every tail row is past the int32 limit."""
    x = torch.zeros((FIRST_BAD_ROW + TAIL, HIDDEN), device="cuda", dtype=tail.dtype)
    x[-TAIL:] = tail
    return x


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_rmsnorm_past_int32_elements(direction):
    """Rows past the limit give the same bits as the same rows in a small call."""
    pytest.importorskip("triton")
    if torch.cuda.mem_get_info()[0] < 26 * 2**30:
        pytest.skip("needs about 22 GiB of free GPU memory")
    from rl_engine.backends.shared.triton.norm.rmsnorm import (
        rmsnorm_triton_backward_rows,
        rmsnorm_triton_forward_with_rstd,
    )

    gen = torch.Generator("cuda").manual_seed(0)
    x, dy = torch.randn(2, TAIL, HIDDEN, device="cuda", generator=gen).to(torch.bfloat16)
    weight = torch.randn(HIDDEN, device="cuda", generator=gen).to(torch.bfloat16)
    small = rmsnorm_triton_forward_with_rstd(x, weight)
    if direction == "forward":
        large = rmsnorm_triton_forward_with_rstd(_with_tail(x), weight)
    else:
        rstd = torch.ones(FIRST_BAD_ROW + TAIL, device="cuda")
        rstd[-TAIL:] = small[1]
        small = rmsnorm_triton_backward_rows(dy, x, weight, small[1])
        large = rmsnorm_triton_backward_rows(_with_tail(dy), _with_tail(x), weight, rstd)
    for got, expected in zip(large, small, strict=True):
        assert torch.equal(got[-TAIL:], expected)
