# SPDX-License-Identifier: Apache-2.0
"""``rmsnorm_triton`` past 2**31 elements: the row offset ``row * H`` must be int64.

With an int32 ``row`` the address wraps and rows past the limit are read and
written elsewhere, without an error.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

KERNELS = Path(__file__).resolve().parents[3] / "rl_engine/backends/shared/triton/norm/rmsnorm.py"


def test_rmsnorm_row_index_is_int64():
    """``row * H`` addresses the row; an int32 ``row`` wraps at 932,068 rows of 2304."""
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_rmsnorm_past_int32_elements():
    pytest.importorskip("triton")
    if torch.cuda.mem_get_info()[0] < 16 * 2**30:
        pytest.skip("needs about 9 GiB of free GPU memory")
    from rl_engine.backends.shared.triton.norm.rmsnorm import rmsnorm_triton

    width = 2304
    rows = 2**31 // width + 1
    weight = torch.ones(width, device="cuda", dtype=torch.bfloat16)
    tail = torch.randn(64, width, device="cuda").to(torch.bfloat16)
    x = torch.zeros((rows, width), device="cuda", dtype=torch.bfloat16)
    x[-64:] = tail
    assert torch.equal(rmsnorm_triton(x, weight)[-64:], rmsnorm_triton(tail, weight))
