# SPDX-License-Identifier: Apache-2.0
"""Element counts past 2**31 in the strict Triton kernels.

A runtime size argument is int32 inside a kernel, so ``R * F`` wraps negative
past 2**31. As a load/store mask that leaves the output unwritten, without an
error: ``forward_full`` returned wrong values from 233017 packed tokens
(``8 * N`` routed rows times 1152) until the product was widened to int64.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

TRITON = Path(__file__).resolve().parents[3] / "rl_engine/backends/shared/triton"
FILES = sorted(
    [
        *TRITON.glob("inkling2/*.py"),
        *TRITON.glob("inkling2_ws1/*.py"),
        *TRITON.glob("moe/inkling2_*.py"),
        TRITON / "attention/inkling2_attention.py",
    ]
)
SIZES = {"R", "F", "T", "H", "M", "N", "D", "C"}


def _is_kernel(node: ast.AST) -> bool:
    return isinstance(node, ast.FunctionDef) and any(
        "jit" in ast.unparse(d) for d in node.decorator_list
    )


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_no_int32_product_of_runtime_sizes(path: Path):
    bad = []
    for kernel in filter(_is_kernel, ast.walk(ast.parse(path.read_text()))):
        runtime = {
            a.arg
            for a in kernel.args.args
            if not (a.annotation and "constexpr" in ast.unparse(a.annotation))
        } & SIZES
        for node in ast.walk(kernel):
            if (
                isinstance(node, ast.BinOp)
                and isinstance(node.op, ast.Mult)
                and isinstance(node.left, ast.Name)
                and isinstance(node.right, ast.Name)
                and {node.left.id, node.right.id} <= runtime
            ):
                bad.append(f"{kernel.name}:{node.lineno}: {ast.unparse(node)}")
    assert not bad, "widen one factor to int64: " + ", ".join(bad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_softcap_swiglu_past_int32_elements():
    pytest.importorskip("triton")
    if torch.cuda.mem_get_info()[0] < 20 * 2**30:
        pytest.skip("needs about 13 GiB of free GPU memory")
    from rl_engine.backends.shared.triton.moe.inkling2_moe import softcap_swiglu

    width = 1152
    rows = 2**31 // width + 1  # 8 routes of 233017 tokens
    caps = dict(intermediate=width, gate_col_step=2, up_col_offset=1, gate_cap=4.0, up_cap=25.0)
    head = torch.randn(64, 2 * width, device="cuda").to(torch.bfloat16)
    pre = torch.zeros((rows, 2 * width), device="cuda", dtype=torch.bfloat16)
    pre[:64] = head
    pre[-64:] = head
    expected = softcap_swiglu(head, **caps)
    hidden = softcap_swiglu(pre, **caps)
    assert torch.equal(hidden[:64], expected)
    assert torch.equal(hidden[-64:], expected)


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_no_method_call_on_a_runtime_size(path: Path):
    """Triton makes a size argument equal to 1 a Python int, which has no ``.to()``."""
    bad = [
        f"{kernel.name}:{node.lineno}: {ast.unparse(node)}"
        for kernel in filter(_is_kernel, ast.walk(ast.parse(path.read_text())))
        for node in ast.walk(kernel)
        if isinstance(node, ast.Attribute)
        and node.attr == "to"
        and isinstance(node.value, ast.Name)
        and node.value.id in SIZES
        and node.value.id in {a.arg for a in kernel.args.args}
    ]
    assert not bad, "wrap in tl.to_tensor first: " + ", ".join(bad)
