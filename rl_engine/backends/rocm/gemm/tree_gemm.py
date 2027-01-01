# SPDX-License-Identifier: Apache-2.0
"""The BF16 K-tree of ``det_gemm`` in one launch, for gfx950.

One program evaluates the whole midpoint tree of its output tile and keeps the open nodes, one per
level, in registers. A leaf is the 16x16x4 matrix instruction for FP32, a chain of 32 fused
multiply-adds in ascending K. The contract has an id of its own: ``docs/operators/det-gemm.md``.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _node(
    A, B, rows, cols, begin, end, M, N, am, ak, bk, bn, LEVEL: tl.constexpr, BLOCK: tl.constexpr
):
    """The node over K in ``[begin, end)``, ``LEVEL`` levels above the leaves."""
    if LEVEL == 0:
        k = (begin + tl.arange(0, 32)).to(tl.int64)
        a = tl.load(A + rows * am + k[None, :] * ak, (rows < M) & (k[None, :] < end), other=0)
        b = tl.load(B + k[:, None] * bk + cols * bn, (k[:, None] < end) & (cols < N), other=0)
        node = tl.dot(a.to(tl.float32), b.to(tl.float32), input_precision="ieee").to(tl.bfloat16)
    else:
        # A node of 32 values is not split. Only level 1 can have one; more checks slow large tiles.
        split = LEVEL > 1 or end - begin > 32
        middle = tl.where(split, begin + (end - begin) // 2, end)
        # Not `upper = lower`: Triton then takes both for one loop variable.
        lower = tl.zeros((BLOCK, BLOCK), tl.bfloat16)
        upper = tl.zeros((BLOCK, BLOCK), tl.bfloat16)
        for half in range(2):  # two calls would double the code on every level
            lower = upper
            start = tl.where(half == 0, begin, middle)
            stop = tl.where(half == 0, middle, end)
            upper = _node(A, B, rows, cols, start, stop, M, N, am, ak, bk, bn, LEVEL - 1, BLOCK)
        total = (lower.to(tl.float32) + upper.to(tl.float32)).to(tl.bfloat16)
        node = tl.where(split, total, lower)
    return node


@triton.jit
def _det_gemm_tree_one_launch_kernel(
    A, B, C, M, K, N, am, ak, bk, bn, LEVEL: tl.constexpr, BLOCK: tl.constexpr
):
    """One tile of ``C = A @ B``. ``am`` is the stride of ``A`` along M, and so on."""
    # int64: the addresses pass 2**31 in the weight gradient of a large output layer.
    rows = (tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK))[:, None]
    cols = (tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK))[None, :]
    root = _node(A, B, rows, cols, 0, K, M, N, am, ak, bk, bn, LEVEL, BLOCK)
    tl.store(C + rows * N + cols, root, (rows < M) & (cols < N))


def _apart(x, y):
    """Whether two storages share no byte. ``torch._C._overlaps`` misses views made by DLPack."""
    x, y = x.untyped_storage(), y.untyped_storage()
    return x.data_ptr() + x.nbytes() <= y.data_ptr() or y.data_ptr() + y.nbytes() <= x.data_ptr()


def tree_gemm(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """``a @ b`` for BF16 matrices with any strides, in the contiguous ``out`` if there is one."""
    m, k = a.shape
    n = b.shape[1]
    if k <= 0:
        raise ValueError(f"deterministic GEMM K must be positive, got {k}")
    # An ``out`` that may overlap an input gets a copy of the result.
    c = out if out is not None and _apart(out, a) and _apart(out, b) else a.new_empty((m, n))
    # Few large tiles would leave most of the GPU idle.
    block, warps = (64, 4) if triton.cdiv(m, 64) * triton.cdiv(n, 64) >= 512 else (16, 1)
    _det_gemm_tree_one_launch_kernel[(triton.cdiv(m, block), triton.cdiv(n, block))](
        a,
        b,
        c,
        m,
        k,
        n,
        *a.stride(),
        *b.stride(),
        LEVEL=max(0, (k - 1).bit_length() - 5),  # halvings until no node has more than 32 values
        BLOCK=block,
        num_warps=warps,
        num_stages=1,
        matrix_instr_nonkdim=16,
        enable_fp_fusion=False,
    )
    if c is out:
        torch.autograd.graph.increment_version(out)  # PyTorch does not see Triton's writes
    return c if out is None or c is out else out.copy_(c)
