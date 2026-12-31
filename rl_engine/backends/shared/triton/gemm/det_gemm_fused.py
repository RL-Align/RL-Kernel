# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Fused canonical-leaf schedule for the CUDA deterministic Triton GEMM.

The baseline Triton tree materializes every leaf and every internal node of the
K-reduction tree in global memory, then reduces the tree one level at a time.
For the Blackwell LM-head and MLP shapes this workspace traffic dominates the
GEMM itself.

This schedule evaluates ``GROUP`` consecutive canonical leaves and their shared
subtree inside one program, so only the subtree root reaches global memory.  It
keeps the exact FP32-leaf/BF16-node arithmetic of the baseline: each leaf still
walks K in ascending order, rounds once to BF16, and every tree node still adds
two BF16 values in FP32 and rounds once.  The remaining tree over the subtree
roots uses the existing reduction kernels unchanged.

CUDA only.  ROCm keeps its swept gfx942 leaf table and established schedule.
On SM12x the leaf uses an FP32 ``tl.dot`` with ``input_precision="ieee"``; it
has been checked to reproduce the scalar leaf bit-for-bit on the validated
device.  Other CUDA architectures use the scalar leaf until their dot lowering
is validated.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from rl_engine.backends.shared.triton.autotuning import TunableKernel

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    _TRITON_AVAILABLE = False

if _TRITON_AVAILABLE:
    from rl_engine.backends.shared.triton.gemm.det_gemm import (
        _MAX_TREE_WORKSPACE_ELEMENTS,
        _det_gemm_tree_reduce_kernel,
        _det_gemm_tree_reduce_to_output_kernel,
        _device_tree_plan,
    )

_LEAF_K = 32
# The FP32 IEEE dot leaf is currently validated on SM12x only.
_DOT_CC_MAJOR = 12
_REDUCTION_BLOCK = 256


@dataclass(frozen=True)
class _FusedConfig:
    group: int
    block_m: int
    block_n: int
    num_warps: int
    use_dot: bool
    full_leaf: bool


def _dot_supported(device: torch.device) -> bool:
    if torch.version.hip is not None or not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major == _DOT_CC_MAJOR


def _dot_allowed(device: torch.device, override: bool | None) -> bool:
    supported = _dot_supported(device)
    if override is True and not supported:
        raise RuntimeError(
            "fused_dot=True is validated only on SM12x; use fused_dot=None "
            "or fused_dot=False on other devices"
        )
    if override is False:
        return False
    return supported


def _fused_config(
    m_size: int,
    n_size: int,
    n_leaves: int,
    use_dot: bool,
    full_leaf: bool,
) -> _FusedConfig | None:
    # Large-N LM-head projections prefer eight leaves with the dot leaf; the
    # scalar leaf is faster with four.  Other shapes also keep four leaves to
    # bound the live BF16 tile count.
    base_group = 8 if (use_dot and m_size > 16 and n_size >= 32768) else 4
    group = min(base_group, n_leaves // 2)
    if group not in (4, 8):
        return None
    if n_leaves % group:
        return None
    n_groups = n_leaves // group
    if n_groups < 2 or n_groups & (n_groups - 1):
        return None
    return _FusedConfig(
        group=group,
        block_m=16 if m_size <= 16 else 32,
        block_n=64,
        num_warps=4,
        use_dot=use_dot,
        full_leaf=full_leaf,
    )


if _TRITON_AVAILABLE:
    # stride_am is a runtime value in all of these kernels: in the weight gradient A is the
    # transposed activation, so it equals the token count, and as a compile-time constant it
    # would compile a new kernel for every new count.

    @triton.jit
    def _fused_leaf_full(
        a_ptr,
        b_ptr,
        offs_m,
        offs_n,
        start,
        M,
        N: tl.constexpr,
        stride_am,
        stride_ak: tl.constexpr,
        stride_bk: tl.constexpr,
        stride_bn: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        DOT: tl.constexpr,
    ):
        offs_m64 = offs_m.to(tl.int64)
        offs_n64 = offs_n.to(tl.int64)
        if DOT:
            offs_k = tl.arange(0, BLOCK_K)
            k64 = (start + offs_k).to(tl.int64)
            a = tl.load(
                a_ptr + offs_m64[:, None] * stride_am + k64[None, :] * stride_ak,
                mask=offs_m[:, None] < M,
                other=0.0,
            ).to(tl.float32)
            b = tl.load(
                b_ptr + k64[:, None] * stride_bk + offs_n64[None, :] * stride_bn,
                mask=offs_n[None, :] < N,
                other=0.0,
            ).to(tl.float32)
            acc = tl.dot(a, b, out_dtype=tl.float32, input_precision="ieee")
        else:
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for offset in tl.static_range(0, BLOCK_K):
                k64 = (start + offset).to(tl.int64)
                a = tl.load(
                    a_ptr + offs_m64[:, None] * stride_am + k64 * stride_ak,
                    mask=offs_m[:, None] < M,
                    other=0.0,
                ).to(tl.float32)
                b = tl.load(
                    b_ptr + k64 * stride_bk + offs_n64[None, :] * stride_bn,
                    mask=offs_n[None, :] < N,
                    other=0.0,
                ).to(tl.float32)
                acc += a * b
        return acc.to(tl.bfloat16)

    @triton.jit
    def _fused_leaf_masked(
        a_ptr,
        b_ptr,
        offs_m,
        offs_n,
        start,
        leaf_length,
        M,
        N: tl.constexpr,
        stride_am,
        stride_ak: tl.constexpr,
        stride_bk: tl.constexpr,
        stride_bn: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        DOT: tl.constexpr,
    ):
        offs_m64 = offs_m.to(tl.int64)
        offs_n64 = offs_n.to(tl.int64)
        if DOT:
            offs_k = tl.arange(0, BLOCK_K)
            k64 = (start + offs_k).to(tl.int64)
            active = offs_k < leaf_length
            a = tl.load(
                a_ptr + offs_m64[:, None] * stride_am + k64[None, :] * stride_ak,
                mask=(offs_m[:, None] < M) & active[None, :],
                other=0.0,
            ).to(tl.float32)
            b = tl.load(
                b_ptr + k64[:, None] * stride_bk + offs_n64[None, :] * stride_bn,
                mask=active[:, None] & (offs_n[None, :] < N),
                other=0.0,
            ).to(tl.float32)
            acc = tl.dot(a, b, out_dtype=tl.float32, input_precision="ieee")
        else:
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for offset in tl.static_range(0, BLOCK_K):
                k64 = (start + offset).to(tl.int64)
                active = offset < leaf_length
                a = tl.load(
                    a_ptr + offs_m64[:, None] * stride_am + k64 * stride_ak,
                    mask=(offs_m[:, None] < M) & active,
                    other=0.0,
                ).to(tl.float32)
                b = tl.load(
                    b_ptr + k64 * stride_bk + offs_n64[None, :] * stride_bn,
                    mask=(offs_n[None, :] < N) & active,
                    other=0.0,
                ).to(tl.float32)
                acc += a * b
        return acc.to(tl.bfloat16)

    @triton.jit
    def _fused_bf16_add(left, right):
        return (left.to(tl.float32) + right.to(tl.float32)).to(tl.bfloat16)

    @triton.jit
    def _fused_group4_full_kernel(
        a_ptr,
        b_ptr,
        workspace_ptr,
        group_leaf_nodes_ptr,
        M,
        N: tl.constexpr,
        stride_am,
        stride_ak: tl.constexpr,
        stride_bk: tl.constexpr,
        stride_bn: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        DOT: tl.constexpr,
    ):
        group = tl.program_id(0)
        node = tl.load(group_leaf_nodes_ptr + group).to(tl.int64)
        pid_m = tl.program_id(1)
        pid_n = tl.program_id(2)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        start = group * (4 * BLOCK_K)
        v0 = _fused_leaf_full(
            a_ptr,
            b_ptr,
            offs_m,
            offs_n,
            start + 0 * BLOCK_K,
            M,
            N,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            DOT,
        )
        v1 = _fused_leaf_full(
            a_ptr,
            b_ptr,
            offs_m,
            offs_n,
            start + 1 * BLOCK_K,
            M,
            N,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            DOT,
        )
        n01 = _fused_bf16_add(v0, v1)
        v2 = _fused_leaf_full(
            a_ptr,
            b_ptr,
            offs_m,
            offs_n,
            start + 2 * BLOCK_K,
            M,
            N,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            DOT,
        )
        v3 = _fused_leaf_full(
            a_ptr,
            b_ptr,
            offs_m,
            offs_n,
            start + 3 * BLOCK_K,
            M,
            N,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            DOT,
        )
        n23 = _fused_bf16_add(v2, v3)
        root = _fused_bf16_add(n01, n23)
        offsets = node * (M * N) + offs_m[:, None].to(tl.int64) * N + offs_n[None, :].to(tl.int64)
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(workspace_ptr + offsets, root, mask=mask)

    @triton.jit
    def _fused_group8_full_kernel(
        a_ptr,
        b_ptr,
        workspace_ptr,
        group_leaf_nodes_ptr,
        M,
        N: tl.constexpr,
        stride_am,
        stride_ak: tl.constexpr,
        stride_bk: tl.constexpr,
        stride_bn: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        DOT: tl.constexpr,
    ):
        group = tl.program_id(0)
        node = tl.load(group_leaf_nodes_ptr + group).to(tl.int64)
        pid_m = tl.program_id(1)
        pid_n = tl.program_id(2)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        start = group * (8 * BLOCK_K)
        v0 = _fused_leaf_full(
            a_ptr,
            b_ptr,
            offs_m,
            offs_n,
            start + 0 * BLOCK_K,
            M,
            N,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            DOT,
        )
        v1 = _fused_leaf_full(
            a_ptr,
            b_ptr,
            offs_m,
            offs_n,
            start + 1 * BLOCK_K,
            M,
            N,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            DOT,
        )
        n01 = _fused_bf16_add(v0, v1)
        v2 = _fused_leaf_full(
            a_ptr,
            b_ptr,
            offs_m,
            offs_n,
            start + 2 * BLOCK_K,
            M,
            N,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            DOT,
        )
        v3 = _fused_leaf_full(
            a_ptr,
            b_ptr,
            offs_m,
            offs_n,
            start + 3 * BLOCK_K,
            M,
            N,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            DOT,
        )
        n23 = _fused_bf16_add(v2, v3)
        n0123 = _fused_bf16_add(n01, n23)
        v4 = _fused_leaf_full(
            a_ptr,
            b_ptr,
            offs_m,
            offs_n,
            start + 4 * BLOCK_K,
            M,
            N,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            DOT,
        )
        v5 = _fused_leaf_full(
            a_ptr,
            b_ptr,
            offs_m,
            offs_n,
            start + 5 * BLOCK_K,
            M,
            N,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            DOT,
        )
        n45 = _fused_bf16_add(v4, v5)
        v6 = _fused_leaf_full(
            a_ptr,
            b_ptr,
            offs_m,
            offs_n,
            start + 6 * BLOCK_K,
            M,
            N,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            DOT,
        )
        v7 = _fused_leaf_full(
            a_ptr,
            b_ptr,
            offs_m,
            offs_n,
            start + 7 * BLOCK_K,
            M,
            N,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            DOT,
        )
        n67 = _fused_bf16_add(v6, v7)
        n4567 = _fused_bf16_add(n45, n67)
        root = _fused_bf16_add(n0123, n4567)
        offsets = node * (M * N) + offs_m[:, None].to(tl.int64) * N + offs_n[None, :].to(tl.int64)
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(workspace_ptr + offsets, root, mask=mask)

    @triton.jit
    def _fused_group4_masked_kernel(
        a_ptr,
        b_ptr,
        workspace_ptr,
        group_leaf_nodes_ptr,
        leaf_starts_ptr,
        leaf_lengths_ptr,
        M,
        N: tl.constexpr,
        stride_am,
        stride_ak: tl.constexpr,
        stride_bk: tl.constexpr,
        stride_bn: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        DOT: tl.constexpr,
    ):
        group = tl.program_id(0)
        node = tl.load(group_leaf_nodes_ptr + group).to(tl.int64)
        pid_m = tl.program_id(1)
        pid_n = tl.program_id(2)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        leaf = group * 4
        v0 = _fused_leaf_masked(
            a_ptr,
            b_ptr,
            offs_m,
            offs_n,
            tl.load(leaf_starts_ptr + leaf),
            tl.load(leaf_lengths_ptr + leaf),
            M,
            N,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            DOT,
        )
        v1 = _fused_leaf_masked(
            a_ptr,
            b_ptr,
            offs_m,
            offs_n,
            tl.load(leaf_starts_ptr + leaf + 1),
            tl.load(leaf_lengths_ptr + leaf + 1),
            M,
            N,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            DOT,
        )
        n01 = _fused_bf16_add(v0, v1)
        v2 = _fused_leaf_masked(
            a_ptr,
            b_ptr,
            offs_m,
            offs_n,
            tl.load(leaf_starts_ptr + leaf + 2),
            tl.load(leaf_lengths_ptr + leaf + 2),
            M,
            N,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            DOT,
        )
        v3 = _fused_leaf_masked(
            a_ptr,
            b_ptr,
            offs_m,
            offs_n,
            tl.load(leaf_starts_ptr + leaf + 3),
            tl.load(leaf_lengths_ptr + leaf + 3),
            M,
            N,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            DOT,
        )
        n23 = _fused_bf16_add(v2, v3)
        root = _fused_bf16_add(n01, n23)
        offsets = node * (M * N) + offs_m[:, None].to(tl.int64) * N + offs_n[None, :].to(tl.int64)
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(workspace_ptr + offsets, root, mask=mask)

    @triton.jit
    def _fused_group8_masked_kernel(
        a_ptr,
        b_ptr,
        workspace_ptr,
        group_leaf_nodes_ptr,
        leaf_starts_ptr,
        leaf_lengths_ptr,
        M,
        N: tl.constexpr,
        stride_am,
        stride_ak: tl.constexpr,
        stride_bk: tl.constexpr,
        stride_bn: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        DOT: tl.constexpr,
    ):
        group = tl.program_id(0)
        node = tl.load(group_leaf_nodes_ptr + group).to(tl.int64)
        pid_m = tl.program_id(1)
        pid_n = tl.program_id(2)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        leaf = group * 8
        v0 = _fused_leaf_masked(
            a_ptr,
            b_ptr,
            offs_m,
            offs_n,
            tl.load(leaf_starts_ptr + leaf),
            tl.load(leaf_lengths_ptr + leaf),
            M,
            N,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            DOT,
        )
        v1 = _fused_leaf_masked(
            a_ptr,
            b_ptr,
            offs_m,
            offs_n,
            tl.load(leaf_starts_ptr + leaf + 1),
            tl.load(leaf_lengths_ptr + leaf + 1),
            M,
            N,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            DOT,
        )
        n01 = _fused_bf16_add(v0, v1)
        v2 = _fused_leaf_masked(
            a_ptr,
            b_ptr,
            offs_m,
            offs_n,
            tl.load(leaf_starts_ptr + leaf + 2),
            tl.load(leaf_lengths_ptr + leaf + 2),
            M,
            N,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            DOT,
        )
        v3 = _fused_leaf_masked(
            a_ptr,
            b_ptr,
            offs_m,
            offs_n,
            tl.load(leaf_starts_ptr + leaf + 3),
            tl.load(leaf_lengths_ptr + leaf + 3),
            M,
            N,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            DOT,
        )
        n23 = _fused_bf16_add(v2, v3)
        n0123 = _fused_bf16_add(n01, n23)
        v4 = _fused_leaf_masked(
            a_ptr,
            b_ptr,
            offs_m,
            offs_n,
            tl.load(leaf_starts_ptr + leaf + 4),
            tl.load(leaf_lengths_ptr + leaf + 4),
            M,
            N,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            DOT,
        )
        v5 = _fused_leaf_masked(
            a_ptr,
            b_ptr,
            offs_m,
            offs_n,
            tl.load(leaf_starts_ptr + leaf + 5),
            tl.load(leaf_lengths_ptr + leaf + 5),
            M,
            N,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            DOT,
        )
        n45 = _fused_bf16_add(v4, v5)
        v6 = _fused_leaf_masked(
            a_ptr,
            b_ptr,
            offs_m,
            offs_n,
            tl.load(leaf_starts_ptr + leaf + 6),
            tl.load(leaf_lengths_ptr + leaf + 6),
            M,
            N,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            DOT,
        )
        v7 = _fused_leaf_masked(
            a_ptr,
            b_ptr,
            offs_m,
            offs_n,
            tl.load(leaf_starts_ptr + leaf + 7),
            tl.load(leaf_lengths_ptr + leaf + 7),
            M,
            N,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            DOT,
        )
        n67 = _fused_bf16_add(v6, v7)
        n4567 = _fused_bf16_add(n45, n67)
        root = _fused_bf16_add(n0123, n4567)
        offsets = node * (M * N) + offs_m[:, None].to(tl.int64) * N + offs_n[None, :].to(tl.int64)
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(workspace_ptr + offsets, root, mask=mask)

    # The warp count may be tuned here: a thread adds all K terms of its output elements itself, in
    # ascending order, and the tree adds are elementwise, so warps only divide the output tile.
    _GROUP_KERNELS = {
        key: TunableKernel(kernel, outputs=(2,), core=True, tune_warps=True)
        for key, kernel in {
            (True, 4): _fused_group4_full_kernel,
            (True, 8): _fused_group8_full_kernel,
            (False, 4): _fused_group4_masked_kernel,
            (False, 8): _fused_group8_masked_kernel,
        }.items()
    }
else:
    _GROUP_KERNELS = {}


def _fused_tree_gemm_impl(
    a: torch.Tensor,
    b: torch.Tensor,
    k_plan,
    config: _FusedConfig,
) -> torch.Tensor:
    m_size, _ = a.shape
    n_size = b.size(1)
    n_leaves = len(k_plan.host.leaf_nodes)
    n_groups = n_leaves // config.group
    group_plan = _device_tree_plan(n_groups * _LEAF_K, a.device)
    max_elements = min(
        _MAX_TREE_WORKSPACE_ELEMENTS // group_plan.host.node_count,
        65535 * _REDUCTION_BLOCK,
    )
    if m_size * n_size > max_elements:
        if n_size > max_elements:
            # A single row does not fit. Split columns because each output
            # column's K-tree is independent; reuse the B chunk across rows.
            cols_per_chunk = max(1, max_elements)
            col_chunks = []
            for col_start in range(0, n_size, cols_per_chunk):
                col_stop = min(n_size, col_start + cols_per_chunk)
                b_chunk = b[:, col_start:col_stop].contiguous()
                row_chunks = [
                    _fused_tree_gemm_impl(
                        a[row : row + 1].contiguous(),
                        b_chunk,
                        k_plan,
                        config,
                    )
                    for row in range(m_size)
                ]
                col_chunks.append(torch.cat(row_chunks, dim=0))
            return torch.cat(col_chunks, dim=1)
        rows_per_chunk = max(1, max_elements // n_size)
        chunks = [
            _fused_tree_gemm_impl(
                a[start : start + rows_per_chunk].contiguous(),
                b,
                k_plan,
                config,
            )
            for start in range(0, m_size, rows_per_chunk)
        ]
        return torch.cat(chunks, dim=0)

    result = torch.empty((m_size, n_size), dtype=torch.bfloat16, device=a.device)
    workspace = torch.empty(
        (group_plan.host.node_count, m_size, n_size),
        dtype=torch.bfloat16,
        device=a.device,
    )
    grid = (
        n_groups,
        triton.cdiv(m_size, config.block_m),
        triton.cdiv(n_size, config.block_n),
    )
    launch = dict(
        M=m_size,
        N=n_size,
        stride_am=a.stride(0),
        stride_ak=a.stride(1),
        stride_bk=b.stride(0),
        stride_bn=b.stride(1),
        BLOCK_M=config.block_m,
        BLOCK_N=config.block_n,
        BLOCK_K=_LEAF_K,
        DOT=config.use_dot,
        num_warps=config.num_warps,
    )
    if config.full_leaf:
        _GROUP_KERNELS[(True, config.group)][grid](a, b, workspace, group_plan.leaf_nodes, **launch)
    else:
        _GROUP_KERNELS[(False, config.group)][grid](
            a,
            b,
            workspace,
            group_plan.leaf_nodes,
            k_plan.leaf_starts,
            k_plan.leaf_lengths,
            **launch,
        )

    levels = group_plan.host.reduction_levels
    for level_index, (operations, (lower, upper, _output)) in enumerate(
        zip(levels, group_plan.reduction_levels, strict=True)
    ):
        if level_index == len(levels) - 1:
            _det_gemm_tree_reduce_to_output_kernel[
                (triton.cdiv(m_size * n_size, _REDUCTION_BLOCK),)
            ](
                workspace,
                result,
                lower,
                upper,
                M=m_size,
                N=n_size,
                BLOCK=_REDUCTION_BLOCK,
            )
        else:
            _det_gemm_tree_reduce_kernel[
                (
                    triton.cdiv(m_size * n_size, _REDUCTION_BLOCK),
                    len(operations),
                )
            ](
                workspace,
                lower,
                upper,
                _output,
                M=m_size,
                N=n_size,
                BLOCK=_REDUCTION_BLOCK,
            )
    return result


def _fused_plan(
    a: torch.Tensor,
    b: torch.Tensor,
    use_dot: bool | None,
) -> tuple[object, _FusedConfig] | None:
    if not _TRITON_AVAILABLE:
        return None
    if torch.version.hip is not None:
        return None
    if a.dim() != 2 or b.dim() != 2:
        return None
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        return None
    if a.device.type != "cuda" or b.device.type != "cuda" or a.device != b.device:
        return None
    if not b.is_contiguous():
        return None
    m_size, k_size = a.shape
    n_size = b.size(1)
    if m_size <= 0 or k_size <= 0 or n_size <= 0:
        return None
    if b.size(0) != k_size:
        return None

    # Validate an explicit dot request before the leaf-count early return so
    # unsupported devices fail consistently for every K.
    dot = _dot_allowed(a.device, use_dot)
    k_plan = _device_tree_plan(k_size, a.device)
    n_leaves = len(k_plan.host.leaf_nodes)
    if n_leaves < 8 or n_leaves & (n_leaves - 1):
        return None
    if use_dot is None and not dot:
        # Other CUDA architectures keep the established schedule until their
        # FP32 dot lowering has been validated against the scalar leaf.
        return None
    config = _fused_config(
        m_size,
        n_size,
        n_leaves,
        dot,
        all(length == _LEAF_K for length in k_plan.host.leaf_lengths),
    )
    if config is None:
        return None
    if triton.cdiv(m_size, config.block_m) > 65535:
        return None
    if triton.cdiv(n_size, config.block_n) > 65535:
        return None
    return k_plan, config


def fused_tree_gemm_eligible(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    use_dot: bool | None = None,
) -> bool:
    """Whether the fused schedule would run for this call."""

    return _fused_plan(a, b, use_dot) is not None


def fused_tree_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    use_dot: bool | None = None,
) -> torch.Tensor | None:
    """Return the fused schedule result, or None when it is not eligible."""

    plan = _fused_plan(a, b, use_dot)
    if plan is None:
        return None
    k_plan, config = plan
    # A may be a transposed view, which these leaves read much more slowly than a copy.
    return _fused_tree_gemm_impl(a.contiguous(), b, k_plan, config)
