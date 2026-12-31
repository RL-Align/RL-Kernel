# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Batch- and TP-invariant deterministic GEMM, Triton path.

BF16 outputs use the same arithmetic graph as the native deterministic kernel:
each canonical K-tree leaf contains at most 32 values, accumulates in FP32, and
rounds to BF16.  Separate Triton kernels then evaluate the canonical midpoint
tree with BF16 nodes.  The strict ROCm leaf keeps the native gfx942 scalar FMA
order so both implementations have zero mismatch; a future MFMA leaf requires
a separately versioned arithmetic contract because its internal accumulation
does not match the scalar reference at every BF16 rounding boundary.

Autotuning and split-K are intentionally disabled.  FP32-output calls preserve
the earlier fixed-order, no-split-K contract and do not use BF16 tree nodes.
Two FP32 paths are explicit choices of their callers: fixed 128-term chunks of K
(``_triton_chunked_gemm_fp32``) and the canonical tree with FP32 nodes
(``_triton_tree_gemm(..., output_dtype=torch.float32)``, CUDA only).
"""

from __future__ import annotations

import functools
import threading
from dataclasses import dataclass

import torch

from rl_engine.backends.shared.triton.autotuning import TunableKernel, pin_autotune

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    _TRITON_AVAILABLE = False

from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.utils.logger import logger

# Pinned. NOT autotuned (autotune picks per-shape configs -> breaks invariance).
_BLOCK_M, _BLOCK_N, _BLOCK_K = 64, 64, 32
_FP32_CHUNK_K = 128
# Keep the intermediate tree workspace bounded.  A VLLM warmup can present a
# very large flattened token dimension; allocating ``node_count * M * N`` in
# one shot would otherwise create a multi-terabyte virtual tensor on ROCm.
# Chunking over M preserves the exact K-tree and BF16 rounding contract.
_MAX_TREE_WORKSPACE_ELEMENTS = 128 * 1024 * 1024
_TREE_PLANS: dict[tuple[int, int], "_DeviceTreePlan"] = {}
_TREE_PLAN_LOCK = threading.Lock()
_ROCM_TUNE_DECODE_LEAF = True
_ROCM_FUSE_LEAF_REDUCTION = True


@dataclass(frozen=True)
class _TreeLeafConfig:
    block_m: int
    block_n: int
    num_warps: int
    n_fastest: bool


_DEFAULT_TREE_LEAF_CONFIG = _TreeLeafConfig(_BLOCK_M, _BLOCK_N, 4, False)

# Offline-swept on ROCm gfx942 with Triton 3.7. These entries deliberately
# cover only the Qwen3-8B TP1 logical shapes and stride modes used by the FFN.
# Other architectures and shapes retain the established 64x64 specialization.
_GFX942_QWEN_FORWARD_LEAF_CONFIGS = {
    1: _TreeLeafConfig(1, 128, 1, True),
    8: _TreeLeafConfig(8, 128, 2, True),
    32: _TreeLeafConfig(32, 128, 4, True),
}
_GFX942_QWEN_WGRAD_LEAF_CONFIGS = {
    1: _TreeLeafConfig(128, 64, 2, True),
    8: _TreeLeafConfig(128, 64, 2, True),
    32: _TreeLeafConfig(64, 64, 2, True),
}
_QWEN_FORWARD_GEMM_SHAPES = {(4096, 12288), (12288, 4096)}
_QWEN_WGRAD_OUTPUT_SHAPES = {(4096, 12288), (12288, 4096)}

# Qwen3-8B TP2 local shards. TP4/8 candidates improved isolated leaves but did
# not clear the distributed end-to-end promotion threshold, so they deliberately
# retain the fallback. These entries were swept independently from the TP1 table
# because smaller local N/K changes both grid occupancy and the
# point where tree-reduction launch cost dominates leaf time. Keep the key
# exact: nearby shapes and non-target token counts retain the established
# fallback instead of inheriting a configuration from a different TP graph.
_GFX942_QWEN_TP_SHARD_FORWARD_LEAF_CONFIGS = {
    (16, 4096, 6144): _TreeLeafConfig(8, 64, 1, True),
    (16, 6144, 4096): _TreeLeafConfig(8, 64, 1, True),
    (32, 4096, 6144): _TreeLeafConfig(32, 128, 4, True),
    (32, 6144, 4096): _TreeLeafConfig(32, 128, 4, True),
}
_GFX942_QWEN_TP_SHARD_WGRAD_LEAF_CONFIGS = {
    (4096, 32, 6144): _TreeLeafConfig(128, 64, 2, True),
    (6144, 32, 4096): _TreeLeafConfig(128, 64, 2, True),
}

_GFX942_QWEN_TP4_DECODE_SHAPES = {
    (4096, 1536),  # QKV projection
    (1024, 4096),  # attention output projection
    (4096, 6144),  # gate/up projection
    (3072, 4096),  # down projection
    (4096, 37984),  # vocabulary-parallel LM head
}


def _gfx942_qwen_tp4_decode_leaf_config(
    m_size: int,
    k_size: int,
    n_size: int,
) -> _TreeLeafConfig | None:
    """Return the gfx942 small-batch schedule for exact Qwen3-8B TP4 shapes."""

    if not 1 <= m_size <= 32 or (k_size, n_size) not in _GFX942_QWEN_TP4_DECODE_SHAPES:
        return None
    block_m = 1 << (m_size - 1).bit_length()
    block_n = 64 if m_size == 1 or (k_size, n_size) == (3072, 4096) else 128
    num_warps = 1 if block_m <= 2 else 2 if block_m <= 8 else 4
    return _TreeLeafConfig(block_m, block_n, num_warps, True)


def _gfx942_qwen_tree_leaf_config(
    m_size: int,
    k_size: int,
    n_size: int,
    *,
    transpose_output: bool,
    preserve_a_strides: bool,
) -> _TreeLeafConfig:
    logical_shape = (m_size, k_size, n_size)
    if (
        not transpose_output
        and not preserve_a_strides
        and (k_size, n_size) in _QWEN_FORWARD_GEMM_SHAPES
    ):
        return _GFX942_QWEN_FORWARD_LEAF_CONFIGS.get(
            m_size,
            _DEFAULT_TREE_LEAF_CONFIG,
        )
    if not transpose_output and not preserve_a_strides:
        return _GFX942_QWEN_TP_SHARD_FORWARD_LEAF_CONFIGS.get(
            logical_shape,
            _DEFAULT_TREE_LEAF_CONFIG,
        )
    if transpose_output and preserve_a_strides and (m_size, n_size) in _QWEN_WGRAD_OUTPUT_SHAPES:
        return _GFX942_QWEN_WGRAD_LEAF_CONFIGS.get(
            k_size,
            _DEFAULT_TREE_LEAF_CONFIG,
        )
    if transpose_output and preserve_a_strides:
        return _GFX942_QWEN_TP_SHARD_WGRAD_LEAF_CONFIGS.get(
            logical_shape,
            _DEFAULT_TREE_LEAF_CONFIG,
        )
    return _DEFAULT_TREE_LEAF_CONFIG


@functools.lru_cache(maxsize=None)
def _device_arch(device_index: int) -> str:
    if getattr(torch.version, "hip", None) is None:
        return ""
    properties = torch.cuda.get_device_properties(device_index)
    return str(getattr(properties, "gcnArchName", "")).partition(":")[0]


@functools.lru_cache(maxsize=None)
def _tree_leaf_config(
    device: torch.device,
    m_size: int,
    k_size: int,
    n_size: int,
    *,
    transpose_output: bool,
    preserve_a_strides: bool,
) -> _TreeLeafConfig:
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    if _device_arch(device_index) != "gfx942":
        return _DEFAULT_TREE_LEAF_CONFIG
    return _gfx942_qwen_tree_leaf_config(
        m_size,
        k_size,
        n_size,
        transpose_output=transpose_output,
        preserve_a_strides=preserve_a_strides,
    )


@dataclass(frozen=True)
class _TreePlan:
    leaf_starts: tuple[int, ...]
    leaf_lengths: tuple[int, ...]
    leaf_nodes: tuple[int, ...]
    reduction_levels: tuple[tuple[tuple[int, int, int], ...], ...]
    root: int
    node_count: int


@dataclass(frozen=True)
class _DeviceTreePlan:
    host: _TreePlan
    leaf_starts: torch.Tensor
    leaf_lengths: torch.Tensor
    leaf_nodes: torch.Tensor
    reduction_levels: tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...]
    rocm_fused_reduction_pairs: tuple[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], ...
    ]
    rocm_leaf_reduction: (
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]
        | None
    )
    rocm_fused_reduction_pairs_after_leaf: tuple[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], ...
    ]


def _build_tree_plan(k_size: int) -> _TreePlan:
    if k_size <= 0:
        raise ValueError(f"deterministic GEMM K must be positive, got {k_size}")

    leaf_starts: list[int] = []
    leaf_lengths: list[int] = []
    leaf_nodes: list[int] = []
    reductions_by_height: dict[int, list[tuple[int, int, int]]] = {}
    next_node = 0

    def visit(begin: int, end: int) -> tuple[int, int]:
        nonlocal next_node
        if end - begin <= _BLOCK_K:
            node = next_node
            next_node += 1
            leaf_starts.append(begin)
            leaf_lengths.append(end - begin)
            leaf_nodes.append(node)
            return node, 0

        midpoint = begin + (end - begin) // 2
        lower, lower_height = visit(begin, midpoint)
        upper, upper_height = visit(midpoint, end)
        node = next_node
        next_node += 1
        height = max(lower_height, upper_height) + 1
        reductions_by_height.setdefault(height, []).append((lower, upper, node))
        return node, height

    root, max_height = visit(0, k_size)
    reduction_levels = tuple(
        tuple(reductions_by_height.get(height, ())) for height in range(1, max_height + 1)
    )
    return _TreePlan(
        leaf_starts=tuple(leaf_starts),
        leaf_lengths=tuple(leaf_lengths),
        leaf_nodes=tuple(leaf_nodes),
        reduction_levels=reduction_levels,
        root=root,
        node_count=next_node,
    )


def _device_tree_plan(k_size: int, device: torch.device) -> _DeviceTreePlan:
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    key = (device_index, k_size)
    with _TREE_PLAN_LOCK:
        cached = _TREE_PLANS.get(key)
        if cached is not None:
            return cached

        host = _build_tree_plan(k_size)

        def indices(values: tuple[int, ...]) -> torch.Tensor:
            return torch.tensor(values, dtype=torch.int32, device=device)

        levels = []
        for operations in host.reduction_levels:
            lower_nodes, upper_nodes, output_nodes = zip(*operations, strict=True)
            levels.append((indices(lower_nodes), indices(upper_nodes), indices(output_nodes)))
        fused_pairs = []
        leaf_reduction = None
        fused_pairs_after_leaf = []
        # Two-level fusion requires every parent to have children in the
        # preceding level. Ragged midpoint trees (e.g. K=131) mix leaf and
        # internal children; keep the existing level-by-level GPU reduction.
        balanced_tree = len(host.leaf_nodes) == 1 << len(host.reduction_levels)
        # CUDA uses the pairs for one-row FP32 trees only.
        if balanced_tree and (_device_arch(device_index) == "gfx942" or torch.version.hip is None):

            def build_fused_pairs(start_level: int):
                result = []
                for level_index in range(start_level, len(host.reduction_levels) - 1, 2):
                    first = {
                        output: (lower, upper)
                        for lower, upper, output in host.reduction_levels[level_index]
                    }
                    grandchildren = []
                    outputs = []
                    for lower, upper, output in host.reduction_levels[level_index + 1]:
                        grandchildren.append((*first[lower], *first[upper]))
                        outputs.append(output)
                    node0, node1, node2, node3 = zip(*grandchildren, strict=True)
                    result.append(
                        (
                            indices(node0),
                            indices(node1),
                            indices(node2),
                            indices(node3),
                            indices(tuple(outputs)),
                        )
                    )
                return result

            fused_pairs = build_fused_pairs(0)
            fused_pairs_after_leaf = build_fused_pairs(1)
            if host.reduction_levels:
                first_level = host.reduction_levels[0]
                paired_nodes = {node for op in first_level for node in op[:2]}
                if paired_nodes == set(host.leaf_nodes):
                    leaf_metadata = {
                        node: (start, length)
                        for start, length, node in zip(
                            host.leaf_starts,
                            host.leaf_lengths,
                            host.leaf_nodes,
                            strict=True,
                        )
                    }
                    lower_starts, lower_lengths = [], []
                    upper_starts, upper_lengths, outputs = [], [], []
                    for lower, upper, output in first_level:
                        lower_start, lower_length = leaf_metadata[lower]
                        upper_start, upper_length = leaf_metadata[upper]
                        lower_starts.append(lower_start)
                        lower_lengths.append(lower_length)
                        upper_starts.append(upper_start)
                        upper_lengths.append(upper_length)
                        outputs.append(output)
                    leaf_reduction = (
                        indices(tuple(lower_starts)),
                        indices(tuple(lower_lengths)),
                        indices(tuple(upper_starts)),
                        indices(tuple(upper_lengths)),
                        indices(tuple(outputs)),
                    )
        result = _DeviceTreePlan(
            host=host,
            leaf_starts=indices(host.leaf_starts),
            leaf_lengths=indices(host.leaf_lengths),
            leaf_nodes=indices(host.leaf_nodes),
            reduction_levels=tuple(levels),
            rocm_fused_reduction_pairs=tuple(fused_pairs),
            rocm_leaf_reduction=leaf_reduction,
            rocm_fused_reduction_pairs_after_leaf=tuple(fused_pairs_after_leaf),
        )
        _TREE_PLANS[key] = result
        return result


if _TRITON_AVAILABLE:

    @triton.jit(do_not_specialize=["M", "K"])
    def _det_gemm_tree_leaf_kernel(
        a_ptr,
        b_ptr,
        workspace_ptr,
        leaf_starts_ptr,
        leaf_lengths_ptr,
        leaf_nodes_ptr,
        M,
        N: tl.constexpr,
        K,  # the token count in the weight gradient: a constexpr would recompile for each one
        stride_am: tl.constexpr,
        stride_ak: tl.constexpr,
        stride_bk: tl.constexpr,
        stride_bn: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        N_FASTEST: tl.constexpr,
        LEAF_LOOP_BOUND: tl.constexpr = _BLOCK_K,
    ):
        if N_FASTEST:
            pid_n = tl.program_id(0)
            pid_m = tl.program_id(1)
            leaf = tl.program_id(2)
        else:
            leaf = tl.program_id(0)
            pid_m = tl.program_id(1)
            pid_n = tl.program_id(2)
        # Qwen prefill workspaces can exceed 2**31 elements.  ROCm Triton
        # otherwise keeps the index expression in i32 and wraps addresses,
        # causing GPU memory faults for large M*N trees.  The row and column
        # indices are int64 for the same reason: ``offs_m * stride_am`` passes
        # 2**31 once M * stride_am does.  Only addresses change, not values.
        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        leaf_start = tl.load(leaf_starts_ptr + leaf).to(tl.int64)
        leaf_length = tl.load(leaf_lengths_ptr + leaf).to(tl.int64)
        leaf_node = tl.load(leaf_nodes_ptr + leaf).to(tl.int64)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        # Keep the leaf's ascending scalar FMA order identical to the native
        # gfx942 correctness kernel.  A tl.dot/MFMA leaf is topology-stable but
        # differs from the scalar reference at rare BF16 rounding boundaries.
        # LEAF_LOOP_BOUND trims the masked tail when no leaf is BLOCK_K long.
        for offset in tl.static_range(0, LEAF_LOOP_BOUND):
            k_offset = leaf_start + offset
            active = offset < leaf_length
            a = tl.load(
                a_ptr + offs_m * stride_am + k_offset * stride_ak,
                mask=(offs_m < M) & active,
                other=0.0,
            ).to(tl.float32)
            b = tl.load(
                b_ptr + k_offset * stride_bk + offs_n * stride_bn,
                mask=(offs_n < N) & active,
                other=0.0,
            ).to(tl.float32)
            acc += a[:, None] * b[None, :]
        output_offsets = leaf_node * M * N + offs_m[:, None] * N + offs_n[None, :]
        output_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(
            workspace_ptr + output_offsets,
            acc.to(workspace_ptr.dtype.element_ty),
            mask=output_mask,
        )

    # Preserve the WS1 manifest's historical kernel symbol while retaining the
    # more descriptive implementation name used by the optimized tree path.
    _det_gemm_kernel = _det_gemm_tree_leaf_kernel

    @triton.jit
    def _mul_rn_f32(x, y):
        # ptxas 12.9 and 13.0 fuse a packed FP32 multiply and add (mul.rn.f32x2, add.rn.f32x2)
        # on SM100 even with fusion off. A scalar PTX multiply is never packed.
        return tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;", "=f,f,f", [x, y], dtype=tl.float32, is_pure=True, pack=1
        )

    @triton.jit(do_not_specialize=["M"])
    def _det_gemm_tree_leaf_reduce_rocm_kernel(
        a_ptr,
        b_ptr,
        workspace_ptr,
        output_ptr,
        lower_starts_ptr,
        lower_lengths_ptr,
        upper_starts_ptr,
        upper_lengths_ptr,
        output_nodes_ptr,
        M,
        N: tl.constexpr,
        stride_am: tl.constexpr,
        stride_ak: tl.constexpr,
        stride_bk: tl.constexpr,
        stride_bn: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        N_FASTEST: tl.constexpr,
        WRITE_OUTPUT: tl.constexpr,
        LEAF_LOOP_BOUND: tl.constexpr = _BLOCK_K,
        SCALAR_PRODUCTS: tl.constexpr = False,  # NVIDIA only: inline PTX
    ):
        if N_FASTEST:
            pid_n = tl.program_id(0)
            pid_m = tl.program_id(1)
            pair = tl.program_id(2)
        else:
            pair = tl.program_id(0)
            pid_m = tl.program_id(1)
            pid_n = tl.program_id(2)
        # int64 indices, as in _det_gemm_tree_leaf_kernel: addresses only.
        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        lower_start = tl.load(lower_starts_ptr + pair).to(tl.int64)
        lower_length = tl.load(lower_lengths_ptr + pair).to(tl.int64)
        upper_start = tl.load(upper_starts_ptr + pair).to(tl.int64)
        upper_length = tl.load(upper_lengths_ptr + pair).to(tl.int64)

        lower_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for offset in tl.static_range(0, LEAF_LOOP_BOUND):
            k_offset = lower_start + offset
            active = offset < lower_length
            a = tl.load(
                a_ptr + offs_m * stride_am + k_offset * stride_ak,
                mask=(offs_m < M) & active,
                other=0.0,
            ).to(tl.float32)
            b = tl.load(
                b_ptr + k_offset * stride_bk + offs_n * stride_bn,
                mask=(offs_n < N) & active,
                other=0.0,
            ).to(tl.float32)
            if SCALAR_PRODUCTS:
                lower_acc += _mul_rn_f32(a[:, None], b[None, :])
            else:
                lower_acc += a[:, None] * b[None, :]
        # This conversion is the original lower-leaf workspace store boundary.
        lower = lower_acc.to(workspace_ptr.dtype.element_ty)

        upper_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for offset in tl.static_range(0, LEAF_LOOP_BOUND):
            k_offset = upper_start + offset
            active = offset < upper_length
            a = tl.load(
                a_ptr + offs_m * stride_am + k_offset * stride_ak,
                mask=(offs_m < M) & active,
                other=0.0,
            ).to(tl.float32)
            b = tl.load(
                b_ptr + k_offset * stride_bk + offs_n * stride_bn,
                mask=(offs_n < N) & active,
                other=0.0,
            ).to(tl.float32)
            if SCALAR_PRODUCTS:
                upper_acc += _mul_rn_f32(a[:, None], b[None, :])
            else:
                upper_acc += a[:, None] * b[None, :]
        # Match both leaf BF16 stores followed by the original first-level FP32
        # add and BF16 store. Only the intermediate global-memory trip is gone.
        result = lower.to(tl.float32) + upper_acc.to(workspace_ptr.dtype.element_ty).to(tl.float32)
        output_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        offsets = offs_m[:, None] * N + offs_n[None, :]
        if WRITE_OUTPUT:
            tl.store(
                output_ptr + offsets,
                result.to(output_ptr.dtype.element_ty),
                mask=output_mask,
            )
        else:
            output_node = tl.load(output_nodes_ptr + pair).to(tl.int64)
            tl.store(
                workspace_ptr + output_node * M * N + offsets,
                result.to(workspace_ptr.dtype.element_ty),
                mask=output_mask,
            )

    @triton.jit(do_not_specialize=["M"])
    def _det_gemm_tree_reduce_kernel(
        workspace_ptr,
        lower_nodes_ptr,
        upper_nodes_ptr,
        output_nodes_ptr,
        M,
        N: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        # Blocks on X: CUDA stops at 65,535 on Y, which M * N / BLOCK can pass.
        block = tl.program_id(0)
        operation = tl.program_id(1)
        offsets = (block * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
        elements = tl.cast(M, tl.int64) * N  # int64: M * N may pass 2**31
        mask = offsets < elements
        lower_node = tl.load(lower_nodes_ptr + operation).to(tl.int64)
        upper_node = tl.load(upper_nodes_ptr + operation).to(tl.int64)
        output_node = tl.load(output_nodes_ptr + operation).to(tl.int64)
        lower = tl.load(
            workspace_ptr + lower_node * elements + offsets,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        upper = tl.load(
            workspace_ptr + upper_node * elements + offsets,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        result = lower + upper
        tl.store(
            workspace_ptr + output_node * elements + offsets,
            result.to(workspace_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _det_gemm_tree_reduce_to_output_rocm_kernel(
        workspace_ptr,
        output_ptr,
        lower_nodes_ptr,
        upper_nodes_ptr,
        # M is runtime-sized so decode batch changes reuse one compiled
        # reduction kernel instead of triggering a Triton JIT per batch size.
        # The reduction order and BF16 store boundary are unchanged.
        M,
        N: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offsets = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
        elements = tl.cast(M, tl.int64) * N  # int64: M * N may pass 2**31
        mask = offsets < elements
        lower_node = tl.load(lower_nodes_ptr).to(tl.int64)
        upper_node = tl.load(upper_nodes_ptr).to(tl.int64)
        lower = tl.load(
            workspace_ptr + lower_node * elements + offsets,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        upper = tl.load(
            workspace_ptr + upper_node * elements + offsets,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        result = lower + upper
        # Preserve the canonical root's FP32 add and BF16 store boundary; only
        # its destination changes, avoiding a device-to-device copy launch.
        tl.store(
            output_ptr + offsets,
            result.to(output_ptr.dtype.element_ty),
            mask=mask,
        )

    # The body has no ROCm-specific operations; the generic name is used by the
    # canonical tree tests and by the CUDA fused-leaf schedule.
    _det_gemm_tree_reduce_to_output_kernel = _det_gemm_tree_reduce_to_output_rocm_kernel

    @triton.jit
    def _det_gemm_tree_reduce_two_levels_rocm_kernel(
        workspace_ptr,
        output_ptr,
        node0_ptr,
        node1_ptr,
        node2_ptr,
        node3_ptr,
        output_nodes_ptr,
        M,
        N: tl.constexpr,
        BLOCK: tl.constexpr,
        WRITE_OUTPUT: tl.constexpr,
    ):
        # Blocks on X: CUDA stops at 65,535 on Y, which M * N / BLOCK can pass.
        block = tl.program_id(0)
        operation = tl.program_id(1)
        offsets = (block * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
        elements = tl.cast(M, tl.int64) * N  # int64: M * N may pass 2**31
        mask = offsets < elements
        node0 = tl.load(node0_ptr + operation).to(tl.int64)
        node1 = tl.load(node1_ptr + operation).to(tl.int64)
        node2 = tl.load(node2_ptr + operation).to(tl.int64)
        node3 = tl.load(node3_ptr + operation).to(tl.int64)
        value0 = tl.load(workspace_ptr + node0 * elements + offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        value1 = tl.load(workspace_ptr + node1 * elements + offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        value2 = tl.load(workspace_ptr + node2 * elements + offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        value3 = tl.load(workspace_ptr + node3 * elements + offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        # Match the two original kernel boundaries exactly: each first-level
        # FP32 add is rounded to BF16 before the second-level FP32 add.
        lower = (value0 + value1).to(workspace_ptr.dtype.element_ty).to(tl.float32)
        upper = (value2 + value3).to(workspace_ptr.dtype.element_ty).to(tl.float32)
        result = lower + upper
        if WRITE_OUTPUT:
            tl.store(
                output_ptr + offsets,
                result.to(output_ptr.dtype.element_ty),
                mask=mask,
            )
        else:
            output_node = tl.load(output_nodes_ptr + operation).to(tl.int64)
            tl.store(
                workspace_ptr + output_node * elements + offsets,
                result.to(workspace_ptr.dtype.element_ty),
                mask=mask,
            )

    @triton.jit
    def _copy_tree_root_kernel(
        workspace_ptr,
        output_ptr,
        root,
        elements,
        BLOCK: tl.constexpr,
    ):
        offsets = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
        mask = offsets < elements
        # int64: root * elements passes 2**31 for large trees.
        values = tl.load(workspace_ptr + tl.cast(root, tl.int64) * elements + offsets, mask=mask)
        tl.store(output_ptr + offsets, values, mask=mask)

    @triton.jit
    def _copy_tree_root_transposed_kernel(
        workspace_ptr,
        output_ptr,
        root,
        M: tl.constexpr,
        N: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        offsets_m = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offsets_n = (tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        elements = M * N
        mask = (offsets_m[:, None] < M) & (offsets_n[None, :] < N)
        values = tl.load(
            workspace_ptr
            + tl.cast(root, tl.int64) * elements
            + offsets_m[:, None] * N
            + offsets_n[None, :],
            mask=mask,
        )
        # Store the already-rounded BF16 root directly in [N, M] layout.
        # This is a pure address permutation: the canonical GEMM leaves, tree,
        # operand order, and every rounding boundary remain unchanged.
        tl.store(
            output_ptr + offsets_n[:, None] * M + offsets_m[None, :],
            tl.trans(values),
            mask=tl.trans(mask),
        )

    @triton.jit
    def _canonical_key_order_kernel(
        keys_ptr,
        flags_ptr,
        ROWS,
        stride_row,
        stride_col,
        COLUMNS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Write one flag per block for strictly ordered keys without padding."""

        # int64: a view keeps its strides, and rows * stride_row may pass 2**31.
        rows = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
        stride_col = tl.cast(stride_col, tl.int64)
        first = tl.load(keys_ptr + rows * stride_row, mask=rows < ROWS, other=-1)
        greater = tl.full((BLOCK,), False, tl.int1)
        equal = tl.full((BLOCK,), True, tl.int1)
        for column in tl.static_range(COLUMNS):
            current = tl.load(
                keys_ptr + rows * stride_row + column * stride_col,
                mask=rows < ROWS,
                other=0,
            )
            previous = tl.load(
                keys_ptr + (rows - 1) * stride_row + column * stride_col,
                mask=(rows > 0) & (rows < ROWS),
                other=0,
            )
            greater = greater | (equal & (current > previous))
            equal = equal & (current == previous)
        valid = (rows >= ROWS) | ((first >= 0) & ((rows == 0) | greater))
        tl.store(flags_ptr + tl.program_id(0), tl.min(valid.to(tl.int32), axis=0))

    @triton.jit
    def _det_gemm_fp32_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        bias_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        PROMOTE_INPUTS: tl.constexpr,
        HAS_BIAS: tl.constexpr = False,
        CHUNK_K: tl.constexpr = 0,
        EVEN_K: tl.constexpr = False,
        EVEN_N: tl.constexpr = False,
        WIDE_TILE: tl.constexpr = False,
    ):
        # One program = one output tile, walks the whole K in fixed order.
        # No split-K -> K-accumulation order independent of M -> batch-invariant.
        # CHUNK_K > 0: one program = one tile of one fixed-width K chunk, summed as two
        # halves; the output is [chunk, M, N]. HAS_BIAS adds a column bias before the store.
        # EVEN_K / EVEN_N drop the load masks; the caller proves the tiles divide K / N.
        # WIDE_TILE: the offsets inside one tile do not fit in i32 (_tile_offsets_exceed_int32).
        pid_m, pid_n = tl.program_id(0), tl.program_id(1)
        chunk = tl.program_id(2) if CHUNK_K else 0
        tile_m, tile_n, tile_k = tl.arange(0, BLOCK_M), tl.arange(0, BLOCK_N), tl.arange(0, BLOCK_K)
        offs_m = pid_m * BLOCK_M + tile_m
        offs_n = pid_n * BLOCK_N + tile_n
        offs_k = chunk * CHUNK_K + tile_k
        # int64 tile origins: in i32, offs_m * stride_am wraps once M * stride_am passes
        # 2**31 (e.g. the lm_head input gradient, stride 129280, at M > 16611). Inside a
        # tile i32 needs fewer instructions for each K step; the launchers check that it is
        # wide enough and set WIDE_TILE otherwise. Adding the origin last gives a K loop that
        # is up to 1 % faster than adding it first.
        # Only addresses change, not the values or their order.
        if WIDE_TILE:
            stride_am, stride_ak = tl.cast(stride_am, tl.int64), tl.cast(stride_ak, tl.int64)
            stride_bk, stride_bn = tl.cast(stride_bk, tl.int64), tl.cast(stride_bn, tl.int64)
        first_m = tl.cast(pid_m * BLOCK_M, tl.int64)
        first_n = tl.cast(pid_n * BLOCK_N, tl.int64)
        first_k = tl.cast(chunk * CHUNK_K, tl.int64)
        a_ptrs = a_ptr + (tile_m[:, None] * stride_am + tile_k[None, :] * stride_ak)
        a_ptrs = a_ptrs + (first_m * stride_am + first_k * stride_ak)
        b_ptrs = b_ptr + (tile_k[:, None] * stride_bk + tile_n[None, :] * stride_bn)
        b_ptrs = b_ptrs + (first_k * stride_bk + first_n * stride_bn)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        second_half = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, tl.cdiv(CHUNK_K if CHUNK_K else K, BLOCK_K)):
            k_rem = K - k * BLOCK_K
            a_mask = offs_m[:, None] < M
            b_mask = tl.full((BLOCK_K, BLOCK_N), True, tl.int1)
            if not EVEN_K:
                a_mask = a_mask & (offs_k[None, :] < k_rem)
                b_mask = b_mask & (offs_k[:, None] < k_rem)
            if not EVEN_N:
                b_mask = b_mask & (offs_n[None, :] < N)
            a = tl.load(a_ptrs, mask=a_mask, other=0.0)
            b = tl.load(b_ptrs, mask=b_mask, other=0.0)
            if PROMOTE_INPUTS:
                a = a.to(tl.float32)
                b = b.to(tl.float32)
            # Outside the branch, so that a chunk adds each tile's own sum to its half. Without
            # chunks the compiler accumulates into ``acc`` directly.
            dot = tl.dot(a, b, allow_tf32=False)
            if CHUNK_K != 0 and k >= tl.cdiv(CHUNK_K, 2 * BLOCK_K):
                second_half += dot
            else:
                acc += dot
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk
        if CHUNK_K:
            acc += second_half
        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
            acc = acc + bias[None, :]
        c = acc.to(c_ptr.dtype.element_ty)
        c_ptrs = (
            c_ptr
            + tl.cast(chunk, tl.int64) * M * stride_cm
            + offs_m.to(tl.int64)[:, None] * stride_cm
            + offs_n.to(tl.int64)[None, :] * stride_cn
        )
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptrs, c, mask=mask)

    @triton.jit
    def _det_gemm_fp32_chunk_merge_kernel(
        partial_ptr,
        output_ptr,
        ELEMENTS,
        CHUNKS: tl.constexpr,
        PADDED_CHUNKS: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Sum [chunk, element] partials with a fixed padded reduction width."""

        offsets = tl.program_id(0) * BLOCK_C + tl.arange(0, BLOCK_C)
        chunks = tl.arange(0, PADDED_CHUNKS)
        values = tl.load(
            partial_ptr + chunks[:, None] * ELEMENTS + offsets[None, :],
            mask=(chunks[:, None] < CHUNKS) & (offsets[None, :] < ELEMENTS),
            other=0.0,
        )
        # The padded width, the launch configuration and the Triton version define this FP32
        # tree: above 2048 terms, 3.7.1 and 3.8.0 add the chunks in a different order.
        total = tl.sum(values, axis=0)
        tl.store(output_ptr + offsets, total, mask=offsets < ELEMENTS)


def _triton_keys_are_canonical(keys: torch.Tensor) -> bool:
    """Check live key order and synchronize the block flags to a Python bool."""

    if keys.shape[0] == 0:
        return True
    blocks = triton.cdiv(keys.shape[0], 256)
    flags = torch.empty((blocks,), device=keys.device, dtype=torch.int32)
    _canonical_key_order_kernel[(blocks,)](
        keys,
        flags,
        keys.shape[0],
        *keys.stride(),
        COLUMNS=keys.shape[1],
        BLOCK=256,
        num_warps=4,
    )
    return bool(torch.all(flags))


def _check_gemm_operands(a: torch.Tensor, b: torch.Tensor) -> None:
    """Reject operands whose shapes or devices the kernels would read out of bounds."""

    if a.dim() != 2 or b.dim() != 2:
        raise ValueError("Triton deterministic GEMM expects two 2-D tensors")
    if a.size(1) != b.size(0):
        raise ValueError(f"Triton deterministic GEMM K mismatch: {a.size(1)} and {b.size(0)}")
    if a.device != b.device or a.device.type == "cpu":
        raise RuntimeError("Triton deterministic GEMM inputs must share one accelerator device")


def _fp32_operand_pair(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Give the FP32 GEMM kernel one operand dtype: a mixed pair is promoted to FP32 first.

    The kernel promotes its operands to FP32 and asks for an IEEE dot. On sm_100, Triton
    3.7.1 lowers that dot to the TF32 tensor-core MMA (``tcgen05.mma kind::tf32``) when a
    BF16 load feeds it. Two BF16 operands keep exact products there and only the additions
    run in another order than under 3.8.0, but an FP32 operand is rounded to TF32. Two FP32
    operands keep the FP32 FMA chain under both versions, so a mixed pair is promoted on the
    host. BF16 to FP32 is exact, so the product is the one the kernel declares. A same-dtype
    pair is passed through unchanged.
    """

    if a.dtype == b.dtype:
        return a, b
    return a.float(), b.float()


def _tile_offsets_exceed_int32(
    a: torch.Tensor, b: torch.Tensor, block_m: int, block_n: int, block_k: int = _BLOCK_K
) -> bool:
    """Whether an operand offset inside one tile, or the step to the next K tile, passes i32."""

    reach_a = (block_m - 1) * a.stride(0) + block_k * a.stride(1)
    reach_b = block_k * b.stride(0) + (block_n - 1) * b.stride(1)
    return max(reach_a, reach_b) >= 2**31


def _triton_chunked_gemm_fp32(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    tile: tuple[int, int, int] = (_BLOCK_M, _BLOCK_N, 4),
) -> torch.Tensor:
    """Compute an FP32 matrix product with fixed 128-term K chunks.

    Merge the partials in one grid. Split independent output rows when needed
    to keep the partial-result workspace within its element budget.
    """

    _check_gemm_operands(a, b)
    m_size, k_size = a.shape
    n_size = b.shape[1]
    if not (m_size and k_size and n_size):  # nothing to launch; an empty sum is 0
        return torch.zeros((m_size, n_size), device=a.device, dtype=torch.float32)
    a, b = _fp32_operand_pair(a, b)
    chunks = triton.cdiv(k_size, _FP32_CHUNK_K)
    padded_chunks = triton.next_power_of_2(chunks)
    merge_block_c = 64
    if padded_chunks * merge_block_c > tl.TRITON_MAX_TENSOR_NUMEL:
        max_k = (tl.TRITON_MAX_TENSOR_NUMEL // merge_block_c) * _FP32_CHUNK_K
        raise ValueError(f"FP32 chunk GEMM supports K <= {max_k}; got K={k_size}")
    # Triton lays out the merge, and with it the order of its additions, by whether 16 divides
    # the element count. Padded columns keep that the same for every number of rows.
    width = triton.cdiv(n_size, 16) * 16
    rows_per_chunk = _MAX_TREE_WORKSPACE_ELEMENTS // (chunks * width)
    if rows_per_chunk < 1:
        raise RuntimeError("FP32 chunk GEMM exceeds the workspace budget for one row")
    if m_size > rows_per_chunk:
        return torch.cat(
            [
                _triton_chunked_gemm_fp32(
                    a[start : start + rows_per_chunk],
                    b,
                    tile=tile,
                )
                for start in range(0, m_size, rows_per_chunk)
            ],
            dim=0,
        )
    partial = torch.empty((chunks, m_size, width), device=a.device, dtype=torch.float32)
    output = torch.empty((m_size, width), device=a.device, dtype=torch.float32)
    block_m, block_n, num_warps = tile
    grid = (triton.cdiv(m_size, block_m), triton.cdiv(n_size, block_n), chunks)
    _det_gemm_fp32_kernel[grid](
        a,
        b,
        partial,
        None,
        m_size,
        n_size,
        k_size,
        *a.stride(),
        *b.stride(),
        width,
        1,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=_BLOCK_K,
        PROMOTE_INPUTS=True,
        HAS_BIAS=False,
        CHUNK_K=_FP32_CHUNK_K,
        WIDE_TILE=_tile_offsets_exceed_int32(a, b, block_m, block_n),
        enable_fp_fusion=False,
        num_warps=num_warps,
    )
    _det_gemm_fp32_chunk_merge_kernel[(triton.cdiv(m_size * width, merge_block_c),)](
        partial,
        output,
        m_size * width,
        CHUNKS=chunks,
        PADDED_CHUNKS=padded_chunks,
        BLOCK_C=merge_block_c,
        enable_fp_fusion=False,
        num_warps=4,
    )
    return output if width == n_size else output[:, :n_size].contiguous()


def _triton_gemm_fp32(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    aligned_tiles: bool = False,
) -> torch.Tensor:
    """Full-K FP32 GEMM with an optional column bias.

    ``aligned_tiles`` allows the K / N load masks to be dropped where the tiles divide them.
    """

    _check_gemm_operands(a, b)
    M, K = a.shape
    _, N = b.shape
    if bias is not None:
        if bias.shape != (N,):
            raise ValueError(f"FP32 GEMM bias must have shape ({N},), got {tuple(bias.shape)}")
        if bias.device != a.device:
            raise RuntimeError(f"FP32 GEMM bias must be on {a.device}, got {bias.device}")
    if not (M and K and N):  # nothing to launch; an empty sum is 0
        c = torch.zeros((M, N), device=a.device, dtype=torch.float32)
        return c if bias is None else c + bias.float()
    a, b = _fp32_operand_pair(a, b)
    a, b = a.contiguous(), b.contiguous()
    # The kernel reads the bias with a unit stride.
    bias = bias.contiguous() if bias is not None else None
    c = torch.empty((M, N), device=a.device, dtype=torch.float32)
    grid = (triton.cdiv(M, _BLOCK_M), triton.cdiv(N, _BLOCK_N))
    _det_gemm_fp32_kernel[grid](
        a,
        b,
        c,
        bias,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        BLOCK_M=_BLOCK_M,
        BLOCK_N=_BLOCK_N,
        BLOCK_K=_BLOCK_K,
        PROMOTE_INPUTS=True,
        HAS_BIAS=bias is not None,
        EVEN_K=aligned_tiles and K % _BLOCK_K == 0,
        EVEN_N=aligned_tiles and N % _BLOCK_N == 0,
        WIDE_TILE=_tile_offsets_exceed_int32(a, b, _BLOCK_M, _BLOCK_N),
    )
    return c


def _triton_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compatibility entry point for canonical Triton linear operators."""

    if output_dtype is None or output_dtype == torch.bfloat16:
        return _triton_tree_gemm(a, b)
    if output_dtype == torch.float32:
        return _triton_gemm_fp32(a, b)
    raise TypeError(f"unsupported deterministic Triton GEMM output dtype: {output_dtype}")


def _triton_tree_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    transpose_output: bool = False,
    out: torch.Tensor | None = None,
    preserve_a_strides: bool = False,
    inference_schedule: bool = False,
    fused: bool | None = None,
    fused_dot: bool | None = None,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is unavailable")
    _check_gemm_operands(a, b)
    if output_dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("Triton tree GEMM output must be BF16 or FP32")
    # FP32 nodes: the same tree and operand order on FP32 inputs, without BF16 rounding.
    fp32_tree = output_dtype == torch.float32
    if a.dtype != output_dtype or b.dtype != output_dtype:
        raise TypeError(f"Triton tree GEMM requires {'FP32' if fp32_tree else 'BF16'} inputs")
    if fp32_tree and torch.version.hip is not None:
        raise RuntimeError("FP32 tree GEMM is qualified on CUDA only")
    if not a.is_cuda or not b.is_cuda or a.device != b.device:
        raise RuntimeError("Triton tree GEMM inputs must share one CUDA/ROCm device")

    # The leaf kernel accepts positive arbitrary strides. Wgrad uses this to
    # consume an activation transpose view without materializing another copy.
    # Other callers retain the established contiguous-input behavior.
    if not preserve_a_strides:
        a = a.contiguous()
    b = b.contiguous()
    m_size, k_size = a.shape
    n_size = b.size(1)
    if fused is not False and not fp32_tree and not transpose_output and out is None:
        from rl_engine.backends.shared.triton.gemm.det_gemm_fused import fused_tree_gemm

        fused_result = fused_tree_gemm(a, b, use_dot=fused_dot)
        if fused_result is not None:
            return fused_result
    plan = _device_tree_plan(k_size, a.device)
    workspace_elements = plan.host.node_count * m_size * n_size
    if workspace_elements > _MAX_TREE_WORKSPACE_ELEMENTS and out is None:
        if fp32_tree and plan.host.node_count * n_size > _MAX_TREE_WORKSPACE_ELEMENTS:
            # One row is already too large (a bias gradient has a single row): split the
            # independent output columns instead; the K tree does not change.
            columns_per_chunk = _MAX_TREE_WORKSPACE_ELEMENTS // plan.host.node_count
            if columns_per_chunk < 1:
                raise RuntimeError("FP32 tree plan exceeds the workspace budget for one element")
            chunks = [
                _triton_tree_gemm(
                    a,
                    b[:, start : start + columns_per_chunk],
                    transpose_output=transpose_output,
                    preserve_a_strides=preserve_a_strides,
                    inference_schedule=inference_schedule,
                    output_dtype=output_dtype,
                )
                for start in range(0, n_size, columns_per_chunk)
            ]
            return torch.cat(chunks, dim=0 if transpose_output else 1)
        rows_per_chunk = max(
            1,
            _MAX_TREE_WORKSPACE_ELEMENTS // (plan.host.node_count * n_size),
        )
        chunks = []
        for start in range(0, m_size, rows_per_chunk):
            stop = min(m_size, start + rows_per_chunk)
            chunk = _triton_tree_gemm(
                a[start:stop],
                b,
                transpose_output=transpose_output,
                preserve_a_strides=preserve_a_strides,
                inference_schedule=inference_schedule,
                fused=fused,
                fused_dot=fused_dot,
                output_dtype=output_dtype,
            )
            chunks.append(chunk)
        return torch.cat(chunks, dim=1 if transpose_output else 0)
    result_shape = (n_size, m_size) if transpose_output else (m_size, n_size)
    if out is None:
        result = torch.empty(result_shape, dtype=output_dtype, device=a.device)
    else:
        if tuple(out.shape) != result_shape:
            raise ValueError(
                f"Triton tree GEMM output must have shape {result_shape}, "
                f"got {tuple(out.shape)}"
            )
        if out.dtype != output_dtype:
            raise TypeError(f"Triton tree GEMM output must be {output_dtype}, got {out.dtype}")
        if out.device != a.device:
            raise RuntimeError(f"Triton tree GEMM output must be on {a.device}, got {out.device}")
        if not out.is_contiguous():
            raise ValueError("Triton tree GEMM output buffer must be contiguous")
        if out.requires_grad:
            raise ValueError("Triton tree GEMM output buffer must not require gradients")
        result = out
    workspace = torch.empty(
        (plan.host.node_count, m_size, n_size),
        dtype=output_dtype,
        device=a.device,
    )
    device_index = a.device.index if a.device.index is not None else torch.cuda.current_device()
    is_gfx942 = _device_arch(device_index) == "gfx942"
    use_inference_schedule = torch.is_inference_mode_enabled() or inference_schedule
    leaf_config = _tree_leaf_config(
        a.device,
        m_size,
        k_size,
        n_size,
        transpose_output=transpose_output,
        preserve_a_strides=preserve_a_strides,
    )
    if fp32_tree and m_size == 1:  # a bias gradient: one output row
        leaf_config = _TreeLeafConfig(1, 128, 4, True)
    if (
        _ROCM_TUNE_DECODE_LEAF
        and is_gfx942
        and use_inference_schedule
        and not transpose_output
        and not preserve_a_strides
    ):
        leaf_config = _gfx942_qwen_tp4_decode_leaf_config(m_size, k_size, n_size) or leaf_config
    tiles_m = triton.cdiv(m_size, leaf_config.block_m)
    tiles_n = triton.cdiv(n_size, leaf_config.block_n)
    leaf_grid = (
        (tiles_n, tiles_m, len(plan.host.leaf_nodes))
        if leaf_config.n_fastest
        else (len(plan.host.leaf_nodes), tiles_m, tiles_n)
    )
    direct_root_output = not transpose_output and (is_gfx942 or fp32_tree)
    fuse_leaf_reduction = (
        direct_root_output
        and plan.rocm_leaf_reduction is not None
        and (
            m_size == 1
            if fp32_tree
            else _ROCM_FUSE_LEAF_REDUCTION and use_inference_schedule and k_size >= 1536
        )
    )
    # FP32 leaves keep separate multiplies and adds, and skip the masked tail.
    leaf_options = (
        {"enable_fp_fusion": False, "LEAF_LOOP_BOUND": max(plan.host.leaf_lengths)}
        if fp32_tree
        else {}
    )
    if fuse_leaf_reduction:
        assert plan.rocm_leaf_reduction is not None
        operation_count = len(plan.host.reduction_levels[0])
        fused_leaf_grid = (
            (tiles_n, tiles_m, operation_count)
            if leaf_config.n_fastest
            else (operation_count, tiles_m, tiles_n)
        )
        _det_gemm_tree_leaf_reduce_rocm_kernel[fused_leaf_grid](
            a,
            b,
            workspace,
            result,
            *plan.rocm_leaf_reduction,
            M=m_size,
            N=n_size,
            stride_am=a.stride(0),
            stride_ak=a.stride(1),
            stride_bk=b.stride(0),
            stride_bn=b.stride(1),
            BLOCK_M=leaf_config.block_m,
            BLOCK_N=leaf_config.block_n,
            BLOCK_K=_BLOCK_K,
            N_FASTEST=leaf_config.n_fastest,
            WRITE_OUTPUT=len(plan.host.reduction_levels) == 1,
            SCALAR_PRODUCTS=fp32_tree,
            num_warps=leaf_config.num_warps,
            **leaf_options,
        )
    else:
        _det_gemm_kernel[leaf_grid](
            a,
            b,
            workspace,
            plan.leaf_starts,
            plan.leaf_lengths,
            plan.leaf_nodes,
            M=m_size,
            N=n_size,
            K=k_size,
            stride_am=a.stride(0),
            stride_ak=a.stride(1),
            stride_bk=b.stride(0),
            stride_bn=b.stride(1),
            BLOCK_M=leaf_config.block_m,
            BLOCK_N=leaf_config.block_n,
            BLOCK_K=_BLOCK_K,
            N_FASTEST=leaf_config.n_fastest,
            num_warps=leaf_config.num_warps,
            **leaf_options,
        )
    reduction_block = 256
    if fuse_leaf_reduction:
        blocks = triton.cdiv(m_size * n_size, reduction_block)
        for pair_index, nodes in enumerate(plan.rocm_fused_reduction_pairs_after_leaf):
            second_level = pair_index * 2 + 2
            operations = plan.host.reduction_levels[second_level]
            write_final_output = second_level == len(plan.host.reduction_levels) - 1
            _det_gemm_tree_reduce_two_levels_rocm_kernel[(blocks, len(operations))](
                workspace,
                result,
                *nodes,
                M=m_size,
                N=n_size,
                BLOCK=reduction_block,
                WRITE_OUTPUT=write_final_output,
            )
        remaining_levels = len(plan.host.reduction_levels) - 1
        if remaining_levels % 2:
            lower, upper, _output = plan.reduction_levels[-1]
            _det_gemm_tree_reduce_to_output_rocm_kernel[(blocks,)](
                workspace,
                result,
                lower,
                upper,
                M=m_size,
                N=n_size,
                BLOCK=reduction_block,
            )
    elif (
        is_gfx942
        and direct_root_output
        and use_inference_schedule
        and len(plan.host.leaf_nodes) == 1 << len(plan.host.reduction_levels)
    ):
        blocks = triton.cdiv(m_size * n_size, reduction_block)
        for pair_index, nodes in enumerate(plan.rocm_fused_reduction_pairs):
            second_level = pair_index * 2 + 1
            operations = plan.host.reduction_levels[second_level]
            write_final_output = second_level == len(plan.host.reduction_levels) - 1
            _det_gemm_tree_reduce_two_levels_rocm_kernel[(blocks, len(operations))](
                workspace,
                result,
                *nodes,
                M=m_size,
                N=n_size,
                BLOCK=reduction_block,
                WRITE_OUTPUT=write_final_output,
            )
        if len(plan.host.reduction_levels) % 2:
            lower, upper, _output = plan.reduction_levels[-1]
            _det_gemm_tree_reduce_to_output_rocm_kernel[(blocks,)](
                workspace,
                result,
                lower,
                upper,
                M=m_size,
                N=n_size,
                BLOCK=reduction_block,
            )
    else:
        for level_index, (operations, (lower, upper, output)) in enumerate(
            zip(
                plan.host.reduction_levels,
                plan.reduction_levels,
                strict=True,
            )
        ):
            write_final_output = (
                direct_root_output and level_index == len(plan.host.reduction_levels) - 1
            )
            if write_final_output and len(operations) != 1:
                raise RuntimeError("the final deterministic GEMM tree level must contain one root")
            if write_final_output:
                grid = (triton.cdiv(m_size * n_size, reduction_block),)
                # Only gfx942 and the FP32 tree write the root directly; BF16 on CUDA
                # retains its established reduction and root-copy path.
                _det_gemm_tree_reduce_to_output_rocm_kernel[grid](
                    workspace,
                    result,
                    lower,
                    upper,
                    M=m_size,
                    N=n_size,
                    BLOCK=reduction_block,
                )
            else:
                reduction_grid = (triton.cdiv(m_size * n_size, reduction_block), len(operations))
                _det_gemm_tree_reduce_kernel[reduction_grid](
                    workspace,
                    lower,
                    upper,
                    output,
                    M=m_size,
                    N=n_size,
                    BLOCK=reduction_block,
                )

    copy_block = 256
    if transpose_output:
        transpose_block = 32
        transpose_grid = (
            triton.cdiv(m_size, transpose_block),
            triton.cdiv(n_size, transpose_block),
        )
        _copy_tree_root_transposed_kernel[transpose_grid](
            workspace,
            result,
            plan.host.root,
            M=m_size,
            N=n_size,
            BLOCK_M=transpose_block,
            BLOCK_N=transpose_block,
        )
    elif not direct_root_output or not plan.host.reduction_levels:
        _copy_tree_root_kernel[(triton.cdiv(result.numel(), copy_block),)](
            workspace,
            result,
            plan.host.root,
            result.numel(),
            BLOCK=copy_block,
        )
    if out is not None:
        # Triton mutates caller-owned storage outside PyTorch's dispatcher.
        # Keep saved-tensor and cache version checks semantically correct.
        torch.autograd.graph.increment_version(result)
    return result


@pin_autotune
class _TritonDetGemmFn(torch.autograd.Function):
    """Autograd function for the fixed K-tree GEMM; backward reuses the forward tuning policy."""

    @staticmethod
    def forward(ctx, a, b, output_fp32=False):
        ctx.save_for_backward(a, b)
        ctx.output_fp32 = bool(output_fp32)
        return _triton_gemm_fp32(a, b) if output_fp32 else _triton_tree_gemm(a, b)

    @staticmethod
    def backward(ctx, grad_out):
        a, b = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        da = (
            _triton_tree_gemm(grad_out.to(torch.bfloat16), b.t().contiguous()).reshape_as(a)
            if ctx.needs_input_grad[0]
            else None
        )
        # Pass A as a transposed view: its strides depend on the layer only. A contiguous copy
        # has the token count as its row stride, a compile-time constant of the leaf kernel.
        db = (
            _triton_tree_gemm(
                a.contiguous().t(),
                grad_out.to(torch.bfloat16),
                preserve_a_strides=True,
            )
            if ctx.needs_input_grad[1]
            else None
        )
        record_backward(
            "det_gemm",
            kernel_id="rl_engine.backends.shared.triton.gemm.det_gemm._triton_gemm",
            impl="triton_det_gemm",
            family="triton",
        )
        return da, db, None


class TritonDetGemmOp:
    """Batch-invariant deterministic GEMM, Triton path."""

    def __init__(self):
        """Fail fast when Triton is unavailable, then log that the op is ready."""
        if not _TRITON_AVAILABLE:
            raise RuntimeError("Triton not available for TritonDetGemmOp")
        logger.info("%s ready (fixed K-tree arithmetic).", type(self).__name__)

    def __call__(self, a, b):
        assert a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16, "BF16 only"
        assert a.device.type in ("cuda", "musa")
        assert b.device.type in ("cuda", "musa")
        assert a.device == b.device, "GEMM operands must be on the same device"
        return _TritonDetGemmFn.apply(a, b, False)

    def forward_fp32(self, a, b):
        if a.dtype not in (torch.bfloat16, torch.float32) or b.dtype not in (
            torch.bfloat16,
            torch.float32,
        ):
            raise TypeError("FP32-output Triton GEMM requires BF16 or FP32 inputs")
        assert a.device.type in ("cuda", "musa")
        assert b.device.type in ("cuda", "musa")
        assert a.device == b.device, "GEMM operands must be on the same device"
        return _TritonDetGemmFn.apply(a, b, True)

    forward_accum_fp32 = forward_fp32

    def parameter_vjp_contributions_fp32(self, *, a, b, grad_output):
        del b
        rows_a = a.float()
        rows_g = grad_output.float()
        return {"b": rows_a[:, :, None] * rows_g[:, None, :]}


def deterministic_gemm_triton(a, b):
    return _TritonDetGemmFn.apply(a, b, False)


if _TRITON_AVAILABLE:
    _det_gemm_fp32_kernel = TunableKernel(_det_gemm_fp32_kernel, outputs=(2,), core=True)
    _det_gemm_kernel = TunableKernel(_det_gemm_kernel, outputs=(2,), core=True)
    _det_gemm_tree_leaf_reduce_rocm_kernel = TunableKernel(
        _det_gemm_tree_leaf_reduce_rocm_kernel, outputs=(2, 3), core=True
    )
