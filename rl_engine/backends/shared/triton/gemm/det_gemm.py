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

Autotuning and adaptive split-K are intentionally disabled. Default FP32-output
calls preserve the earlier fixed-order, no-split-K contract. Explicit long-K FP32
input and weight gradients use fixed 128-term chunks. The optional CUDA FP32 tree
reuses the canonical plan, leaf kernel, and level reductions for bias gradients.
"""

from __future__ import annotations

import functools
import threading
from dataclasses import dataclass

import torch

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
# The chunked FP32 GEMM's declared K limit: 16384 chunks of 128 terms (K <= 2097152).
_FP32_MAX_CHUNKS = 16384
_FP32_MERGE_BLOCK_C = 512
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
    """Store leaf tile sizes, warp count, and program-grid ordering."""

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
    """Select a measured gfx942 Qwen tile, or return the default leaf tile."""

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
    """Return the ROCm architecture name, or an empty string on CUDA."""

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
    """Select the leaf tile for the device, matrix shape, and stride mode."""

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
    """Describe midpoint-tree leaves, ordered reductions, and original node IDs."""

    leaf_starts: tuple[int, ...]
    leaf_lengths: tuple[int, ...]
    leaf_nodes: tuple[int, ...]
    reduction_levels: tuple[tuple[tuple[int, int, int], ...], ...]
    root: int
    node_count: int


@dataclass(frozen=True)
class _DeviceTreePlan:
    """Store tree indices on the device, including optional fused schedules."""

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
    """Split K at each midpoint until every leaf contains at most _BLOCK_K terms."""

    if k_size <= 0:
        raise ValueError(f"deterministic GEMM K must be positive, got {k_size}")

    leaf_starts: list[int] = []
    leaf_lengths: list[int] = []
    leaf_nodes: list[int] = []
    reductions_by_height: dict[int, list[tuple[int, int, int]]] = {}
    next_node = 0

    def visit(begin: int, end: int) -> tuple[int, int]:
        """Record one subtree and return its root node ID and height."""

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
    """Cache device indices for the tree and supported paired-level schedules."""

    device_index = device.index if device.index is not None else torch.cuda.current_device()
    key = (device_index, k_size)
    with _TREE_PLAN_LOCK:
        cached = _TREE_PLANS.get(key)
        if cached is not None:
            return cached

        host = _build_tree_plan(k_size)

        def indices(values: tuple[int, ...]) -> torch.Tensor:
            """Copy node IDs or leaf bounds to a device index tensor."""

            return torch.tensor(values, dtype=torch.int32, device=device)

        levels = []
        for operations in host.reduction_levels:
            lower_nodes, upper_nodes, output_nodes = zip(*operations, strict=True)
            levels.append((indices(lower_nodes), indices(upper_nodes), indices(output_nodes)))
        fused_pairs = []
        leaf_reduction = None
        fused_pairs_after_leaf = []
        # Complete trees can use the existing paired kernels on CUDA too.
        # The execution path decides whether to use these optional descriptors.
        leaf_count = len(host.leaf_nodes)
        complete = bool(host.reduction_levels) and all(
            len(level) * (1 << (height + 1)) == leaf_count
            for height, level in enumerate(host.reduction_levels)
        )
        if _device_arch(device_index) == "gfx942" or (torch.version.hip is None and complete):

            def build_fused_pairs(start_level: int):
                """Map adjacent reduction levels to four inputs and one output."""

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

    @triton.jit(do_not_specialize=["M"])
    def _det_gemm_tree_leaf_kernel(
        a_ptr,
        b_ptr,
        workspace_ptr,
        leaf_starts_ptr,
        leaf_lengths_ptr,
        leaf_nodes_ptr,
        M,
        N: tl.constexpr,
        K: tl.constexpr,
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
        """Accumulate each leaf in scalar K order and store one tree node."""

        if N_FASTEST:
            pid_n = tl.program_id(0)
            pid_m = tl.program_id(1)
            leaf = tl.program_id(2)
        else:
            leaf = tl.program_id(0)
            pid_m = tl.program_id(1)
            pid_n = tl.program_id(2)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        # Qwen prefill workspaces can exceed 2**31 elements.  ROCm Triton
        # otherwise keeps the index expression in i32 and wraps addresses,
        # causing GPU memory faults for large M*N trees.
        leaf_start = tl.load(leaf_starts_ptr + leaf).to(tl.int64)
        leaf_length = tl.load(leaf_lengths_ptr + leaf).to(tl.int64)
        leaf_node = tl.load(leaf_nodes_ptr + leaf).to(tl.int64)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        # Keep each leaf's ascending scalar order. FP32 launches trim only the
        # masked tail; BF16 launches retain the native gfx942 FMA behavior.
        # A tl.dot/MFMA leaf can change rounding relative to this scalar path.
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
        output_offsets = (
            leaf_node * (M * N) + offs_m[:, None].to(tl.int64) * N + offs_n[None, :].to(tl.int64)
        )
        output_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(
            workspace_ptr + output_offsets,
            acc.to(workspace_ptr.dtype.element_ty),
            mask=output_mask,
        )

    # Preserve the WS1 manifest's historical kernel symbol while retaining the
    # more descriptive implementation name used by the optimized tree path.
    _det_gemm_kernel = _det_gemm_tree_leaf_kernel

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
    ):
        """Compute paired leaves and their first reduction in one kernel call."""

        if N_FASTEST:
            pid_n = tl.program_id(0)
            pid_m = tl.program_id(1)
            pair = tl.program_id(2)
        else:
            pair = tl.program_id(0)
            pid_m = tl.program_id(1)
            pid_n = tl.program_id(2)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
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
            lower_acc += a[:, None] * b[None, :]
        # Preserve the original lower-leaf rounding to the workspace dtype.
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
            upper_acc += a[:, None] * b[None, :]
        # Round both leaves to the workspace dtype before the first-level add.
        # Fusing removes the intermediate global-memory writes and reads.
        result = lower.to(tl.float32) + upper_acc.to(workspace_ptr.dtype.element_ty).to(tl.float32)
        output_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        offsets = offs_m[:, None].to(tl.int64) * N + offs_n[None, :].to(tl.int64)
        if WRITE_OUTPUT:
            tl.store(
                output_ptr + offsets,
                result.to(output_ptr.dtype.element_ty),
                mask=output_mask,
            )
        else:
            output_node = tl.load(output_nodes_ptr + pair).to(tl.int64)
            tl.store(
                workspace_ptr + output_node * (M * N) + offsets,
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
        """Add each pair in one tree level and round to the workspace dtype."""

        operation = tl.program_id(0)
        block = tl.program_id(1)
        offsets = (block * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
        elements = M * N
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
        M,
        N: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Write the final tree addition directly to the output buffer."""

        # Runtime-sized M lets different decode batches reuse this compiled kernel.
        offsets = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
        elements = M * N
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
        # Preserve the root's FP32 add and output rounding while avoiding a copy.
        tl.store(
            output_ptr + offsets,
            result.to(output_ptr.dtype.element_ty),
            mask=mask,
        )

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
        """Combine two tree levels while preserving intermediate rounding."""

        operation = tl.program_id(0)
        block = tl.program_id(1)
        offsets = (block * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
        elements = M * N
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
        # Round each first-level add to the workspace dtype before the second
        # level, matching the original two kernel boundaries.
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
        """Copy the completed root node to a contiguous output buffer."""

        offsets = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
        mask = offsets < elements
        values = tl.load(workspace_ptr + root * elements + offsets, mask=mask)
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
        """Copy the completed root from [M, N] to an [N, M] output buffer."""

        offsets_m = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offsets_n = (tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        elements = M * N
        mask = (offsets_m[:, None] < M) & (offsets_n[None, :] < N)
        values = tl.load(
            workspace_ptr + root * elements + offsets_m[:, None] * N + offsets_n[None, :],
            mask=mask,
        )
        # Store the already-rounded root directly in [N, M] layout.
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

        rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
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
        HAS_BIAS: tl.constexpr,
        INDEX_64: tl.constexpr = False,
        COMPENSATED: tl.constexpr = False,
        CHUNK_K: tl.constexpr = 0,
        EVEN_K: tl.constexpr = False,
        EVEN_N: tl.constexpr = False,
        TF32_MMA: tl.constexpr = False,
    ):
        """Compute a full FP32 GEMM tile or one fixed K chunk.

        HAS_BIAS adds one column bias before storing the tile. EVEN_K and
        EVEN_N omit load masks only when the caller proves tile divisibility.
        Chunked calls store [chunk, M, N] partials and leave HAS_BIAS disabled.
        """

        # One program walks the whole K or one declared fixed-width chunk.
        # The K order does not depend on output rows or their placement.
        pid_m, pid_n = tl.program_id(0), tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        chunk = tl.program_id(2) if CHUNK_K else 0
        start_k = chunk * CHUNK_K
        offs_k = start_k + tl.arange(0, BLOCK_K)
        if INDEX_64:
            # Large or strided tensors can exceed signed 32-bit element offsets.
            offs_m = offs_m.to(tl.int64)
            offs_n = offs_n.to(tl.int64)
            offs_k = offs_k.to(tl.int64)
        a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
        b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        # Chunked callers retain their existing two-half reduction. Compensation
        # belongs to the NVIDIA full-K FP32-output helper only.
        tl.static_assert(not COMPENSATED or CHUNK_K == 0)
        if COMPENSATED:
            correction = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        reduction_size = CHUNK_K if CHUNK_K else K
        second_half = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, tl.cdiv(reduction_size, BLOCK_K)):
            k_rem = K - k * BLOCK_K
            a_mask = offs_m[:, None] < M
            if not EVEN_K:
                a_mask = a_mask & (offs_k[None, :] < k_rem)
            a = tl.load(a_ptrs, mask=a_mask, other=0.0)
            b_mask = tl.full((BLOCK_K, BLOCK_N), True, tl.int1)
            if not EVEN_K:
                b_mask = b_mask & (offs_k[:, None] < k_rem)
            if not EVEN_N:
                b_mask = b_mask & (offs_n[None, :] < N)
            b = tl.load(b_ptrs, mask=b_mask, other=0.0)
            if PROMOTE_INPUTS:
                a = a.to(tl.float32)
                b = b.to(tl.float32)
            if TF32_MMA:
                # BF16 operands promoted to FP32 are exact in TF32: the products are exact
                # and the tensor core accumulates in FP32. Named explicitly so the
                # instruction does not depend on the Triton version (see _triton_gemm_fp32).
                dot = tl.dot(a, b, input_precision="tf32")
            else:
                dot = tl.dot(a, b, allow_tf32=False)
            if COMPENSATED:
                # Kahan addition across K tiles. Explicit rounding keeps the
                # compiler from reassociating away the compensation or folding
                # the running accumulator into the dot product.
                # adjusted = partial - correction; updated = acc + adjusted;
                # correction = (updated - acc) - adjusted; acc = updated.
                acc, correction = tl.inline_asm_elementwise(
                    asm="""{
                        .reg .f32 adjusted, updated, error;
                        sub.rn.f32 adjusted, $3, $4;
                        add.rn.f32 updated, $2, adjusted;
                        sub.rn.f32 error, updated, $2;
                        sub.rn.f32 error, error, adjusted;
                        mov.b32 $0, updated;
                        mov.b32 $1, error;
                    }""",
                    constraints="=f,=f,f,f,f",
                    args=[acc, dot, correction],
                    dtype=(tl.float32, tl.float32),
                    is_pure=True,
                    pack=1,
                )
            elif CHUNK_K != 0 and k >= tl.cdiv(CHUNK_K, 2 * BLOCK_K):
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
        c_ptrs = c_ptr + chunk * M * N + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptrs, c, mask=mask)

    @triton.jit
    def _det_gemm_fp32_chunk_merge_kernel(
        partial_ptr,
        output_ptr,
        ELEMENTS,
        CHUNKS: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Sum [chunk, element] partials: chunk 0, 1, ..., CHUNKS - 1, compensated (Kahan).

        Each element is summed by the one thread that holds it, so no cross-thread
        reduction is involved. The order is written here, not chosen by the compiler's
        ``tl.sum`` lowering (which differs between Triton versions), and does not depend
        on BLOCK_C or the warp count.
        """

        offsets = tl.program_id(0).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = offsets < ELEMENTS
        ptrs = partial_ptr + offsets
        total = tl.load(ptrs, mask=mask, other=0.0)
        correction = tl.zeros_like(total)
        for _ in range(1, CHUNKS):
            ptrs += ELEMENTS  # 64-bit pointer arithmetic: the next chunk's row
            value = tl.load(ptrs, mask=mask, other=0.0)
            # IEEE FP32 adds without fast-math: the compiler may neither reassociate
            # nor fold the compensation (a test compares against the same order in torch).
            adjusted = value - correction
            updated = total + adjusted
            correction = (updated - total) - adjusted
            total = updated
        tl.store(output_ptr + offsets, total, mask=mask)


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


def _fp32_operand_pair(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Give the FP32 GEMM kernel one operand dtype: a mixed pair is promoted to FP32 first.

    The kernel promotes its operands to FP32 and asks for an IEEE dot. On sm_100, Triton
    3.7.1 lowers that dot to the TF32 tensor-core MMA (``tcgen05.mma kind::tf32``) when a
    BF16 load feeds it, which is exact for two BF16 operands but rounds an FP32 operand to
    TF32. Two FP32 operands keep the FP32 FMA chain under Triton 3.7.1 and 3.8.0, so a mixed
    pair is promoted on the host. BF16 to FP32 is exact, so the product is the one the
    kernel declares. A same-dtype pair is passed through unchanged.
    """

    if a.dtype == b.dtype:
        return a, b
    return a.float(), b.float()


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

    a, b = _fp32_operand_pair(a, b)
    m_size, k_size = a.shape
    n_size = b.shape[1]
    chunks = triton.cdiv(k_size, _FP32_CHUNK_K)
    if triton.next_power_of_2(chunks) > _FP32_MAX_CHUNKS:
        max_k = _FP32_MAX_CHUNKS * _FP32_CHUNK_K
        raise ValueError(f"FP32 chunk GEMM supports K <= {max_k}; got K={k_size}")
    rows_per_chunk = _MAX_TREE_WORKSPACE_ELEMENTS // (chunks * n_size)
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
    partial = torch.empty((chunks, m_size, n_size), device=a.device, dtype=torch.float32)
    output = torch.empty((m_size, n_size), device=a.device, dtype=torch.float32)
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
        n_size,
        1,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=_BLOCK_K,
        PROMOTE_INPUTS=True,
        HAS_BIAS=False,
        INDEX_64=True,
        CHUNK_K=_FP32_CHUNK_K,
        enable_fp_fusion=False,
        num_warps=num_warps,
    )
    return _merge_fp32_chunks(partial, out=output)


def _merge_fp32_chunks(
    partial: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    block_c: int = _FP32_MERGE_BLOCK_C,
    num_warps: int = 4,
) -> torch.Tensor:
    """Sum contiguous FP32 ``[chunks, ...]`` partials over the chunk axis in a fixed order.

    The result does not depend on ``block_c`` or ``num_warps``; they only set the launch.
    """

    chunks = partial.shape[0]
    elements = partial[0].numel()
    if out is None:
        out = torch.empty(partial.shape[1:], device=partial.device, dtype=torch.float32)
    _det_gemm_fp32_chunk_merge_kernel[(triton.cdiv(elements, block_c),)](
        partial,
        out,
        elements,
        CHUNKS=chunks,
        BLOCK_C=block_c,
        enable_fp_fusion=False,
        num_warps=num_warps,
    )
    return out


def _nvidia_no_fp_fusion() -> dict[str, bool]:
    """``enable_fp_fusion=False`` for an NVIDIA launch; nothing on ROCm.

    The full-K FP32 and H3 projection kernels have no multiply outside ``tl.dot``, so on NVIDIA
    (where the dot is an explicit FMA chain or a tensor-core instruction) the flag changes no
    instruction; it keeps a later edit from being contracted unnoticed. On ROCm the same flag
    would change how the dot itself is contracted, so those launches stay as they are.
    """

    return {} if torch.version.hip is not None else {"enable_fp_fusion": False}


def _triton_gemm_fp32(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    aligned_tiles: bool = False,
    cuda_fp32_compensation: bool = False,
    bf16_tf32_mma: bool = False,
) -> torch.Tensor:
    """Compute a full-K FP32 GEMM with optional column bias.

    aligned_tiles permits omitting K/N load masks after divisibility checks.
    The generic FP32-output entry points request compensated accumulation on
    NVIDIA. Direct callers retain the original four-warp arithmetic by default.

    bf16_tf32_mma pins the instruction for BF16 operands on sm_100: the TF32 tensor-core
    MMA. Triton 3.7 lowers the default IEEE dot on these promoted operands to that MMA
    (``tcgen05.mma kind::tf32``), Triton 3.8 to an FP32 FMA chain, so without the pin the
    bits depend on the Triton version. With it both versions emit the same MMA and give
    Triton 3.7's bits. It only applies to BF16 operands (exact in TF32) on compute
    capability 10.x; elsewhere it is refused or ignored.
    """

    a, b = _fp32_operand_pair(a, b)
    a, b = a.contiguous(), b.contiguous()
    # The kernel's column-bias load assumes a unit element stride.
    bias = bias.contiguous() if bias is not None else None
    M, K = a.shape
    _, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=torch.float32)
    grid = (triton.cdiv(M, _BLOCK_M), triton.cdiv(N, _BLOCK_N))
    # The largest live offset in a contiguous tensor is its element count minus one.
    index_options = {"INDEX_64": True} if max(a.numel(), b.numel(), c.numel()) > 2**31 else {}
    compensate = cuda_fp32_compensation and a.device.type == "cuda" and torch.version.hip is None
    tf32_mma = bf16_tf32_mma and _bf16_tf32_mma_applies(a, b)
    if tf32_mma and compensate:
        raise ValueError("bf16_tf32_mma and cuda_fp32_compensation are exclusive")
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
        # The PTX compensation is specific to opted-in NVIDIA FP32-output paths.
        # H3 direct callers and the video projection retain their own contracts.
        COMPENSATED=compensate,
        num_warps=8 if compensate else 4,
        HAS_BIAS=bias is not None,
        EVEN_K=aligned_tiles and K % _BLOCK_K == 0,
        EVEN_N=aligned_tiles and N % _BLOCK_N == 0,
        TF32_MMA=tf32_mma,
        **index_options,
        **_nvidia_no_fp_fusion(),
    )
    return c


def _bf16_tf32_mma_applies(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether the pinned TF32 MMA applies: BF16 operands on an sm_100-class NVIDIA GPU."""

    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        raise TypeError("bf16_tf32_mma needs BF16 operands (exact in TF32)")
    if a.device.type != "cuda" or torch.version.hip is not None:
        return False
    return torch.cuda.get_device_capability(a.device)[0] == 10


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
        return _triton_gemm_fp32(a, b, cuda_fp32_compensation=True)
    raise TypeError(f"unsupported deterministic Triton GEMM output dtype: {output_dtype}")


def _triton_tree_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    transpose_output: bool = False,
    out: torch.Tensor | None = None,
    preserve_a_strides: bool = False,
    inference_schedule: bool = False,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Evaluate the canonical midpoint tree with BF16 or CUDA FP32 nodes.

    Reuse the original node storage and split independent output dimensions
    when the workspace exceeds its budget. Eligible schedules fuse adjacent
    steps while preserving the tree's operand order and node rounding.
    """

    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is unavailable")
    if a.dim() != 2 or b.dim() != 2:
        raise ValueError("Triton deterministic GEMM expects two 2-D tensors")
    if a.size(1) != b.size(0):
        raise ValueError(f"Triton deterministic GEMM K mismatch: {a.size(1)} and {b.size(0)}")
    if output_dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("Triton tree GEMM output must be BF16 or FP32")
    fp32_tree = output_dtype == torch.float32
    input_dtype = torch.float32 if fp32_tree else torch.bfloat16
    if a.dtype != input_dtype or b.dtype != input_dtype:
        raise TypeError(f"Triton tree GEMM requires {input_dtype} inputs")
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
    plan = _device_tree_plan(k_size, a.device)
    workspace_elements = plan.host.node_count * m_size * n_size
    if workspace_elements > _MAX_TREE_WORKSPACE_ELEMENTS and out is None:
        if fp32_tree and plan.host.node_count * n_size > _MAX_TREE_WORKSPACE_ELEMENTS:
            columns_per_chunk = _MAX_TREE_WORKSPACE_ELEMENTS // plan.host.node_count
            if columns_per_chunk < 1:
                raise RuntimeError("FP32 tree plan exceeds the workspace budget for one element")
            # A one-row bias gradient cannot be split further over M. Splitting
            # independent output columns retains the same logical K tree.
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
    if fp32_tree and m_size == 1:
        # The H3 bias gradient has one output row. Other shapes use the existing tile.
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
            (fp32_tree and m_size == 1)
            or (
                _ROCM_FUSE_LEAF_REDUCTION
                and is_gfx942
                and use_inference_schedule
                and k_size >= 1536
            )
        )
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
            num_warps=leaf_config.num_warps,
            **(
                {"enable_fp_fusion": False, "LEAF_LOOP_BOUND": max(plan.host.leaf_lengths)}
                if fp32_tree
                else {}
            ),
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
            **(
                {"enable_fp_fusion": False, "LEAF_LOOP_BOUND": max(plan.host.leaf_lengths)}
                if fp32_tree
                else {}
            ),
        )
    reduction_block = 256
    if fuse_leaf_reduction:
        blocks = triton.cdiv(m_size * n_size, reduction_block)
        for pair_index, nodes in enumerate(plan.rocm_fused_reduction_pairs_after_leaf):
            second_level = pair_index * 2 + 2
            operations = plan.host.reduction_levels[second_level]
            write_final_output = second_level == len(plan.host.reduction_levels) - 1
            _det_gemm_tree_reduce_two_levels_rocm_kernel[(len(operations), blocks)](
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
    elif direct_root_output and use_inference_schedule and is_gfx942:
        blocks = triton.cdiv(m_size * n_size, reduction_block)
        for pair_index, nodes in enumerate(plan.rocm_fused_reduction_pairs):
            second_level = pair_index * 2 + 1
            operations = plan.host.reduction_levels[second_level]
            write_final_output = second_level == len(plan.host.reduction_levels) - 1
            _det_gemm_tree_reduce_two_levels_rocm_kernel[(len(operations), blocks)](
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
                # FP32 CUDA also writes the final level directly to output.
                # Existing BF16 CUDA keeps its reduction and root-copy path.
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
                reduction_grid = (len(operations), triton.cdiv(m_size * n_size, reduction_block))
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


class _TritonDetGemmFn(torch.autograd.Function):
    """Wrap the existing deterministic GEMM forward and operand gradients."""

    @staticmethod
    def forward(ctx, a, b, output_fp32=False):
        """Save operands and dispatch the requested output precision."""

        ctx.save_for_backward(a, b)
        ctx.output_fp32 = bool(output_fp32)
        if output_fp32:
            return _triton_gemm_fp32(a, b, cuda_fp32_compensation=True)
        return _triton_tree_gemm(a, b)

    @staticmethod
    def backward(ctx, grad_out):
        """Compute requested operand gradients through the BF16 tree path."""

        a, b = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        da = (
            _triton_tree_gemm(grad_out.to(torch.bfloat16), b.t().contiguous()).reshape_as(a)
            if ctx.needs_input_grad[0]
            else None
        )
        db = (
            _triton_tree_gemm(a.t().contiguous(), grad_out.to(torch.bfloat16))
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
        """Require Triton before exposing the deterministic GEMM backend."""

        if not _TRITON_AVAILABLE:
            raise RuntimeError("Triton not available for TritonDetGemmOp")
        logger.info("TritonDetGemmOp ready (deterministic, autotune disabled).")

    def __call__(self, a, b):
        """Apply the autograd-enabled BF16 deterministic GEMM."""

        assert a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16, "BF16 only"
        assert a.device.type in ("cuda", "musa")
        assert b.device.type in ("cuda", "musa")
        assert a.device == b.device, "GEMM operands must be on the same device"
        return _TritonDetGemmFn.apply(a, b, False)

    def forward_fp32(self, a, b):
        """Apply the existing GEMM wrapper with FP32 forward output."""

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
        """Return row-local FP32 contributions to the right operand's gradient."""

        del b
        rows_a = a.float()
        rows_g = grad_output.float()
        return {"b": rows_a[:, :, None] * rows_g[:, None, :]}


def deterministic_gemm_triton(a, b):
    """Apply the autograd-enabled BF16 deterministic GEMM entry point."""

    return _TritonDetGemmFn.apply(a, b, False)
