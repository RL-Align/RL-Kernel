# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict Wan 2.1/2.2 tensor-parallel linear, LoRA, and RMSNorm (RFC #1352 row 24).

Contract ``wan-tp-linear-v1``:
- Follows ``h3-parallel-v2`` fixed-reduction-tree discipline so ``TP=1``, ``TP=2``,
  and ``TP=4`` produce **bitwise identical** outputs on identical inputs and weights:
  - A canonical leaf count (``canonical_splits``, default ``4``) partitions the
    reduced dimension ``K`` (for row-parallel linear and LoRA ``A``) or ``H``
    (for distributed RMSNorm) into contiguous leaf blocks.
  - Each rank computes its owned leaf partials in FP32 and folds them pairwise
    with a fixed binary tree (``((L0 + L1) + (L2 + L3))``).
  - Across ranks, ``fixed_tree_all_reduce_fp32`` uses ``dist.all_gather`` in
    canonical rank order ``0..tp_size-1`` followed by the exact same pairwise
    binary FP32 reduction tree — never relying on NCCL's nondeterministic
    ring/tree AllReduce associativity.
  - The one-GPU reference (``tp_size=1``) uses the **exact same** canonical
    leaf partition and binary FP32 reduction tree.
- Explicitly excludes ``TP=8`` for Wan 1.3B (``num_heads=12`` is not divisible by 8).
- Supports unmerged LoRA (row 13 ``wan-lora-linear-v1`` contract):
  - Column-parallel linear: replicated input, output-sharded ``W`` and ``lora_b``
    (reuses Row 07 ``wan_token_linear`` / Row 13 ``wan_lora_linear``).
  - Row-parallel linear: K-sharded input, ``W``, and ``lora_a``; reduces base
    FP32 partial and LoRA intermediate ``z = x @ A^T`` separately with the same
    canonical binary FP32 tree, rounds ``z`` once to BF16 in ``gemm="fast"``
    mode, computes ``scale * (z @ B^T)`` in FP32, adds to the reduced FP32 base
    sum + FP32 ``bias``, and casts once to ``out_dtype``.
- Supports distributed RMSNorm across TP ranks (Wan QK-RMSNorm across full
  projected width) with the same canonical binary FP32 sum-of-squares tree.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

from rl_engine.backends.cuda.gemm import wan_lora_linear as wlora
from rl_engine.backends.cuda.gemm import wan_token_linear as wtl
from rl_engine.backends.shared.triton.gemm import wan_token_linear as wtl_triton

CONTRACT = "wan-tp-linear-v1"
ROW_NUMBER = "24"
ROW_NAME = "tp_linear"
BACKEND_ID = "cuda.wan.tp_linear"
DEFAULT_CANONICAL_SPLITS = 4
GEMM_MODES = ("fast", "ieee")


def _is_power_of_two(n: int) -> bool:
    return n >= 1 and (n & (n - 1)) == 0


def validate_wan_tp_config(
    tp_size: int,
    *,
    num_heads: int | None = None,
    hidden_size: int | None = None,
    canonical_splits: int = DEFAULT_CANONICAL_SPLITS,
) -> None:
    """Validate Wan tensor-parallel topology and canonical binary reduction tree."""
    if not isinstance(tp_size, int) or isinstance(tp_size, bool) or not _is_power_of_two(tp_size):
        raise ValueError(f"tp_size must be a positive power of 2, got {tp_size!r}")
    if (
        not isinstance(canonical_splits, int)
        or isinstance(canonical_splits, bool)
        or not _is_power_of_two(canonical_splits)
    ):
        raise ValueError(
            f"canonical_splits must be a positive power of 2, got {canonical_splits!r}"
        )
    if num_heads is not None and num_heads % tp_size != 0:
        raise ValueError(
            f"num_heads ({num_heads}) must be divisible by tp_size ({tp_size}); "
            f"TP={tp_size} is excluded for {num_heads}-head Wan models"
        )
    if tp_size > canonical_splits or canonical_splits % tp_size != 0:
        raise ValueError(f"tp_size ({tp_size}) must divide canonical_splits ({canonical_splits})")
    if hidden_size is not None and hidden_size % canonical_splits != 0:
        raise ValueError(
            f"hidden_size ({hidden_size}) must be divisible by "
            f"canonical_splits ({canonical_splits})"
        )


def _check_gemm(gemm: str) -> None:
    if gemm not in GEMM_MODES:
        raise ValueError(f"unknown gemm mode {gemm!r}; expected one of {GEMM_MODES}")


def pairwise_tree_reduce_fp32(parts: list[torch.Tensor]) -> torch.Tensor:
    """Reduce a power-of-two list of FP32 tensors with a fixed pairwise binary tree.

    For 4 tensors ``[a, b, c, d]`` computes ``((a + b) + (c + d))``.
    """
    if not parts:
        raise ValueError("pairwise_tree_reduce_fp32 requires at least one tensor")
    if not _is_power_of_two(len(parts)):
        raise ValueError(f"pairwise_tree_reduce_fp32 requires power-of-two count, got {len(parts)}")
    level = [p.float() if p.dtype != torch.float32 else p for p in parts]
    while len(level) > 1:
        next_level: list[torch.Tensor] = []
        for idx in range(0, len(level), 2):
            next_level.append(level[idx] + level[idx + 1])
        level = next_level
    return level[0]


def fixed_tree_all_reduce_fp32(
    partial_fp32: torch.Tensor,
    group: Any | None = None,
) -> torch.Tensor:
    """Deterministically all-reduce an FP32 tensor via ``all_gather`` + pairwise binary tree."""
    if partial_fp32.dtype != torch.float32:
        raise ValueError(
            f"fixed_tree_all_reduce_fp32 requires float32 input, got {partial_fp32.dtype}"
        )
    if not dist.is_initialized():
        return partial_fp32
    world_size = int(dist.get_world_size(group=group))
    if world_size == 1:
        return partial_fp32
    if not _is_power_of_two(world_size):
        raise ValueError(
            f"fixed_tree_all_reduce_fp32 requires power-of-two world_size, got {world_size}"
        )
    gathered = [torch.empty_like(partial_fp32) for _ in range(world_size)]
    dist.all_gather(gathered, partial_fp32.contiguous(), group=group)
    return pairwise_tree_reduce_fp32(gathered)


def _leaf_gemm_fp32(
    a_2d: torch.Tensor,
    b_2d: torch.Tensor,
    *,
    b_t: bool,
    gemm: str,
) -> torch.Tensor:
    if gemm == "fast":
        return wtl.gemm(a_2d, b_2d, out_dtype=torch.float32, b_t=b_t)
    return wtl_triton.triton_ieee_gemm(a_2d, b_2d, out_dtype=torch.float32, b_t=b_t)


def _round_factor_bf16(factor: torch.Tensor) -> torch.Tensor:
    return factor.detach().to(torch.bfloat16).contiguous()


def wan_tp_column_parallel_linear(
    x: torch.Tensor,
    weight_shard: torch.Tensor,
    bias_shard: torch.Tensor | None = None,
    *,
    lora_a: torch.Tensor | None = None,
    lora_b_shard: torch.Tensor | None = None,
    lora_scale: float = 1.0,
    gemm: str = "fast",
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Column-parallel linear (replicated ``x``, output-sharded ``W``/``bias``/``lora_b``).

    Reuses Row 07 ``wan_token_linear`` (or Row 13 ``wan_lora_linear`` when unmerged
    LoRA factors are provided) so each rank's output shard matches the ``TP=1``
    slice bitwise.
    """
    _check_gemm(gemm)
    resolved_out = x.dtype if out_dtype is None else out_dtype
    if lora_a is None and lora_b_shard is None:
        return wtl.wan_token_linear(
            x,
            weight_shard,
            bias_shard,
            out_dtype=resolved_out,
        )
    if lora_a is None or lora_b_shard is None:
        raise ValueError("lora_a and lora_b_shard must both be provided or both be None")
    return wlora.wan_lora_linear(
        x,
        weight_shard,
        lora_a,
        lora_b_shard,
        bias=bias_shard,
        scale=lora_scale,
        gemm=gemm,
        out_dtype=resolved_out,
    )


def wan_tp_row_parallel_linear(
    x_shard: torch.Tensor,
    weight_shard: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    group: Any | None = None,
    tp_size: int = 1,
    canonical_splits: int = DEFAULT_CANONICAL_SPLITS,
    lora_a_shard: torch.Tensor | None = None,
    lora_b: torch.Tensor | None = None,
    lora_scale: float = 1.0,
    gemm: str = "fast",
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Row-parallel linear with canonical binary FP32 K-reduction tree.

    Because each rank owns ``canonical_splits // tp_size`` contiguous K-leaf blocks
    and reduces both within-rank and across-rank partials with the exact same
    pairwise binary FP32 tree, ``TP=1``, ``TP=2``, and ``TP=4`` produce
    **bitwise identical** outputs.
    """
    _check_gemm(gemm)
    validate_wan_tp_config(
        tp_size,
        hidden_size=weight_shard.shape[1] * tp_size,
        canonical_splits=canonical_splits,
    )
    if dist.is_initialized() and (tp_size > 1 or group is not None):
        world_size = int(dist.get_world_size(group=group))
        if world_size != tp_size:
            raise ValueError(f"process group world_size ({world_size}) != tp_size ({tp_size})")
    if x_shard.shape[-1] != weight_shard.shape[1]:
        raise ValueError(
            f"x_shard last dim ({x_shard.shape[-1]}) != "
            f"weight_shard K dim ({weight_shard.shape[1]})"
        )
    if (lora_a_shard is None) != (lora_b is None):
        raise ValueError("lora_a_shard and lora_b must both be provided or both be None")

    orig_shape = x_shard.shape
    k_local = orig_shape[-1]
    x_2d = x_shard.reshape(-1, k_local).contiguous()
    w_2d = weight_shard.contiguous()
    local_leaves = canonical_splits // tp_size
    if k_local % local_leaves != 0:
        raise ValueError(f"local K ({k_local}) must be divisible by local_leaves ({local_leaves})")
    leaf_k = k_local // local_leaves

    # Base K-leaf partials in FP32, folded pairwise locally then across ranks.
    base_leaves: list[torch.Tensor] = []
    for i in range(local_leaves):
        s, e = i * leaf_k, (i + 1) * leaf_k
        base_leaves.append(
            _leaf_gemm_fp32(
                x_2d[:, s:e].contiguous(),
                w_2d[:, s:e].contiguous(),
                b_t=True,
                gemm=gemm,
            )
        )
    base_local = pairwise_tree_reduce_fp32(base_leaves)
    acc_fp32 = fixed_tree_all_reduce_fp32(base_local, group=group) if tp_size > 1 else base_local

    # Optional unmerged LoRA: reduce z = x @ A^T with the exact same canonical tree.
    if lora_a_shard is not None and lora_b is not None:
        a_bf16 = _round_factor_bf16(lora_a_shard)
        b_bf16 = _round_factor_bf16(lora_b)
        if a_bf16.shape[1] != k_local:
            raise ValueError(f"lora_a_shard K dim ({a_bf16.shape[1]}) != x_shard K dim ({k_local})")
        z_leaves: list[torch.Tensor] = []
        for i in range(local_leaves):
            s, e = i * leaf_k, (i + 1) * leaf_k
            z_leaves.append(
                _leaf_gemm_fp32(
                    x_2d[:, s:e].contiguous(),
                    a_bf16[:, s:e].contiguous(),
                    b_t=True,
                    gemm=gemm,
                )
            )
        z_local = pairwise_tree_reduce_fp32(z_leaves)
        z_fp32 = fixed_tree_all_reduce_fp32(z_local, group=group) if tp_size > 1 else z_local
        if gemm == "fast":
            z_mid = z_fp32.to(torch.bfloat16)
            delta_fp32 = wtl.gemm(z_mid, b_bf16, out_dtype=torch.float32, b_t=True)
        else:
            delta_fp32 = wtl_triton.triton_ieee_gemm(
                z_fp32, b_bf16, out_dtype=torch.float32, b_t=True
            )
        acc_fp32 = acc_fp32 + float(lora_scale) * delta_fp32

    if bias is not None:
        acc_fp32 = acc_fp32 + bias.float()

    resolved_out = x_shard.dtype if out_dtype is None else out_dtype
    return acc_fp32.to(resolved_out).reshape(*orig_shape[:-1], weight_shard.shape[0])


def wan_tp_rmsnorm(
    x_shard: torch.Tensor,
    weight_shard: torch.Tensor,
    eps: float = 1e-6,
    *,
    group: Any | None = None,
    tp_size: int = 1,
    canonical_splits: int = DEFAULT_CANONICAL_SPLITS,
) -> torch.Tensor:
    """Distributed RMSNorm across TP ranks using the canonical binary FP32 reduction tree.

    Matches Wan QK-RMSNorm (normalization over the full projected width ``H``
    sharded across ``tp_size`` ranks) bitwise identically across ``TP=1``, ``TP=2``,
    and ``TP=4``.
    """
    full_hidden = x_shard.shape[-1] * tp_size
    validate_wan_tp_config(
        tp_size,
        hidden_size=full_hidden,
        canonical_splits=canonical_splits,
    )
    if dist.is_initialized() and (tp_size > 1 or group is not None):
        world_size = int(dist.get_world_size(group=group))
        if world_size != tp_size:
            raise ValueError(f"process group world_size ({world_size}) != tp_size ({tp_size})")
    if weight_shard.shape != (x_shard.shape[-1],):
        raise ValueError(
            f"weight_shard shape {tuple(weight_shard.shape)} != ({x_shard.shape[-1]},)"
        )

    orig_shape = x_shard.shape
    h_local = orig_shape[-1]
    x_2d = x_shard.reshape(-1, h_local).float()
    local_leaves = canonical_splits // tp_size
    leaf_h = h_local // local_leaves

    sq_leaves: list[torch.Tensor] = []
    for i in range(local_leaves):
        s, e = i * leaf_h, (i + 1) * leaf_h
        chunk = x_2d[:, s:e]
        sq_leaves.append(torch.sum(chunk * chunk, dim=-1, keepdim=True, dtype=torch.float32))
    sq_local = pairwise_tree_reduce_fp32(sq_leaves)
    sq_global = fixed_tree_all_reduce_fp32(sq_local, group=group) if tp_size > 1 else sq_local
    rstd = torch.rsqrt(sq_global / float(full_hidden) + float(eps))
    y_fp32 = x_2d * rstd * weight_shard.float()
    return y_fp32.to(x_shard.dtype).reshape(orig_shape)


__all__ = [
    "BACKEND_ID",
    "CONTRACT",
    "DEFAULT_CANONICAL_SPLITS",
    "ROW_NAME",
    "ROW_NUMBER",
    "fixed_tree_all_reduce_fp32",
    "pairwise_tree_reduce_fp32",
    "validate_wan_tp_config",
    "wan_tp_column_parallel_linear",
    "wan_tp_rmsnorm",
    "wan_tp_row_parallel_linear",
]
