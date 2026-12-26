# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""QW4-32: Deterministic FSDP2 full-shard reduce-scatter and MoE EP for Qwen4-35B-A3B.

This module implements the WS2 distributed semantics required by RL-Kernel #923
(QW4-32):

1. Deterministic FSDP2 full-shard parameter all-gather and gradient reduce-scatter
   (cf. VeOmni #1506) reusing :mod:`rl_engine.distributed.algorithms.collectives`
   with pure-FP32 fixed-order SUM + explicit ``gradient_divide_factor``
   post-division (avoiding BF16 PreMulSum and skipping duplicate post-division
   on singleton extra-parallel shard axes), single cast point from unrounded
   pure-FP32 Knuth TwoSum compensated ``(main_grad, main_grad_lo)`` buffers,
   frozen parameter exclusion (e.g. Qwen4 frozen PLE tables), and two-sided
   fail-closed handshakes on all distributed constructors and operations.
   Note: equal power-of-two splits are bit-identical for all finite inputs;
   uneven splits using compensated FP32 ``(hi, lo)`` preserve ~48-bit
   significand dynamic range (exact on ``[2**24, 1, 1, -2**24]`` across
   ``[1, 3]``/``[3, 1]``/``[2, 2]``/``[4]``), not arbitrary exponent gaps
   exceeding 48 bits such as ``2**60 + 1``. Native PyTorch ``FSDPModule``
   comm-hook and 2D HSDP ``DeviceMesh`` wiring require the live VeOmni runtime.
2. Deterministic MoE Expert Parallelism (EP) dispatch/combine with canonical
   ``(token_idx, slot_idx)`` ordering, fixed slot-order FP32 combine, empty-rank
   and empty-expert handling (including ``inputs.requires_grad=False``), model
   ownership vs process-group validation, two-sided fail-closed handshakes on
   forward and backward boundaries, and deterministic backward pass.
3. Explicit vLLM vs VeOmni/FSDP2+EP expert ownership layout export, strict
   validation (routed experts with TP metadata + shared expert replication),
   and fail-closed parity checking.
4. A reduced Qwen4-35B-A3B MoE block (softmax top-8 router, SwiGLU routed
   experts, sigmoid-gated shared expert, frozen PLE parameter, and vocab head)
   supporting bitwise WS=1 vs WS=2/4 verification across FSDP2-only, EP-only,
   and combined FSDP2+EP topologies in FP32 and BF16.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from rl_engine.distributed.algorithms.collectives import (
    DeterministicCollective,
    RCCLDeterministicCollective,
    TorchDistributedDeterministicCollective,
)
from rl_engine.models.qwen4.spec import OFFICIAL_FINGERPRINT

CONTRACT_VERSION = "qwen4_ws2_fsdp2_ep.v1"

QWEN4_NUM_EXPERTS: int = int(OFFICIAL_FINGERPRINT["num_experts"])
QWEN4_TOP_K: int = int(OFFICIAL_FINGERPRINT["num_experts_per_tok"])
QWEN4_HIDDEN_SIZE: int = int(OFFICIAL_FINGERPRINT["hidden_size"])
QWEN4_MOE_INTERMEDIATE_SIZE: int = int(OFFICIAL_FINGERPRINT["moe_intermediate_size"])
QWEN4_SHARED_EXPERT_INTERMEDIATE_SIZE: int = int(
    OFFICIAL_FINGERPRINT["shared_expert_intermediate_size"]
)
QWEN4_NUM_HIDDEN_LAYERS: int = int(OFFICIAL_FINGERPRINT["num_hidden_layers"])
QWEN4_PLE_LAYER_IDS: tuple[int, ...] = tuple(int(x) for x in OFFICIAL_FINGERPRINT["ple_layer_ids"])

SUPPORTED_REDUCTION_ORDERS: tuple[str, ...] = ("balanced_rank_tree", "rank_ascending")
SUPPORTED_DTYPES: tuple[torch.dtype, ...] = (torch.float32, torch.bfloat16, torch.float16)
VALID_SHARED_EXPERT_MODES: tuple[str, ...] = ("replicated", "tp_sharded")
_INTEGER_DTYPES: tuple[torch.dtype, ...] = (
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)
_TREE_WORLD_SIZES: tuple[int, ...] = (1, 2, 4, 8)
_DEFAULT_MAX_COLLECTIVE_BYTES = 64 * 1024 * 1024


class Qwen4DistributedContractError(ValueError):
    """Fail-closed contract violation in Qwen4 WS2 FSDP2/EP semantics."""


# --------------------------------------------------------------------------- #
# Deterministic hashing & provenance helpers
# --------------------------------------------------------------------------- #


def _canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )


def compute_route_hash(topk_ids: torch.Tensor, topk_weights: torch.Tensor) -> str:
    """Compute a deterministic SHA-256 fingerprint of routing IDs and weights."""
    if not isinstance(topk_ids, torch.Tensor) or not isinstance(topk_weights, torch.Tensor):
        raise Qwen4DistributedContractError("topk_ids and topk_weights must be torch.Tensor")
    if topk_ids.dim() != 2 or topk_weights.dim() != 2:
        raise Qwen4DistributedContractError(
            f"topk_ids and topk_weights must be 2D, got {tuple(topk_ids.shape)} "
            f"and {tuple(topk_weights.shape)}"
        )
    if topk_ids.shape != topk_weights.shape:
        raise Qwen4DistributedContractError(
            f"topk_ids shape {tuple(topk_ids.shape)} != topk_weights shape "
            f"{tuple(topk_weights.shape)}"
        )
    if topk_ids.dtype not in _INTEGER_DTYPES:
        raise Qwen4DistributedContractError(
            f"topk_ids must have an integer dtype, got {topk_ids.dtype}"
        )
    if topk_weights.dtype not in SUPPORTED_DTYPES:
        raise Qwen4DistributedContractError(
            f"topk_weights must have a supported floating dtype, got {topk_weights.dtype}"
        )
    ids_cpu = topk_ids.detach().to(device="cpu", dtype=torch.int64).contiguous()
    weights_cpu = topk_weights.detach().to(device="cpu", dtype=torch.float32).contiguous()
    hasher = hashlib.sha256()
    hasher.update(f"shape={tuple(ids_cpu.shape)};".encode("ascii"))
    hasher.update(ids_cpu.numpy().tobytes())
    hasher.update(weights_cpu.numpy().tobytes())
    return hasher.hexdigest()


def raw_tensor_equal(lhs: torch.Tensor, rhs: torch.Tensor) -> bool:
    """Bitwise equality including NaN/signed-zero bit patterns."""
    if lhs.shape != rhs.shape or lhs.dtype != rhs.dtype or lhs.device != rhs.device:
        return False
    lhs_bytes = lhs.detach().contiguous().view(torch.uint8)
    rhs_bytes = rhs.detach().contiguous().view(torch.uint8)
    return bool(torch.equal(lhs_bytes, rhs_bytes))


def zero_main_grads(module: nn.Module) -> None:
    """Clear both ``param.grad`` and FP32 ``main_grad`` / ``main_grad_lo`` buffers."""
    for param in module.parameters():
        param.grad = None
        if hasattr(param, "main_grad"):
            param.main_grad = None  # type: ignore[attr-defined]
        if hasattr(param, "main_grad_lo"):
            param.main_grad_lo = None  # type: ignore[attr-defined]


@dataclass(frozen=True)
class Qwen4WS2Provenance:
    """Structured provenance record for QW4-32 FSDP2 + EP execution."""

    dp_size: int
    fsdp_size: int
    ep_size: int
    reduction_order: str
    accum_dtype: str
    param_dtype: str
    ownership_sha256: str
    route_hash: str
    fallback_used: bool = False
    contract_version: str = CONTRACT_VERSION
    frozen_param_names: tuple[str, ...] = ()
    executed_ranks: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.fallback_used:
            raise Qwen4DistributedContractError(
                "silent non-deterministic fallback is forbidden in QW4-32"
            )
        if self.reduction_order not in SUPPORTED_REDUCTION_ORDERS:
            raise Qwen4DistributedContractError(
                f"unsupported reduction_order {self.reduction_order!r}; "
                f"expected one of {SUPPORTED_REDUCTION_ORDERS}"
            )
        if self.accum_dtype != "float32":
            raise Qwen4DistributedContractError(
                f"QW4-32 requires float32 accumulation, got {self.accum_dtype!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_version": self.contract_version,
            "topology": {
                "dp": self.dp_size,
                "fsdp": self.fsdp_size,
                "ep": self.ep_size,
            },
            "reduction_order": self.reduction_order,
            "accum_dtype": self.accum_dtype,
            "param_dtype": self.param_dtype,
            "ownership_sha256": self.ownership_sha256,
            "route_hash": self.route_hash,
            "fallback_used": self.fallback_used,
            "frozen_param_names": list(self.frozen_param_names),
            "executed_ranks": list(self.executed_ranks),
        }


# --------------------------------------------------------------------------- #
# Pure-FP32 Knuth TwoSum compensated arithmetic & batch-invariant linear
# --------------------------------------------------------------------------- #


def _two_sum_fp32(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Error-free Knuth TwoSum in pure float32: exact ``a + b = s + e``."""
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


def _dd_add_fp32(
    a_hi: torch.Tensor,
    a_lo: torch.Tensor,
    b_hi: torch.Tensor,
    b_lo: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compensated double-float ``(hi, lo)`` addition in pure float32 (~48-bit significand)."""
    s, e = _two_sum_fp32(a_hi, b_hi)
    e = e + (a_lo + b_lo)
    return _two_sum_fp32(s, e)


def _compensated_balanced_tree_sum_dim0(
    hi: torch.Tensor, lo: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduce dim 0 with a fixed balanced binary tree in pure-FP32 TwoSum arithmetic."""
    if hi.size(0) == 0:
        z = torch.zeros(hi.shape[1:], dtype=torch.float32, device=hi.device)
        return z, torch.zeros_like(z)
    cur_hi = hi.float().contiguous()
    cur_lo = lo.float().contiguous()
    while cur_hi.size(0) > 1:
        n = cur_hi.size(0)
        pairs = n // 2
        p_hi, p_lo = _dd_add_fp32(
            cur_hi[0 : 2 * pairs : 2],
            cur_lo[0 : 2 * pairs : 2],
            cur_hi[1 : 2 * pairs : 2],
            cur_lo[1 : 2 * pairs : 2],
        )
        if n % 2 == 1:
            cur_hi = torch.cat([p_hi, cur_hi[-1:]], dim=0)
            cur_lo = torch.cat([p_lo, cur_lo[-1:]], dim=0)
        else:
            cur_hi = p_hi
            cur_lo = p_lo
    return cur_hi[0], cur_lo[0]


def _compensated_sequential_sum_dim0(
    hi: torch.Tensor, lo: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduce dim 0 in ascending order 0 -> N-1 in pure-FP32 TwoSum arithmetic."""
    acc_hi = torch.zeros(hi.shape[1:], dtype=torch.float32, device=hi.device)
    acc_lo = torch.zeros(hi.shape[1:], dtype=torch.float32, device=hi.device)
    h_fp32 = hi.float()
    l_fp32 = lo.float()
    for idx in range(h_fp32.size(0)):
        acc_hi, acc_lo = _dd_add_fp32(acc_hi, acc_lo, h_fp32[idx], l_fp32[idx])
    return acc_hi, acc_lo


def _sequential_sum_dim0(tensor: torch.Tensor) -> torch.Tensor:
    """Reduce dim 0 strictly in ascending index order 0 -> N-1 in FP32."""
    acc = torch.zeros(tensor.shape[1:], dtype=torch.float32, device=tensor.device)
    t_fp32 = tensor.float()
    for idx in range(t_fp32.size(0)):
        acc = acc + t_fp32[idx]
    return acc


def _row_sigmoid(x: torch.Tensor) -> torch.Tensor:
    """Batch-size-invariant sigmoid evaluated per row (avoids CPU SIMD width drift)."""
    if x.size(0) == 0:
        return torch.empty_like(x)
    return torch.cat([torch.sigmoid(x[i : i + 1]) for i in range(x.size(0))], dim=0)


def _row_silu(x: torch.Tensor) -> torch.Tensor:
    """Batch-size-invariant SiLU evaluated per row (avoids CPU SIMD width drift)."""
    if x.size(0) == 0:
        return torch.empty_like(x)
    return torch.cat([F.silu(x[i : i + 1]) for i in range(x.size(0))], dim=0)


def _canonical_row_linear_fp32(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Batch-size-invariant ``x @ weight.T`` computed row-by-row in FP32."""
    x_fp32 = x.float().contiguous()
    w_t = weight.float().t().contiguous()
    if x_fp32.size(0) == 0:
        return torch.empty((0, weight.size(0)), dtype=torch.float32, device=x.device)
    rows = [torch.matmul(x_fp32[i : i + 1], w_t) for i in range(x_fp32.size(0))]
    return torch.cat(rows, dim=0)


def _accumulate_compensated_main_grad(
    owner: nn.Parameter,
    slice_index: int | None,
    dw_hi: torch.Tensor,
    dw_lo: torch.Tensor,
) -> None:
    """Accumulate pure-FP32 compensated ``(main_grad, main_grad_lo)`` onto ``owner``.

    Uses pure-FP32 Knuth TwoSum (no FP64), preserving ~48 bits of significand
    across FP32-only collectives so BF16 parameters avoid premature rounding
    and uneven splits within 48-bit dynamic range match WS=1 bitwise.
    """
    existing_hi = getattr(owner, "main_grad", None)
    existing_lo = getattr(owner, "main_grad_lo", None)
    if existing_hi is None or existing_lo is None:
        existing_hi = torch.zeros(owner.shape, dtype=torch.float32, device=owner.device)
        existing_lo = torch.zeros(owner.shape, dtype=torch.float32, device=owner.device)

    if slice_index is None:
        new_hi, new_lo = _dd_add_fp32(existing_hi, existing_lo, dw_hi, dw_lo)
        owner.main_grad = new_hi  # type: ignore[attr-defined]
        owner.main_grad_lo = new_lo  # type: ignore[attr-defined]
    else:
        new_hi, new_lo = _dd_add_fp32(
            existing_hi[slice_index], existing_lo[slice_index], dw_hi, dw_lo
        )
        existing_hi[slice_index] = new_hi
        existing_lo[slice_index] = new_lo
        owner.main_grad = existing_hi  # type: ignore[attr-defined]
        owner.main_grad_lo = existing_lo  # type: ignore[attr-defined]


class _BatchInvariantLinearFn(torch.autograd.Function):
    """Batch-invariant linear layer with pure-FP32 compensated ``main_grad``."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        reduction_order: str,
        out_dtype: torch.dtype,
        main_grad_owner: tuple[nn.Parameter, int | None] | None,
    ) -> torch.Tensor:
        ctx.save_for_backward(x, weight)
        ctx.reduction_order = reduction_order
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        ctx.main_grad_owner = main_grad_owner
        y_fp32 = _canonical_row_linear_fp32(x, weight)
        return y_fp32.to(out_dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        x, weight = ctx.saved_tensors
        grad_out_fp32 = grad_out.float().contiguous()
        x_fp32 = x.float().contiguous()
        w_fp32 = weight.float().contiguous()

        grad_x: torch.Tensor | None = None
        if ctx.needs_input_grad[0]:
            if grad_out_fp32.size(0) == 0:
                grad_x = torch.empty_like(x)
            else:
                dx_rows = [
                    torch.matmul(grad_out_fp32[i : i + 1], w_fp32)
                    for i in range(grad_out_fp32.size(0))
                ]
                grad_x = torch.cat(dx_rows, dim=0).to(ctx.x_dtype)

        grad_w: torch.Tensor | None = None
        if ctx.needs_input_grad[1]:
            if grad_out_fp32.size(0) == 0:
                dw_hi = torch.zeros(weight.shape, dtype=torch.float32, device=weight.device)
                dw_lo = torch.zeros_like(dw_hi)
            else:
                per_token_dw = grad_out_fp32.unsqueeze(2) * x_fp32.unsqueeze(1)
                zeros_lo = torch.zeros_like(per_token_dw)
                if ctx.reduction_order == "balanced_rank_tree":
                    dw_hi, dw_lo = _compensated_balanced_tree_sum_dim0(per_token_dw, zeros_lo)
                else:
                    dw_hi, dw_lo = _compensated_sequential_sum_dim0(per_token_dw, zeros_lo)

            if ctx.main_grad_owner is not None:
                owner_param, slice_idx = ctx.main_grad_owner
                _accumulate_compensated_main_grad(owner_param, slice_idx, dw_hi, dw_lo)

            grad_w = (dw_hi + dw_lo).to(ctx.w_dtype)

        return grad_x, grad_w, None, None, None


def batch_invariant_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    reduction_order: str = "balanced_rank_tree",
    out_dtype: torch.dtype | None = None,
    main_grad_owner: tuple[nn.Parameter, int | None] | None = None,
) -> torch.Tensor:
    """Apply a batch-invariant linear projection with pure-FP32 ``main_grad``."""
    if reduction_order not in SUPPORTED_REDUCTION_ORDERS:
        raise Qwen4DistributedContractError(f"unsupported reduction_order {reduction_order!r}")
    target_dtype = x.dtype if out_dtype is None else out_dtype
    owner = (
        main_grad_owner
        if main_grad_owner is not None
        else ((weight, None) if isinstance(weight, nn.Parameter) else None)
    )
    return _BatchInvariantLinearFn.apply(x, weight, reduction_order, target_dtype, owner)


# --------------------------------------------------------------------------- #
# Unified two-sided pre-transport handshake
# --------------------------------------------------------------------------- #


def _two_sided_handshake(
    group: dist.ProcessGroup | None,
    *,
    local_ok: bool,
    local_error: str | None,
    signature: dict[str, Any] | None,
    context: str,
    aux_payload: dict[str, Any] | None = None,
) -> tuple[tuple[int, ...], list[dict[str, Any]]]:
    """Exchange validation status and contract signature across all ranks in ``group``.

    Every rank enters this single collective BEFORE data transport. If ANY rank
    failed local validation (``local_ok=False``) OR peer signatures disagree,
    ALL ranks raise :class:`Qwen4DistributedContractError` simultaneously with
    zero transport hang or peer timeout.
    """
    if group is None:
        if not local_ok:
            raise Qwen4DistributedContractError(f"{context}: {local_error}")
        return (0,), [aux_payload or {}]

    if not dist.is_available() or not dist.is_initialized():
        raise Qwen4DistributedContractError(
            f"{context}: torch.distributed must be initialized when group is provided"
        )
    world_size = int(dist.get_world_size(group=group))
    rank = int(dist.get_rank(group=group))
    local_record = {
        "rank": rank,
        "ok": bool(local_ok),
        "error": local_error,
        "signature": signature if local_ok else None,
        "aux": aux_payload if local_ok else None,
    }
    gathered: list[dict[str, Any] | None] = [None] * world_size
    dist.all_gather_object(gathered, local_record, group=group)
    if any(item is None for item in gathered):
        raise Qwen4DistributedContractError(f"{context}: incomplete handshake payload")

    records = [item for item in gathered if item is not None]
    ranks = tuple(sorted(int(r["rank"]) for r in records))
    expected_ranks = tuple(range(world_size))
    if ranks != expected_ranks:
        raise Qwen4DistributedContractError(
            f"{context}: executed ranks {ranks} != expected {expected_ranks}"
        )

    failures = [(int(r["rank"]), r["error"]) for r in records if not r["ok"]]
    if failures:
        raise Qwen4DistributedContractError(
            f"{context}: fail-closed peer validation error(s): {failures!r}"
        )

    reference = records[0]["signature"]
    mismatches = [(int(r["rank"]), r["signature"]) for r in records if r["signature"] != reference]
    if mismatches:
        raise Qwen4DistributedContractError(
            f"{context}: rank signature mismatch against rank 0 ({reference!r}): {mismatches!r}"
        )

    ordered_aux = [r["aux"] or {} for r in sorted(records, key=lambda x: int(x["rank"]))]
    return ranks, ordered_aux


def _compute_post_scale(
    *,
    world_size: int,
    scale: float,
    gradient_divide_factor: float | None,
    is_singleton_extra_parallel_axis: bool,
) -> float:
    """Compute effective VeOmni #1506 post-division scale after SUM."""
    if not isinstance(scale, (int, float)) or isinstance(scale, bool) or not math.isfinite(scale):
        raise Qwen4DistributedContractError(f"scale must be finite, got {scale!r}")
    if gradient_divide_factor is None:
        return float(scale)
    if (
        not isinstance(gradient_divide_factor, (int, float))
        or isinstance(gradient_divide_factor, bool)
        or not math.isfinite(gradient_divide_factor)
        or gradient_divide_factor <= 0.0
    ):
        raise Qwen4DistributedContractError(
            f"gradient_divide_factor must be finite and positive, got {gradient_divide_factor!r}"
        )
    if world_size == 1 and is_singleton_extra_parallel_axis:
        return float(scale)
    return float(scale) / float(gradient_divide_factor)


def _validate_split_counts_and_indices(
    plan: EPDispatchPlan,
    expected_device: torch.device,
) -> None:
    """Validate ``EPDispatchPlan`` split counts and index tensors before transport."""
    ep_size = plan.ownership.ep_size
    if len(plan.send_counts) != ep_size or len(plan.recv_counts) != ep_size:
        raise Qwen4DistributedContractError(
            f"plan split counts length mismatch: send={len(plan.send_counts)}, "
            f"recv={len(plan.recv_counts)}, ep_size={ep_size}"
        )
    for c in plan.send_counts:
        if type(c) is not int or c < 0:
            raise Qwen4DistributedContractError(f"invalid send_count {c!r}")
    for c in plan.recv_counts:
        if type(c) is not int or c < 0:
            raise Qwen4DistributedContractError(f"invalid recv_count {c!r}")
    if not isinstance(plan.send_token_indices, torch.Tensor) or plan.send_token_indices.dim() != 1:
        raise Qwen4DistributedContractError("plan.send_token_indices must be a 1D tensor")
    if plan.send_token_indices.dtype != torch.int64:
        raise Qwen4DistributedContractError(
            f"plan.send_token_indices must be int64, got {plan.send_token_indices.dtype}"
        )
    if plan.send_token_indices.device != expected_device:
        raise Qwen4DistributedContractError("plan.send_token_indices device mismatch")
    if not isinstance(plan.send_slot_indices, torch.Tensor) or plan.send_slot_indices.dim() != 1:
        raise Qwen4DistributedContractError("plan.send_slot_indices must be a 1D tensor")
    if plan.send_slot_indices.dtype != torch.int64:
        raise Qwen4DistributedContractError(
            f"plan.send_slot_indices must be int64, got {plan.send_slot_indices.dtype}"
        )
    if plan.send_slot_indices.shape != plan.send_token_indices.shape:
        raise Qwen4DistributedContractError(
            "plan send_token_indices and send_slot_indices mismatch"
        )
    expected_send = plan.num_local_tokens * plan.top_k
    if sum(plan.send_counts) != expected_send or plan.send_token_indices.numel() != expected_send:
        raise Qwen4DistributedContractError(
            f"plan send_counts sum ({sum(plan.send_counts)}) or index len "
            f"({plan.send_token_indices.numel()}) != num_local_tokens*top_k ({expected_send})"
        )
    if plan.send_token_indices.numel() > 0:
        t_min = int(plan.send_token_indices.min().item())
        t_max = int(plan.send_token_indices.max().item())
        if t_min < 0 or t_max >= plan.num_local_tokens:
            raise Qwen4DistributedContractError(
                f"plan.send_token_indices out of bounds [0, {plan.num_local_tokens}): "
                f"min={t_min}, max={t_max}"
            )
        s_min = int(plan.send_slot_indices.min().item())
        s_max = int(plan.send_slot_indices.max().item())
        if s_min < 0 or s_max >= plan.top_k:
            raise Qwen4DistributedContractError(
                f"plan.send_slot_indices out of bounds [0, {plan.top_k}): "
                f"min={s_min}, max={s_max}"
            )


def _verify_cross_rank_split_matrix(peer_aux: list[dict[str, Any]], context: str) -> None:
    """Verify every rank's ``send_counts[dst]`` equals ``peer[dst].recv_counts[src]``."""
    ep_size = len(peer_aux)
    for src in range(ep_size):
        s_counts = peer_aux[src].get("send_counts")
        for dst in range(ep_size):
            r_counts = peer_aux[dst].get("recv_counts")
            if s_counts is None or r_counts is None or s_counts[dst] != r_counts[src]:
                raise Qwen4DistributedContractError(
                    f"{context}: cross-rank split mismatch src={src} dst={dst}: "
                    f"send={s_counts[dst] if s_counts else None} != "
                    f"recv={r_counts[src] if r_counts else None}"
                )


# --------------------------------------------------------------------------- #
# 1. Deterministic FSDP2 Full-Shard Reduce-Scatter & All-Gather (VeOmni #1506)
# --------------------------------------------------------------------------- #


class DeterministicFSDP2Collective:
    """Fail-closed FSDP2 deterministic collective adapter.

    Reuses :class:`DeterministicCollective` (CUDA IPC fixed-tree) or
    :class:`RCCLDeterministicCollective` (ROCm) on accelerators, and
    :class:`TorchDistributedDeterministicCollective` on CPU/Gloo.

    All constructor validations execute BEFORE the two-sided handshake and
    before instantiating any underlying collective, so unilateral invalid
    arguments fail closed symmetrically across all ranks.
    """

    def __init__(
        self,
        group: dist.ProcessGroup | None = None,
        *,
        device: torch.device | str | int | None = None,
        reduction_order: str = "balanced_rank_tree",
        max_size_bytes: int = _DEFAULT_MAX_COLLECTIVE_BYTES,
        allow_non_deterministic_fallback: bool = False,
    ) -> None:
        self.group = group
        self.fallback_used = False
        self._collective: Any = None

        if group is None:
            self.rank = 0
            self.world_size = 1
            backend = "single"
        else:
            if not dist.is_available() or not dist.is_initialized():
                raise Qwen4DistributedContractError(
                    "torch.distributed must be initialized before creating "
                    "DeterministicFSDP2Collective"
                )
            self.rank = int(dist.get_rank(group=group))
            self.world_size = int(dist.get_world_size(group=group))
            backend = str(dist.get_backend(group)).lower()

        local_error: str | None = None
        signature: dict[str, Any] | None = None
        resolved_device = torch.device("cpu")

        try:
            if allow_non_deterministic_fallback:
                raise Qwen4DistributedContractError(
                    "allow_non_deterministic_fallback=True is forbidden; "
                    "QW4-32 requires deterministic FSDP2 collectives"
                )
            if reduction_order not in SUPPORTED_REDUCTION_ORDERS:
                raise Qwen4DistributedContractError(
                    f"unsupported reduction_order {reduction_order!r}; "
                    f"expected one of {SUPPORTED_REDUCTION_ORDERS}"
                )
            if type(max_size_bytes) is not int or max_size_bytes <= 0:
                raise Qwen4DistributedContractError(
                    f"max_size_bytes must be a positive int, got {max_size_bytes!r}"
                )
            if (
                group is not None
                and reduction_order == "balanced_rank_tree"
                and self.world_size not in _TREE_WORLD_SIZES
            ):
                raise Qwen4DistributedContractError(
                    f"balanced_rank_tree requires world_size in {_TREE_WORLD_SIZES}, "
                    f"got {self.world_size}"
                )

            if device is None:
                if group is None:
                    resolved_device = torch.device("cpu")
                elif torch.cuda.is_available():
                    resolved_device = torch.device("cuda", torch.cuda.current_device())
                else:
                    resolved_device = torch.device("cpu")
            elif isinstance(device, bool):
                raise Qwen4DistributedContractError(f"invalid device {device!r}")
            elif isinstance(device, int):
                resolved_device = torch.device("cuda", device)
            elif isinstance(device, (str, torch.device)):
                resolved_device = torch.device(device)
            else:
                raise Qwen4DistributedContractError(
                    f"device must be None, int, str, or torch.device, got {type(device).__name__}"
                )

            if group is not None:
                if resolved_device.type == "cuda":
                    if not torch.cuda.is_available():
                        raise Qwen4DistributedContractError(
                            "CUDA device requested but CUDA is unavailable"
                        )
                elif resolved_device.type == "cpu":
                    if backend != "gloo":
                        raise Qwen4DistributedContractError(
                            f"CPU deterministic collectives require the 'gloo' backend, "
                            f"got {backend!r}"
                        )
                else:
                    raise Qwen4DistributedContractError(
                        f"unsupported device type {resolved_device.type!r} for QW4-32 FSDP2"
                    )

            signature = {
                "contract_version": CONTRACT_VERSION,
                "op": "fsdp2_init",
                "world_size": self.world_size,
                "reduction_order": reduction_order,
                "device_type": resolved_device.type,
                "max_size_bytes": int(max_size_bytes),
            }
        except Exception as exc:
            local_error = f"{type(exc).__name__}: {exc}"

        # Synchronize validation status BEFORE constructing any underlying collective.
        _two_sided_handshake(
            group,
            local_ok=(local_error is None),
            local_error=local_error,
            signature=signature,
            context="DeterministicFSDP2Collective.__init__",
        )

        self.reduction_order = reduction_order
        self.max_size_bytes = int(max_size_bytes)
        self.device = resolved_device

        if group is None:
            self.backend_id = "single_rank_exact"
            return

        if self.device.type == "cuda":
            if getattr(torch.version, "hip", None) is not None:
                self._collective = RCCLDeterministicCollective(
                    group=group,
                    device=self.device,
                    max_size_bytes=self.max_size_bytes,
                )
            else:
                self._collective = DeterministicCollective(
                    group=group,
                    device=self.device,
                    max_size_bytes=self.max_size_bytes,
                )
            self.backend_id = str(getattr(self._collective, "backend_id", "cuda_ipc_fixed_tree"))
        elif self.world_size in _TREE_WORLD_SIZES:
            self._collective = TorchDistributedDeterministicCollective(
                group=group,
                device=self.device,
                max_size_bytes=self.max_size_bytes,
            )
            self.backend_id = self._collective.backend_id
        else:
            self._collective = None
            self.backend_id = "gloo_all_gather_rank_ascending"

    def close(self) -> None:
        if self._collective is not None:
            self._collective.close()

    def __enter__(self) -> DeterministicFSDP2Collective:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def all_gather_1d(
        self,
        local_shard: torch.Tensor,
        *,
        unpadded_numel: int | None = None,
    ) -> torch.Tensor:
        """Exact rank-ordered 1D full-shard all-gather with optional unpadding."""
        local_error: str | None = None
        signature: dict[str, Any] | None = None
        try:
            if not isinstance(local_shard, torch.Tensor):
                raise Qwen4DistributedContractError(
                    f"all_gather_1d expects a torch.Tensor, got {type(local_shard).__name__}"
                )
            if local_shard.dim() != 1:
                raise Qwen4DistributedContractError(
                    f"all_gather_1d expects a 1D shard, got shape {tuple(local_shard.shape)}"
                )
            if local_shard.dtype not in SUPPORTED_DTYPES:
                raise Qwen4DistributedContractError(
                    f"unsupported FSDP2 dtype {local_shard.dtype}; "
                    f"expected one of {SUPPORTED_DTYPES}"
                )
            if local_shard.device != self.device:
                raise Qwen4DistributedContractError(
                    f"shard device {local_shard.device} != collective device {self.device}"
                )
            total_gathered = int(local_shard.numel()) * self.world_size
            if unpadded_numel is not None and (
                type(unpadded_numel) is not int
                or unpadded_numel < 0
                or unpadded_numel > total_gathered
            ):
                raise Qwen4DistributedContractError(
                    f"invalid unpadded_numel={unpadded_numel} for gathered size {total_gathered}"
                )
            signature = {
                "contract_version": CONTRACT_VERSION,
                "op": "fsdp2_all_gather_1d",
                "shard_numel": int(local_shard.numel()),
                "dtype": str(local_shard.dtype),
                "unpadded_numel": unpadded_numel,
            }
        except Exception as exc:
            local_error = f"{type(exc).__name__}: {exc}"

        _two_sided_handshake(
            self.group,
            local_ok=(local_error is None),
            local_error=local_error,
            signature=signature,
            context="DeterministicFSDP2Collective.all_gather_1d",
        )

        shard_contig = local_shard.contiguous()
        if self.world_size == 1:
            gathered = shard_contig.clone()
        elif self._collective is not None:
            gathered = self._collective.all_gather(shard_contig, validate_signature=False)
        else:
            parts = [torch.empty_like(shard_contig) for _ in range(self.world_size)]
            dist.all_gather(parts, shard_contig, group=self.group)
            gathered = torch.cat(parts, dim=0)

        if unpadded_numel is not None:
            return gathered[:unpadded_numel].contiguous()
        return gathered

    def reduce_scatter_1d(
        self,
        full_grad: torch.Tensor,
        *,
        target_dtype: torch.dtype | None = None,
        scale: float = 1.0,
        gradient_divide_factor: float | None = None,
        is_singleton_extra_parallel_axis: bool = False,
        check_finite: bool = True,
    ) -> torch.Tensor:
        """Deterministic pure-FP32 SUM reduce-scatter with VeOmni #1506 post-division."""
        local_error: str | None = None
        signature: dict[str, Any] | None = None
        out_dtype: torch.dtype = torch.float32
        orig_numel = 0
        padded_numel = 0
        shard_numel = 0
        effective_scale = 1.0

        try:
            if not isinstance(full_grad, torch.Tensor):
                raise Qwen4DistributedContractError(
                    f"reduce_scatter_1d expects a torch.Tensor, got {type(full_grad).__name__}"
                )
            if full_grad.dim() != 1:
                raise Qwen4DistributedContractError(
                    f"reduce_scatter_1d expects a 1D tensor, got shape {tuple(full_grad.shape)}"
                )
            if full_grad.dtype not in SUPPORTED_DTYPES:
                raise Qwen4DistributedContractError(
                    f"unsupported FSDP2 grad dtype {full_grad.dtype}; "
                    f"expected one of {SUPPORTED_DTYPES}"
                )
            out_dtype = full_grad.dtype if target_dtype is None else target_dtype
            if out_dtype not in SUPPORTED_DTYPES:
                raise Qwen4DistributedContractError(
                    f"unsupported target_dtype {out_dtype}; expected one of {SUPPORTED_DTYPES}"
                )
            if full_grad.device != self.device:
                raise Qwen4DistributedContractError(
                    f"grad device {full_grad.device} != collective device {self.device}"
                )
            if check_finite and not bool(torch.isfinite(full_grad).all()):
                raise Qwen4DistributedContractError(
                    "non-finite gradient detected before reduce-scatter"
                )
            effective_scale = _compute_post_scale(
                world_size=self.world_size,
                scale=scale,
                gradient_divide_factor=gradient_divide_factor,
                is_singleton_extra_parallel_axis=is_singleton_extra_parallel_axis,
            )
            orig_numel = int(full_grad.numel())
            padded_numel = ((orig_numel + self.world_size - 1) // self.world_size) * self.world_size
            shard_numel = padded_numel // self.world_size
            signature = {
                "contract_version": CONTRACT_VERSION,
                "op": "fsdp2_reduce_scatter_1d",
                "orig_numel": orig_numel,
                "padded_numel": padded_numel,
                "input_dtype": str(full_grad.dtype),
                "target_dtype": str(out_dtype),
                "reduction_order": self.reduction_order,
                "effective_scale": effective_scale,
            }
        except Exception as exc:
            local_error = f"{type(exc).__name__}: {exc}"

        _two_sided_handshake(
            self.group,
            local_ok=(local_error is None),
            local_error=local_error,
            signature=signature,
            context="DeterministicFSDP2Collective.reduce_scatter_1d",
        )

        fp32_full = full_grad.detach().to(dtype=torch.float32).contiguous()
        if padded_numel > orig_numel:
            pad = torch.zeros(padded_numel - orig_numel, dtype=torch.float32, device=self.device)
            fp32_padded = torch.cat([fp32_full, pad], dim=0)
        else:
            fp32_padded = fp32_full

        if self.world_size == 1:
            shard_fp32 = fp32_padded.clone()
        elif self.reduction_order == "balanced_rank_tree":
            assert self._collective is not None
            shard_fp32 = self._collective.reduce_scatter(fp32_padded, validate_signature=False)
        else:
            if self._collective is not None:
                gathered = self._collective.all_gather(fp32_padded, validate_signature=False)
            else:
                parts = [torch.empty_like(fp32_padded) for _ in range(self.world_size)]
                dist.all_gather(parts, fp32_padded, group=self.group)
                gathered = torch.cat(parts, dim=0)
            rank_view = gathered.view(self.world_size, padded_numel)
            begin = self.rank * shard_numel
            local_slice = rank_view[:, begin : begin + shard_numel]
            shard_fp32 = _sequential_sum_dim0(local_slice)

        if effective_scale != 1.0:
            shard_fp32 = shard_fp32 * float(effective_scale)

        return shard_fp32.to(dtype=out_dtype).contiguous()

    def reduce_scatter_1d_compensated(
        self,
        full_grad_hi: torch.Tensor,
        full_grad_lo: torch.Tensor,
        *,
        target_dtype: torch.dtype,
        scale: float = 1.0,
        gradient_divide_factor: float | None = None,
        is_singleton_extra_parallel_axis: bool = False,
        check_finite: bool = True,
    ) -> torch.Tensor:
        """Pure-FP32 Knuth TwoSum compensated ``(hi, lo)`` reduce-scatter.

        Transports and accumulates strictly in ``torch.float32`` (~48-bit
        compensated significand), applies VeOmni #1506 post-division, and
        performs a single cast to ``target_dtype``.
        """
        local_error: str | None = None
        signature: dict[str, Any] | None = None
        orig_numel = 0
        padded_numel = 0
        shard_numel = 0
        effective_scale = 1.0

        try:
            if not isinstance(full_grad_hi, torch.Tensor) or not isinstance(
                full_grad_lo, torch.Tensor
            ):
                raise Qwen4DistributedContractError(
                    "reduce_scatter_1d_compensated expects torch.Tensor (hi, lo)"
                )
            if full_grad_hi.dim() != 1 or full_grad_lo.dim() != 1:
                raise Qwen4DistributedContractError(
                    "reduce_scatter_1d_compensated expects 1D (hi, lo) tensors"
                )
            if full_grad_hi.shape != full_grad_lo.shape:
                raise Qwen4DistributedContractError("compensated (hi, lo) shapes must match")
            if full_grad_hi.dtype != torch.float32 or full_grad_lo.dtype != torch.float32:
                raise Qwen4DistributedContractError(
                    "reduce_scatter_1d_compensated requires float32 (hi, lo) tensors"
                )
            if target_dtype not in SUPPORTED_DTYPES:
                raise Qwen4DistributedContractError(
                    f"unsupported target_dtype {target_dtype}; expected one of {SUPPORTED_DTYPES}"
                )
            if full_grad_hi.device != self.device or full_grad_lo.device != self.device:
                raise Qwen4DistributedContractError(
                    "compensated grads must match collective device"
                )
            if check_finite and (
                not bool(torch.isfinite(full_grad_hi).all())
                or not bool(torch.isfinite(full_grad_lo).all())
            ):
                raise Qwen4DistributedContractError(
                    "non-finite compensated gradient detected before reduce-scatter"
                )
            effective_scale = _compute_post_scale(
                world_size=self.world_size,
                scale=scale,
                gradient_divide_factor=gradient_divide_factor,
                is_singleton_extra_parallel_axis=is_singleton_extra_parallel_axis,
            )
            orig_numel = int(full_grad_hi.numel())
            padded_numel = ((orig_numel + self.world_size - 1) // self.world_size) * self.world_size
            shard_numel = padded_numel // self.world_size
            signature = {
                "contract_version": CONTRACT_VERSION,
                "op": "fsdp2_reduce_scatter_1d_compensated",
                "orig_numel": orig_numel,
                "padded_numel": padded_numel,
                "target_dtype": str(target_dtype),
                "reduction_order": self.reduction_order,
                "effective_scale": effective_scale,
            }
        except Exception as exc:
            local_error = f"{type(exc).__name__}: {exc}"

        _two_sided_handshake(
            self.group,
            local_ok=(local_error is None),
            local_error=local_error,
            signature=signature,
            context="DeterministicFSDP2Collective.reduce_scatter_1d_compensated",
        )

        hi_flat = full_grad_hi.detach().contiguous()
        lo_flat = full_grad_lo.detach().contiguous()
        if padded_numel > orig_numel:
            pad = torch.zeros(padded_numel - orig_numel, dtype=torch.float32, device=self.device)
            hi_pad = torch.cat([hi_flat, pad], dim=0)
            lo_pad = torch.cat([lo_flat, pad], dim=0)
        else:
            hi_pad = hi_flat
            lo_pad = lo_flat

        if self.world_size == 1:
            shard_hi, shard_lo = _two_sum_fp32(hi_pad, lo_pad)
        else:
            if self._collective is not None:
                gathered_hi = self._collective.all_gather(hi_pad, validate_signature=False)
                gathered_lo = self._collective.all_gather(lo_pad, validate_signature=False)
            else:
                hi_parts = [torch.empty_like(hi_pad) for _ in range(self.world_size)]
                lo_parts = [torch.empty_like(lo_pad) for _ in range(self.world_size)]
                dist.all_gather(hi_parts, hi_pad, group=self.group)
                dist.all_gather(lo_parts, lo_pad, group=self.group)
                gathered_hi = torch.cat(hi_parts, dim=0)
                gathered_lo = torch.cat(lo_parts, dim=0)
            begin = self.rank * shard_numel
            hi_slice = gathered_hi.view(self.world_size, padded_numel)[
                :, begin : begin + shard_numel
            ]
            lo_slice = gathered_lo.view(self.world_size, padded_numel)[
                :, begin : begin + shard_numel
            ]
            if self.reduction_order == "balanced_rank_tree":
                shard_hi, shard_lo = _compensated_balanced_tree_sum_dim0(hi_slice, lo_slice)
            else:
                shard_hi, shard_lo = _compensated_sequential_sum_dim0(hi_slice, lo_slice)

        shard_fp32 = shard_hi + shard_lo
        if effective_scale != 1.0:
            shard_fp32 = shard_fp32 * float(effective_scale)

        return shard_fp32.to(dtype=target_dtype).contiguous()


@dataclass(frozen=True)
class FSDP2ParamSpec:
    """Shard layout metadata for one parameter managed by FSDP2."""

    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    orig_numel: int
    padded_numel: int
    shard_numel: int
    is_frozen: bool


class DeterministicFSDP2Sharder:
    """Full-shard FSDP2 parameter manager with deterministic reduce-scatter."""

    def __init__(
        self,
        module: nn.Module,
        collective: DeterministicFSDP2Collective,
        *,
        frozen_param_names: Sequence[str] = (),
        ep_sharded_param_names: Sequence[str] = (),
    ) -> None:
        self.module = module
        self.collective = collective
        self.world_size = collective.world_size
        self.rank = collective.rank
        self.specs: dict[str, FSDP2ParamSpec] = {}
        self.param_shards: dict[str, torch.Tensor] = {}
        self.frozen_param_names: tuple[str, ...] = ()
        self.ep_sharded_param_names: tuple[str, ...] = ()

        local_error: str | None = None
        signature: dict[str, Any] | None = None

        try:
            if not isinstance(module, nn.Module):
                raise Qwen4DistributedContractError(
                    f"module must be an nn.Module, got {type(module).__name__}"
                )

            def _parse_name_sequence(raw: Any, label: str) -> set[str]:
                if raw is None or isinstance(raw, (str, bytes, bytearray)):
                    raise Qwen4DistributedContractError(
                        f"{label} must be a sequence of parameter names, got {type(raw).__name__}"
                    )
                try:
                    items = list(raw)
                except TypeError as exc:
                    raise Qwen4DistributedContractError(
                        f"{label} must be iterable, got {type(raw).__name__}"
                    ) from exc
                for item in items:
                    if not isinstance(item, str) or not item:
                        raise Qwen4DistributedContractError(
                            f"{label} entries must be non-empty strings, got {item!r}"
                        )
                return set(items)

            explicit_frozen = _parse_name_sequence(frozen_param_names, "frozen_param_names")
            explicit_ep = _parse_name_sequence(ep_sharded_param_names, "ep_sharded_param_names")
            named_params = list(module.named_parameters())
            if not named_params:
                raise Qwen4DistributedContractError("module has no parameters to shard")
            all_names = {name for name, _ in named_params}
            unknown_frozen = explicit_frozen - all_names
            if unknown_frozen:
                raise Qwen4DistributedContractError(
                    f"frozen_param_names contains unknown parameters: {sorted(unknown_frozen)}"
                )
            unknown_ep = explicit_ep - all_names
            if unknown_ep:
                raise Qwen4DistributedContractError(
                    f"ep_sharded_param_names contains unknown parameters: {sorted(unknown_ep)}"
                )
            overlap = explicit_frozen & explicit_ep
            if overlap:
                raise Qwen4DistributedContractError(
                    f"parameters cannot be both frozen and EP-sharded: {sorted(overlap)}"
                )

            self.frozen_param_names = tuple(
                sorted(
                    name
                    for name, param in named_params
                    if (not param.requires_grad) or (name in explicit_frozen)
                )
            )
            self.ep_sharded_param_names = tuple(sorted(explicit_ep))
            frozen_set = set(self.frozen_param_names)

            for name, param in named_params:
                if param.dtype not in SUPPORTED_DTYPES:
                    raise Qwen4DistributedContractError(
                        f"parameter {name!r} has unsupported dtype {param.dtype}"
                    )
                if name in explicit_ep:
                    continue
                is_frozen = name in frozen_set
                if is_frozen:
                    param.requires_grad_(False)
                orig_numel = int(param.numel())
                padded_numel = (
                    (orig_numel + self.world_size - 1) // self.world_size
                ) * self.world_size
                shard_numel = padded_numel // self.world_size
                self.specs[name] = FSDP2ParamSpec(
                    name=name,
                    shape=tuple(int(d) for d in param.shape),
                    dtype=param.dtype,
                    orig_numel=orig_numel,
                    padded_numel=padded_numel,
                    shard_numel=shard_numel,
                    is_frozen=is_frozen,
                )
                if not is_frozen:
                    flat = param.detach().reshape(-1).contiguous()
                    if padded_numel > orig_numel:
                        pad = torch.zeros(
                            padded_numel - orig_numel, dtype=param.dtype, device=param.device
                        )
                        flat = torch.cat([flat, pad], dim=0)
                    start = self.rank * shard_numel
                    self.param_shards[name] = flat[start : start + shard_numel].clone()

            signature = {
                "contract_version": CONTRACT_VERSION,
                "op": "fsdp2_sharder_init",
                "specs": [
                    (s.name, s.shape, str(s.dtype), s.orig_numel, s.padded_numel, s.is_frozen)
                    for s in self.specs.values()
                ],
                "ep_sharded_param_names": list(self.ep_sharded_param_names),
            }
        except Exception as exc:
            local_error = f"{type(exc).__name__}: {exc}"

        _two_sided_handshake(
            collective.group,
            local_ok=(local_error is None),
            local_error=local_error,
            signature=signature,
            context="DeterministicFSDP2Sharder.__init__",
        )

    def zero_grad(self) -> None:
        """Clear parameter ``.grad`` and FP32 ``.main_grad`` / ``.main_grad_lo``."""
        zero_main_grads(self.module)

    def all_gather_parameters(self) -> dict[str, torch.Tensor]:
        """Materialize full parameters on the module from local FSDP2 shards."""
        gathered_map: dict[str, torch.Tensor] = {}
        param_dict = dict(self.module.named_parameters())
        with torch.no_grad():
            for name, spec in self.specs.items():
                if spec.is_frozen:
                    gathered_map[name] = param_dict[name].detach()
                    continue
                full_flat = self.collective.all_gather_1d(
                    self.param_shards[name],
                    unpadded_numel=spec.orig_numel,
                )
                full_tensor = full_flat.view(spec.shape)
                param_dict[name].copy_(full_tensor)
                gathered_map[name] = full_tensor
        return gathered_map

    def reduce_scatter_gradients(
        self,
        *,
        scale: float = 1.0,
        gradient_divide_factor: float | None = None,
        is_singleton_extra_parallel_axis: bool = False,
        target_dtype: torch.dtype | None = None,
        main_grads: Mapping[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Deterministically reduce-scatter trainable parameter gradients.

        Validates ALL frozen-param fields (``.grad``, ``.main_grad``,
        ``.main_grad_lo``), explicit ``main_grads`` completeness/dtype/shape,
        and automatic ``(param.main_grad, param.main_grad_lo)`` pair integrity
        BEFORE the two-sided handshake so unilateral errors fail closed on all
        ranks without timeout.
        """
        param_dict = dict(self.module.named_parameters())
        trainable_names = {name for name, spec in self.specs.items() if not spec.is_frozen}
        frozen_names = set(self.frozen_param_names)
        param_modes: dict[str, str] = {}

        def _check_fp32_buffer(
            label: str, buf: Any, spec: FSDP2ParamSpec, dev: torch.device
        ) -> None:
            if not isinstance(buf, torch.Tensor):
                raise Qwen4DistributedContractError(
                    f"{label} must be a torch.Tensor, got {type(buf).__name__}"
                )
            if buf.dtype != torch.float32:
                raise Qwen4DistributedContractError(
                    f"{label} must have dtype torch.float32, got {buf.dtype}"
                )
            if buf.device != dev:
                raise Qwen4DistributedContractError(
                    f"{label} device {buf.device} != parameter device {dev}"
                )
            if buf.numel() != spec.orig_numel or tuple(buf.shape) not in (
                spec.shape,
                (spec.orig_numel,),
            ):
                raise Qwen4DistributedContractError(
                    f"{label} shape {tuple(buf.shape)} does not match "
                    f"parameter shape {spec.shape} (numel={spec.orig_numel})"
                )
            if not bool(torch.isfinite(buf).all()):
                raise Qwen4DistributedContractError(f"{label} contains non-finite values")

        local_error: str | None = None
        signature: dict[str, Any] | None = None
        try:
            _compute_post_scale(
                world_size=self.world_size,
                scale=scale,
                gradient_divide_factor=gradient_divide_factor,
                is_singleton_extra_parallel_axis=is_singleton_extra_parallel_axis,
            )
            for fname in sorted(frozen_names):
                fparam = param_dict[fname]
                if (
                    fparam.grad is not None
                    or getattr(fparam, "main_grad", None) is not None
                    or getattr(fparam, "main_grad_lo", None) is not None
                ):
                    raise Qwen4DistributedContractError(
                        f"frozen parameter {fname!r} unexpectedly received a gradient"
                    )
            if main_grads is not None:
                if not isinstance(main_grads, Mapping):
                    raise Qwen4DistributedContractError(
                        f"main_grads must be a Mapping, got {type(main_grads).__name__}"
                    )
                provided = set(main_grads.keys())
                frozen_overlap = provided & frozen_names
                if frozen_overlap:
                    raise Qwen4DistributedContractError(
                        f"frozen parameter(s) present in main_grads: {sorted(frozen_overlap)}"
                    )
                extra = provided - trainable_names
                if extra:
                    raise Qwen4DistributedContractError(
                        f"unexpected parameter(s) in main_grads: {sorted(extra)}"
                    )
                missing = trainable_names - provided
                if missing:
                    raise Qwen4DistributedContractError(
                        f"missing trainable parameter(s) in main_grads: {sorted(missing)}"
                    )
                for name in sorted(trainable_names):
                    spec = self.specs[name]
                    _check_fp32_buffer(
                        f"main_grads[{name!r}]", main_grads[name], spec, param_dict[name].device
                    )
                    param_modes[name] = "explicit"
            else:
                for name in sorted(trainable_names):
                    spec = self.specs[name]
                    param = param_dict[name]
                    mg = getattr(param, "main_grad", None)
                    mg_lo = getattr(param, "main_grad_lo", None)
                    if (mg is None) != (mg_lo is None):
                        raise Qwen4DistributedContractError(
                            f"partial automatic main_grad pair on {name!r}: "
                            f"main_grad is {'set' if mg is not None else 'None'}, "
                            f"main_grad_lo is {'set' if mg_lo is not None else 'None'}"
                        )
                    if mg is not None and mg_lo is not None:
                        _check_fp32_buffer(f"{name}.main_grad", mg, spec, param.device)
                        _check_fp32_buffer(f"{name}.main_grad_lo", mg_lo, spec, param.device)
                        param_modes[name] = "auto_compensated"
                    elif param.grad is None:
                        param_modes[name] = "absent"
                    else:
                        param_modes[name] = "param_grad"

            signature = {
                "contract_version": CONTRACT_VERSION,
                "op": "fsdp2_reduce_scatter_gradients",
                "use_explicit_main_grads": main_grads is not None,
                "trainable_names": sorted(trainable_names),
            }
        except Exception as exc:
            local_error = f"{type(exc).__name__}: {exc}"

        _, peer_aux = _two_sided_handshake(
            self.collective.group,
            local_ok=(local_error is None),
            local_error=local_error,
            signature=signature,
            context="DeterministicFSDP2Sharder.reduce_scatter_gradients",
            aux_payload={"param_modes": param_modes},
        )

        # Resolve effective per-parameter mode identically across all ranks so
        # untouched ("absent") trainable parameters on 0-token or empty-expert
        # ranks promote cleanly to zero FP32 compensated buffers when peers use
        # "auto_compensated", while genuine mode conflicts still fail closed.
        effective_modes: dict[str, str] = {}
        for name in sorted(trainable_names):
            modes_set = {aux["param_modes"][name] for aux in peer_aux}
            if modes_set == {"explicit"}:
                effective_modes[name] = "explicit"
            elif modes_set <= {"auto_compensated", "absent"} and "auto_compensated" in modes_set:
                effective_modes[name] = "auto_compensated"
            elif modes_set <= {"param_grad", "absent"}:
                effective_modes[name] = "param_grad"
            else:
                raise Qwen4DistributedContractError(
                    f"incompatible gradient modes across ranks for {name!r}: "
                    f"{sorted(modes_set)}"
                )

        grad_shards: dict[str, torch.Tensor] = {}
        for name, spec in self.specs.items():
            if spec.is_frozen:
                continue
            param = param_dict[name]
            out_dt = spec.dtype if target_dtype is None else target_dtype
            mode = effective_modes[name]
            if mode == "explicit":
                assert main_grads is not None
                full_grad = main_grads[name].detach().reshape(-1).contiguous()
                grad_shards[name] = self.collective.reduce_scatter_1d(
                    full_grad,
                    target_dtype=out_dt,
                    scale=scale,
                    gradient_divide_factor=gradient_divide_factor,
                    is_singleton_extra_parallel_axis=is_singleton_extra_parallel_axis,
                )
            elif mode == "auto_compensated":
                if param_modes[name] == "absent":
                    hi = torch.zeros(spec.orig_numel, dtype=torch.float32, device=param.device)
                    lo = torch.zeros(spec.orig_numel, dtype=torch.float32, device=param.device)
                else:
                    hi_tensor: torch.Tensor = param.main_grad  # type: ignore[attr-defined]
                    lo_tensor: torch.Tensor = param.main_grad_lo  # type: ignore[attr-defined]
                    hi = hi_tensor.detach().reshape(-1).contiguous()
                    lo = lo_tensor.detach().reshape(-1).contiguous()
                grad_shards[name] = self.collective.reduce_scatter_1d_compensated(
                    hi,
                    lo,
                    target_dtype=out_dt,
                    scale=scale,
                    gradient_divide_factor=gradient_divide_factor,
                    is_singleton_extra_parallel_axis=is_singleton_extra_parallel_axis,
                )
            else:
                if param.grad is None:
                    full_grad = torch.zeros(spec.orig_numel, dtype=spec.dtype, device=param.device)
                else:
                    full_grad = param.grad.detach().reshape(-1).contiguous()
                grad_shards[name] = self.collective.reduce_scatter_1d(
                    full_grad,
                    target_dtype=out_dt,
                    scale=scale,
                    gradient_divide_factor=gradient_divide_factor,
                    is_singleton_extra_parallel_axis=is_singleton_extra_parallel_axis,
                )
        return grad_shards

    def sgd_step(self, grad_shards: Mapping[str, torch.Tensor], *, lr: float) -> None:
        """Apply a deterministic FP32 SGD step to local parameter shards."""
        with torch.no_grad():
            for name, spec in self.specs.items():
                if spec.is_frozen:
                    if name in grad_shards:
                        raise Qwen4DistributedContractError(
                            f"frozen parameter {name!r} must not appear in grad_shards"
                        )
                    continue
                if name not in grad_shards:
                    raise Qwen4DistributedContractError(
                        f"missing grad shard for parameter {name!r}"
                    )
                grad_shard = grad_shards[name]
                if grad_shard.numel() != spec.shard_numel:
                    raise Qwen4DistributedContractError(
                        f"grad shard size mismatch for {name!r}: "
                        f"expected {spec.shard_numel}, got {grad_shard.numel()}"
                    )
                updated_fp32 = self.param_shards[name].float() - float(lr) * grad_shard.float()
                self.param_shards[name].copy_(updated_fp32.to(spec.dtype))


# --------------------------------------------------------------------------- #
# 2. Deterministic MoE Expert Parallelism (EP) Dispatch & Combine
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Qwen4EPOwnershipPlan:
    """Canonical contiguous rank-major expert ownership plan."""

    num_experts: int
    ep_size: int
    ep_rank: int

    def __post_init__(self) -> None:
        if self.num_experts <= 0:
            raise Qwen4DistributedContractError(
                f"num_experts must be positive, got {self.num_experts}"
            )
        if self.ep_size <= 0:
            raise Qwen4DistributedContractError(f"ep_size must be positive, got {self.ep_size}")
        if self.num_experts % self.ep_size != 0:
            raise Qwen4DistributedContractError(
                f"num_experts ({self.num_experts}) must be divisible by ep_size ({self.ep_size})"
            )
        if not (0 <= self.ep_rank < self.ep_size):
            raise Qwen4DistributedContractError(
                f"ep_rank ({self.ep_rank}) out of range [0, {self.ep_size})"
            )

    @property
    def experts_per_rank(self) -> int:
        return self.num_experts // self.ep_size

    @property
    def local_expert_start(self) -> int:
        return self.ep_rank * self.experts_per_rank

    @property
    def local_expert_end(self) -> int:
        return (self.ep_rank + 1) * self.experts_per_rank

    def owner_rank(self, global_expert_id: int) -> int:
        if not (0 <= global_expert_id < self.num_experts):
            raise Qwen4DistributedContractError(
                f"global_expert_id {global_expert_id} out of range [0, {self.num_experts})"
            )
        return global_expert_id // self.experts_per_rank

    def local_expert_id(self, global_expert_id: int) -> int:
        if not (0 <= global_expert_id < self.num_experts):
            raise Qwen4DistributedContractError(
                f"global_expert_id {global_expert_id} out of range [0, {self.num_experts})"
            )
        return global_expert_id % self.experts_per_rank


@dataclass(frozen=True)
class EPDispatchPlan:
    """Immutable canonical dispatch/return mapping for one EP forward+backward step."""

    ownership: Qwen4EPOwnershipPlan
    ep_group: dist.ProcessGroup | None
    num_local_tokens: int
    top_k: int
    hidden_size: int
    send_counts: tuple[int, ...]
    recv_counts: tuple[int, ...]
    send_token_indices: torch.Tensor  # [total_send]
    send_slot_indices: torch.Tensor  # [total_send]
    send_global_expert_ids: torch.Tensor  # [total_send]
    recv_global_expert_ids: torch.Tensor  # [total_recv]
    recv_meta: torch.Tensor  # [total_recv, 3] -> (source_rank, local_token_idx, slot_idx)
    actual_computing_rank: int
    executed_ranks: tuple[int, ...]


def build_ep_dispatch_plan(
    topk_ids: torch.Tensor,
    *,
    num_experts: int,
    hidden_size: int,
    dtype: torch.dtype,
    ep_group: dist.ProcessGroup | None = None,
    expected_ownership: Qwen4EPOwnershipPlan | None = None,
) -> EPDispatchPlan:
    """Build and handshake a deterministic EP dispatch plan across ``ep_group``."""
    if ep_group is None:
        ep_size, ep_rank = 1, 0
    else:
        if not dist.is_available() or not dist.is_initialized():
            raise Qwen4DistributedContractError("torch.distributed is not initialized")
        ep_size = int(dist.get_world_size(group=ep_group))
        ep_rank = int(dist.get_rank(group=ep_group))

    local_error: str | None = None
    signature: dict[str, Any] | None = None
    ownership: Qwen4EPOwnershipPlan | None = None
    num_local_tokens = 0
    top_k = 0
    ids_i64: torch.Tensor | None = None

    try:
        ownership = Qwen4EPOwnershipPlan(num_experts=num_experts, ep_size=ep_size, ep_rank=ep_rank)
        if expected_ownership is not None:
            if (
                expected_ownership.num_experts != ownership.num_experts
                or expected_ownership.ep_size != ownership.ep_size
                or expected_ownership.ep_rank != ownership.ep_rank
                or expected_ownership.local_expert_start != ownership.local_expert_start
                or expected_ownership.local_expert_end != ownership.local_expert_end
            ):
                raise Qwen4DistributedContractError(
                    f"model ownership {expected_ownership!r} does not match EP process group "
                    f"ownership {ownership!r}"
                )
        if not isinstance(topk_ids, torch.Tensor) or topk_ids.dim() != 2:
            shape_str = (
                tuple(topk_ids.shape) if isinstance(topk_ids, torch.Tensor) else type(topk_ids)
            )
            raise Qwen4DistributedContractError(
                f"topk_ids must be a 2D tensor [T_local, K], got {shape_str}"
            )
        if topk_ids.dtype not in _INTEGER_DTYPES:
            raise Qwen4DistributedContractError(
                f"topk_ids must have an integer dtype, got {topk_ids.dtype}"
            )
        if dtype not in SUPPORTED_DTYPES:
            raise Qwen4DistributedContractError(f"unsupported EP dtype {dtype}")
        if hidden_size <= 0:
            raise Qwen4DistributedContractError(f"hidden_size must be positive, got {hidden_size}")
        num_local_tokens, top_k = int(topk_ids.size(0)), int(topk_ids.size(1))
        if top_k <= 0 or top_k > num_experts:
            raise Qwen4DistributedContractError(
                f"top_k ({top_k}) must be in [1, num_experts={num_experts}]"
            )
        ids_i64 = topk_ids.detach().to(dtype=torch.int64).contiguous()
        if num_local_tokens > 0:
            min_id = int(ids_i64.min().item())
            max_id = int(ids_i64.max().item())
            if min_id < 0 or max_id >= num_experts:
                raise Qwen4DistributedContractError(
                    f"topk_ids out of range [0, {num_experts}): min={min_id}, max={max_id}"
                )
            sorted_ids, _ = torch.sort(ids_i64, dim=1)
            if top_k > 1 and bool((sorted_ids[:, 1:] == sorted_ids[:, :-1]).any()):
                raise Qwen4DistributedContractError(
                    "duplicate expert IDs found within a token's top-k"
                )
        signature = {
            "contract_version": CONTRACT_VERSION,
            "op": "ep_dispatch_plan",
            "num_experts": num_experts,
            "ep_size": ep_size,
            "top_k": top_k,
            "hidden_size": hidden_size,
            "dtype": str(dtype),
        }
    except Exception as exc:
        local_error = f"{type(exc).__name__}: {exc}"

    executed_ranks, _ = _two_sided_handshake(
        ep_group,
        local_ok=(local_error is None),
        local_error=local_error,
        signature=signature,
        context="build_ep_dispatch_plan",
    )

    assert ownership is not None and ids_i64 is not None
    device = topk_ids.device

    flat_eids = ids_i64.reshape(-1)
    flat_tokens = (
        torch.arange(num_local_tokens, device=device, dtype=torch.int64)
        .unsqueeze(1)
        .expand(num_local_tokens, top_k)
        .reshape(-1)
    )
    flat_slots = (
        torch.arange(top_k, device=device, dtype=torch.int64)
        .unsqueeze(0)
        .expand(num_local_tokens, top_k)
        .reshape(-1)
    )
    flat_owners = torch.div(flat_eids, ownership.experts_per_rank, rounding_mode="floor")

    send_tok_parts: list[torch.Tensor] = []
    send_slot_parts: list[torch.Tensor] = []
    send_eid_parts: list[torch.Tensor] = []
    send_counts_list: list[int] = []
    for dst in range(ep_size):
        mask = flat_owners == dst
        send_tok_parts.append(flat_tokens[mask])
        send_slot_parts.append(flat_slots[mask])
        send_eid_parts.append(flat_eids[mask])
        send_counts_list.append(int(mask.sum().item()))

    send_token_indices = (
        torch.cat(send_tok_parts, dim=0)
        if send_tok_parts
        else torch.empty((0,), dtype=torch.int64, device=device)
    )
    send_slot_indices = (
        torch.cat(send_slot_parts, dim=0)
        if send_slot_parts
        else torch.empty((0,), dtype=torch.int64, device=device)
    )
    send_global_expert_ids = (
        torch.cat(send_eid_parts, dim=0)
        if send_eid_parts
        else torch.empty((0,), dtype=torch.int64, device=device)
    )
    send_counts = tuple(send_counts_list)

    send_meta = torch.stack(
        [
            torch.full_like(send_token_indices, ep_rank),
            send_token_indices,
            send_slot_indices,
        ],
        dim=1,
    ).contiguous()

    if ep_size == 1:
        recv_counts = send_counts
        recv_global_expert_ids = send_global_expert_ids.clone()
        recv_meta = send_meta.clone()
    else:
        send_counts_t = torch.tensor(send_counts, dtype=torch.int64, device=device)
        recv_counts_t = torch.empty_like(send_counts_t)
        dist.all_to_all_single(recv_counts_t, send_counts_t, group=ep_group)
        recv_counts = tuple(int(x) for x in recv_counts_t.tolist())
        total_recv = sum(recv_counts)

        recv_global_expert_ids = torch.empty((total_recv,), dtype=torch.int64, device=device)
        dist.all_to_all_single(
            recv_global_expert_ids,
            send_global_expert_ids.contiguous(),
            output_split_sizes=list(recv_counts),
            input_split_sizes=list(send_counts),
            group=ep_group,
        )

        recv_meta = torch.empty((total_recv, 3), dtype=torch.int64, device=device)
        dist.all_to_all_single(
            recv_meta,
            send_meta,
            output_split_sizes=list(recv_counts),
            input_split_sizes=list(send_counts),
            group=ep_group,
        )

    owner_ok = True
    owner_err: str | None = None
    if recv_global_expert_ids.numel() > 0:
        actual_owners = torch.div(
            recv_global_expert_ids, ownership.experts_per_rank, rounding_mode="floor"
        )
        if bool((actual_owners != ep_rank).any()):
            owner_ok = False
            owner_err = (
                f"EP routing ownership violation on rank {ep_rank}: received expert IDs "
                f"outside [{ownership.local_expert_start}, {ownership.local_expert_end})"
            )

    _two_sided_handshake(
        ep_group,
        local_ok=owner_ok,
        local_error=owner_err,
        signature={"contract_version": CONTRACT_VERSION, "op": "ep_owner_audit"},
        context="build_ep_dispatch_plan.owner_audit",
    )

    return EPDispatchPlan(
        ownership=ownership,
        ep_group=ep_group,
        num_local_tokens=num_local_tokens,
        top_k=top_k,
        hidden_size=hidden_size,
        send_counts=send_counts,
        recv_counts=recv_counts,
        send_token_indices=send_token_indices,
        send_slot_indices=send_slot_indices,
        send_global_expert_ids=send_global_expert_ids,
        recv_global_expert_ids=recv_global_expert_ids,
        recv_meta=recv_meta,
        actual_computing_rank=ep_rank,
        executed_ranks=executed_ranks,
    )


def _all_to_all_rows(
    send_buf: torch.Tensor,
    *,
    send_counts: tuple[int, ...],
    recv_counts: tuple[int, ...],
    ep_group: dist.ProcessGroup | None,
) -> torch.Tensor:
    """Exchange 2D row tensors across ``ep_group`` using named split sizes."""
    total_recv = sum(recv_counts)
    if ep_group is None or len(send_counts) == 1:
        return send_buf.contiguous().clone()
    recv_buf = torch.empty(
        (total_recv, send_buf.size(1)), dtype=send_buf.dtype, device=send_buf.device
    )
    dist.all_to_all_single(
        recv_buf,
        send_buf.contiguous(),
        output_split_sizes=list(recv_counts),
        input_split_sizes=list(send_counts),
        group=ep_group,
    )
    return recv_buf


class _EPDispatchFn(torch.autograd.Function):
    """Differentiable deterministic EP token dispatch with two-sided backward guard."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        plan: EPDispatchPlan,
        any_rank_needs_bwd: bool,
    ) -> torch.Tensor:
        ctx.plan = plan
        ctx.input_dtype = hidden_states.dtype
        ctx.any_rank_needs_bwd = any_rank_needs_bwd
        if plan.send_token_indices.numel() == 0:
            send_buf = torch.empty(
                (0, plan.hidden_size), dtype=hidden_states.dtype, device=hidden_states.device
            )
        else:
            send_buf = hidden_states.index_select(0, plan.send_token_indices)
        return _all_to_all_rows(
            send_buf,
            send_counts=plan.send_counts,
            recv_counts=plan.recv_counts,
            ep_group=plan.ep_group,
        )

    @staticmethod
    def backward(ctx: Any, grad_dispatched: torch.Tensor) -> tuple[torch.Tensor | None, None, None]:
        plan: EPDispatchPlan = ctx.plan
        if not ctx.any_rank_needs_bwd:
            return None, None, None

        local_error: str | None = None
        expected_rows = sum(plan.recv_counts)
        try:
            if not isinstance(grad_dispatched, torch.Tensor) or tuple(grad_dispatched.shape) != (
                expected_rows,
                plan.hidden_size,
            ):
                raise Qwen4DistributedContractError(
                    "invalid grad_dispatched shape in ep_dispatch.backward"
                )
            if not bool(torch.isfinite(grad_dispatched).all()):
                raise Qwen4DistributedContractError(
                    "non-finite grad_dispatched detected in ep_dispatch.backward"
                )
        except Exception as exc:
            local_error = f"{type(exc).__name__}: {exc}"

        _two_sided_handshake(
            plan.ep_group,
            local_ok=(local_error is None),
            local_error=local_error,
            signature={
                "contract_version": CONTRACT_VERSION,
                "op": "ep_dispatch_backward",
                "hidden_size": plan.hidden_size,
                "dtype": str(ctx.input_dtype),
            },
            context="ep_dispatch.backward",
        )

        returned_grads = _all_to_all_rows(
            grad_dispatched.contiguous(),
            send_counts=plan.recv_counts,
            recv_counts=plan.send_counts,
            ep_group=plan.ep_group,
        )
        if not ctx.needs_input_grad[0]:
            return None, None, None
        grad_x_fp32 = torch.zeros(
            (plan.num_local_tokens, plan.hidden_size),
            dtype=torch.float32,
            device=grad_dispatched.device,
        )
        if plan.num_local_tokens > 0 and returned_grads.size(0) > 0:
            slot_grads = torch.zeros(
                (plan.num_local_tokens, plan.top_k, plan.hidden_size),
                dtype=torch.float32,
                device=grad_dispatched.device,
            )
            slot_grads[plan.send_token_indices, plan.send_slot_indices] = returned_grads.float()
            for slot in range(plan.top_k):
                grad_x_fp32 = grad_x_fp32 + slot_grads[:, slot, :]
        return grad_x_fp32.to(ctx.input_dtype), None, None


class _EPCombineFn(torch.autograd.Function):
    """Differentiable deterministic EP return exchange and fixed-order FP32 combine."""

    @staticmethod
    def forward(
        ctx: Any,
        expert_outputs: torch.Tensor,
        topk_weights: torch.Tensor,
        plan: EPDispatchPlan,
        out_dtype: torch.dtype,
        any_rank_needs_bwd: bool,
    ) -> torch.Tensor:
        ctx.plan = plan
        ctx.expert_dtype = expert_outputs.dtype
        ctx.weights_dtype = topk_weights.dtype
        ctx.any_rank_needs_bwd = any_rank_needs_bwd

        returned_meta = _all_to_all_rows(
            plan.recv_meta,
            send_counts=plan.recv_counts,
            recv_counts=plan.send_counts,
            ep_group=plan.ep_group,
        )
        expected_meta = torch.stack(
            [
                torch.full_like(plan.send_token_indices, plan.ownership.ep_rank),
                plan.send_token_indices,
                plan.send_slot_indices,
            ],
            dim=1,
        )
        meta_ok = bool(torch.equal(returned_meta, expected_meta))
        _two_sided_handshake(
            plan.ep_group,
            local_ok=meta_ok,
            local_error=(
                None
                if meta_ok
                else "EP return metadata bijection mismatch between dispatch and combine"
            ),
            signature={"contract_version": CONTRACT_VERSION, "op": "ep_combine_meta_bijection"},
            context="ep_combine.meta_bijection",
        )

        returned_outputs = _all_to_all_rows(
            expert_outputs.contiguous(),
            send_counts=plan.recv_counts,
            recv_counts=plan.send_counts,
            ep_group=plan.ep_group,
        )

        slot_outputs = torch.zeros(
            (plan.num_local_tokens, plan.top_k, plan.hidden_size),
            dtype=torch.float32,
            device=expert_outputs.device,
        )
        if plan.num_local_tokens > 0 and returned_outputs.size(0) > 0:
            slot_outputs[plan.send_token_indices, plan.send_slot_indices] = returned_outputs.float()

        combined_fp32 = torch.zeros(
            (plan.num_local_tokens, plan.hidden_size),
            dtype=torch.float32,
            device=expert_outputs.device,
        )
        weights_fp32 = topk_weights.float()
        for slot in range(plan.top_k):
            combined_fp32 = (
                combined_fp32 + weights_fp32[:, slot : slot + 1] * slot_outputs[:, slot, :]
            )

        ctx.save_for_backward(slot_outputs, weights_fp32)
        return combined_fp32.to(out_dtype)

    @staticmethod
    def backward(
        ctx: Any,
        grad_combined: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None]:
        plan: EPDispatchPlan = ctx.plan
        slot_outputs, weights_fp32 = ctx.saved_tensors

        local_error: str | None = None
        try:
            if not isinstance(grad_combined, torch.Tensor) or tuple(grad_combined.shape) != (
                plan.num_local_tokens,
                plan.hidden_size,
            ):
                raise Qwen4DistributedContractError(
                    "invalid grad_combined shape in ep_combine.backward"
                )
            if not bool(torch.isfinite(grad_combined).all()):
                raise Qwen4DistributedContractError(
                    "non-finite grad_combined detected in ep_combine.backward"
                )
        except Exception as exc:
            local_error = f"{type(exc).__name__}: {exc}"

        if ctx.any_rank_needs_bwd or plan.ep_group is None:
            _two_sided_handshake(
                plan.ep_group,
                local_ok=(local_error is None),
                local_error=local_error,
                signature={
                    "contract_version": CONTRACT_VERSION,
                    "op": "ep_combine_backward",
                    "hidden_size": plan.hidden_size,
                    "expert_dtype": str(ctx.expert_dtype),
                },
                context="ep_combine.backward",
            )
        elif local_error is not None:
            raise Qwen4DistributedContractError(f"ep_combine.backward: {local_error}")

        grad_y_fp32 = grad_combined.float().contiguous()

        grad_weights: torch.Tensor | None = None
        if ctx.needs_input_grad[1]:
            if plan.num_local_tokens == 0:
                grad_weights = torch.empty(
                    (0, plan.top_k), dtype=ctx.weights_dtype, device=grad_combined.device
                )
            else:
                gw_fp32 = (grad_y_fp32.unsqueeze(1) * slot_outputs).sum(dim=-1)
                grad_weights = gw_fp32.to(ctx.weights_dtype)

        grad_expert_outputs: torch.Tensor | None = None
        if ctx.any_rank_needs_bwd:
            if plan.send_token_indices.numel() == 0:
                send_grad = torch.empty(
                    (0, plan.hidden_size), dtype=ctx.expert_dtype, device=grad_combined.device
                )
            else:
                slot_grad_y = (grad_y_fp32.unsqueeze(1) * weights_fp32.unsqueeze(2)).to(
                    ctx.expert_dtype
                )
                send_grad = slot_grad_y[plan.send_token_indices, plan.send_slot_indices]
            exchanged = _all_to_all_rows(
                send_grad,
                send_counts=plan.send_counts,
                recv_counts=plan.recv_counts,
                ep_group=plan.ep_group,
            )
            if ctx.needs_input_grad[0]:
                grad_expert_outputs = exchanged

        return grad_expert_outputs, grad_weights, None, None, None


def ep_dispatch(hidden_states: torch.Tensor, plan: EPDispatchPlan) -> torch.Tensor:
    """Deterministically dispatch local tokens to owning EP ranks (two-sided fail-closed)."""
    ep_group: dist.ProcessGroup | None = (
        plan.ep_group
        if isinstance(plan, EPDispatchPlan)
        else (dist.group.WORLD if (dist.is_available() and dist.is_initialized()) else None)
    )
    local_error: str | None = None
    signature: dict[str, Any] | None = None
    aux: dict[str, Any] | None = None
    try:
        if not isinstance(plan, EPDispatchPlan):
            raise Qwen4DistributedContractError(
                f"plan must be an EPDispatchPlan, got {type(plan).__name__}"
            )
        if not isinstance(hidden_states, torch.Tensor) or hidden_states.dim() != 2:
            raise Qwen4DistributedContractError(
                f"hidden_states must be 2D [T_local, H], got {type(hidden_states)}"
            )
        if (
            hidden_states.size(0) != plan.num_local_tokens
            or hidden_states.size(1) != plan.hidden_size
        ):
            raise Qwen4DistributedContractError(
                f"hidden_states shape {tuple(hidden_states.shape)} does not match plan "
                f"({plan.num_local_tokens}, {plan.hidden_size})"
            )
        if hidden_states.dtype not in SUPPORTED_DTYPES:
            raise Qwen4DistributedContractError(
                f"unsupported hidden_states dtype {hidden_states.dtype}"
            )
        if not bool(torch.isfinite(hidden_states).all()):
            raise Qwen4DistributedContractError("hidden_states contains non-finite values")
        _validate_split_counts_and_indices(plan, hidden_states.device)
        local_needs_bwd = bool(torch.is_grad_enabled() and hidden_states.requires_grad)
        signature = {
            "contract_version": CONTRACT_VERSION,
            "op": "ep_dispatch",
            "hidden_size": plan.hidden_size,
            "dtype": str(hidden_states.dtype),
        }
        aux = {
            "needs_bwd": local_needs_bwd,
            "send_counts": list(plan.send_counts),
            "recv_counts": list(plan.recv_counts),
        }
    except Exception as exc:
        local_error = f"{type(exc).__name__}: {exc}"

    _, peer_aux = _two_sided_handshake(
        ep_group,
        local_ok=(local_error is None),
        local_error=local_error,
        signature=signature,
        context="ep_dispatch",
        aux_payload=aux,
    )
    _verify_cross_rank_split_matrix(peer_aux, "ep_dispatch")

    any_rank_needs_bwd = any(bool(a.get("needs_bwd", False)) for a in peer_aux)
    dispatch_input = hidden_states
    if any_rank_needs_bwd and not dispatch_input.requires_grad:
        dispatch_input = dispatch_input.detach().requires_grad_(True)
    return _EPDispatchFn.apply(dispatch_input, plan, any_rank_needs_bwd)


def ep_combine(
    expert_outputs: torch.Tensor,
    topk_weights: torch.Tensor,
    plan: EPDispatchPlan,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Deterministically return expert outputs and combine in fixed slot order in FP32."""
    ep_group: dist.ProcessGroup | None = (
        plan.ep_group
        if isinstance(plan, EPDispatchPlan)
        else (dist.group.WORLD if (dist.is_available() and dist.is_initialized()) else None)
    )
    local_error: str | None = None
    signature: dict[str, Any] | None = None
    aux: dict[str, Any] | None = None
    target_dtype: torch.dtype = torch.float32

    try:
        if not isinstance(plan, EPDispatchPlan):
            raise Qwen4DistributedContractError(
                f"plan must be an EPDispatchPlan, got {type(plan).__name__}"
            )
        if not isinstance(expert_outputs, torch.Tensor):
            raise Qwen4DistributedContractError(
                f"expert_outputs must be a torch.Tensor, got {type(expert_outputs).__name__}"
            )
        _validate_split_counts_and_indices(plan, expert_outputs.device)
        expected_rows = sum(plan.recv_counts)
        if tuple(expert_outputs.shape) != (expected_rows, plan.hidden_size):
            raise Qwen4DistributedContractError(
                f"expert_outputs shape {tuple(expert_outputs.shape)} != "
                f"({expected_rows}, {plan.hidden_size})"
            )
        if expert_outputs.dtype not in SUPPORTED_DTYPES:
            raise Qwen4DistributedContractError(
                f"unsupported expert_outputs dtype {expert_outputs.dtype}"
            )
        if not bool(torch.isfinite(expert_outputs).all()):
            raise Qwen4DistributedContractError("expert_outputs contains non-finite values")
        if not isinstance(topk_weights, torch.Tensor) or tuple(topk_weights.shape) != (
            plan.num_local_tokens,
            plan.top_k,
        ):
            got_w = (
                tuple(topk_weights.shape)
                if isinstance(topk_weights, torch.Tensor)
                else type(topk_weights)
            )
            raise Qwen4DistributedContractError(
                f"topk_weights shape {got_w} != ({plan.num_local_tokens}, {plan.top_k})"
            )
        if topk_weights.dtype not in SUPPORTED_DTYPES:
            raise Qwen4DistributedContractError(
                f"topk_weights must have a supported floating dtype, got {topk_weights.dtype}"
            )
        if topk_weights.device != expert_outputs.device:
            raise Qwen4DistributedContractError(
                f"topk_weights device {topk_weights.device} != "
                f"expert_outputs device {expert_outputs.device}"
            )
        if not bool(torch.isfinite(topk_weights).all()):
            raise Qwen4DistributedContractError("topk_weights contains non-finite values")
        if not isinstance(plan.recv_meta, torch.Tensor):
            raise Qwen4DistributedContractError("plan.recv_meta must be a torch.Tensor")
        if plan.recv_meta.dtype != torch.int64:
            raise Qwen4DistributedContractError(
                f"plan.recv_meta must have dtype torch.int64, got {plan.recv_meta.dtype}"
            )
        if plan.recv_meta.dim() != 2 or tuple(plan.recv_meta.shape) != (expected_rows, 3):
            raise Qwen4DistributedContractError(
                f"plan.recv_meta shape {tuple(plan.recv_meta.shape)} != ({expected_rows}, 3)"
            )
        if plan.recv_meta.device != expert_outputs.device:
            raise Qwen4DistributedContractError("plan.recv_meta device mismatch")
        target_dtype = expert_outputs.dtype if out_dtype is None else out_dtype
        if target_dtype not in SUPPORTED_DTYPES:
            raise Qwen4DistributedContractError(f"unsupported combine out_dtype {target_dtype}")
        local_needs_bwd = bool(torch.is_grad_enabled() and expert_outputs.requires_grad)
        signature = {
            "contract_version": CONTRACT_VERSION,
            "op": "ep_combine",
            "hidden_size": plan.hidden_size,
            "expert_dtype": str(expert_outputs.dtype),
            "out_dtype": str(target_dtype),
            "recv_meta_dtype": str(plan.recv_meta.dtype),
        }
        aux = {
            "needs_bwd": local_needs_bwd,
            "send_counts": list(plan.send_counts),
            "recv_counts": list(plan.recv_counts),
        }
    except Exception as exc:
        local_error = f"{type(exc).__name__}: {exc}"

    _, peer_aux = _two_sided_handshake(
        ep_group,
        local_ok=(local_error is None),
        local_error=local_error,
        signature=signature,
        context="ep_combine",
        aux_payload=aux,
    )
    _verify_cross_rank_split_matrix(peer_aux, "ep_combine")

    any_rank_needs_bwd = any(bool(a.get("needs_bwd", False)) for a in peer_aux)
    combine_input = expert_outputs
    if any_rank_needs_bwd and not combine_input.requires_grad:
        combine_input = combine_input.detach().requires_grad_(True)
    return _EPCombineFn.apply(combine_input, topk_weights, plan, target_dtype, any_rank_needs_bwd)


# --------------------------------------------------------------------------- #
# 3. vLLM EP Ownership Alignment & Parity Checker
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ExpertOwnershipEntry:
    """Ownership mapping for one routed expert."""

    global_expert_id: int
    ep_rank: int
    local_expert_id: int
    shard_key: str
    tp_rank: int = 0
    tp_size: int = 1


@dataclass(frozen=True)
class SharedExpertOwnershipEntry:
    """Ownership mapping for the Qwen4 gated shared expert."""

    layer_id: int
    replica_ranks: tuple[int, ...]
    sharding_mode: str
    shard_key: str


@dataclass(frozen=True)
class ExpertOwnershipLayout:
    """Canonical ownership descriptor for comparing VeOmni/FSDP2+EP vs vLLM EP."""

    source: str
    num_experts: int
    ep_size: int
    tp_size: int
    layer_id: int
    routed_experts: tuple[ExpertOwnershipEntry, ...]
    shared_expert: SharedExpertOwnershipEntry

    @property
    def ownership_sha256(self) -> str:
        """Deterministic SHA-256 over canonical ownership including TP metadata."""
        canonical = {
            "contract_version": CONTRACT_VERSION,
            "layer_id": self.layer_id,
            "num_experts": self.num_experts,
            "ep_size": self.ep_size,
            "tp_size": self.tp_size,
            "routed_experts": [
                {
                    "global_expert_id": e.global_expert_id,
                    "ep_rank": e.ep_rank,
                    "local_expert_id": e.local_expert_id,
                    "shard_key": e.shard_key,
                    "tp_rank": e.tp_rank,
                    "tp_size": e.tp_size,
                }
                for e in sorted(self.routed_experts, key=lambda x: x.global_expert_id)
            ],
            "shared_expert": {
                "layer_id": self.shared_expert.layer_id,
                "replica_ranks": list(self.shared_expert.replica_ranks),
                "sharding_mode": self.shared_expert.sharding_mode,
                "shard_key": self.shared_expert.shard_key,
            },
        }
        return hashlib.sha256(_canonical_json_bytes(canonical)).hexdigest()


@dataclass(frozen=True)
class OwnershipComparisonReport:
    """Result of a verified VeOmni/FSDP2+EP vs vLLM EP ownership comparison."""

    matched: bool
    ownership_sha256: str
    num_experts: int
    ep_size: int
    tp_size: int
    layer_id: int
    train_source: str
    vllm_source: str
    reason: str | None = None


def _default_expert_shard_key(layer_id: int, global_expert_id: int) -> str:
    return f"model.layers.{layer_id}.mlp.experts.{global_expert_id}"


def _default_shared_expert_shard_key(layer_id: int) -> str:
    return f"model.layers.{layer_id}.mlp.shared_expert"


def build_veomni_ep_ownership(
    *,
    num_experts: int = QWEN4_NUM_EXPERTS,
    ep_size: int = 1,
    tp_size: int = 1,
    layer_id: int = 0,
    shared_expert_mode: str = "replicated",
) -> ExpertOwnershipLayout:
    """Build the canonical VeOmni / FSDP2+EP training expert ownership layout."""
    if tp_size <= 0:
        raise Qwen4DistributedContractError(f"tp_size must be positive, got {tp_size}")
    plan = Qwen4EPOwnershipPlan(num_experts=num_experts, ep_size=ep_size, ep_rank=0)
    entries = tuple(
        ExpertOwnershipEntry(
            global_expert_id=eid,
            ep_rank=plan.owner_rank(eid),
            local_expert_id=plan.local_expert_id(eid),
            shard_key=_default_expert_shard_key(layer_id, eid),
            tp_rank=0,
            tp_size=tp_size,
        )
        for eid in range(num_experts)
    )
    shared = SharedExpertOwnershipEntry(
        layer_id=layer_id,
        replica_ranks=tuple(range(ep_size)),
        sharding_mode=shared_expert_mode,
        shard_key=_default_shared_expert_shard_key(layer_id),
    )
    layout = ExpertOwnershipLayout(
        source="veomni_fsdp2_ep",
        num_experts=num_experts,
        ep_size=ep_size,
        tp_size=tp_size,
        layer_id=layer_id,
        routed_experts=entries,
        shared_expert=shared,
    )
    validate_ownership_layout(layout)
    return layout


def build_vllm_ep_ownership(
    *,
    num_experts: int = QWEN4_NUM_EXPERTS,
    ep_size: int = 1,
    tp_size: int = 1,
    layer_id: int = 0,
    expert_map: Mapping[int, tuple[int, int]] | None = None,
    shared_expert_mode: str = "replicated",
) -> ExpertOwnershipLayout:
    """Build a vLLM EP/TP expert ownership layout for alignment verification."""
    if tp_size <= 0:
        raise Qwen4DistributedContractError(f"tp_size must be positive, got {tp_size}")
    plan = Qwen4EPOwnershipPlan(num_experts=num_experts, ep_size=ep_size, ep_rank=0)
    if expert_map is None:
        entries = tuple(
            ExpertOwnershipEntry(
                global_expert_id=eid,
                ep_rank=plan.owner_rank(eid),
                local_expert_id=plan.local_expert_id(eid),
                shard_key=_default_expert_shard_key(layer_id, eid),
                tp_rank=0,
                tp_size=tp_size,
            )
            for eid in range(num_experts)
        )
    else:
        entries = tuple(
            ExpertOwnershipEntry(
                global_expert_id=int(eid),
                ep_rank=int(rank_local[0]),
                local_expert_id=int(rank_local[1]),
                shard_key=_default_expert_shard_key(layer_id, int(eid)),
                tp_rank=0,
                tp_size=tp_size,
            )
            for eid, rank_local in sorted(expert_map.items())
        )
    shared = SharedExpertOwnershipEntry(
        layer_id=layer_id,
        replica_ranks=tuple(range(ep_size)),
        sharding_mode=shared_expert_mode,
        shard_key=_default_shared_expert_shard_key(layer_id),
    )
    layout = ExpertOwnershipLayout(
        source="vllm_ep",
        num_experts=num_experts,
        ep_size=ep_size,
        tp_size=tp_size,
        layer_id=layer_id,
        routed_experts=entries,
        shared_expert=shared,
    )
    validate_ownership_layout(layout)
    return layout


def validate_ownership_layout(layout: ExpertOwnershipLayout) -> None:
    """Fail closed on duplicate, missing, or out-of-range expert/TP/shared ownership."""
    if layout.num_experts <= 0 or layout.ep_size <= 0 or layout.tp_size <= 0:
        raise Qwen4DistributedContractError(
            f"{layout.source}: num_experts, ep_size, and tp_size must be positive"
        )
    if layout.num_experts % layout.ep_size != 0:
        raise Qwen4DistributedContractError(
            f"{layout.source}: num_experts ({layout.num_experts}) not divisible by "
            f"ep_size ({layout.ep_size})"
        )
    experts_per_rank = layout.num_experts // layout.ep_size
    seen_global: set[int] = set()
    seen_rank_local: set[tuple[int, int]] = set()
    for entry in layout.routed_experts:
        if not (0 <= entry.global_expert_id < layout.num_experts):
            raise Qwen4DistributedContractError(
                f"{layout.source}: global_expert_id {entry.global_expert_id} out of range"
            )
        if not (0 <= entry.ep_rank < layout.ep_size):
            raise Qwen4DistributedContractError(
                f"{layout.source}: ep_rank {entry.ep_rank} out of range [0, {layout.ep_size})"
            )
        if not (0 <= entry.local_expert_id < experts_per_rank):
            raise Qwen4DistributedContractError(
                f"{layout.source}: local_expert_id {entry.local_expert_id} out of range "
                f"[0, {experts_per_rank})"
            )
        if entry.tp_size != layout.tp_size or not (0 <= entry.tp_rank < layout.tp_size):
            raise Qwen4DistributedContractError(
                f"{layout.source}: entry TP metadata (tp_rank={entry.tp_rank}, "
                f"tp_size={entry.tp_size}) inconsistent with layout tp_size={layout.tp_size}"
            )
        if not isinstance(entry.shard_key, str) or not entry.shard_key.strip():
            raise Qwen4DistributedContractError(
                f"{layout.source}: expert {entry.global_expert_id} has empty shard_key"
            )
        if entry.global_expert_id in seen_global:
            raise Qwen4DistributedContractError(
                f"{layout.source}: duplicate global_expert_id {entry.global_expert_id}"
            )
        seen_global.add(entry.global_expert_id)
        slot = (entry.ep_rank, entry.local_expert_id)
        if slot in seen_rank_local:
            raise Qwen4DistributedContractError(
                f"{layout.source}: duplicate (ep_rank, local_expert_id) slot {slot}"
            )
        seen_rank_local.add(slot)

    missing = set(range(layout.num_experts)) - seen_global
    if missing:
        raise Qwen4DistributedContractError(
            f"{layout.source}: missing global_expert_ids: {sorted(missing)[:8]}"
        )

    shared = layout.shared_expert
    if shared.layer_id != layout.layer_id:
        raise Qwen4DistributedContractError(
            f"{layout.source}: shared_expert layer_id ({shared.layer_id}) "
            f"!= layout layer_id ({layout.layer_id})"
        )
    if shared.sharding_mode not in VALID_SHARED_EXPERT_MODES:
        raise Qwen4DistributedContractError(
            f"{layout.source}: invalid shared_expert sharding_mode {shared.sharding_mode!r}; "
            f"expected one of {VALID_SHARED_EXPERT_MODES}"
        )
    if not isinstance(shared.shard_key, str) or not shared.shard_key.strip():
        raise Qwen4DistributedContractError(
            f"{layout.source}: shared_expert.shard_key must be a non-empty string"
        )
    if not shared.replica_ranks:
        raise Qwen4DistributedContractError(
            f"{layout.source}: shared_expert.replica_ranks must be non-empty"
        )
    seen_replicas: set[int] = set()
    for r in shared.replica_ranks:
        if type(r) is not int or not (0 <= r < layout.ep_size):
            raise Qwen4DistributedContractError(
                f"{layout.source}: shared_expert replica rank {r!r} out of range "
                f"[0, {layout.ep_size})"
            )
        if r in seen_replicas:
            raise Qwen4DistributedContractError(
                f"{layout.source}: duplicate shared_expert replica rank {r}"
            )
        seen_replicas.add(r)


def _effective_ownership_sha256(
    layout: ExpertOwnershipLayout,
    *,
    include_ep: bool,
    include_tp: bool,
    include_shared: bool,
) -> str:
    """Compute canonical SHA-256 over the effective required ownership fields."""
    if include_ep and include_tp and include_shared:
        return layout.ownership_sha256
    canonical: dict[str, Any] = {
        "contract_version": CONTRACT_VERSION,
        "layer_id": layout.layer_id,
        "num_experts": layout.num_experts,
        "routed_experts": [
            {
                "global_expert_id": e.global_expert_id,
                "shard_key": e.shard_key,
                **(
                    {"ep_rank": e.ep_rank, "local_expert_id": e.local_expert_id}
                    if include_ep
                    else {}
                ),
                **({"tp_rank": e.tp_rank, "tp_size": e.tp_size} if include_tp else {}),
            }
            for e in sorted(layout.routed_experts, key=lambda x: x.global_expert_id)
        ],
    }
    if include_ep:
        canonical["ep_size"] = layout.ep_size
    if include_tp:
        canonical["tp_size"] = layout.tp_size
    if include_shared:
        canonical["shared_expert"] = {
            "layer_id": layout.shared_expert.layer_id,
            "replica_ranks": list(layout.shared_expert.replica_ranks),
            "sharding_mode": layout.shared_expert.sharding_mode,
            "shard_key": layout.shared_expert.shard_key,
        }
    return hashlib.sha256(_canonical_json_bytes(canonical)).hexdigest()


def compare_train_vllm_ep_ownership(
    train_layout: ExpertOwnershipLayout,
    vllm_layout: ExpertOwnershipLayout,
    *,
    require_same_ep_size: bool = True,
    require_same_tp_size: bool = True,
    require_shared_expert_match: bool = True,
    fail_on_mismatch: bool = True,
) -> OwnershipComparisonReport:
    """Compare VeOmni/FSDP2+EP training ownership against vLLM EP/TP ownership."""
    validate_ownership_layout(train_layout)
    validate_ownership_layout(vllm_layout)

    def _mismatch(msg: str) -> OwnershipComparisonReport:
        if fail_on_mismatch:
            raise Qwen4DistributedContractError(msg)
        return OwnershipComparisonReport(
            matched=False,
            ownership_sha256="",
            num_experts=train_layout.num_experts,
            ep_size=train_layout.ep_size,
            tp_size=train_layout.tp_size,
            layer_id=train_layout.layer_id,
            train_source=train_layout.source,
            vllm_source=vllm_layout.source,
            reason=msg,
        )

    if train_layout.layer_id != vllm_layout.layer_id:
        return _mismatch(
            f"layer_id mismatch: train={train_layout.layer_id}, vllm={vllm_layout.layer_id}"
        )
    if train_layout.num_experts != vllm_layout.num_experts:
        return _mismatch(
            f"num_experts mismatch: train={train_layout.num_experts}, "
            f"vllm={vllm_layout.num_experts}"
        )
    if require_same_ep_size and train_layout.ep_size != vllm_layout.ep_size:
        return _mismatch(
            f"ep_size mismatch: train={train_layout.ep_size}, vllm={vllm_layout.ep_size}"
        )
    if require_same_tp_size and train_layout.tp_size != vllm_layout.tp_size:
        return _mismatch(
            f"tp_size mismatch: train={train_layout.tp_size}, vllm={vllm_layout.tp_size}"
        )

    train_map = {e.global_expert_id: e for e in train_layout.routed_experts}
    vllm_map = {e.global_expert_id: e for e in vllm_layout.routed_experts}
    drifts: list[str] = []
    for eid in range(train_layout.num_experts):
        te = train_map[eid]
        ve = vllm_map[eid]
        t_key: tuple[Any, ...] = (te.shard_key,)
        v_key: tuple[Any, ...] = (ve.shard_key,)
        if require_same_ep_size:
            t_key += (te.ep_rank, te.local_expert_id)
            v_key += (ve.ep_rank, ve.local_expert_id)
        if require_same_tp_size:
            t_key += (te.tp_rank, te.tp_size)
            v_key += (ve.tp_rank, ve.tp_size)
        if t_key != v_key:
            drifts.append(
                f"expert {eid}: train=({te.ep_rank},{te.local_expert_id},{te.shard_key},"
                f"tp={te.tp_rank}/{te.tp_size}) != vllm=({ve.ep_rank},{ve.local_expert_id},"
                f"{ve.shard_key},tp={ve.tp_rank}/{ve.tp_size})"
            )
    if drifts:
        return _mismatch(
            f"train vs vLLM EP ownership drift ({len(drifts)} mismatches): " + "; ".join(drifts[:4])
        )

    if require_shared_expert_match and train_layout.shared_expert != vllm_layout.shared_expert:
        return _mismatch(
            f"shared expert ownership mismatch: train={train_layout.shared_expert!r} "
            f"!= vllm={vllm_layout.shared_expert!r}"
        )

    train_sha = _effective_ownership_sha256(
        train_layout,
        include_ep=require_same_ep_size,
        include_tp=require_same_tp_size,
        include_shared=require_shared_expert_match,
    )
    vllm_sha = _effective_ownership_sha256(
        vllm_layout,
        include_ep=require_same_ep_size,
        include_tp=require_same_tp_size,
        include_shared=require_shared_expert_match,
    )
    if train_sha != vllm_sha:
        return _mismatch(f"ownership_sha256 mismatch: train={train_sha} != vllm={vllm_sha}")

    return OwnershipComparisonReport(
        matched=True,
        ownership_sha256=train_sha,
        num_experts=train_layout.num_experts,
        ep_size=train_layout.ep_size,
        tp_size=train_layout.tp_size,
        layer_id=train_layout.layer_id,
        train_source=train_layout.source,
        vllm_source=vllm_layout.source,
    )


# --------------------------------------------------------------------------- #
# 4. Deterministic Softmax Top-K Router & Reduced Qwen4 MoE Block
# --------------------------------------------------------------------------- #


def deterministic_softmax_topk_router(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    *,
    top_k: int = QWEN4_TOP_K,
    renormalize: bool = True,
    reduction_order: str = "balanced_rank_tree",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic Qwen4 softmax top-k router with canonical tie-breaking."""
    num_experts = int(router_weight.size(0))
    if top_k <= 0 or top_k > num_experts:
        raise Qwen4DistributedContractError(
            f"top_k ({top_k}) must be in [1, num_experts={num_experts}]"
        )
    logits = batch_invariant_linear(
        hidden_states,
        router_weight,
        reduction_order=reduction_order,
        out_dtype=torch.float32,
    )
    probs = torch.softmax(logits, dim=-1)
    if hidden_states.size(0) == 0:
        return (
            torch.empty((0, top_k), dtype=torch.float32, device=hidden_states.device),
            torch.empty((0, top_k), dtype=torch.int64, device=hidden_states.device),
        )
    sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True, stable=True)
    topk_weights = sorted_probs[:, :top_k]
    topk_ids = sorted_indices[:, :top_k].to(torch.int64)
    if renormalize:
        denom = topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-20)
        topk_weights = topk_weights / denom
    return topk_weights, topk_ids


class Qwen4ReducedMoEBlock(nn.Module):
    """Reduced Qwen4-35B-A3B MoE block for deterministic WS2 FSDP2+EP verification."""

    def __init__(
        self,
        *,
        hidden_size: int = 32,
        moe_intermediate_size: int = 16,
        shared_intermediate_size: int = 16,
        num_experts: int = 16,
        top_k: int = QWEN4_TOP_K,
        vocab_size: int = 32,
        ep_size: int = 1,
        ep_rank: int = 0,
        dtype: torch.dtype = torch.float32,
        reduction_order: str = "balanced_rank_tree",
        include_frozen_ple: bool = True,
        seed: int = 20260432,
    ) -> None:
        super().__init__()
        self.ownership = Qwen4EPOwnershipPlan(
            num_experts=num_experts, ep_size=ep_size, ep_rank=ep_rank
        )
        self.hidden_size = hidden_size
        self.moe_intermediate_size = moe_intermediate_size
        self.shared_intermediate_size = shared_intermediate_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.vocab_size = vocab_size
        self.dtype = dtype
        self.reduction_order = reduction_order

        gen = torch.Generator().manual_seed(seed)
        scale_h = hidden_size**-0.5
        scale_i = moe_intermediate_size**-0.5
        scale_s = shared_intermediate_size**-0.5

        router_w = (torch.randn(num_experts, hidden_size, generator=gen) * scale_h).to(dtype)
        all_gate = (
            torch.randn(num_experts, moe_intermediate_size, hidden_size, generator=gen) * scale_h
        ).to(dtype)
        all_up = (
            torch.randn(num_experts, moe_intermediate_size, hidden_size, generator=gen) * scale_h
        ).to(dtype)
        all_down = (
            torch.randn(num_experts, hidden_size, moe_intermediate_size, generator=gen) * scale_i
        ).to(dtype)
        shared_gate_proj = (
            torch.randn(shared_intermediate_size, hidden_size, generator=gen) * scale_h
        ).to(dtype)
        shared_up_proj = (
            torch.randn(shared_intermediate_size, hidden_size, generator=gen) * scale_h
        ).to(dtype)
        shared_down_proj = (
            torch.randn(hidden_size, shared_intermediate_size, generator=gen) * scale_s
        ).to(dtype)
        shared_gate_weight = (torch.randn(1, hidden_size, generator=gen) * scale_h).to(dtype)
        lm_head_weight = (torch.randn(vocab_size, hidden_size, generator=gen) * scale_h).to(dtype)
        ple_table = (torch.randn(vocab_size, hidden_size, generator=gen) * scale_h).to(dtype)

        lo, hi = self.ownership.local_expert_start, self.ownership.local_expert_end
        self.router_weight = nn.Parameter(router_w)
        self.expert_gate_proj = nn.Parameter(all_gate[lo:hi].contiguous())
        self.expert_up_proj = nn.Parameter(all_up[lo:hi].contiguous())
        self.expert_down_proj = nn.Parameter(all_down[lo:hi].contiguous())
        self.shared_gate_proj = nn.Parameter(shared_gate_proj)
        self.shared_up_proj = nn.Parameter(shared_up_proj)
        self.shared_down_proj = nn.Parameter(shared_down_proj)
        self.shared_gate_weight = nn.Parameter(shared_gate_weight)
        self.lm_head_weight = nn.Parameter(lm_head_weight)
        if include_frozen_ple:
            self.ple_embedding = nn.Parameter(ple_table, requires_grad=False)
        else:
            self.register_parameter("ple_embedding", None)

    def _run_local_experts(
        self,
        dispatched_x: torch.Tensor,
        recv_global_expert_ids: torch.Tensor,
    ) -> torch.Tensor:
        out = dispatched_x * 0.0
        if torch.is_grad_enabled() and (
            self.expert_gate_proj.requires_grad
            or self.expert_up_proj.requires_grad
            or self.expert_down_proj.requires_grad
        ):
            anchor = (
                self.expert_gate_proj.sum() * 0.0
                + self.expert_up_proj.sum() * 0.0
                + self.expert_down_proj.sum() * 0.0
            ).to(dispatched_x.dtype)
            out = out + anchor

        local_ids = recv_global_expert_ids - self.ownership.local_expert_start
        for local_e in range(self.ownership.experts_per_rank):
            idx = torch.nonzero(local_ids == local_e, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            x_e = dispatched_x.index_select(0, idx)
            gate = batch_invariant_linear(
                x_e,
                self.expert_gate_proj[local_e],
                reduction_order="rank_ascending",
                out_dtype=torch.float32,
                main_grad_owner=(self.expert_gate_proj, local_e),
            )
            up = batch_invariant_linear(
                x_e,
                self.expert_up_proj[local_e],
                reduction_order="rank_ascending",
                out_dtype=torch.float32,
                main_grad_owner=(self.expert_up_proj, local_e),
            )
            act = (_row_silu(gate) * up).to(dispatched_x.dtype)
            y_e = batch_invariant_linear(
                act,
                self.expert_down_proj[local_e],
                reduction_order="rank_ascending",
                out_dtype=dispatched_x.dtype,
                main_grad_owner=(self.expert_down_proj, local_e),
            )
            out = out.index_copy(0, idx, y_e)
        return out

    def _run_shared_expert(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate = batch_invariant_linear(
            hidden_states,
            self.shared_gate_proj,
            reduction_order=self.reduction_order,
            out_dtype=torch.float32,
        )
        up = batch_invariant_linear(
            hidden_states,
            self.shared_up_proj,
            reduction_order=self.reduction_order,
            out_dtype=torch.float32,
        )
        act = (_row_silu(gate) * up).to(hidden_states.dtype)
        shared_out = batch_invariant_linear(
            act,
            self.shared_down_proj,
            reduction_order=self.reduction_order,
            out_dtype=torch.float32,
        )
        gate_logit = batch_invariant_linear(
            hidden_states,
            self.shared_gate_weight,
            reduction_order=self.reduction_order,
            out_dtype=torch.float32,
        )
        return _row_sigmoid(gate_logit) * shared_out

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        ep_group: dist.ProcessGroup | None = None,
        target_token_ids: torch.Tensor | None = None,
        override_topk_ids: torch.Tensor | None = None,
        override_topk_weights: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Run one forward pass with unified two-sided entry validation."""
        local_error: str | None = None
        signature: dict[str, Any] | None = None
        try:
            if not isinstance(hidden_states, torch.Tensor) or hidden_states.dim() != 2:
                got_h = (
                    tuple(hidden_states.shape)
                    if isinstance(hidden_states, torch.Tensor)
                    else type(hidden_states).__name__
                )
                raise Qwen4DistributedContractError(
                    f"hidden_states must be 2D [T_local, {self.hidden_size}], got {got_h}"
                )
            if hidden_states.size(1) != self.hidden_size:
                raise Qwen4DistributedContractError(
                    f"hidden_states.size(1) ({hidden_states.size(1)}) != "
                    f"hidden_size ({self.hidden_size})"
                )
            if hidden_states.dtype not in SUPPORTED_DTYPES:
                raise Qwen4DistributedContractError(
                    f"unsupported hidden_states dtype {hidden_states.dtype}"
                )
            if not bool(torch.isfinite(hidden_states).all()):
                raise Qwen4DistributedContractError("hidden_states contains non-finite values")
            if (override_topk_ids is None) != (override_topk_weights is None):
                raise Qwen4DistributedContractError(
                    "override_topk_ids and override_topk_weights must both be provided"
                )
            if target_token_ids is not None:
                if not isinstance(target_token_ids, torch.Tensor) or target_token_ids.dim() != 1:
                    raise Qwen4DistributedContractError("target_token_ids must be a 1D tensor")
                if target_token_ids.dtype not in _INTEGER_DTYPES:
                    raise Qwen4DistributedContractError(
                        f"target_token_ids must have an integer dtype, got {target_token_ids.dtype}"
                    )
                if target_token_ids.size(0) != hidden_states.size(0):
                    raise Qwen4DistributedContractError(
                        f"target_token_ids length ({target_token_ids.size(0)}) != "
                        f"num_local_tokens ({hidden_states.size(0)})"
                    )
                if target_token_ids.numel() > 0:
                    tmin = int(target_token_ids.min().item())
                    tmax = int(target_token_ids.max().item())
                    if tmin < 0 or tmax >= self.vocab_size:
                        raise Qwen4DistributedContractError(
                            f"target_token_ids out of range [0, {self.vocab_size}): "
                            f"min={tmin}, max={tmax}"
                        )
            signature = {
                "contract_version": CONTRACT_VERSION,
                "op": "qwen4_moe_forward_entry",
                "hidden_size": self.hidden_size,
                "vocab_size": self.vocab_size,
                "dtype": str(hidden_states.dtype),
                "has_override": override_topk_ids is not None,
                "has_targets": target_token_ids is not None,
            }
        except Exception as exc:
            local_error = f"{type(exc).__name__}: {exc}"

        _two_sided_handshake(
            ep_group,
            local_ok=(local_error is None),
            local_error=local_error,
            signature=signature,
            context="Qwen4ReducedMoEBlock.forward",
        )

        if override_topk_ids is not None and override_topk_weights is not None:
            topk_ids = override_topk_ids
            topk_weights = override_topk_weights
        else:
            topk_weights, topk_ids = deterministic_softmax_topk_router(
                hidden_states,
                self.router_weight,
                top_k=self.top_k,
                renormalize=True,
                reduction_order=self.reduction_order,
            )

        plan = build_ep_dispatch_plan(
            topk_ids,
            num_experts=self.num_experts,
            hidden_size=self.hidden_size,
            dtype=hidden_states.dtype,
            ep_group=ep_group,
            expected_ownership=self.ownership,
        )
        dispatched_x = ep_dispatch(hidden_states, plan)
        local_out = self._run_local_experts(dispatched_x, plan.recv_global_expert_ids)
        routed_out = ep_combine(local_out, topk_weights, plan, out_dtype=torch.float32)
        shared_out = self._run_shared_expert(hidden_states)
        moe_out = (routed_out + shared_out).to(hidden_states.dtype)

        logits = batch_invariant_linear(
            moe_out,
            self.lm_head_weight,
            reduction_order=self.reduction_order,
            out_dtype=torch.float32,
        )
        selected_logprobs: torch.Tensor | None = None
        if target_token_ids is not None:
            log_probs = F.log_softmax(logits, dim=-1)
            if hidden_states.size(0) == 0:
                selected_logprobs = torch.empty(
                    (0,), dtype=torch.float32, device=hidden_states.device
                )
            else:
                selected_logprobs = log_probs.gather(
                    1, target_token_ids.to(torch.int64).unsqueeze(1)
                ).squeeze(1)

        return {
            "moe_out": moe_out,
            "logits": logits,
            "selected_logprobs": selected_logprobs,
            "topk_ids": topk_ids,
            "topk_weights": topk_weights,
            "route_hash": compute_route_hash(topk_ids, topk_weights),
            "plan": plan,
        }


__all__ = [
    "CONTRACT_VERSION",
    "DeterministicFSDP2Collective",
    "DeterministicFSDP2Sharder",
    "EPDispatchPlan",
    "ExpertOwnershipEntry",
    "ExpertOwnershipLayout",
    "FSDP2ParamSpec",
    "OwnershipComparisonReport",
    "QWEN4_HIDDEN_SIZE",
    "QWEN4_MOE_INTERMEDIATE_SIZE",
    "QWEN4_NUM_EXPERTS",
    "QWEN4_NUM_HIDDEN_LAYERS",
    "QWEN4_PLE_LAYER_IDS",
    "QWEN4_SHARED_EXPERT_INTERMEDIATE_SIZE",
    "QWEN4_TOP_K",
    "Qwen4DistributedContractError",
    "Qwen4EPOwnershipPlan",
    "Qwen4ReducedMoEBlock",
    "Qwen4WS2Provenance",
    "SUPPORTED_DTYPES",
    "SUPPORTED_REDUCTION_ORDERS",
    "SharedExpertOwnershipEntry",
    "VALID_SHARED_EXPERT_MODES",
    "batch_invariant_linear",
    "build_ep_dispatch_plan",
    "build_veomni_ep_ownership",
    "build_vllm_ep_ownership",
    "compare_train_vllm_ep_ownership",
    "compute_route_hash",
    "deterministic_softmax_topk_router",
    "ep_combine",
    "ep_dispatch",
    "raw_tensor_equal",
    "validate_ownership_layout",
    "zero_main_grads",
]
