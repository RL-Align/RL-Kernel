# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Deterministic, fail-closed EP backward routing and input-gradient combine (Task 26).

This module implements RL-Kernel issue #563 Task 26 on top of the saved forward EP
plan from Task 24 (:mod:`rl_engine.distributed.algorithms.expert_parallel`) and the
EP transports from Tasks 24/25:

- :func:`compute_ep_slot_gradients` derives per-slot expert-output gradients and gate
  weight gradients for ``y[t] = sum_k w[t, k] * E_{e(t,k)}(x[t])`` with FP32 arithmetic
  and one explicit cast per output.
- :func:`dispatch_slot_gradients_to_experts` and
  :func:`return_expert_input_gradients` route ``dy`` to owning expert ranks and expert
  input gradients ``dX`` back through the saved forward mappings (permutations, rank
  counts, plan fingerprint) in reverse, with atomic cross-rank validation handshakes.
- :func:`apply_local_expert_backward` runs the local expert VJP per contiguous expert
  slice using the same local-expert layout as Task 24 ``apply_local_experts``.
- :func:`combine_ep_input_gradients` restores canonical ``(token_idx, slot_idx)`` order
  and sums expert input-gradient slots plus optional other MoE branch gradients (shared
  expert / residual) in a declared fixed order in FP32, casting once at the end.
- :func:`ep_moe_backward` composes the full path; a unilateral validation failure or a
  local expert-VJP failure is exchanged through the same atomic handshakes so all ranks
  fail closed together instead of hanging peers.

Numerical contract (shared with :func:`reference_single_device_moe_backward`):

- ``slot_grad[t, k] = grad_output[t] * topk_weights[t, k]`` evaluated in FP32, with
  masked slots zeroed before the multiply, then cast once to the activation/transport
  dtype (``plan.dtype``).
- ``topk_weight_grad[t, k] = sum_h (slot_outputs[t, k, h] * grad_output[t, h])``
  accumulated in FP32 over the hidden dimension using a fixed pairwise binary-tree
  order (zero-padded to a power of two), masked slots zero, cast once to
  ``topk_weights.dtype``.
- Token input gradients accumulate active slots in the declared fixed order
  (``combine_order`` ``"expert_id"`` ascending, ties broken by slot index, or
  ``"slot_index"``), followed by ``other_branch_grads`` in the caller-provided order,
  in FP32 with a single final cast to the output dtype.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from rl_engine.distributed.algorithms.expert_parallel import (
    _ERROR_CODE_NAMES,
    _ERR_DEVICE_MISMATCH,
    _ERR_INPUT_SHAPE_DTYPE,
    _ERR_NONE,
    _ERR_PLAN_DRIFT,
    _ERR_PLAN_INVARIANT,
    _ERR_TOPOLOGY_RANK,
    _ERR_UNSUPPORTED_DTYPE,
    _SUPPORTED_COMBINE_ORDERS,
    _SUPPORTED_FLOAT_DTYPES,
    _SUPPORTED_INDEX_DTYPES,
    _UNSET_REQUEST_DIGEST,
    EPDispatchPlan,
    EPDispatchResult,
    EPPlanError,
    EPTopology,
    EPTransport,
    TorchDistributedEPTransport,
    _make_handshake_vector,
    _resolve_transport_for_handshake,
    _validate_overlap_meta_tail,
)

_ERR_LOCAL_EXCEPTION = 11

# Distinct stage codes from forward dispatch/return (1/2) and Task 24's later
# plan-finalization stage; backward stages use high values so a mismatched call
# across ranks is always detected by the stage check.
_STAGE_BACKWARD_DISPATCH = 20
_STAGE_BACKWARD_RETURN = 21

ExpertVjpFn = Callable[[int, torch.Tensor, torch.Tensor], torch.Tensor]


def _fixed_order_last_dim_sum(values: torch.Tensor) -> torch.Tensor:
    """Deterministic balanced-tree FP32 sum over the last dimension.

    Explicit elementwise adds (instead of a backend ``sum`` reduction kernel) keep the
    hidden-dimension reduction order identical across CPU and NPU backends.
    Non-power-of-two lengths are zero-padded to the next power of two before the
    pairwise binary-tree fold.
    """
    if not isinstance(values, torch.Tensor) or values.ndim < 1:
        raise EPPlanError("fixed-order sum expects a tensor with a trailing dimension")
    x = values.to(torch.float32)
    width = int(x.size(-1))
    if width == 0:
        return torch.zeros(x.shape[:-1], dtype=torch.float32, device=x.device)
    padded_width = 1
    while padded_width < width:
        padded_width <<= 1
    if padded_width != width:
        pad = torch.zeros(
            (*x.shape[:-1], padded_width - width),
            dtype=torch.float32,
            device=x.device,
        )
        x = torch.cat([x, pad], dim=-1)
    while x.size(-1) > 1:
        half = x.size(-1) // 2
        x = x[..., :half] + x[..., half:]
    return x[..., 0]


@dataclass(frozen=True)
class EPBackwardResult:
    """Result of the deterministic EP MoE backward path."""

    input_grad: torch.Tensor
    """Combined token input gradient ``[num_tokens, hidden_dim]`` (routed + branches)."""
    routed_input_grad: torch.Tensor
    """Routed expert contribution to the token input gradient, before other branches."""
    slot_output_grads: torch.Tensor
    """Canonical ``[num_tokens, top_k, hidden_dim]`` gate-weighted expert-output grads."""
    slot_input_grads: torch.Tensor
    """Canonical ``[num_tokens, top_k, hidden_dim]`` per-slot expert input grads."""
    topk_weight_grad: torch.Tensor
    """Gate weight gradient ``[num_tokens, top_k]`` in ``topk_weights.dtype``."""


def _require_float_dtype(dtype: torch.dtype, name: str) -> None:
    if dtype not in _SUPPORTED_FLOAT_DTYPES:
        raise EPPlanError(f"{name} dtype must be one of float32/bfloat16/float16; got {dtype}")


def _require_tensor(
    value: Any,
    name: str,
    *,
    shape: tuple[int, ...],
    device: torch.device,
    dtypes: tuple[torch.dtype, ...],
) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise EPPlanError(f"{name} must be a torch.Tensor; got {type(value)!r}")
    if tuple(value.shape) != shape:
        raise EPPlanError(f"{name} shape {tuple(value.shape)} != expected {shape}")
    if value.dtype not in dtypes:
        raise EPPlanError(f"{name} dtype {value.dtype} is not supported")
    if value.device != device:
        raise EPPlanError(f"{name} device ({value.device}) != expected device ({device})")
    return value


def _validate_valid_mask(
    plan: EPDispatchPlan,
    valid_mask: torch.Tensor | None,
    *,
    device: torch.device,
) -> torch.Tensor:
    mappings = plan.mappings
    expected_shape = (mappings.num_tokens, mappings.top_k)
    saved_mask = mappings.reconstruct_valid_mask()
    if valid_mask is None:
        return saved_mask
    if not isinstance(valid_mask, torch.Tensor):
        raise EPPlanError("valid_mask must be a torch.Tensor or None")
    if tuple(valid_mask.shape) != expected_shape:
        raise EPPlanError(
            f"valid_mask shape {tuple(valid_mask.shape)} != expected {expected_shape}"
        )
    if valid_mask.dtype != torch.bool:
        raise EPPlanError(f"valid_mask dtype must be bool; got {valid_mask.dtype}")
    if valid_mask.device != device:
        raise EPPlanError(f"valid_mask device ({valid_mask.device}) != expected device ({device})")
    if not torch.equal(valid_mask, saved_mask):
        raise EPPlanError("valid_mask disagrees with saved forward plan valid slots")
    return valid_mask


def _validate_topk_ids_against_plan(
    plan: EPDispatchPlan,
    topk_ids: torch.Tensor,
    *,
    device: torch.device,
) -> None:
    mappings = plan.mappings
    expected_shape = (mappings.num_tokens, mappings.top_k)
    _require_tensor(
        topk_ids,
        "topk_ids",
        shape=expected_shape,
        device=device,
        dtypes=_SUPPORTED_INDEX_DTYPES,
    )
    if mappings.num_valid_slots == 0:
        return
    saved_vflat = mappings._raw("valid_flat_indices")
    saved_veid = mappings._raw("valid_expert_ids")
    cur_veid = topk_ids.reshape(-1).index_select(0, saved_vflat).to(torch.int64)
    if not torch.equal(cur_veid, saved_veid):
        raise EPPlanError("topk_ids on valid slots disagree with saved forward plan expert IDs")


def _validate_other_branches(
    branches: Sequence[torch.Tensor],
    *,
    num_tokens: int,
    hidden_dim: int,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    if isinstance(branches, (str, bytes)) or not isinstance(branches, Sequence):
        raise EPPlanError("other_branch_grads must be a sequence of tensors")
    resolved: list[torch.Tensor] = []
    for idx, branch in enumerate(branches):
        resolved.append(
            _require_tensor(
                branch,
                f"other_branch_grads[{idx}]",
                shape=(num_tokens, hidden_dim),
                device=device,
                dtypes=_SUPPORTED_FLOAT_DTYPES,
            )
        )
    return tuple(resolved)


def compute_ep_slot_gradients(
    slot_outputs: torch.Tensor,
    grad_output: torch.Tensor,
    topk_weights: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    output_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive canonical slot gradients and gate weight gradients from ``grad_output``.

    ``slot_outputs`` is the canonical ``[num_tokens, top_k, hidden_dim]`` expert output
    buffer restored by the forward return path (masked slots may hold arbitrary data,
    including NaN/Inf). Returns ``(slot_grads, topk_weight_grad)`` where ``slot_grads``
    has dtype ``output_dtype`` (default ``slot_outputs.dtype``) and
    ``topk_weight_grad`` has dtype ``topk_weights.dtype``.
    """
    if not isinstance(slot_outputs, torch.Tensor) or slot_outputs.ndim != 3:
        raise EPPlanError("slot_outputs must be a 3D tensor [num_tokens, top_k, hidden_dim]")
    num_tokens, top_k, hidden_dim = (int(d) for d in slot_outputs.shape)
    device = slot_outputs.device
    _require_float_dtype(slot_outputs.dtype, "slot_outputs")
    out_dtype = slot_outputs.dtype if output_dtype is None else output_dtype
    if not isinstance(out_dtype, torch.dtype):
        raise EPPlanError(f"output_dtype must be a torch.dtype; got {out_dtype!r}")
    _require_float_dtype(out_dtype, "output_dtype")
    _require_tensor(
        grad_output,
        "grad_output",
        shape=(num_tokens, hidden_dim),
        device=device,
        dtypes=_SUPPORTED_FLOAT_DTYPES,
    )
    _require_tensor(
        topk_weights,
        "topk_weights",
        shape=(num_tokens, top_k),
        device=device,
        dtypes=_SUPPORTED_FLOAT_DTYPES,
    )
    if valid_mask is None:
        mask = torch.ones((num_tokens, top_k), dtype=torch.bool, device=device)
    else:
        if (
            not isinstance(valid_mask, torch.Tensor)
            or tuple(valid_mask.shape) != (num_tokens, top_k)
            or valid_mask.dtype != torch.bool
            or valid_mask.device != device
        ):
            raise EPPlanError(
                "valid_mask must be a bool tensor of shape [num_tokens, top_k] on the same device"
            )
        mask = valid_mask

    zero = torch.zeros((), dtype=torch.float32, device=device)
    grad_f32 = grad_output.to(torch.float32)
    weights_f32 = topk_weights.to(torch.float32)
    safe_weights = torch.where(mask, weights_f32, zero)
    slots_f32 = slot_outputs.to(torch.float32)
    safe_slots = torch.where(mask.unsqueeze(-1), slots_f32, zero)

    slot_grads_f32 = grad_f32.unsqueeze(1) * safe_weights.unsqueeze(-1)
    slot_grads = torch.where(mask.unsqueeze(-1), slot_grads_f32, zero).to(dtype=out_dtype)

    weight_grad_f32 = _fixed_order_last_dim_sum(safe_slots * grad_f32.unsqueeze(1))
    weight_grad = torch.where(mask, weight_grad_f32, zero).to(dtype=topk_weights.dtype)
    return slot_grads, weight_grad


def _pack_slot_gradients(plan: EPDispatchPlan, slot_grads: torch.Tensor) -> torch.Tensor:
    mappings = plan.mappings
    hidden_dim = plan.hidden_dim
    if mappings.num_valid_slots == 0:
        return torch.empty((0, hidden_dim), dtype=slot_grads.dtype, device=slot_grads.device)
    flat = slot_grads.reshape(mappings.num_tokens * mappings.top_k, hidden_dim)
    valid_flat = mappings._raw("valid_flat_indices")
    send_perm = mappings._raw("send_perm")
    send_indices = valid_flat.index_select(0, send_perm)
    return flat.index_select(0, send_indices).contiguous()


def _unpack_slot_gradients(plan: EPDispatchPlan, returned_packed: torch.Tensor) -> torch.Tensor:
    mappings = plan.mappings
    device = mappings._raw("valid_flat_indices").device
    num_tokens, top_k, hidden_dim = (
        mappings.num_tokens,
        mappings.top_k,
        plan.hidden_dim,
    )
    returned = returned_packed.to(device=device)
    flat = torch.zeros((num_tokens * top_k, hidden_dim), dtype=returned.dtype, device=device)
    if mappings.num_valid_slots > 0:
        inv_send_perm = mappings._raw("inv_send_perm")
        valid_flat = mappings._raw("valid_flat_indices")
        canonical_valid = returned.index_select(0, inv_send_perm)
        flat.index_copy_(0, valid_flat, canonical_valid)
    return flat.view(num_tokens, top_k, hidden_dim)


def pack_ep_slot_gradients(plan: EPDispatchPlan, slot_grads: torch.Tensor) -> torch.Tensor:
    """Pack canonical ``[T, K, H]`` slot gradients into saved send-buffer row order."""
    if not isinstance(plan, EPDispatchPlan):
        raise EPPlanError("plan must be an EPDispatchPlan instance")
    mappings = plan.mappings
    device = mappings._raw("valid_flat_indices").device
    _require_tensor(
        slot_grads,
        "slot_grads",
        shape=(mappings.num_tokens, mappings.top_k, plan.hidden_dim),
        device=device,
        dtypes=(plan.dtype,),
    )
    plan.verify_invariants()
    return _pack_slot_gradients(plan, slot_grads)


def unpack_ep_slot_gradients(plan: EPDispatchPlan, returned_packed: torch.Tensor) -> torch.Tensor:
    """Restore returned packed slot gradients into canonical ``[T, K, H]`` order."""
    if not isinstance(plan, EPDispatchPlan):
        raise EPPlanError("plan must be an EPDispatchPlan instance")
    mappings = plan.mappings
    device = mappings._raw("valid_flat_indices").device
    _require_tensor(
        returned_packed,
        "returned_packed",
        shape=(mappings.num_valid_slots, plan.hidden_dim),
        device=device,
        dtypes=(plan.dtype,),
    )
    plan.verify_invariants()
    return _unpack_slot_gradients(plan, returned_packed)


def _extract_plan_topology(plan: Any) -> EPTopology | None:
    if isinstance(plan, EPDispatchPlan):
        topo = plan.topology
        return topo if isinstance(topo, EPTopology) else None
    topo = getattr(plan, "topology", None)
    return topo if isinstance(topo, EPTopology) else None


def _try_proven_world_handshake_transport(plan: Any) -> EPTransport | None:
    """Return a default-WORLD transport only when plan topology proves EP == WORLD."""
    if not (dist.is_available() and dist.is_initialized()):
        return None
    topo = _extract_plan_topology(plan)
    if topo is None:
        return None
    world_size = dist.get_world_size()
    if (
        topo.ep_world_size <= 1
        or topo.ep_world_size != world_size
        or topo.ep_rank != dist.get_rank()
    ):
        return None
    return TorchDistributedEPTransport()


def _validate_handshake_transport(transport: Any) -> EPTransport:
    if not isinstance(transport, EPTransport):
        raise EPPlanError(
            "invalid transport (communicator unknown): "
            f"expected EPTransport, got {type(transport)!r}"
        )
    try:
        ws = transport.world_size
        rank = transport.rank
    except Exception as exc:
        raise EPPlanError(
            f"invalid transport (communicator unknown): failed to read world_size/rank: {exc}"
        ) from exc
    if (
        isinstance(ws, bool)
        or not isinstance(ws, int)
        or ws < 1
        or isinstance(rank, bool)
        or not isinstance(rank, int)
        or not (0 <= rank < ws)
    ):
        raise EPPlanError(
            f"invalid transport (communicator unknown): world_size={ws!r}, rank={rank!r}"
        )
    return transport


def _fallback_handshake_transport(
    resolved_transport: EPTransport | None,
    *,
    raw_transport: Any,
    plan: Any,
) -> EPTransport | None:
    if resolved_transport is not None:
        return resolved_transport
    if raw_transport is not None:
        return None
    try:
        return _try_proven_world_handshake_transport(plan)
    except Exception:
        return None


def _stage_error_code(exc: BaseException) -> int:
    if isinstance(exc, EPPlanError):
        message = str(exc)
        if "disagree" in message or "drift" in message.lower():
            return _ERR_PLAN_DRIFT
        if "device" in message:
            return _ERR_DEVICE_MISMATCH
        if "dtype" in message:
            return _ERR_UNSUPPORTED_DTYPE
        if "shape" in message:
            return _ERR_INPUT_SHAPE_DTYPE
        return _ERR_PLAN_INVARIANT
    return _ERR_LOCAL_EXCEPTION


def _backward_handshake(
    transport: EPTransport,
    *,
    stage: str,
    stage_code: int,
    local_err_code: int,
    local_err_detail: str,
    plan_fp: int,
    request_digest: Any,
    device: torch.device,
) -> None:
    """Atomic exchange of error status, stage, plan fingerprint, and forward request."""
    ws = int(transport.world_size)
    local_vec = _make_handshake_vector(
        [local_err_code, stage_code, plan_fp, request_digest], ws, device=device
    )
    gathered = transport.all_gather_int64(local_vec).to("cpu")
    if gathered.size(0) != ws:
        raise EPPlanError("EP backward handshake returned inconsistent rank count")
    err_ranks = [
        (r, int(gathered[r, 0].item()))
        for r in range(ws)
        if int(gathered[r, 0].item()) != _ERR_NONE
    ]
    if err_ranks:
        summary = ", ".join(
            f"rank {r}: {_ERROR_CODE_NAMES.get(code, f'code_{code}')}" for r, code in err_ranks
        )
        local_note = f" (local detail: {local_err_detail})" if local_err_detail else ""
        raise EPPlanError(f"EP {stage} validation failed across ranks: {summary}{local_note}")
    for col, name in (
        (1, "stage"),
        (2, "plan fingerprint"),
        (3, "forward request instance"),
    ):
        values = [int(gathered[r, col].item()) for r in range(ws)]
        if len(set(values)) != 1:
            raise EPPlanError(f"Cross-rank EP {stage} {name} mismatch: per-rank values={values}")
    _validate_overlap_meta_tail(gathered, ws, stage)


def dispatch_slot_gradients_to_experts(
    plan: EPDispatchPlan,
    slot_grads: torch.Tensor,
    transport: EPTransport | None = None,
    *,
    request_digest: int | None = None,
) -> torch.Tensor:
    """Route canonical ``[T, K, H]`` slot gradients to owning expert ranks.

    Returns ``grouped_grads`` of shape ``[total_recv_slots, hidden_dim]`` aligned with
    the local-expert grouped ``expert_inputs`` produced by Task 24 ``dispatch``.
    """
    resolved_transport: EPTransport | None = None
    err_code = _ERR_NONE
    err_detail = ""
    plan_fp = -1
    plan_device = torch.device("cpu")
    handshake_request_digest = _UNSET_REQUEST_DIGEST if request_digest is None else request_digest

    try:
        if transport is not None:
            resolved_transport = _validate_handshake_transport(transport)
        if request_digest is not None:
            if isinstance(request_digest, bool) or not isinstance(request_digest, int):
                raise EPPlanError("request_digest must be an int in [0, 2**63) or None")
            if not 0 <= request_digest < (1 << 63):
                raise EPPlanError(
                    f"request_digest must satisfy 0 <= digest < 2**63; got {request_digest!r}"
                )
        if not isinstance(plan, EPDispatchPlan):
            raise EPPlanError("plan must be an EPDispatchPlan instance")
        if resolved_transport is None:
            resolved_transport = _resolve_transport_for_handshake(plan, None)
        mappings = plan.mappings
        plan_device = mappings._raw("valid_flat_indices").device
        plan_fp = plan.plan_fingerprint()
        if (
            resolved_transport.world_size != plan.topology.ep_world_size
            or resolved_transport.rank != plan.topology.ep_rank
        ):
            err_code = _ERR_TOPOLOGY_RANK
            err_detail = (
                f"Transport (world_size={resolved_transport.world_size}, "
                f"rank={resolved_transport.rank}) does not match plan topology "
                f"(world_size={plan.topology.ep_world_size}, "
                f"rank={plan.topology.ep_rank})"
            )
        else:
            plan.verify_invariants()
            _require_tensor(
                slot_grads,
                "slot_grads",
                shape=(mappings.num_tokens, mappings.top_k, plan.hidden_dim),
                device=plan_device,
                dtypes=(plan.dtype,),
            )
    except Exception as exc:
        if err_code == _ERR_NONE:
            err_code = _stage_error_code(exc)
        err_detail = str(exc)

    resolved_transport = _fallback_handshake_transport(
        resolved_transport, raw_transport=transport, plan=plan
    )
    if resolved_transport is not None:
        _backward_handshake(
            resolved_transport,
            stage="backward_dispatch",
            stage_code=_STAGE_BACKWARD_DISPATCH,
            local_err_code=err_code,
            local_err_detail=err_detail,
            plan_fp=plan_fp,
            request_digest=handshake_request_digest,
            device=plan_device,
        )
    if err_code != _ERR_NONE:
        raise EPPlanError(err_detail)
    assert resolved_transport is not None

    mappings = plan.mappings
    send_buf = _pack_slot_gradients(plan, slot_grads)
    recv_buf = resolved_transport.all_to_all_v(
        send_buf,
        mappings.send_rank_counts,
        mappings.recv_rank_counts,
    )
    if mappings.total_recv_slots > 0:
        recv_perm = mappings._raw("recv_expert_perm")
        return recv_buf.index_select(0, recv_perm).contiguous()
    return torch.empty((0, plan.hidden_dim), dtype=plan.dtype, device=plan_device)


def apply_local_expert_backward(
    dispatch_result: EPDispatchResult,
    grouped_grads: torch.Tensor,
    expert_vjp_fn: ExpertVjpFn,
) -> torch.Tensor:
    """Apply ``expert_vjp_fn(global_expert_id, x_e, dy_e) -> dx_e`` per local expert.

    ``grouped_grads`` must be aligned with ``dispatch_result.expert_inputs`` (output of
    :func:`dispatch_slot_gradients_to_experts`). Returns local expert input gradients in
    the same ``[total_recv_slots, hidden_dim]`` layout.
    """
    if not isinstance(dispatch_result, EPDispatchResult):
        raise EPPlanError("dispatch_result must be an EPDispatchResult instance")
    if not callable(expert_vjp_fn):
        raise EPPlanError("expert_vjp_fn must be callable")
    mappings = dispatch_result.saved_route
    inputs = dispatch_result.expert_inputs
    if inputs.ndim != 2:
        raise EPPlanError("dispatch_result.expert_inputs must be 2D")
    hidden_dim = int(inputs.size(1))
    expected = (mappings.total_recv_slots, hidden_dim)
    if tuple(inputs.shape) != expected:
        raise EPPlanError(
            f"dispatch_result.expert_inputs shape {tuple(inputs.shape)} != expected {expected}"
        )
    _require_tensor(
        grouped_grads,
        "grouped_grads",
        shape=expected,
        device=inputs.device,
        dtypes=(inputs.dtype,),
    )
    if inputs.size(0) == 0:
        return torch.empty_like(inputs)
    local_ids = mappings.topology.local_expert_ids()
    offsets = mappings.local_expert_offsets
    outputs = torch.empty_like(inputs)
    for local_idx, global_eid in enumerate(local_ids):
        start = offsets[local_idx]
        end = offsets[local_idx + 1]
        if end > start:
            dx_slice = expert_vjp_fn(
                global_eid,
                inputs[start:end],
                grouped_grads[start:end],
            )
            if (
                not isinstance(dx_slice, torch.Tensor)
                or tuple(dx_slice.shape) != (end - start, hidden_dim)
                or dx_slice.dtype != inputs.dtype
                or dx_slice.device != inputs.device
            ):
                raise EPPlanError(
                    f"expert_vjp_fn({global_eid}) returned an incompatible tensor; "
                    f"expected shape={(end - start, hidden_dim)}, dtype={inputs.dtype}, "
                    f"device={inputs.device}"
                )
            outputs[start:end].copy_(dx_slice)
    return outputs


def return_expert_input_gradients(
    plan: EPDispatchPlan,
    grouped_dx: torch.Tensor | None,
    transport: EPTransport | None = None,
    *,
    request_digest: int | None = None,
    _local_error: BaseException | None = None,
) -> torch.Tensor:
    """Return local expert input gradients to origin ranks in canonical ``[T, K, H]``.

    ``_local_error`` is an internal hook used by :func:`ep_moe_backward` to propagate a
    unilateral expert-VJP failure through the pre-transport handshake so peers abort
    together instead of waiting on the return all-to-all.
    """
    resolved_transport: EPTransport | None = None
    err_code = _ERR_NONE
    err_detail = ""
    plan_fp = -1
    plan_device = torch.device("cpu")
    handshake_request_digest = _UNSET_REQUEST_DIGEST if request_digest is None else request_digest

    try:
        if transport is not None:
            resolved_transport = _validate_handshake_transport(transport)
        if request_digest is not None:
            if isinstance(request_digest, bool) or not isinstance(request_digest, int):
                raise EPPlanError("request_digest must be an int in [0, 2**63) or None")
            if not 0 <= request_digest < (1 << 63):
                raise EPPlanError(
                    f"request_digest must satisfy 0 <= digest < 2**63; got {request_digest!r}"
                )
        if not isinstance(plan, EPDispatchPlan):
            raise EPPlanError("plan must be an EPDispatchPlan instance")
        if resolved_transport is None:
            resolved_transport = _resolve_transport_for_handshake(plan, None)
        mappings = plan.mappings
        plan_device = mappings._raw("valid_flat_indices").device
        plan_fp = plan.plan_fingerprint()
        if _local_error is not None:
            err_code = _ERR_LOCAL_EXCEPTION
            err_detail = f"{type(_local_error).__name__}: {_local_error}"
        elif (
            resolved_transport.world_size != plan.topology.ep_world_size
            or resolved_transport.rank != plan.topology.ep_rank
        ):
            err_code = _ERR_TOPOLOGY_RANK
            err_detail = (
                f"Transport (world_size={resolved_transport.world_size}, "
                f"rank={resolved_transport.rank}) does not match plan topology "
                f"(world_size={plan.topology.ep_world_size}, "
                f"rank={plan.topology.ep_rank})"
            )
        else:
            plan.verify_invariants()
            _require_tensor(
                grouped_dx,
                "grouped_dx",
                shape=(mappings.total_recv_slots, plan.hidden_dim),
                device=plan_device,
                dtypes=(plan.dtype,),
            )
    except Exception as exc:
        if err_code == _ERR_NONE:
            err_code = _stage_error_code(exc)
        err_detail = str(exc)

    resolved_transport = _fallback_handshake_transport(
        resolved_transport, raw_transport=transport, plan=plan
    )
    if resolved_transport is not None:
        _backward_handshake(
            resolved_transport,
            stage="backward_return",
            stage_code=_STAGE_BACKWARD_RETURN,
            local_err_code=err_code,
            local_err_detail=err_detail,
            plan_fp=plan_fp,
            request_digest=handshake_request_digest,
            device=plan_device,
        )
    if err_code != _ERR_NONE:
        raise EPPlanError(err_detail)
    assert resolved_transport is not None
    assert grouped_dx is not None

    mappings = plan.mappings
    if mappings.total_recv_slots > 0:
        inv_recv_perm = mappings._raw("inv_recv_expert_perm")
        return_send = grouped_dx.index_select(0, inv_recv_perm).contiguous()
    else:
        return_send = torch.empty((0, plan.hidden_dim), dtype=plan.dtype, device=plan_device)
    returned = resolved_transport.all_to_all_v(
        return_send,
        mappings.recv_rank_counts,
        mappings.send_rank_counts,
    )
    return _unpack_slot_gradients(plan, returned)


def _routed_gradient_accum_fp32(
    slot_grads: torch.Tensor,
    topk_ids: torch.Tensor,
    valid_mask: torch.Tensor,
    combine_order: str,
) -> torch.Tensor:
    if combine_order not in _SUPPORTED_COMBINE_ORDERS:
        raise EPPlanError(
            f"Unsupported combine_order {combine_order!r}; "
            f"expected one of {_SUPPORTED_COMBINE_ORDERS}"
        )
    num_tokens, top_k, hidden_dim = (int(d) for d in slot_grads.shape)
    device = slot_grads.device
    if num_tokens == 0:
        return torch.zeros((0, hidden_dim), dtype=torch.float32, device=device)
    if combine_order == "expert_id":
        if bool(valid_mask.any().item()):
            max_sentinel = int(topk_ids[valid_mask].to(torch.int64).max().item()) + 1
        else:
            max_sentinel = 1
        safe_ids = torch.where(
            valid_mask,
            topk_ids.to(torch.int64),
            torch.full_like(topk_ids, max_sentinel, dtype=torch.int64),
        )
        order = torch.argsort(safe_ids, dim=1, stable=True)
        gather_idx = order.unsqueeze(-1).expand(-1, -1, hidden_dim)
        ordered_slots = torch.gather(slot_grads, dim=1, index=gather_idx)
        ordered_valid = torch.gather(valid_mask, dim=1, index=order)
    else:
        ordered_slots = slot_grads
        ordered_valid = valid_mask

    acc = torch.zeros((num_tokens, hidden_dim), dtype=torch.float32, device=device)
    zero = torch.zeros((), dtype=torch.float32, device=device)
    for k in range(top_k):
        valid_k = ordered_valid[:, k].unsqueeze(-1)
        # Zero masked slots before adding so NaN/Inf in dropped slots cannot leak.
        safe_slot = torch.where(valid_k, ordered_slots[:, k, :].to(torch.float32), zero)
        acc = acc + safe_slot
    return acc


def combine_ep_input_gradients(
    slot_grads: torch.Tensor,
    topk_ids: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    combine_order: str = "expert_id",
    other_branch_grads: Sequence[torch.Tensor] = (),
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Combine canonical ``[T, K, H]`` slot gradients into token input gradients.

    Active slots are summed in ``combine_order`` (``"expert_id"`` ascending stable or
    ``"slot_index"``), followed by ``other_branch_grads`` in the order provided (for
    example shared-expert gradient, then residual gradient), all accumulated in FP32
    and cast once to ``output_dtype`` (default ``slot_grads.dtype``).
    """
    if not isinstance(slot_grads, torch.Tensor) or slot_grads.ndim != 3:
        raise EPPlanError("slot_grads must be a 3D tensor [num_tokens, top_k, hidden_dim]")
    num_tokens, top_k, hidden_dim = (int(d) for d in slot_grads.shape)
    device = slot_grads.device
    _require_float_dtype(slot_grads.dtype, "slot_grads")
    out_dtype = slot_grads.dtype if output_dtype is None else output_dtype
    if not isinstance(out_dtype, torch.dtype):
        raise EPPlanError(f"output_dtype must be a torch.dtype; got {out_dtype!r}")
    _require_float_dtype(out_dtype, "output_dtype")
    _require_tensor(
        topk_ids,
        "topk_ids",
        shape=(num_tokens, top_k),
        device=device,
        dtypes=_SUPPORTED_INDEX_DTYPES,
    )
    if valid_mask is None:
        mask = torch.ones((num_tokens, top_k), dtype=torch.bool, device=device)
    else:
        if (
            not isinstance(valid_mask, torch.Tensor)
            or tuple(valid_mask.shape) != (num_tokens, top_k)
            or valid_mask.dtype != torch.bool
            or valid_mask.device != device
        ):
            raise EPPlanError(
                "valid_mask must be a bool tensor of shape [num_tokens, top_k] on the same device"
            )
        mask = valid_mask
    branches = _validate_other_branches(
        other_branch_grads,
        num_tokens=num_tokens,
        hidden_dim=hidden_dim,
        device=device,
    )
    acc = _routed_gradient_accum_fp32(slot_grads, topk_ids, mask, combine_order)
    for branch in branches:
        acc = acc + branch.to(torch.float32)
    return acc.to(dtype=out_dtype)


def ep_moe_backward(
    plan: EPDispatchPlan,
    dispatch_result: EPDispatchResult,
    *,
    grad_output: torch.Tensor,
    slot_outputs: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    expert_vjp_fn: ExpertVjpFn,
    valid_mask: torch.Tensor | None = None,
    transport: EPTransport | None = None,
    other_branch_grads: Sequence[torch.Tensor] = (),
    output_dtype: torch.dtype | None = None,
) -> EPBackwardResult:
    """Run the full deterministic EP MoE backward path for one layer step.

    The forward plan and dispatch result must come from the same Task 24 forward call
    (``dispatch_result.saved_route is plan.mappings``). Both transport phases carry an
    atomic cross-rank handshake (stage + plan fingerprint + local error status), so a
    unilateral shape/dtype/plan/rank mismatch or a local expert-VJP failure aborts every
    rank together with :class:`EPPlanError`.
    """
    resolved_transport: EPTransport | None = None
    err_code = _ERR_NONE
    err_detail = ""
    plan_fp = -1
    plan_device = torch.device("cpu")
    slot_grads: torch.Tensor | None = None
    topk_weight_grad: torch.Tensor | None = None
    resolved_mask: torch.Tensor | None = None
    out_dtype: torch.dtype | None = None
    branches: tuple[torch.Tensor, ...] = ()
    request_digest = _UNSET_REQUEST_DIGEST

    try:
        if transport is not None:
            resolved_transport = _validate_handshake_transport(transport)
        if not isinstance(plan, EPDispatchPlan):
            raise EPPlanError("plan must be an EPDispatchPlan instance")
        if resolved_transport is None:
            resolved_transport = _resolve_transport_for_handshake(plan, None)
        if not isinstance(dispatch_result, EPDispatchResult):
            raise EPPlanError("dispatch_result must be an EPDispatchResult instance")
        mappings = plan.mappings
        plan_device = mappings._raw("valid_flat_indices").device
        plan_fp = plan.plan_fingerprint()
        if (
            resolved_transport.world_size != plan.topology.ep_world_size
            or resolved_transport.rank != plan.topology.ep_rank
        ):
            err_code = _ERR_TOPOLOGY_RANK
            err_detail = (
                f"Transport (world_size={resolved_transport.world_size}, "
                f"rank={resolved_transport.rank}) does not match plan topology "
                f"(world_size={plan.topology.ep_world_size}, "
                f"rank={plan.topology.ep_rank})"
            )
        else:
            plan.verify_invariants()
            if dispatch_result.saved_route is not mappings:
                raise EPPlanError(
                    "dispatch_result.saved_route does not come from this forward plan"
                )
            if (
                isinstance(dispatch_result.request_digest, bool)
                or not isinstance(dispatch_result.request_digest, int)
                or dispatch_result.request_digest == _UNSET_REQUEST_DIGEST
                or not 0 <= dispatch_result.request_digest < (1 << 63)
            ):
                raise EPPlanError("dispatch_result has no bound forward request instance digest")
            request_digest = int(dispatch_result.request_digest)
            out_dtype = plan.dtype if output_dtype is None else output_dtype
            if not isinstance(out_dtype, torch.dtype):
                raise EPPlanError(f"output_dtype must be a torch.dtype; got {out_dtype!r}")
            _require_float_dtype(out_dtype, "output_dtype")
            if not callable(expert_vjp_fn):
                raise EPPlanError("expert_vjp_fn must be callable")
            num_tokens, top_k, hidden_dim = (
                mappings.num_tokens,
                mappings.top_k,
                plan.hidden_dim,
            )
            _require_tensor(
                grad_output,
                "grad_output",
                shape=(num_tokens, hidden_dim),
                device=plan_device,
                dtypes=_SUPPORTED_FLOAT_DTYPES,
            )
            _require_tensor(
                slot_outputs,
                "slot_outputs",
                shape=(num_tokens, top_k, hidden_dim),
                device=plan_device,
                dtypes=(plan.dtype,),
            )
            _require_tensor(
                topk_weights,
                "topk_weights",
                shape=(num_tokens, top_k),
                device=plan_device,
                dtypes=_SUPPORTED_FLOAT_DTYPES,
            )
            _validate_topk_ids_against_plan(plan, topk_ids, device=plan_device)
            resolved_mask = _validate_valid_mask(plan, valid_mask, device=plan_device)
            expert_inputs = dispatch_result.expert_inputs
            if (
                not isinstance(expert_inputs, torch.Tensor)
                or tuple(expert_inputs.shape) != (mappings.total_recv_slots, hidden_dim)
                or expert_inputs.dtype != plan.dtype
                or expert_inputs.device != plan_device
            ):
                raise EPPlanError("dispatch_result.expert_inputs is incompatible with plan layout")
            branches = _validate_other_branches(
                other_branch_grads,
                num_tokens=num_tokens,
                hidden_dim=hidden_dim,
                device=plan_device,
            )
            slot_grads, topk_weight_grad = compute_ep_slot_gradients(
                slot_outputs,
                grad_output,
                topk_weights,
                resolved_mask,
                output_dtype=plan.dtype,
            )
    except Exception as exc:
        if err_code == _ERR_NONE:
            err_code = _stage_error_code(exc)
        err_detail = str(exc)

    resolved_transport = _fallback_handshake_transport(
        resolved_transport, raw_transport=transport, plan=plan
    )
    if resolved_transport is not None:
        _backward_handshake(
            resolved_transport,
            stage="backward_dispatch",
            stage_code=_STAGE_BACKWARD_DISPATCH,
            local_err_code=err_code,
            local_err_detail=err_detail,
            plan_fp=plan_fp,
            request_digest=request_digest,
            device=plan_device,
        )
    if err_code != _ERR_NONE:
        raise EPPlanError(err_detail)
    assert resolved_transport is not None
    assert slot_grads is not None and topk_weight_grad is not None
    assert resolved_mask is not None and out_dtype is not None

    mappings = plan.mappings
    send_buf = _pack_slot_gradients(plan, slot_grads)
    recv_buf = resolved_transport.all_to_all_v(
        send_buf,
        mappings.send_rank_counts,
        mappings.recv_rank_counts,
    )
    if mappings.total_recv_slots > 0:
        recv_perm = mappings._raw("recv_expert_perm")
        grouped_grads = recv_buf.index_select(0, recv_perm).contiguous()
    else:
        grouped_grads = torch.empty((0, plan.hidden_dim), dtype=plan.dtype, device=plan_device)

    vjp_error: BaseException | None = None
    grouped_dx: torch.Tensor | None = None
    try:
        grouped_dx = apply_local_expert_backward(dispatch_result, grouped_grads, expert_vjp_fn)
    except Exception as exc:
        vjp_error = exc

    canonical_slot_grads = return_expert_input_gradients(
        plan,
        grouped_dx,
        resolved_transport,
        request_digest=request_digest,
        _local_error=vjp_error,
    )

    routed_acc = _routed_gradient_accum_fp32(
        canonical_slot_grads, topk_ids, resolved_mask, plan.combine_order
    )
    total_acc = routed_acc
    for branch in branches:
        total_acc = total_acc + branch.to(torch.float32)
    return EPBackwardResult(
        input_grad=total_acc.to(dtype=out_dtype),
        routed_input_grad=routed_acc.to(dtype=out_dtype),
        slot_output_grads=slot_grads,
        slot_input_grads=canonical_slot_grads,
        topk_weight_grad=topk_weight_grad,
    )


def reference_single_device_moe_backward(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    grad_output: torch.Tensor,
    expert_fn: Callable[[int, torch.Tensor], torch.Tensor],
    expert_vjp_fn: ExpertVjpFn,
    valid_mask: torch.Tensor | None = None,
    *,
    combine_order: str = "expert_id",
    other_branch_grads: Sequence[torch.Tensor] = (),
    output_dtype: torch.dtype | None = None,
) -> EPBackwardResult:
    """Independent single-device golden oracle for EP MoE backward.

    Mirrors the forward oracle in ``expert_parallel.reference_single_device_moe_forward``:
    runs token by token in the declared fixed combine order using only public math, with
    FP32 accumulation and the same single-cast points as the distributed path.
    """
    if not isinstance(hidden_states, torch.Tensor) or hidden_states.ndim != 2:
        raise EPPlanError("hidden_states must be 2D [num_tokens, hidden_dim]")
    num_tokens, hidden_dim = (int(d) for d in hidden_states.shape)
    device = hidden_states.device
    _require_float_dtype(hidden_states.dtype, "hidden_states")
    if not isinstance(topk_ids, torch.Tensor) or topk_ids.ndim != 2:
        raise EPPlanError("topk_ids must be 2D [num_tokens, top_k]")
    top_k = int(topk_ids.shape[1])
    if top_k < 1:
        raise EPPlanError("top_k must be >= 1")
    _require_tensor(
        topk_ids,
        "topk_ids",
        shape=(num_tokens, top_k),
        device=device,
        dtypes=_SUPPORTED_INDEX_DTYPES,
    )
    _require_tensor(
        topk_weights,
        "topk_weights",
        shape=(num_tokens, top_k),
        device=device,
        dtypes=_SUPPORTED_FLOAT_DTYPES,
    )
    _require_tensor(
        grad_output,
        "grad_output",
        shape=(num_tokens, hidden_dim),
        device=device,
        dtypes=_SUPPORTED_FLOAT_DTYPES,
    )
    if combine_order not in _SUPPORTED_COMBINE_ORDERS:
        raise EPPlanError(
            f"Unsupported combine_order {combine_order!r}; "
            f"expected one of {_SUPPORTED_COMBINE_ORDERS}"
        )
    out_dtype = hidden_states.dtype if output_dtype is None else output_dtype
    if not isinstance(out_dtype, torch.dtype):
        raise EPPlanError(f"output_dtype must be a torch.dtype; got {out_dtype!r}")
    _require_float_dtype(out_dtype, "output_dtype")
    if valid_mask is None:
        mask = torch.ones((num_tokens, top_k), dtype=torch.bool, device=device)
    else:
        if (
            not isinstance(valid_mask, torch.Tensor)
            or tuple(valid_mask.shape) != (num_tokens, top_k)
            or valid_mask.dtype != torch.bool
            or valid_mask.device != device
        ):
            raise EPPlanError(
                "valid_mask must be a bool tensor of shape [num_tokens, top_k] on the same device"
            )
        mask = valid_mask
    branches = _validate_other_branches(
        other_branch_grads,
        num_tokens=num_tokens,
        hidden_dim=hidden_dim,
        device=device,
    )

    slot_grads = torch.zeros(
        (num_tokens, top_k, hidden_dim), dtype=hidden_states.dtype, device=device
    )
    slot_input_grads = torch.zeros(
        (num_tokens, top_k, hidden_dim), dtype=hidden_states.dtype, device=device
    )
    topk_weight_grad = torch.zeros((num_tokens, top_k), dtype=topk_weights.dtype, device=device)
    routed = torch.zeros((num_tokens, hidden_dim), dtype=torch.float32, device=device)

    for t in range(num_tokens):
        active: list[tuple[int, int]] = []
        for k in range(top_k):
            if bool(mask[t, k].item()):
                active.append((int(topk_ids[t, k].item()), k))
        if combine_order == "expert_id":
            active.sort(key=lambda pair: (pair[0], pair[1]))
        x_t = hidden_states[t : t + 1]
        dy_t = grad_output[t].to(torch.float32)
        for eid, k in active:
            expert_y = expert_fn(eid, x_t).squeeze(0).to(torch.float32)
            weight = topk_weights[t, k].to(torch.float32)
            d_slot_f32 = dy_t * weight
            slot_grads[t, k] = d_slot_f32.to(dtype=hidden_states.dtype)
            topk_weight_grad[t, k] = _fixed_order_last_dim_sum(expert_y * dy_t).to(
                dtype=topk_weights.dtype
            )
            dx_slot = expert_vjp_fn(eid, x_t, slot_grads[t, k].unsqueeze(0))
            dx_row = dx_slot.squeeze(0).to(dtype=hidden_states.dtype)
            slot_input_grads[t, k] = dx_row
            routed[t] = routed[t] + dx_row.to(torch.float32)

    total = routed
    for branch in branches:
        total = total + branch.to(torch.float32)
    return EPBackwardResult(
        input_grad=total.to(dtype=out_dtype),
        routed_input_grad=routed.to(dtype=out_dtype),
        slot_output_grads=slot_grads,
        slot_input_grads=slot_input_grads,
        topk_weight_grad=topk_weight_grad,
    )


__all__ = [
    "EPBackwardResult",
    "apply_local_expert_backward",
    "combine_ep_input_gradients",
    "compute_ep_slot_gradients",
    "dispatch_slot_gradients_to_experts",
    "ep_moe_backward",
    "pack_ep_slot_gradients",
    "reference_single_device_moe_backward",
    "return_expert_input_gradients",
    "unpack_ep_slot_gradients",
]
