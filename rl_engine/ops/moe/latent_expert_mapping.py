# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 latent MoE projections and canonical expert dispatch maps."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise
from typing import cast

import torch
from torch import Tensor

from rl_engine.backends.cuda.moe import latent_expert_mapping as cuda
from rl_engine.contracts.operators.latent_moe import (
    DENSE_INTERMEDIATE_SIZE,
    HIDDEN_SIZE,
    LATENT_SIZE,
    MAX_GLOBAL_TOKEN_ID,
    NUM_EXPERTS,
    SHARED_INTERMEDIATE_SIZE,
    TOP_K,
    K31ExpertOwnershipMap,
    K31LayerWeightMap,
    LatentMoEContractError,
    require_layer,
)
from rl_engine.ops.autograd.canonical_backward import (
    CanonicalBackwardSession,
    CanonicalRowOrder,
    active_session,
)


class _GatherLatent(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y_lat: Tensor, token_indices: Tensor, output_slot: Tensor, num_tokens: int):
        ctx.save_for_backward(output_slot)
        ctx.num_tokens = num_tokens
        return y_lat.index_select(0, token_indices)

    @staticmethod
    def backward(ctx, dy_rows: Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        (output_slot,) = ctx.saved_tensors
        num_tokens = ctx.num_tokens
        if num_tokens == 0:
            return dy_rows.new_empty((0, LATENT_SIZE)), None, None, None
        if output_slot.numel() == 0:
            return dy_rows.new_zeros((num_tokens, LATENT_SIZE)), None, None, None
        slot_grads = dy_rows.new_zeros((num_tokens * TOP_K, LATENT_SIZE), dtype=torch.float32)
        slot_grads.index_copy_(0, output_slot.long(), dy_rows.float())
        grid = slot_grads.view(num_tokens, TOP_K, LATENT_SIZE)
        acc = grid[:, 0]
        for slot in range(1, TOP_K):
            acc = acc + grid[:, slot]
        return acc.to(dy_rows.dtype), None, None, None


@dataclass(frozen=True)
class K31ExpertDispatchMap:
    """Owner-local CSR rows with source-local slots and globally unique slot keys."""

    expert_offsets: Tensor
    local_expert_ids: Tensor
    global_expert_ids: Tensor
    token_indices: Tensor
    global_token_ids: Tensor
    slot_indices: Tensor
    route_weights: Tensor
    global_slot_keys: Tensor
    output_slot: Tensor
    num_tokens: int
    ep_size: int = 1

    def gather_latent(self, y_lat: Tensor) -> Tensor:
        """Gather routed rows from source-rank ``y_lat`` (autograd backward requires ``ep_size=1``).

        For ``ep_size > 1``, each owner slice only holds a subset of a token's 16 slots;
        differentiating per-owner slices independently would sum partial slots in rank order
        and break global 0..15 slot invariance. Multi-rank EP backward must return all 16
        ``dx_rows`` slots to the source rank before folding in slot 0..15 order (item 22).
        """
        _bf16(y_lat, (self.num_tokens, LATENT_SIZE), self.token_indices.device, "y_lat")
        if self.ep_size > 1 and y_lat.requires_grad and torch.is_grad_enabled():
            raise LatentMoEContractError(
                "gather_latent autograd backward requires ep_size=1; for EP>1 return all 16 "
                "slot gradients to the source rank before folding in slot 0..15 order"
            )
        return cast(
            Tensor,
            _GatherLatent.apply(y_lat, self.token_indices, self.output_slot, self.num_tokens),
        )

    def scatter_to_slots(self, y_rows: Tensor, T: int) -> Tensor:
        if type(T) is not int or T != self.num_tokens:
            raise LatentMoEContractError("T must match the source token count")
        _bf16(y_rows, (self.output_slot.numel(), LATENT_SIZE), self.output_slot.device, "y_rows")
        rows = y_rows.new_zeros((T * TOP_K, LATENT_SIZE))
        return rows.index_copy_(0, self.output_slot.long(), y_rows).view(T, TOP_K, LATENT_SIZE)


def _capturing(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    with torch.cuda.device(device):
        return torch.cuda.is_current_stream_capturing()


def _check_values(*checks: tuple[Tensor, str]) -> None:
    values = torch.stack([flag for flag, _ in checks])
    if _capturing(values.device):
        # A replay can change the route values. Device assertions keep the
        # checks in the graph and prevent invalid routing from being consumed.
        torch._assert_async(values.all(), "invalid K31 dispatch metadata")
    else:
        for valid, (_, message) in zip(values.tolist(), checks, strict=True):
            if not valid:
                raise LatentMoEContractError(message)


def validate_k31_ep_token_ranges(token_ranges: Iterable[tuple[int, int]]) -> None:
    """Validate one (token_base, T) pair for each source in the EP group.

    Empty intervals consume no IDs. For explicit IDs, the caller checks
    group-wide uniqueness before dispatch.
    """
    limit = MAX_GLOBAL_TOKEN_ID + 1
    intervals = []
    for token_base, count in token_ranges:
        if (
            type(token_base) is not int
            or type(count) is not int
            or not 0 <= token_base <= limit
            or not 0 <= count <= limit - token_base
        ):
            raise LatentMoEContractError("EP token range must lie within [0, 2^59)")
        if count:
            intervals.append((token_base, token_base + count))
    if any(end > start for (_, end), (start, _) in pairwise(sorted(intervals))):
        raise LatentMoEContractError("overlapping EP source token ranges")


def build_k31_expert_dispatch_map(
    topk_ids: Tensor,
    topk_weights: Tensor,
    *,
    ep_size: int = 1,
    ep_rank: int = 0,
    global_token_ids: Tensor | None = None,
    token_base: int = 0,
    layer_idx: int | None = None,
    expected_local_rows: int | None = None,
) -> K31ExpertDispatchMap:
    """Build the owner slice in increasing (expert, global token, slot) order.

    EP>1 CUDA Graph capture requires the caller to supply the fixed
    `expected_local_rows` for this slice. Replay validates that count on device.
    """
    owner = K31ExpertOwnershipMap(ep_size, ep_rank, 1 if layer_idx is None else layer_idx)
    if topk_ids.ndim != 2 or topk_ids.shape[1] != TOP_K:
        raise LatentMoEContractError("topk_ids must have shape [T, 16]")
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise LatentMoEContractError("topk_ids must be int32 or int64")
    if (
        topk_weights.shape != topk_ids.shape
        or topk_weights.dtype != torch.float32
        or topk_weights.device != topk_ids.device
    ):
        raise LatentMoEContractError("topk_weights must be FP32 [T, 16] on the topk_ids device")

    tokens = topk_ids.shape[0]
    max_rows = tokens * TOP_K
    device = topk_ids.device
    if max_rows > torch.iinfo(torch.int32).max:
        raise LatentMoEContractError("dispatch row count exceeds int32 capacity")
    if type(token_base) is not int or token_base < 0:
        raise LatentMoEContractError("token_base must be a nonnegative integer")
    checks: list[tuple[Tensor, str]] = []
    if global_token_ids is None:
        if tokens and token_base + tokens - 1 > MAX_GLOBAL_TOKEN_ID:
            raise LatentMoEContractError("token_base + T - 1 exceeds the 59-bit token ID bound")
        token_ids = torch.arange(tokens, dtype=torch.int64, device=device)
        if tokens:
            token_ids = token_ids + token_base
    else:
        if token_base != 0:
            raise LatentMoEContractError("global_token_ids and nonzero token_base are exclusive")
        token_ids = global_token_ids
        if (
            token_ids.shape != (tokens,)
            or token_ids.dtype != torch.int64
            or token_ids.device != device
        ):
            raise LatentMoEContractError("global_token_ids must be int64 [T] on the router device")
        sorted_ids = token_ids.sort().values
        checks.extend(
            (
                (
                    ((token_ids >= 0) & (token_ids <= MAX_GLOBAL_TOKEN_ID)).all(),
                    "global_token_ids outside [0, 2^59 - 1]",
                ),
                ((sorted_ids[1:] > sorted_ids[:-1]).all(), "duplicate global_token_ids"),
            )
        )
    if expected_local_rows is not None and (
        type(expected_local_rows) is not int or not 0 <= expected_local_rows <= max_rows
    ):
        raise LatentMoEContractError("expected_local_rows must be in [0, T * 16]")
    if ep_size == 1 and expected_local_rows not in (None, max_rows):
        raise LatentMoEContractError("EP=1 owns all T * 16 dispatch rows")
    if ep_size != 1 and expected_local_rows is None and max_rows and _capturing(device):
        raise LatentMoEContractError("EP dispatch capture requires expected_local_rows")

    sorted_experts = topk_ids.sort(dim=-1).values
    checks.extend(
        (
            (((topk_ids >= 0) & (topk_ids < NUM_EXPERTS)).all(), "expert ID out of range"),
            (
                (sorted_experts[:, 1:] > sorted_experts[:, :-1]).all(),
                "duplicate experts in a token",
            ),
            (torch.isfinite(topk_weights).all(), "non-finite route weights"),
        )
    )

    experts = topk_ids.reshape(-1)
    if ep_size != 1:
        local = (experts >= owner.lo) & (experts < owner.hi)
        count = local.sum()
        sort_experts = torch.where(local, experts, NUM_EXPERTS)
        if expected_local_rows is not None:
            checks.append((count == expected_local_rows, "unexpected EP owner row count"))
    else:
        sort_experts = experts

    _check_values(*checks)
    if ep_size == 1:
        rows = max_rows
    elif expected_local_rows is not None:
        rows = expected_local_rows
    else:
        rows = int(count) if max_rows else 0

    slots = torch.arange(TOP_K, dtype=torch.int64, device=device)
    keys = (token_ids[:, None] * TOP_K + slots).reshape(-1)
    if global_token_ids is None:
        # Implicit token IDs already put the flattened slots in key order.
        order = torch.argsort(sort_experts, stable=True)
    else:
        order, _ = cuda.dispatch_order(sort_experts, keys)
    order = order[:rows]
    global_experts = experts.index_select(0, order).int()
    local_experts = global_experts - owner.lo
    offsets = torch.searchsorted(
        local_experts,
        torch.arange(owner.num_local_experts + 1, device=device, dtype=torch.int32),
        out_int32=True,
    )
    token_indices = (order // TOP_K).int()
    return K31ExpertDispatchMap(
        expert_offsets=offsets,
        local_expert_ids=local_experts,
        global_expert_ids=global_experts,
        token_indices=token_indices,
        global_token_ids=token_ids.index_select(0, token_indices),
        slot_indices=(order % TOP_K).int(),
        route_weights=topk_weights.reshape(-1).index_select(0, order),
        global_slot_keys=keys.index_select(0, order),
        output_slot=order.int(),
        num_tokens=tokens,
        ep_size=ep_size,
    )


def regroup_k31_ep_received_rows(
    local_expert_ids: Tensor,
    global_slot_keys: Tensor,
    *,
    ep_size: int = 1,
    layer_idx: int | None = None,
) -> Tensor:
    """Return the row permutation to apply to every field received by this owner."""
    owner = K31ExpertOwnershipMap(ep_size, layer_idx=1 if layer_idx is None else layer_idx)
    if (
        local_expert_ids.ndim != 1
        or local_expert_ids.dtype not in (torch.int32, torch.int64)
        or global_slot_keys.shape != local_expert_ids.shape
        or global_slot_keys.dtype != torch.int64
        or local_expert_ids.device != global_slot_keys.device
    ):
        raise LatentMoEContractError("expected local integer expert IDs and int64 keys [M]")
    order, by_key = cuda.dispatch_order(local_expert_ids, global_slot_keys)
    keys_sorted = global_slot_keys.index_select(0, by_key)
    keys = global_slot_keys.index_select(0, order)
    experts = local_expert_ids.index_select(0, order)
    increasing = (experts[1:] > experts[:-1]) | (
        (experts[1:] == experts[:-1]) & (keys[1:] > keys[:-1])
    )
    _check_values(
        (
            ((experts >= 0) & (experts < owner.num_local_experts)).all(),
            "local expert ID out of range",
        ),
        ((keys >= 0).all(), "global_slot_keys must be nonnegative"),
        ((keys_sorted[1:] > keys_sorted[:-1]).all(), "duplicate owner-local global_slot_keys"),
        (increasing.all(), "dispatch_order_violation"),
    )
    return order


def k31_layer_weight_map(layer_idx: int, config: object) -> K31LayerWeightMap:
    """Resolve the checkpoint keys for a dense or routed Kimi-K3.1 layer."""
    return K31LayerWeightMap.from_config(layer_idx, config)


def _bf16(tensor: Tensor, shape: tuple[int, ...], device: torch.device, name: str) -> None:
    if tensor.shape != shape or tensor.dtype != torch.bfloat16 or tensor.device != device:
        raise LatentMoEContractError(f"{name} must be BF16 {shape} on {device}")


def _matrix_rows(x: Tensor, width: int, name: str) -> int:
    if x.ndim != 2:
        raise LatentMoEContractError(f"{name} must have shape [T, {width}]")
    _bf16(x, (x.shape[0], width), x.device, name)
    return x.shape[0]


def _session_key_cache(
    session: CanonicalBackwardSession,
) -> dict[str, tuple[int, torch.device, set[tuple[int, ...]]]]:
    return cast(
        dict[str, tuple[int, torch.device, set[tuple[int, ...]]]],
        session.__dict__.setdefault("_k31_seen_keys", {}),
    )


def _parameter_id(weight: Tensor, prefix: str, index: int) -> str:
    # A fresh transpose or packed slice creates a new Tensor on every call.
    # Keep distinct leaves independent even if they alias the same storage.
    base = weight._base
    root = weight if weight.is_leaf or base is None else base
    view = (weight.storage_offset(), tuple(weight.shape), weight.stride(), weight.is_neg())
    return f"k31_latent_moe.{prefix}.{index}:{id(root)}:{view}"


def _reductions(
    x: Tensor, logical_keys: Tensor | None, prefix: str, weights: tuple[Tensor, ...]
) -> tuple[cuda.ParameterReduction | None, ...]:
    session = active_session()
    if logical_keys is None:
        if session is not None:
            raise LatentMoEContractError(
                "logical_keys are required in an active CanonicalBackwardSession"
            )
        return (None,) * len(weights)
    if (
        logical_keys.ndim != 2
        or logical_keys.shape[0] != x.shape[0]
        or logical_keys.shape[1] not in (2, 3)
        or logical_keys.dtype not in (torch.int32, torch.int64)
    ):
        raise LatentMoEContractError("logical_keys must be int32 or int64 [T, 2] or [T, 3]")
    fixed_size = _capturing(x.device)
    if fixed_size and logical_keys.device != x.device:
        raise LatentMoEContractError("CUDA Graph capture requires logical_keys on the input device")
    keys = logical_keys.detach().to(device=x.device, dtype=torch.int64, copy=True)
    trainable = tuple(weight.requires_grad and torch.is_grad_enabled() for weight in weights)
    unique: set[tuple[int, ...]] = set()
    if not fixed_size:
        active = [tuple(row) for row in keys.tolist() if row[0] >= 0]
        unique = set(active)
        if len(unique) != len(active):
            raise LatentMoEContractError("duplicate active logical keys within a chunk")

    if not any(trainable):
        if fixed_size:
            # Validate replay inputs even when there is no parameter VJP.
            CanonicalRowOrder.from_keys(keys, fixed_size=True)
        return (None,) * len(weights)
    if session is None:
        order = CanonicalRowOrder.from_keys(keys, fixed_size=fixed_size)
        return tuple(
            cuda.ParameterReduction(None, None, None, order=order) if need else None
            for need in trainable
        )

    ids = tuple(
        _parameter_id(weight, prefix, index) if need else None
        for index, (weight, need) in enumerate(zip(weights, trainable, strict=True))
    )
    if session.backward_started:
        raise LatentMoEContractError("cannot register canonical rows after backward started")
    if session.__dict__.setdefault("_k31_fixed_size", fixed_size) != fixed_size:
        raise LatentMoEContractError("cannot mix captured and eager chunks in one session")
    cache = _session_key_cache(session)
    # Inspect cached per-parameter keys before mutating any state, so a rejected
    # multi-weight call leaves all parameter registrations and caches intact.
    pending_init: dict[str, tuple[int, torch.device, set[tuple[int, ...]]]] = {}
    for parameter_id in ids:
        if parameter_id is None:
            continue
        meta = cache.get(parameter_id)
        if meta is None and not fixed_size:
            entries = session.uses.get(parameter_id)
            if entries:
                seen = {
                    tuple(row) for entry in entries for row in entry.keys.tolist() if row[0] >= 0
                }
                meta = (entries[0].keys.shape[1], entries[0].keys.device, seen)
                pending_init[parameter_id] = meta
        if meta is not None:
            key_width, key_device, seen = meta
            if key_width != keys.shape[1] or key_device != keys.device:
                raise LatentMoEContractError(
                    "logical key width and device must match across chunks"
                )
            if unique and not seen.isdisjoint(unique):
                raise LatentMoEContractError("duplicate active logical keys across chunks")

    cache.update(pending_init)
    # Graph replay can change the padding pattern. Register every captured
    # chunk and check the concatenated keys on-device in backward.
    empty = not fixed_size and not unique
    results: list[cuda.ParameterReduction | None] = []
    for parameter_id in ids:
        if parameter_id is None:
            results.append(None)
            continue
        entry = cache.setdefault(parameter_id, (keys.shape[1], keys.device, set()))
        entry[2].update(unique)
        slot = None if empty else session.register(parameter_id, keys)
        results.append(
            cuda.ParameterReduction(
                session, parameter_id, slot, empty_in_session=empty, fixed_size=fixed_size
            )
        )
    return tuple(results)


def _mlp(
    x: Tensor,
    w_gate: Tensor,
    w_up: Tensor,
    w_down: Tensor,
    intermediate_size: int,
    logical_keys: Tensor | None,
    prefix: str,
) -> Tensor:
    _matrix_rows(x, HIDDEN_SIZE, "x")
    _bf16(w_gate, (intermediate_size, HIDDEN_SIZE), x.device, "w_gate")
    _bf16(w_up, (intermediate_size, HIDDEN_SIZE), x.device, "w_up")
    _bf16(w_down, (HIDDEN_SIZE, intermediate_size), x.device, "w_down")
    cuda.require_sm90(x.device)
    gate_reduction, up_reduction, down_reduction = _reductions(
        x, logical_keys, prefix, (w_gate, w_up, w_down)
    )
    packed = torch.cat(
        (cuda.linear(x, w_gate, gate_reduction), cuda.linear(x, w_up, up_reduction)), dim=-1
    )
    act = cuda.situ_glu(packed)
    return cuda.linear(act, w_down, down_reduction)


def k31_dense_mlp(
    x: Tensor,
    w_gate: Tensor,
    w_up: Tensor,
    w_down: Tensor,
    *,
    layer_idx: int = 0,
    logical_keys: Tensor | None = None,
) -> Tensor:
    """Apply the layer-0 SiTU-GLU MLP with intermediate width 33792."""
    require_layer(layer_idx, routed=False)
    return _mlp(x, w_gate, w_up, w_down, DENSE_INTERMEDIATE_SIZE, logical_keys, "dense")


def k31_latent_down_proj(
    x: Tensor, w_routed_down: Tensor, *, layer_idx: int = 1, logical_keys: Tensor | None = None
) -> Tensor:
    """Project the full-width residual input into the routed-expert space."""
    require_layer(layer_idx, routed=True)
    _matrix_rows(x, HIDDEN_SIZE, "x")
    _bf16(w_routed_down, (LATENT_SIZE, HIDDEN_SIZE), x.device, "w_routed_down")
    cuda.require_sm90(x.device)
    (reduction,) = _reductions(x, logical_keys, "latent_down", (w_routed_down,))
    return cuda.linear(x, w_routed_down, reduction)


def k31_latent_norm_up_proj(
    comb: Tensor,
    w_routed_norm: Tensor,
    w_routed_up: Tensor,
    *,
    layer_idx: int = 1,
    latent_moe_use_norm: bool = True,
    logical_keys: Tensor | None = None,
) -> Tensor:
    """Normalize the combined routed outputs and project them back to width 7168."""
    require_layer(layer_idx, routed=True)
    if latent_moe_use_norm is not True:
        raise LatentMoEContractError("Kimi-K3.1 requires latent_moe_use_norm=True")
    _matrix_rows(comb, LATENT_SIZE, "comb")
    _bf16(w_routed_norm, (LATENT_SIZE,), comb.device, "w_routed_norm")
    _bf16(w_routed_up, (HIDDEN_SIZE, LATENT_SIZE), comb.device, "w_routed_up")
    cuda.require_sm90(comb.device)
    norm_reduction, up_reduction = _reductions(
        comb, logical_keys, "latent_norm_up", (w_routed_norm, w_routed_up)
    )
    norm = cuda.rmsnorm(comb, w_routed_norm, norm_reduction)
    return cuda.linear(norm, w_routed_up, up_reduction)


def k31_shared_experts_mlp(
    x: Tensor,
    w_gate: Tensor,
    w_up: Tensor,
    w_down: Tensor,
    *,
    layer_idx: int = 1,
    logical_keys: Tensor | None = None,
) -> Tensor:
    """Apply both shared experts to the full-width input with packed width 6144."""
    require_layer(layer_idx, routed=True)
    return _mlp(x, w_gate, w_up, w_down, SHARED_INTERMEDIATE_SIZE, logical_keys, "shared")


def k31_latent_moe_add(up: Tensor, sh: Tensor, *, layer_idx: int = 1) -> Tensor:
    """Add full-width routed and shared outputs, with one BF16 rounding."""
    require_layer(layer_idx, routed=True)
    tokens = _matrix_rows(up, HIDDEN_SIZE, "up")
    _bf16(sh, (tokens, HIDDEN_SIZE), up.device, "sh")
    return (up.float() + sh.float()).to(torch.bfloat16)


def k31_latent_moe_provenance() -> dict[str, str]:
    """Describe the arithmetic, ordering, and resolved activation implementation."""
    return {
        "platform": "cuda_sm90",
        "linear": "triton_sm90_fixed_tile_fp32_no_split_k",
        "rmsnorm": "cuda_extension_scale_then_cast",
        "situ_glu": cuda.situ_glu_backend(),
        "dispatch_order": "expert_asc,global_token_asc,slot_asc",
        "parameter_gradients": "canonical_backward_session_logical_key_order",
    }
