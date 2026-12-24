# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Deterministic DP- and CP/SP-aware GRPO loss."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator

import torch

from rl_engine.contracts.operators.logprob import LogprobContractError
from rl_engine.contracts.operators.loss import (
    AdvantageNormalizer,
    GRPOLossContract,
    KLEstimator,
    LossContractError,
    TokenNormalizer,
)
from rl_engine.reference.definitions import _fp32_bits
from rl_engine.reference.logprob.vocab_parallel_logp import (
    _TORCH_TO_CONTRACT_DTYPE,
    DEFAULT_NUM_VOCAB_TILES,
    VocabParallelLogprobOp,
    _tile_size,
    _validate_active_targets,
)
from rl_engine.reference.loss.group_advantages import group_advantages_fixed_order

BACKEND_ID = "pytorch-distributed-grpo-loss-ws2"

# Channel layout of the packed per-sequence tensor moved by the single fp32
# all-gather; counts travel separately as integers so they stay exact.
_CH_POLICY = 0
_CH_KL = 1


@dataclass(frozen=True)
class GRPOLossResult:
    """Scalar loss terms, per-sequence diagnostics, and bound provenance.

    Unpacks as ``loss, policy_loss, kl`` so it can stand in for the tuple the
    single-GPU GRPO ops return.

    The ``per_sequence_*`` vectors are the reduction's last mesh-independent
    intermediate, detached and replicated on every rank.  They are the right
    surface for comparing two configurations: the scalar loss averages
    ``num_sequences`` totals into 24 mantissa bits and routinely rounds a real
    reordering away, whereas the per-sequence vector preserves it.  They also
    give a drift report somewhere to point when one sequence is responsible.
    """

    loss: torch.Tensor
    policy_loss: torch.Tensor
    kl: torch.Tensor
    advantages: torch.Tensor
    per_sequence_policy: torch.Tensor
    per_sequence_kl: torch.Tensor
    per_sequence_active_tokens: torch.Tensor
    provenance: dict[str, Any] = field(default_factory=dict)

    def __iter__(self) -> Iterator[torch.Tensor]:
        yield from (self.loss, self.policy_loss, self.kl)


def _require_distributed_initialized():
    import torch.distributed as dist

    if not dist.is_available():
        raise LossContractError("distributed GRPO loss requires torch.distributed.")
    if not dist.is_initialized():
        raise LossContractError(
            "distributed GRPO loss requires an initialized process group when "
            "the contract declares dp_world_size > 1."
        )
    return dist


def _validate_group_membership(
    dist: Any,
    group: Any,
    world_size: int,
    rank: int,
    *,
    axis_name: str,
) -> None:
    group_world = dist.get_world_size(group=group)
    group_rank = dist.get_rank(group=group)
    if group_world != world_size:
        raise LossContractError(
            f"{axis_name}_group world size {group_world} does not match the contract "
            f"{axis_name}_world_size={world_size}; pass the {axis_name.upper()} subgroup, "
            "not the global group"
        )
    if group_rank != rank:
        raise LossContractError(
            f"{axis_name}_group rank {group_rank} does not match the contract "
            f"{axis_name}_rank={rank}"
        )


def _resolve_mesh_groups(
    contract: GRPOLossContract,
    dp_group: Any,
    cp_group: Any,
    tp_group: Any,
) -> tuple[list[tuple[str, Any]], LossContractError | None]:
    sharding = contract.sharding
    tp_sharding = contract.logprob.sharding
    axes: list[tuple[str, Any]] = []
    group_error: LossContractError | None = None

    for axis_name, group, world_size, rank in (
        ("dp", dp_group, sharding.dp_world_size, sharding.dp_rank),
        ("cp", cp_group, sharding.cp_world_size, sharding.cp_rank),
        ("tp", tp_group, tp_sharding.tp_world_size, tp_sharding.tp_rank),
    ):
        if group is None and world_size <= 1:
            continue
        dist = _require_distributed_initialized()
        group_world = int(dist.get_world_size(group=group))
        if group_world < 1:
            if group_error is None:
                group_error = LossContractError(
                    f"caller is not a member of {axis_name}_group (world_size={group_world})"
                )
            continue
        group_rank = int(dist.get_rank(group=group))
        if group_world > 1:
            axes.append((axis_name.upper(), group))
        if group_error is None:
            if group_world != world_size:
                group_error = LossContractError(
                    f"{axis_name}_group world size {group_world} does not match the contract "
                    f"{axis_name}_world_size={world_size}; pass the {axis_name.upper()} subgroup, "
                    "not the global group"
                )
            elif group_rank != rank:
                group_error = LossContractError(
                    f"{axis_name}_group rank {group_rank} does not match the contract "
                    f"{axis_name}_rank={rank}"
                )
    return axes, group_error


def _validate_tensors(
    policy_local_logits: torch.Tensor,
    ref_local_logits: torch.Tensor | None,
    action_ids: torch.Tensor,
    old_logps: torch.Tensor,
    rewards: torch.Tensor,
    contract: GRPOLossContract,
    num_vocab_tiles: int,
    *,
    validate: bool,
) -> torch.Tensor:
    sharding = contract.sharding
    num_rows = sharding.local_num_token_slots
    if policy_local_logits.dim() != 2:
        raise LossContractError(
            "policy_local_logits must be 2-D [num_tokens, local_vocab]; got "
            f"{policy_local_logits.dim()}-D"
        )
    if policy_local_logits.shape[0] != num_rows:
        raise LossContractError(
            f"policy_local_logits has {policy_local_logits.shape[0]} rows but this rank owns "
            f"{num_rows} token slots"
        )
    if ref_local_logits is not None and ref_local_logits.shape != policy_local_logits.shape:
        raise LossContractError(
            f"ref_local_logits shape {tuple(ref_local_logits.shape)} must match "
            f"policy_local_logits shape {tuple(policy_local_logits.shape)}"
        )
    if ref_local_logits is not None and ref_local_logits.device != policy_local_logits.device:
        raise LossContractError(
            f"ref_local_logits device {ref_local_logits.device} must match "
            f"policy_local_logits device {policy_local_logits.device}"
        )
    if ref_local_logits is None and contract.objective.uses_reference_model:
        raise LossContractError(
            f"objective.beta={contract.objective.beta} puts the reference KL in the loss, "
            "so ref_local_logits is required"
        )
    for name, tensor in (("action_ids", action_ids), ("old_logps", old_logps)):
        if tensor.dim() != 1 or tensor.shape[0] != num_rows:
            raise LossContractError(
                f"{name} must be 1-D with one entry per owned token slot; got shape "
                f"{tuple(tensor.shape)} for {num_rows} slots"
            )
    for name, maybe_tensor in (
        ("action_ids", action_ids),
        ("old_logps", old_logps),
        ("rewards", rewards),
        ("policy_local_logits", policy_local_logits),
        ("ref_local_logits", ref_local_logits),
    ):
        if maybe_tensor is not None and (
            maybe_tensor.layout != torch.strided or maybe_tensor.is_quantized
        ):
            raise LossContractError(f"{name} must be a dense, non-quantized tensor")
    if old_logps.device != policy_local_logits.device:
        raise LossContractError(
            f"old_logps device {old_logps.device} must match "
            f"policy_local_logits device {policy_local_logits.device}"
        )
    if rewards.dim() != 1 or rewards.shape[0] != sharding.local_num_sequences:
        raise LossContractError(
            "rewards must be 1-D with one entry per sequence this rank owns; got shape "
            f"{tuple(rewards.shape)} for {sharding.local_num_sequences} sequences"
        )
    if rewards.device != policy_local_logits.device:
        raise LossContractError(
            f"rewards device {rewards.device} must match "
            f"policy_local_logits device {policy_local_logits.device}"
        )

    # Normalize target IDs onto the logits device (preserving CPU action_ids
    # compatibility) and validate local logprob inputs before any nested TP
    # collective runs.
    target_ids = action_ids.to(device=policy_local_logits.device, dtype=torch.long)
    _tile_size(contract.logprob, num_vocab_tiles)
    lp_sharding = contract.logprob.sharding
    if policy_local_logits.shape[1] != lp_sharding.local_vocab_size:
        raise LogprobContractError(
            f"policy_local_logits has {policy_local_logits.shape[1]} vocab columns but the "
            f"contract declares local shard [{lp_sharding.local_vocab_start}, "
            f"{lp_sharding.local_vocab_end}) of size {lp_sharding.local_vocab_size}"
        )
    if policy_local_logits.shape[0] != contract.logprob.mask.num_tokens:
        raise LogprobContractError(
            f"policy_local_logits has {policy_local_logits.shape[0]} tokens but MaskSpec "
            f"declares num_tokens={contract.logprob.mask.num_tokens}"
        )
    if _TORCH_TO_CONTRACT_DTYPE.get(policy_local_logits.dtype) is not contract.logprob.dtype:
        raise LogprobContractError(
            f"policy_local_logits dtype {policy_local_logits.dtype} does not match the "
            f"contract dtype {contract.logprob.dtype.value}"
        )
    if (
        ref_local_logits is not None
        and _TORCH_TO_CONTRACT_DTYPE.get(ref_local_logits.dtype) is not contract.logprob.dtype
    ):
        raise LogprobContractError(
            f"ref_local_logits dtype {ref_local_logits.dtype} does not match the "
            f"contract dtype {contract.logprob.dtype.value}"
        )
    if validate:
        active_mask = torch.tensor(
            contract.logprob.mask.active_mask,
            dtype=torch.bool,
            device=policy_local_logits.device,
        )
        _validate_active_targets(target_ids, active_mask, lp_sharding.real_vocab_size)
    return target_ids


def _validate_transport_device(
    policy_local_logits: torch.Tensor,
    axes: list[tuple[str, Any]],
) -> None:
    if not axes or policy_local_logits.is_cuda:
        return
    dist = _require_distributed_initialized()
    for axis, group in axes:
        if dist.get_backend(group) == "nccl":
            raise LossContractError(
                f"NCCL {axis} collective requires CUDA policy_local_logits, "
                f"got {policy_local_logits.device}"
            )


def _is_cartesian_mesh(rows: list[tuple[int, tuple[tuple[int, ...], ...]]]) -> bool:
    """Check every gathered rank's actual process groups against the replica grid.

    Each axis gather concatenates the earlier axes in group-rank order, so
    the first axis varies fastest. A crossed replica has at least one edge
    pointing outside this grid, even when all logical coordinates agree.
    """
    ranks = [rank for rank, _ in rows]
    if len(set(ranks)) != len(rows):
        return False
    widths = tuple(map(len, rows[0][1]))
    for index, (_, groups) in enumerate(rows):
        if tuple(map(len, groups)) != widths:
            return False
        stride = 1
        for members in groups:
            span = stride * len(members)
            start = index - index % span + index % stride
            if tuple(ranks[start : start + span : stride]) != members:
                return False
            stride = span
        if stride != len(rows):
            return False
    return True


def _propagate_mesh_error(
    local_error: Exception | None,
    axes: list[tuple[str, Any]],
    *,
    has_ref: bool | None = None,
) -> None:
    if not axes:
        if local_error is not None:
            raise local_error
        return

    dist = _require_distributed_initialized()
    err_msg: str | None = (
        None if local_error is None else f"{type(local_error).__name__}: {local_error}"
    )
    ref_flag = None if has_ref is None else bool(has_ref)
    sweep = list(axes) + list(reversed(axes[:-1]))
    for _, group in sweep:
        gathered: list[Any] = [None] * dist.get_world_size(group=group)
        dist.all_gather_object(gathered, (err_msg, ref_flag), group=group)
        if err_msg is None:
            for other_err, _ in gathered:
                if other_err is not None:
                    err_msg = other_err
                    break
        if err_msg is None and ref_flag is not None:
            for rank, (_, other_ref) in enumerate(gathered):
                if other_ref != ref_flag:
                    err_msg = (
                        "cross-rank check failed: sibling ranks disagree on "
                        f"ref_local_logits presence ({ref_flag} vs rank {rank} {other_ref})"
                    )
                    break

    if local_error is not None:
        raise local_error
    if err_msg is not None:
        raise LossContractError(f"peer rank failed validation before collective: {err_msg}")


def _preflight_cross_rank_agreement(
    contract: GRPOLossContract,
    axes: list[tuple[str, Any]],
    num_vocab_tiles: int,
    *,
    validate: bool,
    has_ref: bool,
    local_error: Exception | None = None,
    rewards_bits: tuple[int, ...] | None = None,
) -> None:
    """All-gather preflight metadata across all active axes using a uniform record format."""

    if not axes:
        if local_error is not None:
            raise local_error
        return

    dist = _require_distributed_initialized()
    validate_mode = bool(validate)
    ref_flag = bool(has_ref)
    safe_tiles = None if local_error is not None else int(num_vocab_tiles)
    if validate_mode:
        payload: Any = (contract.cross_rank_fingerprint(), BACKEND_ID, safe_tiles)
    else:
        payload = (
            contract.sharding.group_boundaries,
            contract.objective,
            contract.sharding.sequence_shard_bounds,
            contract.sharding.token_shard_bounds,
            contract.reduction,
            contract.logprob.sharding.vocab_shard_bounds,
            safe_tiles,
        )
    err_msg: str | None = (
        None if local_error is None else f"{type(local_error).__name__}: {local_error}"
    )

    # Carry only membership metadata through the existing subgroup exchanges.
    # Never involve unrelated replicas in a WORLD collective.
    groups = tuple(
        tuple(dist.get_process_group_ranks(group if group is not None else dist.group.WORLD))
        for _, group in axes
    )
    rows = [(dist.get_rank(), groups)]
    for axis, group in axes:
        axis_rewards = rewards_bits if axis in ("CP", "TP") else None
        gathered: list[Any] = [None] * dist.get_world_size(group=group)
        dist.all_gather_object(
            gathered,
            (validate_mode, ref_flag, payload, axis_rewards, rows, err_msg),
            group=group,
        )
        for _, _, _, _, _, other_err in gathered:
            if err_msg is None and other_err is not None:
                err_msg = other_err
                break
        if err_msg is None:
            for rank, (other_validate, other_ref, _, _, _, _) in enumerate(gathered):
                if other_validate != validate_mode:
                    err_msg = (
                        f"cross-rank preflight failed on the {axis} axis: sibling ranks disagree "
                        f"on validate mode ({validate_mode} vs rank {rank} {other_validate})"
                    )
                    break
                if other_ref != ref_flag:
                    err_msg = (
                        f"cross-rank preflight failed on the {axis} axis: sibling ranks disagree "
                        f"on ref_local_logits presence ({ref_flag} vs rank {rank} {other_ref})"
                    )
                    break
        if err_msg is None:
            for rank, (_, _, other_payload, _, _, _) in enumerate(gathered):
                if other_payload != payload:
                    if not validate_mode:
                        err_msg = (
                            f"cross-rank preflight failed on the {axis} axis: unequal shard "
                            "geometry, reward grouping, objective, or reduction"
                        )
                        break
                    err_msg = (
                        f"cross-rank preflight failed on the {axis} axis: this rank has {payload} "
                        f"but {axis} rank {rank} has {other_payload}; every rank must agree on "
                        "the contract fingerprint, backend id and num_vocab_tiles before any "
                        "collective"
                    )
                    break
        rows = [row for record in gathered for row in record[4]]
        if err_msg is None and axis in ("CP", "TP"):
            for rank, (_, _, _, other_rewards, _, _) in enumerate(gathered):
                if other_rewards != axis_rewards:
                    err_msg = (
                        f"cross-rank preflight failed on the {axis} axis: this rank and "
                        f"{axis} rank {rank} received unequal rewards vectors"
                    )
                    break

    if err_msg is None and not _is_cartesian_mesh(rows):
        err_msg = "cross-rank preflight failed: non-Cartesian group membership"

    if len(axes) > 1:
        for _, group in reversed(axes[:-1]):
            gathered_errs: list[Any] = [None] * dist.get_world_size(group=group)
            dist.all_gather_object(gathered_errs, err_msg, group=group)
            if err_msg is None:
                for other_err in gathered_errs:
                    if other_err is not None:
                        err_msg = other_err
                        break

    if local_error is not None:
        raise local_error
    if err_msg is not None:
        raise LossContractError(err_msg)


def _gather_global_rewards(
    rewards: torch.Tensor, contract: GRPOLossContract, dp_group: Any
) -> torch.Tensor:
    """Assemble the global ``[num_sequences]`` reward vector on every rank.

    ``sequence_shard_bounds`` is a contiguous partition in DP-rank order, so
    concatenating the gathered slices in rank order reproduces the global vector
    exactly -- no ownership arbitration is needed.
    """

    sharding = contract.sharding
    local = rewards
    if sharding.dp_world_size == 1:
        return local.contiguous()

    dist = _require_distributed_initialized()
    max_local = max(end - start for start, end in sharding.sequence_shard_bounds)
    padded = local.new_zeros(max_local)
    padded[: local.shape[0]] = local
    gathered = [torch.empty_like(padded) for _ in range(sharding.dp_world_size)]
    dist.all_gather(gathered, padded.contiguous(), group=dp_group)
    return torch.cat(
        [
            gathered[rank][: end - start]
            for rank, (start, end) in enumerate(sharding.sequence_shard_bounds)
        ],
        dim=0,
    )


def _group_advantages(global_rewards: torch.Tensor, contract: GRPOLossContract) -> torch.Tensor:
    """Group-relative advantages over the global reward vector.

    Evaluated identically on every rank from an identically shaped input, so no
    merge is involved and the result is bitwise-equal mesh-wide.  The variance
    is two-pass: centring before squaring keeps the result meaningful when the
    rewards share a large offset, which ``E[x^2] - E[x]^2`` does not.  The
    arithmetic is :func:`group_advantages_fixed_order`, the same call the native
    op makes, so the two agree to the bit.
    """

    advantage = contract.objective.advantage
    return group_advantages_fixed_order(
        global_rewards,
        contract.sharding.group_boundaries,
        std_eps=advantage.std_eps,
        mean_only=advantage.normalizer is AdvantageNormalizer.MEAN_ONLY,
    )


def _assemble_cp_tokens(
    local_values: torch.Tensor, contract: GRPOLossContract, cp_group: Any
) -> torch.Tensor:
    """Assemble ``[local_num_sequences, padded_seq_len, ...]`` across CP ranks.

    Each CP rank holds ``[local_num_sequences, local_seq_len, ...]``; this
    function gathers detached slices in CP-rank order and keeps the local rank's
    slice live in autograd so backward gradients flow straight to the local shard
    with fixed global token order. Shared parameter gradients across CP/DP
    ranks must therefore be SUM-reduced (or the loss scaled by the averaging
    group size before ``backward()`` if an engine averages across those ranks).
    """

    sharding = contract.sharding
    if sharding.cp_world_size == 1:
        return local_values

    assert sharding.token_shard_bounds is not None
    dist = _require_distributed_initialized()
    max_local = max(end - start for start, end in sharding.token_shard_bounds)
    lead = local_values.shape[0]
    trail = local_values.shape[2:]
    padded = local_values.new_zeros((lead, max_local, *trail))
    padded[:, : local_values.shape[1]] = local_values.detach()
    gathered = [torch.empty_like(padded) for _ in range(sharding.cp_world_size)]
    dist.all_gather(gathered, padded.contiguous(), group=cp_group)

    pieces = [
        local_values if rank == sharding.cp_rank else gathered[rank][:, : end - start]
        for rank, (start, end) in enumerate(sharding.token_shard_bounds)
    ]
    return torch.cat(pieces, dim=1)


def _sequence_totals(values: torch.Tensor, contract: GRPOLossContract) -> torch.Tensor:
    """Reduce assembled per-token values to one total per owned sequence.

    The reduced extent is ``padded_seq_len``, which the contract fixes, so this
    sum is byte-for-byte the same work at every DP and CP/SP degree.
    """

    sharding = contract.sharding
    view = values.reshape(sharding.local_num_sequences, sharding.padded_seq_len)
    return view.sum(dim=1)


def _assemble_global_vector(
    local_totals: torch.Tensor, contract: GRPOLossContract, dp_group: Any
) -> torch.Tensor:
    """Place every rank's per-sequence totals into the fixed global vector.

    Returns ``[num_sequences, ...]``.  The length is a property of the contract,
    never of the DP degree, and filling it is pure placement -- no arithmetic
    touches the gathered values -- so the downstream reduction sees identical
    inputs at every degree.
    """

    sharding = contract.sharding
    if sharding.dp_world_size == 1:
        return local_totals

    dist = _require_distributed_initialized()
    trailing = local_totals.shape[1:]
    max_local = max(end - start for start, end in sharding.sequence_shard_bounds)
    padded = local_totals.new_zeros((max_local, *trailing))
    padded[: local_totals.shape[0]] = local_totals.detach()
    gathered = [torch.empty_like(padded) for _ in range(sharding.dp_world_size)]
    dist.all_gather(gathered, padded.contiguous(), group=dp_group)

    # This rank's own slice comes from the live tensor: all_gather severs the
    # graph, and the other ranks' slices are constants here anyway.
    pieces = []
    for rank, (start, end) in enumerate(sharding.sequence_shard_bounds):
        pieces.append(local_totals if rank == sharding.dp_rank else gathered[rank][: end - start])
    return torch.cat(pieces, dim=0)


def _normalized(
    per_sequence_totals: torch.Tensor,
    per_sequence_counts: torch.Tensor,
    contract: GRPOLossContract,
) -> torch.Tensor:
    """Apply the declared token normalizer to fixed-order sequence totals."""

    reduction = contract.reduction
    normalizer = reduction.token_normalizer
    if normalizer is TokenNormalizer.FIXED_CONSTANT:
        fixed_normalizer_constant = reduction.fixed_normalizer_constant
        assert fixed_normalizer_constant is not None
        return per_sequence_totals.sum() / float(fixed_normalizer_constant)
    if normalizer is TokenNormalizer.GLOBAL_ACTIVE_TOKENS:
        return per_sequence_totals.sum() / per_sequence_counts.sum().to(per_sequence_totals.dtype)

    # PER_SEQUENCE_THEN_MEAN: sequences with no active token contribute nothing
    # and are excluded from the outer denominator rather than counted as zero.
    live = per_sequence_counts > 0
    denominators = per_sequence_counts.to(per_sequence_totals.dtype).clamp_min(1.0)
    per_sequence_means = torch.where(
        live, per_sequence_totals / denominators, torch.zeros_like(per_sequence_totals)
    )
    return per_sequence_means.sum() / live.sum().to(per_sequence_totals.dtype)


class DistributedGRPOLossOp:
    """Deterministic GRPO loss over TP-sharded logits with a DP-invariant reduction.

    The WS2 reference (issue #241 PR5).  ``policy_local_logits`` is this rank's
    ``[n, local_vocab]`` vocabulary shard, not a dense ``[n, vocab]`` tensor:
    tensor parallelism is delegated to the vocab-parallel logprob path, and this
    operator owns the sum over tokens and sequences.
    """

    op_class = "grpo_loss"
    is_batch_invariant = True

    def __init__(self, *, workspace=None) -> None:
        self._logprob = VocabParallelLogprobOp(workspace=workspace)

    def __call__(self, *args: Any, **kwargs: Any) -> GRPOLossResult:
        return self.apply(*args, **kwargs)

    def apply(
        self,
        policy_local_logits: torch.Tensor,
        action_ids: torch.Tensor,
        old_logps: torch.Tensor,
        rewards: torch.Tensor,
        *,
        contract: GRPOLossContract,
        ref_local_logits: torch.Tensor | None = None,
        tp_group: Any = None,
        dp_group: Any = None,
        cp_group: Any = None,
        num_vocab_tiles: int = DEFAULT_NUM_VOCAB_TILES,
        validate: bool = True,
    ) -> GRPOLossResult:
        """Compute globally normalized deterministic GRPO loss over TP/DP/CP shards.

        Peer DP and CP shards are assembled as detached constants while keeping
        only this rank's local shard live in autograd. ``result.loss.backward()``
        therefore yields exact local per-token/per-logits gradients on each
        rank, so shared parameter gradients across CP and DP ranks must be
        SUM-reduced (or scaled by the averaging group size before ``backward()``
        if an engine averages across those ranks). Mesh membership and reward
        agreement are checked even with ``validate=False``.
        """
        if not isinstance(contract, GRPOLossContract):
            raise LossContractError("contract must be a GRPOLossContract")
        sharding = contract.sharding
        objective = contract.objective
        mesh_axes, group_error = _resolve_mesh_groups(contract, dp_group, cp_group, tp_group)

        local_error: Exception | None = group_error
        normalized_action_ids = action_ids
        rewards_bits: tuple[int, ...] | None = None
        if local_error is None:
            try:
                normalized_action_ids = _validate_tensors(
                    policy_local_logits,
                    ref_local_logits,
                    action_ids,
                    old_logps,
                    rewards,
                    contract,
                    num_vocab_tiles,
                    validate=validate,
                )
                _validate_transport_device(policy_local_logits, mesh_axes)
                old_logps = old_logps.float()
                rewards = rewards.float().contiguous()
                if sharding.cp_world_size > 1 or contract.logprob.sharding.tp_world_size > 1:
                    rewards_bits = _fp32_bits(rewards)
            except Exception as exc:
                local_error = exc

        has_ref = ref_local_logits is not None
        _preflight_cross_rank_agreement(
            contract,
            mesh_axes,
            num_vocab_tiles,
            validate=validate,
            has_ref=has_ref,
            local_error=local_error,
            rewards_bits=rewards_bits,
        )

        if mesh_axes:
            logprob_error: Exception | None = None
            try:
                logp_policy, _ = self._logprob.apply(
                    policy_local_logits,
                    normalized_action_ids,
                    contract=contract.logprob,
                    tp_group=tp_group,
                    num_vocab_tiles=num_vocab_tiles,
                    validate=validate,
                )
            except Exception as exc:
                logprob_error = exc
            _propagate_mesh_error(logprob_error, mesh_axes)
        else:
            logp_policy, _ = self._logprob.apply(
                policy_local_logits,
                normalized_action_ids,
                contract=contract.logprob,
                tp_group=tp_group,
                num_vocab_tiles=num_vocab_tiles,
                validate=validate,
            )
        active = torch.tensor(
            contract.logprob.mask.active_mask,
            dtype=torch.bool,
            device=policy_local_logits.device,
        )

        delta = (logp_policy - old_logps).masked_fill(~active, 0.0)
        ratio = delta.exp()

        if ref_local_logits is None:
            kl_terms = torch.zeros_like(logp_policy)
        else:
            ref_validate = self._logprob.workspace is not None
            if mesh_axes:
                ref_error: Exception | None = None
                try:
                    with torch.no_grad():
                        logp_ref, _ = self._logprob.apply(
                            ref_local_logits,
                            normalized_action_ids,
                            contract=contract.logprob,
                            tp_group=tp_group,
                            num_vocab_tiles=num_vocab_tiles,
                            validate=ref_validate,
                        )
                except Exception as exc:
                    ref_error = exc
                _propagate_mesh_error(ref_error, mesh_axes)
            else:
                with torch.no_grad():
                    logp_ref, _ = self._logprob.apply(
                        ref_local_logits,
                        normalized_action_ids,
                        contract=contract.logprob,
                        tp_group=tp_group,
                        num_vocab_tiles=num_vocab_tiles,
                        validate=ref_validate,
                    )
            diff = (logp_ref - logp_policy).masked_fill(~active, 0.0)
            if objective.kl_estimator is KLEstimator.K3_UNBIASED:
                kl_terms = diff.exp() - diff - 1.0
            else:
                kl_terms = -diff
            kl_terms = kl_terms.masked_fill(~active, 0.0)

        global_rewards = _gather_global_rewards(rewards, contract, dp_group)
        advantages = _group_advantages(global_rewards, contract)
        adv_tokens = (
            advantages[sharding.local_sequence_start : sharding.local_sequence_end]
            .reshape(-1, 1)
            .expand(sharding.local_num_sequences, sharding.local_seq_len)
            .reshape(-1)
        )

        clip = objective.clip
        unclipped = ratio * adv_tokens
        clipped = ratio.clamp(clip.lower_bound, clip.upper_bound) * adv_tokens
        policy_terms = (-torch.minimum(unclipped, clipped)).masked_fill(~active, 0.0)

        if sharding.cp_world_size == 1:
            assembled_policy = policy_terms.contiguous()
            assembled_kl = kl_terms.contiguous()
        else:
            packed_local = torch.stack((policy_terms, kl_terms), dim=-1).reshape(
                sharding.local_num_sequences, sharding.local_seq_len, 2
            )
            assembled_terms = _assemble_cp_tokens(packed_local, contract, cp_group)
            assembled_policy = assembled_terms[:, :, _CH_POLICY].contiguous().reshape(-1)
            assembled_kl = assembled_terms[:, :, _CH_KL].contiguous().reshape(-1)

        # Fixed-extent reductions: [local_seqs, padded_seq_len] -> [local_seqs],
        # gathered into [num_sequences] -> scalar, at every DP and CP degree.
        packed = torch.stack(
            (
                _sequence_totals(assembled_policy, contract),
                _sequence_totals(assembled_kl, contract),
            ),
            dim=1,
        )
        totals = _assemble_global_vector(packed, contract, dp_group)
        per_sequence_policy = totals[:, _CH_POLICY]
        per_sequence_kl = totals[:, _CH_KL]
        assembled_active = _assemble_cp_tokens(
            active.to(torch.long).reshape(sharding.local_num_sequences, sharding.local_seq_len),
            contract,
            cp_group,
        ).reshape(-1)
        per_sequence_counts = _assemble_global_vector(
            _sequence_totals(assembled_active, contract), contract, dp_group
        )

        total_active = int(per_sequence_counts.sum().item())
        if validate and total_active == 0:
            raise LossContractError(
                "the global batch holds no active tokens; the loss normalizer would divide by zero"
            )

        policy_loss = _normalized(per_sequence_policy, per_sequence_counts, contract)
        kl = _normalized(per_sequence_kl, per_sequence_counts, contract)
        loss = policy_loss + objective.beta * kl

        provenance = {
            "backend_id": BACKEND_ID,
            "implementation_kind": "reference",
            "num_vocab_tiles": int(num_vocab_tiles),
            "padded_seq_len": int(sharding.padded_seq_len),
            "num_sequences": int(sharding.num_sequences),
            "global_active_tokens": total_active,
            "reference_model_used": ref_local_logits is not None,
            "requested_contract": contract.to_dict(),
            "cross_rank_fingerprint": contract.cross_rank_fingerprint(),
        }
        return GRPOLossResult(
            loss=loss,
            policy_loss=policy_loss,
            kl=kl,
            advantages=advantages,
            per_sequence_policy=per_sequence_policy.detach(),
            per_sequence_kl=per_sequence_kl.detach(),
            per_sequence_active_tokens=per_sequence_counts.detach(),
            provenance=provenance,
        )


__all__ = [
    "BACKEND_ID",
    "GRPOLossResult",
    "DistributedGRPOLossOp",
]
