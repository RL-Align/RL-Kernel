# SPDX-License-Identifier: Apache-2.0
"""INK-40: use the shared global-tile vocab logprob for Inkling Mini."""

from types import SimpleNamespace

import torch
import torch.distributed as dist

PADDED = 201024
VALID = 200058
TILES = 64
CAP = 30.0


def vocab_bounds(tp: int) -> tuple[tuple[int, int], ...]:
    if tp not in (1, 2, 4, 8):
        raise ValueError("expected TP1/2/4/8")
    width = PADDED // tp
    return tuple((rank * width, (rank + 1) * width) for rank in range(tp))


def vocab_logprob(
    raw_logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    platform: str,
    tp_group=None,
    role: str = "infer",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply cap exactly once to raw FP32 shard, then shared WS2 logprob.

    TP is vocabulary-only. Group members must supply identical target rows.
    TP1 uses the same 64 global tiles as TP2/4/8, not the INK-32 local path.
    """
    if platform not in ("cuda", "rocm") or not raw_logits.is_cuda:
        raise RuntimeError("requires CUDA or ROCm GPU logits")
    if (torch.version.hip is not None) != (platform == "rocm"):
        raise RuntimeError("platform mismatch")
    if tp_group is not None:
        if not dist.is_initialized() or dist.get_backend(tp_group) != "nccl":
            raise RuntimeError("requires NCCL/RCCL TP group")
        tp, rank = dist.get_world_size(tp_group), dist.get_rank(tp_group)
    else:
        tp, rank = 1, 0
    bounds = vocab_bounds(tp)
    if not 0 <= rank < tp:
        raise ValueError("not a member of the TP group")
    if raw_logits.ndim != 2 or raw_logits.dtype != torch.float32 or not raw_logits.shape[0]:
        raise ValueError("expected nonempty FP32 logits")
    if raw_logits.shape[1] != bounds[rank][1] - bounds[rank][0]:
        raise ValueError("unexpected vocabulary shard width")
    if targets.shape != raw_logits.shape[:1] or targets.device != raw_logits.device:
        raise ValueError("targets must match local token rows and device")
    if targets.dtype not in (torch.int32, torch.int64):
        raise TypeError("targets must be integer IDs")
    from rl_engine.backends.shared.triton.logprob.vocab_parallel_logp import (
        TritonVocabParallelLogprobOp,
    )
    from rl_engine.contracts.operators.logprob import (
        LogprobContract,
        MaskSpec,
        ReductionSpec,
        ShardingSpec,
    )

    contract = LogprobContract(
        role=role,
        dtype="fp32",
        mask=MaskSpec(targets.numel(), tuple((targets != -100).tolist())),
        sharding=ShardingSpec(rank, tp, bounds, VALID, PADDED),
        reduction=ReductionSpec(),
    )
    # Mask padded inputs before tanh so their backward cannot propagate NaNs.
    valid = torch.arange(bounds[rank][0], bounds[rank][1], device=raw_logits.device) < VALID
    safe = torch.where(valid, raw_logits, 0.0)
    capped = 30.0 * torch.tanh(safe / 30.0)
    return TritonVocabParallelLogprobOp().apply(
        capped,
        targets,
        contract=contract,
        tp_group=tp_group,
        num_vocab_tiles=TILES,
        validate=True,
        deterministic=True,
    )


class _FusedSoftcapVocabLogprob(torch.autograd.Function):
    """Softcap + WS2 tile statistics in one kernel; same transport and merge as INK-40."""

    @staticmethod
    def forward(ctx, raw, target_1d, active_mask, sharding, tp_group, tile, owner_starts):
        from rl_engine.backends.shared.triton.inkling2_ws1.softcap_logprob import softcap_tile_stats
        from rl_engine.reference.logprob.vocab_parallel_logp import (
            _gather_tile_stats,
            _merge_tile_partials,
        )

        shard = raw.contiguous()
        local_tiles = sharding.local_vocab_size // tile
        local_m, local_s = softcap_tile_stats(
            shard, sharding.local_vocab_start, sharding.real_vocab_size, local_tiles, CAP
        )
        m_all, s_all = _gather_tile_stats(
            local_m, local_s, SimpleNamespace(sharding=sharding), tp_group, tile
        )
        safe_target = torch.where(active_mask, target_1d, torch.zeros_like(target_1d))
        target_logit = _owner_target_logit(shard, safe_target, sharding, tp_group, owner_starts)
        lse = _merge_tile_partials(m_all, s_all)
        selected = torch.where(active_mask, target_logit - lse, torch.zeros_like(lse))
        ctx.save_for_backward(shard, lse, safe_target, active_mask)
        ctx.local_vocab_start = sharding.local_vocab_start
        ctx.real_vocab_size = sharding.real_vocab_size
        ctx.set_materialize_grads(False)
        return selected, lse

    @staticmethod
    def backward(ctx, grad_logp, grad_lse):
        from rl_engine.backends.shared.triton.inkling2_ws1.softcap_logprob import (
            softcap_vocab_backward,
        )

        if not ctx.needs_input_grad[0] or (grad_logp is None and grad_lse is None):
            return None, None, None, None, None, None, None
        shard, lse, safe_target, active_mask = ctx.saved_tensors
        n, local_vocab = shard.shape
        start = ctx.local_vocab_start
        if grad_logp is not None:
            coef_logp = torch.where(active_mask, grad_logp, torch.zeros_like(grad_logp)).float()
            hit = (safe_target >= start) & (safe_target < start + local_vocab) & active_mask
            target_local = torch.where(hit, safe_target - start, torch.full_like(safe_target, -1))
        else:
            coef_logp = lse.new_zeros((n,))
            target_local = torch.full((n,), -1, dtype=torch.long, device=shard.device)
        has_lse_grad = grad_lse is not None
        coef_lse = grad_lse.float() if has_lse_grad else lse.new_zeros((n,))
        grad = softcap_vocab_backward(
            shard,
            lse.contiguous(),
            coef_logp.contiguous(),
            coef_lse.contiguous(),
            target_local.contiguous(),
            start,
            ctx.real_vocab_size,
            has_lse_grad,
            CAP,
        )
        return grad, None, None, None, None, None, None


def _owner_target_logit(shard, safe_target, sharding, tp_group, owner_starts):
    """Capped target logit from its owning shard (exact select, then the eager softcap)."""
    n = shard.shape[0]
    start = sharding.local_vocab_start
    local_idx = (safe_target - start).clamp(0, max(sharding.local_vocab_size - 1, 0))
    owns = (safe_target >= start) & (safe_target < sharding.local_vocab_end)
    rows = torch.arange(n, device=shard.device)
    raw = shard[rows, local_idx]
    # The unfused path caps where(valid_column, raw, 0); padded columns cap to 0.
    col_valid = (local_idx + start) < sharding.real_vocab_size
    capped = CAP * torch.tanh(torch.where(col_valid, raw, 0.0) / CAP)
    local = torch.where(owns, capped, torch.zeros_like(capped)).contiguous()
    if sharding.tp_world_size == 1:
        return local
    gathered = [torch.empty_like(local) for _ in range(sharding.tp_world_size)]
    dist.all_gather(gathered, local, group=tp_group)
    owner = torch.bucketize(safe_target, owner_starts, right=True) - 1
    return torch.stack(gathered, dim=0)[owner, rows]


_OWNER_STARTS: dict[tuple[torch.device, int], torch.Tensor] = {}


def vocab_logprob_fused(
    raw_logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    platform: str,
    tp_group=None,
    role: str = "infer",
    validate: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`vocab_logprob` with the softcap fused into the tile-statistics kernel.

    Same 64 global tiles, transport and fixed tile-order merge, and the same
    selected logprob / LSE and gradient bits. The active mask stays on the
    device (no ``MaskSpec`` built from ``.tolist()``), so with
    ``validate=False`` the call has no host synchronization and can be
    captured in a CUDA graph; ``validate=True`` keeps the target-range and
    finite-LSE checks of the unfused path (two host syncs).
    """
    from rl_engine.contracts.operators.logprob import ShardingSpec

    if role not in ("infer", "train"):
        raise ValueError("role must be 'infer' or 'train'")
    if platform not in ("cuda", "rocm") or not raw_logits.is_cuda:
        raise RuntimeError("requires CUDA or ROCm GPU logits")
    if (torch.version.hip is not None) != (platform == "rocm"):
        raise RuntimeError("platform mismatch")
    if tp_group is not None:
        if not dist.is_initialized() or dist.get_backend(tp_group) != "nccl":
            raise RuntimeError("requires NCCL/RCCL TP group")
        tp, rank = dist.get_world_size(tp_group), dist.get_rank(tp_group)
    else:
        tp, rank = 1, 0
    bounds = vocab_bounds(tp)
    if not 0 <= rank < tp:
        raise ValueError("not a member of the TP group")
    if raw_logits.ndim != 2 or raw_logits.dtype != torch.float32 or not raw_logits.shape[0]:
        raise ValueError("expected nonempty FP32 logits")
    if raw_logits.shape[1] != bounds[rank][1] - bounds[rank][0]:
        raise ValueError("unexpected vocabulary shard width")
    if targets.shape != raw_logits.shape[:1] or targets.device != raw_logits.device:
        raise ValueError("targets must match local token rows and device")
    if targets.dtype not in (torch.int32, torch.int64):
        raise TypeError("targets must be integer IDs")
    sharding = ShardingSpec(rank, tp, bounds, VALID, PADDED)
    tile = PADDED // TILES
    target_1d = targets.to(torch.long)
    active_mask = targets != -100
    if validate:
        bad = active_mask & ((target_1d < 0) | (target_1d >= VALID))
        if bool(bad.any().item()):
            raise ValueError(f"active target_ids must lie in the real vocabulary [0, {VALID})")
    key = (raw_logits.device, tp)
    owner_starts = _OWNER_STARTS.get(key)
    if owner_starts is None:
        owner_starts = torch.tensor([b[0] for b in bounds], device=raw_logits.device)
        _OWNER_STARTS[key] = owner_starts
    selected, lse = _FusedSoftcapVocabLogprob.apply(
        raw_logits, target_1d, active_mask, sharding, tp_group, tile, owner_starts
    )
    if validate and bool((~torch.isfinite(lse) & active_mask).any().item()):
        raise ValueError("non-finite logsumexp on an active row")
    return selected, lse
