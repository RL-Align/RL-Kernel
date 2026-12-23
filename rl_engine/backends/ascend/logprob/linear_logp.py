# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Ascend fused selected-token log probabilities over vocabulary shards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable

from rl_engine.backends.ascend.gemm.det_gemm import _rowwise_fp32
from rl_engine.distributed.algorithms.collectives import (
    TorchDistributedDeterministicCollective,
    collective_for_group,
)
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.reference.logprob.linear_logp import (
    NativeLinearLogpOp,
    _tensor_parallel_world_size,
    should_use_tensor_parallel_linear_logp,
)
from rl_engine.reference.logprob.vocab_parallel_logp import DEFAULT_NUM_VOCAB_TILES
from rl_engine.runtime.policy import strict_contract_enabled

_C_npu: Any = None
try:
    from rl_engine import _C_npu

    _NPU_EXT_AVAILABLE = True
except ImportError:  # pragma: no cover
    _NPU_EXT_AVAILABLE = False

_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_BACKWARD = "ascend_tiled_linear_logp_fp32"
# Token slabs are part of the parameter VJP tree, independent of forward batching.
_TOKEN_SLAB = 128


@dataclass(frozen=True)
class _Partition:
    start: int
    real: int
    groups: list[list[tuple[int, int]]]
    rank: int
    collective: Any

    @property
    def local(self):
        return self.groups[self.rank]

    def gather(self, partials, counts):
        """Transport padded slots, then restore global order even for permuted ranks."""
        if self.collective is None:
            return partials
        slots = max(counts)
        packed = partials.new_zeros((slots, *partials.shape[1:]))
        packed[: len(partials)].copy_(partials)
        gathered = self.collective.all_gather(packed, validate_signature=False)
        order = sorted(range(len(counts)), key=lambda r: self.groups[r][0][0])
        return torch.cat([gathered[r * slots : r * slots + counts[r]] for r in order])

    def reduce_hidden(self, partials):
        # Equal rank-ordered shards own complete subtrees. Send just one
        # [rows,H] subtotal per rank in that case, including Qwen3-8B.
        counts = list(map(len, self.groups))
        ordered = [g[0][0] for g in self.groups]
        if sum(counts) == 8:
            if len(set(counts)) == 1 and ordered == sorted(ordered):
                root = TorchDistributedDeterministicCollective._balanced_tree_sum(partials)
                if self.collective is not None:
                    return self.collective.all_reduce(root, validate_signature=False)
                return root
            return TorchDistributedDeterministicCollective._balanced_tree_sum(
                self.gather(partials, counts)
            )
        contributions = self.gather(partials, counts)
        total = contributions[0].clone()
        for value in contributions[1:]:
            total.add_(value)
        return total


def _logical_groups(size, ranges, strict):
    # Include both floor and remainder-first partitions for ragged vocabularies.
    # The cuts are functions of the global vocabulary only, even at TP=1.
    cuts = {0, size}
    for world in (2, 4, 8):
        width, tail = divmod(size, world)
        for i in range(1, world):
            cuts.add(i * size // world)
            cuts.add(i * width + min(i, tail))
            cuts.add(min(size, i * ((size + world - 1) // world)))
    boundaries = {edge for pair in ranges for edge in pair}
    if strict and not boundaries <= cuts:
        raise ValueError("strict Ascend TP requires logical vocabulary group boundaries")
    edges = sorted(cuts | boundaries)
    return [
        [(a, b) for a, b in zip(edges[:-1], edges[1:], strict=True) if lo <= a < hi]
        for lo, hi in ranges
    ]


def _tiles(groups, real, *, backward=False):
    per_group = DEFAULT_NUM_VOCAB_TILES // 8
    for index, (lo, hi) in enumerate(groups):
        # Subdivide each canonical group without reference to the physical TP size.
        width = min(2048, max(1, (hi - lo + per_group - 1) // per_group))
        # Backward only needs to respect the canonical hidden-gradient
        # subtrees. Recompute wider slabs without crossing their boundaries.
        if backward:
            width = 2048
        for start in range(lo, min(hi, real), width):
            yield index, start, min(start + width, hi, real)


def _forward(x, weight, bias, ids, scale, part, chunk_rows):
    n = len(ids)
    maximum = x.new_empty(n, dtype=torch.float32)
    log_sum = torch.empty_like(maximum)
    selected = torch.empty_like(maximum)
    counts = [sum(1 for _ in _tiles(group, part.real)) for group in part.groups]
    tiles = list(_tiles(part.local, part.real))
    bounds = None
    if len(tiles) > 1 and n:
        bounds = torch.tensor(
            [(lo - part.start, hi - part.start) for _, lo, hi in tiles],
            dtype=torch.int64,
            device=x.device,
        )
    local_ids = ids - part.start if part.start else ids
    for row in range(0, n, chunk_rows):
        rows = slice(row, row + chunk_rows)
        block = x[rows]
        inv = None if scale is None else scale[rows]
        if bounds is not None:
            # One grid over (vocabulary tile, token), with no dense logits.
            local = _C_npu.fused_linear_logp_ascend_tiles(
                block, weight, bias, local_ids[rows], inv, bounds
            )
        elif tiles:
            _, lo, hi = tiles[0]
            v = slice(lo - part.start, hi - part.start)
            local = _C_npu.fused_linear_logp_ascend_stats(
                block, weight[v], None if bias is None else bias[v], ids[rows] - lo, inv
            ).unsqueeze(0)
        else:
            local = maximum.new_empty((0, len(block), 3))
        stats = part.gather(local, counts)
        maxima, sums, targets = stats.unbind(-1)
        m = maxima.amax(0)
        terms = sums * (maxima - m).exp()
        # Only one tile owns each target. Keep the sum-exp fold in global order.
        target = targets.sum(0)
        total = terms[0]
        for term in terms[1:]:
            total = total + term
        maximum[rows], log_sum[rows], selected[rows] = m, total.log(), target

    valid = (ids >= 0) & (ids < part.real)
    logp = ((selected - maximum) - log_sum).clamp_max_(0)
    return logp.masked_fill_(~valid, 0), maximum, log_sum


class _FusedLinearLogpAscendFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, bias, ids, scale, part, chunk_rows):
        x = hidden.reshape(-1, hidden.size(-1)).contiguous()
        out, maximum, log_sum = _forward(x, weight, bias, ids, scale, part, chunk_rows)
        ctx.save_for_backward(x, weight, bias, ids, scale, maximum, log_sum)
        ctx.shape = hidden.shape
        ctx.partition = part
        return out.reshape(hidden.shape[:-1])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_logp):
        x, weight, bias, ids, scale, maximum, log_sum = ctx.saved_tensors
        part = ctx.partition
        need_h, need_w, need_b = ctx.needs_input_grad[:3]
        dh = torch.empty_like(x) if need_h else None
        dw = torch.zeros_like(weight) if need_w else None
        db = torch.zeros_like(bias) if need_b else None
        valid = (ids >= 0) & (ids < part.real)
        upstream = grad_logp.reshape(-1).float().masked_fill(~valid, 0)
        # Keep FP32 parameter accumulators for only one vocabulary tile.
        partials = None
        if need_h:
            partials = x.new_zeros((len(part.local), *x.shape), dtype=torch.float32)
        executed = False
        for group, lo, hi in _tiles(part.local, part.real, backward=True):
            if not len(ids):
                break
            executed = True
            v = slice(lo - part.start, hi - part.start)
            w = weight[v].contiguous()
            b = None if bias is None else bias[v]
            cols = torch.arange(lo, hi, device=x.device)
            gw = gb = None
            for row in range(0, len(ids), _TOKEN_SLAB):
                rows = slice(row, row + _TOKEN_SLAB)
                z = _C_npu.lm_head_ascend(x[rows], w, b, True)
                if scale is not None:
                    z.mul_(scale[rows, None])
                prob = z.sub_(maximum[rows, None]).sub_(log_sum[rows, None]).exp_()
                dz = (ids[rows, None] == cols).float().sub_(prob).mul_(upstream[rows, None])
                if scale is not None:
                    dz.mul_(scale[rows, None])
                if need_h:
                    partials[group, rows].add_(_rowwise_fp32(dz, w))
                if need_w:
                    update = _rowwise_fp32(dz.t(), x[rows])
                    gw = update if gw is None else gw.add_(update)
                if need_b:
                    update = _rowwise_fp32(dz.t(), dz.new_ones((len(dz), 1))).flatten()
                    gb = update if gb is None else gb.add_(update)
            if need_w:
                dw[v].copy_(gw)
            if need_b:
                db[v].copy_(gb)
        if need_h:
            for row in range(0, len(ids), _TOKEN_SLAB):
                rows = slice(row, row + _TOKEN_SLAB)
                dh[rows].copy_(part.reduce_hidden(partials[:, rows].contiguous()))
            dh = dh.reshape(ctx.shape)
        kernels = ["torch.zeros_like"]
        if executed:
            kernels = [
                "rl_engine._C_npu.lm_head_ascend",
                "rl_engine._C_npu.det_gemm_rowwise_ascend_fwd_fp32",
            ]
        if need_h and part.collective is not None and len(ids):
            kernels.append("torch.distributed.all_gather")
        record_backward("linear_logp", kernel_id="+".join(kernels), impl=_BACKWARD, family="ascend")
        return dh, dw, db, None, None, None, None


class FusedLinearLogpAscendOp:
    """Fused local statistics with deterministic global vocabulary ordering."""

    is_fused_logp = True
    is_batch_invariant = True
    backward_impl = _BACKWARD

    def __init__(self) -> None:
        if not _NPU_EXT_AVAILABLE or not hasattr(_C_npu, "fused_linear_logp_ascend_tiles"):
            raise RuntimeError("Rebuild the Ascend extension with KERNEL_ALIGN_FORCE_ASCEND=1")
        self.op = _C_npu.fused_linear_logp_ascend
        self.last_run: dict[str, Any] = {}

    def apply(
        self,
        hidden: torch.Tensor,
        lm_head_weight: torch.Tensor,
        target_ids: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        tp_group: Any = None,
        vocab_start_index: int = 0,
        global_vocab_size: int | None = None,
        real_vocab_size: int | None = None,
        strict: bool = False,
        chunk_rows: int = _TOKEN_SLAB,
        inverse_temperature: torch.Tensor | None = None,
    ) -> torch.Tensor:
        strict = strict or strict_contract_enabled()
        weight = lm_head_weight
        world = _tensor_parallel_world_size(tp_group)
        start = int(vocab_start_index)
        if world not in (1, 2, 4, 8):
            raise ValueError("Ascend linear_logp requires TP=1, 2, 4 or 8")
        supported = self._ascend_supported(hidden, weight)
        valid = (
            hidden.ndim >= 1
            and weight.ndim == 2
            and hidden.size(-1) == weight.size(1) > 0
            and hidden.device == weight.device
            and hidden.shape[:-1] == target_ids.shape
            and target_ids.dtype in (torch.int32, torch.int64)
            and (
                bias is None
                or (
                    bias.shape == weight.shape[:1]
                    and bias.device == hidden.device
                    and bias.dtype in _DTYPES
                )
            )
            and type(chunk_rows) is int
            and chunk_rows > 0
            and (
                inverse_temperature is None
                or (
                    inverse_temperature.shape == (target_ids.numel(),)
                    and inverse_temperature.device == hidden.device
                    and inverse_temperature.dtype == torch.float32
                    and not inverse_temperature.requires_grad
                    and bool(
                        (torch.isfinite(inverse_temperature) & (inverse_temperature > 0)).all()
                    )
                )
            )
        )
        rank = 0
        collective = None
        if world > 1:
            rank = dist.get_rank(tp_group)
            if hidden.device.type == "npu" and hidden.device.index != torch.npu.current_device():
                raise ValueError("the collective device must be the current NPU device")
            # Agree on launch/gradient schedules before any rank can exit or fall back.
            meta = torch.tensor(
                [
                    start,
                    weight.size(0) if weight.ndim else 0,
                    int(valid),
                    int(supported),
                    target_ids.numel(),
                    hidden.size(-1) if hidden.ndim else 0,
                    int(hidden.requires_grad),
                    int(torch.is_grad_enabled()),
                    int(strict),
                    int(real_vocab_size) if real_vocab_size is not None else -1,
                    chunk_rows if type(chunk_rows) is int else -1,
                    int(bias is not None),
                    _DTYPES.index(hidden.dtype) if hidden.dtype in _DTYPES else -1,
                    int(inverse_temperature is not None),
                    int(real_vocab_size is not None),
                    int(weight.requires_grad),
                    int(bias is not None and bias.requires_grad),
                    int(global_vocab_size is not None),
                    int(global_vocab_size or 0),
                ],
                device=hidden.device,
                dtype=torch.long,
            )
            peers = [torch.empty_like(meta) for _ in range(world)]
            dist.all_gather(peers, meta, group=tp_group)
            signatures = torch.stack(peers).cpu().tolist()
            if any(s[2:-2] != signatures[0][2:-2] for s in signatures):
                raise ValueError("inconsistent TP linear_logp inputs or gradient requirements")
            ranges = [(s[0], s[0] + s[1]) for s in signatures]
        if not valid:
            raise ValueError("invalid linear_logp shape, device, target dtype, bias or chunk size")
        local = weight.size(0)
        if not supported:
            if strict or real_vocab_size is not None or inverse_temperature is not None:
                raise RuntimeError(
                    "strict Ascend linear_logp requires matching NPU floating inputs"
                )
            self.last_run = dict(
                actual_backend="native",
                actual_kernel="NativeLinearLogpOp",
                fallback=True,
                fallback_reason="unsupported device or dtype",
                tp_world_size=world,
                vocab_start_index=start,
            )
            return NativeLinearLogpOp().apply(
                hidden,
                weight,
                target_ids,
                bias,
                tp_group=tp_group,
                vocab_start_index=start,
                global_vocab_size=global_vocab_size,
            )
        ids = target_ids.reshape(-1).to(device=hidden.device, dtype=torch.long).contiguous()
        size = local
        if should_use_tensor_parallel_linear_logp(tp_group, start, global_vocab_size, local):
            # All ranges are already in the launch signatures. Validate every
            # rank's declaration without two more host-synchronized gathers.
            size = 0
            ordered = sorted(ranges)
            for lo, hi in ordered:
                if hi <= lo:
                    raise ValueError(f"invalid TP vocab shard range [{lo}, {hi}).")
                if lo != size:
                    raise ValueError(
                        f"TP vocab shards must form a contiguous [0, V) partition; got ranges={ordered}."
                    )
                size = hi
            for signature in signatures:
                if signature[-2] and signature[-1] != size:
                    raise ValueError(
                        "global_vocab_size must match the TP vocab partition size: "
                        f"got {signature[-1]}, covered {size}."
                    )
            if ids.numel():
                labels = [torch.empty_like(ids) for _ in range(world)]
                dist.all_gather(labels, ids, group=tp_group)
                if any(not torch.equal(peer, labels[0]) for peer in labels):
                    raise ValueError("target_ids must agree across TP ranks")
                if inverse_temperature is not None:
                    scales = [torch.empty_like(inverse_temperature) for _ in range(world)]
                    dist.all_gather(scales, inverse_temperature.contiguous(), group=tp_group)
                    if any(not torch.equal(peer, scales[0]) for peer in scales):
                        raise ValueError("temperature must agree across TP ranks")
        else:
            ranges = [(0, size)]
        real = size if real_vocab_size is None else int(real_vocab_size)
        if not 0 < real <= size:
            raise ValueError("real_vocab_size must be within the padded vocabulary")
        if (strict or world > 1 or real_vocab_size is not None) and bool(
            ((ids < 0) | (ids >= real)).any()
        ):
            raise ValueError("target_ids out of range for the real vocabulary")
        groups = _logical_groups(size, ranges, strict)
        if world > 1:
            # Size both padded gathers from the global partition so that all
            # ranks request the same capacity, including empty tail shards.
            slots = max(sum(1 for _ in _tiles(group, real)) for group in groups)
            stats_bytes = slots * min(chunk_rows, ids.numel()) * 3 * 4
            grad_bytes = (
                max(map(len, groups)) * min(_TOKEN_SLAB, ids.numel()) * hidden.size(-1) * 4
                if hidden.requires_grad and torch.is_grad_enabled()
                else 0
            )
            capacity = max(32, stats_bytes, grad_bytes)
            collective = collective_for_group(
                tp_group, device=hidden.device, min_size_bytes=capacity,
                minimum_capacity_bytes=capacity,
            )
        elif not strict and real_vocab_size is None:
            # Never project ignored non-finite rows. A zero upstream alone
            # cannot remove NaNs from the probability or weight gradient.
            invalid = ((ids < 0) | (ids >= real)).reshape(target_ids.shape)
            hidden = hidden.masked_fill(invalid.unsqueeze(-1), 0)
        part = _Partition(start, real, groups, rank, collective)
        if inverse_temperature is not None:
            inverse_temperature = inverse_temperature.contiguous()
        result = _FusedLinearLogpAscendFunction.apply(
            hidden, weight, bias, ids, inverse_temperature, part, chunk_rows
        )
        self.last_run = dict(
            actual_backend="ascend",
            actual_kernel=(
                "rl_engine._C_npu.fused_linear_logp_ascend_tiles"
                if len(list(_tiles(part.local, real))) > 1
                else "rl_engine._C_npu.fused_linear_logp_ascend_stats"
            ),
            fallback=False,
            tp_world_size=world,
            tp_rank=rank,
            vocab_start_index=start,
            vocab_end_index=start + local,
            global_vocab_size=size,
            real_vocab_size=real,
            vocab_partition=ranges,
            logical_groups=groups,
            logits_materialized=False,
            transport=None if collective is None else str(dist.get_backend(tp_group)),
        )
        return result

    __call__ = apply

    @staticmethod
    def _ascend_supported(hidden, weight):
        return (
            hidden.device.type == "npu" and hidden.dtype in _DTYPES and weight.dtype == hidden.dtype
        )
