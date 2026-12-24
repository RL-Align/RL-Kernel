# SPDX-License-Identifier: Apache-2.0
"""Muse WS2. Replicated token rows, contiguous LM-head vocabulary shards.

Only the local real-vocabulary prefix is ever loaded. Backward resumes the
WS1 GEMM at a shard cut rather than adding separately rounded rank products.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable

from rl_engine.reference.logprob.softcap_linear_logp import (
    CANONICAL_VOCAB_TILE,
    ROW_TILE,
    VOCAB_TILE,
    _validate_shapes,
    softcap_transform,
)

from .workload import CANONICAL_TP, OFFICIAL_FINGERPRINT, padded_vocab_size

VOCAB = OFFICIAL_FINGERPRINT["vocab_size"]
PADDED = padded_vocab_size(VOCAB)
# At TP8 the full padded projection for 320 rows still fits in 16 MiB.
# Extend scheduling along independent token rows only, never the dW K tile.
_MAX_ROWS = ROW_TILE + 64
CAP = OFFICIAL_FINGERPRINT["final_logit_softcapping"]
MULT = OFFICIAL_FINGERPRINT["output_multiplier"]


@dataclass(frozen=True)
class _Shard:
    start: int
    end: int
    # Global WS1 blocks ending on this rank. Each block has exactly one owner.
    blocks: tuple[tuple[int, int], ...]
    # Unfinished suffix to send to the owner on the next rank.
    cut: int


@lru_cache(maxsize=4)
def _layout(tp: int) -> tuple[_Shard, ...]:
    if tp not in (1, 2, 4, 8):
        raise ValueError("Muse requires TP1/2/4/8")
    width = PADDED // tp
    if width % CANONICAL_VOCAB_TILE or width < VOCAB_TILE:
        raise ValueError("expected tile-aligned shards wider than a WS1 backward block")
    result = []
    for rank in range(tp):
        start, end = rank * width, min((rank + 1) * width, VOCAB)
        cut = end if end == VOCAB else end // VOCAB_TILE * VOCAB_TILE
        blocks = tuple(
            (max(start, b), min(b + VOCAB_TILE, end))
            for b in range(start // VOCAB_TILE * VOCAB_TILE, cut, VOCAB_TILE)
        )
        result.append(_Shard(start, end, blocks, cut))
    return tuple(result)


def _partial_forward(x, weight, target, backend, projections=None):
    if backend == "cuda":
        from rl_engine.backends.cuda.logprob.softcap_linear_logp import (
            _reject_fast_math,
            softcap_forward_kernel,
        )

        _reject_fast_math()
        if x.data_ptr() % 16:
            x = x.clone()
        if weight.data_ptr() % 16:
            weight = weight.clone()
        kernel, overlay = softcap_forward_kernel(x, None, CAP)
        parts = kernel(x, weight, target, None, MULT, CAP, True, projections is not None)
        if overlay:
            from rl_engine.runtime.muse_overlay import note_overlay_ran

            note_overlay_ran("lmhead_logp")
        if projections is not None:
            projections.append(parts[3])
        return parts[:3]
    from rl_engine.backends.shared.triton.logprob.softcap_linear_logp import (
        triton_softcap_linear_logp_partials,
    )

    return triton_softcap_linear_logp_partials(
        x, weight, target, cap=CAP, multiplier=MULT, _shard_targets=True, _projections=projections
    )


def _pack_partials(parts, tiles, comm):
    n = parts[0].size(1)
    # The fixed-tree CUDA IPC gather uses just one CTA through 256 KiB
    # of output. At TP8, 14 rows already exceed that cutoff. For smaller
    # packets use 16 independent lanes to reach the multi-CTA copy path.
    if (
        n < 14
        and comm.world_size == 8
        and comm.backend_id == "cuda_ipc_fixed_tree"
        and comm.max_size_bytes >= tiles * 3 * 16 * 4
    ):
        packet = parts[0].new_ones((tiles, 3, 16))
        torch.stack(tuple(parts), dim=1, out=packet[: len(parts[0]), :, :n])
        return packet
    packet = torch.stack(tuple(parts), dim=1)
    missing = tiles - len(packet)
    if missing:
        packet = torch.nn.functional.pad(packet, (0, 0, 0, 0, 0, missing))
    return packet


def _tp8_nccl(comm):
    return (
        comm is not None
        and comm.world_size == 8
        and comm.backend_id == "cuda_ipc_fixed_tree"
        and dist.get_backend(comm.group) == "nccl"
    )


def _forward_step(n, width, comm):
    # This schedule uses striped dHidden exchange at the model width.
    # At the model width the statistics packet is larger than a BF16 stripe.
    if ROW_TILE < n <= _MAX_ROWS and width == 6656 and _tp8_nccl(comm):
        tiles = PADDED // 8 // CANONICAL_VOCAB_TILE
        if comm.max_size_bytes >= tiles * 3 * n * 4:
            return n
    return ROW_TILE


def _forward(x, w, ids, shard, backend, comm, projections=None):
    if backend == "cuda":
        from rl_engine.backends.extension import _C

        merge = _C.merge_softcap_linear_logp_sm90
    else:
        from rl_engine.backends.shared.triton.logprob.softcap_linear_logp import (
            triton_merge_softcap_partials as merge,
        )
    real = shard.end - shard.start
    tiles = len(w) // CANONICAL_VOCAB_TILE
    logp = x.new_empty(len(x), dtype=torch.float32)
    lse = torch.empty_like(logp)
    local = ids - shard.start
    local.masked_fill_((local < 0) | (local >= real), -1)
    # Bound both staging and the gathered buffer independently of sequence length.
    step = _forward_step(len(x), x.size(1), comm)
    for r in range(0, len(x), step):
        rows = slice(r, r + step)
        n = len(x[rows])
        parts = _partial_forward(x[rows], w[:real], local[rows], backend, projections)
        # Preserve the tile axis, including rank padding. Independent token
        # lanes can be extended without changing the reduction of any row.
        if comm is not None and comm.world_size > 1:
            packed = _pack_partials(parts, tiles, comm)
            valid = (VOCAB + CANONICAL_VOCAB_TILE - 1) // CANONICAL_VOCAB_TILE
            parts = comm.all_gather(packed)[:valid].unbind(1)
        value, norm = merge(*parts)
        if value.size(0) != n:
            value, norm = value[:n], norm[:n]
        if n == len(x):
            return value, norm
        logp[rows], lse[rows] = value, norm
    return logp, lse


def _vjp(rows, weight, ids, grad, logp, lse, projection=None):
    """Same target-excluded derivative and BF16 stores as WS1."""
    from rl_engine.backends.shared.triton.logprob.softcap_backward import _bf16_gemm

    if projection is None:
        projection = _bf16_gemm(rows, weight.t()).bfloat16()
    with torch.inference_mode(False), torch.enable_grad():
        projected = projection.detach()
        z = softcap_transform(projected.requires_grad_(), CAP, MULT)
    dz = -torch.exp(z.detach().float() - lse[:, None])
    owns = (ids >= 0) & (ids < len(weight))
    col = ids.clamp(0, len(weight) - 1)
    idx = torch.arange(len(rows), device=rows.device)
    dz[idx, col] = torch.where(owns, -torch.expm1(logp), dz[idx, col])
    dz *= grad[:, None]
    with torch.inference_mode(False):
        return torch.autograd.grad(z, projected, dz.bfloat16())[0]


def _next_rank_carry(prefix, comm):
    """Rotate unrounded accumulators. Only rank r+1 uses rank r's suffix."""
    tp, rank = comm.world_size, comm.rank
    send, recv = [0] * tp, [0] * tp
    send[(rank + 1) % tp] = recv[(rank - 1) % tp] = len(prefix)
    carry = torch.empty_like(prefix)
    dist.all_to_all_single(carry, prefix, recv, send, group=comm.group)
    return carry


def _backward(x, w, ids, grad, logp, lse, comm, need_x, need_w, projections=()):
    from rl_engine.backends.shared.triton.logprob.softcap_backward import (
        _bf16_gemm,
        _cached_dw,
        _fold_hidden,
    )

    tp, rank = (comm.world_size, comm.rank) if comm is not None else (1, 0)
    layout = _layout(tp)
    shard = layout[rank]
    slots = max(len(s.blocks) for s in layout)
    order = tuple(
        owner * slots + i for owner, spec in enumerate(layout) for i in range(len(spec.blocks))
    )
    gh = torch.empty_like(x) if need_x else None
    # One pointwise VJP per cached shard instead of up to three per row tile.
    # Never combine dHidden products at shard boundaries. For longer microbatches
    # keep the streaming path so temporaries are bounded independently of N.
    real = shard.end - shard.start
    local_dx = None
    if projections and len(projections) <= 2:
        projection = projections[0] if len(projections) == 1 else torch.cat(projections)
        local_dx = _vjp(x, w[:real], ids - shard.start, grad, logp, lse, projection)
        del projection
    # dW accumulates in row order. A single row block stores directly to BF16.
    gw = None
    if need_w:
        wide = len(x) > ROW_TILE and local_dx is None
        gw = torch.empty_like(w, dtype=torch.float32 if wide else w.dtype)
        # Every real row is overwritten by the first product, except on empty inputs.
        gw[real if len(x) else 0 :].zero_()
        if local_dx is not None:
            _cached_dw(local_dx.contiguous(), x, gw[:real])
            if not need_x:
                return None, gw

    def segment(sl, lo, hi, initial=None):
        rows = x[sl]
        cols = slice(lo - shard.start, hi - shard.start)
        if local_dx is not None:
            dx = local_dx[sl, cols]
        else:
            saved = projections[sl.start // ROW_TILE][:, cols] if projections else None
            dx = _vjp(rows, w[cols], ids[sl] - lo, grad[sl], logp[sl], lse[sl], saved)
            if gw is not None:
                _bf16_gemm(dx.t(), rows, out=gw[cols], accumulate=sl.start != 0)
        if need_x:
            return _bf16_gemm(dx, w[cols], initial=initial, hidden_root=local_dx is not None)
        return None

    # One projection tensor can span the tail. dHidden reduces vocabulary
    # columns, so the extra token rows need no extra round of communication.
    # Uncached dW still accumulates one independently rounded product per tile.
    step = len(x) if local_dx is not None and len(projections) == 1 else ROW_TILE

    def backward_rows(r):
        # Let communication buffers die at the row boundary, before converting dW.
        sl = slice(r, r + step)
        rows = x[sl]

        # For large CUDA shards, use NCCL only for byte movement. Each owner
        # gets the same output slice from every rank, in process-group order.
        # There is no native arithmetic collective in either path.
        striped = (
            need_x
            and tp >= 4
            and rows.numel() * 4 >= 512 * 1024  # FP32 bytes per root
            and comm.backend_id == "cuda_ipc_fixed_tree"
            and dist.get_backend(comm.group) == "nccl"
        )

        # No block crosses two boundaries. All unfinished prefixes can be
        # exchanged together, even though the first local block needs a carry.
        prefix = segment(sl, shard.cut, shard.end) if shard.cut < shard.end else None
        carry = None
        if need_x and tp > 1:
            if prefix is None:
                prefix = rows.new_zeros(rows.shape, dtype=torch.float32)
            # One real-width row gathers 208 KiB on TP8. The single-CTA
            # IPC path replicates a prefix that has only one consumer.
            if striped or (rows.numel() == 6656 and len(rows) == 1 and _tp8_nccl(comm)):
                preceding = _next_rank_carry(prefix, comm)
            else:
                preceding = comm.all_gather(prefix.unsqueeze(0))[rank - 1]
            if rank and shard.start % VOCAB_TILE:
                carry = preceding
        if need_x:
            stripes = tp if striped else 1
            roots = rows.new_zeros((stripes, slots, rows.numel() // stripes), dtype=torch.float32)
        for i, (lo, hi) in enumerate(shard.blocks):
            root = segment(sl, lo, hi, carry if i == 0 else None)
            if need_x:
                roots[:, i].copy_(root.view(stripes, -1))
        if need_x and striped:
            chunks = torch.empty_like(roots)
            dist.all_to_all_single(chunks, roots, group=comm.group)
            # One complete ordered FP32 sum per element. Gather only BF16
            # results after the final rounding point, never partial sums.
            owned = rows.new_empty(rows.numel() // tp)
            _fold_hidden(chunks, owned, order)
            comm.all_gather(owned, out=gh[sl].view(-1))
        elif need_x:
            gathered = roots if tp == 1 else comm.all_gather(roots[0])
            _fold_hidden(gathered, gh[sl], order)

    for r in range(0, len(x), step):
        backward_rows(r)
    return gh, gw.to(w.dtype) if gw is not None else None


class _ParallelLogP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, ids, comm, backend, cache):
        tp, rank = (comm.world_size, comm.rank) if comm is not None else (1, 0)
        x = hidden.reshape(-1, hidden.size(-1)).contiguous()
        ids = ids.reshape(-1).long().contiguous()
        w = weight.contiguous()
        projections = []
        with torch.cuda.device(x.device):
            logp, lse = _forward(
                x, w, ids, _layout(tp)[rank], backend, comm, projections if cache else None
            )
        ctx.save_for_backward(x, w, ids, logp, lse, *projections)
        ctx.comm, ctx.shape = comm, hidden.shape
        return logp.view(hidden.shape[:-1])

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        x, w, ids, logp, lse, *projections = ctx.saved_tensors
        with torch.cuda.device(x.device):
            gh, gw = _backward(
                x,
                w,
                ids,
                upstream.reshape(-1).float(),
                logp,
                lse,
                ctx.comm,
                *ctx.needs_input_grad[:2],
                projections,
            )
        return gh.view(ctx.shape) if gh is not None else None, gw, None, None, None, None


@lru_cache(maxsize=32)
def _host_header(meta, inline):
    # The caller copies targets into fresh device storage, never into this template.
    return torch.tensor(meta + (0,) * inline, dtype=torch.int64, device="cpu", pin_memory=True)


def vocab_parallel_softcap_logp(
    hidden, weight, target_ids, *, collective=None, backend: str, cache_projection: bool = True
):
    """Selected-token log probabilities for Muse. All ranks supply identical token
    rows, global targets and upstream gradients. No reduction of a replicated loss.
    Pass the TP deterministic collective (None for TP1), and a padded BF16 shard.
    SM90 training can retain up to 16 MiB of local BF16 projections per call.
    Set cache_projection=False to recompute, e.g. for activation checkpointing.
    """
    tp = 1 if collective is None else collective.world_size
    _layout(tp)
    if collective is not None and collective.backend_id not in (
        "cuda_ipc_fixed_tree",
        "rocm_ipc_fixed_tree",
        "torch_distributed_balanced_tree",
    ):
        raise ValueError("expected a deterministic TP collective")
    error = None
    try:
        if os.getenv("RL_KERNEL_STRICT_CANONICAL_TP", "8") != str(CANONICAL_TP):
            raise ValueError("canonical TP must be 8")
        _validate_shapes(hidden, weight, target_ids, None, MULT, CAP, check_target_range=False)
        if not hidden.is_cuda or hidden.dtype != torch.bfloat16 or hidden.size(-1) % 32:
            raise ValueError("expected BF16 GPU inputs with hidden width divisible by 32")
        if collective is not None and hidden.device != collective.device:
            raise ValueError("inputs must be on the TP collective device")
        if weight.size(0) != PADDED // tp:
            raise ValueError("wrong padded vocabulary shard width")
        if backend not in ("cuda", "triton"):
            raise ValueError("expected cuda or triton")
        if backend == "cuda" and (
            torch.version.hip or torch.cuda.get_device_capability(hidden.device)[0] != 9
        ):
            raise ValueError("CUDA softcap requires SM90")
    except (ValueError, TypeError) as exc:
        error = exc
    count = target_ids.numel()
    # Use the padded width for a uniform decision even on the last shard.
    cache = (
        error is None
        and cache_projection
        and tp > 1
        and torch.is_grad_enabled()
        and (hidden.requires_grad or weight.requires_grad)
        and 0 < count * weight.size(0) * weight.element_size() <= 16 * 1024**2
        and not torch.version.hip
        and torch.cuda.get_device_capability(hidden.device)[0] == 9
    )
    if tp > 1:
        # Fixed size even on errors or unequal counts. Small batches exchange
        # exact int64 ids here, avoiding a second collective and host fence.
        nccl = _tp8_nccl(collective)
        inline = _MAX_ROWS if nccl else ROW_TILE
        meta = [
            error is None,
            count,
            hidden.shape[-1] if hidden.ndim else -1,
            backend == "cuda",
            hidden.requires_grad,
            weight.requires_grad,
            torch.is_grad_enabled(),
        ]
        # A separate field carries each rank's cache preference. Mixed
        # opt-outs must not select different dHidden communication shapes.
        header = (cache, *meta) if nccl else tuple(meta)
        packet = _host_header(header, inline).to(collective.device, non_blocking=True)
        if error is None and 0 < count <= inline:
            packet[len(header) : len(header) + count].copy_(target_ids.reshape(-1))
        if nccl:
            # Gather the same int64 packet even on error. No arithmetic or
            # narrowing, and no single-CTA IPC copy for this short message.
            gathered = packet.new_empty(tp * packet.numel())
            dist.all_gather_into_tensor(gathered, packet, group=collective.group)
        else:
            gathered = collective.all_gather(packet)
        packets = gathered.view(tp, -1).cpu()
        peers = packets[:, 1:] if nccl else packets
        if not peers[0, 0] or not torch.equal(peers, peers[:1].expand_as(peers)):
            raise ValueError("invalid or inconsistent TP inputs or global targets") from error
        if nccl and ROW_TILE < count <= _MAX_ROWS:
            cache = bool(packets[:, 0].all())
        if count <= inline:
            ids = peers[0, len(meta) : len(meta) + count].tolist()
            if ids and (min(ids) < 0 or max(ids) >= VOCAB):
                raise ValueError("global target outside real vocabulary")
        else:
            for block in target_ids.reshape(1, -1).long().split(65536, dim=1):
                block = block.contiguous()
                valid = (block >= 0) & (block < VOCAB)
                if not ((collective.all_gather(block) == block) & valid).all().item():
                    raise ValueError("invalid or inconsistent global targets across TP ranks")
    elif error is not None:
        raise error
    elif ((target_ids < 0) | (target_ids >= VOCAB)).any().item():
        raise ValueError("global target outside real vocabulary")
    return _ParallelLogP.apply(hidden, weight, target_ids, collective, backend, cache)
