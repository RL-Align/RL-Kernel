# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Contiguous Nemotron CP. Depend on the CUDA mixer and NoPE rows only at use."""

from __future__ import annotations

from contextlib import nullcontext

import torch
from torch.autograd.function import once_differentiable

from rl_engine.backends.cuda.ssm.cp_comm import BoundaryTransport
from rl_engine.contracts.operators.mamba2_cp import Mamba2CPContract
from rl_engine.ops.autograd.canonical_backward import active_session, canonical_backward_session


def _grad_enabled(values):
    return torch.is_grad_enabled() and any(x.requires_grad for x in values)


class _Mixer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, cp, training, logical_keys, z, xbc, dt, *weights):
        from rl_engine.contracts.operators.mamba2 import Mamba2SSDContract
        from rl_engine.ops.ssm.mamba2_ssd import mamba2_ssd_mixer

        transport = cp.transport
        rank = transport.rank
        start, _ = cp.plan.bounds(rank)
        initial, history = transport.receive(z.shape[0], reverse=False)
        chunks = []

        def capture(rows, keys):
            chunks.append(rows)

        # Keep the local tape. No process is allowed to enter a weight
        # collective until its reverse point-to-point send has been posted.
        with torch.set_grad_enabled(training):
            inputs = tuple(
                x.detach().requires_grad_(training) for x in (z, xbc, dt, initial, history.float())
            )
            y, final, halo = mamba2_ssd_mixer(
                *inputs[:3],
                *(w.detach() for w in weights),
                initial_ssm_state=inputs[3],
                initial_conv_state=inputs[4],
                sequence_offset=start,
                logical_keys=logical_keys,
                contract=Mamba2SSDContract(cp.plan.topology.tp_size),
                parameter_reducer=capture,
                return_final_states=True,
            )
        transport.send(final.detach(), halo.detach().bfloat16(), reverse=False)
        if training:
            ctx.cp = cp
            ctx.chunks = chunks
            ctx.save_for_backward(*inputs, y, final, halo, *weights)
            ctx.session = active_session() if any(w.requires_grad for w in weights) else None
            ctx.order = cp.chunk_order(logical_keys)
            if ctx.session is not None:
                ctx.pid = "nemotron_cp:" + ",".join(str(id(w)) for w in weights)
                ctx.slot = ctx.session.register(ctx.pid, ctx.order)
        return y.detach()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        from rl_engine.backends.shared.triton.ssm.mamba2_ssd import reduce_rows
        from rl_engine.ops.ssm.mamba2_ssd import (
            canonical_parameter_gradient,
            unpack_parameter_gradient,
        )

        transport = ctx.cp.transport
        tensors = ctx.saved_tensors
        inputs = tensors[:5]
        outputs = tensors[5:8]
        weights = tensors[8:]
        incoming = transport.receive(grad.shape[0], reverse=True)
        dz, dx, ddt, dstate, dhist = torch.autograd.grad(outputs, inputs, (grad, *incoming))
        transport.send(dstate, dhist, reverse=True)
        if len(ctx.chunks) != 1:
            raise RuntimeError("expected exactly one set of unrounded SSD contributions")
        local = ctx.chunks.pop()
        sizes = tuple((n + 127) // 128 for n in ctx.cp.plan.sizes)
        rows = transport.gather(
            local.reshape(grad.size(0), -1, local.size(-1)),
            axis=1,
            sizes=sizes,
            name="parameter_rows",
        ).flatten(0, 1)
        if ctx.session is None:
            total = canonical_parameter_gradient(rows, ctx.order)
        else:
            total = ctx.session.submit_rows(ctx.pid, ctx.slot, rows, reduce_rows)
        dw = (None,) * len(weights) if total is None else unpack_parameter_gradient(total, weights)
        return None, None, None, dz, dx, ddt, *dw


class _NoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, cp, q, k, v):
        from rl_engine.ops.attention.nope_gqa import nope_gqa_attention

        start, end = cp.plan.bounds(cp.transport.rank)
        kv = cp.transport.gather(torch.cat((k, v), dim=1), axis=2, name="attention_kv")
        keys, values = kv[:, :, :end].chunk(2, dim=1)
        result = nope_gqa_attention(q, keys, values, contract=cp.attention_profile)
        ctx.cp = cp
        ctx.bounds = start, end
        ctx.save_for_backward(q, kv)
        ctx.mark_non_differentiable(result.lse)
        return result.out, result.lse

    @staticmethod
    @once_differentiable
    def backward(ctx, grad, _lse_grad):
        from rl_engine.ops.attention.nope_gqa import nope_gqa_attention

        q, kv = ctx.saved_tensors
        qg = ctx.cp.transport.gather(torch.cat((q, grad), dim=1), axis=2, name="attention_q_dout")
        query, upstream = qg.chunk(2, dim=1)
        # Replay the deterministic CP1 VJP for this TP slice. Summing dK/dV
        # after independent BF16 epilogues would lose the CP1 rounding order.
        with torch.enable_grad():
            leaves = tuple(x.detach().requires_grad_() for x in (query, *kv.chunk(2, dim=1)))
            out = nope_gqa_attention(*leaves, contract=ctx.cp.attention_profile).out
            grads = torch.autograd.grad(out, leaves, upstream)
        lo, hi = ctx.bounds
        return None, *(x[:, :, lo:hi].contiguous() for x in grads)


class _TokenLocal(torch.autograd.Function):
    """Replay the VJP of a stateless row operator over ordered global tokens."""

    @staticmethod
    def forward(ctx, cp, fn, x, *weights):
        ctx.cp, ctx.fn = cp, fn
        ctx.save_for_backward(x, *weights)
        y = fn(x, *weights)
        if y.shape[:2] != x.shape[:2]:
            raise ValueError("a token-local function must retain batch and time axes")
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, *weights = ctx.saved_tensors
        gather = ctx.cp.transport.gather
        x = gather(x, axis=1, name="token_input")
        grad = gather(grad, axis=1, name="token_dout")
        with torch.enable_grad():
            args = tuple(t.detach().requires_grad_() for t in (x, *weights))
            y = ctx.fn(*args)
            dx, *dw = torch.autograd.grad(y, args, grad)
        lo, hi = ctx.cp.plan.bounds(ctx.cp.transport.rank)
        return None, None, dx[:, lo:hi].contiguous(), *dw


class Nemotron3CP:
    """Use one equally ordered CP group per TP lane, one plan per sequence."""

    def __init__(self, plan: Mamba2CPContract, *, device, group=None, measure=False):
        if not isinstance(plan, Mamba2CPContract):
            raise TypeError("expected a Mamba2CPContract")
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.plan = plan
        self.transport = BoundaryTransport(plan, group, device, measure=measure)

    @property
    def attention_profile(self):
        from rl_engine.contracts.operators.nope_gqa import NoPEGQAAttentionContract

        tp = self.plan.topology
        return NoPEGQAAttentionContract(tp.tp_size, tp.tp_rank)

    def chunk_order(self, keys):
        origin = torch.arange(0, self.plan.offsets[-1], 128, device=keys.device)
        return torch.stack(
            (keys[:, 0, None].expand(-1, origin.numel()), keys[:, 1, None] + origin), dim=-1
        ).flatten(0, 1)

    def _check(self, x, axis):
        if x.device != self.transport.device or x.ndim <= axis:
            raise ValueError("input must be a local CP shard on the selected CUDA device")
        self.plan.validate_local(self.transport.rank, x.shape[axis])

    def mixer(self, z, xbc, dt, *weights, logical_keys=None):
        """Exchange SSM state and halo. Return local output and globally reduced dW."""
        from rl_engine.contracts.operators.mamba2 import Mamba2SSDContract
        from rl_engine.ops.ssm.mamba2_ssd import validate_mixer_inputs

        self._check(z, 1)
        validate_mixer_inputs((z, xbc, dt), weights, Mamba2SSDContract(self.plan.topology.tp_size))
        supplied = logical_keys is not None
        if logical_keys is None:
            if active_session() is not None:
                raise ValueError("supply global logical_keys for canonical microbatches")
            ids = torch.arange(z.size(0), device=z.device)
            logical_keys = torch.stack((ids, torch.zeros_like(ids)), dim=1)
        if (
            logical_keys.shape != (z.size(0), 2)
            or logical_keys.device != z.device
            or logical_keys.dtype != torch.int64
        ):
            raise ValueError("expected one int64 logical key per request")
        if supplied:
            self.transport.check_requests(logical_keys)
        args = z, xbc, dt, *weights
        return _Mixer.apply(self, _grad_enabled(args), logical_keys, *args)

    def attention(self, q, k, v):
        """Return local BF16 output and detached FP32 LSE in [B,H,S] order."""
        from rl_engine.backends.cuda.attention.nope_gqa import validate_inputs

        for x in (q, k, v):
            self._check(x, 2)
        validate_inputs(self.attention_profile, q, k, v)
        return _NoPE.apply(self, q, k, v)

    def token_local(self, fn, x, *weights):
        """Run a pure, already batch-invariant function on [B,T,...] rows."""
        self._check(x, 1)
        return _TokenLocal.apply(self, fn, x, *weights)

    def provenance(self):
        return {
            **self.plan.provenance(),
            "context_parallel_rank": self.transport.rank,
            "collective": "nccl" if self.transport.world > 1 else "local",
            "mamba": "nemotron3.triton.ssd128.v1",
            "attention": "nemotron3.cuda.nope_gqa.fa4.v1",
            "attention_forward": "ordered_kv_prefix",
            "attention_backward": "global_vjp_local_slice",
            "kv_dtype": "bfloat16",
            "parameter_reduction": "canonical_global_order",
            "fallback": False,
        }


def packed_mixer(plans, z, xbc, dt, *weights, logical_keys):
    """Concatenate independent local request shards in a common request order."""
    plans = tuple(plans)
    if not plans or logical_keys.shape != (len(plans), 2):
        raise ValueError("expected one CP plan and logical key per request")
    if any(
        item.plan.topology != plans[0].plan.topology
        or item.transport.group is not plans[0].transport.group
        for item in plans
    ):
        raise ValueError("packed requests must share the same process group and topology")
    plans[0].transport.check_requests(logical_keys)
    lengths = [item.plan.sizes[item.transport.rank] for item in plans]
    if any(x.ndim != 2 or x.size(0) != sum(lengths) for x in (z, xbc, dt)):
        raise ValueError("packed inputs must contain each complete local shard")
    session = canonical_backward_session() if active_session() is None else nullcontext()
    with session:
        out = []
        for i, (cp, *items) in enumerate(
            zip(plans, *(x.split(lengths) for x in (z, xbc, dt)), strict=True)
        ):
            y = cp.mixer(*(x[None] for x in items), *weights, logical_keys=logical_keys[i : i + 1])
            out.append(y[0])
    return torch.cat(out)
