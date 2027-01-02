# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Synthetic, full-width Nemotron fixtures for CP qualification.

Projections are replicated. TP slices the SSD groups, their parameters, and
the attention heads. No checkpoint or engine integration is assumed.
"""

from functools import lru_cache

import torch
import torch.distributed as dist

from rl_engine.backends.cuda.gemm.det_gemm import DetGemmOp
from rl_engine.backends.cuda.logprob.batch_invariant_logp import BatchInvariantLogpSM90Op
from rl_engine.backends.cuda.moe.nemotron_router import nemotron_router_cuda
from rl_engine.backends.cuda.norm.rmsnorm import rmsnorm_cuda

SCHEDULE = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
MIXER_PARAMS = ("conv_weight", "conv_bias", "dt_bias", "a_log", "skip", "gamma")


def _gather_lanes(x, group):
    with torch.inference_mode(False):
        lanes = [
            torch.empty_like(x, memory_format=torch.contiguous_format)
            for _ in range(dist.get_world_size(group))
        ]
    dist.all_gather(lanes, x.contiguous(), group=group)
    return torch.cat(lanes, dim=-1)


class _Shard(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        return x.chunk(dist.get_world_size(group), -1)[dist.get_rank(group)].contiguous()

    @staticmethod
    def backward(ctx, g):
        return _gather_lanes(g, ctx.group), None


class _Join(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        return _gather_lanes(x, group)

    @staticmethod
    def backward(ctx, g):
        group = ctx.group
        return g.chunk(dist.get_world_size(group), -1)[dist.get_rank(group)].contiguous(), None


def shard(tensor, group):
    return tensor if group is None else _Shard.apply(tensor, group)


def join(tensor, group):
    return tensor if group is None else _Join.apply(tensor, group)


def mixer_slice(name, w, topology):
    tp, rank = topology.tp_size, topology.tp_rank
    if name not in MIXER_PARAMS or tp == 1:
        return w
    if name in ("conv_weight", "conv_bias"):
        return torch.cat([a.chunk(tp)[rank] for a in w.split((4096, 1024, 1024))])
    return w.chunk(tp)[rank].contiguous()


def sample(*shape, scale=0.02, offset=0.0, fp32=False):
    """Broadcast random data once so both GPU models see the same payload."""
    t = torch.empty(shape, dtype=torch.float32 if fp32 else torch.bfloat16, device="cuda")
    if not dist.is_initialized() or dist.get_rank() == 0:
        t.normal_(offset, scale)
    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.broadcast(t, src=0)
    return t


def parameters():
    values = {
        "norm_m": sample(2688, offset=1.0, fp32=True),
        "in_proj": sample(10304, 2688, scale=0.01),
        "conv_weight": sample(6144, 4, scale=0.15),
        "conv_bias": sample(6144, scale=0.05),
        "dt_bias": sample(64, offset=-3.0, fp32=True),
        "a_log": sample(64, scale=0.25, fp32=True),
        "skip": sample(64, offset=1.0, fp32=True),
        "gamma": sample(4096, offset=1.0),
        "out_proj": sample(2688, 4096, scale=0.005),
        "norm_e": sample(2688, offset=1.0, fp32=True),
        "router": sample(128, 2688, scale=0.01, fp32=True),
        "expert_up": sample(128, 1856, 2688, scale=0.01),
        "expert_down": sample(128, 2688, 1856, scale=0.01),
        "shared_up": sample(3712, 2688, scale=0.01),
        "shared_down": sample(2688, 3712, scale=0.01),
        "norm_a": sample(2688, offset=1.0, fp32=True),
        "qkv": sample(4608, 2688, scale=0.01),
        "o_proj": sample(2688, 4096, scale=0.005),
        "norm_f": sample(2688, offset=1.0, fp32=True),
        "lm_head": sample(131072, 2688, scale=0.01),
    }
    return values


@lru_cache(maxsize=1)
def gemm():
    return DetGemmOp()


@lru_cache(maxsize=1)
def logprob():
    return BatchInvariantLogpSM90Op()


def linear(x, w):
    return gemm().linear(x.reshape(-1, x.size(-1)), w).view(*x.shape[:-1], w.size(0))


def rms(x, weight):
    # Keep the norm weight and intermediate computation in FP32.
    flat = x.reshape(-1, 2688).float().contiguous()
    return rmsnorm_cuda(flat, weight, eps=1.0e-5).view_as(x).bfloat16()


def mlp(x, up, down):
    return linear(linear(x, up).relu().square(), down)


def moe(x, router, expert_up, expert_down, shared_up, shared_down):
    """Route through 128 full-width experts using the base SM90 router.

    This fixture reads offsets on the host to call the independent GEMMs.
    The dedicated grouped expert implementation is a separate RFC row.
    """
    bias = router.new_zeros(128)
    _, weights, perm, offsets, packed = nemotron_router_cuda(
        x.reshape(-1, 2688).contiguous(), router, bias
    )
    counts = offsets.diff().tolist()
    blocks = [
        mlp(tokens, up, down)
        for tokens, up, down in zip(
            packed.split(counts), expert_up.unbind(), expert_down.unbind(), strict=True
        )
        if tokens.size(0)
    ]
    outputs = torch.cat(blocks).index_select(0, perm.argsort()).reshape(-1, 6, 2688)
    combined = torch.zeros_like(outputs[:, 0], dtype=torch.float32)
    for slot in range(6):
        combined = combined + outputs[:, slot].float() * weights[:, slot, None]
    return combined.view_as(x).bfloat16() + mlp(x, shared_up, shared_down)


def chain(cp, x, params, tp_group=None, *, direct=False, schedule="ME*"):
    """Run one of each mixer, or the architecture schedule with tied type weights."""
    from rl_engine.ops.attention.nope_gqa import nope_gqa_attention
    from rl_engine.ops.ssm.mamba2_ssd import mamba2_ssd_mixer

    local = (lambda fn, *args: fn(*args)) if direct else cp.token_local
    trace = {}
    for i, kind in enumerate(schedule):
        if kind == "M":
            hidden = local(rms, x, params["norm_m"])
            proj = local(linear, hidden, params["in_proj"])
            trace[f"{i}.z_xBC_dt"] = proj
            z, features, bb, cc, dt = [
                shard(v, tp_group) for v in proj.split((4096, 4096, 1024, 1024, 64), dim=-1)
            ]
            mix = mamba2_ssd_mixer if direct else cp.mixer
            y = mix(
                z, torch.cat((features, bb, cc), dim=-1), dt, *(params[k] for k in MIXER_PARAMS)
            )
            x = x + local(linear, join(y, tp_group), params["out_proj"])
        elif kind == "E":
            hidden = local(rms, x, params["norm_e"])
            x = x + local(
                moe,
                hidden,
                params["router"],
                params["expert_up"],
                params["expert_down"],
                params["shared_up"],
                params["shared_down"],
            )
        elif kind == "*":
            hidden = local(rms, x, params["norm_a"])
            proj = local(linear, hidden, params["qkv"])
            trace[f"{i}.qkv"] = proj
            q, k, v = [
                shard(a, tp_group).unflatten(-1, (-1, 128)).transpose(1, 2)
                for a in proj.split((4096, 256, 256), dim=-1)
            ]
            if direct:
                result = nope_gqa_attention(q, k, v)
                y, lse = result.out, result.lse
            else:
                y, lse = cp.attention(q, k, v)
            trace[f"{i}.lse"] = join(lse.transpose(1, 2).contiguous(), tp_group)
            y = join(y.transpose(1, 2).flatten(2), tp_group)
            x = x + local(linear, y, params["o_proj"])
        else:
            raise ValueError("unknown mixer in fixture")
        trace[f"{i}.residual"] = x

    def head(hidden, w):
        start = (
            0
            if direct or hidden.size(1) == cp.plan.offsets[-1]
            else cp.plan.offsets[cp.transport.rank]
        )
        target = (torch.arange(hidden.size(1), device=hidden.device) + start) * 37 % w.size(0)
        return logprob()(linear(hidden, w).float(), target.expand(hidden.size(0), -1))

    y = local(head, local(rms, x, params["norm_f"]), params["lm_head"])
    return y, trace


def run_chain(cp, tokens, weights, upstream, tp_group=None, *, direct=False, schedule="ME*"):
    lo, hi = (0, tokens.size(1)) if direct else cp.plan.bounds(cp.transport.rank)
    x = tokens[:, lo:hi].detach().requires_grad_()
    params = {
        name: (w if direct else mixer_slice(name, w, cp.plan.topology)).detach().requires_grad_()
        for name, w in weights.items()
    }
    y, trace = chain(cp, x, params, tp_group, direct=direct, schedule=schedule)
    grad_targets = {"input": x, **{k: v for k, v in trace.items() if v.requires_grad}, **params}
    grads = torch.autograd.grad(y, tuple(grad_targets.values()), upstream[:, lo:hi])
    del grad_targets["input"]
    return (
        {"logprob": y.detach(), **{k: v.detach() for k, v in trace.items()}},
        {"input": grads[0], **dict(zip(grad_targets, grads[1:], strict=True))},
    )


def assert_bits(actual, expected, name):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(f"{name} layout mismatch {actual.shape} vs {expected.shape}")
    view = {torch.float32: torch.int32, torch.bfloat16: torch.int16}[actual.dtype]
    if not torch.isfinite(actual).all():
        raise AssertionError(f"{name} has nonfinite entries")
    left, right = actual.contiguous().view(view), expected.contiguous().view(view)
    if not torch.equal(left, right):
        delta = (actual.float() - expected.float()).abs()
        raise AssertionError(
            f"{name} differs at {int((left != right).sum())} values, max={delta.max()}"
        )


def check_chain(cp, weights, actual, reference):
    """The reference uses the local operators directly, bypassing all CP wrappers."""
    lo, hi = cp.plan.bounds(cp.transport.rank)
    for left, right in zip(actual, reference, strict=True):
        assert left.keys() == right.keys()
        for name, tensor in left.items():
            target = right[name]
            if name in weights:
                target = mixer_slice(name, target, cp.plan.topology)
            else:
                target = target[:, lo:hi]
            if name.endswith(".z_xBC_dt"):
                for section in (slice(0, 3), slice(-3, None)):
                    assert_bits(
                        tensor[:, section, 4096:-64],
                        target[:, section, 4096:-64],
                        f"{name} three-token halo",
                    )
            assert_bits(tensor, target, name)
