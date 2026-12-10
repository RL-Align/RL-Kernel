# SPDX-License-Identifier: Apache-2.0
"""Time the INK-56 strict Triton ops against their PyTorch references.

Inkling 2 Mini shapes (hidden 2304, 24 heads x 128, d_rel 16, extent 1024,
top-8). For every op and token count: reference forward, strict forward,
reference forward+backward, strict forward+backward (median ms, CUDA
events via ``triton.testing.do_bench``). Where Miles' native expression
differs from the RL-Kernel reference (einsum / F.linear / vector_norm), its
forward is timed as ``native``.

    python benchmarks/benchmark_inkling2_strict_ops.py --out results.json
"""

from __future__ import annotations

import argparse
import json
import platform

import torch
from triton.testing import do_bench

from rl_engine.models.inkling2.attn_res_mix import (
    block_attention_residual,
    block_attention_residual_strict,
)
from rl_engine.models.inkling2.expert_merge import (
    merge_expert_rows,
    merge_expert_rows_strict,
    update_block_residual,
    update_block_residual_strict,
)
from rl_engine.models.inkling2.log_scaling import full_attention_tau
from rl_engine.models.inkling2.message_gates import (
    GateWeights,
    blend_cross_pass_message,
    blend_cross_pass_message_strict,
)
from rl_engine.models.inkling2.norm_clip import (
    QK_THRESHOLD,
    REL_THRESHOLD,
    inkling_l2_clip,
    inkling_l2_clip_strict,
)
from rl_engine.models.inkling2.relative_bias import (
    project_relative_logits,
    project_relative_logits_strict,
)
from rl_engine.models.inkling2.sink_gate import (
    apply_attention_sink_gate,
    apply_attention_sink_gate_strict,
)

HIDDEN, HEADS, HEAD_DIM, D_REL, EXTENT = 2304, 24, 128, 16, 1024
ATTN_RES_SOURCES = 5  # four completed blocks + partial (largest Miles depth)


def _bench(fn) -> float:
    return float(do_bench(fn, warmup=25, rep=100, return_mode="median"))


def _fwd_bwd(fn, inputs, grad):
    def run():
        out = fn(*inputs)
        torch.autograd.grad(out, [t for t in inputs if t.requires_grad], grad)

    return run


def _miles_block_attn_res(blocks, partial, query, partial_addend=None):
    sources = [*blocks, partial]
    values = torch.stack([s.float() for s in sources])
    if partial_addend is not None:
        values = torch.cat([values[:-1], (values[-1] + partial_addend.float()).unsqueeze(0)])
    inv_rms = torch.rsqrt(values.square().mean(dim=-1) + 1e-6)
    eq = query.float() * (values.shape[-1] ** -0.5)
    logits = torch.einsum("ntd,d,nt->tn", values, eq, inv_rms)
    probabilities = torch.softmax(logits, dim=-1)
    return torch.einsum("tn,ntd->td", probabilities, values * inv_rms.unsqueeze(-1))


def _miles_clip(x, threshold, scale, tau):
    value = x.float() * scale.float()
    norm = torch.linalg.vector_norm(value, dim=-1, keepdim=True)
    out = (value * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(x.dtype)
    return (out.float() * tau.view(-1, 1, 1)).to(x.dtype)


def _cases(tokens: int):
    dev = torch.device("cuda")
    bf16 = torch.bfloat16

    def rnd(*shape, dtype=torch.float32, scale=1.0, grad=False):
        t = (torch.randn(*shape, device=dev) * scale).to(dtype)
        return t.requires_grad_(grad)

    # INK-08
    srcs = [rnd(tokens, HIDDEN, dtype=bf16, grad=True) for _ in range(ATTN_RES_SOURCES)]
    add = rnd(tokens, HIDDEN, dtype=bf16, grad=True)
    q = rnd(HIDDEN, grad=True)
    yield (
        "INK-08 attn_res_mix (5 src + addend)",
        lambda *a: block_attention_residual(a[:4], a[4], a[6], partial_addend=a[5]),
        lambda *a: block_attention_residual_strict(a[:4], a[4], a[6], partial_addend=a[5]),
        lambda *a: _miles_block_attn_res(a[:4], a[4], a[6], partial_addend=a[5]),
        (*srcs, add, q),
        rnd(tokens, HIDDEN),
    )
    # INK-20
    dest = rnd(tokens, HIDDEN, grad=True)
    msg = rnd(tokens, HIDDEN, grad=True)
    down = rnd(64, 2 * HIDDEN, dtype=bf16, scale=0.02, grad=True)
    gain = rnd(HIDDEN, 64, dtype=bf16, scale=0.1, grad=True)
    forget = rnd(HIDDEN, 64, dtype=bf16, scale=0.1, grad=True)
    yield (
        "INK-20 message_gate",
        lambda d, m, a, b, c: blend_cross_pass_message(d, m, GateWeights(a, b, c)),
        lambda d, m, a, b, c: blend_cross_pass_message_strict(d, m, GateWeights(a, b, c)),
        None,  # the reference is Miles' F.linear expression
        (dest, msg, down, gain, forget),
        rnd(tokens, HIDDEN),
    )
    # INK-13
    ctx = rnd(tokens, HEADS, HEAD_DIM, dtype=bf16, grad=True)
    lse = rnd(tokens, HEADS, scale=4.0, grad=True)
    sink = rnd(tokens, HEADS, dtype=bf16, grad=True)
    gate = rnd(tokens, HEADS * HEAD_DIM, dtype=bf16, grad=True)
    yield (
        "INK-13 sink_gate",
        apply_attention_sink_gate,
        apply_attention_sink_gate_strict,
        None,
        (ctx, lse, sink, gate),
        rnd(tokens, HEADS, HEAD_DIM),
    )
    # INK-11
    rel = rnd(tokens, HEADS, D_REL, dtype=bf16, grad=True)
    rel_w = rnd(D_REL, EXTENT, grad=True)
    yield (
        "INK-11 relative_projection",
        project_relative_logits,
        project_relative_logits_strict,
        lambda r, w: torch.einsum("thd,de->the", r, w.to(r.dtype)),
        (rel, rel_w),
        rnd(tokens, HEADS, EXTENT, dtype=bf16),
    )
    yield (
        "INK-11 relative_projection exact=False",
        project_relative_logits,
        lambda r, w: project_relative_logits_strict(r, w, exact=False),
        lambda r, w: torch.einsum("thd,de->the", r, w.to(r.dtype)),
        (rel, rel_w),
        rnd(tokens, HEADS, EXTENT, dtype=bf16),
    )
    # INK-07 + INK-12 (full-layer Q: learnable scale, fused tau)
    pos = torch.arange(tokens, device=dev) % 32768
    tau = full_attention_tau(pos)
    qx = rnd(tokens, HEADS, HEAD_DIM, dtype=bf16, scale=4.0, grad=True)
    qscale = (1 + 0.1 * torch.randn(HEADS, HEAD_DIM, device=dev)).requires_grad_(True)
    yield (
        "INK-07/12 q_l2_clip + tau",
        lambda x, s: inkling_l2_clip(x, threshold=QK_THRESHOLD, scale=s, output_scale=tau),
        lambda x, s: inkling_l2_clip_strict(x, threshold=QK_THRESHOLD, scale=s, positions=pos),
        lambda x, s: _miles_clip(x, QK_THRESHOLD, s, tau),
        (qx, qscale),
        rnd(tokens, HEADS, HEAD_DIM, dtype=bf16),
    )
    rx = rnd(tokens, HEADS, D_REL, dtype=bf16, scale=4.0, grad=True)
    rscale = (1 + 0.1 * torch.randn(HEADS, D_REL, device=dev)).requires_grad_(True)
    yield (
        "INK-07/12 rel_l2_clip + tau",
        lambda x, s: inkling_l2_clip(x, threshold=REL_THRESHOLD, scale=s, output_scale=tau),
        lambda x, s: inkling_l2_clip_strict(x, threshold=REL_THRESHOLD, scale=s, positions=pos),
        lambda x, s: _miles_clip(x, REL_THRESHOLD, s, tau),
        (rx, rscale),
        rnd(tokens, HEADS, D_REL, dtype=bf16),
    )
    # INK-28
    rows = rnd(tokens * 8, HIDDEN, dtype=bf16, grad=True)
    mapping = torch.randperm(tokens * 8, device=dev).view(tokens, 8)
    weights = torch.rand(tokens, 8, device=dev).requires_grad_(True)
    yield (
        "INK-28 merge_expert_rows (weighted)",
        lambda r, w: merge_expert_rows(r, mapping, route_weights=w),
        lambda r, w: merge_expert_rows_strict(
            r, mapping, route_weights=w, validate_permutation=False
        ),
        None,
        (rows, weights),
        rnd(tokens, HIDDEN, dtype=bf16),
    )
    p, a, m = (rnd(tokens, HIDDEN, dtype=bf16, grad=True) for _ in range(3))
    yield (
        "INK-28 update_block_residual",
        lambda x, y, z: update_block_residual(x, y, z, block_boundary=False),
        lambda x, y, z: update_block_residual_strict(x, y, z, block_boundary=False),
        None,
        (p, a, m),
        rnd(tokens, HIDDEN, dtype=bf16),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 64, 4096, 16384])
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    results = []
    for tokens in args.tokens:
        for name, ref, strict, native, inputs, grad in _cases(tokens):
            row = {"op": name, "tokens": tokens}
            with torch.no_grad():
                row["ref_fwd_ms"] = _bench(lambda: ref(*inputs))
                row["strict_fwd_ms"] = _bench(lambda: strict(*inputs))
                if native is not None:
                    row["native_fwd_ms"] = _bench(lambda: native(*inputs))
            row["ref_fwd_bwd_ms"] = _bench(_fwd_bwd(ref, inputs, grad))
            row["strict_fwd_bwd_ms"] = _bench(_fwd_bwd(strict, inputs, grad))
            row["fwd_speedup"] = row["ref_fwd_ms"] / row["strict_fwd_ms"]
            row["fwd_bwd_speedup"] = row["ref_fwd_bwd_ms"] / row["strict_fwd_bwd_ms"]
            results.append(row)
            print(json.dumps(row), flush=True)
        torch.cuda.empty_cache()
    meta = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "python": platform.python_version(),
    }
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"meta": meta, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
