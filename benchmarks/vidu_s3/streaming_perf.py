# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Per-chunk latency of the Vidu S3 Avatar streaming path, by kernel set and operator.

usage: python benchmarks/vidu_s3/streaming_perf.py --out perf.json [--upstream DIR]
           [--variants avatar-mini avatar-pro] [--arms native strict ...] [--grid 30 52]

Released block geometry (hidden 4096, 32 heads, 256 experts for Pro) with synthetic
weights, two blocks: Mini 0-1, Pro 0 (dense FFN) and 1 (MoE). The session runs until the
KV window is full; the body chunks after that are timed with the digest ledger off.

Arms:

* ``native``: cuBLAS linears, FA4 on its default schedule and, with ``--upstream`` (a local
  clone of the released code), the released RoPE and BF16 MoE. The norm is the eager
  reference, the same tensor ops as the released module. Without the clone the strict
  RoPE and MoE stand in, and the report says so. It is not batch-invariant.
* ``native_tuned``: the fastest BF16 set that is not strict: cuBLAS linears, the released
  MoE, and the strict attention and Q/K kernels, which outrun their native counterparts.
  Its gap to ``strict`` is the price of the fixed-order GEMMs, less the history reuse.
* ``golden``: the eager reference.
* ``attention_only``: golden with the strict FA4 attention (the row 14 strict arm).
* ``strict_tc``: every strict kernel, dense MLPs on the ``det_gemm`` tiles.
* ``strict_rebuild``: every strict kernel, history and phase tables rebuilt per evaluation.
* ``strict``: every strict kernel, history and phase tables built once per chunk.

Only ``strict`` reuses them; the released code, too, rebuilds the history per evaluation.

Two numbers per arm: ``chunk_ms`` (wall time of one body chunk between two device syncs)
and ``operators`` (CUDA-event time per operator in a second pass; its events add overhead,
so the sum is not ``chunk_ms``). ``replay_ms`` is one chunk with grad plus its backward.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import pathlib
import statistics
import sys
import time
from functools import partial

_HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE.parents[1]), str(_HERE)]

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from rl_engine.models.vidu_s3 import streaming as S  # noqa: E402
from rl_engine.models.vidu_s3.config import preset  # noqa: E402
from rl_engine.models.vidu_s3.joint_attention import (  # noqa: E402
    SCALE,
    JointAttention,
    concat_segments,
    fa4_core,
)
from rl_engine.models.vidu_s3.strict_kernels import strict_kernels  # noqa: E402
from rl_engine.reference.vidu_s3 import block as B  # noqa: E402
from rl_engine.reference.vidu_s3 import ops  # noqa: E402

DEV = "cuda"
BF = torch.bfloat16
ARMS = (
    "native",
    "native_tuned",
    "golden",
    "attention_only",
    "strict_tc",
    "strict_rebuild",
    "strict",
)


class NullLedger(S.Ledger):
    """Records nothing: digests copy every tensor to the host."""

    def record(self, *a, **k) -> None: ...

    def record_noise(self, *a, **k) -> None: ...


def fixture(variant: str) -> S.AvatarFixture:
    """Two released-size blocks with synthetic weights drawn on the device."""
    cfg = preset(variant)
    g = torch.Generator(device=DEV).manual_seed(0)
    blocks = []
    for layer in (0, 1):
        w = {}
        for name, (shape, dtype) in B.block_weight_shapes(cfg, layer).items():
            t = torch.randn(shape, generator=g, device=DEV, dtype=dtype)
            if name.endswith("layernorm.weight"):
                t = t.mul_(0.02).add_(1)
            elif name.endswith("expert_bias"):
                t = t.mul_(0.01)
            elif "adamod" in name:
                t = t.mul_(0.02)
            else:
                t = t.mul_((shape[1] if "experts" in name else shape[-1]) ** -0.5)
            w[name] = t
        blocks.append(w)
    globals_ = S.random_global_weights(cfg, seed=0, device=DEV)
    return S.build_fixture(cfg, blocks, globals_, layer_ids=(0, 1), device=DEV)


def explicit(k: B.Kernels, cfg) -> B.Kernels:
    """The same set with every hook filled, so each one can be timed."""

    def eager_norm(c, x, weight):
        fp32 = c.numerics.rmsnorm_weight_in_fp32
        return ops.rms_norm(x, weight, eps=c.rms_norm_eps, weight_in_fp32=fp32)

    def qk(c, x, weight, phases, identity):
        x = x if weight is None else norm(c, x, weight)
        x = k.rotary(x, phases)
        return x if identity is None else x + identity

    def attend(q, segments):
        return k.attention(q, *concat_segments(segments))

    linear, norm = k.linear or F.linear, k.norm or eager_norm

    def embed(c, x, weight, bias, norm_weight):
        return norm(c, linear(x, weight, bias), norm_weight)

    def head(c, x, table, step, weight, bias):
        return linear(norm(c, x, None) * table[step], weight, bias)

    return dataclasses.replace(
        k,
        joint_attention=k.joint_attention or attend,
        linear=linear,
        norm=norm,
        qk_norm_rope=k.qk_norm_rope or qk,
        gelu_mlp=k.gelu_mlp or ops.gelu_mlp,
        swiglu_mlp=k.swiglu_mlp or ops.swiglu_mlp,
        moe=k.moe or ops.moe,
        positions=k.positions or B.avatar_positions,
        embed=k.embed or embed,
        velocity_head=k.velocity_head or head,
    )


def native_attention(q, segments):
    k, v = concat_segments(segments)
    core = fa4_core()
    return core.forward_bshd_with_lse(
        q[None].contiguous(), k[None].contiguous(), v[None].contiguous(), causal=False, scale=SCALE
    ).out[0]


def native_kernels(cfg, released) -> B.Kernels:
    strict = strict_kernels(cfg)
    if released is None:
        return B.Kernels(
            joint_attention=native_attention,
            qk_norm_rope=strict.qk_norm_rope,
            moe=strict.moe,
            positions=strict.positions,
        )
    triton_ops = sys.modules["vs3_released.triton_ops.moe"]

    def moe(x, proj, gate, expert_bias, fc1, fc2, top_k):
        logits = F.linear(F.gelu(F.linear(x, proj)).float(), gate.float())
        scores = logits.sigmoid()
        ids = (scores + expert_bias).topk(top_k, dim=-1).indices
        weights = scores.gather(-1, ids)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        routing = triton_ops.dispatch(ids, gate.shape[0])
        h = F.gelu(triton_ops.grouped_bf16_linear(x, fc1, routing, gather=True))
        y = triton_ops.grouped_bf16_linear(h, fc2, routing)
        return triton_ops.combine(y, weights, routing), ops.Routing(weights, ids, logits)

    return B.Kernels(
        joint_attention=native_attention,
        rotary=released.rope.apply_rotary,
        moe=moe,
        positions=strict.positions,
    )


def kernels_for(arm: str, cfg, released, *, replay: bool = False) -> B.Kernels:
    if arm.startswith("native"):
        native = native_kernels(cfg, released)
        if arm == "native":
            return native
        tuned = strict_kernels(cfg)
        return dataclasses.replace(
            native, joint_attention=tuned.joint_attention, qk_norm_rope=tuned.qk_norm_rope
        )
    if arm == "golden":
        attention = JointAttention.for_numerics(cfg.numerics, backend="golden", self_replay=replay)
        return B.Kernels(joint_attention=attention)
    strict = strict_kernels(cfg, replay=replay)
    if arm == "attention_only":
        return B.Kernels(joint_attention=strict.joint_attention)
    if arm == "strict_tc":
        from rl_engine.backends.cuda.vidu_s3 import dense_mlp as dm

        return dataclasses.replace(
            strict,
            gelu_mlp=partial(dm.gelu_mlp, gemm="tc"),
            swiglu_mlp=partial(dm.swiglu_mlp, gemm="tc"),
        )
    return strict


class OperatorTimer:
    """CUDA-event time per hook, exclusive of nested hooks."""

    HOOKS = (
        "joint_attention",
        "linear",
        "norm",
        "qk_norm_rope",
        "gelu_mlp",
        "swiglu_mlp",
        "moe",
        "positions",
        "embed",
        "velocity_head",
    )

    def __init__(self) -> None:
        self.events: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
        self.depth = 0

    def wrap(self, k: B.Kernels) -> B.Kernels:
        def timed(name, fn):
            def call(*args, **kwargs):
                if self.depth:  # part of the hook that called it
                    return fn(*args, **kwargs)
                self.depth += 1
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                try:
                    return fn(*args, **kwargs)
                finally:
                    end.record()
                    self.depth -= 1
                    label = name
                    if name == "qk_norm_rope" and len(args[1]) >= self.history_rows:
                        label = "qk_norm_rope.history"
                    self.events.append((label, start, end))

            return call

        return dataclasses.replace(k, **{h: timed(h, getattr(k, h)) for h in self.HOOKS})

    history_rows = 1 << 62

    def summary(self, chunks: int) -> dict:
        torch.cuda.synchronize()
        times: dict[str, list[float]] = collections.defaultdict(list)
        for name, start, end in self.events:
            times[name].append(start.elapsed_time(end))
        # Trimmed: the slowest tenth of the calls holds one-off host stalls.
        out = {}
        for name, ts in times.items():
            kept = sorted(ts)[: max(1, len(ts) - len(ts) // 10)]
            calls = len(ts) / chunks
            out[name] = {"ms": statistics.mean(kept) * calls, "calls": calls, "max_ms": max(ts)}
        return dict(sorted(out.items(), key=lambda kv: -kv[1]["ms"]))


def session(fx, inputs, kernels, arm: str, *, detach: bool = False) -> S._Session:
    return S._Session(
        fx,
        inputs,
        kernels,
        NullLedger("perf"),
        record_layers=False,
        detach_commits=detach,
        cache_history=arm == "strict",
    )


def run_arm(fx, inputs, arm: str, released, first: int, timed_chunks: int) -> dict:
    cfg = fx.cfg
    out: dict = {"arm": arm}
    kernels = explicit(kernels_for(arm, cfg, released), cfg)
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for timer in (None, OperatorTimer()):
            s = session(fx, inputs, kernels, arm)
            s.run_head()
            times = []
            for chunk in range(1, first + timed_chunks):
                if timer is not None and chunk == first:
                    timer.history_rows = s.cache.past_frames * inputs.grid[0] * inputs.grid[1]
                    s.kernels = timer.wrap(kernels)
                noise = s.draw_noise(chunk)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                s.evaluate_chunk(chunk, noise)
                torch.cuda.synchronize()
                if chunk >= first:
                    times.append((time.perf_counter() - t0) * 1e3)
            if timer is None:
                out["chunk_ms"] = statistics.median(times)
                out["chunk_ms_all"] = times
            else:
                out["operators"] = timer.summary(timed_chunks)
    out["history_frames"] = s.cache.past_frames
    out["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    return out


def run_replay(fx, inputs, arm: str, released, first: int, repeats: int = 3) -> dict:
    """One window chunk with grad and its backward (LoRA-free, base weights trainable)."""
    kernels = kernels_for(arm, fx.cfg, released, replay=True)
    tfx = fx.trainable()
    with torch.no_grad():
        ro = S.rollout(
            fx, dataclasses.replace(inputs, audio=inputs.audio[:first]), kernels=kernels, keep=False
        )
    times = []
    torch.cuda.reset_peak_memory_stats()
    for _ in range(repeats + 1):
        s = session(tfx, inputs, kernels, arm, detach=True)
        with torch.no_grad():
            for tr in ro.trace:
                s.recompute_prefix_chunk(tr)
        noise = s.draw_noise(first)
        velocities: list[torch.Tensor] = []
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        s.evaluate_chunk(first, noise, velocities)
        sum(v.float().sum() for v in velocities).backward()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
        for w in tfx.blocks:
            for t in w.values():
                t.grad = None
    return {
        "replay_ms": statistics.median(times[1:]),
        "replay_peak_gib": torch.cuda.max_memory_allocated() / 2**30,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--upstream", default=None)
    ap.add_argument("--variants", nargs="+", default=["avatar-mini", "avatar-pro"])
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    ap.add_argument("--grid", nargs=2, type=int, default=[30, 52])
    ap.add_argument("--chunks", type=int, default=5, help="timed chunks")
    ap.add_argument("--no-replay", action="store_true")
    a = ap.parse_args()
    released = None
    if a.upstream:
        from _rope_gate_common import import_released

        released = import_released(a.upstream)
    results = []
    for variant in a.variants:
        fx = fixture(variant)
        first = 1 + (fx.cfg.numerics.cache_frames - 1) // fx.cfg.numerics.chunk_frames
        inputs = S.random_inputs(
            fx.cfg,
            chunks=first + a.chunks,
            grid=tuple(a.grid),
            seed=1,
            audio_features=True,
            head_audio=8,
            body_audio=25,
            caption_tokens=77,
            device=DEV,
        )
        # Unrecorded pass: compiles every kernel and settles the clocks before the first arm.
        for arm in a.arms:
            if arm != "golden":
                run_arm(fx, inputs, arm, released, first, 1)
        for arm in a.arms:
            entry = {"variant": variant, **run_arm(fx, inputs, arm, released, first, a.chunks)}
            if not a.no_replay and not arm.startswith("native"):
                try:
                    entry.update(run_replay(fx, inputs, arm, released, first))
                except torch.cuda.OutOfMemoryError:
                    entry["replay_ms"] = None  # does not fit on this GPU
                torch.cuda.empty_cache()
            results.append(entry)
            shown = {n: round(v["ms"], 2) for n, v in entry["operators"].items()}
            print(
                variant,
                arm,
                f"chunk {entry['chunk_ms']:.1f} ms",
                f"replay {entry.get('replay_ms')}",
                shown,
                flush=True,
            )
        del fx, inputs
        torch.cuda.empty_cache()
    p = torch.cuda.get_device_properties(0)
    report = {
        "bench": "vidu_s3.streaming_perf",
        "device": p.name,
        "sm": f"{p.major}{p.minor}",
        "torch": torch.__version__,
        "grid": a.grid,
        "blocks": 2,
        "native_released_kernels": released is not None,
        "results": results,
    }
    path = pathlib.Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
