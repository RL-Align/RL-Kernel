# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 39 gate: CUDA Graph capture of strict Vidu S3 blocks and streaming steps.

usage: python benchmarks/vidu_s3/cuda_graph_gate.py --out row39.json [--quick]

A CUDA Graph of a strict block, and of every evaluation of a streaming rollout, must
give bytes identical to the eager launch across chunks, window boundaries (eviction
changes the stored sequence lengths, so a new graph) and repeated replays. The strict
numerics are untouched: the graph records the same eager function on preallocated
buffers (``rl_engine/models/vidu_s3/cuda_graph.py``).

Sections (``pass`` is the conjunction of every gated check):

* ``capturable``: which strict operators and which host-side pieces capture, probed one
  by one (capture, replay, bytes vs eager). Pieces that cannot capture by construction
  are listed with the reason (informational) and are kept outside the graph.
* ``block``: Mini ``mini_avatar_conditions`` + ``mini_avatar_block`` and Pro
  ``pro_avatar_block`` (dense and MoE layers, caption/reference computed and cached) on
  the strict FA4 joint attention: eager vs first capture replay vs five repeated replays
  vs replays on fresh input values vs a second history length (a second graph).
* ``streaming``: full rollouts (eviction, prompt and reference changes, reference
  cache off) eager vs graph pass 1 (captures) vs graph pass 2 (pure replays), every
  ledger entry of every chunk, step and layer; plus the committed KV, evicted chunks and
  final latent.
* ``timing``: eager vs replay per evaluation and per rollout, capture cost, at tiny and
  at released-like Mini geometry.

Arch notes: bytes are compared within one GPU architecture only (an SM90 report is
compared against SM90, never against SM100).
"""

from __future__ import annotations

import os
import pathlib
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import time  # noqa: E402
import traceback  # noqa: E402
from collections.abc import Callable  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from benchmarks.vidu_s3._gate import Gate, parse_args  # noqa: E402
from rl_engine.models.vidu_s3 import streaming as S  # noqa: E402
from rl_engine.models.vidu_s3.config import preset  # noqa: E402
from rl_engine.models.vidu_s3.cuda_graph import GraphCache, probe_capture, trees_equal  # noqa: E402
from rl_engine.models.vidu_s3.joint_attention import JointAttention, readback  # noqa: E402
from rl_engine.reference.vidu_s3 import ops  # noqa: E402
from rl_engine.reference.vidu_s3.block import (  # noqa: E402
    Kernels,
    avatar_positions,
    mini_avatar_block,
    mini_avatar_conditions,
    pro_avatar_block,
)
from rl_engine.validation.models.vidu_s3_trajectory import (  # noqa: E402
    Ledger,
    gate_report,
    tensor_digest,
)

BF = torch.bfloat16
DEV = "cuda"
STEP = 2


def rnd(*shape: int, seed: int, scale: float = 0.5, dtype=BF) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(*shape, generator=g) * scale).to(dtype).to(DEV)


# ----------------------------------------------------------------------------- strict kernels


def strict_moe_for(cfg, gate: Gate) -> Callable | None:
    """The strict MoE FFN as a ``Kernels.moe`` hook, or None when it cannot run at ``cfg``."""
    from rl_engine.models.vidu_s3.moe import MoEWeights, moe_strict

    def hook(x: torch.Tensor, w) -> torch.Tensor:
        out, _ = moe_strict(x, MoEWeights.from_block(dict(w), top_k=cfg.top_k))
        return out

    return hook


def pro_config(layers: int):
    """Tiny Pro geometry with a router the strict kernels accept (E = 32, top 8)."""
    from dataclasses import replace

    return replace(S.tiny_config("avatar-pro", layers), num_experts=32, top_k=8)


def strict_kernels(cfg, *, moe: bool = False, gate: Gate | None = None) -> Kernels:
    ja = JointAttention.for_numerics(cfg.numerics, backend="fa4")
    return Kernels(
        joint_attention=ja,
        moe=strict_moe_for(cfg, gate) if moe and cfg.is_moe else None,  # type: ignore[arg-type]
    )


# ----------------------------------------------------------------------------- probes


def probe_section(gate: Gate) -> None:
    """Capture every strict operator on its own; list what cannot be captured and why."""
    from rl_engine.backends.cuda.vidu_s3 import dense_mlp as dm
    from rl_engine.backends.cuda.vidu_s3 import flow_step as fs
    from rl_engine.backends.cuda.vidu_s3 import qk_norm_rope as qnr
    from rl_engine.backends.cuda.vidu_s3 import rope_tables as rt
    from rl_engine.backends.cuda.vidu_s3 import sandwich_norm as sn
    from rl_engine.models.vidu_s3.moe import MoEWeights, moe_strict
    from rl_engine.reference.vidu_s3.rope import video_rotary

    results: dict[str, dict[str, Any]] = {}

    def probe(name: str, fn: Callable, args: Any, *, expect: bool = True) -> None:
        try:
            r = probe_capture(fn, args)
        except Exception as exc:  # noqa: BLE001
            torch.cuda.synchronize()
            r = {
                "capturable": False,
                "bitwise": None,
                "error": f"{type(exc).__name__}: {exc}"[:300],
            }
        results[name] = r
        ok = r["capturable"] and r["bitwise"] is True
        gate.flag(
            f"capturable.{name}",
            ok == expect,
            kind="probe",
            gated=expect,
            expect_capturable=expect,
            **r,
        )

    cfg = S.tiny_config("avatar-mini", 2)
    h, heads, d = cfg.hidden_size, cfg.num_attention_heads, cfg.head_dim
    x = rnd(18, h, seed=1)
    table = rnd(4, 4, h, seed=2, scale=0.1)
    ph = video_rotary(((3, 2, 3),), 4, d, DEV, mode=cfg.numerics.rope_mode)

    # --- arithmetic every block is built from (eager torch ops: cuBLAS, ATen)
    w = rnd(3 * h, h, seed=3)
    probe("torch.linear_bf16", lambda a: torch.nn.functional.linear(a[0], a[1]), (x, w))
    probe(
        "torch.rms_norm_fp32_weight",
        lambda a: ops.rms_norm(a[0], a[1], weight_in_fp32=True),
        (x, rnd(h, seed=4)),
    )
    probe(
        "reference.apply_rotary",
        lambda a: __import__("rl_engine.reference.vidu_s3.rope", fromlist=["x"]).apply_rotary(
            a, ph
        ),
        rnd(18, heads, d, seed=5),
    )
    probe(
        "reference.gelu_mlp",
        lambda a: ops.gelu_mlp(*a),
        (x, rnd(2 * h, h, seed=6), rnd(h, 2 * h, seed=7)),
    )
    probe(
        "reference.swiglu_mlp",
        lambda a: ops.swiglu_mlp(*a),
        (x, rnd(4 * h, h, seed=6), rnd(h, 2 * h, seed=7)),
    )

    # --- strict operators (rows 9, 15-17, 26)
    q = rnd(18, heads, d, seed=8)
    wq = rnd(d, seed=9)
    probe(
        "strict.qk_norm_rope",
        lambda a: qnr.qk_norm_rope(a[0], a[1], ph, weight_in_fp32=True),
        (q, wq),
    )
    probe(
        "strict.sandwich_modulate_int_index",
        lambda a: sn.modulate(a[0], a[1], 1, 0, order="mini"),
        (x, table),
    )
    idx = torch.randint(0, 4, (18,), device=DEV)
    probe(
        "strict.sandwich_gated_residual_tensor_index_nocheck",
        lambda a: sn.gated_residual(a[0], a[1], a[2], idx, 1, order="pro", check_range=False),
        (x, rnd(18, h, seed=10), table),
    )
    probe(
        "strict.sandwich_gated_residual_int_index",
        lambda a: sn.gated_residual(a[0], a[1], a[2], 2, 1, order="pro"),
        (x, rnd(18, h, seed=10), table),
    )
    probe(
        "strict.dense_mlp_gelu_tc",
        lambda a: dm.gelu_mlp(*a),
        (x, rnd(2 * h, h, seed=6), rnd(h, 2 * h, seed=7)),
    )
    probe(
        "strict.dense_mlp_swiglu_tc",
        lambda a: dm.swiglu_mlp(*a),
        (x, rnd(4 * h, h, seed=6), rnd(h, 2 * h, seed=7)),
    )
    lat = rnd(18, 48, seed=11, dtype=torch.float32)
    vel = rnd(18, 48, seed=12)
    probe(
        "strict.euler_step_mini",
        lambda a: fs.euler_step_mini(a[0], a[1], 0.953125, 0.75),
        (lat, vel),
    )
    probe(
        "strict.euler_step_pro",
        lambda a: fs.euler_step_pro(a[0], a[1], 0.953125, 0.75),
        (lat, vel.float()),
    )
    ja = JointAttention.for_numerics(cfg.numerics, backend="fa4")
    kq = rnd(18, heads, d, seed=13)
    kk, kv = rnd(40, heads, d, seed=14), rnd(40, heads, d, seed=15)
    probe(
        "strict.fa4_joint_attention",
        lambda a: ja(a[0], [("hist_video", a[1], a[2]), ("video", a[1][:18], a[2][:18])]),
        (kq, kk, kv),
    )
    probe(
        "strict.rope_tables_on_device_builder",
        lambda a: rt.video_rotary(((3, 2, 3),), 4, d, DEV, mode=cfg.numerics.rope_mode),
        (x,),
    )

    # --- strict MoE (rows 18-20) at tiny and released geometry
    for tag, hid, e, k, f, t in (
        ("tiny", 256, 32, 8, 64, 18),
        ("released", 4096, 256, 8, 1920, 180),
    ):
        g = torch.Generator(device="cpu").manual_seed(31)

        def r(*shape, s=1.0, dt=BF):
            return (torch.randn(*shape, generator=g) * s).to(dt).to(DEV)

        mw = MoEWeights(
            proj=r(hid, hid, s=hid**-0.5),
            gate=r(e, hid, s=hid**-0.5),
            expert_bias=r(e, s=0.01, dt=torch.float32),
            fc1=r(e, hid, f, s=hid**-0.5),
            fc2=r(e, f, hid, s=f**-0.5),
            top_k=k,
        )
        probe(
            f"strict.moe_strict_{tag}",
            lambda a, mw=mw: moe_strict(a[0], mw)[0],
            (r(t, hid, s=0.5),),
        )
        del mw
        torch.cuda.empty_cache()

    # --- pieces that cannot be captured (informational); each stays outside the graph
    pos_kw = dict(
        frames=3,
        grid=(2, 3),
        past_frames=4,
        past_audio=7,
        audio_tokens=5,
        reference_grids=((1, 2, 3),),
    )
    probe(
        "host.avatar_positions_builder",
        lambda a: avatar_positions(cfg, device=DEV, **pos_kw),  # type: ignore[arg-type]
        (x,),
        expect=False,
    )
    probe(
        "host.ledger_digest_readback",
        lambda a: tensor_digest(a[0]) and a[0] + 1,
        (x,),
        expect=False,
    )
    gold_moe = S.tiny_config("avatar-pro", 2)
    gw = rnd(1, gold_moe.hidden_size, seed=16)
    del gw
    xe = rnd(18, 256, seed=17)
    gen = torch.Generator(device="cpu").manual_seed(5)
    ws = [
        (torch.randn(*s, generator=gen) * 0.05).to(BF).to(DEV)
        for s in ((256, 256), (8, 256), (8, 256, 64), (8, 64, 256))
    ]
    bias = torch.zeros(8, device=DEV)
    probe(
        "host.golden_ops_moe",
        lambda a: ops.moe(a[0], ws[0], ws[1], bias, ws[2], ws[3], 2)[0],
        (xe,),
        expect=False,
    )
    gate.note(
        "outside the graph by construction: CPU noise generator (host RNG state), ledger digests "
        "(.cpu()), position/phase table builders (pageable H2D), condition-cache bookkeeping, "
        "Euler step and noise add (cheap eager ops between evaluations)"
    )
    gate.report_extra = {"capturable": results}  # type: ignore[attr-defined]


# ----------------------------------------------------------------------------- block cases


def graph_vs_eager(
    gate: Gate, name: str, fn: Callable, arg_sets: list[Any], *, repeats: int = 5
) -> dict[str, Any]:
    """Eager vs capture-replay vs repeated replays vs fresh values for one key (one graph)."""
    cache = GraphCache()
    with torch.no_grad():
        eager = [fn(a) for a in arg_sets]
    try:
        first = cache.run(name, fn, arg_sets[0])
    except Exception as exc:  # noqa: BLE001
        torch.cuda.synchronize()
        gate.flag(f"{name}.capture", False, error=f"{type(exc).__name__}: {exc}"[:300])
        return {"captured": False}
    gate.flag(f"{name}.capture_replay_eq_eager", trees_equal(first, eager[0]))
    ok_rep = all(trees_equal(cache.run(name, fn, arg_sets[0]), eager[0]) for _ in range(repeats))
    gate.flag(f"{name}.{repeats}_repeated_replays_eq_eager", ok_rep)
    ok_fresh = True
    for _ in range(2):
        for a, e in zip(arg_sets[1:], eager[1:]):
            ok_fresh &= trees_equal(cache.run(name, fn, a), e)
    gate.flag(f"{name}.fresh_values_eq_eager", ok_fresh, sets=len(arg_sets) - 1)
    gate.flag(f"{name}.one_graph", cache.captures == 1, captures=cache.captures)
    return {"captured": True, "cache": cache, "eager": eager}


def mini_block_cases(gate: Gate, kernels: Kernels, cfg, fx) -> None:
    w, tables = fx.blocks[0], fx.tables[0]
    heads, d, h = cfg.num_attention_heads, cfg.head_dim, cfg.hidden_size
    refs_grids = ((1, 2, 3), (1, 1, 2))
    # two history lengths: before and after a window boundary changes the stored lengths
    for tag, past_frames, past_audio in (("hist4f", 4, 7), ("hist10f", 10, 19)):
        tokens, a_tok = 3 * 6, 5
        pos = avatar_positions(
            cfg,
            frames=3,
            grid=(2, 3),
            past_frames=past_frames,
            past_audio=past_audio,
            audio_tokens=a_tok,
            reference_grids=refs_grids,
            device=DEV,
        )
        n_refs = sum(g[0] * g[1] * g[2] for g in refs_grids)

        def sets(n: int, tag=tag, past_frames=past_frames, past_audio=past_audio):
            out = []
            for i in range(n):
                s = 100 * i + past_frames
                cap, aud, rf = (
                    rnd(5, h, seed=s + 1),
                    rnd(a_tok, h, seed=s + 2),
                    rnd(n_refs, h, seed=s + 3),
                )
                ahist = [
                    (rnd(past_audio, heads, d, seed=s + 4), rnd(past_audio, heads, d, seed=s + 5))
                ]
                vhist = [
                    (
                        rnd(past_frames * 6, heads, d, seed=s + 6),
                        rnd(past_frames * 6, heads, d, seed=s + 7),
                    )
                ]
                out.append((rnd(tokens, h, seed=s + 8), cap, aud, rf, ahist, vhist))
            return out

        def conds(a, pos=pos):
            _, cap, aud, rf, ahist, _ = a
            return mini_avatar_conditions(
                cfg, w, 0, tables, cap, aud, rf, ahist, pos, kernels=kernels
            )

        def block(a, pos=pos):
            video, cap, aud, rf, ahist, vhist = a
            c = mini_avatar_conditions(cfg, w, 0, tables, cap, aud, rf, ahist, pos, kernels=kernels)
            return mini_avatar_block(
                cfg, w, tables, video, STEP, c.conditions, vhist, pos, kernels=kernels
            )

        graph_vs_eager(gate, f"block.mini.conditions.{tag}", conds, sets(3))
        graph_vs_eager(gate, f"block.mini.block_with_conditions.{tag}", block, sets(3))


def pro_block_cases(gate: Gate, kernels: Kernels, cfg, fx, layer: int, label: str) -> None:
    w, tables = fx.blocks[layer], fx.tables[layer]
    heads, d, h = cfg.num_attention_heads, cfg.head_dim, cfg.hidden_size
    refs_grids = ((1, 2, 3), (1, 1, 2))
    n_refs = sum(g[0] * g[1] * g[2] for g in refs_grids)
    for tag, past_frames, past_audio in (("hist4f", 4, 7), ("hist10f", 10, 19)):
        pos = avatar_positions(
            cfg,
            frames=3,
            grid=(2, 3),
            past_frames=past_frames,
            past_audio=past_audio,
            audio_tokens=5,
            reference_grids=refs_grids,
            device=DEV,
        )

        def sets(n: int, past_frames=past_frames, past_audio=past_audio):
            out = []
            for i in range(n):
                s = 100 * i + past_frames
                hist = [
                    (
                        rnd(past_frames * 6, heads, d, seed=s + 1),
                        rnd(past_frames * 6, heads, d, seed=s + 2),
                        rnd(past_audio, heads, d, seed=s + 3),
                        rnd(past_audio, heads, d, seed=s + 4),
                    )
                ]
                out.append(
                    (
                        rnd(18, h, seed=s + 5),
                        rnd(5, h, seed=s + 6),
                        rnd(n_refs, h, seed=s + 7),
                        rnd(6, h, seed=s + 8),
                        hist,
                    )
                )
            return out

        def block(a, pos=pos, layer=layer):
            video, audio, refs, caption, hist = a
            return pro_avatar_block(
                cfg, w, layer, tables, video, audio, refs, caption, STEP, pos, hist, kernels=kernels
            )

        graph_vs_eager(gate, f"block.pro.{label}.caption_refs_computed.{tag}", block, sets(3))

        # cached caption / reference KV (later chunks of a prompt): same block, new inputs
        pos_c = avatar_positions(
            cfg,
            frames=3,
            grid=(2, 3),
            past_frames=past_frames,
            past_audio=past_audio,
            audio_tokens=5,
            reference_grids=(),
            device=DEV,
        )

        def cached_sets(n: int, past_frames=past_frames, past_audio=past_audio):
            out = []
            for a in sets(n, past_frames, past_audio):
                video, audio, _, _, hist = a
                s = 7 + len(out)
                out.append(
                    (
                        video,
                        audio,
                        video[:0],
                        None,
                        hist,
                        (rnd(6, heads, d, seed=s + 1), rnd(6, heads, d, seed=s + 2)),
                        (rnd(n_refs, heads, d, seed=s + 3), rnd(n_refs, heads, d, seed=s + 4)),
                    )
                )
            return out

        def cached_block(a, pos=pos_c, layer=layer):
            video, audio, refs, caption, hist, ckv, rkv = a
            return pro_avatar_block(
                cfg,
                w,
                layer,
                tables,
                video,
                audio,
                refs,
                caption,
                STEP,
                pos,
                hist,
                caption_kv=ckv,
                reference_kv=rkv,
                kernels=kernels,
            )

        graph_vs_eager(
            gate, f"block.pro.{label}.caption_refs_cached.{tag}", cached_block, cached_sets(3)
        )


# ----------------------------------------------------------------------------- streaming


def sessions_for(fx: S.AvatarFixture, quick: bool, grid=(2, 3)) -> dict[str, S.AvatarInputs]:
    from dataclasses import replace

    out = {
        "evict+prompt4+refs7": S.random_inputs(
            fx.cfg,
            chunks=7 if quick else 9,
            grid=grid,
            seed=11,
            prompt_changes=(4,),
            reference_changes=() if quick else (7,),
            device=DEV,
        )
    }
    if not quick:
        out["no-ref-cache"] = replace(
            S.random_inputs(fx.cfg, chunks=4, grid=(3, 2), seed=12, device=DEV),
            cache_references=False,
        )
    return out


def sync_time(fn: Callable[[], Any], iters: int = 1) -> float:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000


def streaming_section(gate: Gate, quick: bool, timings: dict[str, Any]) -> None:
    fixtures: list[tuple[str, S.AvatarFixture, Kernels]] = []
    for variant in ("avatar-mini", "avatar-pro"):
        for layers in (2,) if quick else (2, 4):
            cfg = pro_config(layers) if variant == "avatar-pro" else S.tiny_config(variant, layers)
            fx = S.random_fixture(cfg, seed=layers, device=DEV)
            fixtures.append((f"{variant}-{layers}L", fx, strict_kernels(cfg, moe=True, gate=gate)))
    for name, fx, kernels in fixtures:
        for sname, inputs in sessions_for(fx, quick).items():
            tag = f"stream.{name}.{sname}"
            try:
                with torch.no_grad():
                    eager = S.rollout(fx, inputs, kernels=kernels, label="eager")
                cache = GraphCache()
                g1 = S.rollout(fx, inputs, kernels=kernels, label="graph1", graphs=cache)
                captured = cache.captures
                g2 = S.rollout(fx, inputs, kernels=kernels, label="graph2", graphs=cache)
                g3 = S.rollout(fx, inputs, kernels=kernels, label="graph3", graphs=cache)
            except Exception as exc:  # noqa: BLE001
                torch.cuda.synchronize()
                traceback.print_exc()
                gate.flag(tag, False, error=f"{type(exc).__name__}: {exc}"[:300])
                continue
            for lbl, g in (("capture_pass", g1), ("replay_pass", g2), ("replay_pass_again", g3)):
                rep = gate_report(eager.ledger, g.ledger)
                same = (
                    torch.equal(eager.latents[-1], g.latents[-1])
                    and eager.evicted == g.evicted
                    and [t.commit_step for t in eager.trace] == [t.commit_step for t in g.trace]
                )
                gate.flag(
                    f"{tag}.{lbl}",
                    rep["pass"] and same,
                    entries=rep["compared_entries"],
                    first_drift=rep["first_drift"],
                    evicted=eager.evicted,
                )
            gate.flag(
                f"{tag}.graphs_reused",
                cache.captures == captured and cache.replays > cache.captures,
                graphs=cache.captures,
                evaluations_per_pass=cache.replays // 3,
            )
            gate.digests[tag] = tensor_digest(eager.latents[-1])
            if sname.startswith("evict") and not quick:
                e_ms = sync_time(
                    lambda: S.rollout(fx, inputs, kernels=kernels, record_layers=False), 3
                )
                g_ms = sync_time(
                    lambda: S.rollout(
                        fx, inputs, kernels=kernels, record_layers=False, graphs=cache
                    ),
                    3,
                )
                timings[tag] = {"eager_ms": e_ms, "graph_replay_ms": g_ms, "graphs": cache.captures}
                gate.note(f"{tag}: rollout eager {e_ms:.1f} ms, graph replay {g_ms:.1f} ms")


def pool_arm_section(gate: Gate) -> None:
    """Same Mini rollout with one pool per graph (isolates pool sharing from the replay itself)."""
    cfg = S.tiny_config("avatar-mini", 2)
    fx = S.random_fixture(cfg, seed=2, device=DEV)
    kernels = strict_kernels(cfg)
    inputs = S.random_inputs(cfg, chunks=7, grid=(2, 3), seed=11, prompt_changes=(4,), device=DEV)
    with torch.no_grad():
        eager = S.rollout(fx, inputs, kernels=kernels, label="eager")
    for shared in (False, True):
        cache = GraphCache(shared_pool=shared)
        passes = [
            S.rollout(fx, inputs, kernels=kernels, label=f"p{i}", graphs=cache) for i in range(3)
        ]
        for i, g in enumerate(passes):
            rep = gate_report(eager.ledger, g.ledger)
            gate.flag(
                f"pool_arm.shared={shared}.pass{i}",
                rep["pass"],
                first_drift=rep["first_drift"],
                gated=False,
            )


def released_geometry_section(gate: Gate, timings: dict[str, Any]) -> None:
    """Released-like Mini geometry (hidden, heads, FFN of the checkpoint), 2 layers."""
    cfg = preset("avatar-mini").with_layers(2)
    fx = S.random_fixture(cfg, seed=2, device=DEV)
    kernels = strict_kernels(cfg)
    inputs = S.random_inputs(
        cfg,
        chunks=6,
        grid=(6, 10),
        seed=21,
        head_audio=8,
        body_audio=24,
        caption_tokens=64,
        device=DEV,
    )
    tag = "stream.released-mini-2L.grid6x10"
    with torch.no_grad():
        eager = S.rollout(fx, inputs, kernels=kernels, label="eager")
    cache = GraphCache()
    t0 = time.perf_counter()
    g1 = S.rollout(fx, inputs, kernels=kernels, label="graph1", graphs=cache)
    torch.cuda.synchronize()
    first_pass_ms = (time.perf_counter() - t0) * 1000
    g2 = S.rollout(fx, inputs, kernels=kernels, label="graph2", graphs=cache)
    evals = cache.replays // 2  # per rollout: only the two above have used the cache
    for lbl, g in (("capture_pass", g1), ("replay_pass", g2)):
        rep = gate_report(eager.ledger, g.ledger)
        gate.flag(
            f"{tag}.{lbl}",
            rep["pass"],
            entries=rep["compared_entries"],
            first_drift=rep["first_drift"],
        )
    e_ms = sync_time(lambda: S.rollout(fx, inputs, kernels=kernels, record_layers=False), 3)
    g_ms = sync_time(
        lambda: S.rollout(fx, inputs, kernels=kernels, record_layers=False, graphs=cache), 3
    )
    timings[tag] = {
        "eager_ms": e_ms,
        "graph_replay_ms": g_ms,
        "speedup": e_ms / g_ms,
        "capture_pass_ms": first_pass_ms,
        "graphs": cache.captures,
        "evaluations": evals,
    }
    gate.note(
        f"{tag}: rollout eager {e_ms:.1f} ms vs replay {g_ms:.1f} ms ({e_ms / g_ms:.2f}x); "
        f"capture pass {first_pass_ms:.0f} ms for {cache.captures} graphs"
    )
    # one evaluation, steady state: eager vs replay
    s = S._Session(fx, inputs, kernels, Ledger("t"), record_layers=False, graphs=cache)
    with torch.no_grad():
        s.run_head()
        s.mini_prepare(1)
        vid = torch.randn(3 * 60, 48, device=DEV).to(BF)
        s.mini_forward(vid, 1, STEP)  # capture
        eager_s = S._Session(fx, inputs, kernels, Ledger("t"), record_layers=False)
        eager_s.run_head()
        eager_s.mini_prepare(1)
        e1 = sync_time(lambda: eager_s.mini_forward(vid, 1, STEP), 20)
        g1_ = sync_time(lambda: s.mini_forward(vid, 1, STEP), 20)
    timings[tag + ".one_evaluation"] = {"eager_ms": e1, "graph_replay_ms": g1_}
    gate.note(f"{tag}: one evaluation eager {e1:.2f} ms vs replay {g1_:.2f} ms")


# ----------------------------------------------------------------------------- main


def main() -> int:
    a = parse_args(__doc__)
    gate = Gate("vidu_s3.row39_cuda_graph_invariance")
    timings: dict[str, Any] = {}
    gate.report_extra = {}  # type: ignore[attr-defined]
    info = readback()
    gate.note(f"strict FA4: {info}")
    with S.deterministic_algorithms():
        mini_cfg = S.tiny_config("avatar-mini", 2)
        mini_fx = S.random_fixture(mini_cfg, seed=2, device=DEV)
        pro_cfg = pro_config(2)
        pro_fx = S.random_fixture(pro_cfg, seed=2, device=DEV)
        for name, fn in (
            (
                "block.mini",
                lambda: mini_block_cases(gate, strict_kernels(mini_cfg), mini_cfg, mini_fx),
            ),
            (
                "block.pro_dense",
                lambda: pro_block_cases(gate, strict_kernels(pro_cfg), pro_cfg, pro_fx, 0, "dense"),
            ),
            (
                "block.pro_moe",
                lambda: pro_block_cases(
                    gate, strict_kernels(pro_cfg, moe=True, gate=gate), pro_cfg, pro_fx, 1, "moe"
                ),
            ),
            ("pool_arm", lambda: pool_arm_section(gate)),
            ("streaming", lambda: streaming_section(gate, a.quick, timings)),
            (
                "released_geometry",
                lambda: None if a.quick else released_geometry_section(gate, timings),
            ),
            ("capturable", lambda: probe_section(gate)),
        ):
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                torch.cuda.synchronize()
                traceback.print_exc()
                gate.flag(f"section.{name}", False, error=f"{type(exc).__name__}: {exc}"[:300])
    report = gate.report()
    report["capturable"] = getattr(gate, "report_extra", {}).get("capturable", {})
    report["timing"] = timings
    report["strict"] = info
    import json

    if a.out:
        pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(f"{gate.name}: gated {report['gated_pass']}/{report['gated']} pass={report['pass']}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
