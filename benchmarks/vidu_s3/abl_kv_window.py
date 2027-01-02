# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 49 ablation ``abl_kv_window``: sink / window / re-rope choices of the KV cache.

usage: python benchmarks/vidu_s3/abl_kv_window.py --out row49.json [--quick] [--device cuda|cpu]

Everything is measured as drift from the *released settings*: Avatar sink 4 / cache 19 frames
(chunk 3, raw-K re-rope at compacted positions, sink-clean t=0 re-run), Editing sink 1 /
cache 7. Drift = relative L2 of the first-evaluation velocity (t = 1) and of the final
latent of every body chunk, free running (a drifted chunk feeds the next one's cache), same
per-frame noise and conditioning for every arm.

* ``sink_window_grid`` (Avatar Pro + Mini tiny fixtures, golden kernels): sink in {1, 4, 7}
  x cache in {10, 13, 19, 25} frames;
* ``kv_mode`` at the released geometry and at a short cache (4 / 10) where the window
  turns over early: ``released`` raw-K re-rope at compacted positions, ``cached_roped`` (K
  keeps the rotation of its commit time, stale once older chunks are evicted),
  ``absolute`` (re-rope at absolute stream positions, a gap opens after the first
  eviction);
* ``sink_clean``: the sink body chunk committed from its last Euler evaluation instead of
  the released t=0 re-run on the denoised latent;
* ``editing_probe``: Editing has no strict model in this repo, so its cache rules are probed
  at the attention level: one roped query over cache K/V built by the real
  ``BlockCausalKVCache`` (sink K stored roped, window K re-roped at ``sink..``) with the
  Editing Pro fused RoPE; sink in {1, 2, 3} x cache in {4, 7, 10, 13} and the same three
  ``kv_mode`` variants, drift of the attention output from sink 1 / cache 7.

Acceptance: deterministic output (repeat runs give one digest), not a bitwise gate.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from dataclasses import replace  # noqa: E402

import torch  # noqa: E402

from benchmarks.vidu_s3 import _ablation as A  # noqa: E402
from benchmarks.vidu_s3 import _ablation_stream as AS  # noqa: E402
from rl_engine.models.vidu_s3 import streaming as S  # noqa: E402
from rl_engine.models.vidu_s3.config import NUMERICS  # noqa: E402
from rl_engine.models.vidu_s3.kv_cache import BlockCausalKVCache  # noqa: E402
from rl_engine.reference.vidu_s3 import ops  # noqa: E402
from rl_engine.reference.vidu_s3.rope import apply_rotary, video_rotary  # noqa: E402

VARIANTS = ("avatar-pro", "avatar-mini")
SINKS = (1, 4, 7)
CACHES = (10, 13, 19, 25)
CHUNK = 3

NOT_CLAIMED = [
    "Avatar rows run 2-layer tiny fixtures with random weights and golden eager kernels: they "
    "show how much each cache choice moves the outputs, not what it does to released-model "
    "quality or to RL reward.",
    "Drift is free running and includes the legitimate effect of keeping less context; a smaller "
    "window drifting is not a defect, only the size of the departure from the released rule.",
    "cached_roped and absolute are what-if arms: the released runtimes re-rope at compacted "
    "positions. They are built by swapping the position tables of the history keys (norm and "
    "rotation are row-wise, so this equals storing roped K at commit time); no released "
    "runtime was run.",
    "Editing is probed at the attention level (random Q/K/V, real cache and RoPE code), not "
    "through an Editing model: there is no strict Editing forward in this repo.",
    "Absolute-position arms exceed the position range seen in training for long streams; "
    "whether that matters on the released weights is not measured here.",
]


# ----------------------------------------------------------------------------- Avatar arms


def _fixture(variant: str, **geom):
    cfg = AS.make_cfg(variant, 2, **geom)
    return cfg, S.random_fixture(cfg, seed=2, device=DEVICE)


DEVICE = "cpu"


def avatar_arms(variant: str, quick: bool) -> dict:
    n_chunks = 8 if quick else 12
    cfg0, fx0 = _fixture(variant)
    si = AS.make_inputs(cfg0, body_frames=CHUNK * n_chunks, chunk=CHUNK, seed=1, device=DEVICE)
    ref = AS.stream(fx0, si)
    out: dict = {"chunks": n_chunks, "released_evicted": ref.evicted}

    sinks, caches = ((1, 4), (10, 19)) if quick else (SINKS, CACHES)
    grid = {}
    for sink in sinks:
        for cache in caches:
            if cache <= sink or (cache - sink) % CHUNK or (sink - 1) % CHUNK:
                continue
            cfg, fx = _fixture(variant, sink=sink, cache=cache)
            res = AS.stream(fx, si)
            cmp = AS.compare_chunks(ref, res)
            cmp.pop("per_chunk")
            grid[f"sink={sink},cache={cache}"] = cmp
    out["sink_window_grid"] = grid

    modes = {}
    for sink, cache in ((4, 19), (4, 10)):
        cfg, fx = _fixture(variant, sink=sink, cache=cache)
        base = AS.stream(fx, si)  # same geometry, released rule: the arm's own reference
        for mode in ("cached_roped", "absolute"):
            res = AS.stream(fx, si, kv_mode=mode)
            vs_own = AS.compare_chunks(base, res)
            vs_rel = AS.compare_chunks(ref, res)
            modes[f"sink={sink},cache={cache},{mode}"] = {
                "vs_same_geometry_released_rule": vs_own,
                "vs_released_setting": {k: v for k, v in vs_rel.items() if k != "per_chunk"},
            }
    out["kv_mode"] = modes

    res = AS.stream(fx0, si, sink_clean=False)
    out["sink_clean_off"] = AS.compare_chunks(ref, res)
    return out


# ----------------------------------------------------------------------------- Editing probe


def editing_probe(quick: bool) -> dict:
    base = NUMERICS["editing-pro"]
    d, heads, gh, gw = 128, 2, 2, 3
    tokens = gh * gw
    frames_total = 10 if quick else 16
    g = torch.Generator().manual_seed(4)

    def rnd() -> torch.Tensor:
        return torch.randn(tokens, heads, d, generator=g).to(torch.bfloat16).to(DEVICE)

    raw_k = [rnd() for _ in range(frames_total)]
    vals = [rnd() for _ in range(frames_total)]
    qs = [rnd() for _ in range(frames_total)]

    def rot(x, phases):
        return apply_rotary(x, phases, fused=base.rope_fused)

    def phases(start: int, frames: int):
        return video_rotary(((frames, gh, gw),), start, d, DEVICE, mode=base.rope_mode)

    def run(sink: int, cache_frames: int, mode: str) -> list[torch.Tensor]:
        num = replace(base, sink_frames=sink, cache_frames=cache_frames)
        cache = BlockCausalKVCache(num, 1, "editing")
        starts: dict[int, int] = {}
        outs = []
        for f in range(frames_total):
            past = cache.past_frames
            qpos = f if mode == "absolute" else past
            q = rot(qs[f], phases(qpos, 1))
            cur_k = rot(raw_k[f], phases(qpos, 1))
            if past:
                if mode == "cached_roped":
                    keys = [e.layers[0][0] for e in cache.entries]
                    values = [e.layers[0][1] for e in cache.entries]
                elif mode == "absolute":
                    keys, values = [], []
                    for e in cache.entries:
                        k = e.layers[0][0]
                        if not e.roped:
                            k = rot(k, phases(e.chunk, 1))
                        keys.append(k)
                        values.append(e.layers[0][1])
                else:
                    window = max(0, past - sink)
                    keys, values = cache.editing_history(
                        0, rot, phases(sink, window) if window else None
                    )
                k_all = torch.cat([*keys, cur_k])
                v_all = torch.cat([*values, vals[f]])
            else:
                k_all, v_all = cur_k, vals[f]
            outs.append(ops.attention(q, k_all, v_all))
            # commit: sink chunks store roped K at their fixed position (released rule);
            # cached_roped stores every K roped at the position it has right now.
            starts[f] = past
            if f < sink or mode == "cached_roped":
                stored = rot(raw_k[f], phases(past if mode == "cached_roped" else f, 1))
            else:
                stored = raw_k[f]
            cache.commit([(stored, vals[f])], audio_tokens=0, commit_step=1)
        return outs

    ref = run(1, 7, "released")
    res: dict = {"frames": frames_total, "tokens_per_frame": tokens}
    grid = {}
    for sink in (1, 2, 3):
        for cache in (4, 7, 10, 13):
            if cache <= sink:
                continue
            grid[f"sink={sink},cache={cache}"] = _attn_drift(ref, run(sink, cache, "released"))
    res["sink_window_grid"] = grid
    modes = {}
    for sink, cache in ((1, 7), (1, 4)):
        own = run(sink, cache, "released")
        for mode in ("cached_roped", "absolute"):
            got = run(sink, cache, mode)
            modes[f"sink={sink},cache={cache},{mode}"] = {
                "vs_same_geometry_released_rule": _attn_drift(own, got),
                "vs_released_setting": _attn_drift(ref, got),
            }
    res["kv_mode"] = modes
    return res


def _attn_drift(ref: list[torch.Tensor], got: list[torch.Tensor]) -> dict:
    per = [A.rel_l2(a, b) for a, b in zip(got, ref)]
    bad = [i for i, v in enumerate(per) if v]
    return {
        "first_drift_frame": bad[0] if bad else None,
        "final_rel_l2": per[-1],
        "max_rel_l2": max(per),
        "mean_rel_l2": sum(per) / len(per),
    }


# ----------------------------------------------------------------------------- driver


def measure(args) -> dict:
    global DEVICE
    DEVICE = args.device
    res: dict = {
        "released": {
            "avatar": {"sink": 4, "cache": 19, "chunk": CHUNK},
            "editing": {"sink": 1, "cache": 7},
        }
    }
    res["avatar"] = {v: avatar_arms(v, args.quick) for v in VARIANTS}
    res["editing_probe"] = editing_probe(args.quick)
    return res


def tables(res: dict) -> str:
    lines = []
    for v, sec in res["avatar"].items():
        rows = [
            [
                k,
                d["first_drift_chunk"],
                d["final_latent_rel_l2"],
                d["mean_latent_rel_l2"],
                d["final_velocity_rel_l2"],
            ]
            for k, d in sec["sink_window_grid"].items()
        ]
        lines.append(
            f"\n### {v}: sink / cache vs 4/19\n"
            + A.md_table(
                [
                    "arm",
                    "first drift chunk",
                    "final latent relL2",
                    "mean latent relL2",
                    "final vel relL2",
                ],
                rows,
            )
        )
        rows = [
            [
                k,
                d["vs_same_geometry_released_rule"]["first_drift_chunk"],
                d["vs_same_geometry_released_rule"]["final_latent_rel_l2"],
                d["vs_same_geometry_released_rule"]["mean_latent_rel_l2"],
            ]
            for k, d in sec["kv_mode"].items()
        ]
        lines.append(
            f"\n### {v}: kv_mode vs the released rule at the same geometry\n"
            + A.md_table(
                ["arm", "first drift chunk", "final latent relL2", "mean latent relL2"], rows
            )
        )
        sc = sec["sink_clean_off"]
        lines.append(
            "sink_clean off: first drift chunk "
            f"{sc['first_drift_chunk']}, final latent relL2 {A.sig(sc['final_latent_rel_l2'])}"
        )
    ed = res["editing_probe"]
    rows = [
        [k, d["first_drift_frame"], d["final_rel_l2"], d["mean_rel_l2"]]
        for k, d in ed["sink_window_grid"].items()
    ]
    lines.append(
        "\n### editing probe: sink / cache vs 1/7\n"
        + A.md_table(["arm", "first drift frame", "final relL2", "mean relL2"], rows)
    )
    rows = [
        [
            k,
            d["vs_same_geometry_released_rule"]["first_drift_frame"],
            d["vs_same_geometry_released_rule"]["final_rel_l2"],
            d["vs_same_geometry_released_rule"]["mean_rel_l2"],
        ]
        for k, d in ed["kv_mode"].items()
    ]
    lines.append(
        "\n### editing probe: kv_mode vs released rule\n"
        + A.md_table(["arm", "first drift frame", "final relL2", "mean relL2"], rows)
    )
    return "\n".join(lines)


def main() -> int:
    args = A.base_parser(__doc__).parse_args()
    return A.run(
        49,
        "abl_kv_window",
        lambda: measure(args),
        args=args,
        not_claimed=NOT_CLAIMED,
        tables=tables,
    )


if __name__ == "__main__":
    raise SystemExit(main())
