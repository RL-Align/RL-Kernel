# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 27 gate: Avatar reference conditioning, streaming == replay bitwise.

Standalone (B200 and H100), one JSON report. Avatar Pro (dense block 0, MoE
blocks after) and Avatar Mini sessions with 1, 3 (released maximum) and 7 (full
identity table) references; a reference update and a prompt update mid-stream;
caching on and off. For each, a no-grad streaming rollout is compared with
grad-enabled replays of several windows (same ledger rule as row 14: every
per-chunk digest, every recomputed prefix KV, every noise draw, max abs diff 0)
on the ``golden`` and ``strict`` (FA4) arms, strict with batch placement.

Extra checks: reference KV cache traffic (stores, hits, drops: a reference update
invalidates, a prompt update does not), cache on == cache off bitwise, the
identity row ``r_embed[k]`` is read exactly when reference ``k`` is present,
reference identities get no weight gradient in replay (frozen segment), and the
Pro MoE blocks route every reference token. With ``--weights`` also a real-weight
Avatar Mini 2-layer slice (evidence only, nothing leaves the process).

Usage: ``python benchmarks/vidu_s3/reference_conditioning_gate.py --out report.json
[--weights <Vidu-S3 snapshot>]``
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import replace  # noqa: E402

import torch  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from benchmarks.vidu_s3.streaming_replay_gate import (  # noqa: E402
    kernels_for,
    real_mini_fixture,
    run_fixture,
)
from rl_engine.models.vidu_s3 import streaming as S  # noqa: E402
from rl_engine.models.vidu_s3.joint_attention import readback  # noqa: E402
from rl_engine.reference.vidu_s3 import block as B  # noqa: E402
from rl_engine.validation.models.vidu_s3_trajectory import tensor_digest  # noqa: E402

R_EMBED = "self_attention.r_embed.weight"


def view(ro) -> dict:
    return {
        e.key: e.digest
        for e in ro.ledger.entries
        if e.key.stream in ("video", "kv") or e.key.name == "latent"
    }


def cache_checks(name: str, fx: S.AvatarFixture, dev: str) -> list[dict]:
    cfg = fx.cfg
    out: list[dict] = []

    def add(check: str, ok: bool, **extra) -> None:
        out.append({"fixture": name, "name": check, "pass": bool(ok), **extra})
        print(name, check, "PASS" if ok else "FAIL", extra, flush=True)

    inputs = S.random_inputs(
        cfg,
        chunks=6,
        seed=21,
        num_references=3,
        reference_changes=[4],
        prompt_changes=[2],
        device=dev,
    )
    on = S.rollout(fx, inputs, keep=True)
    off = S.rollout(fx, replace(inputs, cache_references=False), keep=True)
    st = on.condition_stats
    if cfg.is_pro:
        add(
            "reference update invalidates, prompt update does not",
            st["reference_stores"] == 2 and st["reference_drops"] == 1 and st["reference_hits"] > 2,
            **st,
        )
        add(
            "cache off never stores or hits",
            off.condition_stats["reference_stores"] == 0
            and off.condition_stats["reference_hits"] == 0,
        )
    add(
        "cache on == cache off bitwise",
        view(on) == view(off)
        and [tensor_digest(t) for t in on.latents] == [tensor_digest(t) for t in off.latents],
    )

    small = S.random_inputs(cfg, chunks=2, seed=22, num_references=3, device=dev)
    base = S.rollout(fx, small, record_layers=False)
    digests = lambda r: [tensor_digest(t) for t in r.latents]  # noqa: E731
    reads = {}
    for k in range(6):
        blocks = []
        for w in fx.blocks:
            w = dict(w)
            t = w[R_EMBED].clone()
            t[k] = t[k] + 1.0
            w[R_EMBED] = t
            blocks.append(w)
        reads[k] = digests(
            S.rollout(replace(fx, blocks=tuple(blocks)), small, record_layers=False)
        ) != digests(base)
    add(
        "identity row k is read iff identity (0) or reference k <= 3 is present",
        [reads[k] for k in range(6)] == [True, True, True, True, False, False],
        reads=reads,
    )

    tfx = fx.trainable()
    k = kernels_for("golden", cfg, replay=True)
    rp = S.replay(tfx, small, S.rollout(fx, small).trace, (1, 2), kernels=k)
    S.probe_loss(rp.velocities).backward()
    grads = [w[R_EMBED].grad for w in tfx.blocks]
    add(
        "reference identity rows get no gradient (frozen segment); video identity does",
        all(
            g is not None and g[0].abs().sum() > 0 and torch.count_nonzero(g[1:]) == 0
            for g in grads
        ),
    )
    if cfg.is_pro:
        refs_obj = small.references[0]
        sess = S._Session(fx, small, B.GOLDEN, S.Ledger("probe"))
        tokens = sess._ref_tokens(refs_obj)
        audio = small.audio[1]
        pos = B.avatar_positions(
            cfg,
            frames=1,
            grid=small.grid,
            past_frames=0,
            past_audio=0,
            audio_tokens=len(audio),
            reference_grids=refs_obj.grids,
            device=dev,
        )
        x = torch.randn(6, cfg.hidden_size, device=dev).bfloat16()
        routed = []
        for layer in range(cfg.num_layers - 1):
            o = B.pro_avatar_block(
                cfg,
                fx.blocks[layer],
                layer,
                fx.tables[layer],
                x,
                audio,
                tokens,
                small.prompts[0],
                2,
                pos,
                [],
            )
            routed.append(("refs" in o.routing) if cfg.is_moe_layer(layer) else (o.routing == {}))
            if "refs" in o.routing:
                routed[-1] = o.routing["refs"].indices.shape[0] == tokens.shape[0]
        add(
            "reference tokens use the video FFN (dense) and are routed per token (MoE)",
            all(routed),
            layers=len(routed),
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--arms", default="golden,strict")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default="cuda", help="cpu is a smoke run (golden arm only)")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    arms = args.arms.split(",")
    dev = args.device
    report: dict = {
        "gate": "vidu_s3.reference_conditioning (RFC #1015 row 27)",
        "device": torch.cuda.get_device_name() if dev == "cuda" else dev,
        "capability": list(torch.cuda.get_device_capability()) if dev == "cuda" else None,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "deterministic_algorithms": True,
        "strict": readback() if "strict" in arms else None,
        "runs": [],
        "checks": [],
    }
    t0 = time.time()
    fixtures: list[tuple[str, S.AvatarFixture]] = []
    for variant in ("avatar-pro", "avatar-mini"):
        for layers in (3,) if args.quick else (3, 4):
            cfg = S.tiny_config(variant, layers)
            fixtures.append(
                (f"{variant}-{layers}L", S.random_fixture(cfg, seed=layers, device=dev))
            )
    if args.weights:
        fixtures.append(
            ("avatar-mini-real-L0-1", real_mini_fixture(pathlib.Path(args.weights), dev))
        )
    counts = (3,) if args.quick else (1, 3, 7)
    with S.deterministic_algorithms():
        for name, fx in fixtures:
            real = "real" in name
            sessions, windows = {}, {}
            for n in (3,) if real else counts:
                key = f"{n}refs+update5+prompt3"
                sessions[key] = S.random_inputs(
                    fx.cfg,
                    chunks=7,
                    grid=(3, 4) if real else (2, 3),
                    seed=30 + n,
                    num_references=n,
                    reference_changes=(5,),
                    prompt_changes=(3,),
                    device=dev,
                )
                windows[key] = (
                    [(1, 2), (4, 4), (5, 7)]
                    if (args.quick or real)
                    else [(1, 2), (3, 5), (4, 4), (5, 7), (7, 7)]
                )
            if not real and not args.quick:
                sessions["3refs-nocache"] = replace(
                    S.random_inputs(
                        fx.cfg, chunks=4, grid=(3, 2), seed=40, num_references=3, device=dev
                    ),
                    cache_references=False,
                )
                windows["3refs-nocache"] = [(1, 4), (2, 3)]
            report["runs"] += run_fixture(name, fx, sessions, windows, arms)
            if not real:
                report["checks"] += cache_checks(name, fx, dev)
    report["seconds"] = round(time.time() - t0, 1)
    report["pass"] = all(r["pass"] for r in report["runs"]) and all(
        c["pass"] for c in report["checks"]
    )
    report["summary"] = {
        "runs": len(report["runs"]),
        "passed": sum(r["pass"] for r in report["runs"]),
        "checks": len(report["checks"]),
        "checks_passed": sum(c["pass"] for c in report["checks"]),
        "compared_entries": sum(r["report"]["compared_entries"] for r in report["runs"]),
        "first_failures": [
            {k: r[k] for k in ("fixture", "session", "arm", "window", "placement")}
            | {"first_drift": r["report"]["first_drift"], "noise_drift": r["report"]["noise_drift"]}
            for r in report["runs"]
            if not r["pass"]
        ][:10],
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    print(
        json.dumps(
            {
                "pass": report["pass"],
                **{k: v for k, v in report["summary"].items() if k != "first_failures"},
            }
        )
    )


if __name__ == "__main__":
    main()
