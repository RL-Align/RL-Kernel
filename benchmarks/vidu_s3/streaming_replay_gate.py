# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 14 gate: streaming rollout vs windowed training replay, bit for bit.

Standalone (B200 and H100), one JSON report. For every fixture and kernel arm a
no-grad streaming rollout is compared with grad-enabled replays of several
chunk windows. A replay recomputes its prefix KV from the rollout's committed
latents (never copies KV) and re-draws the same noise; every per-chunk,
per-step, per-stream velocity / latent / hidden digest of the window, every
recomputed prefix KV digest and every noise draw must be equal (max abs diff
0). The first drift is reported otherwise.

Fixtures: Avatar Pro 2-block (block 0 dense, block 1 MoE) and 4-block, Avatar
Mini 2- and 4-block, all from ``random_block_weights`` at small grids; with
``--weights`` also a real-weight Avatar Mini 2-layer slice (layers 0-1 loaded
via ``loader.load_block``; evidence only, no tensor leaves the process).

Arms: ``golden`` (eager attention), ``strict`` (FA4 joint attention, replay
in Self-Replay mode, other operators golden) and ``full`` (every strict kernel, see
``strict_kernels``; its batch-placed replays also pack the rows of every other
operator between decoy rows). Variations: window boundaries, more chunks than the cache
holds (eviction), batch placement of every attention launch (strict arm),
prompt and reference changes (cache rebuild), reference caching off. The strict
arm also checks that two replays (and a batch-placed replay) give the same
weight-gradient bytes (Q/K/V and output projections, patch embed, velocity head); the full
arm checks two plain replays, and only reports the packed one, because a weight gradient sums
over the packed rows in other chunks.

``--audio-features`` feeds DAC + speech features through the audio embed (row 24) instead of
random audio hidden states.

Usage: ``python benchmarks/vidu_s3/streaming_replay_gate.py --out report.json
[--weights <Vidu-S3 snapshot>] [--audio-features]``
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402
from dataclasses import replace  # noqa: E402

import torch  # noqa: E402

from rl_engine.models.vidu_s3 import streaming as S  # noqa: E402
from rl_engine.models.vidu_s3.config import ViduS3Config  # noqa: E402
from rl_engine.models.vidu_s3.joint_attention import (  # noqa: E402
    BatchPlacement,
    JointAttention,
    readback,
)
from rl_engine.models.vidu_s3.strict_kernels import packed_kernels, strict_kernels  # noqa: E402
from rl_engine.reference.vidu_s3.block import GOLDEN, Kernels  # noqa: E402
from rl_engine.validation.models.vidu_s3_trajectory import tensor_digest  # noqa: E402

# Weights whose gradient must exist and repeat. AdaLN is not among them: the replay
# reads precomputed tables, and the row 15 gate covers that gradient.
GRAD_NAMES = (
    "self_attention.x_qkv.weight",
    "self_attention.x_proj.weight",
)


def grad_digests(fx: S.AvatarFixture) -> dict[str, str | None]:
    """Every gradient the gate compares: ``GRAD_NAMES`` per block, patch embed, velocity head."""
    return {**S.grad_digests(fx, GRAD_NAMES), **S.embed_head_grad_digests(fx)}


def grads_match(grads: dict, reference: dict) -> bool:
    """Equal digests for every name; a missing gradient is a failure, not a match."""
    return bool(grads) and None not in grads.values() and grads == reference


def kernels_for(arm: str, cfg: ViduS3Config, *, replay: bool, placement=None) -> Kernels:
    if arm == "golden":
        if not replay:
            return GOLDEN
        return Kernels(
            joint_attention=JointAttention.for_numerics(
                cfg.numerics, backend="golden", self_replay=True
            )
        )
    if arm == "full":
        full = strict_kernels(cfg, replay=replay, placement=placement)
        return full if placement is None else packed_kernels(full, 37 * placement.slot, 200)
    return Kernels(
        joint_attention=JointAttention.for_numerics(
            cfg.numerics, backend="fa4", self_replay=replay, placement=placement
        )
    )


def real_mini_fixture(root: pathlib.Path, device: str) -> S.AvatarFixture:
    from rl_engine.models.vidu_s3.loader import load_block, load_globals

    ckpt = root / "avatar-mini" / "backbone" / "bf16"
    cfg = ViduS3Config.from_json(ckpt / "config.json", "avatar-mini")
    blocks = [load_block(ckpt, cfg, layer, device=device) for layer in (0, 1)]
    globals_ = {
        k: v
        for k, v in load_globals(ckpt, device=device).items()
        if k.split(".")[0] in ("patch_embed", "a_embed", "final_layer", "timestep_embed")
    }
    return S.build_fixture(cfg, blocks, globals_, layer_ids=(0, 1), device=device)


def run_fixture(name: str, fx: S.AvatarFixture, sessions: dict, windows: dict, arms) -> list[dict]:
    out = []
    cfg = fx.cfg
    for sname, inputs in sessions.items():
        for arm in arms:
            t0 = time.time()
            ro = S.rollout(fx, inputs, kernels=kernels_for(arm, cfg, replay=False), keep=True)
            base = {
                "fixture": name,
                "session": sname,
                "arm": arm,
                "chunks": inputs.num_chunks,
                "evicted": ro.evicted,
                "commit_steps": [t.commit_step for t in ro.trace],
                "final_latent": tensor_digest(ro.latents[-1]),
                "rollout_entries": len(ro.ledger.entries),
                "rollout_seconds": round(time.time() - t0, 2),
            }
            grads_ref = None
            for window in windows[sname]:
                placements: list = [None]
                if arm != "golden" and window == windows[sname][-1]:
                    placements += [BatchPlacement(3, 1, seed=3), BatchPlacement(4, 3, seed=4)]
                for placement in placements:
                    t1 = time.time()
                    tfx = fx.trainable(embed_head=True)
                    k = kernels_for(arm, cfg, replay=True, placement=placement)
                    rp = S.replay(tfx, inputs, ro.trace, window, kernels=k, keep=True)
                    report = S.parity_report(ro.ledger, rp.ledger, window)
                    S.probe_loss(rp.velocities).backward()
                    grads = grad_digests(tfx)
                    entry = {
                        **base,
                        "window": list(window),
                        "placement": (
                            None if placement is None else [placement.size, placement.slot]
                        ),
                        "report": report,
                        "pass": report["pass"],
                        "grads_present": sum(v is not None for v in grads.values()),
                        "replay_seconds": round(time.time() - t1, 2),
                    }
                    if arm != "golden" and window == windows[sname][-1]:
                        if grads_ref is None:
                            # second unplaced replay: gradient bytes must repeat
                            tfx2 = fx.trainable(embed_head=True)
                            rp2 = S.replay(
                                tfx2,
                                inputs,
                                ro.trace,
                                window,
                                kernels=kernels_for(arm, cfg, replay=True),
                            )
                            S.probe_loss(rp2.velocities).backward()
                            grads_ref = grad_digests(tfx2)
                        entry["grads_equal_to_unplaced_replay"] = grads_match(grads, grads_ref)
                        if arm == "strict" or placement is None:
                            entry["pass"] &= entry["grads_equal_to_unplaced_replay"]
                    out.append(entry)
                    status = (
                        "PASS"
                        if entry["pass"]
                        else f"FAIL {report['first_drift']} {report['noise_drift']}"
                    )
                    print(name, sname, arm, window, entry["placement"], status, flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default=None, help="Vidu-S3 snapshot root (real Mini slice arm)")
    ap.add_argument("--arms", default="golden,strict")
    ap.add_argument("--audio-features", action="store_true", help="run the audio embed")
    ap.add_argument("--quick", action="store_true", help="2-block fixtures, two windows")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    arms = args.arms.split(",")
    dev = "cuda"
    report: dict = {
        "gate": "vidu_s3.streaming_vs_replay_parity (RFC #1015 row 14)",
        "device": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "deterministic_algorithms": True,
        "audio_features": args.audio_features,
        "strict": readback() if arms != ["golden"] else None,
        "runs": [],
    }
    t0 = time.time()
    fixtures: list[tuple[str, S.AvatarFixture]] = []
    layer_counts = (2,) if args.quick else (2, 4)
    for variant in ("avatar-pro", "avatar-mini"):
        for layers in layer_counts:
            cfg = S.tiny_config(variant, layers)
            if "full" in arms and cfg.is_moe:
                cfg = S.strict_moe_geometry(cfg)
            fixtures.append(
                (f"{variant}-{layers}L", S.random_fixture(cfg, seed=layers, device=dev))
            )
    if args.weights:
        fixtures.append(
            ("avatar-mini-real-L0-1", real_mini_fixture(pathlib.Path(args.weights), dev))
        )

    with S.deterministic_algorithms():
        for name, fx in fixtures:
            real = "real" in name
            sessions = {
                "evict+prompt4+refs7": S.random_inputs(
                    fx.cfg,
                    chunks=9 if not args.quick else 7,
                    grid=(2, 3) if not real else (3, 4),
                    seed=11,
                    prompt_changes=(4,),
                    reference_changes=(7,) if not args.quick else (),
                    audio_features=args.audio_features,
                    device=dev,
                ),
            }
            windows = {
                "evict+prompt4+refs7": (
                    [(1, 2), (3, 5), (6, 9)] if not args.quick else [(1, 2), (5, 7)]
                )
            }
            if not real and not args.quick:
                windows["evict+prompt4+refs7"] = [(1, 2), (3, 5), (4, 4), (7, 8), (9, 9), (6, 9)]
                sessions["no-ref-cache"] = replace(
                    S.random_inputs(
                        fx.cfg,
                        chunks=4,
                        grid=(3, 2),
                        seed=12,
                        audio_features=args.audio_features,
                        device=dev,
                    ),
                    cache_references=False,
                )
                windows["no-ref-cache"] = [(1, 4), (2, 3)]
            report["runs"] += run_fixture(name, fx, sessions, windows, arms)
    report["seconds"] = round(time.time() - t0, 1)
    report["pass"] = all(r["pass"] for r in report["runs"])
    report["summary"] = {
        "runs": len(report["runs"]),
        "passed": sum(r["pass"] for r in report["runs"]),
        "compared_entries": sum(r["report"]["compared_entries"] for r in report["runs"]),
        "first_failures": [
            {k: r[k] for k in ("fixture", "session", "arm", "window", "placement")}
            | {"first_drift": r["report"]["first_drift"], "noise_drift": r["report"]["noise_drift"]}
            for r in report["runs"]
            if not r["pass"]
        ][:10],
    }
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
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
