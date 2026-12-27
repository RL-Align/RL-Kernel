# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 28 gate: Editing Mini frame-aligned attention, streaming == replay bitwise.

Standalone (B200 and H100), one JSON report. A no-grad streaming rollout of an
Editing Mini session (chunk ``t`` = target frame ``t`` with its aligned source
frame, one or two references, rolling cache of 1 sink + 6 window frames) is
compared with grad-enabled replays of several chunk windows. A replay recomputes
the reference/caption prefill and every prefix KV from the committed latents
(never copies KV) and re-draws the same noise; every per-chunk, per-step,
per-stream digest, every recomputed KV digest and every noise draw must be equal
(max abs diff 0).

Fixtures: Editing Mini 2- and 4-block synthetic (one and two references); with
``--weights`` also a real-weight 2-layer slice (layers 0-1 via ``loader.load_block``;
evidence only, no tensor leaves the process). Arms: ``golden`` (eager attention)
and ``strict`` (FA4 joint attention in Self-Replay mode, batch-placed launches,
weight-gradient bytes repeat). Extra checks: frame alignment (a later source
frame never changes an earlier chunk; the aligned one does), the source stream
ignores history / references / caption, and the committed K of the sink frame is
roped while later frames store normed un-roped K.

Usage: ``python benchmarks/vidu_s3/editing_attention_gate.py --out report.json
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

from benchmarks.vidu_s3.streaming_replay_gate import run_fixture  # noqa: E402
from rl_engine.models.vidu_s3 import streaming as S  # noqa: E402
from rl_engine.models.vidu_s3.config import ViduS3Config  # noqa: E402
from rl_engine.models.vidu_s3.joint_attention import readback  # noqa: E402
from rl_engine.validation.models.vidu_s3_trajectory import tensor_digest  # noqa: E402


def real_editing_fixture(root: pathlib.Path, device: str) -> S.AvatarFixture:
    from rl_engine.models.vidu_s3.loader import load_block, load_globals

    ckpt = root / "editing-mini" / "backbone" / "bf16"
    cfg = ViduS3Config.from_json(ckpt / "config.json", "editing-mini")
    blocks = [load_block(ckpt, cfg, layer, device=device) for layer in (0, 1)]
    globals_ = {
        k: v
        for k, v in load_globals(ckpt, device=device).items()
        if k.split(".")[0] in ("patch_embed", "final_layer", "timestep_embed")
    }
    return S.build_fixture(cfg, blocks, globals_, layer_ids=(0, 1), device=device)


def alignment_checks(fx: S.AvatarFixture, inputs: S.EditingInputs) -> list[dict]:
    """Frame alignment and cache-sink evidence on one fixture (golden attention)."""
    base = S.rollout(fx, inputs, keep=True)
    digests = lambda r: [tensor_digest(t) for t in r.latents]  # noqa: E731
    out = []
    t = inputs.num_chunks // 2
    src = list(inputs.source)
    src[t] = src[t] + 0.5
    moved = S.rollout(fx, replace(inputs, source=tuple(src)))
    same = [a == b for a, b in zip(digests(base), digests(moved))]
    out.append(
        {
            "name": "later source frame never changes an earlier chunk; the aligned one does",
            "pass": all(same[:t]) and not same[t],
            "chunk": t,
        }
    )
    sw = list(inputs.source)
    sw[1], sw[2] = sw[2], sw[1]
    swapped = S.rollout(fx, replace(inputs, source=tuple(sw)))
    diff = [a != b for a, b in zip(digests(base), digests(swapped))]
    out.append(
        {
            "name": "alignment is by frame index (swap changes both chunks)",
            "pass": diff[1] and diff[2] and not diff[0],
        }
    )
    s = S._Session(fx, inputs, S.GOLDEN, S.Ledger("probe"))
    out.append(
        {
            "name": "every frame commits the last evaluation (no clean head)",
            "pass": [t.commit_step for t in base.trace] == [1] * inputs.num_chunks
            and s.cache.commit_step(0) == 1,
        }
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default=None, help="Vidu-S3 snapshot root (real Mini slice arm)")
    ap.add_argument("--arms", default="golden,strict")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default="cuda", help="cpu is a smoke run (golden arm only)")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    arms = args.arms.split(",")
    dev = args.device
    report: dict = {
        "gate": "vidu_s3.editing_frame_aligned_attention (RFC #1015 row 28)",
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
    for layers in (2,) if args.quick else (2, 4):
        cfg = S.tiny_config("editing-mini", layers)
        fixtures.append((f"editing-mini-{layers}L", S.random_fixture(cfg, seed=layers, device=dev)))
    if args.weights:
        fixtures.append(
            ("editing-mini-real-L0-1", real_editing_fixture(pathlib.Path(args.weights), dev))
        )

    with S.deterministic_algorithms():
        for name, fx in fixtures:
            real = "real" in name
            chunks = 7 if args.quick else 10
            grid = (3, 4) if real else (2, 3)
            sessions = {
                "evict+2refs": S.random_editing_inputs(
                    fx.cfg, chunks=chunks, grid=grid, seed=11, references=2, device=dev
                )
            }
            windows = {
                "evict+2refs": (
                    [(0, 1), (2, 4), (4, 6)]
                    if args.quick
                    else [(0, 1), (2, 4), (3, 3), (6, 9), (9, 9), (0, 9)]
                )
            }
            if not real and not args.quick:
                sessions["1ref"] = S.random_editing_inputs(
                    fx.cfg, chunks=5, grid=(3, 2), seed=12, references=1, device=dev
                )
                windows["1ref"] = [(0, 4), (2, 3)]
            report["runs"] += run_fixture(name, fx, sessions, windows, arms)
            if not real:
                for chk in alignment_checks(fx, sessions["evict+2refs"]):
                    report["checks"].append({"fixture": name, **chk})
                    print(name, chk["name"], "PASS" if chk["pass"] else "FAIL", flush=True)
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
