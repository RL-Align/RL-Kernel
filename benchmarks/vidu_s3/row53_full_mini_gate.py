# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 53 gate: full 24-layer Avatar-Mini BF16, streaming rollout == windowed replay.

The row 14 parity gate (``streaming_replay_gate.py``) on the **whole** released Avatar-Mini BF16
backbone: all 24 blocks and the embed / timestep / final-layer tensors are loaded from the released
checkpoint, a no-grad chunk rollout (KV cache with sink + window, eviction, prompt and reference
changes) is compared with grad-enabled replays of several chunk windows. Every per-chunk, per-step,
per-stream velocity / latent / hidden digest, every recomputed prefix KV digest and every noise draw
must be equal (max abs diff 0). The strict arm (FA4 joint attention, Self-Replay) also replays under
batch placement and checks the weight-gradient bytes repeat.

What is real and what is not: the weights are the released ones. The conditioning inputs (caption
states, reference latents, speech features, noise) are seeded random tensors of the right shapes, so
this gate says nothing about the text, audio and VAE front ends (rows 30-32) or about image quality.

The training view of the fixture clones only the gradient-probe weights (``GRAD_NAMES`` per block,
patch embed and velocity head); the other tensors are shared, so the 38 GB of weights fit once on
one 80 GB card.

Usage: ``python benchmarks/vidu_s3/row53_full_mini_gate.py --weights <root> --out report.json``
where ``<root>`` holds ``avatar-mini/backbone/bf16/`` (``--layers N`` loads only the first N blocks,
a smoke arm that never counts as the row 53 result).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from typing import Literal  # noqa: E402

import torch  # noqa: E402

from benchmarks.vidu_s3.streaming_replay_gate import GRAD_NAMES, run_fixture  # noqa: E402
from rl_engine.models.vidu_s3 import streaming as S  # noqa: E402
from rl_engine.models.vidu_s3.config import ViduS3Config  # noqa: E402
from rl_engine.models.vidu_s3.joint_attention import readback  # noqa: E402

VARIANT: Literal["avatar-mini"] = "avatar-mini"
SESSION = "evict+prompt4+refs7"
WINDOWS = [(1, 2), (3, 5), (6, 9)]


@dataclass
class LeanFixture(S.AvatarFixture):
    """Fixture whose training view clones only the gradient-probe weights (the rest is shared)."""

    def trainable(self, *, embed_head: bool = False) -> S.AvatarFixture:
        blocks = tuple(
            {
                k: (
                    t.detach().clone().requires_grad_(True)
                    if k in GRAD_NAMES and t.is_floating_point()
                    else t
                )
                for k, t in w.items()
            }
            for w in self.blocks
        )
        return S.AvatarFixture(
            self.cfg,
            self.layer_ids,
            blocks,
            S.trainable_globals(self.globals) if embed_head else self.globals,
            self.tables,
            self.final_scale,
            self.device,
        )


def mini_fixture(root: pathlib.Path, device: str, layers: int | None = None) -> LeanFixture:
    """The released Avatar-Mini BF16 backbone (first ``layers`` blocks, all when ``None``)."""
    from rl_engine.models.vidu_s3.loader import load_block, load_globals

    ckpt = root / VARIANT / "backbone" / "bf16"
    cfg = ViduS3Config.from_json(ckpt / "config.json", VARIANT)
    ids = tuple(range(cfg.num_layers if layers is None else layers))
    blocks = [load_block(ckpt, cfg, i, device=device) for i in ids]
    globals_ = {
        k: v
        for k, v in load_globals(ckpt, device=device).items()
        if k.split(".")[0] in ("patch_embed", "a_embed", "final_layer", "timestep_embed")
    }
    fx = S.build_fixture(cfg, blocks, globals_, layer_ids=ids, device=device)
    return LeanFixture(
        fx.cfg, fx.layer_ids, fx.blocks, fx.globals, fx.tables, fx.final_scale, fx.device
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", required=True, help="root holding avatar-mini/backbone/bf16/")
    ap.add_argument("--arms", default="golden,strict")
    ap.add_argument("--layers", type=int, default=None, help="smoke: first N blocks only")
    ap.add_argument("--chunks", type=int, default=9)
    ap.add_argument("--audio-features", action="store_true", help="run the audio embed (row 24)")
    args = ap.parse_args()
    if args.chunks < 9:  # WINDOWS and the prompt / reference changes reach body chunk 9
        ap.error(f"--chunks must be at least 9, got {args.chunks}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    arms = args.arms.split(",")
    dev = "cuda"
    t0 = time.time()
    fx = mini_fixture(pathlib.Path(args.weights), dev, args.layers)
    load_seconds = round(time.time() - t0, 1)
    full = len(fx.layer_ids) == fx.cfg.num_layers
    report: dict = {
        "gate": "vidu_s3.full_mini_gate (RFC #1015 row 53)",
        "device": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "deterministic_algorithms": True,
        "strict": readback() if arms != ["golden"] else None,
        "variant": VARIANT,
        "layers_loaded": len(fx.layer_ids),
        "layers_total": fx.cfg.num_layers,
        "full_model": full,
        "weights": "released avatar-mini bf16; conditioning inputs are seeded random tensors",
        "audio_features": args.audio_features,
        "load_seconds": load_seconds,
        "runs": [],
    }
    t1 = time.time()
    with S.deterministic_algorithms():
        inputs = {
            SESSION: S.random_inputs(
                fx.cfg,
                chunks=args.chunks,
                grid=(3, 4),
                seed=11,
                prompt_changes=(4,),
                reference_changes=(7,),
                audio_features=args.audio_features,
                device=dev,
            )
        }
        report["runs"] += run_fixture(
            f"avatar-mini-real-{len(fx.layer_ids)}L", fx, inputs, {SESSION: WINDOWS}, arms
        )
    report["seconds"] = round(time.time() - t1, 1)
    report["peak_memory_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
    report["pass"] = bool(full and all(r["pass"] for r in report["runs"]))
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
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    print(
        json.dumps(
            {
                "pass": report["pass"],
                "full_model": full,
                **{k: v for k, v in report["summary"].items() if k != "first_failures"},
            }
        )
    )


if __name__ == "__main__":
    main()
