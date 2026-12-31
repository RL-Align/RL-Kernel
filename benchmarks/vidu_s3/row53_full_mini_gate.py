# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 53 gate: full 24-layer Mini BF16, streaming rollout == windowed replay.

The row 14 parity gate (``streaming_replay_gate.py``) on the **whole** released Avatar-Mini or
Editing-Mini BF16 backbone: all 24 blocks and the embed / timestep / final-layer tensors are loaded
from the released checkpoint, and a no-grad chunk rollout (KV cache with sink + window and
eviction) is compared with grad-enabled replays of several chunk windows. The Avatar session also
changes the prompt and the references mid-stream. The Editing session (row 28's frame-aligned
attention) prefills one caption and two references once and feeds one source frame per chunk, with
windows from chunk 0. Every per-chunk, per-step, per-stream velocity / latent / hidden digest,
every recomputed prefix KV digest and every noise draw must be equal (max abs diff 0). The strict
arm (FA4 joint attention, Self-Replay) also replays under batch placement and checks the
weight-gradient bytes repeat.

What is real and what is not: the weights are the released ones. The conditioning inputs (caption
states, reference latents, speech features, noise) are seeded random tensors of the right shapes, so
this gate says nothing about the text, audio and VAE front ends (rows 30-32) or about image quality.

The training view of the fixture clones only the gradient-probe weights (``GRAD_NAMES`` per block,
patch embed and velocity head); the other tensors are shared, so the Avatar-Mini weights (38 GB)
fit once on one 80 GB card.

Usage::

    python benchmarks/vidu_s3/row53_full_mini_gate.py --variant editing-mini \
        --weights <root> --out report.json

``--variant`` is ``avatar-mini`` (default) or ``editing-mini`` and ``<root>`` holds
``<variant>/backbone/bf16/``. ``--layers N`` loads only the first N blocks, a smoke arm that never
counts as the row 53 result.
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

Variant = Literal["avatar-mini", "editing-mini"]
VARIANTS: tuple[Variant, ...] = ("avatar-mini", "editing-mini")


def session_for(
    cfg: ViduS3Config,
    chunks: int | None,
    device: str,
    grid: tuple[int, int] = (3, 4),
    *,
    audio_features: bool = False,
) -> tuple[str, S.AvatarInputs | S.EditingInputs, list[tuple[int, int]]]:
    """The row 53 / 54 session of one variant: name, inputs and replay windows.

    Editing chunk ``t`` is target frame ``t`` (there is no clean head), so its chunks and
    windows start at 0; ten frames fill the cache (1 sink + 6 window) and evict.
    """
    if not cfg.is_avatar:
        editing = S.random_editing_inputs(
            cfg, chunks=chunks or 10, grid=grid, seed=11, references=2, device=device
        )
        return "evict+2refs", editing, [(0, 1), (3, 5), (6, 9)]
    avatar = S.random_inputs(
        cfg,
        chunks=chunks or 9,
        grid=grid,
        seed=11,
        prompt_changes=(4,),
        reference_changes=(7,),
        audio_features=audio_features,
        device=device,
    )
    return "evict+prompt4+refs7", avatar, [(1, 2), (3, 5), (6, 9)]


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


def mini_fixture(
    root: pathlib.Path, device: str, layers: int | None = None, variant: Variant = "avatar-mini"
) -> LeanFixture:
    """The released Mini BF16 backbone (first ``layers`` blocks, all when ``None``)."""
    from rl_engine.models.vidu_s3.loader import load_block, load_globals

    ckpt = root / variant / "backbone" / "bf16"
    cfg = ViduS3Config.from_json(ckpt / "config.json", variant)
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
    ap.add_argument("--weights", required=True, help="root holding <variant>/backbone/bf16/")
    ap.add_argument("--variant", choices=VARIANTS, default="avatar-mini")
    ap.add_argument("--arms", default="golden,strict")
    ap.add_argument("--layers", type=int, default=None, help="smoke: first N blocks only")
    ap.add_argument("--chunks", type=int, default=None, help="default: 9 Avatar, 10 Editing")
    ap.add_argument("--audio-features", action="store_true", help="run the audio embed (row 24)")
    args = ap.parse_args()
    if args.audio_features and args.variant != "avatar-mini":
        ap.error("--audio-features needs an Avatar backbone")
    floor = 10 if args.variant == "editing-mini" else 9
    if args.chunks is not None and args.chunks < floor:
        ap.error(f"--chunks must be at least {floor}, got {args.chunks}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    arms = args.arms.split(",")
    dev = "cuda"
    t0 = time.time()
    fx = mini_fixture(pathlib.Path(args.weights), dev, args.layers, args.variant)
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
        "variant": args.variant,
        "layers_loaded": len(fx.layer_ids),
        "layers_total": fx.cfg.num_layers,
        "full_model": full,
        "weights": f"released {args.variant} bf16; conditioning inputs are seeded random tensors",
        "audio_features": args.audio_features,
        "load_seconds": load_seconds,
        "runs": [],
    }
    t1 = time.time()
    with S.deterministic_algorithms():
        session, inputs, windows = session_for(
            fx.cfg, args.chunks, dev, audio_features=args.audio_features
        )
        report["runs"] += run_fixture(
            f"{args.variant}-real-{len(fx.layer_ids)}L",
            fx,
            {session: inputs},
            {session: windows},
            arms,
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
