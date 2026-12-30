# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 54 gate: full 29-layer Pro BF16 backbones, streaming rollout == windowed replay.

The row 53 gate (``row53_full_mini_gate.py``) on a **whole** released Pro BF16 backbone,
``--variant avatar-pro`` (default, about 266 GB) or ``editing-pro`` (about 250 GB): all 29 blocks
(256-expert MoE) and the embed / timestep / final-layer tensors come from the released checkpoint,
a no-grad chunk rollout (KV cache with sink + window, eviction,
prompt and reference changes for Avatar; two references and a source frame per target frame for
Editing) is compared with grad-enabled replays of several chunk windows, and
every per-chunk, per-step, per-stream velocity / latent / hidden digest, every recomputed prefix
KV digest and every noise draw must be equal (max abs diff 0). The strict arm also replays under
batch placement and checks the weight-gradient bytes repeat.

The backbone does not fit one card, so block ``i`` is placed on one of ``--gpus`` devices
(contiguous split) and the activations move to it before the block runs. Every block is still
computed on one device with the single-GPU arithmetic, so this is the TP1 reference of the model;
the TP / EP layouts are compared with TP1 by ``row54_full_layout_gate.py``.

Autograd runs one backward thread per device, and a tensor that gets three or more gradient
contributions (the KV of an earlier chunk of the window, consumed by every later chunk) is summed
in arrival order, which varies between runs once two devices are involved. The gate therefore runs
the whole replay under ``torch.autograd.set_multithreading_enabled(False)``: with it the weight
gradients repeat bitwise on two cards (without it they differ in every block, golden and strict).

The conditioning inputs (caption states, reference latents, speech features, noise) are seeded
random tensors of the right shapes: the gate says nothing about the text, audio and VAE front ends
(rows 30-32) or about image quality.

Usage: ``python benchmarks/vidu_s3/row54_full_pro_gate.py --weights <root> --out report.json``
where ``<root>`` holds ``<variant>/backbone/bf16/`` (``--layers N`` loads only the first N blocks,
a smoke arm that never counts as the row 54 result).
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

from benchmarks.vidu_s3.row53_full_mini_gate import session_for  # noqa: E402
from benchmarks.vidu_s3.streaming_replay_gate import GRAD_NAMES, run_fixture  # noqa: E402
from rl_engine.models.vidu_s3 import streaming as S  # noqa: E402
from rl_engine.models.vidu_s3.config import ViduS3Config  # noqa: E402
from rl_engine.models.vidu_s3.joint_attention import readback  # noqa: E402

Variant = Literal["avatar-pro", "editing-pro"]
VARIANTS: tuple[Variant, ...] = ("avatar-pro", "editing-pro")


def split_layers(layers: int, gpus: int) -> list[int]:
    """Device index per block: contiguous, sizes differ by at most one, earlier cards larger."""
    if gpus < 1 or layers < 1:
        raise ValueError("need at least one layer and one GPU")
    gpus = min(gpus, layers)
    base, extra = divmod(layers, gpus)
    out: list[int] = []
    for d in range(gpus):
        out += [d] * (base + (1 if d < extra else 0))
    return out


@dataclass
class ProFixture(S.AvatarFixture):
    """Placed Pro fixture whose training view clones only the gradient-probe weights."""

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
            self.layer_devices,
        )


def pro_fixture(
    root: pathlib.Path, gpus: int, layers: int | None = None, variant: Variant = "avatar-pro"
) -> tuple[ProFixture, float]:
    """The released Pro BF16 backbone (first ``layers`` blocks, all when ``None``)."""
    from rl_engine.models.vidu_s3.loader import load_block, load_globals

    ckpt = root / variant / "backbone" / "bf16"
    cfg = ViduS3Config.from_json(ckpt / "config.json", variant)
    ids = tuple(range(cfg.num_layers if layers is None else layers))
    where = [torch.device("cuda", d) for d in split_layers(len(ids), gpus)]
    t0 = time.time()
    blocks = [load_block(ckpt, cfg, i, device=str(where[n])) for n, i in enumerate(ids)]
    globals_ = {
        k: v
        for k, v in load_globals(ckpt, device="cuda:0").items()
        if k.split(".")[0] in ("patch_embed", "final_layer", "timestep_embed")
    }
    fx = S.build_fixture(cfg, blocks, globals_, layer_ids=ids, device="cuda:0", layer_devices=where)
    seconds = round(time.time() - t0, 1)
    return (
        ProFixture(
            fx.cfg,
            fx.layer_ids,
            fx.blocks,
            fx.globals,
            fx.tables,
            fx.final_scale,
            fx.device,
            fx.layer_devices,
        ),
        seconds,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", required=True, help="root holding <variant>/backbone/bf16/")
    ap.add_argument("--variant", choices=VARIANTS, default="avatar-pro")
    ap.add_argument("--arms", default="golden,strict")
    ap.add_argument("--layers", type=int, default=None, help="smoke: first N blocks only")
    ap.add_argument("--gpus", type=int, default=None, help="cards to spread the blocks over")
    ap.add_argument("--chunks", type=int, default=None, help="default: 9 Avatar, 10 Editing")
    args = ap.parse_args()
    floor = 10 if args.variant == "editing-pro" else 9  # the last window ends at chunk 9
    if args.chunks is not None and args.chunks < floor:
        ap.error(f"--chunks must be at least {floor}, got {args.chunks}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    arms = args.arms.split(",")
    gpus = args.gpus or torch.cuda.device_count()
    if gpus > torch.cuda.device_count():
        raise SystemExit(f"--gpus {gpus} but {torch.cuda.device_count()} visible")
    fx, load_seconds = pro_fixture(pathlib.Path(args.weights), gpus, args.layers, args.variant)
    full = len(fx.layer_ids) == fx.cfg.num_layers
    placed = split_layers(len(fx.layer_ids), gpus)
    report: dict = {
        "gate": "vidu_s3.full_pro_gate (RFC #1015 row 54)",
        "device": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "deterministic_algorithms": True,
        "strict": readback() if "strict" in arms else None,
        "variant": args.variant,
        "layers_loaded": len(fx.layer_ids),
        "layers_total": fx.cfg.num_layers,
        "full_model": full,
        "gpus": gpus,
        "layers_per_gpu": [placed.count(d) for d in range(max(placed) + 1)],
        "autograd_multithreading": False,
        "weights": f"released {args.variant} bf16; conditioning inputs are seeded random tensors",
        "load_seconds": load_seconds,
        "runs": [],
    }
    t1 = time.time()
    with S.deterministic_algorithms(), torch.autograd.set_multithreading_enabled(False):
        session, inputs, windows = session_for(fx.cfg, args.chunks, "cuda:0")
        name = f"{args.variant}-real-{len(fx.layer_ids)}L"
        report["runs"] += run_fixture(name, fx, {session: inputs}, {session: windows}, arms)
    report["seconds"] = round(time.time() - t1, 1)
    report["peak_memory_gib"] = [
        round(torch.cuda.max_memory_allocated(d) / 2**30, 1) for d in range(gpus)
    ]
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
