# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Shared helpers for the Vidu S3 MoE gate scripts (RFC #1015 rows 18-20).

* :func:`env_info`: device, versions, the ``_C`` that was loaded and the source head.
* :func:`real_moe_inputs`: block-1 MoE inputs from the released Pro weights. Random
  latents go through the golden Avatar-Pro block 0 (dense) and block 1 up to its
  video FFN; every ``x_mlp`` input of block 1 (video and reference rows, several
  timestep rows of the AdaLN table) is captured. Weights stay local; nothing derived
  from them is written except summary statistics.
* :func:`time_cuda`: median of CUDA-event timings.
"""

from __future__ import annotations

import json
import os
import pathlib
import statistics
import sys
from collections.abc import Callable

import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def env_info() -> dict:
    import triton

    info: dict = {
        "torch": torch.__version__,
        "triton": triton.__version__,
        "cuda": torch.version.cuda,
    }
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(device=p.name, capability=f"{p.major}.{p.minor}", sms=p.multi_processor_count)
    try:
        import rl_engine._C as ext

        info["c_ext"] = os.path.realpath(ext.__file__)
        info["c_ext_in_tree"] = info["c_ext"].startswith(os.path.realpath(ROOT))
    except ImportError as exc:
        info["c_ext"] = f"missing: {exc}"
        info["c_ext_in_tree"] = False
    head = ROOT / "GIT_HEAD"
    if head.exists():
        info["source_head"] = head.read_text().strip()
        dirty = ROOT / "GIT_DIRTY"
        info["source_dirty"] = dirty.read_text().strip() if dirty.exists() else "?"
    else:
        import subprocess

        try:
            info["source_head"] = subprocess.check_output(
                ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            info["source_head"] = "unknown"
    return info


def time_cuda(fn: Callable[[], object], iters: int = 20, warmup: int = 3) -> float:
    """Median milliseconds of ``fn`` over ``iters`` CUDA-event timed runs."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        stop.record()
        stop.synchronize()
        times.append(start.elapsed_time(stop))
    return statistics.median(times)


def bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.is_floating_point:
        width = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
        return torch.equal(a.contiguous().view(width), b.contiguous().view(width))
    return torch.equal(a, b)


def diff_stats(got: torch.Tensor, ref: torch.Tensor) -> dict:
    d = (got.double() - ref.double()).abs()
    return {
        "max_abs": d.max().item() if d.numel() else 0.0,
        "rel_l2": (
            ((got.double() - ref.double()).norm() / ref.double().norm().clamp_min(1e-300)).item()
            if d.numel()
            else 0.0
        ),
        "mismatch_frac": (got != ref).float().mean().item() if d.numel() else 0.0,
    }


def within(bound: float, *stats: dict) -> bool:
    """True when every ``diff_stats`` result has ``rel_l2`` below ``bound`` (NaN fails)."""
    return all(s["rel_l2"] < bound for s in stats)


def checkpoint_root(arg: str | None) -> pathlib.Path | None:
    """``None`` when no checkpoint was asked for; a missing path is an error, not a skip."""
    root = arg or os.environ.get("VIDU_S3_CHECKPOINT")
    if not root:
        return None
    path = pathlib.Path(root) / "avatar-pro/backbone/bf16"
    if not path.exists():
        raise FileNotFoundError(f"checkpoint given, but {path} does not exist")
    return path


def real_moe_inputs(
    ckpt: pathlib.Path, *, device: str = "cuda", steps: tuple[int, ...] = (0, 2), seed: int = 0
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """``(x [N, 4096] bf16, block-1 weights)``: block-1 ``x_mlp`` inputs on real weights."""
    from rl_engine.models.vidu_s3 import loader
    from rl_engine.models.vidu_s3.config import preset
    from rl_engine.reference.vidu_s3 import block as gb
    from rl_engine.reference.vidu_s3 import ops

    cfg = preset("avatar-pro")
    h = cfg.hidden_size
    glob = loader.load_globals(ckpt)
    emb = gb.timestep_embeddings(cfg, glob, cfg.numerics.timesteps)
    g = torch.Generator().manual_seed(seed)

    def rnd(*shape):
        return torch.randn(*shape, generator=g).to(torch.bfloat16).to(device)

    grid, audio_n, cap_n = (32, 32), 64, 256
    pos = gb.avatar_positions(
        cfg, frames=1, grid=grid, past_frames=0, past_audio=0, audio_tokens=audio_n,
        reference_grids=((1, 32, 32),), device=device,
    )  # fmt: skip
    captured: list[torch.Tensor] = []
    real_moe = ops.moe

    def capture(x, proj, gate, bias, fc1, fc2, top_k):
        captured.append(x.detach().clone())
        idx = torch.zeros(x.shape[0], top_k, dtype=torch.long, device=x.device)
        return torch.zeros_like(x), ops.Routing(torch.zeros(idx.shape, device=x.device), idx, idx)

    blocks = []
    for layer in (0, 1):
        w = loader.load_block(ckpt, cfg, layer)
        tables = {k: v.to(device) for k, v in gb.modulation_tables(cfg, w, emb, last=False).items()}
        blocks.append(({k: v.to(device) for k, v in w.items()}, tables))
    try:
        ops.moe = capture  # type: ignore[assignment]
        for step in steps:
            video, audio = rnd(grid[0] * grid[1], h), rnd(audio_n, h)
            refs, caption = rnd(grid[0] * grid[1], h), rnd(cap_n, h)
            for layer, (w, tables) in enumerate(blocks):
                out = gb.pro_avatar_block(
                    cfg, w, layer, tables, video, audio, refs, caption, step, pos, ()
                )
                video, audio, refs, caption = out.video, out.audio, out.refs, out.caption
    finally:
        ops.moe = real_moe  # type: ignore[assignment]
    keep = {k: v for k, v in blocks[1][0].items() if k.startswith("x_mlp.")}
    del blocks
    torch.cuda.empty_cache()
    return torch.cat(captured), keep


def write_json(path: str | pathlib.Path, payload: dict) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, default=str))
    print(json.dumps(payload, indent=1, default=str)[:6000])
