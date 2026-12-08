# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 10 gate (``rope_phase_tables``): strict tables and rotation.

Checks, all bitwise:

* strict tables == eager golden for exp2 / pow / exp: video (single and multiple
  grids, pinned reference grids, compacted history + current chunk, odd grids),
  audio (32 of 128, interpolation 25/3 and 1), one-row bf16 segment tables;
* strict rotation == golden ``apply_rotary`` in the plain, ``fused`` and
  ``low_precision`` forms, tail pass-through, ``[B,H,T,D]`` and strided inputs,
  ``output_dtype``;
* ``avatar_phase_tables`` == golden ``avatar_positions`` for both Avatar variants;
* run-to-run determinism;
* with ``--upstream <Vidu-S3 clone>``: strict tables and rotation == released kernels.

usage: python benchmarks/vidu_s3/rope_phase_tables_gate.py --out gate.json [--upstream DIR]
Runs on any CUDA GPU with Triton (no SM-specific path). Exit code 1 on any failure.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

_HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE.parents[1]), str(_HERE)]

import torch  # noqa: E402
from _rope_gate_common import Report, import_released  # noqa: E402

from rl_engine.backends.cuda.vidu_s3 import rope_tables as strict  # noqa: E402
from rl_engine.models.vidu_s3.config import preset  # noqa: E402
from rl_engine.reference.vidu_s3 import block as golden_block  # noqa: E402
from rl_engine.reference.vidu_s3 import rope as golden  # noqa: E402

BF = torch.bfloat16
MODES = ("exp2", "pow", "exp")
VIDEO_CASES = (
    ("chunk3@4", ((3, 32, 32),), 4, False),
    ("hist19@0", ((19, 32, 32),), 0, False),
    ("two_grids_pinned", ((1, 32, 32), (1, 16, 24)), 0, True),
    ("two_grids_running", ((1, 32, 32), (1, 16, 24)), 0, False),
    ("history16", ((16, 30, 52),), 0, False),
    ("current_after_history16", ((3, 30, 52),), 16, False),
    ("odd_grids", ((2, 7, 5), (3, 1, 9), (1, 4, 4)), 1, False),
    ("three_refs_pinned", ((1, 32, 32), (1, 32, 32), (1, 24, 40)), 0, True),
)
AUDIO_CASES = ((0, 8, 25 / 3), (8, 25, 25 / 3), (183, 475, 25 / 3), (5, 64, 1.0))


def table_checks(rep: Report, dev: torch.device, released) -> None:
    for mode in MODES:
        for name, grids, start, pinned in VIDEO_CASES:
            for d in (128, 64):
                a = strict.video_rotary(grids, start, d, dev, mode=mode, pinned=pinned)
                g = golden.video_rotary(grids, start, d, dev, mode=mode, pinned=pinned)
                tag = f"table.video[{mode},{name},D={d}]"
                rep.bitwise(tag + ".cos", a.cos, g.cos)
                rep.bitwise(tag + ".sin", a.sin, g.sin)
                if released is not None and d == 128:
                    r = released.rope.video_rotary(grids, start, d, dev, mode=mode, pinned=pinned)
                    rep.bitwise(tag + ".cos.vs_released", a.cos, r.cos)
                    rep.bitwise(tag + ".sin.vs_released", a.sin, r.sin)
        for start, length, interp in AUDIO_CASES:
            a = strict.temporal_rotary(start, length, 32, dev, mode=mode, interpolation=interp)
            g = golden.temporal_rotary(start, length, 32, dev, mode=mode, interpolation=interp)
            tag = f"table.audio[{mode},{start}+{length},interp={interp:.4f}]"
            rep.bitwise(tag + ".cos", a.cos, g.cos)
            rep.bitwise(tag + ".sin", a.sin, g.sin)
            if released is not None:
                r = released.rope.temporal_rotary(
                    start, length, 32, dev, mode=mode, interpolation=interp
                )
                rep.bitwise(tag + ".cos.vs_released", a.cos, r.cos)
                rep.bitwise(tag + ".sin.vs_released", a.sin, r.sin)
        for start in (0, 1, 2, 3):
            a = strict.temporal_rotary(start, 1, 128, dev, mode=mode, dtype=BF)
            g = golden.temporal_rotary(start, 1, 128, dev, mode=mode, dtype=BF)
            tag = f"table.segment[{mode},{start}]"
            rep.bitwise(tag + ".cos", a.cos, g.cos)
            rep.bitwise(tag + ".sin", a.sin, g.sin)
            if released is not None:
                r = released.rope.temporal_rotary(start, 1, 128, dev, mode=mode, dtype=BF)
                rep.bitwise(tag + ".cos.vs_released", a.cos, r.cos)
                rep.bitwise(tag + ".sin.vs_released", a.sin, r.sin)
    a1 = strict.video_rotary(((19, 32, 32),), 0, 128, dev, mode="pow")
    a2 = strict.video_rotary(((19, 32, 32),), 0, 128, dev, mode="pow")
    rep.flag("table.deterministic", torch.equal(a1.cos, a2.cos) and torch.equal(a1.sin, a2.sin))


def rotation_checks(rep: Report, dev: torch.device, released) -> None:
    gen = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn(3 * 32 * 32, 32, 128, generator=gen).to(BF).to(dev)
    xa = torch.randn(25, 32, 128, generator=gen).to(BF).to(dev)
    xb = torch.randn(2, 8, 3 * 16 * 16, 128, generator=gen).to(BF).to(dev)
    x32 = torch.randn(64, 4, 128, generator=gen).to(dev)
    for mode in MODES:
        sv = strict.video_rotary(((3, 32, 32),), 4, 128, dev, mode=mode)
        gv = golden.video_rotary(((3, 32, 32),), 4, 128, dev, mode=mode)
        sa = strict.temporal_rotary(8, 25, 32, dev, mode=mode, interpolation=25 / 3)
        ss = strict.temporal_rotary(2, 1, 128, dev, mode=mode, dtype=BF)
        sb = strict.video_rotary(((3, 16, 16),), 0, 128, dev, mode=mode)
        st = strict.temporal_rotary(0, 64, 128, dev, mode=mode)
        cases = (
            ("video", x, sv, {}),
            ("video.fused", x, sv, {"fused": True}),
            ("audio.tail", xa, sa, {}),
            ("segment.lowp", x, ss, {"low_precision": True}),
            (
                "segment.lowp.fp32_input",
                x32,
                strict.temporal_rotary(2, 1, 128, dev, mode=mode),
                {"low_precision": True},
            ),
            ("bhtd", xb, sb, {}),
            ("bhtd.fused", xb, sb, {"fused": True}),
            ("strided", x.transpose(0, 1).contiguous().transpose(0, 1), sv, {}),
            ("out_fp32", x, sv, {"output_dtype": torch.float32}),
            ("fp32_full_table", x32, st, {}),
        )
        for name, inp, phases, kw in cases:
            ours = strict.apply_rotary(inp, phases, **kw)
            ref = golden.apply_rotary(inp, phases, **kw)
            rep.bitwise(f"rotate[{mode},{name}]", ours, ref)
            if released is not None:
                rel = released.rope.apply_rotary(inp, phases, **kw)
                rep.bitwise(f"rotate[{mode},{name}].vs_released", ours, rel)
        rep.bitwise(
            f"rotate[{mode},video].golden_tables",
            strict.apply_rotary(x, sv),
            golden.apply_rotary(x, gv),
        )


def avatar_checks(rep: Report, dev: torch.device) -> None:
    for variant in ("avatar-pro", "avatar-mini"):
        cfg = preset(variant)
        kw = dict(
            frames=3,
            grid=(30, 52),
            past_frames=16,
            past_audio=133,
            audio_tokens=25,
            reference_grids=((1, 30, 52), (1, 30, 52), (1, 20, 36)),
            device=dev,
        )
        ours = strict.avatar_phase_tables(cfg, **kw)
        ref = golden_block.avatar_positions(cfg, **kw)
        for field in ("video", "audio", "history_video", "history_audio", "references"):
            a, b = getattr(ours, field), getattr(ref, field)
            rep.bitwise(f"avatar[{variant}].{field}.cos", a.cos, b.cos)
            rep.bitwise(f"avatar[{variant}].{field}.sin", a.sin, b.sin)
        rep.bitwise(f"avatar[{variant}].reference_ids", ours.reference_ids, ref.reference_ids)
        first = strict.avatar_phase_tables(cfg, **{**kw, "past_frames": 0, "past_audio": 0})
        gfirst = golden_block.avatar_positions(cfg, **{**kw, "past_frames": 0, "past_audio": 0})
        rep.bitwise(f"avatar[{variant}].first_chunk.video.cos", first.video.cos, gfirst.video.cos)
        rep.flag(
            f"avatar[{variant}].first_chunk.empty_history",
            first.history_video.cos.shape == gfirst.history_video.cos.shape == (0, 64),
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None)
    ap.add_argument("--upstream", default=None, help="local shengshu-ai/Vidu-S3 clone (optional)")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print("CUDA is required")
        return 2
    dev = torch.device("cuda")
    released = import_released(args.upstream) if args.upstream else None
    rep = Report("rfc1015-row10-rope_phase_tables")
    table_checks(rep, dev, released)
    rotation_checks(rep, dev, released)
    avatar_checks(rep, dev)
    ok = rep.write(args.out, released_compared=released is not None, arch_specific=False)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
