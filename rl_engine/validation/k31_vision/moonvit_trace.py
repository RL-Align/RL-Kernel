# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Per-layer, per-image trace of the Kimi-K3.1 vision path (RFC #924 item 58).

Runs the processor transcription + the strict MoonViT encoder + projector on deterministic
synthetic images with the REAL K3.1 vision weights, records a fingerprint (shape, dtype, sha256,
first divergent element) at every boundary for every image, and evaluates the ablation rows of
``rl_engine.contracts.diagnostics.k31_moonvit``.

The strict GEMM contract (cuBLASLt no-split-K) needs ``CUBLAS_WORKSPACE_CONFIG=:16:8`` and
``CUBLASLT_WORKSPACE_SIZE=1`` before CUDA initialises; ``main`` sets them for itself.

    python -m rl_engine.validation.k31_vision.moonvit_trace --weights DIR --out results.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np
import torch

from rl_engine.contracts.diagnostics.k31_moonvit import ABLATION_ROWS, AblationRow
from rl_engine.contracts.operators.k31_moonvit import GEMM_ENV, StrictConfig
from rl_engine.reference.multimodal.moonvit3d import (
    MediaProcConfig,
    MoonViTConfig,
    PreparedImage,
    ResizeConfig,
    load_vision_weights,
    navit_resize_config,
    prepare_image,
    processor_pixel_values,
    vision_reference,
)

#: Tensors of images up to this many rows are kept for first-divergent-element reports.
KEEP_TENSOR_ROWS = 8192


# ---------------------------------------------------------------------------------------------
# deterministic synthetic images
# ---------------------------------------------------------------------------------------------


def synth_image(height: int, width: int, seed: int) -> np.ndarray:
    """Smooth gradients + seeded noise, uint8 ``[H, W, 3]`` (RGB)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    base = np.stack(
        [
            xx * 255 // max(width - 1, 1),
            yy * 255 // max(height - 1, 1),
            (xx + yy) * 255 // max(height + width - 2, 1),
        ],
        -1,
    )
    noise = rng.integers(0, 40, (height, width, 3))
    return (base // 2 + noise).astype(np.uint8)


@dataclass(frozen=True)
class ImageCase:
    name: str
    prepared: PreparedImage
    source_hw: tuple[int, int]
    note: str
    from_processor: bool = True


#: (name, (height, width), note). Sizes follow the processor rules: min, odd rounding, aspect,
#: the side limit (512 patches), and a square.
IMAGE_SET: tuple[tuple[str, tuple[int, int], str], ...] = (
    ("min_1x1", (1, 1), "min size: padded 27+27 px to one 2x2 patch group"),
    ("tiny_28x28", (28, 28), "exactly one merge group, no padding"),
    ("odd_37x100", (37, 100), "odd size: pad 19 rows / 12 cols"),
    ("odd_513x1023", (513, 1023), "odd size: pad 19 rows / 13 cols"),
    ("portrait_2000x37", (2000, 37), "tall aspect"),
    ("sideclamp_100x20000", (100, 20000), "side limit: width clamps to 512 patches (7168 px)"),
    ("vga_480x640", (480, 640), "4:3, pad 24 rows / 4 cols"),
    ("square_448x448", (448, 448), "multiple of 28, no padding"),
)


def build_image_set(
    media: MediaProcConfig = MediaProcConfig(), include_multiframe: bool = True
) -> list[ImageCase]:
    cases = []
    for i, (name, (h, w), note) in enumerate(IMAGE_SET):
        prepared = prepare_image(synth_image(h, w, 1000 + i), media)
        cases.append(ImageCase(name, prepared, (h, w), note))
    if include_multiframe:
        # The released processor only builds images (t == 1). The encoder supports t > 1
        # (time weight + temporal mean); a 3-frame grid is fed straight in as a capability probe.
        rng = np.random.default_rng(77)
        pix = rng.integers(0, 256, (3, 112, 112, 3), dtype=np.uint8)
        grid = (3, 8, 8)
        prepared = PreparedImage(pix, grid, ResizeConfig(16, 112, 112, 0, 0), (112, 112))
        cases.append(
            ImageCase(
                "multiframe_t3_112x112", prepared, (112, 112), "t=3 grid, no processor", False
            )
        )
    return cases


def placeholder_check(
    cases: Sequence[ImageCase], media: MediaProcConfig = MediaProcConfig()
) -> list[dict[str, Any]]:
    """Soft-token count of the encoder vs the processor's ``num_tokens`` placeholder expansion."""
    rows = []
    for c in cases:
        if not c.from_processor:
            continue
        h, w = c.source_hw
        rc = navit_resize_config(w, h, media)
        t, gh, gw = c.prepared.grid_thw
        rows.append(
            {
                "image": c.name,
                "source_wh": [w, h],
                "grid_thw": [t, gh, gw],
                "processor_num_tokens": rc.num_tokens,
                "encoder_soft_tokens": (gh // 2) * (gw // 2),
                "prompt": (
                    f"<|media_begin|>image {w}x{h}<|media_content|><|media_pad|><|media_end|>"
                ),
                "match": rc.num_tokens == (gh // 2) * (gw // 2),
            }
        )
    return rows


# ---------------------------------------------------------------------------------------------
# fingerprints
# ---------------------------------------------------------------------------------------------


def _bytes(t: torch.Tensor) -> bytes:
    return t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()


def sha(t: torch.Tensor) -> str:
    return hashlib.sha256(_bytes(t)).hexdigest()


@dataclass
class StageRecord:
    shape: tuple[int, ...]
    dtype: str
    sha256: str
    tensor: Optional[torch.Tensor]


Records = dict[int, dict[str, StageRecord]]  # image index -> stage -> record


def _make_hook(order: Sequence[int], records: Records, keep: dict[int, bool]):
    def hook(stage: str, x: torch.Tensor, ranges: Sequence[tuple[int, int]]) -> None:
        for slot, (r0, r1) in enumerate(ranges):
            img = order[slot]
            part = x[r0:r1]
            rec = StageRecord(
                tuple(part.shape),
                str(part.dtype).replace("torch.", ""),
                sha(part),
                part.cpu().clone() if keep[img] else None,
            )
            records.setdefault(img, {})[stage] = rec

    return hook


def run_pack(enc, cases: Sequence[ImageCase], order: Sequence[int], conf: StrictConfig) -> Records:
    """Encode ``cases[order[0]], cases[order[1]], ...`` as ONE pack; records per original index."""
    images = [cases[i].prepared for i in order]
    records: Records = {}
    keep = {
        i: images[k].grid_thw[0] * images[k].grid_thw[1] * images[k].grid_thw[2] <= KEEP_TENSOR_ROWS
        for k, i in enumerate(order)
    }
    enc.encode_images(images, conf, hook=_make_hook(order, records, keep))
    return records


def run_per_request(enc, cases: Sequence[ImageCase], conf: StrictConfig) -> Records:
    out: Records = {}
    for i in range(len(cases)):
        out.update(run_pack(enc, cases, [i], conf))
    return out


def first_divergence(a: StageRecord, b: StageRecord) -> Optional[dict[str, Any]]:
    """Index (row, col) and values of the first differing element, or None when identical."""
    if a.sha256 == b.sha256 and a.shape == b.shape:
        return None
    out: dict[str, Any] = {"shape_a": list(a.shape), "shape_b": list(b.shape)}
    if a.tensor is None or b.tensor is None or a.shape != b.shape:
        out["element"] = "n/a (digest only)"
        return out
    diff = (a.tensor.view(torch.int16) != b.tensor.view(torch.int16)).flatten().nonzero()
    flat = int(diff[0].item())
    cols = a.shape[-1]
    out["element"] = [flat // cols, flat % cols]
    out["value_a"] = float(a.tensor.flatten()[flat].float())
    out["value_b"] = float(b.tensor.flatten()[flat].float())
    out["num_differing"] = int(diff.numel())
    return out


def compare_records(
    a: Records, b: Records, images: Optional[Sequence[int]] = None
) -> dict[str, Any]:
    """Per-image: first divergent stage and element, number of divergent stages."""
    per_image = {}
    total_div = 0
    for img in sorted(images if images is not None else a):
        stages = list(a[img])
        div = [s for s in stages if first_divergence(a[img][s], b[img][s]) is not None]
        total_div += len(div)
        entry: dict[str, Any] = {"stages": len(stages), "divergent_stages": len(div)}
        if div:
            entry["first_divergent_stage"] = div[0]
            entry["first_divergence"] = first_divergence(a[img][div[0]], b[img][div[0]])
        per_image[img] = entry
    return {"divergent_stage_images": total_div, "per_image": per_image}


# ---------------------------------------------------------------------------------------------
# rows
# ---------------------------------------------------------------------------------------------


class RowRunner:
    """Evaluates the ablation rows, caching identical (composition, config) runs."""

    def __init__(self, enc, cases: Sequence[ImageCase]):
        self.enc, self.cases = enc, list(cases)
        self._cache: dict[Any, Records] = {}
        self.n_forward = 0

    def packed(self, order: Sequence[int], conf: StrictConfig, tag: str = "") -> Records:
        key = ("pack", tuple(order), conf, tag)
        if key not in self._cache:
            self._cache[key] = run_pack(self.enc, self.cases, order, conf)
            self.n_forward += 1
        return self._cache[key]

    def alone(self, conf: StrictConfig) -> Records:
        key = ("alone", conf)
        if key not in self._cache:
            self._cache[key] = run_per_request(self.enc, self.cases, conf)
            self.n_forward += len(self.cases)
        return self._cache[key]

    def run(self, row: AblationRow) -> dict[str, Any]:
        n = len(self.cases)
        tconf, rconf = StrictConfig(**row.train_kwargs()), StrictConfig(**row.rollout_kwargs())
        if row.kind == "train_vs_rollout":
            a, b = self.packed(list(range(n)), tconf), self.alone(rconf)
            images = None
        elif row.kind == "batch":
            # each image alone vs inside a pack made of that image and two neighbours
            a = self.alone(tconf)
            b: Records = {}
            for i in range(n):
                comp = [i, (i + 1) % n, (i + 3) % n]
                comp = list(dict.fromkeys(comp))
                b[i] = self.packed(comp, rconf, tag=f"c0-{i}")[i]
            images = None
        elif row.kind == "packing":
            a = self.packed(list(range(n)), tconf)
            b = self.packed(list(reversed(range(n))), rconf)
            images = None
        else:  # rerun
            a = self.packed(list(range(n)), tconf)
            b = self.packed(list(range(n)), rconf, tag="rerun")
            images = None
        cmp = compare_records(a, b, images)
        diverged = cmp["divergent_stage_images"] > 0
        ok = {"bitwise": not diverged, "drift": diverged, "report": True}[row.expect]
        return {
            "row": row.row_id,
            "axis": row.axis_id,
            "label": row.label,
            "kind": row.kind,
            "expect": row.expect,
            "train": row.train_kwargs(),
            "rollout": row.rollout_kwargs(),
            "bitwise_identical": not diverged,
            "divergent_stage_images": cmp["divergent_stage_images"],
            "images_divergent": sum(1 for v in cmp["per_image"].values() if v["divergent_stages"]),
            "images": len(cmp["per_image"]),
            "per_image": {self.cases[k].name: v for k, v in cmp["per_image"].items()},
            "ok": ok,
        }


# ---------------------------------------------------------------------------------------------
# reference drift and the cuBLAS-default subprocess control
# ---------------------------------------------------------------------------------------------


def reference_drift(enc, weights, cases: Sequence[ImageCase], cfg: MoonViTConfig) -> dict[str, Any]:
    """Strict path vs the HF-transcription reference, per image, per boundary."""
    out: dict[str, Any] = {}
    for i, c in enumerate(cases):
        if c.prepared.grid_thw[1] * c.prepared.grid_thw[2] > 4096:
            continue  # keep the (O(S^2) memory-free but slow) reference runs short
        ref_rec: dict[str, torch.Tensor] = {}
        strict_rec: dict[str, torch.Tensor] = {}
        pv, gt = processor_pixel_values([c.prepared], cfg.media)
        feats_ref, counts = vision_reference(
            weights,
            cfg,
            pv.to(enc.device),
            gt.tolist(),
            hook=lambda n, x: ref_rec.__setitem__(n, x.detach().clone()),
        )
        feats, _ = enc.encode_images(
            [c.prepared], hook=lambda n, x, r: strict_rec.__setitem__(n, x.detach().clone())
        )
        stages = {}
        for name, r in ref_rec.items():
            s = strict_rec[name].float()
            r = r.float()
            stages[name] = {
                "rel_fro": float((s - r).norm() / r.norm()),
                "max_abs": float((s - r).abs().max()),
                "bytes_differ_frac": float(
                    (strict_rec[name].view(torch.int16) != ref_rec[name].view(torch.int16))
                    .float()
                    .mean()
                ),
            }
        out[c.name] = {
            "soft_tokens": counts[0],
            "final_rel_fro": stages["projector"]["rel_fro"],
            "final_max_abs": stages["projector"]["max_abs"],
            "stages": stages,
        }
    return out


def _digests(enc, cases, conf) -> dict[str, Any]:
    n = len(cases)
    alone, packed, rev = {}, {}, {}
    for i in range(n):
        f, _ = enc.encode_images([cases[i].prepared], conf)
        alone[i] = sha(f)
    f, counts = enc.encode_images([c.prepared for c in cases], conf)
    o = 0
    for i, k in enumerate(counts):
        packed[i] = sha(f[o : o + k])
        o += k
    order = list(reversed(range(n)))
    f, counts = enc.encode_images([cases[i].prepared for i in order], conf)
    o = 0
    for i, k in zip(order, counts):
        rev[i] = sha(f[o : o + k])
        o += k
    return {"alone": alone, "packed": packed, "reversed": rev}


def cublas_default_control(weights_dir: str, small_only: bool = True) -> dict[str, Any]:
    """Negative control (a): cuBLAS default GEMMs, different batch composition.

    Runs in a CHILD process without the no-split-K environment (the env makes cuBLAS GEMMs
    workspace-free, which already removes most split-K variance); the child prints digests of the
    final features of every image alone / in the full pack / in the reversed pack.
    """
    env = {k: v for k, v in os.environ.items() if k not in GEMM_ENV}
    cmd = [
        sys.executable,
        "-m",
        "rl_engine.validation.k31_vision.moonvit_trace",
        "--child-cublas-default",
        "--weights",
        weights_dir,
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("DIGESTS ")]
    if proc.returncode != 0 or not line:
        raise RuntimeError(f"cublas-default child failed: {proc.stderr[-800:]}")
    d = json.loads(line[-1][len("DIGESTS ") :])
    names = d["names"]
    diff_pack = [names[int(i)] for i in d["alone"] if d["alone"][i] != d["packed"][i]]
    diff_rev = [names[int(i)] for i in d["alone"] if d["alone"][i] != d["reversed"][i]]
    return {
        "images": len(names),
        "alone_vs_packed_divergent": diff_pack,
        "alone_vs_reversed_divergent": diff_rev,
        "drifts": bool(diff_pack or diff_rev),
        "env": "CUBLAS_WORKSPACE_CONFIG / CUBLASLT_WORKSPACE_SIZE unset in the child",
    }


# ---------------------------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------------------------


def run_trace(
    weights_dir: str, device: str = "cuda", with_cublas_child: bool = True
) -> dict[str, Any]:
    from rl_engine.ops.multimodal.moonvit3d import K31MoonViTStrict

    cfg = MoonViTConfig.from_model_config(os.path.join(weights_dir, "config.json"))
    weights = load_vision_weights(weights_dir, cfg, device)
    enc = K31MoonViTStrict(weights, cfg, device)
    cases = build_image_set(cfg.media)
    runner = RowRunner(enc, cases)
    rows = [runner.run(r) for r in ABLATION_ROWS]
    full = runner.packed(list(range(len(cases))), StrictConfig())
    fingerprints = {
        cases[i].name: {
            s: {"shape": list(r.shape), "dtype": r.dtype, "sha256": r.sha256} for s, r in st.items()
        }
        for i, st in full.items()
    }
    result: dict[str, Any] = {
        "images": [
            {
                "name": c.name,
                "source_hw": list(c.source_hw),
                "grid_thw": list(c.prepared.grid_thw),
                "soft_tokens": c.prepared.num_soft_tokens,
                "note": c.note,
            }
            for c in cases
        ],
        "placeholder_check": placeholder_check(cases, cfg.media),
        "rows": rows,
        "reference_drift": reference_drift(enc, weights, cases, cfg),
        "fingerprints_packed_strict": fingerprints,
        "forward_passes": runner.n_forward,
    }
    if with_cublas_child:
        result["control_a_cublas_default"] = cublas_default_control(weights_dir)
    return result


def _child_cublas_default(weights_dir: str) -> None:
    from rl_engine.ops.multimodal.moonvit3d import K31MoonViTStrict

    cfg = MoonViTConfig.from_model_config(os.path.join(weights_dir, "config.json"))
    enc = K31MoonViTStrict(load_vision_weights(weights_dir, cfg, "cuda"), cfg, "cuda")
    cases = build_image_set(cfg.media)
    d = _digests(enc, cases, StrictConfig(gemm="cublas"))
    d["names"] = [c.name for c in cases]
    print("DIGESTS " + json.dumps(d))


def main(argv: Optional[Sequence[str]] = None) -> int:
    for k, v in GEMM_ENV.items():
        if "--child-cublas-default" not in (argv or sys.argv):
            os.environ.setdefault(k, v)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", default="/root/autodl-tmp/work/k31_vision")
    ap.add_argument("--out", default=None)
    ap.add_argument("--child-cublas-default", action="store_true")
    ap.add_argument("--no-child", action="store_true")
    args = ap.parse_args(argv)
    if args.child_cublas_default:
        _child_cublas_default(args.weights)
        return 0
    res = run_trace(args.weights, with_cublas_child=not args.no_child)
    text = json.dumps(res, indent=1)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
    bad = [r["row"] for r in res["rows"] if not r["ok"]]
    for r in res["rows"]:
        print(
            f"{r['row']:4s} expect={r['expect']:8s} divergent_images={r['images_divergent']}/"
            f"{r['images']} ok={r['ok']}"
        )
    print("placeholder match:", all(p["match"] for p in res["placeholder_check"]))
    print("FAILED rows:", bad)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
