# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Child process of ablation M1: the trainer ViT with DEFAULT cuBLAS GEMMs.

The strict GEMM contract needs ``CUBLAS_WORKSPACE_CONFIG=:16:8`` / ``CUBLASLT_WORKSPACE_SIZE=1``
before CUDA starts (it disables split-K). Inside a strict process the default cuBLAS path is then
already no-split-K, so the control only drifts when those variables are absent: this module runs in
a child process WITHOUT them (as the #973 control does), encodes the images of a fixture in one
packed pass with ``StrictConfig(gemm="cublas")`` and saves the features.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from typing import Dict

import torch

SPECS = {"ws1": ("WS1_SPECS", 11)}


def run_child(spec: str, out: str) -> Dict[str, Dict[int, torch.Tensor]]:
    env = {k: v for k, v in os.environ.items()
           if k not in ("CUBLAS_WORKSPACE_CONFIG", "CUBLASLT_WORKSPACE_SIZE")}  # fmt: skip
    cmd = [sys.executable, "-m", "rl_engine.validation.k31_mm_rl.vit_child", "--spec", spec,
           "--out", out]  # fmt: skip
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, cwd=os.getcwd())
    if p.returncode != 0:
        raise RuntimeError(f"cuBLAS-default child failed: {p.stderr[-1500:]}")
    raw = torch.load(out)
    return {m: {int(k): v.cuda() for k, v in d.items()} for m, d in raw.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="ws1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if "CUBLAS_WORKSPACE_CONFIG" in os.environ or "CUBLASLT_WORKSPACE_SIZE" in os.environ:
        raise SystemExit("child must run without the strict cuBLAS workspace variables")
    from rl_engine.contracts.operators.k31_moonvit import StrictConfig
    from rl_engine.validation.k31_mm_rl import data as D
    from rl_engine.validation.k31_mm_rl.vision import VisionStack

    name, seed = SPECS[a.spec]
    window = D.SamplingContext().window
    cache: dict = {}
    prompts = [
        D.build_prompt(s, window, seed + i, image_cache=cache)
        for i, s in enumerate(getattr(D, name))
    ]
    images, keys, k = [], [], 0
    for p in prompts:
        for im in p.images:
            images.append(im)
            keys.append(k)
            k += 1
    vs = VisionStack()
    feats, counts = vs.encode(images, StrictConfig(gemm="cublas"), keys, None)
    packed = {k: b.cpu() for k, b in zip(keys, torch.split(feats, counts))}
    alone = {}
    for k, im in zip(keys, images):
        f, _ = vs.encode([im], StrictConfig(gemm="cublas"), [k], None)
        alone[k] = f.cpu()
    torch.save({"packed": packed, "alone": alone}, a.out)


if __name__ == "__main__":
    main()
