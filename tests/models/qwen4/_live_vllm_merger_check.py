# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Subprocess entry: live vLLM ``Qwen3_VisionPatchMerger`` @ TP=1 vs RL-Kernel.

Run with the vLLM env interpreter (not the repo base conda), e.g.::

    RL_KERNEL_VLLM_PYTHON=/path/to/vllm/bin/python \\
      $RL_KERNEL_VLLM_PYTHON tests/models/qwen4/_live_vllm_merger_check.py

Exit 0 on bitwise match; non-zero on failure. Prints a one-line status.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> int:
    repo = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repo))

    # Torch wheels ship CUDA 13 runtime under site-packages/nvidia/cu13/lib.
    try:
        import torch  # noqa: F401

        import torch as _torch

        site = Path(_torch.__file__).resolve().parent.parent
        cu13 = site / "nvidia" / "cu13" / "lib"
        if cu13.is_dir():
            os.environ["LD_LIBRARY_PATH"] = (
                f"{cu13}{os.pathsep}{os.environ.get('LD_LIBRARY_PATH', '')}"
            )
    except Exception as exc:  # pragma: no cover - probe only
        print(f"FAIL torch import: {exc}", flush=True)
        return 2

    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", os.environ.get("RL_KERNEL_VLLM_MASTER_PORT", "29611"))

    import torch
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.model_executor.models.qwen3_vl import Qwen3_VisionPatchMerger

    from rl_engine.models.qwen4.vision_merger import Qwen4VisionPatchMerger

    backend = "gloo"
    init_distributed_environment(world_size=1, rank=0, local_rank=0, backend=backend)
    try:
        with set_current_vllm_config(VllmConfig()):
            initialize_model_parallel(
                tensor_model_parallel_size=1, pipeline_model_parallel_size=1
            )
            live = Qwen3_VisionPatchMerger(
                d_model=2048,
                context_dim=1152,
                spatial_merge_size=2,
                use_postshuffle_norm=False,
                prefix="merger",
            )
            torch.manual_seed(17)
            ours = Qwen4VisionPatchMerger(frozen=True).eval()
            with torch.no_grad():
                live.norm.weight.copy_(ours.norm.weight)
                live.norm.bias.copy_(ours.norm.bias)
                live.linear_fc1.weight.copy_(ours.linear_fc1.weight)
                live.linear_fc1.bias.copy_(ours.linear_fc1.bias)
                live.linear_fc2.weight.copy_(ours.linear_fc2.weight)
                live.linear_fc2.bias.copy_(ours.linear_fc2.bias)
                x = torch.randn(16, 1152, dtype=torch.float32)
                y_ours = ours(x)
                y_live = live(x)
            if not torch.equal(y_ours, y_live):
                diff = float((y_ours - y_live).abs().max())
                print(f"FAIL bitwise mismatch max_abs={diff}", flush=True)
                return 1
            print(
                f"PASS live vLLM Qwen3_VisionPatchMerger TP=1 bitwise "
                f"(vllm ok; shape={tuple(y_ours.shape)})",
                flush=True,
            )
            return 0
    finally:
        try:
            destroy_model_parallel()
        except Exception:
            pass
        try:
            destroy_distributed_environment()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
