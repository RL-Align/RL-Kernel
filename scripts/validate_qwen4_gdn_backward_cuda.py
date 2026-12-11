# SPDX-License-Identifier: Apache-2.0
"""Run from repository root; fail rather than report success on CPU-only hosts."""

import subprocess
import sys

import torch

if not torch.cuda.is_available() or torch.version.hip is not None:
    raise SystemExit("NVIDIA CUDA is required; no qualification was performed.")
import triton  # noqa: E402

print(
    {
        "torch": torch.__version__,
        "triton": triton.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
    },
    flush=True,
)
raise SystemExit(
    subprocess.call(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-rs",
            "tests/reference/linear_attn/test_qwen4_gdn_cuda.py",
        ]
    )
)
