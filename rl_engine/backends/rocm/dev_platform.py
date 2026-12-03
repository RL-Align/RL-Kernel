# SPDX-License-Identifier: Apache-2.0
"""Platform helpers for running the ROCm DeepSeek-V4.1 Triton ops on NVIDIA GPUs.

The CUDA path exists only to develop and test the ROCm DSv4.1 model on NVIDIA GPUs. ROCm stays
the production target and its code path and bytes are unchanged: on ROCm every helper here
behaves exactly like the original ``torch.version.hip`` checks and launch kwargs.
"""

import torch

IS_ROCM = torch.version.hip is not None

ROCM_ONLY_LAUNCH_KEYS = ("waves_per_eu", "matrix_instr_nonkdim", "kpack")


def gpu_tensor_ok(t) -> bool:
    """True when ``t`` lives on a GPU device (torch uses type "cuda" for ROCm and CUDA alike)."""
    return t.device.type == "cuda"


def launch_kwargs(cfg: dict) -> dict:
    """Return ``cfg`` unchanged on ROCm; drop ROCm-only Triton launch keys elsewhere."""
    if IS_ROCM:
        return cfg
    return {k: v for k, v in cfg.items() if k not in ROCM_ONLY_LAUNCH_KEYS}
