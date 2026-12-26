# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Which strict Muse Glimmer kernels this process can run: SM90 or SM100 (``KERNEL_ALIGN_SM100=1``)."""

import torch


def strict_major() -> int:
    """9 or 10 when the visible GPU and ``rl_engine._C`` both target that architecture, else 0."""

    if not torch.cuda.is_available() or getattr(torch.version, "hip", None) is not None:
        return 0
    from rl_engine.backends.cuda.gemm.seg8_gemm import seg8_sm90_available
    from rl_engine.backends.extension import sm100_build

    major = torch.cuda.get_device_capability()[0]
    if sm100_build():
        return 10 if major == 10 else 0
    return 9 if major == 9 and seg8_sm90_available() else 0
