# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Vidu S3 test settings: tiny CPU fixtures run 100x faster on a few threads."""

from __future__ import annotations

import pytest
import torch


@pytest.fixture(autouse=True)
def _few_cpu_threads():
    prev = torch.get_num_threads()
    torch.set_num_threads(min(prev, 4))
    yield
    torch.set_num_threads(prev)


def fa4_available() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        from rl_engine.models.vidu_s3.joint_attention import fa4_core

        fa4_core()
    except Exception:
        return False
    return True
