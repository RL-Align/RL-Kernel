# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Shared setup of the LTX-2.5 tests."""

import pytest
import torch


@pytest.fixture(scope="session", autouse=True)
def _discard_first_cos_and_sin():
    """With PyTorch 2.13 on the CPU, part of the first ``cos`` of a process can be off by 1.5e-4.

    This happens only in some processes, so a test cannot prove that this call is needed.
    """
    x = torch.ones(1 << 20)
    x.cos(), x.sin()
