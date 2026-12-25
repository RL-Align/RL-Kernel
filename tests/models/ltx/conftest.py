# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Shared setup of the LTX-2.5 tests."""

import pytest
import torch


@pytest.fixture(scope="session", autouse=True)
def _discard_first_cos_and_sin():
    """With PyTorch 2.13 on the CPU, the first vector-math call of a process can be partly wrong.

    It was seen with several threads, for ``cos`` (off by 1.5e-4), ``sin``, ``exp``, ``sqrt`` and
    others, and only in some processes, so a test cannot prove that this call is needed. Processes
    that a test starts do not run this fixture.
    """
    x = torch.ones(1 << 20)
    x.cos(), x.sin()
