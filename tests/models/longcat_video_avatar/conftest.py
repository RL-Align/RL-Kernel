# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Devices of the LongCat-Video-Avatar 1.6 model tests."""

import pytest
import torch


@pytest.fixture
def card():
    """Any CUDA card. A strict record also needs a profile entry for it."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return torch.device("cuda")


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    """The CPU, and the card if there is one."""
    if request.param == "cuda":
        return request.getfixturevalue("card")
    return torch.device("cpu")
