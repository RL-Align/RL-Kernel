# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Devices of the LongCat-Video-Avatar 1.6 model tests."""

import os

import pytest
import torch

from rl_engine.validation.models.longcat_video_avatar.strict_profile import (
    StrictProfileError,
    current_profile_id,
)


@pytest.fixture
def card():
    """Any CUDA card. A strict record also needs a profile entry for it."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return torch.device("cuda")


@pytest.fixture
def profile_id(card):
    """The strict profile of the card."""
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":  # cuBLAS has read it by now
        pytest.skip("start pytest with CUBLAS_WORKSPACE_CONFIG=:4096:8")
    try:
        return current_profile_id()
    except StrictProfileError as error:
        pytest.skip(str(error))


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    """The CPU, and the card if there is one."""
    if request.param == "cuda":
        return request.getfixturevalue("card")
    return torch.device("cpu")
