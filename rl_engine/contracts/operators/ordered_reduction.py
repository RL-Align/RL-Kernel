# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Shared ordering enum for the PyTorch and Triton reductions."""

from enum import Enum


class ReductionOrdering(str, Enum):
    """Each strategy PR adds its member alongside its PyTorch and Triton implementations."""

    COLUMN_FOLD_256 = "COLUMN_FOLD_256"
