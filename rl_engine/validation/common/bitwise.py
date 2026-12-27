# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Exact tensor comparison for byte-level kernel contracts."""

import torch


def tensor_bytes_equal(actual: torch.Tensor | None, expected: torch.Tensor | None) -> bool:
    """Compare logical tensor contents, including floating-point signed zeros."""
    if actual is None or expected is None:
        return actual is expected
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False

    if actual.device != expected.device or actual.device.type not in ("cuda", "cpu"):
        actual, expected = actual.cpu(), expected.cpu()

    actual_bytes = actual.detach().contiguous().reshape(-1).view(torch.uint8)
    expected_bytes = expected.detach().contiguous().reshape(-1).view(torch.uint8)
    return torch.equal(actual_bytes, expected_bytes)
