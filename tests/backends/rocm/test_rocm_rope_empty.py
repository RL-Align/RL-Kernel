# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""ROCm RoPE empty-input acceptance checks."""

from __future__ import annotations

import pytest
import torch

from rl_engine.platforms.device import device_ctx

IS_ROCM = device_ctx.is_rocm
DEVICE = device_ctx.device
D = 128

pytestmark = pytest.mark.skipif(not IS_ROCM, reason="ROCm-only acceptance check")


def test_rocm_rope_empty_inputs_return_empty_outputs():
    from rl_engine.backends.rocm.rope.rope import RocmDeterministicRoPEOp

    rope = RocmDeterministicRoPEOp()
    positions_empty = torch.empty(0, dtype=torch.long, device=DEVICE)

    query = torch.empty(2, 4, 0, D, dtype=torch.bfloat16, device=DEVICE)
    key = torch.empty(2, 4, 0, D, dtype=torch.bfloat16, device=DEVICE)
    with torch.no_grad():
        query_out, key_out = rope.forward_pair(query, key, positions_empty)
    assert query_out.shape == query.shape
    assert key_out.shape == key.shape

    empty_batch = torch.empty(0, 4, 8, D, dtype=torch.bfloat16, device=DEVICE)
    assert rope(empty_batch, torch.arange(8, device=DEVICE)).shape == empty_batch.shape

    cos, sin = rope.build_position_table(8, D, device=DEVICE, theta=1_000_000.0)
    token_major = torch.empty((0, 4 * D), dtype=torch.bfloat16, device=DEVICE)
    output = rope.forward_token_major(token_major, positions_empty, cos, sin, head_dim=D)
    assert output.shape == token_major.shape
