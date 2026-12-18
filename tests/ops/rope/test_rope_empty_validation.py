# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU-safe shape validation checks for the RoPE empty-input paths."""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.cuda.rope.rope import _validate_rope_inputs


def test_validation_rejects_bad_empty_shapes():
    empty = torch.empty(0, 4, 8, 8)
    with pytest.raises(ValueError, match="incompatible"):
        _validate_rope_inputs(empty, torch.zeros(1, 8, dtype=torch.long))
    with pytest.raises(ValueError, match="even"):
        _validate_rope_inputs(torch.empty(0, 4, 8, 7), torch.empty(0, dtype=torch.long))
    with pytest.raises(ValueError, match="incompatible"):
        _validate_rope_inputs(torch.empty(2, 4, 8, 8), torch.empty(0, dtype=torch.long))
    with pytest.raises(ValueError, match="incompatible with empty seq length 0"):
        _validate_rope_inputs(torch.empty(8, 8), torch.empty(0, dtype=torch.long))
    with pytest.raises(ValueError, match="incompatible"):
        _validate_rope_inputs(torch.empty(2, 4, 8, 64), torch.zeros(4, dtype=torch.long))
    with pytest.raises(ValueError, match="incompatible"):
        _validate_rope_inputs(torch.empty(2, 4, 0, 64), torch.zeros(8, dtype=torch.long))
    with pytest.raises(ValueError, match="incompatible"):
        _validate_rope_inputs(torch.empty(0, 4, 8, 64), torch.empty(0, dtype=torch.long))


def test_validation_accepts_valid_empty_shapes():
    _validate_rope_inputs(torch.empty(0, 4, 8, 8), torch.zeros(8, dtype=torch.long))
    _validate_rope_inputs(torch.empty(2, 4, 0, 8), torch.empty(0, dtype=torch.long))
    _validate_rope_inputs(torch.empty(2, 4, 8, 64), torch.zeros(1, dtype=torch.long))


def test_rocm_paired_empty_sequence_with_cached_inv_freq():
    from rl_engine.backends.rocm.rope.rope import _forward_rope_pair

    query = torch.empty(2, 4, 0, 64, dtype=torch.bfloat16)
    key = torch.empty(2, 4, 0, 64, dtype=torch.bfloat16)
    positions = torch.empty(0, dtype=torch.long)
    inv_freq = 1.0 / (1e6 ** (torch.arange(0, 32, dtype=torch.float32) / 32))

    query_out, key_out, cos, sin = _forward_rope_pair(query, key, positions, 1e6, inv_freq=inv_freq)

    assert query_out.shape == query.shape
    assert key_out.shape == key.shape
    assert cos.shape == sin.shape == (0, 32)


def test_rope_reference_supports_flat_and_1d_layouts():
    from tests.backends.cuda.test_operator_regression import _rope_reference

    positions = torch.arange(8, dtype=torch.long)
    flat_x = torch.randn(16, 64)
    flat_out = _rope_reference(flat_x, positions, 1e7, 64)
    batched_out = _rope_reference(flat_x.reshape(2, 1, 8, 64), positions, 1e7, 64).reshape(16, 64)
    assert torch.equal(flat_out, batched_out)

    one_d = torch.randn(64)
    assert torch.equal(
        _rope_reference(one_d, torch.zeros(1, dtype=torch.long), 1e7, 64),
        one_d.double(),
    )
