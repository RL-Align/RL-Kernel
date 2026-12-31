# SPDX-License-Identifier: Apache-2.0
"""Packed buffer identity, byte preservation and explicit phase-cache release."""

import pytest
import torch

from rl_engine.integrations.orchestrators.verl.residency import (
    clear_qnorm_activations,
    move_model_buffers,
)


def test_registered_packed_buffers_preserve_aliases_dtype_and_parameter_identity():
    model = torch.nn.Linear(2, 2, bias=False)
    weight = model.weight
    codes = torch.tensor([0, 127, 255], dtype=torch.uint8)
    model.register_buffer("codes", codes)
    model.register_buffer("same_codes", codes)
    model.register_buffer("scale", torch.tensor([0.125], dtype=torch.float32))
    record = move_model_buffers([model], "cpu")
    assert model.codes is model.same_codes and model.weight is weight
    assert torch.equal(model.codes, codes) and model.codes.dtype == torch.uint8
    assert model.scale.dtype == torch.float32 and model.scale.item() == 0.125
    assert record["bytes"] == 0


def test_trainable_buffers_are_not_silently_detached():
    model = torch.nn.Module()
    model.register_buffer("unexpected", torch.ones(2, requires_grad=True))
    with pytest.raises(ValueError, match="must not require"):
        move_model_buffers([model], "cpu")


def test_completed_phase_releases_qnorm_last_microbatch_only():
    from rl_engine.backends.rocm.norm.qnorm_fp8 import FusedQNorm

    model = FusedQNorm(torch.nn.LayerNorm(2), 1e-6)
    model._activation = (torch.ones(2), torch.zeros(2), torch.ones(2))
    model._raw_input = torch.ones(2)
    weight = model.weight
    clear_qnorm_activations([model])
    assert model._activation is None and model._raw_input is None and model.weight is weight
