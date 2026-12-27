# SPDX-License-Identifier: Apache-2.0
"""Shared configuration without coupling independent accuracy and ordered references."""

import inspect

import pytest
import torch

from rl_engine.contracts.operators.softcapped_selected_logprob import (
    SUPPORTED_DTYPES,
    TILE_SIZE,
    validate_inputs,
    validate_softcap,
)
from rl_engine.reference.logprob import softcapped_selected_logprob as reference


def test_shared_defaults_preserve_the_operator_interface():
    """Keep softcap explicit and the reference tile width in sync with Triton."""
    assert SUPPORTED_DTYPES == (torch.float16, torch.bfloat16, torch.float32)
    assert TILE_SIZE == 1024
    assert reference.validate_inputs is validate_inputs
    assert reference.TILE_SIZE == TILE_SIZE
    for fn in (
        reference.NativeSoftcappedSelectedLogprobOp.forward,
        reference.softcapped_selected_logprob,
    ):
        assert inspect.signature(fn).parameters["softcap"].default is inspect.Parameter.empty
    for ordered_function in (reference.ordered_exp_sum, reference.ordered_forward):
        assert inspect.signature(ordered_function).parameters["tile_size"].default == TILE_SIZE


@pytest.mark.parametrize("tile_size", (0, -1, 3, 24, 1023))
def test_ordered_reference_rejects_invalid_width(tile_size):
    with pytest.raises(ValueError, match="tile_size must be a positive power of two"):
        reference.ordered_exp_sum(torch.ones(1, 1), tile_size=tile_size)


@pytest.mark.parametrize("tile_size", tuple(1 << exponent for exponent in range(14)))
def test_ordered_reference_accepts_power_of_two_widths(tile_size):
    partials, total = reference.ordered_exp_sum(torch.ones(1, tile_size + 1), tile_size=tile_size)
    assert partials.tolist() == [[tile_size, 1]]
    assert total.item() == tile_size + 1


@pytest.mark.parametrize("softcap", (0.0, -1.0, float("nan"), float("inf"), 1e-50, 100.0))
def test_softcap_rejects_unsafe_values(softcap):
    with pytest.raises(ValueError, match="softcap"):
        validate_softcap(softcap, 1)


def test_softcap_range_depends_on_vocabulary():
    for cap in (1.0, 17.3, 20.0, 30.0, 50.0):
        validate_softcap(cap, 262144)
    validate_softcap(80.0, 1)
    with pytest.raises(ValueError, match="V=32768.*FP32 exp/sum range"):
        validate_softcap(80.0, 32768)
