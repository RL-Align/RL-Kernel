# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Model-independent checks for paired native measurements."""

import pytest
import torch
import torch.nn.functional as F

from rl_engine.validation.models.native_reference import (
    check_sdpa_backends,
    differences,
    profile_sdpa,
)

pytestmark = pytest.mark.unit


def test_differences_requires_aligned_tensors():
    observed = {"q": torch.ones(1, 3)}
    assert differences(observed, {"q": torch.zeros(1, 3)}) == {"q": 1.0}
    with pytest.raises(ValueError, match="unpaired"):
        differences(observed, {"k": torch.ones(1, 3)})
    with pytest.raises(ValueError, match="q:"):
        differences(observed, {"q": torch.ones(3)})


def test_profile_sdpa_counts_the_lowered_operator():
    x = torch.ones(1, 1, 2, 8)
    out, calls = profile_sdpa(lambda: F.scaled_dot_product_attention(x, x, x), expected_calls=1)
    torch.testing.assert_close(out, x)
    with pytest.raises(ValueError, match="expected 1 SDPA"):
        check_sdpa_backends(calls, expected_calls=1, allowed_backends=set())
