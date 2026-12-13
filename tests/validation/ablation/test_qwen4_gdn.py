# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.validation.ablation.qwen4_gdn import Trace, _verify, run

pytestmark = pytest.mark.unit


def test_state_precision_is_distinct_from_chunk_and_handoff():
    small = GDNContract(1, 2, 32, 16, scale=32**-0.5)
    result = run("cpu", contract=small)
    assert result["bf16_vs_fp32"]["output_mismatches"] > 0
    for profile in result["profiles"].values():
        assert profile["chunk_handoff_isolation_bitwise"]
        for drift in profile["drop_at_decode"].values():
            assert drift["first_sample_token"] == [0, 9]


def test_equal_outputs_cannot_hide_state_leakage():
    t = torch.zeros(2, 1, 1, 1)
    ref = Trace(t, t, t)
    changed = t.clone()
    changed[1] = -0.0
    with pytest.raises(AssertionError, match="recurrent differs"):
        _verify(ref, ref._replace(recurrent=changed), "packed")
