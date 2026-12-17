# SPDX-License-Identifier: Apache-2.0

import pytest

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.validation.ablation import qwen4_gdn as gdn

pytestmark = pytest.mark.unit
SMALL = GDNContract(1, 2, 32, 16, scale=32**-0.5)


def test_torch_checks_state_precision_and_bank_copy():
    result = gdn.run("cpu", contract=SMALL)
    assert result["prefill"] == "rectangular_token_steps"
    assert result["handoff_case"] == "copy_banks_between_steps"
    assert result["recurrent_call_lengths"] == [1]
    assert "chunk_sizes" not in result
    assert result["bf16_vs_fp32"]["output_mismatches"] > 0
    for profile in result["profiles"].values():
        for drift in profile["drop_at_handoff"].values():
            assert drift["first_sample_token"] == [0, 9]


def test_equal_outputs_cannot_hide_state_leakage(monkeypatch):
    original = gdn._run

    def corrupt_handoff(*args, **kwargs):
        result = original(*args, **kwargs)
        if kwargs.get("handoff") is not None:
            result.recurrent[1].add_(1)
        return result

    monkeypatch.setattr(gdn, "_run", corrupt_handoff)
    with pytest.raises(AssertionError, match="copy_banks_between_steps: recurrent differs"):
        gdn.run("cpu", contract=SMALL)
