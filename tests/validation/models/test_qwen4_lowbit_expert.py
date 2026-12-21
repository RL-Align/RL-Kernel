# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import json
import os

import pytest
import torch

from rl_engine.moe.backends.sm90_fused_mlp import PROFILE
from rl_engine.moe.contract import ORACLE_PROFILE
from rl_engine.moe.mx_format import mx_quantize
from rl_engine.moe.oracle import routed_expert_forward
from rl_engine.validation.models.qwen4_lowbit_expert import (
    _output_drift,
    _prepare_expert,
    compare_expert_weights,
    compare_sm90_expert,
)


def _inputs(hidden=128, ffn=128):
    x = torch.ones(2, hidden, dtype=torch.bfloat16)
    x[1].zero_()
    gate_up = torch.full((2 * ffn, hidden), 0.125, dtype=torch.bfloat16)
    down = torch.full((hidden, ffn), 1 / ffn, dtype=torch.bfloat16)
    return x, gate_up, down


def test_weight_payloads_include_scales_against_original_bf16():
    # x selects the first weight. A constant 1.125 down weight survives
    # E4M3 exactly, whereas E2M1 with scale 0.25 rounds it to 1.
    x = torch.zeros(1, 64, dtype=torch.bfloat16)
    x[:, 0] = 1
    gate_up = torch.zeros(64, 64, dtype=torch.bfloat16)
    gate_up[0, 0], gate_up[32, 0] = 16, 1
    down = torch.full((64, 32), 1.125, dtype=torch.bfloat16)
    report = compare_expert_weights(x, gate_up, down)
    json.dumps(report, allow_nan=False)
    count = 3 * 64 * 32
    assert report["bf16_weight_bytes"] == 2 * count
    assert report["mxfp8"]["weight_bytes"] == count + count // 32
    assert report["mxfp4"]["weight_bytes"] == count // 2 + count // 32
    assert report["mxfp8"]["changed_bf16_words"] == 0
    # Unclamped SwiGLU gives 16 after BF16 rounding. The outputs are 18 vs 16.
    assert report["mxfp4"]["changed_bf16_words"] == 64
    assert report["mxfp4"]["max_abs_error"] == report["mxfp4"]["rmse"] == 2
    assert (down == 1.125).all()


def test_weight_comparison_is_independent_of_cpu_autocast():
    rng = torch.Generator().manual_seed(923)
    inputs = [
        torch.randn(shape, generator=rng).bfloat16() for shape in ((3, 32), (64, 32), (32, 32))
    ]
    expected = compare_expert_weights(*inputs)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert compare_expert_weights(*inputs) == expected


def test_no_silent_padding_or_nonfinite_weights():
    x, gate_up, down = _inputs(ffn=33)
    with pytest.raises(ValueError, match="divisible"):
        compare_expert_weights(x, gate_up, down)
    down[0, 0] = torch.inf
    with pytest.raises(ValueError, match="non-finite"):
        compare_expert_weights(x, gate_up, down)


def test_p5_unit_route_clamps_and_requantizes():
    batch = _prepare_expert(*_inputs(ffn=256))
    assert batch.numeric_profile == ORACLE_PROFILE
    assert batch.expert_offsets.tolist() == [0, 2]
    assert batch.p_s.tolist() == [1.0, 1.0]
    assert batch.w1.elem_format == batch.w2.elem_format == "e2m1"
    result, saved = routed_expert_forward(batch)
    # Both projections yield 16, clamp to 10, then SwiGLU rounds to 100 in
    # BF16. MXFP8 rounds the tie to 96 before the down projection averages it.
    assert (saved["h_bf16"][0] == 100).all()
    assert torch.equal(result, batch.x * 96)


def test_p5_packs_transposed_activations_and_weights_for_sm90():
    x, gate_up, down = _inputs(ffn=256)
    rng = torch.Generator().manual_seed(923)
    gate_up.normal_(generator=rng)
    down.normal_(generator=rng)
    transposed = [t.T.contiguous().T for t in (x, gate_up, down)]
    assert all(not t.is_contiguous() for t in transposed)
    batch = _prepare_expert(*transposed)
    assert torch.equal(batch.x, x)
    assert mx_quantize(batch.x, "e4m3").codes.is_contiguous()
    for packed, source in ((batch.w1, gate_up), (batch.w2, down)):
        expected = mx_quantize(source.unsqueeze(0), "e2m1")
        assert packed.codes.is_contiguous() and packed.scales.is_contiguous()
        assert torch.equal(packed.codes, expected.codes)
        assert torch.equal(packed.scales, expected.scales)


def test_strided_output_drift_counts_signed_zero_as_one_word_change():
    reference = torch.tensor([[1.0, 0.0], [2.0, 3.0]], dtype=torch.bfloat16).T
    actual = reference.clone()
    actual[1, 0] = -0.0
    assert not actual.is_contiguous() and not reference.is_contiguous()
    drift = _output_drift(actual, reference)
    assert drift["changed_bf16_words"] == 1
    assert drift["max_abs_error"] == drift["rmse"] == 0


def test_reject_invalid_expert_inputs():
    x, gate_up, down = _inputs()
    with pytest.raises(TypeError, match="CPU BF16"):
        _prepare_expert(x.float(), gate_up, down)
    with pytest.raises(ValueError, match="nonempty"):
        _prepare_expert(x[:0], gate_up, down)
    with pytest.raises(ValueError, match="gate_up"):
        _prepare_expert(x, gate_up[:-1], down)
    with pytest.raises(ValueError, match="multiples of 128"):
        _prepare_expert(*_inputs(ffn=64))
    x[0, 0] = torch.nan
    with pytest.raises(ValueError, match="non-finite"):
        _prepare_expert(x, gate_up, down)


@pytest.mark.parametrize(
    "available,capability,hip",
    [(False, (9, 0), None), (True, (8, 0), None), (True, (9, 0), "6.0")],
    ids=["no-cuda", "non-sm90", "hip-gfx90a"],
)
def test_no_cpu_or_other_gpu_fallback(monkeypatch, available, capability, hip):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: capability)
    monkeypatch.setattr(torch.version, "hip", hip)
    with pytest.raises(RuntimeError, match="SM90 CUDA device"):
        compare_sm90_expert(*_inputs())


@pytest.mark.skipif(os.getenv("RL_KERNEL_TEST_QW4_SM90") != "1", reason="opt-in SM90 test")
def test_sm90_against_p5_oracle():
    report = compare_sm90_expert(*_inputs())
    json.dumps(report, allow_nan=False)
    assert report["comparison_only"] is True
    assert report["reference_profile"] == ORACLE_PROFILE
    assert report["candidate_profile"] == PROFILE
    assert report["output_elements"] == 256
    assert report["changed_bf16_words"] == 0
    assert report["max_abs_error"] == report["rmse"] == 0
