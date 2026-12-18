# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import pytest
import torch

from rl_engine.integrations.common.stochastic_round import (
    copy_parameter_masters_,
    copy_stochastic_,
    derive_seed,
    stochastic_round,
)

pytestmark = pytest.mark.unit


def _sub_ulp_case(n: int = 4096) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    master = torch.full((n,), 0.02, dtype=torch.float32)
    # 1e-7 is far below one BF16 ulp at 0.02 (about 1.2e-4).
    updated = master - 1e-7
    baseline = torch.empty_like(master, dtype=torch.bfloat16)
    baseline.copy_(master)
    rne = torch.empty_like(baseline)
    rne.copy_(updated)
    return updated, baseline, rne


def test_derive_seed_is_stable_and_independent():
    assert derive_seed(42, 0, 0) == derive_seed(42, 0, 0)
    assert derive_seed(42, 0, 0) != derive_seed(42, 1, 0)
    assert derive_seed(42, 0, 0) != derive_seed(42, 0, 1)
    assert derive_seed(7, 3, 5) != derive_seed(8, 3, 5)
    for value in (
        derive_seed(0, 0, 0),
        derive_seed(2**31 - 1, 999, 12345),
    ):
        assert 0 < value < 2**31


def test_round_to_nearest_loses_a_sub_ulp_update():
    updated, baseline, rne = _sub_ulp_case()
    assert torch.equal(baseline, rne)
    assert torch.equal(rne, baseline)
    # The FP32 master moved, but the BF16 bytes did not.
    assert not torch.equal(updated, baseline.float())


def test_stochastic_round_keeps_sub_ulp_updates_and_is_unbiased():
    updated, _, rne = _sub_ulp_case()
    seeds = range(64)
    samples = torch.stack([stochastic_round(updated, torch.bfloat16, seed=seed) for seed in seeds])
    assert not torch.equal(samples[0], rne)
    assert (samples != rne).any()

    mean = samples.float().mean().item()
    assert abs(mean - updated.mean().item()) < 1e-6


def test_stochastic_round_is_seed_deterministic():
    updated, _, _ = _sub_ulp_case(1024)
    first = stochastic_round(updated, torch.bfloat16, seed=11)
    second = stochastic_round(updated, torch.bfloat16, seed=11)
    other = stochastic_round(updated, torch.bfloat16, seed=12)
    assert torch.equal(first, second)
    assert not torch.equal(first, other)


def test_zero_stays_zero():
    source = torch.zeros(4096, dtype=torch.float32)
    for dtype in (torch.bfloat16, torch.float16):
        for seed in range(8):
            out = stochastic_round(source, dtype, seed=seed)
            assert torch.equal(out, torch.zeros_like(out))


def test_exactly_representable_values_are_stable():
    values = torch.tensor([0.0, 1.0, -1.0, 0.5, -2.0, 0.25, 1024.0], dtype=torch.float32)
    for dtype in (torch.bfloat16, torch.float16):
        expected = values.to(dtype)
        for seed in range(16):
            assert torch.equal(stochastic_round(values, dtype, seed=seed), expected)


def test_non_finite_values_pass_through():
    source = torch.tensor([float("nan"), float("inf"), float("-inf")], dtype=torch.float32)
    out = stochastic_round(source, torch.bfloat16, seed=3)
    assert torch.isnan(out[0])
    assert torch.isinf(out[1]) and out[1] > 0
    assert torch.isinf(out[2]) and out[2] < 0


def test_copy_stochastic_matches_out_of_place():
    source = torch.full((32, 16), 0.02, dtype=torch.float32)
    expected = stochastic_round(source, torch.bfloat16, seed=5)
    dst = torch.empty_like(source, dtype=torch.bfloat16)
    returned = copy_stochastic_(dst, source, seed=5)
    assert returned is dst
    assert torch.equal(dst, expected)


def test_copy_stochastic_handles_non_contiguous_destination():
    source = torch.full((8, 4), 0.02, dtype=torch.float32)
    storage = torch.empty((4, 8), dtype=torch.bfloat16)
    dst = storage.t()
    expected = stochastic_round(source, torch.bfloat16, seed=9)
    copy_stochastic_(dst, source, seed=9)
    assert torch.equal(dst, expected)


def test_copy_stochastic_preserves_fp32_destination():
    source = torch.randn(64, dtype=torch.float32)
    dst = torch.empty_like(source)
    copy_stochastic_(dst, source, seed=1)
    assert torch.equal(dst, source)


def test_copy_stochastic_rejects_shape_mismatch():
    dst = torch.empty((4,), dtype=torch.bfloat16)
    source = torch.empty((5,), dtype=torch.float32)
    with pytest.raises(ValueError, match="shape mismatch"):
        copy_stochastic_(dst, source, seed=1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_path_keeps_sub_ulp_updates():
    try:
        import triton  # noqa: F401
    except ImportError:
        pytest.skip("Triton is unavailable")

    updated, _, rne = _sub_ulp_case()
    updated = updated.cuda()
    rne = rne.cuda()
    samples = torch.stack(
        [stochastic_round(updated, torch.bfloat16, seed=seed) for seed in range(64)]
    )
    assert (samples != rne).any()
    mean = samples.float().mean().item()
    assert abs(mean - updated.float().mean().item()) < 1e-6
    zero = stochastic_round(torch.zeros(1024, device="cuda"), torch.bfloat16, seed=1)
    assert torch.equal(zero, torch.zeros_like(zero))


def test_stochastic_round_chooses_upper_with_fractional_probability():
    lower = torch.tensor([1.0], dtype=torch.bfloat16)
    upper = torch.nextafter(lower, torch.tensor([float("inf")], dtype=torch.bfloat16))
    span = upper.float() - lower.float()
    for fraction in (0.25, 0.5, 0.75):
        value = torch.full((4096,), float(lower.float() + fraction * span))
        samples = torch.stack(
            [stochastic_round(value, torch.bfloat16, seed=seed) for seed in range(64)]
        )
        upper_share = (samples == upper).float().mean().item()
        assert abs(upper_share - fraction) < 0.02


def _bf16_bit_reference(values: torch.Tensor, uniforms: torch.Tensor) -> torch.Tensor:
    """Mirror the Triton kernel's signed-order BF16 bit algorithm."""

    bits = values.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    sign = (bits >> 31) << 31
    magnitude = bits & 0x7FFFFFFF
    finite = magnitude < 0x7F800000
    lower = (magnitude >> 16) << 16
    upper = torch.minimum(lower + 0x00010000, torch.full_like(lower, 0x7F7F0000))
    magnitude_fraction = (magnitude & 0xFFFF).double() / 65536.0
    fraction = torch.where(sign != 0, 1.0 - magnitude_fraction, magnitude_fraction)
    choose_upper = uniforms < fraction
    chosen = torch.where(
        sign != 0,
        torch.where(choose_upper, lower, upper),
        torch.where(choose_upper, upper, lower),
    )
    rounded_bits = torch.where(finite, chosen | sign, bits)
    return rounded_bits.to(torch.int32).view(torch.float32)


def _bf16_neighbour_reference(values: torch.Tensor, uniforms: torch.Tensor) -> torch.Tensor:
    nearest = values.to(torch.bfloat16)
    nearest_fp32 = nearest.float()
    upper = torch.nextafter(nearest, torch.full_like(nearest, float("inf")))
    lower = torch.nextafter(nearest, torch.full_like(nearest, float("-inf")))
    lower_value = torch.where(nearest_fp32 > values, lower, nearest)
    upper_value = torch.where(nearest_fp32 < values, upper, nearest)
    span = upper_value.float() - lower_value.float()
    fraction = torch.where(
        span > 0,
        (values - lower_value.float()) / span,
        torch.zeros_like(values),
    )
    return torch.where(uniforms < fraction, upper_value, lower_value)


def test_bf16_bit_algorithm_matches_neighbour_rounding():
    torch.manual_seed(1234)
    values = torch.cat(
        [
            torch.randn(4096) * 3,
            torch.tensor([0.0, -0.0, 1.0, -1.0, 0.5, 0.25, 1024.0], dtype=torch.float32),
            torch.randn(256) * 1e-30,
        ]
    )
    uniforms = torch.rand(values.numel())
    assert torch.equal(
        _bf16_bit_reference(values, uniforms).to(torch.bfloat16),
        _bf16_neighbour_reference(values, uniforms),
    )


def test_copy_parameter_masters_uses_seeded_sr():
    master = torch.full((4096,), 0.02, dtype=torch.float32)
    updated = master - 1e-7
    first = torch.empty_like(master, dtype=torch.bfloat16)
    second = torch.empty_like(first)
    first.copy_(master)
    second.copy_(master)

    copy_parameter_masters_(
        [first, second],
        [updated, updated],
        enabled=True,
        base_seed=17,
        step=3,
    )
    assert torch.equal(
        first,
        stochastic_round(updated, torch.bfloat16, seed=derive_seed(17, 3, 0)),
    )
    assert torch.equal(
        second,
        stochastic_round(updated, torch.bfloat16, seed=derive_seed(17, 3, 1)),
    )


def test_copy_parameter_masters_disabled_uses_rne():
    master = torch.full((128,), 0.02, dtype=torch.float32)
    updated = master - 1e-7
    parameter = torch.empty_like(master, dtype=torch.bfloat16)
    parameter.copy_(master)

    copy_parameter_masters_(
        [parameter],
        [updated],
        enabled=False,
        base_seed=17,
        step=3,
    )
    expected = torch.empty_like(parameter)
    expected.copy_(updated)
    assert torch.equal(parameter, expected)


def test_copy_parameter_masters_rejects_length_mismatch():
    with pytest.raises(ValueError):
        copy_parameter_masters_(
            [torch.empty((4,), dtype=torch.bfloat16)],
            [torch.empty((4,), dtype=torch.float32), torch.empty((4,), dtype=torch.float32)],
            enabled=True,
            base_seed=0,
            step=0,
        )
