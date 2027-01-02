# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import hashlib

import pytest
import torch

import rl_engine.integrations.common.stochastic_round as sr_module
from rl_engine.integrations.common.stochastic_round import (
    UPDATE_MANIFEST_SCHEMA,
    adapter_checksum,
    copy_parameter_masters_,
    copy_stochastic_,
    derive_seed,
    parameter_offsets,
    rounding_route,
    stochastic_round,
)

pytestmark = pytest.mark.unit


def _raw_sha256(tensor: torch.Tensor) -> str:
    raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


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
    provenance = {}
    copy_stochastic_(dst, source, seed=1, provenance=provenance)
    assert torch.equal(dst, source)
    assert provenance["route"] == "rne"
    assert "torch.float32" in provenance["reason"]


def test_copy_stochastic_records_fallback_route_and_reason():
    source = torch.full((64,), 0.02, dtype=torch.float32)
    dst = torch.empty_like(source, dtype=torch.bfloat16)
    provenance = {}
    copy_stochastic_(dst, source, seed=3, provenance=provenance)
    assert provenance["route"] == "fallback"
    assert "triton" in provenance["reason"]


def test_stochastic_round_records_non_low_precision_rne_route():
    source = torch.randn(16, dtype=torch.float32)
    provenance = {}
    out = stochastic_round(source, torch.float32, seed=3, provenance=provenance)
    assert torch.equal(out, source)
    assert provenance == {
        "route": "rne",
        "reason": "destination dtype torch.float32 is not bfloat16 or float16",
    }


def test_empty_copy_records_no_rounding_route():
    provenance = {}
    dst = torch.empty(0, dtype=torch.bfloat16)
    copy_stochastic_(
        dst,
        torch.empty(0, dtype=torch.float32),
        seed=1,
        provenance=provenance,
    )
    assert provenance["route"] == "none"


def test_fallback_generator_failure_records_explicit_rne_route(monkeypatch):
    def unavailable_generator(*args, **kwargs):
        raise RuntimeError("no generator")

    monkeypatch.setattr(sr_module.torch, "Generator", unavailable_generator)
    source = torch.full((32,), 0.02, dtype=torch.float32)
    provenance = {}
    out = stochastic_round(source, torch.bfloat16, seed=5, provenance=provenance)
    assert provenance["route"] == "rne"
    assert "fallback generator unavailable" in provenance["reason"]
    expected = torch.empty_like(source, dtype=torch.bfloat16)
    expected.copy_(source)
    assert torch.equal(out, expected)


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_manifest_uses_triton_route_and_offsets():
    try:
        import triton  # noqa: F401
    except ImportError:
        pytest.skip("Triton is unavailable")

    masters = [
        torch.full((4096,), 0.02, dtype=torch.float32, device="cuda"),
        torch.full((2048,), 0.02, dtype=torch.float32, device="cuda"),
    ]
    updated = [master - 1e-7 for master in masters]
    parameters = [torch.zeros_like(master, dtype=torch.bfloat16) for master in masters]
    manifest = copy_parameter_masters_(
        parameters,
        updated,
        enabled=True,
        base_seed=5,
        step=2,
        names=["a.lora_A", "a.lora_B"],
    )
    assert manifest["rounding"] == "stochastic"
    assert manifest["route"] == "triton"
    assert manifest["checksum"] == adapter_checksum(parameters)
    assert rounding_route(torch.device("cuda")) == "triton"
    for index, entry in enumerate(manifest["parameters"]):
        assert entry["route"] == "triton"
        assert entry["rounding"] == "stochastic"
        assert entry["reason"] == ""
        assert entry["param_offset"] == [0, 4096][index]
        assert entry["sha256"] == _raw_sha256(parameters[index])

    expected = stochastic_round(
        updated[1], torch.bfloat16, seed=derive_seed(5, 2, 1), param_offset=4096
    )
    assert torch.equal(parameters[1], expected)
    other_offset = stochastic_round(
        updated[1], torch.bfloat16, seed=derive_seed(5, 2, 1), param_offset=0
    )
    assert not torch.equal(parameters[1], other_offset)

    provenance = {}
    copy_stochastic_(
        parameters[0],
        updated[0],
        seed=derive_seed(5, 2, 0),
        param_offset=0,
        provenance=provenance,
    )
    assert provenance == {"route": "triton", "reason": ""}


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
    rounded = torch.where(uniforms < fraction, upper_value, lower_value)
    finite_bracket = torch.where(torch.isfinite(lower_value.float()), lower_value, upper_value)
    return torch.where(torch.isfinite(span), rounded, finite_bracket)


def test_bf16_bit_algorithm_matches_neighbour_rounding():
    torch.manual_seed(1234)
    values = torch.cat(
        [
            torch.randn(4096) * 3,
            torch.tensor(
                [
                    0.0,
                    -0.0,
                    1.0,
                    -1.0,
                    0.5,
                    0.25,
                    2.0,
                    1024.0,
                    float(torch.finfo(torch.bfloat16).max),
                    -float(torch.finfo(torch.bfloat16).max),
                    3.39e38,
                    -3.39e38,
                    float(torch.finfo(torch.float32).max),
                    -float(torch.finfo(torch.float32).max),
                    1e-40,
                    -1e-40,
                    9.1835496e-41,
                    -9.1835496e-41,
                ],
                dtype=torch.float32,
            ),
            torch.randn(256) * 1e-30,
        ]
    )
    uniforms = torch.rand(values.numel())
    assert torch.equal(
        _bf16_bit_reference(values, uniforms).to(torch.bfloat16),
        _bf16_neighbour_reference(values, uniforms),
    )


def test_stochastic_round_saturates_beyond_destination_max():
    source = torch.tensor([65510.0, -65510.0, 70000.0, -70000.0], dtype=torch.float32)
    out = stochastic_round(source, torch.float16, seed=3)
    assert torch.equal(out.abs(), torch.full_like(out, 65504.0))


def test_copy_parameter_masters_uses_seeded_sr():
    master = torch.full((4096,), 0.02, dtype=torch.float32)
    updated = master - 1e-7
    first = torch.empty_like(master, dtype=torch.bfloat16)
    second = torch.empty_like(first)
    first.copy_(master)
    second.copy_(master)

    manifest = copy_parameter_masters_(
        [first, second],
        [updated, updated],
        enabled=True,
        base_seed=17,
        step=3,
    )
    assert torch.equal(
        first,
        stochastic_round(updated, torch.bfloat16, seed=derive_seed(17, 3, 0), param_offset=0),
    )
    assert torch.equal(
        second,
        stochastic_round(updated, torch.bfloat16, seed=derive_seed(17, 3, 1), param_offset=4096),
    )
    assert manifest["step"] == 3
    assert manifest["seed"] == 17
    assert manifest["rounding"] == "stochastic"
    assert [entry["param_offset"] for entry in manifest["parameters"]] == [0, 4096]
    assert [entry["seed"] for entry in manifest["parameters"]] == [
        derive_seed(17, 3, 0),
        derive_seed(17, 3, 1),
    ]


def test_copy_parameter_masters_manifest_records_provenance_and_checksum():
    masters = [
        torch.full((64,), 0.02, dtype=torch.float32),
        torch.full((3, 32), 0.5, dtype=torch.float32),
        torch.full((5, 7), -0.25, dtype=torch.float32),
    ]
    updated = [master - 1e-7 for master in masters]
    parameters = [torch.zeros_like(master, dtype=torch.bfloat16) for master in masters]
    names = ["a.lora_A", "a.lora_B", "b.lora_A"]
    manifest = copy_parameter_masters_(
        parameters,
        updated,
        enabled=True,
        base_seed=42,
        step=7,
        names=names,
    )
    assert manifest["schema_version"] == UPDATE_MANIFEST_SCHEMA
    assert manifest["step"] == 7
    assert manifest["seed"] == 42
    assert manifest["rounding"] == "stochastic"
    assert manifest["route"] == "fallback"
    assert [entry["param_offset"] for entry in manifest["parameters"]] == [0, 64, 160]
    for index, (parameter, entry) in enumerate(
        zip(parameters, manifest["parameters"], strict=True)
    ):
        assert entry["name"] == names[index]
        assert entry["index"] == index
        assert entry["seed"] == derive_seed(42, 7, index)
        assert entry["rounding"] == "stochastic"
        assert entry["route"] == "fallback"
        assert entry["reason"]
        assert entry["shape"] == list(parameter.shape)
        assert entry["dtype"] == str(parameter.dtype)
        assert entry["sha256"] == _raw_sha256(parameter)
    assert manifest["checksum"] == adapter_checksum(parameters)

    replica = [torch.zeros_like(parameter) for parameter in parameters]
    replica_manifest = copy_parameter_masters_(
        replica,
        updated,
        enabled=True,
        base_seed=42,
        step=7,
        names=names,
    )
    assert replica_manifest["checksum"] == manifest["checksum"]
    assert all(torch.equal(a, b) for a, b in zip(parameters, replica, strict=True))
    assert replica_manifest["parameters"][1]["sha256"] == manifest["parameters"][1]["sha256"]

    divergent = [parameter.clone() for parameter in parameters]
    divergent[0].fill_(1.0)
    assert adapter_checksum(divergent) != manifest["checksum"]


def test_parameter_offsets_are_cumulative_element_offsets():
    tensors = [torch.empty((2, 3)), torch.empty((4,)), torch.empty((0, 5)), torch.empty((3, 3))]
    assert parameter_offsets(tensors) == [0, 6, 10, 10]


def test_rounding_route_reports_cpu_fallback_and_rne():
    assert rounding_route(torch.device("cpu")) == "fallback"
    assert rounding_route(torch.device("cpu"), torch.float16) == "fallback"
    assert rounding_route(torch.device("cpu"), torch.float32) == "rne"


@pytest.mark.parametrize("enabled", [False, True])
def test_copy_parameter_masters_handles_leaf_requires_grad(enabled):
    master = torch.full((64,), 0.02, dtype=torch.float32)
    updated = master - 1e-7
    parameter = torch.zeros_like(master, dtype=torch.bfloat16).requires_grad_(True)
    manifest = copy_parameter_masters_(
        [parameter],
        [updated],
        enabled=enabled,
        base_seed=5,
        step=1,
    )
    expected = (
        stochastic_round(updated, torch.bfloat16, seed=derive_seed(5, 1, 0))
        if enabled
        else updated.to(torch.bfloat16)
    )
    assert torch.equal(parameter.detach(), expected)
    assert manifest["parameters"][0]["sha256"] == _raw_sha256(parameter.detach())


def test_copy_parameter_masters_explicit_offsets_and_overlap_rejection():
    master = torch.full((128,), 0.02, dtype=torch.float32)
    updated = master - 1e-7
    first = torch.empty_like(master, dtype=torch.bfloat16)
    second = torch.empty_like(first)
    manifest = copy_parameter_masters_(
        [first, second],
        [updated, updated],
        enabled=True,
        base_seed=9,
        step=1,
        names=["a", "b"],
        param_offsets=[1024, 0],
    )
    assert [entry["param_offset"] for entry in manifest["parameters"]] == [1024, 0]
    assert torch.equal(
        first,
        stochastic_round(updated, torch.bfloat16, seed=derive_seed(9, 1, 0), param_offset=1024),
    )
    assert torch.equal(
        second,
        stochastic_round(updated, torch.bfloat16, seed=derive_seed(9, 1, 1), param_offset=0),
    )
    with pytest.raises(ValueError, match="overlap"):
        copy_parameter_masters_(
            [first, second],
            [updated, updated],
            enabled=True,
            base_seed=9,
            step=1,
            param_offsets=[0, 64],
        )
    with pytest.raises(ValueError, match="non-negative"):
        copy_parameter_masters_(
            [first],
            [updated],
            enabled=True,
            base_seed=9,
            step=1,
            param_offsets=[-1],
        )
    with pytest.raises(ValueError, match="offset count"):
        copy_parameter_masters_(
            [first],
            [updated],
            enabled=True,
            base_seed=9,
            step=1,
            param_offsets=[0, 128],
        )


def test_param_offset_rejects_unsupported_range():
    source = torch.full((16,), 0.02, dtype=torch.float32)
    for param_offset in (-1, 2**31, 2**32):
        with pytest.raises(ValueError, match="param_offset"):
            stochastic_round(source, torch.bfloat16, seed=1, param_offset=param_offset)
        dst = torch.empty_like(source, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="param_offset"):
            copy_stochastic_(dst, source, seed=1, param_offset=param_offset)
        with pytest.raises(ValueError, match="param_offset"):
            copy_parameter_masters_(
                [dst],
                [source],
                enabled=True,
                base_seed=1,
                step=0,
                param_offsets=[param_offset],
            )


def test_supported_param_offsets_use_distinct_streams():
    updated, _, _ = _sub_ulp_case()
    checksums = {
        _raw_sha256(stochastic_round(updated, torch.bfloat16, seed=7, param_offset=offset))
        for offset in (0, 1, 1 << 30, (1 << 31) - 1)
    }
    assert len(checksums) == 4


def test_cpu_mix_seed_preserves_distinct_offsets():
    # The previous 63-bit mixer aliased these offsets in the low 32 seed bits that
    # the CPU generator consumes, producing identical CPU rounding streams.
    assert sr_module._mix_seed(7, 20351) != sr_module._mix_seed(7, 149654)
    updated, _, _ = _sub_ulp_case()
    first = stochastic_round(updated, torch.bfloat16, seed=7, param_offset=20351)
    second = stochastic_round(updated, torch.bfloat16, seed=7, param_offset=149654)
    assert not torch.equal(first, second)


def test_copy_parameter_masters_can_skip_checksums(monkeypatch):
    updated, _, _ = _sub_ulp_case()
    parameter = torch.zeros_like(updated, dtype=torch.bfloat16)

    def fail_checksums(_):
        raise AssertionError("checksums should not be computed when disabled")

    monkeypatch.setattr(sr_module, "_parameter_checksums", fail_checksums)
    manifest = copy_parameter_masters_(
        [parameter],
        [updated],
        enabled=True,
        base_seed=3,
        step=1,
        compute_checksum=False,
    )
    assert "checksum" not in manifest
    assert "sha256" not in manifest["parameters"][0]
    assert manifest["step"] == 1
    assert manifest["parameters"][0]["seed"] == derive_seed(3, 1, 0)
    assert torch.equal(
        parameter,
        stochastic_round(updated, torch.bfloat16, seed=derive_seed(3, 1, 0)),
    )


def test_adapter_checksum_frames_order_and_boundaries():
    first = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
    second = torch.tensor([3.0], dtype=torch.bfloat16)
    assert adapter_checksum([first, second]) != adapter_checksum([second, first])
    assert adapter_checksum([]) == hashlib.sha256(b"").hexdigest()


def test_copy_parameter_masters_disabled_uses_rne():
    master = torch.full((128,), 0.02, dtype=torch.float32)
    updated = master - 1e-7
    parameter = torch.empty_like(master, dtype=torch.bfloat16)
    parameter.copy_(master)

    manifest = copy_parameter_masters_(
        [parameter],
        [updated],
        enabled=False,
        base_seed=17,
        step=3,
        names=["a.lora_A"],
    )
    expected = torch.empty_like(parameter)
    expected.copy_(updated)
    assert torch.equal(parameter, expected)
    entry = manifest["parameters"][0]
    assert manifest["rounding"] == "rne"
    assert entry["name"] == "a.lora_A"
    assert entry["rounding"] == "rne"
    assert entry["route"] == "rne"
    assert entry["reason"] == "stochastic rounding disabled"
    assert entry["seed"] == derive_seed(17, 3, 0)
    assert entry["param_offset"] == 0
    assert entry["sha256"] == _raw_sha256(parameter)
    assert manifest["checksum"] == adapter_checksum([parameter])


def test_copy_parameter_masters_disabled_rejects_shape_mismatch():
    parameter = torch.full((64,), 2.0, dtype=torch.bfloat16)
    master = torch.full((1,), 0.02, dtype=torch.float32)
    with pytest.raises(ValueError, match="shape mismatch"):
        copy_parameter_masters_(
            [parameter],
            [master],
            enabled=False,
            base_seed=0,
            step=0,
        )
    assert torch.equal(parameter, torch.full_like(parameter, 2.0))


def test_copy_parameter_masters_rejects_length_mismatch():
    with pytest.raises(ValueError):
        copy_parameter_masters_(
            [torch.empty((4,), dtype=torch.bfloat16)],
            [torch.empty((4,), dtype=torch.float32), torch.empty((4,), dtype=torch.float32)],
            enabled=True,
            base_seed=0,
            step=0,
        )


def test_copy_parameter_masters_rejects_name_length_mismatch():
    with pytest.raises(ValueError, match="name count"):
        copy_parameter_masters_(
            [torch.empty((4,), dtype=torch.bfloat16)],
            [torch.empty((4,), dtype=torch.float32)],
            enabled=True,
            base_seed=0,
            step=0,
            names=["a", "b"],
        )
