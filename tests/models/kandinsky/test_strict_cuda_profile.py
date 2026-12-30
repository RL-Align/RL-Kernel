# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU and CUDA tests for the Kandinsky strict CUDA profile and probe."""

from __future__ import annotations

import dataclasses
import json
import os

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from rl_engine.models.kandinsky import strict_cuda_profile
from rl_engine.models.kandinsky.strict_cuda_profile import (
    DETERMINISTIC_CUBLAS_WORKSPACE_CONFIG,
    FIRST_QUALIFIED_CUDA_SKU,
    LITE_STRICT_CUDA_PROFILE,
    LITE_STRICT_CUDA_PROFILE_ID,
    QUALIFIED_CUDA_PROFILES,
    StrictCudaProfile,
    StrictCudaProfileError,
    StrictCudaProfileRegistry,
    StrictCudaRuntime,
    StrictCudaSettings,
    collect_cuda_runtime,
    ensure_deterministic_cublas_workspace,
    qualified_cuda_profile_for_device,
    resolve_attention_route,
    run_strict_cuda_probe,
    strict_cuda_environment,
    transformer_attention_backend,
    validate_strict_cuda_runtime,
    validate_transformer_attention_route,
)


def _read_ambient_flags() -> tuple[bool, bool, bool, bool, bool, bool, str]:
    return (
        bool(torch.backends.cuda.matmul.allow_tf32),
        bool(torch.backends.cudnn.allow_tf32),
        bool(torch.are_deterministic_algorithms_enabled()),
        bool(torch.is_deterministic_algorithms_warn_only_enabled()),
        bool(torch.backends.cudnn.deterministic),
        bool(torch.backends.cudnn.benchmark),
        torch.get_float32_matmul_precision(),
    )


def _restore_ambient_flags(
    flags: tuple[bool, bool, bool, bool, bool, bool, str],
) -> None:
    torch.backends.cudnn.allow_tf32 = flags[1]
    torch.use_deterministic_algorithms(flags[2], warn_only=flags[3])
    torch.backends.cudnn.deterministic = flags[4]
    torch.backends.cudnn.benchmark = flags[5]
    torch.set_float32_matmul_precision(flags[6])


def _read_sdpa_flags() -> tuple[bool, bool, bool, bool]:
    return (
        bool(torch.backends.cuda.flash_sdp_enabled()),
        bool(torch.backends.cuda.mem_efficient_sdp_enabled()),
        bool(torch.backends.cuda.math_sdp_enabled()),
        bool(torch.backends.cuda.cudnn_sdp_enabled()),
    )


def _set_sdpa_flags(flags: tuple[bool, bool, bool, bool]) -> None:
    torch.backends.cuda.enable_flash_sdp(flags[0])
    torch.backends.cuda.enable_mem_efficient_sdp(flags[1])
    torch.backends.cuda.enable_math_sdp(flags[2])
    torch.backends.cuda.enable_cudnn_sdp(flags[3])


def _patch_fake_cuda(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: FIRST_QUALIFIED_CUDA_SKU)
    properties = type(
        "Properties",
        (),
        {"major": 12, "minor": 0, "total_memory": 1},
    )()
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: properties)
    monkeypatch.setattr(strict_cuda_profile, "_query_driver_version", lambda index: "driver")


def _runtime(
    *,
    profile: StrictCudaProfile = LITE_STRICT_CUDA_PROFILE,
    **overrides,
) -> StrictCudaRuntime:
    settings = StrictCudaSettings(
        tf32_matmul_enabled=False,
        tf32_cudnn_enabled=False,
        deterministic_algorithms_enabled=True,
        deterministic_warn_only=False,
        cudnn_deterministic=True,
        cudnn_benchmark=False,
    )
    values = {
        "device_index": 0,
        "device_count": 1,
        "device_name": profile.qualified_sku,
        "compute_capability": "12.0",
        "total_memory_bytes": 1,
        "driver_version": "580.126.20",
        "torch_version": "2.11.0",
        "cuda_version": "12.8",
        "python_version": "3.12.16",
        "attention_route": "native",
        "attention_kernels": profile.attention_kernels,
        "dtype": "bfloat16",
        "cublas_workspace_config": DETERMINISTIC_CUBLAS_WORKSPACE_CONFIG,
        "settings": settings,
    }
    values.update(overrides)
    return StrictCudaRuntime(**values)


def _profile_of_this_gpu() -> StrictCudaProfile:
    try:
        return qualified_cuda_profile_for_device(torch.cuda.get_device_name(0))
    except StrictCudaProfileError as exc:
        pytest.skip(str(exc))


@pytest.mark.parametrize(
    "device_name, profile_id",
    [
        ("NVIDIA RTX 6000D", "kandinsky6-lite-cuda-bf16-strict-rtx-6000d-v1"),
        (
            "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            "kandinsky6-lite-cuda-bf16-strict-rtx-pro-6000-blackwell-server-v1",
        ),
    ],
)
def test_qualified_gpu_keeps_its_profile_id(device_name, profile_id):
    assert qualified_cuda_profile_for_device(device_name).profile_id == profile_id


@pytest.mark.parametrize("profile", QUALIFIED_CUDA_PROFILES.profiles, ids=lambda p: p.profile_id)
def test_each_qualified_profile_is_as_strict_as_the_first(profile):
    first = LITE_STRICT_CUDA_PROFILE
    assert profile == dataclasses.replace(
        first, profile_id=profile.profile_id, qualified_sku=profile.qualified_sku
    )
    validate_strict_cuda_runtime(_runtime(profile=profile), profile)
    names = {p.qualified_sku for p in QUALIFIED_CUDA_PROFILES.profiles}
    names.add("NVIDIA RTX PRO 6000 Blackwell Workstation Edition")
    for name in names - {profile.qualified_sku}:
        with pytest.raises(StrictCudaProfileError, match="unapproved CUDA SKU"):
            validate_strict_cuda_runtime(_runtime(profile=profile, device_name=name), profile)


def test_strict_profile_rejects_unapproved_route_dtype_and_sku():
    profile = LITE_STRICT_CUDA_PROFILE
    assert profile.validate_attention_route("native") == "native"
    assert profile.validate_dtype("bfloat16") == "bfloat16"
    assert profile.validate_dtype(torch.bfloat16) == "bfloat16"
    assert profile.validate_sku(FIRST_QUALIFIED_CUDA_SKU) == FIRST_QUALIFIED_CUDA_SKU
    for route in ("flash", "sage", "xformers", ""):
        with pytest.raises(StrictCudaProfileError):
            profile.validate_attention_route(route)
    with pytest.raises(StrictCudaProfileError, match="unapproved dtype"):
        profile.validate_dtype("float32")
    with pytest.raises(StrictCudaProfileError, match="unapproved CUDA SKU"):
        profile.validate_sku("Other GPU")
    with pytest.raises(StrictCudaProfileError, match="disagrees with environment"):
        run_strict_cuda_probe(profile=profile, attention_route="flash")
    with pytest.raises(StrictCudaProfileError, match="unapproved dtype"):
        run_strict_cuda_probe(profile=profile, dtype="float32")
    assert profile.attention_kernels == ("flash", "mem_efficient")
    with pytest.raises(StrictCudaProfileError, match="attention_kernel"):
        StrictCudaProfile(profile_id="p", qualified_sku="GPU", attention_kernels=("unknown",))
    with pytest.raises(StrictCudaProfileError, match="attention_kernels"):
        StrictCudaProfile(profile_id="p", qualified_sku="GPU", attention_kernels=())
    with pytest.raises(StrictCudaProfileError, match="repeat"):
        StrictCudaProfile(
            profile_id="p",
            qualified_sku="GPU",
            attention_kernels=("flash", "flash"),
        )
    assert StrictCudaProfile(
        profile_id="p",
        qualified_sku="GPU",
        attention_kernels=("memory_efficient",),
    ).attention_kernels == ("mem_efficient",)

    assert resolve_attention_route({}) == "native"
    assert resolve_attention_route({"DIFFUSERS_ATTN_BACKEND": "flash"}) == "flash"
    with pytest.raises(StrictCudaProfileError, match="unapproved attention route"):
        profile.validate_attention_route(
            resolve_attention_route({"DIFFUSERS_ATTN_BACKEND": "flash"})
        )


def test_qualified_cuda_profile_registry_supports_multiple_exact_skus():
    assert LITE_STRICT_CUDA_PROFILE_ID == LITE_STRICT_CUDA_PROFILE.profile_id
    assert "rtx-6000d" in LITE_STRICT_CUDA_PROFILE_ID
    assert QUALIFIED_CUDA_PROFILES.for_sku(FIRST_QUALIFIED_CUDA_SKU) == LITE_STRICT_CUDA_PROFILE
    assert qualified_cuda_profile_for_device(FIRST_QUALIFIED_CUDA_SKU) == LITE_STRICT_CUDA_PROFILE
    with pytest.raises(StrictCudaProfileError, match="no qualified CUDA profile"):
        qualified_cuda_profile_for_device("NVIDIA RTX PRO 6000 Blackwell Workstation Edition")

    h100_pcie = StrictCudaProfile(
        profile_id="kandinsky6-lite-cuda-bf16-strict-h100-pcie-v1",
        qualified_sku="NVIDIA H100 PCIe",
    )
    h100_sxm = StrictCudaProfile(
        profile_id="kandinsky6-lite-cuda-bf16-strict-h100-sxm-v1",
        qualified_sku="NVIDIA H100 SXM5 80GB",
    )
    registry = StrictCudaProfileRegistry(
        profiles=(LITE_STRICT_CUDA_PROFILE, h100_pcie, h100_sxm),
    )
    assert registry.profile_ids == (
        "kandinsky6-lite-cuda-bf16-strict-h100-pcie-v1",
        "kandinsky6-lite-cuda-bf16-strict-h100-sxm-v1",
        LITE_STRICT_CUDA_PROFILE_ID,
    )
    assert registry.by_id(h100_pcie.profile_id) == h100_pcie
    assert registry.for_sku("NVIDIA H100 SXM5 80GB") == h100_sxm
    assert (
        qualified_cuda_profile_for_device(
            "NVIDIA H100 PCIe",
            registry=registry,
        )
        == h100_pcie
    )
    with pytest.raises(StrictCudaProfileError, match="no qualified CUDA profile"):
        registry.for_sku("NVIDIA H100")
    with pytest.raises(StrictCudaProfileError, match="unknown CUDA profile_id"):
        registry.by_id("missing")
    with pytest.raises(StrictCudaProfileError, match="duplicate CUDA profile_id"):
        StrictCudaProfileRegistry(
            profiles=(
                LITE_STRICT_CUDA_PROFILE,
                StrictCudaProfile(
                    profile_id=LITE_STRICT_CUDA_PROFILE.profile_id,
                    qualified_sku="Other GPU",
                ),
            )
        )
    with pytest.raises(StrictCudaProfileError, match="duplicate qualified_sku"):
        StrictCudaProfileRegistry(
            profiles=(
                LITE_STRICT_CUDA_PROFILE,
                StrictCudaProfile(
                    profile_id="kandinsky6-lite-cuda-bf16-strict-other-v1",
                    qualified_sku=FIRST_QUALIFIED_CUDA_SKU,
                ),
            )
        )
    with pytest.raises(StrictCudaProfileError, match="profiles"):
        StrictCudaProfileRegistry(profiles=())


def test_attention_route_must_match_environment_and_transformer_processors(monkeypatch):
    profile = StrictCudaProfile(
        profile_id="p",
        qualified_sku="GPU",
        approved_attention_routes=("native", "flash"),
    )
    monkeypatch.setenv("DIFFUSERS_ATTN_BACKEND", "flash")
    monkeypatch.setattr(
        strict_cuda_profile,
        "_diffusers_active_attention_backend",
        lambda: "flash",
    )
    with pytest.raises(StrictCudaProfileError, match="disagrees with environment"):
        validate_transformer_attention_route(
            torch.nn.Module(),
            profile=profile,
            attention_route="native",
        )
    assert (
        validate_transformer_attention_route(
            torch.nn.Module(),
            profile=profile,
            attention_route="flash",
        )
        == "flash"
    )
    monkeypatch.delenv("DIFFUSERS_ATTN_BACKEND", raising=False)
    monkeypatch.setattr(
        strict_cuda_profile,
        "_diffusers_active_attention_backend",
        lambda: "native",
    )

    class _Processor:
        def __init__(self, backend):
            self._attention_backend = backend

    class _Attention(torch.nn.Module):
        def __init__(self, backend):
            super().__init__()
            self.processor = _Processor(backend)

    class _Transformer(torch.nn.Module):
        def __init__(self, *backends):
            super().__init__()
            self.layers = torch.nn.ModuleList([_Attention(backend) for backend in backends])

    default_profile = LITE_STRICT_CUDA_PROFILE
    assert transformer_attention_backend(torch.nn.Module()) is None
    assert (
        validate_transformer_attention_route(
            _Transformer(None),
            profile=default_profile,
        )
        == "native"
    )
    assert (
        validate_transformer_attention_route(
            _Transformer("native"),
            profile=default_profile,
        )
        == "native"
    )
    for backend in ("flash", "_native_flash", "_native_math", "_native_efficient"):
        with pytest.raises(StrictCudaProfileError, match="disagrees"):
            validate_transformer_attention_route(
                _Transformer(backend),
                profile=default_profile,
            )
    with pytest.raises(StrictCudaProfileError, match="mixed backends"):
        validate_transformer_attention_route(
            _Transformer("native", "_native_flash"),
            profile=default_profile,
        )
    monkeypatch.setattr(
        strict_cuda_profile,
        "_diffusers_active_attention_backend",
        lambda: "_native_math",
    )
    with pytest.raises(StrictCudaProfileError, match="disagrees"):
        validate_transformer_attention_route(torch.nn.Module(), profile=default_profile)
    monkeypatch.setattr(
        strict_cuda_profile,
        "_diffusers_active_attention_backend",
        lambda: "native",
    )
    assert (
        validate_transformer_attention_route(torch.nn.Module(), profile=default_profile) == "native"
    )


def test_strict_cuda_environment_restricts_sdpa_kernel():
    previous = _read_sdpa_flags()
    try:
        _set_sdpa_flags((True, True, True, True))
        expected = _read_sdpa_flags()
        with strict_cuda_environment():
            assert _read_sdpa_flags() == (True, True, False, False)
        assert _read_sdpa_flags() == expected
        math_profile = StrictCudaProfile(
            profile_id="p",
            qualified_sku="GPU",
            attention_kernels=("math",),
        )
        with strict_cuda_environment(math_profile):
            assert _read_sdpa_flags() == (False, False, True, False)
        assert _read_sdpa_flags() == expected
    finally:
        _set_sdpa_flags(previous)


def test_validate_strict_cuda_runtime_rejects_profile_mismatches():
    validate_strict_cuda_runtime(_runtime())
    validate_strict_cuda_runtime(_runtime(cublas_workspace_config=":16:8"))
    bad_cases = [
        (_runtime(device_name="Other GPU"), "SKU"),
        (_runtime(attention_route="flash"), "attention route"),
        (_runtime(attention_kernels=("math",)), "attention_kernels"),
        (_runtime(dtype="float32"), "dtype"),
        (
            _runtime(
                settings=StrictCudaSettings(
                    tf32_matmul_enabled=True,
                    tf32_cudnn_enabled=False,
                    deterministic_algorithms_enabled=True,
                    deterministic_warn_only=False,
                    cudnn_deterministic=True,
                    cudnn_benchmark=False,
                )
            ),
            "TF32",
        ),
        (
            _runtime(
                settings=StrictCudaSettings(
                    tf32_matmul_enabled=False,
                    tf32_cudnn_enabled=False,
                    deterministic_algorithms_enabled=False,
                    deterministic_warn_only=False,
                    cudnn_deterministic=True,
                    cudnn_benchmark=False,
                )
            ),
            "deterministic",
        ),
        (
            _runtime(
                settings=StrictCudaSettings(
                    tf32_matmul_enabled=False,
                    tf32_cudnn_enabled=False,
                    deterministic_algorithms_enabled=True,
                    deterministic_warn_only=True,
                    cudnn_deterministic=True,
                    cudnn_benchmark=False,
                )
            ),
            "warn-only",
        ),
        (
            _runtime(
                settings=StrictCudaSettings(
                    tf32_matmul_enabled=False,
                    tf32_cudnn_enabled=False,
                    deterministic_algorithms_enabled=True,
                    deterministic_warn_only=False,
                    cudnn_deterministic=False,
                    cudnn_benchmark=False,
                )
            ),
            "cuDNN deterministic",
        ),
        (
            _runtime(
                settings=StrictCudaSettings(
                    tf32_matmul_enabled=False,
                    tf32_cudnn_enabled=False,
                    deterministic_algorithms_enabled=True,
                    deterministic_warn_only=False,
                    cudnn_deterministic=True,
                    cudnn_benchmark=True,
                )
            ),
            "cuDNN benchmark",
        ),
        (_runtime(cublas_workspace_config="garbage"), "CUBLAS_WORKSPACE_CONFIG"),
        (_runtime(cublas_workspace_config=None), "CUBLAS_WORKSPACE_CONFIG"),
        (_runtime(driver_version=None), "driver"),
        (_runtime(cuda_version=None), "CUDA runtime"),
    ]
    for runtime, match in bad_cases:
        with pytest.raises(StrictCudaProfileError, match=match):
            validate_strict_cuda_runtime(runtime)


def test_strict_cuda_environment_sets_and_restores_flags():
    previous = _read_ambient_flags()
    restored = None
    try:
        with strict_cuda_environment() as settings:
            assert settings.tf32_matmul_enabled is False
            assert settings.tf32_cudnn_enabled is False
            assert settings.deterministic_algorithms_enabled is True
            assert settings.deterministic_warn_only is False
            assert settings.cudnn_deterministic is True
            assert settings.cudnn_benchmark is False
            assert _read_ambient_flags() == (
                False,
                False,
                True,
                False,
                True,
                False,
                "highest",
            )
        restored = _read_ambient_flags()
    finally:
        if _read_ambient_flags() != previous:
            _restore_ambient_flags(previous)
    assert restored == previous


def test_strict_cuda_environment_restores_matmul_precision():
    previous = _read_ambient_flags()
    try:
        torch.set_float32_matmul_precision("medium")
        with strict_cuda_environment() as settings:
            assert settings.tf32_matmul_enabled is False
            assert torch.get_float32_matmul_precision() == "highest"
        assert torch.get_float32_matmul_precision() == "medium"
        assert bool(torch.backends.cuda.matmul.allow_tf32) is True
    finally:
        _restore_ambient_flags(previous)


def test_strict_cuda_environment_restores_warn_only_mode():
    previous = _read_ambient_flags()
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        with strict_cuda_environment() as settings:
            assert settings.deterministic_algorithms_enabled is True
            assert settings.deterministic_warn_only is False
        assert torch.are_deterministic_algorithms_enabled() is True
        assert torch.is_deterministic_algorithms_warn_only_enabled() is True
    finally:
        _restore_ambient_flags(previous)


def test_ensure_cublas_workspace_config_sets_default(monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    assert ensure_deterministic_cublas_workspace() == DETERMINISTIC_CUBLAS_WORKSPACE_CONFIG
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == DETERMINISTIC_CUBLAS_WORKSPACE_CONFIG


def test_collect_cuda_runtime_does_not_set_cublas_workspace(monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    _patch_fake_cuda(monkeypatch)
    with strict_cuda_environment():
        runtime = collect_cuda_runtime()
    assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ
    assert runtime.cublas_workspace_config is None
    assert runtime.attention_kernels == ("flash", "mem_efficient")


def test_default_profile_stays_the_rtx_6000d(monkeypatch):
    assert strict_cuda_profile.strict_cuda_runtime_issues(_runtime()) == ()
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", DETERMINISTIC_CUBLAS_WORKSPACE_CONFIG)
    _patch_fake_cuda(monkeypatch)
    other = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: other)
    for call in (collect_cuda_runtime, run_strict_cuda_probe):
        with pytest.raises(StrictCudaProfileError, match="qualified SKU: 'NVIDIA RTX 6000D'"):
            call()


def test_collect_cuda_runtime_records_actual_enabled_kernels(monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", DETERMINISTIC_CUBLAS_WORKSPACE_CONFIG)
    _patch_fake_cuda(monkeypatch)
    with strict_cuda_environment():
        with sdpa_kernel([SDPBackend.MATH]):
            runtime = collect_cuda_runtime()
            assert runtime.attention_kernels == ("math",)
            with pytest.raises(StrictCudaProfileError, match="attention_kernels"):
                validate_strict_cuda_runtime(runtime)


def test_invalid_profile_and_probe_arguments_are_rejected():
    with pytest.raises(StrictCudaProfileError, match="profile_id"):
        StrictCudaProfile(profile_id="", qualified_sku="GPU")
    with pytest.raises(StrictCudaProfileError, match="approved_attention_routes"):
        StrictCudaProfile(profile_id="p", qualified_sku="GPU", approved_attention_routes=())
    with pytest.raises(StrictCudaProfileError, match="approved_dtypes"):
        StrictCudaProfile(profile_id="p", qualified_sku="GPU", approved_dtypes=())
    with pytest.raises(StrictCudaProfileError, match="repeats"):
        run_strict_cuda_probe(repeats=0)
    with pytest.raises(StrictCudaProfileError, match="repeats"):
        run_strict_cuda_probe(repeats=1)
    with pytest.raises(StrictCudaProfileError, match="probe_seed"):
        run_strict_cuda_probe(probe_seed=-1)
    with pytest.raises(StrictCudaProfileError, match="device_index"):
        run_strict_cuda_probe(device_index=-1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for the row 07 probe")
def test_strict_cuda_probe_reports_sku_memory_and_repeatable_digest():
    profile = _profile_of_this_gpu()
    previous = _read_ambient_flags()
    runtime = collect_cuda_runtime(profile=profile)
    assert runtime.device_name == profile.qualified_sku
    assert runtime.settings.to_dict() == _read_ambient_flags_dict_expected(previous)
    assert _read_ambient_flags() == previous

    current_device = torch.cuda.current_device()
    report = run_strict_cuda_probe(profile=profile, probe_seed=17, repeats=2)
    assert torch.cuda.current_device() == current_device
    assert report.passed is True
    assert report.errors == ()
    assert report.profile_id == profile.profile_id
    assert report.qualified_sku == profile.qualified_sku
    assert report.runtime.device_name == profile.qualified_sku
    assert report.runtime.device_count == torch.cuda.device_count()
    assert report.runtime.compute_capability
    assert report.runtime.total_memory_bytes > 0
    assert report.runtime.driver_version
    assert report.runtime.torch_version == torch.__version__
    assert report.runtime.cuda_version == torch.version.cuda
    assert report.runtime.attention_route == "native"
    assert report.runtime.attention_kernels == ("flash", "mem_efficient")
    assert report.runtime.dtype == "bfloat16"
    assert report.runtime.cublas_workspace_config
    assert report.runtime.settings.tf32_matmul_enabled is False
    assert report.runtime.settings.tf32_cudnn_enabled is False
    assert report.runtime.settings.deterministic_algorithms_enabled is True
    assert report.runtime.settings.deterministic_warn_only is False
    assert report.runtime.settings.cudnn_deterministic is True
    assert report.runtime.settings.cudnn_benchmark is False
    assert report.repeatable is True
    assert len(report.probe_output_sha256) == 2
    assert len(set(report.probe_output_sha256)) == 1
    assert report.peak_allocated_bytes > 0
    assert report.peak_reserved_bytes > 0
    assert report.peak_allocated_mib > 0.0
    assert report.peak_reserved_mib > 0.0
    assert json.loads(json.dumps(report.to_dict(), allow_nan=False)) == report.to_dict()
    assert _read_ambient_flags() == previous


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for the row 07 probe")
def test_strict_cuda_probe_rejects_invalid_cublas_workspace(monkeypatch):
    profile = _profile_of_this_gpu()
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "garbage")
    report = run_strict_cuda_probe(profile=profile, probe_seed=17, repeats=2)
    assert report.passed is False
    assert any("CUBLAS_WORKSPACE_CONFIG" in error for error in report.errors)


def _profile_sdpa(call):
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CUDA,
            torch.profiler.ProfilerActivity.CPU,
        ]
    ) as profiler:
        output = call()
        torch.cuda.synchronize()
    names = tuple(event.key for event in profiler.key_averages())
    return output, names


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for SDPA probe")
def test_flash_and_mem_efficient_kernels_selected_by_mask():
    profile = _profile_of_this_gpu()
    query = torch.randn(1, 4, 16, 64, device="cuda", dtype=torch.bfloat16)
    mask = torch.zeros(16, 16, device="cuda", dtype=torch.bool)
    mask[:, :8] = True
    with strict_cuda_environment(profile):
        unmasked, unmasked_ops = _profile_sdpa(
            lambda: torch.nn.functional.scaled_dot_product_attention(
                query,
                query,
                query,
            )
        )
        repeated_unmasked, _ = _profile_sdpa(
            lambda: torch.nn.functional.scaled_dot_product_attention(
                query,
                query,
                query,
            )
        )
        masked, masked_ops = _profile_sdpa(
            lambda: torch.nn.functional.scaled_dot_product_attention(
                query,
                query,
                query,
                attn_mask=mask,
            )
        )
        repeated_masked, _ = _profile_sdpa(
            lambda: torch.nn.functional.scaled_dot_product_attention(
                query,
                query,
                query,
                attn_mask=mask,
            )
        )
    unmasked_joined = " ".join(unmasked_ops)
    masked_joined = " ".join(masked_ops)
    assert "_scaled_dot_product_flash_attention" in unmasked_joined
    assert "_scaled_dot_product_efficient_attention" not in unmasked_joined
    assert "_scaled_dot_product_efficient_attention" in masked_joined
    assert "_scaled_dot_product_flash_attention" not in masked_joined
    assert bool(torch.any(masked != 0).item())
    assert torch.equal(unmasked, repeated_unmasked)
    assert torch.equal(masked, repeated_masked)


def test_tensors_sha256_handles_non_dense_single_element():
    base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    sliced = base[:1, 0]
    expanded = torch.tensor(1000.0).expand(1)
    assert sliced.stride(-1) == 4
    assert expanded.stride(-1) == 0
    assert strict_cuda_profile._tensors_sha256(sliced) == strict_cuda_profile._tensors_sha256(
        torch.tensor([0.0])
    )
    assert strict_cuda_profile._tensors_sha256(expanded) == strict_cuda_profile._tensors_sha256(
        torch.tensor([1000.0])
    )


def _read_ambient_flags_dict_expected(
    flags: tuple[bool, bool, bool, bool, bool, bool],
) -> dict[str, bool]:
    return {
        "tf32_matmul_enabled": flags[0],
        "tf32_cudnn_enabled": flags[1],
        "deterministic_algorithms_enabled": flags[2],
        "deterministic_warn_only": flags[3],
        "cudnn_deterministic": flags[4],
        "cudnn_benchmark": flags[5],
    }
