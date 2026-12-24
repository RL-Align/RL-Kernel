# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for the MAGI-2 row 11 (mhc_sinkhorn) strict profile adapter."""

from __future__ import annotations

import pytest
import torch

from rl_engine.models.magi2.mhc_sinkhorn_profile import (
    MHC_SINKHORN_OPERATOR,
    mhc_sinkhorn_backend_id,
    mhc_sinkhorn_readback,
    mhc_sinkhorn_readback_from_execution,
    mhc_sinkhorn_request,
    validate_mhc_sinkhorn_backend_consistency,
)
from rl_engine.models.magi2.strict_backend_profile import (
    CUDA_STRICT_PROFILE_ID,
    DETERMINISTIC_CUBLAS_WORKSPACE_CONFIG,
    MAGI2_CUDA_STRICT_PROFILE,
    MAGI2_ROCM_STRICT_PROFILE,
    ROCM_STRICT_PROFILE_ID,
    Magi2ShapeRequest,
    Magi2Topology,
    OperatorRequest,
    RuntimeDeterminismReadback,
    StaticTestReadbackProvider,
    StrictBackendProfileError,
    get_strict_backend_profile,
    verify_strict_readback,
)


def _runtime(platform: str) -> RuntimeDeterminismReadback:
    return RuntimeDeterminismReadback(
        platform=platform,
        device_name="NVIDIA H100 80GB HBM3" if platform == "cuda" else "AMD Instinct MI300X",
        runtime_version="12.8" if platform == "cuda" else "6.3",
        torch_version="2.10.0+cu128" if platform == "cuda" else "2.10.0+rocm6.3",
        tf32_matmul_enabled=False,
        tf32_cudnn_enabled=False,
        bf16_reduced_precision_reduction_enabled=False,
        deterministic_algorithms_enabled=True,
        deterministic_warn_only=False,
        cudnn_deterministic=True,
        cudnn_benchmark=False,
        workspace_config=(DETERMINISTIC_CUBLAS_WORKSPACE_CONFIG if platform == "cuda" else ""),
    )


def _shape() -> Magi2ShapeRequest:
    return Magi2ShapeRequest(
        hidden_size=384,
        num_streams=4,
        num_attention_heads=6,
        head_dim=64,
        moe_num_heads=12,
        moe_num_experts=16,
        moe_top_k=6,
        seq_len=128,
        batch_size=2,
        dtype="bfloat16",
    )


@pytest.mark.parametrize(
    ("platform", "profile", "expected_backend"),
    [
        ("cuda", MAGI2_CUDA_STRICT_PROFILE, "cuda.magi2.mhc_sinkhorn"),
        ("rocm", MAGI2_ROCM_STRICT_PROFILE, "rocm.magi2.mhc_sinkhorn"),
    ],
)
def test_request_readback_matches_profile_contract(
    platform: str, profile, expected_backend: str
) -> None:
    assert mhc_sinkhorn_backend_id(platform) == expected_backend
    assert mhc_sinkhorn_backend_id(profile) == expected_backend

    request = mhc_sinkhorn_request(platform)
    assert request.operator == MHC_SINKHORN_OPERATOR
    assert request.requested_backend_id == expected_backend
    assert request.requested_dtype == "bfloat16"
    assert request.input_dtype is None and request.compute_dtype is None
    default_request = next(
        r for r in profile.default_requests() if r.operator == MHC_SINKHORN_OPERATOR
    )
    assert request == default_request

    readback = mhc_sinkhorn_readback(request)
    provider = StaticTestReadbackProvider(
        runtime=_runtime(platform),
        topology=Magi2Topology(1, 1, 1),
        overrides={MHC_SINKHORN_OPERATOR: readback},
    )
    report = verify_strict_readback(
        profile,
        provider=provider,
        requests=(request,),
        shape=_shape(),
        expected_topology=Magi2Topology(1, 1, 1),
    )
    expected_profile_id = CUDA_STRICT_PROFILE_ID if platform == "cuda" else ROCM_STRICT_PROFILE_ID
    assert report.profile_id == expected_profile_id
    assert report.operators == (readback,)


def test_fp32_output_and_layer_preserved() -> None:
    request = mhc_sinkhorn_request(
        MAGI2_CUDA_STRICT_PROFILE,
        requested_dtype="float32",
        input_dtype="bfloat16",
        compute_dtype="float32",
        layer=3,
    )
    assert request.requested_dtype == "float32"
    assert request.input_dtype == "bfloat16"
    assert request.compute_dtype == "float32"
    assert request.layer == 3

    readback = mhc_sinkhorn_readback(request)
    assert readback.layer == 3
    assert readback.input_dtype == "bfloat16"
    assert readback.compute_dtype == "float32"
    provider = StaticTestReadbackProvider(
        runtime=_runtime("cuda"),
        topology=Magi2Topology(1, 1, 1),
        overrides={MHC_SINKHORN_OPERATOR: readback},
    )
    report = verify_strict_readback(
        MAGI2_CUDA_STRICT_PROFILE,
        provider=provider,
        requests=(request,),
        shape=_shape(),
    )
    assert report.operators[0].layer == 3


def test_request_rejects_unapproved_dtypes() -> None:
    with pytest.raises(StrictBackendProfileError, match="not in approved dtypes"):
        mhc_sinkhorn_request("cuda", requested_dtype="float16")
    with pytest.raises(StrictBackendProfileError, match="input_dtype"):
        mhc_sinkhorn_request("cuda", input_dtype="float16")
    with pytest.raises(StrictBackendProfileError, match="compute_dtype"):
        mhc_sinkhorn_request("cuda", compute_dtype="float16")


@pytest.mark.parametrize(
    ("platform", "profile", "expected_triton"),
    [
        ("cuda", MAGI2_CUDA_STRICT_PROFILE, "cuda.magi2.mhc_sinkhorn.triton"),
        ("rocm", MAGI2_ROCM_STRICT_PROFILE, "rocm.magi2.mhc_sinkhorn.triton"),
    ],
)
def test_triton_backend_request_readback(platform, profile, expected_triton) -> None:
    assert mhc_sinkhorn_backend_id(platform, backend="triton") == expected_triton
    assert mhc_sinkhorn_backend_id(profile, backend="triton") == expected_triton
    assert mhc_sinkhorn_backend_id(platform, backend="native") == (
        "cuda.magi2.mhc_sinkhorn" if platform == "cuda" else "rocm.magi2.mhc_sinkhorn"
    )
    assert mhc_sinkhorn_backend_id(platform, backend=expected_triton) == expected_triton

    request = mhc_sinkhorn_request(platform, backend="triton")
    assert request.requested_backend_id == expected_triton
    assert request.operator == MHC_SINKHORN_OPERATOR

    readback = mhc_sinkhorn_readback(request)
    provider = StaticTestReadbackProvider(
        runtime=_runtime(platform),
        topology=Magi2Topology(1, 1, 1),
        overrides={MHC_SINKHORN_OPERATOR: readback},
    )
    report = verify_strict_readback(
        profile,
        provider=provider,
        requests=(request,),
        shape=_shape(),
        expected_topology=Magi2Topology(1, 1, 1),
    )
    assert report.operators == (readback,)
    assert readback.actual_backend_id == expected_triton


def test_unknown_backend_rejected() -> None:
    with pytest.raises(StrictBackendProfileError, match="not in approved backends"):
        mhc_sinkhorn_backend_id("cuda", backend="missing")
    with pytest.raises(StrictBackendProfileError, match="not in approved backends"):
        mhc_sinkhorn_request("cuda", backend="missing")


def test_backend_consistency_check_rejects_mixed_backends() -> None:
    native = mhc_sinkhorn_request("cuda", layer=0)
    native_2 = mhc_sinkhorn_request("cuda", layer=1)
    triton = mhc_sinkhorn_request("cuda", backend="triton", layer=0)
    triton_2 = mhc_sinkhorn_request("cuda", backend="triton", layer=1)
    other = OperatorRequest(
        operator="det_gemm",
        requested_backend_id="rlkernel.det_gemm.sm90.v1",
        requested_dtype="bfloat16",
    )

    assert (
        validate_mhc_sinkhorn_backend_consistency([native, other, native_2])
        == native.requested_backend_id
    )
    assert (
        validate_mhc_sinkhorn_backend_consistency([triton, triton_2]) == triton.requested_backend_id
    )

    rb_native = mhc_sinkhorn_readback(native)
    rb_triton = mhc_sinkhorn_readback(triton)
    assert validate_mhc_sinkhorn_backend_consistency([rb_native, rb_native]) == (
        rb_native.actual_backend_id
    )
    assert validate_mhc_sinkhorn_backend_consistency([rb_triton]) == (rb_triton.actual_backend_id)

    with pytest.raises(StrictBackendProfileError, match="mixed 'mhc_sinkhorn' backend IDs"):
        validate_mhc_sinkhorn_backend_consistency([native, triton])
    with pytest.raises(StrictBackendProfileError, match="mixed 'mhc_sinkhorn' backend IDs"):
        validate_mhc_sinkhorn_backend_consistency([rb_native, rb_triton])
    with pytest.raises(StrictBackendProfileError, match="!= expected"):
        validate_mhc_sinkhorn_backend_consistency(
            [native], expected_backend_id=triton.requested_backend_id
        )
    with pytest.raises(StrictBackendProfileError, match="no 'mhc_sinkhorn' entries"):
        validate_mhc_sinkhorn_backend_consistency([other])
    with pytest.raises(StrictBackendProfileError, match="OperatorRequest or OperatorReadback"):
        validate_mhc_sinkhorn_backend_consistency([object()])


def test_approved_triton_backend_silent_switch_still_fails_closed() -> None:
    request = mhc_sinkhorn_request("cuda")
    readback = mhc_sinkhorn_readback(
        request,
        actual_backend_id="cuda.magi2.mhc_sinkhorn.triton",
        actual_dtype="bfloat16",
    )
    with pytest.raises(StrictBackendProfileError, match="silent backend switch"):
        verify_strict_readback(
            MAGI2_CUDA_STRICT_PROFILE,
            provider=StaticTestReadbackProvider(
                runtime=_runtime("cuda"),
                topology=Magi2Topology(1, 1, 1),
                overrides={MHC_SINKHORN_OPERATOR: readback},
            ),
            requests=(request,),
            shape=_shape(),
        )


def test_readback_from_execution_uses_output_dtype() -> None:
    request = mhc_sinkhorn_request("cuda")
    output = torch.empty(2, 4, dtype=torch.bfloat16)
    readback = mhc_sinkhorn_readback_from_execution(
        request, output, actual_backend_id="cuda.magi2.mhc_sinkhorn"
    )
    assert readback.actual_dtype == "bfloat16"
    assert readback.actual_backend_id == "cuda.magi2.mhc_sinkhorn"
    assert readback.requested_dtype == "bfloat16"

    with pytest.raises(StrictBackendProfileError, match="torch.Tensor"):
        mhc_sinkhorn_readback_from_execution(request, object())


def test_readback_drift_and_fallback_fail_closed() -> None:
    request = mhc_sinkhorn_request("cuda")

    dtype_drift = mhc_sinkhorn_readback(request, actual_dtype="float32")
    with pytest.raises(StrictBackendProfileError, match="dtype drift"):
        verify_strict_readback(
            MAGI2_CUDA_STRICT_PROFILE,
            provider=StaticTestReadbackProvider(
                runtime=_runtime("cuda"),
                topology=Magi2Topology(1, 1, 1),
                overrides={MHC_SINKHORN_OPERATOR: dtype_drift},
            ),
            requests=(request,),
            shape=_shape(),
        )

    fallback = mhc_sinkhorn_readback(
        request,
        actual_backend_id="cuda.magi2.mhc_sinkhorn.fallback",
        fallback_triggered=True,
        fallback_approved=False,
        fallback_reason="unavailable",
    )
    with pytest.raises(StrictBackendProfileError, match="unapproved fallback"):
        verify_strict_readback(
            MAGI2_CUDA_STRICT_PROFILE,
            provider=StaticTestReadbackProvider(
                runtime=_runtime("cuda"),
                topology=Magi2Topology(1, 1, 1),
                overrides={MHC_SINKHORN_OPERATOR: fallback},
            ),
            requests=(request,),
            shape=_shape(),
        )


def test_profile_lookup_by_id_and_wrong_operator_rejected() -> None:
    cuda = get_strict_backend_profile(CUDA_STRICT_PROFILE_ID)
    assert mhc_sinkhorn_backend_id(cuda) == "cuda.magi2.mhc_sinkhorn"
    rocm = get_strict_backend_profile(ROCM_STRICT_PROFILE_ID)
    assert mhc_sinkhorn_backend_id(rocm) == "rocm.magi2.mhc_sinkhorn"

    request = mhc_sinkhorn_request("cuda")
    with pytest.raises(StrictBackendProfileError, match="mhc_sinkhorn_readback requires"):
        mhc_sinkhorn_readback(
            request.__class__(
                operator="det_gemm",
                requested_backend_id=request.requested_backend_id,
                requested_dtype=request.requested_dtype,
            )
        )
