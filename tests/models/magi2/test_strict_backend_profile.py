# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for MAGI-2 Preview strict backend profile and runtime readback (RFC #1114 row 05)."""

from __future__ import annotations

import os
from dataclasses import replace

import pytest
import torch

from rl_engine.models.magi2.checkpoint_identity import (
    MODEL_ID,
    SANDAI_CODE_REVISION,
    SANDAI_WEIGHTS_REVISION,
)
from rl_engine.models.magi2.evidence import (
    EvidenceManifest,
    EvidenceTrace,
    StepRecord,
    TensorRecord,
    TraceMismatchError,
)
from rl_engine.models.magi2.strict_backend_profile import (
    APPROVED_MAGI2_TOPOLOGIES,
    CUDA_STRICT_PROFILE_ID,
    DETERMINISTIC_CUBLAS_WORKSPACE_CONFIG,
    MAGI2_CUDA_STRICT_PROFILE,
    MAGI2_PREVIEW_REDUCED_3HEAD_SHAPE,
    MAGI2_PREVIEW_REDUCED_6HEAD_SHAPE,
    MAGI2_ROCM_STRICT_PROFILE,
    ROCM_STRICT_PROFILE_ID,
    Magi2ShapeRequest,
    Magi2Topology,
    OperatorReadback,
    OperatorRequest,
    RuntimeDeterminismReadback,
    StaticTestReadbackProvider,
    StrictBackendProfileError,
    StrictReadbackReport,
    TorchRuntimeReadbackProvider,
    attach_readback_to_manifest,
    compare_traces_under_strict_profile,
    get_strict_backend_profile,
    strict_backend_environment,
    verify_readback_report,
    verify_strict_readback,
)


def _cuda_runtime(**overrides) -> RuntimeDeterminismReadback:
    base = RuntimeDeterminismReadback(
        platform="cuda",
        device_name="NVIDIA H100 80GB HBM3",
        runtime_version="12.8",
        torch_version="2.10.0+cu128",
        tf32_matmul_enabled=False,
        tf32_cudnn_enabled=False,
        bf16_reduced_precision_reduction_enabled=False,
        deterministic_algorithms_enabled=True,
        deterministic_warn_only=False,
        cudnn_deterministic=True,
        cudnn_benchmark=False,
        workspace_config=DETERMINISTIC_CUBLAS_WORKSPACE_CONFIG,
    )
    return replace(base, **overrides)


def _rocm_runtime(**overrides) -> RuntimeDeterminismReadback:
    base = RuntimeDeterminismReadback(
        platform="rocm",
        device_name="AMD Instinct MI300X",
        runtime_version="6.3",
        torch_version="2.10.0+rocm6.3",
        tf32_matmul_enabled=False,
        tf32_cudnn_enabled=False,
        bf16_reduced_precision_reduction_enabled=False,
        deterministic_algorithms_enabled=True,
        deterministic_warn_only=False,
        cudnn_deterministic=True,
        cudnn_benchmark=False,
        workspace_config="",
    )
    return replace(base, **overrides)


def _full_shape(**overrides) -> Magi2ShapeRequest:
    base = Magi2ShapeRequest(
        hidden_size=3072,
        num_streams=4,
        num_attention_heads=24,
        head_dim=128,
        moe_num_heads=12,
        moe_num_experts=256,
        moe_top_k=6,
        seq_len=1024,
        batch_size=1,
        dtype="bfloat16",
    )
    return replace(base, **overrides)


def _reduced_shape(**overrides) -> Magi2ShapeRequest:
    base = Magi2ShapeRequest(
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
    return replace(base, **overrides)


def _build_trace(
    report: StrictReadbackReport,
    *,
    tensor_value: float = 1.0,
) -> EvidenceTrace:
    manifest = EvidenceManifest.create(
        model_id=MODEL_ID,
        profile=report.profile_id,
        code_revision=SANDAI_CODE_REVISION,
        weights_revision=SANDAI_WEIGHTS_REVISION,
        adapter_version="none",
        runtime=report.to_manifest_runtime(),
        scheduler_config={"num_steps": 100},
    )
    rec = TensorRecord.from_tensor(
        torch.full((4, 8), tensor_value, dtype=torch.bfloat16),
        key="layer0.out",
        modality="video",
        layer=0,
        operator="mhc_sinkhorn",
    )
    step = StepRecord(step=0, timestep=1000, tensors=(rec,), scheduler_state={})
    return EvidenceTrace.create(manifest=manifest, steps=(step,))


# ---------------------------------------------------------------------------
# 1. Profile Lookup, CUDA & ROCm Strict Readback Success + Round-Trip
# ---------------------------------------------------------------------------


def test_builtin_profile_lookup_and_cuda_rocm_strict_pass() -> None:
    cuda_prof = get_strict_backend_profile("cuda")
    rocm_prof = get_strict_backend_profile("rocm")
    assert cuda_prof is get_strict_backend_profile(CUDA_STRICT_PROFILE_ID)
    assert rocm_prof is get_strict_backend_profile(ROCM_STRICT_PROFILE_ID)
    assert cuda_prof.profile_id != rocm_prof.profile_id

    for profile, runtime, topo in (
        (cuda_prof, _cuda_runtime(), Magi2Topology(8, 8, 8)),
        (rocm_prof, _rocm_runtime(), Magi2Topology(8, 8, 8)),
        (cuda_prof, _cuda_runtime(), Magi2Topology(1, 1, 1)),
    ):
        provider = StaticTestReadbackProvider(runtime=runtime, topology=topo)
        report = verify_strict_readback(
            profile,
            provider=provider,
            requests=profile.default_requests(),
            shape=_full_shape(),
            expected_topology=topo,
        )
        assert report.profile_id == profile.profile_id
        assert report.matched_shape_id == "magi2-preview-114b-bf16"
        assert report.topology == topo
        assert len(report.operators) == len(profile.approved_backends)

        # JSON round-trip and re-verification must preserve digest identically.
        restored = StrictReadbackReport.from_dict(report.to_dict())
        assert restored == report
        assert verify_readback_report(profile, restored, expected_topology=topo) == report

    # Unknown profile fails closed.
    with pytest.raises(StrictBackendProfileError, match="unknown MAGI-2 strict backend profile"):
        get_strict_backend_profile("xpu-strict-v1")


def test_all_approved_topologies_and_reduced_shape_accepted() -> None:
    for ws, cp, ep in APPROVED_MAGI2_TOPOLOGIES:
        topo = Magi2Topology(ws, cp, ep)
        provider = StaticTestReadbackProvider(runtime=_cuda_runtime(), topology=topo)
        report = verify_strict_readback(
            MAGI2_CUDA_STRICT_PROFILE,
            provider=provider,
            requests=MAGI2_CUDA_STRICT_PROFILE.default_requests(),
            shape=_reduced_shape(),
            expected_topology=topo,
        )
        assert report.matched_shape_id == "magi2-preview-reduced-bf16"
        assert report.topology.triple == (ws, cp, ep)


# ---------------------------------------------------------------------------
# 2. Unknown Shapes, Unknown Topologies, and Rank-Order Mismatch Fail Closed
# ---------------------------------------------------------------------------


def test_unknown_shape_fails_closed() -> None:
    provider = StaticTestReadbackProvider(
        runtime=_cuda_runtime(),
        topology=Magi2Topology(1, 1, 1),
    )
    # Wrong hidden width (4096 is Refiner, not Preview)
    unknown_width = Magi2ShapeRequest(
        hidden_size=4096,
        num_streams=4,
        num_attention_heads=32,
        head_dim=128,
        moe_num_heads=16,
        moe_num_experts=256,
        moe_top_k=6,
        seq_len=256,
        batch_size=1,
        dtype="bfloat16",
    )
    with pytest.raises(StrictBackendProfileError, match="unknown shape"):
        verify_strict_readback(
            MAGI2_CUDA_STRICT_PROFILE,
            provider=provider,
            requests=MAGI2_CUDA_STRICT_PROFILE.default_requests(),
            shape=unknown_width,
        )

    # Sequence length beyond qualified envelope
    too_long = _full_shape(seq_len=262144)
    with pytest.raises(StrictBackendProfileError, match="unknown shape"):
        verify_strict_readback(
            MAGI2_CUDA_STRICT_PROFILE,
            provider=provider,
            requests=MAGI2_CUDA_STRICT_PROFILE.default_requests(),
            shape=too_long,
        )

    # Unapproved dtype on shape
    fp16_shape = _full_shape(dtype="fp16")
    with pytest.raises(StrictBackendProfileError, match="not in approved dtypes"):
        verify_strict_readback(
            MAGI2_CUDA_STRICT_PROFILE,
            provider=provider,
            requests=MAGI2_CUDA_STRICT_PROFILE.default_requests(),
            shape=fp16_shape,
        )


def test_unknown_topology_and_rank_order_mismatch_fail_closed() -> None:
    # (16, 8, 8) is a mathematically valid topology triple, but NOT approved in profile.
    unapproved = Magi2Topology(16, 8, 8)
    provider = StaticTestReadbackProvider(runtime=_cuda_runtime(), topology=unapproved)
    with pytest.raises(StrictBackendProfileError, match="unknown topology"):
        verify_strict_readback(
            MAGI2_CUDA_STRICT_PROFILE,
            provider=provider,
            requests=MAGI2_CUDA_STRICT_PROFILE.default_requests(),
            shape=_full_shape(),
        )

    # Non-permutation rank_order rejected at construction.
    with pytest.raises(StrictBackendProfileError, match="permutation"):
        Magi2Topology(4, 4, 4, rank_order=(0, 1, 1, 3))

    # Reordered ranks mismatch expected canonical rank_order.
    expected_topo = Magi2Topology(4, 4, 4, rank_order=(0, 1, 2, 3))
    permuted_topo = Magi2Topology(4, 4, 4, rank_order=(3, 2, 1, 0))
    provider_perm = StaticTestReadbackProvider(runtime=_cuda_runtime(), topology=permuted_topo)
    with pytest.raises(StrictBackendProfileError, match="topology mismatch"):
        verify_strict_readback(
            MAGI2_CUDA_STRICT_PROFILE,
            provider=provider_perm,
            requests=MAGI2_CUDA_STRICT_PROFILE.default_requests(),
            shape=_reduced_shape(),
            expected_topology=expected_topo,
        )


# ---------------------------------------------------------------------------
# 3. Backend Drift, Dtype Drift, Silent & Unapproved Fallbacks, Approved Fallback
# ---------------------------------------------------------------------------


def test_unapproved_and_silent_fallbacks_fail_closed() -> None:
    req = (
        OperatorRequest("det_gemm", "rlkernel.det_gemm.sm90.v1", "bfloat16"),
        OperatorRequest("mhc_sinkhorn", "cuda.magi2.mhc_sinkhorn", "bfloat16"),
    )

    # Explicit fallback when profile forbids fallbacks -> FAIL.
    fallback_provider = StaticTestReadbackProvider(
        runtime=_cuda_runtime(),
        topology=Magi2Topology(1, 1, 1),
        overrides={
            "det_gemm": OperatorReadback(
                operator="det_gemm",
                requested_backend_id="rlkernel.det_gemm.sm90.v1",
                actual_backend_id="rlkernel.det_gemm.cublaslt_nosplitk.v1",
                requested_dtype="bfloat16",
                actual_dtype="bfloat16",
                fallback_triggered=True,
                fallback_approved=False,
                fallback_reason="sm90_unavailable",
            )
        },
    )
    with pytest.raises(StrictBackendProfileError, match="unapproved fallback"):
        verify_strict_readback(
            MAGI2_CUDA_STRICT_PROFILE,
            provider=fallback_provider,
            requests=req,
            shape=_reduced_shape(),
        )

    # Silent backend switch (actual != requested with fallback_triggered=False) -> FAIL.
    silent_provider = StaticTestReadbackProvider(
        runtime=_cuda_runtime(),
        topology=Magi2Topology(1, 1, 1),
        overrides={
            "det_gemm": OperatorReadback(
                operator="det_gemm",
                requested_backend_id="rlkernel.det_gemm.sm90.v1",
                actual_backend_id="rlkernel.det_gemm.cublaslt_nosplitk.v1",
                requested_dtype="bfloat16",
                actual_dtype="bfloat16",
                fallback_triggered=False,
                fallback_approved=False,
            )
        },
    )
    with pytest.raises(StrictBackendProfileError, match="silent backend switch"):
        verify_strict_readback(
            MAGI2_CUDA_STRICT_PROFILE,
            provider=silent_provider,
            requests=req,
            shape=_reduced_shape(),
        )

    # Dtype drift -> FAIL.
    dtype_drift_provider = StaticTestReadbackProvider(
        runtime=_cuda_runtime(),
        topology=Magi2Topology(1, 1, 1),
        overrides={
            "mhc_sinkhorn": OperatorReadback(
                operator="mhc_sinkhorn",
                requested_backend_id="cuda.magi2.mhc_sinkhorn",
                actual_backend_id="cuda.magi2.mhc_sinkhorn",
                requested_dtype="bfloat16",
                actual_dtype="float32",
            )
        },
    )
    with pytest.raises(StrictBackendProfileError, match="dtype drift"):
        verify_strict_readback(
            MAGI2_CUDA_STRICT_PROFILE,
            provider=dtype_drift_provider,
            requests=req,
            shape=_reduced_shape(),
        )

    # Missing readback for a requested operator -> FAIL.
    missing_provider = StaticTestReadbackProvider(
        runtime=_cuda_runtime(),
        topology=Magi2Topology(1, 1, 1),
        omit_operators=("mhc_sinkhorn",),
    )
    with pytest.raises(StrictBackendProfileError, match="missing runtime readback"):
        verify_strict_readback(
            MAGI2_CUDA_STRICT_PROFILE,
            provider=missing_provider,
            requests=req,
            shape=_reduced_shape(),
        )


def test_explicitly_approved_fallback_is_allowed_only_when_declared() -> None:
    profile_with_fb = replace(
        MAGI2_CUDA_STRICT_PROFILE,
        allow_approved_fallbacks=True,
        approved_fallbacks=(
            (
                "det_gemm",
                "rlkernel.det_gemm.sm90.v1",
                "rlkernel.det_gemm.cublaslt_nosplitk.v1",
            ),
        ),
    )
    req = (OperatorRequest("det_gemm", "rlkernel.det_gemm.sm90.v1", "bfloat16"),)
    approved_provider = StaticTestReadbackProvider(
        runtime=_cuda_runtime(),
        topology=Magi2Topology(1, 1, 1),
        overrides={
            "det_gemm": OperatorReadback(
                operator="det_gemm",
                requested_backend_id="rlkernel.det_gemm.sm90.v1",
                actual_backend_id="rlkernel.det_gemm.cublaslt_nosplitk.v1",
                requested_dtype="bfloat16",
                actual_dtype="bfloat16",
                fallback_triggered=True,
                fallback_approved=True,
                fallback_reason="explicit_cublaslt_nosplitk_qualification",
            )
        },
    )
    report = verify_strict_readback(
        profile_with_fb,
        provider=approved_provider,
        requests=req,
        shape=_reduced_shape(),
    )
    assert report.operators[0].actual_backend_id == "rlkernel.det_gemm.cublaslt_nosplitk.v1"
    assert report.operators[0].fallback_approved is True

    # Same profile STILL rejects fallback_approved=False or an undeclared fallback target.
    unapproved_flag = StaticTestReadbackProvider(
        runtime=_cuda_runtime(),
        topology=Magi2Topology(1, 1, 1),
        overrides={
            "det_gemm": OperatorReadback(
                operator="det_gemm",
                requested_backend_id="rlkernel.det_gemm.sm90.v1",
                actual_backend_id="rlkernel.det_gemm.cublaslt_nosplitk.v1",
                requested_dtype="bfloat16",
                actual_dtype="bfloat16",
                fallback_triggered=True,
                fallback_approved=False,
            )
        },
    )
    with pytest.raises(StrictBackendProfileError, match="unapproved fallback"):
        verify_strict_readback(
            profile_with_fb,
            provider=unapproved_flag,
            requests=req,
            shape=_reduced_shape(),
        )


# ---------------------------------------------------------------------------
# 4. Runtime Determinism & Cross-Vendor Guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_kwargs,expected_msg",
    [
        ({"tf32_matmul_enabled": True}, "TF32 matmul"),
        ({"tf32_cudnn_enabled": True}, "TF32 cuDNN"),
        (
            {"bf16_reduced_precision_reduction_enabled": True},
            "BF16 reduced-precision reduction",
        ),
        ({"deterministic_algorithms_enabled": False}, "deterministic algorithms must be enabled"),
        ({"deterministic_warn_only": True}, "warn_only must be False"),
        ({"cudnn_deterministic": False}, "cuDNN deterministic"),
        ({"cudnn_benchmark": True}, "cuDNN benchmark"),
        ({"workspace_config": ""}, "CUBLAS_WORKSPACE_CONFIG"),
    ],
)
def test_runtime_determinism_violations_fail_closed(
    bad_kwargs: dict[str, object],
    expected_msg: str,
) -> None:
    provider = StaticTestReadbackProvider(
        runtime=_cuda_runtime(**bad_kwargs),
        topology=Magi2Topology(1, 1, 1),
    )
    with pytest.raises(StrictBackendProfileError, match=expected_msg):
        verify_strict_readback(
            MAGI2_CUDA_STRICT_PROFILE,
            provider=provider,
            requests=MAGI2_CUDA_STRICT_PROFILE.default_requests(),
            shape=_reduced_shape(),
        )


def test_cross_vendor_cuda_vs_rocm_fails_closed() -> None:
    # ROCm runtime passed to CUDA strict profile -> FAIL.
    rocm_provider = StaticTestReadbackProvider(
        runtime=_rocm_runtime(),
        topology=Magi2Topology(1, 1, 1),
    )
    with pytest.raises(StrictBackendProfileError, match="platform mismatch"):
        verify_strict_readback(
            MAGI2_CUDA_STRICT_PROFILE,
            provider=rocm_provider,
            requests=MAGI2_CUDA_STRICT_PROFILE.default_requests(),
            shape=_reduced_shape(),
        )


# ---------------------------------------------------------------------------
# 5. Pre-Comparison Gate with Row 04 EvidenceTrace
# ---------------------------------------------------------------------------


def test_compare_traces_under_strict_profile_fails_before_comparison() -> None:
    provider = StaticTestReadbackProvider(
        runtime=_cuda_runtime(),
        topology=Magi2Topology(8, 8, 8),
    )
    good_report = verify_strict_readback(
        MAGI2_CUDA_STRICT_PROFILE,
        provider=provider,
        requests=MAGI2_CUDA_STRICT_PROFILE.default_requests(),
        shape=_full_shape(),
    )
    trace_a = _build_trace(good_report, tensor_value=1.0)
    trace_b = _build_trace(good_report, tensor_value=1.0)
    trace_diff = _build_trace(good_report, tensor_value=2.0)

    # Identical traces with verified readback pass.
    assert (
        compare_traces_under_strict_profile(
            trace_a,
            trace_b,
            profile=MAGI2_CUDA_STRICT_PROFILE,
            raise_on_mismatch=True,
        )
        is None
    )

    # Divergent tensors with verified readback reach Row 04 comparison and raise TraceMismatchError.
    with pytest.raises(TraceMismatchError):
        compare_traces_under_strict_profile(
            trace_a,
            trace_diff,
            profile=MAGI2_CUDA_STRICT_PROFILE,
            raise_on_mismatch=True,
        )

    # Tampered/unapproved fallback in actual trace MUST raise StrictBackendProfileError
    # BEFORE comparison even when tensors are completely identical or divergent!
    bad_ops = list(good_report.operators)
    bad_ops[0] = OperatorReadback(
        operator=bad_ops[0].operator,
        requested_backend_id=bad_ops[0].requested_backend_id,
        actual_backend_id="rlkernel.det_gemm.cublaslt_nosplitk.v1",
        requested_dtype="bfloat16",
        actual_dtype="bfloat16",
        fallback_triggered=True,
        fallback_approved=False,
    )
    bad_dict = good_report.to_dict()
    bad_dict["operators"] = [op.to_dict() for op in bad_ops]
    # Recompute digest so digest check passes and policy check must catch the unapproved fallback.
    from rl_engine.models.magi2.strict_backend_profile import _sha256_payload

    body = {k: v for k, v in bad_dict.items() if k != "readback_digest"}
    bad_dict["readback_digest"] = _sha256_payload(body)
    bad_report = StrictReadbackReport.from_dict(bad_dict)

    trace_bad = _build_trace(bad_report, tensor_value=99.0)
    with pytest.raises(StrictBackendProfileError, match="unapproved fallback"):
        compare_traces_under_strict_profile(
            trace_a,
            trace_bad,
            profile=MAGI2_CUDA_STRICT_PROFILE,
            raise_on_mismatch=True,
        )

    # Topology mismatch between expected (8,8,8) and actual (4,4,4) fails before comparison.
    topo4_provider = StaticTestReadbackProvider(
        runtime=_cuda_runtime(),
        topology=Magi2Topology(4, 4, 4),
    )
    topo4_report = verify_strict_readback(
        MAGI2_CUDA_STRICT_PROFILE,
        provider=topo4_provider,
        requests=MAGI2_CUDA_STRICT_PROFILE.default_requests(),
        shape=_full_shape(),
    )
    trace_topo4 = _build_trace(topo4_report, tensor_value=1.0)
    with pytest.raises(StrictBackendProfileError, match="topology mismatch"):
        compare_traces_under_strict_profile(
            trace_a,
            trace_topo4,
            profile=MAGI2_CUDA_STRICT_PROFILE,
            require_same_topology=True,
        )

    # Manifest helper attaches verified runtime cleanly.
    plain_manifest = EvidenceManifest.create(
        model_id=MODEL_ID,
        profile=CUDA_STRICT_PROFILE_ID,
        code_revision=SANDAI_CODE_REVISION,
        weights_revision=SANDAI_WEIGHTS_REVISION,
        adapter_version="none",
        runtime={},
        scheduler_config={"num_steps": 100},
    )
    attached = attach_readback_to_manifest(plain_manifest, good_report)
    assert StrictReadbackReport.from_dict(attached.runtime) == good_report
    assert attached.manifest_digest == attached.compute_digest()


# ---------------------------------------------------------------------------
# 6. Strict Environment Context Manager & Live GPU Probe (when CUDA/ROCm present)
# ---------------------------------------------------------------------------


def test_strict_backend_environment_restores_flags() -> None:
    prev_matmul = bool(torch.backends.cuda.matmul.allow_tf32)
    prev_cudnn = bool(torch.backends.cudnn.allow_tf32)
    prev_bf16_rpr = bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
    prev_det = bool(torch.are_deterministic_algorithms_enabled())
    prev_warn = bool(torch.is_deterministic_algorithms_warn_only_enabled())
    prev_cudnn_det = bool(torch.backends.cudnn.deterministic)
    prev_bench = bool(torch.backends.cudnn.benchmark)
    prev_ws = os.environ.get("CUBLAS_WORKSPACE_CONFIG")

    with strict_backend_environment(MAGI2_CUDA_STRICT_PROFILE):
        assert torch.backends.cuda.matmul.allow_tf32 is False
        assert torch.backends.cudnn.allow_tf32 is False
        assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is False
        assert torch.are_deterministic_algorithms_enabled() is True
        assert torch.is_deterministic_algorithms_warn_only_enabled() is False
        assert torch.backends.cudnn.deterministic is True
        assert torch.backends.cudnn.benchmark is False
        assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") in {":4096:8", ":16:8"}

    assert bool(torch.backends.cuda.matmul.allow_tf32) == prev_matmul
    assert bool(torch.backends.cudnn.allow_tf32) == prev_cudnn
    assert bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction) == prev_bf16_rpr
    assert bool(torch.are_deterministic_algorithms_enabled()) == prev_det
    assert bool(torch.is_deterministic_algorithms_warn_only_enabled()) == prev_warn
    assert bool(torch.backends.cudnn.deterministic) == prev_cudnn_det
    assert bool(torch.backends.cudnn.benchmark) == prev_bench
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == prev_ws


def test_duplicate_and_empty_operators_rejected() -> None:
    from rl_engine.models.magi2.strict_backend_profile import _sha256_payload

    provider = StaticTestReadbackProvider(
        runtime=_cuda_runtime(),
        topology=Magi2Topology(1, 1, 1),
    )
    good_report = verify_strict_readback(
        MAGI2_CUDA_STRICT_PROFILE,
        provider=provider,
        requests=MAGI2_CUDA_STRICT_PROFILE.default_requests(),
        shape=_reduced_shape(),
    )

    # Empty operators rejected in from_dict.
    empty_dict = good_report.to_dict()
    empty_dict["operators"] = []
    empty_body = {k: v for k, v in empty_dict.items() if k != "readback_digest"}
    empty_dict["readback_digest"] = _sha256_payload(empty_body)
    with pytest.raises(StrictBackendProfileError, match="must be non-empty"):
        StrictReadbackReport.from_dict(empty_dict)

    # Duplicate operator readbacks rejected in verify_readback_report.
    dup_dict = good_report.to_dict()
    dup_dict["operators"] = [dup_dict["operators"][0], dup_dict["operators"][0]]
    dup_body = {k: v for k, v in dup_dict.items() if k != "readback_digest"}
    dup_dict["readback_digest"] = _sha256_payload(dup_body)
    dup_report = StrictReadbackReport.from_dict(dup_dict)
    with pytest.raises(StrictBackendProfileError, match="duplicate OperatorReadback"):
        verify_readback_report(MAGI2_CUDA_STRICT_PROFILE, dup_report)

    # expected_requests enforces exact operator coverage.
    full_reqs = MAGI2_CUDA_STRICT_PROFILE.default_requests()
    with pytest.raises(StrictBackendProfileError, match="unexpected runtime readback"):
        verify_readback_report(
            MAGI2_CUDA_STRICT_PROFILE,
            good_report,
            expected_requests=full_reqs[:1],
        )


def test_pre_compare_checks_revisions_shape_and_operator_backends() -> None:
    provider = StaticTestReadbackProvider(
        runtime=_cuda_runtime(),
        topology=Magi2Topology(8, 8, 8),
    )
    req_full = _full_shape(seq_len=1024)
    req_other_seq = _full_shape(seq_len=2048)
    rep_a = verify_strict_readback(
        MAGI2_CUDA_STRICT_PROFILE,
        provider=provider,
        requests=MAGI2_CUDA_STRICT_PROFILE.default_requests(),
        shape=req_full,
    )
    rep_other_seq = verify_strict_readback(
        MAGI2_CUDA_STRICT_PROFILE,
        provider=provider,
        requests=MAGI2_CUDA_STRICT_PROFILE.default_requests(),
        shape=req_other_seq,
    )
    trace_a = _build_trace(rep_a, tensor_value=1.0)
    trace_other_seq = _build_trace(rep_other_seq, tensor_value=1.0)

    # Same matched_shape_id but different concrete seq_len rejected when require_same_shape=True.
    with pytest.raises(StrictBackendProfileError, match="shape mismatch"):
        compare_traces_under_strict_profile(
            trace_a,
            trace_other_seq,
            profile=MAGI2_CUDA_STRICT_PROFILE,
            require_same_shape=True,
        )
    # Allowed when require_same_shape=False and matched_shape_id matches.
    res = compare_traces_under_strict_profile(
        trace_a,
        trace_other_seq,
        profile=MAGI2_CUDA_STRICT_PROFILE,
        require_same_shape=False,
    )
    assert res is not None and res.matched is True

    # Revision mismatch rejected before comparison.
    wrong_code_manifest = EvidenceManifest.create(
        model_id=MODEL_ID,
        profile=rep_a.profile_id,
        code_revision="deadbeef" * 5,
        weights_revision=SANDAI_WEIGHTS_REVISION,
        adapter_version="none",
        runtime=rep_a.to_manifest_runtime(),
        scheduler_config={"num_steps": 100},
    )
    wrong_code_trace = EvidenceTrace.create(manifest=wrong_code_manifest, steps=trace_a.steps)
    with pytest.raises(StrictBackendProfileError, match="code_revision"):
        compare_traces_under_strict_profile(
            trace_a,
            wrong_code_trace,
            profile=MAGI2_CUDA_STRICT_PROFILE,
        )

    wrong_weights_manifest = EvidenceManifest.create(
        model_id=MODEL_ID,
        profile=rep_a.profile_id,
        code_revision=SANDAI_CODE_REVISION,
        weights_revision="cafebabe" * 5,
        adapter_version="none",
        runtime=rep_a.to_manifest_runtime(),
        scheduler_config={"num_steps": 100},
    )
    wrong_weights_trace = EvidenceTrace.create(manifest=wrong_weights_manifest, steps=trace_a.steps)
    with pytest.raises(StrictBackendProfileError, match="weights_revision"):
        compare_traces_under_strict_profile(
            trace_a,
            wrong_weights_trace,
            profile=MAGI2_CUDA_STRICT_PROFILE,
        )

    # Two different approved backends for the same operator rejected before comparison.
    alt_reqs = tuple(
        (
            replace(r, requested_backend_id="rlkernel.det_gemm.cublaslt_nosplitk.v1")
            if r.operator == "det_gemm"
            else r
        )
        for r in MAGI2_CUDA_STRICT_PROFILE.default_requests()
    )
    rep_alt = verify_strict_readback(
        MAGI2_CUDA_STRICT_PROFILE,
        provider=provider,
        requests=alt_reqs,
        shape=req_full,
    )
    trace_alt = _build_trace(rep_alt, tensor_value=1.0)
    with pytest.raises(StrictBackendProfileError, match="operator readback mismatch"):
        compare_traces_under_strict_profile(
            trace_a,
            trace_alt,
            profile=MAGI2_CUDA_STRICT_PROFILE,
        )


def test_torch_runtime_readback_provider_surfaces_extra_operators() -> None:
    req = (OperatorRequest("det_gemm", "rlkernel.det_gemm.sm90.v1", "bfloat16"),)
    obs = {
        "det_gemm": OperatorReadback(
            operator="det_gemm",
            requested_backend_id="rlkernel.det_gemm.sm90.v1",
            actual_backend_id="rlkernel.det_gemm.sm90.v1",
            requested_dtype="bfloat16",
            actual_dtype="bfloat16",
        ),
        "mhc_sinkhorn": OperatorReadback(
            operator="mhc_sinkhorn",
            requested_backend_id="cuda.magi2.mhc_sinkhorn",
            actual_backend_id="cuda.magi2.mhc_sinkhorn",
            requested_dtype="bfloat16",
            actual_dtype="bfloat16",
        ),
    }
    provider = TorchRuntimeReadbackProvider(
        topology=Magi2Topology(1, 1, 1),
        operator_readbacks=obs,
    )
    returned = provider.read_operator_readbacks(req)
    assert [r.operator for r in returned] == ["det_gemm", "mhc_sinkhorn"]

    if torch.cuda.is_available():
        platform = "rocm" if getattr(torch.version, "hip", None) else "cuda"
        profile = get_strict_backend_profile(platform)
        with strict_backend_environment(profile):
            with pytest.raises(StrictBackendProfileError, match="unexpected runtime readback"):
                verify_strict_readback(
                    profile,
                    provider=provider,
                    requests=(profile.default_requests()[0],),
                    shape=_reduced_shape(),
                )


def test_per_operator_fp32_dtypes_and_real_det_gemm_ids() -> None:
    # Real CUDA and ROCm det_gemm_backend_id() values are accepted.
    assert "rlkernel.det_gemm.sm90.v1" in MAGI2_CUDA_STRICT_PROFILE.approved_backends["det_gemm"]
    assert (
        "rlkernel.det_gemm.cublaslt_nosplitk.v1"
        in MAGI2_CUDA_STRICT_PROFILE.approved_backends["det_gemm"]
    )
    assert (
        "rlkernel.det_gemm.triton_mfma_rocm.v1"
        in MAGI2_ROCM_STRICT_PROFILE.approved_backends["det_gemm"]
    )
    assert (
        "rlkernel.det_gemm.triton_tree_rocm.v1"
        in MAGI2_ROCM_STRICT_PROFILE.approved_backends["det_gemm"]
    )
    # Bogus legacy IDs are rejected.
    provider = StaticTestReadbackProvider(runtime=_cuda_runtime(), topology=Magi2Topology(1, 1, 1))
    with pytest.raises(StrictBackendProfileError, match="not in approved backends"):
        verify_strict_readback(
            MAGI2_CUDA_STRICT_PROFILE,
            provider=provider,
            requests=(OperatorRequest("det_gemm", "cuda.det_gemm.sm90", "bfloat16"),),
            shape=_reduced_shape(),
        )

    # FP32 SwiGLU7 (rows 10 & 15) and BF16-input/FP32-compute readbacks are accepted.
    fp32_reqs = (
        OperatorRequest(
            "modal_dense_swiglu7",
            "cuda.magi2.modal_dense_swiglu7",
            requested_dtype="float32",
            input_dtype="bfloat16",
            compute_dtype="float32",
        ),
        OperatorRequest(
            "routed_expert_swiglu7",
            "cuda.magi2.routed_expert_swiglu7",
            requested_dtype="float32",
            input_dtype="bfloat16",
            compute_dtype="float32",
        ),
        OperatorRequest(
            "det_gemm",
            "rlkernel.det_gemm.sm90.v1",
            requested_dtype="bfloat16",
        ),
    )
    rep = verify_strict_readback(
        MAGI2_CUDA_STRICT_PROFILE,
        provider=provider,
        requests=fp32_reqs,
        shape=_reduced_shape(),
    )
    restored = StrictReadbackReport.from_dict(rep.to_dict())
    assert restored == rep
    assert verify_readback_report(MAGI2_CUDA_STRICT_PROFILE, restored) == rep

    # FP32 is still rejected on BF16-only operators (e.g., det_gemm, varlen_sink_attention).
    with pytest.raises(StrictBackendProfileError, match="not in approved dtypes"):
        verify_strict_readback(
            MAGI2_CUDA_STRICT_PROFILE,
            provider=provider,
            requests=(OperatorRequest("det_gemm", "rlkernel.det_gemm.sm90.v1", "float32"),),
            shape=_reduced_shape(),
        )

    # Per-layer fallback/readback records distinguish layer indices cleanly.
    layer_reqs = (
        OperatorRequest("mhc_sinkhorn", "cuda.magi2.mhc_sinkhorn", "bfloat16", layer=0),
        OperatorRequest("mhc_sinkhorn", "cuda.magi2.mhc_sinkhorn", "bfloat16", layer=1),
    )
    layer_rep = verify_strict_readback(
        MAGI2_CUDA_STRICT_PROFILE,
        provider=provider,
        requests=layer_reqs,
        shape=_reduced_shape(),
    )
    assert [op.layer for op in layer_rep.operators] == [0, 1]
    assert StrictReadbackReport.from_dict(layer_rep.to_dict()) == layer_rep


def test_swiglu7_requires_fp32_compute_and_fp32_io_adapters() -> None:
    provider = StaticTestReadbackProvider(runtime=_cuda_runtime(), topology=Magi2Topology(1, 1, 1))
    # Default requests cover all 9 operators (incl. fp32_io_adapters) and pass verification.
    default_reqs = MAGI2_CUDA_STRICT_PROFILE.default_requests()
    by_op = {r.operator: r for r in default_reqs}
    assert "fp32_io_adapters" in by_op
    assert by_op["fp32_io_adapters"].requested_dtype == "float32"
    assert by_op["fp32_io_adapters"].compute_dtype == "float32"
    assert by_op["modal_dense_swiglu7"].compute_dtype == "float32"
    assert by_op["routed_expert_swiglu7"].compute_dtype == "float32"
    assert by_op["modal_dense_swiglu7"].input_dtype == "bfloat16"
    rep_def = verify_strict_readback(
        MAGI2_CUDA_STRICT_PROFILE,
        provider=provider,
        requests=default_reqs,
        shape=_reduced_shape(),
    )
    assert len(rep_def.operators) == 9

    for op in ("modal_dense_swiglu7", "routed_expert_swiglu7"):
        bid = MAGI2_CUDA_STRICT_PROFILE.approved_backends[op][0]
        # Request with compute_dtype="bfloat16" must be rejected.
        with pytest.raises(StrictBackendProfileError, match="approved compute dtypes"):
            verify_strict_readback(
                MAGI2_CUDA_STRICT_PROFILE,
                provider=provider,
                requests=(
                    OperatorRequest(
                        op, bid, "float32", input_dtype="bfloat16", compute_dtype="bfloat16"
                    ),
                ),
                shape=_reduced_shape(),
            )
        # Request omitting compute_dtype + readback reporting compute_dtype="bfloat16" rejected.
        bad_rb = OperatorReadback(op, bid, bid, "float32", "float32", compute_dtype="bfloat16")
        bad_prov = StaticTestReadbackProvider(
            runtime=_cuda_runtime(),
            topology=Magi2Topology(1, 1, 1),
            overrides={op: bad_rb},
        )
        with pytest.raises(StrictBackendProfileError, match="approved compute dtypes"):
            verify_strict_readback(
                MAGI2_CUDA_STRICT_PROFILE,
                provider=bad_prov,
                requests=(OperatorRequest(op, bid, "float32"),),
                shape=_reduced_shape(),
            )
        # Readback omitting compute_dtype completely must also be rejected.
        missing_compute_rb = OperatorReadback(
            op, bid, bid, "float32", "float32", compute_dtype=None
        )
        missing_prov = StaticTestReadbackProvider(
            runtime=_cuda_runtime(),
            topology=Magi2Topology(1, 1, 1),
            overrides={op: missing_compute_rb},
        )
        with pytest.raises(StrictBackendProfileError, match="must declare compute_dtype"):
            verify_strict_readback(
                MAGI2_CUDA_STRICT_PROFILE,
                provider=missing_prov,
                requests=(OperatorRequest(op, bid, "float32"),),
                shape=_reduced_shape(),
            )

    # input_dtype drift and unapproved input_dtype must be caught.
    sw_bid = MAGI2_CUDA_STRICT_PROFILE.approved_backends["modal_dense_swiglu7"][0]
    with pytest.raises(StrictBackendProfileError, match="input_dtype"):
        verify_strict_readback(
            MAGI2_CUDA_STRICT_PROFILE,
            provider=provider,
            requests=(
                OperatorRequest(
                    "modal_dense_swiglu7",
                    sw_bid,
                    "float32",
                    input_dtype="float16",
                    compute_dtype="float32",
                ),
            ),
            shape=_reduced_shape(),
        )
    drift_rb = OperatorReadback(
        "modal_dense_swiglu7",
        sw_bid,
        sw_bid,
        "float32",
        "float32",
        input_dtype="float32",
        compute_dtype="float32",
    )
    drift_prov = StaticTestReadbackProvider(
        runtime=_cuda_runtime(),
        topology=Magi2Topology(1, 1, 1),
        overrides={"modal_dense_swiglu7": drift_rb},
    )
    with pytest.raises(StrictBackendProfileError, match="input_dtype drift"):
        verify_strict_readback(
            MAGI2_CUDA_STRICT_PROFILE,
            provider=drift_prov,
            requests=(
                OperatorRequest(
                    "modal_dense_swiglu7",
                    sw_bid,
                    "float32",
                    input_dtype="bfloat16",
                    compute_dtype="float32",
                ),
            ),
            shape=_reduced_shape(),
        )

    # fp32_io_adapters rejects BF16.
    io_bid = MAGI2_CUDA_STRICT_PROFILE.approved_backends["fp32_io_adapters"][0]
    with pytest.raises(StrictBackendProfileError, match="not in approved dtypes"):
        verify_strict_readback(
            MAGI2_CUDA_STRICT_PROFILE,
            provider=provider,
            requests=(OperatorRequest("fp32_io_adapters", io_bid, "bfloat16"),),
            shape=_reduced_shape(),
        )

    # TorchRuntimeReadbackProvider looks up by (operator, layer) cleanly.
    r0 = OperatorRequest("mhc_sinkhorn", "cuda.magi2.mhc_sinkhorn", "bfloat16", layer=0)
    r1 = OperatorRequest("mhc_sinkhorn", "cuda.magi2.mhc_sinkhorn", "bfloat16", layer=1)
    rb0 = OperatorReadback(
        "mhc_sinkhorn",
        "cuda.magi2.mhc_sinkhorn",
        "cuda.magi2.mhc_sinkhorn",
        "bfloat16",
        "bfloat16",
        layer=0,
    )
    rb1 = OperatorReadback(
        "mhc_sinkhorn",
        "cuda.magi2.mhc_sinkhorn",
        "cuda.magi2.mhc_sinkhorn",
        "bfloat16",
        "bfloat16",
        layer=1,
    )
    tp = TorchRuntimeReadbackProvider(
        topology=Magi2Topology(1, 1, 1),
        operator_readbacks={r0.key: rb0, r1.key: rb1},
    )
    assert tp.read_operator_readbacks((r0, r1)) == (rb0, rb1)

    # Mixed None/int layer mismatch raises StrictBackendProfileError (not TypeError).
    reqs_none = tuple(
        (
            OperatorRequest("mhc_sinkhorn", "cuda.magi2.mhc_sinkhorn", "bfloat16", layer=None)
            if r.operator == "mhc_sinkhorn"
            else r
        )
        for r in default_reqs
    )
    reqs_l0 = tuple(
        (
            OperatorRequest("mhc_sinkhorn", "cuda.magi2.mhc_sinkhorn", "bfloat16", layer=0)
            if r.operator == "mhc_sinkhorn"
            else r
        )
        for r in default_reqs
    )
    t_none = _build_trace(
        verify_strict_readback(
            MAGI2_CUDA_STRICT_PROFILE, provider=provider, requests=reqs_none, shape=_reduced_shape()
        ),
        tensor_value=1.0,
    )
    t_l0 = _build_trace(
        verify_strict_readback(
            MAGI2_CUDA_STRICT_PROFILE, provider=provider, requests=reqs_l0, shape=_reduced_shape()
        ),
        tensor_value=1.0,
    )
    with pytest.raises(StrictBackendProfileError, match="operator readback mismatch"):
        compare_traces_under_strict_profile(t_none, t_l0, profile=MAGI2_CUDA_STRICT_PROFILE)


def test_partial_trace_and_runtime_env_mismatch_rejected_before_compare() -> None:
    provider = StaticTestReadbackProvider(runtime=_cuda_runtime(), topology=Magi2Topology(8, 8, 8))
    # Single-operator trace must fail by default (full profile coverage required).
    single_req = (OperatorRequest("det_gemm", "rlkernel.det_gemm.sm90.v1", "bfloat16"),)
    single_rep = verify_strict_readback(
        MAGI2_CUDA_STRICT_PROFILE,
        provider=provider,
        requests=single_req,
        shape=_full_shape(),
    )
    single_trace = _build_trace(single_rep, tensor_value=1.0)
    with pytest.raises(StrictBackendProfileError, match="missing runtime readback for profile"):
        compare_traces_under_strict_profile(
            single_trace,
            single_trace,
            profile=MAGI2_CUDA_STRICT_PROFILE,
        )
    # Allowed only when caller explicitly supplies expected_requests matching the subset.
    res_sub = compare_traces_under_strict_profile(
        single_trace,
        single_trace,
        profile=MAGI2_CUDA_STRICT_PROFILE,
        expected_requests=single_req,
    )
    assert res_sub is not None and res_sub.matched is True

    # Different GPU device_name, CUDA runtime_version, or torch_version fail by default.
    rep_h100 = verify_strict_readback(
        MAGI2_CUDA_STRICT_PROFILE,
        provider=provider,
        requests=MAGI2_CUDA_STRICT_PROFILE.default_requests(),
        shape=_full_shape(),
    )
    trace_h100 = _build_trace(rep_h100, tensor_value=1.0)
    for bad_rt, field_name in (
        (_cuda_runtime(device_name="NVIDIA H20"), "device_name"),
        (_cuda_runtime(runtime_version="13.0"), "runtime_version"),
        (_cuda_runtime(torch_version="2.14.0+cu130"), "torch_version"),
    ):
        other_provider = StaticTestReadbackProvider(runtime=bad_rt, topology=Magi2Topology(8, 8, 8))
        rep_other = verify_strict_readback(
            MAGI2_CUDA_STRICT_PROFILE,
            provider=other_provider,
            requests=MAGI2_CUDA_STRICT_PROFILE.default_requests(),
            shape=_full_shape(),
        )
        trace_other = _build_trace(rep_other, tensor_value=1.0)
        with pytest.raises(StrictBackendProfileError, match=field_name):
            compare_traces_under_strict_profile(
                trace_h100,
                trace_other,
                profile=MAGI2_CUDA_STRICT_PROFILE,
            )
        # Opt-out passes strict pre-compare gate.
        opt_out = compare_traces_under_strict_profile(
            trace_h100,
            trace_other,
            profile=MAGI2_CUDA_STRICT_PROFILE,
            require_same_runtime_env=False,
        )
        assert opt_out is not None and opt_out.matched is True


def test_torch_provider_topology_guard_and_row22_reduced_head_shapes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Without a process group, world_size > 1 must fail closed.
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    bad_provider = TorchRuntimeReadbackProvider(
        topology=Magi2Topology(8, 8, 8),
        operator_readbacks={},
    )
    with pytest.raises(StrictBackendProfileError, match="only world_size=1 is valid"):
        bad_provider.read_topology()
    ok_single = TorchRuntimeReadbackProvider(
        topology=Magi2Topology(1, 1, 1),
        operator_readbacks={},
    )
    assert ok_single.read_topology().world_size == 1

    # With an initialized process group, mismatched world_size fails closed.
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    with pytest.raises(StrictBackendProfileError, match="!= torch.distributed world_size"):
        bad_provider.read_topology()
    matching_pg = TorchRuntimeReadbackProvider(
        topology=Magi2Topology(2, 1, 2),
        operator_readbacks={},
    )
    assert matching_pg.read_topology().triple == (2, 1, 2)

    # Row 22 dummy-slot reduced shapes (3 heads @ EP2, 6 heads @ EP4) are approved.
    provider = StaticTestReadbackProvider(runtime=_cuda_runtime(), topology=Magi2Topology(2, 1, 2))
    rep3 = verify_strict_readback(
        MAGI2_CUDA_STRICT_PROFILE,
        provider=provider,
        requests=MAGI2_CUDA_STRICT_PROFILE.default_requests(),
        shape=_reduced_shape(moe_num_heads=3),
    )
    assert rep3.matched_shape_id == MAGI2_PREVIEW_REDUCED_3HEAD_SHAPE.shape_id
    provider4 = StaticTestReadbackProvider(runtime=_cuda_runtime(), topology=Magi2Topology(4, 1, 4))
    rep6 = verify_strict_readback(
        MAGI2_CUDA_STRICT_PROFILE,
        provider=provider4,
        requests=MAGI2_CUDA_STRICT_PROFILE.default_requests(),
        shape=_reduced_shape(moe_num_heads=6),
    )
    assert rep6.matched_shape_id == MAGI2_PREVIEW_REDUCED_6HEAD_SHAPE.shape_id


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_torch_runtime_readback_provider_live_gpu() -> None:
    """Verify live GPU determinism flags and topology guard (operator readbacks are synthetic)."""
    platform = "rocm" if getattr(torch.version, "hip", None) else "cuda"
    profile = get_strict_backend_profile(platform)
    reqs = profile.default_requests()
    obs = {
        r.operator: OperatorReadback(
            operator=r.operator,
            requested_backend_id=r.requested_backend_id,
            actual_backend_id=r.requested_backend_id,
            requested_dtype=r.requested_dtype,
            actual_dtype=r.requested_dtype,
            input_dtype=r.input_dtype,
            compute_dtype=r.compute_dtype,
        )
        for r in reqs
    }
    with strict_backend_environment(profile):
        provider = TorchRuntimeReadbackProvider(
            topology=Magi2Topology(1, 1, 1),
            operator_readbacks=obs,
        )
        report = verify_strict_readback(
            profile,
            provider=provider,
            requests=reqs,
            shape=_reduced_shape(),
            expected_topology=Magi2Topology(1, 1, 1),
        )
    assert report.platform == platform
    assert report.runtime.device_name
    assert report.runtime.deterministic_algorithms_enabled is True
