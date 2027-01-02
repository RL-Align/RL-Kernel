# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for MAGI-2 482B strict backend profile readback (RFC #1654 row 03)."""

from __future__ import annotations

import json
from typing import Any

import pytest
import torch

from rl_engine.models.magi2.checkpoint_identity import MAGI2_482B_MODEL_ID, MODEL_ID
from rl_engine.models.magi2.strict_backend_profile import (
    BACKEND_PROFILE_SCHEMA_VERSION,
    CUDA_STRICT_PROFILE_ID,
    DETERMINISTIC_CUBLAS_WORKSPACE_CONFIG,
    MAGI2_482B_CUDA_STRICT_PROFILE,
    MAGI2_482B_CUDA_STRICT_PROFILE_ID,
    MAGI2_482B_FULL_SHAPE,
    PROFILE_SCHEMA_VERSION,
    BackendProbeState,
    BackendProfileReadbackProvider,
    Magi2ShapeRequest,
    Magi2Topology,
    OperatorReadback,
    RuntimeDeterminismReadback,
    SideBackendReadback,
    StaticEngineBackendProbe,
    StaticTestReadbackProvider,
    StrictBackendProfileError,
    StrictReadbackReport,
    compare_strict_backend_profiles,
    get_strict_backend_profile,
    verify_side_backend_readback,
    verify_strict_readback,
)


def _engine_readback(**overrides: Any) -> SideBackendReadback:
    base: dict[str, Any] = dict(
        schema_version=BACKEND_PROFILE_SCHEMA_VERSION,
        profile_id=MAGI2_482B_CUDA_STRICT_PROFILE_ID,
        model_id=MAGI2_482B_MODEL_ID,
        side="engine",
        platform="cuda",
        observation_source="synthetic",
        probe_source="synthetic",
        quality_level="exact",
        global_deterministic_flag=True,
        deterministic_warn_only=False,
        attention_backend="flash_attn_4",
        attention_requested_backend="flash_attn_4",
        attention_deterministic=True,
        topology=Magi2Topology(8, 8, 8),
        nccl_algo="Ring",
        nccl_proto="Simple",
        offload="layerwise:32/40",
        allow_tf32=False,
        allow_cudnn_tf32=False,
        float32_matmul_precision="highest",
        allow_bf16_reduced_precision_reduction=False,
        torch_version="2.15.0+cu130",
        triton_version="3.8.0",
        cuda_version="13.0",
        driver_version="580.126",
        device_name="NVIDIA B200",
    )
    base.update(overrides)
    return SideBackendReadback(**base)


def _trainer_readback(**overrides: Any) -> SideBackendReadback:
    base: dict[str, Any] = dict(
        schema_version=BACKEND_PROFILE_SCHEMA_VERSION,
        profile_id=MAGI2_482B_CUDA_STRICT_PROFILE_ID,
        model_id=MAGI2_482B_MODEL_ID,
        side="trainer",
        platform="cuda",
        observation_source="synthetic",
        probe_source="synthetic",
        quality_level=None,
        global_deterministic_flag=False,
        deterministic_warn_only=False,
        attention_backend="flash_attn_4",
        attention_requested_backend="flash_attn_4",
        attention_deterministic=True,
        topology=Magi2Topology(8, 8, 8),
        nccl_algo="Ring",
        nccl_proto="Simple",
        offload=None,
        field_status={"offload": "not_applicable"},
        allow_tf32=False,
        allow_cudnn_tf32=False,
        float32_matmul_precision="highest",
        allow_bf16_reduced_precision_reduction=False,
        torch_version="2.11.0+cu130",
        triton_version="3.6.0",
        cuda_version="13.0",
        driver_version="580.126",
        device_name="NVIDIA B200",
    )
    base.update(overrides)
    return SideBackendReadback(**base)


def _shape_482b(**overrides: Any) -> Magi2ShapeRequest:
    base: dict[str, Any] = dict(
        hidden_size=6144,
        num_streams=4,
        num_attention_heads=64,
        head_dim=128,
        moe_num_heads=16,
        moe_num_experts=256,
        moe_top_k=8,
        seq_len=1024,
        batch_size=1,
        dtype="bfloat16",
        attention_width=8192,
        num_kv_heads=8,
    )
    base.update(overrides)
    return Magi2ShapeRequest(**base)


# ---------------------------------------------------------------------------
# 1. Profile lookup, Preview compatibility, 482B shape and topology alias
# ---------------------------------------------------------------------------


def test_482b_profile_lookup_is_separate_from_preview() -> None:
    assert PROFILE_SCHEMA_VERSION == "magi2-preview-backend-profile-v1"
    assert BACKEND_PROFILE_SCHEMA_VERSION == "magi2-482b-backend-profile-v1"
    preview_cuda = get_strict_backend_profile("cuda")
    assert preview_cuda.profile_id == CUDA_STRICT_PROFILE_ID
    assert preview_cuda.schema_version == PROFILE_SCHEMA_VERSION
    assert preview_cuda.model_id == MODEL_ID
    assert preview_cuda.approved_shapes[0].hidden_size == 3072
    assert preview_cuda.to_dict()["schema_version"] == PROFILE_SCHEMA_VERSION

    profile_482b = get_strict_backend_profile(MAGI2_482B_CUDA_STRICT_PROFILE_ID)
    assert profile_482b is MAGI2_482B_CUDA_STRICT_PROFILE
    assert profile_482b.model_id == MAGI2_482B_MODEL_ID
    assert profile_482b.schema_version == BACKEND_PROFILE_SCHEMA_VERSION
    assert profile_482b.to_dict()["schema_version"] == BACKEND_PROFILE_SCHEMA_VERSION
    assert profile_482b.approved_shapes == (MAGI2_482B_FULL_SHAPE,)
    assert profile_482b.allow_approved_fallbacks is False


def test_482b_profile_does_not_require_cublas_workspace_config() -> None:
    # The 482B readback records and compares the four numerics switches but does
    # not observe CUBLAS_WORKSPACE_CONFIG; the flag must not claim to enforce it.
    assert MAGI2_482B_CUDA_STRICT_PROFILE.require_cublas_workspace_config is False
    assert (
        get_strict_backend_profile(CUDA_STRICT_PROFILE_ID).require_cublas_workspace_config is True
    )


def test_preview_reader_keeps_rejecting_new_keys() -> None:
    preview_runtime = RuntimeDeterminismReadback(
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
    preview_shape = Magi2ShapeRequest(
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
    preview_profile = get_strict_backend_profile(CUDA_STRICT_PROFILE_ID)
    provider = StaticTestReadbackProvider(
        runtime=preview_runtime,
        topology=Magi2Topology(1, 1, 1),
    )
    report = verify_strict_readback(
        preview_profile,
        provider=provider,
        requests=preview_profile.default_requests(),
        shape=preview_shape,
    )
    restored = StrictReadbackReport.from_dict(report.to_dict())
    assert restored == report
    assert restored.schema_version == PROFILE_SCHEMA_VERSION

    # Preview reader rejects unknown keys, including the 482B profile fields.
    poisoned = report.to_dict()
    poisoned["quality_level"] = "exact"
    with pytest.raises(StrictBackendProfileError, match="unexpected keys"):
        StrictReadbackReport.from_dict(poisoned)

    # The 482B profile is routed through the 482B contract, not the Preview reader.
    with pytest.raises(StrictBackendProfileError, match="verify_side_backend_readback"):
        verify_strict_readback(
            MAGI2_482B_CUDA_STRICT_PROFILE,
            provider=provider,
            requests=MAGI2_482B_CUDA_STRICT_PROFILE.default_requests(),
            shape=_shape_482b(),
        )


def test_482b_shape_supports_attention_width_and_kv_heads() -> None:
    assert MAGI2_482B_FULL_SHAPE.hidden_size == 6144
    assert MAGI2_482B_FULL_SHAPE.num_attention_heads == 64
    assert MAGI2_482B_FULL_SHAPE.head_dim == 128
    assert MAGI2_482B_FULL_SHAPE.attention_width == 8192
    assert MAGI2_482B_FULL_SHAPE.num_kv_heads == 8
    assert MAGI2_482B_FULL_SHAPE.moe_num_heads == 16
    assert MAGI2_482B_FULL_SHAPE.moe_num_experts == 256
    assert MAGI2_482B_FULL_SHAPE.moe_total_experts == 4096
    assert MAGI2_482B_FULL_SHAPE.moe_top_k == 8

    request = _shape_482b()
    assert MAGI2_482B_CUDA_STRICT_PROFILE.match_shape(request) is MAGI2_482B_FULL_SHAPE
    assert request.to_dict()["attention_width"] == 8192
    assert request.to_dict()["num_kv_heads"] == 8
    assert Magi2ShapeRequest.from_dict(request.to_dict()) == request

    # Preview validation is unchanged: 64*128 != 6144 still fails without attention_width.
    with pytest.raises(StrictBackendProfileError, match="!= hidden_size"):
        Magi2ShapeRequest(
            hidden_size=6144,
            num_streams=4,
            num_attention_heads=64,
            head_dim=128,
            moe_num_heads=16,
            moe_num_experts=256,
            moe_top_k=8,
            seq_len=128,
            batch_size=1,
        )
    # Optional fields participate in matching: omitting them does not match the 482B shape.
    without_optional = Magi2ShapeRequest(
        hidden_size=6144,
        num_streams=4,
        num_attention_heads=64,
        head_dim=128,
        moe_num_heads=16,
        moe_num_experts=256,
        moe_top_k=8,
        seq_len=128,
        batch_size=1,
        attention_width=8192,
    )
    assert MAGI2_482B_CUDA_STRICT_PROFILE.match_shape(without_optional) is None


def test_topology_stores_cp_size_once_and_exposes_sp_alias() -> None:
    topology = Magi2Topology(8, 8, 8)
    assert topology.sp_size == topology.cp_size == 8
    assert "sp_size" not in topology.to_dict()
    with pytest.raises(StrictBackendProfileError, match="unexpected keys"):
        Magi2Topology.from_dict({**topology.to_dict(), "sp_size": 8})


# ---------------------------------------------------------------------------
# 2. Side readback round-trip, digest, field status and cp_size persistence
# ---------------------------------------------------------------------------


def test_side_readback_round_trip_digest_and_cp_size() -> None:
    readback = _engine_readback()
    assert len(readback.readback_digest) == 64
    assert readback.sp_size == 8
    payload = readback.to_dict()
    assert payload["schema_version"] == BACKEND_PROFILE_SCHEMA_VERSION
    assert payload["topology"]["cp_size"] == 8
    assert payload["probe_source"] == "synthetic"
    assert payload["field_source"]["attention_backend"] == "synthetic"
    assert payload["field_source"]["torch_version"] == "synthetic"
    serialized = json.dumps(payload, sort_keys=True)
    assert "sp_size" not in serialized
    assert readback.to_json()

    restored = SideBackendReadback.from_dict(payload)
    assert restored == readback

    # Digest tampering fails closed.
    tampered = readback.to_dict()
    tampered["allow_tf32"] = True
    with pytest.raises(StrictBackendProfileError, match="readback_digest mismatch"):
        SideBackendReadback.from_dict(tampered)

    # Unknown keys (including the read-only sp_size alias) are rejected.
    with pytest.raises(StrictBackendProfileError, match="unexpected keys"):
        SideBackendReadback.from_dict({**readback.to_dict(), "sp_size": 8})

    # Observed fields must carry values; non-observed fields must not.
    with pytest.raises(StrictBackendProfileError, match="status='observed' but no value"):
        _engine_readback(quality_level=None, field_status={"quality_level": "observed"})
    with pytest.raises(StrictBackendProfileError, match="must have value None"):
        _trainer_readback(offload="none", field_status={"offload": "not_applicable"})
    with pytest.raises(StrictBackendProfileError, match="readback_digest mismatch"):
        _engine_readback(readback_digest="0" * 64)

    # Field sources must name real sources; probe-owned fields inherit probe_source.
    with pytest.raises(StrictBackendProfileError, match="field_source"):
        _engine_readback(field_source={"allow_tf32": "made_up"})
    with pytest.raises(StrictBackendProfileError, match="probe_source"):
        _engine_readback(probe_source="made_up")
    mixed = _engine_readback(probe_source="synthetic", field_source={"allow_tf32": "live_gpu"})
    assert mixed.source_of("allow_tf32") == "live_gpu"
    assert mixed.source_of("attention_backend") == "synthetic"

    # Duplicate operator keys are rejected before comparison.
    op = OperatorReadback(
        operator="det_gemm",
        requested_backend_id="rlkernel.det_gemm.sm90.v1",
        actual_backend_id="rlkernel.det_gemm.sm90.v1",
        requested_dtype="bfloat16",
        actual_dtype="bfloat16",
    )
    with pytest.raises(StrictBackendProfileError, match="duplicate OperatorReadback"):
        _engine_readback(operators=(op, op))


# ---------------------------------------------------------------------------
# 3. Passing comparisons and allowed differences
# ---------------------------------------------------------------------------


def test_strict_compare_accepts_equal_sides_and_reports_allowed_differences() -> None:
    comparison = compare_strict_backend_profiles(
        MAGI2_482B_CUDA_STRICT_PROFILE,
        engine=_engine_readback(),
        trainer=_trainer_readback(),
    )
    assert comparison.profile_id == MAGI2_482B_CUDA_STRICT_PROFILE_ID
    assert comparison.model_id == MAGI2_482B_MODEL_ID
    assert comparison.engine_readback_digest == _engine_readback().readback_digest
    assert comparison.trainer_readback_digest == _trainer_readback().readback_digest

    differences = comparison.allowed_differences
    assert differences["torch_version"]["engine"] == "2.15.0+cu130"
    assert differences["torch_version"]["trainer"] == "2.11.0+cu130"
    assert differences["triton_version"]["engine"] == "3.8.0"
    assert differences["triton_version"]["trainer"] == "3.6.0"
    assert differences["global_deterministic_flag"] == {
        "engine": True,
        "engine_status": "observed",
        "trainer": False,
        "trainer_status": "observed",
    }
    assert differences["offload"]["engine"] == "layerwise:32/40"
    assert differences["offload"]["engine_status"] == "observed"
    assert differences["offload"]["trainer_status"] == "not_applicable"
    assert "attention_backend" not in differences
    assert "attention_requested_backend" not in differences
    assert comparison.engine_observation_source == "synthetic"
    assert comparison.trainer_observation_source == "synthetic"
    assert comparison.engine_probe_source == "synthetic"
    assert comparison.trainer_probe_source == "synthetic"
    assert comparison.operators_checked is False
    assert comparison.operator_count == 0
    payload = comparison.to_dict()
    assert payload["schema_version"] == BACKEND_PROFILE_SCHEMA_VERSION
    assert payload["operators_checked"] is False
    assert payload["operator_count"] == 0
    assert payload["engine_observation_source"] == "synthetic"
    assert payload["trainer_probe_source"] == "synthetic"

    # A missing/unavailable version on one side is also shown, not rejected.
    missing_triton = _trainer_readback(triton_version=None)
    comparison2 = compare_strict_backend_profiles(
        MAGI2_482B_CUDA_STRICT_PROFILE,
        engine=_engine_readback(),
        trainer=missing_triton,
    )
    assert comparison2.allowed_differences["triton_version"]["trainer_status"] == "unavailable"
    assert comparison2.operators_checked is False


def test_switches_need_not_be_off_but_must_match_across_sides() -> None:
    enabled = dict(
        allow_tf32=True,
        allow_cudnn_tf32=True,
        float32_matmul_precision="high",
        allow_bf16_reduced_precision_reduction=True,
    )
    comparison = compare_strict_backend_profiles(
        MAGI2_482B_CUDA_STRICT_PROFILE,
        engine=_engine_readback(**enabled),
        trainer=_trainer_readback(**enabled),
    )
    assert comparison.profile_id == MAGI2_482B_CUDA_STRICT_PROFILE_ID


def _det_gemm_op(
    backend_id: str = "rlkernel.det_gemm.sm90.v1",
    *,
    layer: int | None = None,
) -> OperatorReadback:
    return OperatorReadback(
        operator="det_gemm",
        requested_backend_id=backend_id,
        actual_backend_id=backend_id,
        requested_dtype="bfloat16",
        actual_dtype="bfloat16",
        layer=layer,
    )


def test_matching_operator_readbacks_pass_and_report_checked_count() -> None:
    engine_ops = (
        _det_gemm_op(),
        OperatorReadback(
            operator="mhc_sinkhorn",
            requested_backend_id="cuda.magi2.mhc_sinkhorn",
            actual_backend_id="cuda.magi2.mhc_sinkhorn",
            requested_dtype="bfloat16",
            actual_dtype="bfloat16",
            layer=2,
        ),
    )
    trainer_ops = (
        OperatorReadback(
            operator="mhc_sinkhorn",
            requested_backend_id="cuda.magi2.mhc_sinkhorn",
            actual_backend_id="cuda.magi2.mhc_sinkhorn",
            requested_dtype="bfloat16",
            actual_dtype="bfloat16",
            layer=2,
        ),
        _det_gemm_op(),
    )
    comparison = compare_strict_backend_profiles(
        MAGI2_482B_CUDA_STRICT_PROFILE,
        engine=_engine_readback(operators=engine_ops),
        trainer=_trainer_readback(operators=trainer_ops),
    )
    assert comparison.profile_id == MAGI2_482B_CUDA_STRICT_PROFILE_ID
    assert comparison.operators_checked is True
    assert comparison.operator_count == 2
    assert comparison.to_dict()["operators_checked"] is True
    assert comparison.to_dict()["operator_count"] == 2


def test_operator_actual_backend_mismatch_rejected_naming_module() -> None:
    with pytest.raises(StrictBackendProfileError) as exc_info:
        compare_strict_backend_profiles(
            MAGI2_482B_CUDA_STRICT_PROFILE,
            engine=_engine_readback(operators=(_det_gemm_op(),)),
            trainer=_trainer_readback(
                operators=(_det_gemm_op("rlkernel.det_gemm.cublaslt_nosplitk.v1"),)
            ),
        )
    text = str(exc_info.value)
    assert "magi2.operator.det_gemm" in text
    assert "actual_backend_id differs" in text
    assert "rlkernel.det_gemm.sm90.v1" in text
    assert "rlkernel.det_gemm.cublaslt_nosplitk.v1" in text


@pytest.mark.parametrize("recorded_side", ["engine", "trainer"])
def test_operator_recorded_on_only_one_side_rejected_naming_module(recorded_side: str) -> None:
    engine_ops = (_det_gemm_op(),) if recorded_side == "engine" else ()
    trainer_ops = (_det_gemm_op(),) if recorded_side == "trainer" else ()
    with pytest.raises(StrictBackendProfileError) as exc_info:
        compare_strict_backend_profiles(
            MAGI2_482B_CUDA_STRICT_PROFILE,
            engine=_engine_readback(operators=engine_ops),
            trainer=_trainer_readback(operators=trainer_ops),
        )
    text = str(exc_info.value)
    assert "magi2.operator.det_gemm" in text
    assert "recorded only on" in text
    assert recorded_side in text


def test_operator_layer_key_and_compute_actual_dtype_mismatch_rejected() -> None:
    # Same operator recorded on different layers is not a match.
    with pytest.raises(StrictBackendProfileError) as layer_exc:
        compare_strict_backend_profiles(
            MAGI2_482B_CUDA_STRICT_PROFILE,
            engine=_engine_readback(operators=(_det_gemm_op(layer=1),)),
            trainer=_trainer_readback(operators=(_det_gemm_op(layer=2),)),
        )
    layer_text = str(layer_exc.value)
    assert "magi2.operator.det_gemm" in layer_text
    assert "layer=1" in layer_text and "layer=2" in layer_text

    engine_sinkhorn = OperatorReadback(
        operator="mhc_sinkhorn",
        requested_backend_id="cuda.magi2.mhc_sinkhorn",
        actual_backend_id="cuda.magi2.mhc_sinkhorn",
        requested_dtype="bfloat16",
        actual_dtype="bfloat16",
        compute_dtype="float32",
    )
    trainer_sinkhorn = OperatorReadback(
        operator="mhc_sinkhorn",
        requested_backend_id="cuda.magi2.mhc_sinkhorn",
        actual_backend_id="cuda.magi2.mhc_sinkhorn",
        requested_dtype="bfloat16",
        actual_dtype="bfloat16",
        compute_dtype=None,
    )
    with pytest.raises(StrictBackendProfileError) as compute_exc:
        compare_strict_backend_profiles(
            MAGI2_482B_CUDA_STRICT_PROFILE,
            engine=_engine_readback(operators=(engine_sinkhorn,)),
            trainer=_trainer_readback(operators=(trainer_sinkhorn,)),
        )
    compute_text = str(compute_exc.value)
    assert "magi2.operator.mhc_sinkhorn" in compute_text
    assert "compute_dtype differs" in compute_text
    assert "float32" in compute_text and "None" in compute_text

    # Both BF16 and FP32 I/O are approved for modal_dense_swiglu7, but the two
    # sides must still execute the same dtype.
    engine_swiglu = OperatorReadback(
        operator="modal_dense_swiglu7",
        requested_backend_id="cuda.magi2.modal_dense_swiglu7",
        actual_backend_id="cuda.magi2.modal_dense_swiglu7",
        requested_dtype="bfloat16",
        actual_dtype="bfloat16",
        compute_dtype="float32",
    )
    trainer_swiglu = OperatorReadback(
        operator="modal_dense_swiglu7",
        requested_backend_id="cuda.magi2.modal_dense_swiglu7",
        actual_backend_id="cuda.magi2.modal_dense_swiglu7",
        requested_dtype="float32",
        actual_dtype="float32",
        compute_dtype="float32",
    )
    with pytest.raises(StrictBackendProfileError) as dtype_exc:
        compare_strict_backend_profiles(
            MAGI2_482B_CUDA_STRICT_PROFILE,
            engine=_engine_readback(operators=(engine_swiglu,)),
            trainer=_trainer_readback(operators=(trainer_swiglu,)),
        )
    dtype_text = str(dtype_exc.value)
    assert "magi2.operator.modal_dense_swiglu7" in dtype_text
    assert "actual_dtype differs" in dtype_text
    assert "bfloat16" in dtype_text and "float32" in dtype_text


def test_attention_kernel_mismatch_rejected_across_sides() -> None:
    with pytest.raises(StrictBackendProfileError) as exc_info:
        compare_strict_backend_profiles(
            MAGI2_482B_CUDA_STRICT_PROFILE,
            engine=_engine_readback(
                attention_backend="sglang.flash_attn_4",
                attention_requested_backend="sglang.flash_attn_4",
            ),
            trainer=_trainer_readback(
                attention_backend="torch.sdpa",
                attention_requested_backend="torch.sdpa",
            ),
        )
    text = str(exc_info.value)
    assert "magi2.attention.backend" in text
    assert "attention kernel differs" in text
    assert "flash_attn_4" in text and "sdpa" in text


def test_legacy_framework_prefixed_attention_names_compare_by_kernel() -> None:
    comparison = compare_strict_backend_profiles(
        MAGI2_482B_CUDA_STRICT_PROFILE,
        engine=_engine_readback(
            attention_backend="sglang.flash_attn_4",
            attention_requested_backend="sglang.flash_attn_4",
        ),
        trainer=_trainer_readback(
            attention_backend="miles.flash_attn_4",
            attention_requested_backend="miles.flash_attn_4",
        ),
    )
    assert comparison.profile_id == MAGI2_482B_CUDA_STRICT_PROFILE_ID
    assert "attention_backend" not in comparison.allowed_differences

    # A bare kernel name also compares equal to a legacy framework-prefixed one.
    bare_vs_legacy = compare_strict_backend_profiles(
        MAGI2_482B_CUDA_STRICT_PROFILE,
        engine=_engine_readback(),
        trainer=_trainer_readback(
            attention_backend="miles.flash_attn_4",
            attention_requested_backend="miles.flash_attn_4",
        ),
    )
    assert bare_vs_legacy.profile_id == MAGI2_482B_CUDA_STRICT_PROFILE_ID

    with pytest.raises(StrictBackendProfileError, match="magi2.attention.backend"):
        compare_strict_backend_profiles(
            MAGI2_482B_CUDA_STRICT_PROFILE,
            engine=_engine_readback(),
            trainer=_trainer_readback(
                attention_backend="sdpa",
                attention_requested_backend="sdpa",
            ),
        )


# ---------------------------------------------------------------------------
# 4. Quality level rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("level", ["lossless", "high", "medium"])
def test_non_exact_quality_rejected_naming_engine_module(level: str) -> None:
    with pytest.raises(StrictBackendProfileError) as exc_info:
        compare_strict_backend_profiles(
            MAGI2_482B_CUDA_STRICT_PROFILE,
            engine=_engine_readback(quality_level=level),
            trainer=_trainer_readback(),
        )
    text = str(exc_info.value)
    assert "magi2.engine.quality" in text
    assert "quality_level" in text
    assert level in text


def test_non_exact_trainer_quality_and_missing_engine_quality_rejected() -> None:
    with pytest.raises(StrictBackendProfileError) as exc_info:
        compare_strict_backend_profiles(
            MAGI2_482B_CUDA_STRICT_PROFILE,
            engine=_engine_readback(),
            trainer=_trainer_readback(quality_level="lossless"),
        )
    text = str(exc_info.value)
    assert "magi2.trainer.quality" in text
    assert "quality_level" in text
    assert "lossless" in text

    with pytest.raises(StrictBackendProfileError) as exc_missing:
        compare_strict_backend_profiles(
            MAGI2_482B_CUDA_STRICT_PROFILE,
            engine=_engine_readback(quality_level=None),
            trainer=_trainer_readback(),
        )
    missing_text = str(exc_missing.value)
    assert "magi2.engine.quality" in missing_text
    assert "not observed" in missing_text


def test_quality_high_rejected_while_float32_matmul_precision_high_allowed() -> None:
    with pytest.raises(StrictBackendProfileError, match="magi2.engine.quality"):
        compare_strict_backend_profiles(
            MAGI2_482B_CUDA_STRICT_PROFILE,
            engine=_engine_readback(quality_level="high"),
            trainer=_trainer_readback(),
        )
    comparison = compare_strict_backend_profiles(
        MAGI2_482B_CUDA_STRICT_PROFILE,
        engine=_engine_readback(float32_matmul_precision="high"),
        trainer=_trainer_readback(float32_matmul_precision="high"),
    )
    assert comparison.profile_id == MAGI2_482B_CUDA_STRICT_PROFILE_ID


# ---------------------------------------------------------------------------
# 5. Attention and operator fallback / silent switch rejection
# ---------------------------------------------------------------------------


def test_attention_fallback_rejected_naming_module() -> None:
    with pytest.raises(StrictBackendProfileError) as exc_info:
        compare_strict_backend_profiles(
            MAGI2_482B_CUDA_STRICT_PROFILE,
            engine=_engine_readback(
                attention_requested_backend="flash_attn_4",
                attention_backend="sdpa",
                attention_fallback_triggered=True,
                attention_fallback_reason="fa4_unavailable",
            ),
            trainer=_trainer_readback(),
        )
    text = str(exc_info.value)
    assert "magi2.engine.attention.fallback" in text
    assert "attention_backend" in text
    assert "flash_attn_4" in text and "sdpa" in text
    assert "fa4_unavailable" in text


def test_attention_silent_switch_and_nondeterministic_rejected() -> None:
    with pytest.raises(StrictBackendProfileError) as silent:
        compare_strict_backend_profiles(
            MAGI2_482B_CUDA_STRICT_PROFILE,
            engine=_engine_readback(attention_backend="sdpa"),
            trainer=_trainer_readback(),
        )
    silent_text = str(silent.value)
    assert "magi2.engine.attention.backend" in silent_text
    assert "silent attention backend switch" in silent_text
    assert "flash_attn_4" in silent_text and "sdpa" in silent_text

    with pytest.raises(StrictBackendProfileError) as flag_fallback:
        compare_strict_backend_profiles(
            MAGI2_482B_CUDA_STRICT_PROFILE,
            engine=_engine_readback(),
            trainer=_trainer_readback(attention_fallback_triggered=True),
        )
    assert "magi2.trainer.attention.fallback" in str(flag_fallback.value)

    with pytest.raises(StrictBackendProfileError) as nondet:
        compare_strict_backend_profiles(
            MAGI2_482B_CUDA_STRICT_PROFILE,
            engine=_engine_readback(),
            trainer=_trainer_readback(attention_deterministic=False),
        )
    nondet_text = str(nondet.value)
    assert "magi2.trainer.attention.deterministic" in nondet_text
    assert "attention_deterministic" in nondet_text
    assert "False" in nondet_text


@pytest.mark.parametrize(
    ("fallback_triggered", "expected_text"),
    [
        (True, "unapproved fallback"),
        (False, "silent backend switch"),
    ],
)
def test_operator_fallback_and_silent_switch_rejected_naming_module(
    fallback_triggered: bool,
    expected_text: str,
) -> None:
    bad_op = OperatorReadback(
        operator="det_gemm",
        requested_backend_id="rlkernel.det_gemm.sm90.v1",
        actual_backend_id="rlkernel.det_gemm.cublaslt_nosplitk.v1",
        requested_dtype="bfloat16",
        actual_dtype="bfloat16",
        fallback_triggered=fallback_triggered,
        fallback_approved=False,
        fallback_reason="sm90_unavailable" if fallback_triggered else None,
    )
    with pytest.raises(StrictBackendProfileError) as exc_info:
        compare_strict_backend_profiles(
            MAGI2_482B_CUDA_STRICT_PROFILE,
            engine=_engine_readback(operators=(bad_op,)),
            trainer=_trainer_readback(),
        )
    text = str(exc_info.value)
    assert "magi2.engine.operator.det_gemm" in text
    assert expected_text in text
    assert "rlkernel.det_gemm.sm90.v1" in text
    assert "rlkernel.det_gemm.cublaslt_nosplitk.v1" in text


# ---------------------------------------------------------------------------
# 6. Cross-side switch, NCCL, topology and platform mismatches
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "engine_value", "trainer_value"),
    [
        ("allow_tf32", True, False),
        ("allow_cudnn_tf32", True, False),
        ("float32_matmul_precision", "highest", "high"),
        ("allow_bf16_reduced_precision_reduction", True, False),
    ],
)
def test_numerics_switch_mismatch_rejected_naming_module(
    field: str,
    engine_value: object,
    trainer_value: object,
) -> None:
    with pytest.raises(StrictBackendProfileError) as exc_info:
        compare_strict_backend_profiles(
            MAGI2_482B_CUDA_STRICT_PROFILE,
            engine=_engine_readback(**{field: engine_value}),
            trainer=_trainer_readback(**{field: trainer_value}),
        )
    text = str(exc_info.value)
    assert f"magi2.numerics.{field}" in text
    assert field in text
    assert f"engine={engine_value!r}" in text
    assert f"trainer={trainer_value!r}" in text


def test_nccl_mismatch_and_n_a_vs_observed_rejected() -> None:
    with pytest.raises(StrictBackendProfileError) as algo:
        compare_strict_backend_profiles(
            MAGI2_482B_CUDA_STRICT_PROFILE,
            engine=_engine_readback(nccl_algo="Ring"),
            trainer=_trainer_readback(nccl_algo="Tree"),
        )
    algo_text = str(algo.value)
    assert "magi2.nccl.NCCL_ALGO" in algo_text
    assert "nccl_algo" in algo_text
    assert "engine='Ring'" in algo_text and "trainer='Tree'" in algo_text

    with pytest.raises(StrictBackendProfileError) as proto:
        compare_strict_backend_profiles(
            MAGI2_482B_CUDA_STRICT_PROFILE,
            engine=_engine_readback(nccl_proto="Simple"),
            trainer=_trainer_readback(nccl_proto="LL"),
        )
    proto_text = str(proto.value)
    assert "magi2.nccl.NCCL_PROTO" in proto_text
    assert "engine='Simple'" in proto_text and "trainer='LL'" in proto_text

    # N/A on one side vs an observed value is a mismatch, not an allowed difference.
    with pytest.raises(StrictBackendProfileError) as na:
        compare_strict_backend_profiles(
            MAGI2_482B_CUDA_STRICT_PROFILE,
            engine=_engine_readback(nccl_algo="Ring"),
            trainer=_trainer_readback(
                nccl_algo=None,
                field_status={
                    "offload": "not_applicable",
                    "nccl_algo": "not_applicable",
                },
            ),
        )
    na_text = str(na.value)
    assert "magi2.nccl.NCCL_ALGO" in na_text
    assert "not_applicable" in na_text


def test_topology_mismatch_and_unknown_topology_rejected() -> None:
    with pytest.raises(StrictBackendProfileError) as exc_info:
        compare_strict_backend_profiles(
            MAGI2_482B_CUDA_STRICT_PROFILE,
            engine=_engine_readback(topology=Magi2Topology(8, 8, 8)),
            trainer=_trainer_readback(topology=Magi2Topology(4, 4, 4)),
        )
    text = str(exc_info.value)
    assert "magi2.parallel.cp_size" in text
    assert "cp_size" in text
    assert "engine=8" in text and "trainer=4" in text
    assert "magi2.parallel.world_size" in text
    assert "magi2.parallel.ep_size" in text

    with pytest.raises(StrictBackendProfileError) as unknown:
        compare_strict_backend_profiles(
            MAGI2_482B_CUDA_STRICT_PROFILE,
            engine=_engine_readback(topology=Magi2Topology(16, 8, 8)),
            trainer=_trainer_readback(),
        )
    unknown_text = str(unknown.value)
    assert "magi2.parallel.topology" in unknown_text
    assert "unknown topology" in unknown_text


def test_platform_mismatch_and_cpu_contract_rejected() -> None:
    with pytest.raises(StrictBackendProfileError) as exc_info:
        compare_strict_backend_profiles(
            MAGI2_482B_CUDA_STRICT_PROFILE,
            engine=_engine_readback(platform="cpu"),
            trainer=_trainer_readback(),
        )
    text = str(exc_info.value)
    assert "magi2.platform" in text
    assert "platform" in text
    assert "cuda" in text and "cpu" in text

    with pytest.raises(StrictBackendProfileError) as cross:
        compare_strict_backend_profiles(
            MAGI2_482B_CUDA_STRICT_PROFILE,
            engine=_engine_readback(platform="cuda"),
            trainer=_trainer_readback(platform="rocm"),
        )
    cross_text = str(cross.value)
    assert "magi2.platform" in cross_text
    assert "engine='cuda', trainer='rocm'" in cross_text


# ---------------------------------------------------------------------------
# 7. Injected EngineBackendProbe and CPU-only honesty
# ---------------------------------------------------------------------------


def test_injected_probe_and_environment_are_merged_into_engine_readback() -> None:
    state = BackendProbeState(
        quality_level="exact",
        attention_backend="flash_attn_4",
        attention_requested_backend="flash_attn_4",
        attention_deterministic=True,
        topology=Magi2Topology(8, 8, 8),
        offload="layerwise:32/40",
    )
    provider = BackendProfileReadbackProvider(
        side="engine",
        profile=MAGI2_482B_CUDA_STRICT_PROFILE,
        probe=StaticEngineBackendProbe(state),
        environ={"NCCL_ALGO": "Ring", "NCCL_PROTO": "Simple"},
    )
    readback = provider.read_backend_readback()
    assert readback.side == "engine"
    assert readback.profile_id == MAGI2_482B_CUDA_STRICT_PROFILE_ID
    assert readback.quality_level == "exact"
    assert readback.attention_backend == "flash_attn_4"
    assert readback.attention_deterministic is True
    assert readback.topology == Magi2Topology(8, 8, 8)
    assert readback.offload == "layerwise:32/40"
    assert readback.nccl_algo == "Ring"
    assert readback.nccl_proto == "Simple"
    assert readback.torch_version
    assert readback.status_of("quality_level") == "observed"
    assert readback.status_of("attention_backend") == "observed"
    assert readback.status_of("topology") == "observed"
    assert readback.status_of("nccl_algo") == "observed"
    assert readback.probe_source == "synthetic"
    for probe_field in (
        "quality_level",
        "attention_backend",
        "attention_requested_backend",
        "attention_deterministic",
        "topology",
        "offload",
    ):
        assert readback.source_of(probe_field) == "synthetic"
    for process_field in ("nccl_algo", "nccl_proto", "torch_version", "triton_version"):
        assert readback.source_of(process_field) == readback.observation_source


def test_static_probe_source_is_declared_and_validated() -> None:
    state = BackendProbeState(attention_backend="flash_attn_4")
    assert StaticEngineBackendProbe(state).probe_source == "synthetic"
    engine_probe = StaticEngineBackendProbe(state, probe_source="live_engine")
    readback = BackendProfileReadbackProvider(
        side="engine",
        profile=MAGI2_482B_CUDA_STRICT_PROFILE,
        probe=engine_probe,
        environ={},
    ).read_backend_readback()
    assert readback.probe_source == "live_engine"
    assert readback.source_of("attention_backend") == "live_engine"
    with pytest.raises(StrictBackendProfileError, match="probe_source"):
        StaticEngineBackendProbe(state, probe_source="made_up")


def test_cpu_only_provider_does_not_claim_live_gpu_strict_observation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    state = BackendProbeState(
        attention_backend="flash_attn_4",
        attention_requested_backend="flash_attn_4",
        attention_deterministic=True,
        topology=Magi2Topology(1, 1, 1),
        not_applicable_fields=("quality_level", "offload"),
    )
    provider = BackendProfileReadbackProvider(
        side="trainer",
        profile=MAGI2_482B_CUDA_STRICT_PROFILE,
        probe=StaticEngineBackendProbe(state),
        environ={},
    )
    readback = provider.read_backend_readback()
    assert readback.platform == "cpu"
    assert readback.observation_source == "cpu_contract"
    assert readback.probe_source == "synthetic"
    assert readback.status_of("quality_level") == "not_applicable"
    assert readback.status_of("offload") == "not_applicable"
    assert readback.status_of("attention_backend") == "observed"
    assert readback.status_of("topology") == "observed"
    assert readback.status_of("nccl_algo") == "observed"
    assert readback.nccl_algo == ""
    for probe_field in ("quality_level", "offload", "attention_backend", "topology"):
        assert readback.source_of(probe_field) == "synthetic"
    for gpu_field in (
        "device_name",
        "cuda_version",
        "driver_version",
        "allow_tf32",
        "allow_cudnn_tf32",
        "float32_matmul_precision",
        "allow_bf16_reduced_precision_reduction",
        "global_deterministic_flag",
    ):
        assert readback.status_of(gpu_field) == "unavailable"
        assert readback.source_of(gpu_field) == "cpu_contract"

    with pytest.raises(StrictBackendProfileError) as exc_info:
        verify_side_backend_readback(
            MAGI2_482B_CUDA_STRICT_PROFILE,
            readback,
            expected_side="trainer",
        )
    text = str(exc_info.value)
    assert "magi2.platform" in text
    assert "cpu" in text
    assert "magi2.numerics.allow_tf32" in text
    assert "not observed" in text


# ---------------------------------------------------------------------------
# 8. Live trainer-side GPU readback (H20 evidence; skipped without a GPU)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_482b_trainer_live_gpu_readback_json() -> None:
    profile = MAGI2_482B_CUDA_STRICT_PROFILE
    state = BackendProbeState(
        attention_backend="flash_attn_4",
        attention_requested_backend="flash_attn_4",
        attention_deterministic=True,
        topology=Magi2Topology(1, 1, 1),
        not_applicable_fields=("quality_level", "offload"),
    )
    trainer = BackendProfileReadbackProvider(
        side="trainer",
        profile=profile,
        probe=StaticEngineBackendProbe(state),
    ).read_backend_readback()
    assert trainer.platform == "cuda"
    assert trainer.observation_source == "live_gpu"
    assert trainer.probe_source == "synthetic"
    assert trainer.torch_version
    assert trainer.cuda_version
    assert trainer.status_of("allow_tf32") == "observed"
    assert trainer.status_of("float32_matmul_precision") == "observed"
    assert trainer.float32_matmul_precision in {"highest", "high", "medium"}
    # Real torch/env readings are live_gpu, while fixed StaticEngineBackendProbe
    # values are sourced from the synthetic probe and must not claim live_gpu.
    for process_field in (
        "allow_tf32",
        "allow_cudnn_tf32",
        "float32_matmul_precision",
        "allow_bf16_reduced_precision_reduction",
        "global_deterministic_flag",
        "torch_version",
        "triton_version",
        "cuda_version",
        "driver_version",
        "device_name",
        "nccl_algo",
        "nccl_proto",
    ):
        assert trainer.source_of(process_field) == "live_gpu"
    for probe_field in (
        "attention_backend",
        "attention_requested_backend",
        "attention_deterministic",
        "topology",
        "quality_level",
        "offload",
    ):
        assert trainer.source_of(probe_field) == "synthetic"
        assert trainer.source_of(probe_field) != "live_gpu"
    payload = trainer.to_dict()
    assert payload["observation_source"] == "live_gpu"
    assert payload["probe_source"] == "synthetic"
    assert payload["field_source"]["attention_backend"] == "synthetic"
    assert payload["field_source"]["topology"] == "synthetic"
    assert payload["field_source"]["allow_tf32"] == "live_gpu"

    # The engine run is row 27; this synthetic engine readback mirrors the
    # trainer's observed switches so the pair contract can be exercised live.
    engine = _engine_readback(
        attention_backend="flash_attn_4",
        attention_requested_backend="flash_attn_4",
        topology=trainer.topology,
        nccl_algo=trainer.nccl_algo,
        nccl_proto=trainer.nccl_proto,
        allow_tf32=trainer.allow_tf32,
        allow_cudnn_tf32=trainer.allow_cudnn_tf32,
        float32_matmul_precision=trainer.float32_matmul_precision,
        allow_bf16_reduced_precision_reduction=(trainer.allow_bf16_reduced_precision_reduction),
        torch_version=trainer.torch_version,
        triton_version=trainer.triton_version,
        cuda_version=trainer.cuda_version,
        driver_version=trainer.driver_version,
        device_name=trainer.device_name,
    )
    comparison = compare_strict_backend_profiles(profile, engine=engine, trainer=trainer)
    assert comparison.profile_id == profile.profile_id
    assert comparison.engine_observation_source == "synthetic"
    assert comparison.trainer_observation_source == "live_gpu"
    assert comparison.engine_probe_source == "synthetic"
    assert comparison.trainer_probe_source == "synthetic"
    print("MAGI2_482B_TRAINER_READBACK_JSON=" + json.dumps(trainer.to_dict(), sort_keys=True))
