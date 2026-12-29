# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""MAGI-2 Preview MoE router model binding tests (RFC #1114 row 14)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.kernels.ops.pytorch.router import magi2_moe_router as golden
from rl_engine.models.magi2.checkpoint_identity import (
    PREVIEW_MOE_NUM_EXPERTS,
    PREVIEW_MOE_NUM_HEADS,
    PREVIEW_MOE_ROUTE_SCALE,
    PREVIEW_MOE_TOP_K,
)
from rl_engine.models.magi2.mh_moe_router import (
    CUDA_ROUTER_BACKEND_ID,
    MAGI2_ROUTER_OPERATOR,
    PYTORCH_ROUTER_BACKEND_ID,
    ROUTER_DTYPE,
    TRITON_ROUTER_BACKEND_ID,
    Magi2MoERouter,
    Magi2MoERouterConfig,
)
from rl_engine.models.magi2.strict_backend_profile import (
    Magi2ShapeRequest,
    Magi2Topology,
    OperatorReadback,
    OperatorRequest,
    RuntimeDeterminismReadback,
    StaticTestReadbackProvider,
    StrictBackendProfileError,
    StrictReadbackReport,
    TorchRuntimeReadbackProvider,
    get_strict_backend_profile,
    strict_backend_environment,
    verify_readback_report,
    verify_strict_readback,
)


def _inputs(seed: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(PREVIEW_MOE_NUM_HEADS, 2, PREVIEW_MOE_NUM_EXPERTS, generator=g)
    bias = torch.randn(PREVIEW_MOE_NUM_HEADS, PREVIEW_MOE_NUM_EXPERTS, generator=g) * 0.1
    return logits, bias


def _reduced_router(seed: int = 7) -> tuple[Magi2MoERouter, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(12, 4, 16, generator=g, dtype=torch.float32)
    bias = torch.randn(12, 16, generator=g, dtype=torch.float32) * 0.1
    return Magi2MoERouter(Magi2MoERouterConfig(num_experts=16)), logits, bias


def _reduced_shape_request() -> Magi2ShapeRequest:
    return Magi2ShapeRequest(
        hidden_size=384,
        num_streams=4,
        num_attention_heads=6,
        head_dim=64,
        moe_num_heads=12,
        moe_num_experts=16,
        moe_top_k=6,
        seq_len=4,
        batch_size=2,
        dtype="bfloat16",
    )


def _strict_cuda_runtime() -> RuntimeDeterminismReadback:
    return RuntimeDeterminismReadback(
        platform="cuda",
        device_name="H100",
        runtime_version="13.0",
        torch_version=str(torch.__version__),
        tf32_matmul_enabled=False,
        tf32_cudnn_enabled=False,
        deterministic_algorithms_enabled=True,
        deterministic_warn_only=False,
        cudnn_deterministic=True,
        cudnn_benchmark=False,
        workspace_config=":4096:8",
        bf16_reduced_precision_reduction_enabled=False,
    )


def test_config_defaults_match_row_01_constants() -> None:
    config = Magi2MoERouterConfig()
    assert config.num_heads == PREVIEW_MOE_NUM_HEADS == 12
    assert config.num_experts == PREVIEW_MOE_NUM_EXPERTS == 256
    assert config.top_k == PREVIEW_MOE_TOP_K == 6
    assert config.route_scale == PREVIEW_MOE_ROUTE_SCALE == 4.9
    assert config.route_norm is True
    assert MAGI2_ROUTER_OPERATOR == "mh_moe_router"
    assert ROUTER_DTYPE == "float32"
    assert CUDA_ROUTER_BACKEND_ID == "cuda.magi2.mh_moe_router"


def test_config_rejects_non_released_values() -> None:
    with pytest.raises(ValueError):
        Magi2MoERouterConfig(top_k=5)
    with pytest.raises(ValueError):
        Magi2MoERouterConfig(num_experts=4)
    with pytest.raises(ValueError):
        Magi2MoERouterConfig(route_scale=0.0)
    with pytest.raises(ValueError):
        Magi2MoERouterConfig(norm_eps=0.0)
    with pytest.raises(TypeError):
        Magi2MoERouterConfig(route_norm=1)  # type: ignore[arg-type]


def test_wrapper_accepts_flat_ema_bias_and_matches_golden() -> None:
    logits, bias2d = _inputs()
    router = Magi2MoERouter()
    assert router.backend_id(logits) == PYTORCH_ROUTER_BACKEND_ID
    with pytest.raises(ValueError):
        router.backend_id(logits, use_cuda=True)

    weights_2d, ids_2d = router.route(logits, bias2d)
    weights_flat, ids_flat = router.route(logits, bias2d.reshape(-1))
    ref_w, ref_ids = golden.route_topk(logits, bias2d)
    assert torch.equal(ids_2d, ref_ids)
    assert torch.equal(ids_flat, ref_ids)
    assert torch.equal(weights_2d, ref_w)
    assert torch.equal(weights_flat, ref_w)

    plan = router.route_plan(ids_2d, weights_2d)
    ref_plan = golden.build_route_plan(ids_2d, weights_2d, PREVIEW_MOE_NUM_EXPERTS)
    assert torch.equal(plan.gather_ids, ref_plan.gather_ids)
    assert torch.equal(plan.probs_sorted, ref_plan.probs_sorted)
    assert torch.equal(plan.expert_offsets, ref_plan.expert_offsets)

    d_weights = torch.ones_like(weights_2d)
    got = router.backward_logits(logits, ids_2d, d_weights)
    ref = golden.route_backward_logits(logits, ids_2d, d_weights)
    assert torch.equal(got, ref)


def test_wrapper_route_with_readback_reports_cpu_fallback() -> None:
    router, logits, bias = _reduced_router()
    weights, ids, readback = router.route_with_readback(logits, bias, layer=2)
    ref_w, ref_ids = golden.route_topk(
        logits,
        bias,
        top_k=router.config.top_k,
        route_scale=router.config.route_scale,
        route_norm=router.config.route_norm,
        norm_eps=router.config.norm_eps,
    )
    assert torch.equal(ids, ref_ids)
    assert torch.equal(weights, ref_w)
    assert readback.operator == MAGI2_ROUTER_OPERATOR
    assert readback.requested_backend_id == CUDA_ROUTER_BACKEND_ID
    assert readback.actual_backend_id == PYTORCH_ROUTER_BACKEND_ID
    assert readback.requested_dtype == readback.actual_dtype == ROUTER_DTYPE
    assert readback.input_dtype == readback.compute_dtype == ROUTER_DTYPE
    assert readback.fallback_triggered is True
    assert readback.fallback_approved is False
    assert readback.fallback_reason
    assert readback.layer == 2

    # The CPU golden fallback is not approved by the CUDA strict profile.
    profile = get_strict_backend_profile("cuda")
    provider = StaticTestReadbackProvider(
        runtime=_strict_cuda_runtime(),
        topology=Magi2Topology(1, 1, 1),
        overrides={MAGI2_ROUTER_OPERATOR: readback},
    )
    with pytest.raises(StrictBackendProfileError, match="not in approved backends"):
        verify_strict_readback(
            profile,
            provider=provider,
            requests=(router.operator_request(layer=2),),
            shape=_reduced_shape_request(),
        )


def test_router_strict_profile_backend_dtype_and_request_contract() -> None:
    profile = get_strict_backend_profile("cuda")
    assert profile.approved_backends[MAGI2_ROUTER_OPERATOR] == (
        CUDA_ROUTER_BACKEND_ID,
        TRITON_ROUTER_BACKEND_ID,
    )
    assert profile.approved_dtypes_for(MAGI2_ROUTER_OPERATOR) == ("float32",)
    assert "bfloat16" not in profile.approved_dtypes_for(MAGI2_ROUTER_OPERATOR)

    router, _, _ = _reduced_router()
    request = router.operator_request(layer=2)
    assert request.operator == MAGI2_ROUTER_OPERATOR
    assert request.requested_backend_id == CUDA_ROUTER_BACKEND_ID
    assert request.requested_dtype == request.input_dtype == request.compute_dtype == "float32"
    assert request.layer == 2
    triton_request = router.operator_request(layer=2, backend="triton")
    assert triton_request.requested_backend_id == TRITON_ROUTER_BACKEND_ID
    with pytest.raises(ValueError):
        router.operator_request(backend="unknown")
    with pytest.raises(ValueError):
        router.backend_id(torch.zeros(12, 2, 16), use_triton=True)
    with pytest.raises(ValueError):
        router.route_with_readback(
            torch.zeros(12, 2, 16), torch.zeros(12, 16), use_cuda=True, use_triton=True
        )
    default_by_op = {r.operator: r for r in profile.default_requests()}
    default_request = default_by_op[MAGI2_ROUTER_OPERATOR]
    assert default_request.requested_backend_id == CUDA_ROUTER_BACKEND_ID
    assert default_request.requested_dtype == "float32"

    provider = StaticTestReadbackProvider(
        runtime=_strict_cuda_runtime(),
        topology=Magi2Topology(1, 1, 1),
    )
    report = verify_strict_readback(
        profile,
        provider=provider,
        requests=(request,),
        shape=_reduced_shape_request(),
        expected_topology=Magi2Topology(1, 1, 1),
    )
    assert report.matched_shape_id == "magi2-preview-reduced-bf16"
    assert len(report.operators) == 1
    op = report.operators[0]
    assert op.operator == MAGI2_ROUTER_OPERATOR
    assert op.layer == 2
    assert op.requested_backend_id == op.actual_backend_id == CUDA_ROUTER_BACKEND_ID
    assert op.actual_dtype == "float32"
    restored = StrictReadbackReport.from_dict(report.to_dict())
    assert restored == report
    rechecked = verify_readback_report(
        profile,
        restored,
        expected_topology=Magi2Topology(1, 1, 1),
        expected_requests=(request,),
    )
    assert rechecked == report


def test_router_strict_profile_rejects_bf16_and_backend_drift() -> None:
    profile = get_strict_backend_profile("cuda")
    router, _, _ = _reduced_router()
    provider = StaticTestReadbackProvider(
        runtime=_strict_cuda_runtime(),
        topology=Magi2Topology(1, 1, 1),
    )

    with pytest.raises(StrictBackendProfileError, match="not in approved dtypes"):
        verify_strict_readback(
            profile,
            provider=provider,
            requests=(OperatorRequest(MAGI2_ROUTER_OPERATOR, CUDA_ROUTER_BACKEND_ID, "bfloat16"),),
            shape=_reduced_shape_request(),
        )

    bad_readback = OperatorReadback(
        operator=MAGI2_ROUTER_OPERATOR,
        requested_backend_id=CUDA_ROUTER_BACKEND_ID,
        actual_backend_id="cuda.magi2.mh_moe_router_v2",
        requested_dtype="float32",
        actual_dtype="float32",
        fallback_triggered=True,
        fallback_approved=False,
        fallback_reason="routed to an unapproved backend",
        input_dtype="float32",
        compute_dtype="float32",
    )
    bad_provider = StaticTestReadbackProvider(
        runtime=_strict_cuda_runtime(),
        topology=Magi2Topology(1, 1, 1),
        overrides={MAGI2_ROUTER_OPERATOR: bad_readback},
    )
    with pytest.raises(StrictBackendProfileError, match="not in approved backends"):
        verify_strict_readback(
            profile,
            provider=bad_provider,
            requests=(router.operator_request(),),
            shape=_reduced_shape_request(),
        )


def test_wrapper_backward_logits_validate_ids_contract() -> None:
    router, logits, bias = _reduced_router()
    weights, ids = router.route(logits, bias)
    d_weights = torch.randn_like(weights)
    expected = router.backward_logits(logits, ids, d_weights)
    got = router.backward_logits(logits, ids, d_weights, validate_ids=False)
    assert torch.equal(got, expected)

    out_of_range = ids.clone()
    out_of_range[0, 0, 0] = 16
    with pytest.raises(ValueError, match="ids must be in"):
        router.backward_logits(logits, out_of_range, d_weights)
    duplicate = ids.clone()
    duplicate[0, 0, 1] = duplicate[0, 0, 0]
    with pytest.raises(ValueError, match="ids must be unique within each row"):
        router.backward_logits(logits, duplicate, d_weights)
    with pytest.raises(TypeError):
        router.backward_logits(logits, ids, d_weights, validate_ids=1)  # type: ignore[arg-type]


def test_wrapper_validation_fails_closed() -> None:
    logits, bias = _inputs()
    router = Magi2MoERouter()
    with pytest.raises(TypeError):
        router.route(logits.double(), bias)
    with pytest.raises(ValueError):
        router.route(logits, bias[:, 1:])
    with pytest.raises(ValueError):
        router.route(logits[:1], bias[:1])
    with pytest.raises(ValueError):
        router.route(logits, bias.cpu() if logits.is_cuda else bias[:1])
    with pytest.raises(ValueError):
        router.route_plan(
            torch.zeros(1, 2, PREVIEW_MOE_TOP_K, dtype=torch.int32),
            torch.zeros(1, 2, 6),
        )
    with pytest.raises(TypeError):
        Magi2MoERouter("not a config")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        router.route_with_readback(logits, bias, layer=-1)


def _cuda_ready() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    try:
        import rl_engine._C as ext
    except ImportError:
        return False
    return hasattr(ext, "magi2_moe_router_topk")


_cuda_only = pytest.mark.skipif(not _cuda_ready(), reason="CUDA MAGI-2 router extension required")


@_cuda_only
def test_router_strict_profile_live_cuda_readback() -> None:
    profile = get_strict_backend_profile("cuda")
    router, _, _ = _reduced_router(seed=81)
    g = torch.Generator(device="cuda").manual_seed(82)
    logits = torch.randn(12, 4, 16, generator=g, dtype=torch.float32, device="cuda")
    bias = torch.randn(12, 16, generator=g, dtype=torch.float32, device="cuda") * 0.1

    with strict_backend_environment(profile):
        weights, ids, readback = router.route_with_readback(logits, bias, layer=2)
        assert weights.dtype == torch.float32 and ids.dtype == torch.int32
        assert readback.requested_backend_id == CUDA_ROUTER_BACKEND_ID
        assert readback.actual_backend_id == CUDA_ROUTER_BACKEND_ID
        assert readback.fallback_triggered is False
        assert readback.fallback_approved is False
        assert readback.requested_dtype == readback.actual_dtype == "float32"

        provider = TorchRuntimeReadbackProvider(
            topology=Magi2Topology(1, 1, 1),
            operator_readbacks={MAGI2_ROUTER_OPERATOR: readback},
        )
        report = verify_strict_readback(
            profile,
            provider=provider,
            requests=(router.operator_request(layer=2),),
            shape=_reduced_shape_request(),
            expected_topology=Magi2Topology(1, 1, 1),
        )
        assert report.platform == "cuda"
        assert report.matched_shape_id == "magi2-preview-reduced-bf16"
        assert report.runtime.deterministic_algorithms_enabled is True
        assert report.operators == (readback,)
