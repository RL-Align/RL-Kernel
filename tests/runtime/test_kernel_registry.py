# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import math
from dataclasses import replace

import pytest
import torch

from rl_engine.runtime import registry as registry_module
from rl_engine.runtime.registry import KernelRegistry, OpBackend
from rl_engine.runtime.semantic_registry import (
    OperatorRequirements,
    OperatorResolutionError,
    SemanticOperatorCatalog,
    WorkloadRequirements,
)


def test_video_input_projection_default_and_strict_scope():
    registry = KernelRegistry()
    assert registry._priority_map["cuda"]["video_input_projection_fp32"] == [
        OpBackend.TRITON_VIDEO_INPUT_PROJECTION_FP32
    ]
    desc = registry.semantic.backend_descriptor(
        "video_input_projection_fp32", "triton-video-input-projection-fp32"
    )
    assert desc.supported_devices == frozenset({"cuda"})
    assert desc.supported_dtypes == frozenset({"float32"})
    assert desc.determinism_or_alignment_properties["dx_dw_tile"] == (128, 32, 32)
    assert desc.determinism_or_alignment_properties["dx_dw_num_warps"] == 4
    assert (
        desc.determinism_or_alignment_properties["canonical_rows"]
        == "live_strict_order_proof_or_stable_sort"
    )
    with pytest.raises(RuntimeError, match="SM90"):
        registry.get_op("video_input_projection_fp32", device="cpu")


def test_video_output_projection_dispatch_scope(monkeypatch):
    registry = KernelRegistry()
    assert registry._priority_map["cuda"]["video_output_projection_fp32"] == [
        OpBackend.TRITON_VIDEO_OUTPUT_PROJECTION_FP32
    ]
    desc = registry.semantic.backend_descriptor(
        "video_output_projection_fp32", "triton-video-output-projection-fp32"
    )
    assert desc.supported_devices == frozenset({"cuda"})
    assert desc.supported_dtypes == frozenset({"float32"})
    assert desc.determinism_or_alignment_properties["input_width"] == 5376
    assert desc.determinism_or_alignment_properties["output_width"] == 96

    requested = []

    def load(backend):
        requested.append(backend)
        return None

    monkeypatch.setattr(registry, "_get_or_create_backend", load)
    monkeypatch.setattr(registry, "_platform_for_device", lambda _device: "cuda")
    with pytest.raises(RuntimeError, match="No functional backend"):
        registry.get_op("video_output_projection_fp32", device="cuda")
    assert requested == [OpBackend.TRITON_VIDEO_OUTPUT_PROJECTION_FP32]


@pytest.mark.parametrize("platform", ["cpu", "rocm", "musa", "npu"])
def test_video_output_projection_rejects_unqualified_platforms(monkeypatch, platform):
    registry = KernelRegistry()
    monkeypatch.setattr(registry, "_platform_for_device", lambda _device: platform)
    with pytest.raises(RuntimeError, match="SM90"):
        registry.get_op("video_output_projection_fp32")


def test_index_select_dispatch_and_fail_closed(monkeypatch):
    registry = KernelRegistry()
    descriptor = registry.semantic.backend_descriptor("index_select", "pytorch-index-select")
    assert descriptor.supported_devices == frozenset({"cuda"})
    assert descriptor.supported_dtypes == frozenset({"float32", "float16", "bfloat16"})
    assert descriptor.determinism_or_alignment_properties["unique_indices_required"] is True
    assert descriptor.fallback_policy.value == "error"
    monkeypatch.setattr(registry, "_get_or_create_backend", lambda backend: backend)
    # Every platform runs the PyTorch reference, the operator's only implementation.
    for platform in ("cuda", "rocm", "musa", "cpu"):
        assert registry._priority_map[platform]["index_select"] == [
            OpBackend.PYTORCH_NATIVE_INDEX_SELECT
        ]
    for device in ("cuda:0", "cpu", "xpu:0"):
        assert registry.get_op("index_select", device=device) is (
            OpBackend.PYTORCH_NATIVE_INDEX_SELECT
        )
    monkeypatch.setattr(registry_module.torch.version, "hip", "test")
    assert registry.get_op("index_select", device="cuda:0") is (
        OpBackend.PYTORCH_NATIVE_INDEX_SELECT
    )
    monkeypatch.setattr(registry_module.torch.version, "hip", None)
    monkeypatch.setattr(registry, "_get_or_create_backend", lambda _backend: None)
    with pytest.raises(RuntimeError, match="No functional backend"):
        registry.get_op("index_select", device="cuda:0")


def test_rocm_attention_defaults_to_flash_attention(monkeypatch):
    monkeypatch.delenv("RL_KERNEL_ROCM_ATTN_BACKEND", raising=False)

    registry = KernelRegistry()

    assert registry._priority_map["rocm"]["attn"] == [
        OpBackend.ROCM_FLASH_ATTN,
        OpBackend.PYTORCH_ATTN,
        OpBackend.TRITON_GENERIC,
    ]


@pytest.mark.parametrize("value", ["FLASH_ATTN", "flash-attn", "Flash_Attention", " flash_attn "])
def test_rocm_attention_flash_opt_in_aliases(monkeypatch, value):
    monkeypatch.setenv("RL_KERNEL_ROCM_ATTN_BACKEND", value)

    registry = KernelRegistry()

    assert registry._priority_map["rocm"]["attn"] == [
        OpBackend.ROCM_FLASH_ATTN,
        OpBackend.PYTORCH_ATTN,
        OpBackend.TRITON_GENERIC,
    ]


@pytest.mark.parametrize("value", ["native", "PYTORCH", " sdpa "])
def test_rocm_attention_can_opt_out_to_sdpa(monkeypatch, value):
    monkeypatch.setenv("RL_KERNEL_ROCM_ATTN_BACKEND", value)

    registry = KernelRegistry()

    assert registry._priority_map["rocm"]["attn"] == [
        OpBackend.PYTORCH_ATTN,
        OpBackend.ROCM_FLASH_ATTN,
        OpBackend.TRITON_GENERIC,
    ]


def test_rocm_attention_env_override_wins_after_hardware_adjustment(monkeypatch):
    def fake_hardware_adjustment(registry):
        registry._priority_map["rocm"]["attn"] = [
            OpBackend.PYTORCH_ATTN,
            OpBackend.ROCM_FLASH_ATTN,
            OpBackend.TRITON_GENERIC,
        ]

    monkeypatch.setenv("RL_KERNEL_ROCM_ATTN_BACKEND", "flash_attn")
    monkeypatch.setattr(KernelRegistry, "_adjust_priority_for_hardware", fake_hardware_adjustment)

    registry = KernelRegistry()

    assert registry._priority_map["rocm"]["attn"] == [
        OpBackend.ROCM_FLASH_ATTN,
        OpBackend.PYTORCH_ATTN,
        OpBackend.TRITON_GENERIC,
    ]


def test_rocm_attention_unknown_env_value_uses_default_and_warns(monkeypatch):
    warnings = []

    def fake_warning(message, *args):
        warnings.append(message % args)

    monkeypatch.setenv("RL_KERNEL_ROCM_ATTN_BACKEND", "unknown")
    monkeypatch.setattr(registry_module.logger, "warning", fake_warning)

    registry = KernelRegistry()

    assert registry._priority_map["rocm"]["attn"] == [
        OpBackend.ROCM_FLASH_ATTN,
        OpBackend.PYTORCH_ATTN,
        OpBackend.TRITON_GENERIC,
    ]
    assert any("Unknown RL_KERNEL_ROCM_ATTN_BACKEND=unknown" in warning for warning in warnings)


def test_sm90_linear_ops_prioritize_cuda_when_extension_symbols_exist(monkeypatch):
    from rl_engine.backends import extension as base_module

    class FakeExtension:
        fused_linear_logp_sm90 = object()
        embedding_sm90_forward = object()
        lm_head_sm90_forward = object()

    monkeypatch.setattr(registry_module.device_ctx, "device_type", "cuda")
    monkeypatch.setattr(registry_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(registry_module.torch.cuda, "get_device_capability", lambda: (9, 0))
    monkeypatch.setattr(base_module, "_EXT_AVAILABLE", True)
    monkeypatch.setattr(base_module, "_C", FakeExtension())

    registry = KernelRegistry()

    assert registry._priority_map["cuda"]["embedding"][0] is OpBackend.CUDA_SM90_EMBEDDING
    assert registry._priority_map["cuda"]["lm_head"][0] is OpBackend.CUDA_SM90_LM_HEAD


def test_sm90_linear_ops_do_not_prioritize_cuda_on_non_hopper(monkeypatch):
    from rl_engine.backends import extension as base_module

    class FakeExtension:
        embedding_sm90_forward = object()
        lm_head_sm90_forward = object()

    monkeypatch.setattr(registry_module.device_ctx, "device_type", "cuda")
    monkeypatch.setattr(registry_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(registry_module.torch.cuda, "get_device_capability", lambda: (8, 0))
    monkeypatch.setattr(base_module, "_EXT_AVAILABLE", True)
    monkeypatch.setattr(base_module, "_C", FakeExtension())

    registry = KernelRegistry()

    assert OpBackend.CUDA_SM90_EMBEDDING not in registry._priority_map["cuda"]["embedding"]
    assert OpBackend.CUDA_SM90_LM_HEAD not in registry._priority_map["cuda"]["lm_head"]


class _FakeRMSNormExtension:
    rmsnorm_forward = object()
    rmsnorm_backward_dx = object()
    rmsnorm_backward_dw = object()


class _FakeForwardOnlyRMSNormExtension:
    rmsnorm_forward = object()


class _FakeNoDwRMSNormExtension:
    """RMSNormCudaOp computes dW in Python, so rmsnorm_backward_dw is not needed."""

    rmsnorm_forward = object()
    rmsnorm_backward_dx = object()


@pytest.mark.parametrize("extension", [_FakeRMSNormExtension(), _FakeNoDwRMSNormExtension()])
@pytest.mark.parametrize("capability", [(8, 0), (9, 0), (10, 0)])
def test_rms_norm_prioritizes_cuda_when_extension_symbols_exist(monkeypatch, capability, extension):
    from rl_engine.backends import extension as base_module

    monkeypatch.setattr(registry_module.device_ctx, "device_type", "cuda")
    monkeypatch.setattr(registry_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(registry_module.torch.cuda, "get_device_capability", lambda: capability)
    monkeypatch.setattr(base_module, "_EXT_AVAILABLE", True)
    monkeypatch.setattr(base_module, "_C", extension)

    registry = KernelRegistry()

    assert registry._priority_map["cuda"]["rms_norm"] == [
        OpBackend.CUDA_RMS_NORM,
        OpBackend.PYTORCH_NATIVE_RMS_NORM,
    ]


@pytest.mark.parametrize(
    ("available", "extension"),
    [(False, _FakeRMSNormExtension()), (True, _FakeForwardOnlyRMSNormExtension())],
)
def test_rms_norm_stays_native_without_full_cuda_extension(monkeypatch, available, extension):
    from rl_engine.backends import extension as base_module

    monkeypatch.setattr(registry_module.device_ctx, "device_type", "cuda")
    monkeypatch.setattr(registry_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(registry_module.torch.cuda, "get_device_capability", lambda: (10, 0))
    monkeypatch.setattr(base_module, "_EXT_AVAILABLE", available)
    monkeypatch.setattr(base_module, "_C", extension)

    registry = KernelRegistry()

    assert registry._priority_map["cuda"]["rms_norm"] == [OpBackend.PYTORCH_NATIVE_RMS_NORM]


def test_rms_norm_rocm_priority_unchanged_when_cuda_symbols_exist(monkeypatch):
    from rl_engine.backends import extension as base_module

    # DeviceContext sets device_type "rocm" whenever is_rocm is true.
    monkeypatch.setattr(registry_module.device_ctx, "device_type", "rocm")
    monkeypatch.setattr(registry_module.device_ctx, "is_rocm", True)
    monkeypatch.setattr(registry_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(registry_module.torch.cuda, "get_device_capability", lambda: (9, 4))
    monkeypatch.setattr(base_module, "_EXT_AVAILABLE", True)
    monkeypatch.setattr(base_module, "_C", _FakeRMSNormExtension())

    registry = KernelRegistry()

    assert registry._priority_map["rocm"]["rms_norm"] == [OpBackend.PYTORCH_NATIVE_RMS_NORM]
    assert registry._platform() == "rocm"
    assert OpBackend.CUDA_RMS_NORM not in registry._priority_map["cuda"]["rms_norm"]


def test_hardware_priority_skips_unavailable_cuda(monkeypatch):
    calls = []
    monkeypatch.setattr(registry_module.device_ctx, "device_type", "cuda")
    monkeypatch.setattr(registry_module.torch.cuda, "is_available", lambda: False)

    def probe():
        calls.append("cuda")
        return (9, 0)

    monkeypatch.setattr(registry_module.torch.cuda, "get_device_capability", probe)
    KernelRegistry()
    assert calls == []


def _resolve_logp(workload=None, *, device="cpu", properties=None):
    catalog = registry_module.kernel_registry.semantic
    backend = "rlkernel.reference_logp"
    if properties is not None:
        desc = catalog.backend_descriptor("selected_logprob", backend)
        catalog = SemanticOperatorCatalog(
            [replace(desc, determinism_or_alignment_properties=properties)]
        )
    return catalog.session().resolve(
        semantic_op="selected_logprob",
        requested_backend=backend,
        target="rollout",
        requirements=OperatorRequirements(
            device=device,
            dtype="float32",
            topology={"world_size": 1, "tensor_parallel_size": 1, "context_parallel_size": 1},
            workload=workload,
        ),
    )


def test_logp_workspace_boundary():
    shape = (4, 27, 151936)
    fp32_bytes = math.prod(shape) * 4
    bound = 4 * fp32_bytes
    workload = WorkloadRequirements(shape, "contiguous", max_workspace_bytes=bound)
    result = _resolve_logp(workload)
    assert result.trace.status == "resolved"
    props = result.descriptor.determinism_or_alignment_properties
    assert props["numerical_contract_id"] == "contract.selected_logprob.strict.v1"
    assert result.trace.fallback_attempts == ()
    with pytest.raises(OperatorResolutionError, match="exceeds budget"):
        _resolve_logp(replace(workload, max_workspace_bytes=bound - 1))


def test_logp_workload_checks_are_opt_in():
    legacy = _resolve_logp(device="rocm")
    assert legacy.trace.status == "resolved"
    assert "workload" not in legacy.requirements.to_dict()
    workload = WorkloadRequirements((1, 2, 17), "contiguous")
    with pytest.raises(OperatorResolutionError, match="validated_workloads"):
        _resolve_logp(workload, device="rocm")
    with pytest.raises(OperatorResolutionError, match="shape is unsupported"):
        _resolve_logp(replace(workload, shape=(17, 2, 1)))
    with pytest.raises(OperatorResolutionError, match="layout is unsupported"):
        _resolve_logp(replace(workload, layout="strided"))


def test_optional_workload_dimensions_match_exactly():
    domain = {
        "shapes": ((1, 2, 17),),
        "layouts": ("contiguous",),
        "expert_token_counts": ((2, 0),),
        "speculative_draft_len": (2,),
    }
    props = {"validated_workloads": {"cpu": domain}, "numerical_contract_id": "test.v1"}
    workload = WorkloadRequirements(
        (1, 2, 17), "contiguous", expert_token_counts=(2, 0), speculative_draft_len=2
    )
    assert _resolve_logp(workload, properties=props).trace.status == "resolved"
    with pytest.raises(OperatorResolutionError, match="expert_token_counts"):
        _resolve_logp(replace(workload, expert_token_counts=(0, 2)), properties=props)
    with pytest.raises(OperatorResolutionError, match="speculative_draft_len"):
        _resolve_logp(replace(workload, speculative_draft_len=None), properties=props)
    with pytest.raises(OperatorResolutionError, match="workspace_bytes"):
        _resolve_logp(replace(workload, max_workspace_bytes=1024), properties=props)


def test_ambiguous_workload_declarations_are_rejected():
    catalog = registry_module.kernel_registry.semantic
    desc = catalog.backend_descriptor("selected_logprob", "rlkernel.reference_logp")
    aliases = {"gpu": {}, "cuda": {}}
    invalid = {"cpu": {"shapes": ((True, 2, 17),)}}
    with pytest.raises(ValueError, match="duplicate validated_workloads device 'cuda'"):
        replace(desc, determinism_or_alignment_properties={"validated_workloads": aliases})
    with pytest.raises(ValueError, match="shapes"):
        replace(desc, determinism_or_alignment_properties={"validated_workloads": invalid})


def test_h3_ode_step_semantic_catalog_covers_the_reference():
    """The semantic catalog must expose the PyTorch reference, not only Triton.

    Without it a semantic request that names the reference, or that targets CPU,
    fails as "not registered" even though ``OP_SPECS`` lists a ``pytorch``
    candidate and the CPU priority map falls back to it.
    """
    registry = KernelRegistry()
    backend_ids = {item.backend_id for item in registry.semantic.backend_descriptors("h3_ode_step")}
    assert backend_ids == {
        "rlkernel.triton.h3_ode_step.euler_fp32.v1",
        "rlkernel.pytorch.h3_ode_step.euler_fp32.v1",
    }

    reference = registry.semantic.backend_descriptor(
        "h3_ode_step", "rlkernel.pytorch.h3_ode_step.euler_fp32.v1"
    )
    assert reference.supported_devices == frozenset({"cpu"})
    assert reference.supported_dtypes == frozenset({"float32", "float16", "bfloat16"})
    assert (
        reference.implementation_reference == "rl_engine.reference.flow.ode_step.NativeH3OdeStepOp"
    )
    assert registry._priority_map["cpu"]["h3_ode_step"] == [OpBackend.PYTORCH_H3_ODE_STEP]
    assert registry._priority_map["cuda"]["h3_ode_step"] == [OpBackend.TRITON_H3_ODE_STEP]

    session = registry.semantic.session()
    for target, topology in (
        ("rollout", {"world_size": 1, "tensor_parallel_size": 1, "context_parallel_size": 1}),
        ("training", {"world_size": 1, "sharding": "unsharded"}),
    ):
        resolution = session.resolve(
            semantic_op="h3_ode_step",
            requested_backend="rlkernel.pytorch.h3_ode_step.euler_fp32.v1",
            target=target,
            requirements=OperatorRequirements(device="cpu", dtype="float32", topology=topology),
        )
        assert resolution.trace.status == "resolved"
        instance = session.instantiate(resolution)
        assert type(instance).__name__ == "NativeH3OdeStepOp"
        x_next, x0 = instance(torch.zeros(4, 24), torch.ones(4, 24), 1.0, 0.5)
        assert x_next.shape == (4, 24) and x0.shape == (4, 24)
