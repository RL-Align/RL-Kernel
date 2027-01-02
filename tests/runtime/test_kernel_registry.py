# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import math
from dataclasses import replace

import pytest

from rl_engine.runtime import registry as registry_module
from rl_engine.runtime.registry import KernelRegistry, OpBackend
from rl_engine.runtime.semantic_registry import (
    OperatorRequirements,
    OperatorResolutionError,
    SemanticOperatorCatalog,
    WorkloadRequirements,
)


def test_qwen3_6_partial_rope_dispatch_is_separate_from_full_rope(monkeypatch):
    """The partial/external-table contract must not replace existing Qwen3 RoPE."""
    from rl_engine.reference.rope import NativeQwen3_6PartialRoPEOp, NativeRoPEOp

    registry = KernelRegistry()
    assert isinstance(
        registry.get_op("qwen3_6_partial_rope", device="cpu"), NativeQwen3_6PartialRoPEOp
    )
    assert isinstance(registry.get_op("rope", device="cpu"), NativeRoPEOp)
    for platform in ("cuda", "rocm"):
        assert registry._priority_map[platform]["qwen3_6_partial_rope"] == [
            OpBackend.TRITON_QWEN3_6_PARTIAL_ROPE,
            OpBackend.PYTORCH_QWEN3_6_PARTIAL_ROPE,
        ]
    original = registry._load_backend
    monkeypatch.setattr(
        registry,
        "_load_backend",
        lambda backend: (
            None if backend == OpBackend.TRITON_QWEN3_6_PARTIAL_ROPE else original(backend)
        ),
    )
    assert isinstance(
        registry.get_op("qwen3_6_partial_rope", device="cuda:0"), NativeQwen3_6PartialRoPEOp
    )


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
