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


def test_sm90_linear_ops_prioritized_on_sm120(monkeypatch):
    # Counterpart to the non-Hopper case: on an SM120 device with the extension
    # symbols present, the SM90/SM120 embedding/lm-head backends must be
    # registered/prioritized (exercises the registration path, not just get_op).
    from rl_engine.backends import extension as base_module

    class FakeExtension:
        embedding_sm90_forward = object()
        lm_head_sm90_forward = object()

    monkeypatch.setattr(registry_module.device_ctx, "device_type", "cuda")
    monkeypatch.setattr(registry_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(registry_module.torch.cuda, "get_device_capability", lambda: (12, 0))
    monkeypatch.setattr(base_module, "_EXT_AVAILABLE", True)
    monkeypatch.setattr(base_module, "_C", FakeExtension())

    registry = KernelRegistry()

    assert registry._priority_map["cuda"]["embedding"][0] is OpBackend.CUDA_SM90_EMBEDDING
    assert registry._priority_map["cuda"]["lm_head"][0] is OpBackend.CUDA_SM90_LM_HEAD


def test_arch_gated_backend_respects_requested_device(monkeypatch):
    # Mixed SM120 + SM86 process: the arch-gated embedding/lm-head kernels must
    # only be eligible on the requested device's capability, never on a global
    # (current-device) basis.
    caps = {0: (12, 0), 1: (8, 6)}

    def fake_cap(device=None):
        idx = getattr(device, "index", None)
        return caps[idx if idx is not None else 0]

    monkeypatch.setattr(registry_module.torch.cuda, "get_device_capability", fake_cap)
    registry = KernelRegistry()
    dev = registry_module.torch.device

    assert registry._backend_runs_on_device(OpBackend.CUDA_SM90_EMBEDDING, dev("cuda", 0))
    assert not registry._backend_runs_on_device(OpBackend.CUDA_SM90_EMBEDDING, dev("cuda", 1))
    assert registry._backend_runs_on_device(OpBackend.CUDA_SM90_LM_HEAD, dev("cuda", 0))
    assert not registry._backend_runs_on_device(OpBackend.CUDA_SM90_LM_HEAD, dev("cuda", 1))
    # Non-arch-gated backends and unknown devices stay eligible.
    assert registry._backend_runs_on_device(OpBackend.PYTORCH_NATIVE_EMBEDDING, dev("cuda", 1))
    assert registry._backend_runs_on_device(OpBackend.CUDA_SM90_EMBEDDING, None)


def test_get_op_constructs_backend_on_requested_device(monkeypatch):
    # In a mixed SM120 + SM86 process the SM90/SM120 backends run a launch probe
    # in __init__. That probe must run on the *requested* device, not the current
    # device, or a lower-capability current device poisons the process-wide
    # failure cache and silently disables a usable SM120 device (regression for
    # the #1084 review finding; full per-device caching tracked in #1715).
    dev = registry_module.torch.device
    caps = {0: (8, 6), 1: (12, 0)}  # request cuda:1 (SM120) while current is SM86

    def fake_cap(device=None):
        idx = getattr(device, "index", None)
        return caps[idx if idx is not None else 0]

    entered = []

    class _RecCtx:
        def __init__(self, d):
            self.d = d

        def __enter__(self):
            entered.append(self.d)
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(registry_module.torch.cuda, "get_device_capability", fake_cap)
    monkeypatch.setattr(registry_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(registry_module.torch.cuda, "device", lambda d: _RecCtx(d))

    registry = KernelRegistry()
    registry._priority_map["cuda"]["embedding"] = [
        OpBackend.CUDA_SM90_EMBEDDING,
        OpBackend.PYTORCH_NATIVE_EMBEDDING,
    ]

    class _FakeOp:
        pass

    monkeypatch.setattr(registry, "_load_backend", lambda backend: _FakeOp)

    got = registry.get_op("embedding", dev("cuda", 1))
    assert isinstance(got, _FakeOp)
    # Construction (and therefore the constructor probe) ran on cuda:1, the
    # requested SM120 device, not on the SM86 current device.
    assert entered and dev("cuda", 1) == dev("cuda", int(entered[0].index))
    assert (OpBackend.CUDA_SM90_EMBEDDING.name, 1) not in registry._failed_backends


def test_backend_instance_and_failure_cache_are_per_device(monkeypatch):
    # #1715 problem 1: the backend instance/failure cache must be keyed per
    # device so a backend that fails to construct on one device (e.g. an
    # incompatible cubin) does not disable it on another in a mixed process.
    dev = registry_module.torch.device
    state = {"cur": 0}

    class _Ctx:
        def __init__(self, d):
            self.d = d

        def __enter__(self):
            self.prev = state["cur"]
            idx = getattr(self.d, "index", None)
            if idx is not None:
                state["cur"] = idx
            return self

        def __exit__(self, *exc):
            state["cur"] = self.prev
            return False

    monkeypatch.setattr(registry_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(registry_module.torch.cuda, "device", lambda d: _Ctx(d))
    monkeypatch.setattr(registry_module.torch.cuda, "current_device", lambda: state["cur"])
    monkeypatch.setattr(registry_module.torch.cuda, "get_device_capability", lambda *a: (12, 0))

    registry = KernelRegistry()

    class _Op:
        def __init__(self):
            if registry_module.torch.cuda.current_device() == 0:
                raise RuntimeError("no kernel image available for this device")

    monkeypatch.setattr(registry, "_load_backend", lambda backend: _Op)

    # Device 0 fails to construct -> failure recorded only for key (name, 0).
    assert registry._get_or_create_backend(OpBackend.CUDA_SM90_EMBEDDING, dev("cuda", 0)) is None
    assert (OpBackend.CUDA_SM90_EMBEDDING.name, 0) in registry._failed_backends

    # Device 1 constructs fine -> independent cache entry, not poisoned by device 0.
    op1 = registry._get_or_create_backend(OpBackend.CUDA_SM90_EMBEDDING, dev("cuda", 1))
    assert op1 is not None
    assert (OpBackend.CUDA_SM90_EMBEDDING.name, 1) not in registry._failed_backends
    assert registry._instance_cache[(OpBackend.CUDA_SM90_EMBEDDING.name, 1)] is op1
    assert registry._get_or_create_backend(OpBackend.CUDA_SM90_EMBEDDING, dev("cuda", 1)) is op1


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
