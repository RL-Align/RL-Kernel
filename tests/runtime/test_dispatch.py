# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

import rl_engine.platforms.device as device_module
from rl_engine.integrations.engines.rollout.interface import RolloutExecutor
from rl_engine.platforms.device import device_ctx
from rl_engine.runtime.registry import KernelRegistry, OpBackend, kernel_registry
from rl_engine.utils.logger import logger


def test_logger_enhancements():
    logger.info("Testing standard info log.")

    print("Next message should only appear ONCE even with 3 calls:")
    for _ in range(3):
        logger.info_once("This is a unique message that should appear only once.")


def test_device_and_registry():
    logger.info(f"Detected Device: {device_ctx.device_type} (ROCm: {device_ctx.is_rocm})")
    logp_op = kernel_registry.get_op("logp")
    attn_op = kernel_registry.get_op("attn")
    logger.info(f"Retrieved Logp Operator: {logp_op}")
    logger.info(f"Retrieved Attention Operator: {attn_op}")


def test_rocm_attention_uses_flash_attention_by_default(monkeypatch):
    monkeypatch.delenv("RL_KERNEL_ROCM_ATTN_BACKEND", raising=False)

    registry = KernelRegistry()

    assert registry._priority_map["rocm"]["attn"][0] == OpBackend.ROCM_FLASH_ATTN


def test_rocm_attention_native_sdpa_opt_out(monkeypatch):
    monkeypatch.setenv("RL_KERNEL_ROCM_ATTN_BACKEND", " sdpa ")

    registry = KernelRegistry()

    assert registry._priority_map["rocm"]["attn"][0] == OpBackend.PYTORCH_ATTN
    assert registry._priority_map["rocm"]["attn"][1] == OpBackend.ROCM_FLASH_ATTN


class TestMusaPlatform:
    @staticmethod
    def _mock_torch_musa_import(monkeypatch):
        monkeypatch.setattr(
            device_module.importlib,
            "import_module",
            lambda name: object() if name == "torch_musa" else None,
        )

    @staticmethod
    def _mock_musa_device(monkeypatch):
        real_device = device_module.torch.device

        class FakeMusaDevice:
            type = "musa"

        def fake_device(value):
            if value == "musa":
                return FakeMusaDevice()
            return real_device(value)

        monkeypatch.setattr(device_module.torch, "device", fake_device)

    def test_musa_import_failure_falls_back_to_unavailable(self, monkeypatch):
        def failing_import(name):
            if name == "torch_musa":
                raise RuntimeError("incompatible torch_musa installation")

        monkeypatch.setattr(device_module.importlib, "import_module", failing_import)

        assert device_module.is_musa_available() is False

    def test_musa_runtime_failure_falls_back_to_unavailable(self, monkeypatch):
        class FailingMusaRuntime:
            @staticmethod
            def is_available():
                raise RuntimeError("driver failure")

        self._mock_torch_musa_import(monkeypatch)
        monkeypatch.setattr(device_module.torch, "musa", FailingMusaRuntime(), raising=False)

        assert device_module.is_musa_available() is False

    def test_musa_device_context_selects_musa(self, monkeypatch):
        class AvailableMusaRuntime:
            @staticmethod
            def is_available():
                return True

        self._mock_torch_musa_import(monkeypatch)
        self._mock_musa_device(monkeypatch)
        monkeypatch.setattr(device_module.torch, "musa", AvailableMusaRuntime(), raising=False)

        context = device_module.DeviceContext()

        assert context.device_type == "musa"
        assert context.is_musa is True
        assert context.device.type == "musa"

    def test_musa_dispatch_prefers_validated_triton_backends(self, monkeypatch):
        self._mock_musa_device(monkeypatch)
        registry = KernelRegistry()

        assert registry._platform_for_device("musa") == "musa"
        expected = {
            "logp": [
                OpBackend.MUSA_FUSED_LOGP_GENERIC,
                OpBackend.TRITON_LOGP,
                OpBackend.PYTORCH_NATIVE,
            ],
            "rope": [OpBackend.TRITON_ROPE, OpBackend.PYTORCH_NATIVE_ROPE],
            "linear_logp": [
                OpBackend.TRITON_LINEAR_LOGP,
                OpBackend.PYTORCH_LINEAR_LOGP,
            ],
            "grpo_loss": [
                OpBackend.TRITON_GRPO_LOSS,
                OpBackend.PYTORCH_GRPO_LOSS,
            ],
            "ratio_kl": [OpBackend.TRITON_RATIO_KL, OpBackend.PYTORCH_RATIO_KL],
            "det_gemm": [
                OpBackend.MUSA_DET_GEMM,
                OpBackend.TRITON_DET_GEMM,
            ],
            "batch_invariant_logp": [
                OpBackend.TRITON_BATCH_INVARIANT_LOGP,
                OpBackend.PYTORCH_BATCH_INVARIANT_LOGP,
            ],
            "rms_norm": [
                OpBackend.TRITON_RMS_NORM,
                OpBackend.PYTORCH_NATIVE_RMS_NORM,
            ],
            "embedding": [
                OpBackend.TRITON_EMBEDDING,
                OpBackend.PYTORCH_NATIVE_EMBEDDING,
            ],
            "silu": [OpBackend.TRITON_SILU, OpBackend.PYTORCH_NATIVE_SILU],
            "swiglu": [OpBackend.TRITON_SWIGLU, OpBackend.PYTORCH_NATIVE_SWIGLU],
            "h3_ode_step": [OpBackend.TRITON_H3_ODE_STEP],
        }
        for op_name, candidates in expected.items():
            assert registry._priority_map["musa"][op_name] == candidates
        for op_name, candidates in registry._priority_map["musa"].items():
            if op_name in expected:
                continue
            assert all(candidate.name.startswith("PYTORCH_") for candidate in candidates)

    def test_musa_det_gemm_uses_only_validated_triton_backend(self, monkeypatch):
        self._mock_musa_device(monkeypatch)
        registry = KernelRegistry()

        assert registry._priority_map["musa"]["det_gemm"] == [
            OpBackend.MUSA_DET_GEMM,
            OpBackend.TRITON_DET_GEMM,
        ]


def test_registry_explicit_device_selects_device_platform(monkeypatch):
    registry = KernelRegistry()
    loaded = []

    class DummyOp:
        pass

    def fake_load_backend(backend):
        loaded.append(backend)
        return DummyOp

    monkeypatch.setattr(registry, "_load_backend", fake_load_backend)

    op = registry.get_op("logp", device="cuda:0")

    assert isinstance(op, DummyOp)
    expected = (
        OpBackend.ROCM_AITER if torch.version.hip is not None else OpBackend.CUDA_FUSED_LOGP_GENERIC
    )
    assert loaded[0] == expected


def test_npu_registry_preserves_per_operator_cpu_fallbacks(monkeypatch):
    registry = KernelRegistry()
    loaded = []

    class DummyOp:
        pass

    def fake_load_backend(backend):
        loaded.append(backend)
        return DummyOp

    monkeypatch.setattr(registry, "_load_backend", fake_load_backend)
    monkeypatch.setattr(device_ctx, "device_type", "npu")
    monkeypatch.setattr(device_ctx, "is_rocm", False)

    registry.get_op("rms_norm")

    # Ascend adds a deterministic GEMM beyond the shared CPU operator set.
    assert registry._priority_map["npu"].keys() == registry._priority_map["cpu"].keys() | {
        "det_gemm"
    }
    assert registry._priority_map["npu"]["det_gemm"] == [OpBackend.ASCEND_DET_GEMM]
    assert loaded[0] == OpBackend.ASCEND_RMS_NORM
    assert registry._priority_map["npu"]["batch_invariant_logp"] == [
        OpBackend.ASCEND_BATCH_INVARIANT_LOGP,
        OpBackend.PYTORCH_BATCH_INVARIANT_LOGP,
    ]
    assert registry._priority_map["npu"]["rope"] == [
        OpBackend.ASCEND_ROPE,
        OpBackend.PYTORCH_NATIVE_ROPE,
    ]
    assert registry._priority_map["npu"]["rms_norm"] == [
        OpBackend.ASCEND_RMS_NORM,
        OpBackend.PYTORCH_NATIVE_RMS_NORM,
    ]
    assert registry._priority_map["npu"]["embedding"] == [
        OpBackend.ASCEND_EMBEDDING,
        OpBackend.PYTORCH_NATIVE_EMBEDDING,
    ]
    assert registry._priority_map["npu"]["logp"] == [
        OpBackend.ASCEND_FUSED_LOGP,
        OpBackend.PYTORCH_NATIVE,
    ]
    assert registry._priority_map["npu"]["lm_head"] == [
        OpBackend.ASCEND_LM_HEAD,
        OpBackend.PYTORCH_NATIVE_LM_HEAD,
    ]
    assert registry._priority_map["npu"]["linear_logp"] == [
        OpBackend.ASCEND_FUSED_LINEAR_LOGP,
        OpBackend.PYTORCH_LINEAR_LOGP,
    ]


@pytest.mark.parametrize(
    "platform,op_type",
    [
        (platform, op_type)
        for platform in ("cuda", "musa", "cpu", "npu")
        for op_type in ("mhc_pre", "mhc_post", "mhc_head")
    ]
    + [(platform, "batch_invariant_linear") for platform in ("cuda", "musa", "cpu", "npu")],
)
def test_ops_without_a_backend_raise(monkeypatch, platform, op_type):
    registry = KernelRegistry()
    loaded = []
    monkeypatch.setattr(registry, "_load_backend", loaded.append)
    monkeypatch.setattr(registry, "_platform_for_device", lambda device: platform)

    assert registry._priority_map[platform][op_type] == []
    with pytest.raises(RuntimeError, match=f"No functional backend found for {op_type}"):
        registry.get_op(op_type, device=platform)
    assert loaded == []


_ROCM_TRITON_OPS = [
    ("mhc_pre", OpBackend.ROCM_TRITON_MHC_PRE),
    ("mhc_post", OpBackend.ROCM_TRITON_MHC_POST),
    ("mhc_head", OpBackend.ROCM_TRITON_MHC_HEAD),
    ("batch_invariant_linear", OpBackend.ROCM_TRITON_BATCH_INVARIANT_LINEAR),
]


def _fake_rocm_gpu(monkeypatch, arch):
    """Make the current GPU, on CPU, a ROCm GPU of architecture ``arch``."""
    properties = SimpleNamespace(gcnArchName=f"{arch}:sramecc+:xnack-")
    monkeypatch.setattr(torch.version, "hip", "7.0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: properties)


def _op_class(backend):
    pytest.importorskip("triton")
    module_path, class_name = backend.value.rsplit(".", 1)
    return getattr(importlib.import_module(module_path), class_name)


@pytest.mark.parametrize("op_type,backend", _ROCM_TRITON_OPS)
def test_rocm_triton_ops_are_the_only_rocm_backend(op_type, backend):
    assert KernelRegistry()._priority_map["rocm"][op_type] == [backend]


@pytest.mark.parametrize("op_type,backend", _ROCM_TRITON_OPS)
def test_rocm_triton_ops_supported_architectures(monkeypatch, op_type, backend):
    op_class = _op_class(backend)
    _fake_rocm_gpu(monkeypatch, "gfx942")
    op_class()

    _fake_rocm_gpu(monkeypatch, "gfx950")
    if op_type == "batch_invariant_linear":
        with pytest.raises(RuntimeError, match="validated on gfx942 only; this GPU is gfx950"):
            op_class()
    else:
        op_class()


@pytest.mark.parametrize("op_type,backend", _ROCM_TRITON_OPS)
def test_rocm_triton_ops_need_a_rocm_gpu(monkeypatch, op_type, backend):
    op_class = _op_class(backend)
    monkeypatch.setattr(torch.version, "hip", None)
    with pytest.raises(RuntimeError, match="require"):
        op_class()


@pytest.mark.parametrize("op_type,backend", _ROCM_TRITON_OPS)
def test_get_op_raises_on_an_unvalidated_architecture(monkeypatch, op_type, backend):
    _op_class(backend)  # imported before the GPU is faked
    registry = KernelRegistry()
    monkeypatch.setattr(registry, "_platform_for_device", lambda device: "rocm")
    _fake_rocm_gpu(monkeypatch, "gfx90a")
    with pytest.raises(RuntimeError, match=f"No functional backend found for {op_type} on rocm"):
        registry.get_op(op_type, device="cuda")


H3_OPS = (
    "timestep_sinusoid_h3",
    "timestep_mlp_fp32",
    "adaln_projection_3mod",
    "adaln_row_gather",
    "h3_rmsnorm",
    "h3_qk_rmsnorm_d128",
    "adaln_gate_residual",
    "final_adaln_out",
)


@pytest.mark.parametrize("op_name", H3_OPS)
def test_h3_ops_prefer_cuda_and_fall_back_to_pytorch_reference(op_name):
    """Prefer H3 CUDA backends on CUDA and use their PyTorch fallbacks elsewhere."""

    registry = KernelRegistry()
    cuda_chain = registry._priority_map["cuda"][op_name]
    assert cuda_chain[0].name.startswith("CUDA_H3_")
    assert cuda_chain[-1].name.startswith("PYTORCH_H3_")
    for platform in ("rocm", "musa", "cpu", "npu"):
        chain = registry._priority_map[platform][op_name]
        assert [backend.name for backend in chain] == [cuda_chain[-1].name]


def test_h3_timestep_falls_back_when_the_build_omits_the_kernel(monkeypatch):
    # An extension without the timestep binding: dispatch must pick the PyTorch reference.
    from rl_engine.backends.cuda.model_specific.minimax_h3 import timestep_sinusoid
    from rl_engine.reference.minimax_h3.timestep_sinusoid import NativeH3TimestepSinusoidOp

    # Simulate the omitted binding itself (an extension without the symbol), not the probe that
    # looks for it, so the test follows the real trigger.
    class ExtensionWithoutH3:
        pass

    monkeypatch.setattr(timestep_sinusoid, "_C", ExtensionWithoutH3())
    monkeypatch.setattr(timestep_sinusoid, "_EXT_AVAILABLE", True)
    monkeypatch.setattr(torch.version, "hip", None, raising=False)

    registry = KernelRegistry()
    op = registry.get_op("timestep_sinusoid_h3", device="cuda:0")

    assert isinstance(op, NativeH3TimestepSinusoidOp)
    assert "CUDA_H3_TIMESTEP_SINUSOID" in registry._failed_backends


def test_npu_available_handles_runtime_failure(monkeypatch):
    class BrokenNPU:
        @staticmethod
        def is_available():
            raise RuntimeError("driver unavailable")

    monkeypatch.setitem(sys.modules, "torch_npu", ModuleType("torch_npu"))
    monkeypatch.setattr(device_module.torch, "npu", BrokenNPU(), raising=False)

    assert device_module._npu_available() is False


def test_executor_flow():
    executor = RolloutExecutor()
    mock_input_ids = torch.ones((1, 16), dtype=torch.long)
    result = executor.execute_rollout(mock_input_ids)
    logger.info(f"Executor result: {result}")


if __name__ == "__main__":
    try:
        test_logger_enhancements()
        test_device_and_registry()
        test_executor_flow()
        print("\n All infrastructure tests passed!")
    except Exception as e:
        print(f"\n Test failed with error: {e}")
