# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import sys
from types import ModuleType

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
            "det_gemm": [OpBackend.TRITON_DET_GEMM],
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
            # Qwen-Image WS1 MLP up + GELU: the CUDA sources are NVIDIA PTX, so
            # Triton is the validated backend on MUSA too; the fp32 reference
            # is the gold/CPU implementation, not a MUSA dispatch candidate.
            "mlp_up_gemm_gelu": [OpBackend.TRITON_MLP_UP_GEMM_GELU],
            # Qwen-Image WS1 MLP down projection: the CUDA sources are NVIDIA PTX, so
            # Triton is the validated backend on MUSA too.
            "mlp_down_gemm": [OpBackend.TRITON_MLP_DOWN_GEMM],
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

        assert registry._priority_map["musa"]["det_gemm"] == [OpBackend.TRITON_DET_GEMM]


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


@pytest.mark.parametrize("pin", ["general", "hopper"])
def test_registry_explicit_cuda_device_honors_mlp_down_gemm_pin(monkeypatch, pin):
    """The row's CUDA selector follows the dispatch device, not the process default."""

    if torch.version.hip is not None:
        pytest.skip("the row's selector is CUDA-only")

    monkeypatch.setenv("RL_KERNEL_MLP_DOWN_GEMM_BACKEND", pin)
    registry = KernelRegistry()
    loaded = []

    class DummyOp:
        pass

    def fake_load_backend(backend):
        loaded.append(backend)
        return DummyOp

    monkeypatch.setattr(registry, "_load_backend", fake_load_backend)

    # The process default is irrelevant here: `device=` selects the platform.
    op = registry.get_op("mlp_down_gemm", device="cuda:0")

    assert isinstance(op, DummyOp)
    assert loaded == [OpBackend.CUDA_MLP_DOWN_GEMM]


def test_registry_mlp_down_gemm_pin_follows_the_live_env(monkeypatch):
    """The registry must not freeze a construction-time snapshot of the selector."""

    if torch.version.hip is not None:
        pytest.skip("the row's selector is CUDA-only")

    monkeypatch.delenv("RL_KERNEL_MLP_DOWN_GEMM_BACKEND", raising=False)
    registry = KernelRegistry()
    loaded = []

    class DummyOp:
        pass

    def fake_load_backend(backend):
        loaded.append(backend)
        return DummyOp

    monkeypatch.setattr(registry, "_load_backend", fake_load_backend)

    # Pinned after construction: dispatch honors it.
    monkeypatch.setenv("RL_KERNEL_MLP_DOWN_GEMM_BACKEND", "general")
    assert isinstance(registry.get_op("mlp_down_gemm", device="cuda:0"), DummyOp)

    # Unset again: the default Triton-first order must return, not a sticky pin.
    monkeypatch.delenv("RL_KERNEL_MLP_DOWN_GEMM_BACKEND", raising=False)
    assert isinstance(registry.get_op("mlp_down_gemm", device="cuda:0"), DummyOp)

    assert loaded == [OpBackend.CUDA_MLP_DOWN_GEMM, OpBackend.TRITON_MLP_DOWN_GEMM]


def test_registry_pinned_mlp_down_gemm_reports_a_missing_native_backend(monkeypatch):
    """A pin names the native contract: its absence must not become a generic error."""

    if torch.version.hip is not None:
        pytest.skip("the row's selector is CUDA-only")

    monkeypatch.setenv("RL_KERNEL_MLP_DOWN_GEMM_BACKEND", "general")
    registry = KernelRegistry()
    # Simulate the module being absent, then exercise the real
    # `_get_or_create_backend` contract (it returns None) that `get_op` relies on.
    monkeypatch.setattr(registry, "_load_backend", lambda backend: None)
    assert registry._get_or_create_backend(OpBackend.CUDA_MLP_DOWN_GEMM) is None

    with pytest.raises(RuntimeError, match="RL_KERNEL_MLP_DOWN_GEMM_BACKEND=general"):
        registry.get_op("mlp_down_gemm", device="cuda:0")


def test_registry_pin_on_a_non_cuda_platform_fails_closed(monkeypatch):
    """A pin that names CUDA must not be silently served by another backend."""

    monkeypatch.setenv("RL_KERNEL_MLP_DOWN_GEMM_BACKEND", "hopper")
    registry = KernelRegistry()

    with pytest.raises(RuntimeError, match="platform 'cpu' cannot serve"):
        registry.get_op("mlp_down_gemm", device="cpu")


def test_registry_cpu_general_pin_uses_the_reference_tree(monkeypatch):
    """`general` on CPU is the reference itself, so it is not a silent swap."""

    monkeypatch.setenv("RL_KERNEL_MLP_DOWN_GEMM_BACKEND", "general")
    registry = KernelRegistry()

    op = registry.get_op("mlp_down_gemm", device="cpu")
    assert type(op).__name__ == "NativeMlpDownGemmOp"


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


def test_npu_mlp_down_gemm_row_fails_closed(monkeypatch):
    """NPU must not inherit the CPU reference: this row has no NPU kernel."""

    registry = KernelRegistry()
    assert registry._priority_map["npu"]["mlp_down_gemm"] == []

    monkeypatch.setattr(device_ctx, "device_type", "npu")
    monkeypatch.setattr(device_ctx, "is_rocm", False)
    with pytest.raises(RuntimeError, match="No functional backend found for mlp_down_gemm on npu"):
        registry.get_op("mlp_down_gemm")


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


# --- mlp_up_gemm_gelu: the contract pin must survive dispatch ----------------
# `RL_KERNEL_MLP_UP_GEMM_GELU_BACKEND` names an arithmetic contract, and only
# some backends implement each one: the CUDA portable kernel produces the tree,
# the CUDA Hopper kernel and Triton the mma order. The fp32 reference is the
# gold/CPU row, not a CUDA/ROCm/MUSA dispatch candidate. Dispatch runs before
# the CUDA backend reads the switch, so the registry narrows the candidates at
# dispatch (live env, like `RL_KERNEL_MLP_DOWN_GEMM_BACKEND`); otherwise a
# `general` request would run Triton's mma arithmetic.
_MLP_UP_GEMM_GELU_ENV = "RL_KERNEL_MLP_UP_GEMM_GELU_BACKEND"


def _fake_backend_loader(registry, monkeypatch, *, failing=()):
    loaded = []

    class DummyOp:
        pass

    def fake_load_backend(backend):
        loaded.append(backend)
        if backend in failing:
            return None
        return DummyOp

    monkeypatch.setattr(registry, "_load_backend", fake_load_backend)
    return loaded


def test_mlp_up_gemm_gelu_auto_keeps_the_static_order(monkeypatch):
    monkeypatch.delenv(_MLP_UP_GEMM_GELU_ENV, raising=False)

    registry = KernelRegistry()

    assert registry._priority_map["cuda"]["mlp_up_gemm_gelu"] == [
        OpBackend.TRITON_MLP_UP_GEMM_GELU,
        OpBackend.CUDA_MLP_UP_GEMM_GELU,
    ]
    assert registry._priority_map["rocm"]["mlp_up_gemm_gelu"] == [
        OpBackend.TRITON_MLP_UP_GEMM_GELU
    ]
    assert registry._priority_map["musa"]["mlp_up_gemm_gelu"] == [
        OpBackend.TRITON_MLP_UP_GEMM_GELU
    ]
    assert registry._priority_map["cpu"]["mlp_up_gemm_gelu"] == [
        OpBackend.PYTORCH_MLP_UP_GEMM_GELU
    ]


def test_mlp_up_gemm_gelu_pin_follows_the_live_env(monkeypatch):
    """The registry must not freeze a construction-time snapshot of the selector."""

    if torch.version.hip is not None:
        pytest.skip("the row's selector is CUDA-only")

    monkeypatch.delenv(_MLP_UP_GEMM_GELU_ENV, raising=False)
    registry = KernelRegistry()
    loaded = _fake_backend_loader(registry, monkeypatch)

    # Pinned after construction: dispatch honors it and never selects the mma path.
    monkeypatch.setenv(_MLP_UP_GEMM_GELU_ENV, "general")
    registry.get_op("mlp_up_gemm_gelu", device="cuda:0")
    assert loaded == [OpBackend.CUDA_MLP_UP_GEMM_GELU]

    # Unset again: the default Triton-first order must return, not a sticky pin.
    loaded.clear()
    monkeypatch.delenv(_MLP_UP_GEMM_GELU_ENV, raising=False)
    registry.get_op("mlp_up_gemm_gelu", device="cuda:0")
    assert loaded == [OpBackend.TRITON_MLP_UP_GEMM_GELU]

    # `auto` behaves like unset (clear the instance cache so the loader is visible).
    loaded.clear()
    registry._instance_cache.clear()
    monkeypatch.setenv(_MLP_UP_GEMM_GELU_ENV, "auto")
    registry.get_op("mlp_up_gemm_gelu", device="cuda:0")
    assert loaded == [OpBackend.TRITON_MLP_UP_GEMM_GELU]
    # The static priority map is never mutated by a pin.
    assert registry._priority_map["cuda"]["mlp_up_gemm_gelu"] == [
        OpBackend.TRITON_MLP_UP_GEMM_GELU,
        OpBackend.CUDA_MLP_UP_GEMM_GELU,
    ]


def test_mlp_up_gemm_gelu_general_pin_never_selects_the_mma_backend(monkeypatch):
    if torch.version.hip is not None:
        pytest.skip("the row's selector is CUDA-only")

    monkeypatch.setenv(_MLP_UP_GEMM_GELU_ENV, " general ")
    registry = KernelRegistry()
    loaded = _fake_backend_loader(registry, monkeypatch)

    registry.get_op("mlp_up_gemm_gelu", device="cuda:0")
    assert loaded == [OpBackend.CUDA_MLP_UP_GEMM_GELU]

    # No CUDA tree kernel off CUDA and no reference candidate: fail closed.
    for platform in ("rocm", "musa"):
        monkeypatch.setattr(registry, "_platform_for_device", lambda device, _p=platform: _p)
        with pytest.raises(RuntimeError, match=_MLP_UP_GEMM_GELU_ENV):
            registry.get_op("mlp_up_gemm_gelu", device="cuda:0")


def test_mlp_up_gemm_gelu_hopper_pin_keeps_the_mma_producers(monkeypatch):
    if torch.version.hip is not None:
        pytest.skip("the row's selector is CUDA-only")

    monkeypatch.setenv(_MLP_UP_GEMM_GELU_ENV, "hopper")
    registry = KernelRegistry()
    loaded = _fake_backend_loader(
        registry, monkeypatch, failing=(OpBackend.TRITON_MLP_UP_GEMM_GELU,)
    )

    # Triton first: it serves the mma order on every CUDA arch. When it cannot
    # load, the native Hopper op is the fallback (call time refuses non-cc9.0).
    registry.get_op("mlp_up_gemm_gelu", device="cuda:0")
    assert loaded == [
        OpBackend.TRITON_MLP_UP_GEMM_GELU,
        OpBackend.CUDA_MLP_UP_GEMM_GELU,
    ]

    # Off CUDA the same pin is served by Triton alone (no CUDA fallback row).
    rocm_registry = KernelRegistry()
    rocm_loaded = _fake_backend_loader(rocm_registry, monkeypatch)
    monkeypatch.setattr(rocm_registry, "_platform_for_device", lambda device: "rocm")
    rocm_registry.get_op("mlp_up_gemm_gelu", device="cuda:0")
    assert rocm_loaded == [OpBackend.TRITON_MLP_UP_GEMM_GELU]


def test_mlp_up_gemm_gelu_fails_closed_without_a_kernel_backend(monkeypatch):
    """The fp32 reference is not an accelerator dispatch candidate."""

    if torch.version.hip is not None:
        pytest.skip("the row's selector is CUDA-only")

    registry = KernelRegistry()
    loaded = []

    def fake_load_backend(backend):
        loaded.append(backend)
        return None

    monkeypatch.setattr(registry, "_load_backend", fake_load_backend)

    for platform in ("cuda", "rocm", "musa"):
        loaded.clear()
        monkeypatch.setattr(registry, "_platform_for_device", lambda device, _p=platform: _p)
        with pytest.raises(RuntimeError, match="No functional backend found for mlp_up_gemm_gelu"):
            registry.get_op("mlp_up_gemm_gelu", device="cuda:0")
        assert OpBackend.PYTORCH_MLP_UP_GEMM_GELU not in loaded


def test_mlp_up_gemm_gelu_cpu_general_pin_uses_the_reference_tree(monkeypatch):
    monkeypatch.setenv(_MLP_UP_GEMM_GELU_ENV, "general")
    registry = KernelRegistry()

    op = registry.get_op("mlp_up_gemm_gelu", device="cpu")
    assert type(op).__name__ == "NativeMlpUpGemmGeluOp"

    monkeypatch.setenv(_MLP_UP_GEMM_GELU_ENV, "hopper")
    with pytest.raises(RuntimeError, match=_MLP_UP_GEMM_GELU_ENV):
        registry.get_op("mlp_up_gemm_gelu", device="cpu")


def test_mlp_up_gemm_gelu_pin_respects_hardware_eligibility(monkeypatch):
    """A pin filters the post-hardware lane, so it cannot revive a dropped backend."""

    if torch.version.hip is not None:
        pytest.skip("the row's selector is CUDA-only")

    original = KernelRegistry._adjust_priority_for_hardware

    def drop_triton(self):
        original(self)
        self._priority_map["cuda"]["mlp_up_gemm_gelu"].remove(OpBackend.TRITON_MLP_UP_GEMM_GELU)

    monkeypatch.setattr(KernelRegistry, "_adjust_priority_for_hardware", drop_triton)
    monkeypatch.delenv(_MLP_UP_GEMM_GELU_ENV, raising=False)
    registry = KernelRegistry()
    loaded = _fake_backend_loader(registry, monkeypatch)

    monkeypatch.setenv(_MLP_UP_GEMM_GELU_ENV, "hopper")
    registry.get_op("mlp_up_gemm_gelu", device="cuda:0")
    assert loaded == [OpBackend.CUDA_MLP_UP_GEMM_GELU]
    assert registry._priority_map["cuda"]["mlp_up_gemm_gelu"] == [
        OpBackend.CUDA_MLP_UP_GEMM_GELU
    ]


def test_mlp_up_gemm_gelu_unknown_pin_is_rejected(monkeypatch):
    monkeypatch.setenv(_MLP_UP_GEMM_GELU_ENV, "tensor-core")

    # Construction no longer reads the switch; dispatch rejects an unknown value.
    registry = KernelRegistry()
    with pytest.raises(ValueError, match=_MLP_UP_GEMM_GELU_ENV):
        registry.get_op("mlp_up_gemm_gelu", device="cpu")


def test_mlp_up_gemm_gelu_pin_values_match_the_backend():
    """The registry's contract map and the CUDA backend's switch cannot drift."""

    from rl_engine.backends.cuda.gemm.mlp_up_gemm_gelu import _VALID_BACKENDS

    assert set(KernelRegistry._MLP_UP_GEMM_GELU_CONTRACT_BACKENDS) | {"auto"} == set(
        _VALID_BACKENDS
    )


if __name__ == "__main__":
    try:
        test_logger_enhancements()
        test_device_and_registry()
        test_executor_flow()
        print("\n All infrastructure tests passed!")
    except Exception as e:
        print(f"\n Test failed with error: {e}")
