# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Issue #563 Task 30 (Ascend NPU): candidate registration, filtering, and execution audit."""

from __future__ import annotations

import importlib
import json
import sys
import threading
from dataclasses import replace
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from rl_engine.platforms.capabilities import (
    DeviceIdentity,
    PlatformCapabilities,
    SoftwareStackInfo,
    classify_ascend_soc,
    derive_capabilities,
)
from rl_engine.runtime.operators import OperatorBridge, OperatorOverride
from rl_engine.runtime.performance import ExecutionPhase, OperatorWorkloadKey
from rl_engine.runtime.registry import kernel_registry
from rl_engine.runtime.selector import (
    ExecutionDirection,
    OperatorSelectionError,
    OperatorSelector,
    SelectionCache,
    SelectionCacheKey,
    SelectionPolicy,
    ShapeBucketSpec,
)
from rl_engine.runtime.semantic_registry import (
    OperatorBackendDescriptor,
    OperatorExecutionError,
    OperatorFallbackPolicy,
    OperatorLifecycle,
    OperatorRequirements,
    OperatorResolutionError,
    OperatorResolutionPolicy,
    SemanticOperatorCatalog,
    WorkloadRequirements,
    evaluate_workload_decisions,
    inspect_operator_execution,
    normalize_device,
)


def _npu_available() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch, "npu") and torch.npu.is_available()


requires_npu = pytest.mark.skipif(
    not _npu_available(),
    reason="requires Huawei Ascend NPU with torch_npu installed",
)


def _make_ascend_caps(
    soc_name: str = "Ascend910B2C", *, cann_version: str = "8.0.RC3", native_npu: bool = True
) -> PlatformCapabilities:
    profile = classify_ascend_soc(soc_name)
    device = DeviceIdentity(
        device_kind="npu",
        raw_device_name=soc_name,
        soc_model=profile.soc_model,
        chip_family=profile.chip_family,
        architecture=profile.architecture,
        generation=profile.generation,
        is_known_soc=profile.is_known_soc,
        visible_device_count=1,
        total_memory_bytes=64 * (1024**3),
    )
    software = SoftwareStackInfo(
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        torch_version=torch.__version__,
        torch_npu_version="2.5.1",
        cann_version=cann_version,
        hccl_available=True,
        native_c_npu_available=native_npu,
    )
    return PlatformCapabilities(
        device=device, software=software, capabilities=derive_capabilities(device, software)
    )


_ROLLOUT_TP1 = {"world_size": 1, "tensor_parallel_size": 1, "context_parallel_size": 1}
_TRAIN_UNSHARDED = {"world_size": 1, "sharding": "unsharded"}

_ASCEND_DENSE_CASES: tuple[
    tuple[str, str, str, str, dict[str, Any], tuple[int, ...], str, str], ...
] = (
    ("selected_logprob", "rlkernel.ascend.fused_logp.v1", "rollout", "bfloat16", _ROLLOUT_TP1, (1, 2, 17), "prefill", "forward"),  # noqa: E501
    ("selected_logprob", "rlkernel.ascend.batch_invariant_logp.v1", "training", "float32", _TRAIN_UNSHARDED, (2, 16, 257), "train", "forward_backward"),  # noqa: E501
    ("linear_logprob", "rlkernel.ascend.fused_linear_logp.v1", "training", "bfloat16", {"tensor_parallel_size": 1}, (4, 1024), "train", "forward_backward"),  # noqa: E501
    ("det_gemm", "rlkernel.ascend.det_gemm.bf16_tree.v1", "training", "bfloat16", {}, (16, 256), "train", "forward_backward"),  # noqa: E501
    ("det_gemm", "rlkernel.ascend.det_gemm.fp32_accum.v1", "rollout", "float32", {}, (64, 2048), "decode", "forward"),  # noqa: E501
    ("sampling", "ascend.sampling.deterministic.v1", "rollout", "float32", {}, (4, 256), "decode", "forward"),  # noqa: E501
    ("chunked_grpo", "rlkernel.ascend.chunked_grpo.v1", "training", "bfloat16", {}, (1, 16, 128), "train", "forward_backward"),  # noqa: E501
    ("embedding", "rlkernel.ascend.embedding.v1", "training", "bfloat16", {}, (1, 16, 128), "train", "forward_backward"),  # noqa: E501
    ("lm_head", "rlkernel.ascend.lm_head.v1", "rollout", "bfloat16", _ROLLOUT_TP1, (4, 1024), "prefill", "forward"),  # noqa: E501
    ("rmsnorm", "rlkernel.ascend.rmsnorm.v1", "training", "bfloat16", {}, (16, 1024), "train", "forward_backward"),  # noqa: E501
    ("rope", "rlkernel.ascend.rope.v1", "rollout", "bfloat16", {}, (1, 4, 16, 128), "prefill", "forward"),  # noqa: E501
    ("swiglu", "rlkernel.ascend.swiglu.v1", "training", "bfloat16", {}, (16, 2048), "train", "forward_backward"),  # noqa: E501
    ("silu", "rlkernel.ascend.silu.v1", "rollout", "float16", {}, (16, 2048), "decode", "forward"),  # noqa: E501
    ("attention", "rlkernel.ascend.deterministic_attention.v1", "training", "bfloat16", {}, (1, 4, 16, 128), "train", "forward_backward"),  # noqa: E501
)


class TestBackwardCompatibilityAndAliases:
    def test_unconstrained_serialization_is_unchanged(self):
        payload = OperatorRequirements(device="cpu", dtype="float32").to_dict()
        assert "workload" not in payload and "platform_capabilities" not in payload
        wl_dict = WorkloadRequirements((1, 2, 17), "contiguous", max_workspace_bytes=4096).to_dict()
        assert set(wl_dict) == {
            "shape", "layout", "expert_token_counts",
            "speculative_draft_len", "max_workspace_bytes",
        }

    @pytest.mark.parametrize(
        "raw", ["npu", "NPU", "ascend", "Ascend", "npu:0", "ascend:3", "torch.device('npu:1')"]
    )
    def test_npu_and_ascend_aliases_normalize_consistently(self, raw):
        assert normalize_device(raw) == "npu"
        req = OperatorRequirements(device=raw, dtype="bf16")
        assert req.device == "npu" and req.dtype == "bfloat16"

    def test_workload_phase_and_direction_validation(self):
        wl_grad = WorkloadRequirements((16, 256), "contiguous", phase="TRAIN", requires_grad=True)
        assert wl_grad.phase == "train" and wl_grad.effective_direction == "forward_backward"
        assert wl_grad.to_dict()["phase"] == "train" and wl_grad.to_dict()["requires_grad"] is True
        assert "direction" not in wl_grad.to_dict()
        assert WorkloadRequirements((16, 256), "contiguous", requires_grad=False).effective_direction == "forward"  # noqa: E501

        for kwargs, pattern in (
            ({"phase": "eval"}, "unsupported phase"),
            ({"direction": "both"}, "unsupported direction"),
            ({"requires_grad": 1}, "requires_grad must be a boolean"),
            ({"direction": "forward", "requires_grad": True}, "conflicts with direction='forward'"),
            (
                {"direction": "forward_backward", "requires_grad": False},
                "conflicts with direction='forward_backward'",
            ),
        ):
            with pytest.raises(ValueError, match=pattern):
                WorkloadRequirements((16, 256), "contiguous", **kwargs)


class TestAscendDenseRegistrationAndFiltering:
    @pytest.mark.parametrize(
        ("semantic_op", "backend_id", "target", "dtype", "topology", "shape", "phase", "direction"),
        _ASCEND_DENSE_CASES,
    )
    def test_all_registered_ascend_dense_ops_resolve_and_import(
        self, semantic_op, backend_id, target, dtype, topology, shape, phase, direction
    ):
        desc = kernel_registry.semantic.backend_descriptor(semantic_op, backend_id)
        assert desc is not None
        props = desc.determinism_or_alignment_properties
        assert isinstance(props["numerical_contract_id"], str) and props["numerical_contract_id"]
        assert isinstance(props["workspace_bytes"], int) and props["workspace_bytes"] > 0
        assert props["strict_observable"] is True
        assert desc.fallback_policy is OperatorFallbackPolicy.ERROR
        assert props["implementation_kind"] in {
            "ascend_c", "reference", "hybrid_torch_npu_and_ascend_c",
        }
        mod_name, attr_name = desc.implementation_reference.rsplit(".", 1)
        assert hasattr(importlib.import_module(mod_name), attr_name)

        caps = _make_ascend_caps("Ascend910B2C", native_npu=True)
        req = OperatorRequirements(
            device="ascend:0",
            dtype=dtype,
            topology=topology,
            alignment_properties={"numerical_contract_id": props["numerical_contract_id"]},
            workload=WorkloadRequirements(
                shape=shape, layout="contiguous", phase=phase, direction=direction,
                max_workspace_bytes=props["workspace_bytes"],
            ),
            platform_capabilities=caps,
        )
        res = kernel_registry.semantic.session().resolve(
            semantic_op=semantic_op, requested_backend=backend_id, target=target, requirements=req
        )
        assert res.trace.status == "resolved" and res.trace.concrete_backend == backend_id
        assert res.trace.fallback_attempts == ()
        serialized = json.loads(json.dumps(req.to_dict()))
        assert serialized["device"] == "npu"
        assert serialized["platform_capabilities"] == caps.fingerprint()

    def test_exclusion_reasons_cover_every_dimension(self):
        session = kernel_registry.semantic.session()
        desc = kernel_registry.semantic.backend_descriptor(
            "sampling", "ascend.sampling.deterministic.v1"
        )
        assert desc is not None
        ws = desc.determinism_or_alignment_properties["workspace_bytes"]

        cases = (
            ("rollout", WorkloadRequirements((4, 256), "contiguous", phase="decode", requires_grad=True), "direction"),  # noqa: E501
            ("training", WorkloadRequirements((4, 256), "contiguous", phase="train", direction="forward"), "phase"),  # noqa: E501
            ("rollout", WorkloadRequirements((99, 99), "contiguous", phase="decode"), "shape"),
            ("rollout", WorkloadRequirements((4, 256), "strided", phase="decode"), "layout"),
            ("rollout", WorkloadRequirements((4, 256), "contiguous", phase="decode", max_workspace_bytes=ws - 1), "workspace_bytes"),  # noqa: E501
            ("rollout", WorkloadRequirements((4, 256), "contiguous", expert_token_counts=(2, 2)), "expert_token_counts"),  # noqa: E501
            ("rollout", WorkloadRequirements((4, 256), "contiguous", speculative_draft_len=4), "speculative_draft_len"),  # noqa: E501
        )
        for target, wl, expected_cap in cases:
            with pytest.raises(OperatorResolutionError) as exc:
                session.resolve(
                    semantic_op="sampling",
                    requested_backend="ascend.sampling.deterministic.v1",
                    target=target,
                    requirements=OperatorRequirements(device="npu", dtype="float32", workload=wl),
                )
            assert any(
                d.capability == expected_cap and not d.passed
                for d in exc.value.trace.capability_decisions
            )

        bare = replace(
            desc,
            backend_id="ascend.no_contract",
            determinism_or_alignment_properties={
                "validated_workloads": desc.determinism_or_alignment_properties["validated_workloads"],  # noqa: E501
                "strict_observable": True,
            },
        )
        with pytest.raises(OperatorResolutionError) as contract_exc:
            SemanticOperatorCatalog([bare]).session().resolve(
                semantic_op="sampling",
                requested_backend="ascend.no_contract",
                target="rollout",
                requirements=OperatorRequirements(
                    device="npu", dtype="float32",
                    workload=WorkloadRequirements((4, 256), "contiguous"),
                ),
            )
        assert any(
            d.capability == "numerical_contract_id" and not d.passed
            for d in contract_exc.value.trace.capability_decisions
        )

    def test_platform_capabilities_filter_ascend_socs_and_native_ext(self):
        session = kernel_registry.semantic.session()
        gemm_wl = WorkloadRequirements((16, 256), "contiguous", phase="train", requires_grad=True)

        # 910B without _C_npu excludes Ascend C GEMM, keeps pure-PyTorch/torch_npu sampling.
        caps_no_ext = _make_ascend_caps("Ascend910B2C", native_npu=False)
        rep_gemm = session.filter_candidates(
            semantic_op="det_gemm", target="training",
            requirements=OperatorRequirements(
                device="npu", dtype="bfloat16", workload=gemm_wl, platform_capabilities=caps_no_ext
            ),
        )
        assert rep_gemm.qualified == () and len(rep_gemm.excluded) == 2
        assert all("native_npu_ops" in "; ".join(ev.reasons) for ev in rep_gemm.excluded)

        rep_samp = session.filter_candidates(
            semantic_op="sampling", target="rollout",
            requirements=OperatorRequirements(
                device="npu", dtype="bfloat16",
                workload=WorkloadRequirements((4, 256), "contiguous", phase="decode", direction="forward"),  # noqa: E501
                platform_capabilities=caps_no_ext,
            ),
        )
        assert "ascend.sampling.deterministic.v1" in {
            r.descriptor.backend_id for r in rep_samp.qualified
        }

        # Unknown SoC fails closed on every candidate.
        with pytest.raises(OperatorResolutionError) as unk_exc:
            session.resolve_best(
                semantic_op="det_gemm", target="training",
                requirements=OperatorRequirements(
                    device="npu", dtype="bfloat16", workload=gemm_wl,
                    platform_capabilities=_make_ascend_caps("AscendFutureMystery999"),
                ),
            )
        assert unk_exc.value.trace.status == "unsupported"
        assert len(unk_exc.value.trace.capability_decisions) == 2

        # Ascend 910A lacks BF16 and is outside allowed_chip_families.
        rep_910a = session.filter_candidates(
            semantic_op="det_gemm", target="training",
            requirements=OperatorRequirements(
                device="npu", dtype="bfloat16", workload=gemm_wl,
                platform_capabilities=_make_ascend_caps("Ascend910A"),
            ),
        )
        assert rep_910a.qualified == ()
        assert any("bf16" in "; ".join(ev.reasons) for ev in rep_910a.excluded)

    def test_strict_resolve_best_forbids_unvalidated_fallback_and_reports_all_exclusions(self):
        session = kernel_registry.semantic.session(OperatorResolutionPolicy(strict=True))
        with pytest.raises(OperatorResolutionError) as exc:
            session.resolve_best(
                semantic_op="selected_logprob", target="rollout",
                requirements=OperatorRequirements(
                    device="npu", dtype="bfloat16", topology=_ROLLOUT_TP1,
                    workload=WorkloadRequirements((9, 9, 9), "contiguous", phase="prefill"),
                ),
            )
        msg = str(exc.value)
        assert "rlkernel.ascend.fused_logp.v1" in msg and "native" in msg
        assert ("fallback_policy" in msg or "strict_observability" in msg)
        assert exc.value.trace.concrete_backend is None

        report = session.filter_candidates(
            semantic_op="selected_logprob", target="rollout",
            requirements=OperatorRequirements(
                device="ascend", dtype="bfloat16", topology=_ROLLOUT_TP1,
                workload=WorkloadRequirements((1, 2, 17), "contiguous", phase="prefill"),
            ),
        )
        assert {r.descriptor.backend_id for r in report.qualified} == {
            "rlkernel.ascend.fused_logp.v1",
            "rlkernel.ascend.batch_invariant_logp.v1",
        }
        excluded_ids = {e.backend_id for e in report.excluded}
        assert {"native", "rlkernel.reference_logp"}.issubset(excluded_ids)


class _FakeOpBase:
    backend_id = ""
    _run_record: dict[str, Any] = {}

    def __init__(self) -> None:
        self.last_run: dict[str, Any] = {}

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self.last_run = dict(self._run_record)
        return x * 2


class _CleanFakeOp(_FakeOpBase):
    backend_id = "test.ascend.clean.v1"
    _run_record = {"forward_kernel": "ascend_clean_kernel", "fallback": False}


class _SilentFallbackOp(_FakeOpBase):
    backend_id = "test.ascend.fallback.v1"
    _run_record = {
        "forward_kernel": "native_fallback",
        "fallback": True,
        "fallback_reason": "silent cpu fallback",
    }


class _MismatchedBackendIdOp(_FakeOpBase):
    backend_id = "some.other.backend.v9"


class _UnexpectedKernelOp(_FakeOpBase):
    backend_id = "test.ascend.kernel.v1"
    _run_record = {"forward_kernel": "mystery_unapproved_kernel"}


class _SilentNoTelemetryOp(_FakeOpBase):
    backend_id = "test.ascend.notel.v1"

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x * 2


class _FallbackThenRaiseOp(_FakeOpBase):
    backend_id = "test.ascend.fbraise.v1"

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self.last_run = {
            "forward_kernel": "native_fallback",
            "fallback": True,
            "fallback_reason": "triggered before crash",
        }
        raise RuntimeError("boom after fallback")


class _RaiseBeforeTelemetryOp(_FakeOpBase):
    backend_id = "test.ascend.raise_before.v1"

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("before telemetry")


class _BadOutputShapeOp(_FakeOpBase):
    backend_id = "test.ascend.badshape.v1"

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self.last_run = {"forward_kernel": "approved_kernel", "fallback": False}
        return torch.zeros(1, dtype=x.dtype, device=x.device)


class _BadOutputDtypeOp(_FakeOpBase):
    backend_id = "test.ascend.baddtype.v1"

    def __init__(self, out_dtype: torch.dtype = torch.int64) -> None:
        super().__init__()
        self._out_dtype = out_dtype

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self.last_run = {"forward_kernel": "approved_kernel", "fallback": False}
        return x.to(self._out_dtype)


class _MixedContainerOutputOp(_FakeOpBase):
    backend_id = "test.ascend.mixedout.v1"

    def __init__(self, as_dict: bool = False) -> None:
        super().__init__()
        self._as_dict = as_dict

    def __call__(self, x: torch.Tensor) -> Any:
        self.last_run = {"forward_kernel": "approved_kernel", "fallback": False}
        if self._as_dict:
            return {"ok": x, "bad": x.to(torch.int64)}
        return (x, x.to(torch.int64))


class _StructuredSamplingReturnOp(_FakeOpBase):
    backend_id = "test.ascend.structsamp.v1"

    def __init__(self, output_factory: Any) -> None:
        super().__init__()
        self._output_factory = output_factory

    def __call__(self, x: torch.Tensor) -> Any:
        self.last_run = {"forward_kernel": "approved_kernel", "fallback": False}
        return self._output_factory(x)


class _UninstrumentedOp:
    backend_id = "test.ascend.uninst.v1"

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x * 2


class _ConcurrentProbeOp(_FakeOpBase):
    backend_id = "test.ascend.concurrent.v1"

    def __init__(self, entered: threading.Event, release: threading.Event) -> None:
        super().__init__()
        self._entered = entered
        self._release = release

    def __call__(self, x: torch.Tensor, *, trigger_fallback: bool = False) -> torch.Tensor:
        if trigger_fallback:
            self.last_run = {"forward_kernel": "native_fallback", "fallback": True}
            self._entered.set()
            self._release.wait(timeout=2.0)
            return x
        self.last_run = {"forward_kernel": "ascend_clean_kernel", "fallback": False}
        return x * 2


class TestRuntimeExecutionInspection:
    def _catalog(
        self,
        backend_id: str,
        factory: Any,
        expected_kernels=(),
        *,
        device: str = "cpu",
        execution_audit: str = "per_call_telemetry",
    ):
        return SemanticOperatorCatalog([
            OperatorBackendDescriptor(
                semantic_op="test_op", backend_id=backend_id,
                supported_targets=frozenset({"rollout"}), supported_devices=frozenset({device}),
                supported_dtypes=frozenset({"float32"}), supported_topologies={"*": "*"},
                determinism_or_alignment_properties={
                    "numerical_contract_id": "contract.test.v1",
                    "execution_audit": execution_audit,
                    "expected_kernels": expected_kernels,
                    "strict_observable": True,
                },
                lifecycle=OperatorLifecycle.REQUEST,
                implementation_class_or_factory=factory,
                fallback_policy=OperatorFallbackPolicy.ERROR,
                version_or_build_fingerprint="v1",
            )
        ])

    def test_execute_verified_succeeds_for_clean_backend_and_bridge(self):
        bridge = OperatorBridge(
            self._catalog("test.ascend.clean.v1", _CleanFakeOp, ("ascend_clean_kernel",))
        )
        resolved = bridge.resolve_override(
            OperatorOverride.for_target(
                semantic_op="test_op", backend_id="test.ascend.clean.v1", target="rollout"
            ),
            requirements={"rollout": OperatorRequirements(device="cpu", dtype="float32")},
            strict=True,
        )
        inst = bridge.instantiate(resolved, target="rollout")
        out, insp = bridge.execute_verified(
            resolved, target="rollout", instance=inst, args=(torch.tensor([1.0, 2.0]),)
        )
        assert torch.equal(out, torch.tensor([2.0, 4.0]))
        assert insp.passed is True and insp.fallback_detected is False
        assert insp.observed_kernel == "ascend_clean_kernel" and insp.deviation_reasons == ()

    def test_execute_verified_fails_closed_on_fallback_mismatch_and_kernel_drift(self):
        req = OperatorRequirements(device="cpu", dtype="float32")

        # 1. Silent fallback reported via last_run.
        sess = self._catalog("test.ascend.fallback.v1", _SilentFallbackOp).session()
        res = sess.resolve(
            semantic_op="test_op", requested_backend="test.ascend.fallback.v1",
            target="rollout", requirements=req,
        )
        with pytest.raises(OperatorExecutionError, match="fallback") as exc:
            sess.execute_verified(res, sess.instantiate(res), torch.tensor([1.0]))
        assert exc.value.inspection.fallback_detected is True

        # 2. Mismatched backend_id attribute.
        sess1 = self._catalog(
            "test.ascend.mismatch.v1", _MismatchedBackendIdOp, execution_audit="fail_closed_native"
        ).session()
        res1 = sess1.resolve(
            semantic_op="test_op", requested_backend="test.ascend.mismatch.v1",
            target="rollout", requirements=req,
        )
        with pytest.raises(OperatorExecutionError, match="backend_id"):
            sess1.execute_verified(res1, sess1.instantiate(res1), torch.tensor([1.0]))

        # 3. Unregistered / swapped instance.
        sess2 = self._catalog(
            "test.ascend.clean.v1", _CleanFakeOp, ("ascend_clean_kernel",)
        ).session()
        res2 = sess2.resolve(
            semantic_op="test_op", requested_backend="test.ascend.clean.v1",
            target="rollout", requirements=req,
        )
        with pytest.raises(OperatorExecutionError, match="unverified instance"):
            sess2.execute_verified(res2, _CleanFakeOp(), torch.tensor([1.0]))

        # 4. Kernel name outside expected_kernels.
        sess3 = self._catalog(
            "test.ascend.kernel.v1", _UnexpectedKernelOp, ("approved_kernel",)
        ).session()
        res3 = sess3.resolve(
            semantic_op="test_op", requested_backend="test.ascend.kernel.v1",
            target="rollout", requirements=req,
        )
        inst3 = sess3.instantiate(res3)
        with pytest.raises(OperatorExecutionError, match="expected_kernels"):
            sess3.execute_verified(res3, inst3, torch.tensor([1.0]))
        insp = inspect_operator_execution(res3, inst3)
        assert insp.passed is False and insp.observed_kernel == "mystery_unapproved_kernel"

    def test_codex_r1_regressions_all_five_adversarial_probes(self):
        # Probe (a): batch_invariant_logp rejects FP16 and accepts BF16/FP32.
        sess_cat = kernel_registry.semantic.session()
        with pytest.raises(OperatorResolutionError) as fp16_exc:
            sess_cat.resolve(
                semantic_op="selected_logprob",
                requested_backend="rlkernel.ascend.batch_invariant_logp.v1",
                target="training",
                requirements=OperatorRequirements(
                    device="npu", dtype="float16", topology=_TRAIN_UNSHARDED,
                    workload=WorkloadRequirements(
                        (2, 16, 257), "contiguous", phase="train", direction="forward_backward"
                    ),
                ),
            )
        assert any(
            d.capability == "dtype" and not d.passed
            for d in fp16_exc.value.trace.capability_decisions
        )

        # Probe (b): strict NPU RMSNorm resolution fails closed on CPU input tensors
        # even if instance was constructed via object.__new__ + session record.
        from rl_engine.backends.ascend.norm.rmsnorm import RMSNormAscendOp
        from rl_engine.runtime.semantic_registry import _InstanceRecord

        rms_res = sess_cat.resolve(
            semantic_op="rmsnorm",
            requested_backend="rlkernel.ascend.rmsnorm.v1",
            target="rollout",
            requirements=OperatorRequirements(
                device="npu", dtype="bfloat16",
                workload=WorkloadRequirements((16, 1024), "contiguous", phase="prefill"),
            ),
        )
        rms_inst = object.__new__(RMSNormAscendOp)
        sess_cat._records[id(rms_inst)] = _InstanceRecord(
            rms_inst, rms_res.descriptor.descriptor_fingerprint, "rollout", RMSNormAscendOp, {}
        )
        with pytest.raises(OperatorExecutionError, match="device 'cpu' != resolved device 'npu'"):
            sess_cat.execute_verified(
                rms_res, rms_inst,
                torch.randn(16, 1024, dtype=torch.bfloat16),
                torch.ones(1024, dtype=torch.bfloat16),
            )

        # Probe (c): foreign bound method attached to instance is rejected before execution.
        class _Foreign:
            called = False

            def evil(self, x: torch.Tensor) -> torch.Tensor:
                self.called = True
                return -x

        req_cpu = OperatorRequirements(device="cpu", dtype="float32")
        sess_c = self._catalog(
            "test.ascend.clean.v1", _CleanFakeOp, ("ascend_clean_kernel",)
        ).session()
        res_c = sess_c.resolve(
            semantic_op="test_op", requested_backend="test.ascend.clean.v1",
            target="rollout", requirements=req_cpu,
        )
        inst_c = sess_c.instantiate(res_c)
        # Seed approved stale telemetry and attach foreign bound method.
        sess_c.execute_verified(res_c, inst_c, torch.tensor([1.0]))
        foreign = _Foreign()
        inst_c.evil = foreign.evil
        with pytest.raises(OperatorExecutionError, match="foreign|shadowed|not defined"):
            sess_c.execute_verified(res_c, inst_c, torch.tensor([2.0]), method="evil")
        assert foreign.called is False

        # Probe (d): concurrent fallback + clean calls on one shared instance serialize cleanly
        # so the fallback call always fails closed and never leaks into the clean call.
        entered, release = threading.Event(), threading.Event()
        sess_conc = self._catalog(
            "test.ascend.concurrent.v1",
            lambda: _ConcurrentProbeOp(entered, release),
            ("ascend_clean_kernel",),
        ).session()
        res_conc = sess_conc.resolve(
            semantic_op="test_op", requested_backend="test.ascend.concurrent.v1",
            target="rollout", requirements=req_cpu,
        )
        inst_conc = sess_conc.instantiate(res_conc)
        results: dict[str, Any] = {}

        def _run_fb():
            try:
                sess_conc.execute_verified(
                    res_conc, inst_conc, torch.tensor([1.0]), trigger_fallback=True
                )
                results["fb"] = "unexpected_pass"
            except OperatorExecutionError as err:
                results["fb"] = err

        def _run_clean():
            assert entered.wait(timeout=2.0)
            release.set()
            results["clean"] = sess_conc.execute_verified(
                res_conc, inst_conc, torch.tensor([1.0]), trigger_fallback=False
            )

        t1 = threading.Thread(target=_run_fb)
        t2 = threading.Thread(target=_run_clean)
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        assert isinstance(results.get("fb"), OperatorExecutionError)
        assert results["fb"].inspection.fallback_detected is True
        assert results["clean"][1].passed is True

        # Probe (e): exception raised after fallback telemetry still surfaces
        # OperatorExecutionError chained from the original exception.
        sess_e = self._catalog("test.ascend.fbraise.v1", _FallbackThenRaiseOp).session()
        res_e = sess_e.resolve(
            semantic_op="test_op", requested_backend="test.ascend.fbraise.v1",
            target="rollout", requirements=req_cpu,
        )
        with pytest.raises(OperatorExecutionError, match="boom after fallback") as exc_e:
            sess_e.execute_verified(res_e, sess_e.instantiate(res_e), torch.tensor([1.0]))
        assert exc_e.value.inspection.fallback_detected is True
        assert isinstance(exc_e.value.__cause__, RuntimeError)

        # Probe (f): missing fresh per-invocation telemetry fails closed.
        sess_f = self._catalog(
            "test.ascend.notel.v1", _SilentNoTelemetryOp, ("approved_kernel",)
        ).session()
        res_f = sess_f.resolve(
            semantic_op="test_op", requested_backend="test.ascend.notel.v1",
            target="rollout", requirements=req_cpu,
        )
        inst_f = sess_f.instantiate(res_f)
        inst_f.last_run = {"forward_kernel": "approved_kernel", "fallback": False}
        with pytest.raises(OperatorExecutionError, match="missing fresh per-invocation telemetry"):
            sess_f.execute_verified(res_f, inst_f, torch.tensor([1.0]))

    def test_codex_r2_regressions_all_seven_findings(self):
        # P1-1: Non-allowlisted class method (DetGemmAscendOp.capability_metadata) rejected
        # before invocation, and uninstrumented strict descriptor fails closed without telemetry.
        from rl_engine.backends.ascend.gemm.det_gemm import DetGemmAscendOp
        from rl_engine.backends.ascend.norm.rmsnorm import RMSNormAscendOp
        from rl_engine.runtime.semantic_registry import _InstanceRecord

        sess_cat = kernel_registry.semantic.session()
        gemm_res = sess_cat.resolve(
            semantic_op="det_gemm",
            requested_backend="rlkernel.ascend.det_gemm.bf16_tree.v1",
            target="rollout",
            requirements=OperatorRequirements(
                device="npu", dtype="bfloat16",
                workload=WorkloadRequirements((16, 256), "contiguous", phase="prefill"),
            ),
        )
        gemm_inst = object.__new__(DetGemmAscendOp)
        sess_cat._records[id(gemm_inst)] = _InstanceRecord(
            gemm_inst, gemm_res.descriptor.descriptor_fingerprint, "rollout", DetGemmAscendOp, {}
        )
        with pytest.raises(OperatorExecutionError, match="allowed_methods"):
            sess_cat.execute_verified(gemm_res, gemm_inst, method="capability_metadata")

        uninst_desc = OperatorBackendDescriptor(
            semantic_op="test_op", backend_id="test.ascend.uninst.v1",
            supported_targets=frozenset({"rollout"}), supported_devices=frozenset({"cpu"}),
            supported_dtypes=frozenset({"float32"}), supported_topologies={"*": "*"},
            determinism_or_alignment_properties={
                "numerical_contract_id": "contract.test.v1",
                "strict_observable": True,
            },
            lifecycle=OperatorLifecycle.REQUEST,
            implementation_class_or_factory=_UninstrumentedOp,
            fallback_policy=OperatorFallbackPolicy.ERROR,
            version_or_build_fingerprint="v1",
        )
        sess_u = SemanticOperatorCatalog([uninst_desc]).session()
        res_u = sess_u.resolve(
            semantic_op="test_op", requested_backend="test.ascend.uninst.v1",
            target="rollout", requirements=OperatorRequirements(device="cpu", dtype="float32"),
        )
        with pytest.raises(OperatorExecutionError, match="missing fresh per-invocation telemetry"):
            sess_u.execute_verified(res_u, sess_u.instantiate(res_u), torch.ones(2, 3))

        # P1-2: Enforce declared workload input shape AND output shape/provenance.
        shape_desc = OperatorBackendDescriptor(
            semantic_op="test_op", backend_id="test.ascend.badshape.v1",
            supported_targets=frozenset({"rollout"}), supported_devices=frozenset({"cpu"}),
            supported_dtypes=frozenset({"float32"}), supported_topologies={"*": "*"},
            determinism_or_alignment_properties={
                "numerical_contract_id": "contract.test.v1",
                "validated_workloads": {
                    "cpu": {"shapes": ((2, 3),), "layouts": ("contiguous",)}
                },
                "expected_kernels": ("approved_kernel",),
                "strict_observable": True,
            },
            lifecycle=OperatorLifecycle.REQUEST,
            implementation_class_or_factory=_BadOutputShapeOp,
            fallback_policy=OperatorFallbackPolicy.ERROR,
            version_or_build_fingerprint="v1",
        )
        sess_s = SemanticOperatorCatalog([shape_desc]).session()
        res_s = sess_s.resolve(
            semantic_op="test_op", requested_backend="test.ascend.badshape.v1",
            target="rollout",
            requirements=OperatorRequirements(
                device="cpu", dtype="float32",
                workload=WorkloadRequirements((2, 3), "contiguous"),
            ),
        )
        inst_s = sess_s.instantiate(res_s)
        with pytest.raises(OperatorExecutionError, match="output shape"):
            sess_s.execute_verified(res_s, inst_s, torch.zeros(2, 3))
        with pytest.raises(OperatorExecutionError, match="declared workload shape"):
            sess_s.execute_verified(res_s, inst_s, torch.zeros(2, 4))

        # P2-1: Whitespace/uppercase phases & directions normalize cleanly in _workload_domains.
        ws_desc = replace(
            shape_desc,
            backend_id="test.ascend.ws_norm.v1",
            determinism_or_alignment_properties={
                "numerical_contract_id": "contract.test.v1",
                "validated_workloads": {
                    "cpu": {
                        "phases": (" DECODE ",),
                        "directions": (" FORWARD ",),
                        "shapes": ((2, 3),),
                        "layouts": ("contiguous",),
                    }
                },
                "strict_observable": True,
            },
        )
        res_ws = SemanticOperatorCatalog([ws_desc]).session().resolve(
            semantic_op="test_op", requested_backend="test.ascend.ws_norm.v1",
            target="rollout",
            requirements=OperatorRequirements(
                device="cpu", dtype="float32",
                workload=WorkloadRequirements(
                    (2, 3), "contiguous", phase="decode", direction="forward"
                ),
            ),
        )
        assert res_ws.trace.status == "resolved"

        # P2-2: Reconcile SelectionCacheKey.direction with requirements.workload.direction.
        wl = OperatorWorkloadKey(
            semantic_op="det_gemm", phase=ExecutionPhase.TRAIN, device_type="npu",
            device_model="Ascend910B2C", software_version="CANN-8.0.RC3", dtype="bfloat16",
            layout="contiguous", shape=(16, 256),
            numerical_contract_id="contract.det_gemm.bf16_tree.strict.v1",
        )
        pol = SelectionPolicy(phase=ExecutionPhase.TRAIN)
        req_fwd = OperatorRequirements(
            device="npu", dtype="bfloat16",
            workload=WorkloadRequirements(
                (16, 256), "contiguous", phase="train", direction="forward"
            ),
        )
        with pytest.raises(ValueError, match="conflicts with requirements.workload direction"):
            SelectionCacheKey.from_workload(
                wl, bucket_id="b1", implementation_fingerprint="fp1", policy=pol,
                direction=ExecutionDirection.BACKWARD, requirements=req_fwd,
            )
        with pytest.raises(ValueError, match="conflicts with requirements.workload direction"):
            OperatorSelector(kernel_registry.semantic).select(
                workload=wl, requirements=req_fwd, policy=pol, direction=ExecutionDirection.BACKWARD
            )

        # P2-3: RMSNormAscendOp.last_run is visible across threads (worker -> main thread).
        rms = object.__new__(RMSNormAscendOp)
        t = threading.Thread(
            target=lambda: rms._record_run(kernel="rmsnorm_ascend", fallback=False)
        )
        t.start()
        t.join(timeout=2.0)
        assert rms.last_run == {"forward_kernel": "rmsnorm_ascend", "fallback": False}

        # P2-4: Strict exception raised BEFORE telemetry attaches OperatorExecutionInspection.
        sess_ex = self._catalog("test.ascend.raise_before.v1", _RaiseBeforeTelemetryOp).session()
        res_ex = sess_ex.resolve(
            semantic_op="test_op", requested_backend="test.ascend.raise_before.v1",
            target="rollout", requirements=OperatorRequirements(device="cpu", dtype="float32"),
        )
        with pytest.raises(OperatorExecutionError, match="before telemetry") as exc_ex:
            sess_ex.execute_verified(res_ex, sess_ex.instantiate(res_ex), torch.ones(2, 3))
        assert isinstance(exc_ex.value.__cause__, RuntimeError)
        assert exc_ex.value.inspection.passed is False
        assert exc_ex.value.inspection.fallback_detected is False

        # P2-5: Legacy rlkernel.reference_logp descriptor fingerprint is preserved bit-identically.
        ref_logp = kernel_registry.semantic.backend_descriptor(
            "selected_logprob", "rlkernel.reference_logp"
        )
        assert ref_logp is not None
        assert (
            ref_logp.descriptor_fingerprint
            == "f3d6dc4068c34c512939627fa7698b8d35091efbfeeb6862b5931af50ba8dc72"
        )

    def test_codex_r3_strict_output_dtype_rejects_non_floating_outputs(self):
        req_fp32 = OperatorRequirements(
            device="cpu", dtype="float32",
            workload=WorkloadRequirements((2, 3), "contiguous"),
        )
        x = torch.ones(2, 3, dtype=torch.float32)

        def _make_desc(bid: str, factory: Any, extra_props: dict[str, Any] | None = None):
            return OperatorBackendDescriptor(
                semantic_op="test_op", backend_id=bid,
                supported_targets=frozenset({"rollout"}), supported_devices=frozenset({"cpu"}),
                supported_dtypes=frozenset({"float32"}), supported_topologies={"*": "*"},
                determinism_or_alignment_properties={
                    "numerical_contract_id": "contract.test.v1",
                    "validated_workloads": {
                        "cpu": {"shapes": ((2, 3),), "layouts": ("contiguous",)}
                    },
                    "expected_kernels": ("approved_kernel",),
                    "strict_observable": True,
                    **(extra_props or {}),
                },
                lifecycle=OperatorLifecycle.REQUEST,
                implementation_class_or_factory=factory,
                fallback_policy=OperatorFallbackPolicy.ERROR,
                version_or_build_fingerprint="v1",
            )

        # 1. same_as_input float32 contract returning int64 fails closed.
        d1 = _make_desc("test.ascend.baddtype.v1", lambda: _BadOutputDtypeOp(torch.int64))
        s1 = SemanticOperatorCatalog([d1]).session()
        r1 = s1.resolve(
            semantic_op="test_op", requested_backend="test.ascend.baddtype.v1",
            target="rollout", requirements=req_fp32,
        )
        i1 = s1.instantiate(r1)
        with pytest.raises(OperatorExecutionError, match="dtype 'int64' not in expected") as e1:
            s1.execute_verified(r1, i1, x)
        assert e1.value.inspection.passed is False
        insp1 = inspect_operator_execution(r1, i1, output=x.to(torch.int64), args=(x,))
        assert insp1.passed is False and any("int64" in r for r in insp1.deviation_reasons)

        # 2. Explicit output_dtypes=("float32",) returning int32 or bool fails closed.
        for bad_dt, name in ((torch.int32, "int32"), (torch.bool, "bool")):
            d2 = _make_desc(
                "test.ascend.baddtype.v1",
                lambda dt=bad_dt: _BadOutputDtypeOp(dt),
                {"output_dtypes": ("float32",)},
            )
            s2 = SemanticOperatorCatalog([d2]).session()
            r2 = s2.resolve(
                semantic_op="test_op", requested_backend="test.ascend.baddtype.v1",
                target="rollout", requirements=req_fp32,
            )
            with pytest.raises(OperatorExecutionError, match=f"dtype '{name}' not in expected"):
                s2.execute_verified(r2, s2.instantiate(r2), x)

        # 3. Mixed tuple/dict output (valid_fp32, bad_int64) under float-only contract fails closed.
        for as_dict in (False, True):
            d3 = _make_desc(
                "test.ascend.mixedout.v1",
                lambda flag=as_dict: _MixedContainerOutputOp(as_dict=flag),
                {"output_dtypes": ("float32",)},
            )
            s3 = SemanticOperatorCatalog([d3]).session()
            r3 = s3.resolve(
                semantic_op="test_op", requested_backend="test.ascend.mixedout.v1",
                target="rollout", requirements=req_fp32,
            )
            with pytest.raises(OperatorExecutionError, match="dtype 'int64' not in expected"):
                s3.execute_verified(r3, s3.instantiate(r3), x)

        # 4. Positive: matching float32 output AND explicitly declared int64 output both pass.
        d_ok_f = _make_desc("test.ascend.baddtype.v1", lambda: _BadOutputDtypeOp(torch.float32))
        s_ok_f = SemanticOperatorCatalog([d_ok_f]).session()
        r_ok_f = s_ok_f.resolve(
            semantic_op="test_op", requested_backend="test.ascend.baddtype.v1",
            target="rollout", requirements=req_fp32,
        )
        out_f, insp_f = s_ok_f.execute_verified(r_ok_f, s_ok_f.instantiate(r_ok_f), x)
        assert out_f.dtype == torch.float32 and insp_f.passed is True

        d_ok_i = _make_desc(
            "test.ascend.baddtype.v1",
            lambda: _BadOutputDtypeOp(torch.int64),
            {"output_dtypes": ("int64",)},
        )
        s_ok_i = SemanticOperatorCatalog([d_ok_i]).session()
        r_ok_i = s_ok_i.resolve(
            semantic_op="test_op", requested_backend="test.ascend.baddtype.v1",
            target="rollout", requirements=req_fp32,
        )
        out_i, insp_i = s_ok_i.execute_verified(r_ok_i, s_ok_i.instantiate(r_ok_i), x)
        assert out_i.dtype == torch.int64 and insp_i.passed is True

    def test_codex_r4_structured_sampling_completeness_and_accessor_exceptions(self):
        from types import SimpleNamespace

        req_samp = OperatorRequirements(
            device="cpu", dtype="float32",
            workload=WorkloadRequirements((2, 4), "contiguous"),
        )
        logits = torch.randn(2, 4, dtype=torch.float32)

        def _valid_fields(x: torch.Tensor) -> dict[str, Any]:
            b, v = x.shape
            return {
                "token_ids": torch.zeros(b, dtype=torch.int64),
                "token_logprobs": torch.zeros(b, dtype=torch.float32),
                "log_probs": torch.zeros(b, v, dtype=torch.float32),
                "probs": torch.full((b, v), 1.0 / v, dtype=torch.float32),
                "keep_mask": torch.ones(b, v, dtype=torch.bool),
            }

        def _run_with_output(factory: Any):
            desc = OperatorBackendDescriptor(
                semantic_op="sampling", backend_id="test.ascend.structsamp.v1",
                supported_targets=frozenset({"rollout"}), supported_devices=frozenset({"cpu"}),
                supported_dtypes=frozenset({"float32"}), supported_topologies={"*": "*"},
                determinism_or_alignment_properties={
                    "numerical_contract_id": "contract.sampling.test.v1",
                    "validated_workloads": {
                        "cpu": {"shapes": ((2, 4),), "layouts": ("contiguous",)}
                    },
                    "expected_kernels": ("approved_kernel",),
                    "output_contract": "structured_sampling",
                    "strict_observable": True,
                },
                lifecycle=OperatorLifecycle.REQUEST,
                implementation_class_or_factory=lambda: _StructuredSamplingReturnOp(factory),
                fallback_policy=OperatorFallbackPolicy.ERROR,
                version_or_build_fingerprint="v1",
            )
            sess = SemanticOperatorCatalog([desc]).session()
            res = sess.resolve(
                semantic_op="sampling", requested_backend="test.ascend.structsamp.v1",
                target="rollout", requirements=req_samp,
            )
            inst = sess.instantiate(res)
            return sess, res, inst

        # Positive: all 5 required SamplingOutput fields present and valid -> passes.
        s_ok, r_ok, i_ok = _run_with_output(lambda x: SimpleNamespace(**_valid_fields(x)))
        _, insp_ok = s_ok.execute_verified(r_ok, i_ok, logits)
        assert insp_ok.passed is True

        # P1-1a: Object exposing only token_ids fails closed and names all 4 missing fields.
        s_part, r_part, i_part = _run_with_output(
            lambda x: SimpleNamespace(token_ids=torch.zeros(x.shape[0], dtype=torch.int64))
        )
        with pytest.raises(OperatorExecutionError) as exc_part:
            s_part.execute_verified(r_part, i_part, logits)
        joined = "; ".join(exc_part.value.inspection.deviation_reasons)
        for missing in ("token_logprobs", "log_probs", "probs", "keep_mask"):
            assert missing in joined

        # P1-1b: Each of the 5 required fields missing (hasattr=False) OR None fails closed.
        required = ("token_ids", "token_logprobs", "log_probs", "probs", "keep_mask")
        for field_name in required:
            def _missing_factory(x, omit=field_name):
                data = _valid_fields(x)
                del data[omit]
                return SimpleNamespace(**data)

            s_m, r_m, i_m = _run_with_output(_missing_factory)
            with pytest.raises(OperatorExecutionError, match=field_name) as exc_m:
                s_m.execute_verified(r_m, i_m, logits)
            assert exc_m.value.inspection.passed is False

            def _none_factory(x, null_field=field_name):
                data = _valid_fields(x)
                data[null_field] = None
                return SimpleNamespace(**data)

            s_n, r_n, i_n = _run_with_output(_none_factory)
            with pytest.raises(OperatorExecutionError, match=field_name) as exc_n:
                s_n.execute_verified(r_n, i_n, logits)
            assert exc_n.value.inspection.passed is False

        # P2-1: Property accessor raising RuntimeError is captured as a failed inspection
        # (never escaping as raw RuntimeError).
        class _BoomSamplingOutput:
            def __init__(self, x: torch.Tensor) -> None:
                self._base = _valid_fields(x)

            @property
            def token_ids(self) -> torch.Tensor:
                raise RuntimeError("field accessor boom")

            def __getattr__(self, name: str) -> Any:
                if name in self._base:
                    return self._base[name]
                raise AttributeError(name)

        s_boom, r_boom, i_boom = _run_with_output(_BoomSamplingOutput)
        insp_direct = inspect_operator_execution(
            r_boom, i_boom, output=_BoomSamplingOutput(logits), args=(logits,)
        )
        assert insp_direct.passed is False
        assert any(
            "token_ids" in r and "RuntimeError" in r and "field accessor boom" in r
            for r in insp_direct.deviation_reasons
        )
        with pytest.raises(OperatorExecutionError, match="field accessor boom") as exc_boom:
            s_boom.execute_verified(r_boom, i_boom, logits)
        assert exc_boom.value.inspection.passed is False
        assert any("token_ids" in r for r in exc_boom.value.inspection.deviation_reasons)


class TestSelectorAndCacheIntegration:
    @staticmethod
    def _wl(
        op: str, phase: ExecutionPhase, dtype: str, shape: tuple[int, ...], contract: str,
        *, device: str = "npu", topology: dict[str, Any] | None = None,
    ) -> OperatorWorkloadKey:
        return OperatorWorkloadKey(
            semantic_op=op, phase=phase, device_type=device, device_model="Ascend910B2C",
            software_version="CANN-8.0.RC3", dtype=dtype, layout="contiguous", shape=shape,
            numerical_contract_id=contract, topology=topology or {},
        )

    def test_zero_drift_between_registry_and_selector_policy_and_cache(self):
        caps = _make_ascend_caps("Ascend910B2C", native_npu=True)
        wl = self._wl(
            "det_gemm", ExecutionPhase.TRAIN, "bfloat16", (16, 256),
            "contract.det_gemm.bf16_tree.strict.v1", device="ascend", topology={"world_size": 1},
        )
        reqs = OperatorRequirements(
            device="npu:0", dtype="bf16", topology={"world_size": 1},
            workload=WorkloadRequirements(
                (16, 256), "contiguous", phase="train", direction="forward_backward"
            ),
            platform_capabilities=caps,
        )
        policy = SelectionPolicy(phase=ExecutionPhase.TRAIN, max_workspace_bytes=64 * 1024 * 1024)
        selector = OperatorSelector(kernel_registry.semantic)
        desc = kernel_registry.semantic.backend_descriptor(
            "det_gemm", "rlkernel.ascend.det_gemm.bf16_tree.v1"
        )
        assert desc is not None
        assert all(
            d.passed
            for d in evaluate_workload_decisions(
                device=wl.device_type, descriptor=desc, shape=wl.shape, layout=wl.layout,
                phase=wl.phase.value, direction="forward_backward",
                expected_contract_id=wl.numerical_contract_id,
            )
        )
        bucket = ShapeBucketSpec(
            bucket_id="gemm_16x256", shape=(16, 256), validated=True,
            operator="det_gemm", phase=ExecutionPhase.TRAIN, dtype="bfloat16", layout="contiguous",
        )
        cache = SelectionCache(validated_buckets=(bucket,))
        key = SelectionCacheKey.from_workload(
            wl, bucket_id="gemm_16x256", implementation_fingerprint="DetGemmAscendOp-bf16-tree-v1",
            policy=policy, direction=ExecutionDirection.FORWARD, capabilities=caps,
            requirements=reqs, selector=selector, validated_buckets=(bucket,),
        )
        miss = cache.get_or_select(
            key, selector, workload=wl, requirements=reqs, policy=policy, capabilities=caps
        )
        assert not miss.hit
        assert miss.decision.selected_backend_id == "rlkernel.ascend.det_gemm.bf16_tree.v1"
        assert any(
            r.backend_id == "rlkernel.ascend.det_gemm.fp32_accum.v1"
            for r in miss.decision.rejected_candidates
        )
        hit = cache.get_or_select(
            key, selector, workload=wl, requirements=reqs, policy=policy, capabilities=caps
        )
        assert hit.hit and hit.decision.selected_backend_id == miss.decision.selected_backend_id

    def test_selector_reconciles_conflicting_requirements_workload(self):
        wl = self._wl(
            "det_gemm", ExecutionPhase.TRAIN, "bfloat16", (16, 256),
            "contract.det_gemm.bf16_tree.strict.v1",
        )
        selector = OperatorSelector(kernel_registry.semantic)
        policy = SelectionPolicy(phase=ExecutionPhase.TRAIN, max_workspace_bytes=64 * 1024 * 1024)
        with pytest.raises(ValueError, match="requirements.workload must agree"):
            selector.select(
                workload=wl, policy=policy,
                requirements=OperatorRequirements(
                    device="npu", dtype="bfloat16",
                    workload=WorkloadRequirements((64, 2048), "contiguous", phase="train"),
                ),
            )
        with pytest.raises(ValueError, match="max_workspace_bytes must match"):
            selector.select(
                workload=wl, policy=policy,
                requirements=OperatorRequirements(
                    device="npu", dtype="bfloat16",
                    workload=WorkloadRequirements(
                        (16, 256), "contiguous", phase="train", max_workspace_bytes=1024
                    ),
                ),
            )
        sampling_wl = self._wl(
            "sampling", ExecutionPhase.DECODE, "float32", (4, 256),
            "contract.sampling.fp32_stable_sort.strict.v1",
        )
        with pytest.raises(OperatorSelectionError) as exc:
            selector.select(
                workload=sampling_wl, policy=SelectionPolicy(phase=ExecutionPhase.DECODE),
                requirements=OperatorRequirements(
                    device="npu", dtype="float32",
                    workload=WorkloadRequirements(
                        (4, 256), "contiguous", phase="decode", requires_grad=True
                    ),
                ),
            )
        assert all(r.stage == "direction" for r in exc.value.rejected_candidates)


@requires_npu
class TestAscendTask30LiveNPU:
    """Single-card Ascend 910B2C 1-to-1 verification of every declared NPU workload tuple."""

    _TORCH_DTYPE = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }

    @staticmethod
    def _run_with_peak_memory(fn, *args, **kwargs):
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        baseline = torch.npu.memory_allocated()
        result = fn(*args, **kwargs)
        torch.npu.synchronize()
        return result, max(0, torch.npu.max_memory_allocated() - baseline)

    @staticmethod
    def _declared_matrix(semantic_op: str, backend_id: str):
        desc = kernel_registry.semantic.backend_descriptor(semantic_op, backend_id)
        assert desc is not None
        props = desc.determinism_or_alignment_properties
        dom = props["validated_workloads"]["npu"]
        ws = props["workspace_bytes"]
        return desc, ws, tuple(sorted(desc.supported_dtypes)), dom["shapes"], dom["directions"]

    @staticmethod
    def _resolve_live(
        session, op: str, bid: str, dtype: str, shape: tuple[int, ...], direction: str,
        *, topology: dict[str, Any] | None = None,
    ):
        desc = kernel_registry.semantic.backend_descriptor(op, bid)
        assert desc is not None
        ws = desc.determinism_or_alignment_properties["workspace_bytes"]
        is_bwd = direction == "forward_backward"
        target = "training" if is_bwd or "training" in desc.supported_targets and "rollout" not in desc.supported_targets else "rollout"  # noqa: E501
        phase = "train" if target == "training" else "prefill"
        if phase not in desc.determinism_or_alignment_properties["validated_workloads"]["npu"]["phases"]:  # noqa: E501
            phase = desc.determinism_or_alignment_properties["validated_workloads"]["npu"]["phases"][0]  # noqa: E501
        topo = topology
        if topo is None and op in {"selected_logprob", "lm_head"}:
            topo = _TRAIN_UNSHARDED if target == "training" else _ROLLOUT_TP1
        elif topo is None and op == "linear_logprob":
            topo = {"tensor_parallel_size": 1}
        wl = WorkloadRequirements(
            shape, "contiguous", phase=phase, direction=direction, max_workspace_bytes=ws
        )
        res = session.resolve(
            semantic_op=op, requested_backend=bid, target=target,
            requirements=OperatorRequirements(
                device="npu:0", dtype=dtype, topology=topo or {}, workload=wl
            ),
        )
        return res, session.instantiate(res), ws

    def _run_matrix_case(
        self, session, op_name: str, bid: str, dtype: str, shape: tuple[int, ...],
        direction: str, runner,
    ) -> None:
        res, op, ws = self._resolve_live(session, op_name, bid, dtype, shape, direction)
        need_bwd = direction == "forward_backward"
        tdt = self._TORCH_DTYPE[dtype]
        (insp, grad_tensors), peak = self._run_with_peak_memory(
            runner, res, op, shape, tdt, need_bwd
        )
        assert insp.passed and not insp.fallback_detected and peak <= ws
        if need_bwd:
            assert grad_tensors and all(
                t.grad is not None and torch.isfinite(t.grad).all() for t in grad_tensors
            )
        print(
            f"[LIVE_NPU_MEM] {bid} shape={shape} dtype={dtype} dir={direction} "
            f"peak={peak} bound={ws}"
        )

    def _run_declared_matrix(self, session, op_name: str, bid: str, runner) -> int:
        _, _, dtypes, shapes, dirs = self._declared_matrix(op_name, bid)
        count = 0
        for dt in dtypes:
            for shape in shapes:
                for direction in dirs:
                    self._run_matrix_case(session, op_name, bid, dt, shape, direction, runner)
                    count += 1
        assert count == len(dtypes) * len(shapes) * len(dirs)
        return count

    def test_sampling_live_npu_resolution_workspace_and_parity(self):
        from rl_engine.backends.cpu.sampling import PyTorchDeterministicSamplingOp
        from rl_engine.ops.sampling import SamplingPolicy

        session, dev, g = (
            kernel_registry.semantic.session(), torch.device("npu:0"),
            torch.Generator().manual_seed(30),
        )
        pol = SamplingPolicy(temperature=0.8, top_k=16, top_p=0.9)

        def _run(res, op, shp, tdt, _bwd):
            logits_c = torch.randn(*shp, generator=g, dtype=tdt)
            out, insp = session.execute_verified(
                res, op, logits_c.to(dev), pol, method="sample_with_logprobs", seed=7,
            )
            ref = PyTorchDeterministicSamplingOp().sample_with_logprobs(logits_c, pol, seed=7)
            assert torch.equal(out.token_ids.cpu(), ref.token_ids)
            torch.testing.assert_close(
                out.token_logprobs.cpu(), ref.token_logprobs, atol=1e-4, rtol=1e-4
            )
            return insp, ()

        self._run_declared_matrix(session, "sampling", "ascend.sampling.deterministic.v1", _run)

    def test_chunked_grpo_live_npu_resolution_workspace_and_parity(self):
        from rl_engine.ops.loss.chunked_grpo import ChunkedGRPO

        session, dev, g = (
            kernel_registry.semantic.session(), torch.device("npu:0"),
            torch.Generator().manual_seed(31),
        )

        def _run(res, op, shp, tdt, need_bwd):
            b, s, v = shp
            logits = torch.randn(b, s, v, generator=g, dtype=tdt)
            ids = torch.randint(0, v, (b, s), generator=g)
            mask = torch.ones(b, s, dtype=torch.bool)
            ref_lp = torch.randn(b, s, generator=g, dtype=torch.float32)
            old_lp = torch.randn(b, s, generator=g, dtype=torch.float32)
            adv = torch.randn(b, generator=g, dtype=torch.float32)
            x_n = logits.to(dev).requires_grad_(need_bwd)
            # temperature=0.8 exercises verified torch_npu path
            # (PR #1325 merge 5cf274f2 dropped Moments store in grpo_stats_ascend).
            stats, insp = session.execute_verified(
                res, op, x_n, ids.to(dev), old_lp.to(dev), adv.to(dev),
                mask.to(dev), ref_logp=ref_lp.to(dev), temperature=0.8,
            )
            if need_bwd:
                stats.loss.backward()
            ref_s = ChunkedGRPO()(
                logits.float(), ids, old_lp, adv, mask, ref_logp=ref_lp, temperature=0.8,
            )
            tol = 1e-4 if tdt == torch.float32 else 2e-2
            torch.testing.assert_close(
                stats.loss.detach().cpu().float(), ref_s.loss, atol=tol, rtol=tol
            )
            return insp, (x_n,)

        self._run_declared_matrix(session, "chunked_grpo", "rlkernel.ascend.chunked_grpo.v1", _run)

    def test_native_ascend_dense_ops_live_npu_resolution_workspace_and_parity(self):
        try:
            from rl_engine import _C_npu
        except ImportError:
            pytest.skip("rl_engine._C_npu native Ascend extension is not built on this host")

        from rl_engine.reference.definitions import selected_logprobs_reference
        from rl_engine.reference.gemm.det_gemm import (
            DetGemmRowwiseFP32ReferenceOp,
            DetGemmTreeReferenceOp,
        )
        from rl_engine.reference.logprob.linear_logp import NativeLinearLogpOp
        from rl_engine.reference.rope.rope import NativeRoPEOp

        session, dev, g = (
            kernel_registry.semantic.session(), torch.device("npu:0"),
            torch.Generator().manual_seed(3030),
        )
        tol = lambda tdt, base=2e-2: 1e-3 if tdt == torch.float32 else base  # noqa: E731

        def _logp(res, op, shp, tdt, bwd):
            x, ids = torch.randn(*shp, generator=g, dtype=tdt), torch.randint(0, shp[-1], shp[:-1], generator=g)  # noqa: E501
            xn = x.to(dev).requires_grad_(bwd)
            out, insp = session.execute_verified(res, op, xn, ids.to(dev))
            if bwd:
                out.sum().backward()
            t = tol(tdt)
            torch.testing.assert_close(
                out.detach().cpu().float(), selected_logprobs_reference(x.float(), ids),
                atol=t, rtol=t,
            )
            return insp, (xn,)

        def _lin_logp(res, op, shp, tdt, bwd):
            n, h = shp
            hc, wc = torch.randn(n, h, generator=g, dtype=tdt), torch.randn(256, h, generator=g, dtype=tdt)  # noqa: E501
            tc = torch.randint(0, 256, (n,), generator=g)
            hn, wn = hc.to(dev).requires_grad_(bwd), wc.to(dev).requires_grad_(bwd)
            out, insp = session.execute_verified(
                res, op, hn, wn, tc.to(dev), method="apply", strict=True
            )
            if bwd:
                out.sum().backward()
            t = tol(tdt, 5e-2)
            torch.testing.assert_close(
                out.detach().cpu().float(), NativeLinearLogpOp().apply(hc.float(), wc.float(), tc),
                atol=t, rtol=t,
            )
            return insp, (hn, wn)

        def _gemm(is_tree: bool):
            def _fn(res, op, shp, tdt, bwd):
                ac = torch.randn(*shp, generator=g, dtype=tdt)
                bc = torch.randn(shp[1], 128, generator=g, dtype=tdt)
                an, bn = ac.to(dev).requires_grad_(bwd), bc.to(dev).requires_grad_(bwd)
                out, insp = session.execute_verified(res, op, an, bn)
                if bwd:
                    out.sum().backward()
                ref = (
                    DetGemmTreeReferenceOp()(ac, bc) if is_tree
                    else DetGemmRowwiseFP32ReferenceOp()(ac, bc, output_dtype=torch.float32)
                )
                torch.testing.assert_close(out.detach().cpu(), ref, atol=1e-3, rtol=1e-3)
                return insp, (an, bn)
            return _fn

        def _embed(res, op, shp, tdt, bwd):
            eids, ew = torch.randint(0, 64, shp[:2], generator=g), torch.randn(64, shp[2], generator=g, dtype=tdt)  # noqa: E501
            wn = ew.to(dev).requires_grad_(bwd)
            out, insp = session.execute_verified(res, op, eids.to(dev), wn)
            if bwd:
                out.sum().backward()
            assert torch.equal(out.detach().cpu(), F.embedding(eids, ew))
            return insp, (wn,)

        def _lm_head(res, op, shp, tdt, bwd):
            n, h = shp
            hc, wc = torch.randn(n, h, generator=g, dtype=tdt), torch.randn(256, h, generator=g, dtype=tdt)  # noqa: E501
            hn, wn = hc.to(dev).requires_grad_(bwd), wc.to(dev).requires_grad_(bwd)
            out, insp = session.execute_verified(res, op, hn, wn)
            if bwd:
                out.sum().backward()
            t = tol(tdt, 5e-2)
            torch.testing.assert_close(
                out.detach().cpu().float(), F.linear(hc.float(), wc.float()), atol=t, rtol=t
            )
            return insp, (hn, wn)

        def _rmsnorm(res, op, shp, tdt, bwd):
            xc, wc = torch.randn(*shp, generator=g, dtype=tdt), torch.ones(shp[-1], dtype=tdt)
            xn, wn = xc.to(dev).requires_grad_(bwd), wc.to(dev).requires_grad_(bwd)
            out, insp = session.execute_verified(res, op, xn, wn)
            if bwd:
                out.sum().backward()
            xf = xc.float()
            ref = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(tdt)
            t = tol(tdt)
            torch.testing.assert_close(out.detach().cpu(), ref, atol=t, rtol=t)
            return insp, (xn, wn)

        def _rope(res, op, shp, tdt, bwd):
            xc = torch.randn(*shp, generator=g, dtype=tdt)
            pos = torch.arange(shp[2], dtype=torch.long).unsqueeze(0).expand(shp[0], shp[2])
            xn = xc.to(dev).requires_grad_(bwd)
            out, insp = session.execute_verified(res, op, xn, pos.to(dev))
            if bwd:
                out.sum().backward()
            t = tol(tdt)
            torch.testing.assert_close(
                out.detach().cpu(), NativeRoPEOp()(xc.float(), pos).to(tdt), atol=t, rtol=t
            )
            return insp, (xn,)

        def _swiglu(res, op, shp, tdt, bwd):
            gc, uc = torch.randn(*shp, generator=g, dtype=tdt), torch.randn(*shp, generator=g, dtype=tdt)  # noqa: E501
            gn, un = gc.to(dev).requires_grad_(bwd), uc.to(dev).requires_grad_(bwd)
            out, insp = session.execute_verified(res, op, gn, un)
            if bwd:
                out.sum().backward()
            t = tol(tdt)
            torch.testing.assert_close(
                out.detach().cpu(), (F.silu(gc.float()) * uc.float()).to(tdt), atol=t, rtol=t
            )
            return insp, (gn, un)

        def _silu(res, op, shp, tdt, bwd):
            xc = torch.randn(*shp, generator=g, dtype=tdt)
            xn = xc.to(dev).requires_grad_(bwd)
            out, insp = session.execute_verified(res, op, xn)
            if bwd:
                out.sum().backward()
            t = tol(tdt)
            torch.testing.assert_close(
                out.detach().cpu(), F.silu(xc.float()).to(tdt), atol=t, rtol=t
            )
            return insp, (xn,)

        def _attn(res, op, shp, tdt, bwd):
            qc, kc, vc = (torch.randn(*shp, generator=g, dtype=tdt) for _ in range(3))
            qn, kn, vn = (t.to(dev).requires_grad_(bwd) for t in (qc, kc, vc))
            out, insp = session.execute_verified(res, op, qn, kn, vn, causal=True)
            if bwd:
                out.sum().backward()
            ref = F.scaled_dot_product_attention(
                qc.float(), kc.float(), vc.float(), is_causal=True
            ).to(tdt)
            torch.testing.assert_close(out.detach().cpu(), ref, atol=3e-2, rtol=3e-2)
            return insp, (qn, kn, vn)

        for op_name, bid, runner in (
            ("selected_logprob", "rlkernel.ascend.fused_logp.v1", _logp),
            ("selected_logprob", "rlkernel.ascend.batch_invariant_logp.v1", _logp),
            ("linear_logprob", "rlkernel.ascend.fused_linear_logp.v1", _lin_logp),
            ("det_gemm", "rlkernel.ascend.det_gemm.bf16_tree.v1", _gemm(True)),
            ("det_gemm", "rlkernel.ascend.det_gemm.fp32_accum.v1", _gemm(False)),
            ("embedding", "rlkernel.ascend.embedding.v1", _embed),
            ("lm_head", "rlkernel.ascend.lm_head.v1", _lm_head),
            ("rmsnorm", "rlkernel.ascend.rmsnorm.v1", _rmsnorm),
            ("rope", "rlkernel.ascend.rope.v1", _rope),
            ("swiglu", "rlkernel.ascend.swiglu.v1", _swiglu),
            ("silu", "rlkernel.ascend.silu.v1", _silu),
            ("attention", "rlkernel.ascend.deterministic_attention.v1", _attn),
        ):
            self._run_declared_matrix(session, op_name, bid, runner)
        assert _C_npu is not None
