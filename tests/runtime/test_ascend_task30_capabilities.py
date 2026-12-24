# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Issue #563 Task 30 (Ascend NPU): candidate registration, filtering, and execution audit."""

from __future__ import annotations

import importlib
import json
import sys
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


class TestRuntimeExecutionInspection:
    def _catalog(self, backend_id: str, factory: type[Any], expected_kernels=()):
        return SemanticOperatorCatalog([
            OperatorBackendDescriptor(
                semantic_op="test_op", backend_id=backend_id,
                supported_targets=frozenset({"rollout"}), supported_devices=frozenset({"npu"}),
                supported_dtypes=frozenset({"float32"}), supported_topologies={"*": "*"},
                determinism_or_alignment_properties={
                    "numerical_contract_id": "contract.test.v1",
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
            requirements={"rollout": OperatorRequirements(device="ascend", dtype="float32")},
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
        req = OperatorRequirements(device="npu", dtype="float32")

        # 1. Silent fallback reported via last_run.
        sess = self._catalog("test.ascend.fallback.v1", _SilentFallbackOp).session()
        res = sess.resolve(semantic_op="test_op", requested_backend="test.ascend.fallback.v1", target="rollout", requirements=req)  # noqa: E501
        with pytest.raises(OperatorExecutionError, match="fallback") as exc:
            sess.execute_verified(res, sess.instantiate(res), torch.tensor([1.0]))
        assert exc.value.inspection.fallback_detected is True

        # 2. Mismatched backend_id attribute.
        sess1 = self._catalog("test.ascend.mismatch.v1", _MismatchedBackendIdOp).session()
        res1 = sess1.resolve(semantic_op="test_op", requested_backend="test.ascend.mismatch.v1", target="rollout", requirements=req)  # noqa: E501
        with pytest.raises(OperatorExecutionError, match="backend_id"):
            sess1.execute_verified(res1, sess1.instantiate(res1), torch.tensor([1.0]))

        # 3. Unregistered / swapped instance.
        sess2 = self._catalog("test.ascend.clean.v1", _CleanFakeOp, ("ascend_clean_kernel",)).session()  # noqa: E501
        res2 = sess2.resolve(semantic_op="test_op", requested_backend="test.ascend.clean.v1", target="rollout", requirements=req)  # noqa: E501
        with pytest.raises(OperatorExecutionError, match="unverified instance"):
            sess2.execute_verified(res2, _CleanFakeOp(), torch.tensor([1.0]))

        # 4. Kernel name outside expected_kernels.
        sess3 = self._catalog("test.ascend.kernel.v1", _UnexpectedKernelOp, ("approved_kernel",)).session()  # noqa: E501
        res3 = sess3.resolve(semantic_op="test_op", requested_backend="test.ascend.kernel.v1", target="rollout", requirements=req)  # noqa: E501
        inst3 = sess3.instantiate(res3)
        with pytest.raises(OperatorExecutionError, match="expected_kernels"):
            sess3.execute_verified(res3, inst3, torch.tensor([1.0]))
        insp = inspect_operator_execution(res3, inst3)
        assert insp.passed is False and insp.observed_kernel == "mystery_unapproved_kernel"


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
    """Single-card Ascend 910B live verification of Task 30 capability bounds & parity."""

    @staticmethod
    def _run_with_peak_memory(fn, *args, **kwargs):
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        baseline = torch.npu.memory_allocated()
        result = fn(*args, **kwargs)
        torch.npu.synchronize()
        return result, max(0, torch.npu.max_memory_allocated() - baseline)

    @staticmethod
    def _resolve_live(
        session, op: str, bid: str, target: str, dtype: str, shape: tuple[int, ...],
        phase: str, *, topology: dict[str, Any] | None = None, requires_grad: bool = False,
    ):
        desc = kernel_registry.semantic.backend_descriptor(op, bid)
        assert desc is not None
        ws = desc.determinism_or_alignment_properties["workspace_bytes"]
        wl = WorkloadRequirements(
            shape, "contiguous", phase=phase, max_workspace_bytes=ws,
            requires_grad=requires_grad if requires_grad else None,
            direction=None if requires_grad else "forward",
        )
        res = session.resolve(
            semantic_op=op, requested_backend=bid, target=target,
            requirements=OperatorRequirements(
                device="npu:0", dtype=dtype, topology=topology or {}, workload=wl
            ),
        )
        return res, session.instantiate(res), ws

    def test_sampling_live_npu_resolution_workspace_and_parity(self):
        from rl_engine.backends.cpu.sampling import PyTorchDeterministicSamplingOp
        from rl_engine.ops.sampling import SamplingPolicy

        session = kernel_registry.semantic.session()
        res, op, ws = self._resolve_live(
            session, "sampling", "ascend.sampling.deterministic.v1",
            "rollout", "float32", (4, 256), "decode",
        )
        logits_c = torch.randn(4, 256, generator=torch.Generator().manual_seed(30))
        pol = SamplingPolicy(temperature=0.8, top_k=16, top_p=0.9)
        (out, insp), peak = self._run_with_peak_memory(
            session.execute_verified, res, op, logits_c.to("npu:0"), pol,
            method="sample_with_logprobs", seed=7,
        )
        assert insp.passed and not insp.fallback_detected and peak <= ws
        print(f"[LIVE_NPU_MEM] ascend.sampling.deterministic.v1 peak={peak} bound={ws}")
        ref = PyTorchDeterministicSamplingOp().sample_with_logprobs(logits_c, pol, seed=7)
        assert torch.equal(out.token_ids.cpu(), ref.token_ids)
        torch.testing.assert_close(
            out.token_logprobs.cpu(), ref.token_logprobs, atol=1e-5, rtol=1e-5
        )

    def test_chunked_grpo_live_npu_resolution_workspace_and_parity(self):
        from rl_engine.ops.loss.chunked_grpo import ChunkedGRPO

        session = kernel_registry.semantic.session()
        res, op, ws = self._resolve_live(
            session, "chunked_grpo", "rlkernel.ascend.chunked_grpo.v1",
            "training", "float32", (1, 16, 128), "train", requires_grad=True,
        )
        g = torch.Generator().manual_seed(31)
        logits = torch.randn(1, 16, 128, generator=g)
        ids = torch.randint(0, 128, (1, 16), generator=g)
        mask = torch.ones(1, 16, dtype=torch.bool)
        ref_lp, old_lp, adv = (
            torch.randn(1, 16, generator=g),
            torch.randn(1, 16, generator=g),
            torch.randn(1, generator=g),
        )
        # Use temperature=0.8 so AscendChunkedGRPO exercises its verified torch_npu path
        # (upstream PR #1325 merge 5cf274f2 dropped the Moments store in grpo_stats_ascend).
        (stats, insp), peak = self._run_with_peak_memory(
            session.execute_verified, res, op, logits.to("npu:0").requires_grad_(True),
            ids.to("npu:0"), old_lp.to("npu:0"), adv.to("npu:0"), mask.to("npu:0"),
            ref_logp=ref_lp.to("npu:0"), temperature=0.8,
        )
        stats.loss.backward()
        assert insp.passed and not insp.fallback_detected and peak <= ws
        print(f"[LIVE_NPU_MEM] rlkernel.ascend.chunked_grpo.v1 peak={peak} bound={ws}")
        ref_stats = ChunkedGRPO()(logits, ids, old_lp, adv, mask, ref_logp=ref_lp, temperature=0.8)
        torch.testing.assert_close(stats.loss.detach().cpu(), ref_stats.loss, atol=1e-4, rtol=1e-4)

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
            kernel_registry.semantic.session(),
            torch.device("npu:0"),
            torch.Generator().manual_seed(3030),
        )

        # 1. selected_logprob (FusedLogpAscendOp & BatchInvariantLogpAscendOp)
        for bid in ("rlkernel.ascend.fused_logp.v1", "rlkernel.ascend.batch_invariant_logp.v1"):
            res, op, ws = self._resolve_live(
                session, "selected_logprob", bid, "training", "bfloat16", (2, 16, 257),
                "train", topology=_TRAIN_UNSHARDED, requires_grad=True,
            )
            logits_c = torch.randn(2, 16, 257, generator=g, dtype=torch.bfloat16)
            ids_c = torch.randint(0, 257, (2, 16), generator=g)
            (out, insp), peak = self._run_with_peak_memory(
                session.execute_verified, res, op,
                logits_c.to(dev).requires_grad_(True), ids_c.to(dev),
            )
            out.sum().backward()
            assert insp.passed and not insp.fallback_detected and peak <= ws
            print(f"[LIVE_NPU_MEM] {bid} peak={peak} bound={ws}")
            ref = selected_logprobs_reference(logits_c.float(), ids_c)
            torch.testing.assert_close(out.detach().cpu().float(), ref, atol=2e-2, rtol=2e-2)

        # 2. linear_logprob (FusedLinearLogpAscendOp)
        res, op, ws = self._resolve_live(
            session, "linear_logprob", "rlkernel.ascend.fused_linear_logp.v1",
            "training", "bfloat16", (4, 1024), "train",
            topology={"tensor_parallel_size": 1}, requires_grad=True,
        )
        hid_c = torch.randn(4, 1024, generator=g, dtype=torch.bfloat16)
        w_c = torch.randn(256, 1024, generator=g, dtype=torch.bfloat16)
        tid_c = torch.randint(0, 256, (4,), generator=g)
        (out, insp), peak = self._run_with_peak_memory(
            session.execute_verified, res, op, hid_c.to(dev).requires_grad_(True),
            w_c.to(dev), tid_c.to(dev), method="apply", strict=True,
        )
        out.sum().backward()
        assert insp.passed and not insp.fallback_detected and peak <= ws
        print(f"[LIVE_NPU_MEM] rlkernel.ascend.fused_linear_logp.v1 peak={peak} bound={ws}")
        ref = NativeLinearLogpOp().apply(hid_c.float(), w_c.float(), tid_c)
        torch.testing.assert_close(out.detach().cpu().float(), ref, atol=5e-2, rtol=5e-2)

        # 3. det_gemm (BF16 tree & FP32 accum) compared against their matching contract goldens
        for bid, dt, tdt, ref_fn in (
            (
                "rlkernel.ascend.det_gemm.bf16_tree.v1",
                "bfloat16",
                torch.bfloat16,
                lambda a, b: DetGemmTreeReferenceOp()(a, b),
            ),
            (
                "rlkernel.ascend.det_gemm.fp32_accum.v1",
                "float32",
                torch.float32,
                lambda a, b: DetGemmRowwiseFP32ReferenceOp()(a, b, output_dtype=torch.float32),
            ),
        ):
            res, op, ws = self._resolve_live(
                session, "det_gemm", bid, "rollout", dt, (16, 256), "prefill",
            )
            a_c = torch.randn(16, 256, generator=g, dtype=tdt)
            b_c = torch.randn(256, 128, generator=g, dtype=tdt)
            (out, insp), peak = self._run_with_peak_memory(
                session.execute_verified, res, op, a_c.to(dev), b_c.to(dev),
            )
            assert insp.passed and not insp.fallback_detected and peak <= ws
            print(f"[LIVE_NPU_MEM] {bid} peak={peak} bound={ws}")
            torch.testing.assert_close(out.detach().cpu(), ref_fn(a_c, b_c), atol=1e-4, rtol=1e-4)

        # 4. embedding, lm_head, rmsnorm, rope, swiglu, silu, attention
        res, op, ws = self._resolve_live(
            session, "embedding", "rlkernel.ascend.embedding.v1",
            "rollout", "bfloat16", (1, 16, 128), "prefill",
        )
        eids_c = torch.randint(0, 64, (1, 16), generator=g)
        ew_c = torch.randn(64, 128, generator=g, dtype=torch.bfloat16)
        (out, insp), peak = self._run_with_peak_memory(
            session.execute_verified, res, op, eids_c.to(dev), ew_c.to(dev),
        )
        assert insp.passed and not insp.fallback_detected and peak <= ws
        print(f"[LIVE_NPU_MEM] rlkernel.ascend.embedding.v1 peak={peak} bound={ws}")
        assert torch.equal(out.detach().cpu(), F.embedding(eids_c, ew_c))

        res, op, ws = self._resolve_live(
            session, "lm_head", "rlkernel.ascend.lm_head.v1",
            "rollout", "bfloat16", (4, 1024), "prefill", topology=_ROLLOUT_TP1,
        )
        (out, insp), peak = self._run_with_peak_memory(
            session.execute_verified, res, op, hid_c.to(dev), w_c.to(dev),
        )
        assert insp.passed and not insp.fallback_detected and peak <= ws
        print(f"[LIVE_NPU_MEM] rlkernel.ascend.lm_head.v1 peak={peak} bound={ws}")
        torch.testing.assert_close(
            out.detach().cpu().float(), F.linear(hid_c.float(), w_c.float()), atol=5e-2, rtol=5e-2
        )

        res, op, ws = self._resolve_live(
            session, "rmsnorm", "rlkernel.ascend.rmsnorm.v1",
            "rollout", "bfloat16", (16, 1024), "prefill",
        )
        x_c = torch.randn(16, 1024, generator=g, dtype=torch.bfloat16)
        nw_c = torch.ones(1024, dtype=torch.bfloat16)
        (out, insp), peak = self._run_with_peak_memory(
            session.execute_verified, res, op, x_c.to(dev), nw_c.to(dev),
        )
        assert insp.passed and not insp.fallback_detected and peak <= ws
        print(f"[LIVE_NPU_MEM] rlkernel.ascend.rmsnorm.v1 peak={peak} bound={ws}")
        xf = x_c.float()
        ref = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
        torch.testing.assert_close(out.detach().cpu(), ref, atol=2e-2, rtol=2e-2)

        res, op, ws = self._resolve_live(
            session, "rope", "rlkernel.ascend.rope.v1",
            "rollout", "bfloat16", (1, 4, 16, 128), "prefill",
        )
        rx_c = torch.randn(1, 4, 16, 128, generator=g, dtype=torch.bfloat16)
        pos_c = torch.arange(16, dtype=torch.long).unsqueeze(0)
        (out, insp), peak = self._run_with_peak_memory(
            session.execute_verified, res, op, rx_c.to(dev), pos_c.to(dev),
        )
        assert insp.passed and not insp.fallback_detected and peak <= ws
        print(f"[LIVE_NPU_MEM] rlkernel.ascend.rope.v1 peak={peak} bound={ws}")
        ref = NativeRoPEOp()(rx_c.float(), pos_c).to(torch.bfloat16)
        torch.testing.assert_close(out.detach().cpu(), ref, atol=2e-2, rtol=2e-2)

        res, op, ws = self._resolve_live(
            session, "swiglu", "rlkernel.ascend.swiglu.v1",
            "rollout", "bfloat16", (16, 2048), "prefill",
        )
        gate_c = torch.randn(16, 2048, generator=g, dtype=torch.bfloat16)
        up_c = torch.randn(16, 2048, generator=g, dtype=torch.bfloat16)
        (out, insp), peak = self._run_with_peak_memory(
            session.execute_verified, res, op, gate_c.to(dev), up_c.to(dev),
        )
        assert insp.passed and not insp.fallback_detected and peak <= ws
        print(f"[LIVE_NPU_MEM] rlkernel.ascend.swiglu.v1 peak={peak} bound={ws}")
        ref = (F.silu(gate_c.float()) * up_c.float()).to(torch.bfloat16)
        torch.testing.assert_close(out.detach().cpu(), ref, atol=2e-2, rtol=2e-2)

        res, op, ws = self._resolve_live(
            session, "silu", "rlkernel.ascend.silu.v1",
            "rollout", "bfloat16", (16, 2048), "prefill",
        )
        (out, insp), peak = self._run_with_peak_memory(
            session.execute_verified, res, op, gate_c.to(dev),
        )
        assert insp.passed and not insp.fallback_detected and peak <= ws
        print(f"[LIVE_NPU_MEM] rlkernel.ascend.silu.v1 peak={peak} bound={ws}")
        torch.testing.assert_close(
            out.detach().cpu(), F.silu(gate_c.float()).to(torch.bfloat16), atol=2e-2, rtol=2e-2
        )

        res, op, ws = self._resolve_live(
            session, "attention", "rlkernel.ascend.deterministic_attention.v1",
            "rollout", "bfloat16", (1, 4, 16, 128), "prefill",
        )
        q_c = torch.randn(1, 4, 16, 128, generator=g, dtype=torch.bfloat16)
        k_c = torch.randn(1, 4, 16, 128, generator=g, dtype=torch.bfloat16)
        v_c = torch.randn(1, 4, 16, 128, generator=g, dtype=torch.bfloat16)
        (out, insp), peak = self._run_with_peak_memory(
            session.execute_verified, res, op, q_c.to(dev), k_c.to(dev), v_c.to(dev), causal=True,
        )
        assert insp.passed and not insp.fallback_detected and peak <= ws
        print(f"[LIVE_NPU_MEM] rlkernel.ascend.deterministic_attention.v1 peak={peak} bound={ws}")
        ref = F.scaled_dot_product_attention(
            q_c.float(), k_c.float(), v_c.float(), is_causal=True
        ).to(torch.bfloat16)
        torch.testing.assert_close(out.detach().cpu(), ref, atol=3e-2, rtol=3e-2)
        assert _C_npu is not None
