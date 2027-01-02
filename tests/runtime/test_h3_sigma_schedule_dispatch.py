# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Registry and semantic-entry tests for ``h3_sigma_schedule`` (RFC #420).

Covers the public selection paths on any machine: legacy ``get_op`` serving
the PyTorch reference on every platform, semantic descriptor registration, and
session resolve / instantiate / provenance.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.runtime.registry import KernelRegistry, OpBackend, kernel_registry
from rl_engine.runtime.semantic_registry import OperatorRequirements, OperatorResolutionError

_REFERENCE_PATH = "rl_engine.reference.minimax_h3.sigma_schedule.NativeH3SigmaScheduleOp"


def test_get_op_cpu_selects_reference_and_builds_pinned_grid():
    op = kernel_registry.get_op("sigma_schedule_h3", device="cpu")
    assert f"{type(op).__module__}.{type(op).__name__}" == _REFERENCE_PATH

    schedule = op(4, shift=3.0, device="cpu")
    assert [f"{v:08x}" for v in schedule.sigmas.view(torch.int32).tolist()] == [
        "3f800000",
        "3f5b6db6",
        "3f199999",
        "00000000",
    ]
    assert schedule.num_model_evals == 3


@pytest.mark.parametrize("hip", [None, "6.2"])
def test_get_op_cuda_serves_reference_on_cuda_and_hip_builds(monkeypatch, hip):
    # On a HIP build ``device="cuda"`` resolves to the rocm platform.
    monkeypatch.setattr(torch.version, "hip", hip)
    registry = KernelRegistry()

    op = registry.get_op("sigma_schedule_h3", device="cuda")

    assert f"{type(op).__module__}.{type(op).__name__}" == _REFERENCE_PATH


def test_reference_is_the_only_candidate_on_every_platform():
    registry = KernelRegistry()

    for platform in ("cuda", "rocm", "musa", "cpu", "npu"):
        candidates = registry._priority_map[platform]["sigma_schedule_h3"]
        assert candidates == [OpBackend.PYTORCH_H3_SIGMA_SCHEDULE], platform


def test_semantic_descriptor_declared_truthfully():
    (reference,) = kernel_registry.semantic.backend_descriptors("sigma_schedule_h3")
    assert reference.backend_id == "rlkernel.h3_sigma_schedule.reference"
    assert reference.supported_devices == frozenset({"cpu", "cuda", "rocm"})
    assert reference.supported_dtypes == frozenset({"float32"})
    assert reference.implementation_reference == _REFERENCE_PATH


def test_semantic_reference_path_resolves_instantiates_and_reports_provenance():
    session = kernel_registry.semantic.session()
    resolution = session.resolve(
        semantic_op="sigma_schedule_h3",
        requested_backend="rlkernel.h3_sigma_schedule.reference",
        target="rollout",
        requirements=OperatorRequirements(device="cpu", dtype="float32"),
    )
    assert resolution.trace.status == "resolved"
    assert resolution.trace.concrete_backend == "rlkernel.h3_sigma_schedule.reference"
    assert resolution.trace.implementation_reference == _REFERENCE_PATH

    instance = session.instantiate(resolution)
    assert type(instance).__name__ == "NativeH3SigmaScheduleOp"
    assert instance(4, shift=3.0, device="cpu").num_model_evals == 3

    provenance = session.instance_provenance(resolution, instance)
    assert provenance.semantic_op == "sigma_schedule_h3"
    assert provenance.backend_id == "rlkernel.h3_sigma_schedule.reference"
    assert provenance.concrete_implementation == _REFERENCE_PATH
    assert provenance.factory_reference == _REFERENCE_PATH


def test_semantic_unknown_backend_is_rejected():
    session = kernel_registry.semantic.session()
    with pytest.raises(OperatorResolutionError):
        session.resolve(
            semantic_op="sigma_schedule_h3",
            requested_backend="rlkernel.h3_sigma_schedule.does-not-exist",
            target="rollout",
            requirements=OperatorRequirements(device="cpu", dtype="float32"),
        )
