# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest

from rl_engine.ops.moe.expert_router import ExpertRouterOp
from rl_engine.runtime.registry import _default_semantic_descriptors
from rl_engine.runtime.semantic_registry import (
    OperatorRequirements,
    OperatorResolutionError,
    SemanticOperatorCatalog,
)


@pytest.mark.parametrize("target", ["training", "rollout"])
def test_single_cuda_router(target):
    session = SemanticOperatorCatalog(_default_semantic_descriptors()).session()

    def resolve(device="cuda", dtype="bfloat16", tp=1):
        return session.resolve(
            semantic_op="expert_router",
            requested_backend="rlkernel.cuda.expert_router.sigmoid_top4.v1",
            target=target,
            requirements=OperatorRequirements(
                device=device, dtype=dtype, topology={"tensor_parallel_size": tp}
            ),
        )

    resolution = resolve()
    assert isinstance(session.instantiate(resolution), ExpertRouterOp)
    assert resolution.trace.fallback_attempts == ()
    for request in ({"device": "rocm"}, {"dtype": "float32"}, {"tp": 2}):
        with pytest.raises(OperatorResolutionError):
            resolve(**request)
