# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Shared setup of the Kandinsky 6.0 Lite tests."""

import os

import pytest
import torch

from rl_engine.models.kandinsky.strict_cuda_profile import (
    DETERMINISTIC_CUBLAS_WORKSPACE_CONFIGS,
    strict_cuda_environment,
)


@pytest.fixture(scope="session", autouse=True)
def _discard_first_cos_and_sin():
    """With PyTorch 2.13 on the CPU, the first vector-math call of a process can be partly wrong.

    It was seen with several threads, for ``cos`` (off by 1.5e-4), ``sin``, ``exp``, ``sqrt`` and
    others, and only in some processes, so a test cannot prove that this call is needed. Processes
    that a test starts do not run this fixture.
    """
    x = torch.ones(1 << 20)
    x.cos(), x.sin()


@pytest.fixture
def strict_when_cuda(request):
    """The strict environment for each test whose parameter ``device`` is a CUDA device.

    Outside it, the gradients of the attention kernels can differ from run to run on CUDA. So any
    other test of the module fails if it allocates memory on the current CUDA device.
    """

    def allocations():
        return torch.cuda.memory_stats().get("allocation.all.allocated", 0)

    params = getattr(getattr(request.node, "callspec", None), "params", {})
    if torch.device(params.get("device", "cpu")).type == "cuda":
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in DETERMINISTIC_CUBLAS_WORKSPACE_CONFIGS:
            pytest.skip("set CUBLAS_WORKSPACE_CONFIG=:4096:8 before the run")
        with strict_cuda_environment():
            yield
        return
    before = allocations()
    yield
    if allocations() != before:
        pytest.fail(
            "this test used CUDA outside the strict environment: strict_when_cuda enters it only "
            "if the test has a parameter named device with a CUDA device",
            pytrace=False,
        )
