# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Qualifying run of the SANA-Video 2.5 strict CUDA profile on its GPU (RFC #1177 row 07).

Runs only in a process that can enter the profile: an H100 NVL with the pinned
environment, e.g.

    CUBLAS_WORKSPACE_CONFIG=:4096:8 CUBLASLT_WORKSPACE_SIZE=1 NVIDIA_TF32_OVERRIDE=0 \\
        python -m pytest tests/models/sana_video25/test_strict_profile_gpu.py -q -rs

Elsewhere every test is skipped with the reasons the process cannot enter.
"""

from __future__ import annotations

import os
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from rl_engine.models.sana_video25 import strict_profile
from rl_engine.models.sana_video25.evidence import _check_profile
from rl_engine.models.sana_video25.strict_profile import (
    SANA25_H100NVL,
    StrictProfileError,
    StrictRoute,
    first_trace_difference,
)

PROFILE = SANA25_H100NVL


def _entry_problems() -> list[str]:
    return PROFILE.entry_problems(
        device=strict_profile.cuda_device(),
        environ=os.environ,
    )


pytestmark = [
    pytest.mark.ws1,
    pytest.mark.skipif(
        bool(_entry_problems()),
        reason=f"cannot enter {PROFILE.profile_id}: " + "; ".join(_entry_problems()),
    ),
]


def _matmul_run(seed: int = 17) -> tuple[list[dict], bytes]:
    """One BF16 GEMM at a released width, reported to the session; trace and output bytes."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    lhs = torch.randn(512, 4096, device="cuda", dtype=torch.bfloat16, generator=generator)
    rhs = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16, generator=generator)
    with PROFILE.activate(mode="strict") as session:
        strict_profile.dispatch("matmul", "cublaslt", [lhs, rhs], accumulation_dtype="float32")
        out = torch.matmul(lhs, rhs)
        torch.cuda.synchronize()
    assert session.signable, session.problems
    return session.trace, out.contiguous().view(torch.uint8).cpu().numpy().tobytes()


def test_eligible_repeat_has_identical_signatures_and_bytes() -> None:
    first_trace, first_bytes = _matmul_run()
    second_trace, second_bytes = _matmul_run()
    assert first_trace_difference(first_trace, second_trace) is None
    assert first_bytes == second_bytes


def test_stray_sdpa_finds_no_kernel_inside_the_profile() -> None:
    q = torch.randn(1, 4, 128, 64, device="cuda", dtype=torch.bfloat16)
    with PROFILE.activate(mode="strict"):
        with pytest.raises(RuntimeError):
            F.scaled_dot_product_attention(q, q, q)


def test_unbound_route_fails_closed_on_real_tensors() -> None:
    q = torch.randn(1, 4, 128, 64, device="cuda", dtype=torch.bfloat16)
    with PROFILE.activate(mode="strict") as session:
        with pytest.raises(StrictProfileError, match="rejected 'softmax_attention'"):
            strict_profile.dispatch(
                "softmax_attention", "flash", [q, q, q], accumulation_dtype="float32"
            )
    assert not session.signable


def test_sdpa_route_runs_its_backend_and_never_falls_back() -> None:
    """A flash route serves unmasked attention; a masked call raises, not mem_efficient."""
    flash = StrictRoute("softmax_attention", ("bfloat16",) * 3, "bhsd", "sdpa.flash", "float32")
    profile = replace(PROFILE, routes=PROFILE.routes.extended("gpu-test-sdpa", [flash]))
    q = torch.randn(1, 4, 128, 64, device="cuda", dtype=torch.bfloat16)
    mask = torch.ones(128, 128, device="cuda", dtype=torch.bool).tril()
    route = dict(backend="sdpa.flash", accumulation_dtype="float32", layout="bhsd")
    outputs = []
    with profile.activate(mode="strict") as session:
        for _ in range(2):
            with strict_profile.sdpa_route("softmax_attention", [q, q, q], **route):
                outputs.append(F.scaled_dot_product_attention(q, q, q))
        with pytest.raises(RuntimeError):
            with strict_profile.sdpa_route("softmax_attention", [q, q, q], **route):
                F.scaled_dot_product_attention(q, q, q, attn_mask=mask)
    assert not session.signable
    assert session.trace[-1]["rejected"]
    assert torch.equal(outputs[0], outputs[1])
    assert [entry["backend"] for entry in session.trace if "rejected" not in entry] == [
        "sdpa.flash"
    ] * 2


def test_record_of_this_device_is_a_signable_row02_profile() -> None:
    with PROFILE.activate(mode="strict") as session:
        pass
    record = session.record(rl_kernel_revision="row07-qualifying-run")
    _check_profile(record)
    assert record["signable"] and record["device"]["driver"]
    assert record["software"]["cublaslt"] == strict_profile.read_software()["cublaslt"]
