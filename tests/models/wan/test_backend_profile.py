# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU checks for strict Wan dispatch evidence (RFC #1352, row 27)."""

from dataclasses import dataclass, replace

import pytest
from torch import Tensor
from torch.torch_version import TorchVersion

from rl_engine.models.wan.backend_profile import (
    WanBackendProfile,
    WanBackendReadback,
    WanEnvironment,
    WanKernel,
    WanKernelReadback,
)
from rl_engine.models.wan.trajectory import TrajectoryMismatch, WanTrajectory

OP = "blocks.0.attn1.to_q"
ROWS = 9_360
CUDA = WanEnvironment("cuda", "sm90", {"torch": "2.8.0", "cuda": "12.8"}, "bf16")
REQUEST = WanKernel("test.gemm", (3072, 3072), "bf16", {"tp": 1}, compiled=False)
PROFILE = WanBackendProfile(**CUDA.to_dict(), operators={OP: REQUEST})
KERNEL = WanKernelReadback("test.gemm", (3072, 3072), "bfloat16", {"tp": 1}, False, False)
LAUNCH = (OP, KERNEL, ROWS)


def _run(*launches, env=CUDA):
    return lambda: (env, iter(launches))


def test_profile_identity_and_readback():
    @dataclass(frozen=True)
    class MeasuredKernel(WanKernelReadback):
        grid_x: int

    versions = {"cuda": "12.8", "torch": TorchVersion("2.8.0")}
    runtime = replace(CUDA, software_versions=versions)
    versions.clear()
    first = WanBackendReadback(PROFILE, _run(LAUNCH, env=runtime))
    measured = MeasuredKernel(**KERNEL.to_dict(), grid_x=147)
    repeated = WanBackendReadback(PROFILE, _run(LAUNCH, (OP, measured, 2 * ROWS)))
    assert repeated.call_counts == {OP: 2}
    assert repeated.row_counts == {OP: (ROWS, 2 * ROWS)}
    assert repeated.to_dict()["actual"]["operators"][OP]["grid_x"] == measured.grid_x
    assert repeated.profile_id == first.profile_id
    evidence = first.to_dict()
    assert type(evidence["actual"]["software_versions"]["torch"]) is str
    assert evidence["actual"]["operators"][OP] == {
        **evidence["requested"]["operators"][OP],
        "fallback": False,
    }

    for change in ({"compiled": True}, {"feature_shape": (3072, 4096)}):
        profile = replace(PROFILE, operators={OP: replace(REQUEST, **change)})
        launch = (OP, replace(KERNEL, **change), ROWS)
        assert WanBackendReadback(profile, _run(launch)).profile_id != first.profile_id

    changed = replace(CUDA, software_versions={"torch": TorchVersion("2.8"), "cuda": "12.8"})
    with pytest.raises(ValueError, match="software_versions"):
        WanBackendReadback(PROFILE, _run(LAUNCH, env=changed))
    with pytest.raises(ValueError, match="gpu_arch"):
        WanBackendReadback(PROFILE, _run(LAUNCH, env=replace(CUDA, gpu_arch="sm100")))


def test_requires_concrete_identities():
    with pytest.raises(ValueError, match="architecture"):
        replace(CUDA, gpu_arch="gfx942")
    for key in ("torch", "cuda", "driver"):
        with pytest.raises(ValueError, match=key):
            replace(CUDA, software_versions={**CUDA.software_versions, key: "unknown"})
    with pytest.raises(ValueError, match="BF16"):
        replace(CUDA, parameter_dtype="fp32")
    for shape in ((), (-1, 3072)):
        with pytest.raises(ValueError, match="unknown feature shape"):
            replace(PROFILE, operators={OP: replace(REQUEST, feature_shape=shape)})
    with pytest.raises(ValueError, match="unsupported dtype"):
        replace(PROFILE, operators={OP: replace(REQUEST, dtype="int8")})
    with pytest.raises(ValueError, match="invalid topology"):
        replace(PROFILE, operators={OP: replace(REQUEST, topology={"tp": 0})})
    for kernel in ("", "auto", "rlkernel.gemm.unidentified"):
        with pytest.raises(ValueError, match=f"{OP}.*kernel"):
            replace(PROFILE, operators={OP: replace(REQUEST, kernel_id=kernel)})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("kernel_id", "other"),
        ("feature_shape", (3072, 4096)),
        ("dtype", "float32"),
        ("topology", {"tp": 2}),
        ("compiled", True),
        ("fallback", True),
        ("fallback", None),
    ],
)
def test_bad_launch_cannot_be_overwritten(field, value):
    bad = replace(KERNEL, **{field: value})
    with pytest.raises(ValueError, match=f"{OP}.*{field}"):
        WanBackendReadback(PROFILE, _run(LAUNCH, (OP, bad, ROWS), LAUNCH))


def test_rejects_unknown_or_nonpositive_rows():
    for rows in (None, 0, -1):
        with pytest.raises(ValueError, match="row count"):
            WanBackendReadback(PROFILE, _run(LAUNCH, (OP, KERNEL, rows), LAUNCH))


def test_requires_execution_for_exactly_the_declared_sites():
    other = "blocks.0.attn1.to_k"
    with pytest.raises(ValueError, match="operator"):
        replace(PROFILE, operators={})
    with pytest.raises(ValueError, match=f"{OP}.*readback"):
        WanBackendReadback(PROFILE, _run((OP, REQUEST, ROWS)))
    with pytest.raises(ValueError, match=f"{OP}.*request"):
        WanBackendReadback(replace(PROFILE, operators={OP: KERNEL}), _run(LAUNCH))
    with pytest.raises(ValueError, match=other):
        WanBackendReadback(PROFILE, _run(LAUNCH, (other, KERNEL, ROWS)))
    both = replace(PROFILE, operators={OP: REQUEST, other: REQUEST})
    with pytest.raises(ValueError, match=other):
        WanBackendReadback(both, _run(LAUNCH))


def test_replay_one_sample_from_batch(trajectory):
    def select(record, indices):
        tensors = {k: v[indices] for k, v in vars(record).items() if isinstance(v, Tensor)}
        return replace(record, **tensors)

    batch = select(trajectory, [0, 1, 0, 1])
    capture = WanBackendReadback(PROFILE, _run((OP, KERNEL, 4 * ROWS)))
    recorded = replace(batch, profile_id=capture.profile_id)
    single = WanBackendReadback(PROFILE, _run(LAUNCH))
    replay = replace(select(trajectory, [1]), profile_id=single.profile_id)
    assert PROFILE.compare(select(recorded, [3]), replay, _run(LAUNCH)) is None
    assert PROFILE.compare(select(recorded, [0]), replay, _run(LAUNCH)) == TrajectoryMismatch(
        "prompt_embeds"
    )


def test_compare_reads_the_current_run_before_tensors(trajectory, monkeypatch):
    def provider():
        return CUDA, iter([(OP, current, ROWS)])

    current = KERNEL
    recorded = replace(trajectory, profile_id=WanBackendReadback(PROFILE, provider).profile_id)
    assert PROFILE.compare(recorded, replace(recorded), provider) is None

    def unexpected_comparison(self):
        pytest.fail("profile validation must precede hashing prompts")

    monkeypatch.setattr(WanTrajectory, "prompt_digests", property(unexpected_comparison))
    current = replace(KERNEL, fallback=True)
    with pytest.raises(ValueError, match=f"{OP}.*fallback"):
        PROFILE.compare(recorded, recorded, provider)

    rocm = WanEnvironment("rocm", "gfx942", {"torch": "2.8.0", "rocm": "6.4"}, "bf16")
    amd = WanBackendProfile(**rocm.to_dict(), operators=PROFILE.operators)
    with pytest.raises(ValueError, match="platform"):
        PROFILE.compare(recorded, recorded, _run(LAUNCH, env=rocm))
    assert amd.compare(recorded, recorded, _run(LAUNCH, env=rocm)) == TrajectoryMismatch(
        "profile_id"
    )
