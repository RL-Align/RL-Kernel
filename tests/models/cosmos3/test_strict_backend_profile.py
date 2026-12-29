# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Row 03 tests with providers that return prepared readbacks. The kernel names are examples."""

from dataclasses import replace

import pytest

from rl_engine.models.cosmos3.strict_backend_profile import (
    EDGE_OPERATORS,
    OperatorReadback,
    OperatorState,
    StrictProfile,
    check_run,
    compare_runs,
)
from rl_engine.models.cosmos3.trajectory import TrajectoryMismatch
from tests.models.cosmos3.test_trajectory import record  # noqa: F401

pytestmark = pytest.mark.unit

CALLS = [
    ("time_proj", "float32", (256,)),
    ("time_embedder", "float32", (256, 2048), (2048, 2048)),
    ("patch_packing", "bfloat16", (192,)),
    ("patch_projection", "bfloat16", (192, 2048), (2048, 192)),
    ("noisy_add", "bfloat16", (2048,)),
    ("rope_table", "float32", (128,)),
    ("rope", "bfloat16", (128,)),
    ("rms_norm", "float32", (128,), (2048,)),
    ("linear", "bfloat16", (2048, 2048), (2048, 1024), (2048, 4096), (2048, 9216), (9216, 2048)),
    ("squared_relu", "bfloat16", (9216,)),
    ("text_attention", "bfloat16", (16, 8, 128)),
    ("joint_attention", "bfloat16", (16, 8, 128)),
    ("lora", "float32", (2048, 64, 2048), (2048, 64, 1024)),
    ("guidance", "float32", (48, 1, 32, 32)),
    ("sde_step", "float32", (48, 1, 32, 32)),
]


@pytest.fixture(params=[("cuda", "sm89"), ("rocm", "gfx942")], ids=["cuda", "rocm"], name="profile")
def settings(request):
    platform, architecture = request.param
    kernels = {operator: f"{platform}.{operator}" for operator in EDGE_OPERATORS}
    return StrictProfile(f"edge-t2i-{platform}", kernels, architecture, "one-gpu", (False, True))


def make_readbacks(profile, text_cache=True):
    for operator, dtype, *shapes in CALLS:
        for shape in shapes:
            state = OperatorState(
                profile.kernels[operator],
                dtype,
                shape,
                profile.architecture,
                profile.topology,
                compiled=profile.compiled,
                text_cache=text_cache,
            )
            yield OperatorReadback(operator, state, state, fallback=False)


def make_changed_readbacks(profile, operator, requested=None, actual=None, fallback=False):
    """A strict run in which the first call of one operator differs."""
    readbacks = list(make_readbacks(profile))
    index = next(i for i, readback in enumerate(readbacks) if readback.operator == operator)
    state = readbacks[index].actual
    readbacks[index] = OperatorReadback(
        operator, replace(state, **requested or {}), replace(state, **actual or {}), fallback
    )
    return readbacks


@pytest.mark.parametrize("text_cache", [False, True])
def test_strict_run(profile, text_cache):
    for compiled in (False, True):
        profile = replace(profile, compiled=compiled)
        check_run(profile, make_readbacks(profile, text_cache))
    other = replace(profile, text_cache=(not text_cache,))
    with pytest.raises(ValueError, match=f"text_cache: {text_cache} requested, approved "):
        check_run(other, make_readbacks(profile, text_cache))


def test_approved_shapes():
    assert EDGE_OPERATORS == {operator: (dtype, set(shapes)) for operator, dtype, *shapes in CALLS}


# Half of an approved name is not approved either.
OTHER_STATES = {
    "kernel": "linear",
    "dtype": "float16",
    "shape": (2048, 4097),
    "architecture": "9",
    "topology": "gpu",
    "compiled": True,
    "text_cache": False,
}


@pytest.mark.parametrize("name, value", OTHER_STATES.items())
def test_actual_state(profile, name, value):
    """What ran has to be what was requested."""
    readbacks = make_changed_readbacks(profile, "linear", actual={name: value})
    readback = next(readback for readback in readbacks if readback.operator == "linear")
    requested = getattr(readback.requested, name)
    with pytest.raises(ValueError) as error:
        check_run(profile, reversed(readbacks))
    assert str(error.value) == f"linear.{name}: {value!r} ran, {requested!r} requested"


@pytest.mark.parametrize("name, value", OTHER_STATES.items())
def test_requested_state(profile, name, value):
    """A run cannot approve its own request, also if that is what ran."""
    cached = replace(profile, text_cache=(True,))
    readbacks = make_changed_readbacks(profile, "linear", {name: value}, {name: value})
    with pytest.raises(ValueError, match=f"^linear.{name}: .* requested, approved "):
        check_run(cached, readbacks)


@pytest.mark.parametrize("kernel", [None, ""])
def test_unapproved_kernel(profile, kernel):
    """An operator without an approved kernel is rejected, also if the run reports the same."""
    profile = replace(profile, kernels=profile.kernels | {"rope": kernel})
    with pytest.raises(ValueError, match=f"^rope.kernel: {kernel!r} requested, approved set"):
        check_run(profile, make_readbacks(profile))


def test_missing_readback(profile):
    """Every operator is needed, unless the caller names the operators."""
    operators = EDGE_OPERATORS.keys() - {"rms_norm"}
    readbacks = [readback for readback in make_readbacks(profile) if readback.operator in operators]
    with pytest.raises(ValueError, match=r"^no readback of \['rms_norm'\]\Z"):
        check_run(profile, readbacks=readbacks)
    check_run(profile, readbacks, operators=operators)


WRONG_SHAPE, WRONG_DTYPE = {"shape": (2048, 4097)}, {"dtype": "bfloat16"}


@pytest.mark.parametrize("side", [0, 1], ids=["expected", "actual"])
@pytest.mark.parametrize(
    "change, message",
    [
        (("rope", {}, {"kernel": None}), "rope.kernel: None ran, '[a-z]+.rope' requested"),
        (
            ("linear", WRONG_SHAPE, WRONG_SHAPE),
            r"linear.shape: \(2048, 4097\) requested, approved .*",
        ),
        (("rope", {}, {}, True), "rope: [a-z]+.rope reports a fallback"),
        (
            ("time_embedder", {}, WRONG_DTYPE),
            "time_embedder.dtype: 'bfloat16' ran, 'float32' requested",
        ),
        (
            ("time_embedder", WRONG_DTYPE, {}),
            "time_embedder.dtype: 'bfloat16' requested, approved {'float32'}",
        ),
    ],
    ids=["missing-kernel", "unknown-shape", "fallback", "bf16-ran", "bf16-requested"],
)
def test_rejected_run(profile, record, monkeypatch, side, change, message):  # noqa: F811
    """The cases of the row stop before the trajectories are compared, on either side."""
    monkeypatch.setattr(f"{compare_runs.__module__}.compare_trajectories", None)
    strict = replace(record, profile_id=profile.profile_id)
    runs = [(strict, lambda: make_readbacks(profile))]
    runs.insert(side, (strict, lambda: make_changed_readbacks(profile, *change)))
    with pytest.raises(ValueError, match=f"^{message}$"):
        compare_runs(profile, *runs)


@pytest.mark.parametrize("side", [0, 1], ids=["expected", "actual"])
def test_other_platform(profile, record, monkeypatch, side):  # noqa: F811
    """A record of the other platform is rejected, although its tensors are equal."""
    monkeypatch.setattr(f"{compare_runs.__module__}.compare_trajectories", None)
    other = {"edge-t2i-cuda": "edge-t2i-rocm", "edge-t2i-rocm": "edge-t2i-cuda"}[profile.profile_id]
    runs = [(replace(record, profile_id=profile.profile_id), lambda: make_readbacks(profile))]
    runs.insert(side, (replace(record, profile_id=other), lambda: make_readbacks(profile)))
    with pytest.raises(ValueError, match=f"^profile '{other}', expected '{profile.profile_id}'$"):
        compare_runs(profile, *runs)


def test_comparison(profile, record):  # noqa: F811
    """Strict runs are compared, here base runs without the adapter."""
    operators = [operator for operator in EDGE_OPERATORS if operator != "lora"]
    readbacks = [
        readback
        for readback in make_readbacks(profile)
        if readback.operator in operators and readback.actual.shape != (2048, 4096)
    ]
    strict = replace(record, profile_id=profile.profile_id)
    changed = replace(strict, sigma=strict.sigma + 1)
    runs = [(trajectory, lambda: readbacks) for trajectory in (strict, changed)]
    with pytest.raises(ValueError, match=r"^no readback of \['lora'\]$"):
        compare_runs(profile, *runs)
    assert compare_runs(profile, runs[0], runs[0], operators=operators) is None
    assert compare_runs(profile, *runs, operators) == TrajectoryMismatch("sigma", 0, 0)
