# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Row 03 tests with providers that return prepared readbacks. The kernel names are examples."""

from dataclasses import replace

import pytest

from rl_engine.models.flux3_klein.strict_backend_profile import (
    KLEIN_OPERATORS,
    OperatorReadback,
    OperatorState,
    StrictProfile,
    check_run,
    compare_runs,
)
from rl_engine.models.flux3_klein.trajectory import Flux3Trajectory, TrajectoryMismatch
from tests.models.flux3_klein.test_trajectory import _capture, record  # noqa: F401

pytestmark = pytest.mark.unit

CALLS = [
    ("timestep_features", "float32", (256,)),
    ("silu", "bfloat16", (3072,)),
    (
        "token_linear",
        "bfloat16",
        (128, 3072),
        (20480, 3072),
        (256, 3072),
        (3072, 3072),
        (3072, 9216),
        (3072, 18432),
        (9216, 3072),
        (3072, 128),
    ),
    ("modulated_norm", "float32", (3072,)),
    ("final_norm", "float32", (3072,)),
    ("rope_table", "float64", (128,)),
    ("qk_norm_rope", "float32", (128,)),
    ("swiglu", "float32", (9216,)),
    ("image_attention", "bfloat16", (24, 128)),
    ("text_attention", "bfloat16", (24, 128)),
    ("joint_attention", "bfloat16", (24, 128)),
    ("branch_sum", "bfloat16", (3072,)),
    ("gated_residual", "float32", (3072,)),
    ("guidance", "bfloat16", (128,)),
    ("flow_ode_step", "float32", (128,)),
    ("flow_sde_step", "float32", (128,)),
]


@pytest.fixture(params=[("cuda", "sm89"), ("rocm", "gfx942")], ids=["cuda", "rocm"], name="profile")
def settings(request):
    platform, architecture = request.param
    kernels = {operator: f"{platform}.{operator}" for operator in KLEIN_OPERATORS}
    return StrictProfile(f"f3k-recipe-{platform}", kernels, architecture, topology="one-gpu")


def make_readbacks(profile, text_stream_cached=True, operators=KLEIN_OPERATORS):
    for operator, dtype, *shapes in CALLS:
        for shape in shapes if operator in operators else ():
            state = OperatorState(
                profile.kernels[operator],
                dtype,
                shape,
                profile.architecture,
                profile.topology,
                profile.compiled,
                text_stream_cached,
            )
            yield OperatorReadback(operator, state, state, fallback=False)


def make_changed_readbacks(profile, operator, requested=None, actual=None, fallback=False):
    """A strict run in which the last call of one operator differs."""
    readbacks = list(make_readbacks(profile))
    index = max(i for i, readback in enumerate(readbacks) if readback.operator == operator)
    state = readbacks[index].actual
    readbacks[index] = OperatorReadback(
        operator, replace(state, **requested or {}), replace(state, **actual or {}), fallback
    )
    return readbacks


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("text_stream_cached", [False, True])
def test_strict_run(profile, compiled, text_stream_cached):
    profile = replace(profile, compiled=compiled)
    check_run(profile, make_readbacks(profile, text_stream_cached), text_stream_cached)
    message = f"cached: {text_stream_cached} requested, approved {{{not text_stream_cached}}}$"
    with pytest.raises(ValueError, match=message):
        check_run(profile, make_readbacks(profile, text_stream_cached), not text_stream_cached)


def test_approved_shapes():
    assert KLEIN_OPERATORS == {operator: (dtype, set(shapes)) for operator, dtype, *shapes in CALLS}
    with pytest.raises(TypeError):
        KLEIN_OPERATORS["swiglu"] = "float32", {(3072,)}
    assert all(isinstance(shapes, frozenset) for _, shapes in KLEIN_OPERATORS.values())


# Half of an approved name is not approved either.
OTHER_STATES = {
    "kernel": "token_linear",
    "dtype": "float16",
    "shape": (3072, 129),
    "architecture": "9",
    "topology": "gpu",
    "compiled": True,
    "text_stream_cached": False,
}


@pytest.mark.parametrize("name, value", OTHER_STATES.items())
def test_actual_state(profile, name, value):
    """What ran has to be what was requested, in every call."""
    readbacks = make_changed_readbacks(profile, "token_linear", actual={name: value})
    changed = next(readback for readback in readbacks if readback.requested != readback.actual)
    requested = getattr(changed.requested, name)
    with pytest.raises(ValueError) as error:
        check_run(profile, readbacks, text_stream_cached=True)
    assert str(error.value) == f"token_linear.{name}: {value!r} ran, {requested!r} requested"


@pytest.mark.parametrize("name, value", OTHER_STATES.items())
def test_requested_state(profile, name, value):
    """A run cannot approve its own request, also if that is what ran."""
    readbacks = make_changed_readbacks(profile, "token_linear", {name: value}, {name: value})
    with pytest.raises(ValueError) as error:
        check_run(profile, readbacks, text_stream_cached=True)
    assert str(error.value).startswith(f"token_linear.{name}: {value!r} requested, ")


@pytest.mark.parametrize("kernel", [None, ""])
def test_unapproved_kernel(profile, kernel):
    """An operator without an approved kernel is rejected, also if the run reports the same."""
    profile = replace(profile, kernels=profile.kernels | {"swiglu": kernel})
    with pytest.raises(ValueError, match=f"^swiglu.kernel: {kernel!r} requested, approved set"):
        check_run(profile, make_readbacks(profile), text_stream_cached=True)


def test_frozen_kernels(profile):
    kernels = dict(profile.kernels)
    copied = replace(profile, kernels=kernels)
    kernels["swiglu"] = "other"
    assert copied == profile and hash(copied) == hash(profile)
    with pytest.raises(TypeError):
        copied.kernels["swiglu"] = "other"


def test_unknown_operator(profile):
    readback = replace(next(make_readbacks(profile)), operator="relu")
    with pytest.raises(ValueError, match="^'relu' is not an approved operator$"):
        check_run(profile, [readback], text_stream_cached=True)
    with pytest.raises(ValueError, match=r"^\['relu'\] are not approved operators$"):
        check_run(profile, [], text_stream_cached=True, operators=["relu", "silu"])


def test_missing_kernel(profile):
    """The error names the first operator that the profile leaves out."""
    readbacks = list(make_readbacks(profile))
    profile = replace(profile, kernels={})
    with pytest.raises(
        ValueError, match=rf"^{readbacks[0].operator}\.kernel: .* approved set\(\)$"
    ):
        check_run(profile, readbacks, text_stream_cached=True)


def test_missing_readback(profile):
    """Every operator is needed, unless the caller names the operators."""
    operators = KLEIN_OPERATORS.keys() - {"swiglu"}
    readbacks = list(make_readbacks(profile, operators=operators))
    with pytest.raises(ValueError, match=r"^no readback of \['swiglu'\]\Z"):
        check_run(profile, readbacks, text_stream_cached=True)
    check_run(profile, readbacks, text_stream_cached=True, operators=operators)


WRONG_SHAPE, OTHER_KERNEL = {"shape": (3072, 129)}, {"kernel": "cuda.other"}


@pytest.mark.parametrize("side", [0, 1], ids=["expected", "actual"])
@pytest.mark.parametrize(
    "change, message",
    [
        (("swiglu", {}, {"kernel": None}), "swiglu.kernel: None ran, '[a-z]+.swiglu' requested"),
        (
            ("token_linear", WRONG_SHAPE, WRONG_SHAPE),
            r"token_linear.shape: \(3072, 129\) requested, approved .*",
        ),
        (("qk_norm_rope", {}, {}, True), "qk_norm_rope: [a-z]+.qk_norm_rope reports a fallback"),
        (
            ("token_linear", {}, OTHER_KERNEL),
            "token_linear.kernel: 'cuda.other' ran, '[a-z]+.token_linear' requested",
        ),
    ],
    ids=["missing-kernel", "unknown-shape", "fallback", "switched-kernel"],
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
    ids = {"f3k-recipe-cuda", "f3k-recipe-rocm"}
    (other,) = ids - {profile.profile_id}
    runs = [(replace(record, profile_id=profile.profile_id), lambda: make_readbacks(profile))]
    runs.insert(side, (replace(record, profile_id=other), lambda: make_readbacks(profile)))
    with pytest.raises(ValueError, match=f"^profile '{other}', expected '{profile.profile_id}'$"):
        compare_runs(profile, *runs)


def test_comparison(profile):
    """Strict runs are compared, here without an SDE step."""
    operators = KLEIN_OPERATORS.keys() - {"flow_sde_step"}
    capture, kwargs = _capture(sde_steps=())
    kwargs["profile_id"] = profile.profile_id
    strict = Flux3Trajectory.from_miles(*capture, **kwargs)

    def make_run(text_stream_cached=True):
        trajectory = replace(strict, text_stream_cached=text_stream_cached)
        return trajectory, lambda: make_readbacks(profile, text_stream_cached, operators)

    with pytest.raises(ValueError, match=r"^no readback of \['flow_sde_step'\]$"):
        compare_runs(profile, make_run(), make_run())
    assert compare_runs(profile, make_run(), make_run(), operators) is None
    runs = make_run(), make_run(text_stream_cached=False)
    assert compare_runs(profile, *runs, operators) == TrajectoryMismatch("text_stream_cached")
    assert compare_runs(profile, *runs, operators, compare_execution=False) is None
