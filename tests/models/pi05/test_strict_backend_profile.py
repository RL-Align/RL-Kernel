# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Row 03 tests with providers that return prepared readbacks. The kernel names are examples."""

from dataclasses import replace

import pytest

from rl_engine.models.pi05.strict_backend_profile import (
    OPERATORS,
    OperatorReadback,
    OperatorState,
    Run,
    StrictProfile,
    check_run,
    compare_runs,
)
from rl_engine.models.pi05.trajectory import Mismatch
from tests.models.pi05.test_trajectory import record  # noqa: F401

pytestmark = pytest.mark.unit

CALLS = [
    ("token_linear", "bfloat16")
    + ((1152, 1152), (1152, 3456), (1152, 4304), (4304, 1152), (1152, 2048), (2048, 2048))
    + ((2048, 256), (2048, 2560), (2048, 16384), (16384, 2048), (1024, 2048), (1024, 256))
    + ((1024, 2560), (2048, 1024), (1024, 4096), (4096, 1024)),
    ("time_features", "float32", (1024,)),
    ("fp32_linear", "float32")
    + ((588, 1152), (1024, 1024), (32, 1024), (1024, 32), (1024, 3072))
    + ((2048, 1024), (1024, 512), (512, 256), (256, 1)),
    ("patch_embed", "float32", (588, 1152)),
    ("layer_norm", "bfloat16", (1152,)),
    ("gelu", "bfloat16", (4304,)),
    ("vision_attention", "bfloat16", (16, 16, 72)),
    ("rope_table", "float32", (256,)),
    ("rope", "bfloat16", (256,)),
    ("rms_norm", "float32", (2048,)),
    ("adaptive_rms_norm", "float32", (1024,)),
    ("gated_gelu", "bfloat16", (16384,), (4096,)),
    ("gated_residual", "bfloat16", (1024,)),
    ("prefix_attention", "bfloat16", (8, 1, 256)),
    ("action_attention", "bfloat16", (8, 1, 256)),
    ("flow_sde_step", "float32", (10, 32)),
    ("value_pool", "bfloat16", (2048,)),
]


@pytest.fixture(params=[("cuda", "sm89"), ("rocm", "gfx942")], ids=["cuda", "rocm"], name="profile")
def settings(request):
    platform, architecture = request.param
    kernels = {operator: f"{platform}.{operator}" for operator in OPERATORS}
    return StrictProfile(f"pi05-spatial-{platform}", kernels, architecture, topology="one-gpu")


def make_readbacks(profile, prefix_cache=True):
    for operator, dtype, *shapes in CALLS:
        for shape in shapes:
            state = OperatorState(
                profile.kernels[operator],
                dtype,
                shape,
                profile.architecture,
                profile.topology,
                compiled=profile.compiled,
                tf32=profile.tf32,
                prefix_cache=prefix_cache,
            )
            yield OperatorReadback(operator, state, state, fallback=False)


def make_changed_readbacks(profile, operator, requested=None, actual=None, fallback=False):
    """A strict run in which the first call of one operator differs."""
    readbacks = list(make_readbacks(profile))
    index = next(i for i, readback in enumerate(readbacks) if readback.operator == operator)
    state = replace(readbacks[index].requested, **requested or {})
    readbacks[index] = OperatorReadback(operator, state, replace(state, **actual or {}), fallback)
    return readbacks


@pytest.mark.parametrize("prefix_cache", [False, True])
def test_strict_run(profile, prefix_cache):
    for name in ("compiled", "tf32", "compiled"):
        profile = replace(profile, **{name: not getattr(profile, name)})
        check_run(profile, make_readbacks(profile, prefix_cache))
    other = replace(profile, prefix_cache=(not prefix_cache,))
    with pytest.raises(ValueError, match=f"prefix_cache: {prefix_cache} requested, approved "):
        check_run(other, make_readbacks(profile, prefix_cache))


def test_approved_shapes():
    assert OPERATORS == {operator: (dtype, set(shapes)) for operator, dtype, *shapes in CALLS}


# Half of an approved name is not approved either.
OTHER_STATES = {
    "kernel": "token_linear",
    "dtype": "float16",
    "shape": (2048, 4097),
    "architecture": "9",
    "topology": "gpu",
    "compiled": True,
    "tf32": True,
    "prefix_cache": False,
}


@pytest.mark.parametrize("name, value", OTHER_STATES.items())
def test_actual_state(profile, name, value):
    """What ran has to be what was requested."""
    readbacks = make_changed_readbacks(profile, "token_linear", actual={name: value})
    readback = next(readback for readback in readbacks if readback.operator == "token_linear")
    requested = getattr(readback.requested, name)
    with pytest.raises(ValueError) as error:
        check_run(profile, reversed(readbacks))
    assert str(error.value) == f"token_linear.{name}: {value!r} ran, {requested!r} requested"


@pytest.mark.parametrize("name, value", OTHER_STATES.items())
def test_requested_state(profile, name, value):
    """A run cannot approve its own request, also if that is what ran."""
    cached = replace(profile, prefix_cache=(True,))
    readbacks = make_changed_readbacks(profile, "token_linear", {name: value})
    with pytest.raises(ValueError, match=f"^token_linear.{name}: .* requested, approved "):
        check_run(cached, readbacks)


@pytest.mark.parametrize("kernel", [None, ""])
def test_unapproved_kernel(profile, kernel):
    """An operator without an approved kernel is rejected, also if the run reports the same."""
    profile = replace(profile, kernels=profile.kernels | {"rope": kernel})
    with pytest.raises(ValueError, match=f"^rope.kernel: {kernel!r} requested, approved set"):
        check_run(profile, make_readbacks(profile))


def test_missing_kernel(profile):
    """The error names the first operator that the profile leaves out."""
    readbacks = list(make_readbacks(profile))
    profile = replace(profile, kernels={})
    with pytest.raises(
        ValueError, match=rf"^{readbacks[0].operator}\.kernel: .* approved set\(\)$"
    ):
        check_run(profile, readbacks)


def test_missing_readback(profile):
    readbacks = [x for x in make_readbacks(profile) if x.operator != "rms_norm"]
    with pytest.raises(ValueError, match=r"^no readback of \['rms_norm'\]\Z"):
        check_run(profile, readbacks)


@pytest.mark.parametrize("side", [0, 1], ids=["expected", "actual"])
@pytest.mark.parametrize(
    "change, message",
    [
        (("rope", {}, {"kernel": None}), "rope.kernel: None ran, '[a-z]+.rope' requested"),
        (
            ("token_linear", {"shape": OTHER_STATES["shape"]}),
            r"token_linear.shape: \(2048, 4097\) requested, approved .*",
        ),
        (("rope", {}, {}, True), "rope: [a-z]+.rope reports a fallback"),
        (
            ("token_linear", {"dtype": "float32"}),
            "token_linear.dtype: 'float32' requested, approved {'bfloat16'}",
        ),
        (
            ("rope_table", {}, {"dtype": "bfloat16"}),
            "rope_table.dtype: 'bfloat16' ran, 'float32' requested",
        ),
    ],
    ids=["missing-kernel", "unknown-shape", "fallback", "fp32-tower", "bf16-angles"],
)
def test_rejected_run(profile, record, monkeypatch, side, change, message):  # noqa: F811
    """The cases of the row stop before the records are compared, on either side."""
    monkeypatch.setattr(f"{compare_runs.__module__}.first_mismatch", None)
    strict = replace(record, profile_id=profile.profile_id)
    runs = [Run(strict, lambda: make_readbacks(profile))]
    runs.insert(side, Run(strict, lambda: make_changed_readbacks(profile, *change)))
    with pytest.raises(ValueError, match=f"^{message}$"):
        compare_runs(profile, *runs)


@pytest.mark.parametrize("side", [0, 1], ids=["expected", "actual"])
def test_other_platform(profile, record, monkeypatch, side):  # noqa: F811
    """A record of the other platform is rejected, although its tensors are equal."""
    monkeypatch.setattr(f"{compare_runs.__module__}.first_mismatch", None)
    names = ["pi05-spatial-cuda", "pi05-spatial-rocm"]
    other = names[profile.profile_id == names[0]]
    runs = [Run(replace(record, profile_id=profile.profile_id), lambda: make_readbacks(profile))]
    runs.insert(side, Run(replace(record, profile_id=other), lambda: make_readbacks(profile)))
    with pytest.raises(ValueError, match=f"^profile '{other}', expected '{profile.profile_id}'$"):
        compare_runs(profile, *runs)


def test_comparison(profile, record):  # noqa: F811
    """The engine stores the prefix and skips ``value_pool``, the trainer recomputes the prefix."""
    operators = OPERATORS.keys() - {"value_pool"}
    stored = [x for x in make_readbacks(profile) if x.operator in operators]
    strict = replace(record, profile_id=profile.profile_id)
    engine = Run(strict, lambda: stored, operators)
    trainer = Run(strict, lambda: make_readbacks(profile, prefix_cache=False))
    assert compare_runs(profile, engine, trainer) is None
    changed = trainer._replace(record=replace(strict, weight_version=8))
    assert compare_runs(profile, engine, changed) == Mismatch("weight_version")
    with pytest.raises(ValueError, match=r"^no readback of \['value_pool'\]$"):
        compare_runs(profile, trainer, engine._replace(operators=OPERATORS))
