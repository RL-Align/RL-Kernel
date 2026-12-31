# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Row 03 tests with providers that return prepared readbacks. The kernel names are examples."""

import pickle
from dataclasses import replace
from types import SimpleNamespace

import pytest

from rl_engine.models.lingbot_vla2.strict_backend_profile import (
    OPERATORS,
    OperatorReadback,
    OperatorState,
    Run,
    StrictProfile,
    check_run,
    compare_runs,
)

pytestmark = pytest.mark.unit

VISION, MERGED, PREFIX, ACTION, HEADS = 1024, 4096, 2560, 768, (32, 8, 128)
CALLS = [
    ("patch_position_embed", "bfloat16", (3 * 2 * 16 * 16, VISION)),
    (
        "token_linear",
        "bfloat16",
        # Vision tower and mergers.
        *(
            (3 * 2 * 16 * 16, VISION),
            (VISION, VISION),
            (VISION, 3 * VISION),
            (VISION, 4096),
            (4096, VISION),
        ),
        *((MERGED, MERGED), (MERGED, PREFIX)),
        # Queries of the prefix model, then its layers and those of the action expert, with Q, K
        # and V apart or in one matrix.
        (2 * PREFIX, PREFIX),
        *((PREFIX, 4096), (PREFIX, 1024), (PREFIX, 6144), (4096, PREFIX)),
        *((ACTION, 4096), (ACTION, 1024), (ACTION, 6144), (4096, ACTION)),
        *((PREFIX, 9728), (9728, PREFIX), (ACTION, 704), (704, ACTION), (ACTION, ACTION)),
        # Projections of state, action and time, then the value head.
        *((55, ACTION), (2 * ACTION, ACTION), (ACTION, 55)),
        *((PREFIX + 55, 512), (512, 128), (128, 1)),
    ),
    ("time_features", "float32", (ACTION,)),
    ("vision_rope_table", "bfloat16", (VISION // 16,)),
    ("vision_rope", "bfloat16", (VISION // 16,)),
    ("layer_norm", "bfloat16", (VISION,), (MERGED,)),
    ("tanh_gelu", "bfloat16", (4096,)),
    ("exact_gelu", "bfloat16", (MERGED,)),
    ("vision_attention", "bfloat16", (16, 16, VISION // 16)),
    ("query_mean", "bfloat16", (PREFIX,)),
    ("mrope_table", "bfloat16", (128,)),
    ("mrope", "float32", (128,)),
    ("rms_norm", "bfloat16", (PREFIX,), (128,), (ACTION,)),
    ("adaptive_rms_norm", "bfloat16", (ACTION,)),
    ("silu", "bfloat16", (ACTION,)),
    ("swiglu", "bfloat16", (9728,), (704,)),
    ("expert_router", "bfloat16", (ACTION, 32, 4)),
    ("routed_experts", "bfloat16", (32, ACTION, 512)),
    ("prefix_attention", "float32", HEADS),
    ("action_attention", "float32", HEADS),
    ("flow_sde_step", "float32", (50, 55)),
    ("value_pool", "bfloat16", (PREFIX,)),
]


@pytest.fixture(params=[("cuda", "sm89"), ("rocm", "gfx942")], ids=["cuda", "rocm"], name="profile")
def settings(request):
    platform, architecture = request.param
    kernels = {operator: f"{platform}.{operator}" for operator in OPERATORS}
    return StrictProfile(f"lingbot-{platform}", kernels, architecture, "one-gpu", (1, 16))


def make_readbacks(profile, chunk_size=1, prefix_cache=True, operators=OPERATORS):
    for operator, dtype, *shapes in CALLS:
        for shape in shapes if operator in operators else ():
            state = OperatorState(
                profile.kernels[operator],
                dtype,
                shape,
                profile.architecture,
                profile.topology,
                "differentiable",
                chunk_size,
                False,
                prefix_cache,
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


@pytest.mark.parametrize("chunk_size", [1, 16])
@pytest.mark.parametrize("prefix_cache", [False, True])
def test_strict_run(profile, chunk_size, prefix_cache):
    check_run(profile, make_readbacks(profile, chunk_size, prefix_cache))


def test_approved_shapes():
    assert OPERATORS == {operator: (dtype, set(shapes)) for operator, dtype, *shapes in CALLS}


# Half of an approved name is not approved either.
OTHER_STATES = {
    "kernel": "routed_experts",
    "dtype": "float16",
    "shape": (32, 768, 513),
    "architecture": "9",
    "topology": "gpu",
    "moe_backend": "auto",
    "chunk_size": 2,
    "tf32": True,
    "prefix_cache": None,
}


@pytest.mark.parametrize("name, value", OTHER_STATES.items())
def test_actual_state(profile, name, value):
    """What ran has to be what was requested, in every call."""
    readbacks = make_changed_readbacks(profile, "routed_experts", actual={name: value})
    changed = next(readback for readback in readbacks if readback.requested != readback.actual)
    with pytest.raises(ValueError) as error:
        check_run(profile, readbacks)
    requested = getattr(changed.requested, name)
    assert str(error.value) == f"routed_experts.{name}: {value!r} ran, {requested!r} requested"


@pytest.mark.parametrize("name, value", OTHER_STATES.items())
def test_requested_state(profile, name, value):
    """A run cannot approve its own request, also if that is what ran."""
    readbacks = make_changed_readbacks(profile, "routed_experts", {name: value}, {name: value})
    with pytest.raises(ValueError) as error:
        check_run(profile, readbacks)
    assert str(error.value).startswith(f"routed_experts.{name}: {value!r} requested, ")


def test_approved_setting(profile):
    """Two approved chunk sizes are still two settings, so a call cannot mix them."""
    readbacks = make_changed_readbacks(profile, "swiglu", actual={"chunk_size": 16})
    with pytest.raises(ValueError, match="^swiglu.chunk_size: 16 ran, 1 requested$"):
        check_run(profile, readbacks)


@pytest.mark.parametrize("kernel", [None, ""])
def test_unapproved_kernel(profile, kernel):
    """An operator without an approved kernel is rejected, also if the run reports the same."""
    profile = replace(profile, kernels={**profile.kernels, "swiglu": kernel})
    with pytest.raises(ValueError, match=f"^swiglu.kernel: {kernel!r} requested, approved set"):
        check_run(profile, make_readbacks(profile))


def test_unknown_operator(profile):
    readback = replace(next(make_readbacks(profile)), operator="relu")
    with pytest.raises(ValueError, match="^'relu' is not an approved operator$"):
        check_run(profile, [readback])
    with pytest.raises(ValueError, match=r"^\['relu'\] are not approved operators$"):
        check_run(profile, [], ["relu", "swiglu"])


def make_run(profile, **settings):
    record = SimpleNamespace(profile_id=profile.profile_id)
    return Run(profile, record, lambda: make_readbacks(profile, **settings))


EXPERT_KERNEL = {"kernel": "lingbot.inference_experts", "moe_backend": "auto"}


@pytest.mark.parametrize("side", [0, 1], ids=["rollout", "trainer"])
@pytest.mark.parametrize(
    "change, message",
    [
        (("swiglu", {}, {"kernel": None}), "swiglu.kernel: None ran, '[a-z]+.swiglu' requested"),
        (
            ("token_linear", {"shape": (55, 769)}, {"shape": (55, 769)}),
            r"token_linear.shape: \(55, 769\) requested, approved .*",
        ),
        (("mrope", {}, {}, True), "mrope: [a-z]+.mrope reports a fallback"),
        (
            ("routed_experts", {}, EXPERT_KERNEL),
            "routed_experts.kernel: 'lingbot.inference_experts' ran, '.*' requested",
        ),
    ],
    ids=["missing-kernel", "unknown-shape", "fallback", "inference-experts"],
)
def test_rejected_run(profile, side, change, message):
    """The cases of the row stop before the records are compared, on either side."""
    runs = [make_run(profile), make_run(profile)]
    runs[side] = replace(runs[side], provider=lambda: make_changed_readbacks(profile, *change))
    with pytest.raises(ValueError, match=f"^{message}$"):
        compare_runs(*runs, compare=pytest.fail)


@pytest.mark.parametrize(
    "name, value",
    [
        ("profile_id", "other"),
        ("kernels", {"swiglu": "other"}),
        ("architecture", "sm90"),
        ("topology", "two-gpus"),
        ("chunk_size", (1,)),
        ("prefix_cache", (True,)),
    ],
)
def test_profile_mismatch(profile, name, value):
    runs = make_run(replace(profile, **{name: value})), make_run(profile)
    with pytest.raises(ValueError) as error:
        compare_runs(*runs, compare=pytest.fail)
    own = getattr(profile, name)
    assert str(error.value) == f"profile.{name}: {value!r} in the rollout, {own!r} in training"


@pytest.mark.parametrize("side", [0, 1], ids=["rollout", "trainer"])
def test_other_record(profile, side):
    """A record of the other platform is rejected, although both runs are strict."""
    runs = [make_run(profile), make_run(profile)]
    runs[side] = replace(runs[side], record=SimpleNamespace(profile_id="other"))
    message = f"^the record names profile 'other', the run '{profile.profile_id}'$"
    with pytest.raises(ValueError, match=message):
        compare_runs(*runs, compare=pytest.fail)


def test_comparison(profile):
    """The trainer gets the profile from another process. Chunk size and prefix cache can differ."""
    rollout = make_run(pickle.loads(pickle.dumps(profile)))
    trainer = make_run(profile, chunk_size=16, prefix_cache=False)
    records = [rollout.record, trainer.record]
    assert compare_runs(rollout, trainer, lambda *arguments: list(arguments)) == records
    # A trainer without the value head names its operators.
    operators = OPERATORS.keys() - {"value_pool"}
    policy = make_run(profile, operators=operators)
    with pytest.raises(ValueError, match=r"^no readback of \['value_pool'\]$"):
        compare_runs(rollout, policy, compare=pytest.fail)
    policy = replace(policy, operators=operators)
    assert compare_runs(rollout, policy, lambda *_: "difference") == "difference"
