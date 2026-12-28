# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from collections import Counter
from dataclasses import replace

import pytest

from rl_engine.models.qwen_image21 import strict_backend_profile as strict
from rl_engine.models.qwen_image21.trajectory import TrajectoryMismatch
from tests.models.qwen_image21.test_trajectory import record  # noqa: F401

PREFIX = {
    "text_rmsnorm": 1,
    "rope_table": 1,
    "token_linear": 3,
    "block_causal_attention_text": 2,
}
ODE = {"token_linear": 2, "block_causal_attention_target": 1, "ode_step": 1}
SDE = {"token_linear": 2, "block_causal_attention_target": 1, "sde_step": 1}
STEPS = [ODE, SDE] * 3
ARCHITECTURES = {"cuda": "sm90", "rocm": "gfx942"}
UNAPPROVED = {
    "kernel": "native.kernel",
    "dtype": "float32",
    "shape": (4096, 8192),
    "architecture": "sm80",
    "topology": "tp2",
    "compiled": True,
    "prefix_cache": "fp8_e4m3",
}


def launched(prefix_calls, step_calls, cached):
    """The operator of every call of a synthetic run: the prefix once if cached, else every step."""
    for index, step in enumerate(step_calls):
        if index == 0 or not cached:
            yield from Counter(prefix_calls).elements()
        yield from Counter(step).elements()


def make_profile(platform):
    kernels = {name: f"{platform}.{name}" for name in strict.QWEN_IMAGE21_OPERATORS}
    kernels["joined_linear_silu"] = f"{platform}.joined_linear_silu"
    return strict.StrictProfile("qi21-recipe", kernels, ARCHITECTURES[platform], "single")


def make_readback(platform, operator, cache, index=0):
    dtype, shapes = strict.QWEN_IMAGE21_OPERATORS[operator]
    state = strict.OperatorState(
        f"{platform}.{operator}",
        dtype,
        sorted(shapes)[index % len(shapes)],
        "cpu" if operator == "rope_table" else ARCHITECTURES[platform],
        "single",
        False,
        cache,
    )
    return strict.OperatorReadback(operator, state, state, False)


def make_readbacks(platform, cache, *, cached=None, prefix_calls=PREFIX, step_calls=STEPS):
    cached = cache != "off" if cached is None else cached
    calls = launched(prefix_calls, step_calls, cached)
    return [make_readback(platform, name, cache, index) for index, name in enumerate(calls)]


def make_run(records, readbacks, cache, prefix_calls=PREFIX, step_calls=STEPS):
    return strict.Run(records, lambda: readbacks, cache, prefix_calls, step_calls)


def change_call(readbacks, position, *sides, operator="token_linear", **changes):
    """Change the call of ``operator`` at ``position``; the others stay right."""
    index = [i for i, call in enumerate(readbacks) if call.operator == operator][position]
    call = readbacks[index]
    states = {side: replace(getattr(call, side), **changes) for side in sides}
    return [*readbacks[:index], replace(call, **states), *readbacks[index + 1 :]]


def rejected_runs():
    def changed(position, *sides, **changes):
        def case(platform):
            readbacks = make_readbacks(platform, "bfloat16")
            return {"readbacks": change_call(readbacks, position, *sides, **changes)}

        return case

    def with_readbacks(edit, cache="bfloat16"):
        return lambda platform: {"readbacks": edit(make_readbacks(platform, cache)), "cache": cache}

    def declared(cache="bfloat16", cached=None, **calls):
        def case(platform):
            readbacks = make_readbacks(platform, cache, cached=cached, **calls)
            return {"readbacks": readbacks, "cache": cache, **calls}

        return case

    def set_fallback(position, value):
        def edit(calls):
            calls[position] = replace(calls[position], fallback=value)
            return calls

        return with_readbacks(edit)

    both = ("requested", "actual")
    for where, position, operator in (
        ("first", 0, "text_rmsnorm"),
        ("second", 1, "rope_table"),
        ("last", -1, "sde_step"),
    ):
        for field, value in UNAPPROVED.items():
            change, message = {field: value}, rf"token_linear\.{field}: .* "
            yield f"{where}-{field}-requested", changed(position, *both, **change), (
                message + "requested, approved"
            )
            yield f"{where}-{field}-ran", changed(position, "actual", **change), message + "ran"
        yield f"{where}-fallback", set_fallback(position, True), (f"{operator}: fallback is True")
        yield f"{where}-fallback-unknown", set_fallback(position, None), (
            f"{operator}: fallback is None"
        )
    fp8_v = "fp8_e4m3_v"
    yield "fp8-v-requested", changed(-1, *both, prefix_cache=fp8_v), "prefix_cache"
    yield "fp8-v-ran", changed(-1, "actual", prefix_cache=fp8_v), "prefix_cache: 'fp8_e4m3_v' ran"

    def run_with_profile(cache, approved):
        def case(platform):
            profile = replace(make_profile(platform), prefix_cache=approved)
            return {**declared(cache)(platform), "profile": profile}

        return case

    for cache in ("fp8_e4m3", fp8_v):
        case = run_with_profile(cache, ("off", "bfloat16", cache))
        yield f"{cache}-in-profile", case, f"declared prefix_cache '{cache}'"
    yield "cache-not-in-profile", run_with_profile("bfloat16", ("off",)), "declared prefix_cache"
    yield "undeclared-state", changed(-1, *both, prefix_cache="off"), "'off' requested"

    def another_approved_shape(platform):
        shapes = sorted(strict.QWEN_IMAGE21_OPERATORS["token_linear"][1])
        readbacks = change_call(make_readbacks(platform, "bfloat16"), 0, *both, shape=shapes[0])
        return {"readbacks": change_call(readbacks, 0, "actual", shape=shapes[1])}

    yield "another-approved-shape-ran", another_approved_shape, r"shape: .* ran, .* requested"
    yield "kernel-missing", changed(-1, "actual", kernel=None), r"token_linear\.kernel: None ran"

    def table_from_gpu(platform):
        on_gpu = {"operator": "rope_table", "architecture": ARCHITECTURES[platform]}
        return changed(0, *both, **on_gpu)(platform)

    yield "rope-table-from-gpu", table_from_gpu, r"rope_table\.architecture: .* approved {'cpu'}"
    yield "linear-on-cpu", changed(0, *both, architecture="cpu"), "architecture: 'cpu' requested"

    def rope_on_cpu(platform):
        run = declared(step_calls=[{**SDE, "rope": 1}])(platform)
        on_cpu = {"operator": "rope", "architecture": "cpu"}
        return {**run, "readbacks": change_call(run["readbacks"], 0, *both, **on_cpu)}

    yield "rope-on-cpu", rope_on_cpu, r"rope\.architecture: 'cpu' requested"

    def unapproved_kernel(platform):
        kernels = dict(make_profile(platform).kernels)
        del kernels["token_linear"]
        readbacks = [
            (
                replace(
                    call,
                    requested=replace(call.requested, kernel=None),
                    actual=replace(call.actual, kernel=None),
                )
                if call.operator == "token_linear"
                else call
            )
            for call in make_readbacks(platform, "bfloat16")
        ]
        profile = replace(make_profile(platform), kernels=kernels)
        return {"readbacks": readbacks, "profile": profile}

    yield "profile-without-kernel", unapproved_kernel, "token_linear: .* no kernel"

    def outside(calls):
        return [*calls, replace(calls[-1], operator="joined_linear_silu")]

    yield "outside-run", with_readbacks(outside), "joined_linear_silu: not an operator of this run"
    joined = {**PREFIX, "joined_linear_silu": 1}

    def outside_table(platform):
        calls = make_readbacks(platform, "bfloat16")
        return {"readbacks": outside(calls), "prefix_calls": joined}

    yield "outside-table", outside_table, "not in the operator table.*joined_linear_silu"

    yield "dropped-call", with_readbacks(lambda calls: calls[:-1]), "missing {'sde_step': 1}"
    yield "extra-call", with_readbacks(lambda c: [*c, c[-1]]), "extra {'sde_step': 1}"

    def swapped(platform):
        calls = make_readbacks(platform, "bfloat16")
        return {"readbacks": [*calls[:-1], make_readback(platform, "ode_step", "bfloat16")]}

    yield "swapped-call", swapped, "missing {'sde_step': 1}, extra {'ode_step': 1}"
    yield "no-calls", with_readbacks(lambda calls: []), "missing .*attention_text"
    yield "first-calls-only", with_readbacks(
        lambda calls: list({call.operator: call for call in calls}.values())
    ), "missing .*token_linear"
    yield "cached-counts-declared-off", declared("off", cached=True), "missing .*attention_text"
    yield "uncached-counts-declared-cached", declared(cached=False), "extra .*attention_text"
    yield "empty-prefix-calls", declared(prefix_calls={}), "prefix_calls must not be empty"

    def empty_steps(platform):
        readbacks = [
            make_readback(platform, name, "bfloat16") for name in Counter(PREFIX).elements()
        ]
        return {"readbacks": readbacks, "step_calls": []}

    yield "empty-step-calls", empty_steps, "step_calls must not be empty"
    yield "step-without-calls", declared(step_calls=[*STEPS, {}]), "a step declares no calls"

    def declared_only(**calls):
        return lambda platform: {"readbacks": make_readbacks(platform, "bfloat16"), **calls}

    zero = declared_only(prefix_calls={**PREFIX, "rope": 0})
    yield "zero-count", zero, "must be positive.*rope"
    negative = declared_only(step_calls=[{**ODE, "rope": -1}, {**SDE, "rope": 1}, *STEPS[2:]])
    yield "negative-count", negative, "must be positive.*rope"


@pytest.fixture
def no_comparison(monkeypatch):
    monkeypatch.setattr(
        strict, "compare_trajectories", lambda *_: pytest.fail("compared a rejected run")
    )


@pytest.mark.parametrize("platform", ["cuda", "rocm"])
def test_strict_run(record, platform):  # noqa: F811
    profile = make_profile(platform)
    recomputed = make_run([record], make_readbacks(platform, "off"), "off")
    cached = make_run([record], make_readbacks(platform, "bfloat16"), "bfloat16")
    assert strict.compare_runs(profile, recomputed, cached) is None
    other = {"topology": "tp2", "compiled": True}
    block = [
        replace(
            call,
            requested=replace(call.requested, **other),
            actual=replace(call.actual, **other),
        )
        for call in make_readbacks(platform, "off", step_calls=[SDE])
    ]
    profile = replace(profile, **other)
    strict.check_run(profile, block, prefix_cache="off", prefix_calls=PREFIX, step_calls=[SDE])


def test_operator_table():
    # Shapes: RFC #1475 section 2 and the pinned Diffusers transformer. Dtypes: section 3.
    heads, head_dim, latent, rank, timestep_channels = 32, 128, 64, 64, 256
    width = heads * head_dim
    ffn = 3 * width
    linear = {
        (timestep_channels, width),
        (latent, width),
        (width, latent),
        (width, width),
        (width, ffn),
        (width, 4 * width),
        (width, 2 * ffn),
        (ffn, width),
    }
    attention = ("bfloat16", {(heads, heads, head_dim)})
    latents = {((pixels // 16) ** 2, latent) for pixels in (512, 1024)}
    assert strict.QWEN_IMAGE21_OPERATORS == {
        "timestep_features": ("float32", {(timestep_channels,)}),
        "token_linear": ("bfloat16", linear),
        "rope_table": ("float32", {(head_dim,)}),
        "rope": ("float32", {(head_dim,)}),
        "qk_rmsnorm": ("float32", {(head_dim,)}),
        "text_rmsnorm": ("float32", {(width,)}),
        "gelu_tanh": ("bfloat16", {(width,)}),
        "swiglu": ("bfloat16", {(ffn,)}),
        "silu": ("bfloat16", {(width,)}),
        "block_modulation": ("bfloat16", {(width,)}),
        "modulated_norm": ("bfloat16", {(width,)}),
        "gated_residual": ("bfloat16", {(width,)}),
        "block_causal_attention_text": attention,
        "block_causal_attention_condition": attention,
        "block_causal_attention_target": attention,
        "lora_linear": (
            "bfloat16",
            {(width, rank, width), (width, rank, ffn), (width, rank, 2 * ffn), (ffn, rank, width)},
        ),
        "sde_step": ("float32", latents),
        "ode_step": ("bfloat16", latents),
    }


@pytest.mark.parametrize("side", ["expected", "actual"])
@pytest.mark.parametrize("platform", ["cuda", "rocm"])
@pytest.mark.parametrize(
    ("case", "message"),
    [pytest.param(case, message, id=name) for name, case, message in rejected_runs()],
)
def test_rejected_run(record, no_comparison, case, message, platform, side):  # noqa: F811
    parts = case(platform)
    profile = parts.pop("profile", make_profile(platform))
    bad = make_run([record], parts.pop("readbacks"), parts.pop("cache", "bfloat16"), **parts)
    good = make_run([record], make_readbacks(platform, "bfloat16"), "bfloat16")
    runs = {"expected": good, "actual": good, side: bad}
    with pytest.raises(ValueError, match=message):
        strict.compare_runs(profile, **runs)


@pytest.mark.parametrize("side", ["expected", "actual"])
@pytest.mark.parametrize("samples", ["other-profile-first", "other-profile-last", "no-samples"])
def test_rejected_records(record, no_comparison, samples, side):  # noqa: F811
    other = replace(record, profile_id="qi21-rocm")
    records, message = {
        "other-profile-first": ([other, record], "'qi21-rocm'"),
        "other-profile-last": ([record, other], "'qi21-rocm'"),
        "no-samples": ([], "no records"),
    }[samples]
    readbacks = make_readbacks("cuda", "bfloat16")
    good = make_run([record, record], readbacks, "bfloat16")
    runs = {"expected": good, "actual": good, side: make_run(records, readbacks, "bfloat16")}
    with pytest.raises(ValueError, match=message):
        strict.compare_runs(make_profile("cuda"), **runs)


def test_comparison(record):  # noqa: F811
    latents = record.latents.clone()
    latents[1] += 1
    readbacks = make_readbacks("cuda", "bfloat16")
    expected = make_run([record, record], readbacks, "bfloat16")
    actual = make_run([record, replace(record, latents=latents)], readbacks, "bfloat16")
    difference = strict.compare_runs(make_profile("cuda"), expected, actual)
    assert difference == TrajectoryMismatch("next_latent", 0, 1)
