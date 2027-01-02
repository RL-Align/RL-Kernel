# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict CUDA profile: what a record holds, and each wrong run that the check must refuse.

The CPU tests use a stand-in profile. The GPU tests run on every card with an entry.
"""

import contextlib
import dataclasses
import importlib.metadata
import json
import os
import re
import subprocess

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from rl_engine.models.longcat_video_avatar.flash_attention import (
    flash_attention,
    flash_attention_varlen,
)
from rl_engine.validation.models.longcat_video_avatar import strict_profile
from rl_engine.validation.models.longcat_video_avatar.strict_profile import (
    RunRecord,
    StrictProfileError,
    check_memory,
    check_strict_run,
    check_vendor_attention,
    current_profile_id,
    load_profiles,
    read_flags,
    read_identity,
    record_run,
    strict_environment,
)

RTX_PRO_6000 = "longcat-video-avatar-1.6-bf16-rtx-pro-6000-blackwell-server-v1"
FORWARD = "flash_attn::_flash_attn_forward"
BACKWARD = "flash_attn::_flash_attn_backward[deterministic]"
VARLEN = "flash_attn::_flash_attn_varlen_forward"
VARLEN_BACKWARD = "flash_attn::_flash_attn_varlen_backward[deterministic]"
# Written out by hand, so that a wrong route or dtype in the JSON fails here.
DIT = {
    "aten::addmm": ["bfloat16", "float32"],
    "aten::convolution": ["bfloat16"],
    "aten::convolution_backward": ["bfloat16"],
    "aten::mm": ["bfloat16", "float32"],
    "aten::native_layer_norm": ["bfloat16", "float32"],
    "aten::native_layer_norm_backward": ["bfloat16+float32", "float32"],
    FORWARD: ["bfloat16"],
    BACKWARD: ["bfloat16+float32"],
    VARLEN: ["bfloat16"],
    VARLEN_BACKWARD: ["bfloat16+float32"],
}
FLAGS = {
    "tf32": False,
    "cudnn_tf32": False,
    "float32_matmul_precision": "highest",
    "bf16_reduced_precision_reduction": False,
    "deterministic": True,
    "deterministic_warn_only": False,
    "cudnn_enabled": True,
    "cudnn_deterministic": True,
    "cudnn_benchmark": False,
    "cublas_workspace_config": ":4096:8",
    "nvidia_tf32_override": "unset",
    "blas_library": "Cublas",
    "torch_cudnn_v8_api_disabled": "unset",
}
MEMORY = {
    "rank": 0,
    "world_size": 1,
    "peak_allocated_gib": 2.0,
    "peak_reserved_gib": 3.0,
    "total_gib": 94.0,
}


def refused(text):
    return pytest.raises(StrictProfileError, match=re.escape(text))


# --- The registered card ---


def test_registered_profile():
    profile = load_profiles()[RTX_PRO_6000]
    assert profile["identity"] == {
        "device_kind": "cuda",
        "device_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        "compute_capability": "12.0",
        "driver": "580.105.08",
        "torch_version": "2.7.1+cu128",
        "cuda_version": "12.8",
        "flash_attn_version": "2.7.4.post1",
    }
    assert profile["components"]["dit"] == DIT
    assert [row["rank"] for row in profile["memory"]] == [0]


@pytest.fixture
def entries(monkeypatch, tmp_path):
    """Return a function that registers profiles in a temporary file."""

    def register(value):
        path = tmp_path / "profiles.json"
        path.write_text(value if isinstance(value, str) else json.dumps(value))
        monkeypatch.setattr(strict_profile, "PROFILES", path)

    return register


def test_every_entry_is_complete():
    for profile in load_profiles().values():
        assert set(profile) == {"identity", "components", "memory"}
        assert set(profile["identity"]) == set(read_identity(torch.device("cpu")))
        for row in profile["memory"]:
            assert row.pop("workload")
            check_memory(row)


def test_an_entry_is_enough_and_a_wrong_one_refuses(entries):
    """Another card needs only an entry. A gap in one refuses the run instead of passing it."""
    text = strict_profile.PROFILES.read_text()
    good = json.loads(text)[RTX_PRO_6000]
    identity = {**good["identity"], "device_name": "Other GPU", "compute_capability": "8.9"}
    record = make_record(profile_id="other", identity=identity)
    entries({"other": {**good, "identity": identity}})
    check(record, profile_id="other")
    for change in (
        {"identity": good["identity"]},
        {"identity": {k: v for k, v in identity.items() if k != "driver"}},
        {"components": {}},
        {"components": {"dit": {}}},
        {"components": {"dit": {**DIT, FORWARD: []}}},
        {"components": {"dit": {**DIT, FORWARD: "bfloat16"}}},
    ):
        entries({"other": {**good, "identity": identity, **change}})
        with pytest.raises(StrictProfileError):
            check(record, profile_id="other")
    body = json.dumps(good)
    entries(f'{{"a": {body}, "a": {body}}}')
    with pytest.raises(ValueError, match="duplicate"):
        load_profiles()


# --- A record, field by field ---


def make_record(**changes):
    fields = {
        "profile_id": RTX_PRO_6000,
        "component": "dit",
        "run_id": "a" * 32,
        "identity": dict(load_profiles()[RTX_PRO_6000]["identity"]),
        "flags": {**FLAGS, "autocast": "float32+none", "torch_compile": False},
        "routes": {"aten::add": 4, "aten::addmm": 6, FORWARD: 3, BACKWARD: 3},
        "dtypes": {
            "aten::add": ["float32"],
            "aten::addmm": ["bfloat16", "float32"],
            FORWARD: ["bfloat16"],
            BACKWARD: ["bfloat16+float32"],
        },
        "memory": dict(MEMORY),
    }
    return RunRecord.seal(**{**fields, **changes})


REQUIRED = {FORWARD: 3, BACKWARD: 3}


def check(record, profile_id=RTX_PRO_6000, component="dit", required=REQUIRED):
    check_strict_run(record, profile_id, component, required=required)


def test_valid_record_passes_also_from_json():
    record = make_record()
    check(record)
    loaded = RunRecord.from_json(record.to_json())
    check(loaded)
    assert loaded.digest == record.digest


@pytest.mark.parametrize("name", list(FLAGS))
def test_each_flag(name):
    good = make_record()
    value = FLAGS[name]
    wrong = [not value, int(value), f"{value}+{not value}"] if type(value) is bool else ["high"]
    for bad in wrong:
        with refused(f"flags.{name} is {bad!r}, expected {value!r}"):
            check(make_record(flags={**good.flags, name: bad}))
    with refused(name):
        check(make_record(flags={k: v for k, v in good.flags.items() if k != name}))


def test_autocast_and_compile_are_refused():
    flags = make_record().flags
    for value in ("none", "float32"):
        check(make_record(flags={**flags, "autocast": value}))
    for value in ("bfloat16", "bfloat16+none", "float16", ""):
        with refused("flags.autocast"):
            check(make_record(flags={**flags, "autocast": value}))
    for value in (True, "False+True"):
        with refused("flags.torch_compile"):
            check(make_record(flags={**flags, "torch_compile": value}))


@pytest.mark.parametrize("name", list(load_profiles()[RTX_PRO_6000]["identity"]))
def test_each_identity_field(name):
    identity = dict(load_profiles()[RTX_PRO_6000]["identity"])
    with refused(f"identity.{name} is 'other', expected '{identity[name]}'"):
        check(make_record(identity={**identity, name: "other"}))


def test_identity_names_the_flash_attn_build(monkeypatch):
    """Two builds of one release differ only in the local part of the wheel's version."""
    builds = {"flash-attn": "2.8.4+cu130torch2110"}
    monkeypatch.setattr(importlib.metadata, "version", builds.__getitem__)
    assert read_identity(torch.device("cpu"))["flash_attn_version"] == "2.8.4+cu130torch2110"


def test_identity_without_flash_attn(monkeypatch):
    def missing(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    assert read_identity(torch.device("cpu"))["flash_attn_version"] == "none"


def test_unapproved_route_is_named():
    good = make_record()
    for route in (
        "aten::_scaled_dot_product_attention_math",
        "aten::_scaled_dot_product_flash_attention",
        "aten::_transformer_encoder_layer_fwd",
        "aten::bmm",
        "aten::baddbmm",
        "aten::addmv",
        "aten::dot",
        "aten::_addmm_activation",
        "aten::mkldnn_linear",
        "aten::_softmax",
        "aten::_fused_rms_norm",
        "aten::native_group_norm",
        "aten::native_batch_norm",
        "aten::instance_norm",
        "aten::mkldnn_convolution",
        "flash_attn::_flash_attn_backward[nondeterministic]",
        "xformers::efficient_attention_forward",
    ):
        with refused(f"route {route} with"):
            check(
                make_record(
                    routes={**good.routes, route: 1},
                    dtypes={**good.dtypes, route: ["bfloat16"]},
                )
            )
    # Operators without a choice of kernel are recorded and not refused.
    check(make_record(routes={**good.routes, "aten::tanh": 1}))


def test_dtypes_per_route():
    good = make_record()
    for route, dtype in (
        (FORWARD, "float16"),
        ("aten::addmm", "float64"),
        ("aten::addmm", "bfloat16+float32"),
        (BACKWARD, "bfloat16"),
    ):
        with refused(f"route {route} with ['{dtype}']"):
            check(make_record(dtypes={**good.dtypes, route: [dtype]}))
    norm = "aten::native_layer_norm"
    with refused(f"route {norm} with ['float64']"):
        routes, dtypes = {**good.routes, norm: 1}, {**good.dtypes, norm: ["float64"]}
        check(make_record(routes=routes, dtypes=dtypes))
    with refused("addmm"):
        check(make_record(dtypes={k: v for k, v in good.dtypes.items() if k != "aten::addmm"}))


def test_required_counts_are_exact():
    good = make_record()
    for required in ({}, {FORWARD: 3}, {FORWARD: 4, BACKWARD: 3}, {**REQUIRED, VARLEN: 1}):
        with refused("flash_attn"):
            check(good, required=required)
    with refused("aten::addmm ran 6 times, expected 7"):
        check(good, required={**REQUIRED, "aten::addmm": 7})
    check(good, required={**REQUIRED, "aten::addmm": 6})


def test_other_runs_are_refused(entries):
    good = make_record()
    with refused("no operator"):
        check(make_record(routes={}, dtypes={}), required={})
    # Another profile or component, also when both have the same content.
    text = json.loads(strict_profile.PROFILES.read_text())[RTX_PRO_6000]
    text["components"]["text"] = text["components"]["dit"]
    entries({RTX_PRO_6000: text, "other": text})
    with refused("profile_id"):
        check(good, profile_id="other")
    with refused("component"):
        check(good, component="text")
    with refused("component"):
        check(make_record(component="vae"), component="vae")
    with refused("not registered"):
        check(make_record(profile_id="unknown"), profile_id="unknown")


def test_edited_record_is_refused():
    good = make_record()
    with refused("digest"):
        check(dataclasses.replace(good, memory={**MEMORY, "peak_allocated_gib": 1.0}))
    good.routes["aten::addmm"] = 1
    with refused("digest"):
        check(good)
    value = make_record().to_dict()
    for change in ({"digest": ""}, {"run_id": "b" * 32}):
        with refused("digest"):
            check(RunRecord.from_json(json.dumps({**value, **change})))
    for wrong in ({**value, "extra": 1}, {k: v for k, v in value.items() if k != "memory"}, []):
        with refused("record"):
            RunRecord.from_json(json.dumps(wrong))


def test_memory_record():
    check(make_record(memory={**MEMORY, "rank": 3, "world_size": 4}))
    for change in (
        {"rank": 1},
        {"rank": -1},
        {"rank": 0.0},
        {"world_size": True},
        {"peak_allocated_gib": 0.0},
        {"peak_allocated_gib": 3.5},
        {"peak_reserved_gib": 95.0},
        {"peak_reserved_gib": "3"},
    ):
        with refused("memory"):
            check(make_record(memory={**MEMORY, **change}))
    for name in ("peak_allocated_gib", "peak_reserved_gib", "total_gib"):
        with refused("memory"):
            check_memory({**MEMORY, name: float("nan")})
    for name in MEMORY:
        with refused("memory"):
            check(make_record(memory={k: v for k, v in MEMORY.items() if k != name}))


def test_memory_belongs_to_its_rank(monkeypatch):
    def ranks():
        memory = strict_profile._read_memory()
        return memory["rank"], memory["world_size"]

    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    assert ranks() == (0, 1)
    monkeypatch.setenv("RANK", "2")
    monkeypatch.setenv("WORLD_SIZE", "4")
    assert ranks() == (2, 4)
    for name, value in (("is_initialized", True), ("get_rank", 5), ("get_world_size", 8)):
        monkeypatch.setattr(torch.distributed, name, lambda value=value: value)
    assert ranks() == (5, 8)


# --- The recorder, on the CPU with a stand-in profile ---


@pytest.fixture
def cpu_profile(entries, monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    for name in ("NVIDIA_TF32_OVERRIDE", "TORCH_CUDNN_V8_API_DISABLED"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(strict_profile, "_read_memory", lambda: dict(MEMORY))
    components = {"dit": {route: DIT[route] for route in ("aten::mm", "aten::addmm")}}
    entry = {"identity": read_identity(), "components": components, "memory": []}
    entries({"cpu": entry})
    return "cpu"


def run_cpu(call, required=None):
    with strict_environment("cpu"), record_run("cpu", "dit") as run:
        call()
    check_strict_run(run.record, "cpu", "dit", required=required or {})
    return run.record


def weights(dtype=torch.float32):
    return torch.ones(4, 4, dtype=dtype)


def test_recorder_counts_routes_and_dtypes(cpu_profile):
    x = weights().requires_grad_()

    def call():
        torch.addmm(weights(), x, weights()).sum().backward()
        torch.mm(weights(torch.bfloat16), weights(torch.bfloat16))
        weights().addmm_(weights(), weights())  # counts as the same route

    record = run_cpu(call, {"aten::addmm": 2, "aten::mm": 2})
    assert record.dtypes["aten::addmm"] == ["float32"]
    assert record.dtypes["aten::mm"] == ["bfloat16", "float32"]
    assert record.flags == {**FLAGS, "autocast": "none", "torch_compile": False}
    assert record.routes["aten::sum"] == 1


def test_recorder_reads_every_tensor_argument(cpu_profile):
    def call():
        torch.cat([weights(), weights(torch.float64)])  # a list
        torch.add(weights(), weights(), out=weights(torch.float64))  # a keyword
        torch.mm(weights(), weights())

    record = run_cpu(call)
    assert record.dtypes["aten::cat"] == record.dtypes["aten::add"] == ["float32+float64"]


def test_each_run_has_its_own_id(cpu_profile):
    def call():
        torch.mm(weights(), weights())

    record = run_cpu(call)
    assert run_cpu(call).run_id != record.run_id


def test_recorder_refuses_other_routes(cpu_profile):
    q = torch.ones(1, 2, 4, 8)

    def handwritten():
        torch.mm(torch.softmax(torch.mm(q[0, 0], q[0, 0].t()), -1), q[0, 0])

    def compiled():
        torch.compile(lambda x: x @ x, backend="eager")(weights())

    def sdpa_math():
        with sdpa_kernel(SDPBackend.MATH):
            F.scaled_dot_product_attention(q, q, q)

    for call, name in (
        (lambda: torch.bmm(q[0], q[0].mT), "aten::bmm"),
        (lambda: torch.einsum("bqd,bkd->bqk", q[0], q[0]), "aten::bmm"),
        (sdpa_math, "aten::(bmm|_scaled_dot_product_attention_math)"),
        (lambda: F.scaled_dot_product_attention(q, q, q), "aten::.*attention"),
        (handwritten, "aten::_softmax"),
        (lambda: torch.mm(weights(torch.float64), weights(torch.float64)), "aten::mm.*float64"),
        (compiled, "flags.torch_compile"),
        (lambda: None, "no operator"),
    ):
        with pytest.raises(StrictProfileError, match=name):
            run_cpu(call)


def test_compiled_backward_is_refused(cpu_profile):
    x = weights().requires_grad_()
    with strict_environment("cpu"):
        output = torch.compile(lambda x: x @ x, backend="aot_eager")(x)
    with refused("flags.torch_compile"):
        run_cpu(output.sum().backward)


def test_function_excluded_from_compiling_passes(cpu_profile):
    run_cpu(torch.compiler.disable(lambda: torch.mm(weights(), weights())))


def test_listed_operators_decide_the_device(cpu_profile):
    elsewhere = torch.ones(3, device="meta")
    run_cpu(lambda: (elsewhere + 1, torch.mm(weights(), weights())))
    with refused("identity.device_kind is 'meta'"):
        run_cpu(lambda: elsewhere + 1)
    with refused("identity.device_kind is 'meta'"):  # a CPU scalar is only a number
        run_cpu(lambda: elsewhere * torch.tensor(2.0))


def test_recorder_sees_inside_composite_operators(cpu_profile):
    """Under inference_mode PyTorch hands linear and matmul over as a whole."""

    @torch.inference_mode()
    def call(dims):
        F.linear(torch.ones(*dims, 4), weights())

    record = run_cpu(lambda: call((2,)))
    assert record.routes["aten::mm"] == 1

    @torch.inference_mode()
    def batched():
        torch.matmul(torch.ones(2, 4, 4), torch.ones(2, 4, 4))

    with refused("aten::bmm"):
        run_cpu(batched)


@pytest.fixture
def standin():
    """A kernel outside aten with a ``deterministic`` argument, as FlashAttention's backward."""
    library = torch.library.Library("longcat_standin", "DEF")
    library.define("kernel(Tensor x, bool deterministic) -> Tensor")
    library.impl("kernel", lambda x, deterministic: x.clone(), "CompositeExplicitAutograd")
    yield torch.ops.longcat_standin.kernel
    library._destroy()


@pytest.fixture
def failing():
    def fail(x):
        raise NotImplementedError

    library = torch.library.Library("longcat_failing", "DEF")
    library.define("kernel(Tensor x) -> Tensor")
    library.impl("kernel", fail, "CompositeExplicitAutograd")
    yield torch.ops.longcat_failing.kernel
    library._destroy()


def test_deterministic_argument_is_part_of_the_route(cpu_profile, entries, standin):
    route = "longcat_standin::kernel[deterministic]"
    entry = json.loads(strict_profile.PROFILES.read_text())["cpu"]
    entry["components"]["dit"][route] = ["float32"]
    entries({"cpu": entry})
    run_cpu(lambda: standin(weights(), True), {route: 1})
    run_cpu(lambda: standin(weights(), deterministic=True), {route: 1})
    with refused("longcat_standin::kernel[nondeterministic]"):
        run_cpu(lambda: standin(weights(), False))


def test_flag_changed_inside_the_run(cpu_profile):
    def around(operator):
        torch.backends.cudnn.allow_tf32 = True
        operator()
        torch.backends.cudnn.allow_tf32 = False

    def flip_at_the_end():
        torch.mm(weights(), weights())
        torch.use_deterministic_algorithms(False)

    for call, name in (
        (lambda: around(lambda: torch.mm(weights(), weights())), "cudnn_tf32"),
        (lambda: around(lambda: weights().index_add_(0, torch.arange(4), weights())), "cudnn_tf32"),
        (flip_at_the_end, "deterministic"),
    ):
        with refused(f"flags.{name} is 'False+True'"):
            run_cpu(call)
    with strict_environment("cpu"):
        torch.backends.cudnn.benchmark = True
        with record_run("cpu", "dit") as run:  # wrong at the start, before any operator
            torch.backends.cudnn.benchmark = False
            torch.mm(weights(), weights())
    with refused("flags.cudnn_benchmark is 'False+True'"):
        check_strict_run(run.record, "cpu", "dit", required={})


def test_each_flag_is_read_from_the_run(cpu_profile):
    wrong = {name: not value for name, value in FLAGS.items() if type(value) is bool}
    wrong |= {"float32_matmul_precision": "high"}
    del wrong["tf32"]  # follows the precision
    if torch.version.cuda:  # a CPU build has no cuBLASLt
        wrong["blas_library"] = "Cublaslt"
    for name, value in wrong.items():
        with strict_environment("cpu"):
            strict_profile._write_flags({**FLAGS, name: value})
            with record_run("cpu", "dit") as run:
                torch.mm(weights(), weights())
        assert run.record.flags[name] == value
        assert run.record.flags["tf32"] is (name == "float32_matmul_precision")
        with refused(f"flags.{name} is {value!r}"):
            check_strict_run(run.record, "cpu", "dit", required={})


def test_cudnn_switched_off(cpu_profile):
    """Another kernel then runs under the same operator name."""
    before = torch.backends.cudnn.enabled
    try:
        torch.backends.cudnn.enabled = False
        with record_run("cpu", "dit") as run:
            torch.mm(weights(), weights())
        assert run.record.flags["cudnn_enabled"] is False
        run_cpu(lambda: torch.mm(weights(), weights()))  # strict_environment switches it on
        assert torch.backends.cudnn.enabled is False
    finally:
        torch.backends.cudnn.enabled = before


def test_failed_call_does_not_count(cpu_profile, entries, failing):
    """A caller that catches the error may have used a kernel that leaves no trace."""
    route = "longcat_failing::kernel"
    entry = json.loads(strict_profile.PROFILES.read_text())["cpu"]
    entry["components"]["dit"][route] = ["float32"]
    entries({"cpu": entry})

    def switch():
        with pytest.raises(NotImplementedError):  # the caller gets the error
            failing(weights())

    for required in ({route: 1}, {route: 0}):
        with refused(f"route {route}[failed]"):
            run_cpu(switch, required)

    def wrong_shapes():
        with pytest.raises(RuntimeError):
            torch.mm(weights(), torch.ones(3, 3))

    with refused("route aten::mm[failed]"):
        run_cpu(wrong_shapes)


@contextlib.contextmanager
def cuda_autocast(dtype):
    """What ``torch.autocast("cuda")`` sets, also on a machine without CUDA."""
    before = torch.get_autocast_dtype("cuda")
    torch.set_autocast_enabled("cuda", True)
    torch.set_autocast_dtype("cuda", dtype)
    try:
        yield
    finally:
        torch.set_autocast_enabled("cuda", False)
        torch.set_autocast_dtype("cuda", before)


class AutocastBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x * 2

    @staticmethod
    def backward(ctx, gradient):
        with cuda_autocast(torch.bfloat16):
            return torch.mm(gradient, gradient)


@torch.jit.script
def scripted(x):
    return torch.mm(x, x)


def test_autocast_is_seen_at_each_operator(cpu_profile):
    def without_torch_function():
        with torch._C.DisableTorchFunction():
            torch.mm(weights(), weights())

    @torch.inference_mode()
    def composite():
        F.linear(weights(), weights())

    for call in (
        without_torch_function,
        composite,
        lambda: scripted(weights()),
        lambda: torch.ops.aten.mm(weights(), weights()),
    ):
        with refused("flags.autocast is 'bfloat16'"), cuda_autocast(torch.bfloat16):
            run_cpu(call)
        with cuda_autocast(torch.float32):
            assert run_cpu(call).flags["autocast"] == "float32"
    x = weights().requires_grad_()
    with refused("flags.autocast is 'bfloat16+none'"):
        run_cpu(lambda: AutocastBackward.apply(x).sum().backward())


def test_failed_or_running_block_has_no_record(cpu_profile):
    with pytest.raises(ZeroDivisionError), record_run("cpu", "dit") as run:
        torch.mm(weights(), weights())
        with refused("no record"):
            print(run.record)
        raise ZeroDivisionError
    with refused("no record"):
        print(run.record)
    with refused("component"), record_run("cpu", "vae"):
        pass


def test_environment_sets_checks_and_restores(cpu_profile, entries, monkeypatch):
    before = read_flags()
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    if torch.version.cuda:  # a CPU build has no cuBLASLt
        torch.backends.cuda.preferred_blas_library("cublaslt")
    outside = read_flags()
    try:
        with pytest.raises(ZeroDivisionError), strict_environment("cpu"):
            assert read_flags() == FLAGS
            raise ZeroDivisionError
        assert read_flags() == outside
        for config in ("garbage", ":16:8", None):
            if config is None:
                monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")
            else:
                monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", config)
            with refused("cublas_workspace_config"), strict_environment("cpu"):
                pass
            assert {**read_flags(), "cublas_workspace_config": ":4096:8"} == outside
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        for name in ("NVIDIA_TF32_OVERRIDE", "TORCH_CUDNN_V8_API_DISABLED"):
            monkeypatch.setenv(name, "1")
            with refused(f"{name.lower()} is '1'"), strict_environment("cpu"):
                pass
            assert read_flags() == {**outside, name.lower(): "1"}
            monkeypatch.delenv(name)
    finally:
        torch.set_float32_matmul_precision(before["float32_matmul_precision"])
        torch.backends.cudnn.benchmark = before["cudnn_benchmark"]
        torch.backends.cuda.preferred_blas_library(before["blas_library"].lower())


def test_unlisted_card_gets_a_hint(cpu_profile, entries):
    assert current_profile_id() == "cpu"
    entry = json.loads(strict_profile.PROFILES.read_text())["cpu"]
    entries({"a": entry, "b": entry})
    with refused("2 profiles"):
        current_profile_id()
    for name, value in entry["identity"].items():
        entries({"cpu": {**entry, "identity": {**entry["identity"], name: "other"}}})
        with refused("strict_probe --propose"):
            current_profile_id()
        with refused(f"identity.{name} is {value!r}, expected 'other'"), strict_environment("cpu"):
            pass


# --- The vendor model's switches ---


def attention_module(**flags):
    module = torch.nn.Module()
    for name, value in {"enable_flashattn2": True, "enable_flashattn3": False, **flags}.items():
        setattr(module, name, value)
    return module


def test_vendor_attention_switches():
    def model(**flags):
        blocks = [attention_module(enable_bsa=False, enable_xformers=False) for _ in range(48)]
        blocks[17] = attention_module(**flags)
        return torch.nn.ModuleDict({"blocks": torch.nn.ModuleList(blocks)})

    check_vendor_attention(model())
    for name in ("enable_flashattn3", "enable_xformers", "enable_bsa", "enable_new_route"):
        with refused(f"blocks.17.{name} is True"):
            check_vendor_attention(model(**{name: True}))
    with refused("blocks.17.enable_flashattn2 is False"):
        check_vendor_attention(model(enable_flashattn2=False))
    with refused("no attention"):
        check_vendor_attention(torch.nn.Linear(2, 2))


# --- On a registered card ---


@pytest.fixture
def card():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":  # cuBLAS has read it by now
        pytest.skip("start pytest with CUBLAS_WORKSPACE_CONFIG=:4096:8")
    try:
        return current_profile_id()
    except StrictProfileError as error:
        pytest.skip(str(error))


def qkv(dtype=torch.bfloat16):
    generator = torch.Generator().manual_seed(1210)
    return [
        torch.randn(2, n, 4, 64, generator=generator).to("cuda", dtype).requires_grad_()
        for n in (96, 32, 32)
    ]


def backward(output):
    output.float().square().sum().backward()


def run_card(card, call, required):
    with strict_environment(card), record_run(card, "dit") as run:
        call()
    check_strict_run(run.record, card, "dit", required=required)
    return run.record


def test_record_reads_the_runtime(card):
    q, k, v = qkv()
    before = torch.cuda.memory_allocated() / 2**30
    freed = torch.empty(2**30, dtype=torch.uint8, device="cuda")
    del freed  # a peak before the run, which the record must not include
    record = run_card(card, lambda: backward(flash_attention(q, k, v)), {FORWARD: 1, BACKWARD: 1})
    smi = ["nvidia-smi", "--query-gpu=driver_version,name", "--format=csv,noheader"]
    cards = subprocess.run(smi, capture_output=True, text=True, check=True).stdout.splitlines()
    assert f"{record.identity['driver']}, {record.identity['device_name']}" in cards
    assert record.identity["torch_version"] == torch.__version__
    assert record.identity["flash_attn_version"] == importlib.metadata.version("flash-attn")
    assert record.dtypes[FORWARD] == ["bfloat16"]
    # The peak covers what is still allocated from before the run, and at least the output.
    peak = record.memory["peak_allocated_gib"]
    assert before + q.nbytes / 2**30 <= peak < before + 1
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    assert (record.memory["total_gib"], record.memory["world_size"]) == (total, 1)


def test_flash_attention_route(card):
    """A call that leaves the approved route is refused and named."""
    flash_attn = pytest.importorskip("flash_attn")
    q, k, v = qkv()

    def sdpa(backend):
        with sdpa_kernel(backend):
            backward(F.scaled_dot_product_attention(*(x.transpose(1, 2) for x in (q, k, v))))

    packed = [x[0] for x in (q, k, v)]
    run_card(
        card,
        lambda: backward(flash_attention_varlen(*packed, [96], [32])),
        {VARLEN: 1, VARLEN_BACKWARD: 1},
    )

    def failed_call():
        wide = torch.ones(1, 8, 1, 264, device="cuda", dtype=torch.bfloat16)
        with pytest.raises(RuntimeError):  # FlashAttention refuses more than 256
            flash_attention(wide, wide, wide)

    for call, name in (
        (failed_call, "_flash_attn_forward[failed]"),
        (
            lambda: backward(flash_attn.flash_attn_func(q, k, v)),
            "_flash_attn_backward[nondeterministic]",
        ),
        (lambda: sdpa(SDPBackend.MATH), "aten::"),
        (lambda: sdpa(SDPBackend.FLASH_ATTENTION), "aten::_scaled_dot_product_flash_attention"),
        (lambda: flash_attn.flash_attn_func(q.half(), k.half(), v.half()), "float16"),
    ):
        with refused(name):
            run_card(card, call, {FORWARD: 1, BACKWARD: 1})


def test_autocast_around_the_run(card):
    x, weight = torch.randn(2, 8, 8, device="cuda").unbind()

    def call(dtype):
        with torch.autocast("cuda", dtype=dtype):
            torch.mm(x, weight)

    assert run_card(card, lambda: call(torch.float32), {}).flags["autocast"] == "float32"
    with refused("flags.autocast is 'bfloat16'"):
        run_card(card, lambda: call(torch.bfloat16), {})


def test_flag_around_a_nondeterministic_operator(card):
    x, index = torch.randn(64, 64, device="cuda"), torch.zeros(64, dtype=torch.int64, device="cuda")

    def call():
        torch.mm(x, x)
        torch.use_deterministic_algorithms(False)
        torch.zeros(4, 64, device="cuda").index_add_(0, index, x)
        torch.use_deterministic_algorithms(True)

    with refused("flags.deterministic is 'False+True'"):
        run_card(card, call, {})


def test_tensor_on_the_cpu(card):
    with refused("identity.compute_capability is 'none'"):
        run_card(card, lambda: torch.mm(weights(), weights()), {})


def test_another_card_than_the_current_one(card, monkeypatch):
    x = torch.ones(4, 4, device="cuda")
    with refused("the run used cuda:0"), record_run(card, "dit"):
        torch.mm(x, x)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)


def test_vendor_block(card, monkeypatch):
    """One pinned block, forward and backward, stays on the list with our deterministic calls."""
    flash_attn = pytest.importorskip("flash_attn")
    vendor = pytest.importorskip("longcat_video.modules.avatar.longcat_video_dit_avatar")
    config = dict(hidden_size=128, num_heads=2, caption_channels=64, adaln_tembed_dim=64)
    config |= dict(frequency_embedding_size=64, cp_split_hw=(1, 1), text_tokens_zero_pad=True)
    config |= dict(audio_block=5, audio_channel=32, intermediate_dim=64, output_dim=64)
    with torch.random.fork_rng():
        torch.manual_seed(17)
        dit = vendor.LongCatVideoAvatarTransformer3DModel(depth=1, enable_flashattn2=True, **config)
    dit = dit.cuda().bfloat16()
    check_vendor_attention(dit)
    dit.enable_bsa()
    with refused("blocks.0.attn.enable_bsa is True"):
        check_vendor_attention(dit)
    dit.disable_bsa()
    generator = torch.Generator().manual_seed(1210)

    def sample(*shape):
        return torch.randn(*shape, generator=generator).cuda()

    latents, text = sample(1, 16, 3, 16, 16), sample(1, 1, 16, 64).bfloat16()
    audio, mask = sample(1, 9, 5, 5, 32), torch.ones(1, 16, dtype=torch.int64).cuda()
    timestep = torch.tensor([[0.0, 875.0, 875.0]]).cuda()

    def call():
        output = dit(latents, timestep, text, mask, num_cond_latents=1, audio_embs=audio)
        backward(output)

    counts = {FORWARD: 3, BACKWARD: 3, VARLEN: 1, VARLEN_BACKWARD: 1}
    with refused("backward[nondeterministic]"):
        run_card(card, call, counts)

    plain, varlen = flash_attn.flash_attn_func, flash_attn.flash_attn_varlen_func
    for name, function in (("flash_attn_func", plain), ("flash_attn_varlen_func", varlen)):
        monkeypatch.setattr(
            flash_attn, name, lambda *a, f=function, **kw: f(*a, deterministic=True, **kw)
        )
    record = run_card(card, call, counts)
    assert set(DIT) == {route for route in record.routes if route in DIT}

    # A kernel that the dispatcher does not see leaves only a wrong count.
    monkeypatch.setattr(flash_attn, "flash_attn_func", lambda q, k, v, **kw: q + v.sum())
    with refused("ran 0 times, expected 3"):
        run_card(card, call, counts)
