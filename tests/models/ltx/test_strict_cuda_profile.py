# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the LTX-2.5 strict CUDA profile and its probes (RFC #1208 row 07).

``APPROVED`` is written out by hand, so a wrong entry in the profile table fails here. The GPU
tests need the approved card. To also test the vendor model, point ``LTX2_REF`` at a checkout of
Lightricks/LTX-2 at ``PINNED_COMMIT``.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils._python_dispatch import TorchDispatchMode

from rl_engine.models.ltx import strict_probe, strict_profile
from rl_engine.models.ltx.evidence import (
    REQUIRED_RUNTIME,
    ComponentIdentity,
    EvidenceError,
    EvidenceManifest,
    EvidenceTrace,
    ProfileIds,
    TensorRecord,
)
from rl_engine.models.ltx.strict_profile import (
    STRICT_PROFILES,
    OperatorRoute,
    StrictProfile,
    check_attention_pins,
    check_strict_run,
    pin_vendor_attention,
    profile_table,
    record_routes,
    strict_environment,
)
from rl_engine.runtime.registry import OpBackend, kernel_registry

PINNED_COMMIT = "c3a7efb18256cba2d76cc32f5b47811d7c9ad642"
PROFILE_ID = "ltx2.5-22b-dev-cuda-bf16-strict-rtx-pro-6000-bse-v1"
DEVICE_NAME = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
FLASH = "aten::_scaled_dot_product_flash_attention"
EFFICIENT = "aten::_scaled_dot_product_efficient_attention"
MATH = "aten::_scaled_dot_product_attention_math"
TRITON_GEMM = "rl_engine.kernels.ops.triton.matmul.det_gemm.TritonDetGemmOp"

ROUTES = {
    "linear": "aten::mm",
    "linear.backward": "aten::mm",
    "linear_bias": "aten::addmm",
    "linear_bias.backward": "aten::mm",
    "attention_unmasked": FLASH,
    "attention_unmasked.backward": f"{FLASH}_backward",
    "attention_masked": EFFICIENT,
    "attention_masked.backward": f"{EFFICIENT}_backward",
    "det_gemm": TRITON_GEMM,
    "det_gemm.backward": "triton_det_gemm",
    "rms_norm": "aten::_fused_rms_norm",
    "rms_norm.backward": "aten::_fused_rms_norm_backward",
    "layer_norm": "aten::native_layer_norm",
    "layer_norm.backward": "aten::native_layer_norm_backward",
}
FLAGS = {
    "torch_compile": False,
    "autocast": False,
    "tf32": False,
    "cudnn_tf32": False,
    "float32_matmul_precision": "highest",
    "bf16_reduced_precision_reduction": False,
    "deterministic": True,
    "deterministic_warn_only": False,
    "cudnn_deterministic": True,
    "cudnn_benchmark": False,
}
APPROVED = {
    "device_kind": "cuda",
    "device_name": DEVICE_NAME,
    "compute_capability": "12.0",
    "torch_version": "2.13.0+cu130",
    "cuda_version": "13.0",
    "driver": "580.105.08",
    "triton_version": "3.7.1",
    **FLAGS,
    "cublas_workspace_config": ":4096:8",
    **{f"route.{name}": route for name, route in ROUTES.items()},
    # The backward of det_gemm reports no dtype.
    **{f"dtype.{name}": "bfloat16" for name in ROUTES if name != "det_gemm.backward"},
    "compute_dtype": "bfloat16",
    "attention_route": FLASH,
    "max_batch_size": 1,
}

needs_newer_torch = pytest.mark.skipif(
    torch.__version__.startswith("2.4."), reason="needs a newer PyTorch than 2.4"
)
needs_approved_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_name() != DEVICE_NAME,
    reason=f"needs the approved GPU, {DEVICE_NAME}",
)
needs_no_gpu = pytest.mark.skipif(torch.cuda.is_available(), reason="covers a machine without CUDA")


@pytest.fixture(autouse=True)
def _cublas(monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def manifest(runtime, execution=PROFILE_ID, run_id="run") -> EvidenceManifest:
    return EvidenceManifest(
        schema_version="ltx-2.5-evidence-v1",
        case_id="synthetic",
        fixture_version="v1",
        split="calibration",
        seed=0,
        run_id=run_id,
        producer="native",
        entry_point="operator",
        state_source="own",
        code_repo="RL-Align/RL-Kernel",
        code_revision="b7bc3210",
        profiles=ProfileIds(execution, "synthetic", None),
        license_id="none",
        components={"transformer": ComponentIdentity("synthetic", "v1", "a" * 64)},
        adapter=None,
        runtime=runtime,
        inputs=(),
        absent_inputs=(),
        plan=None,
    )


def rejected(runtime, path, reason="", operators=None):
    """Assert that the shared check rejects ``runtime`` and that the error starts with ``path``."""
    with pytest.raises(EvidenceError) as error:
        check_strict_run(manifest(runtime), operators)
    assert error.value.path == path, error.value
    assert reason in error.value.reason, error.value


def qkv(device="cpu", dtype=torch.bfloat16, batch=1, grad=False):
    generator = torch.Generator().manual_seed(0)
    return tuple(
        torch.randn(batch, 2, 8, 16, generator=generator).to(device, dtype).requires_grad_(grad)
        for _ in range(3)
    )


def record(call, device="cpu"):
    """Record ``call`` next to one unmasked attention call, which every run needs."""
    with record_routes() as recorder:
        F.scaled_dot_product_attention(*qkv(device))
        call()
    return recorder.runtime()


# --- the profile table and the shared check ----------------------------------------------------


def test_profile_table():
    profile = STRICT_PROFILES[PROFILE_ID]
    assert profile.profile_id == PROFILE_ID and "rtx-pro-6000-bse" in PROFILE_ID
    assert profile.device_name == DEVICE_NAME
    assert StrictProfile.from_json(profile.to_json()) == profile
    second = replace(profile, profile_id="another-profile-on-this-gpu")
    assert list(profile_table(profile, second)) == [PROFILE_ID, second.profile_id]
    with pytest.raises(EvidenceError, match=f"profile_id: .*{PROFILE_ID}.* twice"):
        profile_table(profile, second, profile)


def test_approved_run_passes_and_any_other_value_is_named():
    assert check_strict_run(manifest(APPROVED)) is STRICT_PROFILES[PROFILE_ID]
    assert check_strict_run(manifest({**APPROVED, "cublas_workspace_config": ":16:8"}))
    with pytest.raises(EvidenceError, match="^profiles.execution: 'unknown' is not"):
        check_strict_run(manifest(APPROVED, execution="unknown"))
    rejected({**APPROVED, "tf32_": False}, "tf32_", "is not a key of")
    workstation = "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"
    for name in (workstation, "NVIDIA RTX 6000D", DEVICE_NAME + " "):
        rejected({**APPROVED, "device_name": name}, "device_name", name)


@pytest.mark.parametrize("key", APPROVED)
def test_each_runtime_key_is_checked(key):
    value = APPROVED[key]
    wrong = {bool: not value, int: 2, str: "float32"}[type(value)]
    rejected({**APPROVED, key: wrong}, key, repr(wrong))
    if type(value) is bool:  # 0 == False, but it is not a recorded flag
        rejected({**APPROVED, key: int(value)}, key)
    if key not in REQUIRED_RUNTIME:  # the manifest itself refuses to go without those
        rejected({k: v for k, v in APPROVED.items() if k != key}, key, "is missing")


def without(runtime, operators):
    return {k: v for k, v in runtime.items() if k.partition(".")[2] not in operators}


def test_expected_operators():
    # A trace that reports only one operator is incomplete, unless the caller asked for no more.
    one = without(APPROVED, set(ROUTES) - {"attention_unmasked"})
    rejected(one, "route.linear", "is missing")
    check_strict_run(manifest(one), ["attention_unmasked"])
    for name in ROUTES:
        rejected(without(APPROVED, {name}), f"route.{name}", "is missing")
    rejected(one, "route.det_gemm", "is missing", ["attention_unmasked", "det_gemm"])
    rejected(one, "operators", "'rope' is not in", ["attention_unmasked", "rope"])
    check_strict_run(manifest(one), [])  # an explicit choice, for runs without such operators
    # An operator that the caller did not ask for must still take its approved route.
    extra = {**one, "route.linear": "aten::bmm", "dtype.linear": "bfloat16"}
    rejected(extra, "route.linear", "aten::bmm", ["attention_unmasked"])


def test_dtypes_are_per_operator(monkeypatch):
    profile = STRICT_PROFILES[PROFILE_ID]
    routes = {**profile.operators, "rope": OperatorRoute("aten::rope", "float32")}
    table = profile_table(replace(profile, operators=routes))
    monkeypatch.setattr(strict_profile, "STRICT_PROFILES", table)
    runtime = {**APPROVED, "route.rope": "aten::rope", "dtype.rope": "float32"}
    check_strict_run(manifest(runtime))
    rejected({**runtime, "dtype.rope": "bfloat16"}, "dtype.rope")


def test_runtime_in_manifest():
    run = manifest(APPROVED)
    assert EvidenceManifest.from_json(run.to_json()) == run
    assert manifest({**APPROVED, "driver": "1"}).sha256 != run.sha256
    rocm = {**APPROVED, "device_kind": "rocm", "device_name": "AMD Instinct MI300X"}
    assert EvidenceManifest.from_json(manifest(rocm).to_json()).runtime == rocm
    rejected(rocm, "device_kind", "'rocm', expected 'cuda'")


# --- recorded routes, dtypes and batch sizes ----------------------------------------------------


@needs_no_gpu
def test_cpu_run_is_recorded_but_never_approved():
    runtime = record(lambda: None)
    assert runtime["attention_route"] == f"{FLASH}_for_cpu"
    assert (runtime["device_kind"], runtime["max_batch_size"]) == ("cpu", 1)
    rejected(runtime, "device_kind", operators=["attention_unmasked"])


@pytest.mark.parametrize("mode", [torch.no_grad, torch.inference_mode, torch.enable_grad])
def test_linear_routes(mode):
    x = torch.randn(1, 3, 4, dtype=torch.bfloat16)
    weight, bias = torch.randn(4, 4).bfloat16(), torch.randn(4).bfloat16()
    with mode():
        expected = F.linear(x, weight), F.linear(x, weight, bias)
        outputs = []

        def call():
            outputs.extend([F.linear(x, weight), F.linear(x, weight, bias)])

        runtime = record(call)
    assert runtime["route.linear"] == "aten::mm" and runtime["dtype.linear"] == "bfloat16"
    assert runtime["route.linear_bias"] == "aten::addmm"
    assert all(map(torch.equal, outputs, expected))


def test_recorder_keeps_an_operator_that_has_its_own_kernel():
    # It could also be decomposed, which would run another kernel than the unrecorded call.
    leaves = []

    class Leaves(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            leaves.append(func.name())
            return func(*args, **(kwargs or {}))

    x = torch.ones(2)
    with torch.inference_mode(), Leaves():
        record(lambda: torch.ops.aten.silu_backward(x, x))
    assert "aten::silu_backward" in leaves


def test_linear_backward_is_attributed_to_its_forward():
    leaf = torch.randn(4, 4, dtype=torch.bfloat16, requires_grad=True)
    bias = torch.randn(4, dtype=torch.bfloat16)
    runtime = record(lambda: F.linear(leaf, leaf, bias).sum().backward())
    assert runtime["route.linear_bias.backward"] == "aten::mm"
    assert not any("linear." in key for key in runtime)  # plain linear did not run
    runtime = record(lambda: F.linear(leaf, leaf).sum().backward())
    assert runtime["route.linear.backward"] == "aten::mm"


def test_unlisted_operator_is_named():
    x = torch.randn(2, 4, 4, dtype=torch.bfloat16)
    runtime = record(lambda: torch.bmm(x, x))
    rejected({**APPROVED, "route.aten::bmm": runtime["route.aten::bmm"]}, "route.aten::bmm")
    integers = torch.ones(2, 2, dtype=torch.int8)
    assert "route.aten::_int_mm" in record(lambda: torch._int_mm(integers, integers))
    image = torch.randn(1, 1, 4, 4)
    assert "route.aten::convolution" in record(lambda: F.conv2d(image, image))


def test_mixed_routes_and_dtypes_stay_visible():
    def call():
        F.scaled_dot_product_attention(*qkv(dtype=torch.float32))
        with sdpa_kernel(SDPBackend.MATH), torch.inference_mode():
            F.scaled_dot_product_attention(*qkv())

    runtime = record(call)
    assert runtime["dtype.attention_unmasked"] == "bfloat16+float32"
    assert runtime["route.attention_unmasked"].split("+")[0] == MATH
    assert "+" in runtime["route.attention_unmasked"]


@needs_newer_torch
def test_efficient_attention_without_a_mask_is_not_the_masked_route():
    # The meta device runs the CUDA operator without a GPU.
    q, k, v = qkv("meta")
    mask = torch.zeros(1, 1, 8, 8, dtype=torch.bfloat16, device="meta")
    efficient = torch.ops.aten._scaled_dot_product_efficient_attention
    runtime = record(lambda: efficient(q, k, v, None, 0.0, False))
    assert runtime["route.attention_unmasked"] == f"{EFFICIENT}+{FLASH}_for_cpu"
    assert "route.attention_masked" not in runtime
    assert runtime["device_kind"] == "cpu+meta"
    assert (
        record(lambda: efficient(q, k, v, mask, 0.0, False))["route.attention_masked"] == EFFICIENT
    )


class StandIn:
    """The schema and name of an operator without its kernel."""

    def __init__(self, func, output):
        self.name, self._schema, self._output = func.name, func._schema, output

    def has_kernel_for_dispatch_key(self, key):
        return False

    def __call__(self, *args, **kwargs):
        return self._output


@needs_newer_torch
def test_rms_norm_is_recorded():
    """Only CUDA has the fused kernels, so stand-ins replace them here."""

    def runtime(*dtypes):
        with record_routes() as recorder:
            for dtype in dtypes:
                x, weight = torch.ones(1, 3, 8, dtype=dtype), torch.ones(8, dtype=dtype)
                scale = torch.ones(1, 3, 1)  # FP32 for every input dtype
                forward = StandIn(torch.ops.aten._fused_rms_norm.default, (x, scale))
                recorder.__torch_dispatch__(forward, (), (x, [8], weight, 1e-6))
                backward = StandIn(torch.ops.aten._fused_rms_norm_backward.default, (x, weight))
                args = (x, x, [8], scale, weight, [True, True])
                recorder.__torch_dispatch__(backward, (), args)
        return recorder.runtime(**DECLARED)

    observed = runtime(torch.bfloat16)
    for operator in ("rms_norm", "rms_norm.backward"):
        assert observed[f"route.{operator}"] == ROUTES[operator]
        assert observed[f"dtype.{operator}"] == "bfloat16"
    with strict_environment():
        for dtypes, expected in (
            ([torch.bfloat16], None),
            ([torch.float32], "float32"),
            ([torch.bfloat16, torch.float32], "bfloat16+float32"),
        ):
            run = on_approved_gpu(runtime(*dtypes))
            if expected is None:
                check_strict_run(manifest(run), ["rms_norm", "rms_norm.backward"])
            else:
                rejected(run, "dtype.rms_norm", expected, ["rms_norm"])
        # The parts of an unfused norm have no route, so the run lacks the operator.
        x = torch.ones(1, 3, 8, dtype=torch.bfloat16)
        unfused = record_alone(lambda: F.rms_norm(x, (8,), x[0, 0]), **DECLARED)
    rejected(on_approved_gpu(unfused), "route.rms_norm", "is missing", ["rms_norm"])


@needs_newer_torch
def test_layer_norm_is_recorded():
    """The CPU runs the same operators as CUDA. Only its mean and deviation are BF16, so stand-ins
    return them in FP32 at the end.
    """
    operators = ["layer_norm", "layer_norm.backward"]

    def layer_norm(x):
        return F.layer_norm(x, (8,), eps=1e-6)

    def runtime(norm, *dtypes, mode=torch.enable_grad):
        def call():
            for dtype in dtypes:
                with mode():
                    output = norm(torch.randn(1, 3, 8, dtype=dtype, requires_grad=True))
                if output.requires_grad:
                    output.sum().backward()

        with strict_environment():
            return on_approved_gpu(record_alone(call, **DECLARED))

    observed = runtime(layer_norm, torch.bfloat16)
    routes = {key: value for key, value in observed.items() if key.startswith(("route.", "dtype."))}
    expected = {f"route.{name}": ROUTES[name] for name in operators}
    assert routes == {**expected, **{f"dtype.{name}": "bfloat16" for name in operators}}
    check_strict_run(manifest(observed), operators)
    for mode in (torch.no_grad, torch.inference_mode):
        forward = runtime(layer_norm, torch.bfloat16, mode=mode)
        check_strict_run(manifest(forward), operators[:1])
        rejected(forward, "route.layer_norm.backward", "is missing", operators)
    rejected(runtime(layer_norm, torch.float32), "dtype.layer_norm", "'float32'", operators)
    mixed = runtime(layer_norm, torch.bfloat16, torch.float32)
    rejected(mixed, "dtype.layer_norm", "bfloat16+float32", [])
    for other in (lambda x: F.rms_norm(x, (8,)), lambda x: x - x.mean(-1, keepdim=True)):
        rejected(runtime(other, torch.bfloat16), "route.layer_norm", "is missing", operators)

    x, stat = torch.ones(1, 3, 8, dtype=torch.bfloat16), torch.ones(1, 3, 1)
    forward = StandIn(torch.ops.aten.native_layer_norm.default, (x, stat, stat))
    backward = StandIn(torch.ops.aten.native_layer_norm_backward.default, (x, None, None))
    with strict_environment(), record_routes() as recorder:
        recorder.__torch_dispatch__(forward, (), (x, [8], None, None, 1e-6))
        args = (x, x, [8], stat, stat, None, None, [True, False, False])
        recorder.__torch_dispatch__(backward, (), args)
    check_strict_run(manifest(on_approved_gpu(recorder.runtime(**DECLARED))), operators)


def test_batch_size_is_observed():
    runtime = record(lambda: F.scaled_dot_product_attention(*qkv(batch=2)))
    assert runtime["max_batch_size"] == 2
    rejected({**APPROVED, "max_batch_size": runtime["max_batch_size"]}, "max_batch_size")


def test_kernels_outside_aten_are_named():
    import rl_engine.backends.cuda.gemm.det_gemm  # noqa: F401  registers the SM90 operator

    # A stand-in for FlashAttention 3. As a composite it would hide its name when decomposed.
    library = torch.library.Library("flash_attn_3", "FRAGMENT")
    library.define("stand_in(Tensor q) -> Tensor")
    library.impl("stand_in", lambda q: q * 1, "CompositeImplicitAutograd")
    a = torch.ones(4, 4, dtype=torch.bfloat16, device="meta")
    calls = {
        "rl_kernel::det_gemm_fwd_weight": lambda: torch.ops.rl_kernel.det_gemm_fwd_weight(a, a),
        "flash_attn_3::stand_in": lambda: torch.ops.flash_attn_3.stand_in(a),
    }
    for name, call in calls.items():
        with torch.inference_mode():
            runtime = record(call)
        key = f"route.{name}"
        assert runtime[key] == name
        rejected({**APPROVED, key: name}, key, "is not a key of")


@needs_newer_torch
def test_output_dtype_of_a_matrix_product_is_recorded():
    a = torch.ones(4, 4, dtype=torch.bfloat16, device="meta")
    runtime = record(lambda: torch.mm(a, a, out_dtype=torch.float32))
    assert runtime["dtype.linear"] == "bfloat16+float32"


DECLARED = {"compute_dtype": "bfloat16", "max_batch_size": 1}


def record_alone(call, **declared):
    with record_routes() as recorder:
        call()
    return recorder.runtime(**declared)


def on_approved_gpu(runtime):
    identity = "device_kind device_name compute_capability torch_version cuda_version driver"
    names = [*identity.split(), "triton_version"]
    return {**runtime, **{name: APPROVED[name] for name in names}}


@needs_newer_torch
def test_runs_without_attention_can_be_checked():
    x = torch.ones(1, 4, 4, dtype=torch.bfloat16)
    with strict_environment():
        linear = on_approved_gpu(record_alone(lambda: F.linear(x, x[0]), **DECLARED))
        arithmetic = on_approved_gpu(record_alone(lambda: (x * 2 + x).sum(), **DECLARED))
    check_strict_run(manifest(linear), ["linear"])
    rejected(linear, "route.linear.backward", "is missing")
    rejected({**linear, "dtype.linear": "float32"}, "dtype.linear", operators=[])
    check_strict_run(manifest(arithmetic), [])
    rejected(arithmetic, "route.linear", "is missing")
    for key in ("compute_dtype", "max_batch_size"):
        rejected({**arithmetic, key: 2 if key == "max_batch_size" else "float32"}, key, "", [])


def test_values_are_declared_only_without_attention():
    x = torch.ones(2, 2)
    for missing in DECLARED:
        declared = {key: value for key, value in DECLARED.items() if key != missing}
        with pytest.raises(EvidenceError, match=f"^{missing}: no attention call"):
            record_alone(lambda: x + x, **declared)
    with pytest.raises(EvidenceError, match="^route: no operator was recorded"):
        record_alone(lambda: None, **DECLARED)
    attention = record_alone(
        lambda: F.scaled_dot_product_attention(*qkv(batch=2)),
        compute_dtype="float32",
        max_batch_size=1,
    )
    assert (attention["compute_dtype"], attention["max_batch_size"]) == ("bfloat16", 2)


@needs_newer_torch
def test_flags_of_a_run_without_operators_are_read_at_both_ends():
    x = torch.ones(2, 2)

    def set_tf32(enabled):
        torch.backends.cuda.matmul.allow_tf32 = enabled

    for before, after in ((True, False), (False, True)):
        with strict_environment():
            set_tf32(before)
            runtime = record_alone(lambda: (x + x, set_tf32(after)), **DECLARED)  # noqa: B023
        assert runtime["tf32"] == "False+True"


def test_device_comes_from_every_tensor():
    x, y = torch.ones(2, 2, device="meta"), torch.ones(2, 2)
    assert record_alone(lambda: x + x, **DECLARED)["device_kind"] == "meta"
    assert record_alone(lambda: torch.cat([x, x]), **DECLARED)["device_kind"] == "meta"
    assert record_alone(lambda: (x + x, y + y), **DECLARED)["device_kind"] == "cpu+meta"
    # With recorded operators, a helper on another device does not count.
    assert record_alone(lambda: (x @ x, y + y), **DECLARED)["device_kind"] == "meta"


def test_optimizer_step_is_a_plain_run():
    # AdamW counts its steps in CPU scalars and marks the step for the profiler.
    weight = torch.nn.Parameter(torch.ones(2, 2, device="meta"))
    weight.grad = torch.ones(2, 2, device="meta")
    runtime = record_alone(torch.optim.AdamW([weight]).step, **DECLARED)
    assert runtime["device_kind"] == "meta"
    assert not any(key.startswith("route.") for key in runtime)


# --- math flags, observed while the operators run -----------------------------------------------

FLIPS = {
    "tf32": lambda: setattr(torch.backends.cuda.matmul, "allow_tf32", True),
    "cudnn_tf32": lambda: setattr(torch.backends.cudnn, "allow_tf32", True),
    "float32_matmul_precision": lambda: torch.set_float32_matmul_precision("medium"),
    "bf16_reduced_precision_reduction": lambda: setattr(
        torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction", True
    ),
    "deterministic": lambda: torch.use_deterministic_algorithms(False),
    "deterministic_warn_only": lambda: torch.use_deterministic_algorithms(True, warn_only=True),
    "cudnn_deterministic": lambda: setattr(torch.backends.cudnn, "deterministic", False),
    "cudnn_benchmark": lambda: setattr(torch.backends.cudnn, "benchmark", True),
    "cublas_workspace_config": lambda: os.environ.update(CUBLAS_WORKSPACE_CONFIG="garbage"),
    "autocast": lambda: torch.set_autocast_enabled("cpu", True),
}


@needs_newer_torch
def test_strict_environment_sets_the_flags_and_restores_them():
    before = strict_profile.read_flags()
    torch.set_float32_matmul_precision("medium")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_autocast_enabled("cuda", True)
    torch.backends.cudnn.benchmark = True
    reverse = [SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION]
    cuda = torch.backends.cuda
    try:
        loose = strict_profile.read_flags()
        assert loose["tf32"] and loose["bf16_reduced_precision_reduction"]
        with sdpa_kernel(reverse, set_priority=True), strict_environment():
            runtime = record(lambda: None)
            assert {key: runtime[key] for key in FLAGS} == FLAGS
            assert cuda.flash_sdp_enabled() and cuda.mem_efficient_sdp_enabled()
            assert not cuda.math_sdp_enabled() and not cuda.cudnn_sdp_enabled()
            order = [SDPBackend(p) for p in torch._C._get_sdp_priority_order()]
            assert order.index(SDPBackend.FLASH_ATTENTION) == 0
        assert strict_profile.read_flags() == loose
        with pytest.raises(ZeroDivisionError), strict_environment():
            1 / 0
        assert strict_profile.read_flags() == loose
    finally:
        torch.set_autocast_enabled("cuda", False)
        torch.backends.cudnn.benchmark = before["cudnn_benchmark"]
        torch.set_float32_matmul_precision(before["float32_matmul_precision"])
        torch.use_deterministic_algorithms(before["deterministic"])


@needs_newer_torch
@pytest.mark.parametrize("flag", FLIPS)
def test_a_flag_flipped_inside_the_run_is_recorded(flag):
    def flipped():
        FLIPS[flag]()
        F.scaled_dot_product_attention(*qkv())

    with strict_environment():
        try:
            runtime = record(flipped)
        finally:
            torch.set_autocast_enabled("cpu", False)
    assert runtime[flag] != APPROVED[flag]
    rejected({**APPROVED, flag: runtime[flag]}, flag)


@needs_newer_torch
def test_a_flag_that_is_changed_around_one_operator_is_recorded():
    def call():
        torch.backends.cuda.matmul.allow_tf32 = True
        F.linear(torch.ones(2, 2), torch.ones(2, 2))
        torch.backends.cuda.matmul.allow_tf32 = False

    with strict_environment():
        assert record(call)["tf32"] == "False+True"


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_autocast_of_either_device_is_recorded(device):
    def call():
        torch.set_autocast_enabled(device, True)
        try:
            F.linear(torch.ones(2, 2), torch.ones(2, 2))
        finally:
            torch.set_autocast_enabled(device, False)

    assert record(call)["autocast"] == "False+True"


def test_nested_autocast_is_recorded():
    x = torch.randn(4, 4)

    def call():
        with torch.autocast("cpu", dtype=torch.bfloat16):
            F.linear(x, x)

    runtime = record(call)
    # Autocast hides behind the operator: it hands BF16 to the kernel although x is FP32.
    assert runtime["dtype.linear"] == "bfloat16"
    assert runtime["autocast"] == "False+True"


@pytest.mark.parametrize("value", [None, "", "garbage", ":4096:2"])
def test_strict_environment_rejects_an_invalid_cublas_config(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")
    else:
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", value)
    with pytest.raises(EvidenceError, match="^cublas_workspace_config: "):
        with strict_environment():
            pass


# --- torch.compile ------------------------------------------------------------------------------


def _compiled(kind, backend):
    """A fresh compiled callable. Dynamo keeps its state per code object."""
    namespace = {"F": F}
    exec("def run(q, k, v): return F.scaled_dot_product_attention(q, k, v).relu()", namespace)
    if kind == "function":
        return torch.compile(namespace["run"], backend=backend)
    module = torch.nn.Module()
    module.forward = namespace["run"]
    if kind == "module":
        return torch.compile(module, backend=backend)
    module.compile(backend=backend)
    return module


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
@pytest.mark.parametrize("kind", ["function", "module", "module.compile"])
def test_compiled_call_is_detected(kind, backend, warm):
    compiled = _compiled(kind, backend)
    if warm:
        compiled(*qkv())
        compiled(*qkv())
    runtime = record(lambda: compiled(*qkv()))
    assert runtime["torch_compile"] == "False+True"
    rejected({**APPROVED, "torch_compile": runtime["torch_compile"]}, "torch_compile")


def test_backward_of_a_forward_compiled_outside_is_detected():
    inputs = qkv(grad=True)
    loss = _compiled("function", "aot_eager")(*inputs).sum()
    assert "Compiled" in type(loss.grad_fn.next_functions[0][0]).__name__
    assert record(loss.backward)["torch_compile"] == "False+True"


def test_recorder_inside_a_compiled_caller_is_detected():
    recorders = []

    def caller(q, k, v):
        with record_routes() as recorder:
            output = F.scaled_dot_product_attention(q, k, v)
        recorders.append(recorder)
        return output + 1

    torch.compile(caller, backend="eager")(*qkv())
    observed = recorders[0].runtime().get("torch_compile")
    # PyTorch 2.4 also compiles parts of the recorder. The key is then missing, which fails too.
    assert observed is True or (observed is None and torch.__version__.startswith("2.4."))


def test_eager_calls_are_not_reported_as_compiled():
    def call():
        output = F.scaled_dot_product_attention(*qkv(grad=True))
        output.relu().sum().backward()
        torch.compiler.disable(torch.relu)(output)

    assert record(call)["torch_compile"] is False


# --- registry operators -------------------------------------------------------------------------


class StubGemm:
    def __call__(self, a, b):
        return (a @ b).float()


def test_registry_fallback_is_named(monkeypatch):
    # The first backend is unavailable, so the registry silently returns the next one.
    platform = kernel_registry._platform_for_device("cpu")
    instances = {OpBackend.CUDA_DET_GEMM: None, OpBackend.TRITON_DET_GEMM: StubGemm()}
    monkeypatch.setattr(kernel_registry, "_get_or_create_backend", instances.get)
    monkeypatch.setitem(kernel_registry._priority_map[platform], "det_gemm", list(instances))
    a = torch.ones(2, 2, dtype=torch.bfloat16)
    with record_routes() as recorder:
        F.scaled_dot_product_attention(*qkv())
        assert torch.equal(recorder.run_registry_op("det_gemm", a, a), a.float() @ a.float())
    runtime = recorder.runtime()
    assert runtime["route.det_gemm"] == f"{__name__}.StubGemm"
    assert runtime["dtype.det_gemm"] == "bfloat16+float32"  # the output counts too
    rejected({**APPROVED, "route.det_gemm": runtime["route.det_gemm"]}, "route.det_gemm", "Stub")


def test_registry_backward_is_recorded():
    from rl_engine.ops.autograd.backward_runtime import record_backward

    record_backward("lm_head", kernel_id="old", impl="before_the_run", family="native")
    runtime = record(
        lambda: record_backward("det_gemm", kernel_id="k", impl="cuda_sm90", family="native")
    )
    assert "route.lm_head.backward" not in runtime
    route = runtime["route.det_gemm.backward"]
    assert route == "cuda_sm90"
    rejected({**APPROVED, "route.det_gemm.backward": route}, "route.det_gemm.backward")


# --- attention pins -----------------------------------------------------------------------------


def _pinned(unmasked="SDPA[FLASH_ATTENTION]", masked="SDPA[EFFICIENT_ATTENTION]"):
    module = torch.nn.Module()
    module.attention_function = SimpleNamespace(label=unmasked)
    module.masked_attention_function = SimpleNamespace(label=masked)
    return module


def test_attention_pins():
    automatic = "SDPA[CUDNN_ATTENTION>FLASH_ATTENTION>EFFICIENT_ATTENTION>MATH]"
    model = torch.nn.ModuleDict({"a": _pinned(), "b": _pinned(), "c": _pinned(automatic)})
    with pytest.raises(EvidenceError, match=r"^c\.attention_function: is 'SDPA\[CUDNN"):
        check_attention_pins(model)
    model["b"] = _pinned(masked=automatic)
    with pytest.raises(EvidenceError, match=r"^b\.masked_attention_function: "):
        check_attention_pins(model)
    model["b"].masked_attention_function = lambda *args: None  # has no label
    with pytest.raises(EvidenceError, match=r"^b\.masked_attention_function: is 'function'"):
        check_attention_pins(model)
    check_attention_pins(torch.nn.ModuleDict({"a": _pinned(), "b": torch.nn.Linear(1, 1)}))
    with pytest.raises(EvidenceError, match="^attention_function: .*Linear has no"):
        check_attention_pins(torch.nn.Linear(1, 1))


# --- probes -------------------------------------------------------------------------------------


def test_repeat_digest():
    value = torch.randn(1, 2, 3, dtype=torch.bfloat16)
    changed = value.clone()
    changed.view(torch.int16)[0, 1, 2] += 1  # one ULP

    def digest(tensor=value, run_id="first", runtime=APPROVED):
        captures = (TensorRecord.capture(tensor, name="x", layout="BTD"),)
        trace = EvidenceTrace.seal(manifest(runtime, run_id=run_id), captures=captures)
        return strict_probe.repeat_digest(trace)

    assert digest() == digest(run_id="second")
    assert len({digest(), digest(changed), digest(runtime={**APPROVED, "driver": "1"})}) == 3


def test_probe_that_does_not_repeat_is_named():
    outputs = iter([1.0, 1.0, 1.0, 1.0 + 2**-7])

    def drifting(x):
        return x * next(outputs)

    x = torch.ones(1, 2, dtype=torch.bfloat16)
    with pytest.raises(EvidenceError, match=r"^drifting\.output: .*inference_mode"):
        strict_probe.run_probe("drifting", drifting, (x,), ("BD",), x, "BD")

    slopes = iter([0.0, 1.0])

    def drifting_gradient(x):
        return x + (x - x.detach()) * next(slopes)  # always x, but its gradient is 1 + slope

    with pytest.raises(EvidenceError, match=r"^drifting\.gradient0: .*with gradients"):
        strict_probe.run_probe("drifting", drifting_gradient, (x,), ("BD",), x, "BD")


@pytest.fixture
def ltx_ref(monkeypatch):
    root = os.environ.get("LTX2_REF")
    if not root:
        pytest.skip("LTX2_REF does not point at a Lightricks/LTX-2 checkout")
    head = subprocess.run(
        ["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert head == PINNED_COMMIT
    monkeypatch.syspath_prepend(str(pathlib.Path(root) / "packages" / "ltx-core" / "src"))


@needs_approved_gpu
def test_probe_records_routes_and_repeats(tmp_path):
    traces, digests = [], []
    for name in ("first", "second"):
        path = tmp_path / f"{name}.json"
        strict_probe.main(["--out", str(path)])
        report = json.loads(path.read_text())
        # The row 05 plan gives four passes. Each one is a call of its own at batch size 1.
        assert report["microbatch_batches"] == [1, 1, 1, 1]
        traces.append(EvidenceTrace.from_json(json.dumps(report["trace"])))
        digests.append(report["repeat_sha256"])
    assert dict(traces[0].manifest.runtime) == APPROVED
    assert digests[0] == digests[1] == strict_probe.repeat_digest(traces[0])
    assert traces[0].manifest.run_id != traces[1].manifest.run_id
    assert not any(record.nonfinite_count for record in traces[0].captures)
    shapes = {record.name: record.shape for record in traces[0].captures}
    for name, shape in (("video", (1, 6144, 4096)), ("audio", (1, 126, 2048))):
        assert shapes[f"{name}_rms_norm.output"] == shapes[f"{name}_rms_norm.gradient0"] == shape
        assert shapes[f"{name}_rms_norm.gradient1"] == shape[-1:]
        assert all(shapes[f"{name}_layer_norm.{x}"] == shape for x in ("output", "gradient0"))


@needs_approved_gpu
def test_probe_uses_the_shared_check(monkeypatch):
    other = replace(STRICT_PROFILES[PROFILE_ID], driver="580.0")
    monkeypatch.setattr(strict_profile, "STRICT_PROFILES", profile_table(other))
    small = {"unmasked": (8, 16, 8, False), "masked": (8, 16, 8, True)}
    monkeypatch.setattr(strict_probe, "ATTENTION_PROBES", small)
    with pytest.raises(EvidenceError, match="^driver: is '580.105.08', expected '580.0'"):
        strict_probe.run_strict_probe("test")


@needs_approved_gpu
@pytest.mark.parametrize("mode", [torch.no_grad, torch.inference_mode, torch.enable_grad])
@pytest.mark.parametrize(
    "kernel, masked",
    [
        ("MATH", False),
        ("MATH", True),
        ("CUDNN_ATTENTION", False),
        ("CUDNN_ATTENTION", True),
        ("EFFICIENT_ATTENTION", False),
    ],
)
def test_injected_attention_fallback_is_rejected(kernel, masked, mode):
    mask = torch.zeros(1, 1, 8, 8, dtype=torch.bfloat16, device="cuda") if masked else None
    with strict_environment():
        if kernel == "CUDNN_ATTENTION":  # deterministic algorithms exclude it
            torch.use_deterministic_algorithms(False)
        with record_routes() as recorder, mode(), sdpa_kernel(getattr(SDPBackend, kernel)):
            F.scaled_dot_product_attention(*qkv("cuda"), attn_mask=mask)
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):  # an approved call hides nothing
                F.scaled_dot_product_attention(*qkv("cuda"))
    observed = {k: v for k, v in recorder.runtime().items() if k.startswith(("route.", "dtype."))}
    with pytest.raises(EvidenceError) as error:
        check_strict_run(manifest({**APPROVED, **observed}))
    expected = "route.attention_masked" if masked else "route.attention_unmasked"
    if kernel == "MATH" and mode is not torch.inference_mode:
        expected = "route.aten::bmm"  # the math kernel is visible only through its parts
    assert error.value.path == expected, error.value


@needs_approved_gpu
def test_unsupported_input_is_rejected():
    with strict_environment(), record_routes() as recorder:
        F.scaled_dot_product_attention(*qkv("cuda", torch.float32))
    # Flash takes no FP32, so PyTorch silently moves on to the memory-efficient kernel.
    rejected(recorder.runtime(), "route.attention_unmasked", EFFICIENT, ["attention_unmasked"])
    with strict_environment(), record_routes() as recorder:
        F.scaled_dot_product_attention(*qkv("cuda"))
        F.linear(torch.ones(2, 2, device="cuda"), torch.ones(2, 2, device="cuda"))
    rejected(recorder.runtime(), "dtype.linear", "float32", ["attention_unmasked", "linear"])
    with strict_environment(), record_routes() as recorder:
        F.scaled_dot_product_attention(*qkv("cuda"))
        F.scaled_dot_product_attention(*qkv("cpu"))
    rejected(recorder.runtime(), "device_kind", "cpu+cuda", ["attention_unmasked"])


@needs_approved_gpu
def test_vendor_attention_pin(ltx_ref):
    from ltx_core.loader.attention_ops import set_attention_module_op
    from ltx_core.model.transformer.attention import Attention, AttentionFunction

    model = torch.nn.ModuleDict({"attn": Attention(64, heads=2, dim_head=32)})
    model = model.to("cuda", torch.bfloat16)
    x = torch.randn(1, 8, 64, device="cuda", dtype=torch.bfloat16)
    mask = torch.zeros(1, 1, 8, 8, dtype=torch.bfloat16, device="cuda")
    operators = ["linear_bias", "attention_unmasked", "attention_masked"]

    def run():
        with strict_environment(), record_routes() as recorder, torch.inference_mode():
            model["attn"](x)
            output = model["attn"](x, mask=mask)
        return recorder.runtime(), output

    with pytest.raises(EvidenceError, match=r"^attn\.attention_function: is 'SDPA\[CUDNN"):
        check_attention_pins(model)
    pin_vendor_attention(model)
    check_attention_pins(model)
    runtime, output = run()
    check_strict_run(manifest(runtime), operators)
    with strict_environment(), torch.inference_mode():
        assert torch.equal(output, model["attn"](x, mask=mask))  # recording changes no bit

    set_attention_module_op(AttentionFunction.SDPA_MATH).mutator(model)
    rejected(run()[0], "route.attention_unmasked", MATH, operators)
    with pytest.raises(EvidenceError, match="^attention_function: .*Linear has no"):
        pin_vendor_attention(torch.nn.Linear(1, 1))


@needs_approved_gpu
def test_compiled_gpu_run_is_rejected():
    compiled = _compiled("function", "inductor")
    with strict_environment():
        compiled(*qkv("cuda"))
        with record_routes() as recorder:
            compiled(*qkv("cuda"))
    rejected(recorder.runtime(), "torch_compile", "True", ["attention_unmasked"])

    # The engine runs a CUDA backward in its own thread, without the wrapper's frame.
    with strict_environment():
        loss = _compiled("function", "inductor")(*qkv("cuda", grad=True)).sum()
        with record_routes() as recorder:
            F.scaled_dot_product_attention(*qkv("cuda"))
            loss.backward()
    rejected(recorder.runtime(), "torch_compile", "False+True", ["attention_unmasked"])
