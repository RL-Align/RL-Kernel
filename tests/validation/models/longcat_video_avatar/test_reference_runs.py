# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Checks of the official run and its FP32 run, and the FP32 stand-in for FlashAttention 2."""

import dataclasses
import json
import math
import os
import re
from unittest.mock import patch

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from rl_engine.validation.models.longcat_video_avatar import strict_profile
from rl_engine.validation.models.longcat_video_avatar.evidence_schema import CaptureProfile
from rl_engine.validation.models.longcat_video_avatar.reference_runs import (
    check_fp32_run,
    check_reference_run,
    check_trace,
    fp32_attention,
    fp32_attention_varlen,
)
from rl_engine.validation.models.longcat_video_avatar.strict_probe import error_over_tier
from rl_engine.validation.models.longcat_video_avatar.strict_profile import (
    RunRecord,
    StrictProfileError,
    check_strict_run,
    check_vendor_attention,
    current_profile_id,
    load_profiles,
    read_flags,
    read_identity,
    record_run,
    strict_environment,
)
from rl_engine.validation.models.longcat_video_avatar.threshold_registry import (
    RunCheck,
    RunTensor,
    approve,
    grade,
    load_registry,
    propose,
    save,
)

FORWARD, VARLEN = "flash_attn::_flash_attn_forward", "flash_attn::_flash_attn_varlen_forward"
BACKWARD = "flash_attn::_flash_attn_backward[nondeterministic]"
VARLEN_BACKWARD = "flash_attn::_flash_attn_varlen_backward[nondeterministic]"
REQUIRED = {FORWARD: 3, BACKWARD: 3, VARLEN: 1}
PROFILE = next(iter(load_profiles()))
BF16, FP32 = torch.bfloat16, torch.float32


def refused(text):
    return pytest.raises(StrictProfileError, match=re.escape(text))


def make_record(**changes):
    """A record of the pinned model with PyTorch's default flags, as the released demo runs it."""
    fields = {
        "profile_id": PROFILE,
        "component": "dit",
        "run_id": "a" * 32,
        "identity": dict(load_profiles()[PROFILE]["identity"]),
        "flags": {
            "tf32": False,
            "cudnn_tf32": True,
            "float32_matmul_precision": "highest",
            "bf16_reduced_precision_reduction": True,
            "deterministic": False,
            "deterministic_warn_only": False,
            "cudnn_enabled": True,
            "cudnn_deterministic": False,
            "cudnn_benchmark": True,
            "cublas_workspace_config": "unset",
            "nvidia_tf32_override": "unset",
            "blas_library": "Cublas",
            "torch_cudnn_v8_api_disabled": "unset",
            "autocast": "float32+none",
            "torch_compile": False,
        },
        "routes": {"aten::arange": 1, "aten::addmm": 6, FORWARD: 3, BACKWARD: 3, VARLEN: 1},
        "dtypes": {
            "aten::arange": [""],
            "aten::addmm": ["bfloat16", "float32"],
            FORWARD: ["bfloat16"],
            BACKWARD: ["bfloat16+float32"],
            VARLEN: ["bfloat16"],
        },
        "memory": {"rank": 0, "world_size": 1},
    }
    return RunRecord.seal(**{**fields, **changes})


def make_fp32_record(**changes):
    flags = {**make_record().flags, "cudnn_tf32": False}
    routes = {"aten::arange": 1, "aten::bmm": 6, "aten::convolution": 1}
    dtypes = {"aten::arange": [""], "aten::bmm": ["float32"], "aten::convolution": ["float32"]}
    return make_record(**{"flags": flags, "routes": routes, "dtypes": dtypes, **changes})


def with_route(record, route, dtype, count=1):
    routes, dtypes = {**record.routes, route: count}, {**record.dtypes, route: [dtype]}
    return {"routes": routes, "dtypes": dtypes}


# --- Both kinds of run ---


@pytest.mark.parametrize(
    "make, check",
    [
        (make_record, lambda record: check_reference_run(record, PROFILE, required=REQUIRED)),
        (make_fp32_record, check_fp32_run),
        (make_record, lambda record: check_trace(record, make_trace_profile())),
    ],
)
def test_broken_records_are_refused(make, check):
    good = make()
    check(good)
    check(RunRecord.from_json(good.to_json()))
    for edit in ({"run_id": "b" * 32}, {"digest": "0" * 64}, {"component": "text"}):
        with refused("digest"):
            check(dataclasses.replace(good, **edit))
    with refused("no operator"):
        check(make(routes={}, dtypes={}))
    without = {route: found for route, found in good.dtypes.items() if route != "aten::arange"}
    for dtypes in (without, {**good.dtypes, "aten::arange": []}):
        with refused("dtypes"):
            check(make(dtypes=dtypes))
    for compiled in (True, "False+True"):  # a compiled function can hide its operators
        with refused("torch_compile"):
            check(make(flags={**good.flags, "torch_compile": compiled}))
    for name in good.flags:
        with refused(name):
            check(make(flags={k: v for k, v in good.flags.items() if k != name}))


@pytest.mark.parametrize(
    "make, check",
    [
        (make_record, lambda record: check_official(record)),
        (make_fp32_record, check_fp32_run),
        (make_record, lambda record: check_trace(record, make_trace_profile())),
    ],
)
def test_failed_attention_is_refused(make, check):
    """The recorder counts a call that raised as ``<route>[failed]``, and keeps its dtypes."""
    good = make()
    for route in (FORWARD, BACKWARD, "aten::_softmax", "xformers::attention"):
        for succeeded in (0, 3):  # a second try does not repair the run
            routes = {**good.routes, route: succeeded, f"{route}[failed]": 1}
            routes = {name: count for name, count in routes.items() if count}
            dtypes = {**good.dtypes, route: ["float32"]}
            with refused(f"a call of {route} raised"):
                check(make(routes=routes, dtypes=dtypes))
    # Another operator may fail, as in check_strict_run. Its dtypes must still be there.
    routes = {**good.routes, "aten::add[failed]": 1}
    check(make(routes=routes, dtypes={**good.dtypes, "aten::add": ["float32"]}))
    with refused("dtypes"):
        check(make(routes=routes))


@pytest.mark.parametrize(
    "make, check, kind",
    [
        (make_record, lambda record: check_official(record), "official"),
        (make_fp32_record, check_fp32_run, "fp32"),
    ],
)
def test_check_names_its_kind_and_record(make, check, kind):
    first, second = make(), make(run_id="b" * 32)
    assert first.digest != second.digest
    for record in (first, second):
        assert check(record) == RunCheck(kind, record.run_id, record.digest)


# --- The official run ---


def check_official(record, profile_id=PROFILE, required=REQUIRED):
    return check_reference_run(record, profile_id, required=required)


def test_official_run_keeps_the_vendor_flags():
    record = make_record()
    check_official(record)
    for name, value in record.flags.items():
        if name not in ("torch_compile", "autocast", "cublas_workspace_config"):
            other = (not value) if type(value) is bool else "high"
            check_official(make_record(flags={**record.flags, name: other}))
    # The strict check of a native run refuses the same record.
    with refused("flags"):
        check_strict_run(record, PROFILE, "dit", required=REQUIRED)


def test_official_run_has_no_other_autocast():
    """The pinned model switches on autocast for FP32 only."""
    flags = make_record().flags
    for value in ("none", "float32", "float32+none"):
        check_official(make_record(flags={**flags, "autocast": value}))
    for value in ("bfloat16", "bfloat16+none", "bfloat16+float32+none", "float16", ""):
        with refused(f"flags.autocast is {value!r}"):
            check_official(make_record(flags={**flags, "autocast": value}))


@pytest.mark.parametrize("name", list(load_profiles()[PROFILE]["identity"]))
def test_official_run_has_the_card_and_versions_of_the_profile(name):
    identity = dict(load_profiles()[PROFILE]["identity"])
    with refused(f"identity.{name} is 'other', expected '{identity[name]}'"):
        check_official(make_record(identity={**identity, name: "other"}))
    del identity[name]
    with refused(f"identity.{name}"):
        check_official(make_record(identity=identity))


def test_official_run_of_another_profile():
    with refused("profile_id"):
        check_official(make_record(profile_id="other"))
    with refused("not registered"):
        check_official(make_record(profile_id="other"), profile_id="other")


def test_flash_attention_really_ran():
    good = make_record()
    for required in ({}, {FORWARD: 0}, {**REQUIRED, VARLEN: 0}):
        with refused("required"):
            check_official(good, required=required)
    for required, name in (
        ({FORWARD: 3}, BACKWARD),
        ({**REQUIRED, FORWARD: 4}, FORWARD),
        ({**REQUIRED, VARLEN_BACKWARD: 1}, VARLEN_BACKWARD),
    ):
        with refused(f"{name} ran"):
            check_official(good, required=required)
    for route in (
        "aten::_softmax",
        "aten::_scaled_dot_product_flash_attention",
        "aten::_scaled_dot_product_efficient_attention",
        "aten::scaled_dot_product_attention",
        "xformers::efficient_attention_forward_cutlass",
    ):
        record = make_record(**with_route(good, route, "bfloat16"))
        with refused(f"{route} ran 1 times, expected 0"):
            check_official(record)
        with refused(f"{route} with ['bfloat16']"):  # also if the caller expects it
            check_official(record, required={**REQUIRED, route: 1})
    for route, dtype in ((FORWARD, "float16"), (BACKWARD, "float16+float32"), (VARLEN, "float16")):
        with refused(f"{route} with ['{dtype}']"):
            check_official(make_record(**with_route(good, route, dtype, REQUIRED[route])))
    # With our deterministic backward in place of the vendor's call.
    deterministic = BACKWARD.replace("non", "")
    routes = {**good.routes, deterministic: 3}
    dtypes = {**good.dtypes, deterministic: ["bfloat16+float32"]}
    del routes[BACKWARD], dtypes[BACKWARD]
    check_official(
        make_record(routes=routes, dtypes=dtypes),
        required={FORWARD: 3, deterministic: 3, VARLEN: 1},
    )


# --- The FP32 run ---


def test_fp32_run_has_no_lower_precision():
    good = make_fp32_record()
    for route in ("aten::bmm", "aten::_to_copy", "aten::arange", "aten::gelu"):
        for dtype in ("bfloat16", "float16", "bfloat16+float32", "float8_e4m3fn"):
            with refused(f"{route} got"):
                check_fp32_run(make_fp32_record(**with_route(good, route, dtype)))
            # One such call among others.
            mixed = with_route(good, route, dtype)
            mixed["dtypes"][route] = ["float32", dtype]
            with refused(f"{route} got"):
                check_fp32_run(make_fp32_record(**mixed))
    check_fp32_run(make_fp32_record(**with_route(good, "aten::cos", "float32+float64")))
    with refused("no float32"):
        check_fp32_run(make_fp32_record(routes={"aten::add": 1}, dtypes={"aten::add": ["float64"]}))
    with refused("got"):
        check_fp32_run(make_record(flags=good.flags))


def test_fp32_run_has_no_other_attention():
    """PyTorch's kernels take FP32, but one of them is not accurate. FlashAttention takes none."""
    good = make_fp32_record()
    check_fp32_run(make_fp32_record(**with_route(good, "aten::_softmax", "float32")))
    for route in (
        "aten::_scaled_dot_product_efficient_attention",
        "aten::_scaled_dot_product_flash_attention",
        "aten::_scaled_dot_product_fused_attention_overrideable",
        "aten::_efficient_attention_backward",
        "aten::_transformer_encoder_layer_fwd",  # attention inside one operator
        "xformers::efficient_attention_forward_cutlass",
        FORWARD,
        VARLEN,
    ):
        with refused(f"['{route}'] ran in the FP32 run"):
            check_fp32_run(make_fp32_record(**with_route(good, route, "float32")))


def test_fp32_run_has_no_reduced_products():
    """TF32 rounds FP32 inputs. PyTorch allows it for convolutions by default."""
    good = make_fp32_record()
    for name, values in (
        ("tf32", (True, "False+True")),
        ("cudnn_tf32", (True, "False+True")),
        ("float32_matmul_precision", ("high", "medium", "high+highest")),
        ("nvidia_tf32_override", ("1", "0", "1+unset")),  # PyTorch's flags do not show it
    ):
        for value in values:
            with refused(f"flags.{name} is {value!r}"):
                check_fp32_run(make_fp32_record(flags={**good.flags, name: value}))


# --- The trace ---


def make_trace_profile(**changes):
    identity = load_profiles()[PROFILE]["identity"]
    fields = {
        "checkpoint_sha256": "a" * 64,
        "code_revision": "abc1234",
        "device": identity["device_name"],
        "driver": identity["driver"],
        "torch_version": identity["torch_version"],
        "dtype": "bfloat16",
        "attention_route": "flash_attn",
        "deterministic": False,
        "tf32": False,
        "scheduler_sha256": "b" * 64,
    }
    return CaptureProfile(**{**fields, **changes})


def test_trace_agrees_with_the_record():
    record = make_record()
    check_trace(record, make_trace_profile())
    check_trace(record, make_trace_profile(dtype="torch.bfloat16"))  # the trace accepts both
    version = type(torch.__version__)(record.identity["torch_version"])
    check_trace(record, make_trace_profile(torch_version=version))  # as the capture tests set it
    for name, value in (
        ("device", "Other GPU"),
        ("driver", "1.2"),
        ("torch_version", "2.6.0"),
        ("torch_version", "2.7.1+cu126"),
        ("dtype", "float32"),
        ("attention_route", "xformers"),
        ("deterministic", True),
        ("tf32", True),
    ):
        with refused(f"trace.{name} is {value!r}"):
            check_trace(record, make_trace_profile(**{name: value}))
    for name in ("deterministic", "tf32"):  # a flag that changed fits neither value
        changed = make_record(flags={**record.flags, name: "False+True"})
        for value in (True, False):
            with refused(f"trace.{name}"):
                check_trace(changed, make_trace_profile(**{name: value}))


def test_trace_names_the_route_that_ran():
    good = make_record()
    for record in (
        make_record(**with_route(good, "aten::_softmax", "bfloat16")),
        make_record(**with_route(good, "xformers::attention", "bfloat16")),
        make_fp32_record(),
    ):
        with refused("trace.attention_route is 'flash_attn'"):
            check_trace(record, make_trace_profile())
    with refused("trace.dtype"):
        check_trace(make_record(**with_route(good, FORWARD, "float16")), make_trace_profile())


# --- FP32 attention ---


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return request.param


HEADS, WIDTH = 4, 128  # the head width of the DiT


def sample(*lengths, dtype=FP32, device="cpu"):
    generator = torch.Generator().manual_seed(1210)
    return [
        torch.randn(*shape, HEADS, WIDTH, generator=generator).to(device, dtype)
        for shape in lengths
    ]


def written_out(q, k, v, scale=WIDTH**-0.5):
    scores = torch.einsum("...qhd,...khd->...hqk", q, k) * scale
    return torch.einsum("...hqk,...khd->...qhd", scores.softmax(-1), v)


def values_and_gradients(call, tensors, dtype):
    leaves = [x.detach().to(dtype).requires_grad_() for x in tensors]
    output = call(*leaves)
    cotangent = sample(tuple(output.shape[:-2]), device=output.device)[0]
    return [output.detach(), *torch.autograd.grad(output, leaves, cotangent.to(output.dtype))]


def check_tier(actual, expected, dtype="float32"):
    for i, (x, ref) in enumerate(zip(actual, expected, strict=True)):
        judgment = "gradient_accuracy" if i else "forward_accuracy"
        assert x.shape == ref.shape
        assert error_over_tier(x, ref, dtype, "attention", judgment) <= 1
        for wrong in (x * 0, x * 0.5, x.double() * 1.1, x.flip(0) if len(x) > 1 else x.flip(1)):
            assert not error_over_tier(wrong, ref, dtype, "attention", judgment) <= 1


# More queries than one chunk, with a rest, and a batch as in the audio attention.
@pytest.mark.parametrize("shapes", [((1, 1100), (1, 40), (1, 40)), ((3, 96), (3, 32), (3, 32))])
@pytest.mark.parametrize("scale", [WIDTH**-0.5, 0.25])
def test_fp32_attention_matches_fp64(device, shapes, scale):
    tensors = sample(*shapes, device=device)

    def call(q, k, v):
        return fp32_attention(q, k, v, dropout_p=0.0, softmax_scale=scale)  # as the vendor calls it

    actual = values_and_gradients(call, tensors, FP32)
    assert {x.dtype for x in actual} == {FP32}
    expected = values_and_gradients(
        lambda q, k, v: written_out(q, k, v, scale), tensors, torch.float64
    )
    check_tier(actual, expected)
    with torch.no_grad():
        assert torch.equal(call(*tensors), actual[0])


def varlen_arguments(q_lens, k_lens, device):
    ends = [
        torch.tensor([0, *x], device=device).cumsum(0).to(torch.int32) for x in (q_lens, k_lens)
    ]
    names = ("cu_seqlens_q", "cu_seqlens_k", "max_seqlen_q", "max_seqlen_k")
    return dict(zip(names, (*ends, max(q_lens), max(k_lens))))


def test_fp32_attention_varlen_matches_fp64(device):
    q_lens, k_lens = [96, 40], [17, 50]
    tensors = sample((136,), (67,), (67,), device=device)
    lengths = varlen_arguments(q_lens, k_lens, device)

    def reference(q, k, v):
        parts = zip(q.split(q_lens), k.split(k_lens), v.split(k_lens))
        return torch.cat([written_out(*part) for part in parts])

    def call(q, k, v):
        return fp32_attention_varlen(q=q, k=k, v=v, **lengths)

    check_tier(
        values_and_gradients(call, tensors, FP32),
        values_and_gradients(reference, tensors, torch.float64),
    )


class LargestTensor(TorchDispatchMode):
    """The size of the largest tensor that an operator returned."""

    nbytes = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        if isinstance(output, torch.Tensor):
            self.nbytes = max(self.nbytes, output.nbytes)
        return output


def test_fp32_attention_does_not_keep_the_scores():
    """A full-size call would need 160 GiB for them, so the backward computes them again."""
    q, k, v = (x.requires_grad_() for x in sample((1, 1100), (1, 400), (1, 400)))
    kept = []
    with torch.autograd.graph.saved_tensors_hooks(
        lambda x: kept.append(x.nbytes) or x, lambda x: x
    ):
        with LargestTensor() as largest:
            fp32_attention(q, k, v).sum().backward()
    one_chunk = 512 * 400 * HEADS * 4
    assert max(kept) < one_chunk
    assert largest.nbytes == one_chunk  # never the scores of all 1100 queries


def test_fp32_attention_rejects_wrong_inputs():
    q, k, v = sample((2, 8), (2, 5), (2, 5))
    for wrong, message in (
        ((q.to(BF16), k, v), "float32"),
        ((q, k.half(), v), "float32"),
        ((q, k, v.double()), "float32"),
        ((q, k[:1], v[:1]), "shape"),  # these would broadcast
        ((q, k[:, :, :1], v[:, :, :1]), "shape"),
        ((q, k, v[:, :, :1]), "shape"),
        ((q, k, v[:, :1]), "shape"),
        ((q[..., :64], k, v), "shape"),
        ((q[0], q[0], q[0]), "shape"),
        ((q[:, :0], k, v), "shape"),
        ((q, k[:, :0], v[:, :0]), "shape"),
    ):
        with pytest.raises(ValueError, match=message):
            fp32_attention(*wrong)
    with pytest.raises(ValueError, match="dropout"):
        fp32_attention(q, k, v, dropout_p=0.1)
    with pytest.raises(TypeError):
        fp32_attention(q, k, v, causal=True)
    lengths = varlen_arguments([8], [5], "cpu")
    fp32_attention_varlen(q[0], k[0], v[0], **lengths)
    for name in ("cu_seqlens_q", "cu_seqlens_k"):
        for wrong in ([0, 4], [1, 9], [0, 4, 8]):
            changed = {**lengths, name: torch.tensor(wrong, dtype=torch.int32)}
            with pytest.raises((ValueError, RuntimeError)):
                fp32_attention_varlen(q[0], k[0], v[0], **changed)
    for changed in (
        {"max_seqlen_q": 9},
        {"max_seqlen_k": 4},
        {"cu_seqlens_q": torch.tensor([0, 4, 8]), "max_seqlen_q": 4},  # two samples and one
    ):
        with pytest.raises(ValueError, match="lengths"):
            fp32_attention_varlen(q[0], k[0], v[0], **{**lengths, **changed})


def test_fp32_attention_against_flash_attention_on_the_card():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    flash_attn = pytest.importorskip("flash_attn")
    tensors = sample((2, 1100), (2, 64), (2, 64), dtype=BF16, device="cuda")
    check_tier(
        values_and_gradients(flash_attn.flash_attn_func, tensors, BF16),
        values_and_gradients(fp32_attention, tensors, FP32),
        "bfloat16",
    )
    tensors, lengths = [x[0] for x in tensors], varlen_arguments([700, 400], [24, 40], "cuda")
    actual, expected = (
        values_and_gradients(lambda q, k, v: call(q, k, v, **lengths), tensors, dtype)
        for call, dtype in (
            (flash_attn.flash_attn_varlen_func, BF16),
            (fp32_attention_varlen, FP32),
        )
    )
    check_tier(actual, expected, "bfloat16")


# --- From a run to a verdict ---


@pytest.fixture
def cpu_profile(monkeypatch, tmp_path):
    # There is no FlashAttention on the CPU. The official run there uses softmax in BF16.
    components = {"dit": {"aten::_softmax": ["bfloat16"]}}
    entry = {"identity": read_identity(torch.device("cpu")), "components": components}
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps({"cpu": {**entry, "memory": []}}))
    monkeypatch.setattr(strict_profile, "PROFILES", path)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    return "cpu"


def recorded(call, profile_id="cpu"):
    with record_run(profile_id, "dit") as run:
        output = call()
    return output, run.record


def test_recorder_shows_a_cast_inside_the_fp32_run(cpu_profile):
    x = torch.ones(1, 8, 2, 4)
    for call in (
        lambda: fp32_attention(x.to(BF16).float(), x, x),
        lambda: fp32_attention(x, x, x) + x.half(),
        lambda: written_out(x.to(BF16), x.to(BF16), x.to(BF16)).float(),
    ):
        with refused("got"):
            check_fp32_run(recorded(call)[1])

    def second_try():
        with pytest.raises(IndexError):
            torch.softmax(x, dim=9)
        return fp32_attention(x, x, x)

    with refused("a call of aten::_softmax raised"):
        check_fp32_run(recorded(second_try)[1])
    leaf = x.clone().requires_grad_()
    record = recorded(lambda: fp32_attention(leaf, leaf, leaf).sum().backward())[1]
    check_fp32_run(record)
    assert record.routes["aten::_softmax"] == 2  # the forward, and again in the backward


def test_from_the_runs_to_a_verdict(cpu_profile, tmp_path):
    """What row 41 does for one stream of one block, and row 22 after the approval."""
    generator = torch.Generator().manual_seed(17)
    weight = torch.randn(64, 64, generator=generator).to(BF16) / 8
    inputs = [torch.randn(1, 24, 64, generator=generator).to(BF16) for _ in range(7)]

    def block(x, weight, attention):
        x = (x @ weight).view(1, 24, 4, 16)
        return attention(x, x, x).flatten(2)

    def official(xs):
        outputs, record = recorded(
            lambda: [block(x, weight, lambda q, k, v: written_out(q, k, v, 0.25)) for x in xs]
        )
        required = {"aten::_softmax": len(xs)}
        return outputs, check_reference_run(record, "cpu", required=required), record

    def fp32(xs):  # the inputs and the weight are widened before the record begins
        wide, wide_weight = [x.float() for x in xs], weight.float()
        outputs, record = recorded(lambda: [block(x, wide_weight, fp32_attention) for x in wide])
        return outputs, check_fp32_run(record), record

    runs = [official(inputs[:6]), official(inputs[:6]), fp32(inputs[:6])]
    with refused("got"):
        check_fp32_run(runs[0][2])
    with refused("aten::_softmax with ['float32']"):
        check_reference_run(runs[2][2], "cpu", required={"aten::_softmax": 6})

    def samples(*checks):
        for i in range(6):
            yield tuple(
                RunTensor(outputs[i], record.run_id, "seed17", f"{i:064x}", check)
                for (outputs, _, record), check in zip(runs, checks, strict=True)
            )

    names = {"profile_id": "cpu", "fixture_version": "v1", "stream": "attn", "block": "blocks.0"}
    checks = [check for _, check, _ in runs]
    entry = propose(samples(*checks), **names)
    first, again, exact = (record for *_, record in runs)
    assert dict(entry.official_records) == {x.run_id: x.digest for x in (first, again)}
    assert dict(entry.fp32_records) == {exact.run_id: exact.digest}
    assert 0 < entry.limits.relative_l2 < 0.1
    url = "https://github.com/RL-Align/RL-Kernel/pull/1500#pullrequestreview-1"
    entry = approve(entry, reviewed_sha256=entry.values_sha256, approval_url=url)

    where = ("seed42", "f" * 64)
    theirs, wide = (
        RunTensor(outputs[0], record.run_id, *where, check)
        for outputs, check, record in (official(inputs[6:]), fp32(inputs[6:]))
    )
    # Rounding the FP32 values once is as close to them as BF16 can be, on every machine.
    native = wide.tensor.to(BF16)

    def verdict(native, theirs=theirs, wide=wide):
        ours = RunTensor(native, "native", *where)
        return grade([entry], ours, theirs, boundary="step0", fp32=wide, **names)

    assert verdict(native)
    for factor in (0, 0.5, 1.1):
        assert not verdict((native.float() * factor).to(BF16))

    # No check, the check of the other kind, and the check of another run of the same kind.
    for side, function in enumerate(
        ("check_reference_run", "check_reference_run", "check_fp32_run")
    ):
        own, kind = runs[side][2], "official" if side == 2 else "fp32"
        others = (
            None,
            RunCheck(kind, own.run_id, own.digest),
            (wide if side == 2 else theirs).check,
        )
        for other in others:
            wrong = [*checks[:side], other, *checks[side + 1 :]]
            with pytest.raises(ValueError, match=f"{own.run_id}.* did not pass {function}"):
                propose(samples(*wrong), **names)
    for other in (None, wide.check, checks[0]):
        with pytest.raises(ValueError, match="did not pass check_reference_run"):
            verdict(native, theirs=dataclasses.replace(theirs, check=other))
    for other in (None, theirs.check, checks[2]):
        with pytest.raises(ValueError, match="did not pass check_fp32_run"):
            verdict(native, wide=dataclasses.replace(wide, check=other))

    # The approval covers the list of runs.
    path = tmp_path / "thresholds.json"
    save([entry], path)
    assert load_registry(["cpu"], path) == (entry,)
    text = path.read_text()
    for old in (first.run_id, first.digest):
        path.write_text(text.replace(old, "e" * len(old)))
        with pytest.raises(ValueError, match="changed after its approval"):
            load_registry(["cpu"], path)


def test_pinned_block_on_the_card():
    """The official block as released, then in FP32: each check accepts its own run only."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":  # cuBLAS has read it by now
        pytest.skip("start pytest with CUBLAS_WORKSPACE_CONFIG=:4096:8")
    pytest.importorskip("flash_attn")
    vendor = pytest.importorskip("longcat_video.modules.avatar.longcat_video_dit_avatar")
    try:
        profile_id = current_profile_id()
    except StrictProfileError as error:
        pytest.skip(str(error))
    config = dict(hidden_size=128, num_heads=2, caption_channels=64, adaln_tembed_dim=64)
    config |= dict(frequency_embedding_size=64, cp_split_hw=(1, 1), text_tokens_zero_pad=True)
    config |= dict(audio_block=5, audio_channel=32, intermediate_dim=64, output_dim=64)
    with torch.random.fork_rng():
        torch.manual_seed(17)
        dit = vendor.LongCatVideoAvatarTransformer3DModel(depth=1, enable_flashattn2=True, **config)
    dit = dit.cuda().bfloat16()
    check_vendor_attention(dit)
    generator = torch.Generator().manual_seed(1210)
    shapes = ((1, 16, 3, 16, 16), (1, 1, 16, 64), (1, 9, 5, 5, 32), (1, 16, 3, 16, 16))
    tensors = [torch.randn(*shape, generator=generator).cuda().to(BF16) for shape in shapes]
    mask = torch.ones(1, 16, dtype=torch.int64).cuda()
    timestep = torch.tensor([[0.0, 875.0, 875.0]]).cuda().to(BF16)

    def run(tensors, timestep):
        latents, text, audio, cotangent = tensors
        output = dit(latents, timestep, text, mask, num_cond_latents=1, audio_embs=audio)
        output.backward(cotangent.float())
        return output.detach()

    before = read_flags()
    official, record = recorded(lambda: run(tensors, timestep), profile_id)
    counts = {FORWARD: 3, BACKWARD: 3, VARLEN: 1, VARLEN_BACKWARD: 1}
    check_reference_run(record, profile_id, required=counts)
    assert {name: record.flags[name] for name in before} == before
    with refused("flags.cudnn_tf32 is True"):  # PyTorch's default
        check_fp32_run(record)

    dit.float()
    dit.zero_grad()
    wide, wide_timestep = [x.float() for x in tensors], timestep.float()
    names = {"flash_attn_func": fp32_attention, "flash_attn_varlen_func": fp32_attention_varlen}
    with strict_environment(profile_id), patch.multiple("flash_attn", **names):
        exact, record = recorded(lambda: run(wide, wide_timestep), profile_id)
        # The vendor widens BF16 inputs itself, inside the record.
        with refused("aten::_to_copy got"):
            check_fp32_run(recorded(lambda: run(tensors, timestep), profile_id)[1])
    check_fp32_run(record)
    # Four attention calls, and each again in the backward.
    with refused("aten::_softmax ran 8 times, expected 0"):
        check_reference_run(record, profile_id, required=counts)
    distance = float((official - exact).norm() / exact.norm())
    print(f"official against FP32: relative L2 {distance:.2e}")
    assert 0 < distance < 0.5 and math.isfinite(float(exact.norm()))
