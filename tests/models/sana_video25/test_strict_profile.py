# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for the SANA-Video 2.5 strict CUDA profile (RFC #1177 row 07)."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from rl_engine.models.sana_video25 import strict_profile
from rl_engine.models.sana_video25.evidence import _check_profile, compute_profile_digest
from rl_engine.models.sana_video25.strict_profile import (
    SANA25_H100NVL,
    RouteTable,
    StrictProfileError,
    StrictRoute,
    first_trace_difference,
    read_math_settings,
)

pytestmark = pytest.mark.unit

H100_NVL = {
    "name": "NVIDIA H100 NVL",
    "capability": (9, 0),
    "sm_count": 132,
    "total_memory_mib": 95830,
    "index": 0,
}
A100 = {"name": "NVIDIA A100-SXM4-80GB", "capability": (8, 0), "sm_count": 108}
SOFTWARE = {
    "torch": "2.16.0+cu132",
    "cuda_runtime": "13.2",
    "cudnn": "92801",
    "cublaslt": "130400",
}
ENVIRON = {
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    "CUBLASLT_WORKSPACE_SIZE": "1",
    "NVIDIA_TF32_OVERRIDE": "0",
}


@pytest.fixture(autouse=True)
def _blas_library_stand_in(monkeypatch):
    """A CPU-only wheel has no cuBLASLt to select, so keep the BLAS setting in a stand-in."""
    if torch.version.cuda is not None:
        return
    state = {"value": "cublas"}
    monkeypatch.setitem(
        strict_profile.MATH_SETTINGS,
        "preferred_blas_library",
        (lambda: state["value"], lambda value: state.update(value=value)),
    )


@pytest.fixture(autouse=True)
def _restore_settings(_blas_library_stand_in):
    """Every test leaves the process math settings and active session as it found them."""
    before = read_math_settings()
    yield
    strict_profile._apply_math_settings(before)
    strict_profile._ACTIVE = None
    assert read_math_settings() == before


def _activate_profile(profile, **overrides):
    kwargs = {"mode": "strict", "device": H100_NVL, "software": SOFTWARE, "environ": ENVIRON}
    return profile.activate(**{**kwargs, **overrides})


def _activate(**overrides):
    kwargs = {
        "mode": "strict",
        "device": H100_NVL,
        "software": SOFTWARE,
        "environ": ENVIRON,
        **overrides,
    }
    return SANA25_H100NVL.activate(**kwargs)


def test_session_pins_settings_and_restores_them() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.matmul.allow_fp16_accumulation = True
    before = read_math_settings()
    with _activate() as session:
        assert read_math_settings() == dict(SANA25_H100NVL.math)
        assert read_math_settings()["allow_fp16_accumulation"] is False
        assert not session.signable
    assert session.signable
    assert read_math_settings() == before


def test_entry_refused_with_every_problem_listed() -> None:
    before = read_math_settings()
    environ = {**ENVIRON, "NVIDIA_TF32_OVERRIDE": "1"}
    environ.pop("CUBLASLT_WORKSPACE_SIZE")
    with pytest.raises(StrictProfileError) as info:
        _activate(device=A100, environ=environ)
    message = str(info.value)
    assert "CUBLASLT_WORKSPACE_SIZE=None" in message
    assert "NVIDIA_TF32_OVERRIDE='1'" in message
    assert "NVIDIA A100-SXM4-80GB" in message and "is not covered" in message
    # Only the device name is checked: an H100 PCIe is refused by name.
    with pytest.raises(StrictProfileError, match="is not covered"):
        _activate(device={**H100_NVL, "name": "NVIDIA H100 PCIe"})
    assert read_math_settings() == before


def test_device_is_matched_by_name_and_the_rest_is_recorded() -> None:
    """SM count and memory do not gate entry, but enter the record and its digest."""

    def record(device):
        with _activate(device={**device, "uuid": "GPU-x"}) as session:
            pass
        assert session.signable
        return session.record(rl_kernel_revision="abc123", driver="590.48.01")

    full = record(H100_NVL)
    other = record({**H100_NVL, "sm_count": 114, "total_memory_mib": 81559})
    assert other["device"]["sm_count"] == 114
    assert other["profile_digest"] != full["profile_digest"]


def test_software_versions_are_recorded_not_pinned() -> None:
    """Entry checks the SKU; another software stack enters but gets another digest."""
    other = {**SOFTWARE, "torch": "2.9.1+cu128", "cublaslt": "120804"}
    with _activate(software=other, device={**H100_NVL, "uuid": "GPU-x"}) as session:
        pass
    assert session.signable
    record = session.record(rl_kernel_revision="abc123", driver="590.48.01")
    assert record["software"]["torch"] == "2.9.1+cu128"
    with _activate(device={**H100_NVL, "uuid": "GPU-x"}) as session:
        pass
    pinned = session.record(rl_kernel_revision="abc123", driver="590.48.01")
    assert record["profile_digest"] != pinned["profile_digest"]


def test_mode_must_be_strict_or_audit() -> None:
    for mode in ("auto", "off"):
        with pytest.raises(StrictProfileError, match="runs only in"):
            _activate(mode=mode)


def test_setting_changed_inside_session_fails_on_exit() -> None:
    before = read_math_settings()
    with pytest.raises(StrictProfileError, match=r"matmul_allow_tf32=True, pinned False"):
        with _activate():
            torch.backends.cuda.matmul.allow_tf32 = True
    assert read_math_settings() == before
    # An exception raised inside the session is not masked by the settings check, but
    # the change is still recorded: a caller that catches the error cannot sign.
    with pytest.raises(KeyError):
        with _activate() as session:
            torch.backends.cudnn.benchmark = True
            raise KeyError("work failed")
    assert read_math_settings() == before
    assert not session.signable
    assert session.problems == [
        "settings changed inside the session: cudnn_benchmark=True, pinned False",
        "the session body raised KeyError",
    ]


def test_session_whose_body_raised_cannot_sign() -> None:
    """A kernel that fails after an eligible dispatch leaves the session unsignable."""
    with pytest.raises(RuntimeError):
        with _activate() as session:
            strict_profile.dispatch("matmul", "cublaslt", BF16_PAIR, accumulation_dtype="float32")
            raise RuntimeError("kernel failed")
    assert not session.signable
    assert session.problems == ["the session body raised RuntimeError"]


def test_audit_mode_records_problems_and_is_not_signable() -> None:
    with _activate(mode="audit", device=None) as session:
        assert read_math_settings() == dict(SANA25_H100NVL.math)
        torch.backends.cudnn.benchmark = True
    assert not session.signable
    assert session.problems == [
        "no CUDA device is visible",
        "settings changed inside the session: cudnn_benchmark=True, pinned False",
    ]


def test_only_one_session_at_a_time() -> None:
    with _activate():
        with pytest.raises(StrictProfileError, match="already active"):
            with _activate():
                pass
    with _activate():
        pass


def test_profile_must_pin_every_setting() -> None:
    math = dict(SANA25_H100NVL.math)
    math.pop("cudnn_sdp")
    with pytest.raises(StrictProfileError, match=r"unpinned \['cudnn_sdp'\]"):
        replace(SANA25_H100NVL, math=math)
    with pytest.raises(StrictProfileError, match=r"unknown \['allow_tf33'\]"):
        replace(SANA25_H100NVL, math={**SANA25_H100NVL.math, "allow_tf33": False})


def test_device_defaults_to_this_process() -> None:
    """``device=None`` means no GPU; leaving it out probes this process."""
    probed = strict_profile.cuda_device()
    with _activate(mode="audit", device=None) as session:
        pass
    assert "no CUDA device is visible" in session.problems
    activate = {"mode": "audit", "software": SOFTWARE, "environ": ENVIRON}
    with SANA25_H100NVL.activate(**activate) as session:
        pass
    if probed is None:
        assert "no CUDA device is visible" in session.problems
    else:
        covered = probed["name"] in SANA25_H100NVL.skus
        assert any("is not covered" in p for p in session.problems) is not covered


def test_read_software_reports_the_loaded_cublaslt() -> None:
    """cuBLASLt is its own wheel, so the torch version does not fix the GEMM kernels."""
    version = strict_profile.read_software()["cublaslt"]
    if torch.version.cuda is None:
        assert version is None
    else:
        assert version is not None and version.isdigit()


# --- provenance (row 02 profile record) ---------------------------------------------


def test_record_validates_as_a_row02_profile() -> None:
    with _activate(device={**H100_NVL, "uuid": "GPU-x"}) as session:
        pass
    record = session.record(rl_kernel_revision="abc123", driver="590.48.01")
    assert record["profile_digest"] == compute_profile_digest(record)
    _check_profile(record)
    assert record["signable"] and record["device"]["sm_count"] == 132
    assert record["software"]["rl_kernel_revision"] == "abc123"
    assert record["routes"]["version"] == SANA25_H100NVL.routes.version


def test_record_digest_binds_settings_but_not_runtime() -> None:
    def record(**overrides):
        with _activate(**overrides) as session:
            pass
        return session.record(rl_kernel_revision="abc123", driver="590.48.01")

    base = record(device={**H100_NVL, "uuid": "GPU-a"})
    other_card = record(device={**H100_NVL, "uuid": "GPU-b"})
    assert base["runtime"] != other_card["runtime"]
    assert base["profile_digest"] == other_card["profile_digest"]
    workspace = record(environ={**ENVIRON, "CUBLAS_WORKSPACE_CONFIG": ":16:8"})
    assert workspace["profile_digest"] != base["profile_digest"]
    with _activate(mode="audit", device={**A100, "total_memory_mib": 81920}) as session:
        pass
    audit = session.record(rl_kernel_revision="abc123", driver="590.48.01")
    assert not audit["signable"] and audit["profile_digest"] != base["profile_digest"]


def test_record_needs_a_device_and_driver() -> None:
    with _activate(mode="audit", device=None) as session:
        pass
    with pytest.raises(StrictProfileError, match="without a CUDA device"):
        session.record(rl_kernel_revision="abc123", driver="590.48.01")
    with _activate() as session:
        pass
    with pytest.raises(StrictProfileError, match="driver version is unknown"):
        session.record(rl_kernel_revision="abc123")


def test_record_of_an_incomplete_device_raises_a_profile_error() -> None:
    with _activate(mode="audit", device={"name": "NVIDIA H100 NVL", "uuid": "GPU-x"}) as session:
        pass
    with pytest.raises(StrictProfileError, match="device record lacks"):
        session.record(rl_kernel_revision="abc123", driver="590.48.01")


def test_only_an_ended_session_can_sign_or_record() -> None:
    """A record taken inside the session could miss a setting changed after it."""
    session = _activate(device={**H100_NVL, "uuid": "GPU-x"})
    assert not session.signable
    with pytest.raises(StrictProfileError, match="needs a session that has ended"):
        session.record(rl_kernel_revision="abc123", driver="590.48.01")
    with session:
        assert not session.signable
        with pytest.raises(StrictProfileError, match="needs a session that has ended"):
            session.record(rl_kernel_revision="abc123", driver="590.48.01")
    assert session.signable
    assert session.record(rl_kernel_revision="abc123", driver="590.48.01")["signable"]


# --- strict dispatch -----------------------------------------------------------------


class _FakeTensor:
    """Dtype, shape and device of a tensor, so dispatch checks run without a GPU."""

    def __init__(self, dtype=torch.bfloat16, shape=(4, 8), device="cuda:0", contiguous=True):
        self.dtype, self.shape, self.device = dtype, torch.Size(shape), torch.device(device)
        self._contiguous = contiguous

    def is_contiguous(self):
        return self._contiguous


BF16_PAIR = [_FakeTensor(), _FakeTensor(shape=(8, 2))]


def test_contiguous_route_rejects_a_strided_input() -> None:
    with _activate() as session:
        with pytest.raises(StrictProfileError, match="an input is not contiguous"):
            strict_profile.dispatch(
                "matmul",
                "cublaslt",
                [_FakeTensor(), _FakeTensor(shape=(8, 2), contiguous=False)],
                accumulation_dtype="float32",
            )
    assert not session.signable


def test_eligible_dispatch_is_traced_and_repeats_identically() -> None:
    traces = []
    for _ in range(2):
        with _activate() as session:
            strict_profile.dispatch("matmul", "cublaslt", BF16_PAIR, accumulation_dtype="float32")
        traces.append(session.trace)
    assert first_trace_difference(*traces) is None
    assert traces[0][0]["shapes"] == [[4, 8], [8, 2]]
    with _activate() as session:
        strict_profile.dispatch(
            "matmul",
            "cublaslt",
            [_FakeTensor(), _FakeTensor(shape=(8, 3))],
            accumulation_dtype="float32",
        )
    assert "call 0" in first_trace_difference(traces[0], session.trace)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (dict(op="softmax_attention", backend="fa3"), r"no route for .* in sana25-routes.v1"),
        (dict(backend="cublas"), r"backend 'cublas', route pins 'cublaslt'"),
        (dict(accumulation_dtype="bfloat16"), r"accumulation bfloat16, route pins float32"),
        (dict(inputs=[_FakeTensor(torch.float16), _FakeTensor(torch.float16)]), r"no route"),
        (dict(inputs=[_FakeTensor(device="cpu"), _FakeTensor()]), r"not on a CUDA device"),
        (
            dict(inputs=[_FakeTensor(torch.float8_e4m3fn), _FakeTensor(torch.uint16)]),
            r"unsupported input dtypes \['torch.float8_e4m3fn', 'torch.uint16'\]",
        ),
        (
            dict(provenance={"fallback": True, "prior_rejections": ["CUTLASS: not loaded"]}),
            r"fell back after \['CUTLASS: not loaded'\]",
        ),
        (dict(provenance={"fallback": False, "actual_backend": "triton"}), r"selected 'triton'"),
    ],
)
def test_unsupported_route_or_fallback_fails_closed(call, message) -> None:
    kwargs = {
        "op": "matmul",
        "backend": "cublaslt",
        "inputs": BF16_PAIR,
        "accumulation_dtype": "float32",
        **call,
    }
    op, backend, inputs = kwargs.pop("op"), kwargs.pop("backend"), kwargs.pop("inputs")
    with _activate():
        with pytest.raises(StrictProfileError, match=rf"rejected '{op}'.*{message}"):
            strict_profile.dispatch(op, backend, inputs, **kwargs)
    with _activate(mode="audit") as session:
        strict_profile.dispatch(op, backend, inputs, **kwargs)
    assert not session.signable and session.trace[0]["rejected"]


def test_dispatch_outside_a_session_does_nothing() -> None:
    assert strict_profile.dispatch("anything", "x", BF16_PAIR, accumulation_dtype="f") is None


def test_reference_execution_is_recorded() -> None:
    with _activate(device={**H100_NVL, "uuid": "GPU-x"}) as session:
        session.record_reference("audio_decoder", "official FP32 decoder")
        with pytest.raises(StrictProfileError, match="needs a reason"):
            session.record_reference("video_decoder", "")
    record = session.record(rl_kernel_revision="abc123", driver="590.48.01")
    assert record["runtime"]["reference_ops"] == ["audio_decoder"]


def test_route_table_only_grows() -> None:
    routes = SANA25_H100NVL.routes
    attention = StrictRoute("softmax_attention", ("bfloat16",) * 3, "bhsd", "fa3", "float32")
    grown = routes.extended("sana25-routes.v2", [attention])
    assert grown.lookup("softmax_attention", ("bfloat16",) * 3, "bhsd") == attention
    assert grown.digest != routes.digest
    with pytest.raises(StrictProfileError, match="needs a new version"):
        routes.extended(routes.version, [attention])
    with pytest.raises(StrictProfileError, match="already in"):
        grown.extended("sana25-routes.v3", [replace(routes.routes[0], backend="cublas")])
    with pytest.raises(StrictProfileError, match="duplicate routes"):
        RouteTable("t", (attention, attention))


# --- SDPA routes --------------------------------------------------------------------

SDPA_ROUTES = SANA25_H100NVL.routes.extended(
    "test-sdpa",
    [
        StrictRoute("softmax_attention", ("bfloat16",) * 3, "bhsd", "sdpa.flash", "float32"),
        StrictRoute(
            "softmax_attention", ("bfloat16",) * 3, "bhsd.masked", "sdpa.mem_efficient", "float32"
        ),
    ],
)
QKV = [_FakeTensor(shape=(1, 4, 128, 64))] * 3


def _sdpa_enabled() -> list[str]:
    settings = read_math_settings()
    return [
        name
        for name in ("flash_sdp", "mem_efficient_sdp", "math_sdp", "cudnn_sdp")
        if settings[name]
    ]


def test_sdpa_route_enables_only_its_backend_and_records_it() -> None:
    profile = replace(SANA25_H100NVL, routes=SDPA_ROUTES)
    with _activate_profile(profile) as session:
        assert _sdpa_enabled() == []
        with strict_profile.sdpa_route(
            "softmax_attention",
            QKV,
            backend="sdpa.flash",
            accumulation_dtype="float32",
            layout="bhsd",
        ) as entry:
            assert _sdpa_enabled() == ["flash_sdp"]
        assert _sdpa_enabled() == []
        with strict_profile.sdpa_route(
            "softmax_attention",
            QKV,
            backend="sdpa.mem_efficient",
            accumulation_dtype="float32",
            layout="bhsd.masked",
        ):
            assert _sdpa_enabled() == ["mem_efficient_sdp"]
    assert session.signable
    assert entry["backend"] == "sdpa.flash"
    assert [e["backend"] for e in session.trace] == ["sdpa.flash", "sdpa.mem_efficient"]


def test_sdpa_route_fails_closed_on_another_backend() -> None:
    profile = replace(SANA25_H100NVL, routes=SDPA_ROUTES)
    with _activate_profile(profile) as session:
        with pytest.raises(StrictProfileError, match="route pins 'sdpa.mem_efficient'"):
            with strict_profile.sdpa_route(
                "softmax_attention",
                QKV,
                backend="sdpa.flash",
                accumulation_dtype="float32",
                layout="bhsd.masked",
            ):
                pass
        assert _sdpa_enabled() == []
    assert not session.signable
    with pytest.raises(StrictProfileError, match="not an SDPA backend"):
        with strict_profile.sdpa_route(
            "softmax_attention", QKV, backend="fa3", accumulation_dtype="float32"
        ):
            pass


def test_caught_strict_rejection_still_makes_the_session_unsignable() -> None:
    """A caller that catches the error must not get a signable session."""
    with _activate() as session:
        with pytest.raises(StrictProfileError):
            strict_profile.dispatch("softmax_attention", "fa3", BF16_PAIR, accumulation_dtype="f")
    assert not session.signable
    assert session.problems and "rejected 'softmax_attention'" in session.problems[0]
    with pytest.raises(StrictProfileError):
        with _activate() as session:
            torch.backends.cuda.matmul.allow_tf32 = True
    assert not session.signable


def test_dispatch_sees_a_setting_changed_inside_the_session() -> None:
    """Code that turns on its own SDPA backend is caught at the next reported call."""
    with _activate() as session:
        with sdpa_kernel([SDPBackend.MATH]):
            with pytest.raises(StrictProfileError, match="math_sdp=True, pinned False"):
                strict_profile.dispatch(
                    "matmul", "cublaslt", BF16_PAIR, accumulation_dtype="float32"
                )
    assert not session.signable
    # Inside an SDPA route its own backend is expected, so a nested call is clean.
    with _activate_profile(replace(SANA25_H100NVL, routes=SDPA_ROUTES)) as session:
        with strict_profile.sdpa_route(
            "softmax_attention",
            QKV,
            backend="sdpa.flash",
            accumulation_dtype="float32",
            layout="bhsd",
        ):
            strict_profile.dispatch("matmul", "cublaslt", BF16_PAIR, accumulation_dtype="float32")
        strict_profile.dispatch("matmul", "cublaslt", BF16_PAIR, accumulation_dtype="float32")
    assert session.signable


def test_a_setting_that_cannot_be_applied_leaves_nothing_behind(monkeypatch) -> None:
    state = {"value": True}

    def refuse_false(value):
        if value is False:
            raise RuntimeError("this build cannot change cudnn.benchmark")
        state["value"] = value

    with monkeypatch.context() as patch:
        patch.setitem(
            strict_profile.MATH_SETTINGS, "cudnn_benchmark", (lambda: state["value"], refuse_false)
        )
        before = read_math_settings()
        with pytest.raises(StrictProfileError, match="cannot apply .*cannot change cudnn"):
            with _activate():
                pass
        assert read_math_settings() == before
    assert strict_profile.active_session() is None


def test_a_failed_restore_still_ends_the_session(monkeypatch) -> None:
    def fail(values):
        raise RuntimeError("restore failed")

    session = _activate()
    session.__enter__()
    with monkeypatch.context() as patch:
        patch.setattr(strict_profile, "_apply_math_settings", fail)
        with pytest.raises(RuntimeError, match="restore failed"):
            session.__exit__(None, None, None)
    assert strict_profile.active_session() is None
    assert not session.signable


def test_device_uuid_has_one_gpu_prefix(monkeypatch) -> None:
    props = SimpleNamespace(
        name="NVIDIA H100 NVL",
        major=9,
        minor=0,
        multi_processor_count=132,
        total_memory=95830 * 2**20,
        uuid="GPU-16e35fef",
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: props)
    assert strict_profile.cuda_device()["uuid"] == "GPU-16e35fef"
    assert strict_profile.cuda_device()["index"] == 0
    assert strict_profile.cuda_device(3)["index"] == 3
    props.uuid = "16e35fef"
    assert strict_profile.cuda_device()["uuid"] == "GPU-16e35fef"
    del props.uuid
    assert strict_profile.cuda_device()["uuid"] is None


def test_session_cannot_be_reentered_after_signing() -> None:
    with _activate() as session:
        pass
    assert session.signable
    with pytest.raises(StrictProfileError, match="cannot be reused"):
        with session:
            pass


def test_missing_cublaslt_probe_support(monkeypatch) -> None:
    monkeypatch.setattr(torch.version, "cuda", "13.2")
    monkeypatch.setattr(strict_profile.ctypes, "CDLL", lambda *args, **kwargs: object())
    assert strict_profile._cublaslt_version() is None
    monkeypatch.delattr(strict_profile.os, "RTLD_NOLOAD", raising=False)
    assert strict_profile._cublaslt_version() is None


def test_caught_sdpa_failure_rejects_trace_and_session() -> None:
    profile = replace(SANA25_H100NVL, routes=SDPA_ROUTES)
    with _activate_profile(profile) as session:
        with pytest.raises(RuntimeError, match="kernel failed"):
            with strict_profile.sdpa_route(
                "softmax_attention",
                QKV,
                backend="sdpa.flash",
                accumulation_dtype="float32",
                layout="bhsd",
            ):
                raise RuntimeError("kernel failed")
        assert _sdpa_enabled() == []
    assert not session.signable
    assert session.trace[0]["rejected"] == session.problems


def test_math_mapping_order_does_not_control_setter_order(monkeypatch) -> None:
    values = read_math_settings()
    calls = []
    for name, (getter, _) in strict_profile.MATH_SETTINGS.items():
        monkeypatch.setitem(
            strict_profile.MATH_SETTINGS, name, (getter, lambda value, key=name: calls.append(key))
        )
    strict_profile._apply_math_settings(dict(reversed(values.items())))
    assert calls == list(strict_profile.MATH_SETTINGS)


def test_dispatch_binds_the_admitted_device() -> None:
    """An input on another GPU would be signed under the admitted device's record."""
    other = [_FakeTensor(), _FakeTensor(device="cuda:1")]
    with _activate() as session:
        with pytest.raises(StrictProfileError, match="an input is on cuda:1, the session runs"):
            strict_profile.dispatch("matmul", "cublaslt", other, accumulation_dtype="float32")
    assert not session.signable
    unbound = {k: v for k, v in H100_NVL.items() if k != "index"}
    with _activate(mode="audit", device=unbound) as session:
        strict_profile.dispatch("matmul", "cublaslt", BF16_PAIR, accumulation_dtype="float32")
    assert any("the session device has no CUDA index" in p for p in session.problems)
