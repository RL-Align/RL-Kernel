# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from rl_engine.reference.mhc.qwen4_hc import RANK, WIDTH
from tools.validation.operators.check_qwen4_hc_projection import (
    batch_controls,
    delta,
    diagnostics,
    gradients,
    require_launch,
    split_rows,
    stages,
    synthetic,
    veomni,
)


def _fixture():
    x = torch.ones(1, WIDTH, dtype=torch.bfloat16)
    w = torch.zeros(RANK, WIDTH, dtype=x.dtype)
    w[0, 0] = 1
    u = torch.zeros(WIDTH, RANK, dtype=x.dtype)
    u[:, 0] = 1
    return x, w, u


@pytest.mark.parametrize("site", ["down", "up", "silu"])
def test_provider_isolation(site):
    x, w, u = _fixture()

    def linear(a, b):
        here = "down" if b is w else "up"
        return F.linear(a, b) + float(here == site)

    def silu(t):
        return F.silu(t / 4) + float(site == "silu")

    report = diagnostics(x, stages(x, w, u, linear=linear, silu=silu))
    assert bool(report["down"]["changed"]) == (site == "down")
    assert bool(report["silu_same_eager_input"]["changed"]) == (site == "silu")
    assert bool(report["up_same_eager_input"]["changed"]) == (site == "up")
    assert report["mix_fixed_up"]["changed"]
    assert bool(report["mix_fixed_up_eager_down"]["changed"]) == (site != "down")


def test_eager_control_gradients_and_scope():
    x, w, u = _fixture()

    def act(t):
        return F.silu(t / 4)

    result = gradients(x, w, u, silu=act, up_linear=F.linear)
    assert set(result) == {"mix", "dx", "ddown", "dup"}
    assert not any(d["changed"] for d in result.values())
    with pytest.raises(ValueError, match="unpacked"):
        stages(x, F.pad(w, (0, 0, 0, 4)), u, linear=F.linear, silu=act)


def test_gate_materializes_bf16_before_mean():
    x = torch.full((1, WIDTH), 1.5, dtype=torch.bfloat16)
    assert (veomni(x, torch.full_like(x, 0.5)) == 0.9296875).all()


def test_raw_comparison_preserves_zero_sign_and_rejects_nonfinite():
    x = torch.zeros(1, dtype=torch.bfloat16)
    assert delta(x, -x) == dict(changed=1, words=1, max_abs=0.0)
    with pytest.raises(ValueError, match="Nonfinite"):
        delta(x, x + float("nan"))
    with pytest.raises(ValueError, match="matching"):
        delta(x, x.float())


def test_split_counts_rows_and_words():
    x, w, _ = _fixture()

    def change(a):
        out = F.linear(a, w)
        if len(a) > 1:
            out[0, :2] += 1
        return out

    d = split_rows(x.repeat(3, 1), change)
    assert d["changed"] == 2 and d["rows"] == 1


def test_split_distinguishes_up_projection_drift():
    x, w, u = _fixture()

    def linear(a, b):
        out = F.linear(a, b)
        if b is u and len(a) > 1:
            out[0, 0] += 1
        return out

    d = batch_controls(x.repeat(2, 1), w, u, linear=linear, silu=lambda t: F.silu(t / 4))
    assert {k: v["changed"] for k, v in d.items()} == {
        "fixed_down": 0,
        "eager_down": 0,
        "public_mix": 0,
        "eager_mix": 0,
        "eager_down_fixed_up": 1,
    }


def test_launch_check_requires_both_cuda_kernels():
    def event(name, device=torch.autograd.DeviceType.CUDA):
        return SimpleNamespace(name=name, device_type=device)

    gemm = [event("_det_gemm_fp32_kernel")] * 4
    silu = [event("_down_silu_forward")] * 2
    cpu = event("_down_silu_forward", torch.autograd.DeviceType.CPU)
    for events in ([], gemm[1:] + silu, gemm + silu[:1] + [cpu]):
        with pytest.raises(RuntimeError, match="Missing CUDA"):
            require_launch(events)
    assert len(require_launch(gemm + silu)) == 6


def test_synthetic_reproducible():
    with pytest.raises(ValueError, match="positive"):
        synthetic(0, "cpu")
    a = synthetic(3, "cpu")
    b = synthetic(3, "cpu")
    assert all(torch.equal(t, b[k]) for k, t in a.items())
    s = stages(a["normalized"], a["down"], a["up"], linear=F.linear, silu=lambda t: F.silu(t / 4))
    assert not any(d["changed"] for d in diagnostics(a["normalized"], s).values())


def test_gradient_check_detects_backward_only_drift():
    x, w, u = _fixture()

    def same_values_double_gradient(a):
        low = F.silu(a / 4)
        return low + (low - low.detach())

    result = gradients(x, w, u, silu=same_values_double_gradient, up_linear=F.linear)
    assert result["mix"]["changed"] == result["dup"]["changed"] == 0
    assert result["ddown"]["changed"] > 0


@pytest.mark.cuda_only
@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] < 8,
    reason="Requires NVIDIA SM80+",
)
def test_fixed_projection_split_and_repeat():
    from rl_engine.backends.cuda.mhc.qwen4_hc import down_silu_cuda, linear_cuda

    data = synthetic(33, "cuda")
    inputs = data["normalized"], data["down"], data["up"]

    def act(t):
        return down_silu_cuda(t)[0]

    result = batch_controls(*inputs, linear=linear_cuda, silu=act)
    assert result["fixed_down"]["changed"] == result["public_mix"]["changed"] == 0
    first = stages(*inputs, linear=linear_cuda, silu=act)
    second = stages(*inputs, linear=linear_cuda, silu=act)
    for key in ("fixed_down", "fixed_low", "fixed_up"):
        assert delta(first[key], second[key])["changed"] == 0
