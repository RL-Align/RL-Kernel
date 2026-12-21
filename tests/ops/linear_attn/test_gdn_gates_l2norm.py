# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #954 row 19: Gated DeltaNet FP32 gates and Q/K L2 norm at Qwen3.8-27B size.

16 q/k heads, 48 value heads, head dim 128, scale 128 ** -0.5. The CUDA kernel is held bitwise to
an executable specification written here in plain PyTorch (explicit FP32 operations in the pinned
order); the Triton port is held to the FP32 golden and to its own invariances. The difference from
the CPU reference of ``reference/linear_attn`` is measured and reported, not required to be zero.
Lines starting with ``[`` are report-only (run with ``-s``).
"""

import time

import pytest
import torch

from rl_engine.backends.cuda.linear_attn.gates_l2norm import gdn_gates_l2norm_cuda
from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.backends.shared.triton.linear_attn.gates_l2norm import (
    _TRITON_AVAILABLE as _HAS_TRITON,
)
from rl_engine.backends.shared.triton.linear_attn.gates_l2norm import gdn_gates_l2norm_triton
from rl_engine.reference.linear_attn.gated_delta_rule import _l2_normalize, _softplus

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

DEV = "cuda"
H, HV, K = 16, 48, 128
WIDTH = 2 * H * K + HV * K  # 10240
SCALE = K**-0.5
FAMILIES = ("cuda", "triton")


def _family_skip(name):
    if name == "triton":
        return None if _HAS_TRITON else "Triton is unavailable"
    if not (_EXT_AVAILABLE and hasattr(_C, "gdn_gates_l2norm")):
        return "extension built without the gdn_gates_l2norm kernel"
    return None


@pytest.fixture(params=FAMILIES)
def family(request):
    reason = _family_skip(request.param)
    if reason:
        pytest.skip(f"{request.param}: {reason}")
    return request.param


def _op(family, qkv, a, b, A, dt, **kwargs):
    fn = gdn_gates_l2norm_cuda if family == "cuda" else gdn_gates_l2norm_triton
    return fn(qkv, a, b, A, dt, num_k_heads=H, head_dim=K, scale=SCALE, **kwargs)


def _bits(t):
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def _same(a, b):
    return torch.equal(_bits(a), _bits(b))


def _inputs(tokens, dtype=torch.bfloat16, param_dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    qkv = (torch.randn(tokens, WIDTH, generator=g) * 3).to(dtype)
    a = (torch.randn(tokens, HV, generator=g) * 4).to(dtype)
    b = (torch.randn(tokens, HV, generator=g) * 4).to(dtype)
    A_log = (torch.randn(HV, generator=g) * 0.5).to(param_dtype)
    dt_bias = (torch.randn(HV, generator=g) * 2).to(param_dtype)
    return tuple(t.to(DEV) for t in (qkv, a, b, A_log, dt_bias))


def _spec_l2(x, eps=1e-6):
    """x [R, K] FP32: lane j folds x[j], x[j+32], ...; xor butterfly 16..1; x / sqrt(sum + eps)."""
    rows, width = x.shape
    sq = x * x
    partial = sq[:, :32].clone()
    for i in range(1, width // 32):
        partial = partial + sq[:, 32 * i : 32 * i + 32]
    lane = torch.arange(32, device=x.device)
    for offset in (16, 8, 4, 2, 1):
        partial = partial + partial[:, lane ^ offset]
    return x / torch.sqrt(partial[:, :1] + eps)


def _spec(qkv, a, b, A_log, dt_bias, normalize=True):
    tokens = qkv.shape[0]
    x = qkv.float()
    q = x[:, : H * K].reshape(tokens * H, K)
    k = x[:, H * K : 2 * H * K].reshape(tokens * H, K)
    if normalize:
        q, k = _spec_l2(q), _spec_l2(k)
    q = (q * SCALE).reshape(tokens, H, K)
    k = k.reshape(tokens, H, K)
    xs = a.float() + dt_bias.float()
    sp = torch.where(xs > 20.0, xs, torch.log1p(torch.exp(torch.where(xs > 20.0, 0 * xs, xs))))
    g = (-torch.exp(A_log.float())) * sp
    beta = 1.0 / (1.0 + torch.exp(-b.float()))
    return q, k, g, beta


@pytest.mark.parametrize(
    ("dtype", "param_dtype"),
    [
        (torch.bfloat16, torch.float32),
        (torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.float32),
        (torch.float16, torch.float16),
    ],
)
def test_cuda_bits_equal_the_executable_spec(dtype, param_dtype):
    reason = _family_skip("cuda")
    if reason:
        pytest.skip(reason)
    args = _inputs(130, dtype, param_dtype)
    got = _op("cuda", *args)
    want = _spec(*args)
    for name, x, y in zip(("q", "k", "g", "beta"), got, want, strict=True):
        assert x.dtype == torch.float32 and _same(x, y), name


def test_unnormalized_path_scales_q_only(family):
    args = _inputs(33)
    got = _op(family, *args, use_qk_l2norm=False)
    want = _spec(*args, normalize=False)
    # q and k are products only, bit for bit in both ports; Triton's exp differs in g and beta
    compared = 4 if family == "cuda" else 2
    assert all(_same(x, y) for x, y in zip(got[:compared], want[:compared], strict=True))


def test_extreme_gate_inputs_follow_the_pinned_softplus_branch():
    reason = _family_skip("cuda")
    if reason:
        pytest.skip(reason)
    qkv, a, b, A_log, dt_bias = _inputs(4)
    a = torch.tensor([[-30.0], [0.0], [19.9], [25.0]], device=DEV).repeat(1, HV).bfloat16()
    b = torch.tensor([[-30.0], [0.0], [8.0], [30.0]], device=DEV).repeat(1, HV).bfloat16()
    dt_bias = torch.zeros(HV, device=DEV)
    q, k, g, beta = _op("cuda", qkv, a, b, A_log, dt_bias)
    want = _spec(qkv, a, b, A_log, dt_bias)
    assert all(_same(x, y) for x, y in zip((q, k, g, beta), want, strict=True))
    assert all(torch.isfinite(t).all() for t in (q, k, g, beta))
    assert (g <= 0).all()  # -exp(A_log) * softplus >= 0 in magnitude, sign negative or -0


def test_each_row_is_invariant_to_batch_size_position_and_order(family):
    args = _inputs(150)
    full = _op(family, *args)
    qkv, a, b, A, dt = args
    for lo, hi in ((0, 1), (7, 8), (149, 150), (3, 90)):
        part = _op(
            family, qkv[lo:hi].contiguous(), a[lo:hi].contiguous(), b[lo:hi].contiguous(), A, dt
        )
        assert all(_same(p, f[lo:hi]) for p, f in zip(part, full, strict=True)), (lo, hi)
    perm = torch.randperm(150, generator=torch.Generator().manual_seed(1)).to(DEV)
    shuffled = _op(
        family, qkv[perm].contiguous(), a[perm].contiguous(), b[perm].contiguous(), A, dt
    )
    assert all(_same(s, f[perm]) for s, f in zip(shuffled, full, strict=True))


def test_training_and_rollout_entries_give_equal_bits(family):
    qkv, a, b, A, dt = _inputs(64)
    qkv, a, b = (t.clone().requires_grad_(False) for t in (qkv, a, b))
    with torch.no_grad():
        rollout = _op(family, qkv, a, b, A, dt)
    with torch.enable_grad():
        leaves = (t.clone().requires_grad_(True) for t in (qkv, a, b, A))
        train = _op(family, *leaves, dt)
    # one-token decode calls (the rollout shape) against the packed training call
    decode = [
        _op(
            family,
            qkv[i : i + 1].contiguous(),
            a[i : i + 1].contiguous(),
            b[i : i + 1].contiguous(),
            A,
            dt,
        )
        for i in range(64)
    ]
    for j, (r, t) in enumerate(zip(rollout, train, strict=True)):
        assert _same(r, t)
        assert _same(torch.cat([d[j] for d in decode]), r)


def test_triton_is_within_fp32_roundoff_of_the_spec():
    reason = _family_skip("triton")
    if reason:
        pytest.skip(reason)
    args = _inputs(130)
    got, want = _op("triton", *args), _spec(*args)
    cuda = _op("cuda", *args) if not _family_skip("cuda") else None
    for name, x, y in zip(("q", "k", "g", "beta"), got, want, strict=True):
        err = ((x - y).abs() / y.abs().clamp_min(1e-30)).max().item()
        print(f"[gates-triton-vs-spec] {name} max_rel={err:.2e}")
        assert err < 2e-6, name
    if cuda is not None:
        equal = torch.cat(
            [(_bits(x) == _bits(y)).flatten() for x, y in zip(got, cuda, strict=True)]
        )
        print(f"[gates-triton-vs-cuda] bits_equal={equal.float().mean().item():.5f}")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_triton_l2_norm_follows_the_declared_fold_bit_for_bit(dtype):
    reason = _family_skip("triton")
    if reason:
        pytest.skip(reason)
    args = _inputs(130, dtype)
    got, want = _op("triton", *args), _spec(*args)
    assert _same(got[0], want[0]) and _same(got[1], want[1])


def test_zero_heads_and_a_host_dt_bias_are_rejected(family):
    qkv, a, b, A, dt = _inputs(4)
    fn = gdn_gates_l2norm_cuda if family == "cuda" else gdn_gates_l2norm_triton
    with pytest.raises(ValueError, match="positive"):
        fn(qkv, a, b, A, dt, num_k_heads=0, head_dim=K, scale=SCALE)
    with pytest.raises(ValueError, match="dt_bias"):
        _op(family, qkv, a, b, A, dt.cpu())


def test_difference_from_the_cpu_reference_is_reported():
    reason = _family_skip("cuda")
    if reason:
        pytest.skip(reason)
    qkv, a, b, A, dt = _inputs(256)
    q, k, g, beta = _op("cuda", qkv, a, b, A, dt)
    ref_k = _l2_normalize(qkv.float()[:, H * K : 2 * H * K].reshape(256, H, K).cpu()).to(DEV)
    differ = (_bits(k) != _bits(ref_k)).float().mean().item()
    err = ((k - ref_k).abs() / ref_k.abs().clamp_min(1e-30)).max().item()
    print(f"[gates-l2-vs-cpu-reference] k elements_differing={differ:.4f} max_rel={err:.2e}")
    xs = a.float() + dt.float()
    ref_g = ((-torch.exp(A.cpu())) * _softplus(xs.cpu())).to(DEV)
    differ_g = (_bits(g) != _bits(ref_g)).float().mean().item()
    print(f"[gates-g-vs-cpu-reference] elements_differing={differ_g:.4f}")
    x = torch.tensor([-20.0], device=DEV)
    print(
        f"[softplus-form] x=-20 log1p(exp)={torch.log1p(torch.exp(x)).item():.6e} "
        f"log(1+exp)={torch.log(1 + torch.exp(x)).item():.6e}"
    )
    assert err < 1e-5


def test_invalid_arguments_are_rejected(family):
    qkv, a, b, A, dt = _inputs(4)
    with pytest.raises(ValueError):
        _op(family, qkv[:, :-1].contiguous(), a, b, A, dt)
    with pytest.raises(ValueError):
        _op(family, qkv, a.float(), b, A, dt)
    with pytest.raises(ValueError):
        _op(family, qkv, a, b, A, dt.bfloat16())
    with pytest.raises(ValueError):
        _op(family, qkv, a, b[:, :-1].contiguous(), A, dt)


def test_l1_size_runs_and_reports_time(family):
    qkv, a, b, A, dt = _inputs(8192)
    _op(family, qkv, a, b, A, dt)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        out = _op(family, qkv, a, b, A, dt)
    torch.cuda.synchronize()
    print(f"[gates-l1] {family} {(time.perf_counter() - t0) / 5 * 1e3:.2f} ms for 8192 tokens")
    assert all(torch.isfinite(t).all() for t in out)


def test_strided_parameter_vectors_give_the_same_bits(family):
    qkv, a, b, A, dt = _inputs(5)
    want = _op(family, qkv, a, b, A, dt)
    strided = tuple(torch.stack([t, -t], dim=1)[:, 0] for t in (A, dt))
    assert not strided[0].is_contiguous()
    got = _op(family, qkv, a, b, *strided)
    assert all(_same(x, y) for x, y in zip(want, got))


def test_a_nan_gate_input_stays_nan(family):
    qkv, a, b, A, dt = _inputs(4)
    a[1] = float("nan")
    g = _op(family, qkv, a, b, A, dt)[2]
    assert torch.isnan(g[1]).all() and torch.isfinite(g[0]).all()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_triton_runs_on_the_device_of_its_inputs():
    reason = _family_skip("triton")
    if reason:
        pytest.skip(reason)
    args = _inputs(8)
    want = _op("triton", *args)
    assert torch.cuda.current_device() == 0
    # through the host: a GPU-to-GPU copy would open peer access and hide a wrong launch device
    got = _op("triton", *(t.cpu().to("cuda:1") for t in args))
    assert all(_same(x.cpu(), y.cpu()) for x, y in zip(got, want, strict=True))
