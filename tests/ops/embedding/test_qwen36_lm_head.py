# SPDX-License-Identifier: Apache-2.0
"""Single-card Qwen3.6 LM-head qualification (RFC 642, Task 17)."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from torch.nn import functional as F

from rl_engine.backends.cuda.embedding import lm_head as sm90
from rl_engine.backends.extension import _C
from rl_engine.backends.shared.triton.embedding import lm_head as triton_lm_head
from rl_engine.backends.shared.triton.embedding.lm_head import TritonLMHeadOp
from rl_engine.backends.shared.triton.gemm import TritonDetGemmOp
from rl_engine.integrations.engines.train.megatron.runtime import _canonical_column_input_gradient
from rl_engine.ops.autograd.backward_runtime import snapshot_backward_runtime
from rl_engine.ops.autograd.canonical_backward import canonical_backward_session
from rl_engine.ops.embedding.canonical_lm_head import (
    canonical_cuda_lm_head_fp32,
    canonical_row_lm_head,
)
from rl_engine.ops.gemm.canonical_linear import canonical_linear_fp32
from rl_engine.reference.gemm.det_gemm import DetGemmTreeReferenceOp

ROOT = Path(__file__).resolve().parents[3]
MODEL = json.loads((ROOT / "configs/models/qwen3_6_35b_a3b.json").read_text())["model_identity"][
    "config_fingerprint"
]
V, H = MODEL["vocab_size"], MODEL["hidden_size"]
# Megatron rounds to 128 * TP. V + 8 separately exercises an unaligned TP8 leaf.
TP8_PADDED_V = ((V + 1023) // 1024) * 1024
WS1 = json.loads((ROOT / "rl_engine/contracts/profiles/precision/ws1.json").read_text())[
    "judgments"
]
BF16 = torch.bfloat16
HOPPER = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="requires CUDA Hopper",
)
BACKENDS = ("sm90", "triton")
ENTRIES = ("forward", "forward_fp32")


def op(backend):
    return sm90.SM90LMHeadOp() if backend == "sm90" else TritonLMHeadOp()


def rand(*shape, dtype=BF16):
    return torch.randn(shape, device="cuda", dtype=dtype)


def bits(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    raw = torch.uint32 if actual.element_size() == 4 else torch.uint16
    assert torch.equal(actual.contiguous().view(raw), expected.contiguous().view(raw))


def accuracy(label, actual, expected, judgment="gradient_accuracy"):
    thresholds = WS1[judgment]["by_op_class"]["reduction"][str(actual.dtype).split(".")[-1]]
    err = actual.detach().double() - expected
    peak = err.abs().max()
    print(
        f"{label}: max_abs={peak.item():.9g} "
        f"relative-peak={(peak / expected.abs().max().clamp_min(1e-30)).item():.9g} "
        f"normalized_L2={(err.norm() / expected.norm().clamp_min(1e-30)).item():.9g}"
    )
    torch.testing.assert_close(
        actual.detach().double(),
        expected.double(),
        atol=thresholds["atol"],
        rtol=thresholds["rtol"],
    )


def keys(m, device):
    positions = torch.arange(m, device=device)
    return torch.stack((torch.zeros_like(positions), positions), dim=1)


def canonical(backend, x, w, ids, parameter_id="lm_head"):
    if backend == "sm90":
        return canonical_cuda_lm_head_fp32(x, w, ids, parameter_id=parameter_id)
    return canonical_row_lm_head(
        x,
        w,
        ids,
        parameter_id=parameter_id,
        forward_op=TritonLMHeadOp().forward_fp32,
        matmul_op=TritonLMHeadOp.matmul_grad,
    )


def test_manifest():
    assert (V, H, MODEL["tie_word_embeddings"]) == (248320, 2048, False)
    assert TP8_PADDED_V == 248832


def test_validation(monkeypatch):
    x = torch.ones(3, 5, dtype=BF16)
    w = torch.ones(7, 5, dtype=BF16)
    for entry in ENTRIES:
        forward = getattr(TritonLMHeadOp(), entry)
        with pytest.raises(RuntimeError):
            forward(x, w)
        for bad in (torch.float16, torch.float32, torch.float64):
            with pytest.raises(TypeError):
                forward(x.to(bad), w)
        for bad in (x[0], x[:, :-1]):
            with pytest.raises(ValueError):
                forward(bad, w)
        assert not sm90.SM90LMHeadOp._can_use_sm90(x, w, None)
    monkeypatch.setattr(sm90, "_EXT_AVAILABLE", False)
    with pytest.raises(RuntimeError):
        sm90.SM90LMHeadOp()
    with pytest.raises(RuntimeError, match="active backward session"):
        canonical_cuda_lm_head_fp32(x, w, keys(3, "cpu"))


def test_canonical_session_schedule():
    with canonical_backward_session() as session:
        x = torch.ones(1, 1)
        empty = x[:0]
        first = session.register("a", keys(0, "cpu"))
        second = session.register("a", keys(1, "cpu"))
        session.submit_linear("a", first, empty, empty, torch.mm)
        with pytest.raises(RuntimeError, match="after backward started"):
            session.register("b", keys(1, "cpu"))
        with pytest.raises(RuntimeError, match="incomplete"):
            session.validate_complete()
        assert session.submit_linear("a", second, x, x, torch.mm).item() == 1
        session.validate_complete()


@pytest.mark.parametrize("m", (0, 2))
def test_session_rejects_inactive_parameter(m):
    with canonical_backward_session() as session:
        a = session.register("active", keys(1, "cpu"))
        b = session.register("inactive", -torch.ones(m, 2, dtype=torch.long))
        session.submit_linear("active", a, torch.ones(1, 1), torch.ones(1, 1), torch.mm)
        with pytest.raises(RuntimeError, match="no active logical rows for inactive"):
            session.submit_linear("inactive", b, torch.ones(m, 1), torch.ones(m, 1), torch.mm)


@HOPPER
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(("m", "v"), [(1, V), (64, V // 8)])
def test_unscaled_forward_fp32_accuracy(backend, m, v):
    torch.manual_seed(64217)
    x, w = rand(m, H), rand(v, H)
    logits = op(backend).forward_fp32(x, w)
    assert logits.dtype == torch.float32 and logits.shape == (m, v)
    # Bound FP64 weight storage while checking every logit.
    x64 = x.double()
    expected = torch.cat([x64 @ rows.double().T for rows in w.split(4096)], dim=1)
    accuracy("unscaled forward", logits, expected, "forward_accuracy")


@HOPPER
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("stride", (16, 32), ids=lambda stride: f"stride{stride}")
@pytest.mark.parametrize("reverse_k", (False, True), ids=("forward-k", "reverse-k"))
def test_well_conditioned_forward_fp32_cancellation(backend, stride, reverse_k):
    x = torch.ones((1, H), device="cuda", dtype=BF16)
    w = torch.zeros_like(x)
    w[:, :64] = 1
    w[:, -64:] = -1
    w[:, -1] = 0
    w[:, 64:1984:stride] = 2**-19
    if reverse_k:
        w = w.flip(1)
    w = w.expand(V // 8, -1).contiguous()
    expected = x.double() @ w.double().T
    assert (expected == 1 + (1920 // stride) * 2**-19).all()

    forward = op(backend).forward_fp32
    logits = forward(x, w)
    accuracy("well-conditioned forward", logits, expected, "forward_accuracy")
    bits(logits, expected.float())
    batch = forward(x.expand(8, -1).contiguous(), w)
    bits(batch, logits.expand_as(batch))
    print(
        f"reference={expected[0, 0].item():.17g} output={logits[0, 0].item():.17g} "
        "raw-bit mismatches (M=1 vs M=8): 0"
    )


@HOPPER
@pytest.mark.parametrize("dtype", (BF16, torch.float16, torch.float32))
@pytest.mark.parametrize("products", ((0, 1, 2), (0, 256, 512)), ids=("short-k", "strided-k"))
def test_sm90_scalar_forward_fp32_cancellation(dtype, products):
    x = torch.ones((1, products[-1] + 1), device="cuda", dtype=dtype)
    w = torch.zeros_like(x)
    # The long fixture places all three products in one thread's K accumulation.
    w[0, list(products)] = w.new_tensor([64, 2**-19, -63])
    logits = sm90.SM90LMHeadOp().forward_fp32(x, w)
    bits(logits, (x.double() @ w.double().T).float())


@HOPPER
@pytest.mark.parametrize(("width", "second_term"), [(2, 1), (2048, 256), (2048, 1)])
def test_sm90_fp32_product_roundoff(width, second_term):
    x = torch.zeros((1, width), device="cuda", dtype=torch.float32)
    w = torch.zeros_like(x)
    x[0, 0], w[0, 0] = 128, -128.0546875
    x[0, second_term] = w[0, second_term] = 128.03125

    logits = op("sm90").forward_fp32(x, w)
    bits(logits, x.new_tensor([[1.0009765625]]))
    accuracy("scalar product roundoff", logits, x.double() @ w.double().T, "forward_accuracy")


@HOPPER
@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(
    ("backend", "dtype", "width"),
    [
        ("sm90", BF16, H),
        ("triton", BF16, H),
        ("sm90", torch.float32, 2),
        ("sm90", torch.float32, H),
    ],
    ids=("sm90-bf16", "triton-bf16", "sm90-fp32-short", "sm90-fp32-block"),
)
@pytest.mark.parametrize(
    "case", ("single_infinity", "finite_product_overflow", "finite_sum_overflow")
)
def test_forward_overflow_and_infinity_keep_sign(entry, backend, dtype, width, case):
    x = torch.ones((1, width), device="cuda", dtype=dtype)
    w = x.new_zeros((4, width))
    w[2, 1] = 3
    if case == "single_infinity":
        w[0, 0], w[1, 0] = float("inf"), -float("inf")
    elif case == "finite_product_overflow":
        x[0, 0] = 2.0**65
        w[0, 0], w[1, 0] = 2.0**65, -(2.0**65)
    else:
        # For long K the two terms belong to different WMMA/Triton tiles or scalar warps.
        terms = [0, 32] if width > 32 else [0, 1]
        w[0, terms], w[1, terms] = 2.0**127, -(2.0**127)

    logits = getattr(op(backend), entry)(x, w)
    out_dtype = torch.float32 if entry == "forward_fp32" else dtype
    bits(logits, x.new_tensor([[float("inf"), -float("inf"), 3.0, 0.0]], dtype=out_dtype))


@HOPPER
@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(
    ("backend", "dtype", "width", "idx"),
    [
        ("sm90", torch.float32, 2, 1),
        ("sm90", torch.float32, H, 1),
        ("sm90", torch.float32, H, 32),
        ("sm90", BF16, H, 32),
        ("triton", BF16, H, 32),
    ],
    ids=("sm90-fp32-short", "sm90-fp32-warp", "sm90-fp32-block", "sm90-bf16", "triton-bf16"),
)
def test_finite_near_max_compensated_sum(entry, backend, dtype, width, idx):
    x = torch.ones((1, width), device="cuda", dtype=dtype)
    w = x.new_zeros((2, width))
    hi = torch.finfo(dtype).max
    lo = -(2.0**121) if dtype == BF16 else -3.0 * 2.0**103
    w[0, 0], w[0, idx] = lo, hi
    w[1, 0], w[1, idx] = -lo, -hi

    out_dtype = torch.float32 if entry == "forward_fp32" else dtype
    expected = (x.double() @ w.double().T).to(out_dtype)
    logits = getattr(op(backend), entry)(x, w)
    assert expected.isfinite().all()
    assert logits.isfinite().all()
    bits(logits, expected)


@HOPPER
@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("backend", BACKENDS)
def test_bf16_logits_with_float_max_tile(backend, entry):
    x = torch.ones((1, H), device="cuda", dtype=BF16)
    w = x.new_zeros((2, H))
    w[0, 0] = -3.0 * 2.0**103
    # Three representable BF16 terms in one K tile sum exactly to FLT_MAX.
    for index, exponent in enumerate((120, 112, 104), start=32):
        w[0, index] = 255.0 * 2.0**exponent
    # Keep the final result finite in both FP32 and BF16.
    w[0, 64] = -(2.0**126)
    w[1] = -w[0]

    actual = getattr(op(backend), entry)(x, w)
    expected = (x.double() @ w.double().T).to(actual.dtype)
    assert expected.isfinite().all()
    assert actual.isfinite().all()
    bits(actual, expected)


@HOPPER
@pytest.mark.parametrize("backend", BACKENDS)
def test_bias_only_backward_provenance(backend, monkeypatch):
    x, w, bias = rand(3, 16), rand(7, 16), rand(7).requires_grad_()
    y = op(backend).forward_fp32(x, w, bias=bias)
    dy = torch.arange(y.numel(), device=y.device, dtype=y.dtype).reshape_as(y)
    # Install spies after forward, which itself projects through GEMM on Triton.
    target, names = (
        (sm90._C, ("det_gemm_rowwise_fwd_fp32", "det_gemm_rowwise_fwd_bf16", "det_gemm_fwd"))
        if backend == "sm90"
        else (triton_lm_head, ("_triton_gemm",))
    )
    spies = []
    for name in names:
        spy = Mock(wraps=getattr(target, name))
        monkeypatch.setattr(target, name, spy)
        spies.append(spy)
    previous_count = snapshot_backward_runtime().get("lm_head", {}).get("execution_count", 0)
    (db,) = torch.autograd.grad(y, bias, dy)
    bits(db, dy.sum(0).to(bias.dtype))
    for spy in spies:
        spy.assert_not_called()
    event = snapshot_backward_runtime()["lm_head"]
    assert event["execution_count"] == previous_count + 1
    assert event["kernel_ids"] == ["rl_engine.ops.embedding.bias_gradient.lm_head_bias_gradient"]


@HOPPER
@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("m", (8648, 8649, 10000), ids=lambda m: f"m{m}")
def test_qwen36_large_m_final_row(m, backend, entry):
    torch.manual_seed(64217)
    x, w = rand(m, H), rand(V, H)
    forward = getattr(op(backend), entry)
    bits(forward(x, w)[-1:], forward(x[-1:], w))


@HOPPER
@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("backend", BACKENDS)
def test_qwen36_forward_cancellation(backend, entry):
    x, w = rand(1, H).fill_(1), rand(V // 8, H)
    w[:, :16], w[:, 16:1024], w[:, 1024:] = 5 / 256, 1 / 64, -1 / 64
    assert (getattr(op(backend), entry)(x, w) == 0.0625).all()
    # Adding bias after an early BF16 cast would produce zero.
    x, w = x[:, :2], rand(1, 2)
    w[0, 0], w[0, 1] = 1, 2**-9
    assert getattr(op(backend), entry)(x, w, bias=w.new_tensor([-1])).item() == 2**-9


@HOPPER
def test_fp32_store_arithmetic():
    a, b = rand(1, 128).fill_(1), rand(128, 64).zero_()
    b[0], b[32], b[64] = 256, 1, -256
    tree, full = _C.det_gemm_fwd_fp32(a, b), _C.det_gemm_rowwise_fwd_fp32(a, b)
    assert tree.dtype == full.dtype == torch.float32
    assert (tree == 0).all() and (full == 1).all()


@HOPPER
def test_triton_compensation_is_local_to_lm_head():
    # Place one term in each K tile. The original linear path loses the unit
    # at the second tile, while the LM head preserves it across cancellation.
    x = torch.ones((1, 96), device="cuda", dtype=BF16)
    w = torch.zeros_like(x)
    w[0, 0], w[0, 32], w[0, 64] = 2**24, 1, -(2**24)
    with canonical_backward_session():
        linear = canonical_linear_fp32(
            x, w, keys(1, "cuda"), parameter_id="q_proj", family="triton"
        )
    assert linear.item() == 0
    assert TritonDetGemmOp().forward_accum_fp32(x, w.t()).item() == 0
    assert TritonLMHeadOp().forward_fp32(x, w).item() == 1


@HOPPER
@pytest.mark.parametrize("use_canonical", (False, True))
def test_triton_lm_head_compensates_both_gradients(use_canonical):
    x = torch.zeros((96, 16), device="cuda", dtype=BF16)
    x[0], x[32], x[64] = 2**24, 1, -(2**24)
    w = x.clone().requires_grad_()
    x.requires_grad_()
    with canonical_backward_session() as session:
        y = (
            canonical("triton", x, w, keys(len(x), "cuda"))
            if use_canonical
            else TritonLMHeadOp().forward_fp32(x, w)
        )
        dx, dw = torch.autograd.grad(y, (x, w), torch.ones_like(y))
        session.validate_complete()
    bits(dx, torch.ones_like(x))
    bits(dw, torch.ones_like(w))


@HOPPER
@pytest.mark.parametrize("v", (8191, 8192, 31040), ids=lambda v: f"v{v}")
def test_qwen36_triton_bf16_dw(v):
    torch.manual_seed(64217)
    x, w = rand(64, H), rand(v, H).requires_grad_()
    forward = TritonLMHeadOp().forward
    ones = torch.ones_like(x)
    out = forward(ones, w)
    assert (torch.autograd.grad(out, w, torch.ones_like(out))[0] == 64).all()
    dy = rand(64, v)
    dw = torch.autograd.grad(forward(x, w), w, dy)[0]
    accuracy("dW", dw, dy.double().T @ x.double())


@HOPPER
def test_qwen36_triton_bf16_dw_cancellation():
    x, w = rand(64, H).fill_(1), rand(8191, H).requires_grad_()
    y = TritonLMHeadOp().forward(x, w)
    dy = torch.zeros_like(y)
    dy[0], dy[1], dy[32] = 256, 1, -256
    assert (torch.autograd.grad(y, w, dy)[0] == 1).all()


@HOPPER
@pytest.mark.parametrize("fixture", ("dx_0p25", "dx_2m10", "dw_0p25"))
def test_qwen36_fp32_dy_cancellation(fixture):
    for backend in (*BACKENDS, "canonical"):
        scale = 1 if fixture == "dx_2m10" else 256
        target = torch.tensor([[scale], [-scale]], device="cuda", dtype=BF16)
        one = torch.ones_like(target[:1])
        x, w = (target, one) if fixture == "dw_0p25" else (one, target)
        x.requires_grad_()
        w.requires_grad_()
        with canonical_backward_session() as session:
            y = (
                canonical_cuda_lm_head_fp32(x, w, keys(len(x), "cuda"))
                if backend == "canonical"
                else op(backend).forward_fp32(x, w)
            )
            dy = y.new_tensor([1 + 2**-10, 1]).reshape_as(y)
            dx, dw = torch.autograd.grad(y, (x, w), dy)
            session.validate_complete()
        actual = dw if fixture == "dw_0p25" else dx
        bits(actual, torch.full_like(actual, scale * 2**-10))


@HOPPER
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(("m", "v"), [(0, 7), (3, 0)])
def test_empty_autograd(backend, entry, m, v):
    x, w, b = [t.requires_grad_() for t in (rand(1, m, H), rand(v, H), rand(v))]
    y = getattr(op(backend), entry)(x, w, bias=b)
    assert y.shape == (1, m, v) and y.grad_fn is not None
    for g, t in zip(torch.autograd.grad(y.sum(), (x, w, b)), (x, w, b), strict=True):
        bits(g, torch.zeros_like(t))


@HOPPER
@pytest.mark.parametrize(("m", "n"), [(1, 7), (15, 17), (17, 31), (33, 48), (47, 49)])
@pytest.mark.parametrize("offset", (0, 1))
def test_sm90_tail_tiles_match_explicit_padding(m, n, offset):
    torch.manual_seed(64217)
    x = rand(m * 64 + offset)[offset:].view(m, 64)
    w = rand(n * 64 + offset)[offset:].view(n, 64)
    bias = rand(n)
    layer = op("sm90")
    padded = layer.forward_fp32(
        F.pad(x, (0, 0, 0, -m % 16)),
        F.pad(w, (0, 0, 0, -n % 16)),
        bias=F.pad(bias, (0, -n % 16)),
    )
    bits(layer.forward_fp32(x, w, bias=bias), padded[:m, :n])


@HOPPER
@pytest.mark.parametrize(("k", "n"), [(7, 16), (32, 32), (48, 17), (257, 64), (512, 128)])
@pytest.mark.parametrize("dtype", (BF16, torch.float32))
def test_sm90_rowwise_matches_transposed_projection(k, n, dtype):
    torch.manual_seed(64217)
    a, b = rand(19, k, dtype=dtype), rand(k, n)
    for rhs in (b, b.t().contiguous().t(), F.pad(b.flatten(), (1, 0))[1:].view_as(b)):
        expected = _C.lm_head_sm90_forward_fp32(a, rhs.t().contiguous(), None)
        bits(_C.det_gemm_rowwise_fwd_fp32(a, rhs), expected)
        bits(_C.det_gemm_rowwise_fwd_bf16(a, rhs), expected.bfloat16())


@HOPPER
def test_sm90_backward_accepts_strided_dy():
    x, w = rand(64, 128).requires_grad_(), rand(256, 128).requires_grad_()
    for entry in ENTRIES:
        y = getattr(op("sm90"), entry)(x, w)
        dy = rand(64, 512, dtype=y.dtype)[:, ::2]
        dx, dw = torch.autograd.grad(y, (x, w), dy)
        for a, b, actual in ((dy, w, dx), (dy.t(), x, dw)):
            ref = _C.lm_head_sm90_forward_fp32(a.contiguous(), b.t().contiguous(), None)
            bits(actual, ref.bfloat16())


def incremental_peak(run):
    run()  # Warm up Triton and autograd before measuring live tensor storage.
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    result = run()
    return result, torch.cuda.max_memory_allocated() - baseline


@HOPPER
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("entry", ENTRIES)
def test_lm_head_backward_avoids_full_weight_temporaries(backend, entry):
    x, w = rand(16, 256).requires_grad_(), rand(8192, 256)
    forward = getattr(op(backend), entry)
    y = forward(x, w)
    dy = torch.randn_like(y)
    (dx,), peak = incremental_peak(lambda: torch.autograd.grad(y, x, dy, retain_graph=True))
    assert peak < w.nbytes

    w.requires_grad_()
    y = forward(x.detach(), w)
    (dw,), peak = incremental_peak(lambda: torch.autograd.grad(y, w, dy, retain_graph=True))
    # Allow small input packing buffers, but no extra weight-sized allocation.
    assert peak < 2 * dw.nbytes
    for a, b, actual in ((dy, w, dx), (dy.t(), x, dw)):
        expected = (
            _C.lm_head_sm90_forward_fp32(a, b.t().contiguous(), None)
            if backend == "sm90"
            else TritonLMHeadOp.matmul_fp32(a, b)
        )
        bits(actual, expected.bfloat16())


@HOPPER
@pytest.mark.parametrize("m", (8, 64, 512, 4096), ids=lambda m: f"m{m}")
def test_qwen36_standalone_dx_invariance(m):
    torch.manual_seed(64217)
    x, w, dy = rand(m, H), rand(V, H), rand(m, V)
    # Move the same row between the beginning, an interior tile, and the end.
    rows = [0, m // 2, m - 1]
    x[rows[1:]], dy[rows[1:]] = x[0].clone(), dy[0].clone()
    x[1].zero_()
    dy[1].zero_()
    x.requires_grad_()
    for backend in BACKENDS:
        layer = op(backend)
        ref = layer(x[:1], w)
        ref_dx = torch.autograd.grad(ref, x, dy[:1])[0][:1]
        out = layer(x, w)
        dx = torch.autograd.grad(out, x, dy)[0]
        for r in rows:
            bits(out[r : r + 1], ref)
            bits(dx[r : r + 1], ref_dx)
        assert dx[1].count_nonzero() == 0
        with torch.no_grad():
            score = layer.forward_fp32(x, w)
            bits(score[rows], layer.forward_fp32(x[:1], w).expand(len(rows), -1))


def pairwise(parts):
    while len(parts) > 1:
        parts = [a + b for a, b in zip(parts[::2], parts[1::2], strict=True)]
    return parts[0]


@pytest.fixture
def sm90_tp(monkeypatch):
    monkeypatch.setenv("RL_KERNEL_STRICT_CANONICAL_TP", "8")
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", "sm90")


def layout(dy, w, tp):
    return pairwise(
        [
            _canonical_column_input_gradient(g.contiguous(), part.contiguous(), tp)
            for g, part in zip(dy.chunk(tp, -1), w.chunk(tp), strict=True)
        ]
    )


@HOPPER
@pytest.mark.parametrize("seed", (64217, 64218, 64219), ids=lambda s: f"seed{s}")
@pytest.mark.parametrize("tp", (1, 2, 4, 8), ids=lambda t: f"tp{t}")
@pytest.mark.parametrize("v", (V, V + 8, TP8_PADDED_V), ids=lambda v: f"v{v}")
def test_qwen36_canonical_tp_dgrad(v, tp, seed, sm90_tp):
    torch.manual_seed(seed)
    dy, w = rand(1, v), rand(v, H).mul_(0.02)
    dy[:, V:] = 0
    leaves = []
    for g, part in zip(dy.chunk(8, -1), w.chunk(8), strict=True):
        pad = (-part.size(0)) % 32
        leaves.append(_C.det_gemm_fwd(F.pad(g, (0, pad)), F.pad(part, (0, 0, 0, pad))))
    bits(layout(dy, w, tp), pairwise(leaves))


@HOPPER
def test_canonical_tp_cancellation(sm90_tp):
    dy, w = rand(1, V).fill_(1), rand(V, H).zero_()
    w[0], w[V // 8], w[V // 4] = 256, 1, -256
    for tp in (1, 2, 4, 8):
        assert (layout(dy, w, tp) == 0).all()
    assert (_C.det_gemm_rowwise_fwd_fp32(dy, w) == 1).all()


@HOPPER
@pytest.mark.parametrize("k", (96, 128), ids=lambda k: f"k{k}")
def test_qwen36_cross_block_merge_order(k, sm90_tp):
    dy, w = rand(1, k).fill_(1), rand(k, 64).zero_()
    w[0], w[32], w[64] = 256, 1, -256
    reference = DetGemmTreeReferenceOp()(dy, w)
    assert (reference == (1 if k == 96 else 0)).all()
    bits(_canonical_column_input_gradient(dy, w, 8), reference)


@HOPPER
@pytest.mark.parametrize("k", (96, 97, 31040, 31041))
def test_leaf_boundaries(k, sm90_tp):
    dy, w = rand(1, k).fill_(1), rand(k, 64).zero_()
    w[0], w[1], w[31] = 256, 1, -256
    reference = DetGemmTreeReferenceOp()(dy, w)
    assert (reference == 1).all()
    bits(_canonical_column_input_gradient(dy, w, 8), reference)


@HOPPER
@pytest.mark.parametrize("h", (63, 64, 128))
def test_canonical_tp_unaligned_leaf_layout(h, sm90_tp):
    dy, weight = rand(7, 97), rand(97, h)
    reference = _C.det_gemm_fwd(F.pad(dy, (0, 31)), F.pad(weight, (0, 0, 0, 31)))
    bits(_canonical_column_input_gradient(dy, weight, 8), reference)


@HOPPER
def test_sm90_unaligned_weight_storage(sm90_tp):
    x, w = rand(16, 512), rand(8193, 512)
    layer = op("sm90")
    y, peak = incremental_peak(lambda: layer(x, w))
    assert peak < w.nbytes
    # One TMA operand plus small padded activation buffers fits under two shards.
    _, peak = incremental_peak(lambda: _canonical_column_input_gradient(y, w, 8))
    assert peak < 2 * w.nbytes


@HOPPER
@pytest.mark.parametrize("k", (31040, 31041))
@pytest.mark.parametrize("seed", (64217, 64218, 64219))
def test_leaf_accuracy(k, seed, sm90_tp):
    torch.manual_seed(seed)
    dy, w = rand(1, k), rand(k, H).mul_(0.02)
    expected = DetGemmTreeReferenceOp()(dy, w)
    actual = _canonical_column_input_gradient(dy, w, 8)
    print(f"intra-leaf differing BF16 elements={(actual != expected).sum().item()}")
    accuracy("canonical leaf", actual, expected.double())


@HOPPER
@pytest.mark.parametrize("backend", BACKENDS)
def test_canonical_weight_gradient(backend):
    torch.manual_seed(64217)
    x, w, dy = rand(128, 64), rand(97, 64).requires_grad_(), rand(128, 97, dtype=torch.float32)
    ids = keys(128, "cuda")

    def run(indices, sizes):
        with canonical_backward_session() as session:
            batches = indices.split(sizes)
            outputs = [canonical(backend, x[i], w, ids[i]) for i in batches]
            w.grad = None
            for y, i in zip(reversed(outputs), reversed(batches), strict=True):
                y.backward(dy[i])
            session.validate_complete()
            return w.grad.clone()

    indices = torch.arange(len(x), device="cuda")
    ref = run(indices, (128,))
    accuracy("canonical dW", ref, dy.double().T @ x.double())
    for sizes in ((64, 64), (32,) * 4, (0, 128)):
        bits(run(torch.randperm(128, device="cuda"), sizes), ref)
    for n in (0, 2):
        with canonical_backward_session():
            active = canonical(backend, x[:1], w, ids[:1], "a")
            empty = canonical(backend, x[:n], w, -torch.ones_like(ids[:n]), "b")
            active.sum().backward()
            with pytest.raises(RuntimeError, match="no active logical rows for b"):
                empty.sum().backward()


@HOPPER
@pytest.mark.parametrize("v", (97, 31040, 31057, 62080, 124160, V, V + 8, TP8_PADDED_V))
@pytest.mark.parametrize("backend", BACKENDS)
def test_standalone_accuracy(backend, v):
    torch.manual_seed(64217)
    h = 73 if v == 97 else H
    x, w, b = [t.requires_grad_() for t in (rand(3, h), rand(v, h).mul_(0.02), rand(v))]
    # Bound the independent FP64 oracle's memory at full model width.
    cols = slice(None) if v == 97 else torch.linspace(0, v - 1, 129, device="cuda").long()
    features = slice(None) if v == 97 else torch.arange(0, h, 31, device="cuda")
    for entry in ENTRIES:
        forward = getattr(op(backend), entry)
        y = forward(x, w, bias=b)
        dy = rand(*y.shape, dtype=torch.float32)
        callback = dy.to(y.dtype).double()
        dx, dw, db = torch.autograd.grad(y, (x, w, b), dy)
        repeat = torch.autograd.grad(forward(x, w, bias=b), (x, w, b), dy)
        for a, ref in zip(repeat, (dx, dw, db), strict=True):
            bits(a, ref)
        accuracy(
            "forward",
            y[:, cols],
            x.double() @ w[cols].double().T + b[cols].double(),
            "forward_accuracy",
        )
        accuracy("dX", dx[:, features], callback @ w[:, features].double())
        accuracy("dW", dw[cols], callback[:, cols].T @ x.double())
        accuracy("db", db, callback.sum(0))
        kernel = snapshot_backward_runtime()["lm_head"]["kernel_ids"]
        assert kernel == (
            ["rl_engine._C.det_gemm_rowwise_fwd_bf16"]
            if backend == "sm90"
            else ["rl_engine.backends.shared.triton.gemm.det_gemm._triton_gemm"]
        )


@HOPPER
@pytest.mark.parametrize("dtype", (torch.float16, torch.float32))
def test_sm90_execution_dtypes(dtype):
    x, w, b = [
        t.requires_grad_()
        for t in (rand(5, 37, dtype=dtype), rand(13, 37, dtype=dtype), rand(13, dtype=dtype))
    ]
    for entry in ENTRIES:
        y = getattr(op("sm90"), entry)(x, w, bias=b)
        assert y.dtype == (torch.float32 if entry == "forward_fp32" else dtype)
        dy = torch.randn_like(y)
        dx, dw, db = torch.autograd.grad(y, (x, w, b), dy)
        accuracy("forward", y, x.double() @ w.double().T + b.double(), "forward_accuracy")
        accuracy("dX", dx, dy.double() @ w.double())
        accuracy("dW", dw, dy.double().T @ x.double())
        accuracy("db", db, dy.double().sum(0))


def test_missing_backward_symbol(monkeypatch):
    class ForwardOnly:
        @staticmethod
        def lm_head_sm90_forward_fp32(x, w, bias):
            return x.new_zeros((x.size(0), w.size(0)), dtype=torch.float32)

        lm_head_sm90_forward = lm_head_sm90_forward_fp32

    monkeypatch.setattr(sm90, "_EXT_AVAILABLE", True)
    monkeypatch.setattr(sm90, "_C", ForwardOnly)
    monkeypatch.setattr(sm90.SM90LMHeadOp, "_can_use_sm90", staticmethod(lambda *args: True))
    x = torch.zeros(2, 3, dtype=BF16, requires_grad=True)
    with pytest.raises(RuntimeError, match="det_gemm_rowwise_fwd_fp32"):
        sm90.SM90LMHeadOp().forward_fp32(x, x.detach()).sum().backward()


@pytest.mark.parametrize("mode", (None, "strict", "audit", "auto"))
@pytest.mark.parametrize("entry", ENTRIES)
def test_legacy_bf16_backward_requires_auto_mode(monkeypatch, mode, entry):
    if mode is None:
        monkeypatch.delenv("RL_KERNEL_MODE", raising=False)
    else:
        monkeypatch.setenv("RL_KERNEL_MODE", mode)

    class LegacyExtension:
        @staticmethod
        def lm_head_sm90_forward(x, w, bias):
            return x.new_zeros((len(x), len(w)))

        @staticmethod
        def lm_head_sm90_forward_fp32(x, w, bias):
            return x.new_zeros((len(x), len(w)), dtype=torch.float32)

        det_gemm_fwd = Mock(side_effect=lambda a, b: a.new_zeros((len(a), b.shape[1])))

    monkeypatch.setattr(sm90, "_EXT_AVAILABLE", True)
    monkeypatch.setattr(sm90, "_C", LegacyExtension)
    monkeypatch.setattr(sm90.SM90LMHeadOp, "_can_use_sm90", staticmethod(lambda *args: True))
    x = torch.zeros(2, 3, dtype=BF16, requires_grad=True)
    w = torch.zeros(5, 3, dtype=BF16, requires_grad=True)
    y = getattr(sm90.SM90LMHeadOp(), entry)(x, w)
    if mode == "auto" and entry == "forward":
        y.sum().backward()
        assert LegacyExtension.det_gemm_fwd.call_count == 2
        assert snapshot_backward_runtime()["lm_head"]["kernel_ids"] == ["rl_engine._C.det_gemm_fwd"]
    else:
        with pytest.raises(RuntimeError, match="det_gemm_rowwise_fwd_fp32"):
            y.sum().backward()
        LegacyExtension.det_gemm_fwd.assert_not_called()


@HOPPER
def test_fail_closed_hopper_inputs(monkeypatch):
    x, w = rand(2, 3), rand(7, 3)
    for backend in BACKENDS:
        forward = op(backend).forward
        for bx, bw, bias in (
            (x, w, rand(1, 7)),
            (x, w, rand(6)),
            (x, w.cpu(), None),
            (x, w.double(), None),
            (x, w, rand(7).double()),
            (x, w, rand(7).cpu()),
            (x[0], w, None),
            (x[:, :2], w, None),
        ):
            with pytest.raises((RuntimeError, TypeError, ValueError)):
                forward(bx, bw, bias=bias)
    monkeypatch.setattr(sm90, "_is_hopper", lambda _: False)
    with pytest.raises(RuntimeError, match="Hopper"):
        op("sm90")(x, w)


@HOPPER
@pytest.mark.parametrize("m", (8, 64, 512, 4096))
def test_fp32_dx_row_order(m):
    # Exercise genuine FP32 cotangents with a manageable canonical dW session.
    torch.manual_seed(64219)
    x, w, dy = rand(m, 64), rand(97, 64), rand(m, 97, dtype=torch.float32)
    x[0], dy[0] = x[-1].clone(), dy[-1].clone()
    dy[1].zero_()
    x.requires_grad_()

    def vjp(backend, rows, upstream):
        with canonical_backward_session() as session:
            y = (
                canonical_cuda_lm_head_fp32(rows, w, keys(len(rows), "cuda"))
                if backend == "canonical"
                else op(backend).forward_fp32(rows, w)
            )
            dx = torch.autograd.grad(y, rows, upstream)[0]
            session.validate_complete()
            return dx

    for backend in (*BACKENDS, "canonical"):
        dx = vjp(backend, x, dy)
        expected = vjp(backend, x[-1:], dy[-1:])
        bits(dx[-1:], expected)
        bits(dx[:1], expected)
        assert dx[1].count_nonzero() == 0
        accuracy("FP32 callback dX", dx, dy.double() @ w.double())
