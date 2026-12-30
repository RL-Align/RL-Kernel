# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Qwen3.8-27B per-head Q/K RMSNorm at head dim 256 (RFC #954 row 12).

Synthetic BF16 tensors with the model's shapes (24 query heads, 4 KV heads, D256,
``q_proj`` packed per head as ``[query, gate]``); no checkpoint. The pinned weight
form is ``1 + w`` computed in FP32 (row 02 / row 09); the plain ``w`` form is covered
for the Qwen3-8B models that share this entry.

* Forward: every ``(token, head)`` row is normalized on its own, so its bits do not
  depend on the token count, the token or head position, the number of heads (24 vs
  4), the layout (``[T, H, D]``, ``[B, H, S, D]``) or a strided query slice of the
  packed ``q_proj`` output. It matches an FP64 golden within a stated bound.
* Backward: dX is row-local (invariant to token count and position); dW is the fixed
  ascending-row FP32 left fold of the flattened ``(token, head)`` rows: repeatable,
  equal to the independent left fold, unchanged by zero-gradient padding rows, and,
  through the canonical backward session, invariant to chunking and order.
* Train and rollout: the autograd entry and the no-grad entry give the same bits;
  the Triton port is the portable rollout path (section 4 item 13): it is held to the
  FP64 golden and to the same invariances; bit equality with CUDA is reported, not
  required.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.ops.attention import preprocess as pp
from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32, rmsnorm_dweight_rows_fp32

try:
    from rl_engine.backends.extension import _C, _EXT_AVAILABLE

    _HAS_CUDA_RMSNORM = bool(
        _EXT_AVAILABLE and all(hasattr(_C, n) for n in ("rmsnorm_forward", "rmsnorm_backward_dx"))
    )
except ImportError:  # pragma: no cover - the extension may not be built
    _HAS_CUDA_RMSNORM = False

try:
    from rl_engine.backends.shared.triton.norm.rmsnorm import (
        _TRITON_AVAILABLE,
        rmsnorm_triton_forward_with_rstd,
    )
except ImportError:  # pragma: no cover - Triton is optional
    _TRITON_AVAILABLE = False

HEAD_DIM = 256
Q_HEADS = 24
KV_HEADS = 4
TOKENS = 130
EPS = 1.0e-6
PREFIX_COUNTS = (1, 2, 3, 16, 31, 32, 33, 64, 65, 129)
POSITIONS = (0, 1, 31, 32, 63, 64, 100, TOKENS - 1)
HEAD_POSITIONS = (0, 1, 3, 4, 11, 12, 23)

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def _available(backend: str) -> bool:
    if not torch.cuda.is_available():
        return False
    return _HAS_CUDA_RMSNORM if backend == "cuda" else bool(_TRITON_AVAILABLE)


def _skip_unavailable(backend: str) -> None:
    if not _available(backend):
        pytest.skip(f"{backend} RMSNorm is not available on this device")


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16 if t.dtype is torch.bfloat16 else torch.int32)


def _equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return bool(torch.equal(_bits(a), _bits(b)))


def _norm(backend: str, zero_centered: bool):
    if backend == "cuda":
        from rl_engine.backends.cuda.norm.rmsnorm import RMSNormCudaOp

        return RMSNormCudaOp(zero_centered=zero_centered)
    from rl_engine.backends.shared.triton.norm.rmsnorm import RMSNormTritonOp

    return RMSNormTritonOp(zero_centered=zero_centered)


def _inputs(heads: int, seed: int, tokens: int = TOKENS):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(tokens, heads, HEAD_DIM, generator=g, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(HEAD_DIM, generator=g, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(tokens, heads, HEAD_DIM, generator=g, device="cuda", dtype=torch.bfloat16)
    return x, w, dy


def _golden_fp64(x, w, zero_centered):
    x64 = x.double()
    rstd = torch.rsqrt(x64.square().mean(dim=-1, keepdim=True) + EPS)
    w64 = w.double()
    return x64 * rstd * ((1.0 + w64) if zero_centered else w64)


MODES = pytest.mark.parametrize("zero_centered", [True, False], ids=["1+w", "w"])
BACKENDS = pytest.mark.parametrize("backend", ["cuda", "triton"])


@requires_cuda
@BACKENDS
@MODES
def test_forward_matches_fp64_golden(backend, zero_centered):
    _skip_unavailable(backend)
    for heads in (Q_HEADS, KV_HEADS):
        x, w, _ = _inputs(heads, 11)
        y = _norm(backend, zero_centered)(x, w, eps=EPS)
        gold = _golden_fp64(x, w, zero_centered)
        err = ((y.double() - gold).abs().max() / gold.abs().max()).item()
        print(
            f"[qknorm-vs-fp64] {backend} heads={heads} zero_centered={zero_centered} err={err:.3e}"
        )
        assert err < 8e-3


@requires_cuda
@BACKENDS
@MODES
def test_forward_is_invariant_to_token_count_and_position(backend, zero_centered):
    _skip_unavailable(backend)
    norm = _norm(backend, zero_centered)
    x, w, _ = _inputs(Q_HEADS, 12)
    full = norm(x, w, eps=EPS)
    for count in PREFIX_COUNTS:
        assert _equal(norm(x[:count], w, eps=EPS), full[:count]), f"{backend}: prefix {count}"
    for pos in POSITIONS:
        assert _equal(norm(x[pos : pos + 1], w, eps=EPS), full[pos : pos + 1]), f"pos {pos}"
    # Padding rows after the real tokens do not change them either.
    pad = torch.zeros(37, Q_HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    padded = norm(torch.cat([x, pad]), w, eps=EPS)
    assert _equal(padded[:TOKENS], full)


@requires_cuda
@BACKENDS
@MODES
def test_forward_is_invariant_to_head_position_and_head_count(backend, zero_centered):
    _skip_unavailable(backend)
    norm = _norm(backend, zero_centered)
    q, w, _ = _inputs(Q_HEADS, 13)
    y_q = norm(q, w, eps=EPS)
    for head in HEAD_POSITIONS:
        one = norm(q[:, head : head + 1].contiguous(), w, eps=EPS)
        assert _equal(one, y_q[:, head : head + 1]), f"{backend}: head {head}"
    # K has 4 heads: the same rows with the same weight give the same bits as in Q.
    k = q[:, :KV_HEADS].contiguous()
    assert _equal(norm(k, w, eps=EPS), y_q[:, :KV_HEADS])
    # The q and k entry point returns the same bits as the two separate calls.
    yq2, yk2 = pp.qk_rmsnorm_per_head(
        q, k, w, w, eps=EPS, zero_centered=zero_centered, backend=backend
    )
    assert _equal(yq2, y_q) and _equal(yk2, y_q[:, :KV_HEADS])


@requires_cuda
@BACKENDS
@MODES
def test_forward_is_invariant_to_layout(backend, zero_centered):
    _skip_unavailable(backend)
    norm = _norm(backend, zero_centered)
    g = torch.Generator(device="cuda").manual_seed(14)
    packed = torch.randn(
        TOKENS, Q_HEADS, 2 * HEAD_DIM, generator=g, device="cuda", dtype=torch.bfloat16
    )
    w = torch.randn(HEAD_DIM, generator=g, device="cuda", dtype=torch.bfloat16)
    query = packed[..., :HEAD_DIM]  # the strided [query, gate] slice of q_proj
    assert not query.is_contiguous()
    y_strided = norm(query, w, eps=EPS)
    y_contig = norm(query.contiguous(), w, eps=EPS)
    assert _equal(y_strided, y_contig)
    # [B, H, S, D] layout of the same rows.
    bhsd = query.contiguous().view(2, TOKENS // 2, Q_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
    y_bhsd = norm(bhsd, w, eps=EPS)
    assert _equal(y_bhsd.permute(0, 2, 1, 3).reshape(TOKENS, Q_HEADS, HEAD_DIM), y_contig)


@requires_cuda
@MODES
def test_train_entry_equals_no_grad_entry_cuda(zero_centered):
    _skip_unavailable("cuda")
    norm = _norm("cuda", zero_centered)
    x, w, _ = _inputs(Q_HEADS, 15)
    train = norm(x.clone().requires_grad_(True), w.clone().requires_grad_(True), eps=EPS)
    with torch.no_grad():
        rollout = norm(x, w, eps=EPS)
    assert _equal(train.detach(), rollout)


@requires_cuda
@MODES
def test_cuda_and_triton_agree_within_round_off(zero_centered):
    _skip_unavailable("cuda")
    _skip_unavailable("triton")
    x, w, _ = _inputs(Q_HEADS, 16)
    yc = _norm("cuda", zero_centered)(x, w, eps=EPS)
    yt = _norm("triton", zero_centered)(x, w, eps=EPS)
    equal = (_bits(yc) == _bits(yt)).float().mean().item()
    rel = ((yc.double() - yt.double()).abs().max() / yc.double().abs().max()).item()
    print(
        f"[qknorm-cuda-vs-triton] zero_centered={zero_centered} "
        f"bits_equal={equal:.6f} rel={rel:.2e}"
    )
    assert rel < 2e-2


def _backward(backend, zero_centered, x, w, dy):
    norm = _norm(backend, zero_centered)
    xr = x.detach().clone().requires_grad_(True)
    wr = w.detach().clone().requires_grad_(True)
    y = norm(xr, wr, eps=EPS)
    y.backward(dy)
    return y.detach(), xr.grad.detach(), wr.grad.detach()


@requires_cuda
@BACKENDS
@MODES
def test_backward_dx_is_invariant_to_token_count_and_position(backend, zero_centered):
    _skip_unavailable(backend)
    x, w, dy = _inputs(Q_HEADS, 17)
    _, dx_full, _ = _backward(backend, zero_centered, x, w, dy)
    for count in (1, 3, 33, 65):
        _, dx, _ = _backward(backend, zero_centered, x[:count], w, dy[:count])
        assert _equal(dx, dx_full[:count]), f"{backend}: prefix {count}"
    for pos in (0, 31, 64, TOKENS - 1):
        _, dx, _ = _backward(backend, zero_centered, x[pos : pos + 1], w, dy[pos : pos + 1])
        assert _equal(dx, dx_full[pos : pos + 1]), f"{backend}: pos {pos}"


@requires_cuda
@BACKENDS
@MODES
def test_backward_dw_is_repeatable_and_ignores_zero_gradient_padding(backend, zero_centered):
    _skip_unavailable(backend)
    x, w, dy = _inputs(Q_HEADS, 18)
    _, _, dw0 = _backward(backend, zero_centered, x, w, dy)
    for _ in range(3):
        assert _equal(_backward(backend, zero_centered, x, w, dy)[2], dw0)
    # Insert rows with zero upstream gradient (padding) before, inside and after.
    g = torch.Generator(device="cuda").manual_seed(19)
    pad_x = torch.randn(9, Q_HEADS, HEAD_DIM, generator=g, device="cuda", dtype=torch.bfloat16)
    pad_dy = torch.zeros_like(pad_x)
    for at in (0, 57, TOKENS):
        xp = torch.cat([x[:at], pad_x, x[at:]])
        dyp = torch.cat([dy[:at], pad_dy, dy[at:]])
        assert _equal(_backward(backend, zero_centered, xp, w, dyp)[2], dw0), f"pad at {at}"


@requires_cuda
@MODES
def test_cuda_dw_equals_the_independent_ascending_row_left_fold(zero_centered):
    _skip_unavailable("cuda")
    x, w, dy = _inputs(Q_HEADS, 20)
    _, _, dw = _backward("cuda", zero_centered, x, w, dy)
    rows_x = x.reshape(-1, HEAD_DIM).contiguous()
    rows_dy = dy.reshape(-1, HEAD_DIM).contiguous()
    _, rstd = _C.rmsnorm_forward(rows_x, w, EPS, float(zero_centered))
    ref = reduce_rows_fp32(rmsnorm_dweight_rows_fp32(rows_x, rows_dy, rstd=rstd)).to(w.dtype)
    assert _equal(dw, ref)


@requires_cuda
@BACKENDS
@MODES
def test_backward_matches_fp64_autograd(backend, zero_centered):
    _skip_unavailable(backend)
    x, w, dy = _inputs(Q_HEADS, 21)
    _, dx, dw = _backward(backend, zero_centered, x, w, dy)
    x64 = x.double().requires_grad_(True)
    w64 = w.double().requires_grad_(True)
    rstd = torch.rsqrt(x64.square().mean(dim=-1, keepdim=True) + EPS)
    y64 = x64 * rstd * ((1.0 + w64) if zero_centered else w64)
    y64.backward(dy.double())
    err_dx = ((dx.double() - x64.grad).abs().max() / x64.grad.abs().max()).item()
    err_dw = ((dw.double() - w64.grad).abs().max() / w64.grad.abs().max()).item()
    print(
        f"[qknorm-bwd-vs-fp64] {backend} zero_centered={zero_centered} "
        f"dx={err_dx:.3e} dw={err_dw:.3e}"
    )
    assert err_dx < 8e-3 and err_dw < 8e-3


@requires_cuda
@BACKENDS
def test_canonical_session_dw_is_invariant_to_chunking_and_order(backend):
    _skip_unavailable(backend)
    from rl_engine.ops.autograd.canonical_backward import canonical_backward_session
    from rl_engine.ops.norm.canonical_rmsnorm import canonical_cuda_rmsnorm, canonical_row_rmsnorm

    tokens = 60
    x_all, w, dy_all = _inputs(Q_HEADS, 22, tokens=tokens)
    rows_x = x_all.reshape(-1, HEAD_DIM).contiguous()
    rows_dy = dy_all.reshape(-1, HEAD_DIM).contiguous()
    n = rows_x.shape[0]
    ids = torch.arange(n, device="cuda")
    keys = torch.stack((ids // Q_HEADS, ids % Q_HEADS), dim=-1)  # (token, head)
    fn = canonical_cuda_rmsnorm if backend == "cuda" else canonical_row_rmsnorm

    def run(partitions):
        parameter = w.detach().clone().requires_grad_()
        out = torch.empty_like(rows_x)
        dx = torch.empty_like(rows_x)
        outputs, grads, inputs = [], [], []
        with canonical_backward_session() as session:
            for sel in partitions:
                x = rows_x.index_select(0, sel).clone().requires_grad_(True)
                kwargs = {
                    "eps": EPS,
                    "logical_keys": keys.index_select(0, sel),
                    "parameter_id": "qk_norm.0",
                    "zero_centered": True,
                }
                if backend == "triton":
                    kwargs["forward_op"] = None
                y = fn(x, parameter, **kwargs)
                outputs.append(y)
                grads.append(rows_dy.index_select(0, sel))
                inputs.append((sel, x))
                out[sel] = y.detach()
            torch.autograd.backward(outputs, grads)
            session.validate_complete()
        for sel, x in inputs:
            dx[sel] = x.grad
        return out, dx, parameter.grad.detach()

    expected = run([ids])
    # Chunks of whole tokens, in order, reversed and shuffled (rows keep their logical keys).
    token_chunks = list(ids.split(Q_HEADS * 5))
    shuffled = ids[torch.randperm(n, generator=torch.Generator().manual_seed(5)).to("cuda")]
    for partitions in (token_chunks, list(reversed(token_chunks)), list(shuffled.split(97))):
        actual = run(partitions)
        for name, lhs, rhs in zip(("output", "dx", "dw"), expected, actual, strict=True):
            assert _equal(lhs, rhs), f"{backend}: {name}"


@requires_cuda
@BACKENDS
def test_cast_point_of_one_plus_w_is_fp32(backend):
    _skip_unavailable(backend)
    # w = 2**-9 is exact in BF16; a BF16 (1 + w) would round it away.
    gen = torch.Generator(device="cuda").manual_seed(31)
    x = torch.randn(1, HEAD_DIM, generator=gen, device="cuda").to(torch.bfloat16)
    w = torch.full((HEAD_DIM,), 2.0**-9, device="cuda", dtype=torch.bfloat16)
    if backend == "cuda":
        y, rstd = _C.rmsnorm_forward(x, w, EPS, 1.0)
    else:
        y, rstd = rmsnorm_triton_forward_with_rstd(x, w, EPS, zero_centered=True)
    normed = x.float() * rstd[:, None]
    fp32_add = (normed * (1.0 + w.float())).to(torch.bfloat16)
    bf16_add = (normed * (1.0 + w.float()).to(torch.bfloat16).float()).to(torch.bfloat16)
    assert not _equal(fp32_add, bf16_add)
    assert _equal(y, fp32_add)


# ---- helpers and plumbing that need no GPU ----------------------------------------


def test_probe_id_is_unchanged_for_plain_weights_and_differs_for_zero_centered():
    q = torch.zeros(1, 2, 3, 8, dtype=torch.bfloat16)
    k = torch.zeros(1, 1, 3, 8, dtype=torch.bfloat16)
    w = torch.zeros(8, dtype=torch.bfloat16)
    pos = torch.arange(3)
    plain = pp._probe_configuration_id(q, k, w, w, pos, 1e-6, 1e7)
    assert plain == pp._probe_configuration_id(q, k, w, w, pos, 1e-6, 1e7, zero_centered=False)
    assert plain != pp._probe_configuration_id(q, k, w, w, pos, 1e-6, 1e7, zero_centered=True)


def test_qk_rmsnorm_per_head_rejects_an_unknown_backend():
    with pytest.raises(ValueError, match="backend"):
        pp.qk_rmsnorm_per_head(
            torch.zeros(2, 2, 8),
            torch.zeros(2, 1, 8),
            torch.zeros(8),
            torch.zeros(8),
            zero_centered=True,
            backend="x",
        )


@requires_cuda
def test_qk_rmsnorm_per_head_rejects_a_weight_of_the_wrong_length():
    q = torch.zeros(2, 2, 8, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(2, 1, 8, device="cuda", dtype=torch.bfloat16)
    good = torch.zeros(8, device="cuda", dtype=torch.bfloat16)
    bad = torch.zeros(7, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="k_weight"):
        pp.qk_rmsnorm_per_head(q, k, good, bad, zero_centered=True)


def test_qk_rmsnorm_per_head_requires_an_explicit_weight_form():
    with pytest.raises(TypeError, match="zero_centered"):
        pp.qk_rmsnorm_per_head(
            torch.zeros(2, 2, 8), torch.zeros(2, 1, 8), torch.zeros(8), torch.zeros(8)
        )


@requires_cuda
def test_qk_rmsnorm_per_head_rejects_q_and_k_of_different_dtypes():
    q = torch.zeros(2, 2, 8, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(2, 1, 8, device="cuda", dtype=torch.float32)
    w = torch.zeros(8, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="share one device"):
        pp.qk_rmsnorm_per_head(q, k, w, w, zero_centered=True)


def test_transformer_engine_op_records_the_weight_form(monkeypatch):
    monkeypatch.setattr(
        pp,
        "_load_transformer_engine_rmsnorm",
        lambda: (None, None, None, "test"),
    )
    assert pp.TransformerEngineRMSNormOp().zero_centered is False
    assert pp.TransformerEngineRMSNormOp(zero_centered=True).zero_centered is True


def _has_hopper_preprocess() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        return False
    try:
        return bool(
            _HAS_CUDA_RMSNORM
            and all(hasattr(_C, n) for n in ("rope_apply_sm90", "rmsnorm_backward_dw"))
        )
    except NameError:  # pragma: no cover - extension not importable
        return False


requires_hopper_preprocess = pytest.mark.skipif(
    not _has_hopper_preprocess(),
    reason="Hopper with compiled RMSNorm and RoPE CUDA kernels is required",
)


def _preprocess_inputs():
    g = torch.Generator(device="cuda").manual_seed(31)
    q = torch.randn(2, 4, 8, 128, generator=g, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 2, 8, 128, generator=g, device="cuda", dtype=torch.bfloat16)
    qw = torch.randn(128, generator=g, device="cuda", dtype=torch.bfloat16)
    kw = torch.randn(128, generator=g, device="cuda", dtype=torch.bfloat16)
    pos = torch.tensor(
        [[0, 7, 2, 9, 4, 11, 6, 13], [100, 107, 102, 109, 104, 111, 106, 113]],
        device="cuda",
        dtype=torch.int64,
    )
    return q, k, qw, kw, pos


@requires_hopper_preprocess
def test_hopper_preprocessor_zero_centered_runs_the_one_plus_w_norm_then_rope():
    q, k, qw, kw, pos = _preprocess_inputs()
    kwargs = {
        "reuse_transformer_engine_qk_norm": False,
        "require_transformer_engine_qk_norm": False,
    }
    op = pp.H100AttentionPreprocessor(zero_centered=True, **kwargs)
    plain = pp.H100AttentionPreprocessor(**kwargs)
    result = op(q, k, qw, kw, pos)
    qn, kn = pp.qk_rmsnorm_per_head(q, k, qw, kw, zero_centered=True, backend="cuda")
    q_ref = pp._apply_deterministic_rope(op.rope, qn, pos, 1_000_000.0)
    k_ref = pp._apply_deterministic_rope(op.rope, kn, pos, 1_000_000.0)
    assert _equal(result.q, q_ref) and _equal(result.k, k_ref)
    assert result.fallback is True
    assert result.probe_id != plain(q, k, qw, kw, pos).probe_id
    assert not _equal(result.q, plain(q, k, qw, kw, pos).q)


@requires_hopper_preprocess
def test_hopper_preprocessor_zero_centered_is_bitwise_batch_invariant():
    q, k, qw, kw, pos = _preprocess_inputs()
    op = pp.H100AttentionPreprocessor(
        zero_centered=True,
        reuse_transformer_engine_qk_norm=False,
        require_transformer_engine_qk_norm=False,
    )
    full = op(q, k, qw, kw, pos)
    for b in range(q.shape[0]):
        single = op(q[b : b + 1], k[b : b + 1], qw, kw, pos[b : b + 1])
        assert _equal(full.q[b], single.q[0]) and _equal(full.k[b], single.k[0])
