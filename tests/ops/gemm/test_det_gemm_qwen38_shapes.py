# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Qwen3.8-27B dense GEMM shape families on the strict det_gemm backends (RFC #954 row 10).

Every linear of the model is run in forward (``Y = X W^T``), input gradient
(``dX = dY W``) and weight gradient (``dW = dY^T X``) on synthetic tensors with the
model's shapes. No checkpoint is needed.

* Forward and dX are row-local: a row's bits must not depend on the row count of the
  batch or on the row's position in it.
* dW reduces over the token axis, so it cannot be invariant to adding tokens (section 4
  item 17 of the RFC). It is checked for the invariances that do hold: repeatability,
  independence of which output rows are computed together, and invariance to the
  physical order and chunking of the same logical rows through the canonical backward
  session.

Backends under test (each is skipped when it is not available on the device):

* ``sm90``: the self-contained det_gemm kernel (needs a build with
  ``KERNEL_ALIGN_DET_GEMM_SM90=1``);
* ``cublaslt_nosplitk``: Hopper cuBLASLt without split-K (needs SM90 and
  ``CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1`` before the process starts);
* ``triton``: the portable Triton port.
"""

from __future__ import annotations

import os

import pytest
import torch

from rl_engine.backends.extension import _C, _EXT_AVAILABLE

# det_gemm.py catches the Triton ImportError itself, so the import succeeds without Triton.
from rl_engine.backends.shared.triton.gemm import deterministic_gemm_triton
from rl_engine.backends.shared.triton.gemm.det_gemm import _TRITON_AVAILABLE as _HAS_TRITON

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="det_gemm shape qualification needs a CUDA GPU",
)

# Model dimensions from the Qwen3.8-27B config (RFC #954 section 2).
HIDDEN = 5120
FFN = 17408
Q_HEADS, KV_HEADS, HEAD_DIM = 24, 4, 256
GDN_QK_HEADS, GDN_V_HEADS, GDN_HEAD_DIM = 16, 48, 128
GDN_QKV = 2 * GDN_QK_HEADS * GDN_HEAD_DIM + GDN_V_HEADS * GDN_HEAD_DIM  # 10240
GDN_V = GDN_V_HEADS * GDN_HEAD_DIM  # 6144

# name -> (in_features K, out_features N); weights are [N, K].
SHAPES: dict[str, tuple[int, int]] = {
    "gdn_in_proj_qkv": (HIDDEN, GDN_QKV),
    "gdn_in_proj_z": (HIDDEN, GDN_V),
    "gdn_in_proj_b": (HIDDEN, GDN_V_HEADS),
    "gdn_in_proj_a": (HIDDEN, GDN_V_HEADS),
    "gdn_out_proj": (GDN_V, HIDDEN),
    "attn_q_proj_with_gate": (HIDDEN, 2 * Q_HEADS * HEAD_DIM),
    "attn_k_proj": (HIDDEN, KV_HEADS * HEAD_DIM),
    "attn_v_proj": (HIDDEN, KV_HEADS * HEAD_DIM),
    "attn_o_proj": (Q_HEADS * HEAD_DIM, HIDDEN),
    "ffn_gate_or_up": (HIDDEN, FFN),
    "ffn_gate_up_fused": (HIDDEN, 2 * FFN),
    "ffn_down": (FFN, HIDDEN),
}

ROWS = 130
_TRITON_REDUCE_MAX_OUTPUT = 65535 * 256
PREFIX_COUNTS = (1, 2, 3, 16, 31, 32, 33, 64, 65, 129)
POSITIONS = (0, 1, 31, 32, 63, 64, 100, ROWS - 1)
SLICES = ((7, 70), (64, ROWS), (0, 1), (ROWS - 1, ROWS))

_CUBLASLT_ENV_READY = (
    os.getenv("CUBLAS_WORKSPACE_CONFIG", "").strip() == ":16:8"
    and os.getenv("CUBLASLT_WORKSPACE_SIZE", "").strip() == "1"
)


# Output widths measured as not row-invariant under cublaslt_nosplitk on SM90 (5120 -> 48).
_CUBLASLT_NOT_INVARIANT = ("gdn_in_proj_b", "gdn_in_proj_a")


def _is_sm90() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


def _xfail_cublaslt_narrow_output(request, impl_name: str, shape_name: str) -> None:
    if impl_name == "cublaslt_nosplitk" and shape_name in _CUBLASLT_NOT_INVARIANT:
        request.applymarker(
            pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="cublaslt_nosplitk 5120 -> 48 is not row-invariant; use sm90",
            )
        )


def _backend_skip_reason(name: str) -> str | None:
    if name == "triton":
        return None if _HAS_TRITON else "Triton is unavailable"
    if not _EXT_AVAILABLE or _C is None:
        return "compiled extension unavailable"
    if name == "sm90":
        marker = getattr(_C, "det_gemm_sm90_compiled", None)
        if not callable(marker) or not marker():
            return "extension built without KERNEL_ALIGN_DET_GEMM_SM90=1"
        # Below sm_major 9 the kernel silently takes its scalar fallback.
        if torch.cuda.get_device_capability()[0] < 9:
            return "the sm90 tiled kernel needs sm_major >= 9"
        return None
    if name == "cublaslt_nosplitk":
        if not _is_sm90():
            return "cublaslt_nosplitk is validated only on SM90"
        if not _CUBLASLT_ENV_READY:
            return "needs CUBLAS_WORKSPACE_CONFIG=:16:8 and CUBLASLT_WORKSPACE_SIZE=1 at startup"
        return None
    raise AssertionError(name)


class _Impl:
    """Forward / dX / dW of one linear ``[N, K]`` weight on one backend."""

    def __init__(self, name: str):
        self.name = name

    def fwd(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        if self.name == "triton":
            return deterministic_gemm_triton(x, w.t().contiguous())
        from rl_engine.backends.cuda.gemm.det_gemm import det_gemm_linear

        return det_gemm_linear(x, w, native_op=_C.det_gemm_fwd_rhs_transposed)

    def dx(self, dy: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        if self.name == "triton":
            return deterministic_gemm_triton(dy, w)
        from rl_engine.backends.cuda.gemm.det_gemm import det_gemm_linear_input_gradient

        return det_gemm_linear_input_gradient(dy, w, native_op=_C.det_gemm_fwd)

    def dw(self, x: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
        if self.name == "triton":
            if dy.size(1) * x.size(1) > _TRITON_REDUCE_MAX_OUTPUT:
                pytest.skip(
                    "Triton det_gemm tree reduction launches ceil(M*N/256) blocks on grid axis 1 "
                    "(limit 65535): dW outputs above 2**24 elements fail with an invalid-argument "
                    "launch error (pre-existing; the Triton port is not the strict CUDA path)"
                )
            return deterministic_gemm_triton(dy.t().contiguous(), x)
        from rl_engine.backends.cuda.gemm.det_gemm import det_gemm_linear_weight_gradient

        return det_gemm_linear_weight_gradient(x, dy, native_op=_C.det_gemm_db_transposed)


@pytest.fixture(params=("sm90", "cublaslt_nosplitk", "triton"))
def impl(request, monkeypatch) -> _Impl:
    reason = _backend_skip_reason(request.param)
    if reason is not None:
        pytest.skip(f"{request.param}: {reason}")
    if request.param != "triton":
        monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", request.param)
    return _Impl(request.param)


def _randn(*shape: int, seed: int, scale: float = 1.0) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    value = torch.randn(*shape, generator=gen, device="cuda", dtype=torch.float32) * scale
    return value.to(torch.bfloat16)


def _equal_bytes(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    return (
        actual.shape == expected.shape
        and actual.dtype == expected.dtype
        and torch.equal(
            actual.contiguous().reshape(-1).view(torch.uint8),
            expected.contiguous().reshape(-1).view(torch.uint8),
        )
    )


def _check_row_invariance(fn, rows: torch.Tensor, filler: torch.Tensor, label: str) -> None:
    """``fn`` maps ``[m, d]`` rows to ``[m, e]``; each row must not depend on the batch."""

    full = fn(rows)
    assert full.shape[0] == ROWS
    for count in PREFIX_COUNTS:
        assert _equal_bytes(fn(rows[:count]), full[:count]), f"{label}: row count {count}"
    for lo, hi in SLICES:
        assert _equal_bytes(fn(rows[lo:hi]), full[lo:hi]), f"{label}: slice [{lo}:{hi}]"
    single = fn(rows[:1])[0]
    for pos in POSITIONS:
        batch = filler.clone()
        batch[pos] = rows[0]
        assert _equal_bytes(fn(batch)[pos], single), f"{label}: row position {pos}"


@pytest.mark.parametrize("shape_name", list(SHAPES))
def test_forward_is_invariant_to_row_count_and_position(impl, shape_name, request):
    _xfail_cublaslt_narrow_output(request, impl.name, shape_name)
    k, n = SHAPES[shape_name]
    w = _randn(n, k, seed=1, scale=0.02)
    rows = _randn(ROWS, k, seed=2)
    filler = _randn(ROWS, k, seed=3)
    _check_row_invariance(lambda x: impl.fwd(x, w), rows, filler, f"{impl.name}/{shape_name}/fwd")


@pytest.mark.parametrize("shape_name", list(SHAPES))
def test_input_gradient_is_invariant_to_row_count_and_position(impl, shape_name):
    k, n = SHAPES[shape_name]
    w = _randn(n, k, seed=4, scale=0.02)
    rows = _randn(ROWS, n, seed=5)
    filler = _randn(ROWS, n, seed=6)
    _check_row_invariance(lambda dy: impl.dx(dy, w), rows, filler, f"{impl.name}/{shape_name}/dX")


@pytest.mark.parametrize("shape_name", list(SHAPES))
def test_weight_gradient_is_repeatable_and_independent_of_output_slicing(impl, shape_name, request):
    _xfail_cublaslt_narrow_output(request, impl.name, shape_name)
    k, n = SHAPES[shape_name]
    tokens = 96
    x = _randn(tokens, k, seed=7)
    dy = _randn(tokens, n, seed=8)
    first = impl.dw(x, dy)
    assert first.shape == (n, k)
    assert _equal_bytes(impl.dw(x, dy), first), f"{impl.name}/{shape_name}: dW not repeatable"
    # Which output rows are computed together must not change a row's reduction. The tiled
    # kernel needs N % 64 == 0 and the scalar kernel handles the rest with different
    # arithmetic, so slices keep the kernel flavor of the full GEMM (what TP slicing does).
    unit = 64 if n % 64 == 0 else 1
    width = 2 * unit
    for lo in (0, (n // 3) // unit * unit, n - width):
        part = impl.dw(x, dy[:, lo : lo + width].contiguous())
        assert _equal_bytes(
            part, first[lo : lo + width]
        ), f"{impl.name}/{shape_name}: dW rows [{lo}:{lo + width}]"


@pytest.mark.parametrize("shape_name", ("gdn_in_proj_b", "attn_k_proj", "ffn_down"))
def test_raw_weight_gradient_token_layout_report(impl, shape_name, capsys):
    """Report (never assert) how the raw dW depends on the token layout.

    dW reduces over tokens, so permuting or zero-padding the token axis may legitimately
    change bits on a fixed reduction tree. The canonical backward session below is the
    contract for layout-independent dW; this test only records the raw behaviour.
    """

    k, n = SHAPES[shape_name]
    tokens = 96
    x = _randn(tokens, k, seed=9)
    dy = _randn(tokens, n, seed=10)
    base = impl.dw(x, dy)
    perm = torch.randperm(tokens, generator=torch.Generator().manual_seed(0)).cuda()
    permuted = impl.dw(x[perm].contiguous(), dy[perm].contiguous())
    pad_x = torch.cat([x, _randn(32, k, seed=11)])
    pad_dy = torch.cat([dy, torch.zeros(32, n, device="cuda", dtype=dy.dtype)])
    padded = impl.dw(pad_x, pad_dy)
    with capsys.disabled():
        print(
            f"[dW-layout] {impl.name}/{shape_name}: "
            f"permuted_equal={_equal_bytes(permuted, base)} "
            f"zero_grad_padding_equal={_equal_bytes(padded, base)}"
        )


def _canonical_families() -> list[str]:
    # The "cuda" family of canonical_linear_fp32 calls _C.det_gemm_rowwise_fwd_fp32, which is
    # not bound in the extension, so only the Triton family can be driven through it. The
    # strict CUDA backends are covered by the session reducer test below.
    return ["triton"] if _HAS_TRITON else []


def _canonical_dw(family, w, chunks, keys_per_chunk, x_chunks, dy_chunks) -> torch.Tensor:
    from rl_engine.ops.autograd.canonical_backward import canonical_backward_session
    from rl_engine.ops.gemm.canonical_linear import canonical_linear_fp32

    weight = w.clone().requires_grad_(True)
    with canonical_backward_session() as session:
        outputs = [
            canonical_linear_fp32(
                x_chunks[i], weight, keys_per_chunk[i], parameter_id="qwen38.linear", family=family
            )
            for i in range(chunks)
        ]
        torch.autograd.backward(outputs, [dy.float() for dy in dy_chunks])
        session.validate_complete()
    assert weight.grad is not None
    return weight.grad.detach()


@pytest.mark.parametrize("family", _canonical_families() or ["unavailable"])
@pytest.mark.parametrize("shape_name", ("gdn_in_proj_b", "attn_k_proj", "gdn_out_proj", "ffn_down"))
def test_canonical_weight_gradient_is_invariant_to_row_order_and_chunking(family, shape_name):
    if family == "unavailable":
        pytest.skip("no canonical linear family available")
    k, n = SHAPES[shape_name]
    tokens = 48
    w = _randn(n, k, seed=12, scale=0.02)
    x = _randn(tokens, k, seed=13)
    dy = _randn(tokens, n, seed=14)
    keys = torch.stack(
        [torch.zeros(tokens, dtype=torch.long), torch.arange(tokens, dtype=torch.long)], dim=1
    ).cuda()

    reference = _canonical_dw(family, w, 1, [keys], [x], [dy])

    perm = torch.randperm(tokens, generator=torch.Generator().manual_seed(1)).cuda()
    permuted = _canonical_dw(
        family, w, 1, [keys[perm]], [x[perm].contiguous()], [dy[perm].contiguous()]
    )
    assert _equal_bytes(permuted, reference), f"{family}/{shape_name}: physical row order"

    cuts = ((0, 13), (13, 14), (14, tokens))
    chunked = _canonical_dw(
        family,
        w,
        len(cuts),
        [keys[lo:hi] for lo, hi in cuts],
        [x[lo:hi].contiguous() for lo, hi in cuts],
        [dy[lo:hi].contiguous() for lo, hi in cuts],
    )
    assert _equal_bytes(chunked, reference), f"{family}/{shape_name}: chunking"

    masked = _canonical_dw(
        family,
        w,
        2,
        [keys, torch.full_like(keys, -1)],
        [x, _randn(tokens, k, seed=15)],
        [dy, _randn(tokens, n, seed=16)],
    )
    assert _equal_bytes(masked, reference), f"{family}/{shape_name}: masked padding rows"


@pytest.mark.parametrize("shape_name", ("gdn_in_proj_b", "attn_k_proj", "gdn_out_proj", "ffn_down"))
def test_session_ordered_weight_gradient_is_invariant_to_row_layout(impl, shape_name):
    """Strict dW through the canonical session: rows reach the GEMM in logical-key order.

    The session sorts the contributions of one parameter by their logical keys and drops
    masked rows before calling the reducer, so the strict kernel sees the same row sequence
    for any physical order, chunking or padding.
    """

    from rl_engine.ops.autograd.canonical_backward import canonical_backward_session

    k, n = SHAPES[shape_name]
    tokens = 48
    x = _randn(tokens, k, seed=20)
    dy = _randn(tokens, n, seed=21)
    keys = torch.stack(
        [torch.zeros(tokens, dtype=torch.long), torch.arange(tokens, dtype=torch.long)], dim=1
    ).cuda()

    def run(chunks):
        with canonical_backward_session() as session:
            slots = [session.register("w", chunk_keys) for chunk_keys, _, _ in chunks]
            result = None
            for slot, (_, rows, grads) in zip(slots, chunks):
                out = session.submit_linear("w", slot, rows, grads, impl.dw)
                result = out if out is not None else result
            session.validate_complete()
        assert result is not None
        return result

    reference = run([(keys, x, dy)])
    perm = torch.randperm(tokens, generator=torch.Generator().manual_seed(5)).cuda()
    permuted = run([(keys[perm], x[perm].contiguous(), dy[perm].contiguous())])
    assert _equal_bytes(permuted, reference), f"{impl.name}/{shape_name}: physical row order"
    cuts = ((0, 13), (13, 14), (14, tokens))
    chunked = run([(keys[a:b], x[a:b].contiguous(), dy[a:b].contiguous()) for a, b in cuts])
    assert _equal_bytes(chunked, reference), f"{impl.name}/{shape_name}: chunking"
    padding = (torch.full_like(keys, -1), _randn(tokens, k, seed=22), _randn(tokens, n, seed=23))
    padded = run([(keys, x, dy), padding])
    assert _equal_bytes(padded, reference), f"{impl.name}/{shape_name}: masked padding rows"


@pytest.mark.parametrize("shape_name", list(SHAPES))
def test_strict_linear_autograd_matches_the_direct_kernels(shape_name, monkeypatch):
    """The production autograd entry (``DetGemmOp.linear``) wires the same kernels."""

    for name in ("sm90", "cublaslt_nosplitk"):
        if _backend_skip_reason(name) is None:
            monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", name)
            break
    else:
        pytest.skip("no strict CUDA det_gemm backend on this device")
    from rl_engine.backends.cuda.gemm.det_gemm import DetGemmOp

    k, n = SHAPES[shape_name]
    impl = _Impl(name)
    w = _randn(n, k, seed=17, scale=0.02).requires_grad_(True)
    x = _randn(33, k, seed=18).requires_grad_(True)
    dy = _randn(33, n, seed=19)
    out = DetGemmOp().linear(x, w)
    out.backward(dy)
    assert _equal_bytes(out.detach(), impl.fwd(x.detach(), w.detach()))
    assert _equal_bytes(x.grad, impl.dx(dy, w.detach()))
    assert _equal_bytes(w.grad, impl.dw(x.detach(), dy))
