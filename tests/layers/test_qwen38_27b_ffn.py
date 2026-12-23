# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict CUDA SwiGLU FFN at Qwen3.8-27B size, 5120 / 17408 (RFC #954 row 11).

``qwen3_ffn`` was written and tested at the Qwen3-8B size (4096 / 12288). Its shape
checks are derived from the tensors, so no new backend ID is needed; these tests
qualify it on synthetic tensors with the Qwen3.8-27B dimensions (no checkpoint):

* forward bits do not depend on the number of rows or a row's position in the batch;
* the fused gate/up weight and the separate gate and up weights give the same bits;
* the training forward and the packed rollout entry (``qwen3_ffn_packed_inference``)
  give the same bits;
* backward: dX is row-local (invariant to row count and position); dW is repeatable and
  does not depend on whether gate/up were fused. dW reduces over tokens, so it is not
  expected to survive a change of the token set (RFC #954 section 4 item 17).

Run on a device where the strict det_gemm backend is available (an SM90 build with
``KERNEL_ALIGN_DET_GEMM_SM90=1``, or Hopper with the cuBLASLt environment).
"""

from __future__ import annotations

import os

import pytest
import torch

from rl_engine.backends.extension import _C, _EXT_AVAILABLE

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="the strict FFN needs a CUDA GPU",
)

HIDDEN = 5120
FFN = 17408
ROWS = 130
PREFIX_COUNTS = (1, 2, 3, 16, 31, 32, 33, 64, 65, 129)
POSITIONS = (0, 1, 31, 32, 63, 64, 100, ROWS - 1)

_CUBLASLT_ENV_READY = (
    os.getenv("CUBLAS_WORKSPACE_CONFIG", "").strip() == ":16:8"
    and os.getenv("CUBLASLT_WORKSPACE_SIZE", "").strip() == "1"
)


def _skip_reason(backend: str) -> str | None:
    if not _EXT_AVAILABLE or _C is None:
        return "compiled extension unavailable"
    for symbol in (
        "det_gemm_fwd",
        "det_gemm_fwd_rhs_transposed",
        "det_gemm_db_transposed",
        "swiglu_forward",
        "swiglu_backward",
        "swiglu_packed_forward",
        "swiglu_packed_backward",
    ):
        if not hasattr(_C, symbol):
            return f"extension lacks {symbol}"
    if backend == "sm90":
        marker = getattr(_C, "det_gemm_sm90_compiled", None)
        if not callable(marker) or not marker():
            return "extension built without KERNEL_ALIGN_DET_GEMM_SM90=1"
        # Below sm_major 9 the kernel silently takes its scalar fallback.
        if torch.cuda.get_device_capability()[0] < 9:
            return "the sm90 tiled kernel needs sm_major >= 9"
    elif backend == "cublaslt_nosplitk":
        if torch.cuda.get_device_capability()[0] != 9:
            return "cublaslt_nosplitk is validated only on SM90"
        if not _CUBLASLT_ENV_READY:
            return "needs CUBLAS_WORKSPACE_CONFIG=:16:8 and CUBLASLT_WORKSPACE_SIZE=1 at startup"
    return None


@pytest.fixture(params=("sm90", "cublaslt_nosplitk"))
def backend(request, monkeypatch) -> str:
    reason = _skip_reason(request.param)
    if reason is not None:
        pytest.skip(f"{request.param}: {reason}")
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", request.param)
    return request.param


def _randn(*shape: int, seed: int, scale: float = 1.0) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    value = torch.randn(*shape, generator=gen, device="cuda", dtype=torch.float32) * scale
    return value.to(torch.bfloat16)


@pytest.fixture(scope="module")
def weights():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    fused = _randn(2 * FFN, HIDDEN, seed=1, scale=0.02)
    return {
        "fused": fused,
        "gate": fused[:FFN].contiguous(),
        "up": fused[FFN:].contiguous(),
        "down": _randn(HIDDEN, FFN, seed=2, scale=0.02),
    }


def _bytes_equal(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    return (
        actual.shape == expected.shape
        and actual.dtype == expected.dtype
        and torch.equal(
            actual.contiguous().reshape(-1).view(torch.uint8),
            expected.contiguous().reshape(-1).view(torch.uint8),
        )
    )


def _forward(x, weights, *, fused: bool) -> torch.Tensor:
    from rl_engine.backends.cuda.ffn.ffn import qwen3_ffn

    with torch.no_grad():
        return qwen3_ffn(
            x,
            weights["gate"],
            weights["up"],
            weights["down"],
            fused_gate_up_weight=weights["fused"] if fused else None,
        )


def _rollout(x, weights) -> torch.Tensor:
    from rl_engine.backends.cuda.ffn.ffn import qwen3_ffn_packed_inference

    with torch.no_grad():
        return qwen3_ffn_packed_inference(x, weights["fused"], weights["down"])


def _backward(x, grad, weights, *, fused: bool):
    from rl_engine.backends.cuda.ffn.ffn import qwen3_ffn

    x = x.clone().requires_grad_(True)
    leaves = {name: weights[name].clone().requires_grad_(True) for name in ("gate", "up", "down")}
    out = qwen3_ffn(
        x,
        leaves["gate"],
        leaves["up"],
        leaves["down"],
        fused_gate_up_weight=weights["fused"] if fused else None,
    )
    out.backward(grad)
    return (
        out.detach(),
        x.grad.detach(),
        {name: leaf.grad.detach() for name, leaf in leaves.items()},
    )


def _check_rows(fn, rows, filler, label):
    full = fn(rows)
    assert full.shape[0] == ROWS
    for count in PREFIX_COUNTS:
        assert _bytes_equal(fn(rows[:count]), full[:count]), f"{label}: row count {count}"
    single = fn(rows[:1])[0]
    for pos in POSITIONS:
        batch = filler.clone()
        batch[pos] = rows[0]
        assert _bytes_equal(fn(batch)[pos], single), f"{label}: row position {pos}"


@pytest.mark.parametrize("fused", (False, True), ids=("separate_gate_up", "fused_gate_up"))
def test_forward_is_invariant_to_row_count_and_position(backend, weights, fused):
    rows = _randn(ROWS, HIDDEN, seed=3)
    filler = _randn(ROWS, HIDDEN, seed=4)
    _check_rows(lambda x: _forward(x, weights, fused=fused), rows, filler, f"{backend}/forward")


def test_forward_matches_an_fp32_reference(backend, weights):
    """The invariance tests compare the kernel with itself; this anchors the values."""
    x = _randn(33, HIDDEN, seed=21)
    gate = x.float() @ weights["gate"].float().T
    up = x.float() @ weights["up"].float().T
    want = (torch.nn.functional.silu(gate) * up) @ weights["down"].float().T
    got = _forward(x, weights, fused=True).float()
    error = float((got - want).norm() / want.norm())
    print(f"[ffn-vs-fp32] {backend} relative_l2={error:.3e}")
    assert error < 2e-2  # BF16 intermediates alone give about 1e-2


def test_fused_and_separate_gate_up_give_the_same_forward_bits(backend, weights):
    x = _randn(65, HIDDEN, seed=5)
    assert _bytes_equal(_forward(x, weights, fused=True), _forward(x, weights, fused=False))


def test_training_forward_and_packed_rollout_entry_give_equal_bits(backend, weights):
    for count in (1, 7, 64, ROWS):
        x = _randn(count, HIDDEN, seed=6)
        train = _forward(x, weights, fused=True)
        assert _bytes_equal(_rollout(x, weights), train), f"{backend}: {count} rows, fused"
        assert _bytes_equal(_rollout(x, weights), _forward(x, weights, fused=False))


@pytest.mark.parametrize("fused", (False, True), ids=("separate_gate_up", "fused_gate_up"))
def test_backward_input_gradient_is_invariant_to_row_count_and_position(backend, weights, fused):
    rows = _randn(ROWS, HIDDEN, seed=7)
    grads = _randn(ROWS, HIDDEN, seed=8)
    filler_x = _randn(ROWS, HIDDEN, seed=9)
    filler_g = _randn(ROWS, HIDDEN, seed=10)
    _, full_dx, _ = _backward(rows, grads, weights, fused=fused)
    for count in PREFIX_COUNTS:
        _, dx, _ = _backward(rows[:count], grads[:count], weights, fused=fused)
        assert _bytes_equal(dx, full_dx[:count]), f"{backend}: dX row count {count}"
    _, single_dx, _ = _backward(rows[:1], grads[:1], weights, fused=fused)
    for pos in POSITIONS:
        batch_x, batch_g = filler_x.clone(), filler_g.clone()
        batch_x[pos], batch_g[pos] = rows[0], grads[0]
        _, dx, _ = _backward(batch_x, batch_g, weights, fused=fused)
        assert _bytes_equal(dx[pos], single_dx[0]), f"{backend}: dX row position {pos}"


def test_backward_weight_gradients_are_repeatable_and_fusion_independent(backend, weights):
    x = _randn(96, HIDDEN, seed=11)
    grad = _randn(96, HIDDEN, seed=12)
    out_a, dx_a, dw_a = _backward(x, grad, weights, fused=False)
    out_b, dx_b, dw_b = _backward(x, grad, weights, fused=False)
    assert _bytes_equal(out_a, out_b) and _bytes_equal(dx_a, dx_b)
    for name in dw_a:
        assert _bytes_equal(dw_a[name], dw_b[name]), f"{backend}: dW {name} not repeatable"
    out_f, dx_f, dw_f = _backward(x, grad, weights, fused=True)
    assert _bytes_equal(out_f, out_a) and _bytes_equal(dx_f, dx_a)
    for name in dw_a:
        assert _bytes_equal(dw_f[name], dw_a[name]), f"{backend}: dW {name} fused vs separate"


def test_weight_gradient_token_layout_report(backend, weights, capsys):
    """Report (never assert) how dW depends on the token layout of the same rows."""

    x = _randn(96, HIDDEN, seed=13)
    grad = _randn(96, HIDDEN, seed=14)
    _, _, base = _backward(x, grad, weights, fused=True)
    perm = torch.randperm(96, generator=torch.Generator().manual_seed(2)).cuda()
    _, _, permuted = _backward(x[perm].contiguous(), grad[perm].contiguous(), weights, fused=True)
    with capsys.disabled():
        print(
            f"[ffn-dW-layout] {backend}: "
            + " ".join(
                f"{name}_permuted_equal={_bytes_equal(permuted[name], base[name])}" for name in base
            )
        )
