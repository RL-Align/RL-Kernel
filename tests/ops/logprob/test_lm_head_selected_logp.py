# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Untied LM head 5120 -> 248320 with fused selected raw logp (RFC #954 row 24).

Synthetic hidden states and table with the Qwen3.8-27B shape; no checkpoint.

* Forward: the strict fused kernel's logp and lse bits do not depend on the number of
  rows or a row's position, on the trainer (autograd) vs the no-grad vs the serving
  (logits-returning) entry, or on the contents of padded vocabulary rows. The value is
  within a stated bound of an FP64 reference computed in vocabulary chunks.
* Backward: dX is row-local, so it must be invariant to row count and position; dW is
  repeatable (it sums over tokens, so it follows the token set).
* ``independent_recompute`` is an explicit flag and the comparison helper refuses a
  trainer result without it.

The kernel tests need ``fused_linear_logp_sm90`` in the extension
(``KERNEL_ALIGN_FORCE_SM90=1``); the helper tests run anywhere.
"""

from __future__ import annotations

import os

import pytest
import torch

from rl_engine.backends.cuda.logprob.lm_head_selected_logp import (
    LM_HEAD_SELECTED_LOGP_BACKEND_ID,
    SelectedLogp,
    compare_selected_logp,
    lm_head_selected_logp,
)
from rl_engine.backends.extension import _C, _EXT_AVAILABLE

VOCAB = 248320
REAL_VOCAB = 248320 - 243
HIDDEN = 5120
ROWS = 130
PREFIX_COUNTS = (1, 2, 3, 16, 31, 32, 33, 64, 65, 129)
POSITIONS = (0, 1, 31, 32, 63, 64, 100, ROWS - 1)

_HAS_KERNEL = (
    torch.cuda.is_available()
    and _EXT_AVAILABLE
    and _C is not None
    and hasattr(_C, "fused_linear_logp_sm90")
    and torch.cuda.get_device_capability()[0] >= 9
)
requires_kernel = pytest.mark.skipif(
    not _HAS_KERNEL,
    reason="fused_linear_logp_sm90 is not compiled (needs KERNEL_ALIGN_FORCE_SM90=1)",
)

# the backward also needs a strict det_gemm: the SM90 build or the cuBLASLt startup contract
_HAS_DET_GEMM = _HAS_KERNEL and (
    bool(getattr(_C, "det_gemm_sm90_compiled", lambda: False)())
    or (
        os.getenv("CUBLAS_WORKSPACE_CONFIG", "").strip() == ":16:8"
        and os.getenv("CUBLASLT_WORKSPACE_SIZE", "").strip() == "1"
    )
)
requires_backward = pytest.mark.skipif(not _HAS_DET_GEMM, reason="no strict det_gemm backend")


def _bytes_equal(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    return (
        actual.shape == expected.shape
        and actual.dtype == expected.dtype
        and torch.equal(
            actual.contiguous().reshape(-1).view(torch.uint8),
            expected.contiguous().reshape(-1).view(torch.uint8),
        )
    )


@pytest.fixture(scope="module")
def head() -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(0)
    value = torch.randn(VOCAB, HIDDEN, generator=gen, device="cuda", dtype=torch.float32) * 0.02
    return value.to(torch.bfloat16)


def _hidden(count: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(count, HIDDEN, generator=gen, device="cuda", dtype=torch.float32).to(
        torch.bfloat16
    )


def _targets(count: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    target = torch.randint(0, REAL_VOCAB, (count,), generator=gen, device="cuda")
    target[0] = 0
    if count > 1:
        target[1] = REAL_VOCAB - 1
    return target


def _score(hidden, head, target, *, recompute=True):
    return lm_head_selected_logp(
        hidden, head, target, independent_recompute=recompute, real_vocab_size=REAL_VOCAB
    )


@requires_kernel
def test_forward_is_invariant_to_row_count_and_position(head):
    rows, target = _hidden(ROWS, 1), _targets(ROWS, 2)
    filler, filler_target = _hidden(ROWS, 3), _targets(ROWS, 4)
    full = _score(rows, head, target)
    for count in PREFIX_COUNTS:
        part = _score(rows[:count], head, target[:count])
        assert _bytes_equal(part.logp, full.logp[:count]), f"logp row count {count}"
        assert _bytes_equal(part.lse, full.lse[:count]), f"lse row count {count}"
    single = _score(rows[:1], head, target[:1])
    for pos in POSITIONS:
        batch, batch_target = filler.clone(), filler_target.clone()
        batch[pos], batch_target[pos] = rows[0], target[0]
        out = _score(batch, head, batch_target)
        assert _bytes_equal(out.logp[pos : pos + 1], single.logp), f"logp position {pos}"
        assert _bytes_equal(out.lse[pos : pos + 1], single.lse), f"lse position {pos}"


@requires_kernel
def test_trainer_nograd_and_serving_entries_give_equal_bits(head):
    from rl_engine.backends.cuda.logprob.linear_logp import sm90_deterministic_linear_logp

    hidden, target = _hidden(64, 5), _targets(64, 6)
    with torch.no_grad():
        plain = _score(hidden, head, target)
    trainer_hidden = hidden.clone().requires_grad_(True)
    trainer = _score(trainer_hidden, head, target)
    serving_logp, serving_lse, logits = sm90_deterministic_linear_logp(
        hidden, head, target, return_logits=True, real_vocab_size=REAL_VOCAB
    )
    assert _bytes_equal(trainer.logp.detach(), plain.logp)
    assert _bytes_equal(trainer.lse.detach(), plain.lse)
    assert _bytes_equal(serving_logp, plain.logp) and _bytes_equal(serving_lse, plain.lse)
    assert bool(torch.isneginf(logits[:, REAL_VOCAB:]).all())


@requires_kernel
def test_padded_vocabulary_rows_do_not_change_the_bits(head):
    hidden, target = _hidden(32, 7), _targets(32, 8)
    base = _score(hidden, head, target)
    mutated = head.clone()
    mutated[REAL_VOCAB:] = 1.0
    other = _score(hidden, mutated, target)
    assert _bytes_equal(other.logp, base.logp) and _bytes_equal(other.lse, base.lse)


def _fp64_reference(hidden, head, target, chunk=16384):
    h = hidden.double()
    parts, selected = [], torch.empty(hidden.size(0), dtype=torch.float64, device=hidden.device)
    for start in range(0, REAL_VOCAB, chunk):
        stop = min(REAL_VOCAB, start + chunk)
        logits = h @ head[start:stop].double().t()
        parts.append(torch.logsumexp(logits, dim=-1))
        inside = (target >= start) & (target < stop)
        rows = torch.nonzero(inside).squeeze(1)
        if rows.numel():
            selected[rows] = logits[rows, target[rows] - start]
    lse = torch.logsumexp(torch.stack(parts, dim=0), dim=0)
    return selected - lse, lse


@requires_kernel
def test_forward_matches_an_fp64_reference_within_a_stated_bound(head, capsys):
    hidden, target = _hidden(8, 9), _targets(8, 10)
    out = _score(hidden, head, target)
    ref_logp, ref_lse = _fp64_reference(hidden, head, target)
    assert out.logp.dtype == torch.float32 and out.lse.dtype == torch.float32
    assert bool(torch.isfinite(out.logp).all())
    logp_err = float((out.logp.double() - ref_logp).abs().max())
    lse_err = float((out.lse.double() - ref_lse).abs().max())
    with capsys.disabled():
        print(f"[logp-vs-fp64] max_abs_logp_err={logp_err:.3e} max_abs_lse_err={lse_err:.3e}")
    assert logp_err <= 1e-3
    assert lse_err <= 1e-3


def _backward(hidden, head, target, grad_logp):
    h = hidden.clone().requires_grad_(True)
    w = head.clone().requires_grad_(True)
    out = _score(h, w, target)
    out.logp.backward(grad_logp)
    return h.grad.detach(), w.grad.detach()


@requires_backward
def test_backward_input_gradient_is_invariant_to_row_count_and_position(head):
    rows, target = _hidden(ROWS, 11), _targets(ROWS, 12)
    grads = torch.randn(
        ROWS, device="cuda", generator=torch.Generator(device="cuda").manual_seed(13)
    )
    filler, filler_target = _hidden(ROWS, 14), _targets(ROWS, 15)
    filler_grads = torch.randn(
        ROWS, device="cuda", generator=torch.Generator(device="cuda").manual_seed(16)
    )
    full_dx, _ = _backward(rows, head, target, grads)
    for count in PREFIX_COUNTS:
        dx, _ = _backward(rows[:count], head, target[:count], grads[:count])
        assert _bytes_equal(dx, full_dx[:count]), f"dX row count {count}"
    single_dx, _ = _backward(rows[:1], head, target[:1], grads[:1])
    for pos in POSITIONS:
        batch, batch_target, batch_grads = (
            filler.clone(),
            filler_target.clone(),
            filler_grads.clone(),
        )
        batch[pos], batch_target[pos], batch_grads[pos] = rows[0], target[0], grads[0]
        dx, _ = _backward(batch, head, batch_target, batch_grads)
        assert _bytes_equal(dx[pos : pos + 1], single_dx), f"dX position {pos}"


@requires_backward
def test_backward_matches_an_fp32_autograd_reference(head, capsys):
    hidden, target = _hidden(8, 20), _targets(8, 21)
    gen = torch.Generator(device="cuda").manual_seed(22)
    g_logp = torch.randn(8, device="cuda", generator=gen)
    g_lse = torch.randn(8, device="cuda", generator=gen)
    h = hidden.clone().requires_grad_(True)
    w = head.clone().requires_grad_(True)
    out = _score(h, w, target)
    torch.autograd.backward((out.logp, out.lse), (g_logp, g_lse))

    h_ref = hidden.float().requires_grad_(True)
    w_ref = head[:REAL_VOCAB].float().requires_grad_(True)
    logits = h_ref @ w_ref.t()
    ref_lse = torch.logsumexp(logits, dim=-1)
    ref_logp = logits.gather(1, target[:, None]).squeeze(1) - ref_lse
    torch.autograd.backward((ref_logp, ref_lse), (g_logp, g_lse))

    # dlogits is rounded once to BF16, so the bound is relative to the gradient scale.
    dx_err = (h.grad.float() - h_ref.grad).abs().max() / h_ref.grad.abs().max()
    dw_err = (w.grad[:REAL_VOCAB].float() - w_ref.grad).abs().max() / w_ref.grad.abs().max()
    with capsys.disabled():
        print(f"[bwd-vs-fp32] rel_dX_err={float(dx_err):.3e} rel_dW_err={float(dw_err):.3e}")
    assert float(dx_err) <= 2e-2, float(dx_err)
    assert float(dw_err) <= 2e-2, float(dw_err)


@requires_backward
def test_backward_weight_gradient_is_repeatable(head):
    hidden, target = _hidden(64, 17), _targets(64, 18)
    grads = torch.randn(64, device="cuda", generator=torch.Generator(device="cuda").manual_seed(19))
    dx_a, dw_a = _backward(hidden, head, target, grads)
    dx_b, dw_b = _backward(hidden, head, target, grads)
    assert _bytes_equal(dx_a, dx_b) and _bytes_equal(dw_a, dw_b)
    # Padded vocabulary rows are masked out of the softmax, so they get no gradient.
    assert not bool(dw_a[REAL_VOCAB:].float().any())


def _fake(values: torch.Tensor, *, recompute: bool, **override) -> SelectedLogp:
    provenance = {
        "backend_id": LM_HEAD_SELECTED_LOGP_BACKEND_ID,
        "contract_version": "v",
        "logp_kind": "raw",
        "vocab_size": VOCAB,
        "real_vocab_size": REAL_VOCAB,
        "vocab_split_count": 4,
        "hidden_size": HIDDEN,
        "independent_recompute": recompute,
    }
    provenance.update(override)
    return SelectedLogp(values, values.clone(), recompute, provenance)


def test_comparison_requires_an_independent_trainer_recompute():
    values = torch.tensor([-1.5, -2.25, -0.125])
    rollout = _fake(values.clone(), recompute=False)
    with pytest.raises(ValueError, match="independent_recompute"):
        compare_selected_logp(_fake(values.clone(), recompute=False), rollout)
    stats = compare_selected_logp(_fake(values.clone(), recompute=True), rollout)
    assert stats["tokens"] == 3 and stats["mismatched"] == 0 and stats["max_abs_diff"] == 0.0


def test_comparison_counts_bit_mismatches_and_rejects_invalid_results():
    rollout_values = torch.tensor([-1.5, -2.25, -0.125])
    trainer_values = rollout_values.clone()
    trainer_values[1] = torch.nextafter(trainer_values[1], torch.tensor(0.0))
    stats = compare_selected_logp(
        _fake(trainer_values, recompute=True), _fake(rollout_values, recompute=False)
    )
    assert stats["mismatched"] == 1 and stats["max_abs_diff"] > 0.0

    shared = _fake(rollout_values, recompute=False)
    with pytest.raises(ValueError, match="share storage"):
        compare_selected_logp(_fake(rollout_values, recompute=True), shared)
    with pytest.raises(ValueError, match="no valid tokens"):
        compare_selected_logp(
            _fake(torch.empty(0), recompute=True), _fake(torch.empty(0), recompute=False)
        )
    with pytest.raises(ValueError, match="non-finite"):
        compare_selected_logp(
            _fake(torch.tensor([float("nan")]), recompute=True),
            _fake(torch.tensor([-1.0]), recompute=False),
        )
    with pytest.raises(ValueError, match="real_vocab_size"):
        compare_selected_logp(
            _fake(rollout_values.clone(), recompute=True),
            _fake(rollout_values.clone(), recompute=False, real_vocab_size=VOCAB),
        )


def test_comparison_takes_strided_values_and_rejects_missing_provenance():
    values = torch.tensor([[-9.0, -1.5, -2.25], [-9.0, -0.125, -3.0]])
    strided = values[:, 1:]
    assert not strided.is_contiguous()
    stats = compare_selected_logp(
        _fake(strided, recompute=True), _fake(strided.clone(), recompute=False)
    )
    assert stats["tokens"] == 4 and stats["mismatched"] == 0

    trainer = _fake(strided.clone(), recompute=True)
    rollout = _fake(strided.clone(), recompute=False)
    del trainer.provenance["backend_id"], rollout.provenance["backend_id"]
    with pytest.raises(ValueError, match="backend_id"):
        compare_selected_logp(trainer, rollout)


@requires_backward
def test_backward_accepts_a_non_contiguous_weight_view(head):
    rows = 4096
    weight = torch.cat([head[:rows], head[:rows, :1]], dim=1)[:, :HIDDEN]
    assert not weight.is_contiguous()
    hidden, target = _hidden(16, 23), torch.arange(16, device="cuda")

    def run(w):
        h = hidden.clone().requires_grad_(True)
        w = w.detach().requires_grad_(True)
        out = lm_head_selected_logp(h, w, target, independent_recompute=True)
        out.logp.sum().backward()
        return out.logp.detach(), h.grad.detach(), w.grad.detach()

    for actual, expected in zip(run(weight), run(weight.contiguous())):
        assert _bytes_equal(actual, expected)


def test_the_recompute_flag_is_explicit_and_boolean():
    with pytest.raises(TypeError, match="explicit bool"):
        lm_head_selected_logp(  # type: ignore[call-arg]
            torch.empty(1, 4),
            torch.empty(8, 4),
            torch.zeros(1, dtype=torch.long),
            independent_recompute=1,
        )
    with pytest.raises(TypeError, match="independent_recompute"):
        lm_head_selected_logp(  # type: ignore[call-arg]
            torch.empty(1, 4), torch.empty(8, 4), torch.zeros(1, dtype=torch.long)
        )


def test_comparison_rejects_offset_views_and_other_contracts():
    provenance = {
        "backend_id": LM_HEAD_SELECTED_LOGP_BACKEND_ID,
        "contract_version": "v",
        "vocab_split_count": 4,
        "logp_kind": "raw",
        "vocab_size": VOCAB,
        "real_vocab_size": REAL_VOCAB,
        "hidden_size": HIDDEN,
    }
    buffer = torch.arange(4, dtype=torch.float32)
    trainer = SelectedLogp(buffer[1:4], buffer[1:4], True, provenance)
    view = SelectedLogp(buffer[:3], buffer[:3], False, provenance)
    with pytest.raises(ValueError, match="share storage"):
        compare_selected_logp(trainer, view)
    for key in ("hidden_size", "vocab_split_count"):
        other = SelectedLogp(buffer[:3].clone(), buffer[:3], False, {**provenance, key: 1})
        with pytest.raises(ValueError, match=key):
            compare_selected_logp(trainer, other)
