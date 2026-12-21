# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Ascend target-logprob chunked/fused backward contract tests.

Covers the logits-input selected-token logprob ops:
  * ``BatchInvariantLogpAscendOp`` (logits, target_ids, ignore_index/mask)
  * ``FusedLogpAscendOp`` (logits, token_ids, out-of-range target -> 0)

Verified against an independent CPU FP64 oracle over the same input bits:
forward selected logp, vocab-domain LSE (where exposed), and dLogits;
mask/ignore semantics (mixed, all-ignored, arbitrary inactive targets,
non-finite ignored rows); target edge/duplicate cases; explicit interface
errors; repeated-run and batch/chunk/layout raw-bit invariance; chunked
forward/backward bitwise equality with the full fused path; and real-vocab
V=248320 coverage.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance

_CONTRACT = load_contract()
_BF16 = torch.bfloat16
_FP32 = torch.float32


def _tol(dtype: torch.dtype, judgment: str) -> tuple[float, float]:
    spec = resolve_tolerance(
        _CONTRACT,
        judgment=judgment,
        op_class="logprob",
        dtype=dtype,
        backend_profile="ascend_bf16",
    )
    return spec.atol, spec.rtol


def _npu_available() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch, "npu") and torch.npu.is_available()


def _ascend_kernel_available() -> bool:
    if not _npu_available():
        return False
    try:
        from rl_engine import _C_npu
    except Exception:
        return False
    names = (
        "batch_invariant_logp_ascend",
        "fused_logp_ascend",
        "fused_logp_ascend_with_lse",
        "logprob_backward_ascend",
    )
    return _C_npu is not None and all(hasattr(_C_npu, name) for name in names)


requires_ascend = pytest.mark.skipif(
    not _ascend_kernel_available(),
    reason="Ascend logprob forward/backward kernels not compiled "
    "(needs KERNEL_ALIGN_FORCE_ASCEND=1 on an Ascend NPU host).",
)


def _get_bi_op():
    from rl_engine.backends.ascend.logprob.batch_invariant_logp import BatchInvariantLogpAscendOp

    return BatchInvariantLogpAscendOp()


def _get_fused_op():
    from rl_engine.backends.ascend.logprob.logp import FusedLogpAscendOp

    return FusedLogpAscendOp()


def _cpu_logits(shape, vocab, dtype, seed=0, scale=1.0):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(*shape, vocab, generator=gen, dtype=torch.float32) * scale).to(dtype)


def _cpu_rand(shape, seed=0, dtype=torch.float32):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(*shape, generator=gen, dtype=torch.float32).to(dtype)


def _ref_fp64(
    logits_cpu: torch.Tensor,
    target_cpu: torch.Tensor,
    *,
    mask_cpu: torch.Tensor | None = None,
    ignore_index: int = -100,
    require_range: bool = False,
    grad_cpu: torch.Tensor | None = None,
):
    """Independent FP64 oracle using the same logits/target/mask/upstream bits."""
    vocab = logits_cpu.size(-1)
    x = logits_cpu.reshape(-1, vocab).to(torch.float64)
    target = target_cpu.reshape(-1).to(torch.int64)
    n = x.size(0)
    in_range = (target >= 0) & (target < vocab)
    if mask_cpu is not None:
        active = mask_cpu.reshape(-1).to(torch.bool)
    else:
        active = target != ignore_index
    if require_range:
        active = active & in_range
    if n:
        row_max = x.max(dim=-1).values
        sum_exp = torch.exp(x - row_max.unsqueeze(1)).sum(dim=-1)
        lse = row_max + torch.log(sum_exp)
        rows = torch.arange(n)
        safe_target = torch.where(active & in_range, target, torch.zeros_like(target))
        selected_logit = torch.where(in_range, x[rows, safe_target], torch.zeros(n, dtype=x.dtype))
        logp = torch.where(active, selected_logit - lse, torch.zeros(n, dtype=x.dtype))
    else:
        lse = torch.empty(0, dtype=torch.float64)
        logp = torch.empty(0, dtype=torch.float64)
    grad = None
    if grad_cpu is not None:
        if n:
            g = grad_cpu.reshape(-1).to(torch.float64)
            probs = torch.exp(x - lse.unsqueeze(1))
            onehot = torch.zeros_like(x)
            hit = active & in_range
            if bool(hit.any()):
                onehot[rows[hit], target[hit]] = 1.0
            grad = g.unsqueeze(1) * (onehot - probs)
            grad = torch.where(active.unsqueeze(1), grad, torch.zeros_like(grad))
        else:
            grad = torch.empty_like(x)
    return (
        logp.reshape(logits_cpu.shape[:-1]),
        lse.reshape(logits_cpu.shape[:-1]),
        None if grad is None else grad.reshape(logits_cpu.shape),
    )


def _ref_higher_order(
    logits_cpu: torch.Tensor,
    target_cpu: torch.Tensor,
    dy_cpu: torch.Tensor,
    probe_cpu: torch.Tensor,
    *,
    mask_cpu: torch.Tensor | None = None,
    ignore_index: int = -100,
    require_range: bool = False,
):
    """FP64 autograd reference for dLogits and its VJP wrt logits and grad_out."""
    vocab = logits_cpu.size(-1)
    x = logits_cpu.reshape(-1, vocab).to(torch.float64)
    x.requires_grad_(True)
    target = target_cpu.reshape(-1)
    dy = dy_cpu.reshape(-1).to(torch.float64)
    dy.requires_grad_(True)
    if mask_cpu is not None:
        active = mask_cpu.reshape(-1).to(torch.bool)
    else:
        active = target != ignore_index
    in_range = (target >= 0) & (target < vocab)
    valid = active & in_range if require_range else active
    hit = valid & in_range
    x_safe = torch.where(valid.unsqueeze(1), x, torch.zeros_like(x))
    lse = torch.logsumexp(x_safe, dim=-1)
    probs = torch.exp(x_safe - lse.unsqueeze(1))
    safe_target = torch.where(hit, target, torch.zeros_like(target))
    onehot = torch.zeros_like(x).scatter(1, safe_target.unsqueeze(1), hit.to(x.dtype).unsqueeze(1))
    grad = dy.unsqueeze(1) * (onehot - probs)
    grad = torch.where(valid.unsqueeze(1), grad, torch.zeros_like(grad))
    loss = (grad * probe_cpu.reshape(-1, vocab).to(torch.float64)).sum()
    d2_x, d2_dy = torch.autograd.grad(loss, (x, dy))
    return (
        grad.detach().reshape(logits_cpu.shape).float(),
        d2_x.reshape(logits_cpu.shape).float(),
        d2_dy.reshape(dy_cpu.shape).float(),
    )


def _assert_contract(
    candidate: torch.Tensor,
    reference_fp64: torch.Tensor,
    *,
    dtype: torch.dtype,
    judgment: str,
    label: str,
    active_mask_cpu: torch.Tensor | None = None,
):
    atol, rtol = _tol(dtype, judgment)
    cand = candidate.detach().cpu().float()
    ref = reference_fp64.detach().cpu().to(torch.float32)
    assert cand.shape == ref.shape, f"{label}: shape {cand.shape} != {ref.shape}"
    if cand.numel() == 0:
        return {"max_abs": 0.0, "max_rel": 0.0, "failing": 0, "total": 0}
    assert bool(torch.isfinite(cand).all()), f"{label}: non-finite candidate values"
    assert bool(torch.isfinite(ref).all()), f"{label}: non-finite reference values"
    diff = (cand - ref).abs()
    allowed = atol + rtol * ref.abs()
    if active_mask_cpu is not None:
        active = active_mask_cpu.reshape(-1).to(torch.bool)
        if active.numel() == cand.shape[0] and cand.dim() > 1:
            active = active.reshape((cand.shape[0],) + (1,) * (cand.dim() - 1)).expand(cand.shape)
        else:
            active = active.reshape(cand.shape)
        diff = diff[active]
        allowed = allowed[active]
        ref_chk = ref[active]
        failing = int((diff > allowed).sum().item())
        max_abs = float(diff.max().item()) if diff.numel() else 0.0
        nz = ref_chk.abs() > 0
        max_rel = float((diff[nz] / ref_chk.abs()[nz]).max().item()) if bool(nz.any()) else 0.0
        total = int(diff.numel())
    else:
        failing = int((diff > allowed).sum().item())
        max_abs = float(diff.max().item())
        nz = ref.abs() > 0
        max_rel = float((diff[nz] / ref.abs()[nz]).max().item()) if bool(nz.any()) else 0.0
        total = int(diff.numel())
    assert failing == 0, (
        f"{label}: {failing}/{total} fail tolerance atol={atol:g} rtol={rtol:g} "
        f"max_abs={max_abs:.6e} max_rel={max_rel:.6e}"
    )
    return {"max_abs": max_abs, "max_rel": max_rel, "failing": failing, "total": total}


def _raw_bits(tensor: torch.Tensor) -> torch.Tensor:
    t = tensor.detach().cpu().contiguous()
    if t.dtype in (torch.bfloat16, torch.float16):
        return t.view(torch.int16)
    if t.dtype is torch.float32:
        return t.view(torch.int32)
    raise TypeError(f"unsupported bit-view dtype {t.dtype}")


def _bit_diff(left: torch.Tensor, right: torch.Tensor) -> dict:
    assert left.shape == right.shape, f"shape mismatch {left.shape} vs {right.shape}"
    assert left.dtype == right.dtype, f"dtype mismatch {left.dtype} vs {right.dtype}"
    a = left.detach().cpu().contiguous()
    b = right.detach().cpu().contiguous()
    bits_a = _raw_bits(a).reshape(-1)
    bits_b = _raw_bits(b).reshape(-1)
    mismatch = bits_a != bits_b
    count = int(mismatch.sum().item())
    if a.numel():
        max_abs = float((a.float() - b.float()).abs().max().item())
    else:
        max_abs = 0.0
    first = None
    if count:
        index = int(mismatch.nonzero(as_tuple=False)[0].item())
        coords = tuple(int(c) for c in torch.unravel_index(torch.tensor(index), a.shape))
        first = {
            "flat_index": index,
            "coords": coords,
            "left_bits": int(bits_a[index].item()) & 0xFFFFFFFF,
            "right_bits": int(bits_b[index].item()) & 0xFFFFFFFF,
        }
    return {
        "bit_mismatch_count": count,
        "compared_elements": int(a.numel()),
        "non_finite_count": int((~torch.isfinite(a) | ~torch.isfinite(b)).sum()),
        "max_abs_diff": max_abs,
        "total": int(a.numel()),
        "max_abs": max_abs,
        "first_mismatch": first,
    }


def _assert_bit_equal(left: torch.Tensor, right: torch.Tensor, label: str) -> dict:
    result = _bit_diff(left, right)
    assert result["bit_mismatch_count"] == 0, f"{label}: {result}"
    return result


def _run_bi(
    logits_cpu: torch.Tensor,
    target_cpu: torch.Tensor,
    grad_cpu: torch.Tensor | None,
    *,
    mask_cpu: torch.Tensor | None = None,
    ignore_index: int = -100,
    chunk_rows: int | None = None,
    validate: bool = False,
    want_lse: bool = False,
):
    op = _get_bi_op()
    logits = logits_cpu.to("npu")
    target = target_cpu.to("npu")
    mask = None if mask_cpu is None else mask_cpu.to("npu")
    logits_leaf = logits.detach().clone().requires_grad_(True)
    lse = None
    if want_lse:
        lse = op.forward_with_lse(
            logits,
            target,
            ignore_index=ignore_index,
            validate=validate,
            mask=mask,
            chunk_rows=chunk_rows,
        )[1]
    out = op(
        logits_leaf,
        target,
        ignore_index=ignore_index,
        validate=validate,
        mask=mask,
        chunk_rows=chunk_rows,
    )
    grad_logits = None
    if grad_cpu is not None:
        grad_out = grad_cpu.to(device="npu", dtype=out.dtype)
        (grad_logits,) = torch.autograd.grad(out, logits_leaf, grad_out)
    return (
        out.detach().cpu(),
        None if lse is None else lse.detach().cpu(),
        None if grad_logits is None else grad_logits.detach().cpu(),
        op,
    )


def _run_fused(
    logits_cpu: torch.Tensor,
    target_cpu: torch.Tensor,
    grad_cpu: torch.Tensor | None,
    *,
    mask_cpu: torch.Tensor | None = None,
    chunk_rows: int | None = None,
    fp32_api: bool = False,
):
    op = _get_fused_op()
    logits = logits_cpu.to("npu")
    target = target_cpu.to("npu")
    mask = None if mask_cpu is None else mask_cpu.to("npu")
    logits_leaf = logits.detach().clone().requires_grad_(True)
    call = op.apply_fp32 if fp32_api else op.apply
    out = call(logits_leaf, target, mask=mask, chunk_rows=chunk_rows)
    grad_logits = None
    if grad_cpu is not None:
        grad_out = grad_cpu.to(device="npu", dtype=out.dtype)
        (grad_logits,) = torch.autograd.grad(out, logits_leaf, grad_out)
    return out.detach().cpu(), None if grad_logits is None else grad_logits.detach().cpu(), op


# ---------------------------------------------------------------------------
# Contract threshold provenance
# ---------------------------------------------------------------------------


def test_ws1_logprob_tolerances_are_resolved_from_contract():
    atol, rtol = _tol(_BF16, "forward_accuracy")
    assert (atol, rtol) == (6.0e-2, 0.0)
    atol, rtol = _tol(_BF16, "gradient_accuracy")
    assert (atol, rtol) == (5.0e-2, 0.0)
    atol, rtol = _tol(_FP32, "forward_accuracy")
    assert (atol, rtol) == (1.0e-5, 0.0)
    atol, rtol = _tol(_FP32, "gradient_accuracy")
    assert (atol, rtol) == (1.0e-5, 0.0)
    for judgment in ("forward_invariance", "gradient_invariance"):
        atol, rtol = _tol(_BF16, judgment)
        assert (atol, rtol) == (0.0, 0.0)
        atol, rtol = _tol(_FP32, judgment)
        assert (atol, rtol) == (0.0, 0.0)


# ---------------------------------------------------------------------------
# Accuracy vs independent FP64 reference
# ---------------------------------------------------------------------------


@requires_ascend
class TestBatchInvariantLogpAccuracy:
    @pytest.mark.parametrize("dtype", [_BF16, _FP32])
    def test_forward_lse_and_dlogits_shapes(self, dtype):
        shapes = [((1,), 257), ((7,), 257), ((128,), 257), ((2, 3), 257), ((5,), 10000)]
        for index, (lead, vocab) in enumerate(shapes):
            logits = _cpu_logits(lead, vocab, dtype, seed=100 + index)
            gen = torch.Generator(device="cpu").manual_seed(200 + index)
            target = torch.randint(0, vocab, lead, generator=gen)
            grad = _cpu_rand(lead, seed=300 + index)
            out, lse, dlogits, _ = _run_bi(logits, target, grad, want_lse=True)
            ref_logp, ref_lse, ref_grad = _ref_fp64(logits, target, grad_cpu=grad)
            _assert_contract(
                out, ref_logp, dtype=dtype, judgment="forward_accuracy", label=f"logp {lead}"
            )
            _assert_contract(
                lse, ref_lse, dtype=dtype, judgment="forward_accuracy", label=f"lse {lead}"
            )
            _assert_contract(
                dlogits,
                ref_grad,
                dtype=dtype,
                judgment="gradient_accuracy",
                label=f"dlogits {lead}",
            )
            assert out.dtype == torch.float32
            assert lse.dtype == torch.float32
            assert dlogits.dtype == dtype
            assert out.shape == lead
            assert dlogits.shape == logits.shape

    @pytest.mark.parametrize("dtype", [_BF16, _FP32])
    def test_target_edges_and_duplicates(self, dtype):
        vocab = 17
        logits = _cpu_logits((6,), vocab, dtype, seed=41)
        target = torch.tensor([0, vocab - 1, 0, vocab - 1, 5, 0], dtype=torch.long)
        grad = torch.tensor([1.25, -0.5, 2.0, 0.75, -1.5, 0.25], dtype=torch.float32)
        out, lse, dlogits, _ = _run_bi(logits, target, grad, want_lse=True)
        ref_logp, ref_lse, ref_grad = _ref_fp64(logits, target, grad_cpu=grad)
        _assert_contract(out, ref_logp, dtype=dtype, judgment="forward_accuracy", label="edge logp")
        _assert_contract(lse, ref_lse, dtype=dtype, judgment="forward_accuracy", label="edge lse")
        _assert_contract(
            dlogits, ref_grad, dtype=dtype, judgment="gradient_accuracy", label="edge dlogits"
        )
        # Duplicate targets are independent rows, not aggregated: identical rows
        # with identical upstream grad produce bitwise identical gradients.
        same = logits[0].clone().unsqueeze(0).repeat(3, 1)
        same[1, 1] = same[1, 1] + 1.0  # rows 0/2 identical, row 1 different
        same_target = torch.tensor([0, 0, 0])
        same_grad = torch.tensor([1.0, 1.0, 1.0])
        _, _, same_dlogits, _ = _run_bi(same, same_target, same_grad)
        assert torch.equal(same_dlogits[0], same_dlogits[2])
        assert not torch.equal(same_dlogits[0], same_dlogits[1])

    @pytest.mark.parametrize("dtype", [_BF16, _FP32])
    def test_multitile_vocab_tails(self, dtype):
        clips = [(4097, 3), (5000, 2), (1, 4)]
        for index, (vocab, rows) in enumerate(clips):
            logits = _cpu_logits((rows,), vocab, dtype, seed=500 + index)
            target = torch.randint(0, vocab, (rows,), generator=torch.Generator().manual_seed(433))
            target[0] = 0
            if rows > 1:
                target[-1] = vocab - 1
            grad = _cpu_rand((rows,), seed=600 + index)
            out, lse, dlogits, _ = _run_bi(logits, target, grad, want_lse=True)
            ref_logp, ref_lse, ref_grad = _ref_fp64(logits, target, grad_cpu=grad)
            _assert_contract(
                out, ref_logp, dtype=dtype, judgment="forward_accuracy", label=f"tail {vocab}"
            )
            _assert_contract(
                lse, ref_lse, dtype=dtype, judgment="forward_accuracy", label=f"tail lse {vocab}"
            )
            _assert_contract(
                dlogits,
                ref_grad,
                dtype=dtype,
                judgment="gradient_accuracy",
                label=f"tail dlogits {vocab}",
            )

    def test_vocab_one_and_empty_batch(self):
        logits = torch.zeros(3, 1, dtype=_BF16)
        target = torch.zeros(3, dtype=torch.long)
        grad = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float32)
        out, lse, dlogits, _ = _run_bi(logits, target, grad, want_lse=True)
        assert torch.equal(out, torch.zeros(3))
        assert torch.equal(lse, torch.zeros(3))
        assert torch.equal(dlogits, torch.zeros(3, 1, dtype=_BF16))

        empty_logits = torch.empty(0, 17, dtype=_BF16)
        empty_target = torch.empty(0, dtype=torch.long)
        out, lse, dlogits, _ = _run_bi(empty_logits, empty_target, torch.empty(0), want_lse=True)
        assert out.shape == (0,)
        assert lse.shape == (0,)
        assert dlogits.shape == (0, 17)
        fused_out, fused_grad, _ = _run_fused(empty_logits, empty_target, torch.empty(0))
        assert fused_out.shape == (0,)
        assert fused_grad.shape == (0, 17)


@requires_ascend
class TestMaskAndIgnoreSemantics:
    @pytest.mark.parametrize("dtype", [_BF16, _FP32])
    def test_ignore_index_mixed_and_all_ignored(self, dtype):
        vocab = 257
        logits = _cpu_logits((7,), vocab, dtype, seed=71)
        grad = _cpu_rand((7,), seed=72)
        target = torch.tensor([0, -100, vocab - 1, 12, -100, 33, 5], dtype=torch.long)
        out, lse, dlogits, _ = _run_bi(
            logits, target, grad, ignore_index=-100, validate=True, want_lse=True
        )
        ref_logp, ref_lse, ref_grad = _ref_fp64(logits, target, ignore_index=-100, grad_cpu=grad)
        _assert_contract(
            out, ref_logp, dtype=dtype, judgment="forward_accuracy", label="ignore logp"
        )
        _assert_contract(lse, ref_lse, dtype=dtype, judgment="forward_accuracy", label="ignore lse")
        _assert_contract(
            dlogits, ref_grad, dtype=dtype, judgment="gradient_accuracy", label="ignore dlogits"
        )
        assert float(out[1].item()) == 0.0 and float(out[4].item()) == 0.0
        assert torch.equal(dlogits[1], torch.zeros(vocab, dtype=dtype))
        assert torch.equal(dlogits[4], torch.zeros(vocab, dtype=dtype))

        # All ignored: per-token output/gradient exact zeros, LSE still computed,
        # valid token count is 0, and validation stays happy (no active target).
        all_ignored = torch.full((7,), -100, dtype=torch.long)
        out_zero, lse_all, dlogits_zero, _ = _run_bi(
            logits, all_ignored, grad, validate=True, want_lse=True
        )
        assert torch.equal(out_zero, torch.zeros(7))
        assert torch.equal(dlogits_zero, torch.zeros_like(logits))
        ref_logp_zero, ref_lse_zero, ref_grad_zero = _ref_fp64(logits, all_ignored, grad_cpu=grad)
        _assert_contract(
            out_zero,
            ref_logp_zero,
            dtype=dtype,
            judgment="forward_accuracy",
            label="all-ignore logp",
        )
        _assert_contract(
            lse_all, ref_lse_zero, dtype=dtype, judgment="forward_accuracy", label="all-ignore lse"
        )
        _assert_contract(
            dlogits_zero,
            ref_grad_zero,
            dtype=dtype,
            judgment="gradient_accuracy",
            label="all-ignore dlogits",
        )

        # Custom ignore_index (-7): same contract, ignore index outside vocab.
        custom_target = torch.tensor([0, -7, 3, -7, 250, -7, 11], dtype=torch.long)
        out_c, _, dlogits_c, _ = _run_bi(
            logits, custom_target, grad, ignore_index=-7, validate=True
        )
        ref_c, _, ref_grad_c = _ref_fp64(logits, custom_target, ignore_index=-7, grad_cpu=grad)
        _assert_contract(
            out_c, ref_c, dtype=dtype, judgment="forward_accuracy", label="custom ignore"
        )
        _assert_contract(
            dlogits_c,
            ref_grad_c,
            dtype=dtype,
            judgment="gradient_accuracy",
            label="custom ignore grad",
        )
        assert float(out_c[1].item()) == 0.0
        assert torch.equal(dlogits_c[3], torch.zeros(vocab, dtype=dtype))

    @pytest.mark.parametrize("dtype", [_BF16, _FP32])
    def test_explicit_mask_mixed_and_all_ignored(self, dtype):
        vocab = 31
        logits = _cpu_logits((8,), vocab, dtype, seed=81)
        grad = _cpu_rand((8,), seed=82)
        mask = torch.tensor([True, False, True, False, True, False, True, False], dtype=torch.bool)
        # Inactive rows carry arbitrary targets: ignore index, out-of-range
        # positive/negative, and huge int64 values (must not be read/trusted).
        target = torch.tensor([0, -100, vocab - 1, vocab + 9, 7, -3, 2, 1 << 40], dtype=torch.long)
        out, lse, dlogits, _ = _run_bi(
            logits,
            target,
            grad,
            mask_cpu=mask,
            validate=True,
            want_lse=True,
        )
        ref_logp, ref_lse, ref_grad = _ref_fp64(logits, target, mask_cpu=mask, grad_cpu=grad)
        _assert_contract(out, ref_logp, dtype=dtype, judgment="forward_accuracy", label="mask logp")
        _assert_contract(lse, ref_lse, dtype=dtype, judgment="forward_accuracy", label="mask lse")
        _assert_contract(
            dlogits, ref_grad, dtype=dtype, judgment="gradient_accuracy", label="mask dlogits"
        )
        active = mask.reshape(8)
        assert torch.equal(out[~active], torch.zeros(int((~active).sum())))
        assert torch.equal(dlogits[~active], torch.zeros_like(dlogits[~active]))
        assert int(active.sum().item()) == 4

        # Inactive targets are irrelevant: changing them changes nothing.
        alt_target = target.clone()
        alt_target[~active] = torch.tensor([123, -999, 5, 0], dtype=torch.long)
        out2, lse2, dlogits2, _ = _run_bi(
            logits, alt_target, grad, mask_cpu=mask, validate=True, want_lse=True
        )
        _assert_bit_equal(out, out2, "inactive target logp invariance")
        _assert_bit_equal(lse, lse2, "inactive target lse invariance")
        _assert_bit_equal(dlogits, dlogits2, "inactive target grad invariance")

        # Explicit mask equals the ignore_index-equivalent encoding bitwise.
        masked_targets = torch.where(mask, target, torch.full_like(target, -100))
        out3, lse3, dlogits3, _ = _run_bi(
            logits, masked_targets, grad, ignore_index=-100, validate=True, want_lse=True
        )
        _assert_bit_equal(out, out3, "mask vs ignore encoding logp")
        _assert_bit_equal(lse, lse3, "mask vs ignore encoding lse")
        _assert_bit_equal(dlogits, dlogits3, "mask vs ignore encoding grad")

        # All-true mask equals no mask; all-false mask yields exact zeros.
        all_true = torch.ones(8, dtype=torch.bool)
        valid_target = target.clone()
        in_range = (valid_target >= 0) & (valid_target < vocab)
        valid_target = torch.where(in_range, valid_target, torch.full_like(valid_target, 4))
        out_t, lse_t, dlogits_t, _ = _run_bi(
            logits, valid_target, grad, mask_cpu=all_true, validate=True, want_lse=True
        )
        out_p, lse_p, dlogits_p, _ = _run_bi(
            logits, valid_target, grad, validate=True, want_lse=True
        )
        _assert_bit_equal(out_t, out_p, "all-true mask vs none logp")
        _assert_bit_equal(lse_t, lse_p, "all-true mask vs none lse")
        _assert_bit_equal(dlogits_t, dlogits_p, "all-true mask vs none grad")

        none_active = torch.zeros(8, dtype=torch.bool)
        out_f, lse_f, dlogits_f, _ = _run_bi(
            logits, target, grad, mask_cpu=none_active, validate=True, want_lse=True
        )
        assert torch.equal(out_f, torch.zeros(8))
        assert torch.equal(dlogits_f, torch.zeros_like(logits))
        assert bool(torch.isfinite(lse_f).all())

    def test_all_ignored_nonfinite_rows_do_not_contaminate(self):
        vocab = 17
        logits = _cpu_logits((4,), vocab, _BF16, seed=91)
        logits[0] = torch.nan
        logits[1] = torch.nan
        logits[2] = float("-inf")
        target = torch.tensor([1, 2, 3, 4], dtype=torch.long)
        mask = torch.tensor([True, False, False, True], dtype=torch.bool)
        grad = torch.tensor([0.5, float("nan"), float("inf"), -1.0], dtype=torch.float32)
        # Active rows must be finite for the contract; keep rows 0/3 finite?
        # Here row 0 is active with NaN logits, so mask only rows 1/2 inactive.
        logits[0] = _cpu_logits((1,), vocab, _BF16, seed=92)[0]
        out, _, dlogits, _ = _run_bi(
            logits, target, grad, mask_cpu=mask, validate=True, want_lse=True
        )
        assert bool(torch.isfinite(out[[0, 3]]).all())
        assert torch.equal(out[1:3], torch.zeros(2))
        assert bool(torch.isfinite(dlogits[0]).all())
        assert bool(torch.isfinite(dlogits[3]).all())
        assert torch.equal(dlogits[1], torch.zeros(vocab, dtype=_BF16))
        assert torch.equal(dlogits[2], torch.zeros(vocab, dtype=_BF16))
        # Ignored rows with non-finite logits/upstream stay exact zero bitwise.
        assert not bool(torch.isnan(dlogits).any())
        assert not bool(torch.isinf(dlogits).any())

    def test_fused_logp_out_of_range_and_mask(self):
        for dtype in (_BF16, _FP32):
            vocab = 23
            logits = _cpu_logits((5,), vocab, dtype, seed=95)
            target = torch.tensor([0, vocab - 1, vocab, vocab + 7, -100], dtype=torch.long)
            grad = _cpu_rand((5,), seed=96)
            out, dlogits, _ = _run_fused(logits, target, grad)
            ref_logp, _, ref_grad = _ref_fp64(logits, target, require_range=True, grad_cpu=grad)
            _assert_contract(
                out, ref_logp, dtype=dtype, judgment="forward_accuracy", label="fused logp"
            )
            _assert_contract(
                dlogits,
                ref_grad,
                dtype=dtype,
                judgment="gradient_accuracy",
                label="fused dlogits",
            )
            assert float(out[2].item()) == 0.0
            assert float(out[3].item()) == 0.0
            assert float(out[4].item()) == 0.0
            for row in (2, 3, 4):
                assert torch.equal(dlogits[row], torch.zeros(vocab, dtype=dtype))

            mask = torch.tensor([True, True, False, False, True], dtype=torch.bool)
            out_m, dlogits_m, _ = _run_fused(logits, target, grad, mask_cpu=mask)
            ref_m, _, ref_grad_m = _ref_fp64(
                logits, target, mask_cpu=mask, require_range=True, grad_cpu=grad
            )
            _assert_contract(
                out_m, ref_m, dtype=dtype, judgment="forward_accuracy", label="fused mask logp"
            )
            _assert_contract(
                dlogits_m,
                ref_grad_m,
                dtype=dtype,
                judgment="gradient_accuracy",
                label="fused mask grad",
            )
            assert float(out_m[2].item()) == 0.0 and float(out_m[3].item()) == 0.0
            assert torch.equal(dlogits_m[2], torch.zeros(vocab, dtype=dtype))
            assert torch.equal(dlogits_m[3], torch.zeros(vocab, dtype=dtype))

    def test_fused_logp_ignored_rows_with_nonfinite_logits(self):
        vocab = 19
        logits = _cpu_logits((4,), vocab, _BF16, seed=97)
        logits[1] = torch.nan
        logits[2] = float("inf")
        mask = torch.tensor([True, False, False, True], dtype=torch.bool)
        target = torch.tensor([0, 1, 2, vocab - 1], dtype=torch.long)
        grad = torch.tensor([1.0, float("nan"), float("inf"), -0.5], dtype=torch.float32)
        out, dlogits, _ = _run_fused(logits, target, grad, mask_cpu=mask)
        assert bool(torch.isfinite(out).all())
        assert float(out[1].item()) == 0.0 and float(out[2].item()) == 0.0
        assert torch.equal(dlogits[1], torch.zeros(vocab, dtype=_BF16))
        assert torch.equal(dlogits[2], torch.zeros(vocab, dtype=_BF16))
        assert bool(torch.isfinite(dlogits).all())


@requires_ascend
class TestTargetInt64AndBindingContracts:
    @pytest.mark.parametrize("dtype", [_BF16, _FP32])
    def test_large_int64_and_out_of_range_targets_hit_kernel(self, dtype):
        vocab = 17
        logits = _cpu_logits((6,), vocab, dtype, seed=201)
        target = torch.tensor([0, (1 << 32), 1 << 40, -3, vocab - 1, -100], dtype=torch.long)
        grad = torch.tensor([1.0, 1.5, -0.75, 2.0, 0.5, -1.0], dtype=torch.float32)
        out, lse, dlogits, _ = _run_bi(
            logits, target, grad, ignore_index=-100, validate=False, want_lse=True
        )
        ref_logp, ref_lse, ref_grad = _ref_fp64(logits, target, grad_cpu=grad)
        _assert_contract(out, ref_logp, dtype=dtype, judgment="forward_accuracy", label="i64 logp")
        _assert_contract(lse, ref_lse, dtype=dtype, judgment="forward_accuracy", label="i64 lse")
        _assert_contract(
            dlogits, ref_grad, dtype=dtype, judgment="gradient_accuracy", label="i64 dlogits"
        )
        # Out-of-range non-ignore targets differentiate -lse (no one-hot hit),
        # so logp == -lse and column 0 gets no one-hot increment.
        for row in (1, 2, 3):
            assert torch.equal(out[row], -lse[row])
        # Truncating (1<<32) to int32 would hit target 0 and add a +grad spike
        # at column 0; the oracle contract check above would fail on that spike.
        op = _get_bi_op()
        with pytest.raises(ValueError, match="outside"):
            op(
                logits.to("npu"),
                torch.tensor([0, (1 << 32), 1 << 40, -3, vocab - 1, -100], device="npu"),
                validate=True,
            )

    def test_bindings_allow_keyword_arguments(self):
        from rl_engine import _C_npu

        logits = _cpu_logits((3,), 17, _BF16, seed=211).to("npu")
        target = torch.tensor([0, 16, -100], dtype=torch.long, device="npu")
        pos_logp, pos_lse = _C_npu.fused_logp_ascend_with_lse(logits, target)
        kw_logp, kw_lse = _C_npu.fused_logp_ascend_with_lse(logits=logits, target=target)
        _assert_bit_equal(pos_logp.cpu(), kw_logp.cpu(), "keyword fused logp")
        _assert_bit_equal(pos_lse.cpu(), kw_lse.cpu(), "keyword fused lse")

        lse = torch.zeros(3, dtype=torch.float32, device="npu")
        grad = torch.ones(3, dtype=torch.float32, device="npu")
        pos_out = _C_npu.logprob_backward_ascend(logits, target, lse, grad, -100)
        kw_out = _C_npu.logprob_backward_ascend(
            logits=logits, target=target, lse=lse, grad_out=grad, ignore_index=-100
        )
        _assert_bit_equal(pos_out.cpu(), kw_out.cpu(), "keyword backward defaults")
        out1 = torch.empty_like(logits)
        out2 = torch.empty_like(logits)
        ret1 = _C_npu.logprob_backward_ascend(logits, target, lse, grad, -100, True, out1)
        ret2 = _C_npu.logprob_backward_ascend(
            logits=logits,
            target=target,
            lse=lse,
            grad_out=grad,
            ignore_index=-100,
            require_target_range=True,
            out=out2,
        )
        assert ret1.data_ptr() == out1.data_ptr()
        assert ret2.data_ptr() == out2.data_ptr()
        _assert_bit_equal(out1.cpu(), out2.cpu(), "keyword backward explicit out")


@requires_ascend
class TestHigherOrderAutograd:
    @pytest.mark.parametrize("kind", ["bi", "fused"])
    def test_create_graph_double_backward(self, kind):
        vocab = 19
        rows = 4
        logits_cpu = _cpu_logits((rows,), vocab, _FP32, seed=221)
        dy_cpu = _cpu_rand((rows,), seed=222)
        probe_cpu = _cpu_rand((rows, vocab), seed=223)
        logits = logits_cpu.to("npu").requires_grad_(True)
        dy = dy_cpu.to("npu").requires_grad_(True)
        probe = probe_cpu.to("npu")
        if kind == "bi":
            op = _get_bi_op()
            target_cpu = torch.tensor([0, vocab - 1, -100, 5], dtype=torch.long)
            mask_cpu = torch.tensor([True, True, False, True], dtype=torch.bool)
            out = op(
                logits,
                target_cpu.to("npu"),
                validate=True,
                mask=mask_cpu.to("npu"),
            )
            ref_g, ref_d2_x, ref_d2_dy = _ref_higher_order(
                logits_cpu, target_cpu, dy_cpu, probe_cpu, mask_cpu=mask_cpu
            )
        else:
            op = _get_fused_op()
            target_cpu = torch.tensor([0, vocab - 1, vocab, -100], dtype=torch.long)
            out = op(logits, target_cpu.to("npu"))
            ref_g, ref_d2_x, ref_d2_dy = _ref_higher_order(
                logits_cpu, target_cpu, dy_cpu, probe_cpu, require_range=True
            )
        (grad,) = torch.autograd.grad(out, logits, grad_outputs=dy, create_graph=True)
        assert grad.requires_grad
        assert op.last_run["backward_kernel"] == "torch_autograd_recompute"
        torch.testing.assert_close(grad.detach().cpu(), ref_g, atol=1e-4, rtol=1e-3)
        d2_x, d2_dy = torch.autograd.grad((grad * probe).sum(), (logits, dy))
        torch.testing.assert_close(d2_x.detach().cpu(), ref_d2_x, atol=1e-4, rtol=1e-3)
        torch.testing.assert_close(d2_dy.detach().cpu(), ref_d2_dy, atol=1e-4, rtol=1e-3)

    def test_backward_chunked_differentiable(self):
        vocab = 17
        rows = 5
        logits_cpu = _cpu_logits((rows,), vocab, _FP32, seed=231)
        target_cpu = torch.tensor([0, vocab - 1, -100, 4, 7], dtype=torch.long)
        dy_cpu = _cpu_rand((rows,), seed=232)
        probe_cpu = _cpu_rand((rows, vocab), seed=233)
        logits = logits_cpu.to("npu").requires_grad_(True)
        dy = dy_cpu.to("npu").requires_grad_(True)
        probe = probe_cpu.to("npu")
        op = _get_bi_op()
        grad = op.backward_chunked(
            logits,
            target_cpu.to("npu"),
            dy,
            validate=True,
            chunk_rows=2,
        )
        assert grad.requires_grad
        assert op.last_run["backward_kernel"] == "torch_autograd_recompute"
        ref_g, ref_d2_x, ref_d2_dy = _ref_higher_order(logits_cpu, target_cpu, dy_cpu, probe_cpu)
        torch.testing.assert_close(grad.detach().cpu(), ref_g, atol=1e-4, rtol=1e-3)
        d2_x, d2_dy = torch.autograd.grad((grad * probe).sum(), (logits, dy))
        torch.testing.assert_close(d2_x.detach().cpu(), ref_d2_x, atol=1e-4, rtol=1e-3)
        torch.testing.assert_close(d2_dy.detach().cpu(), ref_d2_dy, atol=1e-4, rtol=1e-3)
        # Explicit detached saved LSE takes the same differentiable path.
        lse = op.forward_with_lse(logits.detach(), target_cpu.to("npu"), validate=True)[1]
        grad_lse = op.backward_chunked(
            logits,
            target_cpu.to("npu"),
            dy,
            lse=lse.detach(),
            validate=True,
            chunk_rows=2,
        )
        _assert_bit_equal(grad_lse.detach().cpu(), grad.detach().cpu(), "lse diff grad")

    def test_backward_chunked_fallback_explicit_lse(self):
        vocab = 11
        rows = 3
        logits = _cpu_logits((rows,), vocab, _FP32, seed=241)
        target = torch.tensor([0, vocab - 1, -100], dtype=torch.long)
        grad = _cpu_rand((rows,), seed=242)
        lse = torch.tensor([1.5, -0.25, 0.75], dtype=torch.float32)
        op = _get_bi_op()
        got = op.backward_chunked(logits, target, grad, lse=lse, validate=True)
        valid = target != -100
        probs = torch.exp(logits - lse.unsqueeze(1))
        onehot = torch.zeros_like(probs)
        onehot[0, 0] = 1.0
        onehot[1, vocab - 1] = 1.0
        expected = torch.where(
            valid.unsqueeze(1), grad.unsqueeze(1) * (onehot - probs), torch.zeros_like(probs)
        )
        torch.testing.assert_close(got, expected, atol=1e-6, rtol=1e-6)
        assert op.last_run["backward_kernel"] == "native_fallback"
        got_shifted = op.backward_chunked(logits, target, grad, lse=lse + 1.0, validate=True)
        assert not torch.equal(got, got_shifted)
        op.backward_chunked(logits, target, grad, validate=True)
        assert op.last_run["backward_kernel"] == "native_fallback"
        with pytest.raises(ValueError, match="lse shape"):
            op.backward_chunked(logits, target, grad, lse=torch.zeros(rows + 1), validate=True)

    def test_provenance_records_forward_with_lse_and_fallbacks(self):
        vocab = 13
        rows = 3
        logits_cpu = _cpu_logits((rows,), vocab, _BF16, seed=251)
        target_cpu = torch.tensor([0, vocab - 1, -100], dtype=torch.long)
        op = _get_bi_op()
        logits_npu = logits_cpu.to("npu").requires_grad_(True)
        op(logits_npu, target_cpu.to("npu")).sum().backward()
        assert op.last_run["forward_kernel"] == "batch_invariant_logp_ascend"
        assert op.last_run["backward_kernel"] == "logprob_backward_ascend"

        op.forward_with_lse(logits_cpu.to("npu"), target_cpu.to("npu"), chunk_rows=2)
        assert op.last_run["forward_kernel"] == "batch_invariant_logp_ascend"
        assert op.last_run["forward_chunks"] == 2
        assert op.last_run["forward_dtype"] == str(_BF16)
        assert "backward_kernel" not in op.last_run

        op.forward_with_lse(logits_cpu, target_cpu)
        assert op.last_run["forward_kernel"] == "native_fallback"
        assert op.last_run["forward_rows"] == rows

        op.backward_chunked(logits_cpu, target_cpu, torch.ones(rows))
        assert op.last_run["backward_kernel"] == "native_fallback"
        assert op.last_run["backward_rows"] == rows
        assert "forward_kernel" not in op.last_run

        fused = _get_fused_op()
        fused_logits = logits_cpu.to("npu").requires_grad_(True)
        fused(fused_logits, target_cpu.to("npu")).sum().backward()
        assert fused.last_run["backward_kernel"] == "logprob_backward_ascend"
        fused(logits_cpu, torch.tensor([0, vocab - 1, 5], dtype=torch.long))
        assert fused.last_run["forward_kernel"] == "native_fallback"
        assert "backward_kernel" not in fused.last_run


@requires_ascend
class TestValidation:
    def test_shape_and_mask_errors_are_explicit(self):
        logits = _cpu_logits((2, 3), 17, _BF16, seed=1)
        target = torch.randint(0, 17, (2, 3), generator=torch.Generator().manual_seed(904))
        op = _get_bi_op()
        with pytest.raises(ValueError, match="at least 2-D"):
            op(torch.randn(17, dtype=_BF16), torch.zeros(17, dtype=torch.long))
        with pytest.raises(ValueError, match="must match"):
            op(logits.to("npu"), torch.zeros(2, 4, dtype=torch.long, device="npu"))
        bad_masks = (
            torch.ones(3, dtype=torch.bool, device="npu"),
            torch.ones(6, dtype=torch.bool, device="npu"),
            torch.ones(2, 3, dtype=torch.int64, device="npu"),
            torch.ones(2, 3, dtype=torch.float32, device="npu"),
        )
        for bad_mask in bad_masks:
            with pytest.raises(ValueError):
                op(logits.to("npu"), target.to("npu"), mask=bad_mask)
        for chunk_rows in (0, -1, True, 1.5):
            with pytest.raises(ValueError, match="chunk_rows"):
                op(logits.to("npu"), target.to("npu"), chunk_rows=chunk_rows)

        # Explicit CPU mask device mismatch for NPU logits.
        with pytest.raises(ValueError, match="device"):
            op(
                logits.to("npu"),
                target.to("npu"),
                mask=torch.ones(2, 3, dtype=torch.bool),
            )

        # Value validation is explicit when validate=True.
        with pytest.raises(ValueError, match="outside"):
            op(
                logits.to("npu"),
                torch.tensor([[0, -1, 2], [3, 4, 5]], device="npu"),
                validate=True,
            )
        mask = torch.tensor([[True, False, True], [True, True, True]], device="npu")
        with pytest.raises(ValueError, match="outside"):
            op(
                logits.to("npu"),
                torch.tensor([[0, -1, 17], [3, 4, 5]], device="npu"),
                mask=mask,
                validate=True,
            )
        with pytest.raises(ValueError, match="ignore_index"):
            op(
                logits.to("npu"),
                torch.tensor([[0, -1, -100], [3, 4, 5]], device="npu"),
                mask=mask,
                validate=True,
            )
        # Inactive out-of-range targets are legal under explicit mask.
        out = op(
            logits.to("npu"),
            torch.tensor([[0, -1, 1], [3, 4, 5]], device="npu"),
            mask=torch.tensor([[True, False, True], [True, True, True]], device="npu"),
            validate=True,
        )
        assert out.shape == (2, 3)

        # backward_chunked rejects malformed upstream shape.
        # non-contiguous / device checks on the fused op too.
        fused = _get_fused_op()
        with pytest.raises(ValueError, match="must match"):
            fused(logits.to("npu"), torch.zeros(2, 2, dtype=torch.long, device="npu"))
        with pytest.raises(ValueError):
            fused(logits.to("npu"), target.to("npu"), mask=torch.ones(3, dtype=torch.bool))
        with pytest.raises(ValueError, match="chunk_rows"):
            fused(logits.to("npu"), target.to("npu"), chunk_rows=0)
        with pytest.raises(ValueError, match="grad_logp shape"):
            op.backward_chunked(logits.to("npu"), target.to("npu"), torch.ones(2, 4), chunk_rows=1)

    def test_zero_width_logits_rejected(self):
        from rl_engine import _C_npu

        target = torch.zeros(2, dtype=torch.long, device="npu")
        logits = torch.empty(2, 0, dtype=_BF16, device="npu")
        op = _get_bi_op()
        fused = _get_fused_op()
        for call in (
            lambda: op(logits, target),
            lambda: op.forward_with_lse(logits, target),
            lambda: op.backward_chunked(logits, target, torch.ones(2, device="npu")),
            lambda: fused(logits, target),
        ):
            with pytest.raises(ValueError, match="vocab size must be positive"):
                call()
        with pytest.raises(RuntimeError, match="vocab size must be positive"):
            _C_npu.batch_invariant_logp_ascend(logits, target, -100)
        lse = torch.zeros(2, dtype=torch.float32, device="npu")
        grad = torch.ones(2, dtype=torch.float32, device="npu")
        with pytest.raises(RuntimeError, match="vocab size must be positive"):
            _C_npu.logprob_backward_ascend(logits, target, lse, grad, -100)
        # Zero rows with positive vocab remains legal.
        empty = torch.empty(0, 17, dtype=_BF16, device="npu")
        empty_target = torch.empty(0, dtype=torch.long, device="npu")
        out = op(empty, empty_target)
        assert out.shape == (0,)
        with pytest.raises(ValueError, match="vocab size must be positive"):
            op(torch.empty(0, 0, dtype=_BF16, device="npu"), empty_target)


# ---------------------------------------------------------------------------
# Determinism / invariance / full-vs-chunked
# ---------------------------------------------------------------------------


@requires_ascend
class TestDeterminismAndChunkInvariance:
    def test_repeated_runs_bitwise(self):
        logits = _cpu_logits((7,), 257, _BF16, seed=121)
        target = torch.tensor([0, 3, -100, 256, 5, -100, 17], dtype=torch.long)
        mask = torch.tensor([True, True, False, True, True, False, True], dtype=torch.bool)
        grad = _cpu_rand((7,), seed=122)
        ref_out = None
        ref_lse = None
        ref_grad = None
        for run in range(10):
            out, lse, dlogits, _ = _run_bi(
                logits, target, grad, mask_cpu=mask, validate=True, want_lse=True
            )
            if ref_out is None:
                ref_out, ref_lse, ref_grad = out, lse, dlogits
            else:
                _assert_bit_equal(out, ref_out, f"bi logp repeat {run}")
                _assert_bit_equal(lse, ref_lse, f"bi lse repeat {run}")
                _assert_bit_equal(dlogits, ref_grad, f"bi dlogits repeat {run}")
        fused_out0, fused_grad0, _ = _run_fused(logits, target, grad, mask_cpu=mask)
        for run in range(10):
            out, dlogits, _ = _run_fused(logits, target, grad, mask_cpu=mask)
            _assert_bit_equal(out, fused_out0, f"fused logp repeat {run}")
            _assert_bit_equal(dlogits, fused_grad0, f"fused dlogits repeat {run}")

    def test_batch_composition_position_and_block_striding(self):
        vocab = 257
        base_logits = _cpu_logits((6,), vocab, _BF16, seed=131)
        base_target = torch.tensor([0, 5, -100, vocab - 1, 17, 9], dtype=torch.long)
        base_mask = torch.tensor([True, True, False, True, True, True], dtype=torch.bool)
        base_grad = _cpu_rand((6,), seed=132)
        ref_out, ref_lse, ref_grad, _ = _run_bi(
            base_logits, base_target, base_grad, mask_cpu=base_mask, validate=True, want_lse=True
        )

        # Reorder and pad with unrelated rows; restore logical token order.
        order = [4, 2, 0, 5, 1, 3]
        inverse_order = [0] * 6
        for position, index in enumerate(order):
            inverse_order[index] = position
        for pad_left, pad_right in ((0, 0), (0, 7), (9, 0), (3, 4)):
            other_logits = _cpu_logits((pad_left + pad_right,), vocab, _BF16, seed=133)
            other_target = torch.randint(
                0, vocab, (pad_left + pad_right,), generator=torch.Generator().manual_seed(1052)
            )
            other_mask = torch.ones(pad_left + pad_right, dtype=torch.bool)
            other_grad = _cpu_rand((pad_left + pad_right,), seed=134)
            logits = torch.cat(
                [other_logits[:pad_left], base_logits[order], other_logits[pad_left:]]
            )
            target = torch.cat(
                [other_target[:pad_left], base_target[order], other_target[pad_left:]]
            )
            mask = torch.cat([other_mask[:pad_left], base_mask[order], other_mask[pad_left:]])
            grad = torch.cat([other_grad[:pad_left], base_grad[order], other_grad[pad_left:]])
            out, lse, dlogits, op = _run_bi(
                logits, target, grad, mask_cpu=mask, validate=True, want_lse=True
            )
            assert int((~base_mask).sum().item()) == 1
            restored_logp = out[pad_left : pad_left + 6][inverse_order]
            restored_lse = lse[pad_left : pad_left + 6][inverse_order]
            restored_grad = dlogits[pad_left : pad_left + 6][inverse_order]
            _assert_bit_equal(restored_logp, ref_out, f"pad {pad_left}/{pad_right} logp")
            _assert_bit_equal(restored_lse, ref_lse, f"pad {pad_left}/{pad_right} lse")
            _assert_bit_equal(restored_grad, ref_grad, f"pad {pad_left}/{pad_right} grad")
            assert op.last_run["forward_chunks"] == 1

        # 300 rows > MAX_BLOCKS=128 exercises strided block assignment.
        big_logits = _cpu_logits((300,), vocab, _BF16, seed=135)
        big_logits[137] = base_logits[0]
        big_target = torch.randint(0, vocab, (300,), generator=torch.Generator().manual_seed(1078))
        big_target[137] = base_target[0]
        big_grad = _cpu_rand((300,), seed=136)
        big_grad[137] = base_grad[0]
        big_mask = torch.ones(300, dtype=torch.bool)
        out_big, _, dlogits_big, op_big = _run_bi(
            big_logits, big_target, big_grad, mask_cpu=big_mask, validate=True, want_lse=True
        )
        assert op_big.last_run["forward_rows"] == 300
        _assert_bit_equal(out_big[137], ref_out[0], "strided singleton logp")
        _assert_bit_equal(dlogits_big[137], ref_grad[0], "strided singleton grad")

    def test_full_vs_chunked_forward_backward_bitwise(self):
        for dtype in (_BF16, _FP32):
            vocab = 257
            rows = 33
            logits = _cpu_logits((rows,), vocab, dtype, seed=151)
            target = torch.randint(0, vocab, (rows,), generator=torch.Generator().manual_seed(1095))
            target[3] = -100
            target[10] = vocab - 1
            mask = torch.ones(rows, dtype=torch.bool)
            mask[3] = False
            mask[5] = False
            mask[17] = False
            grad = _cpu_rand((rows,), seed=152)
            full_out, full_lse, full_grad, full_op = _run_bi(
                logits, target, grad, mask_cpu=mask, validate=True, want_lse=True
            )
            assert full_op.last_run["forward_chunks"] == 1
            assert full_op.last_run["backward_chunks"] == 1
            assert full_op.last_run["forward_kernel"] == "batch_invariant_logp_ascend"
            assert full_op.last_run["backward_kernel"] == "logprob_backward_ascend"
            for chunk_rows in (1, 2, 7, 16, 32, 33, 64):
                out, lse, dlogits, op = _run_bi(
                    logits,
                    target,
                    grad,
                    mask_cpu=mask,
                    validate=True,
                    want_lse=True,
                    chunk_rows=chunk_rows,
                )
                expected_chunks = max(1, (rows + chunk_rows - 1) // chunk_rows)
                assert op.last_run["forward_chunks"] == expected_chunks
                assert op.last_run["backward_chunks"] == expected_chunks
                _assert_bit_equal(out, full_out, f"chunk {chunk_rows} dtype {dtype} logp")
                _assert_bit_equal(lse, full_lse, f"chunk {chunk_rows} dtype {dtype} lse")
                _assert_bit_equal(dlogits, full_grad, f"chunk {chunk_rows} dtype {dtype} grad")

            # Direct backward_chunked with explicit and omitted lse is bitwise equal.
            logits_npu = logits.to("npu")
            target_npu = target.to("npu")
            mask_npu = mask.to("npu")
            grad_npu = grad.to("npu")
            direct_full = full_op.backward_chunked(
                logits_npu,
                target_npu,
                grad_npu,
                lse=full_lse.to("npu"),
                mask=mask_npu,
                validate=True,
                chunk_rows=None,
            )
            _assert_bit_equal(direct_full.cpu(), full_grad, "direct full backward")
            for chunk_rows in (1, 7, 16):
                direct_chunk = full_op.backward_chunked(
                    logits_npu,
                    target_npu,
                    grad_npu,
                    lse=full_lse.to("npu"),
                    mask=mask_npu,
                    validate=True,
                    chunk_rows=chunk_rows,
                )
                _assert_bit_equal(
                    direct_chunk.cpu(), full_grad, f"direct chunk {chunk_rows} backward"
                )
                direct_no_lse = full_op.backward_chunked(
                    logits_npu,
                    target_npu,
                    grad_npu,
                    mask=mask_npu,
                    validate=True,
                    chunk_rows=chunk_rows,
                )
                _assert_bit_equal(
                    direct_no_lse.cpu(), full_grad, f"direct chunk {chunk_rows} no-lse"
                )

            # Fused op chunked forward/backward is also bitwise identical.
            fused_full_out, fused_full_grad, fused_op = _run_fused(
                logits, target, grad, mask_cpu=mask
            )
            assert fused_op.last_run["forward_chunks"] == 1
            assert fused_op.last_run["backward_chunks"] == 1
            for chunk_rows in (1, 4, 16, 33):
                f_out, f_grad, op = _run_fused(
                    logits, target, grad, mask_cpu=mask, chunk_rows=chunk_rows
                )
                _assert_bit_equal(f_out, fused_full_out, f"fused chunk {chunk_rows} logp")
                _assert_bit_equal(f_grad, fused_full_grad, f"fused chunk {chunk_rows} grad")
                assert op.last_run["forward_chunks"] == max(
                    1, (rows + chunk_rows - 1) // chunk_rows
                )

    def test_new_fused_backward_vs_legacy_full_workspace(self):
        vocab = 257
        rows = 7
        for dtype in (_BF16, _FP32):
            logits = _cpu_logits((rows,), vocab, dtype, seed=161)
            target = torch.tensor([0, 3, -100, 12, 5, 9, 17], dtype=torch.long)
            grad = _cpu_rand((rows,), seed=162)
            out, lse, new_grad, _ = _run_bi(
                logits, target, grad, ignore_index=-100, validate=True, want_lse=True
            )
            from rl_engine.backends.ascend.logprob.batch_invariant_logp import (
                _batch_invariant_logp_backward,
            )

            legacy = _batch_invariant_logp_backward(
                logits,
                target,
                lse,
                grad,
                -100,
            )
            metrics = _assert_contract(
                new_grad,
                legacy.to(torch.float64),
                dtype=dtype,
                judgment="gradient_accuracy",
                label=f"new-vs-legacy {dtype}",
            )
            # Record exact raw bits: the ignored row must be exact +0.0 in the
            # new kernel (legacy -exp * +0 yields -0.0, a sign-bit-only diff);
            # active rows match bitwise in BF16 and may differ by FP32 ULPs.
            bit_result = _bit_diff(new_grad, legacy)
            assert metrics["failing"] == 0
            assert bit_result["total"] == rows * vocab
            ignored = target == -100
            active_rows = ~ignored
            active_diff = _bit_diff(new_grad[active_rows], legacy[active_rows])
            ignored_diff = _bit_diff(new_grad[ignored], legacy[ignored])
            assert bit_result["bit_mismatch_count"] == (
                active_diff["bit_mismatch_count"] + ignored_diff["bit_mismatch_count"]
            )
            assert ignored_diff["max_abs"] == 0.0
            assert bool((_raw_bits(new_grad[ignored]) == 0).all())
            assert bool((legacy[ignored] == 0).all())
            if dtype is _BF16:
                assert active_diff["bit_mismatch_count"] == 0
            else:
                assert active_diff["max_abs"] <= 1e-6

    def test_mask_valid_count_and_inactive_row_isolation(self):
        vocab = 101
        rows = 9
        logits = _cpu_logits((rows,), vocab, _BF16, seed=171)
        target = torch.tensor([0, 5, 7, 99, 2, 100, 11, 13, 15], dtype=torch.long)
        mask = torch.tensor(
            [True, True, False, False, True, False, True, False, True], dtype=torch.bool
        )
        grad = _cpu_rand((rows,), seed=172)
        out, lse, dlogits, _ = _run_bi(
            logits, target, grad, mask_cpu=mask, validate=True, want_lse=True
        )
        active = mask
        assert int(active.sum().item()) == 5
        ref_logp, ref_lse, ref_grad = _ref_fp64(logits, target, mask_cpu=mask, grad_cpu=grad)
        _assert_contract(
            out, ref_logp, dtype=_BF16, judgment="forward_accuracy", label="count logp"
        )
        _assert_contract(lse, ref_lse, dtype=_BF16, judgment="forward_accuracy", label="count lse")
        _assert_contract(
            dlogits, ref_grad, dtype=_BF16, judgment="gradient_accuracy", label="count grad"
        )
        # Active rows unaffected by masking/unmasking other rows.
        single = torch.tensor([True, False, False, False, False, False, False, False, False])
        out_s, lse_s, dlogits_s, _ = _run_bi(
            logits, target, grad, mask_cpu=single, validate=True, want_lse=True
        )
        _assert_bit_equal(out_s[0], out[0], "mask isolation logp")
        _assert_bit_equal(lse_s[0], lse[0], "mask isolation lse")
        _assert_bit_equal(dlogits_s[0], dlogits[0], "mask isolation grad")
        assert torch.equal(out_s[1:], torch.zeros(rows - 1))
        assert torch.equal(dlogits_s[1:], torch.zeros_like(dlogits_s[1:]))

    def test_provenance_records_actual_kernel_path(self, monkeypatch):
        import rl_engine.backends.ascend.logprob.batch_invariant_logp as bi_mod

        calls = []
        original = bi_mod._C_npu

        class Proxy:
            def __getattr__(self, name):
                return getattr(original, name)

            def logprob_backward_ascend(self, *args, **kwargs):
                out_arg = args[6] if len(args) > 6 else kwargs.get("out")
                calls.append(
                    {
                        "rows": int(args[0].size(0)),
                        "out_provided": out_arg is not None,
                        "require_target_range": bool(args[5]),
                    }
                )
                return original.logprob_backward_ascend(*args, **kwargs)

        monkeypatch.setattr(bi_mod, "_C_npu", Proxy())
        logits = _cpu_logits((15,), 33, _BF16, seed=181)
        target = torch.randint(0, 33, (15,), generator=torch.Generator().manual_seed(1288))
        grad = _cpu_rand((15,), seed=182)
        _, _, _, op = _run_bi(logits, target, grad, chunk_rows=7, want_lse=True)
        assert op.last_run["backward_kernel"] == "logprob_backward_ascend"
        assert op.last_run["backward_chunks"] == 3
        assert len(calls) == 3
        assert [c["rows"] for c in calls] == [7, 7, 1]
        assert all(c["out_provided"] for c in calls)
        assert all(c["require_target_range"] is False for c in calls)


@requires_ascend
class TestRealVocab248320:
    def test_real_vocab_accuracy_and_chunked_bits(self):
        vocab = 248320
        for dtype in (_BF16, _FP32):
            logits = _cpu_logits((7,), vocab, dtype, seed=191)
            target = torch.tensor([0, vocab - 1, 17, -100, 12345, 248000, 7], dtype=torch.long)
            grad = torch.tensor([0.5, -1.0, 1.5, 0.0, -0.25, 2.0, 0.75], dtype=torch.float32)
            out, lse, dlogits, _ = _run_bi(logits, target, grad, validate=True, want_lse=True)
            ref_logp, ref_lse, ref_grad = _ref_fp64(logits, target, grad_cpu=grad)
            _assert_contract(
                out, ref_logp, dtype=dtype, judgment="forward_accuracy", label="real logp"
            )
            _assert_contract(
                lse, ref_lse, dtype=dtype, judgment="forward_accuracy", label="real lse"
            )
            _assert_contract(
                dlogits, ref_grad, dtype=dtype, judgment="gradient_accuracy", label="real grad"
            )
            # One chunked configuration compared raw-bit for output, LSE, dLogits.
            out_c, lse_c, grad_c, _ = _run_bi(
                logits, target, grad, validate=True, want_lse=True, chunk_rows=3
            )
            _assert_bit_equal(out_c, out, "real chunk logp")
            _assert_bit_equal(lse_c, lse, "real chunk lse")
            _assert_bit_equal(grad_c, dlogits, "real chunk grad")

    def test_real_vocab_t1_t7_fused_logp(self):
        vocab = 248320
        logits = _cpu_logits((7,), vocab, _BF16, seed=203)
        target = torch.tensor([0, vocab - 1, 17, -100, vocab + 3, 12345, 7], dtype=torch.long)
        grad = _cpu_rand((7,), seed=204)
        out, dlogits, _ = _run_fused(logits, target, grad)
        ref_logp, _, ref_grad = _ref_fp64(logits, target, require_range=True, grad_cpu=grad)
        _assert_contract(
            out, ref_logp, dtype=_BF16, judgment="forward_accuracy", label="real fused logp"
        )
        _assert_contract(
            dlogits, ref_grad, dtype=_BF16, judgment="gradient_accuracy", label="real fused grad"
        )
        assert float(out[3].item()) == 0.0 and float(out[4].item()) == 0.0
        assert torch.equal(dlogits[3], torch.zeros(vocab, dtype=_BF16))
        assert torch.equal(dlogits[4], torch.zeros(vocab, dtype=_BF16))

        # T=1 real vocab single-row case.
        one_logits = logits[:1]
        one_target = torch.tensor([vocab - 1], dtype=torch.long)
        one_grad = grad[:1]
        out1, dlogits1, _ = _run_fused(one_logits, one_target, one_grad)
        ref_l1, _, ref_g1 = _ref_fp64(one_logits, one_target, require_range=True, grad_cpu=one_grad)
        _assert_contract(out1, ref_l1, dtype=_BF16, judgment="forward_accuracy", label="real T1")
        _assert_contract(
            dlogits1, ref_g1, dtype=_BF16, judgment="gradient_accuracy", label="real T1 grad"
        )


@requires_ascend
@pytest.mark.parametrize("factory", [_get_bi_op, _get_fused_op])
@pytest.mark.parametrize("width", [2, 4097])
def test_large_common_offset(factory, width):
    op = factory()
    x = torch.tensor([1e8, -1e8, 0.0])[:, None].expand(-1, width).contiguous()
    target = torch.tensor([0, width - 1, 1])
    ref = x.double().requires_grad_()
    logp = ref.log_softmax(-1).gather(1, target[:, None]).flatten()
    (expected,) = torch.autograd.grad(logp.sum(), ref)
    for chunks in (None, 1):
        logits = x.to("npu").requires_grad_()
        y = op(logits, target.to("npu"), chunk_rows=chunks)
        (dx,) = torch.autograd.grad(y.sum(), logits)
        torch.testing.assert_close(y.cpu(), logp.float(), atol=1e-5, rtol=0)
        torch.testing.assert_close(dx.cpu(), expected.float(), atol=1e-6, rtol=0)
        assert dx.cpu().double().sum(-1).abs().max() < 1e-5
        if chunks is None:
            baseline = y.detach().cpu(), dx.cpu()
        else:
            _assert_bit_equal(y.detach().cpu(), baseline[0], "offset logp")
            _assert_bit_equal(dx.cpu(), baseline[1], "offset gradient")


@requires_ascend
def test_backward_disallows_overlapping_output():
    from rl_engine import _C_npu

    buf = torch.zeros(12288, device="npu")
    x = buf[:8192].view(1, -1)
    t = torch.zeros(1, device="npu", dtype=torch.long)
    lse = torch.zeros(1, device="npu")
    dy = torch.ones_like(lse)
    out = buf[4096:].view_as(x)
    for args in (
        (x, t, lse, dy),
        (x.clone(), t, out[0, :1], dy),
        (x.clone(), t, lse, out[0, :1]),
        (x.clone(), out[0, :2].view(torch.long), lse, dy),
    ):
        with pytest.raises(RuntimeError, match="overlap"):
            _C_npu.logprob_backward_ascend(*args, -100, False, out)


@requires_ascend
@pytest.mark.parametrize("device,dtype", [("cpu", _FP32), ("npu", torch.float16), ("npu", _FP32)])
def test_direct_backward_grad_modes(device, dtype):
    op = _get_bi_op()
    x = torch.zeros(1, 2, device=device, dtype=dtype)
    t = torch.zeros(1, device=device, dtype=torch.long)
    dy = torch.ones(1, device=device)
    saved = torch.zeros_like(dy)
    with torch.no_grad():
        dx = op.backward_chunked(x, t, dy)
        torch.testing.assert_close(dx.cpu().float(), torch.tensor([[0.5, -0.5]]))
        overridden = op.backward_chunked(x, t, dy, lse=saved)
        torch.testing.assert_close(overridden.cpu().float(), torch.tensor([[0.0, -1.0]]))
    for gx, gy in ((True, False), (False, True), (True, True)):
        x.requires_grad_(gx)
        dy.requires_grad_(gy)
        dx = op.backward_chunked(x, t, dy, lse=saved)
        torch.testing.assert_close(dx.detach().cpu(), overridden.cpu())
        inputs = [v for v in (x, dy) if v.requires_grad]
        grads = torch.autograd.grad(dx[0, 1], inputs)
        if gx:
            torch.testing.assert_close(grads[0].cpu().float(), torch.tensor([[0.5, -0.5]]))
        if gy:
            torch.testing.assert_close(grads[-1].cpu(), torch.tensor([-1.0]))


@requires_ascend
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_centered_normalizer_and_explicit_override(dtype):
    from rl_engine import _C_npu

    base = torch.tensor([[0.0, 0.5, -1.0], [-1.0, 0.0, 0.5]])
    x = (base + torch.tensor([[64.0], [-64.0]])).to(dtype)
    t = torch.tensor([1, 2], device="npu")
    dy = torch.ones(2, device="npu")
    logits = x.to("npu")
    y, lse = _C_npu.fused_logp_ascend_with_lse(logits, t)
    ref = x.double().log_softmax(-1)
    torch.testing.assert_close(y.cpu(), ref.max(-1).values.float(), atol=1e-5, rtol=0)
    hit = torch.tensor([[0, 1, 0], [0, 0, 1]])
    for shift in (0.0, 1.0):
        saved = lse + shift
        dx = _C_npu.logprob_backward_ascend(logits, t, saved, dy, -100)
        prob = ref.exp() if not shift else (x.double() - saved.cpu().double()[:, None]).exp()
        torch.testing.assert_close(dx.cpu(), (hit - prob).to(dtype))


@requires_ascend
@pytest.mark.parametrize("offset", [0.0, 1e8])
def test_direct_backward_live_lse(offset):
    x = torch.full((1, 2), offset, device="npu", requires_grad=True)
    t = torch.zeros(1, device="npu", dtype=torch.long)
    dy = torch.ones(1, device="npu")
    saved = torch.tensor([offset], device="npu", requires_grad=True)
    dx = _get_bi_op().backward_chunked(x, t, dy, lse=saved)
    p = 0.5 if offset else 1.0
    torch.testing.assert_close(dx.cpu(), torch.tensor([[1 - p, -p]]))
    gx, glse = torch.autograd.grad(dx[0, 1], (x, saved))
    torch.testing.assert_close(gx.cpu(), torch.tensor([[0.0, -p]]))
    torch.testing.assert_close(glse.cpu(), torch.tensor([p]))


@requires_ascend
@pytest.mark.parametrize("device", ["cpu", "npu"])
@pytest.mark.parametrize("masked", [False, True])
def test_fused_fallback_target_device_and_range(device, masked):
    op = _get_fused_op()
    targets = torch.tensor([[1, -100, 3, 2]])
    mask = torch.tensor([[True, True, True, False]], device=device) if masked else None
    x = torch.zeros(1, 4, 3, dtype=torch.float64, device=device)
    x[:, 1:3] = float("nan")
    x.requires_grad_()
    # torch_npu may downcast a float64 conversion to float32.
    converted = torch.ones(1, device=device).to(x.dtype).dtype
    for call, dtype in [(op.apply, converted), (op.apply_fp32, torch.float32)]:
        y = call(x, targets, mask=mask)
        assert y.dtype == dtype
        assert op.last_run["forward_kernel"] == "native_fallback"
        dx = torch.autograd.grad(y.float().sum(), x)[0]
        valid = torch.tensor([[True, False, False, not masked]])
        expected = torch.where(valid, -torch.tensor(3.0).log(), 0.0)
        torch.testing.assert_close(y.cpu().float(), expected)
        ref = torch.zeros(1, 4, 3)
        ref[0, 0] = torch.tensor([-1, 2, -1]) / 3
        if not masked:
            ref[0, 3] = torch.tensor([-1, -1, 2]) / 3
        torch.testing.assert_close(dx.cpu().float(), ref)


@requires_ascend
@pytest.mark.parametrize("chunk", [None, 2])
def test_fused_inference_skips_lse(monkeypatch, chunk):
    from rl_engine import _C_npu

    op = _get_fused_op()
    x = _cpu_logits((2, 3), 17, _FP32, seed=761).to("npu").requires_grad_()
    t = torch.tensor([[0, 16, -100], [1, 17, 3]])
    mask = torch.tensor([[True, False, True], [True, True, True]], device="npu")
    expected = op(x, t, mask=mask, chunk_rows=chunk).detach().cpu()
    assert op.last_run["forward_kernel"] == "fused_logp_ascend_with_lse"

    def unexpected(*args):
        pytest.fail("inference must not request LSE")

    monkeypatch.setattr(_C_npu, "fused_logp_ascend_with_lse", unexpected)
    with torch.no_grad():
        a = op(x, t, mask=mask, chunk_rows=chunk)
    b = op(x.detach(), t, mask=mask, chunk_rows=chunk)
    for y in (a, b):
        assert not y.requires_grad
        _assert_bit_equal(y.cpu(), expected, "fused inference")
    assert op.last_run["forward_kernel"] == "fused_logp_ascend"
    assert op.last_run["forward_chunks"] == (3 if chunk else 1)
    assert "backward_kernel" not in op.last_run


@requires_ascend
@pytest.mark.parametrize("factory", [_get_bi_op, _get_fused_op])
def test_independent_call_records(factory):
    from concurrent.futures import ThreadPoolExecutor

    op = factory()
    x = torch.zeros(3, 5, device="npu", requires_grad=True)
    t = torch.arange(3, device="npu")
    a = op(x, t, chunk_rows=2)
    first = op.last_run
    b = op(x[:1], t[:1])
    second = op.last_run
    torch.autograd.grad(a.sum(), x)
    assert first["backward_chunks"] == 2
    assert op.last_run is second and "backward_kernel" not in second
    torch.autograd.grad(b.sum(), x)
    assert second["backward_rows"] == 1
    assert first["backward_rows"] == 3

    def worker():
        op(torch.zeros(2, 3), torch.zeros(2, dtype=torch.long))
        return op.last_run

    with ThreadPoolExecutor(max_workers=1) as executor:
        assert executor.submit(worker).result()["forward_rows"] == 2
    assert op.last_run is second


def _cpu_fallback(kind):
    # Exercise the actual fallback without requiring a compiled NPU module.
    from rl_engine.backends.ascend.logprob.batch_invariant_logp import (
        BatchInvariantLogpAscendOp,
        _LogpRunTracking,
    )
    from rl_engine.backends.ascend.logprob.logp import FusedLogpAscendOp

    cls = BatchInvariantLogpAscendOp if kind == "bi" else FusedLogpAscendOp
    op = object.__new__(cls)
    _LogpRunTracking.__init__(op)
    return op


@pytest.mark.parametrize("kind", ["bi", "fused"])
@pytest.mark.parametrize("dtype", [torch.bool, torch.float32, torch.complex64])
def test_reject_non_integer_before_mask_or_cast(kind, dtype):
    op = _cpu_fallback(kind)
    x = torch.ones(2, 3)
    labels = torch.zeros(2, dtype=dtype)
    mask = torch.zeros(2, dtype=torch.bool)
    with pytest.raises(TypeError, match="integer dtype"):
        op(x, labels, mask=mask)
    if kind == "bi":
        with pytest.raises(TypeError, match="integer dtype"):
            op.forward_with_lse(x, labels)
        with pytest.raises(TypeError, match="integer dtype"):
            op.backward_chunked(x, labels, torch.ones(2))


@pytest.mark.parametrize("kind", ["bi", "fused"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("all_ignored", [False, True])
def test_fallback_nonfinite_isolation_and_diagnostic_lse(kind, dtype, all_ignored):
    op = _cpu_fallback(kind)
    x = _cpu_logits((5,), 17, dtype, seed=563)
    x[1, 0], x[2], x[3, 0] = torch.nan, -torch.inf, torch.inf
    x.requires_grad_()
    ids = torch.tensor([0, -100, 3, 4, 16], dtype=torch.int32)
    mask = torch.tensor([not all_ignored, True, False, False, False])
    dy = torch.tensor([0.5, torch.nan, torch.inf, -torch.inf, torch.nan])
    expected = torch.zeros_like(x)
    if not all_ignored:
        row = x.detach()[0].double().requires_grad_()
        expected[0] = torch.autograd.grad(row.log_softmax(0)[0] * 0.5, row)[0].to(dtype)
    results = []
    for chunk in (None, 1, 2, 7):
        y = op(x, ids, mask=mask, chunk_rows=chunk)
        assert op.last_run["forward_kernel"] == "native_fallback"
        dx = torch.autograd.grad(y, x, dy)[0]
        assert torch.isfinite(y).all() and torch.isfinite(dx).all()
        assert not y[0 if all_ignored else 1 :].count_nonzero()
        assert not dx[0 if all_ignored else 1 :].count_nonzero()
        atol, rtol = _tol(dtype, "gradient_accuracy")
        torch.testing.assert_close(dx, expected, atol=atol, rtol=rtol)
        if kind == "bi":
            logp, lse = op.forward_with_lse(x, ids, mask=mask, chunk_rows=chunk)
            _assert_bit_equal(y, logp, "native selected logp")
            torch.testing.assert_close(lse, torch.logsumexp(x.float(), -1), equal_nan=True)
            _assert_bit_equal(dx, torch.autograd.grad(logp, x, dy, retain_graph=True)[0], "VJP")
            # A finite, inactive row still owns a differentiable vocab-domain LSE.
            dlse = torch.autograd.grad(lse[4], x)[0]
            torch.testing.assert_close(
                dlse[4], x[4].float().softmax(0).to(dtype), atol=atol, rtol=rtol
            )
            assert not dlse[:4].count_nonzero()
            direct = op.backward_chunked(x, ids, dy, mask=mask, lse=lse.detach(), chunk_rows=chunk)
            torch.testing.assert_close(direct, expected, atol=atol, rtol=rtol)
        if results:
            _assert_bit_equal(results[0], y, "fallback chunk logp")
            _assert_bit_equal(results[1], dx, "fallback chunk dLogits")
        else:
            results.extend([y, dx])


def test_fallback_centering_and_interleaved_backward():
    op = _cpu_fallback("bi")
    x = torch.full((3, 2), 1e8, requires_grad=True)
    ids = torch.tensor([0, 1, -100])
    first, lse = op.forward_with_lse(x, ids, chunk_rows=2)
    second = op(x[:1], ids[:1])
    torch.testing.assert_close(first[:2], -torch.full((2,), 2.0).log())
    torch.testing.assert_close(lse, torch.full_like(lse, 1e8))
    first.sum().backward()
    second.sum().backward()
    torch.testing.assert_close(x.grad, torch.tensor([[1.0, -1.0], [-0.5, 0.5], [0.0, 0.0]]))
    empty = x.detach()[:0].requires_grad_()
    op(empty, ids[:0], chunk_rows=1).sum().backward()
    assert empty.grad.shape == empty.shape


@requires_ascend
def test_noncurrent_device_and_cross_device_rejection():
    from rl_engine import _C_npu

    if torch.npu.device_count() < 2:
        pytest.skip("requires two visible NPUs")
    current = torch.npu.current_device()
    other = (current + 1) % torch.npu.device_count()
    device = torch.device("npu", other)
    x = torch.zeros(3, 4097, device=device)
    ids = torch.tensor([0, 4096, -100], device=device, dtype=torch.int32)
    dy = torch.ones(3, device=device)
    out = torch.empty_like(x)
    assert torch.npu.current_device() == current
    y, lse = _C_npu.batch_invariant_logp_ascend(x, ids, -100)
    fused, saved = _C_npu.fused_logp_ascend_with_lse(x, ids)
    _assert_bit_equal(y, fused, "non-current device forward")
    _assert_bit_equal(lse, saved, "non-current device LSE")
    _C_npu.logprob_backward_ascend(x, ids, lse, dy, -100, True, out)
    expected = torch.zeros_like(x.cpu())
    expected[:2].fill_(-1 / 4097)
    expected[0, 0] += 1
    expected[1, -1] += 1
    torch.testing.assert_close(out.cpu(), expected, atol=1e-5, rtol=0)
    assert torch.npu.current_device() == current
    local = torch.device("npu", current)
    for fn in (
        _C_npu.fused_logp_ascend,
        lambda a, b: _C_npu.batch_invariant_logp_ascend(a, b, -100),
    ):
        with pytest.raises(RuntimeError, match="same NPU"):
            fn(x, ids.to(local))
        with pytest.raises(RuntimeError, match="integer dtype"):
            fn(x, ids.float())
    for index in (1, 2, 3, 6):
        args = [x, ids, lse, dy, -100, True, out]
        args[index] = args[index].to(local)
        with pytest.raises(RuntimeError, match="same NPU"):
            _C_npu.logprob_backward_ascend(*args)
    assert torch.npu.current_device() == current


def test_chunked_fallback_real_vocab():
    x = _cpu_logits((7,), 151936, _FP32, seed=730).requires_grad_()
    ids = torch.tensor([0, 4095, 4096, -100, 151935, 42, 42])
    dy = _cpu_rand((7,), seed=731)
    ref_y, ref_lse, ref_dx = _ref_fp64(x.detach(), ids, grad_cpu=dy)
    y, lse = _cpu_fallback("bi").forward_with_lse(x, ids, chunk_rows=3)
    (dx,) = torch.autograd.grad(y, x, dy)
    for value, ref, label in [(y, ref_y, "logp"), (lse, ref_lse, "lse"), (dx, ref_dx, "dx")]:
        _assert_contract(
            value,
            ref,
            dtype=_FP32,
            label=label,
            judgment="gradient_accuracy" if label == "dx" else "forward_accuracy",
        )


@requires_ascend
@pytest.mark.parametrize("dtype", [torch.float16, _BF16, _FP32])
@pytest.mark.parametrize("width", [1, 7, 15, 17, 4095, 4097])
def test_backward_tail_stays_inside_output(dtype, width):
    from rl_engine import _C_npu

    x = _cpu_logits((3,), width, dtype, seed=732)
    t = torch.tensor([0, -100, width - 1])
    dy = torch.tensor([1.0, 2.0, -0.5])
    _, _, ref = _ref_fp64(x, t, grad_cpu=dy)
    logits, ids = x.to("npu"), t.to("npu")
    _, lse = _C_npu.fused_logp_ascend_with_lse(logits, ids)
    storage = torch.full((x.numel() + 32,), 123, device="npu", dtype=dtype)
    out = storage[16:-16].view_as(logits)
    _C_npu.logprob_backward_ascend(logits, ids, lse, dy.to("npu"), -100, True, out)
    result = storage.cpu()
    assert (result[:16] == 123).all() and (result[-16:] == 123).all()
    torch.testing.assert_close(
        result[16:-16].view_as(x), ref.to(dtype), atol=1e-5, rtol=2 * torch.finfo(dtype).eps
    )
