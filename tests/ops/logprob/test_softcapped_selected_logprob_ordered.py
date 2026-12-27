# SPDX-License-Identifier: Apache-2.0
"""Fixed-arithmetic conformance, separate from independent numerical accuracy.

The pure PyTorch reference defines the FP32 addition tree and cast points.
GPU primitive-boundary probes account explicitly for libdevice.log/exp, which
need not have native torch log/exp bits. Passing these tests does not waive
any independent FP32/autograd or FP64 accuracy failure.
"""

from functools import partial

import pytest
import torch

from rl_engine.contracts.operators.softcapped_selected_logprob import TILE_SIZE
from rl_engine.reference.logprob.softcapped_selected_logprob import (
    NativeSoftcappedSelectedLogprobOp,
    ordered_backward,
    ordered_exp_sum,
    ordered_forward,
)
from tests.helpers.softcapped_checks import (
    DTYPES,
    SOFTCAPS,
    assert_bitwise,
    evaluate_with_statistics,
    triton_op,
)

pytestmark = pytest.mark.softcap_consistency


def test_exponential_partials_use_the_shared_inner_tree():
    """Freeze operand pairs and the outer fold independently of the helper.

    Adjacent half-ULP terms meet before 1.0, so their sum survives.
    Include a second tile and a one-element tail to check the outer row fold.
    """
    values = torch.zeros((1, 129), dtype=torch.float32)
    values[0, [0, 64]] = 1.0
    values[0, [2, 3, 66, 67]] = 2**-24
    values[0, 128] = 0.5
    before = values.clone()
    partials, total = ordered_exp_sum(values, tile_size=64)
    assert_bitwise(partials, torch.tensor([[1.0 + 2**-23, 1.0 + 2**-23, 0.5]]))
    assert_bitwise(total, torch.tensor([2.5 + 2**-22]))
    assert_bitwise(values, before)


def test_tile_totals_fold_in_vocabulary_order():
    """Pairing the last two tile totals would produce the next FP32 value."""
    values = torch.zeros((1, 13), dtype=torch.float32)
    values[0, 0] = 1.0
    values[0, 4::4] = 2**-24
    partials, total = ordered_exp_sum(values, tile_size=4)
    assert_bitwise(partials, values[:, ::4].contiguous())
    assert_bitwise(total, torch.ones(1))


def _exp_terms(logits, row_max, softcap, tile_size):
    """Reconstruct intermediate values for probes without keeping them in the public Op."""
    divisor = torch.tensor(softcap, device=logits.device, dtype=torch.float32)
    tanh_scaled = torch.tanh(logits.to(torch.float32) / divisor)
    scores = softcap * tanh_scaled
    exponentials = torch.exp(scores - row_max[:, None])
    partials, total = ordered_exp_sum(exponentials, tile_size=tile_size)
    return tanh_scaled, scores, partials, total


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("vocab", (1, 1023, 1024, 1025, 3073))
def test_ordered_reference_preserves_rows_tails_and_gradient_dtype(dtype, vocab):
    generator = torch.Generator().manual_seed(465)
    logits = (30 * torch.randn((3, vocab * 2), generator=generator)).to(dtype)[:, ::2]
    ids = torch.tensor([0, vocab // 2, vocab - 1])
    upstream = torch.tensor([0.5, -2.0, 0.0])

    def evaluate(values, tokens, grad):
        output, row_max, log_sum = ordered_forward(values, tokens, softcap=30.0)
        gradient = ordered_backward(values, tokens, grad, row_max, log_sum, 30.0)
        _, _, partials, total = _exp_terms(values, row_max, 30.0, TILE_SIZE)
        assert_bitwise(log_sum, torch.log(total), "shifted log-sum")
        return output, row_max, log_sum, partials, total, gradient

    full = evaluate(logits, ids, upstream)
    output, row_max, log_sum, _, _, gradient = full
    assert output.dtype == torch.float32 and not output.requires_grad
    assert gradient.dtype == dtype and not gradient.requires_grad
    for row in range(3):
        batch = slice(row, row + 1)
        single = evaluate(logits[batch], ids[batch], upstream[batch])
        for actual, expected in zip(single, full, strict=True):
            assert_bitwise(actual, expected[batch], "row independence")

    leaf = logits.detach().requires_grad_(True)
    result = NativeSoftcappedSelectedLogprobOp()(leaf, ids, softcap=30.0)
    assert_bitwise(result, output)
    saved_logits, saved_ids, saved_max, saved_log = result.grad_fn.saved_tensors
    assert_bitwise(saved_logits, logits)
    assert_bitwise(saved_ids, ids)
    assert_bitwise(saved_max, row_max)
    assert_bitwise(saved_log, log_sum)
    assert_bitwise(torch.autograd.grad(result, leaf, upstream)[0], gradient)


def test_ordered_reference_empty_rows_and_positive_zero_maximum():
    logits = torch.empty((0, 1025))
    ids = torch.empty(0, dtype=torch.int64)
    output, row_max, log_sum = ordered_forward(logits, ids, softcap=30.0)
    assert output.shape == row_max.shape == log_sum.shape == (0,)
    partials, _ = ordered_exp_sum(logits)
    assert partials.shape == (0, 2)
    gradient = ordered_backward(logits, ids, torch.empty(0), row_max, log_sum, 30.0)
    assert gradient.shape == logits.shape
    _, maximum, _ = ordered_forward(torch.tensor([[-0.0, 0.0]]), torch.tensor([0]), softcap=30.0)
    assert_bitwise(maximum, torch.tensor([0.0]), "zero maximum")


def test_native_invalid_ids_mask_output_and_gradient_like_triton():
    logits = torch.ones((3, 4), requires_grad=True)
    output = NativeSoftcappedSelectedLogprobOp()(logits, torch.tensor([-1, 2, 4]), softcap=30.0)
    gradient = torch.autograd.grad(output.sum(), logits)[0]
    assert torch.isnan(output[[0, 2]]).all() and torch.isnan(gradient[[0, 2]]).all()
    assert torch.isfinite(output[1]) and torch.isfinite(gradient[1]).all()


def _max_scan_inputs(dtype, vocab, softcap):
    """Finite rows that expose mask, saturation, rounding and signed-zero mistakes."""
    generator = torch.Generator().manual_seed(467)
    logits = (softcap * torch.randn((10, vocab), generator=generator)).to(dtype)
    # Negative maximum in a masked tail: padding zero must not win.
    logits[1].fill_(-3.0 * softcap)
    logits[1, -1] = -0.25 * softcap
    logits[2].zero_()
    logits[2, ::2] = -0.0
    logits[3].fill_(-0.0)
    # Distinct logits can become tied scores after tanh saturates.
    logits[4].fill_(1000.0)
    logits[4, -1] = 3000.0
    logits[5].fill_(-3000.0)
    logits[5, -1] = -1000.0
    logits[6].fill_(-softcap)
    logits[6, 0] = softcap
    logits[6, -1] = softcap
    # Division may overflow to infinity for an otherwise finite valid input.
    logits[7].fill_(-torch.finfo(dtype).max)
    logits[7, -1] = torch.finfo(dtype).max
    value = torch.tensor(0.75 * softcap, dtype=dtype)
    logits[8].fill_(value)
    logits[8, -1] = torch.nextafter(value, torch.full_like(value, float("inf")))
    logits[9].fill_(torch.nextafter(torch.tensor(0.0, dtype=dtype), torch.tensor(1.0, dtype=dtype)))
    ids = torch.full((logits.shape[0],), vocab - 1, dtype=torch.int64)
    return logits, ids


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("vocab", (1, 1025, 3073))
@pytest.mark.parametrize("softcap", (torch.finfo(torch.float32).tiny, *SOFTCAPS))
def test_ordered_max_logit_matches_softcap_before_max(dtype, vocab, softcap):
    """The fixed-path reference keeps the previous score maximum, bit for bit."""
    logits, ids = _max_scan_inputs(dtype, vocab, softcap)
    _, row_max, _ = ordered_forward(logits, ids, softcap=softcap)
    divisor = torch.tensor(softcap, dtype=torch.float32)
    scores = softcap * torch.tanh(logits.to(torch.float32) / divisor)
    previous_max = scores.amax(dim=-1)
    previous_max = torch.where(previous_max == 0.0, torch.zeros_like(previous_max), previous_max)
    assert_bitwise(row_max, previous_max, "max logit vs per-element softcap")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="A CUDA or ROCm GPU is required")
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("vocab", (1, 1025, 3073))
@pytest.mark.parametrize("softcap", (torch.finfo(torch.float32).tiny, *SOFTCAPS))
def test_all_strategy_maxima_match_previous_per_element_softcap(dtype, vocab, softcap):
    """Compare saved maxima to the old GPU arithmetic, including scalar/vector tanh.

    The independent accuracy and full output/gradient consistency suites remain
    separate; this test isolates the maximum-pass optimization itself.
    """
    from rl_engine.backends.shared.triton.logprob.softcapped_selected_logprob import (
        _launch_softcapped_selected_logprob_fwd,
        _math_launch_options,
    )
    from tests.helpers.softcapped_path_kernels import softcap_before_max_probe

    logits, ids = _max_scan_inputs(dtype, vocab, softcap)
    logits, ids = logits.cuda(), ids.cuda()
    previous_max = torch.empty(logits.shape[0], device=logits.device, dtype=torch.float32)
    softcap_before_max_probe[(logits.shape[0],)](
        logits,
        previous_max,
        V=vocab,
        BLOCK_V=TILE_SIZE,
        SOFTCAP=softcap,
        num_warps=4,
        **_math_launch_options(logits.device),
    )
    for parallel in (False, True):
        _, row_max, _ = _launch_softcapped_selected_logprob_fwd(
            logits, ids, softcap, parallel=parallel
        )
        assert_bitwise(row_max, previous_max, f"{parallel=}: previous maximum")


_PATH_CASES = [(1025, cap) for cap in SOFTCAPS] + [
    (1, 30.0),
    (1023, 30.0),
    (1024, 30.0),
    (3073, 50.0),
    (32767, 64.0),
    (262145, 70.0),
]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="A CUDA or ROCm GPU is required")
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("vocab, softcap", _PATH_CASES)
def test_all_strategies_follow_pytorch_fixed_arithmetic(dtype, vocab, softcap):
    _check_all_strategies_fixed_arithmetic(dtype, vocab, softcap, TILE_SIZE)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="A CUDA or ROCm GPU is required")
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("tile_size", (1, 2, 4, 8, 16, 32, 64, 256, 512, 2048, 4096, 8192))
def test_all_strategies_with_configured_tile_width(dtype, tile_size, monkeypatch):
    """Same configured width: strategies agree, including tails and saved backward state."""
    from rl_engine.backends.shared.triton.logprob import softcapped_selected_logprob as core

    monkeypatch.setattr(core, "TILE_SIZE", tile_size)
    _check_all_strategies_fixed_arithmetic(dtype, 2 * tile_size + 1, 30.0, tile_size)


def _check_all_strategies_fixed_arithmetic(dtype, vocab, softcap, tile_size):
    """Check actual partials, saved statistics, output and analytic backward.

    Native PyTorch supplies division/tanh/forward-exp. Tile partial equality
    checks those stages jointly with the fixed tree; the isolated test above
    distinguishes a tree error from an elementary-function difference.
    Only log and backward-exp pass through explicitly identified intrinsic
    probes. The independent accuracy suites never use these probes or this oracle.
    """
    import triton

    from rl_engine.backends.shared.triton.logprob.softcapped_selected_logprob import (
        _math_launch_options,
        _softcapped_selected_logprob_fwd_partial_kernel,
    )
    from tests.helpers.softcapped_path_kernels import intrinsic_boundary_probe

    generator = torch.Generator().manual_seed(466)
    logits = (softcap * torch.randn((3, vocab), generator=generator)).to("cuda", dtype)
    logits[1, -1] = 3000.0
    logits[2].fill_(-3000.0)
    ids = torch.tensor([0, vocab - 1, vocab // 2], device="cuda")
    upstream = torch.tensor([0.5, -2.0, 0.0], device="cuda")
    _, row_max, log_sum = ordered_forward(logits, ids, softcap=softcap, tile_size=tile_size)
    tanh_scaled, scores, tile_sums, sum_exp = _exp_terms(logits, row_max, softcap, tile_size)
    assert_bitwise(log_sum, torch.log(sum_exp), "PyTorch shifted log-sum")
    n_tiles = triton.cdiv(vocab, tile_size)

    actual_partials = torch.empty_like(tile_sums)
    math_options = _math_launch_options(logits.device)
    _softcapped_selected_logprob_fwd_partial_kernel[(3, n_tiles)](
        logits,
        row_max,
        actual_partials,
        vocab,
        n_tiles,
        BLOCK_V=tile_size,
        SOFTCAP=softcap,
        num_warps=2,
        **math_options,
    )
    assert_bitwise(actual_partials, tile_sums, "forward-exp and tile partials")

    primitive_logs = torch.empty_like(sum_exp)
    primitive_probabilities = torch.empty_like(scores)
    intrinsic_boundary_probe[(3, n_tiles)](
        scores,
        sum_exp,
        row_max,
        primitive_logs,
        primitive_probabilities,
        V=vocab,
        BLOCK_V=tile_size,
        num_warps=4,
        **math_options,
    )
    selected = scores.gather(1, ids[:, None]).squeeze(1)
    expected_output = (selected - row_max) - primitive_logs
    is_selected = torch.arange(vocab, device=logits.device)[None, :] == ids[:, None]
    grad_scores = upstream[:, None] * (is_selected.to(torch.float32) - primitive_probabilities)
    expected_gradient = (grad_scores * (1.0 - tanh_scaled * tanh_scaled)).to(dtype)
    for label in ("row", "parallel", "auto"):
        op = partial(triton_op(label), softcap=softcap)
        output, maximum, logarithm, gradient = evaluate_with_statistics(op, logits, ids, upstream)
        assert_bitwise(maximum, row_max, f"{label}: row maximum")
        assert_bitwise(logarithm, primitive_logs, f"{label}: ordered total and log")
        assert_bitwise(output, expected_output, f"{label}: final subtraction")
        assert_bitwise(gradient, expected_gradient, f"{label}: backward arithmetic and cast")
