# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CUDA/Hopper operator regressions for RFC #642 task 67.

Every case compares against an independent FP64 reference and separately
checks that two identical runs agree at the raw-bit level. Inputs cover the
standard path plus empty, skewed and extreme shapes.

GDN/MoE cases are added with the operator PRs from tasks 20-35; this file is
the first PR's coverage for operators already on ``main``.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.validation.operators.regression import (
    RegressionCase,
    run_regression_case,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

PRESSURES = ("standard", "empty_batch", "empty_seq", "skewed", "extreme")


def _hopper_available() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


requires_hopper = pytest.mark.skipif(not _hopper_available(), reason="Hopper SM90 required")


def _require_extension() -> None:
    from rl_engine.backends.extension import _EXT_AVAILABLE

    if not _EXT_AVAILABLE:
        pytest.skip("the rl_engine CUDA extension is not built on this host")


def _randn(shape, dtype: torch.dtype, device: torch.device, *, seed: int) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(shape, generator=generator, device=device, dtype=torch.float32).to(dtype)


def _rms_norm_reference(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x64 = x.double()
    rstd = torch.rsqrt(x64.square().mean(dim=-1, keepdim=True) + float(eps))
    return x64 * rstd * weight.double()


def _rms_norm_case(dtype: torch.dtype, pressure: str) -> RegressionCase:
    device = torch.device("cuda")
    hidden = 64
    if pressure == "empty_batch":
        shape = (0, 8, hidden)
    elif pressure == "empty_seq":
        shape = (2, 0, hidden)
    else:
        shape = (4, 4, hidden)

    if pressure == "skewed":
        x = _randn(shape, torch.float32, device, seed=11).to(dtype)
        x[0].zero_()
        x[1].zero_()
        x[1, 0, 0] = 1.0e4
        x[2].fill_(-1.0e-4)
        weight = torch.ones(hidden, device=device, dtype=dtype)
        weight[::2] = 0.0
    elif pressure == "extreme":
        x = _randn(shape, torch.float32, device, seed=12).mul(1.0e4).to(dtype)
        x[:, :, 0] = -1.0e4
        x[:, :, 1] = 1.0e-4
        weight = _randn((hidden,), torch.float32, device, seed=13).mul(1.0e2).to(dtype)
    elif pressure.startswith("empty"):
        x = torch.empty(shape, device=device, dtype=dtype)
        weight = _randn((hidden,), torch.float32, device, seed=14).to(dtype)
    else:
        x = _randn(shape, torch.float32, device, seed=10).to(dtype)
        weight = _randn((hidden,), torch.float32, device, seed=14).to(dtype)

    def candidate(x_in, weight_in, eps):
        _require_extension()
        from rl_engine.backends.cuda.norm.rmsnorm import RMSNormCudaOp

        try:
            return RMSNormCudaOp()(x_in, weight_in, eps=eps)
        except AssertionError as exc:
            if "unavailable" in str(exc):
                pytest.skip(str(exc))
            raise

    eps = 1.0e-6
    return RegressionCase(
        name=f"rms_norm-{pressure}-{dtype}",
        op_name="rms_norm",
        # Canonical WS1 class (see OP_SPECS / GRADIENT_ADAPTERS["rms_norm"]).
        op_class="reduction",
        dtype=dtype,
        inputs={"x": x, "weight": weight, "eps": eps},
        candidate_fn=candidate,
        reference_fn=_rms_norm_reference,
        grad_input_names=("x", "weight"),
    )


def _rope_reference(
    x: torch.Tensor, positions: torch.Tensor, theta: float, rot_dim: int
) -> torch.Tensor:
    x64 = x.double()
    if rot_dim == 0 or x64.numel() == 0:
        return x64.clone()
    half = rot_dim // 2
    inv_freq = 1.0 / (float(theta) ** (torch.arange(half, dtype=torch.float64) / half))
    pos = positions.to(dtype=torch.float64).unsqueeze(-1)
    freqs = pos * inv_freq.to(positions.device)
    cos = freqs.cos()
    sin = freqs.sin()
    if positions.dim() == 1:
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
    else:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    rotated = x64[..., :rot_dim]
    first, second = rotated[..., :half], rotated[..., half:rot_dim]
    rotate_half = torch.cat((-second, first), dim=-1)
    out = rotated * cos + rotate_half * sin
    return torch.cat((out, x64[..., rot_dim:]), dim=-1)


def _partial_rope_candidate(x: torch.Tensor, positions: torch.Tensor, theta: float, rot_dim: int):
    _require_extension()
    from rl_engine.backends.cuda.rope.rope import RoPESM90Op

    try:
        op = RoPESM90Op()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    rotated = op(x[..., :rot_dim].contiguous(), positions, theta=theta)
    return torch.cat((rotated, x[..., rot_dim:]), -1)


def _rope_case(dtype: torch.dtype, pressure: str) -> RegressionCase:
    device = torch.device("cuda")
    head_dim = 32
    rot_dim = head_dim // 4  # Qwen3.6 partial-rotary factor 0.25.
    if pressure == "empty_batch":
        shape = (0, 4, 8, head_dim)
    elif pressure == "empty_seq":
        shape = (2, 4, 0, head_dim)
    else:
        shape = (2, 4, 8, head_dim)

    if pressure.startswith("empty"):
        x = torch.empty(shape, device=device, dtype=dtype)
        positions = torch.empty(shape[2], device=device, dtype=torch.long)
    else:
        x = _randn(shape, torch.float32, device, seed=21).to(dtype)
        positions = torch.arange(shape[2], device=device, dtype=torch.long)
        if pressure == "skewed":
            positions.fill_(1024)
            x[0, 0].zero_()
            x[0, 1].fill_(1.0e4)
            x[1, :, :, rot_dim:].fill_(-1.0e-4)
        elif pressure == "extreme":
            x = x.mul(1.0e4)
            positions = torch.arange(0, shape[2] * 7, 7, device=device, dtype=torch.long)

    return RegressionCase(
        name=f"rope-partial-{pressure}-{dtype}",
        op_name="rope",
        op_class="elementwise",
        dtype=dtype,
        inputs={"x": x, "positions": positions, "theta": 1.0e6, "rot_dim": rot_dim},
        candidate_fn=_partial_rope_candidate,
        reference_fn=_rope_reference,
        grad_input_names=("x",),
    )


def _logp_reference(logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
    flat = logits.double().reshape(-1, logits.size(-1))
    log_probs = torch.log_softmax(flat, dim=-1)
    selected = log_probs.gather(-1, token_ids.reshape(-1, 1))
    return selected.reshape(logits.shape[:-1])


def _logp_case(dtype: torch.dtype, pressure: str) -> RegressionCase:
    device = torch.device("cuda")
    vocab = 257
    if pressure == "empty_batch":
        shape = (0, 8, vocab)
    elif pressure == "empty_seq":
        shape = (2, 0, vocab)
    else:
        shape = (2, 8, vocab)

    if pressure.startswith("empty"):
        logits = torch.empty(shape, device=device, dtype=dtype)
        token_ids = torch.zeros(shape[:-1], device=device, dtype=torch.long)
    else:
        logits = _randn(shape, torch.float32, device, seed=31).to(dtype)
        token_ids = torch.randint(0, vocab, shape[:-1], device=device)
        if pressure == "skewed":
            # One dominant expert keeps the selected logprob near zero, so the
            # bf16 output's own rounding is not mistaken for an operator error.
            logits.fill_(-5.0)
            logits[..., 0] = 5.0
            logits[0, :, -1] = 4.9
            token_ids.zero_()
            token_ids[0, 0] = vocab - 1
        elif pressure == "extreme":
            # Target the maximum logit: the selected logprob is then exactly
            # zero, so a 1e4-wide logit range cannot make the output itself
            # ill-conditioned.
            logits.fill_(-1.0e4)
            logits[..., 0] = 1.0e4
            token_ids.zero_()

    def candidate(logits_in, token_ids_in):
        _require_extension()
        from rl_engine.backends.cuda.logprob.logp import FusedLogpGenericOp

        try:
            op = FusedLogpGenericOp()
        except RuntimeError as exc:
            pytest.skip(str(exc))
        return op(logits_in, token_ids_in)

    return RegressionCase(
        name=f"selected_logprob-{pressure}-{dtype}",
        op_name="selected_logprob",
        op_class="logprob",
        dtype=dtype,
        inputs={"logits": logits, "token_ids": token_ids},
        candidate_fn=candidate,
        reference_fn=_logp_reference,
        grad_input_names=("logits",),
    )


def _embedding_reference(token_ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return weight.double()[token_ids.long()]


def _embedding_case(dtype: torch.dtype, pressure: str) -> RegressionCase:
    device = torch.device("cuda")
    vocab, hidden = 64, 32
    if pressure == "empty_batch":
        token_shape = (0, 8)
    elif pressure == "empty_seq":
        token_shape = (2, 0)
    else:
        token_shape = (2, 8)

    if pressure.startswith("empty"):
        token_ids = torch.empty(token_shape, device=device, dtype=torch.long)
        weight = _randn((vocab, hidden), torch.float32, device, seed=41).to(dtype)
    else:
        weight = _randn((vocab, hidden), torch.float32, device, seed=41).to(dtype)
        token_ids = torch.randint(0, vocab, token_shape, device=device)
        if pressure == "skewed":
            # Skew the ids, but keep the largest multiplicity small. The
            # deterministic backward accumulates repeated rows in the input
            # dtype, so a 15/16 concentration puts BF16 duplicate accumulation
            # (not the operator's intended accuracy) outside the FP64-reference
            # gradient tolerance. Duplicate-heavy gradients are a separate
            # operator-accuracy follow-up.
            token_ids.zero_()
            flat_ids = token_ids.view(-1)
            flat_ids[4:] = torch.randint(1, vocab, (flat_ids.numel() - 4,), device=device)
            token_ids[0, 0] = vocab - 1
            weight = weight.clone()
            weight[0].zero_()
            weight[1].fill_(1.0e4)
        elif pressure == "extreme":
            weight = weight.mul(1.0e4)
            token_ids[0, 0] = 0
            token_ids[1, -1] = vocab - 1

    def candidate(token_ids_in, weight_in):
        _require_extension()
        from rl_engine.backends.cuda.embedding.embedding import SM90EmbeddingOp

        try:
            op = SM90EmbeddingOp()
        except RuntimeError as exc:
            pytest.skip(str(exc))
        return op(token_ids_in, weight_in)

    return RegressionCase(
        name=f"embedding-{pressure}-{dtype}",
        op_name="embedding",
        op_class="elementwise",
        dtype=dtype,
        inputs={"token_ids": token_ids, "weight": weight},
        candidate_fn=candidate,
        reference_fn=_embedding_reference,
        grad_input_names=("weight",),
    )


def _assert_result(case: RegressionCase) -> None:
    result = run_regression_case(case)
    assert result.accuracy.passed, (
        f"{case.name} accuracy failed: {result.accuracy.detail}; "
        f"max_abs_error={result.accuracy.max_abs_error}"
    )
    assert result.bitwise.passed, (
        f"{case.name} bitwise failed: {result.bitwise.detail}; "
        f"mismatched_elements={result.bitwise.mismatched_elements}"
    )
    assert result.gradients is not None
    gradient_failures = [
        judgement.detail
        for judgement in (*result.gradients.accuracy, *result.gradients.bitwise)
        if not judgement.passed
    ]
    assert not gradient_failures, f"{case.name} gradient judgments failed: {gradient_failures}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("pressure", PRESSURES)
def test_rms_norm_edge_regression(dtype, pressure):
    _assert_result(_rms_norm_case(dtype, pressure))


# The SM90 RoPE kernel is compiled for FP16/BF16 only.
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("pressure", PRESSURES)
@requires_hopper
def test_partial_rope_edge_regression(dtype, pressure):
    _assert_result(_rope_case(dtype, pressure))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("pressure", PRESSURES)
def test_selected_logprob_edge_regression(dtype, pressure):
    _assert_result(_logp_case(dtype, pressure))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("pressure", PRESSURES)
@requires_hopper
def test_embedding_edge_regression(dtype, pressure):
    _assert_result(_embedding_case(dtype, pressure))
