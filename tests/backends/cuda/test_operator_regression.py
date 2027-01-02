# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CUDA/Hopper operator regressions for RFC #642 task 67.

Every case compares against an independent FP64 reference and separately
checks run-to-run raw-bit determinism and row-subset batch-layout invariance.
Inputs cover the standard path plus empty, skewed and extreme shapes.

GDN/MoE cases are added with the operator PRs from tasks 20-35; this file is
the first PR's coverage for operators already on ``main``.
"""

from __future__ import annotations

import math
import os

import pytest
import torch

from rl_engine.validation.operators.regression import RegressionCase, run_regression_case

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

PRESSURES = ("standard", "empty_batch", "empty_seq", "skewed", "extreme")


def _hopper_available() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


requires_hopper = pytest.mark.skipif(not _hopper_available(), reason="Hopper SM90 required")


def _skip_missing_extension(message: str) -> None:
    if os.environ.get("RL_KERNEL_REQUIRE_EXT") == "1":
        pytest.fail(message)
    pytest.skip(message)


def _require_extension() -> None:
    from rl_engine.backends.extension import _EXT_AVAILABLE

    if not _EXT_AVAILABLE:
        _skip_missing_extension("the rl_engine CUDA extension is not built on this host")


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

    def candidate(x, weight, eps):
        _require_extension()
        from rl_engine.backends.cuda.norm.rmsnorm import RMSNormCudaOp

        try:
            return RMSNormCudaOp()(x, weight, eps=eps)
        except AssertionError as exc:
            if "unavailable" in str(exc):
                _skip_missing_extension(str(exc))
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
        layout_inputs_fn=lambda inputs: {**inputs, "x": inputs["x"][:1]},
    )


def _rope_reference(
    x: torch.Tensor, positions: torch.Tensor, theta: float, rot_dim: int
) -> torch.Tensor:
    x64 = x.double()
    if rot_dim == 0 or x64.numel() == 0:
        return x64.clone()
    half = rot_dim // 2
    inv_freq = 1.0 / (float(theta) ** (torch.arange(half, dtype=torch.float64) / half))
    if positions.dim() == 1:
        seq = int(positions.shape[0])
        rows = x64.numel() // x64.shape[-1]
        if seq == 0 or rows == 0:
            return x64.clone()
        row_positions = positions.repeat(rows // seq).to(
            device=positions.device, dtype=torch.float64
        )
        freqs = row_positions.unsqueeze(-1) * inv_freq.to(positions.device)
        cos = torch.cat((freqs.cos(),) * 2, dim=-1)
        sin = torch.cat((freqs.sin(),) * 2, dim=-1)
        flat = x64.reshape(rows, x64.shape[-1])
        rotated = flat[:, :rot_dim]
        first, second = rotated[:, :half], rotated[:, half:rot_dim]
        rotate_half = torch.cat((-second, first), dim=-1)
        out = rotated * cos + rotate_half * sin
        return torch.cat((out, flat[:, rot_dim:]), dim=-1).reshape(x.shape)

    pos = positions.to(dtype=torch.float64).unsqueeze(-1)
    freqs = pos * inv_freq.to(positions.device)
    cos = freqs.cos()
    sin = freqs.sin()
    if x.dim() == 4:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    cos = torch.cat((cos, cos), dim=-1)
    sin = torch.cat((sin, sin), dim=-1)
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
        _skip_missing_extension(str(exc))
    rotated = op(x[..., :rot_dim].contiguous(), positions, theta=theta)
    return torch.cat((rotated, x[..., rot_dim:]), -1)


def _rope_case(dtype: torch.dtype, pressure: str) -> RegressionCase:
    device = torch.device("cuda")
    # Qwen3.6 partial rotary: theta=1e7, head_dim=256, rot_dim=64 (factor 0.25).
    head_dim = 256
    rot_dim = 64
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
            # Positions stay moderate: cos/sin are built in FP32 while the
            # reference is FP64, and very large angles amplify that rounding
            # past the FP16 tolerance.
            positions.fill_(64)
            x[0, 0].zero_()
            x[0, 1].fill_(1.0e4)
            x[1, :, :, rot_dim:].fill_(-1.0e-4)
        elif pressure == "extreme":
            # 1e2 keeps the extreme input meaningful for FP16 while avoiding
            # the FP32 cos/sin table's angle rounding being amplified past the
            # FP16 tolerance when compared with the FP64 reference.
            x = x.mul(1.0e2)
            positions = torch.arange(0, shape[2] * 7, 7, device=device, dtype=torch.long)

    return RegressionCase(
        name=f"rope-partial-{pressure}-{dtype}",
        op_name="rope",
        op_class="elementwise",
        dtype=dtype,
        inputs={"x": x, "positions": positions, "theta": 1.0e7, "rot_dim": rot_dim},
        candidate_fn=_partial_rope_candidate,
        reference_fn=_rope_reference,
        grad_input_names=("x",),
        layout_inputs_fn=lambda inputs: {**inputs, "x": inputs["x"][:1]},
    )


def _logp_reference(logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
    flat = logits.double().reshape(-1, logits.size(-1))
    log_probs = torch.log_softmax(flat, dim=-1)
    selected = log_probs.gather(-1, token_ids.reshape(-1, 1))
    return selected.reshape(logits.shape[:-1])


def _logp_case(
    dtype: torch.dtype,
    pressure: str,
    *,
    vocab: int = 257,
    logit_scale: float = 1.0,
) -> RegressionCase:
    device = torch.device("cuda")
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
        logits = _randn(shape, torch.float32, device, seed=31).mul(logit_scale).to(dtype)
        token_generator = torch.Generator(device=device).manual_seed(32)
        token_ids = torch.randint(0, vocab, shape[:-1], generator=token_generator, device=device)
        if pressure == "skewed":
            # One dominant expert keeps the selected logprob near zero, so the
            # bf16 output's own rounding is not mistaken for an operator error.
            logits.fill_(-5.0)
            logits[..., 0] = 5.0
            logits[0, :, -1] = 4.9
            token_ids.zero_()
            token_ids[0, 0] = vocab - 1
        elif pressure == "extreme":
            # Keep one logit dominant by 2e4: logsumexp is just the max logit,
            # so both targets are well-conditioned. Alternating rows target
            # the max logit (selected logprob 0) and a non-max logit (about
            # -2e4) to exercise the large logit-range subtraction.
            logits.fill_(-1.0e4)
            logits[..., 0] = 1.0e4
            token_ids.zero_()
            token_ids.view(-1)[1::2] = 1

    def candidate(logits, token_ids):
        _require_extension()
        from rl_engine.backends.cuda.logprob.logp import FusedLogpGenericOp

        try:
            op = FusedLogpGenericOp()
        except RuntimeError as exc:
            _skip_missing_extension(str(exc))
        return op(logits, token_ids)

    return RegressionCase(
        name=f"selected_logprob-{pressure}-vocab{vocab}-{dtype}",
        op_name="selected_logprob",
        op_class="logprob",
        dtype=dtype,
        inputs={"logits": logits, "token_ids": token_ids},
        candidate_fn=candidate,
        reference_fn=_logp_reference,
        grad_input_names=("logits",),
        layout_inputs_fn=lambda inputs: {
            **inputs,
            "logits": inputs["logits"][:1],
            "token_ids": inputs["token_ids"][:1],
        },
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
    elif pressure == "duplicate":
        token_shape = (4, 16)
    else:
        token_shape = (2, 8)

    if pressure.startswith("empty"):
        token_ids = torch.empty(token_shape, device=device, dtype=torch.long)
        weight = _randn((vocab, hidden), torch.float32, device, seed=41).to(dtype)
    else:
        weight = _randn((vocab, hidden), torch.float32, device, seed=41).to(dtype)
        token_generator = torch.Generator(device=device).manual_seed(42)
        token_ids = torch.randint(0, vocab, token_shape, generator=token_generator, device=device)
        if pressure == "skewed":
            # Fixed ids: row 0 appears three times and every other row at most
            # once, keeping multiplicity bounded so this case stays within
            # tolerance. Duplicate-heavy BF16 accumulation is tracked
            # separately as a strict xfail (see #1257).
            token_ids = torch.tensor(
                [
                    [vocab - 1, 0, 0, 0, 1, 2, 3, 4],
                    [5, 6, 7, 8, 9, 10, 11, 12],
                ],
                device=device,
                dtype=torch.long,
            )
            weight = weight.clone()
            weight[0].zero_()
            weight[1].fill_(1.0e4)
        elif pressure == "duplicate":
            # High duplicate multiplicity: 63/64 tokens target row 0.
            # Kept as a strict xfail case (see #1257), not tuned away.
            token_ids.zero_()
            token_ids.view(-1)[0] = 1
        elif pressure == "extreme":
            weight = weight.mul(1.0e4)
            token_ids[0, 0] = 0
            token_ids[1, -1] = vocab - 1

    def candidate(token_ids, weight):
        _require_extension()
        from rl_engine.backends.cuda.embedding.embedding import SM90EmbeddingOp

        try:
            op = SM90EmbeddingOp()
        except RuntimeError as exc:
            _skip_missing_extension(str(exc))
        return op(token_ids, weight)

    return RegressionCase(
        name=f"embedding-{pressure}-{dtype}",
        op_name="embedding",
        op_class="elementwise",
        dtype=dtype,
        inputs={"token_ids": token_ids, "weight": weight},
        candidate_fn=candidate,
        reference_fn=_embedding_reference,
        grad_input_names=("weight",),
        layout_inputs_fn=lambda inputs: {
            **inputs,
            "token_ids": inputs["token_ids"][:1],
        },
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
    assert result.layout is not None, f"{case.name} layout judgment missing"
    assert result.layout.passed, (
        f"{case.name} layout invariance failed: {result.layout.detail}; "
        f"mismatched_elements={result.layout.mismatched_elements}"
    )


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


@requires_hopper
def test_partial_rope_empty_input_rejects_unsupported_dtype():
    _require_extension()
    from rl_engine.backends.cuda.rope.rope import RoPESM90Op

    try:
        op = RoPESM90Op()
    except RuntimeError as exc:
        _skip_missing_extension(str(exc))
    x = torch.empty((0, 4, 8, 8), device="cuda", dtype=torch.int64)
    positions = torch.zeros(8, device="cuda", dtype=torch.long)
    with pytest.raises(ValueError, match="float32, float64, float16 or bfloat16"):
        op(x, positions)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("pressure", PRESSURES)
def test_selected_logprob_edge_regression(dtype, pressure):
    _assert_result(_logp_case(dtype, pressure))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_selected_logprob_qwen36_vocab_regression(dtype):
    # Scaled logits keep |logprob| below 16 so BF16 output rounding stays
    # inside the 6e-2 absolute tolerance at vocab 248320.
    _assert_result(_logp_case(dtype, "standard", vocab=248320, logit_scale=0.1))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("pressure", PRESSURES)
@requires_hopper
def test_embedding_edge_regression(dtype, pressure):
    _assert_result(_embedding_case(dtype, pressure))


class _EmbeddingDuplicateGradientMismatch(AssertionError):
    """Finite BF16 duplicate-row gradient mismatch tracked in #1257."""


@pytest.mark.parametrize("dtype", [torch.bfloat16])
@requires_hopper
@pytest.mark.xfail(
    strict=True,
    raises=_EmbeddingDuplicateGradientMismatch,
    reason=(
        "BF16 backward accumulates duplicate embedding rows in execution dtype; tracked in #1257"
    ),
)
def test_embedding_bf16_duplicate_accumulation_xfail(dtype):
    result = run_regression_case(_embedding_case(dtype, "duplicate"))

    assert result.accuracy.passed, (
        f"{result.case_name} accuracy failed: {result.accuracy.detail}; "
        f"max_abs_error={result.accuracy.max_abs_error}"
    )
    assert result.bitwise.passed, (
        f"{result.case_name} bitwise failed: {result.bitwise.detail}; "
        f"mismatched_elements={result.bitwise.mismatched_elements}"
    )
    assert result.layout is not None and result.layout.passed, (
        f"{result.case_name} layout invariance failed: "
        f"{None if result.layout is None else result.layout.detail}"
    )
    assert result.gradients is not None
    assert all(judgement.passed for judgement in result.gradients.bitwise), (
        f"{result.case_name} gradient repeatability failed: "
        f"{[judgement.detail for judgement in result.gradients.bitwise]}"
    )
    assert len(result.gradients.accuracy) == 1
    judgement = result.gradients.accuracy[0]
    if judgement.passed:
        return
    assert judgement.judgment == "gradient_accuracy"
    assert math.isfinite(judgement.max_abs_error)
    assert "exceeds tolerance" in judgement.detail
    raise _EmbeddingDuplicateGradientMismatch(
        f"BF16 duplicate embedding gradient exceeds FP64 tolerance (#1257): "
        f"{judgement.detail}; max_abs_error={judgement.max_abs_error}"
    )
