# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Shared Wan FA4 attention qualification helpers.

This module is test/benchmark support only.  It owns the deterministic input
generation and RMS calibration, the query-chunked FP32 reference used for
32,760-token checks, WS1 tolerance comparisons, and raw-bit comparisons shared
by ``tests/ops/attention/test_wan_attention_fa4.py`` and
``benchmarks/operators/attention/benchmark_wan_attention_fa4.py``.
"""

from __future__ import annotations

import hashlib
import math
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from rl_engine.backends.cuda.model_specific.wan.fa4_attention import (
    CONTRACT,
    HEAD_DIM,
    LEGAL_HEADS,
    SCALE,
)
from rl_engine.contracts import numerical as numerical_contract
from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.reference.attention.standard_attn import NativeAttentionOp

CHUNK_SIZE = 256
CALIBRATION_PROBE_QUERIES = 128
CALIBRATION_TOLERANCE = 0.03
CALIBRATION_DAMPING = 0.8
CALIBRATION_MAX_ITERS = 12
# Calibration targets reference RMS 1.0; the range leaves headroom for
# finite-batch sampling noise in the probe extrapolation while still making
# the BF16 absolute tolerance non-vacuous.
RMS_RANGE = (0.75, 1.33)


@dataclass(frozen=True)
class WanAttentionShape:
    """One Wan attention qualification case."""

    kind: str
    heads: int
    q_tokens: int
    kv_tokens: int
    batch: int = 1

    def __post_init__(self) -> None:
        if self.kind not in {"self", "cross"}:
            raise ValueError(f"Wan attention kind must be 'self' or 'cross'; got {self.kind!r}")
        if self.heads not in LEGAL_HEADS:
            raise ValueError(f"Wan attention heads must be one of {LEGAL_HEADS}; got {self.heads}")
        if self.q_tokens < 1 or self.kv_tokens < 1 or self.batch < 1:
            raise ValueError("Wan attention shape dimensions must be positive")
        if self.kind == "self" and self.q_tokens != self.kv_tokens:
            raise ValueError("self-attention requires q_tokens == kv_tokens")

    @property
    def label(self) -> str:
        return (
            f"{self.kind}-h{self.heads}-q{self.q_tokens}-kv{self.kv_tokens}-b{self.batch}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "heads": self.heads,
            "sq": self.q_tokens,
            "skv": self.kv_tokens,
            "batch": self.batch,
            "head_dim": HEAD_DIM,
            "dtype": "bf16",
        }


QUALIFY_SHAPES: tuple[WanAttentionShape, ...] = (
    WanAttentionShape("self", 12, 32760, 32760),
    WanAttentionShape("self", 24, 32760, 32760),
    WanAttentionShape("cross", 12, 32760, 512),
    WanAttentionShape("cross", 12, 32760, 1024),
    WanAttentionShape("cross", 24, 32760, 512),
    WanAttentionShape("cross", 24, 32760, 1024),
)

PARITY_SHAPES: tuple[tuple[int, int], ...] = (
    (512, 512),
    (1024, 512),
    (1024, 1024),
    (2048, 1024),
    (129, 512),
)


@dataclass(frozen=True)
class WanAttentionInputs:
    """Scaled BF16 inputs and calibration evidence for one qualification case."""

    shape: WanAttentionShape
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    grad_out: torch.Tensor
    seed: int
    scales: dict[str, float]
    calibration_estimated_rms: dict[str, float]
    calibration_iterations: int


@dataclass(frozen=True)
class WanAttentionReferenceResult:
    """FP32 reference ``out`` and all three gradients in BSHD layout."""

    out: torch.Tensor
    dq: torch.Tensor
    dk: torch.Tensor
    dv: torch.Tensor


@contextmanager
def strict_fp32_context(device_type: str):
    """Disable TF32 and autocast for the full forward/backward reference path."""

    previous_matmul = None
    if hasattr(torch.backends.cuda, "matmul") and hasattr(
        torch.backends.cuda.matmul, "allow_tf32"
    ):
        previous_matmul = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
    previous_cudnn = None
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        previous_cudnn = torch.backends.cudnn.allow_tf32
        torch.backends.cudnn.allow_tf32 = False
    previous_precision = None
    if hasattr(torch, "get_float32_matmul_precision") and hasattr(
        torch, "set_float32_matmul_precision"
    ):
        previous_precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
    try:
        with torch.autocast(device_type, enabled=False):
            yield
    finally:
        if previous_matmul is not None:
            torch.backends.cuda.matmul.allow_tf32 = previous_matmul
        if previous_cudnn is not None:
            torch.backends.cudnn.allow_tf32 = previous_cudnn
        if previous_precision is not None:
            torch.set_float32_matmul_precision(previous_precision)


def default_seed(shape: WanAttentionShape) -> int:
    """Deterministic per-shape seed so no two required shapes share a slice."""

    payload = (
        f"{shape.kind}:{shape.heads}:{shape.q_tokens}:{shape.kv_tokens}:"
        f"{shape.batch}:{CONTRACT}"
    )
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**31 - 1)


def _validate_reference_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    grad_out: torch.Tensor,
) -> None:
    for name, tensor in (("q", q), ("k", k), ("v", v), ("grad_out", grad_out)):
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 4:
            raise ValueError(f"Wan reference {name} must be a 4-D BSHD tensor")
    if grad_out.shape != q.shape:
        raise ValueError(
            f"grad_out shape must match q; got {tuple(grad_out.shape)} vs {tuple(q.shape)}"
        )
    if k.shape != v.shape:
        raise ValueError(f"k/v shapes must match; got {tuple(k.shape)} vs {tuple(v.shape)}")
    if k.size(0) != q.size(0) or k.size(2) != q.size(2) or k.size(3) != q.size(3):
        raise ValueError("Wan reference requires matching batch, heads, and head_dim")
    if min(q.shape) < 1 or min(k.shape) < 1:
        raise ValueError("Wan reference requires non-empty tensors")
    if q.device != k.device or q.device != v.device or q.device != grad_out.device:
        raise ValueError("Wan reference inputs must share one device")


def chunked_fp32_attention_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    grad_out: torch.Tensor,
    *,
    chunk_size: int = CHUNK_SIZE,
    causal: bool = False,
    scale: float = SCALE,
) -> WanAttentionReferenceResult:
    """Query-chunked pure-PyTorch FP32 attention forward+backward.

    Each query chunk computes softmax scores, output, dQ, and accumulates dK/dV
    into full FP32 buffers.  Intermediates are released every chunk and no
    autograd graph is built across chunks, so peak memory is bounded by one
    chunk (plus the FP32 outputs) rather than the full ``[B, H, Sq, Skv]``.
    """

    _validate_reference_inputs(q, k, v, grad_out)
    if causal:
        raise ValueError("Wan chunked reference is non-causal only")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")

    batch, sq, heads, head_dim = q.shape
    skv = k.size(1)
    device = q.device
    with strict_fp32_context(device.type), torch.no_grad():
        q_detached = q.detach()
        k_fp32 = k.detach().to(torch.float32).transpose(1, 2).contiguous()
        v_fp32 = v.detach().to(torch.float32).transpose(1, 2).contiguous()
        grad_detached = grad_out.detach()
        out = torch.empty((batch, sq, heads, head_dim), dtype=torch.float32, device=device)
        dq = torch.empty_like(out)
        dk = torch.zeros((batch, skv, heads, head_dim), dtype=torch.float32, device=device)
        dv = torch.zeros_like(dk)
        k_transposed = k_fp32.transpose(-1, -2)
        v_transposed = v_fp32.transpose(-1, -2)
        for start in range(0, sq, chunk_size):
            end = min(start + chunk_size, sq)
            qb = q_detached[:, start:end].to(torch.float32).transpose(1, 2).contiguous()
            gb = grad_detached[:, start:end].to(torch.float32).transpose(1, 2).contiguous()
            scores = torch.matmul(qb, k_transposed) * scale
            probs = torch.softmax(scores, dim=-1)
            out[:, start:end].copy_(torch.matmul(probs, v_fp32).transpose(1, 2))
            dp = torch.matmul(gb, v_transposed)
            dp_weighted = probs * dp
            dp_mean = dp_weighted.sum(dim=-1, keepdim=True)
            ds = probs * (dp - dp_mean)
            dq_chunk = torch.matmul(ds, k_fp32) * scale
            dq[:, start:end].copy_(dq_chunk.transpose(1, 2))
            dk.add_(torch.matmul(ds.transpose(-1, -2), qb).mul_(scale).transpose(1, 2))
            dv.add_(torch.matmul(probs.transpose(-1, -2), gb).transpose(1, 2))
            del scores, probs, dp, dp_weighted, dp_mean, ds, dq_chunk, qb, gb
        return WanAttentionReferenceResult(out=out, dq=dq, dk=dk, dv=dv)


def native_fp32_attention_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    grad_out: torch.Tensor,
    *,
    causal: bool = False,
    scale: float = SCALE,
) -> WanAttentionReferenceResult:
    """Materialized :class:`NativeAttentionOp` FP32 reference with autograd grads."""

    _validate_reference_inputs(q, k, v, grad_out)
    device = q.device
    with strict_fp32_context(device.type), torch.enable_grad():
        q_fp32 = q.detach().to(torch.float32).requires_grad_(True)
        k_fp32 = k.detach().to(torch.float32).requires_grad_(True)
        v_fp32 = v.detach().to(torch.float32).requires_grad_(True)
        out_bhsd = NativeAttentionOp().forward_fp32(
            q_fp32.transpose(1, 2),
            k_fp32.transpose(1, 2),
            v_fp32.transpose(1, 2),
            causal=causal,
            scale=scale,
        )
        grad_bhsd = grad_out.detach().to(torch.float32).transpose(1, 2)
        dq, dk, dv = torch.autograd.grad(out_bhsd, (q_fp32, k_fp32, v_fp32), grad_bhsd)
        return WanAttentionReferenceResult(
            out=out_bhsd.transpose(1, 2).contiguous(),
            dq=dq,
            dk=dk,
            dv=dv,
        )


def tensor_rms(tensor: torch.Tensor) -> float:
    if tensor.numel() == 0:
        raise ValueError("cannot compute RMS of an empty tensor")
    return float(tensor.detach().float().pow(2).mean().sqrt().item())


def reference_rms(result: WanAttentionReferenceResult) -> dict[str, float]:
    return {
        "out": tensor_rms(result.out),
        "dq": tensor_rms(result.dq),
        "dk": tensor_rms(result.dk),
        "dv": tensor_rms(result.dv),
    }


def check_reference_rms(
    result: WanAttentionReferenceResult,
    *,
    label: str = "",
    rms_range: tuple[float, float] = RMS_RANGE,
    raise_on_error: bool = True,
) -> dict[str, Any]:
    rms = reference_rms(result)
    # A single query over a single key has a one-element softmax whose
    # gradient w.r.t. logits is identically zero, so dQ/dK are exactly zero for
    # any input scaling.  Keep them out of the RMS target range in that case.
    degenerate = {"dq", "dk"} if result.out.size(1) == 1 and result.dk.size(1) == 1 else set()

    def valid(name: str, value: float) -> bool:
        if name in degenerate:
            return math.isfinite(value) and abs(value) <= 1e-12
        return math.isfinite(value) and rms_range[0] <= value <= rms_range[1]

    passed = all(valid(name, value) for name, value in rms.items())
    report = {
        "rms": rms,
        "range": list(rms_range),
        "degenerate": sorted(degenerate),
        "passed": passed,
    }
    if raise_on_error and not passed:
        raise AssertionError(
            f"{label or 'Wan reference'} RMS values {rms} fall outside {rms_range} "
            f"(degenerate={sorted(degenerate)})"
        )
    return report


def _probe_reference_rms(
    q0: torch.Tensor,
    k0: torch.Tensor,
    v0: torch.Tensor,
    g0: torch.Tensor,
    scales: tuple[float, float, float, float],
    *,
    probe_queries: int,
    chunk_size: int,
) -> dict[str, float]:
    aq, ak, c, d = scales
    sq = q0.size(1)
    probe_rows = min(probe_queries, sq)
    q = q0[:1, :probe_rows] * aq
    k = k0[:1] * ak
    v = v0[:1] * c
    g = g0[:1, :probe_rows] * d
    reference = chunked_fp32_attention_reference(
        q,
        k,
        v,
        g,
        chunk_size=min(chunk_size, probe_rows),
        causal=False,
        scale=SCALE,
    )
    rms = reference_rms(reference)
    # dK/dV sum over query rows; probe rows estimate the full tensor's RMS
    # (iid query contributions) scaled by sqrt(Sq / probe_rows).
    if probe_rows < sq:
        extrapolate = math.sqrt(sq / probe_rows)
        rms["dk"] *= extrapolate
        rms["dv"] *= extrapolate
    return rms


_CALIBRATION_CACHE: dict[tuple[Any, ...], tuple[dict[str, float], dict[str, float], int]] = {}


def _calibrate_scales(
    q0: torch.Tensor,
    k0: torch.Tensor,
    v0: torch.Tensor,
    g0: torch.Tensor,
    *,
    cache_key: tuple[Any, ...],
    probe_queries: int,
    chunk_size: int,
) -> tuple[dict[str, float], dict[str, float], int]:
    cached = _CALIBRATION_CACHE.get(cache_key)
    if cached is not None:
        return cached
    sq = q0.size(1)
    skv = k0.size(1)
    degenerate = {"dq", "dk"} if sq == 1 and skv == 1 else set()
    scales = (1.0, 1.0, 1.0, 1.0)
    estimated: dict[str, float] = {}
    iteration = 0
    converged = False
    while iteration < CALIBRATION_MAX_ITERS:
        iteration += 1
        estimated = _probe_reference_rms(
            q0,
            k0,
            v0,
            g0,
            scales,
            probe_queries=probe_queries,
            chunk_size=chunk_size,
        )
        if not all(
            math.isfinite(value)
            and (value == 0.0 if name in degenerate else value > 0.0)
            for name, value in estimated.items()
        ):
            raise RuntimeError(f"Wan FA4 calibration produced invalid RMS {estimated}")
        deviation = max(
            abs(math.log(value))
            for name, value in estimated.items()
            if name not in degenerate
        )
        if deviation <= CALIBRATION_TOLERANCE:
            converged = True
            break
        aq, ak, c, d = scales
        fc = 1.0 / estimated["out"]
        fd = 1.0 / estimated["dv"]
        if degenerate:
            fak = 1.0
            faq = 1.0
        else:
            fak = 1.0 / (estimated["dq"] * fc * fd)
            faq = 1.0 / (estimated["dk"] * fc * fd)
        aq *= faq**CALIBRATION_DAMPING
        ak *= fak**CALIBRATION_DAMPING
        c *= fc**CALIBRATION_DAMPING
        d *= fd**CALIBRATION_DAMPING
        scales = (aq, ak, c, d)
    if not converged:
        deviation = max(
            abs(math.log(value))
            for name, value in estimated.items()
            if name not in degenerate
        )
        if deviation > 0.15:
            raise RuntimeError(
                f"Wan FA4 input calibration did not converge: RMS {estimated}, "
                f"scales {scales}, Sq={sq}"
            )
    result_scales = {"q": scales[0], "k": scales[1], "v": scales[2], "grad_out": scales[3]}
    _CALIBRATION_CACHE[cache_key] = (result_scales, estimated, iteration)
    return result_scales, estimated, iteration


def make_wan_inputs(
    shape: WanAttentionShape,
    *,
    device: torch.device | str,
    seed: int | None = None,
    probe_queries: int = CALIBRATION_PROBE_QUERIES,
    chunk_size: int = CHUNK_SIZE,
) -> WanAttentionInputs:
    """Create deterministic BF16 inputs after FP32 RMS calibration.

    The base tensors are generated in FP32 with a per-shape seed; scales are
    calibrated so the FP32 reference RMS for ``out/dQ/dK/dV`` is near one, and
    only then are the tensors cast to BF16.  Candidate and reference therefore
    consume the same quantized values.
    """

    device = torch.device(device)
    resolved_seed = default_seed(shape) if seed is None else int(seed)
    generator = torch.Generator(device=device)
    generator.manual_seed(resolved_seed)
    sq, skv, heads = shape.q_tokens, shape.kv_tokens, shape.heads
    batch = shape.batch
    q0 = torch.randn(
        (batch, sq, heads, HEAD_DIM), generator=generator, device=device, dtype=torch.float32
    )
    k0 = torch.randn(
        (batch, skv, heads, HEAD_DIM), generator=generator, device=device, dtype=torch.float32
    )
    v0 = torch.randn(
        (batch, skv, heads, HEAD_DIM), generator=generator, device=device, dtype=torch.float32
    )
    g0 = torch.randn(
        (batch, sq, heads, HEAD_DIM), generator=generator, device=device, dtype=torch.float32
    )
    cache_key = (
        shape.kind,
        shape.heads,
        shape.q_tokens,
        shape.kv_tokens,
        shape.batch,
        resolved_seed,
        str(device),
        probe_queries,
    )
    scales, estimated, iterations = _calibrate_scales(
        q0,
        k0,
        v0,
        g0,
        cache_key=cache_key,
        probe_queries=probe_queries,
        chunk_size=chunk_size,
    )
    q = (q0 * scales["q"]).to(torch.bfloat16)
    del q0
    k = (k0 * scales["k"]).to(torch.bfloat16)
    del k0
    v = (v0 * scales["v"]).to(torch.bfloat16)
    del v0
    grad_out = (g0 * scales["grad_out"]).to(torch.bfloat16)
    del g0
    return WanAttentionInputs(
        shape=shape,
        q=q,
        k=k,
        v=v,
        grad_out=grad_out,
        seed=resolved_seed,
        scales=dict(scales),
        calibration_estimated_rms=dict(estimated),
        calibration_iterations=iterations,
    )


def compare_tensor(
    name: str,
    candidate: torch.Tensor,
    reference: torch.Tensor,
    *,
    judgment: str,
    dtype: torch.dtype = torch.bfloat16,
    contract: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare one candidate tensor to an FP32 reference using WS1 limits."""

    resolved_contract = load_contract() if contract is None else contract
    limit = resolve_tolerance(
        resolved_contract,
        judgment=judgment,
        op_class="attention",
        dtype=dtype,
    )
    shape_ok = tuple(candidate.shape) == tuple(reference.shape)
    dtype_ok = candidate.dtype is dtype and reference.dtype is torch.float32
    finite_candidate = bool(torch.isfinite(candidate).all().item())
    finite_reference = bool(torch.isfinite(reference).all().item())
    finite_ok = finite_candidate and finite_reference
    max_abs = float("nan")
    max_rel = float("nan")
    passed = False
    error: str | None = None
    if shape_ok and finite_ok:
        candidate_float = candidate.detach().float()
        reference_float = reference.detach().float()
        difference = (candidate_float - reference_float).abs()
        max_abs = float(difference.max().item())
        max_rel = float((difference / reference_float.abs().clamp_min(1e-12)).max().item())
        try:
            torch.testing.assert_close(
                candidate_float,
                reference_float,
                atol=limit.atol,
                rtol=limit.rtol,
            )
            passed = True
        except AssertionError as exc:
            error = str(exc).splitlines()[0]
        if not dtype_ok and error is None:
            error = f"dtype mismatch: candidate={candidate.dtype}, reference={reference.dtype}"
    elif not shape_ok:
        error = (
            f"shape mismatch: candidate={tuple(candidate.shape)}, "
            f"reference={tuple(reference.shape)}"
        )
    elif not dtype_ok:
        error = f"dtype mismatch: candidate={candidate.dtype}, reference={reference.dtype}"
    else:
        error = (
            f"non-finite values: candidate_finite={finite_candidate}, "
            f"reference_finite={finite_reference}"
        )
    return {
        "name": name,
        "judgment": judgment,
        "max_abs": max_abs,
        "max_rel": max_rel,
        "reference_rms": tensor_rms(reference),
        "candidate_rms": tensor_rms(candidate),
        "atol": limit.atol,
        "rtol": limit.rtol,
        "shape_ok": shape_ok,
        "dtype_ok": dtype_ok,
        "finite": finite_ok,
        "passed": bool(passed and shape_ok and dtype_ok and finite_ok),
        "error": error,
    }


def compare_attention_results(
    candidate: WanAttentionReferenceResult,
    reference: WanAttentionReferenceResult,
    *,
    dtype: torch.dtype = torch.bfloat16,
    contract: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare out/dQ/dK/dV independently with forward/gradient WS1 tiers."""

    resolved_contract = load_contract() if contract is None else contract
    comparisons = {
        "out": compare_tensor(
            "out",
            candidate.out,
            reference.out,
            judgment="forward_accuracy",
            dtype=dtype,
            contract=resolved_contract,
        ),
        "dq": compare_tensor(
            "dq",
            candidate.dq,
            reference.dq,
            judgment="gradient_accuracy",
            dtype=dtype,
            contract=resolved_contract,
        ),
        "dk": compare_tensor(
            "dk",
            candidate.dk,
            reference.dk,
            judgment="gradient_accuracy",
            dtype=dtype,
            contract=resolved_contract,
        ),
        "dv": compare_tensor(
            "dv",
            candidate.dv,
            reference.dv,
            judgment="gradient_accuracy",
            dtype=dtype,
            contract=resolved_contract,
        ),
    }
    return {
        "comparisons": comparisons,
        "passed": all(item["passed"] for item in comparisons.values()),
    }


def bits_equal(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    """Return whether two tensors have identical shapes, dtypes, and raw bytes."""

    if (
        not isinstance(actual, torch.Tensor)
        or not isinstance(expected, torch.Tensor)
        or tuple(actual.shape) != tuple(expected.shape)
        or actual.dtype is not expected.dtype
    ):
        return False
    if actual.numel() == 0:
        return True
    if not (
        torch.isfinite(actual).all().item() and torch.isfinite(expected).all().item()
    ):
        return False
    return torch.equal(
        actual.detach().contiguous().view(torch.uint8),
        expected.detach().contiguous().view(torch.uint8),
    )


def assert_bits_equal(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    name: str = "tensor",
) -> None:
    """Assert raw-bit equality (distinguishing ``+0`` and ``-0``)."""

    if (
        not isinstance(actual, torch.Tensor)
        or not isinstance(expected, torch.Tensor)
    ):
        raise AssertionError(f"{name}: operands must be tensors")
    if tuple(actual.shape) != tuple(expected.shape):
        raise AssertionError(
            f"{name}: shape mismatch {tuple(actual.shape)} vs {tuple(expected.shape)}"
        )
    if actual.dtype is not expected.dtype:
        raise AssertionError(f"{name}: dtype mismatch {actual.dtype} vs {expected.dtype}")
    if actual.numel() == 0:
        return
    if not (
        torch.isfinite(actual).all().item() and torch.isfinite(expected).all().item()
    ):
        raise AssertionError(f"{name}: non-finite values prevent bitwise comparison")
    actual_bytes = actual.detach().contiguous().view(torch.uint8)
    expected_bytes = expected.detach().contiguous().view(torch.uint8)
    if not torch.equal(actual_bytes, expected_bytes):
        mismatch = (actual_bytes != expected_bytes).nonzero()
        first = mismatch[0].tolist() if mismatch.numel() else []
        raise AssertionError(
            f"{name}: raw bits differ at {mismatch.size(0)} byte(s); first index {first}"
        )


def assert_tensor_mapping_bits_equal(
    actual: Mapping[str, torch.Tensor],
    expected: Mapping[str, torch.Tensor],
    *,
    label: str = "",
) -> None:
    if set(actual) != set(expected):
        raise AssertionError(
            f"{label}: tensor keys differ {sorted(actual)} vs {sorted(expected)}"
        )
    for key in sorted(actual):
        assert_bits_equal(
            actual[key],
            expected[key],
            name=f"{label}.{key}" if label else key,
        )


def chunked_reference_parity(
    *,
    device: torch.device | str,
    heads: int = 4,
    shapes: Sequence[tuple[int, int]] = PARITY_SHAPES,
    chunk_size: int = CHUNK_SIZE,
    seed: int = 20261224,
    contract: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare chunked FP32 reference against NativeAttentionOp on small shapes."""

    device = torch.device(device)
    resolved_contract = load_contract() if contract is None else contract
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    results: list[dict[str, Any]] = []
    for sq, skv in shapes:
        q = torch.randn(
            (1, sq, heads, HEAD_DIM), generator=generator, device=device, dtype=torch.float32
        ).to(torch.bfloat16)
        k = torch.randn(
            (1, skv, heads, HEAD_DIM), generator=generator, device=device, dtype=torch.float32
        ).to(torch.bfloat16)
        v = torch.randn(
            (1, skv, heads, HEAD_DIM), generator=generator, device=device, dtype=torch.float32
        ).to(torch.bfloat16)
        grad_out = torch.randn(
            (1, sq, heads, HEAD_DIM), generator=generator, device=device, dtype=torch.float32
        ).to(torch.bfloat16)
        native = native_fp32_attention_reference(q, k, v, grad_out)
        chunked = chunked_fp32_attention_reference(q, k, v, grad_out, chunk_size=chunk_size)
        comparison = compare_attention_results(
            chunked,
            native,
            dtype=torch.float32,
            contract=resolved_contract,
        )
        results.append(
            {
                "kind": "self" if sq == skv else "cross",
                "sq": sq,
                "skv": skv,
                "passed": comparison["passed"],
                "comparisons": comparison["comparisons"],
            }
        )
        del q, k, v, grad_out, native, chunked, comparison
    return {
        "chunk_size": chunk_size,
        "heads": heads,
        "shapes": results,
        "passed": all(item["passed"] for item in results),
    }


def ws1_contract_provenance() -> dict[str, Any]:
    """Return the WS1 precision contract path, version, and content hash."""

    contract_path = Path(numerical_contract._CONTRACT_PATH)
    contract = load_contract(contract_path)
    return {
        "path": str(contract_path),
        "version": str(contract.get("version")),
        "sha256": hashlib.sha256(contract_path.read_bytes()).hexdigest(),
    }


__all__ = [
    "CALIBRATION_DAMPING",
    "CALIBRATION_MAX_ITERS",
    "CALIBRATION_PROBE_QUERIES",
    "CALIBRATION_TOLERANCE",
    "CHUNK_SIZE",
    "CONTRACT",
    "HEAD_DIM",
    "LEGAL_HEADS",
    "PARITY_SHAPES",
    "QUALIFY_SHAPES",
    "RMS_RANGE",
    "SCALE",
    "WanAttentionInputs",
    "WanAttentionReferenceResult",
    "WanAttentionShape",
    "assert_bits_equal",
    "assert_tensor_mapping_bits_equal",
    "bits_equal",
    "check_reference_rms",
    "chunked_fp32_attention_reference",
    "chunked_reference_parity",
    "compare_attention_results",
    "compare_tensor",
    "default_seed",
    "make_wan_inputs",
    "native_fp32_attention_reference",
    "reference_rms",
    "strict_fp32_context",
    "tensor_rms",
    "ws1_contract_provenance",
]
