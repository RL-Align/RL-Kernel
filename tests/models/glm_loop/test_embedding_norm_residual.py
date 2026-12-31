# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""GLM-5.4 embedding / RMSNorm / residual / LoRA-adapter boundary tests (RFC #1388 row 12).

The tests are self-contained (row 04 fixture is not required). Reduced
dimensions exercise the logical-key/layout/cast contracts on CPU and at GLM
width; real-vocab/real-hidden checks are marked for CUDA/SM90 and skip cleanly
when no accelerator or extension is present.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import pytest
import torch

from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.glm_loop import embedding_norm_residual as glm_mod
from rl_engine.models.glm_loop.embedding_norm_residual import (
    GLM54_HIDDEN_SIZE,
    GLM54_LORA_ALPHA,
    GLM54_LORA_RANK,
    GLM54_RMS_NORM_EPS,
    GLM54_SPEC,
    GLM54_VOCAB_SIZE,
    Glm54NormResidualSpec,
    glm54_canonical_embedding,
    glm54_canonical_rms_norm,
    glm54_embedding,
    glm54_layer_shell,
    glm54_residual_add,
    glm54_rms_norm,
    validate_logical_keys,
)
from rl_engine.ops.autograd.canonical_backward import canonical_backward_session
from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32
from rl_engine.reference.embedding.embedding import NativeEmbeddingOp
from rl_engine.reference.norm.rms_norm import NativeRMSNormOp, shape_invariant_rstd
from rl_engine.validation.operators.elementwise_inventory import ELEMENTWISE_INVENTORY
from rl_engine.validation.operators.gradient_adapters import GRADIENT_ADAPTERS, get_adapter

_CONTRACT = load_contract()
_TINY_H = 64
_TINY_V = 128
_TINY_SPEC = Glm54NormResidualSpec(
    hidden_size=_TINY_H, vocab_size=_TINY_V, rms_norm_eps=GLM54_RMS_NORM_EPS
)
_SEQLENS = (7, 13)
_N_ACTIVE = sum(_SEQLENS)
_PAD_PLACEHOLDER_ID = _TINY_V - 1  # reduced placeholder until row 04 fixture lands
_GLM54_PAD_TOKEN_ID = 154820  # official config pad_token_id; row 04 pending
_GLM54_EOS_TOKEN_IDS = (154820, 154827, 154829)


def _has_cuda() -> bool:
    return torch.cuda.is_available()


def _has_cuda_rmsnorm() -> bool:
    return (
        torch.cuda.is_available()
        and _EXT_AVAILABLE
        and _C is not None
        and hasattr(_C, "rmsnorm_forward")
        and hasattr(_C, "rmsnorm_backward_dx")
    )


def _has_sm90_embedding() -> bool:
    if not (
        torch.cuda.is_available()
        and _EXT_AVAILABLE
        and _C is not None
        and hasattr(_C, "embedding_sm90_forward")
        and hasattr(_C, "embedding_sm90_forward_fp32")
    ):
        return False
    try:
        return torch.cuda.get_device_capability()[0] == 9
    except Exception:
        return False


requires_cuda = pytest.mark.skipif(not _has_cuda(), reason="CUDA is required")
requires_cuda_rmsnorm = pytest.mark.skipif(
    not _has_cuda_rmsnorm(), reason="CUDA RMSNorm extension is not available"
)
requires_sm90_embedding = pytest.mark.skipif(
    not _has_sm90_embedding(), reason="Hopper SM90 embedding extension is not available"
)


@contextmanager
def _tf32_disabled():
    previous_mm = torch.backends.cuda.matmul.allow_tf32
    previous_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_mm
        torch.backends.cudnn.allow_tf32 = previous_cudnn


def _randn(
    shape: tuple[int, ...],
    *,
    seed: int,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
):
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    return torch.randn(shape, generator=gen, device=dev, dtype=dtype)


def _rand_bf16(shape: tuple[int, ...], *, seed: int, device: torch.device | str = "cpu"):
    return _randn(shape, seed=seed, device=device).to(torch.bfloat16)


def _raw_equal(left: torch.Tensor, right: torch.Tensor) -> bool:
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    if left.dtype == torch.bfloat16:
        return torch.equal(
            left.contiguous().view(torch.int16), right.contiguous().view(torch.int16)
        )
    if left.dtype == torch.float32:
        return torch.equal(
            left.contiguous().view(torch.int32), right.contiguous().view(torch.int32)
        )
    if left.dtype == torch.float64:
        return torch.equal(
            left.contiguous().view(torch.int64), right.contiguous().view(torch.int64)
        )
    return torch.equal(left, right)


def _assert_raw_equal(left: torch.Tensor, right: torch.Tensor) -> None:
    assert _raw_equal(left, right), "tensor contents are not bitwise equal"


def _accuracy(
    candidate: torch.Tensor,
    reference: torch.Tensor,
    *,
    judgment: str,
    op_class: str,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    spec = resolve_tolerance(
        _CONTRACT,
        judgment=judgment,
        op_class=op_class,
        dtype=dtype,
    )
    cand = candidate.double()
    ref = reference.double()
    if tuple(cand.shape) != tuple(ref.shape):
        return {
            "passed": False,
            "max_abs": float("inf"),
            "mean_abs": float("inf"),
            "max_rel": float("inf"),
            "atol": spec.atol,
            "rtol": spec.rtol,
        }
    abs_err = (cand - ref).abs()
    if abs_err.numel() == 0:
        max_abs = mean_abs = max_rel = 0.0
    else:
        max_abs = float(abs_err.max().item())
        mean_abs = float(abs_err.mean().item())
        max_rel = float((abs_err / ref.abs().clamp_min(1e-12)).max().item())
    passed = bool(torch.allclose(cand, ref, atol=spec.atol, rtol=spec.rtol))
    return {
        "passed": passed,
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "max_rel": max_rel,
        "atol": spec.atol,
        "rtol": spec.rtol,
    }


def _assert_accuracy(
    candidate: torch.Tensor,
    reference: torch.Tensor,
    *,
    judgment: str,
    op_class: str,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    report = _accuracy(
        candidate,
        reference,
        judgment=judgment,
        op_class=op_class,
        dtype=dtype,
    )
    assert report["passed"], report
    return report


# --------------------------------------------------------------------------- #
# Logical layouts: canonical / packed / padded_left / padded_right / permuted /
# chunked for the same logical token set.
# --------------------------------------------------------------------------- #


def _logical_keys_2d() -> torch.Tensor:
    rows = []
    for sample, length in enumerate(_SEQLENS):
        for pos in range(length):
            rows.append([sample, pos])
    return torch.tensor(rows, dtype=torch.long)


@dataclass(frozen=True)
class _Layout:
    name: str
    shape: tuple[int, ...]
    ids: torch.Tensor
    keys: torch.Tensor
    hidden: torch.Tensor
    dy: torch.Tensor
    chunks: tuple[tuple[int, int], ...]
    cu_seqlens: tuple[int, ...] | None = None


def _layout_total(layout: _Layout) -> int:
    total = 1
    for dim in layout.shape:
        total *= int(dim)
    return total


def _flat_keys(keys: torch.Tensor) -> torch.Tensor:
    return keys.reshape(-1, keys.shape[-1])


def _flat_leading(tensor: torch.Tensor, leading_shape: tuple[int, ...]) -> torch.Tensor:
    total = 1
    for dim in leading_shape:
        total *= int(dim)
    return tensor.reshape(total, *tensor.shape[len(leading_shape) :])


def _ids_for_keys(keys: torch.Tensor, vocab_size: int) -> torch.Tensor:
    # Small modulus forces duplicate token ids so canonical gather-add is tested.
    active = keys[..., 0] >= 0
    modulus = max(1, vocab_size // 4)
    active_ids = (keys[..., 0] * 29 + keys[..., 1] * 17 + 5) % modulus
    pad = torch.full_like(keys[..., 0], min(_PAD_PLACEHOLDER_ID, vocab_size - 1))
    return torch.where(active, active_ids, pad)


def _rows_for_keys(
    keys: torch.Tensor, hidden_size: int, *, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    trailing_shape = (hidden_size,)
    hidden_rows: list[torch.Tensor] = []
    dy_rows: list[torch.Tensor] = []
    flat = keys.reshape(-1, keys.shape[-1]).tolist()
    for index, key in enumerate(flat):
        if key[0] < 0:
            gen = torch.Generator().manual_seed(seed + 70001 + index)
            hidden_row = torch.randn(hidden_size, generator=gen, dtype=torch.float32).to(
                torch.bfloat16
            )
            dy_row = torch.zeros(hidden_size, dtype=torch.bfloat16)
        else:
            gen = torch.Generator().manual_seed(seed + key[0] * 1009 + key[1])
            hidden_row = torch.randn(hidden_size, generator=gen, dtype=torch.float32).to(
                torch.bfloat16
            )
            gen_dy = torch.Generator().manual_seed(seed + 50000 + key[0] * 1009 + key[1])
            dy_row = torch.randn(hidden_size, generator=gen_dy, dtype=torch.float32).to(
                torch.bfloat16
            )
        hidden_rows.append(hidden_row)
        dy_rows.append(dy_row)
    leading = tuple(keys.shape[:-1])
    return (
        torch.stack(hidden_rows).reshape(*leading, *trailing_shape),
        torch.stack(dy_rows).reshape(*leading, *trailing_shape),
    )


def _build_layout(
    name: str,
    keys: torch.Tensor,
    *,
    hidden_size: int,
    vocab_size: int,
    chunks: tuple[tuple[int, int], ...] | None = None,
    cu_seqlens: tuple[int, ...] | None = None,
) -> _Layout:
    shape = tuple(keys.shape[:-1])
    total = 1
    for dim in shape:
        total *= int(dim)
    ids = _ids_for_keys(keys, vocab_size)
    hidden, dy = _rows_for_keys(keys, hidden_size, seed=20261224)
    return _Layout(
        name=name,
        shape=shape,
        ids=ids,
        keys=keys,
        hidden=hidden,
        dy=dy,
        chunks=((0, total),) if chunks is None else chunks,
        cu_seqlens=cu_seqlens,
    )


def _make_layouts(hidden_size: int = _TINY_H, vocab_size: int = _TINY_V) -> dict[str, _Layout]:
    base_keys = _logical_keys_2d()

    layouts: dict[str, _Layout] = {}
    layouts["canonical"] = _build_layout(
        "canonical",
        base_keys,
        hidden_size=hidden_size,
        vocab_size=vocab_size,
    )
    layouts["packed"] = _build_layout(
        "packed",
        base_keys,
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        cu_seqlens=(0, _SEQLENS[0], _N_ACTIVE),
    )

    padded_len = 16
    for side in ("padded_right", "padded_left"):
        keys = torch.full((2, padded_len, 2), -1, dtype=torch.long)
        for sample, length in enumerate(_SEQLENS):
            start = 0 if side == "padded_right" else padded_len - length
            for pos in range(length):
                keys[sample, start + pos] = torch.tensor([sample, pos], dtype=torch.long)
        layouts[side] = _build_layout(side, keys, hidden_size=hidden_size, vocab_size=vocab_size)

    perm = torch.randperm(_N_ACTIVE, generator=torch.Generator().manual_seed(2024))
    assert not torch.equal(perm, torch.arange(_N_ACTIVE))
    layouts["permuted"] = _build_layout(
        "permuted",
        base_keys.index_select(0, perm),
        hidden_size=hidden_size,
        vocab_size=vocab_size,
    )
    layouts["chunked"] = _build_layout(
        "chunked",
        base_keys,
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        chunks=((0, 5), (5, _N_ACTIVE)),
    )
    return layouts


def _map_active_flat(
    values: torch.Tensor, keys_flat: torch.Tensor
) -> dict[tuple[int, int], torch.Tensor]:
    assert values.shape[0] == keys_flat.shape[0]
    result: dict[tuple[int, int], torch.Tensor] = {}
    for index, key in enumerate(keys_flat.tolist()):
        if key[0] >= 0:
            result[(int(key[0]), int(key[1]))] = values[index].detach()
    return result


def _active_map_from_layout(
    layout: _Layout, values: torch.Tensor
) -> dict[tuple[int, int], torch.Tensor]:
    flat = _flat_leading(values, layout.shape)
    return _map_active_flat(flat, _flat_keys(layout.keys))


def _assert_maps_bitwise_equal(
    reference: dict[tuple[int, int], torch.Tensor],
    candidate: dict[tuple[int, int], torch.Tensor],
    *,
    label: str,
) -> tuple[int, int]:
    assert set(reference) == set(candidate), f"{label}: key sets differ"
    mismatches = 0
    for key in sorted(reference):
        if not _raw_equal(reference[key], candidate[key]):
            mismatches += 1
    assert mismatches == 0, f"{label}: {mismatches}/{len(reference)} mismatches"
    return len(reference), mismatches


def _logical_sort_order(keys: torch.Tensor) -> torch.Tensor:
    keys = keys.reshape(-1, keys.shape[-1])
    order = torch.arange(keys.shape[0], device=keys.device)
    for column in range(keys.shape[-1] - 1, -1, -1):
        values = keys.index_select(0, order)[:, column]
        order = order.index_select(0, torch.argsort(values, stable=True))
    return order


def _rmsnorm_dw_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    dy: torch.Tensor,
    keys: torch.Tensor,
    *,
    eps: float = GLM54_RMS_NORM_EPS,
) -> torch.Tensor:
    x_f = x.reshape(-1, x.shape[-1]).float()
    dy_f = dy.reshape(-1, dy.shape[-1]).float()
    keys_2d = keys.reshape(-1, keys.shape[-1])
    active = keys_2d[:, 0] >= 0
    rstd = shape_invariant_rstd(x_f, float(eps))
    contributions = dy_f * x_f * rstd.unsqueeze(-1)
    contributions = contributions[active]
    active_keys = keys_2d[active]
    order = _logical_sort_order(active_keys)
    ordered = contributions.index_select(0, order)
    return reduce_rows_fp32(ordered).to(weight.dtype)


def _embedding_dweight_reference(
    ids: torch.Tensor,
    dy: torch.Tensor,
    keys: torch.Tensor,
    *,
    vocab_size: int,
    hidden_size: int,
    weight_dtype: torch.dtype,
) -> torch.Tensor:
    ids = ids.reshape(-1).to(torch.long)
    dy = dy.reshape(ids.numel(), hidden_size).float()
    keys_2d = keys.reshape(-1, keys.shape[-1])
    active = keys_2d[:, 0] >= 0
    ids = ids[active]
    dy = dy[active]
    active_keys = keys_2d[active]
    order = _logical_sort_order(active_keys)
    ids = ids.index_select(0, order)
    dy = dy.index_select(0, order)
    out = torch.zeros((vocab_size, hidden_size), dtype=torch.float32)
    if ids.numel() == 0:
        return out.to(weight_dtype)
    order_id = torch.argsort(ids, stable=True)
    ids_sorted = ids.index_select(0, order_id)
    dy_sorted = dy.index_select(0, order_id)
    unique_ids, counts = torch.unique_consecutive(ids_sorted, return_counts=True)
    max_count = int(counts.max().item())
    starts = torch.cumsum(counts, dim=0) - counts
    for group in range(int(unique_ids.shape[0])):
        start = int(starts[group].item())
        count = int(counts[group].item())
        acc = dy_sorted[start]
        for slot in range(1, count):
            acc = acc + dy_sorted[start + slot]
        if count < max_count:
            # Reproduce the sorted-segment reducer's padded +0.0 signed-zero rule.
            acc = acc + 0.0
        out[int(unique_ids[group].item())] = acc
    return out.to(weight_dtype)


# --------------------------------------------------------------------------- #
# Independent staged FP64/FP32 references and the pure-PyTorch LoRA oracle.
# --------------------------------------------------------------------------- #


class _Bf16RoundFunction(torch.autograd.Function):
    """Model a BF16 storage boundary in the FP64/FP32 reference.

    Forward rounds to BF16; the default backward cast returns the upstream
    gradient converted to the pre-cast dtype (and, at BF16 tensor boundaries,
    its BF16 representation), matching the documented cast-VJP contract. With
    ``round_grad=False`` the boundary is forward-only and the backward keeps
    the upstream gradient in the reference dtype.
    """

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, round_grad: bool = True) -> torch.Tensor:
        ctx.round_grad = round_grad
        return x.detach().to(torch.bfloat16).to(x.dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:
        if not ctx.round_grad:
            return grad_output, None
        return grad_output.to(torch.bfloat16).to(grad_output.dtype), None


def _bf16_ste(x: torch.Tensor, *, round_grad: bool = True) -> torch.Tensor:
    return _Bf16RoundFunction.apply(x, round_grad)


def _ref_norm64(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    # Candidate RMSNorm inputs are BF16 tensors and PyTorch casts each
    # consumer's backward edge to the input dtype; model that per-edge BF16
    # gradient boundary while keeping plain FP32/FP64 reductions.
    x = _bf16_ste(x)
    rstd = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + float(eps))
    return _bf16_ste((x * rstd) * weight)


def _ref_residual64(hidden: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    return _bf16_ste(hidden + delta)


def _ref_lora64(
    x: torch.Tensor,
    base_weight: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    alpha: float = float(GLM54_LORA_ALPHA),
) -> torch.Tensor:
    # The BF16 input edge rounds each consumer's backward gradient to BF16
    # (matching PyTorch's cast of a custom Function's FP32 input gradient);
    # the forward BF16 storage boundaries stay y_base/h/y, and ``dh`` stays
    # FP32/FP64 internally (Option A / dsv4-lora-v1).
    x = _bf16_ste(x)
    scale = float(alpha) / float(a.shape[0])
    y_base = _bf16_ste(x @ base_weight.t())
    # Option A: ``h`` is BF16 in the forward, but the backward keeps ``dh``
    # in FP32 (FP64 for the CPU reference) without a BF16 round, matching the
    # ``dsv4-lora-v1`` CUDA contract. Row 27 owns the final GLM LoRA gradient
    # contract; Native Miles rounds ``dh`` through BF16 autograd.
    h = _bf16_ste(x @ a.t(), round_grad=False)
    delta = (h @ b.t()) * scale
    return _bf16_ste(y_base + delta)


def _swiglu_stub(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return (torch.nn.functional.silu(gate.float()) * up.float()).to(torch.bfloat16)


def _ref_swiglu64(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return _bf16_ste(torch.nn.functional.silu(gate) * up)


class _StagedLoraFunction(torch.autograd.Function):
    """Pinned §4.1 LoRA forward/backward, pure PyTorch (no DeepGEMM)."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        base_weight: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        alpha: float,
    ) -> torch.Tensor:
        y_base = (x.float() @ base_weight.float().t()).to(torch.bfloat16)
        h = (x.float() @ a.float().t()).to(torch.bfloat16)
        delta = (h.float() @ b.float().t()) * (float(alpha) / float(a.shape[0]))
        y = (y_base.float() + delta).to(torch.bfloat16)
        ctx.save_for_backward(x, base_weight, a, b, h)
        ctx.alpha = float(alpha)
        return y

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:
        x, base_weight, a, b, h = ctx.saved_tensors
        g = grad_output.contiguous().float()
        scale = ctx.alpha / float(a.shape[0])
        dd = scale * g
        db = dd.t() @ h.float()
        dh = dd @ b.float()
        da = dh.t() @ x.float()
        dx = g @ base_weight.float() + dh @ a.float()
        dbase = (g.t() @ x.float()) if ctx.needs_input_grad[1] else None
        return dx, dbase, da, db, None


def _staged_lora(
    x: torch.Tensor,
    base_weight: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    rank: int = GLM54_LORA_RANK,
    alpha: float = float(GLM54_LORA_ALPHA),
) -> torch.Tensor:
    for name, tensor in (("x", x), ("base_weight", base_weight), ("a", a), ("b", b)):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a Tensor")
        if tensor.dtype != torch.bfloat16:
            raise TypeError(f"{name} must be BF16, got {tensor.dtype}")
    if x.ndim != 2 or base_weight.ndim != 2 or a.ndim != 2 or b.ndim != 2:
        raise ValueError("LoRA tensors must be 2D")
    if int(a.shape[0]) != int(rank) or int(b.shape[1]) != int(a.shape[0]):
        raise ValueError(f"LoRA rank mismatch: A={tuple(a.shape)}, B={tuple(b.shape)}")
    if float(alpha) != float(GLM54_LORA_ALPHA):
        raise ValueError(f"GLM-5.4 LoRA requires alpha={GLM54_LORA_ALPHA}, got {alpha}")
    expected_base = (int(b.shape[0]), int(a.shape[1]))
    if tuple(base_weight.shape) != expected_base:
        raise ValueError(
            f"base_weight shape {tuple(base_weight.shape)} != expected {expected_base}"
        )
    if int(x.shape[-1]) != int(a.shape[1]):
        raise ValueError(f"x width {int(x.shape[-1])} != LoRA in_features {int(a.shape[1])}")
    return _StagedLoraFunction.apply(x, base_weight, a, b, float(alpha))


def _staged_linear_base(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return (x.float() @ weight.float().t()).to(torch.bfloat16)


def _ref_linear_base64(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return _bf16_ste(x @ weight.t())


def _anchor_stage_reference(
    candidate_stage: torch.Tensor, reference_stage: torch.Tensor
) -> torch.Tensor:
    """Return a reference tensor whose forward value is the candidate stage output.

    The candidate stage is stored in BF16; cast it to the reference dtype for the
    forward value.  ``reference_stage - reference_stage.detach()`` is zero in the
    forward and has identity backward, so the reference's own autograd/analytic
    gradient still flows through this replacement unchanged.
    """
    candidate_value = candidate_stage.detach().to(torch.bfloat16).to(reference_stage.dtype)
    return candidate_value + (reference_stage - reference_stage.detach())


def _assert_stage_forward_accuracy(
    stage: str,
    candidate: torch.Tensor,
    reference: torch.Tensor,
    *,
    context: str,
    op_class: str,
) -> dict[str, Any]:
    report = _accuracy(
        candidate.detach().cpu(),
        reference.detach().cpu(),
        judgment="forward_accuracy",
        op_class=op_class,
    )
    if not report["passed"]:
        cand = candidate.detach().to(torch.float64).cpu()
        ref = reference.detach().to(torch.float64).cpu()
        detail = (
            f"context={context!r} stage={stage!r} judgment='forward_accuracy' "
            f"op_class={op_class!r} max_abs={report['max_abs']!r} "
            f"max_rel={report['max_rel']!r} atol={report['atol']!r} "
            f"rtol={report['rtol']!r}"
        )
        if tuple(cand.shape) == tuple(ref.shape) and cand.numel() > 0:
            diff = (cand - ref).abs()
            flat_index = int(diff.reshape(-1).argmax().item())
            coord: list[int] = []
            remaining = flat_index
            for size in reversed(cand.shape):
                coord.append(remaining % int(size))
                remaining //= int(size)
            coord_tuple = tuple(reversed(coord))
            cand_value = float(cand.reshape(-1)[flat_index].item())
            ref_value = float(ref.reshape(-1)[flat_index].item())
            abs_error = float(diff.reshape(-1)[flat_index].item())
            threshold = float(report["atol"]) + float(report["rtol"]) * abs(ref_value)
            detail += (
                f" worst_index={coord_tuple} candidate={cand_value!r} "
                f"reference={ref_value!r} abs_error={abs_error!r} "
                f"threshold={threshold!r}"
            )
        else:
            detail += (
                f" candidate_shape={tuple(candidate.shape)} "
                f"reference_shape={tuple(reference.shape)}"
            )
        raise AssertionError(f"{detail}")

    return report


def _apply_stage_anchor(
    stage: str,
    candidate_stages: dict[str, torch.Tensor] | None,
    reference_stage: torch.Tensor,
    *,
    op_class: str,
    context: str,
    stage_reports: dict[str, dict[str, Any]] | None,
) -> torch.Tensor:
    if candidate_stages is None:
        return reference_stage
    if stage not in candidate_stages:
        raise AssertionError(f"{context}: missing candidate stage {stage!r} for anchoring")
    candidate = candidate_stages[stage]
    report = _assert_stage_forward_accuracy(
        stage,
        candidate,
        reference_stage,
        context=context,
        op_class=op_class,
    )
    if stage_reports is not None:
        stage_reports[stage] = report
    return _anchor_stage_reference(candidate, reference_stage)


def _lora_params(
    out_features: int,
    in_features: int,
    *,
    seed: int,
    rank: int = GLM54_LORA_RANK,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    base = _rand_bf16((out_features, in_features), seed=seed, device=device)
    a = _rand_bf16((rank, in_features), seed=seed + 1, device=device)
    b = _rand_bf16((out_features, rank), seed=seed + 2, device=device)
    return base, a, b


# --------------------------------------------------------------------------- #
# Shared runners for layout/canonical tests.
# --------------------------------------------------------------------------- #


def _embedding_forward_map(
    layout: _Layout, weight: torch.Tensor, spec: Glm54NormResidualSpec
) -> dict[tuple[int, int], torch.Tensor]:
    total = _layout_total(layout)
    if layout.chunks == ((0, total),):
        output = glm54_embedding(layout.ids, weight, spec=spec)
        return _active_map_from_layout(layout, output)
    ids_flat = layout.ids.reshape(-1)
    result: dict[tuple[int, int], torch.Tensor] = {}
    keys_flat = _flat_keys(layout.keys)
    for start, end in layout.chunks:
        part = glm54_embedding(ids_flat[start:end], weight, spec=spec)
        result.update(_map_active_flat(part, keys_flat[start:end]))
    return result


def _canonical_embedding_layout(
    layout: _Layout,
    weight: torch.Tensor,
    spec: Glm54NormResidualSpec,
    *,
    chunks: tuple[tuple[int, int], ...] | None = None,
) -> tuple[dict[tuple[int, int], torch.Tensor], torch.Tensor]:
    ids_flat = layout.ids.reshape(-1)
    keys_flat = _flat_keys(layout.keys)
    dy_flat = layout.dy.reshape(-1, layout.dy.shape[-1])
    spans = layout.chunks if chunks is None else chunks
    weight_leaf = weight.detach().clone().requires_grad_(True)
    result: dict[tuple[int, int], torch.Tensor] = {}
    outputs: list[torch.Tensor] = []
    grads: list[torch.Tensor] = []
    with canonical_backward_session() as session:
        for start, end in spans:
            output = glm54_canonical_embedding(
                ids_flat[start:end],
                weight_leaf,
                keys_flat[start:end],
                spec=spec,
            )
            result.update(_map_active_flat(output, keys_flat[start:end]))
            outputs.append(output)
            grads.append(dy_flat[start:end])
        torch.autograd.backward(outputs, grads)
        session.validate_complete()
    assert weight_leaf.grad is not None
    return result, weight_leaf.grad.detach()


def _rms_norm_forward_map(
    layout: _Layout, weight: torch.Tensor, spec: Glm54NormResidualSpec
) -> dict[tuple[int, int], torch.Tensor]:
    total = _layout_total(layout)
    if layout.chunks == ((0, total),):
        output = glm54_rms_norm(layout.hidden, weight, eps=spec.rms_norm_eps, spec=spec)
        return _active_map_from_layout(layout, output)
    hidden_flat = layout.hidden.reshape(-1, layout.hidden.shape[-1])
    keys_flat = _flat_keys(layout.keys)
    result: dict[tuple[int, int], torch.Tensor] = {}
    for start, end in layout.chunks:
        part = glm54_rms_norm(hidden_flat[start:end], weight, eps=spec.rms_norm_eps, spec=spec)
        result.update(_map_active_flat(part, keys_flat[start:end]))
    return result


def _rms_norm_grad_map(
    layout: _Layout, weight: torch.Tensor, spec: Glm54NormResidualSpec
) -> dict[tuple[int, int], torch.Tensor]:
    total = _layout_total(layout)
    hidden_leaf = layout.hidden.detach().clone().requires_grad_(True)
    weight_leaf = weight.detach().clone().requires_grad_(True)
    keys_flat = _flat_keys(layout.keys)
    if layout.chunks == ((0, total),):
        output = glm54_rms_norm(hidden_leaf, weight_leaf, eps=spec.rms_norm_eps, spec=spec)
        output.backward(layout.dy)
        hidden_grad = hidden_leaf.grad
        assert hidden_grad is not None
        return _active_map_from_layout(layout, hidden_grad)
    hidden_flat = layout.hidden.reshape(-1, layout.hidden.shape[-1])
    hidden_leaf = hidden_flat.detach().clone().requires_grad_(True)
    dy_flat = layout.dy.reshape(-1, layout.dy.shape[-1])
    outputs = []
    grads = []
    for start, end in layout.chunks:
        outputs.append(
            glm54_rms_norm(
                hidden_leaf[start:end],
                weight_leaf,
                eps=spec.rms_norm_eps,
                spec=spec,
            )
        )
        grads.append(dy_flat[start:end])
    torch.autograd.backward(outputs, grads)
    assert hidden_leaf.grad is not None
    result: dict[tuple[int, int], torch.Tensor] = {}
    for start, end in layout.chunks:
        result.update(_map_active_flat(hidden_leaf.grad[start:end], keys_flat[start:end]))
    return result


def _canonical_rms_layout(
    layout: _Layout,
    spec: Glm54NormResidualSpec,
    *,
    weight_dtype: torch.dtype = torch.bfloat16,
    weight_seed: int = 901,
    parameter_id: str = "layer0.input_layernorm",
    keys_flat_override: torch.Tensor | None = None,
    chunks: tuple[tuple[int, int], ...] | None = None,
) -> dict[str, Any]:
    hidden_size = spec.hidden_size
    total = _layout_total(layout)
    if weight_dtype == torch.bfloat16:
        weight = _rand_bf16((hidden_size,), seed=weight_seed)
    else:
        weight = _randn((hidden_size,), seed=weight_seed, dtype=weight_dtype)
    weight_leaf = weight.detach().clone().requires_grad_(True)
    x_flat = layout.hidden.reshape(total, hidden_size)
    x_leaf = x_flat.detach().clone().requires_grad_(True)
    keys_flat = _flat_keys(layout.keys)
    if keys_flat_override is not None:
        keys_flat = keys_flat_override
    dy_flat = layout.dy.reshape(total, hidden_size)
    spans = layout.chunks if chunks is None else chunks
    output_map: dict[tuple[int, int], torch.Tensor] = {}
    dx_map: dict[tuple[int, int], torch.Tensor] = {}
    with canonical_backward_session() as session:
        outputs: list[torch.Tensor] = []
        grads: list[torch.Tensor] = []
        for start, end in spans:
            output = glm54_canonical_rms_norm(
                x_leaf[start:end],
                weight_leaf,
                keys_flat[start:end],
                eps=spec.rms_norm_eps,
                spec=spec,
                parameter_id=parameter_id,
            )
            output_map.update(_map_active_flat(output, keys_flat[start:end]))
            outputs.append(output)
            grads.append(dy_flat[start:end])
        torch.autograd.backward(outputs, grads)
        session.validate_complete()
    assert x_leaf.grad is not None and weight_leaf.grad is not None
    for start, end in spans:
        dx_map.update(_map_active_flat(x_leaf.grad[start:end], keys_flat[start:end]))
    return {
        "output": output_map,
        "dx": dx_map,
        "dw": weight_leaf.grad.detach(),
    }


def _shell_canonical_layout(
    layout: _Layout,
    spec: Glm54NormResidualSpec,
    *,
    input_seed: int = 401,
    post_seed: int = 402,
    hidden_override: torch.Tensor | None = None,
    dy_override: torch.Tensor | None = None,
    parameter_ids: tuple[str, str] = (
        "layer0.input_layernorm",
        "layer0.post_attention_layernorm",
    ),
) -> dict[str, Any]:
    hidden_size = spec.hidden_size
    total = _layout_total(layout)
    hidden = layout.hidden if hidden_override is None else hidden_override
    dy = layout.dy if dy_override is None else dy_override
    hidden_flat = hidden.reshape(total, hidden_size).detach().clone().requires_grad_(True)
    dy_flat = dy.reshape(total, hidden_size)
    keys_flat = _flat_keys(layout.keys)
    weight_in = _rand_bf16((hidden_size,), seed=input_seed).requires_grad_(True)
    weight_post = _rand_bf16((hidden_size,), seed=post_seed).requires_grad_(True)

    def attn_fn(value: torch.Tensor) -> torch.Tensor:
        return (value.float() * 0.5 + 0.25).to(torch.bfloat16)

    def mlp_fn(value: torch.Tensor) -> torch.Tensor:
        return (value.float() * -0.25 + 0.5).to(torch.bfloat16)

    outputs: list[torch.Tensor] = []
    grads: list[torch.Tensor] = []
    output_map: dict[tuple[int, int], torch.Tensor] = {}
    with canonical_backward_session() as session:
        if layout.chunks == ((0, total),):
            if tuple(layout.shape) == (total,):
                hidden_arg = hidden_flat
                keys_arg = keys_flat
                grad_arg = dy_flat
            else:
                hidden_arg = hidden_flat.view(*layout.shape, hidden_size)
                keys_arg = layout.keys
                grad_arg = dy_flat.view(*layout.shape, hidden_size)
            output = glm54_layer_shell(
                hidden_arg,
                input_norm_weight=weight_in,
                post_norm_weight=weight_post,
                attn_fn=attn_fn,
                mlp_fn=mlp_fn,
                logical_keys=keys_arg,
                norm_parameter_ids=parameter_ids,
                spec=spec,
            )
            output_map.update(_active_map_from_layout(layout, output.detach()))
            outputs.append(output)
            grads.append(grad_arg)
        else:
            for start, end in layout.chunks:
                output = glm54_layer_shell(
                    hidden_flat[start:end],
                    input_norm_weight=weight_in,
                    post_norm_weight=weight_post,
                    attn_fn=attn_fn,
                    mlp_fn=mlp_fn,
                    logical_keys=keys_flat[start:end],
                    norm_parameter_ids=parameter_ids,
                    spec=spec,
                )
                output_map.update(_map_active_flat(output.detach(), keys_flat[start:end]))
                outputs.append(output)
                grads.append(dy_flat[start:end])
        torch.autograd.backward(outputs, grads)
        session.validate_complete()
    assert hidden_flat.grad is not None
    assert weight_in.grad is not None and weight_post.grad is not None
    dx_map = _map_active_flat(hidden_flat.grad, keys_flat)
    return {
        "output": output_map,
        "dx": dx_map,
        "dw_in": weight_in.grad.detach(),
        "dw_post": weight_post.grad.detach(),
    }


# --------------------------------------------------------------------------- #
# Constants / spec contract.
# --------------------------------------------------------------------------- #


def test_glm54_constants_and_spec_contract() -> None:
    assert GLM54_HIDDEN_SIZE == 6144
    assert GLM54_VOCAB_SIZE == 154880
    assert GLM54_RMS_NORM_EPS == 1e-5
    assert GLM54_LORA_RANK == 16
    assert GLM54_LORA_ALPHA == 32
    assert GLM54_SPEC.hidden_size == 6144
    assert GLM54_SPEC.vocab_size == 154880
    assert GLM54_SPEC.rms_norm_eps == 1e-5
    assert _TINY_SPEC.hidden_size == _TINY_H
    with pytest.raises(ValueError):
        Glm54NormResidualSpec(hidden_size=0)
    with pytest.raises(ValueError):
        Glm54NormResidualSpec(vocab_size=0)
    with pytest.raises(ValueError):
        Glm54NormResidualSpec(rms_norm_eps=float("nan"))
    with pytest.raises(ValueError):
        Glm54NormResidualSpec(rms_norm_eps=0.0)
    with pytest.raises(TypeError):
        Glm54NormResidualSpec(hidden_size=True)


# --------------------------------------------------------------------------- #
# A1 - Embedding lookup.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_glm54_embedding_forward_bitwise_and_shapes(dtype: torch.dtype) -> None:
    weight = _randn((_TINY_V, _TINY_H), seed=11, dtype=dtype)
    ids_1d = torch.tensor([0, 1, 127, 5, 5, 0], dtype=torch.long)
    out_1d = glm54_embedding(ids_1d, weight, spec=_TINY_SPEC)
    assert tuple(out_1d.shape) == (6, _TINY_H)
    assert out_1d.dtype == dtype
    _assert_raw_equal(out_1d, weight[ids_1d])

    ids_2d = torch.tensor([[0, 1, 2], [3, 4, 0]], dtype=torch.int32)
    out_2d = glm54_embedding(ids_2d, weight, spec=_TINY_SPEC)
    assert tuple(out_2d.shape) == (2, 3, _TINY_H)
    _assert_raw_equal(out_2d, weight[ids_2d.long()])
    _assert_raw_equal(out_2d, NativeEmbeddingOp().forward(ids_2d, weight))
    if dtype == torch.bfloat16:
        fp32_gold = NativeEmbeddingOp().forward_fp32(ids_2d, weight)
        _assert_raw_equal(fp32_gold, weight[ids_2d.long()].float())

    empty_1d = glm54_embedding(torch.empty(0, dtype=torch.long), weight, spec=_TINY_SPEC)
    assert tuple(empty_1d.shape) == (0, _TINY_H)
    assert empty_1d.dtype == dtype
    empty_2d = glm54_embedding(torch.empty((2, 0), dtype=torch.long), weight, spec=_TINY_SPEC)
    assert tuple(empty_2d.shape) == (2, 0, _TINY_H)
    assert empty_2d.dtype == dtype

    weight_before = weight.clone()
    _ = glm54_embedding(ids_2d, weight, spec=_TINY_SPEC)
    _assert_raw_equal(weight, weight_before)


def test_glm54_embedding_real_vocab_boundaries_cpu() -> None:
    spec = Glm54NormResidualSpec(
        hidden_size=8, vocab_size=GLM54_VOCAB_SIZE, rms_norm_eps=GLM54_RMS_NORM_EPS
    )
    weight = _rand_bf16((GLM54_VOCAB_SIZE, 8), seed=77)
    ids = torch.tensor(
        [0, GLM54_VOCAB_SIZE - 1, _GLM54_PAD_TOKEN_ID, *_GLM54_EOS_TOKEN_IDS, _GLM54_PAD_TOKEN_ID],
        dtype=torch.long,
    )
    out = glm54_embedding(ids, weight, spec=spec)
    assert out.dtype == torch.bfloat16
    _assert_raw_equal(out, weight[ids])
    assert out[0].equal(weight[0])
    assert out[1].equal(weight[GLM54_VOCAB_SIZE - 1])
    for bad_id in (-1, GLM54_VOCAB_SIZE, 155647):
        with pytest.raises(ValueError, match="token_ids must be in"):
            glm54_embedding(torch.tensor([bad_id], dtype=torch.long), weight, spec=spec)


def test_glm54_embedding_narrow_integer_id_boundaries_cpu() -> None:
    real_spec = Glm54NormResidualSpec(
        hidden_size=8, vocab_size=GLM54_VOCAB_SIZE, rms_norm_eps=GLM54_RMS_NORM_EPS
    )
    real_weight = _rand_bf16((GLM54_VOCAB_SIZE, 8), seed=78)
    real_cases = (
        (torch.int8, [0, 1, 127], [-1, -128]),
        (torch.uint8, [0, 1, 127, 255], []),
        (torch.int16, [0, 1, 127, 23808, 30000, 32767], [-1, -32768]),
        (torch.int32, [0, 1, 154879], [-1, 154880, 155647]),
        (torch.int64, [0, 1, 154879], [-1, 154880, 155647]),
    )
    for dtype, valid_ids, invalid_ids in real_cases:
        ids = torch.tensor(valid_ids, dtype=dtype)
        out = glm54_embedding(ids, real_weight, spec=real_spec)
        assert out.dtype == torch.bfloat16
        _assert_raw_equal(out, real_weight[ids.long()])
        for bad_id in invalid_ids:
            with pytest.raises(ValueError, match="token_ids must be in"):
                glm54_embedding(
                    torch.tensor([bad_id], dtype=dtype),
                    real_weight,
                    spec=real_spec,
                )
    with pytest.raises(ValueError) as narrow_error:
        glm54_embedding(torch.tensor([-1], dtype=torch.int16), real_weight, spec=real_spec)
    assert "got [-1, -1]" in str(narrow_error.value)

    reduced_cases = (
        (torch.uint8, 256, [0, 1, 127, 255], []),
        (torch.uint8, 128, [0, 1, 127], [128, 255]),
        (torch.int8, 128, [0, 1, 127], [-1, -128]),
        (torch.int16, 128, [0, 1, 127], [-1, 128, 32767]),
    )
    for dtype, vocab_size, valid_ids, invalid_ids in reduced_cases:
        spec = Glm54NormResidualSpec(
            hidden_size=8, vocab_size=vocab_size, rms_norm_eps=GLM54_RMS_NORM_EPS
        )
        weight = _rand_bf16((vocab_size, 8), seed=79)
        ids = torch.tensor(valid_ids, dtype=dtype)
        out = glm54_embedding(ids, weight, spec=spec)
        _assert_raw_equal(out, weight[ids.long()])
        for bad_id in invalid_ids:
            with pytest.raises(ValueError, match="token_ids must be in"):
                glm54_embedding(torch.tensor([bad_id], dtype=dtype), weight, spec=spec)


def test_glm54_canonical_embedding_narrow_integer_ids_cpu() -> None:
    spec = Glm54NormResidualSpec(hidden_size=8, vocab_size=128, rms_norm_eps=GLM54_RMS_NORM_EPS)
    weight = _rand_bf16((128, 8), seed=81)
    keys = torch.tensor([[0, 0], [0, 1], [1, 0]], dtype=torch.long)
    dy = _rand_bf16((3, 8), seed=82)
    expected_grad = _embedding_dweight_reference(
        torch.tensor([0, 1, 127], dtype=torch.long),
        dy,
        keys,
        vocab_size=128,
        hidden_size=8,
        weight_dtype=torch.bfloat16,
    )
    for dtype in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
        ids = torch.tensor([0, 1, 127], dtype=dtype)
        weight_leaf = weight.clone().requires_grad_(True)
        with canonical_backward_session() as session:
            out = glm54_canonical_embedding(ids, weight_leaf, keys, spec=spec)
            assert out.dtype == torch.bfloat16
            _assert_raw_equal(out, weight[ids.long()])
            out.backward(dy)
            session.validate_complete()
        assert weight_leaf.grad is not None
        _assert_raw_equal(weight_leaf.grad, expected_grad)
    with canonical_backward_session():
        with pytest.raises(ValueError, match="token_ids must be in"):
            glm54_canonical_embedding(
                torch.tensor([127, -1, 0], dtype=torch.int8),
                weight,
                keys,
                spec=spec,
            )


def test_glm54_embedding_rejects_invalid_inputs() -> None:
    weight = _rand_bf16((_TINY_V, _TINY_H), seed=21)
    ids = torch.tensor([1, 2], dtype=torch.long)
    with pytest.raises(TypeError, match="integer"):
        glm54_embedding(torch.tensor([1.0, 2.0]), weight, spec=_TINY_SPEC)
    with pytest.raises(TypeError, match="integer"):
        glm54_embedding(torch.tensor([True, False]), weight, spec=_TINY_SPEC)
    with pytest.raises(TypeError, match="integer"):
        glm54_embedding(torch.tensor([1 + 0j, 2 + 0j]), weight, spec=_TINY_SPEC)
    with pytest.raises(ValueError, match="2D"):
        glm54_embedding(ids, weight.reshape(-1), spec=_TINY_SPEC)
    with pytest.raises(ValueError, match="shape"):
        glm54_embedding(ids, weight[:, :-1].contiguous(), spec=_TINY_SPEC)
    with pytest.raises(TypeError, match="dtype"):
        glm54_embedding(ids, weight.to(torch.float16), spec=_TINY_SPEC)
    with pytest.raises(TypeError, match="dtype"):
        glm54_embedding(ids, weight.to(torch.int32), spec=_TINY_SPEC)
    non_contiguous = torch.zeros((_TINY_V, _TINY_H * 2), dtype=torch.bfloat16)[:, ::2]
    assert not non_contiguous.is_contiguous()
    with pytest.raises(ValueError, match="contiguous"):
        glm54_embedding(ids, non_contiguous, spec=_TINY_SPEC)
    meta_weight = torch.empty((_TINY_V, _TINY_H), dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="device"):
        glm54_embedding(ids, meta_weight, spec=_TINY_SPEC)

    class _SpyOp:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, token_ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            return NativeEmbeddingOp().forward(token_ids, table)

    spy = _SpyOp()
    out = glm54_embedding(ids, weight, spec=_TINY_SPEC, op=spy)
    assert spy.calls == 1
    _assert_raw_equal(out, weight[ids])

    class _BadDtypeOp:
        def __call__(self, token_ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
            return NativeEmbeddingOp().forward(token_ids, table).float()

    class _BadShapeOp:
        def __call__(self, token_ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
            return torch.empty((3, _TINY_H), dtype=torch.bfloat16)

    with pytest.raises(TypeError, match="output dtype"):
        glm54_embedding(ids, weight, spec=_TINY_SPEC, op=_BadDtypeOp())
    with pytest.raises(ValueError, match="output shape"):
        glm54_embedding(ids, weight, spec=_TINY_SPEC, op=_BadShapeOp())


def test_glm54_embedding_layouts_bitwise_and_canonical_dweight() -> None:
    layouts = _make_layouts()
    weight = _rand_bf16((_TINY_V, _TINY_H), seed=31)
    reference_forward: dict[tuple[int, int], torch.Tensor] | None = None
    reference_grad: torch.Tensor | None = None
    for name, layout in layouts.items():
        forward_map = _embedding_forward_map(layout, weight, _TINY_SPEC)
        assert len(forward_map) == _N_ACTIVE
        if reference_forward is None:
            reference_forward = forward_map
        else:
            _assert_maps_bitwise_equal(
                reference_forward, forward_map, label=f"embedding forward {name}"
            )

        output_map, grad = _canonical_embedding_layout(layout, weight, _TINY_SPEC)
        assert len(output_map) == _N_ACTIVE
        _assert_maps_bitwise_equal(
            reference_forward, output_map, label=f"canonical embedding output {name}"
        )
        ids_flat = layout.ids.reshape(-1)
        dy_flat = layout.dy.reshape(-1, _TINY_H)
        keys_flat = _flat_keys(layout.keys)
        expected_grad = _embedding_dweight_reference(
            ids_flat,
            dy_flat,
            keys_flat,
            vocab_size=_TINY_V,
            hidden_size=_TINY_H,
            weight_dtype=torch.bfloat16,
        )
        _assert_raw_equal(grad, expected_grad)
        if reference_grad is None:
            reference_grad = grad
        else:
            _assert_raw_equal(grad, reference_grad)

    assert layouts["packed"].cu_seqlens == (0, 7, 20)
    assert layouts["chunked"].chunks == ((0, 5), (5, 20))


def test_glm54_canonical_embedding_chunk_order_invariance() -> None:
    layouts = _make_layouts()
    layout = layouts["canonical"]
    weight = _rand_bf16((_TINY_V, _TINY_H), seed=41)
    output_single, grad_single = _canonical_embedding_layout(
        layout, weight, _TINY_SPEC, chunks=((0, _N_ACTIVE),)
    )
    output_forward, grad_forward = _canonical_embedding_layout(
        layout, weight, _TINY_SPEC, chunks=((0, 5), (5, _N_ACTIVE))
    )
    output_reversed, grad_reversed = _canonical_embedding_layout(
        layout, weight, _TINY_SPEC, chunks=((5, _N_ACTIVE), (0, 5))
    )
    for candidate in (output_forward, output_reversed):
        _assert_maps_bitwise_equal(output_single, candidate, label="embedding chunks")
    _assert_raw_equal(grad_single, grad_forward)
    _assert_raw_equal(grad_single, grad_reversed)


def test_glm54_canonical_embedding_padded_3d_shape() -> None:
    padded = _make_layouts()["padded_right"]
    weight = _rand_bf16((_TINY_V, _TINY_H), seed=45)
    weight_leaf = weight.clone().requires_grad_(True)
    with canonical_backward_session() as session:
        output = glm54_canonical_embedding(padded.ids, weight_leaf, padded.keys, spec=_TINY_SPEC)
        assert tuple(output.shape) == (2, 16, _TINY_H)
        output.backward(padded.dy)
        session.validate_complete()
    assert weight_leaf.grad is not None
    _, flat_grad = _canonical_embedding_layout(padded, weight, _TINY_SPEC)
    _assert_raw_equal(weight_leaf.grad, flat_grad)


def test_glm54_canonical_embedding_default_op_callable_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _CallableOnlyOp:
        def __call__(self, token_ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
            return NativeEmbeddingOp().forward(token_ids, table)

    op = _CallableOnlyOp()
    assert not hasattr(op, "forward")
    monkeypatch.setattr(glm_mod, "_default_embedding_op", lambda device: op)
    weight = _rand_bf16((_TINY_V, _TINY_H), seed=83)
    ids = torch.tensor([0, 1, 2], dtype=torch.long)
    keys = torch.tensor([[0, 0], [0, 1], [1, 0]], dtype=torch.long)
    dy = _rand_bf16((3, _TINY_H), seed=84)
    weight_leaf = weight.clone().requires_grad_(True)
    with canonical_backward_session() as session:
        out = glm54_canonical_embedding(ids, weight_leaf, keys, spec=_TINY_SPEC)
        _assert_raw_equal(out, weight[ids])
        out.backward(dy)
        session.validate_complete()
    assert weight_leaf.grad is not None
    expected_grad = _embedding_dweight_reference(
        ids,
        dy,
        keys,
        vocab_size=_TINY_V,
        hidden_size=_TINY_H,
        weight_dtype=torch.bfloat16,
    )
    _assert_raw_equal(weight_leaf.grad, expected_grad)


def test_glm54_canonical_embedding_validation_negative() -> None:
    weight = _rand_bf16((_TINY_V, _TINY_H), seed=51)
    ids = torch.tensor([1, 2, 3], dtype=torch.long)
    keys = torch.tensor([[0, 0], [0, 1], [1, 0]], dtype=torch.long)

    with canonical_backward_session():
        for bad_keys, match in (
            (torch.tensor([[0, 0], [0, 1]], dtype=torch.long), "leading shape"),
            (torch.tensor([[0], [1], [2]], dtype=torch.long), "width"),
            (torch.zeros((3, 4), dtype=torch.long), "width"),
            (torch.tensor([[0, 0], [0, 0], [1, 0]], dtype=torch.long), "duplicate"),
            (torch.full((3, 2), -1, dtype=torch.long), "no active"),
            (torch.tensor([[-1, 0], [0, 1], [1, 0]], dtype=torch.long), "inactive"),
            (torch.tensor([[0, -1], [0, 1], [1, 0]], dtype=torch.long), "negative"),
            (torch.tensor([[-2, -2], [0, 1], [1, 0]], dtype=torch.long), "inactive"),
        ):
            with pytest.raises(ValueError, match=match):
                glm54_canonical_embedding(ids, weight, bad_keys, spec=_TINY_SPEC)
        with pytest.raises(TypeError, match="signed integer"):
            glm54_canonical_embedding(
                ids,
                weight,
                torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]]),
                spec=_TINY_SPEC,
            )
        with pytest.raises(ValueError, match="leading shape"):
            glm54_canonical_embedding(
                ids.reshape(1, 3),
                weight,
                torch.zeros((3, 2, 2), dtype=torch.long),
                spec=_TINY_SPEC,
            )
        with pytest.raises(ValueError, match="device"):
            glm54_canonical_embedding(
                ids,
                weight,
                torch.zeros((3, 2), dtype=torch.long, device="meta"),
                spec=_TINY_SPEC,
            )
        with pytest.raises(ValueError, match="parameter_id"):
            glm54_canonical_embedding(ids, weight, keys, spec=_TINY_SPEC, parameter_id="")
    with pytest.raises(RuntimeError, match="active backward session"):
        glm54_canonical_embedding(ids, weight, keys, spec=_TINY_SPEC)

    with pytest.raises(ValueError, match="no active"):
        validate_logical_keys(
            torch.empty((0, 2), dtype=torch.long),
            expected_rows=0,
            require_active=True,
        )
    assert validate_logical_keys(
        torch.empty((0, 2), dtype=torch.long),
        expected_rows=0,
        require_active=False,
    ).shape == (0, 2)
    with pytest.raises(ValueError, match="expected rows"):
        validate_logical_keys(keys[:2], expected_rows=3, device=keys.device, require_active=True)
    with pytest.raises(TypeError, match="signed integer"):
        validate_logical_keys(
            torch.zeros((2, 2), dtype=torch.uint8),
            expected_rows=2,
            require_active=True,
        )
    with pytest.raises(ValueError, match="duplicate"):
        validate_logical_keys(
            torch.tensor([[0, 0], [0, 0]], dtype=torch.long),
            expected_rows=2,
            require_active=True,
        )
    # Cross-use duplicate keys are a caller partition contract, not validated by
    # a single wrapper call.
    assert validate_logical_keys(
        torch.tensor([[0, 0], [-1, -1]], dtype=torch.long),
        expected_rows=2,
        require_active=True,
    ).shape == (2, 2)


@pytest.mark.parametrize(
    ("token_shape", "key_shape"),
    [((0,), (0, 2)), ((2, 0), (2, 0, 2)), ((2, 0), (0, 2))],
)
def test_glm54_canonical_embedding_empty_matches_native_cpu(
    token_shape: tuple[int, ...], key_shape: tuple[int, ...]
) -> None:
    weight = _rand_bf16((_TINY_V, _TINY_H), seed=85)
    ids = torch.empty(token_shape, dtype=torch.long)
    keys = torch.empty(key_shape, dtype=torch.long)
    native = NativeEmbeddingOp().forward(ids, weight)
    assert tuple(native.shape) == (*token_shape, _TINY_H)
    _assert_raw_equal(glm54_embedding(ids, weight, spec=_TINY_SPEC), native)

    weight_leaf = weight.clone().requires_grad_(True)
    with canonical_backward_session() as session:
        out = glm54_canonical_embedding(ids, weight_leaf, keys, spec=_TINY_SPEC)
        assert tuple(out.shape) == (*token_shape, _TINY_H)
        assert out.dtype == torch.bfloat16
        _assert_raw_equal(out.detach(), native)
        assert session.uses == {}
        out.backward(torch.empty_like(out))
        session.validate_complete()
    assert weight_leaf.grad is not None
    assert tuple(weight_leaf.grad.shape) == (_TINY_V, _TINY_H)
    assert int((weight_leaf.grad != 0).sum()) == 0

    with canonical_backward_session() as session:
        with torch.no_grad():
            out_eval = glm54_canonical_embedding(ids, weight_leaf, keys, spec=_TINY_SPEC)
        assert not out_eval.requires_grad and out_eval.grad_fn is None
        assert session.uses == {}
        session.validate_complete()
    _assert_raw_equal(out_eval, native)


def test_validate_logical_keys_valid_path_avoids_unique(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail_unique(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("validate_logical_keys must not call torch.unique")

    monkeypatch.setattr(torch, "unique", _fail_unique)
    keys = torch.tensor(
        [[0, 1, 2], [0, 1, 3], [-1, -1, -1], [1, 0, 0], [-1, -1, -1]],
        dtype=torch.long,
    )
    assert validate_logical_keys(keys, expected_rows=5, require_active=True) is keys
    # Width-3 duplicate detection remains fail-closed without torch.unique.
    duplicate = torch.tensor([[0, 1, 2], [0, 1, 2]], dtype=torch.long)
    with pytest.raises(ValueError, match="duplicate"):
        validate_logical_keys(duplicate, expected_rows=2, require_active=True)
    single = torch.tensor([[0, 0]], dtype=torch.long)
    assert validate_logical_keys(single, expected_rows=1, require_active=True) is single


def test_validate_logical_keys_normalizes_unindexed_cuda_device() -> None:
    normalize = glm_mod._normalize_expected_device
    assert normalize("cuda", torch.device("cuda:0")) == torch.device("cuda:0")
    assert normalize("cuda", torch.device("cuda", 3)) == torch.device("cuda", 3)
    assert normalize(torch.device("cuda"), torch.device("cuda:1")) == torch.device("cuda:1")
    assert normalize("cuda:1", torch.device("cuda:0")) == torch.device("cuda:1")
    assert normalize("cuda", torch.device("cpu")) == torch.device("cuda")

    keys = torch.tensor([[0, 0], [1, 0]], dtype=torch.long)
    assert validate_logical_keys(keys, expected_rows=2, device="cpu", require_active=True) is keys
    with pytest.raises(ValueError, match="expected device cuda"):
        validate_logical_keys(keys, expected_rows=2, device="cuda", require_active=True)
    with pytest.raises(ValueError, match="expected device cuda:0"):
        validate_logical_keys(keys, expected_rows=2, device="cuda:0", require_active=True)


@requires_cuda
def test_validate_logical_keys_accepts_unindexed_cuda_string_on_cuda() -> None:
    keys = torch.tensor([[0, 0], [1, 0]], dtype=torch.long, device="cuda")
    assert validate_logical_keys(keys, expected_rows=2, device="cuda", require_active=True) is keys
    actual = torch.device("cuda", keys.device.index)
    assert validate_logical_keys(keys, expected_rows=2, device=actual, require_active=True) is keys
    wrong = torch.device("cuda", int(keys.device.index or 0) + 1)
    with pytest.raises(ValueError, match=f"expected device {wrong}"):
        validate_logical_keys(keys, expected_rows=2, device=wrong, require_active=True)


def test_logical_key_validation_runs_once_per_canonical_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = _TINY_SPEC
    keys = torch.tensor([[0, 0], [0, 1], [1, 0]], dtype=torch.long)
    dy = _rand_bf16((3, _TINY_H), seed=158)
    calls: list[tuple[int, ...]] = []
    original = glm_mod.validate_logical_keys

    def _counting(logical_keys: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        calls.append(tuple(logical_keys.shape))
        return original(logical_keys, **kwargs)

    monkeypatch.setattr(glm_mod, "validate_logical_keys", _counting)

    x = _rand_bf16((3, _TINY_H), seed=151)
    weight = _rand_bf16((_TINY_H,), seed=152).requires_grad_(True)
    with canonical_backward_session() as session:
        out = glm54_canonical_rms_norm(x, weight, keys, spec=spec, parameter_id="norm")
        out.backward(dy)
        session.validate_complete()
    assert len(calls) == 1

    calls.clear()
    weight_in = _rand_bf16((_TINY_H,), seed=153).requires_grad_(True)
    weight_post = _rand_bf16((_TINY_H,), seed=154).requires_grad_(True)

    def _attn(value: torch.Tensor) -> torch.Tensor:
        return (value.float() * 0.5).to(torch.bfloat16)

    def _mlp(value: torch.Tensor) -> torch.Tensor:
        return (value.float() * -0.5).to(torch.bfloat16)

    with canonical_backward_session() as session:
        out = glm54_layer_shell(
            x,
            input_norm_weight=weight_in,
            post_norm_weight=weight_post,
            attn_fn=_attn,
            mlp_fn=_mlp,
            logical_keys=keys,
            norm_parameter_ids=("layer0.in", "layer0.post"),
            spec=spec,
        )
        out.backward(dy)
        session.validate_complete()
    # One validation covers both norms instead of layer shell plus each norm.
    assert len(calls) == 1

    calls.clear()
    embed_weight = _rand_bf16((_TINY_V, _TINY_H), seed=155).requires_grad_(True)
    ids = torch.tensor([1, 2, 3], dtype=torch.long)
    with canonical_backward_session() as session:
        out = glm54_canonical_embedding(ids, embed_weight, keys, spec=spec)
        out.backward(dy)
        session.validate_complete()
    assert len(calls) == 1


def test_glm54_canonical_embedding_padding_nan_excluded_and_sensitivity() -> None:
    layouts = _make_layouts()
    padded = layouts["padded_right"]
    canonical = layouts["canonical"]
    weight = _rand_bf16((_TINY_V, _TINY_H), seed=61)

    # Non-finite padding hidden/upstream values are excluded by keys=-1.
    hidden = padded.hidden.clone()
    dy = padded.dy.clone()
    pad_mask = _flat_keys(padded.keys)[:, 0] < 0
    hidden_flat = hidden.reshape(-1, _TINY_H)
    dy_flat = dy.reshape(-1, _TINY_H)
    hidden_flat[pad_mask] = float("nan")
    dy_flat[pad_mask] = float("nan")
    nan_layout = _Layout(
        name="padded_nan",
        shape=padded.shape,
        ids=padded.ids,
        keys=padded.keys,
        hidden=hidden.reshape(padded.shape + (_TINY_H,)),
        dy=dy.reshape(padded.shape + (_TINY_H,)),
        chunks=padded.chunks,
    )
    nan_output, nan_grad = _canonical_embedding_layout(nan_layout, weight, _TINY_SPEC)
    canonical_output, canonical_grad = _canonical_embedding_layout(canonical, weight, _TINY_SPEC)
    assert torch.isfinite(nan_grad).all()
    _assert_raw_equal(nan_grad, canonical_grad)
    _assert_maps_bitwise_equal(canonical_output, nan_output, label="NaN padding")

    # Sensitivity: if padding rows are treated as active and given full ids,
    # the same non-zero upstream changes dweight.
    base_ids = padded.ids.reshape(-1).clone()
    keys_flat = _flat_keys(padded.keys).clone()
    dy_sensitive = padded.dy.reshape(-1, _TINY_H).clone()
    active_ids = base_ids[~pad_mask]
    pad_ids = torch.full((int(pad_mask.sum().item()),), int(active_ids[0].item()), dtype=torch.long)
    base_ids[pad_mask] = pad_ids
    dy_sensitive[pad_mask] = _rand_bf16((int(pad_mask.sum().item()), _TINY_H), seed=62)
    keys_active = keys_flat.clone()
    next_key = int(keys_flat[:, 1].max().item()) + 10
    for index in torch.nonzero(pad_mask, as_tuple=False).flatten().tolist():
        keys_active[index] = torch.tensor([99, next_key + index], dtype=torch.long)
    weights_excluded = weight.clone()
    with canonical_backward_session() as session:
        output = glm54_canonical_embedding(
            base_ids,
            weights_excluded.requires_grad_(True),
            keys_flat,
            spec=_TINY_SPEC,
        )
        output.backward(dy_sensitive)
        session.validate_complete()
    grad_excluded = weights_excluded.grad.detach()
    weights_naive = weight.clone()
    with canonical_backward_session() as session:
        output = glm54_canonical_embedding(
            base_ids,
            weights_naive.requires_grad_(True),
            keys_active,
            spec=_TINY_SPEC,
        )
        output.backward(dy_sensitive)
        session.validate_complete()
    grad_naive = weights_naive.grad.detach()
    assert not _raw_equal(grad_excluded, grad_naive)

    # The direct native path has no logical-key mask: non-zero padding
    # upstream changes weight.grad as well.
    direct_weight = weight.clone().requires_grad_(True)
    direct_out = NativeEmbeddingOp().forward(base_ids, direct_weight)
    direct_out.backward(dy_sensitive)
    assert direct_weight.grad is not None
    assert torch.isfinite(direct_weight.grad).all()
    assert not _raw_equal(direct_weight.grad.to(torch.bfloat16), grad_excluded)


def test_embedding_adapter_registry_and_gradient_accuracy() -> None:
    adapter = get_adapter("embedding")
    assert [tensor.name for tensor in adapter.tensors] == ["dweight"]
    assert adapter.tensors[0].kind == "parameter"
    assert adapter.tensors[0].source_input == "weight"
    assert adapter.op_class == "elementwise"
    from pathlib import Path

    repo_root = Path(glm_mod.__file__).resolve().parents[3]
    for relative in adapter.source_files:
        assert (repo_root / relative).is_file(), relative

    layouts = _make_layouts()
    weight = _rand_bf16((_TINY_V, _TINY_H), seed=71)
    layout = layouts["permuted"]
    _, grad = _canonical_embedding_layout(layout, weight, _TINY_SPEC)
    ids_flat = layout.ids.reshape(-1)
    dy_flat = layout.dy.reshape(-1, _TINY_H)
    keys_flat = _flat_keys(layout.keys)
    reference = _embedding_dweight_reference(
        ids_flat,
        dy_flat,
        keys_flat,
        vocab_size=_TINY_V,
        hidden_size=_TINY_H,
        weight_dtype=torch.float32,
    )
    _assert_accuracy(
        grad,
        reference,
        judgment="gradient_accuracy",
        op_class="elementwise",
    )
    assert grad.dtype == torch.bfloat16 and tuple(grad.shape) == (_TINY_V, _TINY_H)


# --------------------------------------------------------------------------- #
# A2 - RMSNorm epsilon / cast / layout / canonical gradients.
# --------------------------------------------------------------------------- #


def test_glm54_rms_norm_matches_fp32_gold_at_glm_shape() -> None:
    gen = torch.Generator().manual_seed(101)
    x = torch.randn((3, GLM54_HIDDEN_SIZE), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    x[1].zero_()
    x[2].fill_(1e-3)
    for weight in (
        torch.randn(GLM54_HIDDEN_SIZE, generator=gen, dtype=torch.float32).to(torch.bfloat16),
        torch.randn(GLM54_HIDDEN_SIZE, generator=gen, dtype=torch.float32),
    ):
        out = glm54_rms_norm(x, weight)
        assert out.dtype == torch.bfloat16
        assert tuple(out.shape) == (3, GLM54_HIDDEN_SIZE)
        gold = NativeRMSNormOp().forward_fp32(x, weight, eps=GLM54_RMS_NORM_EPS)
        _assert_accuracy(
            out,
            gold,
            judgment="forward_accuracy",
            op_class="reduction",
        )
        assert torch.isfinite(out).all()
        assert torch.equal(out[1], torch.zeros(GLM54_HIDDEN_SIZE, dtype=torch.bfloat16))
        # CPU path is the native gold path, so it is bitwise equal to the
        # native BF16-output reference.
        _assert_raw_equal(out, NativeRMSNormOp().forward(x, weight, eps=GLM54_RMS_NORM_EPS))


def test_native_rms_norm_fp32_gold_matches_fp64_formula() -> None:
    gen = torch.Generator().manual_seed(103)
    x = torch.randn((3, GLM54_HIDDEN_SIZE), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    weight = torch.randn(GLM54_HIDDEN_SIZE, generator=gen, dtype=torch.float32)
    gold = NativeRMSNormOp().forward_fp32(x, weight, eps=GLM54_RMS_NORM_EPS)
    x64 = x.double()
    w64 = weight.double()
    rstd64 = torch.rsqrt(x64.square().mean(dim=-1, keepdim=True) + float(GLM54_RMS_NORM_EPS))
    reference64 = (x64 * rstd64) * w64
    report = _assert_accuracy(
        gold,
        reference64,
        judgment="forward_accuracy",
        op_class="reduction",
        dtype=torch.float32,
    )
    assert report["max_abs"] < 1e-4


def test_glm54_rms_norm_eps_sensitivity_and_wrong_formula() -> None:
    x = torch.full((3, GLM54_HIDDEN_SIZE), 1e-3, dtype=torch.bfloat16)
    for weight in (
        torch.ones(GLM54_HIDDEN_SIZE, dtype=torch.bfloat16),
        torch.ones(GLM54_HIDDEN_SIZE, dtype=torch.float32),
    ):
        gold_fp32 = NativeRMSNormOp().forward_fp32(x, weight, eps=1e-5)
        correct = glm54_rms_norm(x, weight)
        report = _assert_accuracy(
            correct, gold_fp32, judgment="forward_accuracy", op_class="reduction"
        )
        assert abs(float(correct.float()[0, 0].item()) - 0.30078125) < 1e-3

        wrong_eps = NativeRMSNormOp().forward(x, weight, eps=1e-6)
        wrong_eps_report = _accuracy(
            wrong_eps, gold_fp32, judgment="forward_accuracy", op_class="reduction"
        )
        assert wrong_eps_report["passed"] is False
        assert abs(wrong_eps_report["max_abs"] - 0.40625) < 5e-3
        threshold = wrong_eps_report["atol"] + wrong_eps_report["rtol"] * abs(
            float(gold_fp32[0, 0].item())
        )
        assert wrong_eps_report["max_abs"] > threshold

        x_f = x.float()
        mean = x_f.square().mean(dim=-1, keepdim=True)
        rstd_wrong = 1.0 / (torch.sqrt(mean) + 1e-5)
        wrong_formula = (x_f * rstd_wrong * weight.float()).to(torch.bfloat16)
        wrong_formula_report = _accuracy(
            wrong_formula, gold_fp32, judgment="forward_accuracy", op_class="reduction"
        )
        assert wrong_formula_report["passed"] is False
        assert abs(wrong_formula_report["max_abs"] - 0.6875) < 5e-3

        assert report["passed"] is True

    zero = torch.zeros((1, GLM54_HIDDEN_SIZE), dtype=torch.bfloat16)
    zero_out = glm54_rms_norm(zero, torch.ones(GLM54_HIDDEN_SIZE, dtype=torch.bfloat16))
    assert torch.isfinite(zero_out).all()
    assert torch.equal(zero_out, torch.zeros_like(zero_out))


def test_glm54_rms_norm_multiplication_order_cast_point() -> None:
    hidden = GLM54_HIDDEN_SIZE
    gen = torch.Generator().manual_seed(9)
    x = torch.randn((2, hidden), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    weight = torch.randn((hidden,), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    out = glm54_rms_norm(x, weight)
    x_f = x.float()
    weight_f = weight.float()
    rstd = shape_invariant_rstd(x_f, GLM54_RMS_NORM_EPS).unsqueeze(-1)
    ordered = ((x_f * rstd) * weight_f).to(torch.bfloat16)
    reordered = (x_f * (rstd * weight_f)).to(torch.bfloat16)
    _assert_raw_equal(out, ordered)
    assert not _raw_equal(ordered, reordered)
    mismatches = int(
        (ordered.contiguous().view(torch.int16) != reordered.contiguous().view(torch.int16)).sum()
    )
    assert mismatches > 0


def test_glm54_rms_norm_layouts_shapes_and_determinism() -> None:
    layouts = _make_layouts()
    weight = _rand_bf16((_TINY_H,), seed=111)
    reference_map: dict[tuple[int, int], torch.Tensor] | None = None
    for name, layout in layouts.items():
        forward_map = _rms_norm_forward_map(layout, weight, _TINY_SPEC)
        assert len(forward_map) == _N_ACTIVE
        if reference_map is None:
            reference_map = forward_map
        else:
            _assert_maps_bitwise_equal(reference_map, forward_map, label=f"rms_norm forward {name}")

    canonical = layouts["canonical"]
    x = canonical.hidden
    out2d = glm54_rms_norm(x, weight, spec=_TINY_SPEC)
    out3d = glm54_rms_norm(x.view(4, 5, _TINY_H), weight, spec=_TINY_SPEC)
    assert tuple(out3d.shape) == (4, 5, _TINY_H)
    _assert_raw_equal(out3d.reshape(x.shape), out2d)
    out4d = glm54_rms_norm(x.view(2, 2, 5, _TINY_H), weight, spec=_TINY_SPEC)
    assert tuple(out4d.shape) == (2, 2, 5, _TINY_H)
    _assert_raw_equal(out4d.reshape(x.shape), out2d)

    # Non-contiguous strided x/weight copy to the same result.
    strided_x = x.reshape(_N_ACTIVE, _TINY_H).clone()
    strided_x = torch.stack([strided_x, strided_x], dim=1)[:, 0, :]
    assert not strided_x.is_contiguous()
    strided_weight = torch.stack([weight, weight], dim=1)[:, 0]
    assert not strided_weight.is_contiguous()
    _assert_raw_equal(
        glm54_rms_norm(strided_x, strided_weight, spec=_TINY_SPEC),
        glm54_rms_norm(x, weight, spec=_TINY_SPEC),
    )

    # Repeatability, batch slicing, and padding isolation.
    for _ in range(3):
        _assert_raw_equal(glm54_rms_norm(x, weight, spec=_TINY_SPEC), out2d)
    _assert_raw_equal(glm54_rms_norm(x[:1], weight, spec=_TINY_SPEC), out2d[:1])
    _assert_raw_equal(glm54_rms_norm(x[3:5], weight, spec=_TINY_SPEC), out2d[3:5])
    padded = layouts["padded_right"]
    padded_hidden = padded.hidden.clone()
    keys_flat = _flat_keys(padded.keys)
    padded_hidden_flat = padded_hidden.reshape(-1, _TINY_H)
    pad_rows = keys_flat[:, 0] < 0
    padded_hidden_flat[pad_rows] = 1.0e4
    padded_out = glm54_rms_norm(padded_hidden, weight, spec=_TINY_SPEC)
    padded_map = _map_active_flat(padded_out.reshape(-1, _TINY_H), keys_flat)
    _assert_maps_bitwise_equal(reference_map, padded_map, label="padded large rows")
    padded_hidden_flat[pad_rows] = float("nan")
    padded_nan_out = glm54_rms_norm(padded_hidden, weight, spec=_TINY_SPEC)
    nan_map = _map_active_flat(padded_nan_out.reshape(-1, _TINY_H), keys_flat)
    _assert_maps_bitwise_equal(reference_map, nan_map, label="padded NaN rows")
    assert torch.isnan(padded_nan_out.reshape(-1, _TINY_H)[pad_rows]).all()


def test_glm54_rms_norm_negative_inputs() -> None:
    x = _rand_bf16((3, _TINY_H), seed=121)
    weight = _rand_bf16((_TINY_H,), seed=122)
    with pytest.raises(ValueError, match="eps"):
        glm54_rms_norm(x, weight, eps=1e-6, spec=_TINY_SPEC)
    with pytest.raises(ValueError, match="eps"):
        glm54_rms_norm(x, weight, eps=0.0, spec=_TINY_SPEC)
    with pytest.raises(ValueError, match="eps"):
        glm54_rms_norm(x, weight, eps=-1.0, spec=_TINY_SPEC)
    with pytest.raises(ValueError, match="finite"):
        glm54_rms_norm(x, weight, eps=float("nan"), spec=_TINY_SPEC)
    with pytest.raises(TypeError, match="eps"):
        glm54_rms_norm(x, weight, eps="1e-5", spec=_TINY_SPEC)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="eps"):
        glm54_rms_norm(x, weight, eps=True, spec=_TINY_SPEC)
    with pytest.raises(TypeError, match="BF16"):
        glm54_rms_norm(x.float(), weight, spec=_TINY_SPEC)
    with pytest.raises(TypeError, match="BF16"):
        glm54_rms_norm(x.half(), weight, spec=_TINY_SPEC)
    with pytest.raises(ValueError, match="last dimension"):
        glm54_rms_norm(x[:, :-1].contiguous(), weight, spec=_TINY_SPEC)
    with pytest.raises(ValueError, match="weight"):
        glm54_rms_norm(x, weight[:-1], spec=_TINY_SPEC)
    with pytest.raises(ValueError, match="weight"):
        glm54_rms_norm(x, weight.reshape(1, -1), spec=_TINY_SPEC)
    with pytest.raises(TypeError, match="weight dtype"):
        glm54_rms_norm(x, weight.to(torch.float16), spec=_TINY_SPEC)
    with pytest.raises(TypeError, match="weight dtype"):
        glm54_rms_norm(x, weight.to(torch.int32), spec=_TINY_SPEC)
    with pytest.raises(ValueError, match="T > 0"):
        glm54_rms_norm(torch.empty((0, _TINY_H), dtype=torch.bfloat16), weight, spec=_TINY_SPEC)
    with pytest.raises(ValueError, match="T > 0"):
        glm54_rms_norm(torch.empty((2, 0, _TINY_H), dtype=torch.bfloat16), weight, spec=_TINY_SPEC)
    with pytest.raises(ValueError, match="at least one dimension"):
        glm54_rms_norm(torch.tensor(1.0, dtype=torch.bfloat16), weight, spec=_TINY_SPEC)
    with pytest.raises(ValueError, match="device"):
        glm54_rms_norm(
            x,
            torch.empty((_TINY_H,), dtype=torch.bfloat16, device="meta"),
            spec=_TINY_SPEC,
        )

    class _BadDtypeOp:
        def __call__(self, value: torch.Tensor, w: torch.Tensor, *, eps: float):
            return NativeRMSNormOp().forward_fp32(value, w, eps=eps)

    class _BadShapeOp:
        def __call__(self, value: torch.Tensor, w: torch.Tensor, *, eps: float):
            return torch.empty((value.shape[0] + 1, value.shape[1]), dtype=value.dtype)

    with pytest.raises(TypeError, match="output dtype"):
        glm54_rms_norm(x, weight, spec=_TINY_SPEC, op=_BadDtypeOp())
    with pytest.raises(ValueError, match="output shape"):
        glm54_rms_norm(x, weight, spec=_TINY_SPEC, op=_BadShapeOp())

    original_ext = glm_mod._EXT_AVAILABLE
    original_c = glm_mod._C
    try:
        glm_mod._EXT_AVAILABLE = False
        glm_mod._C = None
        with pytest.raises(RuntimeError, match="refusing silent"):
            glm_mod._require_rms_norm_cuda_extension()
    finally:
        glm_mod._EXT_AVAILABLE = original_ext
        glm_mod._C = original_c


def test_glm54_rms_norm_default_eps_follows_spec() -> None:
    spec = Glm54NormResidualSpec(hidden_size=_TINY_H, vocab_size=_TINY_V, rms_norm_eps=1e-6)
    x = torch.full((3, _TINY_H), 1e-3, dtype=torch.bfloat16)
    weight = _rand_bf16((_TINY_H,), seed=171)
    expected = NativeRMSNormOp().forward(x, weight, eps=spec.rms_norm_eps)
    out_omitted = glm54_rms_norm(x, weight, spec=spec)
    out_none = glm54_rms_norm(x, weight, eps=None, spec=spec)
    out_explicit = glm54_rms_norm(x, weight, eps=spec.rms_norm_eps, spec=spec)
    _assert_raw_equal(out_omitted, expected)
    _assert_raw_equal(out_none, expected)
    _assert_raw_equal(out_explicit, expected)
    wrong_eps = NativeRMSNormOp().forward(x, weight, eps=GLM54_RMS_NORM_EPS)
    assert not _raw_equal(out_omitted, wrong_eps)
    # Default-spec behavior is unchanged: omitted eps resolves to GLM-5.4 1e-5.
    _assert_raw_equal(
        glm54_rms_norm(x, weight, spec=_TINY_SPEC),
        glm54_rms_norm(x, weight, eps=GLM54_RMS_NORM_EPS, spec=_TINY_SPEC),
    )


def test_glm54_canonical_rms_norm_default_eps_follows_spec() -> None:
    spec = Glm54NormResidualSpec(hidden_size=_TINY_H, vocab_size=_TINY_V, rms_norm_eps=1e-6)
    x = torch.full((3, _TINY_H), 1e-3, dtype=torch.bfloat16)
    weight = _rand_bf16((_TINY_H,), seed=173)
    dy = _rand_bf16((3, _TINY_H), seed=174)
    keys = torch.tensor([[0, 0], [0, 1], [1, 0]], dtype=torch.long)

    def run(eps_kwargs: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_leaf = x.clone().requires_grad_(True)
        weight_leaf = weight.clone().requires_grad_(True)
        with canonical_backward_session() as session:
            out = glm54_canonical_rms_norm(
                x_leaf,
                weight_leaf,
                keys,
                spec=spec,
                parameter_id="layer0.input_layernorm",
                **eps_kwargs,
            )
            out.backward(dy)
            session.validate_complete()
        assert x_leaf.grad is not None and weight_leaf.grad is not None
        return out.detach(), x_leaf.grad, weight_leaf.grad

    out_omitted, dx_omitted, dw_omitted = run({})
    out_none, dx_none, dw_none = run({"eps": None})
    out_explicit, dx_explicit, dw_explicit = run({"eps": spec.rms_norm_eps})
    for out, dx, dw in ((out_none, dx_none, dw_none), (out_explicit, dx_explicit, dw_explicit)):
        _assert_raw_equal(out, out_omitted)
        _assert_raw_equal(dx, dx_omitted)
        _assert_raw_equal(dw, dw_omitted)
    gold = NativeRMSNormOp().forward(x, weight, eps=spec.rms_norm_eps)
    _assert_raw_equal(out_omitted, gold)
    expected_dw = _rmsnorm_dw_reference(x, weight, dy, keys, eps=spec.rms_norm_eps)
    _assert_raw_equal(dw_omitted, expected_dw)
    assert not _raw_equal(out_omitted, NativeRMSNormOp().forward(x, weight, eps=GLM54_RMS_NORM_EPS))
    with pytest.raises(ValueError, match="eps"):
        glm54_canonical_rms_norm(
            x,
            weight,
            keys,
            eps=GLM54_RMS_NORM_EPS,
            spec=spec,
            parameter_id="layer0.input_layernorm",
        )


def test_glm54_rms_norm_gradients_layout_bitwise_and_accuracy() -> None:
    layouts = _make_layouts()
    weight = _rand_bf16((_TINY_H,), seed=131)
    reference_dx: dict[tuple[int, int], torch.Tensor] | None = None
    for name, layout in layouts.items():
        dx_map = _rms_norm_grad_map(layout, weight, _TINY_SPEC)
        if reference_dx is None:
            reference_dx = dx_map
        else:
            _assert_maps_bitwise_equal(reference_dx, dx_map, label=f"rms_norm dx {name}")

    canonical = layouts["canonical"]
    x = canonical.hidden.reshape(_N_ACTIVE, _TINY_H)
    dy = canonical.dy.reshape(_N_ACTIVE, _TINY_H)
    x_leaf = x.detach().clone().requires_grad_(True)
    weight_leaf = weight.detach().clone().requires_grad_(True)
    out = glm54_rms_norm(x_leaf, weight_leaf, spec=_TINY_SPEC)
    out.backward(dy)
    assert x_leaf.grad is not None and weight_leaf.grad is not None
    assert x_leaf.grad.dtype == torch.bfloat16
    assert weight_leaf.grad.dtype == torch.bfloat16

    # Independent FP32 autograd reference for dx (reduction gradient tolerance).
    x32 = x.float().requires_grad_(True)
    w32 = weight.float().requires_grad_(True)
    y_ref = NativeRMSNormOp().forward_fp32(x32, w32, eps=GLM54_RMS_NORM_EPS)
    dx_ref, dw_ref = torch.autograd.grad(y_ref, (x32, w32), dy.float())
    _assert_accuracy(
        x_leaf.grad,
        dx_ref,
        judgment="gradient_accuracy",
        op_class="reduction",
    )
    _assert_accuracy(
        weight_leaf.grad,
        dw_ref,
        judgment="gradient_accuracy",
        op_class="reduction",
    )


@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_glm54_canonical_rms_norm_layouts_and_reference(weight_dtype: torch.dtype) -> None:
    layouts = _make_layouts()
    weight = (
        _rand_bf16((_TINY_H,), seed=901)
        if weight_dtype == torch.bfloat16
        else _randn((_TINY_H,), seed=901, dtype=weight_dtype)
    )
    reference: dict[str, Any] | None = None
    for name, layout in layouts.items():
        result = _canonical_rms_layout(layout, _TINY_SPEC, weight_dtype=weight_dtype)
        assert len(result["output"]) == _N_ACTIVE
        assert len(result["dx"]) == _N_ACTIVE
        assert result["dw"].dtype == weight_dtype
        total = _layout_total(layout)
        x_flat = layout.hidden.reshape(total, _TINY_H)
        dy_flat = layout.dy.reshape(total, _TINY_H)
        keys_flat = _flat_keys(layout.keys)
        expected_dw = _rmsnorm_dw_reference(
            x_flat,
            weight,
            dy_flat,
            keys_flat,
            eps=GLM54_RMS_NORM_EPS,
        )
        _assert_raw_equal(result["dw"], expected_dw)
        if reference is None:
            reference = result
        else:
            _assert_maps_bitwise_equal(
                reference["output"], result["output"], label=f"canonical rms forward {name}"
            )
            _assert_maps_bitwise_equal(
                reference["dx"], result["dx"], label=f"canonical rms dx {name}"
            )
            _assert_raw_equal(reference["dw"], result["dw"])

    canonical = layouts["canonical"]
    assert reference is not None
    x_flat = canonical.hidden.reshape(_N_ACTIVE, _TINY_H)
    dy_flat = canonical.dy.reshape(_N_ACTIVE, _TINY_H)
    # Forward BF16 output vs FP32 gold and gradients vs FP32 autograd.
    x_leaf = x_flat.detach().clone().requires_grad_(True)
    weight_leaf = weight.detach().clone().requires_grad_(True)
    keys_flat = _flat_keys(canonical.keys)
    with canonical_backward_session() as session:
        out = glm54_canonical_rms_norm(
            x_leaf,
            weight_leaf,
            keys_flat,
            spec=_TINY_SPEC,
            parameter_id="layer0.input_layernorm",
        )
        out.backward(dy_flat)
        session.validate_complete()
    gold = NativeRMSNormOp().forward_fp32(x_flat, weight, eps=GLM54_RMS_NORM_EPS)
    _assert_accuracy(out.detach(), gold, judgment="forward_accuracy", op_class="reduction")
    x32 = x_flat.float().requires_grad_(True)
    w32 = weight.float().requires_grad_(True)
    y_ref = NativeRMSNormOp().forward_fp32(x32, w32, eps=GLM54_RMS_NORM_EPS)
    dx_ref, dw_ref = torch.autograd.grad(y_ref, (x32, w32), dy_flat.float())
    _assert_accuracy(x_leaf.grad, dx_ref, judgment="gradient_accuracy", op_class="reduction")
    _assert_accuracy(
        weight_leaf.grad,
        dw_ref,
        judgment="gradient_accuracy",
        op_class="reduction",
        dtype=weight_dtype,
    )


def test_glm54_canonical_rms_norm_glm_width_and_padding_semantics() -> None:
    hidden = GLM54_HIDDEN_SIZE
    gen = torch.Generator().manual_seed(141)
    x = torch.randn((2, hidden), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    dy = torch.randn((2, hidden), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    keys = torch.tensor([[0, 0], [0, 1]], dtype=torch.long)
    weight = torch.randn(hidden, generator=gen, dtype=torch.float32).to(torch.bfloat16)
    x_leaf = x.clone().requires_grad_(True)
    weight_leaf = weight.clone().requires_grad_(True)
    with canonical_backward_session() as session:
        out = glm54_canonical_rms_norm(
            x_leaf,
            weight_leaf,
            keys,
            spec=GLM54_SPEC,
            parameter_id="layer0.input_layernorm",
        )
        out.backward(dy)
        session.validate_complete()
    gold = NativeRMSNormOp().forward_fp32(x, weight, eps=GLM54_RMS_NORM_EPS)
    _assert_accuracy(out.detach(), gold, judgment="forward_accuracy", op_class="reduction")
    x32 = x.float().requires_grad_(True)
    w32 = weight.float().requires_grad_(True)
    y_ref = NativeRMSNormOp().forward_fp32(x32, w32, eps=GLM54_RMS_NORM_EPS)
    dx_ref, dw_ref = torch.autograd.grad(y_ref, (x32, w32), dy.float())
    _assert_accuracy(x_leaf.grad, dx_ref, judgment="gradient_accuracy", op_class="reduction")
    _assert_accuracy(weight_leaf.grad, dw_ref, judgment="gradient_accuracy", op_class="reduction")
    expected_dw = _rmsnorm_dw_reference(x, weight, dy, keys, eps=GLM54_RMS_NORM_EPS)
    _assert_raw_equal(weight_leaf.grad, expected_dw)

    # Padding rows with NaN input/upstream are excluded via keys=-1.
    x_pad = torch.cat([x, torch.full((1, hidden), float("nan"), dtype=torch.bfloat16)], 0)
    dy_pad = torch.cat([dy, torch.full((1, hidden), float("nan"), dtype=torch.bfloat16)], 0)
    keys_pad = torch.tensor([[0, 0], [0, 1], [-1, -1]], dtype=torch.long)
    x_pad_leaf = x_pad.clone().requires_grad_(True)
    w_pad_leaf = weight.clone().requires_grad_(True)
    with canonical_backward_session() as session:
        out_pad = glm54_canonical_rms_norm(
            x_pad_leaf,
            w_pad_leaf,
            keys_pad,
            spec=GLM54_SPEC,
            parameter_id="layer0.input_layernorm",
        )
        out_pad.backward(dy_pad)
        session.validate_complete()
    assert torch.isfinite(w_pad_leaf.grad).all()
    _assert_raw_equal(w_pad_leaf.grad, weight_leaf.grad)
    _assert_raw_equal(out_pad[:2].detach(), out.detach())
    assert torch.isfinite(x_pad_leaf.grad[:2]).all()
    _assert_raw_equal(x_pad_leaf.grad[:2], x_leaf.grad)

    # Finite non-zero padding upstream is excluded by keys=-1; treating the
    # same row as active changes dweight.
    extra_dy = _rand_bf16((1, hidden), seed=145)
    x_with_pad = torch.cat([x, x[:1].clone()], dim=0)
    dy_with_pad = torch.cat([dy, extra_dy], dim=0)
    w_excluded = weight.clone().requires_grad_(True)
    with canonical_backward_session() as session:
        out_excluded = glm54_canonical_rms_norm(
            x_with_pad,
            w_excluded,
            keys_pad,
            spec=GLM54_SPEC,
            parameter_id="layer0.input_layernorm",
        )
        out_excluded.backward(dy_with_pad)
        session.validate_complete()
    _assert_raw_equal(w_excluded.grad, weight_leaf.grad)
    keys_active = torch.tensor([[0, 0], [0, 1], [7, 7]], dtype=torch.long)
    w_active = weight.clone().requires_grad_(True)
    with canonical_backward_session() as session:
        out_active = glm54_canonical_rms_norm(
            x_with_pad,
            w_active,
            keys_active,
            spec=GLM54_SPEC,
            parameter_id="layer0.input_layernorm",
        )
        out_active.backward(dy_with_pad)
        session.validate_complete()
    assert not _raw_equal(w_active.grad, weight_leaf.grad)


def test_glm54_canonical_rms_norm_multi_use_visit_keys() -> None:
    hidden = _TINY_H
    x_a = _rand_bf16((3, hidden), seed=151)
    x_b = _rand_bf16((3, hidden), seed=152)
    dy_a = _rand_bf16((3, hidden), seed=153)
    dy_b = _rand_bf16((3, hidden), seed=154)
    weight = _rand_bf16((hidden,), seed=155)

    keys_a = torch.tensor([[0, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=torch.long)
    keys_b = torch.tensor([[1, 0, 0], [1, 0, 1], [1, 1, 0]], dtype=torch.long)
    weight_leaf = weight.clone().requires_grad_(True)
    with canonical_backward_session() as session:
        out_a = glm54_canonical_rms_norm(
            x_a,
            weight_leaf,
            keys_a,
            spec=_TINY_SPEC,
            parameter_id="layer0.core.input_layernorm",
        )
        out_b = glm54_canonical_rms_norm(
            x_b,
            weight_leaf,
            keys_b,
            spec=_TINY_SPEC,
            parameter_id="layer0.core.input_layernorm",
        )
        torch.autograd.backward([out_a, out_b], [dy_a, dy_b])
        session.validate_complete()
    assert weight_leaf.grad is not None
    combined = weight_leaf.grad.detach()

    x_all = torch.cat([x_a, x_b], dim=0)
    dy_all = torch.cat([dy_a, dy_b], dim=0)
    keys_all = torch.cat([keys_a, keys_b], dim=0)
    expected = _rmsnorm_dw_reference(x_all, weight, dy_all, keys_all, eps=GLM54_RMS_NORM_EPS)
    _assert_raw_equal(combined, expected)

    weight_visit0 = weight.clone().requires_grad_(True)
    with canonical_backward_session() as session:
        out = glm54_canonical_rms_norm(
            x_a,
            weight_visit0,
            keys_a,
            spec=_TINY_SPEC,
            parameter_id="layer0.core.input_layernorm",
        )
        out.backward(dy_a)
        session.validate_complete()
    weight_visit1 = weight.clone().requires_grad_(True)
    with canonical_backward_session() as session:
        out = glm54_canonical_rms_norm(
            x_b,
            weight_visit1,
            keys_b,
            spec=_TINY_SPEC,
            parameter_id="layer0.core.input_layernorm",
        )
        out.backward(dy_b)
        session.validate_complete()
    assert weight_visit0.grad is not None and weight_visit1.grad is not None
    assert not _raw_equal(weight_visit0.grad, weight_visit1.grad)
    assert not _raw_equal(combined, weight_visit0.grad)
    assert not _raw_equal(combined, weight_visit1.grad)

    # Width-2 chunked uses merge in logical order.
    keys_chunk = torch.tensor([[0, 0], [0, 1], [1, 0]], dtype=torch.long)
    x_chunk = torch.cat([x_a[:2], x_a[2:]])  # same rows, split below
    weight_chunk = weight.clone().requires_grad_(True)
    with canonical_backward_session() as session:
        out0 = glm54_canonical_rms_norm(
            x_chunk[:2],
            weight_chunk,
            keys_chunk[:2],
            spec=_TINY_SPEC,
            parameter_id="layer0.input_layernorm",
        )
        out1 = glm54_canonical_rms_norm(
            x_chunk[2:],
            weight_chunk,
            keys_chunk[2:],
            spec=_TINY_SPEC,
            parameter_id="layer0.input_layernorm",
        )
        torch.autograd.backward([out0, out1], [dy_a[:2], dy_a[2:]])
        session.validate_complete()
    weight_full = weight.clone().requires_grad_(True)
    with canonical_backward_session() as session:
        out_full = glm54_canonical_rms_norm(
            x_chunk,
            weight_full,
            keys_chunk,
            spec=_TINY_SPEC,
            parameter_id="layer0.input_layernorm",
        )
        out_full.backward(dy_a)
        session.validate_complete()
    _assert_raw_equal(weight_chunk.grad, weight_full.grad)

    # A duplicate active key within one use is rejected by validate_logical_keys.
    duplicate_keys = torch.tensor([[0, 0], [0, 0], [0, 1]], dtype=torch.long)
    with canonical_backward_session():
        with pytest.raises(ValueError, match="duplicate"):
            glm54_canonical_rms_norm(
                x_a,
                weight.clone().requires_grad_(True),
                duplicate_keys,
                spec=_TINY_SPEC,
                parameter_id="layer0.input_layernorm",
            )


def test_glm54_canonical_rms_norm_validation() -> None:
    x = _rand_bf16((3, _TINY_H), seed=161)
    weight = _rand_bf16((_TINY_H,), seed=162)
    keys = torch.tensor([[0, 0], [0, 1], [1, 0]], dtype=torch.long)
    with pytest.raises(RuntimeError, match="active backward session"):
        glm54_canonical_rms_norm(x, weight, keys, spec=_TINY_SPEC, parameter_id="n")
    with canonical_backward_session():
        with pytest.raises(ValueError, match="2D"):
            glm54_canonical_rms_norm(
                x.view(1, 3, _TINY_H),
                weight,
                keys,
                spec=_TINY_SPEC,
                parameter_id="n",
            )
        with pytest.raises(TypeError, match="BF16"):
            glm54_canonical_rms_norm(x.float(), weight, keys, spec=_TINY_SPEC, parameter_id="n")
        with pytest.raises(ValueError, match="eps"):
            glm54_canonical_rms_norm(x, weight, keys, eps=1e-6, spec=_TINY_SPEC, parameter_id="n")
        with pytest.raises(ValueError, match="T > 0"):
            glm54_canonical_rms_norm(
                torch.empty((0, _TINY_H), dtype=torch.bfloat16),
                weight,
                torch.empty((0, 2), dtype=torch.long),
                spec=_TINY_SPEC,
                parameter_id="n",
            )
        with pytest.raises(ValueError, match="rows"):
            glm54_canonical_rms_norm(x, weight, keys[:2], spec=_TINY_SPEC, parameter_id="n")
        with pytest.raises(ValueError, match="no active"):
            glm54_canonical_rms_norm(
                x,
                weight,
                torch.full_like(keys, -1),
                spec=_TINY_SPEC,
                parameter_id="n",
            )
        with pytest.raises(ValueError, match="parameter_id"):
            glm54_canonical_rms_norm(x, weight, keys, spec=_TINY_SPEC, parameter_id="")
        with pytest.raises(ValueError, match="weight"):
            glm54_canonical_rms_norm(x, weight[:-1], keys, spec=_TINY_SPEC, parameter_id="n")
        with pytest.raises(TypeError, match="weight dtype"):
            glm54_canonical_rms_norm(
                x,
                weight.to(torch.float16),
                keys,
                spec=_TINY_SPEC,
                parameter_id="n",
            )


def test_glm54_canonical_rms_norm_frozen_weight_session_complete() -> None:
    canonical = _make_layouts()["canonical"]
    hidden = canonical.hidden.reshape(_N_ACTIVE, _TINY_H)
    dy = canonical.dy.reshape(_N_ACTIVE, _TINY_H)
    keys = _flat_keys(canonical.keys)
    x_leaf = hidden.detach().clone().requires_grad_(True)
    weight = _rand_bf16((_TINY_H,), seed=871)
    with canonical_backward_session() as session:
        out = glm54_canonical_rms_norm(
            x_leaf,
            weight,
            keys,
            spec=_TINY_SPEC,
            parameter_id="frozen_norm",
        )
        out.backward(dy)
        session.validate_complete()
    assert weight.grad is None
    assert x_leaf.grad is not None and x_leaf.grad.dtype == torch.bfloat16
    reference_dx = _rms_norm_grad_map(canonical, weight, _TINY_SPEC)
    _assert_maps_bitwise_equal(
        reference_dx,
        _map_active_flat(x_leaf.grad, keys),
        label="frozen canonical rms dx",
    )


def test_glm54_layer_shell_canonical_frozen_norms_session_complete() -> None:
    canonical = _make_layouts()["canonical"]
    hidden = canonical.hidden.reshape(_N_ACTIVE, _TINY_H)
    dy = canonical.dy.reshape(_N_ACTIVE, _TINY_H)
    keys = _flat_keys(canonical.keys)
    w_in = _rand_bf16((_TINY_H,), seed=881)
    w_post_frozen = _rand_bf16((_TINY_H,), seed=882)

    def attn_fn(value: torch.Tensor) -> torch.Tensor:
        return (value.float() * 0.5 + 0.25).to(torch.bfloat16)

    def mlp_fn(value: torch.Tensor) -> torch.Tensor:
        return (value.float() * -0.25 + 0.5).to(torch.bfloat16)

    for post_trainable in (False, True):
        w_post = w_post_frozen.clone()
        if post_trainable:
            w_post.requires_grad_(True)
        hidden_leaf = hidden.detach().clone().requires_grad_(True)
        with canonical_backward_session() as session:
            out = glm54_layer_shell(
                hidden_leaf,
                input_norm_weight=w_in,
                post_norm_weight=w_post,
                attn_fn=attn_fn,
                mlp_fn=mlp_fn,
                logical_keys=keys,
                norm_parameter_ids=(
                    "layer0.input_layernorm",
                    "layer0.post_attention_layernorm",
                ),
                spec=_TINY_SPEC,
            )
            out.backward(dy)
            session.validate_complete()
        assert w_in.grad is None
        if post_trainable:
            assert w_post.grad is not None and torch.isfinite(w_post.grad).all()
        else:
            assert w_post.grad is None
        assert hidden_leaf.grad is not None
        assert torch.isfinite(hidden_leaf.grad).all()

        hidden_ref = hidden.detach().clone().requires_grad_(True)
        out_ref = glm54_layer_shell(
            hidden_ref,
            input_norm_weight=w_in,
            post_norm_weight=w_post_frozen,
            attn_fn=attn_fn,
            mlp_fn=mlp_fn,
            spec=_TINY_SPEC,
        )
        out_ref.backward(dy)
        _assert_raw_equal(out.detach(), out_ref.detach())
        _assert_accuracy(
            hidden_leaf.grad,
            hidden_ref.grad,
            judgment="gradient_accuracy",
            op_class="reduction",
        )


@pytest.mark.parametrize("grad_mode", ["no_grad", "inference_mode"])
def test_glm54_canonical_rms_norm_grad_disabled_fallback_cpu(grad_mode: str) -> None:
    canonical = _make_layouts()["canonical"]
    hidden = canonical.hidden.reshape(_N_ACTIVE, _TINY_H)
    keys = _flat_keys(canonical.keys)
    weight = _rand_bf16((_TINY_H,), seed=833)
    expected = glm54_rms_norm(hidden, weight, eps=GLM54_RMS_NORM_EPS, spec=_TINY_SPEC)
    weight_leaf = weight.clone().requires_grad_(True)
    with canonical_backward_session() as session:
        with getattr(torch, grad_mode)():
            direct_out = glm54_rms_norm(hidden, weight, eps=GLM54_RMS_NORM_EPS, spec=_TINY_SPEC)
            out = glm54_canonical_rms_norm(
                hidden,
                weight_leaf,
                keys,
                eps=GLM54_RMS_NORM_EPS,
                spec=_TINY_SPEC,
                parameter_id="layer0.input_layernorm",
            )
        assert not out.requires_grad and out.grad_fn is None
        assert not direct_out.requires_grad and direct_out.grad_fn is None
        assert session.uses == {}
        session.validate_complete()
    assert weight_leaf.grad is None
    _assert_raw_equal(direct_out, expected)
    _assert_raw_equal(out, expected)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("grad_mode", ["no_grad", "inference_mode"])
def test_glm54_canonical_embedding_grad_disabled_fallback_cpu(grad_mode: str) -> None:
    padded = _make_layouts()["padded_right"]
    weight = _rand_bf16((_TINY_V, _TINY_H), seed=843)
    expected = glm54_embedding(padded.ids, weight, spec=_TINY_SPEC)
    weight_leaf = weight.clone().requires_grad_(True)
    with canonical_backward_session() as session:
        with getattr(torch, grad_mode)():
            direct_out = glm54_embedding(padded.ids, weight, spec=_TINY_SPEC)
            out = glm54_canonical_embedding(
                padded.ids,
                weight_leaf,
                padded.keys,
                spec=_TINY_SPEC,
            )
        assert not out.requires_grad and out.grad_fn is None
        assert not direct_out.requires_grad and direct_out.grad_fn is None
        assert session.uses == {}
        session.validate_complete()
    assert weight_leaf.grad is None
    _assert_raw_equal(direct_out, expected)
    _assert_raw_equal(out, expected)
    assert tuple(out.shape) == tuple(padded.shape) + (_TINY_H,)


@pytest.mark.parametrize("grad_mode", ["no_grad", "inference_mode"])
def test_glm54_layer_shell_grad_disabled_fallback_cpu(grad_mode: str) -> None:
    canonical = _make_layouts()["canonical"]
    hidden = canonical.hidden.reshape(_N_ACTIVE, _TINY_H)
    keys = _flat_keys(canonical.keys)
    w_in = _rand_bf16((_TINY_H,), seed=853)
    w_post = _rand_bf16((_TINY_H,), seed=854)

    def attn_fn(value: torch.Tensor) -> torch.Tensor:
        return (value.float() * 0.5 + 0.25).to(torch.bfloat16)

    def mlp_fn(value: torch.Tensor) -> torch.Tensor:
        return (value.float() * -0.25 + 0.5).to(torch.bfloat16)

    expected = glm54_layer_shell(
        hidden,
        input_norm_weight=w_in,
        post_norm_weight=w_post,
        attn_fn=attn_fn,
        mlp_fn=mlp_fn,
        spec=_TINY_SPEC,
    )
    w_in_leaf = w_in.clone().requires_grad_(True)
    w_post_leaf = w_post.clone().requires_grad_(True)
    with canonical_backward_session() as session:
        with getattr(torch, grad_mode)():
            out = glm54_layer_shell(
                hidden,
                input_norm_weight=w_in_leaf,
                post_norm_weight=w_post_leaf,
                attn_fn=attn_fn,
                mlp_fn=mlp_fn,
                logical_keys=keys,
                spec=_TINY_SPEC,
            )
        assert not out.requires_grad and out.grad_fn is None
        assert session.uses == {}
        session.validate_complete()
    assert w_in_leaf.grad is None and w_post_leaf.grad is None
    _assert_raw_equal(out, expected)


def test_glm54_canonical_grad_disabled_does_not_consume_expected_uses_cpu() -> None:
    canonical = _make_layouts()["canonical"]
    hidden = canonical.hidden.reshape(_N_ACTIVE, _TINY_H)
    dy = canonical.dy.reshape(_N_ACTIVE, _TINY_H)
    keys = _flat_keys(canonical.keys)
    ids = canonical.ids.reshape(-1)
    norm_weight = _rand_bf16((_TINY_H,), seed=861)
    embedding_weight = _rand_bf16((_TINY_V, _TINY_H), seed=862)
    eval_norm_weight = norm_weight.clone().requires_grad_(True)
    eval_embedding_weight = embedding_weight.clone().requires_grad_(True)
    with canonical_backward_session() as session:
        session.expect_uses(1)
        with torch.no_grad():
            eval_norm = glm54_canonical_rms_norm(
                hidden,
                eval_norm_weight,
                keys,
                spec=_TINY_SPEC,
                parameter_id="layer0.input_layernorm",
            )
            eval_embedding = glm54_canonical_embedding(
                ids, eval_embedding_weight, keys, spec=_TINY_SPEC
            )
        assert not session.uses
        assert not eval_norm.requires_grad and not eval_embedding.requires_grad
        hidden_leaf = hidden.detach().clone().requires_grad_(True)
        norm_leaf = norm_weight.clone().requires_grad_(True)
        embedding_leaf = embedding_weight.clone().requires_grad_(True)
        out_norm = glm54_canonical_rms_norm(
            hidden_leaf,
            norm_leaf,
            keys,
            spec=_TINY_SPEC,
            parameter_id="layer0.input_layernorm",
        )
        out_embedding = glm54_canonical_embedding(ids, embedding_leaf, keys, spec=_TINY_SPEC)
        torch.autograd.backward([out_norm, out_embedding], [dy, dy])
        session.validate_complete()
    assert eval_norm_weight.grad is None and eval_embedding_weight.grad is None
    assert hidden_leaf.grad is not None and torch.isfinite(hidden_leaf.grad).all()
    assert norm_leaf.grad is not None and torch.isfinite(norm_leaf.grad).all()
    assert embedding_leaf.grad is not None and torch.isfinite(embedding_leaf.grad).all()


def test_rms_norm_adapter_registry_and_inventory_contracts() -> None:
    adapter = get_adapter("rms_norm")
    assert [tensor.name for tensor in adapter.tensors] == ["dx", "dweight"]
    assert adapter.op_class == "reduction"
    assert adapter.requirement == "required"
    inventory = {item.name: item for item in ELEMENTWISE_INVENTORY}
    assert "residual_add" in inventory
    residual = inventory["residual_add"]
    assert residual.differentiable is True
    assert residual.cuda_verdict == "pass"
    assert "torch.add" in residual.entry_point
    assert "residual_add" not in GRADIENT_ADAPTERS

    layouts = _make_layouts()
    dx_maps = []
    for layout in layouts.values():
        result = _canonical_rms_layout(layout, _TINY_SPEC, weight_seed=171)
        dx_maps.append(result["dx"])
    for candidate in dx_maps[1:]:
        _assert_maps_bitwise_equal(dx_maps[0], candidate, label="rms adapter dx")


# --------------------------------------------------------------------------- #
# A3 - Residual add and layer shell cast points.
# --------------------------------------------------------------------------- #


def test_glm54_residual_add_bitwise_and_crafted() -> None:
    spec = Glm54NormResidualSpec(hidden_size=8, vocab_size=8, rms_norm_eps=1e-5)
    left = torch.tensor(
        [
            [1.0, -0.0, 0.0, 2.0**-8, -1.0, 1.0e-30, 3.0, -3.0],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        ],
        dtype=torch.bfloat16,
    )
    right = torch.tensor(
        [
            [2.0**-8, 0.0, -0.0, 2.0**-8, 1.0, -1.0e-30, -3.0, 3.0],
            [2.0**-8, 2.0**-8, 2.0**-8, 2.0**-8, 2.0**-8, 2.0**-8, 2.0**-8, 2.0**-8],
        ],
        dtype=torch.bfloat16,
    )
    staged = (left.float() + right.float()).to(torch.bfloat16)
    out = glm54_residual_add(left, right, spec=spec)
    assert out.dtype == torch.bfloat16
    assert tuple(out.shape) == (2, 8)
    _assert_raw_equal(out, staged)
    _assert_raw_equal(out, torch.add(left, right))
    # The first row cancels to exact zeros, preserving signed zero where add does.
    _assert_raw_equal(
        glm54_residual_add(left[0], right[0], spec=spec), torch.add(left[0], right[0])
    )

    random_left = _rand_bf16((4, 8), seed=181)
    random_right = _rand_bf16((4, 8), seed=182)
    _assert_raw_equal(
        glm54_residual_add(random_left, random_right, spec=spec),
        torch.add(random_left, random_right),
    )

    left_leaf = left.clone().requires_grad_(True)
    right_leaf = right.clone().requires_grad_(True)
    out_grad = glm54_residual_add(left_leaf, right_leaf, spec=spec)
    dy = _rand_bf16((2, 8), seed=183)
    out_grad.backward(dy)
    _assert_raw_equal(left_leaf.grad, dy)
    _assert_raw_equal(right_leaf.grad, dy)

    empty_left = torch.empty((0, 8), dtype=torch.bfloat16)
    empty_right = torch.empty((0, 8), dtype=torch.bfloat16)
    empty_out = glm54_residual_add(empty_left, empty_right, spec=spec)
    assert tuple(empty_out.shape) == (0, 8)

    with pytest.raises(TypeError, match="BF16"):
        glm54_residual_add(left.float(), right.float(), spec=spec)
    with pytest.raises(ValueError, match="shape"):
        glm54_residual_add(left, right[:1], spec=spec)
    with pytest.raises(ValueError, match="last dimension"):
        glm54_residual_add(left[:, :-1].contiguous(), right[:, :-1].contiguous(), spec=spec)
    with pytest.raises(ValueError, match="device"):
        glm54_residual_add(
            left,
            torch.empty_like(right, device="meta"),
            spec=spec,
        )


def test_glm54_residual_cast_sequence_and_shell_fp32_stream_negative() -> None:
    spec = _TINY_SPEC
    delta_value = torch.tensor(2.0**-8, dtype=torch.bfloat16)
    hidden = torch.ones((4, _TINY_H), dtype=torch.bfloat16)
    delta = torch.full_like(hidden, delta_value)
    after_one = glm54_residual_add(hidden, delta, spec=spec)
    after_two = glm54_residual_add(after_one, delta, spec=spec)
    _assert_raw_equal(after_two, hidden)
    fp32_accumulated = (hidden.float() + delta.float() + delta.float()).to(torch.bfloat16)
    assert not _raw_equal(after_two, fp32_accumulated)
    assert float(fp32_accumulated[0, 0].item()) == 1.0078125

    unit_weight = torch.ones((_TINY_H,), dtype=torch.bfloat16)

    def attn_fn(value: torch.Tensor) -> torch.Tensor:
        return torch.full_like(value, delta_value)

    def mlp_fn(value: torch.Tensor) -> torch.Tensor:
        return torch.full_like(value, delta_value)

    shell_out = glm54_layer_shell(
        hidden,
        input_norm_weight=unit_weight,
        post_norm_weight=unit_weight,
        attn_fn=attn_fn,
        mlp_fn=mlp_fn,
        spec=spec,
    )
    _assert_raw_equal(shell_out, hidden)

    # A shell that kept an FP32 residual stream across the two additions would
    # produce 1.0078125 instead of the per-layer BF16 1.0.
    staged_fp32_stream = (hidden.float() + attn_fn(hidden).float() + mlp_fn(hidden).float()).to(
        torch.bfloat16
    )
    assert _raw_equal(staged_fp32_stream, fp32_accumulated)
    assert not _raw_equal(staged_fp32_stream, shell_out)


def test_glm54_layer_shell_forward_stages_reference() -> None:
    spec = _TINY_SPEC
    layouts = _make_layouts()
    canonical = layouts["canonical"]
    hidden = canonical.hidden.reshape(_N_ACTIVE, _TINY_H)
    weight_in = _rand_bf16((_TINY_H,), seed=191)
    weight_post = _rand_bf16((_TINY_H,), seed=192)
    captured: dict[str, torch.Tensor] = {}

    def attn_fn(value: torch.Tensor) -> torch.Tensor:
        captured["x"] = value.detach().clone()
        return (value.float() * 0.5 + 0.25).to(torch.bfloat16)

    def mlp_fn(value: torch.Tensor) -> torch.Tensor:
        captured["x2"] = value.detach().clone()
        return (value.float() * -0.25 + 0.5).to(torch.bfloat16)

    out = glm54_layer_shell(
        hidden,
        input_norm_weight=weight_in,
        post_norm_weight=weight_post,
        attn_fn=attn_fn,
        mlp_fn=mlp_fn,
        spec=spec,
    )
    assert out.dtype == torch.bfloat16

    h64 = hidden.double()
    w_in64 = weight_in.double()
    w_post64 = weight_post.double()
    x_ref = _ref_norm64(h64, w_in64, spec.rms_norm_eps)
    attn_ref = _bf16_ste(x_ref * 0.5 + 0.25)
    h_attn_ref = _ref_residual64(h64, attn_ref)
    x2_ref = _ref_norm64(h_attn_ref, w_post64, spec.rms_norm_eps)
    mlp_ref = _bf16_ste(x2_ref * -0.25 + 0.5)
    out_ref = _ref_residual64(h_attn_ref, mlp_ref)

    _assert_accuracy(
        captured["x"],
        x_ref,
        judgment="forward_accuracy",
        op_class="reduction",
    )
    _assert_accuracy(
        captured["x2"],
        x2_ref,
        judgment="forward_accuracy",
        op_class="reduction",
    )
    _assert_accuracy(
        out,
        out_ref,
        judgment="forward_accuracy",
        op_class="elementwise",
    )

    # 3D leading shape and non-contiguous hidden produce the same result.
    out_3d = glm54_layer_shell(
        hidden.view(4, 5, _TINY_H),
        input_norm_weight=weight_in,
        post_norm_weight=weight_post,
        attn_fn=attn_fn,
        mlp_fn=mlp_fn,
        spec=spec,
    )
    assert tuple(out_3d.shape) == (4, 5, _TINY_H)
    _assert_raw_equal(out_3d.reshape(out.shape), out)
    assert captured["x"].dtype == torch.bfloat16
    assert captured["x2"].dtype == torch.bfloat16
    non_contiguous = hidden.view(2, 10, _TINY_H).transpose(0, 1).contiguous().transpose(0, 1)
    assert not non_contiguous.is_contiguous()
    _assert_raw_equal(
        glm54_layer_shell(
            non_contiguous,
            input_norm_weight=weight_in,
            post_norm_weight=weight_post,
            attn_fn=attn_fn,
            mlp_fn=mlp_fn,
            spec=spec,
        ).reshape(out.shape),
        out,
    )

    # Padding rows (finite or non-finite) do not perturb active rows.
    padded = layouts["padded_right"]
    keys_flat = _flat_keys(padded.keys)
    pad_mask = keys_flat[:, 0] < 0
    padded_hidden = padded.hidden.reshape(-1, _TINY_H).clone()
    padded_hidden[pad_mask] = float("nan")
    padded_out = glm54_layer_shell(
        padded_hidden,
        input_norm_weight=weight_in,
        post_norm_weight=weight_post,
        attn_fn=attn_fn,
        mlp_fn=mlp_fn,
        spec=spec,
    )
    active_map = _map_active_flat(out.detach(), _flat_keys(canonical.keys))
    padded_map = _map_active_flat(padded_out.detach(), keys_flat)
    _assert_maps_bitwise_equal(active_map, padded_map, label="shell padding NaN")


def test_glm54_layer_shell_gradients_reference_and_branch_sensitivity() -> None:
    spec = _TINY_SPEC
    canonical = _make_layouts()["canonical"]
    hidden = canonical.hidden.reshape(_N_ACTIVE, _TINY_H)
    dy = canonical.dy.reshape(_N_ACTIVE, _TINY_H)
    weight_in = _rand_bf16((_TINY_H,), seed=201)
    weight_post = _rand_bf16((_TINY_H,), seed=202)

    def run_with_scale(attn_scale: float, mlp_scale: float):
        hidden_leaf = hidden.detach().clone().requires_grad_(True)
        w_in_leaf = weight_in.detach().clone().requires_grad_(True)
        w_post_leaf = weight_post.detach().clone().requires_grad_(True)

        def attn_fn(value: torch.Tensor) -> torch.Tensor:
            return (value.float() * attn_scale + 0.25).to(torch.bfloat16)

        def mlp_fn(value: torch.Tensor) -> torch.Tensor:
            return (value.float() * mlp_scale + 0.5).to(torch.bfloat16)

        out = glm54_layer_shell(
            hidden_leaf,
            input_norm_weight=w_in_leaf,
            post_norm_weight=w_post_leaf,
            attn_fn=attn_fn,
            mlp_fn=mlp_fn,
            spec=spec,
        )
        out.backward(dy)
        assert hidden_leaf.grad is not None
        assert w_in_leaf.grad is not None and w_post_leaf.grad is not None
        return (
            out.detach(),
            hidden_leaf.grad.detach(),
            w_in_leaf.grad.detach(),
            w_post_leaf.grad.detach(),
        )

    out_full, d_hidden, d_in, d_post = run_with_scale(0.5, -0.25)
    _, d_hidden_no_attn, _, _ = run_with_scale(0.0, -0.25)
    _, d_hidden_no_mlp, _, _ = run_with_scale(0.5, 0.0)
    assert not torch.allclose(d_hidden, d_hidden_no_attn)
    assert not torch.allclose(d_hidden, d_hidden_no_mlp)

    # Independent FP64 STE reference of the staged BF16 forward.
    h64 = hidden.double().requires_grad_(True)
    wi64 = weight_in.double().requires_grad_(True)
    wp64 = weight_post.double().requires_grad_(True)
    x64 = _ref_norm64(h64, wi64, spec.rms_norm_eps)
    attn64 = _bf16_ste(x64 * 0.5 + 0.25)
    h_attn64 = _ref_residual64(h64, attn64)
    x2_64 = _ref_norm64(h_attn64, wp64, spec.rms_norm_eps)
    mlp64 = _bf16_ste(x2_64 * -0.25 + 0.5)
    out64 = _ref_residual64(h_attn64, mlp64)
    dh64, di64, dp64 = torch.autograd.grad(out64, (h64, wi64, wp64), dy.double())
    _assert_accuracy(d_hidden, dh64, judgment="gradient_accuracy", op_class="reduction")
    _assert_accuracy(d_in, di64, judgment="gradient_accuracy", op_class="reduction")
    _assert_accuracy(d_post, dp64, judgment="gradient_accuracy", op_class="reduction")
    _assert_accuracy(
        out_full,
        out64.detach(),
        judgment="forward_accuracy",
        op_class="elementwise",
    )


def test_glm54_layer_shell_canonical_layouts_and_shared_norm() -> None:
    spec = _TINY_SPEC
    layouts = _make_layouts()
    reference: dict[str, Any] | None = None
    for name, layout in layouts.items():
        result = _shell_canonical_layout(layout, spec)
        assert len(result["output"]) == _N_ACTIVE
        assert len(result["dx"]) == _N_ACTIVE
        if reference is None:
            reference = result
        else:
            _assert_maps_bitwise_equal(
                reference["output"], result["output"], label=f"shell canonical output {name}"
            )
            _assert_maps_bitwise_equal(
                reference["dx"], result["dx"], label=f"shell canonical dx {name}"
            )
            _assert_raw_equal(reference["dw_in"], result["dw_in"])
            _assert_raw_equal(reference["dw_post"], result["dw_post"])

    assert reference is not None
    canonical = layouts["canonical"]
    hidden = canonical.hidden.reshape(_N_ACTIVE, _TINY_H)
    dy = canonical.dy.reshape(_N_ACTIVE, _TINY_H)

    # Canonical shell norm grads agree with the non-canonical shell path.
    hidden_leaf = hidden.detach().clone().requires_grad_(True)
    w_in = _rand_bf16((_TINY_H,), seed=401).requires_grad_(True)
    w_post = _rand_bf16((_TINY_H,), seed=402).requires_grad_(True)

    def attn_fn(value: torch.Tensor) -> torch.Tensor:
        return (value.float() * 0.5 + 0.25).to(torch.bfloat16)

    def mlp_fn(value: torch.Tensor) -> torch.Tensor:
        return (value.float() * -0.25 + 0.5).to(torch.bfloat16)

    out = glm54_layer_shell(
        hidden_leaf,
        input_norm_weight=w_in,
        post_norm_weight=w_post,
        attn_fn=attn_fn,
        mlp_fn=mlp_fn,
        spec=spec,
    )
    out.backward(dy)
    _assert_accuracy(
        reference["dw_in"], w_in.grad, judgment="gradient_accuracy", op_class="reduction"
    )
    _assert_accuracy(
        reference["dw_post"], w_post.grad, judgment="gradient_accuracy", op_class="reduction"
    )

    # Canonical shell with NaN padding rows keeps active outputs/grads bitwise
    # identical to the unpadded canonical layout; padding keys=-1 exclude them.
    padded = layouts["padded_right"]
    keys_flat = _flat_keys(padded.keys)
    pad_mask = keys_flat[:, 0] < 0
    padded_hidden = padded.hidden.reshape(-1, _TINY_H).clone()
    padded_dy = padded.dy.reshape(-1, _TINY_H).clone()
    padded_hidden[pad_mask] = float("nan")
    padded_dy[pad_mask] = float("nan")
    padded_result = _shell_canonical_layout(
        padded,
        spec,
        hidden_override=padded_hidden.reshape(padded.shape + (_TINY_H,)),
        dy_override=padded_dy.reshape(padded.shape + (_TINY_H,)),
    )
    assert torch.isfinite(padded_result["dw_in"]).all()
    assert torch.isfinite(padded_result["dw_post"]).all()
    _assert_raw_equal(padded_result["dw_in"], reference["dw_in"])
    _assert_raw_equal(padded_result["dw_post"], reference["dw_post"])
    _assert_maps_bitwise_equal(
        reference["output"], padded_result["output"], label="shell NaN padding output"
    )
    _assert_maps_bitwise_equal(reference["dx"], padded_result["dx"], label="shell NaN padding dx")


def test_glm54_layer_shell_negative_callbacks_and_contracts() -> None:
    spec = _TINY_SPEC
    hidden = _rand_bf16((4, _TINY_H), seed=211)
    weight = _rand_bf16((_TINY_H,), seed=212)

    def good_attn(value: torch.Tensor) -> torch.Tensor:
        return (value.float() * 0.5).to(torch.bfloat16)

    def good_mlp(value: torch.Tensor) -> torch.Tensor:
        return (value.float() * -0.5).to(torch.bfloat16)

    def fp32_attn(value: torch.Tensor) -> torch.Tensor:
        return value.float()

    def bad_shape_mlp(value: torch.Tensor) -> torch.Tensor:
        return value[:, :-1].contiguous()

    def non_contiguous_attn(value: torch.Tensor) -> torch.Tensor:
        buffer = torch.empty(*value.shape[:-1], value.shape[-1] * 2, dtype=torch.bfloat16)
        return buffer[..., ::2]

    def none_mlp(value: torch.Tensor):
        return None

    with pytest.raises(TypeError, match="BF16"):
        glm54_layer_shell(
            hidden.float(),
            input_norm_weight=weight,
            post_norm_weight=weight,
            attn_fn=good_attn,
            mlp_fn=good_mlp,
            spec=spec,
        )
    with pytest.raises(TypeError, match="BF16"):
        glm54_layer_shell(
            hidden,
            input_norm_weight=weight,
            post_norm_weight=weight,
            attn_fn=fp32_attn,
            mlp_fn=good_mlp,
            spec=spec,
        )
    with pytest.raises(ValueError, match="shape"):
        glm54_layer_shell(
            hidden,
            input_norm_weight=weight,
            post_norm_weight=weight,
            attn_fn=good_attn,
            mlp_fn=bad_shape_mlp,
            spec=spec,
        )
    with pytest.raises(ValueError, match="contiguous"):
        glm54_layer_shell(
            hidden,
            input_norm_weight=weight,
            post_norm_weight=weight,
            attn_fn=non_contiguous_attn,
            mlp_fn=good_mlp,
            spec=spec,
        )
    with pytest.raises(TypeError, match="Tensor"):
        glm54_layer_shell(
            hidden,
            input_norm_weight=weight,
            post_norm_weight=weight,
            attn_fn=good_attn,
            mlp_fn=none_mlp,
            spec=spec,
        )
    with pytest.raises(ValueError, match="T > 0"):
        glm54_layer_shell(
            torch.empty((0, _TINY_H), dtype=torch.bfloat16),
            input_norm_weight=weight,
            post_norm_weight=weight,
            attn_fn=good_attn,
            mlp_fn=good_mlp,
            spec=spec,
        )
    keys = torch.tensor([[0, 0], [0, 1], [0, 2], [0, 3]], dtype=torch.long)
    with pytest.raises(RuntimeError, match="active canonical backward session"):
        glm54_layer_shell(
            hidden,
            input_norm_weight=weight,
            post_norm_weight=weight,
            attn_fn=good_attn,
            mlp_fn=good_mlp,
            logical_keys=keys,
            spec=spec,
        )
    with canonical_backward_session():
        with pytest.raises(ValueError, match="leading shape"):
            glm54_layer_shell(
                hidden,
                input_norm_weight=weight,
                post_norm_weight=weight,
                attn_fn=good_attn,
                mlp_fn=good_mlp,
                logical_keys=keys[:3],
                spec=spec,
            )
        with pytest.raises(ValueError, match="no active"):
            glm54_layer_shell(
                hidden,
                input_norm_weight=weight,
                post_norm_weight=weight,
                attn_fn=good_attn,
                mlp_fn=good_mlp,
                logical_keys=torch.full_like(keys, -1),
                spec=spec,
            )
        with pytest.raises(ValueError, match="duplicate"):
            glm54_layer_shell(
                hidden,
                input_norm_weight=weight,
                post_norm_weight=weight,
                attn_fn=good_attn,
                mlp_fn=good_mlp,
                logical_keys=torch.tensor([[0, 0], [0, 0], [0, 2], [0, 3]], dtype=torch.long),
                spec=spec,
            )
        with pytest.raises(ValueError, match="inactive"):
            glm54_layer_shell(
                hidden,
                input_norm_weight=weight,
                post_norm_weight=weight,
                attn_fn=good_attn,
                mlp_fn=good_mlp,
                logical_keys=torch.tensor([[-1, 0], [0, 1], [0, 2], [0, 3]], dtype=torch.long),
                spec=spec,
            )
        with pytest.raises(ValueError, match="negative"):
            glm54_layer_shell(
                hidden,
                input_norm_weight=weight,
                post_norm_weight=weight,
                attn_fn=good_attn,
                mlp_fn=good_mlp,
                logical_keys=torch.tensor([[0, -1], [0, 1], [0, 2], [0, 3]], dtype=torch.long),
                spec=spec,
            )
        with pytest.raises(ValueError, match="distinct"):
            glm54_layer_shell(
                hidden,
                input_norm_weight=weight.clone().requires_grad_(True),
                post_norm_weight=weight.clone().requires_grad_(True),
                attn_fn=good_attn,
                mlp_fn=good_mlp,
                logical_keys=keys,
                norm_parameter_ids=("same", "same"),
                spec=spec,
            )
        with pytest.raises(ValueError, match="two parameter ids"):
            glm54_layer_shell(
                hidden,
                input_norm_weight=weight.clone().requires_grad_(True),
                post_norm_weight=weight.clone().requires_grad_(True),
                attn_fn=good_attn,
                mlp_fn=good_mlp,
                logical_keys=keys,
                norm_parameter_ids=("only_one",),
                spec=spec,
            )


# --------------------------------------------------------------------------- #
# A5 - LoRA adapter cast points and gradients into the adapter path.
# --------------------------------------------------------------------------- #


def test_staged_lora_cast_points_zero_init_and_validation() -> None:
    hidden = 32
    out_features = 24
    x = _rand_bf16((5, hidden), seed=221)
    base, a, b = _lora_params(out_features, hidden, seed=222)
    dy = _rand_bf16((5, out_features), seed=223)

    x_leaf = x.clone().requires_grad_(True)
    base_leaf = base.clone().requires_grad_(True)
    a_leaf = a.clone().requires_grad_(True)
    b_leaf = b.clone().requires_grad_(True)
    out = _staged_lora(x_leaf, base_leaf, a_leaf, b_leaf)
    grads = torch.autograd.grad(out, (x_leaf, base_leaf, a_leaf, b_leaf), dy)
    assert all(torch.isfinite(g).all() for g in grads)
    assert all(int((g != 0).sum()) > 0 for g in grads)

    # Cast point vs independent FP64 STE reference.
    x64 = x.double().requires_grad_(True)
    base64 = base.double().requires_grad_(True)
    a64 = a.double().requires_grad_(True)
    b64 = b.double().requires_grad_(True)
    out64 = _ref_lora64(x64, base64, a64, b64)
    grads64 = torch.autograd.grad(out64, (x64, base64, a64, b64), dy.double())
    _assert_accuracy(
        out.detach(),
        out64.detach(),
        judgment="forward_accuracy",
        op_class="elementwise",
    )
    for name, candidate, reference in zip(("dx", "dbase", "dA", "dB"), grads, grads64, strict=True):
        _assert_accuracy(
            candidate.to(torch.bfloat16),
            reference,
            judgment="gradient_accuracy",
            op_class="reduction",
        )
        assert torch.isfinite(candidate).all(), name

    # Pure-PyTorch autograd staged forward cross-check.
    x_auto = x.clone().requires_grad_(True)
    base_auto = base.clone().requires_grad_(True)
    a_auto = a.clone().requires_grad_(True)
    b_auto = b.clone().requires_grad_(True)
    y_base = (x_auto.float() @ base_auto.float().t()).to(torch.bfloat16)
    h_auto = (x_auto.float() @ a_auto.float().t()).to(torch.bfloat16)
    delta = (h_auto.float() @ b_auto.float().t()) * (
        float(GLM54_LORA_ALPHA) / float(GLM54_LORA_RANK)
    )
    y_auto = (y_base.float() + delta).to(torch.bfloat16)
    auto_grads = torch.autograd.grad(y_auto, (x_auto, base_auto, a_auto, b_auto), dy)
    _assert_raw_equal(out.detach(), y_auto.detach())
    for candidate, reference in zip(grads, auto_grads, strict=True):
        _assert_accuracy(
            candidate.to(torch.bfloat16),
            reference.float(),
            judgment="gradient_accuracy",
            op_class="reduction",
        )

    # Wrong cast / scale formulas are detectable.
    h64 = (x.float() @ a.float().t()).to(torch.bfloat16).float()
    delta32 = (h64 @ b.float().t()) * 2.0
    y_base = (x.float() @ base.float().t()).to(torch.bfloat16)
    correct = (y_base.float() + delta32).to(torch.bfloat16)
    missing_scale = (y_base.float() + delta32 / 2.0).to(torch.bfloat16)
    scaled_base = ((y_base.float() + delta32) * 2.0).to(torch.bfloat16)
    wrong_alpha = (
        y_base.float() + (h64 @ b.float().t()) * (float(GLM54_LORA_RANK) / float(GLM54_LORA_ALPHA))
    ).to(torch.bfloat16)
    for wrong in (missing_scale, scaled_base, wrong_alpha):
        report = _accuracy(
            wrong,
            out64.detach().to(torch.bfloat16),
            judgment="forward_accuracy",
            op_class="elementwise",
        )
        assert report["passed"] is False
    _assert_raw_equal(out.detach(), correct)

    # Crafted cancellation shows BF16-rounding delta before the add is wrong.
    crafted_x = torch.zeros((1, 16), dtype=torch.bfloat16)
    crafted_x[0, 0] = 10.0
    crafted_x[0, 1] = 1.0
    crafted_a = torch.zeros((16, 16), dtype=torch.bfloat16)
    crafted_a[0, 0] = 1.0
    crafted_a[1, 1] = 1.0
    crafted_b = torch.zeros((16, 16), dtype=torch.bfloat16)
    # h = [10, 1]; delta = 2 * (10 * 10 + 1 * 0.0625) = 200.125, which is not
    # BF16-representable. With base = -200 the correct add is 0.125; rounding
    # delta to BF16 first gives 200.0 and the sum becomes 0.0.
    crafted_b[0, 0] = 10.0
    crafted_b[0, 1] = 0.0625
    crafted_base = torch.zeros((16, 16), dtype=torch.bfloat16)
    crafted_base[0, 0] = -20.0  # y_base[0, 0] = 10 * -20 = -200 (exact)
    crafted_y = _staged_lora(crafted_x, crafted_base, crafted_a, crafted_b)
    h_c = (crafted_x.float() @ crafted_a.float().t()).to(torch.bfloat16)
    delta_c = (h_c.float() @ crafted_b.float().t()) * 2.0
    y_base_c = (crafted_x.float() @ crafted_base.float().t()).to(torch.bfloat16)
    correct_c = (y_base_c.float() + delta_c).to(torch.bfloat16)
    pre_rounded = (y_base_c.float() + delta_c.to(torch.bfloat16).float()).to(torch.bfloat16)
    _assert_raw_equal(crafted_y, correct_c)
    assert not _raw_equal(crafted_y, pre_rounded)

    # Zero-init expectations from the pinned formula.
    for zero_which in ("b", "a"):
        a_zero = a.clone()
        b_zero = b.clone()
        if zero_which == "b":
            b_zero.zero_()
        else:
            a_zero.zero_()
        x_leaf = x.clone().requires_grad_(True)
        base_leaf = base.clone().requires_grad_(True)
        a_leaf = a_zero.clone().requires_grad_(True)
        b_leaf = b_zero.clone().requires_grad_(True)
        out_zero = _staged_lora(x_leaf, base_leaf, a_leaf, b_leaf)
        grad_x, grad_base, grad_a, grad_b = torch.autograd.grad(
            out_zero, (x_leaf, base_leaf, a_leaf, b_leaf), dy
        )
        assert torch.isfinite(grad_a).all() and torch.isfinite(grad_b).all()
        if zero_which == "b":
            assert int((grad_a != 0).sum()) == 0
            assert int((grad_b != 0).sum()) > 0
        else:
            assert int((grad_b != 0).sum()) == 0
            assert int((grad_a != 0).sum()) > 0
        assert torch.isfinite(grad_base).all() and torch.isfinite(grad_x).all()

    # Both A and B zero: base-only output and dA = dB = 0.
    x_leaf = x.clone().requires_grad_(True)
    base_leaf = base.clone().requires_grad_(True)
    a_leaf = torch.zeros_like(a).requires_grad_(True)
    b_leaf = torch.zeros_like(b).requires_grad_(True)
    out_none = _staged_lora(x_leaf, base_leaf, a_leaf, b_leaf)
    grad_x, grad_base, grad_a, grad_b = torch.autograd.grad(
        out_none, (x_leaf, base_leaf, a_leaf, b_leaf), dy
    )
    expected_base_only = (x.float() @ base.float().t()).to(torch.bfloat16)
    _assert_raw_equal(out_none.detach(), expected_base_only)
    assert int((grad_a != 0).sum()) == 0
    assert int((grad_b != 0).sum()) == 0
    expected_dx = (dy.float() @ base.float()).to(torch.bfloat16)
    _assert_raw_equal(grad_x, expected_dx)
    assert torch.isfinite(grad_base).all()

    # Rank / alpha / dtype / shape validation.
    with pytest.raises(ValueError, match="rank"):
        _staged_lora(x, base, a[:8], b[:, :8].contiguous())
    with pytest.raises(ValueError, match="alpha"):
        _staged_lora(x, base, a, b, alpha=16.0)
    with pytest.raises(TypeError, match="BF16"):
        _staged_lora(x.float(), base, a, b)
    with pytest.raises(TypeError, match="BF16"):
        _staged_lora(x, base, a.float(), b)
    with pytest.raises(ValueError, match="base_weight shape"):
        _staged_lora(x, base[:-1].contiguous(), a, b)
    with pytest.raises(ValueError, match="width"):
        _staged_lora(x[:, :-1].contiguous(), base, a, b)


def _run_dense_chain(
    mode: str,
    intermediate: int,
    *,
    T: int = 5,
    hidden: int = 32,
    vocab_size: int = 128,
    seed: int = 300,
    device: torch.device | str = "cpu",
    keys_override: torch.Tensor | None = None,
    pad_upstream_scale: float = 0.0,
) -> dict[str, Any]:
    dev = torch.device(device)
    spec = Glm54NormResidualSpec(
        hidden_size=hidden, vocab_size=vocab_size, rms_norm_eps=GLM54_RMS_NORM_EPS
    )
    ids = torch.arange(3, 3 + T, dtype=torch.long, device=dev)
    if keys_override is None:
        keys = torch.tensor([[index, 0] for index in range(T)], dtype=torch.long, device=dev)
    else:
        keys = keys_override.to(device=dev, dtype=torch.long)
    embedding = _rand_bf16((vocab_size, hidden), seed=seed, device=dev)
    w_in = (_rand_bf16((hidden,), seed=seed + 1, device=dev) * 0.1 + 0.8).to(torch.bfloat16)
    w_out = (_rand_bf16((hidden,), seed=seed + 2, device=dev) * 0.1 + 0.9).to(torch.bfloat16)
    params: dict[str, torch.Tensor] = {}
    params["gate_base"], params["gate_a"], params["gate_b"] = _lora_params(
        intermediate, hidden, seed=seed + 3, device=dev
    )
    params["up_base"], params["up_a"], params["up_b"] = _lora_params(
        intermediate, hidden, seed=seed + 6, device=dev
    )
    params["down_base"], params["down_a"], params["down_b"] = _lora_params(
        hidden, intermediate, seed=seed + 9, device=dev
    )
    dy = _rand_bf16((T, hidden), seed=seed + 12, device=dev)
    pad_rows = keys[:, 0] < 0
    if bool(pad_rows.any()):
        if float(pad_upstream_scale) == 0.0:
            dy = dy.clone()
            dy[pad_rows] = 0.0
        else:
            pad_noise = _rand_bf16((int(pad_rows.sum().item()), hidden), seed=seed + 13, device=dev)
            dy = dy.clone()
            dy[pad_rows] = pad_noise * float(pad_upstream_scale)
    frozen_after = {key: value.clone() for key, value in params.items()}

    if mode == "frozen":
        embedding_leaf = embedding.clone()
        w_in_leaf = w_in.clone()
        w_out_leaf = w_out.clone()
        for key in params:
            params[key] = params[key].clone()
        for key in ("gate_a", "gate_b", "up_a", "up_b", "down_a", "down_b"):
            params[key].requires_grad_(True)
        hidden_bias = glm54_embedding(ids, embedding_leaf, spec=spec)
        x = glm54_rms_norm(hidden_bias, w_in_leaf, spec=spec)
        gate = _staged_lora(x, params["gate_base"], params["gate_a"], params["gate_b"])
        up = _staged_lora(x, params["up_base"], params["up_a"], params["up_b"])
        mid = _swiglu_stub(gate, up)
        down = _staged_lora(mid, params["down_base"], params["down_a"], params["down_b"])
        out = glm54_residual_add(hidden_bias, down, spec=spec)
        x2 = glm54_rms_norm(out, w_out_leaf, spec=spec)
        stages = {
            "hidden_bias": hidden_bias.detach(),
            "x": x.detach(),
            "gate": gate.detach(),
            "up": up.detach(),
            "mid": mid.detach(),
            "down": down.detach(),
            "residual": out.detach(),
            "x2": x2.detach(),
        }
        x2.backward(dy)
        grads = {key: params[key].grad for key in params}
        return {
            "out": x2.detach(),
            "stages": stages,
            "embedding": embedding_leaf,
            "w_in": w_in_leaf,
            "w_out": w_out_leaf,
            "params": params,
            "grads": grads,
            "frozen_after": frozen_after,
            "dy": dy,
            "ids": ids,
            "keys": keys,
            "spec": spec,
        }

    embedding_leaf = embedding.clone().requires_grad_(True)
    w_in_leaf = w_in.clone().requires_grad_(True)
    w_out_leaf = w_out.clone().requires_grad_(True)
    for key in params:
        params[key] = params[key].clone()
        params[key].requires_grad_(key.endswith("_a") or key.endswith("_b"))
    with canonical_backward_session() as session:
        hidden_bias = glm54_canonical_embedding(ids, embedding_leaf, keys, spec=spec)
        x = glm54_canonical_rms_norm(
            hidden_bias,
            w_in_leaf,
            keys,
            spec=spec,
            parameter_id="layer0.input_layernorm",
        )
        gate = _staged_lora(x, params["gate_base"], params["gate_a"], params["gate_b"])
        up = _staged_lora(x, params["up_base"], params["up_a"], params["up_b"])
        mid = _swiglu_stub(gate, up)
        down = _staged_lora(mid, params["down_base"], params["down_a"], params["down_b"])
        out = glm54_residual_add(hidden_bias, down, spec=spec)
        x2 = glm54_canonical_rms_norm(
            out,
            w_out_leaf,
            keys,
            spec=spec,
            parameter_id="layer0.post_attention_layernorm",
        )
        stages = {
            "hidden_bias": hidden_bias.detach(),
            "x": x.detach(),
            "gate": gate.detach(),
            "up": up.detach(),
            "mid": mid.detach(),
            "down": down.detach(),
            "residual": out.detach(),
            "x2": x2.detach(),
        }
        x2.backward(dy)
        session.validate_complete()
    grads = {
        "embedding": embedding_leaf.grad,
        "w_in": w_in_leaf.grad,
        "w_out": w_out_leaf.grad,
        **{key: params[key].grad for key in params},
    }
    return {
        "out": x2.detach(),
        "stages": stages,
        "embedding": embedding_leaf,
        "w_in": w_in_leaf,
        "w_out": w_out_leaf,
        "params": params,
        "grads": grads,
        "frozen_after": frozen_after,
        "dy": dy,
        "ids": ids,
        "keys": keys,
        "spec": spec,
    }


def _ref_dense_chain(
    intermediate: int,
    *,
    T: int = 5,
    hidden: int = 32,
    vocab_size: int = 128,
    seed: int = 300,
    ref_dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    frozen: bool = False,
    anchor_stages: dict[str, torch.Tensor] | None = None,
    stage_context: str = "",
    stage_reports: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    context = stage_context or "reference chain"
    if anchor_stages is not None:
        expected = {"hidden_bias", "x", "gate", "up", "mid", "down", "residual", "x2"}
        if set(anchor_stages) != expected:
            raise AssertionError(
                f"{context}: dense anchor stages must be {sorted(expected)}, "
                f"got {sorted(anchor_stages)}"
            )
    dev = torch.device(device)
    ids = torch.arange(3, 3 + T, dtype=torch.long, device=dev)
    embedding_bf16 = _rand_bf16((vocab_size, hidden), seed=seed, device=dev)
    if frozen:
        embedding = None
        hidden_bias = embedding_bf16[ids].to(ref_dtype)
        w_in = (
            (_rand_bf16((hidden,), seed=seed + 1, device=dev) * 0.1 + 0.8)
            .to(torch.bfloat16)
            .to(ref_dtype)
        )
        w_out = (
            (_rand_bf16((hidden,), seed=seed + 2, device=dev) * 0.1 + 0.9)
            .to(torch.bfloat16)
            .to(ref_dtype)
        )
    else:
        embedding = embedding_bf16.to(ref_dtype).requires_grad_(True)
        hidden_bias = embedding[ids]
        w_in = (
            (_rand_bf16((hidden,), seed=seed + 1, device=dev) * 0.1 + 0.8)
            .to(torch.bfloat16)
            .to(ref_dtype)
            .requires_grad_(True)
        )
        w_out = (
            (_rand_bf16((hidden,), seed=seed + 2, device=dev) * 0.1 + 0.9)
            .to(torch.bfloat16)
            .to(ref_dtype)
            .requires_grad_(True)
        )
    gate_base = _rand_bf16((intermediate, hidden), seed=seed + 3, device=dev).to(ref_dtype)
    gate_a = (
        _rand_bf16((GLM54_LORA_RANK, hidden), seed=seed + 4, device=dev)
        .to(ref_dtype)
        .requires_grad_(True)
    )
    gate_b = (
        _rand_bf16((intermediate, GLM54_LORA_RANK), seed=seed + 5, device=dev)
        .to(ref_dtype)
        .requires_grad_(True)
    )
    up_base = _rand_bf16((intermediate, hidden), seed=seed + 6, device=dev).to(ref_dtype)
    up_a = (
        _rand_bf16((GLM54_LORA_RANK, hidden), seed=seed + 7, device=dev)
        .to(ref_dtype)
        .requires_grad_(True)
    )
    up_b = (
        _rand_bf16((intermediate, GLM54_LORA_RANK), seed=seed + 8, device=dev)
        .to(ref_dtype)
        .requires_grad_(True)
    )
    down_base = _rand_bf16((hidden, intermediate), seed=seed + 9, device=dev).to(ref_dtype)
    down_a = (
        _rand_bf16((GLM54_LORA_RANK, intermediate), seed=seed + 10, device=dev)
        .to(ref_dtype)
        .requires_grad_(True)
    )
    down_b = (
        _rand_bf16((hidden, GLM54_LORA_RANK), seed=seed + 11, device=dev)
        .to(ref_dtype)
        .requires_grad_(True)
    )
    dy = _rand_bf16((T, hidden), seed=seed + 12, device=dev).to(ref_dtype)

    hidden_bias = _apply_stage_anchor(
        "hidden_bias",
        anchor_stages,
        hidden_bias,
        op_class="elementwise",
        context=context,
        stage_reports=stage_reports,
    )
    x = _ref_norm64(hidden_bias, w_in, GLM54_RMS_NORM_EPS)
    x = _apply_stage_anchor(
        "x",
        anchor_stages,
        x,
        op_class="reduction",
        context=context,
        stage_reports=stage_reports,
    )
    gate = _ref_lora64(x, gate_base, gate_a, gate_b)
    gate = _apply_stage_anchor(
        "gate",
        anchor_stages,
        gate,
        op_class="elementwise",
        context=context,
        stage_reports=stage_reports,
    )
    up = _ref_lora64(x, up_base, up_a, up_b)
    up = _apply_stage_anchor(
        "up",
        anchor_stages,
        up,
        op_class="elementwise",
        context=context,
        stage_reports=stage_reports,
    )
    mid = _ref_swiglu64(gate, up)
    mid = _apply_stage_anchor(
        "mid",
        anchor_stages,
        mid,
        op_class="elementwise",
        context=context,
        stage_reports=stage_reports,
    )
    down = _ref_lora64(mid, down_base, down_a, down_b)
    down = _apply_stage_anchor(
        "down",
        anchor_stages,
        down,
        op_class="elementwise",
        context=context,
        stage_reports=stage_reports,
    )
    out = _ref_residual64(hidden_bias, down)
    out = _apply_stage_anchor(
        "residual",
        anchor_stages,
        out,
        op_class="elementwise",
        context=context,
        stage_reports=stage_reports,
    )
    x2 = _ref_norm64(out, w_out, GLM54_RMS_NORM_EPS)
    x2_reference = x2
    x2 = _apply_stage_anchor(
        "x2",
        anchor_stages,
        x2,
        op_class="reduction",
        context=context,
        stage_reports=stage_reports,
    )
    if frozen:
        leaves = [gate_a, gate_b, up_a, up_b, down_a, down_b]
        names = ["gate_a", "gate_b", "up_a", "up_b", "down_a", "down_b"]
    else:
        leaves = [
            embedding,
            w_in,
            w_out,
            gate_a,
            gate_b,
            up_a,
            up_b,
            down_a,
            down_b,
        ]
        names = [
            "embedding",
            "w_in",
            "w_out",
            "gate_a",
            "gate_b",
            "up_a",
            "up_b",
            "down_a",
            "down_b",
        ]
    grads = torch.autograd.grad(x2, leaves, dy)
    # Return the unanchored reference final stage so the existing final
    # forward_accuracy assertion remains a real candidate-vs-reference check;
    # anchoring x2 only feeds the identity-backward graph above.
    return dict(zip(names, grads, strict=True)), x2_reference.detach()


@pytest.mark.parametrize("mode", ["frozen", "unfrozen"])
@pytest.mark.parametrize("intermediate", [64, 32])
def test_lora_dense_shared_chain_gradients(mode: str, intermediate: int) -> None:
    result = _run_dense_chain(mode, intermediate)
    assert torch.isfinite(result["out"]).all()
    if mode == "frozen":
        for name in ("embedding", "w_in", "w_out"):
            assert result[name].grad is None
        assert all(
            not result["params"][key].requires_grad for key in ("gate_base", "up_base", "down_base")
        )
        for key, value in result["params"].items():
            if key.endswith("_base"):
                assert value.grad is None
                _assert_raw_equal(value, result["frozen_after"][key])
        ref_grads, _ = _ref_dense_chain(intermediate, frozen=True)
        for key in ("gate_a", "gate_b", "up_a", "up_b", "down_a", "down_b"):
            grad = result["grads"][key]
            assert grad is not None and grad.dtype == torch.bfloat16
            assert torch.isfinite(grad).all()
            assert int((grad != 0).sum()) > 0
            _assert_accuracy(
                grad,
                ref_grads[key],
                judgment="gradient_accuracy",
                op_class="reduction",
            )
    else:
        ref_grads, ref_out = _ref_dense_chain(intermediate)
        for key in (
            "embedding",
            "w_in",
            "w_out",
            "gate_a",
            "gate_b",
            "up_a",
            "up_b",
            "down_a",
            "down_b",
        ):
            grad = result["grads"][key]
            assert grad is not None and torch.isfinite(grad).all()
            assert int((grad != 0).sum()) > 0
            _assert_accuracy(
                grad,
                ref_grads[key],
                judgment="gradient_accuracy",
                op_class="reduction",
            )
        _assert_accuracy(
            result["out"],
            ref_out,
            judgment="forward_accuracy",
            op_class="elementwise",
        )
    # Same-input determinism: a second run matches bitwise.
    second = _run_dense_chain(mode, intermediate)
    deterministic_keys = (
        ("gate_a", "gate_b", "up_a", "up_b", "down_a", "down_b")
        if mode == "frozen"
        else (
            "embedding",
            "w_in",
            "w_out",
            "gate_a",
            "gate_b",
            "up_a",
            "up_b",
            "down_a",
            "down_b",
        )
    )
    for key in deterministic_keys:
        _assert_raw_equal(result["grads"][key], second["grads"][key])
    if mode == "unfrozen":
        for key in ("gate_base", "up_base", "down_base"):
            assert result["params"][key].grad is None
            _assert_raw_equal(result["params"][key], result["frozen_after"][key])


# Negative controls for the stage-anchored reference: anchoring replaces the
# reference's forward value at each stage only after asserting that the
# candidate's BF16 stage output is within the existing forward_accuracy
# tolerance, and it keeps the reference graph's own backward unchanged.
@pytest.mark.parametrize("defect", ["missing_lora_scale", "rstd_5pct"])
def test_anchored_stage_assertions_catch_forward_defects(defect: str) -> None:
    T, hidden, intermediate = 8, 64, 32
    result = _run_dense_chain("unfrozen", intermediate, T=T, hidden=hidden, seed=300)
    wrong_stages = dict(result["stages"])
    if defect == "missing_lora_scale":
        # Defect: candidate gate LoRA forward drops alpha / rank (scale=1
        # instead of GLM54_LORA_ALPHA / rank = 2).  The stage assertion at
        # 'gate' must catch it before the wrong value can be anchored.
        x = result["stages"]["x"]
        params = result["params"]
        y_base = (x.float() @ params["gate_base"].float().t()).to(torch.bfloat16)
        h = (x.float() @ params["gate_a"].float().t()).to(torch.bfloat16)
        delta = h.float() @ params["gate_b"].float().t()
        wrong_stages["gate"] = (y_base.float() + delta).to(torch.bfloat16)
        expected_stage = "gate"
        expected_op_class = "elementwise"
    else:
        # Defect: candidate pre-norm RMSNorm forward has a 5% rstd error.
        # The stage assertion at 'x' (reduction tolerance) must catch it.
        x_f = result["stages"]["hidden_bias"].float()
        rstd = torch.rsqrt(x_f.square().mean(dim=-1, keepdim=True) + GLM54_RMS_NORM_EPS) * 1.05
        wrong_stages["x"] = ((x_f * rstd) * result["w_in"].detach().float()).to(torch.bfloat16)
        expected_stage = "x"
        expected_op_class = "reduction"

    with pytest.raises(AssertionError) as excinfo:
        _ref_dense_chain(
            intermediate,
            T=T,
            hidden=hidden,
            seed=300,
            ref_dtype=torch.float32,
            anchor_stages=wrong_stages,
            stage_context=f"negative-{defect}",
            stage_reports={},
        )
    message = str(excinfo.value)
    assert f"context='negative-{defect}'" in message
    assert f"stage='{expected_stage}'" in message
    assert f"op_class='{expected_op_class}'" in message
    assert "judgment='forward_accuracy'" in message
    assert "candidate=" in message and "reference=" in message
    assert "atol=" in message and "rtol=" in message


def test_anchored_reference_backward_catches_db_5pct_error() -> None:
    T, hidden, intermediate = 8, 64, 32
    result = _run_dense_chain("unfrozen", intermediate, T=T, hidden=hidden, seed=300)
    stage_reports: dict[str, dict[str, Any]] = {}
    ref_grads, _ = _ref_dense_chain(
        intermediate,
        T=T,
        hidden=hidden,
        seed=300,
        ref_dtype=torch.float32,
        anchor_stages=result["stages"],
        stage_context="negative-db-5pct",
        stage_reports=stage_reports,
    )
    assert set(stage_reports) == set(result["stages"])
    # Anchoring keeps the reference's backward; the unaffected candidate
    # gradient matches it within the existing reduction tolerance.
    _assert_accuracy(
        result["grads"]["gate_b"],
        ref_grads["gate_b"],
        judgment="gradient_accuracy",
        op_class="reduction",
    )
    # Defect: inject a 5% dB error into the candidate gate_b gradient.
    buggy_gate_b = (result["grads"]["gate_b"].float() * 1.05).to(torch.bfloat16)
    buggy_report = _accuracy(
        buggy_gate_b,
        ref_grads["gate_b"],
        judgment="gradient_accuracy",
        op_class="reduction",
    )
    assert not buggy_report["passed"]
    assert buggy_report["atol"] == 0.1
    assert buggy_report["rtol"] == 0.02
    with pytest.raises(AssertionError, match="'passed': False"):
        _assert_accuracy(
            buggy_gate_b,
            ref_grads["gate_b"],
            judgment="gradient_accuracy",
            op_class="reduction",
        )


def _run_attention_chain(
    mode: str,
    *,
    T: int = 5,
    hidden: int = 32,
    q_rank: int = 32,
    o_in: int = 64,
    vocab_size: int = 128,
    seed: int = 500,
    device: torch.device | str = "cpu",
    keys_override: torch.Tensor | None = None,
    pad_upstream_scale: float = 0.0,
) -> dict[str, Any]:
    dev = torch.device(device)
    spec = Glm54NormResidualSpec(
        hidden_size=hidden, vocab_size=vocab_size, rms_norm_eps=GLM54_RMS_NORM_EPS
    )
    ids = torch.arange(2, 2 + T, dtype=torch.long, device=dev)
    if keys_override is None:
        keys = torch.tensor([[index, 0] for index in range(T)], dtype=torch.long, device=dev)
    else:
        keys = keys_override.to(device=dev, dtype=torch.long)
    embedding = _rand_bf16((vocab_size, hidden), seed=seed, device=dev)
    w_in = (_rand_bf16((hidden,), seed=seed + 1, device=dev) * 0.1 + 0.7).to(torch.bfloat16)
    w_out = (_rand_bf16((hidden,), seed=seed + 2, device=dev) * 0.1 + 0.9).to(torch.bfloat16)
    params: dict[str, torch.Tensor] = {}
    params["qa_base"], params["qa_a"], params["qa_b"] = _lora_params(
        q_rank, hidden, seed=seed + 3, device=dev
    )
    params["q_up"] = _rand_bf16((o_in, q_rank), seed=seed + 6, device=dev)
    params["o_base"], params["o_a"], params["o_b"] = _lora_params(
        hidden, o_in, seed=seed + 7, device=dev
    )
    dy = _rand_bf16((T, hidden), seed=seed + 10, device=dev)
    pad_rows = keys[:, 0] < 0
    if bool(pad_rows.any()):
        if float(pad_upstream_scale) == 0.0:
            dy = dy.clone()
            dy[pad_rows] = 0.0
        else:
            pad_noise = _rand_bf16((int(pad_rows.sum().item()), hidden), seed=seed + 11, device=dev)
            dy = dy.clone()
            dy[pad_rows] = pad_noise * float(pad_upstream_scale)
    frozen_after = {key: value.clone() for key, value in params.items()}

    if mode == "frozen":
        embedding_leaf = embedding.clone()
        w_in_leaf = w_in.clone()
        w_out_leaf = w_out.clone()
        for key in params:
            params[key] = params[key].clone()
        for key in ("qa_a", "qa_b", "o_a", "o_b"):
            params[key].requires_grad_(True)
        hidden_bias = glm54_embedding(ids, embedding_leaf, spec=spec)
        x = glm54_rms_norm(hidden_bias, w_in_leaf, spec=spec)
        q = _staged_lora(x, params["qa_base"], params["qa_a"], params["qa_b"])
        q_up = _staged_linear_base(q, params["q_up"])
        attn = _staged_lora(q_up, params["o_base"], params["o_a"], params["o_b"])
        out = glm54_residual_add(hidden_bias, attn, spec=spec)
        x2 = glm54_rms_norm(out, w_out_leaf, spec=spec)
        stages = {
            "hidden_bias": hidden_bias.detach(),
            "x": x.detach(),
            "q": q.detach(),
            "q_up": q_up.detach(),
            "attn": attn.detach(),
            "residual": out.detach(),
            "x2": x2.detach(),
        }
        x2.backward(dy)
        return {
            "out": x2.detach(),
            "stages": stages,
            "embedding": embedding_leaf,
            "w_in": w_in_leaf,
            "w_out": w_out_leaf,
            "params": params,
            "grads": {key: params[key].grad for key in params},
            "frozen_after": frozen_after,
            "dy": dy,
            "ids": ids,
            "keys": keys,
        }

    embedding_leaf = embedding.clone().requires_grad_(True)
    w_in_leaf = w_in.clone().requires_grad_(True)
    w_out_leaf = w_out.clone().requires_grad_(True)
    for key in params:
        params[key] = params[key].clone()
        params[key].requires_grad_(key in ("qa_a", "qa_b", "o_a", "o_b"))
    with canonical_backward_session() as session:
        hidden_bias = glm54_canonical_embedding(ids, embedding_leaf, keys, spec=spec)
        x = glm54_canonical_rms_norm(
            hidden_bias,
            w_in_leaf,
            keys,
            spec=spec,
            parameter_id="layer0.input_layernorm",
        )
        q = _staged_lora(x, params["qa_base"], params["qa_a"], params["qa_b"])
        q_up = _staged_linear_base(q, params["q_up"])
        attn = _staged_lora(q_up, params["o_base"], params["o_a"], params["o_b"])
        out = glm54_residual_add(hidden_bias, attn, spec=spec)
        x2 = glm54_canonical_rms_norm(
            out,
            w_out_leaf,
            keys,
            spec=spec,
            parameter_id="layer0.post_attention_layernorm",
        )
        stages = {
            "hidden_bias": hidden_bias.detach(),
            "x": x.detach(),
            "q": q.detach(),
            "q_up": q_up.detach(),
            "attn": attn.detach(),
            "residual": out.detach(),
            "x2": x2.detach(),
        }
        x2.backward(dy)
        session.validate_complete()
    return {
        "out": x2.detach(),
        "stages": stages,
        "embedding": embedding_leaf,
        "w_in": w_in_leaf,
        "w_out": w_out_leaf,
        "params": params,
        "grads": {
            "embedding": embedding_leaf.grad,
            "w_in": w_in_leaf.grad,
            "w_out": w_out_leaf.grad,
            **{key: params[key].grad for key in params},
        },
        "frozen_after": frozen_after,
        "dy": dy,
        "ids": ids,
        "keys": keys,
    }


def _ref_attention_chain(
    *,
    T: int = 5,
    hidden: int = 32,
    q_rank: int = 32,
    o_in: int = 64,
    vocab_size: int = 128,
    seed: int = 500,
    ref_dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    frozen: bool = False,
    anchor_stages: dict[str, torch.Tensor] | None = None,
    stage_context: str = "",
    stage_reports: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    context = stage_context or "reference chain"
    if anchor_stages is not None:
        expected = {"hidden_bias", "x", "q", "q_up", "attn", "residual", "x2"}
        if set(anchor_stages) != expected:
            raise AssertionError(
                f"{context}: attention anchor stages must be {sorted(expected)}, "
                f"got {sorted(anchor_stages)}"
            )
    dev = torch.device(device)
    ids = torch.arange(2, 2 + T, dtype=torch.long, device=dev)
    embedding_bf16 = _rand_bf16((vocab_size, hidden), seed=seed, device=dev)
    if frozen:
        embedding = None
        hidden_bias = embedding_bf16[ids].to(ref_dtype)
        w_in = (
            (_rand_bf16((hidden,), seed=seed + 1, device=dev) * 0.1 + 0.7)
            .to(torch.bfloat16)
            .to(ref_dtype)
        )
        w_out = (
            (_rand_bf16((hidden,), seed=seed + 2, device=dev) * 0.1 + 0.9)
            .to(torch.bfloat16)
            .to(ref_dtype)
        )
    else:
        embedding = embedding_bf16.to(ref_dtype).requires_grad_(True)
        hidden_bias = embedding[ids]
        w_in = (
            (_rand_bf16((hidden,), seed=seed + 1, device=dev) * 0.1 + 0.7)
            .to(torch.bfloat16)
            .to(ref_dtype)
            .requires_grad_(True)
        )
        w_out = (
            (_rand_bf16((hidden,), seed=seed + 2, device=dev) * 0.1 + 0.9)
            .to(torch.bfloat16)
            .to(ref_dtype)
            .requires_grad_(True)
        )
    qa_base = _rand_bf16((q_rank, hidden), seed=seed + 3, device=dev).to(ref_dtype)
    qa_a = (
        _rand_bf16((GLM54_LORA_RANK, hidden), seed=seed + 4, device=dev)
        .to(ref_dtype)
        .requires_grad_(True)
    )
    qa_b = (
        _rand_bf16((q_rank, GLM54_LORA_RANK), seed=seed + 5, device=dev)
        .to(ref_dtype)
        .requires_grad_(True)
    )
    q_up = _rand_bf16((o_in, q_rank), seed=seed + 6, device=dev).to(ref_dtype)
    o_base = _rand_bf16((hidden, o_in), seed=seed + 7, device=dev).to(ref_dtype)
    o_a = (
        _rand_bf16((GLM54_LORA_RANK, o_in), seed=seed + 8, device=dev)
        .to(ref_dtype)
        .requires_grad_(True)
    )
    o_b = (
        _rand_bf16((hidden, GLM54_LORA_RANK), seed=seed + 9, device=dev)
        .to(ref_dtype)
        .requires_grad_(True)
    )
    dy = _rand_bf16((T, hidden), seed=seed + 10, device=dev).to(ref_dtype)

    hidden_bias = _apply_stage_anchor(
        "hidden_bias",
        anchor_stages,
        hidden_bias,
        op_class="elementwise",
        context=context,
        stage_reports=stage_reports,
    )
    x = _ref_norm64(hidden_bias, w_in, GLM54_RMS_NORM_EPS)
    x = _apply_stage_anchor(
        "x",
        anchor_stages,
        x,
        op_class="reduction",
        context=context,
        stage_reports=stage_reports,
    )
    q = _ref_lora64(x, qa_base, qa_a, qa_b)
    q = _apply_stage_anchor(
        "q",
        anchor_stages,
        q,
        op_class="elementwise",
        context=context,
        stage_reports=stage_reports,
    )
    q_up_out = _ref_linear_base64(q, q_up)
    q_up_out = _apply_stage_anchor(
        "q_up",
        anchor_stages,
        q_up_out,
        op_class="elementwise",
        context=context,
        stage_reports=stage_reports,
    )
    attn = _ref_lora64(q_up_out, o_base, o_a, o_b)
    attn = _apply_stage_anchor(
        "attn",
        anchor_stages,
        attn,
        op_class="elementwise",
        context=context,
        stage_reports=stage_reports,
    )
    out = _ref_residual64(hidden_bias, attn)
    out = _apply_stage_anchor(
        "residual",
        anchor_stages,
        out,
        op_class="elementwise",
        context=context,
        stage_reports=stage_reports,
    )
    x2 = _ref_norm64(out, w_out, GLM54_RMS_NORM_EPS)
    x2_reference = x2
    x2 = _apply_stage_anchor(
        "x2",
        anchor_stages,
        x2,
        op_class="reduction",
        context=context,
        stage_reports=stage_reports,
    )
    if frozen:
        leaves = [qa_a, qa_b, o_a, o_b]
        names = ["qa_a", "qa_b", "o_a", "o_b"]
    else:
        leaves = [embedding, w_in, w_out, qa_a, qa_b, o_a, o_b]
        names = ["embedding", "w_in", "w_out", "qa_a", "qa_b", "o_a", "o_b"]
    grads = torch.autograd.grad(x2, leaves, dy)
    # Same as the dense chain: keep the existing final assertion meaningful.
    return dict(zip(names, grads, strict=True)), x2_reference.detach()


@pytest.mark.parametrize("mode", ["frozen", "unfrozen"])
def test_lora_attention_q_a_proj_chain_gradients(mode: str) -> None:
    result = _run_attention_chain(mode)
    assert torch.isfinite(result["out"]).all()
    if mode == "frozen":
        for name in ("embedding", "w_in", "w_out"):
            assert result[name].grad is None
        for key in ("qa_base", "q_up", "o_base"):
            assert not result["params"][key].requires_grad
            assert result["params"][key].grad is None
            _assert_raw_equal(result["params"][key], result["frozen_after"][key])
        ref_grads, _ = _ref_attention_chain(frozen=True)
        for key in ("qa_a", "qa_b", "o_a", "o_b"):
            grad = result["grads"][key]
            assert grad is not None and grad.dtype == torch.bfloat16
            assert torch.isfinite(grad).all()
            assert int((grad != 0).sum()) > 0
            _assert_accuracy(
                grad,
                ref_grads[key],
                judgment="gradient_accuracy",
                op_class="reduction",
            )
    else:
        ref_grads, ref_out = _ref_attention_chain()
        for key in ("embedding", "w_in", "w_out", "qa_a", "qa_b", "o_a", "o_b"):
            grad = result["grads"][key]
            assert grad is not None and torch.isfinite(grad).all()
            assert int((grad != 0).sum()) > 0
            _assert_accuracy(
                grad,
                ref_grads[key],
                judgment="gradient_accuracy",
                op_class="reduction",
            )
        _assert_accuracy(
            result["out"],
            ref_out,
            judgment="forward_accuracy",
            op_class="elementwise",
        )

    # Same-input run-to-run determinism (LoRA/GEMM chains do not claim
    # cross-layout bitwise, but fixed-shape repeats must match bitwise).
    second = _run_attention_chain(mode)
    deterministic_keys = (
        ("qa_a", "qa_b", "o_a", "o_b")
        if mode == "frozen"
        else ("embedding", "w_in", "w_out", "qa_a", "qa_b", "o_a", "o_b")
    )
    for key in deterministic_keys:
        _assert_raw_equal(result["grads"][key], second["grads"][key])

    # Invalid wiring fails closed: wrong residual width or adapter dtype/rank.
    hidden = 32
    wrong_width = torch.zeros((5, hidden + 1), dtype=torch.bfloat16)
    hidden_rows = torch.zeros((5, hidden), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="shape"):
        glm54_residual_add(
            hidden_rows, wrong_width, spec=Glm54NormResidualSpec(hidden_size=hidden, vocab_size=128)
        )
    base, a, b = _lora_params(hidden, hidden, seed=601)
    with pytest.raises(ValueError, match="rank"):
        _staged_lora(hidden_rows, base, a[:8].contiguous(), b[:, :8].contiguous())
    with pytest.raises(TypeError, match="BF16"):
        _staged_lora(hidden_rows, base, a.half(), b)
    with pytest.raises(ValueError, match="base_weight shape"):
        _staged_lora(hidden_rows, base[:, :-1].contiguous(), a, b)


@pytest.mark.parametrize("chain_kind", ["dense", "attention"])
def test_lora_padding_gating_dense_and_attention(chain_kind: str) -> None:
    keys = torch.tensor([[0, 0], [0, 1], [0, 2], [0, 3], [0, 4], [-1, -1]], dtype=torch.long)
    if chain_kind == "dense":
        masked = _run_dense_chain(
            "unfrozen", 32, T=6, seed=301, keys_override=keys, pad_upstream_scale=0.0
        )
        unmasked = _run_dense_chain(
            "unfrozen", 32, T=6, seed=301, keys_override=keys, pad_upstream_scale=4.0
        )
        active_only = _run_dense_chain("unfrozen", 32, T=5, seed=301)
        adapter_keys = ("gate_a", "gate_b", "up_a", "up_b", "down_a", "down_b")
    else:
        masked = _run_attention_chain(
            "unfrozen", T=6, seed=501, keys_override=keys, pad_upstream_scale=0.0
        )
        unmasked = _run_attention_chain(
            "unfrozen", T=6, seed=501, keys_override=keys, pad_upstream_scale=4.0
        )
        active_only = _run_attention_chain("unfrozen", T=5, seed=501)
        adapter_keys = ("qa_a", "qa_b", "o_a", "o_b")

    assert int((masked["dy"][-1] != 0).sum()) == 0
    assert int((unmasked["dy"][-1] != 0).sum()) > 0
    _assert_raw_equal(masked["dy"][:5], active_only["dy"])

    # Canonical keys=-1 exclude the padding row from embedding/RMSNorm
    # parameter reductions: zero-upstream and non-zero-upstream padding rows
    # both leave those grads bitwise equal to the active-only run.
    for key in ("embedding", "w_in", "w_out"):
        assert masked["grads"][key] is not None
        assert unmasked["grads"][key] is not None
        _assert_raw_equal(masked["grads"][key], active_only["grads"][key])
        _assert_raw_equal(unmasked["grads"][key], active_only["grads"][key])

    # LoRA A/B reductions are plain row sums over the physical batch: with a
    # zero padding upstream the masked run matches the active-only chain
    # bitwise, while a non-zero upstream on an unmasked padding row changes
    # them, which proves the test's padding gating is real.
    for key in adapter_keys:
        masked_grad = masked["grads"][key]
        unmasked_grad = unmasked["grads"][key]
        active_grad = active_only["grads"][key]
        assert masked_grad is not None and unmasked_grad is not None and active_grad is not None
        _assert_raw_equal(masked_grad, active_grad)
        assert not _raw_equal(masked_grad, unmasked_grad)


def _assert_sparse_embedding_grad_accuracy(
    candidate: torch.Tensor,
    reference: torch.Tensor,
    ids: torch.Tensor,
    *,
    label: str,
    op_class: str,
) -> None:
    unique_ids = torch.unique(ids.reshape(-1).to(torch.long))
    _assert_accuracy(
        candidate[unique_ids].cpu(),
        reference[unique_ids].cpu(),
        judgment="gradient_accuracy",
        op_class=op_class,
    )
    # Every vocab row outside the unique active ids must be exactly zero; a
    # two-row spot check would miss leakage into the rest of the table.
    for kind, tensor in (("candidate", candidate), ("reference", reference)):
        assert tensor.ndim == 2
        nonzero_rows = tensor.any(dim=1)
        nonzero_rows[unique_ids.to(tensor.device)] = False
        if bool(nonzero_rows.any()):
            rows = torch.nonzero(nonzero_rows, as_tuple=False).flatten()
            raise AssertionError(
                f"{label}: {kind} has {int(rows.numel())} nonzero unused vocab rows "
                f"(first row {int(rows[0].item())})"
            )


# --------------------------------------------------------------------------- #
# A6 - CUDA/SM90 qualification hooks (skipped without the accelerator).
# --------------------------------------------------------------------------- #


@requires_sm90_embedding
def test_cuda_sm90_embedding_real_glm_shape() -> None:
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(301)
    weight = torch.randn(
        (GLM54_VOCAB_SIZE, GLM54_HIDDEN_SIZE),
        generator=generator,
        device=device,
        dtype=torch.float32,
    ).to(torch.bfloat16)
    torch.cuda.reset_peak_memory_stats()
    ids = torch.tensor(
        [
            0,
            GLM54_VOCAB_SIZE - 1,
            _GLM54_PAD_TOKEN_ID,
            *_GLM54_EOS_TOKEN_IDS,
            _GLM54_PAD_TOKEN_ID,
            0,
        ],
        device=device,
        dtype=torch.long,
    )
    out = glm54_embedding(ids, weight)
    assert out.dtype == torch.bfloat16
    assert tuple(out.shape) == (ids.numel(), GLM54_HIDDEN_SIZE)
    expected = weight[ids]
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
    slice_out = glm54_embedding(ids[2:5], weight)
    assert torch.equal(slice_out.view(torch.int16), out[2:5].view(torch.int16))
    gold = NativeEmbeddingOp().forward_fp32(ids, weight)
    assert torch.equal(gold, weight[ids].float())
    for bad in (-1, GLM54_VOCAB_SIZE, 155647):
        with pytest.raises(ValueError, match="token_ids must be in"):
            glm54_embedding(torch.tensor([bad], device=device), weight)
    peak_allocated = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)
    assert peak_allocated > 0 and peak_reserved >= peak_allocated


@requires_sm90_embedding
def test_cuda_sm90_embedding_direct_backward_determinism_and_accuracy() -> None:
    device = torch.device("cuda")
    spec = Glm54NormResidualSpec(
        hidden_size=GLM54_HIDDEN_SIZE, vocab_size=256, rms_norm_eps=GLM54_RMS_NORM_EPS
    )
    generator = torch.Generator(device=device).manual_seed(312)
    weight = torch.randn(
        (256, GLM54_HIDDEN_SIZE),
        generator=generator,
        device=device,
        dtype=torch.float32,
    ).to(torch.bfloat16)
    weight_leaf = weight.clone().requires_grad_(True)
    ids = torch.tensor([0, 7, 255, 42], device=device, dtype=torch.long)
    dy = torch.randn(
        (4, GLM54_HIDDEN_SIZE),
        generator=generator,
        device=device,
        dtype=torch.float32,
    ).to(torch.bfloat16)

    out1 = glm54_embedding(ids, weight_leaf, spec=spec)
    out1.backward(dy)
    assert weight_leaf.grad is not None
    grad1 = weight_leaf.grad.detach().clone()
    weight_leaf.grad = None
    out2 = glm54_embedding(ids, weight_leaf, spec=spec)
    out2.backward(dy)
    assert weight_leaf.grad is not None
    grad2 = weight_leaf.grad.detach()
    assert torch.equal(out1.detach().view(torch.int16), out2.detach().view(torch.int16))
    _assert_raw_equal(grad1, grad2)

    # Unique ids: fixed-layout SM90 backward vs FP32 golden (each selected
    # row equals its BF16 dy row; unused vocab rows stay zero).
    _assert_accuracy(
        grad1[ids].cpu(),
        dy.cpu(),
        judgment="gradient_accuracy",
        op_class="elementwise",
    )
    for unused_row in (1, 2, 3, 100):
        assert int((grad1[unused_row] != 0).sum()) == 0


@requires_sm90_embedding
def test_cuda_sm90_embedding_direct_bf16_accumulation_vs_canonical() -> None:
    device = torch.device("cuda")
    spec = Glm54NormResidualSpec(hidden_size=64, vocab_size=4, rms_norm_eps=GLM54_RMS_NORM_EPS)
    weight = _rand_bf16((4, 64), seed=311).to(device)
    ids = torch.tensor([0, 0, 0], device=device, dtype=torch.long)
    row_one = torch.ones(64, dtype=torch.bfloat16)
    row_half_ulp = torch.full((64,), 2.0**-8, dtype=torch.bfloat16)
    dy = torch.stack([row_one, row_half_ulp, row_half_ulp]).to(device)

    direct_weight = weight.clone().requires_grad_(True)
    direct_out = glm54_embedding(ids, direct_weight, spec=spec)
    direct_out.backward(dy)
    assert direct_weight.grad is not None

    canonical_weight = weight.clone().requires_grad_(True)
    keys = torch.tensor([[0, 0], [0, 1], [0, 2]], device=device, dtype=torch.long)
    with canonical_backward_session() as session:
        canonical_out = glm54_canonical_embedding(ids, canonical_weight, keys, spec=spec)
        canonical_out.backward(dy)
        session.validate_complete()
    assert canonical_weight.grad is not None

    # SM90 direct backward accumulates repeated-id rows in BF16: 1 + 2^-8 -> 1
    # twice, yielding 1.0. The canonical reducer accumulates in FP32 and casts
    # once, yielding 1.0078125.
    expected_canonical = torch.full((64,), 1.0078125, dtype=torch.bfloat16, device=device)
    expected_direct = torch.ones(64, dtype=torch.bfloat16, device=device)
    assert torch.equal(canonical_weight.grad[0], expected_canonical)
    assert torch.equal(direct_weight.grad[0], expected_direct)
    assert not torch.equal(
        direct_weight.grad.view(torch.int16), canonical_weight.grad.view(torch.int16)
    )


@requires_cuda_rmsnorm
def test_cuda_rms_norm_glm_shape_and_canonical_layout() -> None:
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(302)
    x = torch.randn(
        (4, GLM54_HIDDEN_SIZE),
        generator=generator,
        device=device,
        dtype=torch.float32,
    ).to(torch.bfloat16)
    weight = torch.randn(
        (GLM54_HIDDEN_SIZE,),
        generator=generator,
        device=device,
        dtype=torch.float32,
    ).to(torch.bfloat16)
    dy = torch.randn(
        (4, GLM54_HIDDEN_SIZE),
        generator=generator,
        device=device,
        dtype=torch.float32,
    ).to(torch.bfloat16)
    out = glm54_rms_norm(x, weight)
    gold = NativeRMSNormOp().forward_fp32(x.cpu(), weight.cpu(), eps=GLM54_RMS_NORM_EPS)
    _assert_accuracy(out.cpu(), gold, judgment="forward_accuracy", op_class="reduction")
    weight_fp32 = torch.randn(
        (GLM54_HIDDEN_SIZE,),
        generator=generator,
        device=device,
        dtype=torch.float32,
    )
    out_fp32_weight = glm54_rms_norm(x, weight_fp32)
    gold_fp32_weight = NativeRMSNormOp().forward_fp32(
        x.cpu(), weight_fp32.cpu(), eps=GLM54_RMS_NORM_EPS
    )
    _assert_accuracy(
        out_fp32_weight.cpu(),
        gold_fp32_weight,
        judgment="forward_accuracy",
        op_class="reduction",
    )

    keys = torch.tensor([[0, 0], [0, 1], [0, 2], [0, 3]], device=device, dtype=torch.long)
    x_leaf = x.clone().requires_grad_(True)
    weight_leaf = weight.clone().requires_grad_(True)
    with canonical_backward_session() as session:
        canonical_out = glm54_canonical_rms_norm(
            x_leaf,
            weight_leaf,
            keys,
            spec=GLM54_SPEC,
            parameter_id="layer0.input_layernorm",
        )
        canonical_out.backward(dy)
        session.validate_complete()
    assert x_leaf.grad is not None and weight_leaf.grad is not None
    assert x_leaf.grad.dtype == torch.bfloat16
    assert weight_leaf.grad.dtype == torch.bfloat16
    _assert_accuracy(
        canonical_out.cpu(),
        gold,
        judgment="forward_accuracy",
        op_class="reduction",
    )
    x_cpu = x.cpu().float().requires_grad_(True)
    w_cpu = weight.cpu().float().requires_grad_(True)
    y_ref = NativeRMSNormOp().forward_fp32(x_cpu, w_cpu, eps=GLM54_RMS_NORM_EPS)
    dx_ref, dw_ref = torch.autograd.grad(y_ref, (x_cpu, w_cpu), dy.cpu().float())
    _assert_accuracy(x_leaf.grad.cpu(), dx_ref, judgment="gradient_accuracy", op_class="reduction")
    _assert_accuracy(
        weight_leaf.grad.cpu(),
        dw_ref,
        judgment="gradient_accuracy",
        op_class="reduction",
    )

    from rl_engine.backends.cuda.norm.rmsnorm import rmsnorm_cuda

    # Finite masked dw equals the canonical keys=-1 dw bitwise.
    pad_x = torch.randn(
        (2, GLM54_HIDDEN_SIZE),
        generator=generator,
        device=device,
        dtype=torch.float32,
    ).to(torch.bfloat16)
    x_padded = torch.cat([x[:2], pad_x], dim=0)
    dy_padded = torch.cat([dy[:2], torch.zeros_like(pad_x)], dim=0)
    mask_finite = torch.tensor([True, True, False, False], device=device, dtype=torch.bool)
    x_pad_leaf = x_padded.clone().requires_grad_(True)
    w_pad_leaf = weight.clone().requires_grad_(True)
    y_pad = rmsnorm_cuda(x_pad_leaf, w_pad_leaf, eps=GLM54_RMS_NORM_EPS, mask=mask_finite)
    y_pad.backward(dy_padded)
    direct_dw = w_pad_leaf.grad
    x_can_leaf = x[:2].clone().requires_grad_(True)
    w_can_leaf = weight.clone().requires_grad_(True)
    with canonical_backward_session() as session:
        y_can = glm54_canonical_rms_norm(
            x_can_leaf,
            w_can_leaf,
            keys[:2].contiguous(),
            spec=GLM54_SPEC,
            parameter_id="layer0.input_layernorm",
        )
        y_can.backward(dy[:2])
        session.validate_complete()
    x_clean_leaf = x[:2].clone().requires_grad_(True)
    w_clean_leaf = weight.clone().requires_grad_(True)
    y_clean = rmsnorm_cuda(x_clean_leaf, w_clean_leaf, eps=GLM54_RMS_NORM_EPS)
    y_clean.backward(dy[:2])
    assert direct_dw is not None and w_can_leaf.grad is not None
    assert w_clean_leaf.grad is not None
    assert torch.equal(direct_dw.view(torch.int16), w_can_leaf.grad.view(torch.int16))
    assert torch.equal(direct_dw.view(torch.int16), w_clean_leaf.grad.view(torch.int16))
    x_pad_cpu = x_padded.cpu().float()
    dy_pad_cpu = dy_padded.cpu().float()
    mask_cpu = mask_finite.cpu()
    rstd_pad = torch.rsqrt(x_pad_cpu.square().mean(dim=-1) + float(GLM54_RMS_NORM_EPS))
    native_dw = (
        (dy_pad_cpu * x_pad_cpu * rstd_pad.unsqueeze(-1))
        .masked_fill(~mask_cpu.unsqueeze(-1), 0.0)
        .sum(dim=0)
    )
    _assert_accuracy(
        direct_dw.cpu(),
        native_dw,
        judgment="gradient_accuracy",
        op_class="reduction",
    )
    x_left = torch.cat([pad_x, x[:2]], dim=0)
    dy_left = torch.cat([torch.zeros_like(pad_x), dy[:2]], dim=0)
    mask_left = torch.tensor([False, False, True, True], device=device, dtype=torch.bool)
    x_left_leaf = x_left.clone().requires_grad_(True)
    w_left_leaf = weight.clone().requires_grad_(True)
    y_left = rmsnorm_cuda(x_left_leaf, w_left_leaf, eps=GLM54_RMS_NORM_EPS, mask=mask_left)
    y_left.backward(dy_left)
    assert w_left_leaf.grad is not None
    assert torch.equal(w_left_leaf.grad.view(torch.int16), direct_dw.view(torch.int16))
    assert torch.equal(w_left_leaf.grad.view(torch.int16), w_can_leaf.grad.view(torch.int16))

    # Direct masked dw preserves IEEE propagation for non-finite padding rows.
    x_mask = x.clone()
    x_mask[0] = float("nan")
    mask = torch.tensor([False, True, True, True], device=device, dtype=torch.bool)
    x_masked = x_mask.clone().requires_grad_(True)
    w_masked = weight.clone().requires_grad_(True)
    y_masked = rmsnorm_cuda(x_masked, w_masked, eps=GLM54_RMS_NORM_EPS, mask=mask)
    y_masked.backward(dy)
    assert torch.isnan(w_masked.grad).any()


@requires_cuda_rmsnorm
def test_cuda_residual_add_and_shell_glm_shape() -> None:
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(303)
    hidden = torch.randn(
        (2, GLM54_HIDDEN_SIZE),
        generator=generator,
        device=device,
        dtype=torch.float32,
    ).to(torch.bfloat16)
    delta = torch.randn(
        (2, GLM54_HIDDEN_SIZE),
        generator=generator,
        device=device,
        dtype=torch.float32,
    ).to(torch.bfloat16)
    out = glm54_residual_add(hidden, delta)
    expected = (hidden.float() + delta.float()).to(torch.bfloat16)
    add = torch.add(hidden, delta)
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
    assert torch.equal(add.view(torch.int16), expected.view(torch.int16))

    weight = torch.ones((GLM54_HIDDEN_SIZE,), device=device, dtype=torch.bfloat16)

    def attn_fn(value: torch.Tensor) -> torch.Tensor:
        return (value.float() * 0.5 + 0.25).to(torch.bfloat16)

    def mlp_fn(value: torch.Tensor) -> torch.Tensor:
        return (value.float() * -0.25 + 0.5).to(torch.bfloat16)

    shell_out = glm54_layer_shell(
        hidden,
        input_norm_weight=weight,
        post_norm_weight=weight,
        attn_fn=attn_fn,
        mlp_fn=mlp_fn,
        spec=GLM54_SPEC,
    )
    assert shell_out.dtype == torch.bfloat16
    assert tuple(shell_out.shape) == tuple(hidden.shape)
    assert torch.isfinite(shell_out).all()


@requires_cuda_rmsnorm
def test_cuda_canonical_rms_norm_and_shell_grad_disabled_smoke() -> None:
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(305)
    hidden = GLM54_HIDDEN_SIZE
    x = torch.randn((2, hidden), generator=generator, device=device, dtype=torch.float32).to(
        torch.bfloat16
    )
    weight = torch.randn((hidden,), generator=generator, device=device, dtype=torch.float32).to(
        torch.bfloat16
    )
    keys = torch.tensor([[0, 0], [0, 1]], device=device, dtype=torch.long)
    expected_norm = glm54_rms_norm(x, weight)

    def attn_fn(value: torch.Tensor) -> torch.Tensor:
        return (value.float() * 0.5 + 0.25).to(torch.bfloat16)

    def mlp_fn(value: torch.Tensor) -> torch.Tensor:
        return (value.float() * -0.25 + 0.5).to(torch.bfloat16)

    w_post = torch.randn((hidden,), generator=generator, device=device, dtype=torch.float32).to(
        torch.bfloat16
    )
    expected_shell = glm54_layer_shell(
        x,
        input_norm_weight=weight,
        post_norm_weight=w_post,
        attn_fn=attn_fn,
        mlp_fn=mlp_fn,
        spec=GLM54_SPEC,
    )
    for grad_mode in ("no_grad", "inference_mode"):
        weight_leaf = weight.clone().requires_grad_(True)
        with canonical_backward_session() as session:
            with getattr(torch, grad_mode)():
                direct_out = glm54_rms_norm(x, weight)
                out = glm54_canonical_rms_norm(
                    x,
                    weight_leaf,
                    keys,
                    spec=GLM54_SPEC,
                    parameter_id="layer0.input_layernorm",
                )
            assert not out.requires_grad and out.grad_fn is None
            assert not direct_out.requires_grad and direct_out.grad_fn is None
            assert not session.uses
            session.validate_complete()
        assert weight_leaf.grad is None
        _assert_raw_equal(direct_out, expected_norm)
        _assert_raw_equal(out, expected_norm)

        w_in_leaf = weight.clone().requires_grad_(True)
        w_post_leaf = w_post.clone().requires_grad_(True)
        with canonical_backward_session() as session:
            with getattr(torch, grad_mode)():
                shell_out = glm54_layer_shell(
                    x,
                    input_norm_weight=w_in_leaf,
                    post_norm_weight=w_post_leaf,
                    attn_fn=attn_fn,
                    mlp_fn=mlp_fn,
                    logical_keys=keys,
                    norm_parameter_ids=(
                        "layer0.input_layernorm",
                        "layer0.post_attention_layernorm",
                    ),
                    spec=GLM54_SPEC,
                )
            assert not shell_out.requires_grad and shell_out.grad_fn is None
            assert not session.uses
            session.validate_complete()
        assert w_in_leaf.grad is None and w_post_leaf.grad is None
        _assert_raw_equal(shell_out, expected_shell)


@requires_sm90_embedding
def test_cuda_canonical_embedding_grad_disabled_smoke() -> None:
    device = torch.device("cuda")
    spec = Glm54NormResidualSpec(hidden_size=64, vocab_size=8, rms_norm_eps=GLM54_RMS_NORM_EPS)
    weight = _rand_bf16((8, 64), seed=315).to(device)
    ids = torch.tensor([0, 3, 5], device=device, dtype=torch.long)
    keys = torch.tensor([[0, 0], [0, 1], [1, 0]], device=device, dtype=torch.long)
    expected = glm54_embedding(ids, weight, spec=spec)
    for grad_mode in ("no_grad", "inference_mode"):
        weight_leaf = weight.clone().requires_grad_(True)
        with canonical_backward_session() as session:
            with getattr(torch, grad_mode)():
                direct_out = glm54_embedding(ids, weight, spec=spec)
                out = glm54_canonical_embedding(ids, weight_leaf, keys, spec=spec)
            assert not out.requires_grad and out.grad_fn is None
            assert not direct_out.requires_grad and direct_out.grad_fn is None
            assert not session.uses
            session.validate_complete()
        assert weight_leaf.grad is None
        _assert_raw_equal(direct_out, expected)
        _assert_raw_equal(out, expected)


@requires_cuda_rmsnorm
def test_cuda_canonical_rms_norm_padding_nan() -> None:
    device = torch.device("cuda")
    hidden = GLM54_HIDDEN_SIZE
    generator = torch.Generator(device=device).manual_seed(306)
    x = torch.randn((3, hidden), generator=generator, device=device, dtype=torch.float32).to(
        torch.bfloat16
    )
    dy = torch.randn((3, hidden), generator=generator, device=device, dtype=torch.float32).to(
        torch.bfloat16
    )
    weight = torch.randn((hidden,), generator=generator, device=device, dtype=torch.float32).to(
        torch.bfloat16
    )
    keys = torch.tensor([[0, 0], [0, 1], [0, 2]], device=device, dtype=torch.long)
    parameter_id = "layer0.input_layernorm"

    x_ref = x.clone().requires_grad_(True)
    w_ref = weight.clone().requires_grad_(True)
    with canonical_backward_session() as session:
        out_ref = glm54_canonical_rms_norm(
            x_ref, w_ref, keys, spec=GLM54_SPEC, parameter_id=parameter_id
        )
        out_ref.backward(dy)
        session.validate_complete()
    assert x_ref.grad is not None and w_ref.grad is not None

    pad_x = torch.full((2, hidden), float("nan"), device=device, dtype=torch.bfloat16)
    pad_dy = torch.full((2, hidden), float("nan"), device=device, dtype=torch.bfloat16)
    x_pad = torch.cat([x, pad_x], dim=0).detach().clone().requires_grad_(True)
    w_pad = weight.clone().requires_grad_(True)
    keys_pad = torch.tensor(
        [[0, 0], [0, 1], [0, 2], [-1, -1], [-1, -1]], device=device, dtype=torch.long
    )
    with canonical_backward_session() as session:
        out_pad = glm54_canonical_rms_norm(
            x_pad, w_pad, keys_pad, spec=GLM54_SPEC, parameter_id=parameter_id
        )
        out_pad.backward(torch.cat([dy, pad_dy], dim=0))
        session.validate_complete()
    assert x_pad.grad is not None and w_pad.grad is not None
    assert torch.isfinite(w_pad.grad).all()
    assert torch.isfinite(x_pad.grad[:3]).all()
    _assert_raw_equal(w_pad.grad, w_ref.grad)
    _assert_raw_equal(out_pad[:3].detach(), out_ref.detach())
    _assert_raw_equal(x_pad.grad[:3], x_ref.grad)

    finite_pad_dy = _rand_bf16((2, hidden), seed=307, device=device)
    x_fin = torch.cat([x, x[:2].clone()], dim=0).detach().clone().requires_grad_(True)
    w_fin = weight.clone().requires_grad_(True)
    with canonical_backward_session() as session:
        out_fin = glm54_canonical_rms_norm(
            x_fin, w_fin, keys_pad, spec=GLM54_SPEC, parameter_id=parameter_id
        )
        out_fin.backward(torch.cat([dy, finite_pad_dy], dim=0))
        session.validate_complete()
    assert w_fin.grad is not None
    _assert_raw_equal(w_fin.grad, w_ref.grad)
    _assert_raw_equal(out_fin[:3].detach(), out_ref.detach())


@requires_cuda_rmsnorm
def test_cuda_canonical_rms_norm_multi_use_order_swap() -> None:
    device = torch.device("cuda")
    hidden = GLM54_HIDDEN_SIZE
    weight = _rand_bf16((hidden,), seed=311, device=device)
    x_a = _rand_bf16((3, hidden), seed=312, device=device)
    x_b = _rand_bf16((3, hidden), seed=313, device=device)
    dy_a = _rand_bf16((3, hidden), seed=314, device=device)
    dy_b = _rand_bf16((3, hidden), seed=315, device=device)
    keys_a = torch.tensor([[0, 0, 0], [0, 0, 1], [0, 1, 0]], device=device, dtype=torch.long)
    keys_b = torch.tensor([[1, 0, 0], [1, 0, 1], [1, 1, 0]], device=device, dtype=torch.long)
    parameter_id = "layer0.core.input_layernorm"

    def run_uses(
        uses: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        order: tuple[str, ...],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        weight_leaf = weight.clone().requires_grad_(True)
        leaves = {
            label: (x.detach().clone().requires_grad_(True), keys, dy)
            for label, (x, keys, dy) in uses.items()
        }
        outputs = []
        grads = []
        with canonical_backward_session() as session:
            for label in order:
                x_leaf, keys_use, dy_use = leaves[label]
                outputs.append(
                    glm54_canonical_rms_norm(
                        x_leaf,
                        weight_leaf,
                        keys_use,
                        spec=GLM54_SPEC,
                        parameter_id=parameter_id,
                    )
                )
                grads.append(dy_use)
            torch.autograd.backward(outputs, grads)
            session.validate_complete()
        assert weight_leaf.grad is not None
        dxs = {}
        for label, (x_leaf, _, _) in leaves.items():
            assert x_leaf.grad is not None
            dxs[label] = x_leaf.grad.detach()
        return weight_leaf.grad.detach(), dxs

    multi_uses = {"a": (x_a, keys_a, dy_a), "b": (x_b, keys_b, dy_b)}
    dw_ab, dx_ab = run_uses(multi_uses, ("a", "b"))
    dw_ba, dx_ba = run_uses(multi_uses, ("b", "a"))
    _assert_raw_equal(dw_ab, dw_ba)
    _assert_raw_equal(dx_ab["a"], dx_ba["a"])
    _assert_raw_equal(dx_ab["b"], dx_ba["b"])

    x_all = torch.cat([x_a, x_b], dim=0)
    dy_all = torch.cat([dy_a, dy_b], dim=0)
    keys_all = torch.cat([keys_a, keys_b], dim=0)
    dw_all, dx_all = run_uses({"all": (x_all, keys_all, dy_all)}, ("all",))
    _assert_raw_equal(dw_ab, dw_all)
    _assert_raw_equal(dx_ab["a"], dx_all["all"][:3])
    _assert_raw_equal(dx_ab["b"], dx_all["all"][3:])

    keys_chunk = torch.tensor([[0, 0], [0, 1], [1, 0]], device=device, dtype=torch.long)
    x_chunk = x_a
    dy_chunk = dy_a
    chunk_uses = {
        "c0": (x_chunk[:2], keys_chunk[:2], dy_chunk[:2]),
        "c1": (x_chunk[2:], keys_chunk[2:], dy_chunk[2:]),
    }
    dw_c01, dx_c01 = run_uses(chunk_uses, ("c0", "c1"))
    dw_c10, dx_c10 = run_uses(chunk_uses, ("c1", "c0"))
    _assert_raw_equal(dw_c01, dw_c10)
    _assert_raw_equal(dx_c01["c0"], dx_c10["c0"])
    _assert_raw_equal(dx_c01["c1"], dx_c10["c1"])
    dw_full, dx_full = run_uses({"full": (x_chunk, keys_chunk, dy_chunk)}, ("full",))
    _assert_raw_equal(dw_c01, dw_full)
    _assert_raw_equal(dx_c01["c0"], dx_full["full"][:2])
    _assert_raw_equal(dx_c01["c1"], dx_full["full"][2:])


@requires_sm90_embedding
def test_cuda_canonical_embedding_padding_and_multi_use() -> None:
    device = torch.device("cuda")
    spec = Glm54NormResidualSpec(hidden_size=64, vocab_size=8, rms_norm_eps=GLM54_RMS_NORM_EPS)
    weight = _rand_bf16((8, 64), seed=321).to(device)
    ids = torch.tensor([0, 3, 5], device=device, dtype=torch.long)
    keys = torch.tensor([[0, 0], [0, 1], [1, 0]], device=device, dtype=torch.long)
    dy = _rand_bf16((3, 64), seed=322, device=device)
    parameter_id = "embed_tokens.weight"

    expected_out = glm54_embedding(ids, weight, spec=spec)
    w_ref = weight.clone().requires_grad_(True)
    with canonical_backward_session() as session:
        out_ref = glm54_canonical_embedding(ids, w_ref, keys, spec=spec, parameter_id=parameter_id)
        out_ref.backward(dy)
        session.validate_complete()
    assert w_ref.grad is not None
    _assert_raw_equal(out_ref.detach(), expected_out)

    ids_pad = torch.cat([ids, torch.tensor([1, 2], device=device, dtype=torch.long)])
    keys_pad = torch.cat([keys, torch.full((2, 2), -1, device=device, dtype=torch.long)], dim=0)
    dy_nan_pad = torch.cat(
        [dy, torch.full((2, 64), float("nan"), device=device, dtype=torch.bfloat16)], dim=0
    )
    w_pad = weight.clone().requires_grad_(True)
    with canonical_backward_session() as session:
        out_pad = glm54_canonical_embedding(
            ids_pad, w_pad, keys_pad, spec=spec, parameter_id=parameter_id
        )
        out_pad.backward(dy_nan_pad)
        session.validate_complete()
    assert w_pad.grad is not None
    assert torch.isfinite(w_pad.grad).all()
    _assert_raw_equal(w_pad.grad, w_ref.grad)
    _assert_raw_equal(out_pad[:3].detach(), expected_out)

    dy_fin_pad = torch.cat([dy, _rand_bf16((2, 64), seed=323, device=device)], dim=0)
    w_fin_pad = weight.clone().requires_grad_(True)
    with canonical_backward_session() as session:
        out_fin_pad = glm54_canonical_embedding(
            ids_pad, w_fin_pad, keys_pad, spec=spec, parameter_id=parameter_id
        )
        out_fin_pad.backward(dy_fin_pad)
        session.validate_complete()
    assert w_fin_pad.grad is not None
    _assert_raw_equal(w_fin_pad.grad, w_ref.grad)
    keys_sensitive = torch.cat(
        [keys, torch.tensor([[2, 0], [2, 1]], device=device, dtype=torch.long)], dim=0
    )
    w_sensitive = weight.clone().requires_grad_(True)
    with canonical_backward_session() as session:
        out_sensitive = glm54_canonical_embedding(
            ids_pad, w_sensitive, keys_sensitive, spec=spec, parameter_id=parameter_id
        )
        out_sensitive.backward(dy_fin_pad)
        session.validate_complete()
    assert w_sensitive.grad is not None
    assert not _raw_equal(w_sensitive.grad, w_ref.grad)

    ids_a = torch.tensor([0, 3, 5], device=device, dtype=torch.long)
    ids_b = torch.tensor([3, 4, 6], device=device, dtype=torch.long)
    dy_a = _rand_bf16((3, 64), seed=331, device=device)
    dy_b = _rand_bf16((3, 64), seed=332, device=device)
    keys_a = torch.tensor([[0, 0, 0], [0, 0, 1], [0, 1, 0]], device=device, dtype=torch.long)
    keys_b = torch.tensor([[1, 0, 0], [1, 0, 1], [1, 1, 0]], device=device, dtype=torch.long)

    def run_uses(
        uses: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        order: tuple[str, ...],
    ) -> torch.Tensor:
        weight_leaf = weight.clone().requires_grad_(True)
        outputs = []
        grads = []
        with canonical_backward_session() as session:
            for label in order:
                ids_use, keys_use, dy_use = uses[label]
                outputs.append(
                    glm54_canonical_embedding(
                        ids_use,
                        weight_leaf,
                        keys_use,
                        spec=spec,
                        parameter_id=parameter_id,
                    )
                )
                grads.append(dy_use)
            torch.autograd.backward(outputs, grads)
            session.validate_complete()
        assert weight_leaf.grad is not None
        return weight_leaf.grad.detach()

    multi_uses = {"a": (ids_a, keys_a, dy_a), "b": (ids_b, keys_b, dy_b)}
    grad_ab = run_uses(multi_uses, ("a", "b"))
    grad_ba = run_uses(multi_uses, ("b", "a"))
    _assert_raw_equal(grad_ab, grad_ba)
    ids_all = torch.cat([ids_a, ids_b], dim=0)
    dy_all = torch.cat([dy_a, dy_b], dim=0)
    keys_all = torch.cat([keys_a, keys_b], dim=0)
    _assert_raw_equal(grad_ab, run_uses({"all": (ids_all, keys_all, dy_all)}, ("all",)))

    ids_chunk = torch.tensor([0, 3, 0], device=device, dtype=torch.long)
    dy_chunk = _rand_bf16((3, 64), seed=333, device=device)
    keys_chunk = torch.tensor([[0, 0], [0, 1], [1, 0]], device=device, dtype=torch.long)
    chunk_uses = {
        "c0": (ids_chunk[:2], keys_chunk[:2], dy_chunk[:2]),
        "c1": (ids_chunk[2:], keys_chunk[2:], dy_chunk[2:]),
    }
    grad_c01 = run_uses(chunk_uses, ("c0", "c1"))
    grad_c10 = run_uses(chunk_uses, ("c1", "c0"))
    _assert_raw_equal(grad_c01, grad_c10)
    _assert_raw_equal(
        grad_c01,
        run_uses({"full": (ids_chunk, keys_chunk, dy_chunk)}, ("full",)),
    )


@requires_cuda_rmsnorm
def test_cuda_layer_shell_canonical_padding_nan() -> None:
    device = torch.device("cuda")
    hidden = GLM54_HIDDEN_SIZE
    generator = torch.Generator(device=device).manual_seed(308)
    x = torch.randn((2, hidden), generator=generator, device=device, dtype=torch.float32).to(
        torch.bfloat16
    )
    dy = torch.randn((2, hidden), generator=generator, device=device, dtype=torch.float32).to(
        torch.bfloat16
    )
    w_in = torch.randn((hidden,), generator=generator, device=device, dtype=torch.float32).to(
        torch.bfloat16
    )
    w_post = torch.randn((hidden,), generator=generator, device=device, dtype=torch.float32).to(
        torch.bfloat16
    )

    def attn_fn(value: torch.Tensor) -> torch.Tensor:
        return (value.float() * 0.5 + 0.25).to(torch.bfloat16)

    def mlp_fn(value: torch.Tensor) -> torch.Tensor:
        return (value.float() * -0.25 + 0.5).to(torch.bfloat16)

    def run_shell(
        hidden_arg: torch.Tensor, keys_arg: torch.Tensor, dy_arg: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x_leaf = hidden_arg.detach().clone().requires_grad_(True)
        w_in_leaf = w_in.clone().requires_grad_(True)
        w_post_leaf = w_post.clone().requires_grad_(True)
        with canonical_backward_session() as session:
            out = glm54_layer_shell(
                x_leaf,
                input_norm_weight=w_in_leaf,
                post_norm_weight=w_post_leaf,
                attn_fn=attn_fn,
                mlp_fn=mlp_fn,
                logical_keys=keys_arg,
                norm_parameter_ids=(
                    "layer0.input_layernorm",
                    "layer0.post_attention_layernorm",
                ),
                spec=GLM54_SPEC,
            )
            out.backward(dy_arg)
            session.validate_complete()
        assert x_leaf.grad is not None
        assert w_in_leaf.grad is not None and w_post_leaf.grad is not None
        return (
            out.detach(),
            x_leaf.grad.detach(),
            w_in_leaf.grad.detach(),
            w_post_leaf.grad.detach(),
        )

    keys = torch.tensor([[0, 0], [0, 1]], device=device, dtype=torch.long)
    out_ref, dx_ref, dw_in_ref, dw_post_ref = run_shell(x, keys, dy)
    pad_x = torch.full((2, hidden), float("nan"), device=device, dtype=torch.bfloat16)
    pad_dy = torch.full((2, hidden), float("nan"), device=device, dtype=torch.bfloat16)
    keys_pad = torch.tensor([[0, 0], [0, 1], [-1, -1], [-1, -1]], device=device, dtype=torch.long)
    out_pad, dx_pad, dw_in_pad, dw_post_pad = run_shell(
        torch.cat([x, pad_x], dim=0), keys_pad, torch.cat([dy, pad_dy], dim=0)
    )
    assert torch.isfinite(dw_in_pad).all() and torch.isfinite(dw_post_pad).all()
    assert torch.isfinite(dx_pad[:2]).all()
    _assert_raw_equal(dw_in_pad, dw_in_ref)
    _assert_raw_equal(dw_post_pad, dw_post_ref)
    _assert_raw_equal(dx_pad[:2], dx_ref)
    _assert_raw_equal(out_pad[:2], out_ref)


# Seed 1700 covers the reported dense-12288 embedding tolerance case and is
# intentionally kept for dense 2048 as well. On CPU, dense 2048 seed 1700 has
# a known single-element w_in boundary (index 2140) from the chunk-32 vs plain
# rstd BF16 rounding difference; it is reported as-is, not xfailed/skipped,
# and the reduction tolerance is not relaxed.
_REAL_SHAPE_DENSE_CASES = (
    (12288, 700),
    (12288, 1100),
    (12288, 1700),
    (12288, 2300),
    (2048, 700),
    (2048, 1100),
    (2048, 1700),
    (2048, 2300),
)
_REAL_SHAPE_ATTENTION_SEEDS = (800, 1200, 1700, 2400)


@pytest.mark.parametrize("mode", ["frozen", "unfrozen"])
@pytest.mark.parametrize(("intermediate", "seed"), _REAL_SHAPE_DENSE_CASES)
@requires_cuda_rmsnorm
@requires_sm90_embedding
def test_cuda_lora_dense_shared_chain_real_shape(mode: str, intermediate: int, seed: int) -> None:
    T = 32
    dense_context = f"test_cuda_lora_dense_shared_chain_real_shape[{intermediate}-{seed}-{mode}]"
    with _tf32_disabled():
        result = _run_dense_chain(
            mode,
            intermediate,
            T=T,
            hidden=GLM54_HIDDEN_SIZE,
            vocab_size=GLM54_VOCAB_SIZE,
            seed=seed,
            device="cuda",
        )
        assert torch.isfinite(result["out"]).all()
        if mode == "frozen":
            for name in ("embedding", "w_in", "w_out"):
                assert result[name].grad is None
            for key in ("gate_base", "up_base", "down_base"):
                assert not result["params"][key].requires_grad
                assert result["params"][key].grad is None
                _assert_raw_equal(result["params"][key], result["frozen_after"][key])
            trainable_keys = (
                "gate_a",
                "gate_b",
                "up_a",
                "up_b",
                "down_a",
                "down_b",
            )
            stage_reports: dict[str, dict[str, Any]] = {}
            ref_grads, ref_out = _ref_dense_chain(
                intermediate,
                T=T,
                hidden=GLM54_HIDDEN_SIZE,
                vocab_size=GLM54_VOCAB_SIZE,
                seed=seed,
                ref_dtype=torch.float32,
                device="cuda",
                frozen=True,
                anchor_stages=result["stages"],
                stage_context=dense_context,
                stage_reports=stage_reports,
            )
            assert set(stage_reports) == set(result["stages"])
            for key in trainable_keys:
                grad = result["grads"][key]
                assert grad is not None and torch.isfinite(grad).all()
                assert int((grad != 0).sum()) > 0
                _assert_accuracy(
                    grad.cpu(),
                    ref_grads[key].cpu(),
                    judgment="gradient_accuracy",
                    op_class="reduction",
                )
            _assert_accuracy(
                result["out"].cpu(),
                ref_out.cpu(),
                judgment="forward_accuracy",
                op_class="elementwise",
            )
        else:
            trainable_keys = (
                "embedding",
                "w_in",
                "w_out",
                "gate_a",
                "gate_b",
                "up_a",
                "up_b",
                "down_a",
                "down_b",
            )
            stage_reports: dict[str, dict[str, Any]] = {}
            ref_grads, ref_out = _ref_dense_chain(
                intermediate,
                T=T,
                hidden=GLM54_HIDDEN_SIZE,
                vocab_size=GLM54_VOCAB_SIZE,
                seed=seed,
                ref_dtype=torch.float32,
                device="cuda",
                frozen=False,
                anchor_stages=result["stages"],
                stage_context=dense_context,
                stage_reports=stage_reports,
            )
            assert set(stage_reports) == set(result["stages"])
            for key in trainable_keys:
                grad = result["grads"][key]
                assert grad is not None and torch.isfinite(grad).all()
                if key == "embedding":
                    # The composite chain passes the embedding gradient
                    # through LoRA GEMMs, so it uses the reduction class.
                    _assert_sparse_embedding_grad_accuracy(
                        grad,
                        ref_grads[key],
                        result["ids"],
                        label="dense real embedding",
                        op_class="reduction",
                    )
                else:
                    assert int((grad != 0).sum()) > 0
                    _assert_accuracy(
                        grad.cpu(),
                        ref_grads[key].cpu(),
                        judgment="gradient_accuracy",
                        op_class="reduction",
                    )
            _assert_accuracy(
                result["out"].cpu(),
                ref_out.cpu(),
                judgment="forward_accuracy",
                op_class="elementwise",
            )
        del ref_grads, ref_out
        second = _run_dense_chain(
            mode,
            intermediate,
            T=T,
            hidden=GLM54_HIDDEN_SIZE,
            vocab_size=GLM54_VOCAB_SIZE,
            seed=seed,
            device="cuda",
        )
        for key in trainable_keys:
            _assert_raw_equal(result["grads"][key], second["grads"][key])


@pytest.mark.parametrize("mode", ["frozen", "unfrozen"])
@pytest.mark.parametrize("seed", _REAL_SHAPE_ATTENTION_SEEDS)
@requires_cuda_rmsnorm
@requires_sm90_embedding
def test_cuda_lora_attention_q_a_proj_chain_real_shape(mode: str, seed: int) -> None:
    T = 32
    attention_context = f"test_cuda_lora_attention_q_a_proj_chain_real_shape[{seed}-{mode}]"
    with _tf32_disabled():
        result = _run_attention_chain(
            mode,
            T=T,
            hidden=GLM54_HIDDEN_SIZE,
            q_rank=2048,
            o_in=16384,
            vocab_size=GLM54_VOCAB_SIZE,
            seed=seed,
            device="cuda",
        )
        assert torch.isfinite(result["out"]).all()
        if mode == "frozen":
            for name in ("embedding", "w_in", "w_out"):
                assert result[name].grad is None
            for key in ("qa_base", "q_up", "o_base"):
                assert not result["params"][key].requires_grad
                assert result["params"][key].grad is None
                _assert_raw_equal(result["params"][key], result["frozen_after"][key])
            trainable_keys = ("qa_a", "qa_b", "o_a", "o_b")
            stage_reports: dict[str, dict[str, Any]] = {}
            ref_grads, ref_out = _ref_attention_chain(
                T=T,
                hidden=GLM54_HIDDEN_SIZE,
                q_rank=2048,
                o_in=16384,
                vocab_size=GLM54_VOCAB_SIZE,
                seed=seed,
                ref_dtype=torch.float32,
                device="cuda",
                frozen=True,
                anchor_stages=result["stages"],
                stage_context=attention_context,
                stage_reports=stage_reports,
            )
            assert set(stage_reports) == set(result["stages"])
            for key in trainable_keys:
                grad = result["grads"][key]
                assert grad is not None and torch.isfinite(grad).all()
                assert int((grad != 0).sum()) > 0
                _assert_accuracy(
                    grad.cpu(),
                    ref_grads[key].cpu(),
                    judgment="gradient_accuracy",
                    op_class="reduction",
                )
            _assert_accuracy(
                result["out"].cpu(),
                ref_out.cpu(),
                judgment="forward_accuracy",
                op_class="elementwise",
            )
        else:
            trainable_keys = ("embedding", "w_in", "w_out", "qa_a", "qa_b", "o_a", "o_b")
            stage_reports: dict[str, dict[str, Any]] = {}
            ref_grads, ref_out = _ref_attention_chain(
                T=T,
                hidden=GLM54_HIDDEN_SIZE,
                q_rank=2048,
                o_in=16384,
                vocab_size=GLM54_VOCAB_SIZE,
                seed=seed,
                ref_dtype=torch.float32,
                device="cuda",
                frozen=False,
                anchor_stages=result["stages"],
                stage_context=attention_context,
                stage_reports=stage_reports,
            )
            assert set(stage_reports) == set(result["stages"])
            for key in trainable_keys:
                grad = result["grads"][key]
                assert grad is not None and torch.isfinite(grad).all()
                if key == "embedding":
                    # The composite chain passes the embedding gradient
                    # through LoRA GEMMs, so it uses the reduction class.
                    _assert_sparse_embedding_grad_accuracy(
                        grad,
                        ref_grads[key],
                        result["ids"],
                        label="attention real embedding",
                        op_class="reduction",
                    )
                else:
                    assert int((grad != 0).sum()) > 0
                    _assert_accuracy(
                        grad.cpu(),
                        ref_grads[key].cpu(),
                        judgment="gradient_accuracy",
                        op_class="reduction",
                    )
            _assert_accuracy(
                result["out"].cpu(),
                ref_out.cpu(),
                judgment="forward_accuracy",
                op_class="elementwise",
            )
        del ref_grads, ref_out
        second = _run_attention_chain(
            mode,
            T=T,
            hidden=GLM54_HIDDEN_SIZE,
            q_rank=2048,
            o_in=16384,
            vocab_size=GLM54_VOCAB_SIZE,
            seed=seed,
            device="cuda",
        )
        for key in trainable_keys:
            _assert_raw_equal(result["grads"][key], second["grads"][key])


def test_optional_triton_glm_crosscheck() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for Triton cross-check")
    pytest.importorskip("triton")
    from rl_engine.backends.shared.triton.norm.rmsnorm import RMSNormTritonOp

    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(304)
    x = torch.randn(
        (2, GLM54_HIDDEN_SIZE),
        generator=generator,
        device=device,
        dtype=torch.float32,
    ).to(torch.bfloat16)
    weight = torch.randn(
        (GLM54_HIDDEN_SIZE,),
        generator=generator,
        device=device,
        dtype=torch.float32,
    ).to(torch.bfloat16)
    out = RMSNormTritonOp().forward(x, weight, eps=GLM54_RMS_NORM_EPS)
    gold = NativeRMSNormOp().forward_fp32(x.cpu(), weight.cpu(), eps=GLM54_RMS_NORM_EPS)
    _assert_accuracy(out.cpu(), gold, judgment="forward_accuracy", op_class="reduction")
