# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Reference contract for MAGI-2 Row 09 row-invariant BF16 linear (RFC #1654).

Row 09 covers every 6,144-wide BF16 no-bias linear in MAGI-2 482B:

- QKV 10,240 x 6,144 (MoE: 1 weight; dense layers: 3 modality weights, fused
  checkpoint tensor 30,720 x 6,144),
- attention output 6,144 x 8,192 (MoE: 1 weight; dense: 3 weights, fused
  18,432 x 8,192),
- dense MLP gate+up 32,768 x 6,144 (two 16,384 halves; 3 weights, fused
  98,304 x 6,144) and down 6,144 x 16,384 (3 weights, fused 18,432 x 16,384),
- split 8,192 x 6,144 and merge 6,144 x 8,192,
- shared expert gate/up 4,096 x 6,144 and down 6,144 x 2,048,
- modality expert gate/up 4,096 x 6,144 (3 weights, fused 12,288 x 6,144) and
  down 6,144 x 2,048 (3 weights, fused 18,432 x 2,048).

Routed experts (512 <-> 2,048) belong to row 15 but may call the same generic
operator.  Weights use the checkpoint's native ``[N, K]`` (out, in) layout and
the forward computes ``out = x @ W.T`` with no bias.  One-weight calls take
``weight`` of shape ``[N, K]``; three-weight calls take ``[3, N, K]`` plus a
1-D ``modality_ids`` tensor with values in ``[0, 3)`` (video=0, audio=1,
text=2, matching the Preview modality convention).

The FP32 reference upcasts BF16 inputs, disables TF32, and evaluates each
modality independently (stable token order).  The candidate rounds the output
(and input/weight gradients) once at the boundary; backward rounds ``grad_y``
to BF16 before both GEMMs, so the backward reference does the same.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from dataclasses import dataclass

import torch
import torch.nn.functional as F

NUM_MODALITIES = 3
MODALITY_VIDEO = 0
MODALITY_AUDIO = 1
MODALITY_TEXT = 2
HIDDEN_SIZE = 6144
SUPPORTED_OUT_DTYPES = (torch.bfloat16, torch.float32)

# Raw-bit views distinguish +0.0 from -0.0 and require identical NaN payloads.
_RAW_BIT_VIEW_DTYPE = {
    torch.bfloat16: torch.int16,
    torch.float16: torch.int16,
    torch.float32: torch.int32,
    torch.float64: torch.int64,
}


@dataclass(frozen=True)
class Row09LinearShape:
    """One 6,144-wide linear shape family from RFC #1654 row 09.

    ``num_weights`` is 1 for a single shared weight and 3 when the checkpoint
    stores one weight per modality (viewed as ``[3, out_features, in_features]``;
    the fused checkpoint row count is ``out_features * 3``).
    """

    name: str
    out_features: int
    in_features: int
    num_weights: int

    @property
    def fused_checkpoint_shape(self) -> tuple[int, int]:
        return (self.out_features * self.num_weights, self.in_features)

    @property
    def weight_shape(self) -> tuple[int, ...]:
        if self.num_weights == 1:
            return (self.out_features, self.in_features)
        return (self.num_weights, self.out_features, self.in_features)


ROW09_LINEAR_SHAPES: tuple[Row09LinearShape, ...] = (
    Row09LinearShape("qkv_moe", 10240, 6144, 1),
    Row09LinearShape("qkv_dense", 10240, 6144, 3),
    Row09LinearShape("attn_out_moe", 6144, 8192, 1),
    Row09LinearShape("attn_out_dense", 6144, 8192, 3),
    Row09LinearShape("dense_mlp_gate_up", 32768, 6144, 3),
    Row09LinearShape("dense_mlp_down", 6144, 16384, 3),
    Row09LinearShape("split", 8192, 6144, 1),
    Row09LinearShape("merge", 6144, 8192, 1),
    Row09LinearShape("shared_expert_gate_up", 4096, 6144, 1),
    Row09LinearShape("shared_expert_down", 6144, 2048, 1),
    Row09LinearShape("modality_expert_gate_up", 4096, 6144, 3),
    Row09LinearShape("modality_expert_down", 6144, 2048, 3),
)


@dataclass(frozen=True)
class RowInvariantLinearInputs:
    """Validated metadata for one row-invariant linear call."""

    t_len: int
    out_features: int
    in_features: int
    num_weights: int
    out_dtype: torch.dtype


def validate_row_invariant_linear_inputs(
    x: torch.Tensor,
    weight: torch.Tensor,
    modality_ids: torch.Tensor | None = None,
    *,
    out_dtype: torch.dtype | None = None,
    check_modality_values: bool = True,
) -> RowInvariantLinearInputs:
    """Validate the row-invariant linear contract and return its dimensions."""
    if not isinstance(x, torch.Tensor):
        raise TypeError("row_invariant_linear: x must be a torch.Tensor")
    if x.ndim != 2:
        raise ValueError(f"row_invariant_linear: x must be 2-D (T, K), got shape {tuple(x.shape)}")
    if x.dtype != torch.bfloat16:
        raise TypeError(f"row_invariant_linear: x must be bfloat16, got {x.dtype}")
    if not x.is_contiguous():
        raise ValueError("row_invariant_linear: x must be contiguous")
    if not isinstance(weight, torch.Tensor):
        raise TypeError("row_invariant_linear: weight must be a torch.Tensor")
    if weight.ndim not in (2, 3):
        raise ValueError(
            "row_invariant_linear: weight must be 2-D [N, K] or 3-D [3, N, K], "
            f"got shape {tuple(weight.shape)}"
        )
    if weight.dtype != torch.bfloat16:
        raise TypeError(f"row_invariant_linear: weight must be bfloat16, got {weight.dtype}")
    if not weight.is_contiguous():
        raise ValueError("row_invariant_linear: weight must be contiguous")
    if weight.device != x.device:
        raise ValueError(
            "row_invariant_linear: x and weight must be on the same device, "
            f"got {x.device} and {weight.device}"
        )

    if weight.ndim == 2:
        num_weights = 1
        out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    else:
        if weight.shape[0] != NUM_MODALITIES:
            raise ValueError(
                "row_invariant_linear: three-weight tensor must have shape (3, N, K), "
                f"got {tuple(weight.shape)}"
            )
        num_weights = NUM_MODALITIES
        out_features, in_features = int(weight.shape[1]), int(weight.shape[2])
    if out_features <= 0 or in_features <= 0:
        raise ValueError(
            f"row_invariant_linear: weight must be non-empty, got shape {tuple(weight.shape)}"
        )
    if int(x.shape[1]) != in_features:
        raise ValueError(
            f"row_invariant_linear: x input width {x.shape[1]} does not match "
            f"weight in_features {in_features}"
        )

    if num_weights == NUM_MODALITIES and modality_ids is None:
        raise ValueError(
            "row_invariant_linear: modality_ids are required for three-weight [3, N, K] linear"
        )
    if modality_ids is not None:
        if not isinstance(modality_ids, torch.Tensor):
            raise TypeError("row_invariant_linear: modality_ids must be a torch.Tensor")
        if modality_ids.ndim != 1 or int(modality_ids.shape[0]) != int(x.shape[0]):
            raise ValueError(
                f"row_invariant_linear: modality_ids must have shape ({x.shape[0]},), "
                f"got {tuple(modality_ids.shape)}"
            )
        if modality_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError(
                "row_invariant_linear: modality_ids must be int32 or int64, "
                f"got {modality_ids.dtype}"
            )
        if not modality_ids.is_contiguous():
            raise ValueError("row_invariant_linear: modality_ids must be contiguous")
        if modality_ids.device != x.device:
            raise ValueError(
                "row_invariant_linear: modality_ids must be on the same device as x, "
                f"got {modality_ids.device} and {x.device}"
            )
        if int(x.shape[0]) > 0 and check_modality_values:
            min_m = int(modality_ids.min().item())
            max_m = int(modality_ids.max().item())
            if min_m < 0 or max_m >= NUM_MODALITIES:
                raise ValueError(
                    f"row_invariant_linear: modality_ids must be in [0, {NUM_MODALITIES}), "
                    f"got range [{min_m}, {max_m}]"
                )

    resolved_out = torch.bfloat16 if out_dtype is None else out_dtype
    if resolved_out not in SUPPORTED_OUT_DTYPES:
        raise TypeError(
            f"row_invariant_linear: out_dtype must be bfloat16 or float32, got {resolved_out}"
        )
    return RowInvariantLinearInputs(
        t_len=int(x.shape[0]),
        out_features=out_features,
        in_features=in_features,
        num_weights=num_weights,
        out_dtype=resolved_out,
    )


@contextlib.contextmanager
def _tf32_disabled() -> Iterator[None]:
    """Disable TF32 for the FP32 reference on CUDA builds that expose the flag."""
    cuda_matmul = getattr(getattr(torch.backends, "cuda", None), "matmul", None)
    if cuda_matmul is None or not hasattr(cuda_matmul, "allow_tf32"):
        yield
        return
    previous = cuda_matmul.allow_tf32
    cuda_matmul.allow_tf32 = False
    try:
        yield
    finally:
        cuda_matmul.allow_tf32 = previous


def row_invariant_linear_reference_fp32(
    x: torch.Tensor,
    weight: torch.Tensor,
    modality_ids: torch.Tensor | None = None,
    *,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """FP32 ground truth for the row-invariant linear forward.

    Returns FP32 by default.  With ``out_dtype=torch.bfloat16`` the FP32 result
    is rounded once at the boundary.
    """
    spec = validate_row_invariant_linear_inputs(x, weight, modality_ids, out_dtype=out_dtype)
    with _tf32_disabled():
        xf = x.detach().float()
        wf = weight.detach().float()
        if spec.num_weights == 1:
            y = F.linear(xf, wf, None)
        else:
            assert modality_ids is not None
            y = torch.zeros((spec.t_len, spec.out_features), device=x.device, dtype=torch.float32)
            for m in range(NUM_MODALITIES):
                idx = (modality_ids == m).nonzero(as_tuple=False).flatten()
                if idx.numel() == 0:
                    continue
                ym = F.linear(xf.index_select(0, idx), wf[m], None)
                y = y.index_copy(0, idx, ym)
        if spec.out_dtype == torch.bfloat16:
            return y.to(torch.bfloat16)
        return y


def row_invariant_linear_backward_reference_fp32(
    x: torch.Tensor,
    weight: torch.Tensor,
    grad_y: torch.Tensor,
    modality_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 ground truth for ``(dx, dW)`` of the row-invariant linear.

    ``grad_y`` is rounded to BF16 before upcasting, matching the candidate's
    backward contract.  ``dx`` has shape ``(T, K)`` and ``dW`` matches the
    weight shape (``[N, K]`` or ``[3, N, K]``), both in FP32.
    """
    spec = validate_row_invariant_linear_inputs(x, weight, modality_ids, out_dtype=torch.float32)
    if not isinstance(grad_y, torch.Tensor):
        raise TypeError("row_invariant_linear: grad_y must be a torch.Tensor")
    expected = (spec.t_len, spec.out_features)
    if grad_y.ndim != 2 or tuple(grad_y.shape) != expected:
        raise ValueError(
            f"row_invariant_linear: grad_y must have shape {expected}, got {tuple(grad_y.shape)}"
        )
    if grad_y.device != x.device:
        raise ValueError(
            "row_invariant_linear: grad_y must be on the same device as x, "
            f"got {grad_y.device} and {x.device}"
        )

    with _tf32_disabled():
        xf = x.detach().float()
        wf = weight.detach().float()
        # The operator rounds incoming gradients to BF16 before both backward GEMMs.
        dyf = grad_y.detach().to(torch.bfloat16).float()
        if spec.num_weights == 1:
            dx = F.linear(dyf, wf.t(), None)
            dw = torch.mm(dyf.t(), xf)
            return dx, dw

        assert modality_ids is not None
        dx = torch.zeros((spec.t_len, spec.in_features), device=x.device, dtype=torch.float32)
        dw = torch.zeros(
            (NUM_MODALITIES, spec.out_features, spec.in_features),
            device=x.device,
            dtype=torch.float32,
        )
        for m in range(NUM_MODALITIES):
            idx = (modality_ids == m).nonzero(as_tuple=False).flatten()
            if idx.numel() == 0:
                continue
            dym = dyf.index_select(0, idx)
            xm = xf.index_select(0, idx)
            dx = dx.index_copy(0, idx, F.linear(dym, wf[m].t(), None))
            dw[m] = torch.mm(dym.t(), xm)
        return dx, dw


def raw_bits(tensor: torch.Tensor) -> torch.Tensor:
    """View a floating tensor as its raw two's-complement bit words.

    Requires no value semantics: ``+0.0`` and ``-0.0`` compare different, and
    NaNs compare equal only when their bit patterns match.
    """
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("raw_bits: expected a torch.Tensor")
    if tensor.dtype not in _RAW_BIT_VIEW_DTYPE:
        raise TypeError(
            f"raw_bits: unsupported dtype {tensor.dtype}; expected one of "
            f"{tuple(_RAW_BIT_VIEW_DTYPE)}"
        )
    return tensor.contiguous().view(_RAW_BIT_VIEW_DTYPE[tensor.dtype])


def raw_bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return True iff shapes, dtypes, and raw bit patterns are identical."""
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        raise TypeError("raw_bits_equal: expected torch.Tensor arguments")
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return bool(torch.equal(raw_bits(a), raw_bits(b)))


def assert_same_bits(a: torch.Tensor, b: torch.Tensor, *, label: str = "tensors") -> None:
    """Raise ``AssertionError`` unless ``a`` and ``b`` have identical raw bits."""
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        raise TypeError("assert_same_bits: expected torch.Tensor arguments")
    if a.shape != b.shape or a.dtype != b.dtype:
        raise AssertionError(
            f"{label}: metadata differs: {tuple(a.shape)} {a.dtype} vs "
            f"{tuple(b.shape)} {b.dtype}"
        )
    bits_a = raw_bits(a)
    bits_b = raw_bits(b)
    if torch.equal(bits_a, bits_b):
        return
    differing = int((bits_a != bits_b).sum().item())
    raise AssertionError(
        f"{label}: {differing} of {bits_a.numel()} elements differ in raw bits "
        f"(shape={tuple(a.shape)}, dtype={a.dtype})"
    )


__all__ = [
    "HIDDEN_SIZE",
    "MODALITY_AUDIO",
    "MODALITY_TEXT",
    "MODALITY_VIDEO",
    "NUM_MODALITIES",
    "ROW09_LINEAR_SHAPES",
    "Row09LinearShape",
    "RowInvariantLinearInputs",
    "SUPPORTED_OUT_DTYPES",
    "assert_same_bits",
    "raw_bits",
    "raw_bits_equal",
    "row_invariant_linear_backward_reference_fp32",
    "row_invariant_linear_reference_fp32",
    "validate_row_invariant_linear_inputs",
]
