# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Embedding and RMSNorm contract, from Kimi-K3.1 (RFC #924 item 08)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

EMBEDDING_NORM_PROFILE = "k31-embedding-norm-v1"

# ``round_then_weight``: y = w * bf16(x_f32 * rstd)   (HF / NeMo ``KimiRMSNorm`` order)
# ``fp32_epilogue``:     y = bf16(x_f32 * rstd * w_f32) (single rounding; SGLang default order)
CAST_ORDERS = ("round_then_weight", "fp32_epilogue")
# Strict default: correctly rounded (one rounding), the existing CUDA kernel's native order and the
# SGLang rollout default. ``round_then_weight`` is kept for parity with the NeMo / HF trainer.
DEFAULT_CAST_ORDER = "fp32_epilogue"

_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _check_positive_int(name: str, value) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


@dataclass(frozen=True)
class RMSNormContract:
    """Row-wise RMSNorm with a fixed FP32 statistic and a declared output cast order.

    ``rstd = rsqrt(mean_f32(x^2) + eps)`` per row; the row is never split across blocks, so the
    bytes of a row do not depend on the other rows, the batch size or the packed offset.
    ``cast_order`` selects where the single BF16 rounding of ``x * rstd`` happens relative to
    the weight multiply (see ``CAST_ORDERS``). The two orders differ by up to one BF16 ulp and
    are separate profiles: a run must use one order on both the trainer and the rollout.
    """

    hidden: int
    eps: float
    cast_order: str = DEFAULT_CAST_ORDER
    act_dtype: torch.dtype = torch.bfloat16
    weight_dtype: torch.dtype = torch.bfloat16
    profile: str = EMBEDDING_NORM_PROFILE

    def __post_init__(self) -> None:
        _check_positive_int("hidden", self.hidden)
        if isinstance(self.eps, bool) or not isinstance(self.eps, (int, float)):
            raise ValueError(f"eps must be a float, got {self.eps!r}")
        if not 0.0 < float(self.eps) < 1.0:
            raise ValueError(f"eps must be in (0, 1), got {self.eps}")
        if self.cast_order not in CAST_ORDERS:
            raise ValueError(f"cast_order must be one of {CAST_ORDERS}, got {self.cast_order!r}")
        if self.act_dtype not in _FLOAT_DTYPES or self.weight_dtype not in _FLOAT_DTYPES:
            raise ValueError("act_dtype and weight_dtype must be bf16, fp16 or fp32")
        if self.cast_order == "round_then_weight" and self.weight_dtype != self.act_dtype:
            # ``w * x.to(act_dtype)`` would type-promote to the weight dtype; that is a different
            # contract (e.g. the FP32-weight KDA ``o_norm``), not this one.
            raise ValueError("round_then_weight requires weight_dtype == act_dtype")
        if self.profile != EMBEDDING_NORM_PROFILE:
            raise ValueError(f"profile must be {EMBEDDING_NORM_PROFILE!r}")

    def validate(self, x: torch.Tensor, weight: torch.Tensor) -> None:
        """Check shape, dtype and device of the activation and the weight."""
        if x.ndim < 1 or x.shape[-1] != self.hidden:
            raise ValueError(f"x must end in hidden={self.hidden}, got {tuple(x.shape)}")
        if x.dtype != self.act_dtype:
            raise ValueError(f"x must be {self.act_dtype}, got {x.dtype}")
        if weight.shape != (self.hidden,):
            raise ValueError(f"weight must be [{self.hidden}], got {tuple(weight.shape)}")
        if weight.dtype != self.weight_dtype:
            raise ValueError(f"weight must be {self.weight_dtype}, got {weight.dtype}")
        if weight.device != x.device:
            raise ValueError(f"weight must be on {x.device}, got {weight.device}")


@dataclass(frozen=True)
class EmbeddingContract:
    """Exact row gather with no multiplier; deterministic FP32 weight gradient.

    Forward is a pure copy of ``weight[ids]`` in the table dtype (bitwise exact on every
    backend). Ids outside ``[0, vocab_size)`` fail closed instead of being dropped or clamped.
    Backward accumulates each vocabulary row in FP32 as a left fold over its occurrences in
    flattened token order, then casts once; ``padding_idx`` receives no gradient, matching
    ``torch.nn.Embedding(padding_idx=...)`` used by the NeMo / HF reference.
    """

    vocab_size: int
    hidden: int
    padding_idx: int | None
    scale: float = 1.0
    dtype: torch.dtype = torch.bfloat16
    profile: str = EMBEDDING_NORM_PROFILE

    def __post_init__(self) -> None:
        _check_positive_int("vocab_size", self.vocab_size)
        _check_positive_int("hidden", self.hidden)
        if self.padding_idx is not None:
            if isinstance(self.padding_idx, bool) or not isinstance(self.padding_idx, int):
                raise ValueError("padding_idx must be an integer or None")
            if not 0 <= self.padding_idx < self.vocab_size:
                raise ValueError(f"padding_idx must be in [0, {self.vocab_size})")
        if self.scale != 1.0:
            raise ValueError("embedding scale != 1.0 is unqualified for this contract")
        if self.dtype not in _FLOAT_DTYPES:
            raise ValueError("dtype must be bf16, fp16 or fp32")
        if self.profile != EMBEDDING_NORM_PROFILE:
            raise ValueError(f"profile must be {EMBEDDING_NORM_PROFILE!r}")

    def validate(
        self, token_ids: torch.Tensor, weight: torch.Tensor, *, check_ids: bool = True
    ) -> None:
        """Check ids/weight dtype, shape and device; ``check_ids`` range-checks (device sync)."""
        if token_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"token_ids must be int32/int64, got {token_ids.dtype}")
        if weight.shape != (self.vocab_size, self.hidden):
            raise ValueError(
                f"weight must be [{self.vocab_size}, {self.hidden}], got {tuple(weight.shape)}"
            )
        if weight.dtype != self.dtype:
            raise ValueError(f"weight must be {self.dtype}, got {weight.dtype}")
        if token_ids.device != weight.device:
            raise ValueError(f"token_ids must be on {weight.device}, got {token_ids.device}")
        if check_ids and token_ids.numel():
            if bool(((token_ids < 0) | (token_ids >= self.vocab_size)).any()):
                raise ValueError(f"token ids must lie in [0, {self.vocab_size})")
