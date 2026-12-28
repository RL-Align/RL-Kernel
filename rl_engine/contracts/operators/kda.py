# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi Delta Attention (KDA) geometry and strict numerical execution contract.

Kimi-K3.1-Pro uses KDA in 69 of its 93 decoder layers
(``text_config.linear_attn_config`` of the pinned checkpoint). The recurrence,
per value head ``hv`` and token ``t``, is::

    gk   = gate(g_raw[t], A_log[hv], dt_bias[hv])        # [K], log-space decay
    S    = S * exp(gk)[None, :]                          # V-major state [V, K]
    w    = sigmoid(beta_raw[t]) * (v[t] - S @ k[t])      # [V]
    S    = S + w[:, None] * k[t][None, :]
    o[t] = S @ (scale * q[t])                            # [V]

with ``q`` and ``k`` L2-normalised in FP32. See ``docs/contracts/kda.md``.

The strict profile ``kda-recurrent-v1`` makes prefill, decode, cached-state
continuation and the training forward run the *same* token-serial arithmetic,
so they agree bit for bit by construction. The chunked (WY / UT-transform) form
used by native training kernels is a different arithmetic and is never
selected by the strict profile.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

__all__ = [
    "KDA_PROFILE",
    "KDA_STATE_DTYPE",
    "KDAContract",
    "kimi_k31_kda_contract",
]

#: Strict numerical profile id recorded in provenance.
KDA_PROFILE = "kda-recurrent-v1"

#: The recurrent state is FP32 between tokens, calls and chunks. A BF16 state
#: would round once per token and is rejected by the strict profile.
KDA_STATE_DTYPE = torch.float32

_GATE_MODES = ("lower_bound_sigmoid", "softplus")
# FP64 is accepted for the reference only; the strict kernels reject it.
_IO_DTYPES = (torch.float64, torch.float32, torch.bfloat16, torch.float16)


@dataclass(frozen=True)
class KDAContract:
    """Static geometry and arithmetic choices of one KDA layer.

    ``gate_mode``:

    * ``lower_bound_sigmoid``: ``gk = lower_bound * sigmoid(exp(A_log) * (g + dt_bias))``
      (the Kimi-K3.1 checkpoint, ``gate_lower_bound=-5``);
    * ``softplus``: ``gk = -exp(A_log) * softplus(g + dt_bias)`` (Kimi-Linear).
    """

    num_heads: int
    num_v_heads: int
    head_k_dim: int
    head_v_dim: int
    gate_mode: str = "lower_bound_sigmoid"
    lower_bound: float | None = -5.0
    scale: float | None = None
    use_qk_l2norm: bool = True
    l2norm_eps: float = 1e-6
    profile: str = KDA_PROFILE

    def __post_init__(self) -> None:
        for name in ("num_heads", "num_v_heads", "head_k_dim", "head_v_dim"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.num_v_heads % self.num_heads:
            raise ValueError("num_v_heads must be divisible by num_heads")
        if self.gate_mode not in _GATE_MODES:
            raise ValueError(f"gate_mode must be one of {_GATE_MODES}")
        if self.gate_mode == "lower_bound_sigmoid":
            if self.lower_bound is None or not math.isfinite(self.lower_bound):
                raise ValueError("lower_bound_sigmoid gate requires a finite lower_bound")
            if self.lower_bound >= 0:
                raise ValueError("lower_bound must be negative (log-space decay)")
        elif self.lower_bound is not None:
            raise ValueError("softplus gate takes no lower_bound")
        if self.scale is not None and (
            isinstance(self.scale, bool) or not math.isfinite(float(self.scale))
        ):
            raise ValueError("scale must be a finite real number")
        if not isinstance(self.use_qk_l2norm, bool):
            raise ValueError("use_qk_l2norm must be bool")
        if self.profile != KDA_PROFILE:
            raise ValueError(f"profile must be {KDA_PROFILE!r}; other providers are unqualified")

    @property
    def resolved_scale(self) -> float:
        """``scale`` or the default ``head_k_dim ** -0.5``."""
        return float(self.head_k_dim**-0.5 if self.scale is None else self.scale)

    @property
    def group(self) -> int:
        """Value heads per q/k head (GVA)."""
        return self.num_v_heads // self.num_heads

    def provenance(self) -> dict[str, object]:
        """Record of the arithmetic, for operator traces."""
        return {
            "op": "kda",
            "profile": self.profile,
            "gate_mode": self.gate_mode,
            "lower_bound": self.lower_bound,
            "scale": self.resolved_scale,
            "use_qk_l2norm": self.use_qk_l2norm,
            "state_dtype": "float32",
            "state_layout": "[slots, HV, V, K] (V-major)",
            "geometry": (self.num_heads, self.num_v_heads, self.head_k_dim, self.head_v_dim),
        }

    def validate(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        cu_seqlens: torch.Tensor,
        initial_state: torch.Tensor | None = None,
    ) -> tuple[int, ...]:
        """Validate packed ``[T, ...]`` inputs and return host sequence boundaries.

        ``q``/``k``: ``[T, H, K]``; ``v``: ``[T, HV, V]``; ``g``: ``[T, HV, K]``
        (raw gate projection); ``beta``: ``[T, HV]`` (pre-sigmoid);
        ``A_log``: ``[HV]`` FP32; ``dt_bias``: ``[HV * K]`` FP32;
        ``initial_state``: ``[N, HV, V, K]`` FP32 or ``None``.
        Unsupported layouts fail closed; nothing is silently converted.
        """
        H, HV, K, V = self.num_heads, self.num_v_heads, self.head_k_dim, self.head_v_dim
        if q.ndim != 3 or q.shape[1:] != (H, K):
            raise ValueError(f"q must have shape [T, {H}, {K}]")
        tokens = q.shape[0]
        device, dtype = q.device, q.dtype
        if dtype not in _IO_DTYPES:
            raise ValueError("q/k/v/g/beta must be FP64 (reference), FP32, BF16 or FP16")
        for name, tensor, shape in (
            ("k", k, (tokens, H, K)),
            ("v", v, (tokens, HV, V)),
            ("g", g, (tokens, HV, K)),
            ("beta", beta, (tokens, HV)),
        ):
            if tensor.shape != shape or tensor.dtype != dtype or tensor.device != device:
                raise ValueError(f"{name} must have shape {shape}, dtype {dtype} on {device}")
        for name, tensor, shape in (("A_log", A_log, (HV,)), ("dt_bias", dt_bias, (HV * K,))):
            if tensor.shape != shape or tensor.dtype != torch.float32 or tensor.device != device:
                raise ValueError(f"{name} must be FP32 with shape {shape} on {device}")
        if (
            cu_seqlens.ndim != 1
            or cu_seqlens.numel() < 2
            or cu_seqlens.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("cu_seqlens must be an int32/int64 vector with N + 1 entries")
        boundaries = tuple(int(x) for x in cu_seqlens.tolist())
        if (
            boundaries[0] != 0
            or boundaries[-1] != tokens
            or any(end < start for start, end in zip(boundaries, boundaries[1:]))
        ):
            raise ValueError("cu_seqlens must be nondecreasing and span [0, T]")
        if initial_state is not None:
            expected = (len(boundaries) - 1, HV, V, K)
            if (
                initial_state.shape != expected
                or initial_state.dtype != KDA_STATE_DTYPE
                or initial_state.device != device
            ):
                raise ValueError(f"initial_state must be FP32 {expected} on {device}")
        return boundaries


def kimi_k31_kda_contract(text_config: dict) -> KDAContract:
    """Build the KDA contract from a Kimi-K3.1 ``text_config`` mapping.

    Reads ``linear_attn_config`` exactly as the pinned checkpoint publishes it
    (``num_heads``, ``head_dim``, ``gate_lower_bound``). Value heads equal
    q/k heads in that config.
    """
    cfg = text_config["linear_attn_config"]
    lower_bound = cfg.get("gate_lower_bound")
    return KDAContract(
        num_heads=int(cfg["num_heads"]),
        num_v_heads=int(cfg.get("num_v_heads") or cfg["num_heads"]),
        head_k_dim=int(cfg["head_dim"]),
        head_v_dim=int(cfg["head_dim"]),
        gate_mode="softplus" if lower_bound is None else "lower_bound_sigmoid",
        lower_bound=None if lower_bound is None else float(lower_bound),
    )
