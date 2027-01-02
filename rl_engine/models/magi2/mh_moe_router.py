# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""MAGI-2 Preview MoE router model binding (RFC #1114 row 14).

Routes per-head router logits with the released MAGI-2 Preview settings from
row 01 (``checkpoint_identity.py``): 12 heads, 256 experts per head, top-6,
sigmoid scores, bias only for selection, L1-normalized unbiased weights scaled
by 4.9, and the stable global route plan.

The gate projection ``x_heads @ gate`` is intentionally not part of this row;
the complete routed MoE layer (row 16) owns it. The sole bias input is the
effective correction bias: the released loader copies ``expert_bias_ema`` over
``expert_bias`` (``MAGI2_ROUTER_BIAS_SOURCE=main`` keeps the raw tensor), so a
flat ``[H * E]`` buffer is accepted and reshaped head-major exactly like
``expert_bias.view(H, E)``.

Strict profile contract (row 05): the released router computes in FP32 on FP32
logits and bias, emits FP32 weights/int32 ids, and approves two CUDA backend IDs
``cuda.magi2.mh_moe_router`` (CUDA extension) and
``triton.magi2.mh_moe_router`` (shared Triton implementation).
``route_with_readback`` reports the executed backend and fail-closed fallback
state; there is no silent PyTorch fallback when CUDA/Triton is requested. ROCm
qualification belongs to row 39.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.version import hip as torch_hip

from rl_engine.kernels.ops.pytorch.router.magi2_moe_router import (
    DEFAULT_NORM_EPS,
    Magi2RoutePlan,
    build_route_plan,
    route_backward_logits,
    route_topk,
)
from rl_engine.models.magi2.checkpoint_identity import (
    PREVIEW_MOE_NUM_EXPERTS,
    PREVIEW_MOE_NUM_HEADS,
    PREVIEW_MOE_ROUTE_SCALE,
    PREVIEW_MOE_TOP_K,
)
from rl_engine.models.magi2.strict_backend_profile import OperatorReadback, OperatorRequest

MAGI2_ROUTER_OPERATOR = "mh_moe_router"
ROUTER_DTYPE = "float32"
CUDA_ROUTER_BACKEND_ID = "cuda.magi2.mh_moe_router"
TRITON_ROUTER_BACKEND_ID = "triton.magi2.mh_moe_router"
PYTORCH_ROUTER_BACKEND_ID = "pytorch.magi2.mh_moe_router"


@dataclass(frozen=True)
class Magi2MoERouterConfig:
    """Released MAGI-2 Preview router settings; non-released values fail closed."""

    num_heads: int = PREVIEW_MOE_NUM_HEADS
    num_experts: int = PREVIEW_MOE_NUM_EXPERTS
    top_k: int = PREVIEW_MOE_TOP_K
    route_scale: float = PREVIEW_MOE_ROUTE_SCALE
    route_norm: bool = True
    norm_eps: float = DEFAULT_NORM_EPS

    def __post_init__(self) -> None:
        for name in ("num_heads", "num_experts", "top_k"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if self.top_k != PREVIEW_MOE_TOP_K:
            raise ValueError(
                f"top_k must be the released value {PREVIEW_MOE_TOP_K}, got {self.top_k!r}"
            )
        if self.num_experts < self.top_k:
            raise ValueError("num_experts must be at least top_k")
        if (
            isinstance(self.route_scale, bool)
            or not isinstance(self.route_scale, (int, float))
            or not math.isfinite(float(self.route_scale))
            or float(self.route_scale) <= 0.0
        ):
            raise ValueError(f"route_scale must be finite and positive, got {self.route_scale!r}")
        if not isinstance(self.route_norm, bool):
            raise TypeError("route_norm must be a bool")
        if (
            isinstance(self.norm_eps, bool)
            or not isinstance(self.norm_eps, (int, float))
            or not math.isfinite(float(self.norm_eps))
            or float(self.norm_eps) <= 0.0
        ):
            raise ValueError(f"norm_eps must be finite and positive, got {self.norm_eps!r}")


class Magi2MoERouter:
    """Router wrapper dispatching to PyTorch golden, CUDA, or Triton."""

    def __init__(self, config: Magi2MoERouterConfig | None = None) -> None:
        if config is None:
            config = Magi2MoERouterConfig()
        if not isinstance(config, Magi2MoERouterConfig):
            raise TypeError(f"config must be Magi2MoERouterConfig, got {type(config).__name__}")
        self.config = config

    def _prepare_logits(self, logits: Tensor) -> Tensor:
        if not isinstance(logits, Tensor):
            raise TypeError("logits must be a torch.Tensor")
        if logits.dtype != torch.float32:
            raise TypeError(f"logits must be float32, got {logits.dtype}")
        if logits.dim() != 3:
            raise TypeError(f"logits must be [H, S, E], got shape {tuple(logits.shape)}")
        expected = (self.config.num_heads, logits.shape[1], self.config.num_experts)
        if tuple(logits.shape) != expected:
            raise ValueError(f"logits must have shape {expected}, got {tuple(logits.shape)}")
        return logits

    def _prepare_bias(self, bias: Tensor, logits: Tensor) -> Tensor:
        if not isinstance(bias, Tensor):
            raise TypeError("bias must be a torch.Tensor")
        if bias.dtype != torch.float32:
            raise TypeError(f"bias must be float32, got {bias.dtype}")
        if bias.device != logits.device:
            raise ValueError("bias and logits must be on the same device")
        flat = self.config.num_heads * self.config.num_experts
        if bias.dim() == 1 and bias.shape == (flat,):
            return bias.view(self.config.num_heads, self.config.num_experts)
        if bias.dim() == 2 and bias.shape == (
            self.config.num_heads,
            self.config.num_experts,
        ):
            return bias
        raise ValueError(
            f"bias must have shape ({flat},) or "
            f"({self.config.num_heads}, {self.config.num_experts}), got {tuple(bias.shape)}"
        )

    @staticmethod
    def _resolve_cuda(logits: Tensor, use_cuda: bool | None) -> bool:
        if use_cuda is not None and not isinstance(use_cuda, bool):
            raise TypeError("use_cuda must be a bool or None")
        if use_cuda and not logits.is_cuda:
            raise ValueError("use_cuda=True requires CUDA tensors")
        selected = logits.is_cuda if use_cuda is None else use_cuda
        if selected and torch_hip is not None:
            raise RuntimeError(
                "MAGI-2 router CUDA backend is not qualified on ROCm; "
                "ROCm qualification belongs to RFC #1114 row 39"
            )
        return selected

    def backend_id(
        self,
        logits: Tensor,
        *,
        use_cuda: bool | None = None,
        use_triton: bool = False,
    ) -> str:
        self._prepare_logits(logits)
        if not isinstance(use_triton, bool):
            raise TypeError("use_triton must be a bool")
        if use_triton:
            if use_cuda is True:
                raise ValueError("use_triton and use_cuda=True are mutually exclusive")
            if not logits.is_cuda:
                raise ValueError("use_triton=True requires GPU tensors")
            return TRITON_ROUTER_BACKEND_ID
        return (
            CUDA_ROUTER_BACKEND_ID
            if self._resolve_cuda(logits, use_cuda)
            else PYTORCH_ROUTER_BACKEND_ID
        )

    def operator_request(
        self, *, layer: int | None = None, backend: str = "cuda"
    ) -> OperatorRequest:
        """Return the strict-profile request for this router operator."""
        if backend == "cuda":
            backend_id = CUDA_ROUTER_BACKEND_ID
        elif backend == "triton":
            backend_id = TRITON_ROUTER_BACKEND_ID
        else:
            raise ValueError(f"backend must be 'cuda' or 'triton', got {backend!r}")
        return OperatorRequest(
            operator=MAGI2_ROUTER_OPERATOR,
            requested_backend_id=backend_id,
            requested_dtype=ROUTER_DTYPE,
            input_dtype=ROUTER_DTYPE,
            compute_dtype=ROUTER_DTYPE,
            layer=layer,
        )

    def _readback(
        self,
        actual_backend_id: str,
        *,
        requested_backend_id: str = CUDA_ROUTER_BACKEND_ID,
        layer: int | None,
    ) -> OperatorReadback:
        if layer is not None and (
            isinstance(layer, bool) or not isinstance(layer, int) or layer < 0
        ):
            raise ValueError(f"layer must be a non-negative integer or None, got {layer!r}")
        fallback = actual_backend_id != requested_backend_id
        return OperatorReadback(
            operator=MAGI2_ROUTER_OPERATOR,
            requested_backend_id=requested_backend_id,
            actual_backend_id=actual_backend_id,
            requested_dtype=ROUTER_DTYPE,
            actual_dtype=ROUTER_DTYPE,
            fallback_triggered=fallback,
            fallback_approved=False,
            fallback_reason=(
                f"router executed {actual_backend_id!r} instead of requested "
                f"{requested_backend_id!r}"
                if fallback
                else None
            ),
            input_dtype=ROUTER_DTYPE,
            compute_dtype=ROUTER_DTYPE,
            layer=layer,
        )

    def route_with_readback(
        self,
        logits: Tensor,
        bias: Tensor,
        *,
        use_cuda: bool | None = None,
        use_triton: bool = False,
        layer: int | None = None,
    ) -> tuple[Tensor, Tensor, OperatorReadback]:
        """Execute the router and return ``(weights, ids, actual readback)``."""
        logits = self._prepare_logits(logits)
        bias2d = self._prepare_bias(bias, logits)
        if not isinstance(use_triton, bool):
            raise TypeError("use_triton must be a bool")
        if use_triton and use_cuda is True:
            raise ValueError("use_triton and use_cuda=True are mutually exclusive")
        if use_triton:
            if not logits.is_cuda:
                raise ValueError("use_triton=True requires GPU tensors")
            from rl_engine.kernels.ops.triton.router.magi2_moe_router import route_topk_triton

            weights, ids = route_topk_triton(
                logits,
                bias2d,
                top_k=self.config.top_k,
                route_scale=self.config.route_scale,
                route_norm=self.config.route_norm,
                norm_eps=self.config.norm_eps,
            )
            actual = TRITON_ROUTER_BACKEND_ID
            requested = TRITON_ROUTER_BACKEND_ID
        elif self._resolve_cuda(logits, use_cuda):
            from rl_engine.kernels.ops.cuda.router.magi2_moe_router import route_topk_cuda

            weights, ids = route_topk_cuda(
                logits,
                bias2d,
                route_scale=self.config.route_scale,
                route_norm=self.config.route_norm,
                norm_eps=self.config.norm_eps,
            )
            actual = CUDA_ROUTER_BACKEND_ID
            requested = CUDA_ROUTER_BACKEND_ID
        else:
            weights, ids = route_topk(
                logits,
                bias2d,
                top_k=self.config.top_k,
                route_scale=self.config.route_scale,
                route_norm=self.config.route_norm,
                norm_eps=self.config.norm_eps,
            )
            actual = PYTORCH_ROUTER_BACKEND_ID
            requested = CUDA_ROUTER_BACKEND_ID
        return weights, ids, self._readback(actual, requested_backend_id=requested, layer=layer)

    def route(
        self,
        logits: Tensor,
        bias: Tensor,
        *,
        use_cuda: bool | None = None,
        use_triton: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Return ``(weights FP32 [H, S, 6], ids int32 [H, S, 6])``."""
        weights, ids, _ = self.route_with_readback(
            logits, bias, use_cuda=use_cuda, use_triton=use_triton
        )
        return weights, ids

    def route_plan(
        self,
        ids: Tensor,
        weights: Tensor,
        *,
        use_cuda: bool | None = None,
        use_triton: bool = False,
    ) -> Magi2RoutePlan:
        """Return the stable global route plan.

        ``ids`` is an ``[H, S, 6]`` integer tensor produced by ``route``; each
        row's six values must be distinct and in ``[0, num_experts)``.
        """
        if not isinstance(ids, Tensor):
            raise TypeError("ids must be a torch.Tensor")
        if (
            ids.dim() != 3
            or ids.shape[0] != self.config.num_heads
            or ids.shape[2] != self.config.top_k
        ):
            raise ValueError(f"ids must be [H={self.config.num_heads}, S, {self.config.top_k}]")
        if not isinstance(use_triton, bool):
            raise TypeError("use_triton must be a bool")
        if use_triton and use_cuda is True:
            raise ValueError("use_triton and use_cuda=True are mutually exclusive")
        if use_triton:
            if not ids.is_cuda:
                raise ValueError("use_triton=True requires GPU tensors")
            from rl_engine.kernels.ops.triton.router.magi2_moe_router import build_route_plan_triton

            return build_route_plan_triton(ids, weights, self.config.num_experts)
        if self._resolve_cuda(ids, use_cuda):
            from rl_engine.kernels.ops.cuda.router.magi2_moe_router import build_route_plan_cuda

            return build_route_plan_cuda(ids, weights, self.config.num_experts)
        return build_route_plan(ids, weights, self.config.num_experts)

    def backward_logits(
        self,
        logits: Tensor,
        ids: Tensor,
        d_weights: Tensor,
        *,
        use_cuda: bool | None = None,
        use_triton: bool = False,
        validate_ids: bool = True,
    ) -> Tensor:
        """Return ``dL/dlogits`` FP32 ``[H, S, E]``.

        ``ids`` is an ``[H, S, 6]`` integer tensor produced by ``route``; each
        row's six values must be distinct and in ``[0, num_experts)``.
        ``validate_ids=False`` is a fast path only for ``ids`` produced by the
        same forward pass.
        """
        if not isinstance(validate_ids, bool):
            raise TypeError("validate_ids must be a bool")
        logits = self._prepare_logits(logits)
        if not isinstance(use_triton, bool):
            raise TypeError("use_triton must be a bool")
        if use_triton and use_cuda is True:
            raise ValueError("use_triton and use_cuda=True are mutually exclusive")
        if use_triton:
            if not logits.is_cuda:
                raise ValueError("use_triton=True requires GPU tensors")
            from rl_engine.kernels.ops.triton.router.magi2_moe_router import (
                route_backward_logits_triton,
            )

            return route_backward_logits_triton(
                logits,
                ids,
                d_weights,
                route_scale=self.config.route_scale,
                route_norm=self.config.route_norm,
                norm_eps=self.config.norm_eps,
                validate_ids=validate_ids,
            )
        if self._resolve_cuda(logits, use_cuda):
            from rl_engine.kernels.ops.cuda.router.magi2_moe_router import (
                route_backward_logits_cuda,
            )

            return route_backward_logits_cuda(
                logits,
                ids,
                d_weights,
                route_scale=self.config.route_scale,
                route_norm=self.config.route_norm,
                norm_eps=self.config.norm_eps,
                validate_ids=validate_ids,
            )
        return route_backward_logits(
            logits,
            ids,
            d_weights,
            route_scale=self.config.route_scale,
            route_norm=self.config.route_norm,
            norm_eps=self.config.norm_eps,
            validate_ids=validate_ids,
        )


__all__ = [
    "CUDA_ROUTER_BACKEND_ID",
    "MAGI2_ROUTER_OPERATOR",
    "PYTORCH_ROUTER_BACKEND_ID",
    "ROUTER_DTYPE",
    "TRITON_ROUTER_BACKEND_ID",
    "Magi2MoERouter",
    "Magi2MoERouterConfig",
]
