# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 dense projections under an explicit strict GEMM profile (RFC #924 item 09).

No new kernel. Two existing strict profiles, chosen explicitly by the caller:

* ``profile="tree"`` (``det-gemm-tree-bf16-v1``): ``_C.det_gemm_fwd_rhs_transposed`` (forward),
  ``_C.det_gemm_fwd`` (dx), ``_C.det_gemm_db_transposed`` (dW). Per ``(N, K)`` the dispatcher runs
  the SM90 TMA kernel or a scalar kernel (``det_gemm_tree_route``); they round at different leaf
  widths, so their bytes differ, and the scalar kernel is orders of magnitude slower. The
  existing strict backend refuses a build without the SM90 kernel, but the dispatcher still
  falls back to the scalar kernel per shape without saying so. Here that fallback fails closed
  unless the caller passes ``allow_scalar=True``, and ``projection_provenance`` reports it.
  That applies to forward and dx; the weight gradient reduces over the tokens, so its route
  (small-K / SM90 / scalar) depends on the token count and is reported, not refused
  (``projection_provenance(..., tokens=n)['dw_route']``, ``det_gemm_dw_route``).
* ``profile="nosplitk"`` (``det-gemm-nosplitk-bf16``): cuBLASLt without split-K, FP32
  accumulation and one BF16 rounding (``torch.mm`` under the startup contract
  ``CUBLAS_WORKSPACE_CONFIG=:16:8``, ``CUBLASLT_WORKSPACE_SIZE=1``), validated on SM90 only.
  This is the profile the item 27/28 chains (#983, #998) use for every projection. On H200 it is
  row-count invariant for every K3.1 shape except ``[96, 7168]`` (``kda.b_proj``), whose decode
  row (M = 1) differs; that shape's forward runs with the weight zero-padded to 128 outputs
  (``NOSPLITK_PAD_OUT``), which is invariant, and the padding is sliced off.

``k31_fused_projection`` runs a rollout-side fused GEMM (e.g. SGLang's ``fused_qkvg_proj``) and
returns the per-part column blocks, so callers and tests can check that they equal the
trainer's split projections byte for byte.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from rl_engine.contracts.operators.dense_projections import (
    NOSPLITK_PAD_OUT,
    NOSPLITK_PROFILE,
    TREE_PROFILE,
    FusedProjection,
    ProjectionFamily,
    det_gemm_dw_route,
    det_gemm_tree_route,
    scalar_leaf_widths,
)

PROFILES = {"tree": TREE_PROFILE, "nosplitk": NOSPLITK_PROFILE}


def _ext():
    from rl_engine.backends.extension import _C, _EXT_AVAILABLE

    required = ("det_gemm_fwd", "det_gemm_fwd_rhs_transposed", "det_gemm_db_transposed")
    if not _EXT_AVAILABLE or any(not hasattr(_C, n) for n in required):
        raise RuntimeError("profile='tree' needs the compiled det_gemm kernels in rl_engine._C")
    return _C


def _tree_routes(n_out: int, k_in: int, device: torch.device) -> dict[str, str]:
    _C = _ext()
    compiled = bool(getattr(_C, "det_gemm_sm90_compiled", lambda: False)())
    major = torch.cuda.get_device_capability(device)[0]
    kw = {"sm90_compiled": compiled, "sm_major": major}
    return {
        "fwd": det_gemm_tree_route(n_out, k_in, **kw),
        "dx": det_gemm_tree_route(k_in, n_out, **kw),
    }


def projection_provenance(
    out_features: int,
    in_features: int,
    *,
    profile: str,
    device: torch.device | str = "cuda",
    tokens: int | None = None,
) -> dict:
    """What a projection of this shape runs under ``profile`` on ``device``.

    ``allow_scalar`` governs forward and dx, whose route is fixed by the shape. The weight
    gradient's route depends on the token count; pass ``tokens`` to get it (``dw_route``).
    """
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {tuple(PROFILES)}")
    info = {"profile": PROFILES[profile], "shape": (out_features, in_features)}
    if profile == "tree":
        routes = _tree_routes(out_features, in_features, torch.device(device))
        info["routes"] = routes
        info["scalar_leaf_widths"] = {
            op: sorted(set(scalar_leaf_widths(k)))
            for op, k in (("fwd", in_features), ("dx", out_features))
            if routes[op] == "scalar"
        }
        info["dw"] = "tree over the token count (depends on the number of rows)"
        if tokens is not None:
            _C = _ext()
            info["dw_route"] = det_gemm_dw_route(
                out_features,
                tokens,
                sm90_compiled=bool(getattr(_C, "det_gemm_sm90_compiled", lambda: False)()),
                sm_major=torch.cuda.get_device_capability(torch.device(device))[0],
            )
    else:
        pad = NOSPLITK_PAD_OUT.get((out_features, in_features))
        info["forward_padded_to"] = pad  # None: run as is
        info["dw"] = "cuBLASLt no-split-K over the token count"
    return info


def _check_tree(out_features: int, in_features: int, device, allow_scalar: bool) -> None:
    routes = _tree_routes(out_features, in_features, device)
    scalar = [op for op, r in routes.items() if r == "scalar"]
    if scalar and not allow_scalar:
        raise RuntimeError(
            f"det-gemm-tree runs the scalar kernel for {scalar} of a [{out_features}, "
            f"{in_features}] projection (a different, much slower byte profile); pass "
            "allow_scalar=True to accept it"
        )


def _configure_nosplitk(x: Tensor) -> None:
    from rl_engine.backends.cuda.gemm.det_gemm import _configure_cublaslt_nosplitk

    _configure_cublaslt_nosplitk(x)


def _nosplitk_forward(x2d: Tensor, weight: Tensor) -> Tensor:
    out_features = weight.shape[0]
    pad = NOSPLITK_PAD_OUT.get(tuple(weight.shape))
    if pad is None:
        return torch.mm(x2d, weight.t())
    padded = torch.cat([weight, weight.new_zeros(pad - out_features, weight.shape[1])])
    return torch.mm(x2d, padded.t())[:, :out_features].contiguous()


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x2d: Tensor, weight: Tensor, profile: str):
        ctx.profile = profile
        ctx.save_for_backward(x2d, weight)
        if profile == "tree":
            return _ext().det_gemm_fwd_rhs_transposed(x2d, weight)
        return _nosplitk_forward(x2d, weight)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        x2d, weight = ctx.saved_tensors
        dy = grad_out.contiguous()
        if dy.dtype != torch.bfloat16:
            dy = dy.to(torch.bfloat16)
        dx = dw = None
        if ctx.profile == "tree":
            _C = _ext()
            if ctx.needs_input_grad[0]:
                dx = _C.det_gemm_fwd(dy, weight)
            if ctx.needs_input_grad[1]:
                dw = _C.det_gemm_db_transposed(x2d, dy)
        else:
            if ctx.needs_input_grad[0]:
                dx = torch.mm(dy, weight)
            if ctx.needs_input_grad[1]:
                dw = torch.mm(dy.t(), x2d)
        return dx, dw, None


def _validate(x: Tensor, weight: Tensor, shape: tuple[int, int]) -> None:
    if weight.dtype != torch.bfloat16 or x.dtype != torch.bfloat16:
        raise ValueError("K3.1 dense projections are qualified for BF16 inputs and weights")
    if tuple(weight.shape) != shape:
        raise ValueError(f"weight must be {list(shape)}, got {list(weight.shape)}")
    if x.ndim < 1 or x.shape[-1] != shape[1]:
        raise ValueError(f"x must end in in_features={shape[1]}, got {tuple(x.shape)}")
    if not (x.is_cuda and weight.is_cuda and x.device == weight.device):
        raise ValueError("x and weight must be CUDA tensors on the same device")
    if torch.version.hip is not None:
        raise RuntimeError("item 09 qualifies the CUDA paths only; ROCm is a separate gate")


def _run(x: Tensor, weight: Tensor, profile: str, allow_scalar: bool) -> Tensor:
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {tuple(PROFILES)}")
    out_features, in_features = weight.shape
    if profile == "tree":
        _check_tree(out_features, in_features, x.device, allow_scalar)
        weight = weight.contiguous()
    else:
        _configure_nosplitk(x)
    lead = x.shape[:-1]
    x2d = x.reshape(-1, in_features)
    if profile == "tree":
        x2d = x2d.contiguous()
    y = _Projection.apply(x2d, weight, profile)
    return y.reshape(*lead, out_features)


def k31_projection(
    x: Tensor,
    weight: Tensor,
    *,
    family: ProjectionFamily,
    profile: str,
    allow_scalar: bool = False,
) -> Tensor:
    """``x [..., in] @ weight.T`` for one K3.1 projection family; differentiable in both."""
    _validate(x, weight, family.shape)
    return _run(x, weight, profile, allow_scalar)


def k31_fused_projection(
    x: Tensor,
    weights: Sequence[Tensor],
    *,
    fused: FusedProjection,
    profile: str,
    allow_scalar: bool = False,
) -> tuple[Tensor, ...]:
    """One GEMM over ``cat(weights)`` (the rollout's fused form), split back into its parts."""
    if len(weights) != len(fused.parts):
        raise ValueError(f"{fused.name} has {len(fused.parts)} parts, got {len(weights)}")
    w = torch.cat([t.contiguous() for t in weights], dim=0)
    _validate(x, w, (fused.out_features, fused.in_features))
    y = _run(x, w, profile, allow_scalar)
    return tuple(y.split([t.shape[0] for t in weights], dim=-1))


__all__ = ["PROFILES", "k31_fused_projection", "k31_projection", "projection_provenance"]
