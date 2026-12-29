# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""GLM-5.4 dense FFN and shared-expert SwiGLU MLP (RFC #1388 row 23).

Architecture dimensions (GLM-5.4):
- Hidden size: ``6,144``
- Dense FFN (physical layers 0–2): intermediate width ``12,288`` (bias-free SwiGLU)
- Shared expert (MoE physical layers 3–77): intermediate width ``2,048`` (bias-free SwiGLU)

Contract ``glm54-mlp-v1``:
- Reuses the compiled deterministic CUDA SwiGLU kernels (``_C.swiglu_forward``,
  ``_C.swiglu_backward``, ``_C.swiglu_packed_forward``, ``_C.swiglu_packed_backward``)
  for both separate ``(gate_weight, up_weight)`` and packed ``fused_gate_up_weight``.
- GEMM backend selection (never falls back to nondeterministic cuBLAS):
  - ``sm90``: reuses ``rl_engine.backends.cuda.gemm.det_gemm`` when running on SM90
    with ``KERNEL_ALIGN_DET_GEMM_SM90=1`` or the ``cublaslt_nosplitk`` contract.
  - ``triton_tree``: reuses ``rl_engine.backends.shared.triton.gemm.det_gemm._triton_tree_gemm``
    (canonical 32-wide FP32-leaf / BF16-node midpoint K-tree) on any CUDA architecture
    including SM120 Blackwell.
- Because ``swiglu_packed_*`` matches ``swiglu_*`` bit-for-bit, the midpoint K-tree
  splits aligned ``[gate; up]`` backward cleanly at ``I`` on ``triton_tree``, and
  fused ``dX`` explicitly splits at ``I`` on ``sm90`` (or unaligned ``I``) to match
  the unfused BF16 rounding boundary, fused and unfused forward outputs and gradients
  agree byte-for-byte on both ``sm90`` and ``triton_tree``.
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from rl_engine.backends.cuda.gemm.det_gemm import (
    det_gemm_backend,
    det_gemm_linear,
    det_gemm_linear_input_gradient,
    det_gemm_linear_weight_gradient,
)
from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.backends.shared.triton.gemm.det_gemm import _TRITON_AVAILABLE, _triton_tree_gemm
from rl_engine.ops.autograd.backward_runtime import record_backward

CONTRACT = "glm54-mlp-v1"
BACKWARD_IMPL = "exact_glm54_mlp_det_tree_swiglu_bwd"
BACKEND_ENV = "RL_KERNEL_GLM54_MLP_BACKEND"
BACKEND_CHOICES = ("auto", "sm90", "triton_tree")

GLM54_HIDDEN_SIZE = 6144
GLM54_DENSE_INTERMEDIATE_SIZE = 12288
GLM54_SHARED_EXPERT_INTERMEDIATE_SIZE = 2048

_SWIGLU_SYMBOLS = ("swiglu_forward", "swiglu_backward")
_PACKED_SWIGLU_SYMBOLS = ("swiglu_packed_forward", "swiglu_packed_backward")


def _sm90_det_gemm_ready(device: torch.device | None = None) -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    cap = torch.cuda.get_device_capability(device)
    if cap[0] != 9:
        return False
    if det_gemm_backend() == "cublaslt_nosplitk":
        return True
    marker = getattr(_C, "det_gemm_sm90_compiled", None)
    return bool(_EXT_AVAILABLE and callable(marker) and marker())


def resolve_mlp_gemm_backend(
    device: torch.device | None = None,
    *,
    backend: str | None = None,
) -> str:
    """Resolve the strict deterministic GEMM backend (``sm90`` or ``triton_tree``)."""
    choice = (os.getenv(BACKEND_ENV, "auto") if backend is None else backend).strip().lower()
    if choice not in BACKEND_CHOICES:
        raise ValueError(f"{BACKEND_ENV}={choice!r}; expected one of {BACKEND_CHOICES}")
    if choice == "sm90":
        if not _sm90_det_gemm_ready(device):
            raise RuntimeError(
                "GLM-5.4 MLP backend 'sm90' requires SM90 with KERNEL_ALIGN_DET_GEMM_SM90=1 "
                "or the cublaslt_nosplitk contract"
            )
        return "sm90"
    if choice == "triton_tree":
        if not _TRITON_AVAILABLE:
            raise RuntimeError("GLM-5.4 MLP backend 'triton_tree' requires Triton")
        return "triton_tree"
    if _sm90_det_gemm_ready(device):
        return "sm90"
    if _TRITON_AVAILABLE:
        return "triton_tree"
    raise RuntimeError("GLM-5.4 MLP requires SM90 det_gemm or Triton deterministic K-tree GEMM")


def _require_swiglu_symbols(*, packed: bool) -> None:
    need = _PACKED_SWIGLU_SYMBOLS if packed else _SWIGLU_SYMBOLS
    missing = [name for name in need if not hasattr(_C, name)]
    if not _EXT_AVAILABLE or _C is None or missing:
        raise RuntimeError(
            "GLM-5.4 MLP requires compiled CUDA SwiGLU kernels; "
            f"missing symbols: {', '.join(missing) or 'rl_engine._C'}"
        )


def _det_linear_fwd(x: Tensor, weight: Tensor, *, gemm_backend: str) -> Tensor:
    if gemm_backend == "sm90":
        return det_gemm_linear(x, weight, native_op=_C.det_gemm_fwd_rhs_transposed)
    return _triton_tree_gemm(x, weight.t().contiguous())


def _det_linear_dx(grad_out: Tensor, weight: Tensor, *, gemm_backend: str) -> Tensor:
    if gemm_backend == "sm90":
        return det_gemm_linear_input_gradient(grad_out, weight, native_op=_C.det_gemm_fwd)
    return _triton_tree_gemm(grad_out, weight)


def _det_linear_dw(x: Tensor, grad_out: Tensor, *, gemm_backend: str) -> Tensor:
    if gemm_backend == "sm90":
        return det_gemm_linear_weight_gradient(x, grad_out, native_op=_C.det_gemm_db_transposed)
    return _triton_tree_gemm(grad_out.t().contiguous(), x)


def validate_glm54_mlp_inputs(
    hidden_states: Tensor,
    gate_weight: Tensor | None,
    up_weight: Tensor | None,
    down_weight: Tensor,
    *,
    fused_gate_up_weight: Tensor | None = None,
    expected_hidden: int | None = None,
    expected_intermediate: int | None = None,
) -> tuple[int, int, bool]:
    """Validate GLM-5.4 MLP shapes, dtypes, devices, and fused/unfused weights."""
    if not isinstance(hidden_states, Tensor) or not isinstance(down_weight, Tensor):
        raise TypeError("hidden_states and down_weight must be torch.Tensor instances")
    if hidden_states.ndim < 2 or hidden_states.numel() == 0:
        raise ValueError(
            f"hidden_states must be non-empty with ndim >= 2, got {tuple(hidden_states.shape)}"
        )
    if down_weight.ndim != 2:
        raise ValueError(f"down_weight must be 2-D, got {tuple(down_weight.shape)}")

    hidden = int(hidden_states.shape[-1])
    intermediate = int(down_weight.shape[1])
    if down_weight.shape[0] != hidden:
        raise ValueError(
            f"down_weight must have shape ({hidden}, {intermediate}), "
            f"got {tuple(down_weight.shape)}"
        )
    if expected_hidden is not None and hidden != expected_hidden:
        raise ValueError(f"expected hidden_size={expected_hidden}, got {hidden}")
    if expected_intermediate is not None and intermediate != expected_intermediate:
        raise ValueError(f"expected intermediate_size={expected_intermediate}, got {intermediate}")

    use_fused = fused_gate_up_weight is not None
    tensors: list[tuple[str, Tensor]] = [
        ("hidden_states", hidden_states),
        ("down_weight", down_weight),
    ]
    if use_fused:
        if gate_weight is not None or up_weight is not None:
            raise ValueError(
                "pass either (gate_weight, up_weight) or fused_gate_up_weight, not both"
            )
        if not isinstance(fused_gate_up_weight, Tensor):
            raise TypeError("fused_gate_up_weight must be a torch.Tensor")
        if fused_gate_up_weight.shape != (2 * intermediate, hidden):
            raise ValueError(
                f"fused_gate_up_weight must have shape {(2 * intermediate, hidden)}, "
                f"got {tuple(fused_gate_up_weight.shape)}"
            )
        tensors.append(("fused_gate_up_weight", fused_gate_up_weight))
    else:
        if gate_weight is None or up_weight is None:
            raise ValueError("provide either (gate_weight, up_weight) or fused_gate_up_weight")
        if not isinstance(gate_weight, Tensor) or not isinstance(up_weight, Tensor):
            raise TypeError("gate_weight and up_weight must be torch.Tensor instances")
        for name, weight in (("gate_weight", gate_weight), ("up_weight", up_weight)):
            if weight.shape != (intermediate, hidden):
                raise ValueError(
                    f"{name} must have shape {(intermediate, hidden)}, got {tuple(weight.shape)}"
                )
            tensors.append((name, weight))

    for name, tensor in tensors:
        if tensor.dtype != torch.bfloat16:
            raise TypeError(f"{name} must be bfloat16, got {tensor.dtype}")
        if not tensor.is_cuda:
            raise ValueError(f"{name} must be on a CUDA device, got {tensor.device}")
        if tensor.device != hidden_states.device:
            raise ValueError(f"{name} is on {tensor.device}, expected {hidden_states.device}")

    return hidden, intermediate, use_fused


class _Glm54SwiGLUMLPFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: Tensor,
        gate_weight: Tensor | None,
        up_weight: Tensor | None,
        fused_gate_up_weight: Tensor | None,
        down_weight: Tensor,
        gemm_backend: str,
    ) -> Tensor:
        orig_shape = tuple(hidden_states.shape)
        x_2d = hidden_states.detach().reshape(-1, orig_shape[-1]).contiguous()
        down_c = down_weight.detach().contiguous()
        use_fused = fused_gate_up_weight is not None

        if use_fused:
            fused_c = fused_gate_up_weight.detach().contiguous()
            gate_up = _det_linear_fwd(x_2d, fused_c, gemm_backend=gemm_backend)
            activated = _C.swiglu_packed_forward(gate_up)
            ctx.save_for_backward(x_2d, fused_c, down_c, gate_up, activated)
        else:
            assert gate_weight is not None and up_weight is not None
            gate_c = gate_weight.detach().contiguous()
            up_c = up_weight.detach().contiguous()
            gate = _det_linear_fwd(x_2d, gate_c, gemm_backend=gemm_backend)
            up = _det_linear_fwd(x_2d, up_c, gemm_backend=gemm_backend)
            activated = _C.swiglu_forward(gate, up)
            ctx.save_for_backward(x_2d, gate_c, up_c, down_c, gate, up, activated)

        out_2d = _det_linear_fwd(activated, down_c, gemm_backend=gemm_backend)
        ctx.orig_shape = orig_shape
        ctx.use_fused = use_fused
        ctx.gemm_backend = gemm_backend
        return out_2d.reshape(*orig_shape[:-1], down_c.shape[0])

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        dy_2d = grad_output.reshape(-1, grad_output.shape[-1]).contiguous()
        gemm_backend = ctx.gemm_backend

        dx = None
        d_gate_w = None
        d_up_w = None
        d_fused_w = None
        d_down_w = None
        ran_gemm = False
        swiglu_kid: str | None = None

        if ctx.use_fused:
            x_2d, fused_c, down_c, gate_up, activated = ctx.saved_tensors
            if ctx.needs_input_grad[4]:
                d_down_w = _det_linear_dw(activated, dy_2d, gemm_backend=gemm_backend)
                ran_gemm = True
            if ctx.needs_input_grad[0] or ctx.needs_input_grad[3]:
                d_act = _det_linear_dx(dy_2d, down_c, gemm_backend=gemm_backend)
                ran_gemm = True
                d_gate, d_up = _C.swiglu_packed_backward(d_act, gate_up)
                swiglu_kid = "rl_engine._C.swiglu_packed_backward"
                d_gate_up: Tensor | None = None
                if ctx.needs_input_grad[0]:
                    inter = d_gate.shape[1]
                    if gemm_backend == "sm90" or inter < 32 or (inter % 32) != 0:
                        # Match the unfused half-result BF16 rounding boundary whenever a
                        # single K=2*I GEMM would not split cleanly at I (always on SM90
                        # cuBLASLt/det_gemm, and on triton_tree when I < 32 or I % 32 != 0).
                        dx_gate = _det_linear_dx(d_gate, fused_c[:inter], gemm_backend=gemm_backend)
                        dx_up = _det_linear_dx(d_up, fused_c[inter:], gemm_backend=gemm_backend)
                        dx = (dx_gate + dx_up).reshape(ctx.orig_shape)
                    else:
                        d_gate_up = torch.cat((d_gate, d_up), dim=-1).contiguous()
                        dx = _det_linear_dx(d_gate_up, fused_c, gemm_backend=gemm_backend).reshape(
                            ctx.orig_shape
                        )
                if ctx.needs_input_grad[3]:
                    if d_gate_up is None:
                        d_gate_up = torch.cat((d_gate, d_up), dim=-1).contiguous()
                    d_fused_w = _det_linear_dw(x_2d, d_gate_up, gemm_backend=gemm_backend)
        else:
            x_2d, gate_c, up_c, down_c, gate, up, activated = ctx.saved_tensors
            if ctx.needs_input_grad[4]:
                d_down_w = _det_linear_dw(activated, dy_2d, gemm_backend=gemm_backend)
                ran_gemm = True
            if ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
                d_act = _det_linear_dx(dy_2d, down_c, gemm_backend=gemm_backend)
                ran_gemm = True
                d_gate, d_up = _C.swiglu_backward(d_act, gate, up)
                swiglu_kid = "rl_engine._C.swiglu_backward"
                if ctx.needs_input_grad[0]:
                    dx_gate = _det_linear_dx(d_gate, gate_c, gemm_backend=gemm_backend)
                    dx_up = _det_linear_dx(d_up, up_c, gemm_backend=gemm_backend)
                    dx = (dx_gate + dx_up).reshape(ctx.orig_shape)
                if ctx.needs_input_grad[1]:
                    d_gate_w = _det_linear_dw(x_2d, d_gate, gemm_backend=gemm_backend)
                if ctx.needs_input_grad[2]:
                    d_up_w = _det_linear_dw(x_2d, d_up, gemm_backend=gemm_backend)

        if ran_gemm or swiglu_kid is not None:
            gemm_kid = (
                "rl_engine.backends.cuda.gemm.det_gemm"
                if gemm_backend == "sm90"
                else "rl_engine.backends.shared.triton.gemm.det_gemm._triton_tree_gemm"
            )
            kids = [gemm_kid] if ran_gemm else []
            if swiglu_kid is not None:
                kids.append(swiglu_kid)
            record_backward(
                "glm54_mlp",
                kernel_id="+".join(kids),
                impl=BACKWARD_IMPL,
                family="cuda" if gemm_backend == "sm90" else "triton",
            )
        return dx, d_gate_w, d_up_w, d_fused_w, d_down_w, None


def glm54_mlp(
    hidden_states: Tensor,
    gate_weight: Tensor | None,
    up_weight: Tensor | None,
    down_weight: Tensor,
    *,
    fused_gate_up_weight: Tensor | None = None,
    backend: str | None = None,
    expected_hidden: int | None = None,
    expected_intermediate: int | None = None,
) -> Tensor:
    """Deterministic bias-free SwiGLU MLP for GLM-5.4 dense FFN and shared expert."""
    _, _, use_fused = validate_glm54_mlp_inputs(
        hidden_states,
        gate_weight,
        up_weight,
        down_weight,
        fused_gate_up_weight=fused_gate_up_weight,
        expected_hidden=expected_hidden,
        expected_intermediate=expected_intermediate,
    )
    _require_swiglu_symbols(packed=use_fused)
    gemm_backend = resolve_mlp_gemm_backend(hidden_states.device, backend=backend)
    return _Glm54SwiGLUMLPFn.apply(
        hidden_states,
        gate_weight,
        up_weight,
        fused_gate_up_weight,
        down_weight,
        gemm_backend,
    )


def glm54_dense_ffn(
    hidden_states: Tensor,
    gate_weight: Tensor | None,
    up_weight: Tensor | None,
    down_weight: Tensor,
    *,
    fused_gate_up_weight: Tensor | None = None,
    backend: str | None = None,
) -> Tensor:
    """GLM-5.4 dense FFN (layers 0–2): ``H=6,144``, ``I=12,288``."""
    return glm54_mlp(
        hidden_states,
        gate_weight,
        up_weight,
        down_weight,
        fused_gate_up_weight=fused_gate_up_weight,
        backend=backend,
        expected_hidden=GLM54_HIDDEN_SIZE,
        expected_intermediate=GLM54_DENSE_INTERMEDIATE_SIZE,
    )


def glm54_shared_expert_mlp(
    hidden_states: Tensor,
    gate_weight: Tensor | None,
    up_weight: Tensor | None,
    down_weight: Tensor,
    *,
    fused_gate_up_weight: Tensor | None = None,
    backend: str | None = None,
) -> Tensor:
    """GLM-5.4 shared-expert MLP (MoE layers 3–77): ``H=6,144``, ``I=2,048``."""
    return glm54_mlp(
        hidden_states,
        gate_weight,
        up_weight,
        down_weight,
        fused_gate_up_weight=fused_gate_up_weight,
        backend=backend,
        expected_hidden=GLM54_HIDDEN_SIZE,
        expected_intermediate=GLM54_SHARED_EXPERT_INTERMEDIATE_SIZE,
    )


def glm54_mlp_reference_fp64(
    hidden_states: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    down_weight: Tensor,
) -> Tensor:
    """Independent FP64 golden for ``(SiLU(x @ W_gate^T) * (x @ W_up^T)) @ W_down^T``."""
    x = hidden_states.double()
    gate = F.linear(x, gate_weight.double())
    up = F.linear(x, up_weight.double())
    return F.linear(F.silu(gate) * up, down_weight.double())


def readback(device: torch.device | None = None, *, backend: str | None = None) -> dict[str, Any]:
    """Return active deterministic GEMM backend metadata."""
    resolved = resolve_mlp_gemm_backend(device, backend=backend)
    return {
        "contract": CONTRACT,
        "gemm_backend": resolved,
        "setting": os.getenv(BACKEND_ENV, "auto") if backend is None else backend,
        "swiglu_cuda": bool(_EXT_AVAILABLE and all(hasattr(_C, s) for s in _SWIGLU_SYMBOLS)),
        "swiglu_packed_cuda": bool(
            _EXT_AVAILABLE and all(hasattr(_C, s) for s in _PACKED_SWIGLU_SYMBOLS)
        ),
    }


class Glm54SwiGLUMLP(nn.Module):
    """Bias-free GLM-5.4 SwiGLU MLP module supporting fused or separate gate/up weights."""

    def __init__(
        self,
        hidden_size: int = GLM54_HIDDEN_SIZE,
        intermediate_size: int = GLM54_DENSE_INTERMEDIATE_SIZE,
        *,
        fused_gate_up: bool = False,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if hidden_size <= 0 or intermediate_size <= 0:
            raise ValueError(
                f"hidden_size and intermediate_size must be > 0, got "
                f"({hidden_size}, {intermediate_size})"
            )
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.fused_gate_up = bool(fused_gate_up)
        if self.fused_gate_up:
            self.gate_up_proj = nn.Linear(
                self.hidden_size, 2 * self.intermediate_size, bias=False, device=device, dtype=dtype
            )
            self.gate_proj = None
            self.up_proj = None
        else:
            self.gate_up_proj = None
            self.gate_proj = nn.Linear(
                self.hidden_size, self.intermediate_size, bias=False, device=device, dtype=dtype
            )
            self.up_proj = nn.Linear(
                self.hidden_size, self.intermediate_size, bias=False, device=device, dtype=dtype
            )
        self.down_proj = nn.Linear(
            self.intermediate_size, self.hidden_size, bias=False, device=device, dtype=dtype
        )

    def forward(self, hidden_states: Tensor, *, backend: str | None = None) -> Tensor:
        if self.fused_gate_up:
            assert self.gate_up_proj is not None
            return glm54_mlp(
                hidden_states,
                None,
                None,
                self.down_proj.weight,
                fused_gate_up_weight=self.gate_up_proj.weight,
                backend=backend,
                expected_hidden=self.hidden_size,
                expected_intermediate=self.intermediate_size,
            )
        assert self.gate_proj is not None and self.up_proj is not None
        return glm54_mlp(
            hidden_states,
            self.gate_proj.weight,
            self.up_proj.weight,
            self.down_proj.weight,
            backend=backend,
            expected_hidden=self.hidden_size,
            expected_intermediate=self.intermediate_size,
        )


__all__ = [
    "BACKEND_CHOICES",
    "BACKEND_ENV",
    "BACKWARD_IMPL",
    "CONTRACT",
    "GLM54_DENSE_INTERMEDIATE_SIZE",
    "GLM54_HIDDEN_SIZE",
    "GLM54_SHARED_EXPERT_INTERMEDIATE_SIZE",
    "Glm54SwiGLUMLP",
    "glm54_dense_ffn",
    "glm54_mlp",
    "glm54_mlp_reference_fp64",
    "glm54_shared_expert_mlp",
    "readback",
    "resolve_mlp_gemm_backend",
    "validate_glm54_mlp_inputs",
]
