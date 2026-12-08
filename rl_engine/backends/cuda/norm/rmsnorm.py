import torch

from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.ops.autograd.vjp_fp32 import (
    reduce_rows_fp32,
    reduce_rows_fp32_tile_tree,
    rmsnorm_dweight_rows_fp32,
)


def _fold_dweight_rows(rows: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Ascending-row fp32 left fold of dweight rows (from #468): independent of the batch layout."""
    return reduce_rows_fp32(rows).to(dtype)


class RMSNormCuda(torch.autograd.Function):
    """
    PyTorch autograd wrapper for CUDA RMSNorm.
    """

    @staticmethod
    def forward(ctx, x, weight, mask=None, eps=1e-6):
        """
        Forward:
          y = x * rsqrt(mean(x^2) + eps) * weight

        Input:
          x:      [T, H], fp16/bf16/fp32 CUDA tensor
          weight: [H],    fp16/bf16/fp32 CUDA tensor
          mask:   [T],    bool CUDA tensor
          eps:    float

        Output:
          y: [T, H]
        """
        assert x.is_cuda, "x must be CUDA tensor"
        assert weight.is_cuda, "weight must be CUDA tensor"
        assert x.is_contiguous(), "x must be contiguous"
        assert weight.is_contiguous(), "weight must be contiguous"
        assert x.dim() == 2, "x must be [T, H]"
        assert weight.dim() == 1, "weight must be [H]"
        assert x.shape[1] == weight.shape[0], "hidden size mismatch"
        assert _EXT_AVAILABLE and hasattr(
            _C, "rmsnorm_forward"
        ), "RMSNorm CUDA extension is unavailable. Please rebuild with rmsnorm.cu."

        if mask is None:
            mask = torch.ones((x.shape[0],), device=x.device, dtype=torch.bool)
        else:
            assert mask.is_cuda, "mask must be CUDA tensor"
            assert mask.is_contiguous(), "mask must be contiguous"
            assert mask.dtype == torch.bool, "mask must be bool"
            assert mask.dim() == 1, "mask must be [T]"
            assert mask.shape[0] == x.shape[0], "mask length mismatch"

        y, rstd = _C.rmsnorm_forward(x, weight, float(eps))

        ctx.save_for_backward(x, weight, rstd, mask)
        ctx.eps = eps

        return y

    @staticmethod
    def backward(ctx, grad_out):
        """
        Backward:
          dx = CUDA row-wise deterministic kernel
          dw = FP32 row contributions followed by an ascending-row left fold
        """
        x, weight, rstd, mask = ctx.saved_tensors
        dy = grad_out.contiguous()

        dx = _C.rmsnorm_backward_dx(dy, x, weight, rstd)

        # The shape-independent FP32 left fold preserves the C2 Batch/Chunk
        # reduction order while the CUDA reducer executes it in one launch.
        rows = rmsnorm_dweight_rows_fp32(x, dy, rstd=rstd)
        # Multiplication is part of the pre-existing mask contract, including
        # IEEE propagation for non-finite inactive contributions.
        rows = rows * mask.to(dtype=rows.dtype).unsqueeze(-1)
        dw = _fold_dweight_rows(rows, weight.dtype)
        record_backward(
            "rms_norm",
            kernel_id=(
                "rl_engine._C.rmsnorm_backward_dx"
                "+rl_engine.ops.autograd.vjp_fp32.rmsnorm_dweight_rows_fp32"
                "+rl_engine.ops.autograd.vjp_fp32.reduce_rows_fp32"
            ),
            impl="cuda_rmsnorm_dx_declared_fp32_rowfold_dw",
            family="cuda",
        )

        return dx, dw, None, None


def rmsnorm_cuda(x, weight, eps=1e-6, mask=None):
    """
    use:
        y = rmsnorm_cuda(x, weight)
        y = rmsnorm_cuda(x, weight, mask=mask)
    """
    return RMSNormCuda.apply(x, weight, mask, eps)


class RMSNormCudaOp:
    """CUDA RMSNorm wrapper compatible with the shared operator harness."""

    backward_impl = "cuda_rmsnorm_dx_declared_fp32_rowfold_dw"

    def __call__(self, x, weight, *, eps=1e-6):
        return self.forward(x, weight, eps=eps)

    def forward(self, x, weight, *, eps=1e-6):
        hidden = x.shape[-1]
        x_2d = x.contiguous().view(-1, hidden)
        y_2d = rmsnorm_cuda(x_2d, weight.contiguous(), eps=eps)
        return y_2d.view_as(x)

    def parameter_vjp_contributions_fp32(self, *, x, weight, grad_output, eps=1e-6):
        del weight
        x32 = x.float()
        rstd = torch.rsqrt(x32.square().mean(dim=-1) + float(eps))
        rows = grad_output.float() * x32 * rstd.unsqueeze(-1)
        return {"weight": rows}


# --------------------------------------------------------------------------- #
# Gated RMSNorm (Qwen3-Next GDN block)
# --------------------------------------------------------------------------- #


def _require_cuda_symbols(what: str, *names: str) -> None:
    """Raise when the compiled kernels backing ``what`` are missing.

    The registry treats a backend whose construction raises as unavailable and
    falls through, so calling this from ``__init__`` is what lets a CUDA-first
    priority list degrade to the PyTorch reference on a build without the
    extension. Mirrors ``_require_cuda_activation`` in the activation ops.
    """
    if not _EXT_AVAILABLE or _C is None:
        raise RuntimeError(f"{what} requires the compiled rl_engine._C extension.")
    missing = [name for name in names if not hasattr(_C, name)]
    if missing:
        raise RuntimeError(
            f"{what} symbols ({', '.join(missing)}) are not compiled into _C. "
            "Rebuild the extension with csrc/cuda/norm/rmsnorm.cu."
        )


#: Gate activations understood by the CUDA kernel, in binding order. ``swish`` is
#: an alias for ``silu``, as in vLLM's GDN block, which maps ``output_gate_type``
#: "swish" to "silu" before constructing ``RMSNormGated``.
_GATE_ACTIVATIONS = {"silu": 0, "swish": 0, "sigmoid": 1}


def _check_gate_activation(activation: str) -> int:
    if activation not in _GATE_ACTIVATIONS:
        raise ValueError(
            f"activation must be one of {sorted(_GATE_ACTIVATIONS)}, got {activation!r}"
        )
    return _GATE_ACTIVATIONS[activation]


def _require_cuda_gated() -> None:
    """Guard shared by the gated op's constructor and its autograd forward: both gated
    symbols must be compiled into ``_C`` (they exist only in builds that carry the gated
    kernels, so no separate API version check is needed here)."""
    _require_cuda_symbols(
        "Gated CUDA RMSNorm", "rmsnorm_gated_forward", "rmsnorm_gated_backward_dx"
    )


def _gate_activation_fp32(gate: torch.Tensor, activation: int) -> torch.Tensor:
    """act(gate) in fp32, matching the kernel's ``gate_activation``."""
    gate32 = gate.float()
    return torch.nn.functional.silu(gate32) if activation == 0 else torch.sigmoid(gate32)


def _gate_activation_grad_fp32(gate: torch.Tensor, activation: int) -> torch.Tensor:
    """d act(gate) / d gate in fp32: sigma * (1 + z * (1 - sigma)) for silu, sigma * (1 - sigma)
    for sigmoid, with sigma = sigmoid(z)."""
    gate32 = gate.float()
    sigma = torch.sigmoid(gate32)
    if activation == 0:
        return sigma * (1.0 + gate32 * (1.0 - sigma))
    return sigma * (1.0 - sigma)


class RMSNormGatedCuda(torch.autograd.Function):
    """Autograd wrapper for the gated CUDA RMSNorm.

    Forward is the fused kernel. Backward is assembled from deterministic
    pieces: ``dx`` from a row-local CUDA kernel, ``dweight`` from fp32 row
    contributions reduced by the ascending-row left fold (``dweight_tile_rows=0``,
    #468) or by the fixed-shape tile tree (``dweight_tile_rows > 0``: ascending fold
    inside each tile, pairwise tree over the tiles), and ``dgate`` purely
    elementwise in fp32 (no reduction, so batch invariance is trivial).
    """

    @staticmethod
    def forward(
        ctx, x, weight, gate, eps=1e-6, weight_offset=0.0, activation=0, dweight_tile_rows=0
    ):
        """
        Forward:
          y = x * rsqrt(mean(x^2) + eps) * (weight_offset + weight) * act(gate)

        Input:
          x, gate: [T, H], fp16/bf16/fp32 CUDA tensors of matching dtype
          weight:  [H]
          activation: 0 = silu/swish, 1 = sigmoid
        """
        _require_cuda_gated()
        assert x.is_cuda and weight.is_cuda and gate.is_cuda, "inputs must be CUDA tensors"
        assert x.is_contiguous() and weight.is_contiguous() and gate.is_contiguous()
        assert x.dim() == 2, "x must be [T, H]"
        assert weight.dim() == 1, "weight must be [H]"
        assert gate.shape == x.shape, "gate must match x"
        y, rstd = _C.rmsnorm_gated_forward(
            x, weight, gate, float(eps), float(weight_offset), int(activation)
        )

        ctx.save_for_backward(x, weight, gate, rstd)
        ctx.eps = eps
        ctx.weight_offset = float(weight_offset)
        ctx.activation = int(activation)
        ctx.dweight_tile_rows = int(dweight_tile_rows)

        return y

    @staticmethod
    def backward(ctx, grad_out):
        x, weight, gate, rstd = ctx.saved_tensors
        dy = grad_out.contiguous()
        act = ctx.activation

        dx = _C.rmsnorm_gated_backward_dx(dy, x, weight, gate, rstd, ctx.weight_offset, act)

        # dweight: the gate is a per-element constant here, so the ungated row
        # contributions apply once dy carries act(gate).
        gate_act = _gate_activation_fp32(gate, act)
        rows = rmsnorm_dweight_rows_fp32(x, dy.float() * gate_act, rstd=rstd.reshape(x.shape[:-1]))
        if ctx.dweight_tile_rows > 0:
            dw = reduce_rows_fp32_tile_tree(rows, ctx.dweight_tile_rows).to(weight.dtype)
            fold_kernel = "rl_engine.ops.autograd.vjp_fp32.reduce_rows_fp32_tile_tree"
            impl = "cuda_rmsnorm_gated_dx_declared_fp32_tiletree_dw"
        else:
            dw = _fold_dweight_rows(rows, weight.dtype)
            fold_kernel = "rl_engine.ops.autograd.vjp_fp32.reduce_rows_fp32"
            impl = "cuda_rmsnorm_gated_dx_declared_fp32_rowfold_dw"

        # dgate: row-local and reduction-free.
        normed = x.float() * rstd.reshape(x.shape[:-1]).unsqueeze(-1)
        # Same guard as the kernels: an unconditional `+ 0.0` turns -0.0 weights into +0.0.
        scale = weight.float()
        if ctx.weight_offset != 0.0:
            scale = scale + ctx.weight_offset
        dgate = (dy.float() * normed * scale * _gate_activation_grad_fp32(gate, act)).to(gate.dtype)

        record_backward(
            "rms_norm_gated",
            kernel_id=(
                "rl_engine._C.rmsnorm_gated_backward_dx"
                "+rl_engine.ops.autograd.vjp_fp32.rmsnorm_dweight_rows_fp32"
                f"+{fold_kernel}"
            ),
            impl=impl,
            family="cuda",
        )

        return dx, dw, dgate, None, None, None, None


def rmsnorm_gated_cuda(
    x, weight, gate, eps=1e-6, weight_offset=0.0, activation="silu", dweight_tile_rows=0
):
    """
    use:
        y = rmsnorm_gated_cuda(x, weight, gate)
        y = rmsnorm_gated_cuda(x, weight, gate, activation="sigmoid")
        y = rmsnorm_gated_cuda(x, weight, gate, activation="sigmoid", dweight_tile_rows=256)

    ``dweight_tile_rows=0`` keeps #468's ascending-row left fold for dweight; a positive value
    reduces dweight with the fixed-shape tile tree (different bits, same contract otherwise).
    """
    act = _check_gate_activation(activation)
    if int(dweight_tile_rows) < 0:
        raise ValueError(f"dweight_tile_rows must be >= 0, got {dweight_tile_rows}")
    return RMSNormGatedCuda.apply(x, weight, gate, eps, weight_offset, act, int(dweight_tile_rows))


class Qwen3NextRMSNormGatedCudaOp:
    """CUDA gated RMSNorm for the Qwen3-Next GDN block.

    Deliberately not a subclass of :class:`RMSNormCudaOp`: it takes an extra
    required tensor, so it cannot stand in for one.

    ``out = x * rstd * weight * silu(gate)``, every multiply in fp32 with a
    single cast at the store. The weight is plain, not zero-centred, matching
    vLLM's ``RMSNormGated`` with ``norm_before_gate=True`` and ``group_size=None``
    -- which is how the GDN block constructs it. The op has no ``norm_before_gate``
    or ``group_size`` parameter, so other configurations are not implemented.

    ``activation`` is fixed at construction; the registry constructs the
    released config's ``"silu"``.
    """

    backward_impl = "cuda_rmsnorm_gated_dx_declared_fp32_rowfold_dw"

    #: The gated weight is plain; kept as an attribute so the surface matches
    #: the ungated op and a zero-centred variant stays one subclass away.
    weight_offset = 0.0

    def __init__(self, activation: str = "silu") -> None:
        _check_gate_activation(activation)
        self.activation = activation
        _require_cuda_gated()

    def __call__(self, x, weight, gate, *, eps=1e-6):
        return self.forward(x, weight, gate, eps=eps)

    def forward(self, x, weight, gate, *, eps=1e-6):
        if gate.shape != x.shape:
            raise ValueError(f"gate must match x, got {tuple(gate.shape)} vs {tuple(x.shape)}")
        hidden = x.shape[-1]
        x_2d = x.contiguous().view(-1, hidden)
        gate_2d = gate.contiguous().view(-1, hidden)
        y_2d = rmsnorm_gated_cuda(
            x_2d,
            weight.contiguous(),
            gate_2d,
            eps=eps,
            weight_offset=self.weight_offset,
            activation=self.activation,
        )
        return y_2d.view_as(x)

    def parameter_vjp_contributions_fp32(self, *, x, weight, gate, grad_output, eps=1e-6):
        if gate.shape != x.shape:
            raise ValueError(f"gate must match x, got {tuple(gate.shape)} vs {tuple(x.shape)}")
        hidden = x.shape[-1]
        act = _GATE_ACTIVATIONS[self.activation]
        # Kernel `rstd` on purpose, as in RMSNormCudaOp.parameter_vjp_contributions_fp32;
        # the constructor has already run `_require_cuda_gated`.
        _, rstd = _C.rmsnorm_gated_forward(
            x.contiguous().reshape(-1, hidden),
            weight.contiguous(),
            gate.contiguous().reshape(-1, hidden),
            float(eps),
            float(self.weight_offset),
            act,
        )
        rows = rmsnorm_dweight_rows_fp32(
            x,
            grad_output.float() * _gate_activation_fp32(gate, act),
            rstd=rstd.reshape(x.shape[:-1]),
        )
        return {"weight": rows}
