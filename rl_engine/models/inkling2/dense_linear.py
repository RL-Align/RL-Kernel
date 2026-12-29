# SPDX-License-Identifier: Apache-2.0
"""Row-independent tensor-core dense linear for the strict Inkling 2 model (INK-56).

:func:`fast_linear` is ``x @ weight.T`` with BF16 tensor-core MMA and FP32
accumulation, cast once to ``out_dtype`` (BF16 or FP32).  It has the same
contract as the strict model's ``det_linear`` (the FP32 FFMA ``det_gemm``
tile), only faster.  The two do not give the same bits: the MMA accumulates
K in a different order from the FFMA tile.

Row independence: one pinned tile per architecture and dtype, no split-K, no
autotune, nothing chosen from the row count (``rl_engine.backends.shared.triton.
moe.inkling2_moe``, dense mode).  Backward: ``dX = dY @ W`` is row independent
(an FP32 ``dY`` is split into hi/mid/lo BF16 pieces, as in TorchTitan's
``HiMidLoLinear``); ``dW = dY^T @ X`` reduces rows in fixed chunks summed in
chunk order, with no atomics.  Graph capturable (no host synchronisation).

Reuse: on SM100, BF16-output forward GEMMs of more than ``SMALL_ROWS`` rows and
input-gradient GEMMs run on ``torch._grouped_mm`` with one group, which gives
the Triton kernel's bits.  On SM90 they stay on the Triton kernel, which is
faster there (same bits).  A smaller batch (decode) runs the Triton kernel with
small tiles: on SM100 the tile shape does not change bits, and the large tiles
leave most of the GPU idle there.
The Triton kernel also stays for FP32 outputs (no FP32 output in
``torch._grouped_mm``) and for the weight gradient (its chunk fold is part of
the strict gradient contract).

:func:`fast_gemm_fp32` is the same arithmetic behind the strict model's GEMM
backend registry (``strict.ops.register_gemm_backend("fast", fast_gemm_fp32,
FAST_GEMM_KERNEL_ID)``, selected with ``RL_KERNEL_INKLING2_GEMM_BACKEND=fast``).
Switching changes the model's bits, so both bindings must be validated again
after a switch.
"""

from __future__ import annotations

import torch

from rl_engine.backends.shared.triton.moe import inkling2_moe as _k

# The Triton kernel's id, then the library that runs the BF16-output forward
# and input gradient on SM100 (``torch._grouped_mm``, one group).  On SM90, the
# weight gradient and every FP32 output stay on the Triton kernel.  The bits
# are the same on either path, so one id covers both architectures.
FAST_LINEAR_KERNEL_ID = (
    "rl_engine.triton.inkling2_rowwise_tc_gemm"
    "[bf16-mma,fp32-acc,bm128-bk64,no-split-k;dw=row-chunks-in-order;cast-in-epilogue]"
    "+bf16-fwd-dx[sm100]=torch._grouped_mm[cutlass,no-split-k]"
    "+fwd-rows<=512[sm100]=bm64-bk128"
    "+fwd-rows<=16[sm100,n>1024]=bm16-bk256"
)
FAST_GEMM_KERNEL_ID = (
    "rl_engine.triton.inkling2_rowwise_tc_gemm"
    "[bf16-mma,fp32-acc,bm128-bk64,no-split-k;dw=row-chunks-in-order]"
)


# On SM100, BF16-output forward and input-gradient GEMMs reuse
# ``torch._grouped_mm`` with one group (CUTLASS grouped GEMM: no split-K, K
# accumulated in order, so batch invariant and bitwise equal to the Triton
# kernel at these shapes).  On SM90 (H100) the Triton kernel is faster: the
# reuse path took 4-34% more GPU time for dense forward + backward at 4k and
# 16k rows (wq/wo +31-34% at 16k), so SM90 keeps the Triton kernel.  It gives
# the same bits, and ``test_bf16_grouped_mm_reuse_matches_triton_kernel``
# checks that on both architectures.  ``torch._grouped_mm`` has no FP32
# output, so FP32 outputs and FP32 gradients use the Triton kernel.  The weight
# gradient always uses the Triton kernel: it sums rows in >= 1024-row chunks in
# chunk order, and that fold is part of the strict v2/v3 gradient contract
# (``torch._grouped_mm`` reduces in one pass, other bits once M > 1024).


# ``offs`` of a one-group ``_grouped_mm`` is the row count.  Filling it cost one
# launch per GEMM; a view of a table ``0, 1, 2, ...`` costs none.  The table is
# built once per device and never inside a graph capture (its fill would then be
# recorded in that graph instead of being run).
_GROUP_TABLE_ROWS = 1 << 18
_GROUP_TABLES: dict[torch.device, torch.Tensor] = {}


def _one_group(m: int, device: torch.device) -> torch.Tensor:
    table = _GROUP_TABLES.get(device)
    if table is None and not torch.cuda.is_current_stream_capturing():
        table = _GROUP_TABLES[device] = torch.arange(
            _GROUP_TABLE_ROWS, dtype=torch.int32, device=device
        )
    if table is None or m >= _GROUP_TABLE_ROWS:
        return torch.full((1,), m, dtype=torch.int32, device=device)
    return table[m : m + 1]


# Forward GEMMs of a decode-sized batch.  Measured on B200 (64 rows, 128 to 6552 outputs):
# 6-8 us instead of 10-21 us, every tested tile bitwise equal to the pinned one.
# At most 16 rows and more than 1024 outputs: 7 us with 16-row tiles instead of 10-13 us.
SMALL_ROWS = 512
_TINY_ROWS = 16
_SMALL_MAX_N = 8192  # wider outputs (the LM head) already have enough tiles


def _small_tile(x: torch.Tensor, weight: torch.Tensor) -> _k.GemmTile | None:
    """The decode tile of ``x @ weight.T``, or None to keep the regular path."""
    n, k = weight.shape
    if (
        not 0 < x.shape[0] <= SMALL_ROWS
        or n > _SMALL_MAX_N
        or k % 128
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or not _k._is_sm100(x.device)
    ):
        return None
    if x.shape[0] <= _TINY_ROWS and n > 1024 and k % 256 == 0:
        return _k.GemmTile(rows=16, cols=32 if n <= 4096 else 64, k=256, stages=4)
    return _k.GemmTile(rows=64, cols=32 if n <= 256 else 64, k=128, stages=4)


def _grouped_mm_supports(a: torch.Tensor, b: torch.Tensor, out_dtype: torch.dtype) -> bool:
    return (
        out_dtype == torch.bfloat16
        and a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and a.shape[-1] % 8 == 0  # CUTLASS needs 16-byte aligned leading dims
        and b.shape[0] % 8 == 0
        and b.shape[1] % 8 == 0
        and a.shape[0] > 0
    )


def _use_grouped_mm(a: torch.Tensor, b: torch.Tensor, out_dtype: torch.dtype) -> bool:
    # SM100 only: on SM90 the Triton kernel is faster (see the comment above).
    return _grouped_mm_supports(a, b, out_dtype) and _k._is_sm100(a.device)


def _grouped_mm_forward(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch._grouped_mm(
        x.contiguous(), weight.t().unsqueeze(0), offs=_one_group(x.shape[0], x.device)
    )


def _grouped_mm_input_grad(grad: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch._grouped_mm(
        grad.contiguous(),
        weight.contiguous().unsqueeze(0),
        offs=_one_group(grad.shape[0], grad.device),
    )


def _tma_ready(t: torch.Tensor) -> torch.Tensor:
    """A 2-D view TMA can read: unit last stride and 16-byte aligned rows.

    A misaligned width (for example the 200058-wide FP32 LM-head gradient) is
    copied into a buffer with an aligned row stride and returned as a view of
    the true width; the descriptor zero-fills past it, so nothing is padded
    into a reduction or an output.
    """
    if _k._tma_rows(t):
        return t
    t = t.contiguous()
    if _k._tma_rows(t):
        return t
    per16 = 16 // t.element_size()
    buffer = torch.empty(
        (t.shape[0], -(-t.shape[1] // per16) * per16), device=t.device, dtype=t.dtype
    )
    view = buffer[:, : t.shape[1]]
    view.copy_(t)
    return view


def _forward(x: torch.Tensor, weight: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    tile = _small_tile(x, weight)
    if tile is not None:
        return _k.grouped_gemm(
            _tma_ready(x),
            weight.unsqueeze(0),
            None,
            x.shape[0],
            out_dtype=out_dtype,
            tile=tile,
            _trusted=True,
        )
    if _use_grouped_mm(x, weight, out_dtype):
        return _grouped_mm_forward(x, weight)
    return _triton_forward(x, weight, out_dtype)


def _triton_forward(x: torch.Tensor, weight: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    w = _tma_ready(weight)
    if not w.is_contiguous():  # 3-D weight descriptor: pad K in both operands
        k_pad = w.stride(0)
        w = torch.nn.functional.pad(weight, (0, k_pad - weight.shape[1])).contiguous()
        x = torch.nn.functional.pad(x, (0, k_pad - x.shape[1]))
    return _k.grouped_gemm(
        _tma_ready(x), w.unsqueeze(0), None, x.shape[0], out_dtype=out_dtype, _trusted=True
    )


def _input_grad(grad: torch.Tensor, weight: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if _use_grouped_mm(grad, weight, dtype):
        return _grouped_mm_input_grad(grad, weight)
    return _triton_input_grad(grad, weight, dtype)


def _triton_input_grad(
    grad: torch.Tensor, weight: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    # dX[t, k] = sum_n dY[t, n] W[n, k]; the weight is read as [1, N(reduce), K]
    # (rows past N are zero filled per expert by the 3-D descriptor).
    w = weight.contiguous()
    if not _k._tma_rows(w):  # K not 16-byte aligned: pad it, slice the result
        w = torch.nn.functional.pad(w, (0, (-w.shape[1]) % (16 // w.element_size())))
        dx = _k.grouped_gemm(
            _tma_ready(grad),
            w.unsqueeze(0),
            None,
            grad.shape[0],
            weight_layout="kn",
            out_dtype=dtype,
        )
        return dx[:, : weight.shape[1]].contiguous()
    return _k.grouped_gemm(
        _tma_ready(grad), w.unsqueeze(0), None, grad.shape[0], weight_layout="kn", out_dtype=dtype
    )


def _weight_grad(grad: torch.Tensor, x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return _k.grouped_wgrad(_tma_ready(grad), _tma_ready(x), None, out_dtype=dtype)[0]


class _FastLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, out_dtype):
        ctx.save_for_backward(x, weight)
        return _forward(x, weight, out_dtype)

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        grad = grad.contiguous()
        if grad.dtype not in (torch.float32, x.dtype):
            grad = grad.float()
        dx = dw = None
        if ctx.needs_input_grad[0]:
            dx = _input_grad(grad, weight, x.dtype)
        if ctx.needs_input_grad[1]:
            dw = _weight_grad(grad, x, weight.dtype)
        return dx, dw, None


def fast_linear(
    x: torch.Tensor, weight: torch.Tensor, out_dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """Row-independent ``x @ weight.T`` on tensor cores, FP32 accumulation, one cast.

    ``x`` is ``[..., K]`` BF16, ``weight`` ``[N, K]`` BF16; returns ``[..., N]``
    in ``out_dtype`` (BF16 or FP32).  Same contract as the strict model's
    ``det_linear``; not the same bits.
    """
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise TypeError("fast_linear expects BF16 input and weight")
    if out_dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("fast_linear supports BF16 or FP32 output")
    if weight.ndim != 2 or x.shape[-1] != weight.shape[1]:
        raise ValueError(f"linear shape mismatch {tuple(x.shape)} x {tuple(weight.shape)}^T")
    if not x.is_cuda or x.device != weight.device:
        raise RuntimeError("fast_linear requires operands on one CUDA device")
    if weight.shape[0] == 0:
        raise ValueError("fast_linear needs at least one output feature")
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        out = _FastLinearFunction.apply(x2, weight, out_dtype)
    else:  # inference: skip the autograd wrapper (same kernels, same bits)
        out = _forward(x2, weight, out_dtype)
    return out.reshape(*lead, weight.shape[0])


def _transposed_contiguous(t: torch.Tensor) -> bool:
    return t.ndim == 2 and t.stride(0) == 1 and t.t().is_contiguous()


def fast_gemm_fp32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a @ b`` in FP32 for the strict model's GEMM backend registry.

    ``a`` is ``[M, K]`` (BF16, or FP32 for an FP32 output gradient), ``b`` is
    ``[K, N]`` BF16; any strides.  The three ``det_linear`` call patterns map to:

    * ``x @ weight.t()`` (``b`` transposed-contiguous): forward GEMM, each row of
      ``a`` independent of the others;
    * ``grad @ weight`` (``b`` row-major): input gradient, row independent;
    * ``grad.t() @ x`` (``a`` transposed-contiguous): weight gradient, rows of
      ``grad``/``x`` reduced in fixed chunks summed in order (no atomics).  Its
      value depends on the reduction length; use this pattern only for dW.
    """
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"GEMM shape mismatch {tuple(a.shape)} @ {tuple(b.shape)}")
    if b.dtype != torch.bfloat16 or a.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("fast_gemm_fp32 expects BF16 b and BF16 or FP32 a")
    if not a.is_cuda or a.device != b.device:
        raise RuntimeError("fast_gemm_fp32 requires operands on one CUDA device")
    if a.shape[0] == 0 or b.shape[1] == 0:
        return torch.zeros((a.shape[0], b.shape[1]), device=a.device, dtype=torch.float32)
    if _transposed_contiguous(a) and a.shape[1] > 0:
        # weight gradient: (dY^T) @ X with dY [T, N] = a.t(), X [T, K] = b
        return _weight_grad(a.t(), b, torch.float32)
    if b.shape[0] == 0:
        return torch.zeros((a.shape[0], b.shape[1]), device=a.device, dtype=torch.float32)
    if a.dtype == torch.bfloat16 and _transposed_contiguous(b):
        return _forward(a, b.t(), torch.float32)
    # input gradient (or any other row-major right operand): W read as [K_red, N]
    return _input_grad(a, b, torch.float32)


class _FastLinearConcatFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, out_dtype, *weights):
        w_cat = torch.cat(weights, dim=0)
        ctx.save_for_backward(x, w_cat)
        ctx.sizes = [w.shape[0] for w in weights]
        out = _forward(x, w_cat, out_dtype)
        return tuple(out.split(ctx.sizes, dim=1))

    @staticmethod
    def backward(ctx, *grads):
        x, w_cat = ctx.saved_tensors
        grad = torch.cat(
            [
                g if g is not None else x.new_zeros((x.shape[0], n), dtype=torch.float32)
                for g, n in zip(grads, ctx.sizes, strict=True)
            ],
            dim=1,
        )
        if grad.dtype not in (torch.float32, x.dtype):
            grad = grad.float()
        dx = _input_grad(grad, w_cat, x.dtype) if ctx.needs_input_grad[0] else None
        d_weights: tuple = (None,) * len(ctx.sizes)
        if any(ctx.needs_input_grad[2:]):
            d_weights = tuple(_weight_grad(grad, x, w_cat.dtype).split(ctx.sizes, dim=0))
        return (dx, None, *d_weights)


def fast_linear_concat(
    x: torch.Tensor, weights: list[torch.Tensor], out_dtype: torch.dtype = torch.bfloat16
) -> tuple[torch.Tensor, ...]:
    """Several linears that share ``x`` as one GEMM: ``x @ cat(weights).T`` split by output.

    Each output column is computed exactly as by :func:`fast_linear` on its own
    weight (same tile arithmetic, columns are independent), so the forward bits
    equal separate calls.  The backward reduces ``dX`` over all outputs in one
    GEMM, so ``dX`` differs from summing separate ``dX`` (still deterministic
    and row independent).  The outputs are column views of one buffer.  The
    weights are concatenated on every call (no cache: sharded training reuses
    buffers); a caller with static weights can concatenate once and call
    :func:`fast_linear`.
    """
    if not weights:
        raise ValueError("fast_linear_concat needs at least one weight")
    for w in weights:
        if w.dtype != torch.bfloat16 or w.ndim != 2 or w.shape[1] != x.shape[-1]:
            raise ValueError("weights must be BF16 [N_i, K] with the input's K")
    if x.dtype != torch.bfloat16:
        raise TypeError("fast_linear_concat expects a BF16 input")
    lead = x.shape[:-1]
    outs = _FastLinearConcatFunction.apply(x.reshape(-1, x.shape[-1]), out_dtype, *weights)
    return tuple(o.reshape(*lead, o.shape[-1]) for o in outs)


class FastLinearOps:
    """The three ``det_linear`` products with the cast done in the kernel epilogue.

    For the strict model's GEMM registry (``register_gemm_backend(..., linear=
    FAST_LINEAR_OPS)``): ``forward(x, w, out_dtype)``, ``input_grad(grad, w,
    dtype)`` and ``weight_grad(grad, x, dtype)`` return the result already in the
    requested dtype.  Each is one FP32 accumulation rounded once, the same values
    as ``fast_gemm_fp32(...).to(dtype)`` (bitwise on SM100, where the tile shape
    does not change bits), without the FP32 round trip through memory.
    """

    kernel_id = FAST_LINEAR_KERNEL_ID

    @staticmethod
    def forward(x: torch.Tensor, weight: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        lead = x.shape[:-1]
        out = _forward(x.reshape(-1, x.shape[-1]), weight, out_dtype)
        return out.reshape(*lead, weight.shape[0])

    @staticmethod
    def input_grad(grad: torch.Tensor, weight: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        lead = grad.shape[:-1]
        g = grad.reshape(-1, grad.shape[-1])
        if g.dtype not in (torch.float32, weight.dtype):
            g = g.float()
        return _input_grad(g, weight, dtype).reshape(*lead, weight.shape[1])

    @staticmethod
    def weight_grad(grad: torch.Tensor, x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        g = grad.reshape(-1, grad.shape[-1])
        if g.dtype not in (torch.float32, x.dtype):
            g = g.float()
        return _weight_grad(g, x.reshape(-1, x.shape[-1]), dtype)


FAST_LINEAR_OPS = FastLinearOps()
