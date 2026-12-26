# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Shared softcap + selected logprob with a fixed FP32 reduction order.

Both forward schedules use the same row maximum, ordered tile sums and
ascending fold of tile totals. Backward reuses the maximum and shifted
log-sum without saving a full score or probability matrix.
"""

import math
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from rl_engine.backends.shared.triton.reduction import ordered
from rl_engine.contracts.operators.softcapped_selected_logprob import (
    REDUCTION_CONFIG,
    SUPPORTED_DTYPES,
    TRITON_SUPPORTED_DEVICES,
)


def _use_parallel(n_rows: int, vocab_size: int) -> bool:
    """Split wide rows across programs when there are few enough rows to benefit."""
    tile_size = REDUCTION_CONFIG.tile_size
    n_tiles = (vocab_size + tile_size - 1) // tile_size
    return 1 <= n_rows <= 4096 and n_tiles >= 32


def _validate_softcap(softcap: float, vocab_size: int) -> None:
    """Check the scalar and the FP32 exp/sum range for a positive vocabulary width.

    Rely on type annotations. Require a finite positive FP32-normal cap,
    exp(-softcap) >= 2 * float32.tiny and V * exp(softcap) <= float32.max / 2.
    These bounds retain the accepted domain of the original unshifted exp/sum
    implementation. The current kernels shift by the row maximum; relaxing the
    input domain requires separate numerical qualification.
    """
    limits = torch.finfo(torch.float32)
    if not math.isfinite(softcap) or softcap < limits.tiny:
        raise ValueError("softcap must be finite, positive and at least float32.tiny.")
    max_softcap = min(
        -math.log(2.0 * limits.tiny), math.log(limits.max / 2.0) - math.log(vocab_size)
    )
    if softcap > max_softcap:
        raise ValueError(
            f"softcap={softcap} with V={vocab_size} exceeds the FP32 exp/sum range "
            f"(maximum {max_softcap:.6g})."
        )


def _validate_inputs(logits: torch.Tensor, token_ids: torch.Tensor, softcap: float) -> None:
    """Validate tensors and the FP32 row-sum bound for their vocabulary width."""
    if logits.device.type not in TRITON_SUPPORTED_DEVICES:
        raise RuntimeError(
            "The Triton core requires a GPU tensor; "
            f"supported device types are {TRITON_SUPPORTED_DEVICES}, got '{logits.device.type}'."
        )
    if logits.ndim != 2 or logits.shape[1] == 0:
        raise ValueError("logits must have shape [M, V] with V > 0.")
    _validate_softcap(softcap, logits.shape[1])
    if logits.dtype not in SUPPORTED_DTYPES:
        raise TypeError(f"logits must have dtype {SUPPORTED_DTYPES}, got {logits.dtype}.")
    if token_ids.shape != logits.shape[:1]:
        raise ValueError("token_ids must have shape [M], matching the logits rows.")
    if token_ids.dtype != torch.int64 or token_ids.device != logits.device:
        raise TypeError("token_ids must have dtype int64 and be on the logits device.")


def _math_launch_options(device: torch.device) -> dict[str, bool]:
    """Return Triton compiler options that preserve the FP32 arithmetic contract.

    Launchers pass this dictionary as ``**options`` to ``kernel[grid](...)``.
    These are compiler settings, not tensor arguments passed into the kernel.

    ``enable_fp_fusion=False`` is shared by the backends: keep multiplication
    and addition separately rounded instead of automatically fusing them into
    an FMA with one rounding step. This fixes rounding points, not the sum tree.

    FTZ (flush-to-zero) is independent of FMA and has a different option name
    in each backend. NVIDIA CUDA uses ``enable_reflect_ftz=False`` to preserve
    subnormal values in libdevice; AMD ROCm uses ``allow_flush_denorm=False``
    to disallow flushing subnormals. The backend-specific keys are not
    interchangeable. Tiny nonzero exp results matter because a large finite
    upstream gradient can make their contribution significant.

    PyTorch uses ``device.type == "cuda"`` for both NVIDIA and AMD GPU tensors,
    including ROCm tensors. Within that branch, ``torch.version.hip`` identifies
    a ROCm build of PyTorch; no separate ``"hip"`` device branch is needed.
    Other backends receive only the common fusion flag; this helper sets no FTZ
    policy for them.
    """
    options = {"enable_fp_fusion": False}
    if device.type == "cuda":
        if torch.version.hip is None:
            from triton.backends.nvidia.compiler import CUDAOptions

            # Fail explicitly if this Triton version cannot request the FTZ policy.
            if not hasattr(CUDAOptions, "enable_reflect_ftz"):
                raise RuntimeError(
                    "Preserving tiny softcapped probabilities requires a Triton CUDA backend "
                    "with enable_reflect_ftz support (verified with Triton 3.7.1). "
                    "Upgrade Triton before using this operator."
                )
            options["enable_reflect_ftz"] = False
        else:
            # AMD GPU through PyTorch's CUDA-compatible device namespace.
            options["allow_flush_denorm"] = False
    return options


# Shared forward arithmetic, followed by ROW, parallel and backward kernels.


@triton.jit
def _softcapped_exp_tile_sum(
    logits_row_ptr,
    vocab_size: tl.constexpr,
    tile,
    row_max,
    BLOCK_V: tl.constexpr,
    SOFTCAP: tl.constexpr,
):
    """Compute one shifted-exponential tile and hand its values to the reducer.

    Both forward schedules call this operator-local helper. It owns loading,
    FP32 softcap/exp and tail masking; the shared utility only reduces the
    resulting values. The tile stays inside the enclosing kernel.
    """
    offsets = tl.cast(tile, tl.int64) * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = offsets < vocab_size
    logits = tl.load(logits_row_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    scaled = tl.div_rn(logits, SOFTCAP)
    softcapped = SOFTCAP * libdevice.tanh(scaled)
    exponentials = libdevice.exp(softcapped - row_max)
    exponentials = tl.where(mask, exponentials, 0.0)
    return ordered.sum(exponentials, axis=-1)


@triton.jit
def _store_softcapped_selected_logprob(
    logits_row_ptr,
    token_id_ptr,
    selected_logprob_ptr,
    log_sum_exp_shifted_ptr,
    row_max,
    sum_exp,
    vocab_size: tl.constexpr,
    SOFTCAP: tl.constexpr,
):
    """Finish one row and save its selected logprob and shifted log-sum.

    Pointers already address this row's logits, token ID and scalar outputs.
    Both forward schedules use the same FP32 arithmetic and cast points here.
    row_max is saved separately by the caller or its preceding maximum kernel.
    Invalid token IDs produce NaN without reading outside the logits row.
    """
    log_sum_exp_shifted = libdevice.log(sum_exp)
    token_id = tl.load(token_id_ptr).to(tl.int64)
    selected_logit = tl.load(
        logits_row_ptr + token_id,
        mask=(token_id >= 0) & (token_id < vocab_size),
        other=float("nan"),
    ).to(tl.float32)
    selected_softcapped = SOFTCAP * libdevice.tanh(tl.div_rn(selected_logit, SOFTCAP))
    # Subtract the maximum first; do not round row_max + log_sum_exp_shifted.
    selected_logprob = (selected_softcapped - row_max) - log_sum_exp_shifted
    tl.store(selected_logprob_ptr, selected_logprob)
    tl.store(log_sum_exp_shifted_ptr, log_sum_exp_shifted)


@triton.jit
def _softcapped_selected_logprob_fwd_kernel(
    logits_ptr,
    token_ids_ptr,
    selected_logprob_ptr,
    row_max_ptr,
    log_sum_exp_shifted_ptr,
    vocab_size: tl.constexpr,
    BLOCK_V: tl.constexpr,
    SOFTCAP: tl.constexpr,
):
    """Scan raw logits for the maximum, then compute the ordered shifted-exp sum.

    Positive softcap is monotone: apply it once to the maximum logit instead
    of applying division/tanh to every element during the first scan. The saved
    row_max still contains a softcapped score, as required by backward.
    """
    # One program handles one row; widen before multiplying the row offset.
    row = tl.program_id(0).to(tl.int64)
    row_start = row * vocab_size
    cols = tl.arange(0, BLOCK_V)

    # 1. Find the maximum raw logit; padding must not replace a negative maximum.
    max_logit = tl.full((), float("-inf"), tl.float32)
    for start in tl.range(0, vocab_size, BLOCK_V):
        vocab_offsets = start + cols
        mask = vocab_offsets < vocab_size
        logits = tl.load(logits_ptr + row_start + vocab_offsets, mask=mask, other=0.0).to(tl.float32)  # noqa: E501 # fmt: skip
        tile_max = tl.max(tl.where(mask, logits, float("-inf")), axis=0)
        max_logit = tl.maximum(max_logit, tile_max)
    # Use the same FP32 softcap arithmetic as the scores in the second scan.
    row_max = SOFTCAP * libdevice.tanh(tl.div_rn(max_logit, SOFTCAP))
    # Give tied +0/-0 maxima the same representation in every execution schedule.
    row_max = tl.where(row_max == 0.0, 0.0, row_max)

    # 2. Compute each tile locally and fold its sum in ascending tile order.
    n_tiles: tl.constexpr = (vocab_size + BLOCK_V - 1) // BLOCK_V
    sum_exp = tl.full((), 0.0, tl.float32)
    for tile in tl.range(0, n_tiles):
        tile_sum_exp = _softcapped_exp_tile_sum(
            logits_ptr + row_start,
            vocab_size,
            tile,
            row_max,
            BLOCK_V=BLOCK_V,
            SOFTCAP=SOFTCAP,
        )
        sum_exp = sum_exp + tile_sum_exp

    # 3. Finish the selected logprob and save the statistics needed by backward.
    _store_softcapped_selected_logprob(
        logits_row_ptr=logits_ptr + row_start,
        token_id_ptr=token_ids_ptr + row,
        selected_logprob_ptr=selected_logprob_ptr + row,
        log_sum_exp_shifted_ptr=log_sum_exp_shifted_ptr + row,
        row_max=row_max,
        sum_exp=sum_exp,
        vocab_size=vocab_size,
        SOFTCAP=SOFTCAP,
    )
    tl.store(row_max_ptr + row, row_max)


@triton.jit
def _softcapped_selected_logprob_fwd_max_partial_kernel(
    logits_ptr,
    tile_partials_ptr,
    vocab_size: tl.constexpr,
    n_tiles: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Write one FP32 raw-logit maximum per tile; padded columns count as -infinity.

    Softcap is applied only after the merge finds the whole-row maximum.
    This stage therefore needs neither the softcap parameter nor division/tanh.
    """
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_V)
    vocab_offsets = tile * BLOCK_V + cols
    mask = vocab_offsets < vocab_size
    logits = tl.load(logits_ptr + row * vocab_size + vocab_offsets, mask=mask, other=0.0).to(tl.float32)  # noqa: E501 # fmt: skip
    tile_max = tl.max(tl.where(mask, logits, float("-inf")), axis=0)
    tl.store(tile_partials_ptr + row * n_tiles + tile, tile_max)


@triton.jit
def _softcapped_selected_logprob_fwd_max_merge_kernel(
    tile_partials_ptr,
    row_max_ptr,
    n_tiles: tl.constexpr,
    SOFTCAP: tl.constexpr,
):
    """Merge raw-logit maxima, then softcap once to save the row's score maximum.

    The output keeps the same meaning as ROW's row_max and backward's saved
    statistic; only the temporary tile maxima contain uncapped logits.
    """
    row = tl.program_id(0).to(tl.int64)
    max_logit = tl.full((), float("-inf"), tl.float32)
    for tile in range(n_tiles):
        tile_max = tl.load(tile_partials_ptr + row * n_tiles + tile)
        max_logit = tl.maximum(max_logit, tile_max)
    row_max = SOFTCAP * libdevice.tanh(tl.div_rn(max_logit, SOFTCAP))
    row_max = tl.where(row_max == 0.0, 0.0, row_max)
    tl.store(row_max_ptr + row, row_max)


@triton.jit
def _softcapped_selected_logprob_fwd_partial_kernel(
    logits_ptr,
    row_max_ptr,
    partial_sum_exp_ptr,
    vocab_size: tl.constexpr,
    n_tiles: tl.constexpr,
    BLOCK_V: tl.constexpr,
    SOFTCAP: tl.constexpr,
):
    """Store one FP32 shifted tile sum at [row, tile], using the completed row maximum."""
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    row_start = row * vocab_size
    row_max = tl.load(row_max_ptr + row)
    tile_sum_exp = _softcapped_exp_tile_sum(
        logits_ptr + row_start,
        vocab_size,
        tile,
        row_max,
        BLOCK_V=BLOCK_V,
        SOFTCAP=SOFTCAP,
    )

    # Each program owns exactly one entry in the [M, n_tiles] scratch array.
    tl.store(partial_sum_exp_ptr + row * n_tiles + tile, tile_sum_exp)


@triton.jit
def _softcapped_selected_logprob_fwd_merge_kernel(
    logits_ptr,
    token_ids_ptr,
    row_max_ptr,
    partial_sum_exp_ptr,
    selected_logprob_ptr,
    log_sum_exp_shifted_ptr,
    vocab_size: tl.constexpr,
    n_tiles: tl.constexpr,
    SOFTCAP: tl.constexpr,
    MERGE_UNROLL: tl.constexpr = 1,
):
    """Merge stored sums in ROW's order, then write the output and backward statistic.

    Producers may finish in any order; their tile slots determine the addition
    order. MERGE_UNROLL changes loop expansion without changing combine pairs.
    """
    row = tl.program_id(0).to(tl.int64)
    row_start = row * vocab_size
    partial_row_start = row * n_tiles

    # Match the row kernel even when producers finish out of order.
    sum_exp = tl.full((), 0.0, tl.float32)
    for tile in tl.range(0, n_tiles, loop_unroll_factor=MERGE_UNROLL):
        sum_exp += tl.load(partial_sum_exp_ptr + partial_row_start + tile)
    row_max = tl.load(row_max_ptr + row)
    _store_softcapped_selected_logprob(
        logits_row_ptr=logits_ptr + row_start,
        token_id_ptr=token_ids_ptr + row,
        selected_logprob_ptr=selected_logprob_ptr + row,
        log_sum_exp_shifted_ptr=log_sum_exp_shifted_ptr + row,
        row_max=row_max,
        sum_exp=sum_exp,
        vocab_size=vocab_size,
        SOFTCAP=SOFTCAP,
    )


@triton.jit
def _softcapped_selected_logprob_bwd_kernel(
    logits_ptr,
    token_ids_ptr,
    grad_selected_logprob_ptr,
    row_max_ptr,
    log_sum_exp_shifted_ptr,
    grad_logits_ptr,
    vocab_size: tl.constexpr,
    BLOCK_V: tl.constexpr,
    SOFTCAP: tl.constexpr,
):
    """Write one gradient tile from read-only forward statistics, without reduction.

    Arithmetic is FP32; each output element is cast once to the logits dtype.
    Every element has one writer, so no cross-program accumulation is needed.
    """
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    row_start = row * vocab_size
    cols = tl.arange(0, BLOCK_V)
    vocab_offsets = tile * BLOCK_V + cols
    mask = vocab_offsets < vocab_size

    # 1. Reuse both FP32 statistics without reconstructing an unshifted LSE.
    row_max = tl.load(row_max_ptr + row)
    log_sum_exp_shifted = tl.load(log_sum_exp_shifted_ptr + row)
    token_id = tl.load(token_ids_ptr + row).to(tl.int64)
    grad_selected_logprob = tl.load(grad_selected_logprob_ptr + row).to(tl.float32)

    # 2. Each program computes one tile using the shared, read-only row statistics.
    logits = tl.load(logits_ptr + row_start + vocab_offsets, mask=mask, other=0.0).to(tl.float32)  # noqa: E501 # fmt: skip

    scaled_logits = tl.div_rn(logits, SOFTCAP)
    tanh_scaled_logits = libdevice.tanh(scaled_logits)
    softcapped = SOFTCAP * tanh_scaled_logits
    probability = libdevice.exp((softcapped - row_max) - log_sum_exp_shifted)

    # 3. Chain through selected logprob: upstream * (selected - p).
    # 1.0 at the selected token position; 0.0 at all other positions.
    is_selected = tl.where(vocab_offsets == token_id, 1.0, 0.0)
    grad_softcapped = grad_selected_logprob * (is_selected - probability)

    # 4. Chain through softcap; each gradient element has exactly one writer.
    softcap_derivative = 1.0 - tanh_scaled_logits * tanh_scaled_logits
    grad_logits = grad_softcapped * softcap_derivative
    grad_logits = tl.where((token_id >= 0) & (token_id < vocab_size), grad_logits, float("nan"))
    tl.store(
        grad_logits_ptr + row_start + vocab_offsets,
        grad_logits.to(grad_logits_ptr.dtype.element_ty),
        mask=mask,
    )


# Host launchers: return contract, forward schedules, then the shared backward.


@dataclass(frozen=True)
class _ForwardResult:
    """Forward output and the exact inputs/statistics needed by its backward.

    Forward makes strided inputs contiguous once, then returns those same
    tensors for autograd to save. This object only holds references; it does
    not copy inputs or recompute statistics. Output and statistics are FP32
    [M] tensors on the logits device, allocated separately for each call.
    """

    logits: torch.Tensor
    """Contiguous [M, V] logits actually read by forward, in the input dtype."""

    token_ids: torch.Tensor
    """Contiguous int64 [M] selected indices actually read by forward."""

    selected_logprob: torch.Tensor
    """One selected-token log-probability per row; returned by the public Op."""

    row_max: torch.Tensor
    """Maximum softcapped score per row, subtracted before exponentiation."""

    log_sum_exp_shifted: torch.Tensor
    """log(sum(exp(softcapped - row_max))) per row, saved separately from row_max."""


def _launch_parallel_forward(
    result: _ForwardResult,
    softcap: float,
    math_options: dict[str, bool],
    merge_unroll: int,
) -> None:
    """Reuse one FP32 scratch buffer for tile maxima and then shifted sums.

    The caller selects the input device. All four launches run on its current
    stream, so the maximum merge finishes reading the scratch before reuse.
    """
    n_rows, vocab_size = result.logits.shape
    n_tiles = triton.cdiv(vocab_size, REDUCTION_CONFIG.tile_size)
    tile_partials = result.row_max.new_empty((n_rows, n_tiles))
    _softcapped_selected_logprob_fwd_max_partial_kernel[(n_rows, n_tiles)](
        result.logits,
        tile_partials,
        vocab_size,
        n_tiles,
        BLOCK_V=REDUCTION_CONFIG.tile_size,
        num_warps=4,
        **math_options,
    )
    _softcapped_selected_logprob_fwd_max_merge_kernel[(n_rows,)](
        tile_partials,
        result.row_max,
        n_tiles,
        SOFTCAP=softcap,
        num_warps=4,
        **math_options,
    )
    # The maximum merge has consumed the scratch; reuse it for shifted sums.
    _softcapped_selected_logprob_fwd_partial_kernel[(n_rows, n_tiles)](
        result.logits,
        result.row_max,
        tile_partials,
        vocab_size,
        n_tiles,
        BLOCK_V=REDUCTION_CONFIG.tile_size,
        SOFTCAP=softcap,
        num_warps=4,
        **math_options,
    )
    # Merge in ascending tile order, not in program completion order.
    _softcapped_selected_logprob_fwd_merge_kernel[(n_rows,)](
        result.logits,
        result.token_ids,
        result.row_max,
        tile_partials,
        result.selected_logprob,
        result.log_sum_exp_shifted,
        vocab_size,
        n_tiles,
        MERGE_UNROLL=merge_unroll,
        SOFTCAP=softcap,
        num_warps=4,
        **math_options,
    )


def _launch_softcapped_selected_logprob_fwd(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    softcap: float,
    *,
    parallel: bool,
    merge_unroll: int = 1,
) -> _ForwardResult:
    """Prepare contiguous inputs and FP32 statistics once for either schedule.

    Inputs are already validated. The caller supplies IDs in [0, V). Both
    schedules mask invalid reads and return NaN without a host synchronization.
    Tests can vary the parallel merge unroll factor to check the order of sums.
    """
    n_rows, vocab_size = logits.shape
    output = torch.empty((n_rows,), device=logits.device, dtype=torch.float32)
    result = _ForwardResult(
        logits=logits.contiguous(),
        token_ids=token_ids.contiguous(),
        selected_logprob=output,
        row_max=torch.empty_like(output),
        log_sum_exp_shifted=torch.empty_like(output),
    )
    if n_rows == 0:
        return result

    math_options = _math_launch_options(logits.device)
    device_module = torch.get_device_module(logits.device)
    with device_module.device(logits.device):
        if parallel:
            _launch_parallel_forward(result, softcap, math_options, merge_unroll)
        else:
            _softcapped_selected_logprob_fwd_kernel[(n_rows,)](
                result.logits,
                result.token_ids,
                result.selected_logprob,
                result.row_max,
                result.log_sum_exp_shifted,
                vocab_size,
                BLOCK_V=REDUCTION_CONFIG.tile_size,
                SOFTCAP=softcap,
                num_warps=4,
                **math_options,
            )
    return result


def _launch_softcapped_selected_logprob_bwd(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    grad_selected_logprob: torch.Tensor,
    row_max: torch.Tensor,
    log_sum_exp_shifted: torch.Tensor,
    softcap: float,
) -> torch.Tensor:
    """Return input-dtype grad_logits; grad_selected_logprob has shape [M].

    row_max and log_sum_exp_shifted are FP32 [M] statistics from the same forward.
    Keep them separate: reconstructing an unshifted log-sum would add rounding.
    The autograd wrapper supplies them together with the inputs and upstream gradient.
    As in forward, invalid token IDs produce NaN; valid IDs are a precondition.
    Direct callers must supply valid metadata and matching forward state.
    Autograd supplies its saved inputs/statistics and checks upstream metadata;
    it does not repeat public input validation here. Keep contiguous conversion:
    direct callers and saved-tensor unpack hooks can supply strided tensors.
    All forward strategies use this same backward configuration, with the shared
    tile width and four warps.
    """
    n_rows, vocab_size = logits.shape
    logits_c = logits.contiguous()
    token_ids_c = token_ids.contiguous()
    grad_selected_logprob_c = grad_selected_logprob.contiguous()
    row_max_c = row_max.contiguous()
    log_sum_exp_shifted_c = log_sum_exp_shifted.contiguous()
    grad_logits = torch.empty_like(logits_c)
    if n_rows == 0:
        return grad_logits

    grid = (n_rows, triton.cdiv(vocab_size, REDUCTION_CONFIG.tile_size))
    math_options = _math_launch_options(logits.device)
    device_module = torch.get_device_module(logits.device)
    with device_module.device(logits.device):
        _softcapped_selected_logprob_bwd_kernel[grid](
            logits_c,
            token_ids_c,
            grad_selected_logprob_c,
            row_max_c,
            log_sum_exp_shifted_c,
            grad_logits,
            vocab_size,
            BLOCK_V=REDUCTION_CONFIG.tile_size,
            SOFTCAP=softcap,
            num_warps=4,
            **math_options,
        )
    return grad_logits


class _SoftcappedSelectedLogprobTritonFunction(torch.autograd.Function):
    """Connect validated public inputs and their saved statistics to PyTorch autograd."""

    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        token_ids: torch.Tensor,
        softcap: float,
        parallel: bool,
    ) -> torch.Tensor:
        result = _launch_softcapped_selected_logprob_fwd(
            logits, token_ids, softcap, parallel=parallel
        )
        ctx.save_for_backward(
            result.logits, result.token_ids, result.row_max, result.log_sum_exp_shifted
        )
        ctx.softcap = softcap
        return result.selected_logprob

    @staticmethod
    def backward(ctx, grad_selected_logprob: torch.Tensor):
        logits, token_ids, row_max, log_sum_exp_shifted = ctx.saved_tensors
        grad_logits = None
        if ctx.needs_input_grad[0]:
            grad_logits = _launch_softcapped_selected_logprob_bwd(
                logits,
                token_ids,
                grad_selected_logprob,
                row_max,
                log_sum_exp_shifted,
                ctx.softcap,
            )
        # Token IDs, the scalar softcap and the schedule have no gradient.
        return grad_logits, None, None, None


def _forward(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    softcap: float,
    parallel: bool | None = None,
) -> torch.Tensor:
    """Run the validated autograd path. Only benchmarks and tests pin a schedule."""
    _validate_inputs(logits, token_ids, softcap)
    if parallel is None:
        parallel = _use_parallel(*logits.shape)
    return _SoftcappedSelectedLogprobTritonFunction.apply(
        logits, token_ids, float(softcap), parallel
    )


class TritonSoftcappedSelectedLogprobOp:
    """Compute one FP32 selected logprob per row with first-order autograd.

    Pass logits [M, V], int64 token_ids [M] on the same GPU with values in
    [0, V), and a positive softcap within the FP32 range for this vocabulary.
    The input shape selects the forward schedule. Both schedules save the same
    FP32 statistics and return gradients in the logits dtype.
    """

    op_class = "logprob"

    def __call__(
        self, logits: torch.Tensor, token_ids: torch.Tensor, *, softcap: float
    ) -> torch.Tensor:
        return self.forward(logits, token_ids, softcap=softcap)

    def forward(
        self, logits: torch.Tensor, token_ids: torch.Tensor, *, softcap: float
    ) -> torch.Tensor:
        """Compute with this call's softcap and save it for the matching backward."""
        return _forward(logits, token_ids, softcap=softcap)
