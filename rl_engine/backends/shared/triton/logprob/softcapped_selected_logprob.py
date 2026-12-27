# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Shared softcap + selected logprob with a fixed FP32 reduction order.

Both forward schedules use the same row maximum, ordered tile sums and
ascending fold of tile totals. Backward reuses the maximum and shifted
log-sum without saving a full score or probability matrix.
"""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice

from rl_engine.backends.shared.triton.reduction import ordered
from rl_engine.contracts.operators.softcapped_selected_logprob import TILE_SIZE, validate_inputs

_SUPPORTED_DEVICES = ("cuda", "hip", "xpu", "musa")
"""Triton device types. ROCm tensors also use the CUDA namespace."""

_PARALLEL_MAX_ROWS = 4096


def _use_parallel(n_rows: int, vocab_size: int) -> bool:
    """Split wide rows across programs when there are few enough rows to benefit."""
    n_tiles = (vocab_size + TILE_SIZE - 1) // TILE_SIZE
    return 1 <= n_rows <= _PARALLEL_MAX_ROWS and n_tiles >= 40


def _launch_softcapped_selected_logprob_fwd(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    softcap: float,
    *,
    parallel: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Validate inputs and launch ROW or PARALLEL, selected by shape unless specified."""
    if logits.device.type not in _SUPPORTED_DEVICES:
        raise RuntimeError(
            f"Triton requires a GPU tensor on {_SUPPORTED_DEVICES}, got {logits.device}."
        )
    validate_inputs(logits, token_ids, softcap)
    n_rows, vocab_size = logits.shape
    if parallel is None:
        parallel = _use_parallel(n_rows, vocab_size)

    output = logits.new_empty((n_rows,), dtype=torch.float32)
    row_max = torch.empty_like(output)
    log_sum = torch.empty_like(output)
    if n_rows == 0:
        return output, row_max, log_sum

    # With many independent rows, smaller programs can keep more rows in flight.
    num_warps = 2 if parallel or n_rows > _PARALLEL_MAX_ROWS else 4
    options = {"num_warps": num_warps, **_math_launch_options(logits.device)}
    with torch.get_device_module(logits.device).device(logits.device):
        if not parallel:
            _softcapped_selected_logprob_fwd_kernel[(n_rows,)](
                logits,
                token_ids,
                output,
                row_max,
                log_sum,
                vocab_size,
                TILE_SIZE,
                softcap,
                **options,
            )
        else:
            # Each tile writes one maximum. Merge them before computing shifted exponentials.
            n_tiles = triton.cdiv(vocab_size, TILE_SIZE)
            grid = (n_rows, n_tiles)
            partials = output.new_empty(grid)
            _softcapped_selected_logprob_fwd_max_partial_kernel[grid](
                logits, partials, vocab_size, n_tiles, TILE_SIZE, **options
            )
            _softcapped_selected_logprob_fwd_max_merge_kernel[(n_rows,)](
                partials, row_max, n_tiles, softcap, **options
            )

            # Reuse the same slots for sums and merge them in vocabulary order.
            _softcapped_selected_logprob_fwd_partial_kernel[grid](
                logits, row_max, partials, vocab_size, n_tiles, TILE_SIZE, softcap, **options
            )
            _softcapped_selected_logprob_fwd_merge_kernel[(n_rows,)](
                logits,
                token_ids,
                row_max,
                partials,
                output,
                log_sum,
                vocab_size,
                n_tiles,
                softcap,
                **options,
            )
    return output, row_max, log_sum


def _launch_softcapped_selected_logprob_bwd(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    grad_selected_logprob: torch.Tensor,
    row_max: torch.Tensor,
    log_sum_exp_shifted: torch.Tensor,
    softcap: float,
) -> torch.Tensor:
    """Launch the shared backward. Saved tensor hooks may return strided inputs."""
    n_rows, vocab_size = logits.shape
    logits = logits.contiguous()
    grad_logits = torch.empty_like(logits)
    if n_rows == 0:
        return grad_logits

    grid = (n_rows, triton.cdiv(vocab_size, TILE_SIZE))
    with torch.get_device_module(logits.device).device(logits.device):
        _softcapped_selected_logprob_bwd_kernel[grid](
            logits,
            token_ids.contiguous(),
            grad_selected_logprob.contiguous(),
            row_max.contiguous(),
            log_sum_exp_shifted.contiguous(),
            grad_logits,
            vocab_size,
            BLOCK_V=TILE_SIZE,
            SOFTCAP=softcap,
            num_warps=4,
            **_math_launch_options(logits.device),
        )
    return grad_logits


def _math_launch_options(device: torch.device) -> dict[str, bool]:
    """Keep FP32 rounding points and preserve tiny probabilities on CUDA and ROCm."""
    options = {"enable_fp_fusion": False}
    if device.type != "cuda":
        return options
    if torch.version.hip is not None:
        options["allow_flush_denorm"] = False
    else:
        from triton.backends.nvidia.compiler import CUDAOptions

        if not hasattr(CUDAOptions, "enable_reflect_ftz"):
            raise RuntimeError(
                "Missing enable_reflect_ftz support. Upgrade Triton to preserve subnormals."
            )
        options["enable_reflect_ftz"] = False
    return options


# Shared forward arithmetic for both schedules.


@triton.jit
def _softcapped_exp_tile_sum(
    logits_row_ptr,
    vocab_size: tl.constexpr,
    tile,
    row_max,
    BLOCK_V: tl.constexpr,
    SOFTCAP: tl.constexpr,
):
    """Mask after exp so padding contributes zero to the ordered tile sum."""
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
    """Store the selected logprob and shifted log-sum. Mask invalid token reads."""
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


# ROW forward. One program scans the whole vocabulary.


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
    """Scan a row twice. Monotonicity lets us softcap just the maximum in the first pass."""
    # One program handles one row; widen before multiplying the row offset.
    row = tl.program_id(0).to(tl.int64)
    row_start = row * vocab_size
    cols = tl.arange(0, BLOCK_V)

    max_logit = tl.full((), float("-inf"), tl.float32)
    for start in tl.range(0, vocab_size, BLOCK_V):
        offsets = start + cols
        mask = offsets < vocab_size
        logits = tl.load(logits_ptr + row_start + offsets, mask=mask, other=0.0).to(tl.float32)
        tile_max = tl.max(tl.where(mask, logits, float("-inf")), axis=0)
        max_logit = tl.maximum(max_logit, tile_max)
    row_max = SOFTCAP * libdevice.tanh(tl.div_rn(max_logit, SOFTCAP))
    # Give tied +0/-0 maxima the same representation in every execution schedule.
    row_max = tl.where(row_max == 0.0, 0.0, row_max)

    n_tiles: tl.constexpr = (vocab_size + BLOCK_V - 1) // BLOCK_V
    sum_exp = tl.full((), 0.0, tl.float32)
    for tile in tl.range(0, n_tiles):
        sum_exp += _softcapped_exp_tile_sum(
            logits_ptr + row_start, vocab_size, tile, row_max, BLOCK_V, SOFTCAP
        )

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


# PARALLEL forward. Each pass computes tile partials and then merges them by row.


@triton.jit
def _softcapped_selected_logprob_fwd_max_partial_kernel(
    logits_ptr,
    tile_partials_ptr,
    vocab_size: tl.constexpr,
    n_tiles: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Store the maximum raw logit per tile, excluding padded columns."""
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_V)
    offsets = tile * BLOCK_V + cols
    mask = offsets < vocab_size
    logits = tl.load(logits_ptr + row * vocab_size + offsets, mask=mask, other=0.0).to(tl.float32)
    tile_max = tl.max(tl.where(mask, logits, float("-inf")), axis=0)
    tl.store(tile_partials_ptr + row * n_tiles + tile, tile_max)


@triton.jit
def _softcapped_selected_logprob_fwd_max_merge_kernel(
    tile_partials_ptr,
    row_max_ptr,
    n_tiles: tl.constexpr,
    SOFTCAP: tl.constexpr,
):
    """Softcap the merged row maximum once, as in the single-program path."""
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
        logits_ptr + row_start, vocab_size, tile, row_max, BLOCK_V, SOFTCAP
    )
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
):
    """Fold sums by tile index regardless of the order in which programs finish."""
    row = tl.program_id(0).to(tl.int64)
    row_start = row * vocab_size
    partial_row_start = row * n_tiles

    sum_exp = tl.full((), 0.0, tl.float32)
    for tile in tl.range(0, n_tiles):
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


# Shared backward. Each program owns a disjoint tile of the logits gradient.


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
    """Write each logits gradient once, casting from FP32 to the input dtype."""
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    row_start = row * vocab_size
    cols = tl.arange(0, BLOCK_V)
    vocab_offsets = tile * BLOCK_V + cols
    mask = vocab_offsets < vocab_size

    # 1. Use both statistics to avoid rounding an unshifted log-sum.
    row_max = tl.load(row_max_ptr + row)
    log_sum_exp_shifted = tl.load(log_sum_exp_shifted_ptr + row)
    token_id = tl.load(token_ids_ptr + row).to(tl.int64)
    grad_selected_logprob = tl.load(grad_selected_logprob_ptr + row).to(tl.float32)

    logits = tl.load(logits_ptr + row_start + vocab_offsets, mask=mask, other=0.0).to(tl.float32)

    scaled_logits = tl.div_rn(logits, SOFTCAP)
    tanh_scaled_logits = libdevice.tanh(scaled_logits)
    softcapped = SOFTCAP * tanh_scaled_logits
    probability = libdevice.exp((softcapped - row_max) - log_sum_exp_shifted)

    # 2. Chain through selected logprob and softcap in FP32.
    is_selected = tl.where(vocab_offsets == token_id, 1.0, 0.0)
    grad_softcapped = grad_selected_logprob * (is_selected - probability)

    softcap_derivative = 1.0 - tanh_scaled_logits * tanh_scaled_logits
    grad_logits = grad_softcapped * softcap_derivative
    grad_logits = tl.where((token_id >= 0) & (token_id < vocab_size), grad_logits, float("nan"))
    tl.store(
        grad_logits_ptr + row_start + vocab_offsets,
        grad_logits.to(grad_logits_ptr.dtype.element_ty),
        mask=mask,
    )


class _SoftcappedSelectedLogprobTritonFunction(torch.autograd.Function):
    """Both forward schedules save the same state for a single backward kernel."""

    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        token_ids: torch.Tensor,
        softcap: float,
        parallel: bool | None = None,
    ) -> torch.Tensor:
        """Compute the selected logprob and save the two row statistics for backward."""
        softcap = float(softcap)
        logits, token_ids = logits.contiguous(), token_ids.contiguous()
        output, row_max, log_sum = _launch_softcapped_selected_logprob_fwd(
            logits, token_ids, softcap, parallel=parallel
        )
        ctx.save_for_backward(logits, token_ids, row_max, log_sum)
        ctx.softcap = softcap
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_selected_logprob: torch.Tensor):
        """Return the logits gradient. Token IDs, softcap and schedule have no gradient."""
        logits, token_ids, row_max, log_sum = ctx.saved_tensors
        grad_logits = None
        if ctx.needs_input_grad[0]:
            grad_logits = _launch_softcapped_selected_logprob_bwd(
                logits, token_ids, grad_selected_logprob, row_max, log_sum, ctx.softcap
            )
        return grad_logits, None, None, None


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
        """Return the selected token's FP32 log probability for each row."""
        return _SoftcappedSelectedLogprobTritonFunction.apply(logits, token_ids, softcap)
