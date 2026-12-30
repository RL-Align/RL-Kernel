# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""GLM-5.4 final norm, LM head, and vocab-parallel selected-token logp (RFC #1388 row 28).

Qualifies the existing deterministic building blocks on GLM-5.4 dimensions:
- Final RMSNorm: ``H = 6,144``, ``eps = 1e-5`` (``rl_engine.backends.cuda.norm.rmsnorm``).
- Deterministic LM head projection: ``[T, 6144] @ [V_local, 6144]^T`` using SM90
  ``det_gemm`` when compiled or ``rl_engine.backends.shared.triton.gemm.det_gemm``
  canonical K-tree GEMM on SM120/general CUDA.
- Vocab-parallel log-probability & LSE: ``CudaVocabParallelLogprobOp`` at
  ``real_vocab_size = 154,880`` (unpadded or padded, e.g. ``155,648``) with
  ``num_vocab_tiles = 64``, fixed global tile-order merge, shard-boundary target
  ownership, EOS, and first shifted response target handling.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from rl_engine.backends.cuda.gemm.det_gemm import (
    det_gemm_backend,
    det_gemm_linear,
    det_gemm_linear_input_gradient,
    det_gemm_linear_weight_gradient,
)
from rl_engine.backends.cuda.logprob.vocab_parallel_logp import CudaVocabParallelLogprobOp
from rl_engine.backends.cuda.norm.rmsnorm import RMSNormCuda
from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.backends.shared.triton.gemm.det_gemm import _TRITON_AVAILABLE, _triton_tree_gemm
from rl_engine.contracts.operators.logprob import (
    LogprobContract,
    MaskSpec,
    ReductionSpec,
    ShardingSpec,
)
from rl_engine.ops.autograd.backward_runtime import record_backward

CONTRACT = "glm54-vocab-selected-logp-v1"
GLM54_HIDDEN_SIZE = 6144
GLM54_VOCAB_SIZE = 154880
GLM54_DEFAULT_PADDED_VOCAB = 155648  # 152 * 1024; divisible by 64 tiles and TP1/2/4/8
GLM54_FINAL_RMSNORM_EPS = 1e-5
GLM54_DEFAULT_NUM_VOCAB_TILES = 64
GLM54_PAD_TOKEN_ID = 154820
GLM54_EOS_TOKEN_IDS = (154820, 154827, 154829)


def even_vocab_shard_bounds(
    padded_vocab_size: int,
    tp_world_size: int,
) -> tuple[tuple[int, int], ...]:
    """Return even ``(vocab_start, vocab_end)`` shard bounds across ``tp_world_size`` ranks."""
    if tp_world_size < 1:
        raise ValueError(f"tp_world_size must be >= 1, got {tp_world_size}")
    if padded_vocab_size <= 0:
        raise ValueError(f"padded_vocab_size must be > 0, got {padded_vocab_size}")
    if padded_vocab_size % tp_world_size != 0:
        raise ValueError(
            f"padded_vocab_size={padded_vocab_size} must be divisible by "
            f"tp_world_size={tp_world_size}"
        )
    shard = padded_vocab_size // tp_world_size
    return tuple((rank * shard, (rank + 1) * shard) for rank in range(tp_world_size))


def _require_integer_tensor(tensor: Tensor, name: str) -> None:
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor)!r}")
    if tensor.is_floating_point() or tensor.is_complex() or tensor.dtype == torch.bool:
        raise TypeError(f"{name} must be an integer tensor, got {tensor.dtype}")


def shift_response_targets(
    token_ids: Tensor,
    response_mask: Tensor,
    *,
    real_vocab_size: int = GLM54_VOCAB_SIZE,
    ignore_index: int = -100,
) -> tuple[Tensor, Tensor]:
    """Align autoregressive next-token targets and active mask for response scoring.

    Given ``token_ids`` and boolean ``response_mask`` of shape ``(B, S)`` (or ``(S,)``):
    - Logit position ``p`` in ``0 .. S - 2`` predicts ``token_ids[..., p + 1]``.
    - Position ``p`` is active iff ``response_mask[..., p + 1]`` is True, so the
      first shifted response target is predicted at ``p = prompt_len - 1`` and the
      EOS token (if marked in ``response_mask``) is scored at ``p = eos_pos - 1``.
    - Inactive positions are filled with ``ignore_index``.
    """
    _require_integer_tensor(token_ids, "token_ids")
    if token_ids.ndim not in (1, 2):
        raise ValueError(f"token_ids must be 1-D or 2-D, got {tuple(token_ids.shape)}")
    if response_mask.shape != token_ids.shape:
        raise ValueError(
            f"response_mask shape {tuple(response_mask.shape)} != "
            f"token_ids shape {tuple(token_ids.shape)}"
        )
    if response_mask.dtype != torch.bool:
        raise TypeError(f"response_mask must be bool, got {response_mask.dtype}")
    if token_ids.shape[-1] < 2:
        raise ValueError("sequence length must be >= 2 to form shifted next-token targets")
    if real_vocab_size <= 0:
        raise ValueError(f"real_vocab_size must be > 0, got {real_vocab_size}")

    shifted_targets = token_ids[..., 1:].to(torch.long)
    shifted_active = response_mask[..., 1:]
    if not bool(shifted_active.any()):
        raise ValueError("shifted response_mask has zero active tokens")
    active_ids = shifted_targets[shifted_active]
    if bool(((active_ids < 0) | (active_ids >= real_vocab_size)).any()):
        raise ValueError(
            f"active shifted targets must lie in [0, {real_vocab_size}), "
            f"got range [{int(active_ids.min())}, {int(active_ids.max())}]"
        )
    masked_targets = torch.where(
        shifted_active,
        shifted_targets,
        torch.full_like(shifted_targets, int(ignore_index)),
    )
    return masked_targets, shifted_active


def glm54_logprob_contract(
    *,
    num_tokens: int,
    active_mask: tuple[bool, ...] | list[bool] | Tensor,
    tp_rank: int = 0,
    tp_world_size: int = 1,
    real_vocab_size: int = GLM54_VOCAB_SIZE,
    padded_vocab_size: int | None = None,
    vocab_shard_bounds: tuple[tuple[int, int], ...] | None = None,
    dtype: str = "bf16",
    role: str = "train",
) -> LogprobContract:
    """Build a validated :class:`LogprobContract` for GLM-5.4 vocab-parallel logp."""
    resolved_padded = real_vocab_size if padded_vocab_size is None else int(padded_vocab_size)
    bounds = (
        even_vocab_shard_bounds(resolved_padded, tp_world_size)
        if vocab_shard_bounds is None
        else vocab_shard_bounds
    )
    if isinstance(active_mask, Tensor):
        if active_mask.dtype != torch.bool:
            raise TypeError(
                f"active_mask tensor must have dtype torch.bool, got {active_mask.dtype}"
            )
        mask_tuple = tuple(active_mask.detach().reshape(-1).cpu().tolist())
    else:
        raw = tuple(active_mask)
        for idx, value in enumerate(raw):
            if not isinstance(value, bool):
                raise TypeError(
                    f"active_mask[{idx}] must be a bool, got {type(value).__name__} ({value!r})"
                )
        mask_tuple = raw
    return LogprobContract(
        role=role,
        dtype=dtype,
        mask=MaskSpec(num_tokens=int(num_tokens), active_mask=mask_tuple),
        sharding=ShardingSpec(
            tp_rank=int(tp_rank),
            tp_world_size=int(tp_world_size),
            vocab_shard_bounds=bounds,
            real_vocab_size=int(real_vocab_size),
            padded_vocab_size=resolved_padded,
        ),
        reduction=ReductionSpec(),
    )


def _sm90_det_gemm_ready(device: torch.device | None = None) -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    if torch.cuda.get_device_capability(device)[0] != 9:
        return False
    if det_gemm_backend() == "cublaslt_nosplitk":
        return True
    marker = getattr(_C, "det_gemm_sm90_compiled", None)
    return bool(_EXT_AVAILABLE and callable(marker) and marker())


def _reduce_dx_tree(parts: list[Tensor]) -> Tensor:
    """Reduce rank-ordered BF16 partials in balanced power-of-2 binary-tree order."""
    n = len(parts)
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(
            f"_reduce_dx_tree requires a non-empty power-of-2 shard count to match "
            f"midpoint K-tree reduction, got {n}"
        )
    cur = parts
    while len(cur) > 1:
        cur = [cur[i] + cur[i + 1] for i in range(0, len(cur), 2)]
    return cur[0]


def _validate_tp_dx_reduction(
    tp_world_size: int,
    shard_widths: tuple[int, ...],
    tp_group: Any,
) -> None:
    """Fail closed if TP > 1 dx reduction cannot match TP1 midpoint K-tree order."""
    import torch.distributed as dist

    if tp_world_size & (tp_world_size - 1) != 0:
        raise ValueError(
            f"TP > 1 LM head backward requires power-of-2 tp_world_size to match "
            f"midpoint K-tree reduction, got {tp_world_size}"
        )
    if len(shard_widths) != tp_world_size or len(set(shard_widths)) != 1:
        raise ValueError(
            f"TP > 1 LM head backward requires even vocab shard widths across "
            f"{tp_world_size} ranks, got {shard_widths}"
        )
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError(
            "TP > 1 LM head backward requires an initialized torch.distributed group"
        )
    actual_world_size = dist.get_world_size(tp_group)
    if actual_world_size != tp_world_size:
        raise ValueError(
            f"tp_group world size ({actual_world_size}) != contract tp_world_size ({tp_world_size})"
        )


class _DetLMHeadFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_2d: Tensor,
        weight: Tensor,
        use_sm90: bool,
        use_cublaslt: bool,
        tile_width: int,
        tp_group: Any,
        tp_world_size: int,
        shard_widths: tuple[int, ...],
    ) -> Tensor:
        xc = x_2d.detach().contiguous()
        wc = weight.detach().contiguous()
        if use_sm90:
            if use_cublaslt and tile_width > 0 and wc.shape[0] > tile_width:
                local_tiles = wc.shape[0] // tile_width
                out = torch.cat(
                    [
                        det_gemm_linear(
                            xc,
                            wc.narrow(0, i * tile_width, tile_width).contiguous(),
                            native_op=_C.det_gemm_fwd_rhs_transposed,
                        )
                        for i in range(local_tiles)
                    ],
                    dim=1,
                )
            else:
                out = det_gemm_linear(xc, wc, native_op=_C.det_gemm_fwd_rhs_transposed)
        else:
            out = _triton_tree_gemm(xc, wc.t().contiguous())
        ctx.save_for_backward(xc, wc)
        ctx.use_sm90 = use_sm90
        ctx.use_cublaslt = bool(use_cublaslt)
        ctx.tile_width = int(tile_width)
        ctx.tp_group = tp_group
        ctx.tp_world_size = int(tp_world_size)
        ctx.shard_widths = tuple(int(w) for w in shard_widths)
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        xc, wc = ctx.saved_tensors
        dy = grad_out.to(xc.dtype).contiguous()
        dx = dw = None
        if ctx.needs_input_grad[0]:
            if ctx.use_sm90:
                if ctx.use_cublaslt and ctx.tile_width > 0:
                    # Canonical vocab-tile binary-tree reduction matches TP1 == TP2/4/8
                    # bit-for-bit on SM90 cuBLASLt (which otherwise rounds once per shard).
                    local_tiles = wc.shape[0] // ctx.tile_width
                    parts = [
                        det_gemm_linear_input_gradient(
                            dy.narrow(1, i * ctx.tile_width, ctx.tile_width).contiguous(),
                            wc.narrow(0, i * ctx.tile_width, ctx.tile_width).contiguous(),
                            native_op=_C.det_gemm_fwd,
                        )
                        for i in range(local_tiles)
                    ]
                    dx = _reduce_dx_tree(parts)
                else:
                    dx = det_gemm_linear_input_gradient(dy, wc, native_op=_C.det_gemm_fwd)
            else:
                dx = _triton_tree_gemm(dy, wc)
            if ctx.tp_world_size > 1:
                import torch.distributed as dist

                _validate_tp_dx_reduction(ctx.tp_world_size, ctx.shard_widths, ctx.tp_group)
                gathered = [torch.empty_like(dx) for _ in range(ctx.tp_world_size)]
                dist.all_gather(gathered, dx.contiguous(), group=ctx.tp_group)
                dx = _reduce_dx_tree(gathered)
        if ctx.needs_input_grad[1]:
            if ctx.use_sm90:
                if ctx.use_cublaslt and ctx.tile_width > 0 and wc.shape[0] > ctx.tile_width:
                    local_tiles = wc.shape[0] // ctx.tile_width
                    dw = torch.cat(
                        [
                            det_gemm_linear_weight_gradient(
                                xc,
                                dy.narrow(1, i * ctx.tile_width, ctx.tile_width).contiguous(),
                                native_op=_C.det_gemm_db_transposed,
                            )
                            for i in range(local_tiles)
                        ],
                        dim=0,
                    )
                else:
                    dw = det_gemm_linear_weight_gradient(
                        xc, dy, native_op=_C.det_gemm_db_transposed
                    )
            else:
                dw = _triton_tree_gemm(dy.t().contiguous(), xc)
        if xc.shape[0] > 0 and (ctx.needs_input_grad[0] or ctx.needs_input_grad[1]):
            record_backward(
                "glm54_lm_head",
                kernel_id=(
                    "rl_engine.backends.cuda.gemm.det_gemm"
                    if ctx.use_sm90
                    else "rl_engine.backends.shared.triton.gemm.det_gemm._triton_tree_gemm"
                ),
                impl="exact_glm54_det_lm_head_bwd",
                family="cuda" if ctx.use_sm90 else "triton",
            )
        return dx, dw, None, None, None, None, None, None


def glm54_final_norm_lm_head_logp(
    hidden_states: Tensor,
    norm_weight: Tensor,
    lm_head_weight: Tensor,
    target_ids: Tensor,
    *,
    contract: LogprobContract,
    tp_group: Any = None,
    eps: float = GLM54_FINAL_RMSNORM_EPS,
    num_vocab_tiles: int = GLM54_DEFAULT_NUM_VOCAB_TILES,
    validate: bool = True,
) -> tuple[Tensor, Tensor]:
    """Run final RMSNorm -> deterministic LM head -> vocab-parallel selected-token logp."""
    if not hidden_states.is_cuda:
        raise ValueError(f"hidden_states must be on CUDA, got {hidden_states.device}")
    if hidden_states.ndim != 2:
        raise ValueError(f"hidden_states must be 2-D [T, H], got {tuple(hidden_states.shape)}")
    if hidden_states.dtype != torch.bfloat16:
        raise TypeError(f"hidden_states must be bfloat16, got {hidden_states.dtype}")
    if norm_weight.shape != (hidden_states.shape[1],):
        raise ValueError(
            f"norm_weight shape {tuple(norm_weight.shape)} != ({hidden_states.shape[1]},)"
        )
    if norm_weight.dtype != torch.bfloat16:
        raise TypeError(f"norm_weight must be bfloat16, got {norm_weight.dtype}")
    if lm_head_weight.ndim != 2 or lm_head_weight.shape[1] != hidden_states.shape[1]:
        raise ValueError(
            f"lm_head_weight must be [V_local, {hidden_states.shape[1]}], "
            f"got {tuple(lm_head_weight.shape)}"
        )
    if lm_head_weight.dtype != torch.bfloat16:
        raise TypeError(f"lm_head_weight must be bfloat16, got {lm_head_weight.dtype}")
    _require_integer_tensor(target_ids, "target_ids")
    if target_ids.shape != (hidden_states.shape[0],):
        raise ValueError(
            f"target_ids shape {tuple(target_ids.shape)} != ({hidden_states.shape[0]},)"
        )
    if target_ids.requires_grad:
        raise ValueError("target_ids must not require grad")
    for name, tensor in (
        ("norm_weight", norm_weight),
        ("lm_head_weight", lm_head_weight),
        ("target_ids", target_ids),
    ):
        if tensor.device != hidden_states.device:
            raise ValueError(f"{name} is on {tensor.device}, expected {hidden_states.device}")
    if not (math.isfinite(eps) and eps > 0.0):
        raise ValueError(f"eps must be finite and > 0, got {eps!r}")
    if hidden_states.shape[0] != contract.mask.num_tokens:
        raise ValueError(
            f"hidden_states rows ({hidden_states.shape[0]}) != "
            f"contract.mask.num_tokens ({contract.mask.num_tokens})"
        )
    start, end = contract.sharding.vocab_shard_bounds[contract.sharding.tp_rank]
    if lm_head_weight.shape[0] != end - start:
        raise ValueError(
            f"lm_head_weight rows ({lm_head_weight.shape[0]}) != "
            f"contract shard width ({end - start})"
        )

    use_sm90 = _sm90_det_gemm_ready(hidden_states.device)
    if not use_sm90 and not _TRITON_AVAILABLE:
        raise RuntimeError("GLM-5.4 LM head requires SM90 det_gemm or Triton K-tree GEMM")
    use_cublaslt = bool(use_sm90 and det_gemm_backend() == "cublaslt_nosplitk")
    tile_width = 0
    if use_cublaslt:
        if num_vocab_tiles <= 0 or (num_vocab_tiles & (num_vocab_tiles - 1)) != 0:
            raise ValueError(
                "SM90 cublaslt_nosplitk cross-TP parity requires power-of-2 "
                f"num_vocab_tiles, got {num_vocab_tiles}"
            )
        padded_vocab = contract.sharding.padded_vocab_size
        if padded_vocab % num_vocab_tiles != 0:
            raise ValueError(
                f"num_vocab_tiles={num_vocab_tiles} must divide "
                f"padded_vocab_size={padded_vocab}"
            )
        tile_width = padded_vocab // num_vocab_tiles
        local_vocab = end - start
        if local_vocab % tile_width != 0:
            raise ValueError(
                f"local vocab shard width ({local_vocab}) must be a multiple of "
                f"tile_width ({tile_width})"
            )
        local_tiles = local_vocab // tile_width
        if local_tiles < 1 or (local_tiles & (local_tiles - 1)) != 0:
            raise ValueError(
                f"SM90 cublaslt_nosplitk requires a power-of-2 local tile count, "
                f"got {local_tiles} (local_vocab={local_vocab}, tile_width={tile_width})"
            )

    # Pass mask=None to RMSNorm so inactive-row LSE derivatives remain intact;
    # CudaVocabParallelLogprobOp already suppresses inactive selected-logp gradients.
    normed = RMSNormCuda.apply(
        hidden_states.contiguous(), norm_weight.contiguous(), None, float(eps)
    )
    shard_widths = tuple(e - s for s, e in contract.sharding.vocab_shard_bounds)
    local_logits = _DetLMHeadFn.apply(
        normed,
        lm_head_weight,
        use_sm90,
        use_cublaslt,
        tile_width,
        tp_group,
        contract.sharding.tp_world_size,
        shard_widths,
    )
    op = CudaVocabParallelLogprobOp()
    return op(
        local_logits,
        target_ids,
        contract=contract,
        tp_group=tp_group,
        num_vocab_tiles=num_vocab_tiles,
        validate=validate,
        deterministic=True,
    )


def glm54_vocab_logp_reference_fp64(
    hidden_states: Tensor,
    norm_weight: Tensor,
    lm_head_weight: Tensor,
    target_ids: Tensor,
    active_mask: Tensor,
    *,
    real_vocab_size: int = GLM54_VOCAB_SIZE,
    eps: float = GLM54_FINAL_RMSNORM_EPS,
) -> tuple[Tensor, Tensor]:
    """Independent FP64 golden for final RMSNorm + LM head + selected-token logp & LSE."""
    x = hidden_states.double()
    w_norm = norm_weight.double()
    w_lm = lm_head_weight[:real_vocab_size].double()
    rstd = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    normed = x * rstd * w_norm
    logits = F.linear(normed, w_lm)
    lse = torch.logsumexp(logits, dim=-1)
    safe_targets = torch.where(active_mask, target_ids.long(), torch.zeros_like(target_ids.long()))
    selected = logits.gather(1, safe_targets.unsqueeze(-1)).squeeze(-1)
    logp = torch.where(active_mask, selected - lse, torch.zeros_like(selected))
    return logp, lse


__all__ = [
    "CONTRACT",
    "GLM54_DEFAULT_NUM_VOCAB_TILES",
    "GLM54_DEFAULT_PADDED_VOCAB",
    "GLM54_EOS_TOKEN_IDS",
    "GLM54_FINAL_RMSNORM_EPS",
    "GLM54_HIDDEN_SIZE",
    "GLM54_PAD_TOKEN_ID",
    "GLM54_VOCAB_SIZE",
    "even_vocab_shard_bounds",
    "glm54_final_norm_lm_head_logp",
    "glm54_logprob_contract",
    "glm54_vocab_logp_reference_fp64",
    "shift_response_targets",
]
