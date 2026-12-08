# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RL-Kernel strict operators behind the signatures of Miles' Kimi-K3.1 Megatron functions.

Each factory returns a drop-in for one Miles function (same arguments, same return shape)
that runs the RL-Kernel strict kernel and records the visit in a
:class:`~.readback.Readback`. Nothing silently falls back: an input the strict kernel does
not support raises (``mode == "strict"``). Miles' arithmetic is *not* reproduced bit for
bit; the strict arm replaces it with one pinned RL-Kernel contract that the rollout
binding (item 40) must select too.

=====================  =============================================  ======================
Miles function         RL-Kernel operator                             PR
=====================  =============================================  ======================
``situ_and_mul``       ``rl_engine.ops.activation.situ_glu``          #931 (item 23)
``attn_res_aggregate`` ``rl_engine.ops.norm.attn_res.attn_res_mix``   #935 (item 24)
``kda_recurrence``     ``rl_engine.ops.linear_attn.kda.kda_recurrent`` #930 (items 11-13)
DSA ``topk_fn``        ``rl_engine.ops.attention.dsa_topk``           #932 (item 16)
``KimiRMSNorm`` / TE   ``_C.rmsnorm_forward`` + fixed-order dW        main
``compute_log_probs``  ``CudaVocabParallelLogprobOp`` (WS2)           main (item 26 reuse)
``causal_short_conv``  ``rl_engine.ops.linear_attn.k31_short_conv``   #983 (item 27), ARITH v2+
``rms_norm_gated``     ``rmsnorm_gated_cuda`` (sigmoid gate)          #468 (port), ARITH v2+
=====================  =============================================  ======================

Score centering's ``selected_log_probs_and_entropy`` (``[T, 1 + K]`` ids per row) runs on the
same WS2 operator: its logsumexp, plus an exact owner-rank gather of each id's logit.

Every other Miles trainer logprob path (true-on-policy, the fused / fused-LM-head Triton
backends, the static-shape ``RowLogProb``) has no strict contract and raises
(:func:`make_unbound_logp_path`).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from rl_engine.integrations.common import kimi_k31_strict_env as env_contract

from .readback import Readback


class StrictBindingError(RuntimeError):
    """A strict Kimi-K3.1 operator was asked for something it does not support."""


def _profile(op: str, backend: str) -> str | None:
    return env_contract.PROFILES.get((op, backend))


# --------------------------------------------------------------------------- SiTU-GLU
def make_situ_and_mul(backend: str, readback: Readback) -> Callable[..., torch.Tensor]:
    """``situ_and_mul(x, beta=4.0, linear_beta=25.0)`` on the strict SiTU-GLU kernel."""
    from rl_engine.ops.activation.situ_glu import situ_glu

    profile = _profile("situ_glu", backend)

    def situ_and_mul(x: torch.Tensor, beta: float = 4.0, linear_beta: float = 25.0) -> torch.Tensor:
        if x.numel() == 0:
            # an expert with no routed tokens: the empty result is exact either way
            return x.new_empty(*x.shape[:-1], x.shape[-1] // 2) + x.sum() * 0
        out = situ_glu(x.contiguous(), beta=beta, linear_beta=linear_beta, impl=backend)
        readback.visit("situ_glu", backend, profile)
        return out

    situ_and_mul._rlk_strict = backend  # type: ignore[attr-defined]
    return situ_and_mul


# --------------------------------------------------------------------------- AttnRes
def make_attn_res_aggregate(backend: str, readback: Readback) -> Callable[..., torch.Tensor]:
    """``attn_res_aggregate(prefix_sum, block_residual, score_proj, score_norm, output_norm)``.

    Miles shapes: ``prefix_sum [S, B, H]``, ``block_residual [S, B, k, H]``; the mix runs on
    ``[S*B, H]`` / ``[S*B, k, H]`` and ``output_norm`` (TENorm or Identity) is applied after,
    as in Miles.
    """
    from rl_engine.contracts.operators.attn_res import AttnResContract
    from rl_engine.ops.norm.attn_res import attn_res_mix

    profile = _profile("attn_res", backend)
    contracts: dict[tuple[int, float], AttnResContract] = {}

    def attn_res_aggregate(
        prefix_sum: torch.Tensor,
        block_residual: torch.Tensor,
        score_proj: Any,
        score_norm: Any,
        output_norm: Any,
    ) -> torch.Tensor:
        hidden = prefix_sum.shape[-1]
        k = block_residual.shape[-2]
        if k == 0:
            raise StrictBindingError("attn_res_aggregate called with an empty block bank")
        eps = float(score_norm.eps)
        key = (hidden, eps)
        contract = contracts.get(key)
        if contract is None:
            contract = contracts[key] = AttnResContract(hidden=hidden, eps=eps)
        lead = prefix_sum.shape[:-1]
        mixed = attn_res_mix(
            prefix_sum.reshape(-1, hidden).contiguous(),
            block_residual.reshape(-1, k, hidden).contiguous(),
            score_norm.weight.contiguous(),
            score_proj.weight.reshape(hidden).contiguous(),
            contract=contract,
            impl=backend,
        ).reshape(*lead, hidden)
        readback.visit("attn_res", backend, profile)
        return output_norm(mixed)

    attn_res_aggregate._rlk_strict = backend  # type: ignore[attr-defined]
    return attn_res_aggregate


# --------------------------------------------------------------------------- KDA
def make_kda_recurrence(backend: str, readback: Readback) -> Callable[..., torch.Tensor]:
    """``kda_recurrence(q, k, v, beta_logits, decay, A_log, dt_bias, *, gate_lower_bound,
    cu_seqlens, cp_context)`` on the strict KDA recurrence.

    Miles feeds fla ``chunk_kda`` with ``use_qk_l2norm_in_kernel``, ``use_gate_in_kernel``,
    ``safe_gate`` and ``lower_bound``; the strict contract is the same gate
    (``lower_bound * sigmoid(exp(A_log) * (g + dt_bias))``), L2 norm and sigmoid(beta), all
    fused, on a token-serial recurrence. Context parallelism (KDA state hand-off, item 34)
    is not bound: a CP context fails closed.
    """
    from rl_engine.contracts.operators.kda import KDAContract
    from rl_engine.ops.linear_attn.kda import kda_profile, kda_recurrent

    profile = kda_profile(backend)
    contracts: dict[tuple[int, int, int, float], KDAContract] = {}

    def kda_recurrence(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta_logits: torch.Tensor,
        decay: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        *,
        gate_lower_bound: float,
        cu_seqlens: torch.Tensor | None,
        cp_context: Any,
    ) -> torch.Tensor:
        if cp_context is not None:
            raise StrictBindingError(
                "strict KDA has no context-parallel state hand-off yet (RFC #924 item 34); "
                "run the strict arm with CP=1"
            )
        if q.ndim != 4 or q.shape[0] != 1:
            raise StrictBindingError(
                f"strict KDA expects packed [1, T, H, K] inputs, got {tuple(q.shape)}"
            )
        _, tokens, heads, head_k = q.shape
        head_v = v.shape[-1]
        key = (heads, head_k, head_v, float(gate_lower_bound))
        contract = contracts.get(key)
        if contract is None:
            contract = contracts[key] = KDAContract(
                num_heads=heads,
                num_v_heads=v.shape[2],
                head_k_dim=head_k,
                head_v_dim=head_v,
                gate_mode="lower_bound_sigmoid",
                lower_bound=float(gate_lower_bound),
            )
        if cu_seqlens is None:
            cu = torch.tensor([0, tokens], dtype=torch.int32)
        else:
            bounds = [int(x) for x in cu_seqlens.tolist()]
            if bounds[-1] < tokens:
                # thd padding after the last sequence runs as its own segment; its rows are
                # padding and never reach the loss
                bounds.append(tokens)
            cu = torch.tensor(bounds, dtype=torch.int32)
        dtype = q.dtype
        out = kda_recurrent(
            q[0],
            k[0],
            v[0],
            decay.reshape(tokens, v.shape[2], head_k).to(dtype),
            beta_logits.reshape(tokens, v.shape[2]).to(dtype),
            # exact widening; Miles keeps both FP32 already
            A_log.float().reshape(-1),
            dt_bias.float().reshape(-1),
            cu,
            contract=contract,
            impl=backend,
        )
        readback.visit("kda", backend, profile)
        return out.unsqueeze(0)

    kda_recurrence._rlk_strict = backend  # type: ignore[attr-defined]
    return kda_recurrence


# --------------------------------------------------------------------------- KDA short conv
class _GoldenShortConv(torch.autograd.Function):
    """CPU-capable autograd around the #983 torch golden (same order as the CUDA kernel)."""

    @staticmethod
    def forward(
        ctx: Any, x2d: torch.Tensor, weight: torch.Tensor, cu: torch.Tensor
    ) -> torch.Tensor:
        from rl_engine.reference.linear_attn.k31_short_conv import short_conv_reference

        ctx.save_for_backward(x2d, weight, cu)
        return short_conv_reference(x2d, weight, cu)[0]

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):  # type: ignore[override]
        from rl_engine.reference.linear_attn.k31_short_conv import short_conv_bwd_reference

        x2d, weight, cu = ctx.saved_tensors
        dx, dw = short_conv_bwd_reference(x2d, weight, cu, dy.to(x2d.dtype))
        return dx, dw, None


def make_causal_short_conv(backend: str, readback: Readback) -> Callable[..., torch.Tensor]:
    """Miles ``linear_attn.causal_short_conv(x, weight, activation, backend, cu_seqlens,
    cp_context)`` on the #983 KDA short conv (``k31-kda-short-conv-v1``).

    ``x`` ``[b, s, C]`` BF16 and ``weight`` ``[C, K]`` (FP32, as Miles trains the KDA conv
    weights) run as one packed ``[b * s, C]`` pass: with ``cu_seqlens`` (``b == 1``) each packed
    sequence is a conv sequence, without it each batch row is. Depthwise causal conv + SiLU,
    FP32 accumulation in tap order, one BF16 rounding; deterministic dX / dW (fixed tile tree).
    The kernel indexes with 64-bit token offsets, so Miles' int32 channel chunking is not needed.
    Miles' ``backend`` argument (fla's conv backend) is ignored: the strict contract owns it.
    CP and any activation other than SiLU raise.
    """
    profile = _profile("kda_conv", backend)
    backend_name = backend  # the inner function's own ``backend`` is Miles' fla argument

    def causal_short_conv(
        x: torch.Tensor,
        weight: torch.Tensor,
        activation: str | None,
        backend: str | None = None,
        cu_seqlens: torch.Tensor | None = None,
        cp_context: Any = None,
    ) -> torch.Tensor:
        del backend  # fla's conv backend; the strict contract replaces it
        if cp_context is not None:
            raise StrictBindingError(
                "strict KDA short conv has no context-parallel contract (row 34)"
            )
        if activation not in ("silu", "swish"):
            raise StrictBindingError(f"strict KDA short conv is SiLU only, got {activation!r}")
        if x.ndim != 3 or weight.ndim != 2 or weight.shape[0] != x.shape[-1]:
            raise StrictBindingError(
                f"strict KDA short conv takes x [b, s, C] and weight [C, K], got "
                f"{tuple(x.shape)} and {tuple(weight.shape)}"
            )
        batch, seq_len, channels = x.shape
        if cu_seqlens is None:
            cu = torch.arange(0, (batch + 1) * seq_len, seq_len, dtype=torch.int32)
        elif batch != 1:
            raise StrictBindingError(f"packed cu_seqlens needs batch 1, got {batch}")
        else:
            cu = cu_seqlens
        x2d = x.reshape(batch * seq_len, channels).contiguous()
        if backend_name == "cuda":
            from rl_engine.ops.linear_attn.k31_short_conv import kda_short_conv

            y, _ = kda_short_conv(x2d, weight.contiguous(), cu)
        else:
            y = _GoldenShortConv.apply(x2d, weight.contiguous(), cu.to(torch.int64).cpu())
        # the entry records the weight dtype (Miles trains the KDA conv weights in FP32)
        readback.visit(
            "kda_conv", backend_name, profile, entry=f"weight_{str(weight.dtype).split('.')[-1]}"
        )
        return y.reshape(batch, seq_len, channels)

    causal_short_conv._rlk_strict = backend  # type: ignore[attr-defined]
    return causal_short_conv


# --------------------------------------------------------------------------- KDA gated norm
class _GoldenRMSNormGated(torch.autograd.Function):
    """CPU-capable torch golden of the sigmoid-gated RMSNorm (FP32 math, one cast)."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float):
        with torch.enable_grad():
            xs = x.detach().requires_grad_()
            gs = gate.detach().requires_grad_()
            ws = weight.detach().requires_grad_()
            x32 = xs.float()
            rstd = torch.rsqrt(x32.square().mean(-1, keepdim=True) + eps)
            y32 = x32 * rstd * ws.float() * torch.sigmoid(gs.float())
        ctx.save_for_backward(xs, gs, ws, y32)
        return y32.detach().to(x.dtype)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):  # type: ignore[override]
        xs, gs, ws, y32 = ctx.saved_tensors
        dx, dg, dw = torch.autograd.grad(y32, (xs, gs, ws), dy.float())
        return dx, dg, dw, None


def make_rms_norm_gated(
    backend: str, readback: Readback, dw_tile_rows: int | None = None
) -> Callable[..., torch.Tensor]:
    """fla ``rms_norm_gated(x, g, weight, bias, activation, residual, prenorm,
    residual_in_fp32, eps)`` as Miles' ``LinearAttention.forward`` calls it for the KDA output
    norm: ``y = x * rstd * w * sigmoid(g)``, all FP32, one cast to ``x``'s dtype (#468's
    kernel). dX is row-local and dgate elementwise. dW is the ascending-row FP32 left fold
    (``dw_tile_rows=0``, ``ARITH`` v2, ``rmsnorm-gated-sigmoid-cuda-v1``) or the fixed-shape
    tile tree (``dw_tile_rows=256``, ``ARITH`` v3, ``rmsnorm-gated-sigmoid-cuda-v2``): FP32
    ascending fold inside each 256-row tile anchored at row 0, pairwise tree over the tiles.
    Either way the reduction is a function of the packed row sequence only, never of the
    batch layout or the launch grid. ``dw_tile_rows=None`` takes the default contract's value
    (``ARITH`` v3: the tile tree); the left fold needs an explicit ``0`` (or ``ARITH=v2``
    through the binding). Bias, residual, prenorm and any gate other than sigmoid (Kimi's)
    raise.
    """
    if dw_tile_rows is None:
        dw_tile_rows = env_contract.ARITH_PARAMS[env_contract.DEFAULT_ARITH][
            "kda_norm_dw_tile_rows"
        ]
    tile_rows = int(dw_tile_rows)
    if backend == "cuda":
        if tile_rows not in env_contract.KDA_NORM_CUDA_PROFILES:
            raise StrictBindingError(
                f"strict KDA gated norm: no profile for dw_tile_rows={tile_rows}"
            )
        profile: str | None = env_contract.KDA_NORM_CUDA_PROFILES[tile_rows]
    else:
        profile = _profile("kda_norm", backend)

    def rms_norm_gated(
        x: torch.Tensor,
        g: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        activation: str = "swish",
        residual: torch.Tensor | None = None,
        prenorm: bool = False,
        residual_in_fp32: bool = False,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        if bias is not None or residual is not None or prenorm or residual_in_fp32:
            raise StrictBindingError(
                "strict KDA gated norm takes no bias, residual, prenorm or residual_in_fp32"
            )
        if activation != "sigmoid":
            raise StrictBindingError(
                f"strict KDA gated norm is the sigmoid gate, got {activation!r}"
            )
        if x.ndim != 2 or g.shape != x.shape or weight.shape != (x.shape[-1],):
            raise StrictBindingError(
                f"strict KDA gated norm takes x, g [N, H] and weight [H], got {tuple(x.shape)}, "
                f"{tuple(g.shape)}, {tuple(weight.shape)}"
            )
        if backend == "cuda":
            from rl_engine.backends.cuda.norm.rmsnorm import rmsnorm_gated_cuda

            y = rmsnorm_gated_cuda(
                x.contiguous(),
                weight.contiguous(),
                g.contiguous(),
                eps=float(eps),
                activation="sigmoid",
                dweight_tile_rows=tile_rows,
            )
        else:
            y = _GoldenRMSNormGated.apply(x, g, weight, float(eps))
        readback.visit("kda_norm", backend, profile)
        return y

    rms_norm_gated._rlk_strict = backend  # type: ignore[attr-defined]
    rms_norm_gated._rlk_profile = profile  # type: ignore[attr-defined]
    rms_norm_gated._rlk_dw_tile_rows = tile_rows  # type: ignore[attr-defined]
    return rms_norm_gated


# --------------------------------------------------------------------------- DSA top-k
def make_dsa_topk_fn(backend: str, readback: Readback) -> Callable[..., torch.Tensor]:
    """Miles ``topk_fn(logits, topk, row_starts, row_ends)`` -> int32 column indices, -1 pad.

    Miles' indices are columns of ``logits`` (global packed key positions), -1 where the score
    is ``-inf``; the strict selection ranks ``[row_starts, row_ends)`` with the batch-invariant
    ``stable_topk`` (ties: larger index wins) and maps its request-local indices back.
    """
    from rl_engine.contracts.operators.dsa_topk import DSATopKContract
    from rl_engine.ops.attention.dsa_topk import dsa_topk_select

    profile = _profile("dsa_topk", backend)
    contracts: dict[int, DSATopKContract] = {}

    def topk_fn(
        logits: torch.Tensor,
        topk: int,
        row_starts: torch.Tensor | None = None,
        row_ends: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if row_starts is None or row_ends is None:
            raise StrictBindingError("strict DSA top-k needs explicit causal row ranges")
        contract = contracts.get(topk)
        if contract is None:
            contract = contracts[topk] = DSATopKContract(top_k=int(topk))
        lead = logits.shape[:-1]
        scores = logits.reshape(-1, logits.shape[-1])
        if scores.dtype != torch.float32:
            raise StrictBindingError(f"strict DSA top-k ranks FP32 scores, got {scores.dtype}")
        starts = row_starts.reshape(-1).to(torch.int32)
        ends = row_ends.reshape(-1).to(torch.int32)
        local = dsa_topk_select(
            scores.contiguous(), starts, ends, contract=contract, impl=backend, check_ranges=False
        )
        valid = local >= 0
        cols = torch.where(valid, local + starts.unsqueeze(1), torch.zeros_like(local))
        picked = scores.gather(1, cols.long())
        cols = cols.masked_fill(~valid | (picked == float("-inf")), -1).to(torch.int32)
        readback.visit("dsa_topk", backend, profile)
        return cols.reshape(*lead, topk)

    topk_fn._rlk_strict = backend  # type: ignore[attr-defined]
    return topk_fn


# --------------------------------------------------------------------------- RMSNorm
class _StrictRMSNorm(torch.autograd.Function):
    """``y = x * rstd * w`` (FP32 math, one cast) on ``_C.rmsnorm_forward``; dW is the
    fixed left fold of per-row partials, so it does not depend on batch composition."""

    @staticmethod
    def forward(ctx, x2d: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        from rl_engine.backends.extension import _C

        y, rstd = _C.rmsnorm_forward(x2d, weight, float(eps))
        ctx.save_for_backward(x2d, weight, rstd)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        from rl_engine.backends.extension import _C
        from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32

        x2d, weight, rstd = ctx.saved_tensors
        dy = dy.contiguous()
        dx = _C.rmsnorm_backward_dx(dy, x2d, weight, rstd)
        dw = None
        if ctx.needs_input_grad[1]:
            rows = dy.float() * x2d.float() * rstd.unsqueeze(-1)
            dw = reduce_rows_fp32(rows).to(weight.dtype)
        return dx, dw, None


def strict_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    if not x.is_cuda:
        raise StrictBindingError("strict RMSNorm runs on CUDA tensors")
    hidden = x.shape[-1]
    if weight.shape != (hidden,):
        raise StrictBindingError(
            f"strict RMSNorm weight must be [{hidden}], got {tuple(weight.shape)}"
        )
    y = _StrictRMSNorm.apply(x.reshape(-1, hidden).contiguous(), weight.contiguous(), eps)
    return y.reshape(x.shape)


def make_rms_norm_forward(backend: str, readback: Readback, *, te: bool) -> Callable[..., Any]:
    """``forward(self, x)`` for Miles ``KimiRMSNorm`` (``te=False``) or TE ``RMSNorm``."""
    profile = _profile("rmsnorm", backend)

    def forward(
        module: Any, hidden_states: torch.Tensor, *args: Any, **kwargs: Any
    ) -> torch.Tensor:
        if args or kwargs:
            raise StrictBindingError("strict RMSNorm takes no extra forward arguments")
        if te and bool(getattr(module, "zero_centered_gamma", False)):
            raise StrictBindingError("strict RMSNorm does not support zero-centered gamma")
        eps = float(module.eps)
        out = strict_rms_norm(hidden_states, module.weight, eps)
        readback.visit("rmsnorm", backend, profile)
        return out

    forward._rlk_strict = backend  # type: ignore[attr-defined]
    return forward


# --------------------------------------------------------------------------- selected logp
def make_compute_log_probs(
    backend: str, readback: Readback, *, num_vocab_tiles: int
) -> Callable[..., torch.Tensor]:
    """``compute_log_probs(logits, tokens, process_group, ...)`` -> ``[R, 1]`` selected logp.

    Miles calls it on the FP32 (temperature-scaled) response logits of each sample, vocab
    sharded over the TP group. The strict path is the WS2 vocab-parallel selected-token
    logprob: fixed ``num_vocab_tiles`` tile order, FP32 ``(max, sumexp)`` merge in global
    shard order, owner-rank target gather, deterministic backward. It is recomputed from the
    trainer's own logits, never copied from the rollout.
    """
    from rl_engine.backends.cuda.logprob.vocab_parallel_logp import CudaVocabParallelLogprobOp
    from rl_engine.contracts.operators.logprob import (
        LogprobContract,
        LogprobDType,
        LogprobRole,
        MaskSpec,
        ReductionSpec,
        ShardingSpec,
    )
    from rl_engine.reference.logprob.vocab_parallel_logp import VocabParallelLogprobOp

    op = CudaVocabParallelLogprobOp() if backend == "cuda" else VocabParallelLogprobOp()
    profile = _profile("logp", backend)
    dtypes = {
        torch.bfloat16: LogprobDType.BF16,
        torch.float16: LogprobDType.FP16,
        torch.float32: LogprobDType.FP32,
    }

    def compute_log_probs(
        logits: torch.Tensor,
        tokens: torch.Tensor,
        process_group: Any,
        *,
        true_on_policy_mode: bool = False,
        vocab_size: int | None = None,
        sampling_mask: torch.Tensor | None = None,
        debug_unified_grad_fused_logprob: bool = False,
    ) -> torch.Tensor:
        del vocab_size, debug_unified_grad_fused_logprob
        if true_on_policy_mode:
            raise StrictBindingError("strict logp does not take --true-on-policy-mode")
        if sampling_mask is not None:
            raise StrictBindingError(
                "strict logp has no validated sampling-mask (top-p/top-k replay) contract"
            )
        if logits.ndim != 2:
            raise StrictBindingError(
                f"strict logp expects [R, V_local] logits, got {tuple(logits.shape)}"
            )
        if process_group is None:
            tp_rank, tp_world = 0, 1
        else:
            tp_rank, tp_world = int(process_group.rank()), int(process_group.size())
        rows, local_vocab = logits.shape
        padded = local_vocab * tp_world
        contract = LogprobContract(
            role=LogprobRole.TRAIN,
            dtype=dtypes[logits.dtype],
            mask=MaskSpec(num_tokens=rows, active_mask=(True,) * rows),
            sharding=ShardingSpec(
                tp_rank=tp_rank,
                tp_world_size=tp_world,
                vocab_shard_bounds=tuple(
                    (r * local_vocab, (r + 1) * local_vocab) for r in range(tp_world)
                ),
                real_vocab_size=padded,
                padded_vocab_size=padded,
            ),
            reduction=ReductionSpec(),
        )
        selected, _lse = op.apply(
            logits,
            tokens.reshape(-1).long(),
            contract=contract,
            tp_group=process_group if tp_world > 1 else None,
            num_vocab_tiles=num_vocab_tiles,
        )
        readback.visit("logp", backend, profile, entry=LOGP_ENTRY_POLICY)
        return selected.unsqueeze(-1)

    compute_log_probs._rlk_strict = backend  # type: ignore[attr-defined]
    return compute_log_probs


#: Readback entry names of the selected-logp group, one per Miles trainer seam.
LOGP_ENTRY_POLICY = "compute_log_probs"
LOGP_ENTRY_SCORE_CENTERING = "selected_log_probs_and_entropy"


class _OwnerRankGather(torch.autograd.Function):
    """``[N, K]`` logits at global vocab ids from vocab-sharded ``[N, V/TP]`` logits.

    Each id has exactly one owner rank; the others contribute an exact ``0.0``, so the TP
    all-reduce is order-independent. ``-1`` ids give ``0`` with zero gradient. Backward
    scatters one column at a time (one index per row per call, so no atomics collide) in
    a fixed column order, and does not reduce over TP: the loss is replicated on the TP
    ranks, as in Miles' own ``_SelectedLogProbs``.
    """

    @staticmethod
    def forward(
        ctx: Any, z: torch.Tensor, ids: torch.Tensor, rank: int, group: Any
    ) -> torch.Tensor:
        width = z.size(-1)
        local_ids = ids - rank * width
        local = (ids >= 0) & (local_ids >= 0) & (local_ids < width)
        local_ids = local_ids.clamp(0, width - 1)
        picked = torch.where(
            local, z.gather(-1, local_ids), torch.zeros((), dtype=z.dtype, device=z.device)
        )
        if group is not None:
            import torch.distributed as dist

            dist.all_reduce(picked, group=group)
        ctx.save_for_backward(local_ids, local)
        ctx.z_shape = z.shape
        return picked

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor):  # type: ignore[override]
        local_ids, local = ctx.saved_tensors
        grad = grad.masked_fill(~local, 0.0)
        grad_z = grad.new_zeros(ctx.z_shape)
        for k in range(local_ids.size(-1)):
            grad_z.scatter_add_(-1, local_ids[:, k : k + 1], grad[:, k : k + 1])
        return grad_z, None, None, None


def make_selected_log_probs_and_entropy(
    backend: str, readback: Readback, *, num_vocab_tiles: int
) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    """Miles' ``score_centering.selected_log_probs_and_entropy`` on the strict WS2 operator.

    The score-centering loss (the K3.1 W4A16 recipes' ``--loss-type score_centering``) scores
    ``[T, 1 + K]`` ids per row: the sampled token, then the rollout's top-K candidates
    (``-1`` padded). The normalizer is the WS2 vocab-parallel logsumexp over the true
    vocabulary (fixed ``num_vocab_tiles`` tile order, FP32 ``(max, sumexp)`` merge in global
    shard order, deterministic backward); every id's logit is gathered exactly from its owner
    rank. ``logp[t, k] = z[t, id] - lse[t]`` on ``z = logits.float() / temperature``, as in
    Miles. Sampling-support replay and FP64 logits are rejected (no validated contract).
    """
    from rl_engine.backends.cuda.logprob.vocab_parallel_logp import CudaVocabParallelLogprobOp
    from rl_engine.contracts.operators.logprob import (
        LogprobContract,
        LogprobDType,
        LogprobRole,
        MaskSpec,
        ReductionSpec,
        ShardingSpec,
    )
    from rl_engine.reference.logprob.vocab_parallel_logp import VocabParallelLogprobOp

    op = CudaVocabParallelLogprobOp() if backend == "cuda" else VocabParallelLogprobOp()
    profile = _profile("logp", backend)

    def _rows(
        z: torch.Tensor,
        ids: torch.Tensor,
        group: Any,
        rank: int,
        world: int,
        vocab: int,
        entropy: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows, width = z.shape
        contract = LogprobContract(
            role=LogprobRole.TRAIN,
            dtype=LogprobDType.FP32,
            mask=MaskSpec(num_tokens=rows, active_mask=(True,) * rows),
            sharding=ShardingSpec(
                tp_rank=rank,
                tp_world_size=world,
                vocab_shard_bounds=tuple((r * width, (r + 1) * width) for r in range(world)),
                real_vocab_size=vocab,
                padded_vocab_size=width * world,
            ),
            reduction=ReductionSpec(),
        )
        # only the LSE (and entropy) of the WS2 op is used; the target just has to be valid
        target = ids[:, 0].clamp(0, vocab - 1)
        if entropy:
            _, lse, ent = op.apply_with_entropy(
                z, target, contract=contract, tp_group=group, num_vocab_tiles=num_vocab_tiles
            )
        else:
            _, lse = op.apply(
                z, target, contract=contract, tp_group=group, num_vocab_tiles=num_vocab_tiles
            )
            ent = z.new_zeros(rows)
        picked = _OwnerRankGather.apply(z, ids, rank, group)
        logp = torch.where(ids >= 0, picked - lse.unsqueeze(-1), torch.zeros((), device=z.device))
        return logp, ent

    def selected_log_probs_and_entropy(
        logits: torch.Tensor,
        token_ids: torch.Tensor,
        *,
        group: Any = None,
        vocab_size: int | None = None,
        temperature: float = 1.0,
        chunk_size: int = -1,
        with_entropy: bool = False,
        sampling_support: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if sampling_support:
            raise StrictBindingError(
                "strict score-centering logp has no validated sampling-support replay contract"
            )
        if logits.dtype == torch.float64:
            raise StrictBindingError(
                "strict score-centering logp takes FP32/BF16/FP16 logits, not FP64"
            )
        if group is None:
            rank, world = 0, 1
        else:
            rank, world = int(group.rank()), int(group.size())
        vocab = vocab_size if vocab_size is not None else logits.size(-1) * world
        # Miles' own argument checks, unchanged
        if temperature <= 0 or not 0 < vocab <= logits.size(-1) * world:
            raise ValueError(
                "Score centering needs a positive temperature and valid vocabulary size"
            )
        if token_ids.ndim != 2 or logits.ndim != 2 or logits.size(0) != token_ids.size(0):
            raise ValueError("Expected logits [T, V/TP] and selected token IDs [T, K]")
        if ((token_ids < -1) | (token_ids >= vocab)).any():
            raise ValueError("Score-centering token ID is outside the model vocabulary")
        readback.visit("logp", backend, profile, entry=LOGP_ENTRY_SCORE_CENTERING)
        if logits.size(0) == 0:
            empty = logits.float()
            return empty.sum(-1, keepdim=True).expand_as(token_ids), empty.sum(-1)
        step = chunk_size if chunk_size > 0 else logits.size(0)
        tp_group = group if world > 1 else None
        outs = [
            _rows(
                chunk.float() / temperature,
                ids.long(),
                tp_group,
                rank,
                world,
                vocab,
                with_entropy,
            )
            for chunk, ids in zip(logits.split(step), token_ids.split(step), strict=True)
        ]
        return torch.cat([o[0] for o in outs]), torch.cat([o[1] for o in outs])

    selected_log_probs_and_entropy._rlk_strict = backend  # type: ignore[attr-defined]
    return selected_log_probs_and_entropy


def make_unbound_logp_path(name: str, readback: Readback) -> Callable[..., Any]:
    """A Miles trainer logprob path with no strict contract: raises (fail closed)."""

    def unbound(*args: Any, **kwargs: Any) -> Any:
        reason = (
            f"{name} computes the trainer's selected logprob without the strict WS2 operator; "
            "it has no validated strict contract (RFC #924 item 39 binds compute_log_probs and "
            "score_centering.selected_log_probs_and_entropy only)"
        )
        readback.fallback("logp", f"rejected {name}")
        raise StrictBindingError(reason)

    unbound._rlk_strict = "rejected"  # type: ignore[attr-defined]
    return unbound


__all__ = [
    "LOGP_ENTRY_POLICY",
    "LOGP_ENTRY_SCORE_CENTERING",
    "StrictBindingError",
    "make_attn_res_aggregate",
    "make_causal_short_conv",
    "make_compute_log_probs",
    "make_selected_log_probs_and_entropy",
    "make_unbound_logp_path",
    "make_dsa_topk_fn",
    "make_kda_recurrence",
    "make_rms_norm_forward",
    "make_rms_norm_gated",
    "make_situ_and_mul",
    "strict_rms_norm",
]
