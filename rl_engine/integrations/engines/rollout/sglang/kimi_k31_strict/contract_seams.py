# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Rollout seams of the contract groups the trainer binding (item 39) binds too.

Each seam runs the operator item 39's Miles Megatron binding runs for the same group,
with the same arguments, reduction order and casts, so trainer and rollout select one
arithmetic per group (``ARITH=v1``):

``attn_res``
    ``sglang.srt.layers.attn_residual.AttnResidual.forward`` (every aggregation point of
    the attention-residual bank: layer inputs, FFN inputs, the stack output) ->
    ``rl_engine.ops.norm.attn_res.attn_res_mix`` on ``(prefix, bank[:, :nvb])`` with the
    score norm and projection weights, then the read's output norm (the ``rmsnorm``
    seam). SGLang's fused paths (the SM100 TMA kernel with the output norm folded in, the
    SP all-gather / reduce-scatter kernels) are not taken: the strict read declines them,
    which is SGLang's own fallback to the unfused read.
``rmsnorm``
    every ``RMSNorm`` module of the language model that runs as a module: the layer input
    and post-attention norms (the bank reads' output norms), the final norm, MLA's
    ``q_a_layernorm`` / ``kv_a_layernorm`` and the latent-MoE ``routed_expert_norm`` ->
    ``rl_engine._C.rmsnorm_forward`` (``canonical-rms-norm``). The bank's score norms are
    consumed as weights inside ``attn_res_mix``, as on the trainer.
``dsa_topk``
    ``DSATopKBackend.topk_func`` (the DSA indexer's top-2048) -> ``dsa_topk_select``
    (``stable-topk-cuda-dsa-k31``, ties to the larger index), request-local indices,
    ``-1`` where the picked score is ``-inf``. Strict mode sets
    ``SGLANG_DSA_FUSE_TOPK=0`` so the page-table transform runs after the selection
    instead of inside SGLang's fused top-k kernel. The indexer scores themselves stay
    SGLang's (items 15 / 17 / 19).
``logp``
    the selected-token logprob SGLang returns: ``Sampler.forward`` (output tokens, on
    ``logits / temperature``) and ``InputLogprobProcessor.forward`` (prompt tokens, on
    the raw logits, as SGLang returns them) -> the WS2 vocab-parallel operator
    (``cuda-vocab-parallel-logp-ws2``): the logits are split evenly over the TP group
    and the vocabulary into ``ARITH_PARAMS["logp_num_vocab_tiles"]`` global tiles, each
    rank reducing the tiles of its shard and the ``(max, sumexp)`` pairs merged in
    global tile order, so the result does not depend on the TP degree. The lm_head GEMM
    that produces the logits stays SGLang's (row 26). The sampler's top-logprobs
    (``top_logprobs_num``, Miles' score-centering candidates) and token-id logprobs
    come from the same WS2 normaliser: the ids are ``stable_topk_per_row_out`` over the
    FP32 ``logits / temperature`` (higher value first, equal bits to the larger id),
    each value ``z[id] - lse`` exactly as the selected-token logprob, so a candidate
    equal to the sampled token carries its logprob bit for bit. Prompt-token top /
    token-id logprobs, support-mode sampling logprobs and prefill-only scoring
    (``Sampler.compute_logprobs_only``) have no strict contract and are refused.

In ``noop_control`` every seam calls SGLang's op and still reports strict dispatch; the
offline recompute rejects it.
"""

from __future__ import annotations

import bisect
import logging
import os
from collections.abc import Callable
from typing import Any

import torch

from rl_engine.integrations.common import kimi_k31_strict_env as contract

logger = logging.getLogger(__name__)

#: the SeamContext of this process's strict model (one model per SGLang scheduler)
_ACTIVE: Any = None
#: native functions behind the class-level hooks, by hook name
_NATIVE: dict[str, Callable[..., Any]] = {}

#: bank score norms: weights of ``attn_res_mix``, never called as modules
SCORE_NORM_SUFFIXES = ("self_attention_res_norm", "mlp_res_norm", "output_attn_res_norm")


class StrictSeamError(RuntimeError):
    """A strict rollout seam was asked for something it has no contract for."""


def activate(ctx: Any) -> None:
    global _ACTIVE
    _ACTIVE = ctx


def active() -> Any:
    return _ACTIVE


def _bound(seam: str) -> Any:
    """The active context when it binds ``seam`` (a ``native`` override leaves it unbound)."""
    ctx = _ACTIVE
    return ctx if ctx is not None and seam in ctx.impls else None


def _kind(ctx: Any, label: str) -> str:
    return f"{ctx.kind()}-{label}"


# --------------------------------------------------------------------------- RMSNorm
def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``x * rsqrt(mean(x^2) + eps) * w`` on ``_C.rmsnorm_forward`` (FP32 math, one cast)."""
    from rl_engine.backends.extension import _C

    hidden = x.shape[-1]
    if weight.shape != (hidden,):
        raise StrictSeamError(
            f"strict RMSNorm weight must be [{hidden}], got {tuple(weight.shape)}"
        )
    y, _rstd = _C.rmsnorm_forward(
        x.reshape(-1, hidden).contiguous(), weight.contiguous(), float(eps)
    )
    return y.reshape(x.shape)


class RMSNormSeam:
    """``RMSNorm.forward`` of one module (bound on the instance)."""

    seam = "rmsnorm"

    def __init__(self, norm: Any, ctx: Any, label: str):
        self.norm = norm
        self.native_forward = norm.forward
        self.ctx = ctx
        self.label = label
        for attr in ("cast_x_before_out_mul", "override_orig_dtype", "variance_size_override"):
            if getattr(norm, attr, None):
                raise StrictSeamError(f"{label}: strict RMSNorm has no {attr} variant")

    def __call__(self, x: torch.Tensor, residual: Any = None, *args: Any, **kwargs: Any) -> Any:
        ctx = self.ctx
        if residual is not None or args or kwargs:
            # a fused residual add + norm: no strict contract (the K3.1 bank reads add
            # the residual themselves and call the plain norm)
            if ctx.strict:
                raise StrictSeamError(f"{self.label}: strict RMSNorm takes no fused residual add")
            return self.native_forward(x, residual, *args, **kwargs)
        if ctx.strict:
            out = rms_norm(x, self.norm.weight, self.norm.variance_epsilon)
        else:
            out = self.native_forward(x)
        ctx.ledger.bump(self.seam, ctx.path())
        kind = _kind(ctx, self.label)
        if ctx.capture.wants(self.seam, kind):
            ctx.capture.save(
                self.seam,
                kind,
                {
                    "x": x,
                    "weight": self.norm.weight,
                    "eps": float(self.norm.variance_epsilon),
                    "out": out,
                    "impl": ctx.impls[self.seam],
                    "mode": ctx.mode,
                },
            )
        return out


def norm_label(name: str) -> str:
    """Capture label of a norm: its role, not its layer (``input``, ``q_a``, ...)."""
    leaf = name.rsplit(".", 1)[-1]
    return {
        "input_layernorm": "input",
        "post_attention_layernorm": "post_attn",
        "q_a_layernorm": "q_a",
        "kv_a_layernorm": "kv_a",
        "routed_expert_norm": "latent",
        "norm": "final",
    }.get(leaf, leaf)


def install_rmsnorm_seams(model: torch.nn.Module, ctx: Any) -> int:
    """Bind every language-model ``RMSNorm`` that runs as a module (idempotent)."""
    from sglang.srt.layers.layernorm import RMSNorm

    count = 0
    for name, module in model.named_modules():
        if type(module) is not RMSNorm:
            continue
        if "vision" in name or name.endswith(SCORE_NORM_SUFFIXES):
            continue
        if not hasattr(module, "_rlk_seam"):
            seam = RMSNormSeam(module, ctx, norm_label(name))
            module.forward = seam
            module._rlk_seam = seam
        count += 1
    return count


def disable_fused_norm_paths(model: torch.nn.Module) -> None:
    """The latent MoE's all-reduce + RMSNorm kernels would apply the norm unbound."""
    from sglang.srt.models.kimi_k3 import KimiK3MoE

    for module in model.modules():
        if isinstance(module, KimiK3MoE):
            module.fuse_ar_norm = False
            module._gemm_ag_up_eligible = False


# --------------------------------------------------------------------------- AttnRes
class _AttnResContracts:
    def __init__(self) -> None:
        self._by_key: dict[tuple[int, float], Any] = {}

    def get(self, hidden: int, eps: float) -> Any:
        from rl_engine.contracts.operators.attn_res import AttnResContract

        key = (hidden, eps)
        if key not in self._by_key:
            self._by_key[key] = AttnResContract(hidden=hidden, eps=eps)
        return self._by_key[key]


_ATTN_RES_CONTRACTS = _AttnResContracts()


def _attn_res_forward(
    bank_self: Any,
    hidden_states: torch.Tensor,
    prefix_sum: torch.Tensor | None,
    score_proj: Any,
    score_norm: Any,
    out_norm: Any,
    rows: slice | None = None,
    write: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``AttnResidual.forward`` with the mix on ``attn_res_mix`` and an unfused output norm."""
    ctx = _bound("attn_res")
    native = _NATIVE["attn_res_forward"]
    if ctx is None:
        return native(
            bank_self, hidden_states, prefix_sum, score_proj, score_norm, out_norm, rows, write
        )
    if rows is None and bank_self.written_on_slice:
        raise RuntimeError(
            "a read of every row after a write of this rank's slice of them would "
            "aggregate stale snapshots"
        )
    nvb = bank_self.num_valid_blocks
    if nvb == 0:  # layer 0's attention read: nothing banked, the output norm alone
        assert prefix_sum is None
        if write:
            bank_self.write(hidden_states, rows)
        return out_norm(hidden_states), hidden_states
    block_residual = bank_self.block_residual if rows is None else bank_self.block_residual[rows]
    prefix = hidden_states if prefix_sum is None else prefix_sum + hidden_states
    banked = block_residual[:, :nvb, :].contiguous()
    hidden = prefix.shape[-1]
    eps = float(score_norm.variance_epsilon)
    if prefix.shape[0] == 0:
        mixed = prefix
    elif ctx.strict:
        from rl_engine.ops.norm.attn_res import attn_res_mix

        mixed = attn_res_mix(
            prefix.contiguous(),
            banked,
            score_norm.weight.contiguous(),
            score_proj.weight.reshape(hidden).contiguous(),
            contract=_ATTN_RES_CONTRACTS.get(hidden, eps),
            impl=ctx.impls["attn_res"],
        )
    else:
        # noop_control: SGLang's own pre-norm mixture (Triton score / softmax / mix)
        from sglang.srt.layers.attn_residual import aggregate_stream

        mixed = aggregate_stream(prefix, block_residual, nvb, score_proj, score_norm)
    ctx.ledger.bump("attn_res", ctx.path())
    kind = _kind(ctx, f"nvb{nvb}")
    if ctx.capture.wants("attn_res", kind):
        ctx.capture.save(
            "attn_res",
            kind,
            {
                "prefix": prefix,
                "bank": banked,
                "norm_weight": score_norm.weight,
                "proj_weight": score_proj.weight.reshape(hidden),
                "eps": eps,
                "out": mixed,
                "impl": ctx.impls["attn_res"],
                "mode": ctx.mode,
            },
        )
    normed = out_norm(mixed)
    if write:
        bank_self.write(prefix, rows)
    return normed, prefix


def _declined(name: str) -> Callable[..., Any]:
    """An SGLang fused bank kernel: ``None`` (SGLang's decline) under a strict model."""

    def declined(self: Any, *args: Any, **kwargs: Any) -> Any:
        ctx = _bound("attn_res")
        if ctx is None or not ctx.strict:
            return _NATIVE[name](self, *args, **kwargs)
        return None

    return declined


# --------------------------------------------------------------------------- DSA top-k
_DSA_CONTRACTS: dict[int, Any] = {}


def dsa_topk(
    score: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor, topk: int, impl: str
) -> torch.Tensor:
    """Request-local top-k indices of ``score [R, W]`` over ``[starts, ends)``; -1 pads."""
    from rl_engine.contracts.operators.dsa_topk import DSATopKContract
    from rl_engine.ops.attention.dsa_topk import dsa_topk_select

    if score.dtype != torch.float32:
        raise StrictSeamError(f"strict DSA top-k ranks FP32 scores, got {score.dtype}")
    if topk not in _DSA_CONTRACTS:
        _DSA_CONTRACTS[topk] = DSATopKContract(top_k=int(topk))
    local = dsa_topk_select(
        score.contiguous(), starts, ends, contract=_DSA_CONTRACTS[topk], impl=impl,
        check_ranges=False,
    )  # fmt: skip
    valid = local >= 0
    cols = torch.where(valid, local + starts.unsqueeze(1), torch.zeros_like(local))
    picked = score.gather(1, cols.long())
    return local.masked_fill(~valid | (picked == float("-inf")), -1)


def _topk_func(
    backend_self: Any,
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    row_starts: torch.Tensor | None = None,
) -> torch.Tensor:
    ctx = _bound("dsa_topk")
    native = _NATIVE["topk_func"]
    if ctx is None:
        return native(backend_self, score, lengths, topk, row_starts=row_starts)
    starts = (
        torch.zeros_like(lengths, dtype=torch.int32)
        if row_starts is None
        else row_starts.to(dtype=torch.int32)
    )
    ends = starts + lengths.to(torch.int32)
    if ctx.strict:
        out = dsa_topk(score, starts, ends, int(topk), ctx.impls["dsa_topk"])
    else:
        out = native(backend_self, score, lengths, topk, row_starts=row_starts)
    ctx.ledger.bump("dsa_topk", ctx.path())
    kind = _kind(ctx, "dsa")
    if ctx.capture.wants("dsa_topk", kind):
        ctx.capture.save(
            "dsa_topk",
            kind,
            {
                "score": score,
                "starts": starts,
                "ends": ends,
                "topk": int(topk),
                "out": out,
                "impl": ctx.impls["dsa_topk"],
                "mode": ctx.mode,
            },
        )
    return out


def unfuse_dsa_topk() -> None:
    """Top-k first, page-table transform after (SGLang's ``SGLANG_DSA_FUSE_TOPK=0`` path)."""
    os.environ["SGLANG_DSA_FUSE_TOPK"] = "0"
    try:
        from sglang.srt.environ import envs

        envs.SGLANG_DSA_FUSE_TOPK.set(False)
    except (ImportError, AttributeError):  # pragma: no cover - older SGLang
        pass


# --------------------------------------------------------------------------- logp
def _tp() -> tuple[int, int, Any]:
    """The ranks that hold the sampler's rows: SGLang's attention-TP group.

    Under DP attention (``attn_tp < tp``) the logits processor scatters the full-vocab logits
    back to each DP group's own rows, so DP groups sample different rows and only the
    attention-TP ranks of one DP group share ``z``; merging over the whole TP group mixes
    rows (the cross-rank preflight refuses it). Without DP attention the two groups are
    the same ranks.
    """
    from sglang.srt.distributed import parallel_state as ps

    getter = getattr(ps, "get_attn_tp_group", None) or ps.get_tp_group
    group = getter()
    return int(group.rank_in_group), int(group.world_size), group.device_group


_LOGP_VALIDATED = False


def selected_logp(z: torch.Tensor, ids: torch.Tensor, impl: str) -> torch.Tensor:
    """WS2 selected-token logprob of FP32 logits ``z [R, V]``; see :func:`ws2_logp`."""
    return ws2_logp(z, ids, impl)[0]


def ws2_logp(z: torch.Tensor, ids: torch.Tensor, impl: str) -> tuple[torch.Tensor, torch.Tensor]:
    """WS2 ``(selected-token logprob, logsumexp)`` of FP32 logits ``z [R, V]`` (every rank
    holds all of V).

    Each TP rank takes its even vocab shard; the op merges the global tiles' statistics
    over the TP group in global tile order, as the trainer's ``compute_log_probs`` does
    at its own TP (the WS2 result is TP-invariant for a fixed tile count). The op's
    host-side contract checks and its cross-rank preflight (an ``all_gather_object``)
    run on the first call of the process only: the contract is fixed per process.
    """
    global _LOGP_VALIDATED
    from rl_engine.contracts.operators.logprob import (
        LogprobContract,
        LogprobDType,
        LogprobRole,
        MaskSpec,
        ReductionSpec,
        ShardingSpec,
    )

    rows, vocab = z.shape
    if rows == 0:
        return z.new_empty(0), z.new_empty(0)
    rank, world, group = _tp()
    if vocab % world:
        raise StrictSeamError(f"vocab {vocab} does not split evenly over TP {world}")
    width = vocab // world
    tiles = int(contract.ARITH_PARAMS[contract.arith()]["logp_num_vocab_tiles"])
    spec = LogprobContract(
        role=LogprobRole.INFER,
        dtype=LogprobDType.FP32,
        mask=MaskSpec(num_tokens=rows, active_mask=(True,) * rows),
        sharding=ShardingSpec(
            tp_rank=rank,
            tp_world_size=world,
            vocab_shard_bounds=tuple((r * width, (r + 1) * width) for r in range(world)),
            real_vocab_size=vocab,
            padded_vocab_size=vocab,
        ),
        reduction=ReductionSpec(),
    )
    op = _logp_op(impl)
    selected, lse = op.apply(
        z[:, rank * width : (rank + 1) * width].contiguous(),
        ids.reshape(-1).long(),
        contract=spec,
        tp_group=group if world > 1 else None,
        num_vocab_tiles=tiles,
        validate=not _LOGP_VALIDATED,
    )
    _LOGP_VALIDATED = True
    return selected, lse


def top_logprobs(
    z: torch.Tensor, lse: torch.Tensor, k: int, impl: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(values FP32 [R, k], ids int64 [R, k])``: the ``k`` largest FP32 ``z`` per row by
    the stable top-k (``stable_topk_per_row_out`` for ``cuda``, its PyTorch golden for
    ``reference``; equal bits rank the larger id first), each value ``z[id] - lse`` as in
    the WS2 selected logprob. Every TP rank holds the same ``z`` and ``lse``, so every
    rank returns the same bytes."""
    from rl_engine.kernels.ops.pytorch.topk.stable_topk import MAX_TOP_K, stable_topk_per_row

    select: Callable[..., torch.Tensor]
    if impl == "cuda":
        from rl_engine.kernels.ops.cuda.topk.stable_topk import stable_topk_per_row_cuda

        select = stable_topk_per_row_cuda
    elif impl == "reference":
        select = stable_topk_per_row
    else:
        raise StrictSeamError(f"no strict top-logprob backend {impl!r}")

    rows, vocab = z.shape
    if not 0 < k <= min(MAX_TOP_K, vocab):
        raise StrictSeamError(f"strict top-logprobs: k {k} outside (0, {min(MAX_TOP_K, vocab)}]")
    starts = torch.zeros(rows, dtype=torch.int32, device=z.device)
    ends = torch.full((rows,), vocab, dtype=torch.int32, device=z.device)
    ids = select(z, starts, ends, k).long()
    return z.gather(1, ids) - lse[:, None], ids


def strict_token_ids_logprobs(
    z: torch.Tensor, lse: torch.Tensor, requested: list
) -> tuple[list[torch.Tensor], list[list[int]]]:
    """SGLang's decode layout: per row the logprobs of the requested ids (``z[id] - lse``),
    an empty tensor where a row requests none."""
    vocab = z.shape[1]
    vals: list[torch.Tensor] = []
    idxs: list[list[int]] = []
    for i, wanted in enumerate(requested):
        if not wanted:
            vals.append(z.new_empty((0,)))
            idxs.append([])
            continue
        if min(wanted) < 0 or max(wanted) >= vocab:
            raise StrictSeamError(f"strict token-id logprobs: an id outside [0, {vocab})")
        t = torch.tensor(wanted, dtype=torch.long, device=z.device)
        vals.append(z[i, t] - lse[i])
        idxs.append(list(wanted))
    return vals, idxs


_LOGP_OPS: dict[str, Any] = {}


def _logp_op(impl: str) -> Any:
    if impl not in _LOGP_OPS:
        if impl == "cuda":
            from rl_engine.backends.cuda.logprob.vocab_parallel_logp import (
                CudaVocabParallelLogprobOp,
            )

            _LOGP_OPS[impl] = CudaVocabParallelLogprobOp()
        elif impl == "reference":
            from rl_engine.reference.logprob.vocab_parallel_logp import VocabParallelLogprobOp

            _LOGP_OPS[impl] = VocabParallelLogprobOp()
        else:
            raise StrictSeamError(f"no strict logp backend {impl!r}")
    return _LOGP_OPS[impl]


def _logp_kind(ctx: Any, label: str) -> str:
    """``sample-w<v>`` (returned output tokens) / ``prompt-w<v>`` (input tokens): the
    sampler runs after the forward, so the forward kind is not known there."""
    return f"{label}-w{ctx.weight_version}"


def _save_logp(
    ctx: Any, label: str, z: torch.Tensor, ids: torch.Tensor, out: Any, **extra: Any
) -> None:
    kind = _logp_kind(ctx, label)
    if not ctx.capture.wants("logp", kind):
        return
    rank, world, _ = _tp()
    ctx.capture.save(
        "logp",
        kind,
        {
            **extra,
            "z": z,
            "ids": ids,
            "out": out,
            "tp_rank": rank,
            "tp_world": world,
            "num_vocab_tiles": int(contract.ARITH_PARAMS[contract.arith()]["logp_num_vocab_tiles"]),
            "impl": ctx.impls["logp"],
            "mode": ctx.mode,
        },
    )


def _return_original_logprob() -> bool:
    try:
        from sglang.srt.layers import sampler as sampler_mod
    except ImportError:
        return False
    return bool(getattr(sampler_mod, "SGLANG_RETURN_ORIGINAL_LOGPROB", False))


def _sampler_forward(
    sampler_self: Any,
    logits_output: Any,
    sampling_info: Any,
    return_logprob: bool,
    top_logprobs_nums: Any,
    token_ids_logprobs: Any,
    positions: torch.Tensor,
    *,
    logprob_logits: torch.Tensor | None = None,
) -> torch.Tensor:
    ctx = _bound("logp")
    native = _NATIVE["sampler_forward"]
    args = (logits_output, sampling_info, return_logprob, top_logprobs_nums, token_ids_logprobs,
            positions)  # fmt: skip
    if ctx is None or not return_logprob:
        return native(sampler_self, *args, logprob_logits=logprob_logits)
    top_nums = [int(k) for k in (top_logprobs_nums or ())]
    wanted_ids = list(token_ids_logprobs or ())
    if ctx.strict:
        if logprob_logits is not None:
            raise StrictSeamError("strict logp: watermarked logits have no strict contract")
        if getattr(sampling_info, "sampling_support_logprobs_capture_indices", None) is not None:
            raise StrictSeamError(
                "strict logp: support-mode sampling logprobs have no strict contract"
            )
        if _return_original_logprob():
            raise StrictSeamError("strict logp: SGLANG_RETURN_ORIGINAL_LOGPROB is not the contract")
        if sampling_info.has_custom_logit_processor:
            raise StrictSeamError("strict logp: custom logit processors have no strict contract")
    logits = logits_output.next_token_logits
    # the sampler scales and softmaxes the logits in place: take the contract's input first
    if sampling_info.is_all_greedy:
        z = logits.to(torch.float32, copy=True)
    else:
        z = logits.float() / sampling_info.temperatures
    ids = native(sampler_self, *args, logprob_logits=logprob_logits)
    max_k = max(top_nums, default=0)
    with_ids = any(t is not None for t in wanted_ids)
    if ctx.strict:
        selected, lse = ws2_logp(z, ids, ctx.impls["logp"])
        logits_output.next_token_logprobs = selected
        if max_k > 0:
            vals, top = top_logprobs(z, lse, max_k, ctx.impls["logp"])
            logits_output.next_token_top_logprobs_val = [
                vals[i, :k] for i, k in enumerate(top_nums)
            ]
            logits_output.next_token_top_logprobs_idx = [top[i, :k] for i, k in enumerate(top_nums)]
        if with_ids:
            (
                logits_output.next_token_token_ids_logprobs_val,
                logits_output.next_token_token_ids_logprobs_idx,
            ) = strict_token_ids_logprobs(z, lse, wanted_ids)
    ctx.ledger.bump("logp", ctx.path())
    extra: dict[str, Any] = {}
    if max_k > 0:
        extra.update(top_nums=top_nums, top_vals=list(logits_output.next_token_top_logprobs_val),
                     top_ids=list(logits_output.next_token_top_logprobs_idx))  # fmt: skip
    if with_ids:
        served_ids = list(logits_output.next_token_token_ids_logprobs_val)
        extra.update(token_ids_req=[list(t) if t else [] for t in wanted_ids],
                     token_ids_vals=served_ids)  # fmt: skip
    label = "sample_top" if extra else "sample"
    _save_logp(ctx, label, z, ids, logits_output.next_token_logprobs, **extra)
    return ids


def _compute_logprobs_only(
    sampler_self: Any,
    logits_output: Any,
    sampling_info: Any,
    top_logprobs_nums: Any,
    token_ids_logprobs: Any,
) -> Any:
    """Next-token top / token-id logprobs of a prefill-only request (no sampling): SGLang
    computes them from its own log-softmax, so strict mode refuses a request that asks
    for them. Without them SGLang returns nothing here (the prompt logprobs come from
    ``InputLogprobProcessor``, bound above), and the call passes through."""
    ctx = _bound("logp")
    wants = any(int(k) > 0 for k in (top_logprobs_nums or ())) or any(
        t is not None and len(t) > 0 for t in (token_ids_logprobs or ())
    )
    if ctx is not None and ctx.strict and wants:
        raise StrictSeamError(
            "strict logp: next-token top / token-id logprobs of prefill-only requests "
            "have no strict contract"
        )
    return _NATIVE["compute_logprobs_only"](
        sampler_self, logits_output, sampling_info, top_logprobs_nums, token_ids_logprobs
    )


def _input_logprob_forward(processor_self: Any, **kwargs: Any) -> Any:
    ctx = _bound("logp")
    native = _NATIVE["input_logprob_forward"]
    if ctx is None:
        return native(processor_self, **kwargs)
    md = kwargs["logits_metadata"]
    if ctx.strict and (md.extend_return_top_logprob or md.extend_token_ids_logprob):
        raise StrictSeamError(
            "strict logp: prompt-token top / token-id logprobs have no strict contract"
        )
    pruned = kwargs["pruned_states"]
    indices = kwargs["input_logprob_indices"]
    indices_cpu = [int(i) for i in md.input_logprob_indices_cpu]
    targets = md.extend_input_logprob_token_ids_gpu
    get_logits = kwargs["get_logits_fn"]
    row_bytes = pruned.stride(0) * pruned.element_size()
    pieces: list[tuple[torch.Tensor | None, torch.Tensor, torch.Tensor | None]] = []

    def logits_fn(chunk_states: torch.Tensor, *args: Any, **kw: Any) -> torch.Tensor:
        out = get_logits(chunk_states, *args, **kw)
        start = (chunk_states.data_ptr() - pruned.data_ptr()) // row_bytes
        end = start + chunk_states.shape[0]
        lo = bisect.bisect_left(indices_cpu, start)
        hi = bisect.bisect_left(indices_cpu, end)
        z = out[indices[lo:hi] - start].float()
        ids = targets[lo:hi]
        lp = selected_logp(z, ids, ctx.impls["logp"]) if ctx.strict else None
        pieces.append(
            (z if ctx.capture.wants("logp", _logp_kind(ctx, "prompt")) else None, ids, lp)
        )
        return out

    result, sampled = native(processor_self, **{**kwargs, "get_logits_fn": logits_fn})
    if ctx.strict:
        strict = torch.cat([p[2] for p in pieces if p[2] is not None]) if pieces else None
        served = result.token_logprobs
        if strict is not None and served is not None and served.device.type == "cpu":
            strict = strict.cpu()
        result.token_logprobs = strict
    ctx.ledger.bump("logp", ctx.path())
    served = result.token_logprobs
    if served is not None and result.input_copy_done is not None:
        result.input_copy_done.synchronize()  # SGLang's pinned D2H copy of the served values
    offset = 0
    for z, ids, _ in pieces:
        n = ids.shape[0]
        if z is not None and served is not None:
            _save_logp(ctx, "prompt", z, ids, served[offset : offset + n])
        offset += n
    return result, sampled


# --------------------------------------------------------------------------- install
def install_class_hooks() -> None:
    """Hook SGLang's classes once per process; the hooks act only while a model is active."""
    if _NATIVE:
        return
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
    from sglang.srt.layers.attn_residual import AttnResidual
    from sglang.srt.layers.logprob_processor import InputLogprobProcessor
    from sglang.srt.layers.sampler import Sampler

    _NATIVE["attn_res_forward"] = AttnResidual.forward
    _NATIVE["forward_sp_all_gather"] = AttnResidual.forward_sp_all_gather
    _NATIVE["forward_sp_reduce_scatter"] = AttnResidual.forward_sp_reduce_scatter
    _NATIVE["topk_func"] = DSATopKBackend.topk_func
    _NATIVE["sampler_forward"] = Sampler.forward
    _NATIVE["compute_logprobs_only"] = Sampler.compute_logprobs_only
    _NATIVE["input_logprob_forward"] = InputLogprobProcessor.forward
    AttnResidual.forward = _attn_res_forward
    AttnResidual.forward_sp_all_gather = _declined("forward_sp_all_gather")
    AttnResidual.forward_sp_reduce_scatter = _declined("forward_sp_reduce_scatter")
    DSATopKBackend.topk_func = _topk_func
    Sampler.forward = _sampler_forward
    Sampler.compute_logprobs_only = _compute_logprobs_only
    InputLogprobProcessor.forward = _input_logprob_forward


__all__ = [
    "RMSNormSeam",
    "SCORE_NORM_SUFFIXES",
    "StrictSeamError",
    "activate",
    "active",
    "disable_fused_norm_paths",
    "dsa_topk",
    "install_class_hooks",
    "install_rmsnorm_seams",
    "norm_label",
    "rms_norm",
    "selected_logp",
    "strict_token_ids_logprobs",
    "top_logprobs",
    "unfuse_dsa_topk",
    "ws2_logp",
]
