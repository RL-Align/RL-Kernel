# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 output chain ``AttnRes mix -> RMSNorm -> LM head -> selected logp`` with switches.

RFC #924 item 51 (``ablation_attnres_logp``). The chain of NeMo AutoModel ``kimi_k3``::

    out    = attn_res_mix(h, blocks, output_attn_res_norm, output_attn_res_proj)
    x      = RMSNorm(out) * norm_weight
    logits = lm_head(x)
    logp   = log_softmax(logits)[token]

Every stage has a strict implementation (all reused from the repo, nothing is re-derived) and a
native one, selected by :class:`ChainConfig`; the #230 one-factor-at-a-time ablation flips one
switch at a time (``rl_engine.contracts.diagnostics.k31_attnres_logp``).

New here: ``attn_res_norm_fused`` (fused mix + norm, bit-identical to the unfused strict pair,
``csrc/cuda/norm/attn_res_norm.cu``) and ``strict_rmsnorm`` (autograd wrapper of the repo's
batch-invariant ``_C.rmsnorm_forward`` / ``rmsnorm_backward_dx``; ``d_weight`` is the left fold
of the per-token rows, ``attn_res_reduce_rows`` = ``reduce_rows_fp32``).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Optional

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from rl_engine.contracts.operators.attn_res import AttnResContract
from rl_engine.ops.norm.attn_res import attn_res_mix

__all__ = [
    "ChainConfig",
    "ChainOutput",
    "attn_res_norm_fused",
    "attn_res_norm_unfused",
    "chain_forward",
    "native_rmsnorm",
    "nemo_attn_res_eager",
    "strict_rmsnorm",
]

ATTNRES_IMPLS = ("strict", "nemo_eager", "nemo_triton")
NORM_IMPLS = ("strict", "native")
LM_HEAD_IMPLS = ("det", "cublas")
LOGP_IMPLS = ("strict", "native")


def _C():
    from rl_engine.backends.extension import _C as ext

    return ext


# ------------------------------------------------------------------------------ strict norm
class _StrictRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        y, rstd = _C().rmsnorm_forward(x, weight, float(eps))
        ctx.save_for_backward(x, weight, rstd)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        x, weight, rstd = ctx.saved_tensors
        dy = grad_out.to(x.dtype).contiguous()
        dx = _C().rmsnorm_backward_dx(dy, x, weight, rstd)
        dw = None
        if ctx.needs_input_grad[1]:
            rows = dy.float() * x.float() * rstd.float().unsqueeze(-1)
            from rl_engine.backends.cuda.norm.attn_res import backend

            dw = backend().attn_res_reduce_rows(rows.contiguous()).to(weight.dtype)
        return dx, dw, None


def strict_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Strict (row-local, fixed-tree) RMSNorm ``x * rsqrt(mean(x^2) + eps) * weight`` ([T, H])."""
    if x.dim() != 2 or weight.dim() != 1 or x.size(1) != weight.size(0):
        raise ValueError("strict_rmsnorm expects x [T, H] and weight [H]")
    if not (x.is_cuda and x.is_contiguous() and weight.is_contiguous()):
        raise ValueError("strict_rmsnorm requires contiguous CUDA tensors")
    return _StrictRMSNorm.apply(x, weight, eps)


def native_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """The framework RMSNorm (``torch.nn.functional.rms_norm``)."""
    return F.rms_norm(x, (x.size(-1),), weight, eps)


# ---------------------------------------------------------------------------- native AttnRes
def nemo_attn_res_eager(prefix, block, norm_weight, proj_weight, eps):
    """NeMo AutoModel ``_attn_res_core`` evaluated eagerly (the ``native`` AttnRes)."""
    values = torch.cat((block, prefix.unsqueeze(1)), dim=1)
    v32 = values.float()
    variance = v32.pow(2).mean(-1, keepdim=True)
    keys = v32 * torch.rsqrt(variance + eps)
    score_weight = norm_weight.float() * proj_weight.float()
    probabilities = (keys * score_weight).sum(-1).softmax(-1)
    return (probabilities.unsqueeze(-1) * v32).sum(dim=1).to(values.dtype)


def nemo_attn_res_triton(prefix, block, norm_weight, proj_weight, eps):
    """NeMo AutoModel's Triton AttnRes kernel (``benchmarks/_nemo_attn_res_triton.py``)."""
    from benchmarks._nemo_attn_res_triton import AttnResTritonFunction

    return AttnResTritonFunction.apply(prefix, block, norm_weight, proj_weight, eps)


# -------------------------------------------------------------------------- fused mix + norm
def _fused_backend():
    from rl_engine.backends.cuda.norm.attn_res_norm import backend

    return backend()


def _fused_forward(prefix, block, mix_nw, mix_pw, norm_weight, eps_mix, eps_norm):
    sw = mix_nw.float() * mix_pw.float()
    y = torch.empty_like(prefix)
    _fused_backend().attn_res_norm_fwd(
        prefix, block, sw, norm_weight.float().contiguous(), eps_mix, eps_norm, y
    )
    return y


class _AttnResNormFused(torch.autograd.Function):
    @staticmethod
    def forward(ctx, prefix, block, mix_nw, mix_pw, norm_weight, contract, eps_norm):
        ctx.save_for_backward(prefix, block, mix_nw, mix_pw, norm_weight)
        ctx.contract = contract
        ctx.eps_norm = eps_norm
        return _fused_forward(prefix, block, mix_nw, mix_pw, norm_weight, contract.eps, eps_norm)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        # Forward-only fusion: the backward replays the unfused strict pair (the fused forward is
        # bit-identical to it, so the replayed activations are the forward's) and differentiates
        # through it, so every gradient is bitwise the unfused path's.
        saved = ctx.saved_tensors
        with torch.enable_grad():
            leaves = [
                t.detach().requires_grad_(ctx.needs_input_grad[i]) for i, t in enumerate(saved)
            ]
            y = attn_res_norm_unfused(*leaves, contract=ctx.contract, eps_norm=ctx.eps_norm)
            wanted = [t for t in leaves if t.requires_grad]
            grads = torch.autograd.grad(y, wanted, grad_out.contiguous()) if wanted else ()
        it = iter(grads)
        res = [next(it) if t.requires_grad else None for t in leaves]
        return (*res, None, None)


def attn_res_norm_unfused(
    prefix, block, mix_nw, mix_pw, norm_weight, *, contract: AttnResContract, eps_norm: float
):
    """Strict ``attn_res_mix`` then strict RMSNorm (the reference of the fused kernel)."""
    out = attn_res_mix(prefix, block, mix_nw, mix_pw, contract=contract)
    return strict_rmsnorm(out, norm_weight, eps_norm)


def attn_res_norm_fused(
    prefix, block, mix_nw, mix_pw, norm_weight, *, contract: AttnResContract, eps_norm: float
):
    """Fused strict AttnRes mix + RMSNorm, bit-identical to :func:`attn_res_norm_unfused`.

    ``prefix [T, H]``, ``block [T, k, H]`` (bf16/fp16/fp32, contiguous, same dtype), ``mix_nw`` /
    ``mix_pw`` / ``norm_weight`` ``[H]``. ``out`` is never written to HBM. Backward replays the
    unfused strict pair (see ``_AttnResNormFused``). Fails closed (``ValueError``) on bad inputs.
    """
    if not isinstance(contract, AttnResContract):
        raise ValueError("contract must be an AttnResContract")
    contract.validate(prefix, block, mix_nw, mix_pw)
    if not prefix.is_cuda or torch.version.hip is not None:
        raise ValueError("attn_res_norm_fused requires CUDA tensors (no ROCm build)")
    if not (isinstance(eps_norm, float) and eps_norm >= 0.0 and eps_norm < float("inf")):
        raise ValueError("eps_norm must be a finite float >= 0")
    if norm_weight.shape != (prefix.shape[1],) or norm_weight.device != prefix.device:
        raise ValueError("norm_weight must be [H] on the input device")
    if norm_weight.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError("norm_weight must be FP32, BF16 or FP16")
    for name, t in (
        ("prefix_sum", prefix),
        ("block_residual", block),
        ("mix_norm_weight", mix_nw),
        ("mix_proj_weight", mix_pw),
        ("norm_weight", norm_weight),
    ):
        if not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if prefix.shape[1] > 32768:
        raise ValueError("attn_res_norm_fused supports hidden <= 32768")
    return _AttnResNormFused.apply(
        prefix, block, mix_nw, mix_pw, norm_weight, contract, float(eps_norm)
    )


# ----------------------------------------------------------------------------------- the chain
@dataclass(frozen=True)
class ChainConfig:
    """One implementation per stage; the defaults are the all-strict row A0."""

    attnres: str = "strict"  # strict | nemo_eager | nemo_triton
    norm: str = "strict"  # strict | native
    lm_head: str = "det"  # det | cublas
    logp: str = "strict"  # strict | native
    fuse_attn_norm: bool = False  # fused mix + norm kernel (strict only)
    fuse_linear_logp: bool = False  # fused LM head + logp (strict only; logits not materialised)
    name: str = field(default="", compare=False)

    def __post_init__(self) -> None:
        for field_name, allowed in (
            ("attnres", ATTNRES_IMPLS),
            ("norm", NORM_IMPLS),
            ("lm_head", LM_HEAD_IMPLS),
            ("logp", LOGP_IMPLS),
        ):
            if getattr(self, field_name) not in allowed:
                raise ValueError(f"{field_name} must be one of {allowed}")
        if self.fuse_attn_norm and (self.attnres, self.norm) != ("strict", "strict"):
            raise ValueError("fuse_attn_norm requires strict AttnRes and strict norm")
        if self.fuse_linear_logp and (self.lm_head, self.logp) != ("det", "strict"):
            raise ValueError("fuse_linear_logp requires the det LM head and strict logp")

    def with_(self, **kw) -> "ChainConfig":
        return replace(self, **kw)


@dataclass
class ChainOutput:
    out: Optional[torch.Tensor]  # None when the mix + norm are fused
    x: torch.Tensor
    logits: Optional[torch.Tensor]  # None when the LM head + logp are fused
    logp: torch.Tensor


@lru_cache(maxsize=None)
def _lm_head_op():
    from rl_engine.backends.cuda.embedding.lm_head import SM90LMHeadOp

    return SM90LMHeadOp()


@lru_cache(maxsize=None)
def _logp_op():
    from rl_engine.backends.cuda.logprob.batch_invariant_logp import BatchInvariantLogpSM90Op

    return BatchInvariantLogpSM90Op()


def _lm_head(cfg: ChainConfig, x, weight):
    if cfg.lm_head == "cublas":
        return F.linear(x, weight).float()
    return _lm_head_op().forward_fp32(x, weight)


def _logp(cfg: ChainConfig, logits, targets):
    if cfg.logp == "native":
        return torch.log_softmax(logits.float(), dim=-1).gather(-1, targets[:, None])[:, 0]

    return _logp_op().apply(logits, targets)


def chain_forward(
    cfg: ChainConfig,
    params: dict,
    prefix: torch.Tensor,
    block: torch.Tensor,
    targets: torch.Tensor,
    *,
    contract: AttnResContract,
    eps_norm: float,
) -> ChainOutput:
    """Run the chain for ``prefix [T, H]``, ``block [T, k, H]`` and ``targets [T]``.

    ``params``: ``mix_nw`` / ``mix_pw`` (``output_attn_res_norm`` / ``_proj``), ``norm_weight``,
    ``lm_head`` ``[V, H]``. Autograd-capable; wrap in ``torch.no_grad()`` for rollout.
    """
    mix_nw, mix_pw, norm_w, head = (
        params["mix_nw"],
        params["mix_pw"],
        params["norm_weight"],
        params["lm_head"],
    )
    out = None
    if cfg.fuse_attn_norm:
        x = attn_res_norm_fused(
            prefix, block, mix_nw, mix_pw, norm_w, contract=contract, eps_norm=eps_norm
        )
    else:
        if cfg.attnres == "strict":
            out = attn_res_mix(prefix, block, mix_nw, mix_pw, contract=contract)
        elif cfg.attnres == "nemo_eager":
            out = nemo_attn_res_eager(prefix, block, mix_nw, mix_pw, contract.eps)
        else:
            out = nemo_attn_res_triton(prefix, block, mix_nw, mix_pw, contract.eps)
        x = (
            strict_rmsnorm(out.contiguous(), norm_w, eps_norm)
            if cfg.norm == "strict"
            else native_rmsnorm(out, norm_w, eps_norm)
        )
    if cfg.fuse_linear_logp:
        from rl_engine.backends.cuda.logprob.linear_logp import sm90_deterministic_linear_logp

        logp, _ = sm90_deterministic_linear_logp(x, head, targets)
        return ChainOutput(out, x, None, logp)
    logits = _lm_head(cfg, x, head)
    return ChainOutput(out, x, logits, _logp(cfg, logits, targets))
