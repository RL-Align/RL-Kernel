# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Rollout seams of the ARITH v2 KDA groups item 39 binds on the trainer (#1003).

``kda_conv``
    the KDA q/k/v depthwise short conv + SiLU: ``KDAAttnBackend._convolve_prefill``
    (packed extend, initial state where the request has a prefix) and the module-level
    ``causal_conv1d_update`` of the KDA backend (decode) -> #983's
    ``kda_short_conv`` / ``kda_short_conv_decode_`` (``k31-kda-short-conv-v1``) with
    SGLang's FP32 conv weights. SGLang keeps its conv-state pool, laid out
    ``[slots, K - 1, C]`` and handed to the conv as the ``[slots, C, K - 1]`` view; the
    seam gathers the request rows into the op's contiguous BF16 ``[N, C, K - 1]``, runs
    the op and scatters the new state back. A CUDA-graph pad row carries slot ``-1``
    (SGLang's ``PAD_SLOT_ID``, which its own kernels skip). Under Python indexing ``-1``
    is the pool's last row, a live slot: SGLang reserves row 0 as the dummy target and
    hands out ``1 .. size``. The seam therefore reads pad rows from row 0 and writes row
    0's own bytes back, so a pad never touches a live slot. #983 makes chunked prefill
    + decode equal a one-shot prefill bit for bit, which is what the trainer runs.
``kda_norm``
    the KDA output norm, ``KimiK3`` ``o_norm`` (``FusedRMSNormGated``, sigmoid gate) ->
    ``rmsnorm_gated_cuda(..., activation="sigmoid")`` (``rmsnorm-gated-sigmoid-cuda-v1``),
    per row ``x * rstd * w * sigmoid(g)`` in FP32 with one cast, the trainer's op.
"""

from __future__ import annotations

from typing import Any

import torch

from .contract_seams import StrictSeamError, _bound, _kind

_NATIVE: dict[str, Any] = {}


#: the only backend these seams run (``golden`` overrides are refused at install)
STRICT_BACKEND = "cuda"


def check_backends(impls: dict[str, str]) -> None:
    for seam in ("kda_conv", "kda_norm"):
        if seam in impls and impls[seam] != STRICT_BACKEND:
            raise StrictSeamError(
                f"the SGLang {seam} seam runs {STRICT_BACKEND} only, got {impls[seam]}"
            )


# --------------------------------------------------------------------------- KDA conv
def _check_conv(weight: torch.Tensor, bias: Any, pool_view: torch.Tensor) -> torch.Tensor:
    if bias is not None:
        raise StrictSeamError("strict KDA short conv has no bias")
    if pool_view.dtype != torch.bfloat16:
        raise StrictSeamError(
            f"strict KDA short conv keeps BF16 conv states, SGLang's pool is {pool_view.dtype} "
            "(SGLANG_MAMBA_CONV_DTYPE)"
        )
    if weight.dtype != torch.float32:
        raise StrictSeamError(
            f"strict KDA short conv takes the FP32 checkpoint conv weights, got {weight.dtype}"
        )
    return weight


def conv_prefill(
    x: torch.Tensor,
    weight: torch.Tensor,
    seq_lens: list[int],
    pool_view: torch.Tensor,
    slots: torch.Tensor,
    has_initial: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(y, initial_state, final_state)`` of a packed extend; writes the final state."""
    from rl_engine.ops.linear_attn.k31_short_conv import kda_short_conv

    cu = torch.tensor([0, *torch.tensor(seq_lens).cumsum(0).tolist()], dtype=torch.int32)
    init = pool_view[slots].contiguous()
    init = torch.where(has_initial.to(init.device).view(-1, 1, 1), init, torch.zeros_like(init))
    y, fin = kda_short_conv(x.contiguous(), weight.contiguous(), cu, init)
    pool_view[slots] = fin
    return y, init, fin


def conv_decode(
    x: torch.Tensor, weight: torch.Tensor, pool_view: torch.Tensor, slots: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(y, state_before, state_after)`` of one decode token per row; writes the state
    of live rows only (``slots >= 0``). Pad rows (slot ``-1``) read SGLang's dummy row 0
    and leave it as it was; their outputs are discarded by SGLang."""
    from rl_engine.ops.linear_attn.k31_short_conv import kda_short_conv_decode_

    live = slots >= 0
    safe = pad_safe(slots)
    before = pool_view[safe].contiguous()
    state = before.clone()
    rows = torch.arange(x.shape[0], dtype=torch.int64, device=x.device)
    y = kda_short_conv_decode_(x.contiguous(), weight.contiguous(), state, rows,
                               check_slots=False)  # fmt: skip
    pool_view[safe] = torch.where(live.view(-1, 1, 1), state, before)
    return y, before, state


def pad_safe(slots: torch.Tensor) -> torch.Tensor:
    """Slot ``-1`` (a CUDA-graph pad row) -> SGLang's reserved dummy row 0; no host sync."""
    return torch.where(slots >= 0, slots, torch.zeros_like(slots))


def _save_conv(ctx: Any, label: str, payload: dict[str, Any]) -> None:
    kind = _kind(ctx, label)
    if ctx.capture.wants("kda_conv", kind):
        ctx.capture.save("kda_conv", kind,
                         {**payload, "impl": ctx.impls["kda_conv"], "mode": ctx.mode})  # fmt: skip


def _convolve_prefill(backend_self, layer, forward_batch, mixed_qkv, conv_states, cache_indices):
    ctx = _bound("kda_conv")
    native = _NATIVE.get("convolve_prefill")
    if ctx is None:
        return native(backend_self, layer, forward_batch, mixed_qkv, conv_states, cache_indices)
    weight = _check_conv(layer.conv_weights, layer.bias, conv_states)
    seq_lens = [int(n) for n in forward_batch.extend_seq_lens_cpu]
    slots = cache_indices[: len(seq_lens)].to(torch.int64)
    has_initial = forward_batch.extend_prefix_lens[: len(seq_lens)] > 0
    if ctx.strict:
        y, init, fin = conv_prefill(mixed_qkv, weight, seq_lens, conv_states, slots, has_initial)
    else:
        init = conv_states[slots].contiguous()
        init = torch.where(has_initial.to(init.device).view(-1, 1, 1), init, torch.zeros_like(init))
        y = native(backend_self, layer, forward_batch, mixed_qkv, conv_states, cache_indices)
        fin = conv_states[slots].contiguous()
    ctx.ledger.bump("kda_conv", ctx.path())
    _save_conv(ctx, "extend", {"x": mixed_qkv, "weight": weight, "seq_lens": seq_lens,
                               "state_before": init, "state_after": fin, "out": y})  # fmt: skip
    return y


def _conv_update(x, conv_state, weight, bias=None, activation=None, conv_state_indices=None,
                 **kwargs):  # fmt: skip
    ctx = _bound("kda_conv")
    native = _NATIVE.get("causal_conv1d_update")
    if ctx is None:
        return native(x, conv_state, weight, bias, activation=activation,
                      conv_state_indices=conv_state_indices, **kwargs)  # fmt: skip
    if ctx.strict and (activation not in ("silu", "swish") or kwargs or x.ndim != 2):
        raise StrictSeamError("strict KDA short conv decode: SiLU, one token per row only")
    _check_conv(weight, bias, conv_state)
    slots = conv_state_indices.to(torch.int64)
    if ctx.strict:
        y, before, after = conv_decode(x, weight, conv_state, slots)
    else:
        before = conv_state[pad_safe(slots)].contiguous()
        y = native(x, conv_state, weight, bias, activation=activation,
                   conv_state_indices=conv_state_indices, **kwargs)  # fmt: skip
        after = conv_state[pad_safe(slots)].contiguous()
    ctx.ledger.bump("kda_conv", ctx.path())
    _save_conv(ctx, "decode", {"x": x, "weight": weight, "slots": slots,
                               "state_before": before, "state_after": after, "out": y})  # fmt: skip
    return y


# --------------------------------------------------------------------------- KDA norm
def gated_norm(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float):
    from rl_engine.backends.cuda.norm.rmsnorm import rmsnorm_gated_cuda

    hidden = x.shape[-1]
    if gate.shape[-1] != hidden or gate.numel() != x.numel() or weight.shape != (hidden,):
        raise StrictSeamError(
            f"strict KDA gated norm: x {tuple(x.shape)}, gate {tuple(gate.shape)}, "
            f"weight {tuple(weight.shape)}"
        )
    y = rmsnorm_gated_cuda(x.reshape(-1, hidden).contiguous(), weight.contiguous(),
                           gate.reshape(-1, hidden).contiguous(), eps=float(eps),
                           activation="sigmoid")  # fmt: skip
    return y.reshape(x.shape)


class KDANormSeam:
    """``FusedRMSNormGated.forward`` of one KDA layer's ``o_norm`` (bound on the instance)."""

    seam = "kda_norm"

    def __init__(self, norm: Any, ctx: Any, label: str):
        if norm.activation != "sigmoid" or norm.weight is None or norm.bias is not None:
            raise StrictSeamError(f"{label}: strict KDA gated norm is affine, sigmoid, no bias")
        self.norm, self.native_forward, self.ctx, self.label = norm, norm.forward, ctx, label

    def __call__(self, x, g, residual=None, prenorm=False, residual_in_fp32=False):
        ctx = self.ctx
        if residual is not None or prenorm or residual_in_fp32:
            if ctx.strict:
                raise StrictSeamError(f"{self.label}: strict KDA gated norm takes no residual")
            return self.native_forward(x, g, residual, prenorm, residual_in_fp32)
        if ctx.strict:
            out = gated_norm(x, g, self.norm.weight, self.norm.eps)
        else:
            out = self.native_forward(x, g)
        ctx.ledger.bump(self.seam, ctx.path())
        kind = _kind(ctx, self.label)
        if ctx.capture.wants(self.seam, kind):
            ctx.capture.save(self.seam, kind, {
                "x": x, "gate": g, "weight": self.norm.weight, "eps": float(self.norm.eps),
                "out": out, "impl": ctx.impls[self.seam], "mode": ctx.mode,
            })  # fmt: skip
        return out


def install_kda_norm_seams(model: torch.nn.Module, ctx: Any) -> int:
    count = 0
    for name, module in model.named_modules():
        if type(module).__name__ != "FusedRMSNormGated" or not name.endswith(".o_norm"):
            continue
        if not hasattr(module, "_rlk_seam"):
            seam = KDANormSeam(module, ctx, "o_norm")
            module.forward = seam
            module._rlk_seam = seam
        count += 1
    return count


def install_class_hooks() -> None:
    if _NATIVE:
        return
    from sglang.srt.layers.attention.linear import kda_backend

    _NATIVE["convolve_prefill"] = kda_backend.KDAAttnBackend._convolve_prefill
    _NATIVE["causal_conv1d_update"] = kda_backend.causal_conv1d_update
    kda_backend.KDAAttnBackend._convolve_prefill = _convolve_prefill
    kda_backend.causal_conv1d_update = _conv_update
