# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 selected-token logp over the LM head, ``k31-selected-logp-v1`` (RFC #924 item 26).

One entry for the trainer recompute and the rollout, at any supported TP degree::

    logp, lse = k31_selected_logp(hidden, lm_head_weight_shard, target_ids,
                                  contract=contract, temperature=None, tp_group=None)

Forward: the SM90 fused linear-logp kernel (``_C.fused_linear_logp_sm90_split_partials``)
computes FP32 logits from the BF16 operands and the per-split online-softmax partials of
the shard; the partials are all-gathered (transport only) and folded in global split order
(``_C.fused_linear_logp_sm90_combine``). At TP = 1 this is byte-identical to
``sm90_deterministic_linear_logp`` (the strict logp of the item 27/28 chains). Every TP
degree in ``contract.supported_tp_sizes`` gives the same bytes, and each row is computed
alone, so decode equals prefill.

Backward: ``dL/dhidden`` is computed in chunks of ``contract.backward_row_chunk`` rows,
zero-padded to that size, so its GEMM has one shape and a token's gradient does not depend
on its batch; the logits are recomputed by the forward kernel (same bytes), and ``dz`` is
formed as in ``rl_engine.reference.logprob.k31_selected_logp.backward_dz``. Under TP the FP32
partial ``dL/dhidden`` is summed over ranks in rank order (fixed per TP degree, not across
degrees). ``dL/dW`` is computed only when the LM head requires grad (it is frozen under LoRA):
it keeps ``dz`` for the batch (``[n, vocab / TP]`` BF16) and runs one FP32-accumulating GEMM
over the tokens, deterministic but, as any sum over tokens, dependent on the batch. The LSE
output carries no gradient. The FP32-output BF16 GEMMs need ``torch.mm(..., out_dtype=)``
(PyTorch >= 2.8); older versions fail closed instead of switching arithmetic.

Targets equal to ``contract.ignore_index`` are inactive: logp 0, zero gradient.
"""

from __future__ import annotations

import contextlib
from typing import Any

import torch
from torch import Tensor

from rl_engine.contracts.operators.selected_logp import (
    K31SelectedLogpContract,
    SelectedLogpContractError,
)

_SYMBOLS = ("fused_linear_logp_sm90_split_partials", "fused_linear_logp_sm90_combine")


def _ext():
    from rl_engine.backends.extension import _C, _EXT_AVAILABLE

    missing = [name for name in _SYMBOLS if not (_EXT_AVAILABLE and hasattr(_C, name))]
    if missing:
        raise RuntimeError(
            f"k31_selected_logp needs {missing} in rl_engine._C (build with the SM90 kernels)"
        )
    return _C


def _tp(tp_group: Any) -> tuple[int, int]:
    if tp_group is None:
        return 1, 0
    import torch.distributed as dist

    return dist.get_world_size(group=tp_group), dist.get_rank(group=tp_group)


@contextlib.contextmanager
def _pinned_matmul_flags():
    """Backward GEMM bytes must not depend on global precision switches."""
    m = torch.backends.cuda.matmul
    saved = m.allow_bf16_reduced_precision_reduction
    m.allow_bf16_reduced_precision_reduction = False
    try:
        yield
    finally:
        m.allow_bf16_reduced_precision_reduction = saved


_MM_OUT_DTYPE: bool | None = None


def _require_mm_out_dtype(device: torch.device) -> None:
    """The backward GEMMs accumulate BF16 operands into an FP32 output (PyTorch >= 2.8)."""
    global _MM_OUT_DTYPE
    if _MM_OUT_DTYPE is None:
        a = torch.zeros(1, 1, dtype=torch.bfloat16, device=device)
        try:
            torch.mm(a, a, out_dtype=torch.float32)
            _MM_OUT_DTYPE = True
        except TypeError:
            _MM_OUT_DTYPE = False
    if not _MM_OUT_DTYPE:
        raise SelectedLogpContractError(
            "the k31-selected-logp-v1 backward needs torch.mm(..., out_dtype=torch.float32) "
            f"(PyTorch >= 2.8); this is torch {torch.__version__}"
        )


def _temperature(temperature: Any, n: int, device: torch.device) -> Tensor | None:
    if temperature is None:
        return None
    if isinstance(temperature, (int, float)) and not isinstance(temperature, bool):
        if not temperature > 0:
            raise SelectedLogpContractError(f"temperature must be positive, got {temperature}")
        if float(temperature) == 1.0:
            return None
        return torch.full((n,), float(temperature), dtype=torch.float32, device=device)
    if not isinstance(temperature, Tensor):
        raise SelectedLogpContractError("temperature must be a float or a tensor")
    t = temperature.to(device=device, dtype=torch.float32).reshape(-1)
    if t.numel() == 1:
        t = t.expand(n)
    if t.numel() != n:
        raise SelectedLogpContractError("temperature must be a scalar or one value per token")
    if n and not bool((t > 0).all().item()):
        raise SelectedLogpContractError("temperature must be positive")
    return t.contiguous()


def _partials(h: Tensor, w: Tensor, t: Tensor, start: int, n_split: int, temp, logits=False):
    return _ext().fused_linear_logp_sm90_split_partials(
        h, w, t, int(start), int(n_split), temp, -1, bool(logits)
    )


def _forward(h, w, t, temp, *, start, n_split, tp, tp_group) -> tuple[Tensor, Tensor]:
    m, s, zt = _partials(h, w, t, start, n_split, temp)[:3]
    if tp > 1:
        import torch.distributed as dist

        local = torch.stack((m, s, zt)).contiguous()  # [3, n_split, n]
        gathered = torch.empty((tp, *local.shape), dtype=local.dtype, device=local.device)
        dist.all_gather_into_tensor(gathered, local, group=tp_group)
        m, s, zt = gathered.permute(1, 0, 2, 3).reshape(3, tp * n_split, -1).unbind(0)
    logp, lse = _ext().fused_linear_logp_sm90_combine(m, s, zt)
    return logp, lse


class _K31SelectedLogp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, w, t, active, temp, start, n_split, tp, tp_group, chunk):
        logp, lse = _forward(h, w, t, temp, start=start, n_split=n_split, tp=tp, tp_group=tp_group)
        logp = torch.where(active, logp, torch.zeros_like(logp))
        ctx.save_for_backward(h, w, t, active, lse, temp if temp is not None else h.new_empty(0))
        ctx.has_temp = temp is not None
        ctx.cfg = (start, n_split, tp, tp_group, chunk)
        ctx.mark_non_differentiable(lse)
        return logp, lse

    @staticmethod
    def backward(ctx, grad_logp, _grad_lse):
        h, w, t, active, lse, temp = ctx.saved_tensors
        start, n_split, tp, tp_group, chunk = ctx.cfg
        need_h, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if grad_logp is None or not (need_h or need_w):
            return (None,) * 10
        _require_mm_out_dtype(h.device)
        g = torch.where(active, grad_logp.float(), torch.zeros_like(lse))
        inv_t = 1.0 / temp if ctx.has_temp else None
        n, d = h.shape
        v = w.shape[0]
        grad_h = torch.empty((n, d), dtype=torch.float32, device=h.device) if need_h else None
        dz_all = torch.empty((n, v), dtype=torch.bfloat16, device=h.device) if need_w else None
        with _pinned_matmul_flags():
            for i0 in range(0, n, chunk):
                i1 = min(n, i0 + chunk)
                c = i1 - i0
                hc = h.new_zeros((chunk, d))
                hc[:c] = h[i0:i1]
                tc = t.new_full((chunk,), start)  # padding rows: any owned id, g = 0
                tc[:c] = t[i0:i1]
                gc = g.new_zeros(chunk)
                gc[:c] = g[i0:i1]
                lc = lse.new_zeros(chunk)
                lc[:c] = lse[i0:i1]
                z = _partials(hc, w, tc, start, n_split, None, logits=True)[3]
                if inv_t is not None:
                    ic = inv_t.new_ones(chunk)
                    ic[:c] = inv_t[i0:i1]
                    z = z * ic[:, None]
                p = torch.exp(z - lc[:, None])
                del z
                dz = p * (-gc)[:, None]
                local = tc - start
                rows = torch.nonzero((local >= 0) & (local < v)).squeeze(1)
                cols = local[rows]
                dz[rows, cols] = gc[rows] * (1.0 - p[rows, cols])
                del p
                if inv_t is not None:
                    dz = dz * ic[:, None]
                dzb = dz.to(torch.bfloat16)
                del dz
                if need_h:
                    grad_h[i0:i1] = torch.mm(dzb, w, out_dtype=torch.float32)[:c]
                if need_w:
                    dz_all[i0:i1] = dzb[:c]
            grad_w = None
            if need_w:
                grad_w = torch.mm(dz_all.T, h, out_dtype=torch.float32).to(w.dtype)
        if need_h:
            if tp > 1:
                from rl_engine.reference.logprob.linear_logp import _deterministic_tp_all_reduce_

                _deterministic_tp_all_reduce_(grad_h, tp_group)
            grad_h = grad_h.to(h.dtype)
        return grad_h, grad_w, None, None, None, None, None, None, None, None


def k31_selected_logp(
    hidden: Tensor,
    lm_head_weight: Tensor,
    target_ids: Tensor,
    *,
    contract: K31SelectedLogpContract,
    temperature: float | Tensor | None = None,
    tp_group: Any = None,
) -> tuple[Tensor, Tensor]:
    """FP32 ``(logp, lse)`` of ``target_ids`` under the K3.1 LM head (see module docstring).

    ``lm_head_weight`` is this rank's ``[vocab / TP, hidden]`` shard (the whole head at TP 1),
    ``hidden`` is ``[..., hidden]`` and replicated over the TP group, ``target_ids`` holds
    global vocabulary ids (or ``contract.ignore_index``).
    """
    if not isinstance(contract, K31SelectedLogpContract):
        raise SelectedLogpContractError("contract must be a K31SelectedLogpContract")
    tp, rank = _tp(tp_group)
    n_split = contract.splits_per_rank(tp)
    start, end = contract.shard_bounds(tp, rank)
    if hidden.dtype != torch.bfloat16 or lm_head_weight.dtype != torch.bfloat16:
        raise SelectedLogpContractError("hidden and the LM head must be BF16")
    if not hidden.is_cuda or lm_head_weight.device != hidden.device:
        raise SelectedLogpContractError("hidden and the LM head must be on one CUDA device")
    if torch.cuda.get_device_capability(hidden.device)[0] != 9:
        raise SelectedLogpContractError("k31-selected-logp-v1 is qualified on SM90 only")
    if tuple(lm_head_weight.shape) != (end - start, contract.hidden_size):
        raise SelectedLogpContractError(
            f"LM head shard {tuple(lm_head_weight.shape)} != {(end - start, contract.hidden_size)}"
            f" for TP={tp} rank {rank}"
        )
    if hidden.shape[-1] != contract.hidden_size:
        raise SelectedLogpContractError(f"hidden size {hidden.shape[-1]} != {contract.hidden_size}")
    if target_ids.shape != hidden.shape[:-1]:
        raise SelectedLogpContractError("target_ids must have one id per hidden row")
    lead = hidden.shape[:-1]
    h = hidden.reshape(-1, contract.hidden_size).contiguous()
    w = lm_head_weight.contiguous()
    t = target_ids.reshape(-1).to(device=h.device, dtype=torch.long)
    active = t != contract.ignore_index
    if bool(((t < 0) | (t >= contract.vocab_size))[active].any().item()):
        raise SelectedLogpContractError(
            f"target ids must be in [0, {contract.vocab_size}) or ignore_index"
        )
    t = torch.where(active, t, torch.zeros_like(t)).contiguous()
    n = h.shape[0]
    temp = _temperature(temperature, n, h.device)
    if n == 0:
        empty = h.new_zeros(lead, dtype=torch.float32)
        return empty, empty.clone()
    if torch.is_grad_enabled() and (hidden.requires_grad or lm_head_weight.requires_grad):
        logp, lse = _K31SelectedLogp.apply(
            h, w, t, active, temp, start, n_split, tp, tp_group, contract.backward_row_chunk
        )
    else:
        with torch.no_grad():
            logp, lse = _forward(
                h, w, t, temp, start=start, n_split=n_split, tp=tp, tp_group=tp_group
            )
            logp = torch.where(active, logp, torch.zeros_like(logp))
    return logp.reshape(lead), lse.reshape(lead)


def k31_selected_logp_provenance(contract: K31SelectedLogpContract, tp_size: int = 1) -> dict:
    return {
        **contract.to_dict(),
        "tp_size": tp_size,
        "splits_per_rank": contract.splits_per_rank(tp_size),
        "kernels": list(_SYMBOLS),
    }


__all__ = ["k31_selected_logp", "k31_selected_logp_provenance"]
