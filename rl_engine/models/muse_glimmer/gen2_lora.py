# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Gen-2 strict LoRA for the L1 Muse Glimmer model: contract ``seg8_lora_fp32_sm90.v1``.

Switch: ``RL_KERNEL_MUSE_GEN2=1`` and ``lora`` in ``RL_KERNEL_MUSE_GEN2_OPS`` (comma list of
``seg8,qkvg,gateup,resf1,lora``; unset or empty = all). Default OFF: every adapted projection
runs bundle0's ``muse-lora-v1`` (``lora.lora_delta`` over ``fixed_leaf_linear``), unchanged.

ON, an adapted projection is ONE fused base + LoRA linear (``rl_engine.ops.gemm.seg8_lora``,
kernel/lora-gemm 73bd3817 ported onto gen2/seg8)::

    y = bf16(fl32(root + fl32(s * R(pad64(u), pad64(B), 1))))   root = seg8 FP32 root of x W^T
    u = bf16(R(x, A, 8))

on both sides (trainer and rollout run the same kernels; the installed BF16 adapters are the
trainer's FP32 masters cast to BF16, the bytes this path consumes on either side). ``B == 0``
gives ``bf16(root)``, the gen-2 seg8 base projection, so ``lora`` requires ``seg8`` in the op
list (the adapter-free policy must run the same base). k and v are one call with two slices
(``W = [Wk; Wv]``, block-diagonal ``B``): the dX reduction over N needs N % 512 == 0 and the KV
projections are 256 wide each. Contract bytes per slice equal the separate calls'.

Backward (autograd, trainer): the gen-2 kernels of the same contract: dX = fold-point
``g @ W`` + ``R(pad64(v), pad64(A^T), 1)`` (base dX included, W frozen: no dW), dA / dB = seg8
token reductions (tokens zero-padded to a multiple of 512, schedule of the reduction only).
No gen-1 (fixed-leaf) kernel runs on this path. TP1 only (the TP1 deployment); TP > 1 raises.

The marker: the LoRA profile becomes ``muse-lora-v1+gen2.lora.seg8_lora_fp32_sm90.v1`` (install
record, forward-evidence kernel id) so a trainer / rollout contract mismatch fails the marker
check; the readback names the kernel id and commit. On a ``KERNEL_ALIGN_SM100=1`` build the contract
is ``seg8_lora_fp32_sm100.v1`` and the marker names it.
"""

from __future__ import annotations

import os
import weakref
from typing import Any

import torch
from torch import Tensor

from rl_engine.backends.extension import sm100_build
from rl_engine.contracts.operators import seg8_sm100
from rl_engine.utils.logger import logger

GEN2_ENV = "RL_KERNEL_MUSE_GEN2"
GEN2_OPS_ENV = "RL_KERNEL_MUSE_GEN2_OPS"
GEN2_OPS = ("seg8", "qkvg", "gateup", "resf1", "lora")

_SM100 = sm100_build()  # one _C build targets one architecture
LORA_CONTRACT = seg8_sm100.LORA_CONTRACT_VERSION if _SM100 else "seg8_lora_fp32_sm90.v1"
LORA_KERNEL_ID = f"rlkernel.gemm.{LORA_CONTRACT}"
LORA_TAG = f"gen2.lora.{LORA_CONTRACT}"
# kernel/lora-gemm 73bd38171 (lora_gemm loop v2 best, i2) ported onto gen2/seg8 4d444070f
# (kv2/seg8_gemm 43061265) by gen2/lora 4cac59e00.
LORA_KERNEL_COMMIT = "gen2/lora 4cac59e00 (kernel/lora-gemm 73bd38171 on gen2/seg8 4d444070f)"
if _SM100:
    LORA_KERNEL_COMMIT = f"sm100 sources {seg8_sm100.SOURCE_ID[:9]}"
_SEGMENTS = 8  # TP1: the 8 canonical segments of every reduced dimension

__all__ = [
    "GEN2_ENV",
    "GEN2_OPS",
    "GEN2_OPS_ENV",
    "LORA_CONTRACT",
    "LORA_KERNEL_COMMIT",
    "LORA_KERNEL_ID",
    "LORA_TAG",
    "gen2_ops",
    "lora_active",
    "lora_linear",
    "lora_linear_pair",
    "lora_readback_fields",
]


class Gen2SwitchError(ValueError):
    pass


def gen2_ops() -> frozenset[str]:
    """The active gen-2 ops (empty when ``RL_KERNEL_MUSE_GEN2`` is not ``1``): the one switch of
    ``gen2.active_ops`` (same defaults, same fail-closed rules)."""

    from rl_engine.models.muse_glimmer import gen2

    return gen2.active_ops()


_ANNOUNCED = False


def lora_active() -> bool:
    """Whether adapted projections run ``seg8_lora_fp32_sm90.v1`` (read at every call)."""

    global _ANNOUNCED
    ops = gen2_ops()
    if "lora" not in ops:
        return False
    if "seg8" not in ops:
        raise Gen2SwitchError(
            f"{GEN2_OPS_ENV}: 'lora' needs 'seg8' (B == 0 is the gen-2 seg8 base, and the "
            "adapter-free policy must run that base)"
        )
    if not _ANNOUNCED:
        _ANNOUNCED = True
        logger.info("Muse gen2 lora ON: kernel %s, commit %s", LORA_KERNEL_ID, LORA_KERNEL_COMMIT)
    return True


def lora_readback_fields() -> dict[str, Any]:
    """Extra readback / record fields naming the active LoRA kernel (empty when OFF)."""

    if not lora_active():
        return {}
    return {"gen2": LORA_TAG, "kernel": LORA_KERNEL_ID, "kernel_commit": LORA_KERNEL_COMMIT}


def _be():
    from rl_engine.backends.cuda.gemm import seg8_lora as be

    return be


def _check_tp(tp: Any, what: str) -> None:
    world = 1 if tp is None else int(tp.world)
    if world != 1:
        raise NotImplementedError(
            f"{what}: gen-2 LoRA ({LORA_CONTRACT}) is wired for TP1 only (TP{world} requested); "
            "the gen-1 path is not used under RL_KERNEL_MUSE_GEN2"
        )


# ---------------------------------------------------------------------------------------------
# Rollout-side cache of the weight-derived operands (installed adapters change only by install,
# which replaces the tensors; in-place updates bump _version). Keyed by the SOURCE tensors.
# ---------------------------------------------------------------------------------------------
_CACHE: dict[tuple[int, ...], tuple[tuple[Any, ...], tuple[int, ...], Any]] = {}
_CACHE_MAX = 4096


def _cached(sources: tuple[Tensor, ...], build):
    key = tuple(id(t) for t in sources)
    hit = _CACHE.get(key)
    versions = tuple(t._version for t in sources)
    if hit is not None:
        refs, vers, value, _ = hit
        if vers == versions and all(r() is t for r, t in zip(refs, sources, strict=True)):
            return value
    value = build()
    if len(_CACHE) >= _CACHE_MAX:
        _CACHE.clear()
    # a list (mutable in place): [source refs, source versions, value, build]
    _CACHE[key] = [tuple(weakref.ref(t) for t in sources), versions, value, build]
    return value


def cache_entries() -> list[list[Any]]:
    """The live cache entries (strong references: a captured CUDA graph reads their values'
    storage, so the SGLang strict decode graphs keep them for as long as the graphs live)."""
    return list(_CACHE.values())


def _copy_into(old: Any, new: Any) -> None:
    if isinstance(old, Tensor):
        if old is new:
            return
        if not isinstance(new, Tensor) or old.shape != new.shape or old.dtype != new.dtype:
            raise RuntimeError("cached LoRA operand layout changed; cannot refresh in place")
        old.copy_(new)
        return
    if isinstance(old, (tuple, list)):
        if len(old) != len(new):
            raise RuntimeError("cached LoRA operand layout changed; cannot refresh in place")
        for o, n in zip(old, new, strict=True):
            _copy_into(o, n)
        return
    if hasattr(old, "__dict__"):
        for name, o in vars(old).items():
            # *_map: TMA descriptors encode the address of their operand; the old operand keeps its
            # address (refreshed in place), so its descriptor stays valid and must not be replaced
            if name.endswith("_map"):
                continue
            if isinstance(o, (Tensor, tuple, list)):
                _copy_into(o, getattr(new, name))
    # other leaves (ints, flags) stay


def refresh_in_place(entries: list[list[Any]] | None = None) -> int:
    """Rebuild every cached operand whose sources changed in place (an adapter install that copies
    into the installed slots) and copy the new bytes into the cached storage, keeping every value
    object (and its TMA maps) alive and at its address. Derived entries (k/v operands -> their prep)
    settle within a few passes. Returns the number of refreshed entries."""
    pool = {id(e): e for e in (entries or []) + list(_CACHE.values())}
    done = 0
    for _ in range(4):
        stale = []
        for e in pool.values():
            srcs = [r() for r in e[0]]
            if any(t is None for t in srcs):
                continue
            if tuple(t._version for t in srcs) != e[1]:
                stale.append((e, srcs))
        if not stale:
            return done
        for e, srcs in stale:
            _copy_into(e[2], e[3]())
            e[1] = tuple(t._version for t in srcs)
            done += 1
    raise RuntimeError("cached LoRA operands did not settle after an in-place refresh")


def _token_grads(x, g, u, v, s, p):
    """dA, dB by the contract's seg8 token reductions; tokens zero-padded to M % 512 == 0."""

    from rl_engine.contracts.operators import seg8_lora as contract

    mult = contract.TOKEN_MULTIPLE
    m = x.size(0)
    mp = -(-m // mult) * mult
    # the zero token padding happens inside the backend's operand transposes (same operands)
    return _be().lora_grads(x, g, u, v, s, p, pad_to=mp)


class _Seg8LoraLinear(torch.autograd.Function):
    """y = x W^T + s B (A x) under ``seg8_lora_fp32_sm90.v1``; backward dX, dA, dB (no dW)."""

    @staticmethod
    def forward(ctx, x, w, a, b, scale, slices):
        be = _be()
        p = be.lora_prep(w, a, b, slices)
        y, u = be.lora_forward(x, scale, p, segments=_SEGMENTS, write_u=True)
        ctx.save_for_backward(x, w, a, b, u)
        ctx.scale, ctx.slices = scale, slices
        return y

    @staticmethod
    def backward(ctx, gy):
        x, w, a, b, u = ctx.saved_tensors
        be = _be()
        # W^T transient (not kept); the forward-only operands and maps are not rebuilt
        p = be.lora_prep(w, a, b, ctx.slices, backward=True, forward=False)
        g = gy.to(torch.bfloat16).contiguous()
        dx, v = be.lora_dx(g, ctx.scale, p, segments=_SEGMENTS)
        da, db = _token_grads(x, g, u, v, ctx.scale, p)
        return (dx if ctx.needs_input_grad[0] else None), None, da, db, None, None


def _fused(x: Tensor, w: Tensor, a16: Tensor, b16: Tensor, scale: float, slices: int,
           sources: tuple[Tensor, ...]) -> Tensor:
    if w.requires_grad:
        raise NotImplementedError(f"{LORA_CONTRACT}: base weights are frozen under LoRA (no dW)")
    if x.dtype != torch.bfloat16 or x.dim() != 2:
        raise ValueError(f"{LORA_CONTRACT}: input must be BF16 [T, in], got {x.dtype} {x.dim()}-D")
    x = x if x.is_contiguous() else x.contiguous()
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, a16, b16)):
        return _Seg8LoraLinear.apply(x, w, a16, b16, float(scale), slices)
    be = _be()
    p = _cached(sources, lambda: be.lora_prep(w, a16, b16, slices))
    y, _ = be.lora_forward(x, float(scale), p, segments=_SEGMENTS)
    return y


def _bf16(t: Tensor) -> Tensor:
    return t.to(torch.bfloat16).contiguous()


def lora_linear(x: Tensor, weight: Tensor, lora: Any, tp: Any) -> Tensor:
    """One adapted projection (``lora`` a ``LoraFactors``): base + LoRA in one gen-2 call."""

    spec = lora.spec
    _check_tp(tp, spec.target)
    a16, b16 = _bf16(lora.a), _bf16(lora.b)
    if a16.shape != (spec.rank, spec.in_features) or b16.shape != (spec.out_features, spec.rank):
        raise ValueError(f"{spec.target}: LoRA A {tuple(a16.shape)} / B {tuple(b16.shape)}")
    if not weight.is_contiguous():
        raise ValueError(f"{spec.target}: base weight must be contiguous")
    return _fused(x, weight, a16, b16, lora.scale, 1, (weight, lora.a, lora.b))


def lora_linear_pair(x: Tensor, w0: Tensor, w1: Tensor, l0: Any, l1: Any, tp: Any):
    """Two adapted projections of the same input as one 2-slice call (k / v): ``(y0, y1)``."""

    _check_tp(tp, f"{l0.spec.target}+{l1.spec.target}")
    if l0.scale != l1.scale or l0.spec.rank != l1.spec.rank:
        raise ValueError("paired LoRA projections need one rank and scale")
    n0 = w0.size(0)

    def operands():
        w = torch.cat([w0, w1], 0).contiguous()
        a = torch.cat([_bf16(l0.a), _bf16(l1.a)], 0).contiguous()
        b = torch.cat([_bf16(l0.b), _bf16(l1.b)], 0).contiguous()
        return w, a, b

    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, l0.a, l0.b, l1.a, l1.b)):
        w, a, b = operands()
        y = _fused(x, w, a, b, l0.scale, 2, ())
    else:
        sources = (w0, w1, l0.a, l0.b, l1.a, l1.b)
        w, a, b = _cached(sources, operands)
        y = _fused(x, w, a, b, l0.scale, 2, sources + (w,))
    return y[:, :n0], y[:, n0:]
