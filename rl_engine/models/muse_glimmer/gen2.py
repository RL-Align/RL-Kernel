# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Opt-in gen-2 L1 arithmetic: ``RL_KERNEL_MUSE_GEN2=1`` (default off = the bundle0 L1).

Gen 2 is a new versioned arithmetic, not the gen-1 bytes: each active op replaces its gen-1
kernels with a kernel-loop kernel under that kernel's own contract. Trainer and rollout must run
the same ops, so the set is resolved once per model (:func:`active_ops`, read by
``MuseKernels.build``) and named in the strict contract id (:func:`strict_contract`) and the
forward-evidence kernel ids (:func:`kernel_ids`): a side that runs a different set fails the
strict-marker check and ``check_forward_evidence``.

``RL_KERNEL_MUSE_GEN2_OPS`` (comma-separated, default every op of this tree) selects the ops. An
op this tree does not implement raises instead of running gen 1. Ops:

* ``seg8``: every strict dense projection of the L1 model (q/k/v/attention-gate, o, MLP gate/up,
  down, and the sampling-logits ``lm_head`` projection) runs ``seg8_linear`` (GEMM contract
  ``seg8_fp32_sm90.v1``, SM90 only, forward). Backward: base weights are frozen (LoRA training),
  so only ``dX = dY @ W`` is needed; it runs cuBLASLt without split-K
  (``rlkernel.det_gemm.cublaslt_nosplitk.v1``, the process must start with
  ``CUBLASLT_WORKSPACE_SIZE=1`` and ``CUBLAS_WORKSPACE_CONFIG=:16:8``): deterministic run to
  run, and not the forward's arithmetic (it needs none). A weight that requires grad raises.
  LoRA's own GEMMs stay with op ``lora``.
* ``qkvg`` (needs ``seg8``): an attention block whose q/k/v carry no adapter runs the fused
  q|k|v|gate seg8 GEMM + F2 epilogue (``seg8_qkvg_f2``, ``docs/contracts/seg8-qkvg-f2.md``) in one
  launch when no gradient flows into its input (rollout prefill/decode, reference forwards). Its
  bytes equal the ``seg8`` composition (4 x ``seg8_linear`` + the CUDA F2 forward) by contract and
  by the GPU gate, so a training forward (input requires grad) runs that composition instead:
  same bytes, and its backward is the ``seg8`` one (dX by cuBLASLt no-split-K, F2's own
  backward), never fixed-leaf. Adapted q/k/v (LoRA) also run the composition (the delta is
  added before F2). The fused call reads the row concatenation q | k | v | gate: zero-copy when
  the four weights are adjacent rows of one buffer, else one cached copy per layer (frozen
  weights; refreshed when a weight's version or storage changes).
"""

from __future__ import annotations

import os
import weakref
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor

from rl_engine.contracts.operators import seg8_gemm as seg8_contract
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.ops.gemm.seg8_linear import seg8_linear
from rl_engine.utils.logger import logger

__all__ = [
    "GEN2_ENV",
    "GEN2_OPS_ENV",
    "KNOWN_OPS",
    "OPS",
    "Gen2Op",
    "active_ops",
    "kernel_ids",
    "log_readback",
    "qkvg_attention_inputs",
    "readback",
    "seg8_dense_linear",
    "strict_contract",
]

GEN2_ENV = "RL_KERNEL_MUSE_GEN2"
GEN2_OPS_ENV = "RL_KERNEL_MUSE_GEN2_OPS"
# Every gen-2 op name; ``OPS`` holds the ones this tree implements.
KNOWN_OPS = ("seg8", "qkvg", "gateup", "resf1", "lora")
CUBLASLT_DX = "rlkernel.det_gemm.cublaslt_nosplitk.v1"
QKVG_KERNEL_ID = "rlkernel.gemm.seg8_qkvg_f2_sm90.v1"


@dataclass(frozen=True)
class Gen2Op:
    """One gen-2 op: its contract tag (in the strict contract id), kernel id and source commit."""

    name: str
    tag: str
    kernel_id: str
    commit: str
    backward: str


OPS: Mapping[str, Gen2Op] = {
    "seg8": Gen2Op(
        name="seg8",
        tag="seg8v1",
        kernel_id=seg8_contract.CONTRACT_ID,
        # kv2/seg8_gemm/i3-v1, the loop's kept best (kernels/seg8_gemm/v2/STATE.md).
        commit="430612656bb2c11930469641efc90aba824a594b",
        backward=f"dX:{CUBLASLT_DX}",
    ),
    "qkvg": Gen2Op(
        name="qkvg",
        tag="qkvgf2v1",
        # seg8_fp32_sm90.v1 GEMM + the strict F2 epilogue, no new arithmetic.
        kernel_id=QKVG_KERNEL_ID,
        # kernel/qkvg-f2 = kv2/qkvg_f2/i3-v1, the loop's kept best (kernels/qkvg_f2/v2/STATE.md);
        # ported as its own translation unit (namespace seg8qk) onto the seg8 commit above.
        commit="b4f16ea2c1794a7cdc0304b62172b650670f9370",
        backward=f"train:composition(seg8+F2) dX:{CUBLASLT_DX}",
    ),
}
# Ops that need another op on (the fallback / training path of ``qkvg`` is ``seg8``'s).
REQUIRES: Mapping[str, str] = {"qkvg": "seg8"}


def active_ops() -> frozenset[str]:
    """The gen-2 ops this process runs (empty: gen 1). Fails closed on any unclear setting."""
    flag = os.environ.get(GEN2_ENV, "").strip()
    if flag in ("", "0"):
        return frozenset()
    if flag != "1":
        raise ValueError(f"{GEN2_ENV} must be 0 or 1, got {flag!r}")
    raw = os.environ.get(GEN2_OPS_ENV)
    if raw is None or not raw.strip():
        return frozenset(OPS)
    names = [n.strip() for n in raw.split(",") if n.strip()]
    if not names:
        raise ValueError(f"{GEN2_OPS_ENV}={raw!r} names no op")
    unknown = sorted(set(names) - set(KNOWN_OPS))
    if unknown:
        raise ValueError(f"{GEN2_OPS_ENV}: unknown ops {unknown} (known: {list(KNOWN_OPS)})")
    missing = sorted(set(names) - set(OPS))
    if missing:
        raise RuntimeError(
            f"{GEN2_OPS_ENV}: ops {missing} are not in this build (have {sorted(OPS)}); "
            "refusing to run them on gen 1"
        )
    for name in names:
        need = REQUIRES.get(name)
        if need is not None and need not in names:
            raise ValueError(f"{GEN2_OPS_ENV}: op {name!r} needs op {need!r}")
    return frozenset(names)


def _ordered(ops: frozenset[str]) -> list[Gen2Op]:
    return [OPS[n] for n in KNOWN_OPS if n in ops]


def strict_contract(base: str, ops: frozenset[str]) -> str:
    """The strict contract id of a model running ``ops``: ``base`` (gen 1) or, for example,
    ``base + "+gen2.seg8v1"``."""
    if not ops:
        return base
    return f"{base}+gen2." + ".".join(op.tag for op in _ordered(ops))


def kernel_ids(ops: frozenset[str]) -> tuple[str, ...]:
    """Forward-evidence ids of the active ops (kernel id at its source commit)."""
    return tuple(
        f"muse_glimmer.gen2.{op.name}[{op.kernel_id}@{op.commit[:9]}]" for op in _ordered(ops)
    )


def readback(ops: frozenset[str]) -> list[dict[str, str]]:
    """One record per active op: name, contract tag, kernel id, source commit, backward."""
    return [
        dict(op=op.name, tag=op.tag, kernel_id=op.kernel_id, commit=op.commit, backward=op.backward)
        for op in _ordered(ops)
    ]


def log_readback(ops: frozenset[str]) -> None:
    for r in readback(ops):
        logger.warning(
            "RLK gen2 L1 op=%s tag=%s kernel=%s commit=%s backward=%s",
            r["op"],
            r["tag"],
            r["kernel_id"],
            r["commit"],
            r["backward"],
        )


def _cublaslt_dx(grad_out: Tensor, weight: Tensor) -> Tensor:
    from rl_engine.backends.cuda.gemm.det_gemm import cublaslt_nosplitk_input_gradient

    return cublaslt_nosplitk_input_gradient(grad_out, weight)


class _Seg8DenseFn(torch.autograd.Function):
    """Forward ``seg8_linear``; backward ``dX`` by cuBLASLt no-split-K (frozen weight)."""

    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(weight)
        return seg8_linear(x, weight)

    @staticmethod
    def backward(ctx, grad_out):
        (weight,) = ctx.saved_tensors
        k = weight.shape[1]
        g = grad_out.reshape(-1, weight.shape[0]).contiguous()
        if g.dtype != torch.bfloat16:
            g = g.to(torch.bfloat16)
        dx = _cublaslt_dx(g, weight).reshape(*grad_out.shape[:-1], k)
        record_backward(
            "muse_gen2_seg8",
            kernel_id=CUBLASLT_DX,
            impl="muse_gen2_seg8_dense_dx",
            family="cuda",
        )
        return dx, None


def seg8_dense_linear(x: Tensor, weight: Tensor) -> Tensor:
    """Op ``seg8``: ``x @ weight.T`` under ``seg8_fp32_sm90.v1`` (BF16), with the dX backward."""
    if not torch.is_grad_enabled():
        return seg8_linear(x, weight)
    if weight.requires_grad:
        raise NotImplementedError(
            f"gen-2 op seg8 trains no base weight (frozen under LoRA); {weight.shape} requires grad"
        )
    if x.requires_grad:
        return _Seg8DenseFn.apply(x, weight)
    return seg8_linear(x, weight)


# ---------------------------------------------------------------------------------------------
# op qkvg
# ---------------------------------------------------------------------------------------------

# id(q_proj) -> (q, k, v, gate weak refs, their versions, fused weight); an entry is dropped when
# its q_proj tensor is freed (weakref callback). Tensors are not hashable by value, so the key is
# the id and every hit re-checks the four identities.
_QKVG_CACHE: dict[int, tuple] = {}


def _adjacent_rows(parts: tuple[Tensor, ...]) -> Tensor | None:
    """The row concatenation as a view when ``parts`` are consecutive row blocks of one buffer."""
    first = parts[0]
    k = first.shape[1]
    if any(p.dim() != 2 or p.shape[1] != k or not p.is_contiguous() for p in parts):
        return None
    if any(p.untyped_storage().data_ptr() != first.untyped_storage().data_ptr() for p in parts):
        return None
    off = first.storage_offset()
    for p in parts:
        if p.storage_offset() != off:
            return None
        off += p.shape[0] * k
    rows = sum(p.shape[0] for p in parts)
    return first.as_strided((rows, k), (k, 1), first.storage_offset())


def qkvg_weight(q: Tensor, k: Tensor, v: Tensor, gate: Tensor) -> Tensor:
    """Row concatenation q | k | v | gate of one layer's frozen projection weights."""
    parts = (q, k, v, gate)
    view = _adjacent_rows(parts)
    if view is not None:
        return view
    versions = tuple((p._version, p.data_ptr()) for p in parts)
    key = id(q)
    hit = _QKVG_CACHE.get(key)
    if hit is not None:
        refs, vers, fused = hit
        if all(r() is p for r, p in zip(refs, parts, strict=True)) and vers == versions:
            return fused
    with torch.no_grad():
        fused = torch.cat([p.detach() for p in parts], dim=0).contiguous()
    def _drop(_ref, key=key):
        entry = _QKVG_CACHE.get(key)
        if entry is not None and entry[0][0] is _ref:
            del _QKVG_CACHE[key]

    refs = (weakref.ref(q, _drop),) + tuple(weakref.ref(p) for p in parts[1:])
    _QKVG_CACHE[key] = (refs, versions, fused)
    return fused


def qkvg_applies(u: Tensor, adapted: bool) -> bool:
    """Whether op ``qkvg`` runs the fused launch for this call (else the ``seg8`` composition,
    the same bytes): no q/k/v adapter and no gradient into ``u``."""
    return not adapted and not (torch.is_grad_enabled() and u.requires_grad)


def qkvg_attention_inputs(
    u: Tensor,
    q_w: Tensor,
    k_w: Tensor,
    v_w: Tensor,
    gate_w: Tensor,
    positions: Tensor | None,
    cos: Tensor | None,
    sin: Tensor | None,
    *,
    is_local: bool,
    head_dim: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Op ``qkvg``: ``(q, k, v, gate)`` of one attention block from one fused launch, bytes equal
    to ``seg8_linear`` per projection + ``qknorm_scaled_rope_forward`` (CUDA) on q and k."""
    from rl_engine.ops.gemm.seg8_qkvg_f2 import seg8_qkvg_f2

    if any(w.requires_grad for w in (q_w, k_w, v_w, gate_w)):
        raise NotImplementedError("gen-2 op qkvg trains no base weight (frozen under LoRA)")
    hq, hk = q_w.shape[0] // head_dim, k_w.shape[0] // head_dim
    if q_w.shape[0] != hq * head_dim or k_w.shape[0] != hk * head_dim or v_w.shape != k_w.shape:
        raise ValueError("qkvg: q/k/v rows must be whole heads with k and v alike")
    if gate_w.shape[0] != q_w.shape[0]:
        raise ValueError("qkvg: the attention gate must have q's rows")
    w = qkvg_weight(q_w, k_w, v_w, gate_w)
    x = u if u.is_contiguous() else u.contiguous()
    if is_local and positions is not None and positions.dtype != torch.int64:
        positions = positions.to(torch.int64)
    out = seg8_qkvg_f2(
        x,
        w,
        positions.contiguous() if is_local else None,
        cos if is_local else None,
        sin if is_local else None,
        is_local=is_local,
        q_heads=hq,
        kv_heads=hk,
    )
    return out.query, out.key, out.value, out.gate
