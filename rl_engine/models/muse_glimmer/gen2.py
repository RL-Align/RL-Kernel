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
  the four weights are adjacent rows of one buffer (``MuseWeights`` loads them packed while the op
  is on: ``pack_layer``); otherwise the call runs the composition (same bytes, no weight copy).
* ``gateup`` (needs ``seg8``): an MLP whose gate/up carry no adapter runs the strict gate/up +
  F5 SwiGLU group (``seg8_gateup_swiglu``, gen2/gateup-tail): inference forward by its static
  route (decode partial-tree / fused split-B / trimmed GEMM + packed F5), bytes equal to
  ``seg8_linear`` of gate and up + the CUDA F5 SwiGLU; training forward ``gateup_swiglu_train``
  (same bytes) and its gen-2 backward (packed F5 backward, lane-grouped seg8 dX, any token count;
  the dW it also computes is discarded: base weights are frozen). Packed ``cat[Wg; Wu]`` as for
  ``qkvg``; adapted gate/up (LoRA) run the composition.
* ``resf1`` (needs ``seg8``): the o_proj / down group ``seg8 GEMM -> residual + F1 norm`` runs
  the res_f1 consumer kernel (kernel loop res_f1, kv2/res_f1/i1-v3 6e10bd8e, P = 0: the BF16
  projection output) instead of the standalone F1 kernel. Its bytes are the F1 bytes, so the op
  equals the ``seg8`` composition bit for bit (gated on H100, Muse shapes, both variants).
  Autograd forwards (the trainer) and calls outside the consumer's scope run the F1 kernel
  (``CudaFusedAddNormOp``, same bytes), whose backward is the F1 backward; the consumer has none.
* ``lora`` (needs ``seg8``): every adapted projection (q, k|v as one 2-slice call, o, MLP
  gate/up, down) runs ONE base + LoRA call under ``seg8_lora_fp32_sm90.v1`` (``gen2_lora.py``,
  ``docs/contracts/seg8-lora-fp32-sm90.md``) on trainer and rollout; its backward is the same
  contract's dX (base included) and dA/dB kernels. ``B == 0`` gives the ``seg8`` base bytes.
  TP1 only (TP > 1 raises); bundle0's ``lora_delta`` refuses to run while it is on.

SM100 (B200): a ``KERNEL_ALIGN_SM100=1`` build runs the same ops on the SM100 contracts
(``seg8_fp32_sm100.v1`` and ``seg8_lora_fp32_sm100.v1``, ``docs/contracts/seg8-fp32-sm100.md``). The
strict contract id then reads ``+gen2.sm100.<tags>`` and every kernel id names its SM100 kernel, so an
H100 side and a B200 side never pass the marker check together.
"""

from __future__ import annotations

import os
import weakref
from collections.abc import Mapping
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from rl_engine.backends.extension import sm100_build
from rl_engine.contracts.operators import seg8_gemm as seg8_contract
from rl_engine.contracts.operators import seg8_sm100
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.ops.gemm.seg8_linear import seg8_linear
from rl_engine.ops.norm.fused_add_norm import fused_add_norm
from rl_engine.utils.logger import logger

__all__ = [
    "GEN2_ENV",
    "GEN2_OPS_ENV",
    "KNOWN_OPS",
    "OPS",
    "Gen2Op",
    "active_ops",
    "kernel_ids",
    "gateup_mlp",
    "log_readback",
    "pack_layer",
    "qkvg_attention_inputs",
    "readback",
    "resf1_add_norm",
    "resf1_calls",
    "seg8_dense_linear",
    "strict_contract",
]

GEN2_ENV = "RL_KERNEL_MUSE_GEN2"
GEN2_OPS_ENV = "RL_KERNEL_MUSE_GEN2_OPS"
# Every gen-2 op name; ``OPS`` holds the ones this tree implements.
KNOWN_OPS = ("seg8", "qkvg", "gateup", "resf1", "lora")
CUBLASLT_DX = "rlkernel.det_gemm.cublaslt_nosplitk.v1"
QKVG_KERNEL_ID = "rlkernel.gemm.seg8_qkvg_f2_sm90.v1"
GATEUP_KERNEL_ID = "rlkernel.gemm.seg8_gateup_swiglu_sm90.v1"
RESF1_SYMBOL = "rl_engine._C.seg8_res_f1_persist_sm90:seg8_res_f1_persist_kernel<P=0>"
# One _C build targets one architecture, so the op table is fixed per process.
SM100 = sm100_build()
if SM100:
    QKVG_KERNEL_ID = "rlkernel.gemm.seg8_qkvg_f2_sm100.v1"
    GATEUP_KERNEL_ID = "rlkernel.gemm.seg8_gateup_swiglu_sm100.v1"
    RESF1_SYMBOL = "rl_engine._C.seg8_res_f1_persist_sm100:seg8_res_f1_persist_kernel<P=0>"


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
    "gateup": Gen2Op(
        name="gateup",
        tag="gateupf5v1",
        # seg8_fp32_sm90.v1 gate/up GEMM + F5 SwiGLU; dW token-tail rule dw.tokens.zero_pad_to_512.v1.
        kernel_id=GATEUP_KERNEL_ID,
        # gen2/gateup-tail a82935e78 (kernel/gateup-swiglu a43c39191 + the any-T dW fix), ported
        # as its own translation units (namespace seg8gu) onto the seg8 commit above.
        commit="a82935e7875f95151ea8c34bd4b390b7cc7de4ec",
        backward="gen2:F5 bwd + seg8 dX lanes (+ dW discarded)",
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
    "lora": Gen2Op(
        name="lora",
        tag="lorav1",
        # seg8_lora_fp32_sm90.v1: base + LoRA folded at the seg8 FP32 root (gen2_lora.py).
        kernel_id="rlkernel.gemm.seg8_lora_fp32_sm90.v1",
        # kernel/lora-gemm 73bd38171 (lora_gemm loop best), ported onto the seg8 commit above by
        # gen2/lora 4cac59e00 (own TU, namespace seg8lb).
        commit="73bd381711a7755dafd2934ac5a3b3cc4f6d964c",
        backward="gen2:seg8_lora dX (base incl.) + dA/dB token reductions (no dW)",
    ),
    "resf1": Gen2Op(
        name="resf1",
        tag="resf1v1",
        kernel_id=f"rlkernel.muse.res_f1.f1_consumer.v1:{RESF1_SYMBOL}",
        # kv2/res_f1/i1-v3 (v3_f1persist_bulk), verified best of res_f1 iteration 1; the consumer
        # source csrc/cuda/gemm/seg8_res_f1_sm90.cu is byte-identical to that commit (= ov/resf1).
        commit="6e10bd8efa7374ea62a0ef99cefe14a4c1ccb94f",
        backward="F1:CudaFusedAddNormOp (autograd forwards run the F1 kernel, same bytes)",
    ),
}
if SM100:
    # The SM90 sources' commits do not name these kernels; the digest of the SM100 sources does. The
    # res_f1 consumer is the same source on both architectures.
    OPS = {
        name: (
            op
            if name == "resf1"
            else replace(
                op,
                kernel_id={"seg8": seg8_sm100.CONTRACT_ID, "lora": seg8_sm100.LORA_CONTRACT_ID}.get(
                    name, op.kernel_id
                ),
                commit=seg8_sm100.SOURCE_ID,
            )
        )
        for name, op in OPS.items()
    }
# Ops that need another op on (the fallback / training path of ``qkvg``, ``gateup`` and the
# GEMM under ``resf1`` are ``seg8``'s).
CONTRACT_PREFIX = "+gen2.sm100." if SM100 else "+gen2."
REQUIRES: Mapping[str, str] = {"qkvg": "seg8", "gateup": "seg8", "resf1": "seg8", "lora": "seg8"}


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
            raise ValueError(f"{GEN2_OPS_ENV}: op {name!r} needs op {need!r} in the same list")
    return frozenset(names)


def _ordered(ops: frozenset[str]) -> list[Gen2Op]:
    return [OPS[n] for n in KNOWN_OPS if n in ops]


def strict_contract(base: str, ops: frozenset[str]) -> str:
    """The strict contract id of a model running ``ops``: ``base`` (gen 1) or, for example,
    ``base + "+gen2.seg8v1"`` (``base + "+gen2.sm100.seg8v1"`` on an SM100 build)."""
    if not ops:
        return base
    return f"{base}{CONTRACT_PREFIX}" + ".".join(op.tag for op in _ordered(ops))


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

# Row-packed weight groups (``MuseLayerWeights`` attribute names) a fused op reads in place.
PACKS: Mapping[str, tuple[str, ...]] = {
    "qkvg": ("q_proj", "k_proj", "v_proj", "gate_proj"),
    "gateup": ("mlp_gate_proj", "mlp_up_proj"),
}
_WARNED: set[str] = set()


def pack_layer(parts: dict[str, Tensor], ops: frozenset[str]) -> dict[str, Tensor]:
    """Load-time layout for the active fused ops: each group of :data:`PACKS` becomes row views of
    one buffer (bytes unchanged, no second copy kept). A group that already is consecutive rows of
    one buffer is kept as is (no copy). Gen 1 (``ops`` empty) is untouched."""
    for op, names in PACKS.items():
        if op not in ops or not all(n in parts for n in names):
            continue
        ts = [parts[n] for n in names]
        k = ts[0].shape[1]
        if any(t.dim() != 2 or t.shape[1] != k or t.dtype != ts[0].dtype or t.device != ts[0].device for t in ts):
            continue
        if _adjacent_rows(tuple(ts)) is not None:
            # already consecutive row blocks of one buffer (e.g. SGLang's stacked gate_up_proj):
            # the op reads them in place; a cat would keep a second copy next to the owner's
            # parameter (M3-lite: ~26 GiB for gate|up at 52 layers TP1)
            continue
        with torch.no_grad():
            buf = torch.cat(ts, dim=0)
        parts.update(zip(names, buf.split([t.shape[0] for t in ts], dim=0), strict=True))
    return parts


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


def packed_weight(op: str, *parts: Tensor) -> Tensor | None:
    """The packed weight of ``op`` as a zero-copy view, or ``None`` (not packed: the caller runs
    the composition, same bytes; warned once per op)."""
    view = _adjacent_rows(parts)
    if view is None and op not in _WARNED:
        _WARNED.add(op)
        logger.warning(
            "RLK gen2 op=%s: weights are not row-packed (load with the op on); running the "
            "seg8 composition (same bytes)",
            op,
        )
    return view


def qkvg_weight(q: Tensor, k: Tensor, v: Tensor, gate: Tensor) -> Tensor | None:
    """Row concatenation q | k | v | gate of one layer's frozen projection weights (a view)."""
    return packed_weight("qkvg", q, k, v, gate)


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
) -> tuple[Tensor, Tensor, Tensor, Tensor] | None:
    """Op ``qkvg``: ``(q, k, v, gate)`` of one attention block from one fused launch, bytes equal
    to ``seg8_linear`` per projection + ``qknorm_scaled_rope_forward`` (CUDA) on q and k.
    ``None``: the weights are not row-packed (the caller runs the composition)."""
    from rl_engine.ops.gemm.seg8_qkvg_f2 import seg8_qkvg_f2

    if any(w.requires_grad for w in (q_w, k_w, v_w, gate_w)):
        raise NotImplementedError("gen-2 op qkvg trains no base weight (frozen under LoRA)")
    hq, hk = q_w.shape[0] // head_dim, k_w.shape[0] // head_dim
    if q_w.shape[0] != hq * head_dim or k_w.shape[0] != hk * head_dim or v_w.shape != k_w.shape:
        raise ValueError("qkvg: q/k/v rows must be whole heads with k and v alike")
    if gate_w.shape[0] != q_w.shape[0]:
        raise ValueError("qkvg: the attention gate must have q's rows")
    w = qkvg_weight(q_w, k_w, v_w, gate_w)
    if w is None:
        return None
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


# ---------------------------------------------------------------------------------------------
# op gateup
# ---------------------------------------------------------------------------------------------


class _GateUpFn(torch.autograd.Function):
    """Training forward ``gateup_swiglu_train`` (bytes of the composition); backward the gen-2
    gate/up backward (dX; its dW is discarded, base weights are frozen)."""

    @staticmethod
    def forward(ctx, x, w_gu, wg, wu):
        from rl_engine.ops.gemm.seg8_gateup_swiglu import gateup_swiglu_train

        wp = {"w_gu": w_gu, "wg": wg, "wu": wu}
        with torch.no_grad():
            s, gu = gateup_swiglu_train(x, wp)
        ctx.save_for_backward(x, gu, w_gu, wg, wu)
        return s

    @staticmethod
    def backward(ctx, ds):
        from rl_engine.ops.gemm.seg8_gateup_swiglu import gateup_swiglu_backward

        x, gu, w_gu, wg, wu = ctx.saved_tensors
        wp = {"w_gu": w_gu, "wg": wg, "wu": wu}
        g = ds.reshape(-1, ds.shape[-1])
        if g.dtype != torch.bfloat16:
            g = g.to(torch.bfloat16)
        with torch.no_grad():
            dx, _dw = gateup_swiglu_backward(g.contiguous(), x, wp, gu, 1)
        record_backward(
            "muse_gen2_gateup",
            kernel_id=GATEUP_KERNEL_ID,
            impl="muse_gen2_gateup_swiglu_backward",
            family="cuda",
        )
        return dx.reshape(x.shape), None, None, None


def gateup_mlp(x: Tensor, w_gate: Tensor, w_up: Tensor) -> Tensor | None:
    """Op ``gateup``: ``silu(x Wg^T) * (x Wu^T)`` of one un-adapted MLP (BF16 ``[T, N]``), bytes
    equal to ``seg8_linear`` of gate and up + the CUDA F5 SwiGLU. ``None``: the weights are not
    row-packed (the caller runs the composition)."""
    from rl_engine.ops.gemm.seg8_gateup_swiglu import gateup_swiglu

    if w_gate.requires_grad or w_up.requires_grad:
        raise NotImplementedError("gen-2 op gateup trains no base weight (frozen under LoRA)")
    w_gu = packed_weight("gateup", w_gate, w_up)
    if w_gu is None:
        return None
    if not x.is_contiguous():
        x = x.contiguous()
    if torch.is_grad_enabled() and x.requires_grad:
        return _GateUpFn.apply(x, w_gu, w_gate, w_up)
    with torch.no_grad():
        return gateup_swiglu(x, {"w_gu": w_gu, "wg": w_gate, "wu": w_up})
# resf1: residual + F1 norm on the seg8 o_proj / down output (the res_f1 consumer kernel)

_RESF1_CALLS: dict[str, int] = {"res_f1": 0, "f1": 0}


def resf1_calls() -> dict[str, int]:
    """Process counters of op ``resf1``: consumer-kernel calls and F1-kernel calls (autograd /
    out of scope)."""
    return dict(_RESF1_CALLS)


def _resf1_in_scope(
    hidden: Tensor, residual: Tensor, post_w: Tensor, pre_w: Tensor, backend: str
) -> bool:
    """Inside the res_f1 consumer's scope, where its bytes are the F1 kernel's."""
    if backend != "cuda":
        return False
    if torch.is_grad_enabled() and any(t.requires_grad for t in (hidden, residual, post_w, pre_w)):
        return False  # no consumer backward: autograd forwards keep CudaFusedAddNormOp
    if hidden.dtype != torch.bfloat16 or residual.dtype != torch.bfloat16:
        return False
    if post_w.dtype != pre_w.dtype or post_w.dtype not in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
    ):
        return False
    if hidden.shape != residual.shape or hidden.dim() < 1 or hidden.numel() == 0:
        return False
    width = hidden.shape[-1]
    if not (6144 < width <= 6656 and width % 8 == 0):
        return False
    if not all(t.is_cuda and t.device == hidden.device for t in (hidden, residual, post_w, pre_w)):
        return False
    if any(w.dim() != 1 or w.shape[0] != width for w in (post_w, pre_w)):
        return False
    return torch.cuda.get_device_capability(hidden.device)[0] == (10 if SM100 else 9)


def _resf1_kernel(
    h2: Tensor, r2: Tensor, post_w: Tensor, pre_w: Tensor, post_eps: float, pre_eps: float
) -> tuple[Tensor, Tensor]:
    from rl_engine.backends.cuda.gemm.seg8_res_f1 import res_f1_kernel

    kernel = res_f1_kernel()
    if kernel is None:
        raise RuntimeError(
            f"gen-2 op resf1 is on but rl_engine._C has no res_f1 consumer (build with "
            f"KERNEL_ALIGN_DET_GEMM_SM90=1 or KERNEL_ALIGN_SM100=1), or drop resf1 from {GEN2_OPS_ENV}"
        )
    res_out, pre_out = kernel(
        [h2], r2, post_w.contiguous(), pre_w.contiguous(), float(post_eps), float(pre_eps)
    )
    return res_out, pre_out


def resf1_add_norm(
    hidden: Tensor,
    residual: Tensor,
    post_weight: Tensor,
    pre_weight: Tensor,
    *,
    post_eps: float,
    pre_eps: float,
    backend: str,
) -> tuple[Tensor, Tensor]:
    """Op ``resf1``: ``fused_add_norm`` (F1) by the res_f1 consumer kernel, same bytes."""
    if _resf1_in_scope(hidden, residual, post_weight, pre_weight, backend):
        width = hidden.shape[-1]
        h2 = hidden.reshape(-1, width).contiguous()
        r2 = residual.reshape(-1, width).contiguous()
        if h2.data_ptr() % 16 == 0 and r2.data_ptr() % 16 == 0:
            res_out, pre_out = _resf1_kernel(h2, r2, post_weight, pre_weight, post_eps, pre_eps)
            _RESF1_CALLS["res_f1"] += 1
            return res_out.view(residual.shape), pre_out.view(residual.shape)
    _RESF1_CALLS["f1"] += 1
    return fused_add_norm(
        hidden,
        residual,
        post_weight,
        pre_weight,
        post_eps=post_eps,
        pre_eps=pre_eps,
        backend=backend,  # type: ignore[arg-type]
    )
