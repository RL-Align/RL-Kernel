# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Shared fail-closed checks of the strict Muse Glimmer Miles run (both sides call these).

New for the Miles fix round (``~/rlk-muse/miles/REVIEW.md``): one implementation of

* the gen-2 contract rule (plan 0.1 item 28): under ``RL_KERNEL_MUSE_GEN2=1`` EVERY gen-2 op the
  L1 tree knows (``rl_engine.models.muse_glimmer.gen2.KNOWN_OPS``) and every overlay op
  (``rl_engine.ops.muse_overlay.OPS``) must be active and named in the L1 kernel ids. A subset
  (``RL_KERNEL_MUSE_GEN2_OPS`` / ``RL_KERNEL_MUSE_OVERLAY_OPS``) or a missing id raises: no op
  silently runs gen 1. The op names come from L1, never from a literal here;
* the gen-1 fixed-leaf tripwire: a per-process counter on the CUDA fixed-leaf forward GEMM
  (``rl_engine.backends.cuda.gemm.det_gemm.fixed_leaf_linear``). Under gen 2 the ``seg8`` op runs
  every strict dense projection (and the sampling lm_head), so any call is a gen-1 fallback and the
  forward is NOT fallback free;
* the gen-1 backward rule: a backward-runtime kernel id naming the fixed-leaf tree under gen 2
  fails (``rl_engine.ops.autograd.backward_runtime``).
"""

from __future__ import annotations

import os
import threading
from collections.abc import Iterable, Mapping
from typing import Any

GEN2_ENV = "RL_KERNEL_MUSE_GEN2"
GEN2_OPS_ENV = "RL_KERNEL_MUSE_GEN2_OPS"
OVERLAY_ENV = "RL_KERNEL_MUSE_OVERLAY"
OVERLAY_OPS_ENV = "RL_KERNEL_MUSE_OVERLAY_OPS"
GEN1_BACKWARD_MARK = "fixed_leaf"


class Gen2ContractError(RuntimeError):
    """A gen-2 request whose L1 kernel set is not the full gated gen-2 set."""


def gen2_requested(env: Mapping[str, str] | None = None) -> bool:
    e = os.environ if env is None else env
    flag = e.get(GEN2_ENV, "").strip()
    if flag in ("", "0"):
        return False
    if flag != "1":
        raise Gen2ContractError(f"{GEN2_ENV} must be 0 or 1, got {flag!r}")
    return True


def required_gen2_ops() -> tuple[str, ...]:
    """Every gen-2 op name of this L1 tree (item 28: all of them run)."""
    from rl_engine.models.muse_glimmer import gen2

    return tuple(gen2.KNOWN_OPS)


def required_overlay_ops() -> tuple[str, ...]:
    from rl_engine.ops import muse_overlay

    return tuple(sorted(muse_overlay.OPS))


def check_gen2_contract(kernel_ids: Iterable[str], env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Raise unless ``kernel_ids`` (an L1 model's forward-evidence ids) carry the full gen-2 set
    when gen 2 is requested. Returns ``{"gen2": bool, "ops": [...], "overlay": [...]}``."""
    e = os.environ if env is None else env
    ids = list(kernel_ids)
    if not gen2_requested(e):
        if any(".gen2." in k for k in ids):
            raise Gen2ContractError(f"{GEN2_ENV} is off but the L1 kernel ids name gen-2 ops: {ids}")
        return {"gen2": False, "ops": [], "overlay": []}
    from rl_engine.models.muse_glimmer import gen2

    active = gen2.active_ops()  # validates names / dependencies / ops missing from this build
    required = set(required_gen2_ops())
    if set(active) != required:
        raise Gen2ContractError(
            f"plan item 28: every gen-2 op runs; {GEN2_OPS_ENV}={e.get(GEN2_OPS_ENV)!r} selects "
            f"{sorted(active)}, missing {sorted(required - set(active))}"
        )
    missing = [op for op in sorted(required) if not any(k.startswith(f"muse_glimmer.gen2.{op}[") for k in ids)]
    if missing:
        raise Gen2ContractError(f"{GEN2_ENV}=1 but the L1 kernel ids name no gen-2 kernel for ops {missing}: {ids}")
    if e.get(OVERLAY_ENV, "0") != "1":
        raise Gen2ContractError(f"a gated gen-2 run needs {OVERLAY_ENV}=1 (out-gen2/REPORT.md switches)")
    if e.get(OVERLAY_OPS_ENV):
        raise Gen2ContractError(f"{OVERLAY_OPS_ENV} selects an overlay subset; a gated run runs every overlay op")
    over = [op for op in required_overlay_ops() if not any(k.startswith(f"muse_overlay.{op}") for k in ids)]
    if over:
        raise Gen2ContractError(f"overlay ops {over} are not named in the L1 kernel ids: {ids}")
    return {"gen2": True, "ops": sorted(required), "overlay": list(required_overlay_ops())}


def check_gen2_backward(snapshot: Mapping[str, Mapping[str, Any]], env: Mapping[str, str] | None = None) -> list[str]:
    """Problems with a ``snapshot_backward_runtime()`` under gen 2 (empty list = fine)."""
    if not gen2_requested(env):
        return []
    bad = []
    for kind, rec in snapshot.items():
        ids = [str(rec.get("kernel_id", ""))] + [str(k) for k in rec.get("kernel_ids") or []]
        if any(GEN1_BACKWARD_MARK in k for k in ids):
            bad.append(f"backward {kind}: gen-1 fixed-leaf kernel {rec.get('kernel_id')} under {GEN2_ENV}=1 (item 28)")
    return bad


# The trainer backward records of a gated gen-2 step (FIX_REVIEW m-2: a positive list, not only the absence of
# fixed_leaf). Recorded by every M2/M3-lite gen-2 run (out-m2, out-m3lite trainer-bwd-rank*.jsonl, 1.0 and 1.5).
GEN2_BACKWARD_KERNELS: dict[str, str] = {
    "fused_post_norm_residual_pre_norm":
        "rl_engine._C.fused_add_norm_backward+rl_engine.ops.autograd.vjp_fp32.reduce_rows_fp32",
    "muse_gen2_seg8": "rlkernel.det_gemm.cublaslt_nosplitk.v1",
}


def check_gen2_backward_required(snapshot: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Problems with one step's gen-2 backward snapshot: every :data:`GEN2_BACKWARD_KERNELS` kind ran
    (``execution_count`` > 0) with exactly its kernel id, no other kind was recorded, no fixed-leaf id."""
    bad = check_gen2_backward(snapshot, {GEN2_ENV: "1"})
    for kind, want in GEN2_BACKWARD_KERNELS.items():
        rec = snapshot.get(kind)
        if rec is None:
            bad.append(f"backward {kind}: no record (the gen-2 backward did not run; item 28)")
            continue
        if str(rec.get("kernel_id")) != want:
            bad.append(f"backward {kind}: kernel {rec.get('kernel_id')!r}, the gated gen-2 one is {want!r}")
        if not isinstance(rec.get("execution_count"), int) or rec["execution_count"] <= 0:
            bad.append(f"backward {kind}: execution_count {rec.get('execution_count')!r}")
    for kind in sorted(set(snapshot) - set(GEN2_BACKWARD_KERNELS)):
        bad.append(f"backward {kind}: not a gated gen-2 backward kind {sorted(GEN2_BACKWARD_KERNELS)}")
    return bad


# ------------------------------------------------------------------ base weight digests ---
_DIGEST_CHUNK = 1 << 26
_MULT = 0x9E3779B97F4A7C15 - (1 << 64)  # golden-ratio constant as a signed int64


def tensor_digest(t: Any) -> int:
    """64-bit position-weighted content digest of a 16-bit tensor, computed on its device (moved here from
    the SGLang ``weights_view`` so the trainer computes the same ``base_sha256``)."""
    import torch

    flat = t.detach().reshape(-1).view(torch.int16)
    acc = torch.zeros((), dtype=torch.int64, device=flat.device)
    for lo in range(0, flat.numel(), _DIGEST_CHUNK):
        part = flat[lo : lo + _DIGEST_CHUNK].to(torch.int64) & 0xFFFF
        idx = torch.arange(lo, lo + part.numel(), dtype=torch.int64, device=flat.device)
        acc += ((part + 1) * (idx * _MULT + 0x5851F42D)).sum()
    return int(acc.item()) & ((1 << 64) - 1)


_GUARD_CHUNK = 1 << 25  # int32 elements per product chunk of position_digest (128 MiB transient)


def position_digest(t: Any) -> Any:
    """``_position_digest_ref`` (the definition), through the one-launch Triton path on CUDA."""
    return position_digests([t])[0]


def _position_digest_ref(t: Any) -> Any:
    """Position-aware integer digest of a tensor as a 0-dim int64 tensor on its device (no host sync): the
    raw bits as int32 words ``x[r, c]`` (rows = the leading dim) weighted ``x * cw[c]`` (odd 31-bit column
    weights, int32 wrap), row sums ``s[r]`` (mod 2^32), then ``sum s[r] * rw[r]`` (64-bit row weights, int64
    wrap). Any 4-byte block moved to another row or column (a misplaced FSDP2 shard, swapped rows, a shifted
    regather) changes it; plain sums do not (FIX_REVIEW M-2). The product is chunked by rows, so the extra
    memory is <= 128 MiB, not an int64 copy of the tensor. Exact integer math: equal on every rank and run."""
    import torch

    x = t.detach()
    if not x.is_contiguous():
        x = x.contiguous()
    nbytes = x.numel() * x.element_size()
    if x.element_size() == 4 or (x.element_size() == 2 and nbytes % 4 == 0):
        words = x.reshape(-1).view(torch.int32)
    elif x.element_size() == 2:
        words = x.reshape(-1).view(torch.int16).to(torch.int32)
    else:
        raise TypeError(f"position_digest: unsupported dtype {x.dtype}")
    n = words.numel()
    rows = int(x.shape[0]) if x.dim() >= 2 and x.shape[0] > 0 and n % int(x.shape[0]) == 0 else 1
    cols = n // rows if rows else 0
    acc = torch.zeros((), dtype=torch.int64, device=x.device)
    if n == 0:
        return acc
    m = words.view(rows, cols)
    ci = torch.arange(cols, dtype=torch.int64, device=x.device)
    cw = (((ci * 0x9E3779B1 + 0x7F4A7C15) & 0x7FFFFFFF) | 1).to(torch.int32)
    step = max(1, _GUARD_CHUNK // max(cols, 1))
    for lo in range(0, rows, step):
        part = m[lo : lo + step]
        s = (part * cw).sum(dim=1, dtype=torch.int32).to(torch.int64)
        rw = torch.arange(lo, lo + part.shape[0], dtype=torch.int64, device=x.device) * _MULT + 0x5851F42D
        acc += (s * rw).sum()
    return acc


# One Triton launch for a list of tensors (the item-27 guard digests a layer's 25 tensors in every grad forward
# and again in its backward): the same exact integer math as position_digest, bit-equal by construction.
# Column weight cw[c] and row weight rw[r] depend only on the index, so one table per device serves every
# tensor; the tables are built with the reference torch expressions.
_PD_BLOCK_R = 8
_PD_BLOCK_C = 512
_PD_PROGRAMS = 264  # per tensor: 2 per H100 SM; tensors with fewer row blocks leave the extra programs idle
_pd_kernel = None
_PD_TABLES: dict[Any, tuple[Any, Any]] = {}


def _pd_build():
    import triton
    import triton.language as tl

    @triton.jit
    def _pdigest(meta, cw, rw, out, T, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr, PROGRAMS: tl.constexpr):
        pid = tl.program_id(0)
        t = tl.program_id(1)
        base = tl.load(meta + t).to(tl.pointer_type(tl.int32))
        rows = tl.load(meta + T + t)
        cols = tl.load(meta + 2 * T + t)
        roffs = tl.arange(0, BLOCK_R).to(tl.int64)
        coffs = tl.arange(0, BLOCK_C).to(tl.int64)
        acc = tl.zeros([BLOCK_R], dtype=tl.int64)
        start = pid.to(tl.int64) * BLOCK_R
        for r0 in range(start, rows, PROGRAMS * BLOCK_R):
            r = r0 + roffs
            rm = r < rows
            s = tl.zeros([BLOCK_R], dtype=tl.int32)
            for c0 in range(0, cols, BLOCK_C):
                c = c0 + coffs
                cm = c < cols
                w = tl.load(cw + c, mask=cm, other=0)
                x = tl.load(base + r[:, None] * cols + c[None, :], mask=rm[:, None] & cm[None, :], other=0)
                # int32 products and row sums wrap mod 2^32 (order free), as (part * cw).sum(dtype=int32)
                s += tl.sum(x * w[None, :], axis=1).to(tl.int32)
            rwv = tl.load(rw + r, mask=rm, other=0)
            acc += s.to(tl.int64) * rwv  # sign-extended row sum x 64-bit row weight, int64 wrap
        tl.atomic_add(out + t, tl.sum(acc, axis=0))

    return _pdigest


def _pd_words(x: Any) -> tuple[Any, int, int] | None:
    """(int32 word view, rows, cols) as position_digest reads it, or None for the reference path."""
    import torch

    if not x.is_cuda or not x.is_contiguous() or x.numel() == 0 or x.data_ptr() % 4:
        return None
    if not (x.element_size() == 4 or (x.element_size() == 2 and (x.numel() * 2) % 4 == 0)):
        return None
    words = x.reshape(-1).view(torch.int32)
    n = words.numel()
    rows = int(x.shape[0]) if x.dim() >= 2 and x.shape[0] > 0 and n % int(x.shape[0]) == 0 else 1
    return words, rows, n // rows


def _pd_tables(device: Any, rows: int, cols: int) -> tuple[Any, Any]:
    import torch

    hit = _PD_TABLES.get(device)
    if hit is not None and hit[0].numel() >= cols and hit[1].numel() >= rows:
        return hit
    nc = max(cols, hit[0].numel() if hit else 0, 1 << 12)
    nr = max(rows, hit[1].numel() if hit else 0, 1 << 12)
    ci = torch.arange(nc, dtype=torch.int64, device=device)
    cw = (((ci * 0x9E3779B1 + 0x7F4A7C15) & 0x7FFFFFFF) | 1).to(torch.int32)
    rw = torch.arange(0, nr, dtype=torch.int64, device=device) * _MULT + 0x5851F42D
    _PD_TABLES[device] = (cw, rw)
    return cw, rw


def position_digests(tensors: list[Any]) -> Any:
    """``[len(tensors)]`` int64: ``position_digest`` of each tensor (bit-equal), one Triton launch for the CUDA
    tensors of one device; anything else takes the reference path. No host sync (the pointer table is a
    pinned, non-blocking upload)."""
    import torch

    xs = [t.detach() for t in tensors]
    views = [_pd_words(x) for x in xs]
    dev = xs[0].device if xs else None
    if not xs or any(v is None for v in views) or any(x.device != dev for x in xs):
        return torch.stack([_position_digest_ref(x) for x in xs])
    global _pd_kernel
    if _pd_kernel is None:
        _pd_kernel = _pd_build()
    n_t = len(xs)
    cw, rw = _pd_tables(dev, max(v[1] for v in views), max(v[2] for v in views))
    meta_h = torch.tensor([v[0].data_ptr() for v in views] + [v[1] for v in views] + [v[2] for v in views],
                          dtype=torch.int64).pin_memory()
    meta = meta_h.to(dev, non_blocking=True)
    out = torch.zeros(n_t, dtype=torch.int64, device=dev)
    with torch.cuda.device(dev):
        _pd_kernel[(_PD_PROGRAMS, n_t)](meta, cw, rw, out, n_t, BLOCK_R=_PD_BLOCK_R, BLOCK_C=_PD_BLOCK_C,
                                        PROGRAMS=_PD_PROGRAMS)
    return out


def digest_table_sha256(digests: Mapping[str, int]) -> str:
    """SHA-256 over the (HF name, 64-bit digest) table: the ``base_sha256`` evidence field of both sides."""
    import hashlib

    h = hashlib.sha256()
    for name, d in sorted(digests.items()):
        h.update(f"{name}:{d:016x}\n".encode())
    return h.hexdigest()


# ------------------------------------------------------------------ fixed-leaf tripwire ---
_TRIP = {"installed": False, "calls": 0}
_TRIP_LOCK = threading.Lock()


def install_fixed_leaf_tripwire() -> None:
    """Count every CUDA fixed-leaf forward GEMM of this process (idempotent)."""
    with _TRIP_LOCK:
        if _TRIP["installed"]:
            return
        from rl_engine.backends.cuda.gemm import det_gemm as cuda_gemm

        native = cuda_gemm.fixed_leaf_linear

        def fixed_leaf_linear(a, weight):
            _TRIP["calls"] += 1
            return native(a, weight)

        fixed_leaf_linear.__wrapped__ = native  # type: ignore[attr-defined]
        cuda_gemm.fixed_leaf_linear = fixed_leaf_linear
        _TRIP["installed"] = True


def fixed_leaf_calls() -> int:
    if not _TRIP["installed"]:
        raise RuntimeError("fixed-leaf tripwire not installed")
    return int(_TRIP["calls"])


_LAYERS = {"installed": False, "calls": 0}


def install_layer_counter() -> None:
    """Count L1 ``decoder_layer`` calls (``forward_train`` / ``forward_paged`` look the function up as a
    module global), so a forward-evidence record reports the layers that RAN, not the configured count."""
    with _TRIP_LOCK:
        if _LAYERS["installed"]:
            return
        from rl_engine.models.muse_glimmer import model as l1_model

        native = l1_model.decoder_layer

        def decoder_layer(*args, **kwargs):
            _LAYERS["calls"] += 1
            return native(*args, **kwargs)

        decoder_layer.__wrapped__ = native  # type: ignore[attr-defined]
        l1_model.decoder_layer = decoder_layer
        _LAYERS["installed"] = True


def layer_calls() -> int:
    if not _LAYERS["installed"]:
        raise RuntimeError("layer counter not installed")
    return int(_LAYERS["calls"])


def fallback_free(calls_before: int, env: Mapping[str, str] | None = None) -> bool:
    """A forward is fallback free unless gen 2 is on and a fixed-leaf GEMM ran since ``calls_before``."""
    if not gen2_requested(env):
        return True
    return fixed_leaf_calls() == calls_before


__all__ = [
    "Gen2ContractError",
    "check_gen2_backward",
    "digest_table_sha256",
    "tensor_digest",
    "check_gen2_contract",
    "fallback_free",
    "fixed_leaf_calls",
    "gen2_requested",
    "install_fixed_leaf_tripwire",
    "install_layer_counter",
    "layer_calls",
    "required_gen2_ops",
    "required_overlay_ops",
]
