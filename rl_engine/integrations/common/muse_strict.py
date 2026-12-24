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
