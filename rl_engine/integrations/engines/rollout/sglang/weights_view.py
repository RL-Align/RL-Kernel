# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Zero-copy HF-name views of the parameters SGLang loaded (plan 6.1 "Weight views").

Ported from [I] origin/test-Inkling ae646522b
``rl_engine/integrations/engines/rollout/sglang/inkling2_strict/weights.py``
(``SGLangWeightViews``: parameter table, storage signature, version bump, rebuild on new
storage, ``verify_against_checkpoint``), generalized over a name map (``sglang_slice``) and
with the plan's fixes: look-through of ``.base_layer`` (SGLang LoRA wrappers), a GPU 64-bit
content digest per view (rechecked after every load / resume), and a checkpoint check that
covers the raw offset norms and the zero padding rows of ``lm_head``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable
from typing import Any

import torch

_DIGEST_CHUNK = 1 << 26
_MULT = 0x9E3779B97F4A7C15 - (1 << 64)  # golden-ratio constant as a signed int64


def tensor_digest(t: torch.Tensor) -> int:
    """64-bit position-weighted content digest, computed on the tensor's device."""
    flat = t.detach().reshape(-1).view(torch.int16)
    acc = torch.zeros((), dtype=torch.int64, device=flat.device)
    for lo in range(0, flat.numel(), _DIGEST_CHUNK):
        part = flat[lo : lo + _DIGEST_CHUNK].to(torch.int64) & 0xFFFF
        idx = torch.arange(lo, lo + part.numel(), dtype=torch.int64, device=flat.device)
        acc += ((part + 1) * (idx * _MULT + 0x5851F42D)).sum()
    return int(acc.item()) & ((1 << 64) - 1)


class SGLangWeightViews:
    """``get(hf_name)`` over the SGLang model's parameters as they are now.

    ``slice_of(hf_name)`` returns ``(param_name, start, rows)``; a parameter missing under its
    plain name is looked up under ``.base_layer.`` (SGLang's LoRA wrappers keep the base there).
    """

    def __init__(self, model: torch.nn.Module, slice_of: Callable[[str], Any]):
        self.model = model
        self.slice_of = slice_of
        self.params = dict(model.named_parameters())
        self.signature = self.storage_signature()
        self.handed: dict[str, torch.Tensor] = {}
        self.digests: dict[str, int] = {}

    def _param(self, name: str) -> tuple[str, torch.nn.Parameter]:
        if name in self.params:
            return name, self.params[name]
        owner, _, leaf = name.rpartition(".")
        wrapped = f"{owner}.base_layer.{leaf}"
        if wrapped in self.params:
            return wrapped, self.params[wrapped]
        raise KeyError(f"no SGLang parameter {name} (nor {wrapped})")

    def get(self, hf_name: str) -> torch.Tensor:
        s = self.slice_of(hf_name)
        _, param = self._param(s.param)
        data = param.data
        if s.rows is not None:
            if s.start + s.rows > data.shape[0]:
                raise ValueError(f"{hf_name}: rows {s.start}+{s.rows} beyond {s.param} {tuple(data.shape)}")
            data = data.narrow(0, s.start, s.rows)
        elif s.start:
            raise ValueError(f"{hf_name}: a start without a row count")
        if not data.is_contiguous():
            raise ValueError(f"{hf_name}: SGLang view is not contiguous (a copy would detach it)")
        self.handed[hf_name] = data
        return data

    def storage_signature(self) -> tuple:
        return tuple(
            (name, p.data.data_ptr(), tuple(p.data.shape), p.data.dtype)
            for name, p in self.params.items()
        )

    def current(self) -> bool:
        """True while every parameter object and storage is the one these views read."""
        now = dict(self.model.named_parameters())
        if now.keys() != self.params.keys() or any(now[k] is not v for k, v in self.params.items()):
            return False
        return self.storage_signature() == self.signature

    def mark_updated(self) -> None:
        """Bump the version counter of every view handed out (in-place loads keep storage but
        must invalidate L1 caches keyed on ``_version``)."""
        from torch.autograd.graph import increment_version

        for tensor in self.handed.values():
            try:
                increment_version(tensor)
            except RuntimeError:  # inference tensors have no version counter
                pass

    def compute_digests(self) -> dict[str, int]:
        self.digests = {n: tensor_digest(t) for n, t in sorted(self.handed.items())}
        return self.digests

    def base_sha256(self) -> str:
        """SHA-256 over the (name, 64-bit digest) table: the ``base_sha256`` evidence field."""
        h = hashlib.sha256()
        for name, d in sorted(self.digests.items()):
            h.update(f"{name}:{d:016x}\n".encode())
        return h.hexdigest()


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().reshape(-1).view(torch.uint8)


def verify_against_checkpoint(
    views: SGLangWeightViews,
    get_ref: Callable[[str], torch.Tensor],
    names: Iterable[str],
    *,
    lm_head_param: str | None = "lm_head.weight",
    vocab: int | None = None,
) -> dict[str, Any]:
    """Bitwise compare each view with ``get_ref(name)`` (raw checkpoint bytes); also checks
    that the padding rows of ``lm_head`` are zero. Returns ``{checked, mismatched, padding}``."""
    mismatched, checked = [], 0
    for n in sorted(names):
        ref = get_ref(n)
        got = views.get(n)
        same = (
            tuple(got.shape) == tuple(ref.shape)
            and got.dtype == ref.dtype
            and torch.equal(_bytes(got.cpu()), _bytes(ref))
        )
        checked += 1
        if not same:
            mismatched.append({"name": n, "got": [list(got.shape), str(got.dtype)], "ref": [list(ref.shape), str(ref.dtype)]})
    padding = None
    if lm_head_param is not None and vocab is not None:
        _, param = views._param(lm_head_param)
        pad = param.data[vocab:]
        padding = {"rows": int(pad.shape[0]), "nonzero": int((pad != 0).sum().item()) if pad.numel() else 0}
        if padding["nonzero"]:
            mismatched.append({"name": lm_head_param + "[padding]", "nonzero": padding["nonzero"]})
    return {"checked": checked, "mismatched": mismatched, "padding": padding}
