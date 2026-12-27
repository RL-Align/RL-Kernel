# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Zero-copy HF-name views of the parameters SGLang loaded (plan 6.1 "Weight views").

Ported from [I] origin/test-Inkling ae646522b
``rl_engine/integrations/engines/rollout/sglang/inkling2_strict/weights.py``
(``SGLangWeightViews``: parameter table, storage signature, version bump, rebuild on new
storage, ``verify_against_checkpoint``), generalized over a name map (``sglang_slice``) and
with the plan's fixes: look-through of ``.base_layer`` (SGLang LoRA wrappers), a GPU 64-bit
content digest per view (recomputed after every load; memory-saver resume is refused by the
guards until a resume recheck exists), and a checkpoint check that
covers the raw offset norms and the zero padding rows of ``lm_head``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from itertools import chain
from operator import eq, is_
from typing import Any

import torch

from rl_engine.integrations.common.muse_strict import digest_table_sha256, tensor_digest

__all__ = ["SGLangWeightViews", "tensor_digest", "verify_against_checkpoint"]


class SGLangWeightViews:
    """``get(hf_name)`` over the SGLang model's parameters as they are now.

    ``slice_of(hf_name)`` returns ``(param_name, start, rows)``; a parameter missing under its
    plain name is looked up under ``.base_layer.`` (SGLang's LoRA wrappers keep the base there).
    """

    def __init__(self, model: torch.nn.Module, slice_of: Callable[[str], Any]):
        self.model = model
        self.slice_of = slice_of
        self.params = dict(model.named_parameters())
        self._modules = tuple(model.modules())
        self._children = [dict(m._modules) for m in self._modules]
        self._names, self._objects = self._registered_params()
        self._storages = self._param_storages()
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
            (name, p.data_ptr(), tuple(p.shape), p.dtype) for name, p in self.params.items()
        )

    def _registered_params(self) -> tuple[list[str], list[Any]]:
        tables = [m._parameters for m in self._modules]
        return list(chain.from_iterable(tables)), list(
            chain.from_iterable(t.values() for t in tables)
        )

    def _param_storages(self) -> tuple[list[int], list[torch.Size], list[torch.dtype]]:
        params = self.params.values()
        return [p.data_ptr() for p in params], [p.shape for p in params], [p.dtype for p in params]

    def current(self) -> bool:
        """True while every parameter object and storage is the one these views read. Every forward
        asks, so this compares what ``named_parameters`` walks (the submodules and parameters each
        module registers, by identity) without building its names."""
        if not all(map(eq, [m._modules for m in self._modules], self._children)):
            return False
        names, objects = self._registered_params()
        if names != self._names or not all(map(is_, objects, self._objects)):
            return False
        return self._param_storages() == self._storages

    def mark_updated(self) -> None:
        """Bump the version counter of every view handed out (in-place loads keep storage but
        must invalidate L1 caches keyed on ``_version``)."""
        from torch.autograd.graph import increment_version

        for name, tensor in self.handed.items():
            try:
                increment_version(tensor)
            except RuntimeError as exc:  # inference tensors have no version counter: L1 caches could go stale
                raise RuntimeError(
                    f"{name}: cannot invalidate L1 caches after an in-place load ({exc}); refusing to serve"
                ) from exc

    def compute_digests(self) -> dict[str, int]:
        self.digests = {n: tensor_digest(t) for n, t in sorted(self.handed.items())}
        return self.digests

    def base_sha256(self) -> str:
        """SHA-256 over the (name, 64-bit digest) table: the ``base_sha256`` evidence field."""
        return digest_table_sha256(self.digests)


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
    that the padding rows of ``lm_head`` are zero. Returns ``{checked, mismatched, padding}``.

    The bytes are compared on the view's device: the checkpoint tensor is copied there (one
    tensor at a time), instead of copying every view to the host and comparing on the CPU."""
    mismatched, checked = [], 0
    for n in sorted(names):
        ref = get_ref(n)
        got = views.get(n)
        same = (
            tuple(got.shape) == tuple(ref.shape)
            and got.dtype == ref.dtype
            and torch.equal(_bytes(got), _bytes(ref.to(got.device)))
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
