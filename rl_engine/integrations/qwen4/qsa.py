# SPDX-License-Identifier: Apache-2.0
"""Stable QSA selection for the eager vLLM Qwen4 indexer."""

from functools import partial

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from rl_engine.models.qwen4.spec import LAYER_TYPES, TEXT_SEMANTICS


class _StableSelection(TorchDispatchMode):
    """Intercept only the two output-buffer ops used by vLLM's paged QSA."""

    def __init__(self, select):
        super().__init__()
        self.select = select
        self.rows = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func not in (
            torch.ops._C.persistent_topk.default,
            torch.ops._C.cooperative_topk.default,
        ):
            return func(*args, **(kwargs or {}))
        scores, visible, out, _, k, _ = args
        if k != TEXT_SEMANTICS["indexer_budget_blocks"]:
            raise NotImplementedError("expected the Qwen4 top-512 block budget")
        self.select(scores, torch.zeros_like(visible), visible, k, out=out)
        self.rows += len(scores)
        return None


def _forward(native, select, *args, **kwargs):
    with _StableSelection(select) as mode:
        selected, prepared = native(*args, **kwargs)
    # vLLM's memory profiling forward has no metadata and performs no selection.
    if mode.rows != len(selected) and native.__self__._metadata() is not None:
        raise RuntimeError("vLLM bypassed stable QSA selection")
    return selected, prepared


def install_stable_qsa(layers, select):
    for layer, kind in zip(layers, LAYER_TYPES, strict=True):
        if kind == "full_attention":
            indexer = layer.self_attn.indexer
            # Route around FlashInfer GVR2, which does not call the torch ops.
            indexer.topk_backend = "persistent"
            indexer.forward = partial(_forward, indexer.forward, select)
