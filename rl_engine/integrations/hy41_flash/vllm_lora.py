# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""vLLM's LoRA manager with Hy4.1-flash's adapter checks.

Loading, packing, slots and the LoRA kernels stay vLLM's. This adds, for the models of
``vllm_model`` only:

- before loading: :func:`lora_targets.check_adapter` on the tensor names and shapes;
- after loading: every adapted projection is read back from its GPU slot;
- at start-up: the latent up-projection gets :class:`LatentUpProjectionWithLoRA`. vLLM's
  generic wrapper forwards ``accumulates_residual`` from the base layer, so the MoE runner
  passes ``residual=``, which that wrapper's ``forward`` does not take.
"""

from __future__ import annotations

import pathlib
from collections.abc import Iterator
from typing import Any

import torch
from vllm.lora.layers import FusedMoEWithLoRA, ReplicatedLinearWithLoRA
from vllm.lora.request import _TensorLoRARequest
from vllm.lora.utils import get_adapter_absolute_path
from vllm.lora.worker_manager import LRUCacheWorkerLoRAManager

from rl_engine.integrations.hy41_flash.lora_targets import (
    FlashLoraLayout,
    LoraTarget,
    LoraTargetError,
    check_adapter,
)


def read_adapter(adapter_dir: str) -> tuple[dict[str, tuple[int, ...]], dict[str, Any]]:
    """Tensor shapes by name and the PEFT config, without reading any tensor data."""
    import json

    from safetensors import safe_open

    root = pathlib.Path(adapter_dir)
    path = root / "adapter_model.safetensors"
    if not path.is_file():
        raise LoraTargetError(f"{root}: Hy4.1-flash adapters must be adapter_model.safetensors")
    with safe_open(path, framework="pt") as f:
        shapes = {name: tuple(f.get_slice(name).get_shape()) for name in f.keys()}
    return shapes, json.loads((root / "adapter_config.json").read_text())


def _slots(wrapper, weights, slot: int) -> Iterator[tuple[int, torch.Tensor, torch.Tensor]]:
    """``(slice, source, buffer)`` for A and B of every slice the adapter fills."""
    if isinstance(wrapper, FusedMoEWithLoRA):
        w13_a, w13_b = wrapper.w13_lora_a_stacked, wrapper.w13_lora_b_stacked
        cut = (wrapper._slice_w13_a, wrapper._slice_w13_b)
        cut_w2 = (wrapper._slice_w2_a, wrapper._slice_w2_b)
        for i, (a, b, (cut_a, cut_b)) in enumerate(
            (
                (w13_a[0], w13_b[0], cut),
                (wrapper.w2_lora_a_stacked[0], wrapper.w2_lora_b_stacked[0], cut_w2),
                (w13_a[1], w13_b[1], cut),
            )
        ):
            yield i, cut_a(weights.lora_a[i]), a[slot]
            yield i, cut_b(weights.lora_b[i]), b[slot]
        return
    lora_a, lora_b = weights.lora_a, weights.lora_b
    if wrapper.tp_size > 1:
        lora_a, lora_b = wrapper.slice_lora_a(lora_a), wrapper.slice_lora_b(lora_b)
    if not isinstance(lora_a, list):
        lora_a, lora_b = [lora_a], [lora_b]
    for i, (a, b) in enumerate(zip(lora_a, lora_b, strict=True)):
        if a is not None and b is not None:
            yield i, a, wrapper.lora_a_stacked[i][slot, 0]
            yield i, b, wrapper.lora_b_stacked[i][slot, 0]


def _holds(buffer: torch.Tensor, source: torch.Tensor) -> bool:
    """Whether the slot holds ``source`` in its leading rows and columns, and zeros elsewhere."""
    if any(s > n for s, n in zip(source.shape, buffer.shape)):
        return False
    want = torch.zeros_like(buffer)
    want[tuple(slice(n) for n in source.shape)] = source.to(buffer)
    return torch.equal(want, buffer)


def check_slots(manager, lora_id: int, targets: list[LoraTarget], root: str = "") -> int:
    """Read an active adapter back from the GPU; the number of slices checked.

    ``root`` is the text model's prefix in the wrapped model. Raises
    :class:`LoraTargetError` for a target whose slice the slot does not hold. Layers on
    another pipeline stage are skipped.
    """
    slot = manager.lora_index_to_id.index(lora_id)
    lora = manager._registered_adapters[lora_id]
    wanted: dict[str, set[int]] = {}
    for target in targets:
        wanted.setdefault(target.module, set()).add(target.slice_index or 0)
    lost, checked = [], 0
    for module, slices in wanted.items():
        name = root + module
        wrapper = manager.modules.get(name)
        if wrapper is None:
            if not _on_other_stage(manager.model, name):
                lost.append(f"{module}: vLLM did not wrap this module")
            continue
        weights = lora.get_lora(name)
        held = {i: True for i in slices} if weights is not None else {}
        seen = set()
        for i, source, buffer in _slots(wrapper, weights, slot) if weights is not None else ():
            seen.add(i)
            held[i] = held.get(i, True) and _holds(buffer, source)
        lost += [
            f"{module}: slice {i} is not in the GPU slot"
            for i in sorted(slices)
            if i not in seen or not held.get(i)
        ]
        checked += len(seen & slices)
    if lost:
        raise LoraTargetError(f"adapter {lora_id} was only partly applied:\n  " + "\n  ".join(lost))
    return checked


def _on_other_stage(model, name: str) -> bool:
    from vllm.model_executor.models.utils import is_pp_missing_parameter

    return is_pp_missing_parameter(name, model)


class LatentUpProjectionWithLoRA(ReplicatedLinearWithLoRA):
    """The wrapper for Flash's ``LatentUpProjection``, which can add the shared output itself."""

    def forward(self, input_: torch.Tensor, residual: torch.Tensor | None = None):
        if residual is None:
            return super().forward(input_)
        output, bias = self.base_layer(input_, residual)
        return self._apply_lora_to_output(input_, output), bias


class Hy41WorkerLoRAManager(LRUCacheWorkerLoRAManager):
    """vLLM's worker LoRA manager; other models pass through unchanged."""

    _rlk_layout: FlashLoraLayout | None = None
    _rlk_root = ""

    def create_lora_manager(self, model, vllm_config) -> Any:
        model = super().create_lora_manager(model, vllm_config)
        root = getattr(model, "rlk_lora_root", None)
        if root is None:
            return model
        self._rlk_root = root
        self._rlk_layout = FlashLoraLayout.from_config(vllm_config.model_config.hf_text_config)
        manager = self._adapter_manager
        missing = [
            name
            for name in sorted({root + t.module for t in self._rlk_layout.targets().values()})
            if name not in manager.modules and not _on_other_stage(model, name)
        ]
        if missing and manager.lora_config.target_modules is None:
            raise RuntimeError(f"vLLM did not wrap these Hy4.1-flash LoRA targets: {missing}")
        for name, wrapper in manager.modules.items():
            if name.endswith(".mlp.routed_expert_up_proj"):
                # Same state, so the MoE runner's reference to this wrapper stays valid.
                wrapper.__class__ = LatentUpProjectionWithLoRA
        return model

    def _rlk_targets(self, request) -> list[LoraTarget]:
        assert self._rlk_layout is not None
        if isinstance(request, _TensorLoRARequest):
            assert request._lora_tensors is not None
            shapes = {name: tuple(t.shape) for name, t in request._lora_tensors.items()}
            return check_adapter(self._rlk_layout, shapes, request._peft_config)
        return check_adapter(
            self._rlk_layout, *read_adapter(get_adapter_absolute_path(request.lora_path))
        )

    def add_adapter(self, lora_request) -> bool:
        load = lora_request.lora_int_id not in self.list_adapters() or lora_request.load_inplace
        if self._rlk_layout is None or not load:
            return super().add_adapter(lora_request)
        targets = self._rlk_targets(lora_request)
        loaded = super().add_adapter(lora_request)
        try:
            check_slots(self._adapter_manager, lora_request.lora_int_id, targets, self._rlk_root)
        except LoraTargetError:
            self.remove_adapter(lora_request.lora_int_id)
            raise
        return loaded
