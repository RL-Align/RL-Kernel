# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Load ``model.visual.*`` tensors for the Qwen4 ViT / merger (QW4-57/58)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import torch
from torch import Tensor

from rl_engine.models.qwen4.vision_merger import Qwen4VisionPatchMerger, Qwen4VisionTower
from rl_engine.models.qwen4.vision_vit import LinearBackend, Qwen4VisionViT

VISUAL_PREFIX = "model.visual."
# Merger belongs to QW4-58; skipped when loading a ViT-only module.
MERGER_PREFIX = "model.visual.merger."
MERGER_LOCAL_PREFIX = "merger."


def _index_path(checkpoint_dir: Path) -> Path:
    return checkpoint_dir / "model.safetensors.index.json"


def visual_weight_map(checkpoint_dir: str | Path) -> dict[str, str]:
    """Return ``{tensor_name: shard_filename}`` for all ``model.visual.*`` keys."""
    root = Path(checkpoint_dir)
    index = json.loads(_index_path(root).read_text())
    weight_map: Mapping[str, str] = index["weight_map"]
    return {k: v for k, v in weight_map.items() if k.startswith(VISUAL_PREFIX)}


def load_visual_state_dict(
    checkpoint_dir: str | Path,
    *,
    include_merger: bool = False,
    only_merger: bool = False,
    device: torch.device | str = "cpu",
) -> dict[str, Tensor]:
    """Load vision tensors from the released sharded safetensors.

    Shards also contain text/MoE weights; only the listed ``model.visual.*``
    keys are read via ``safe_open`` so host memory stays bounded.

    ``only_merger=True`` loads just ``model.visual.merger.*`` (QW4-58
    merger-only bring-up) and ignores the rest of the ViT.
    """
    from safetensors import safe_open

    if only_merger and not include_merger:
        # only_merger implies merger keys; keep the flag orthogonal for callers.
        include_merger = True

    root = Path(checkpoint_dir)
    mapping = visual_weight_map(root)
    by_shard: dict[str, list[str]] = {}
    for name, shard in mapping.items():
        if only_merger:
            if not name.startswith(MERGER_PREFIX):
                continue
        elif not include_merger and name.startswith(MERGER_PREFIX):
            continue
        by_shard.setdefault(shard, []).append(name)

    out: dict[str, Tensor] = {}
    device_s = str(device)
    for shard, names in by_shard.items():
        with safe_open(root / shard, framework="pt", device=device_s) as handle:
            for name in names:
                out[name] = handle.get_tensor(name)
    return out


def vit_state_dict_from_visual(visual: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Map HF ``model.visual.*`` names onto ``Qwen4VisionViT`` parameter names."""
    converted: dict[str, Tensor] = {}
    for name, tensor in visual.items():
        if name.startswith(MERGER_PREFIX):
            continue
        if not name.startswith(VISUAL_PREFIX):
            raise ValueError(f"expected {VISUAL_PREFIX!r} prefix, got {name!r}")
        local = name[len(VISUAL_PREFIX) :]
        converted[local] = tensor
    return converted


def merger_state_dict_from_visual(visual: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Map HF ``model.visual.merger.*`` names onto ``Qwen4VisionPatchMerger`` names."""
    converted: dict[str, Tensor] = {}
    for name, tensor in visual.items():
        if not name.startswith(MERGER_PREFIX):
            continue
        converted[name[len(MERGER_PREFIX) :]] = tensor
    if not converted:
        raise ValueError("no model.visual.merger.* tensors in visual state dict")
    return converted


def tower_state_dict_from_visual(visual: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Map HF ``model.visual.*`` onto ``Qwen4VisionTower`` (``vit.*`` + ``merger.*``)."""
    state: dict[str, Tensor] = {}
    for name, tensor in visual.items():
        if not name.startswith(VISUAL_PREFIX):
            raise ValueError(f"expected {VISUAL_PREFIX!r} prefix, got {name!r}")
        local = name[len(VISUAL_PREFIX) :]
        if local.startswith(MERGER_LOCAL_PREFIX):
            state[local] = tensor
        else:
            state[f"vit.{local}"] = tensor
    return state


def load_qwen4_vision_vit(
    checkpoint_dir: str | Path,
    module: Qwen4VisionViT | None = None,
    *,
    frozen: bool = True,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = torch.bfloat16,
    linear_backend: LinearBackend = "det_gemm",
) -> Qwen4VisionViT:
    """Construct (or fill) a ViT and load released BF16 vision weights.

    Default ``linear_backend`` is ``det_gemm`` (strict WS1 path). Pass
    ``linear_backend="pytorch"`` for the HF-eager float32 gold / CPU fixtures.

    When ``module`` is supplied, its dtype is preserved; ``dtype`` only applies
    to the internally constructed module (callers that build an fp32 module for
    HF bitwise parity keep that precision).
    """
    constructed = module is None
    vit = (
        module
        if module is not None
        else Qwen4VisionViT(frozen=frozen, linear_backend=linear_backend)
    )
    visual = load_visual_state_dict(checkpoint_dir, include_merger=False, device="cpu")
    state = vit_state_dict_from_visual(visual)
    # strict=True already raises on missing/unexpected keys.
    vit.load_state_dict(state, strict=True)
    if constructed and dtype is not None:
        vit = vit.to(dtype=dtype)
    vit = vit.to(device=device)
    vit.apply_freeze_policy(frozen)
    return vit


def load_qwen4_vision_merger(
    checkpoint_dir: str | Path,
    module: Qwen4VisionPatchMerger | None = None,
    *,
    frozen: bool = True,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = torch.bfloat16,
    linear_backend: LinearBackend = "det_gemm",
) -> Qwen4VisionPatchMerger:
    """Construct (or fill) the QW4-58 merger and load released weights."""
    constructed = module is None
    merger = (
        module
        if module is not None
        else Qwen4VisionPatchMerger(frozen=frozen, linear_backend=linear_backend)
    )
    visual = load_visual_state_dict(
        checkpoint_dir, include_merger=True, only_merger=True, device="cpu"
    )
    merger.load_state_dict(merger_state_dict_from_visual(visual), strict=True)
    if constructed and dtype is not None:
        merger = merger.to(dtype=dtype)
    merger = merger.to(device=device)
    merger.apply_freeze_policy(frozen)
    return merger


def load_qwen4_vision_tower(
    checkpoint_dir: str | Path,
    module: Qwen4VisionTower | None = None,
    *,
    frozen: bool = True,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = torch.bfloat16,
    linear_backend: LinearBackend = "det_gemm",
) -> Qwen4VisionTower:
    """Construct (or fill) ViT+merger and load all ``model.visual.*`` weights.

    Default ``linear_backend`` is ``det_gemm``; pass ``"pytorch"`` for HF-gold /
    CPU float32 fixtures.
    """
    constructed = module is None
    tower = (
        module
        if module is not None
        else Qwen4VisionTower(frozen=frozen, linear_backend=linear_backend)
    )
    visual = load_visual_state_dict(checkpoint_dir, include_merger=True, device="cpu")
    tower.load_state_dict(tower_state_dict_from_visual(visual), strict=True)
    if constructed and dtype is not None:
        tower = tower.to(dtype=dtype)
    tower = tower.to(device=device)
    tower.apply_freeze_policy(frozen)
    return tower


def tower_state_dict_to_hf(state: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Map ``Qwen4VisionTower`` keys onto flat HF ``Qwen4MoeVisionModel`` names."""
    converted: dict[str, Tensor] = {}
    for name, tensor in state.items():
        if name.startswith("vit."):
            converted[name[len("vit.") :]] = tensor
        elif name.startswith(MERGER_LOCAL_PREFIX):
            converted[name] = tensor
        else:
            raise ValueError(f"unexpected tower key {name!r}")
    return converted
