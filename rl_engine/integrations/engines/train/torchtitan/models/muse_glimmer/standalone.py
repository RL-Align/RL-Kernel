# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Build and load the strict TorchTitan Muse model without Miles' trainer (M1c, tests).

The same steps the TorchTitan training engine takes ([TT] ``torchtitan/training_engine.py:
340-416``): ``Config.build()`` on the meta device under the FP32 default dtype, ``to_empty``,
``init_weights``; then the base weights come from the checkpoint through this package's
state-dict adapter (``from_hf``), the way Miles' ``TiedCheckpointManager`` loads HF weights
(``miles/backends/torchtitan_utils/components.py:17-39``). LoRA goes through Miles' own
``lora.convert_model_config`` (``miles/backends/torchtitan_utils/lora.py:13-25``) when Miles is
importable, else fails (no private LoRA transform).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from rl_engine.integrations.engines.train.torchtitan.models.muse_glimmer import build_model_config
from rl_engine.integrations.engines.train.torchtitan.models.muse_glimmer.model import (
    MuseGlimmerTitanModel,
)
from rl_engine.integrations.engines.train.torchtitan.models.muse_glimmer.state_dict_adapter import (
    titan_to_hf,
)

__all__ = ["HF_LORA_TARGETS", "build_config", "build_model", "load_base_weights"]

# Miles hf_lora_targets, fully qualified (plan 0.1 item 4). Miles matches a dotted target with
# fnmatchcase against the FULL HF module name (miles/utils/lora/utils.py:12-13), hence "*.".
HF_LORA_TARGETS = (
    "*.self_attn.q_proj",
    "*.self_attn.k_proj",
    "*.self_attn.v_proj",
    "*.self_attn.o_proj",
    "*.mlp.gate_proj",
    "*.mlp.up_proj",
    "*.mlp.down_proj",
)


def build_config(
    root: str | Path,
    *,
    seq_len: int = 8192,
    lora: tuple[int, float] | None = None,
    targets: tuple[str, ...] = HF_LORA_TARGETS,
    fixture: bool = False,
    tp: int = 1,
):
    parallelism = SimpleNamespace(tensor_parallel_degree=tp)
    config = build_model_config(
        "standalone",
        parallelism=parallelism,
        seq_len=seq_len,
        hf_config={"_name_or_path": str(root)},
        fixture=fixture,
    )
    if lora is not None:
        from miles.backends.torchtitan_utils import lora as miles_lora

        rank, alpha = lora
        config = miles_lora.convert_model_config(
            config, hf_targets=list(targets), rank=rank, alpha=alpha
        )
    return config


def load_base_weights(model: MuseGlimmerTitanModel, root: str | Path) -> dict[str, Any]:
    """Copy the checkpoint's text weights into every non-adapter parameter (all must exist)."""
    from safetensors import safe_open

    root = Path(root)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    adapter = type(model).state_dict_adapter_cls(model.config, str(root))
    state = model.state_dict()
    base = {k: v for k, v in state.items() if ".lora_a." not in k and ".lora_b." not in k}
    handles: dict[str, Any] = {}
    hf_state = {}
    for key in base:
        name = titan_to_hf(key)
        shard = index.get(name)
        if shard is None:
            raise KeyError(f"checkpoint {root} has no {name}")
        if shard not in handles:
            handles[shard] = safe_open(str(root / shard), framework="pt", device="cpu")
        hf_state[name] = handles[shard].get_tensor(name)
    loaded = adapter.from_hf(hf_state)
    if set(loaded) != set(base):
        raise KeyError(f"adapter produced {sorted(set(loaded) ^ set(base))[:4]}")
    with torch.no_grad():
        for key, value in loaded.items():
            dst = state[key]
            if dst.shape != value.shape or dst.dtype != value.dtype:
                raise ValueError(f"{key}: checkpoint {value.dtype} {tuple(value.shape)} != "
                                 f"param {dst.dtype} {tuple(dst.shape)}")
            dst.copy_(value)
    return {"tensors": len(loaded), "root": str(root)}


def build_model(
    root: str | Path,
    *,
    device: str | torch.device = "cuda",
    seq_len: int = 8192,
    lora: tuple[int, float] | None = None,
    targets: tuple[str, ...] = HF_LORA_TARGETS,
    fixture: bool = False,
) -> MuseGlimmerTitanModel:
    config = build_config(root, seq_len=seq_len, lora=lora, targets=targets, fixture=fixture)
    saved = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        with torch.device("meta"):
            model = config.build()
    finally:
        torch.set_default_dtype(saved)
    model.to_empty(device=device)
    with torch.no_grad():
        model.init_weights(buffer_device=None)
    load_base_weights(model, root)
    model.train()
    return model
