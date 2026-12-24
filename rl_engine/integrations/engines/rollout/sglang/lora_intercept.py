# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Streamed-adapter intercept: the bytes SGLang applied, installed into L1's strict slots
(plan 6.1 "LoRA intercept"; item 13: the strict path never depends on native LoRA math).

New for Muse ([I] ae646522b had no LoRA). Wraps ``LoRAManager.apply_streamed_adapter``
([SM] ``lora/lora_manager.py:1132-1143``), which the weight-update session calls once per
adapter at ``end_weight_update`` after SGLang's own per-tensor sha256 check
([SM] ``managers/scheduler_components/weight_updater.py:620-663``):

1. the native apply runs first (registry, admission, its own checksum gate);
2. on success, L1 ``install_adapters`` copies the same tensors as this rank's BF16 slots
   (``RL_KERNEL_MUSE_SKIP_ADAPTER_SYNC=1`` is L1's NC-A switch);
3. a ``kind: "lora_install"`` readback line records the streamed digest, the digest recomputed
   from the installed slots, and the weight version (install count per adapter name).

Any failure of 2-3 raises (the session reports it); nothing falls back to native LoRA.
"""

from __future__ import annotations

import logging
import time
from typing import Any

logger = logging.getLogger(__name__)
_STATE: dict[str, Any] = {"installed": False, "versions": {}}


def strict_model_of(manager: Any) -> Any:
    model = manager.base_model
    if not getattr(model, "rlk_strict", False):
        raise RuntimeError(f"LoRA manager base model {type(model).__name__} is not strict Muse Glimmer")
    return model


def strict_install(model: Any, lora_name: str, tensors: dict, peft: dict) -> dict[str, Any]:
    from rl_engine.models.muse_glimmer.lora import MuseLoraConfig, adapter_sha256, install_adapters

    from . import recorder

    l1 = model.rlk_l1
    if l1 is None:
        raise RuntimeError("strict Muse Glimmer: adapter streamed before the base weights bound")
    cfg = MuseLoraConfig.from_peft_config(peft)
    version = _STATE["versions"].get(lora_name, 0) + 1
    tp = model.rlk_tp
    record = install_adapters(l1, tensors, cfg, tp.rank, tp.world, weight_version=version)
    slot_sha = adapter_sha256({k: v for k, v in l1.lora.named_tensors().items()}) if l1.lora else None
    if record["installed"] and slot_sha != record["sha256"]:
        raise RuntimeError(f"strict LoRA slots {slot_sha} != streamed {record['sha256']}")
    _STATE["versions"][lora_name] = version
    _STATE["installed"] = l1.lora is not None
    line = {
        "kind": "lora_install", "t": time.time(), "name": lora_name, "weight_version": version,
        "streamed_sha256": record["sha256"], "slot_sha256": slot_sha, "installed": record["installed"],
        "active_sha256": record["active_sha256"], "n_tensors": record["tensors"], "rank": cfg.rank,
        "alpha": cfg.alpha, "targets": list(cfg.targets), "tp_rank": tp.rank, "tp": tp.world,
        "contract": model.rlk_contract,
    }
    recorder.write_line(line)
    logger.info("RLK strict MuseGlimmer LoRA install: %s", line)
    return line


def install(mode: str) -> None:
    """Wrap ``LoRAManager.apply_streamed_adapter`` once per process (``mode`` = ``native``)."""
    if mode != "native":
        raise NotImplementedError(f"LoRA mode {mode!r}")
    if _STATE.get("hooked"):
        return
    from sglang.srt.lora.lora_manager import LoRAManager

    native = LoRAManager.apply_streamed_adapter

    def apply_streamed_adapter(self, lora_name, tensors):
        result = native(self, lora_name, tensors)
        if not result.success:
            return result
        model = strict_model_of(self)
        ref = self.require_registered(lora_name)
        peft = dict(self.configs[ref.lora_id].hf_config)
        strict_install(model, lora_name, dict(tensors), peft)
        model.rlk_lora_id = ref.lora_id
        return result

    LoRAManager.apply_streamed_adapter = apply_streamed_adapter
    _STATE["hooked"] = True
