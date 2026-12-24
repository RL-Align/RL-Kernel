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


_GLOB = frozenset("*?[")


def l1_peft(peft: dict) -> dict:
    """The registered PEFT config with Miles' glob targets resolved to L1 host names.

    Miles matches a dotted target with ``fnmatchcase`` against the FULL HF module name
    ([MI] ``miles/utils/lora/utils.py:12-13``) and registers the same list
    (``build_lora_config(target_modules=args.lora_adapter_targets)``), e.g.
    ``*.self_attn.q_proj``; L1 ``MuseLoraConfig.from_peft_config`` matches as PEFT does (equal or
    ``.``-suffix). Each glob is expanded here with Miles' rule over the Muse module names (an
    excluded host it hits, e.g. ``*.gate_proj`` -> the attention output gate, is passed on so L1
    refuses it); a glob that matches nothing raises. Plain names pass unchanged."""
    from fnmatch import fnmatchcase

    from rl_engine.models.muse_glimmer.lora import _LAYERS, EXCLUDED_TARGETS, LORA_TARGETS

    entries = peft.get("target_modules")
    if isinstance(entries, str) or not entries or not any(_GLOB & set(e) for e in entries):
        return peft
    full = {h: f"{_LAYERS}0.{h}" for h in (*LORA_TARGETS, *EXCLUDED_TARGETS) if "." in h}
    full |= {"lm_head": "lm_head", "embed_tokens": _LAYERS.removesuffix("layers.") + "embed_tokens"}
    out: list[str] = []
    for entry in entries:
        if not _GLOB & set(entry):
            out.append(entry)
            continue
        hit = [h for h, name in full.items() if fnmatchcase(name, entry)]
        if not hit:
            raise RuntimeError(f"LoRA target glob {entry!r} matches no Muse Glimmer module")
        out += hit
    return dict(peft, target_modules=list(dict.fromkeys(out)))


def strict_install(model: Any, lora_name: str, tensors: dict, peft: dict) -> dict[str, Any]:
    from rl_engine.models.muse_glimmer.lora import MuseLoraConfig, adapter_sha256, install_adapters

    from . import recorder

    l1 = model.rlk_l1
    if l1 is None:
        raise RuntimeError("strict Muse Glimmer: adapter streamed before the base weights bound")
    import os

    from rl_engine.models.muse_glimmer.lora import SKIP_ADAPTER_SYNC_ENV

    cfg = MuseLoraConfig.from_peft_config(l1_peft(peft))
    version = _STATE["versions"].get(lora_name, 0) + 1
    tp = model.rlk_tp
    nc_a = os.environ.get(SKIP_ADAPTER_SYNC_ENV) == "1"
    if nc_a and l1.lora is None:
        # NC-A (plan item 21): the rollout keeps the INITIAL adapter; later pushes are received, checked and
        # not installed (L1's switch). The first push is installed so the server has an adapter to serve.
        os.environ.pop(SKIP_ADAPTER_SYNC_ENV)
        try:
            record = install_adapters(l1, tensors, cfg, tp.rank, tp.world, weight_version=version)
        finally:
            os.environ[SKIP_ADAPTER_SYNC_ENV] = "1"
    else:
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
        "alpha": cfg.alpha, "targets": list(cfg.targets), "targets_registered": list(peft.get("target_modules") or []), "tp_rank": tp.rank, "tp": tp.world,
        "contract": model.rlk_contract, "nc_a": nc_a,
    }
    recorder.write_line(line)
    logger.info("RLK sglang-strict: LoRA install: %s", line)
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
        line = strict_install(model, lora_name, dict(tensors), peft)
        if model.rlk_l1.lora is None:
            raise RuntimeError("strict Muse Glimmer: no adapter in the strict slots after an install")
        if line["installed"]:
            model.rlk_lora_id = ref.lora_id
        elif getattr(model, "rlk_lora_id", None) != ref.lora_id:
            raise RuntimeError("strict Muse Glimmer: a skipped install (NC-A) for an adapter never installed")
        return result

    LoRAManager.apply_streamed_adapter = apply_streamed_adapter
    _STATE["hooked"] = True
