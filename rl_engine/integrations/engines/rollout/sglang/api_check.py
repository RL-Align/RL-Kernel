# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Refuse to start on an SGLang whose hooked files drifted from the pin (plan 6.1 api_check).

New for Muse (the [I] ae646522b package had no such check; plan risk "sglang-miles drift").
Pin: sglang-miles ``0a126aaf944d68baded99c1299d29327ca77eb9f`` (Miles release/v0.2.1 lock).
Every file this package hooks or whose internals it reads is hashed; the hook signatures and
``_OFFSET_NORM_SUFFIXES`` are checked too. Drift raises :class:`SGLangApiDrift` unless the
diagnostic ``RL_KERNEL_MUSE_ALLOW_UNPINNED=1`` is set (then the strict marker says ``unpinned``).
"""

from __future__ import annotations

import hashlib
import inspect
import logging
from pathlib import Path
from typing import Any

from . import env

logger = logging.getLogger(__name__)

SGLANG_PIN = "0a126aaf944d68baded99c1299d29327ca77eb9f"
# sha256 of python/sglang/srt/<path> at SGLANG_PIN
PINNED_SHA256 = {
    "models/muse_glimmer.py": "0523d9917a46eca4686090a6f1a682c9cec3a6d6e9e8d0af05a69567ab39bc85",
    "layers/logits_processor.py": "b58e07c3b6a0ce39495029f18a644ab37f038bfca0c3ca6fc229a3f838af3f26",
    "layers/sampler.py": "3f2c61b89f4b484eec8e8c4b58538508d3bb0326d554dec27fa62651e961f2e0",
    "sampling/sampling_params_pool.py": (
        "1cea728d854c7c4020a5d61b4e24e3e1b5ed3a254ffcb0a7826d180604fb9fea"
    ),
    "lora/lora_manager.py": "2f317988fd2ea36bf52d7b08a40aa2df26e6fb76c9358dea68000bc6bbb53f0f",
    "managers/scheduler_components/weight_updater.py": (
        "decd5df2699e41960a61e99a92d67fb89d1d7a442f752213775069aea2220482"
    ),
    "models/registry.py": "2394ed48eddaf315cfe8e9220969e8ebf796aebd5adb2b7394baa951f6f6e020",
    "layers/vocab_parallel_embedding.py": (
        "5755beee2097a79c1f029750a36ede191b7a5d7ee518f9aaff23d59b392461cc"
    ),
    "mem_cache/memory_pool.py": "5d2cd4bc00031bb4ef3defb07ae2625ed82e27becce56b248601e166e776ac42",
}
OFFSET_NORM_SUFFIXES = (
    "input_layernorm.weight",
    "post_attn_norm.weight",
    "post_attention_layernorm.weight",
    "post_ffn_norm.weight",
)
# (module, qualname) -> parameter names the hook relies on, in order
SIGNATURES = {
    ("sglang.srt.layers.sampler", "Sampler.forward"): (
        "self", "logits_output", "sampling_info", "return_logprob", "top_logprobs_nums",
        "token_ids_logprobs", "positions", "logprob_logits",
    ),
    ("sglang.srt.layers.logits_processor", "LogitsProcessor.forward"): (
        "self", "input_ids", "hidden_states", "lm_head", "logits_metadata", "aux_hidden_states",
        "hidden_states_before_norm",
    ),
    ("sglang.srt.layers.logits_processor", "LogitsProcessor._get_pruned_states"): (
        "self", "hidden_states", "hidden_states_before_norm", "aux_hidden_states",
        "logits_metadata",
    ),
    ("sglang.srt.sampling.sampling_params_pool", "SamplingParamsPool.write"): ("self", "reqs"),
    ("sglang.srt.lora.lora_manager", "LoRAManager.apply_streamed_adapter"): (
        "self", "lora_name", "tensors",
    ),
    ("sglang.srt.models.muse_glimmer", "MuseGlimmerForCausalLM.load_weights"): ("self", "weights"),
    ("sglang.srt.models.muse_glimmer", "MuseGlimmerForCausalLM.forward"): (
        "self", "input_ids", "positions", "forward_batch", "input_embeds",
    ),
}


class SGLangApiDrift(RuntimeError):
    """The installed SGLang is not the pinned one this package was written against."""


def _srt_root() -> Path:
    import importlib.util

    spec = importlib.util.find_spec("sglang.srt.models.registry")
    if spec is None or spec.origin is None:
        raise SGLangApiDrift("sglang.srt.models.registry not found")
    return Path(spec.origin).resolve().parents[1]


def _resolve(module: str, qualname: str) -> Any:
    obj: Any = __import__(module, fromlist=["_"])
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj


def problems() -> list[str]:
    """Every difference from the pin (empty: pinned)."""
    out = []
    root = _srt_root()
    for rel, want in PINNED_SHA256.items():
        path = root / rel
        if not path.is_file():
            out.append(f"{rel}: missing")
            continue
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != want:
            out.append(f"{rel}: sha256 {got} != pinned {want}")
    for (module, qualname), names in SIGNATURES.items():
        try:
            fn = _resolve(module, qualname)
        except (ImportError, AttributeError) as exc:
            out.append(f"{module}.{qualname}: missing ({exc})")
            continue
        got_names = tuple(inspect.signature(fn).parameters)
        if got_names[: len(names)] != names:
            out.append(f"{module}.{qualname}{got_names} != pinned {names}")
    try:
        native = _resolve("sglang.srt.models.muse_glimmer", "_OFFSET_NORM_SUFFIXES")
        if tuple(native) != OFFSET_NORM_SUFFIXES:
            out.append(f"_OFFSET_NORM_SUFFIXES {native} != pinned {OFFSET_NORM_SUFFIXES}")
    except (ImportError, AttributeError) as exc:
        out.append(f"_OFFSET_NORM_SUFFIXES missing ({exc})")
    return out


_RESULT: dict[str, Any] = {}


def verify() -> str:
    """``"pinned"`` or (diagnostic only) ``"unpinned"``; drift raises otherwise."""
    if "status" in _RESULT:
        return _RESULT["status"]
    found = problems()
    if found and not env.allow_unpinned():
        raise SGLangApiDrift(
            f"SGLang differs from the pin {SGLANG_PIN[:8]} (set {env.ALLOW_UNPINNED}=1 only to "
            "diagnose): " + "; ".join(found)
        )
    if found:
        logger.warning("RLK strict MuseGlimmer: UNPINNED SGLang (diagnostic run): %s", found)
    _RESULT["status"] = "unpinned" if found else "pinned"
    _RESULT["problems"] = found
    return _RESULT["status"]
