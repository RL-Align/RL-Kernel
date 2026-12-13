# SPDX-License-Identifier: Apache-2.0
"""vLLM general plugin that puts the pinned DeepSeek-V4.1 ROCm model under the M0 contract.

Active only with ``RLK_DSV41_ROLLOUT=1``. When the backbone is built it

* runs the contract preflight on the served directory, rejecting every
  feature switch that is not signed off (cudagraph, TP>1, CP, prefix cache,
  bounded replay, DSpark, images) instead of falling back;
* builds only the original layers named by ``reduced_profile.json`` when the
  directory carries one, so layer IDs, KV/index sources and candidate wiring
  stay those of the release, and skips the absent layers in the forward;
* routes every indexer selection through the stable Top-K the actor uses.

The provenance record of the preflight is kept in ``PROVENANCE`` per process.
"""

from __future__ import annotations

import functools
import json
import os
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from rl_engine.models.deepseek_v41.contract import ContractError, preflight

ENV = "RLK_DSV41_ROLLOUT"
PROVENANCE_ENV = "RLK_DSV41_PROVENANCE_DIR"
PROFILE_FILE = "reduced_profile.json"
PROVENANCE: dict[str, Any] = {}
_STACK = ExitStack()


def enabled() -> bool:
    return os.getenv(ENV, "").strip() in {"1", "true", "True"}


def features_of(vllm_config) -> dict[str, bool]:
    parallel = vllm_config.parallel_config
    mm = vllm_config.model_config.multimodal_config
    return {
        "graph": not vllm_config.model_config.enforce_eager,
        "tp": parallel.tensor_parallel_size > 1,
        "cp": parallel.decode_context_parallel_size > 1
        or parallel.prefill_context_parallel_size > 1,
        "prefix_cache": bool(vllm_config.cache_config.enable_prefix_caching),
        "bounded_replay": bool(vllm_config.cache_config.swa_bounded_replay),
        "dspark": vllm_config.speculative_config is not None,
        "multimodal": mm is not None and mm.get_limit_per_prompt("image") > 0,
    }


def check_engine(vllm_config) -> dict[str, Any]:
    """Preflight for the directory this engine serves; returns the reduced profile or None."""
    root = Path(vllm_config.model_config.model)
    if vllm_config.parallel_config.pipeline_parallel_size != 1:
        raise ContractError("rollout pipeline parallelism is not signed off")
    if vllm_config.kernel_config.monokernel:
        raise ContractError("gfx942 monokernel is not signed off")
    profile = root / PROFILE_FILE
    record = preflight(
        config_path=root / "config.json",
        profile_path=profile if profile.exists() else None,
        checkpoint_dir=root if profile.exists() else None,
        features=features_of(vllm_config),
    )
    PROVENANCE.clear()
    PROVENANCE.update(record)
    out = os.getenv(PROVENANCE_ENV)
    if out:
        path = Path(out) / f"provenance-{os.getpid()}.json"
        path.write_text(json.dumps(record, sort_keys=True, indent=2, default=str) + "\n")
    return record


def kept_layers(record: dict[str, Any]) -> frozenset[int] | None:
    profile = record.get("profile")
    if profile is None:
        return None
    return frozenset(profile["encoder_layer_ids"] + profile["decoder_layer_ids"])


def _reduced_make_layers(original):
    @functools.wraps(original)
    def make_layers(num_hidden_layers, layer_fn, prefix):
        from vllm.config import get_current_vllm_config
        from vllm.model_executor.models.utils import PPMissingLayer, extract_layer_index

        from .dsv41_indexer import stable_indexer_selection

        vllm_config = get_current_vllm_config()
        record = check_engine(vllm_config)
        _STACK.close()
        _STACK.enter_context(stable_indexer_selection(vllm_config))
        keep = kept_layers(record)
        if keep is None:
            return original(num_hidden_layers, layer_fn, prefix)

        def build(prefix):
            if extract_layer_index(prefix) in keep:
                return layer_fn(prefix=prefix)
            return PPMissingLayer()

        start, end, layers = original(num_hidden_layers, build, prefix)
        built = {i for i, layer in enumerate(layers) if not isinstance(layer, PPMissingLayer)}
        if built != keep:
            raise ContractError(f"built layers {sorted(built)} != profile {sorted(keep)}")
        return start, end, layers

    return make_layers


def _skip_absent(original):
    @functools.wraps(original)
    def run_layers(self, layer_ids, *args, **kwargs):
        from vllm.model_executor.models.utils import PPMissingLayer

        present = [i for i in layer_ids if not isinstance(self.layers[i], PPMissingLayer)]
        return original(self, present, *args, **kwargs)

    return run_layers


def install() -> None:
    from vllm.models.deepseek_v41.amd import model

    if getattr(model, "_rlk_dsv41_installed", False):
        return
    model.make_layers = _reduced_make_layers(model.make_layers)
    model.DeepseekV4Model._run_layers = _skip_absent(model.DeepseekV4Model._run_layers)
    model._rlk_dsv41_installed = True


def register() -> None:
    """``vllm.general_plugins`` entry point."""
    if enabled():
        install()


def write_plugin_metadata(directory: Path) -> Path:
    """A dist-info that exposes ``register`` to vLLM processes started with ``directory``
    on PYTHONPATH, for images that run RL-Kernel from source instead of a wheel."""
    info = Path(directory) / "rlk_dsv41_rollout-0.dist-info"
    info.mkdir(parents=True, exist_ok=True)
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: rlk-dsv41-rollout\nVersion: 0\n")
    (info / "entry_points.txt").write_text(
        "[vllm.general_plugins]\n" f"rlk_dsv41 = {__name__}:register\n"
    )
    return info
