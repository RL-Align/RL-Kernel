# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict Muse Glimmer TorchTitan model package (plan W7, 6.3), Miles name ``rlk_muse_glimmer``.

Ported from [I] origin/test-Inkling ae646522b
``rl_engine/integrations/orchestrators/miles/titan_models/inkling2/__init__.py`` (a package
Miles loads by ``--titan-model-name`` exposing ``build_model_config`` with the ``hf_config``
keyword Miles inspects, ``miles/backends/torchtitan_utils/config.py:72-88``), with the builder
shape of [MI] ``models/glm5_next/__init__.py:252-274`` (sized from the checkpoint config).

Unlike Inkling there is no passthrough mode: the Muse checkpoint shape is not a Miles model,
and the native torchtitan ``muse_glimmer`` package (fused, RoPE-permuted) is never reused for
the strict path (plan 0.1 item 3). Every refusal raises before weights load.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

from torchtitan.models.common import Embedding, Linear

from rl_engine.integrations.engines.train.torchtitan.models.muse_glimmer.model import (
    MuseGlimmerTitanModel,
    MuseNorm,
    MuseTitanAttention,
    MuseTitanBlock,
    MuseTitanHead,
    MuseTitanMlp,
    require_tp1,
)
from rl_engine.integrations.engines.train.torchtitan.models.muse_glimmer.state_dict_adapter import (
    MuseGlimmerStateDictAdapter,
)
from rl_engine.models.muse_glimmer.loader import PROVENANCE_FILE, open_weight_source
from rl_engine.models.muse_glimmer.model import MuseConfig
from rl_engine.models.muse_glimmer.serving import check_context_length
from rl_engine.models.muse_glimmer.workload import detect_variant

__all__ = [
    "MODEL_NAME",
    "VOCAB_PAD",
    "MuseGlimmerStateDictAdapter",
    "MuseGlimmerTitanModel",
    "build_model_config",
    "checkpoint_dir",
]

MODEL_NAME = "rlk_muse_glimmer"
# lm_head rows are padded to a multiple of this (SGLang's padding_size, plan 0.1 item 12)
VOCAB_PAD = 2048

MuseGlimmerTitanModel.state_dict_adapter_cls = MuseGlimmerStateDictAdapter


def checkpoint_dir(hf_config: Any) -> Path:
    """The checkpoint directory ``hf_config`` was read from (Miles' ``load_hf_config(path)``)."""
    raw = hf_config.get("_name_or_path") if isinstance(hf_config, dict) else getattr(
        hf_config, "_name_or_path", None
    )
    if not raw or not (Path(raw) / "config.json").is_file():
        raise ValueError(
            f"hf_config does not name a local checkpoint directory (_name_or_path={raw!r}); the "
            "strict package verifies the checkpoint it sizes the model from"
        )
    return Path(raw)


def _variant(root: Path) -> str:
    prov = root / PROVENANCE_FILE
    if prov.is_file():
        return str(json.loads(prov.read_text())["variant"])
    return detect_variant(root).name


def _linear(i: int, o: int) -> Linear.Config:
    return Linear.Config(in_features=i, out_features=o)


def build_model_config(
    flavor: str,
    *,
    parallelism,
    seq_len: int,
    attn_backend: str = "flex",
    hf_config,
    fixture: bool = False,
) -> MuseGlimmerTitanModel.Config:
    """Same signature as Miles' builders; ``flavor`` only names the run, the geometry comes from
    the verified checkpoint (pinned snapshot or a ``muse_glimmer_layer_cut.py`` cut).
    ``fixture=True`` admits a toy fixture (CPU tests only)."""
    require_tp1(int(getattr(parallelism, "tensor_parallel_degree", 1)), "build_model_config")
    for knob in ("context_parallel_degree", "pipeline_parallel_degree", "expert_parallel_degree"):
        if int(getattr(parallelism, knob, 1)) != 1:
            raise RuntimeError(f"strict Muse trainer: {knob}={getattr(parallelism, knob)} is not supported")
    root = checkpoint_dir(hf_config)
    variant = _variant(root)
    source = open_weight_source(root, variant, fixture=fixture)
    check_context_length(source.variant, seq_len)
    cfg = MuseConfig.from_text_config(source.text_config, source.variant, layers=source.layers)
    padded = math.ceil(cfg.vocab / VOCAB_PAD) * VOCAB_PAD
    h, kv = cfg.hidden, cfg.kv_heads * cfg.head_dim
    q = cfg.q_heads * cfg.head_dim
    layers = []
    for i in range(cfg.num_layers):
        norm = MuseNorm.Config(dim=h)
        layers.append(
            MuseTitanBlock.Config(
                index=i,
                kind=cfg.layer_types[i],
                hidden=h,
                input_layernorm=norm,
                post_attention_layernorm=MuseNorm.Config(dim=h),
                pre_feedforward_layernorm=MuseNorm.Config(dim=h),
                post_feedforward_layernorm=MuseNorm.Config(dim=h),
                self_attn=MuseTitanAttention.Config(
                    q_proj=_linear(h, q),
                    k_proj=_linear(h, kv),
                    v_proj=_linear(h, kv),
                    gate_proj=_linear(h, q),
                    o_proj=_linear(q, h),
                ),
                mlp=MuseTitanMlp.Config(
                    gate_proj=_linear(h, cfg.intermediate),
                    up_proj=_linear(h, cfg.intermediate),
                    down_proj=_linear(cfg.intermediate, h),
                ),
            )
        )
    config = MuseGlimmerTitanModel.Config(
        max_context_length=int(seq_len),
        dim=h,
        vocab_size=cfg.vocab,
        tok_embeddings=Embedding.Config(num_embeddings=cfg.vocab, embedding_dim=h),
        norm=MuseNorm.Config(dim=h),
        lm_head=MuseTitanHead.Config(in_features=h, out_features=padded, vocab=cfg.vocab),
        layers=layers,
        rlk_text_config=dict(source.text_config),
        rlk_variant=source.variant,
        rlk_layers=cfg.num_layers,
        rlk_checkpoint=str(root),
    )
    print(
        f"[rlk-muse] {MODEL_NAME} flavor={flavor} variant={source.variant} layers={cfg.num_layers} "
        f"seq_len={seq_len} kind={source.kind} lm_head_rows={padded}",
        file=sys.stderr,
        flush=True,
    )
    return config
