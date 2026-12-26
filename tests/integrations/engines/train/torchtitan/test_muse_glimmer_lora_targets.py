# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""LoRA targets of the strict TorchTitan Muse package through Miles' own LoRA transform
(plan 0.1 items 4-5, W7)."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("torchtitan")
pytest.importorskip("miles.backends.torchtitan_utils.lora")

from rl_engine.integrations.engines.train.torchtitan.models.muse_glimmer.model import (  # noqa: E402
    _is_lora,
    lora_tensors,
)
from rl_engine.models.muse_glimmer.lora import LORA_TARGETS  # noqa: E402
from tests.integrations.engines.train.torchtitan.titan_toy import titan  # noqa: E402


def test_exactly_the_seven_projections_are_adapted(toy):
    model = titan(toy, lora=(32, 64.0))
    adapted = sorted(n for n, m in model.named_modules() if _is_lora(m))
    want = sorted(f"layers.{i}.{t}" for i in range(4) for t in LORA_TARGETS)
    assert adapted == want
    lcfg = model._rlk.lora
    assert (lcfg.rank, lcfg.alpha, lcfg.scale) == (32, 64.0, 2.0)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all(".lora_a." in n or ".lora_b." in n for n in trainable)
    for n, p in model.named_parameters():
        assert p.dtype == (torch.float32 if n in trainable else torch.bfloat16), n
    assert model.layers["0"].self_attn.gate_proj.__class__.__name__ == "Linear"


def test_bare_gate_proj_hits_the_output_gate_and_is_refused(toy):
    # Miles matches an undotted target against the last name component, so "gate_proj" also
    # names self_attn.gate_proj (the attention output gate): the model build must refuse it
    with pytest.raises(ValueError, match="output gate|never adapted"):
        titan(toy, lora=(32, 64.0), targets=("gate_proj",))


def test_qualified_output_gate_target_refused(toy):
    with pytest.raises(ValueError, match="never adapted"):
        titan(toy, lora=(32, 64.0), targets=("*.self_attn.gate_proj",))


def test_hf_peft_export_names(toy):
    from miles.backends.torchtitan_utils import lora_names

    model = titan(toy, lora=(32, 64.0))
    adapter = type(model).state_dict_adapter_cls(model.config, str(toy))
    names = dict(lora_names.iter_hf_adapter_tensors(adapter, model.state_dict()))
    assert set(names) == set(lora_tensors(model))
    assert "model.language_model.layers.0.self_attn.k_proj.lora_A.weight" in names
    assert names["model.language_model.layers.1.mlp.down_proj.lora_B.weight"].shape == (128, 32)


def test_subset_targets_follow_l1(toy):
    model = titan(toy, lora=(32, 64.0), targets=("*.self_attn.q_proj", "*.mlp.down_proj"))
    assert model._rlk.lora.targets == ("self_attn.q_proj", "mlp.down_proj")


def test_miles_resolves_the_package_and_reads_its_hf_config(toy, monkeypatch):
    import inspect
    from types import SimpleNamespace

    from miles.backends.torchtitan_utils import config as miles_config
    from miles.utils.hf_utils.config import load_hf_config

    root = "rl_engine.integrations.engines.train.torchtitan.models"
    monkeypatch.setattr(
        miles_config, "_MODEL_PACKAGE_ROOTS", (root, *miles_config._MODEL_PACKAGE_ROOTS)
    )
    module = miles_config._model_package("rlk_muse_glimmer")
    assert module.__name__ == f"{root}.rlk_muse_glimmer"
    assert "hf_config" in inspect.signature(module.build_model_config).parameters
    hf = load_hf_config(str(toy))
    cfg = module.build_model_config(
        "x", parallelism=SimpleNamespace(tensor_parallel_degree=1), seq_len=1024,
        hf_config=hf, fixture=True,
    )
    assert cfg.rlk_layers == 4 and cfg.lm_head.vocab == 512
