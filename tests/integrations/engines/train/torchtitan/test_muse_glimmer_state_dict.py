# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""State-dict names and lm_head padding of the strict TorchTitan Muse package (plan W7)."""

from __future__ import annotations

import json

import pytest
import torch

pytest.importorskip("torchtitan")

from rl_engine.integrations.engines.train.torchtitan.models.muse_glimmer import (  # noqa: E402
    VOCAB_PAD,
    build_model_config,
)
from rl_engine.integrations.engines.train.torchtitan.models.muse_glimmer.state_dict_adapter import (  # noqa: E402
    MuseGlimmerStateDictAdapter,
    hf_to_titan,
    titan_to_hf,
)
from rl_engine.models.muse_glimmer.model import MuseWeights  # noqa: E402
from tests.integrations.engines.train.torchtitan.titan_toy import titan  # noqa: E402


def _cfg(toy, **kw):
    from types import SimpleNamespace

    return build_model_config(
        "t", parallelism=SimpleNamespace(tensor_parallel_degree=1), seq_len=1024,
        hf_config={"_name_or_path": str(toy)}, fixture=True, **kw,
    )


def test_names_are_the_checkpoint_names(toy):
    model = titan(toy)
    index = json.loads((toy / "model.safetensors.index.json").read_text())["weight_map"]
    names = {titan_to_hf(k) for k in model.state_dict()}
    assert names == set(index)
    for k in model.state_dict():
        assert hf_to_titan(titan_to_hf(k)) == k
    # projections keep their HF names (no fused wqkv / w13)
    assert "layers.0.self_attn.k_proj.weight" in model.state_dict()
    assert "layers.3.mlp.up_proj.weight" in model.state_dict()


def test_lm_head_is_padded_and_cropped(toy):
    model = titan(toy)
    vocab = model.rlk_config.vocab
    rows = model.lm_head.weight.shape[0]
    assert rows % VOCAB_PAD == 0 and rows >= vocab
    assert bool((model.lm_head.weight[vocab:] == 0).all())
    adapter = MuseGlimmerStateDictAdapter(model.config, str(toy))
    hf = adapter.to_hf({"lm_head.weight": model.lm_head.weight})
    ref = MuseWeights.from_checkpoint(toy, "1.0", fixture=True)
    assert torch.equal(hf["lm_head.weight"].view(torch.int16), ref.lm_head.view(torch.int16))
    back = adapter.from_hf(hf)["lm_head.weight"]
    assert torch.equal(back.view(torch.int16), model.lm_head.weight.view(torch.int16))
    probe = adapter.to_hf({"lm_head.weight": torch.empty(rows, 128, device="meta")})
    assert tuple(probe["lm_head.weight"].shape) == (vocab, 128)
    with pytest.raises(ValueError, match="rows"):
        adapter.from_hf({"lm_head.weight": torch.zeros(vocab + 1, 128)})


def test_loaded_bytes_equal_l1_loader(toy):
    model = titan(toy)
    ref = MuseWeights.from_checkpoint(toy, "1.0", fixture=True)
    w = model.layers["2"].self_attn.v_proj.weight
    assert w.dtype == torch.bfloat16 and not w.requires_grad
    assert torch.equal(w.view(torch.int16), ref.layers[2].v_proj.view(torch.int16))
    n = model.layers["1"].pre_feedforward_layernorm.weight
    assert torch.equal(n.view(torch.int16), ref.layers[1].pre_feedforward_layernorm.view(torch.int16))
    assert torch.equal(model.tok_embeddings.weight.view(torch.int16), ref.embed_tokens.view(torch.int16))
    assert {p.dtype for p in model.parameters()} == {torch.bfloat16}


@pytest.mark.parametrize(
    "name",
    [
        "layers.0.attention.wqkv.weight",
        "layers.0.feed_forward.w13.weight",
        "layers.0.self_attn.q_proj.lora_a.weight",
        "model.visual.patch_embed.weight",
    ],
)
def test_unknown_names_raise(toy, name):
    adapter = MuseGlimmerStateDictAdapter(_cfg(toy), str(toy))
    with pytest.raises(KeyError):
        adapter.to_hf({name: torch.zeros(1)})
    with pytest.raises(KeyError):
        hf_to_titan(name)


def test_layer_beyond_the_cut_raises(toy):
    adapter = MuseGlimmerStateDictAdapter(_cfg(toy), str(toy))
    with pytest.raises(KeyError, match="beyond"):
        adapter.from_hf({"model.language_model.layers.4.input_layernorm.weight": torch.zeros(128)})


def test_quantized_layout_refused(toy):
    adapter = MuseGlimmerStateDictAdapter(_cfg(toy), str(toy))
    with pytest.raises(ValueError):
        adapter.to_hf({}, to_quantized_layout=True)
