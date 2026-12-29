# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU tests: Kimi-K3.1 embedding / RMSNorm contract construction and validation (item 08)."""

from __future__ import annotations

import copy

import pytest
import torch

from rl_engine.contracts.operators.embedding_norm import (
    EMBEDDING_NORM_PROFILE,
    KIMI_RMSNORM_DEFAULT_EPS,
    EmbeddingContract,
    RMSNormContract,
    kimi_k31_embedding_norm_contract,
)

_FULL_ATTN = [4 * i for i in range(1, 24)] + [93]

# Fields of moonshotai/Kimi-K3.1-Pro@80aff651 config.json that item 08 reads.
K31_CONFIG = {
    "pad_token_id": 163839,
    "tie_word_embeddings": False,
    "text_config": {
        "dtype": "bfloat16",
        "hidden_size": 7168,
        "vocab_size": 163840,
        "rms_norm_eps": 1e-05,
        "num_hidden_layers": 93,
        "first_k_dense_replace": 1,
        "moe_layer_freq": 1,
        "latent_moe_use_norm": True,
        "routed_expert_hidden_size": 3584,
        "q_lora_rank": 1536,
        "kv_lora_rank": 512,
        "pad_token_id": 163839,
        "tie_word_embeddings": False,
        "linear_attn_config": {"full_attn_layers": _FULL_ATTN},
        "dsa_config": {"dsa_layers": _FULL_ATTN},
    },
}

# (width, eps, instances) per site; instance counts match model.safetensors.index.json.
EXPECTED_SITES = {
    "input_layernorm": (7168, 1e-5, 93),
    "post_attention_layernorm": (7168, 1e-5, 93),
    "final_norm": (7168, 1e-5, 1),
    "q_a_layernorm": (1536, 1e-6, 24),
    "kv_a_layernorm": (512, 1e-6, 24),
    "routed_expert_norm": (3584, 1e-5, 92),
}


_DROP = object()  # remove the key; ``None`` is a real JSON ``null`` value


def _cfg(**text_overrides):
    cfg = copy.deepcopy(K31_CONFIG)
    for key, value in text_overrides.items():
        if value is _DROP:
            cfg["text_config"].pop(key, None)
        else:
            cfg["text_config"][key] = value
    return cfg


def test_contract_from_pinned_config():
    c = kimi_k31_embedding_norm_contract(K31_CONFIG)
    e = c.embedding
    assert (e.vocab_size, e.hidden, e.padding_idx, e.scale) == (163840, 7168, 163839, 1.0)
    assert e.dtype == torch.bfloat16 and e.profile == EMBEDDING_NORM_PROFILE
    assert set(c.norms) == set(EXPECTED_SITES)
    for name, (width, eps, count) in EXPECTED_SITES.items():
        site = c.norms[name]
        assert (site.contract.hidden, site.contract.eps, site.count) == (width, eps, count), name
        assert site.contract.cast_order == "fp32_epilogue"
    assert KIMI_RMSNORM_DEFAULT_EPS == 1e-6


def test_sites_carry_the_checkpoint_layer_indices():
    """Layer indices match model.safetensors.index.json of the pinned checkpoint (0-based)."""
    from rl_engine.contracts.operators.embedding_norm import K31_TEXT_PREFIX

    c = kimi_k31_embedding_norm_contract(K31_CONFIG)
    dsa = [4 * i - 1 for i in range(1, 24)] + [92]  # 1-based [4, 8, ..., 92, 93] in the config
    assert list(c.norms["q_a_layernorm"].layers) == dsa
    assert list(c.norms["kv_a_layernorm"].layers) == dsa
    assert list(c.norms["routed_expert_norm"].layers) == list(range(1, 93))
    assert list(c.norms["input_layernorm"].layers) == list(range(93))
    assert c.norms["q_a_layernorm"].keys(K31_TEXT_PREFIX)[:2] == (
        "language_model.model.layers.3.self_attn.q_a_layernorm.weight",
        "language_model.model.layers.7.self_attn.q_a_layernorm.weight",
    )
    assert c.norms["final_norm"].keys(K31_TEXT_PREFIX) == ("language_model.model.norm.weight",)
    for site in c.norms.values():
        assert len(site.keys()) == site.count


def test_contract_rejects_zero_based_full_attn_layers():
    with pytest.raises(ValueError, match="1-based"):
        kimi_k31_embedding_norm_contract(_cfg(linear_attn_config={"full_attn_layers": [0, 4]}))


@pytest.mark.parametrize(
    "bad_layers",
    [
        [True, 4],
        [False],
        [4, None],
        [4.5],
        ["4"],
        [94],
    ],
)
def test_contract_rejects_non_int_or_bool_layer_indices(bad_layers):
    with pytest.raises(ValueError, match="1-based integer"):
        kimi_k31_embedding_norm_contract(_cfg(linear_attn_config={"full_attn_layers": bad_layers}))
    with pytest.raises(ValueError, match="1-based integer"):
        kimi_k31_embedding_norm_contract(
            _cfg(linear_attn_config=None, dsa_config={"dsa_layers": bad_layers})
        )


def test_pad_token_id_coalesces_explicit_none_to_top_level():
    # text_config.pad_token_id=None (JSON null) falls back to top-level pad_token_id.
    cfg = _cfg(pad_token_id=None)
    assert cfg["pad_token_id"] == 163839
    assert kimi_k31_embedding_norm_contract(cfg).embedding.padding_idx == 163839

    # Both None -> padding_idx is None.
    cfg["pad_token_id"] = None
    assert kimi_k31_embedding_norm_contract(cfg).embedding.padding_idx is None

    # Explicit 0 in text_config is preserved rather than falling back to top-level.
    cfg_zero = _cfg(pad_token_id=0)
    assert kimi_k31_embedding_norm_contract(cfg_zero).embedding.padding_idx == 0

    # Non-integer / boolean pad_token_id fails closed with ValueError.
    with pytest.raises(ValueError, match="pad_token_id"):
        kimi_k31_embedding_norm_contract(_cfg(pad_token_id=True))


def test_contract_accepts_text_config_directly_and_round_then_weight():
    c = kimi_k31_embedding_norm_contract(K31_CONFIG["text_config"], cast_order="round_then_weight")
    assert c.embedding.padding_idx == 163839
    assert {s.contract.cast_order for s in c.norms.values()} == {"round_then_weight"}


def test_excluded_sites_fail_closed():
    c = kimi_k31_embedding_norm_contract(K31_CONFIG)
    for site in ("kda_o_norm", "attn_res_norm", "dsa_indexer_k_norm"):
        with pytest.raises(KeyError, match="not covered by item 08"):
            c.norm(site)
    with pytest.raises(KeyError, match="unknown norm site 'final_nrom'.*covered"):
        c.norm("final_nrom")
    assert c.norm("final_norm").hidden == 7168


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"tie_word_embeddings": True}, "tied"),
        ({"embedding_multiplier": 12.0}, "multiplier"),
        ({"rms_norm_eps": _DROP}, "rms_norm_eps"),
        ({"dtype": "float16"}, "bfloat16"),
        ({"moe_layer_freq": 2}, "moe_layer_freq"),
        ({"linear_attn_config": [4, 8]}, "linear_attn_config must be a mapping"),
        ({"dsa_config": "dsa"}, "dsa_config must be a mapping"),
    ],
)
def test_contract_rejects_unqualified_configs(overrides, match):
    cfg = _cfg(**overrides)
    if "tie_word_embeddings" in overrides:
        cfg["tie_word_embeddings"] = True
    with pytest.raises(ValueError, match=match):
        kimi_k31_embedding_norm_contract(cfg)


@pytest.mark.parametrize(
    "key, value, rejected",
    [
        ("normalize_embedding", True, True),  # True == 1 must not read as a unit scale
        ("normalize_embedding", False, False),
        ("embedding_multiplier", 1, False),
        ("embedding_multiplier", 1.0, False),
        ("embedding_multiplier", 12.0, True),
        ("scale_emb", "sqrt", True),
        ("scale_emb", None, False),  # explicit JSON null
        ("scale_emb", _DROP, False),  # key absent
    ],
)
def test_embedding_scaling_keys(key, value, rejected):
    cfg = _cfg(**{key: value})
    if value is _DROP:
        assert key not in cfg["text_config"]
    else:
        assert key in cfg["text_config"]  # an explicit value, including JSON null
    if rejected:
        with pytest.raises(ValueError, match="multiplier"):
            kimi_k31_embedding_norm_contract(cfg)
    else:
        assert kimi_k31_embedding_norm_contract(cfg).embedding.scale == 1.0


def test_null_blocks_and_top_level_dtype():
    # A null linear_attn_config falls back to dsa_config; both null means no MLA sites.
    c = kimi_k31_embedding_norm_contract(_cfg(linear_attn_config=None))
    assert c.norms["q_a_layernorm"].layers == tuple(4 * i - 1 for i in range(1, 24)) + (92,)
    c = kimi_k31_embedding_norm_contract(_cfg(linear_attn_config=None, dsa_config=None))
    assert "q_a_layernorm" not in c.norms and "kv_a_layernorm" not in c.norms
    with pytest.raises(ValueError, match="text_config must be a mapping"):
        kimi_k31_embedding_norm_contract({"text_config": None})
    # A non-BF16 dtype declared only at the top level still fails closed.
    cfg = _cfg(dtype=_DROP)
    cfg["dtype"] = "float16"
    with pytest.raises(ValueError, match="bfloat16"):
        kimi_k31_embedding_norm_contract(cfg)
    cfg["dtype"] = "bfloat16"
    assert kimi_k31_embedding_norm_contract(cfg).embedding.dtype == torch.bfloat16


def test_contract_without_latent_norm_or_mla():
    c = kimi_k31_embedding_norm_contract(_cfg(latent_moe_use_norm=False, q_lora_rank=0))
    assert "routed_expert_norm" not in c.norms and "q_a_layernorm" not in c.norms
    assert "kv_a_layernorm" in c.norms


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"hidden": 0, "eps": 1e-5}, "hidden"),
        ({"hidden": True, "eps": 1e-5}, "hidden"),
        ({"hidden": 8, "eps": 0.0}, "eps"),
        ({"hidden": 8, "eps": True}, "eps"),
        ({"hidden": 8, "eps": 1e-5, "cast_order": "fused"}, "cast_order"),
        (
            {
                "hidden": 8,
                "eps": 1e-5,
                "cast_order": "round_then_weight",
                "weight_dtype": torch.float32,
            },
            "round_then_weight requires",
        ),
        ({"hidden": 8, "eps": 1e-5, "act_dtype": torch.int8}, "dtype"),
        ({"hidden": 8, "eps": 1e-5, "profile": "x"}, "profile"),
    ],
)
def test_rmsnorm_contract_rejects_bad_fields(kwargs, match):
    with pytest.raises(ValueError, match=match):
        RMSNormContract(**kwargs)


def test_rmsnorm_contract_validate():
    c = RMSNormContract(hidden=8, eps=1e-5)
    assert c.cast_order == "fp32_epilogue"
    x = torch.zeros(3, 8, dtype=torch.bfloat16)
    w = torch.ones(8, dtype=torch.bfloat16)
    c.validate(x, w)
    with pytest.raises(ValueError, match="hidden"):
        c.validate(torch.zeros(3, 9, dtype=torch.bfloat16), w)
    with pytest.raises(ValueError, match="x must be"):
        c.validate(x.float(), w)
    with pytest.raises(ValueError, match="weight must be \\[8\\]"):
        c.validate(x, torch.ones(9, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="weight must be torch.bfloat16"):
        c.validate(x, w.float())
    # FP32-weight (KDA o_norm style) is a fp32_epilogue-only contract.
    RMSNormContract(hidden=8, eps=1e-5, cast_order="fp32_epilogue", weight_dtype=torch.float32)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"vocab_size": 0, "hidden": 8, "padding_idx": None}, "vocab_size"),
        ({"vocab_size": 16, "hidden": 8, "padding_idx": 16}, "padding_idx"),
        ({"vocab_size": 16, "hidden": 8, "padding_idx": True}, "padding_idx"),
        ({"vocab_size": 16, "hidden": 8, "padding_idx": None, "scale": 2.0}, "scale"),
        ({"vocab_size": 16, "hidden": 8, "padding_idx": None, "profile": "x"}, "profile"),
    ],
)
def test_embedding_contract_rejects_bad_fields(kwargs, match):
    with pytest.raises(ValueError, match=match):
        EmbeddingContract(**kwargs)


def test_embedding_contract_validate():
    c = EmbeddingContract(vocab_size=16, hidden=8, padding_idx=15)
    w = torch.zeros(16, 8, dtype=torch.bfloat16)
    c.validate(torch.tensor([0, 15]), w)
    c.validate(torch.tensor([0, 15], dtype=torch.int32), w)
    with pytest.raises(ValueError, match="int32/int64"):
        c.validate(torch.tensor([0.0]), w)
    for bad in ([16], [-1]):
        with pytest.raises(ValueError, match="token ids must lie"):
            c.validate(torch.tensor(bad), w)
    c.validate(torch.tensor([16]), w, check_ids=False)  # caller-guaranteed range
    with pytest.raises(ValueError, match="weight must be \\[16, 8\\]"):
        c.validate(torch.tensor([0]), torch.zeros(16, 9, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="weight must be torch.bfloat16"):
        c.validate(torch.tensor([0]), w.float())
