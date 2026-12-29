# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU tests: Kimi-K3.1 dense projection families (RFC #924 item 09)."""

from __future__ import annotations

import copy

import pytest

from rl_engine.contracts.operators.dense_projections import (
    K31_TEXT_PREFIX,
    ProjectionFamily,
    det_gemm_dw_route,
    det_gemm_tree_route,
    k31_pinned_config,
    kimi_k31_dense_projection_contract,
    scalar_leaf_widths,
)

_KDA = [i for i in range(1, 94) if i % 4 != 0 and i != 93]  # 1-based, as in the config
_FULL = [4 * i for i in range(1, 24)] + [93]

# Fields of moonshotai/Kimi-K3.1-Pro@80aff651 config.json that item 09 reads.
K31_CONFIG = k31_pinned_config()
assert K31_CONFIG["text_config"]["linear_attn_config"]["kda_layers"] == _KDA
assert K31_CONFIG["text_config"]["dsa_config"]["dsa_layers"] == _FULL

# (out, in) and instance count of every family, read from the shard headers and
# model.safetensors.index.json of the pinned revision.
EXPECTED = {
    "kda.q_proj": ((12288, 7168), 69),
    "kda.k_proj": ((12288, 7168), 69),
    "kda.v_proj": ((12288, 7168), 69),
    "kda.g_proj": ((12288, 7168), 69),
    "kda.f_a_proj": ((128, 7168), 69),
    "kda.f_b_proj": ((12288, 128), 69),
    "kda.b_proj": ((96, 7168), 69),
    "kda.o_proj": ((7168, 12288), 69),
    "mla.q_a_proj": ((1536, 7168), 24),
    "mla.q_b_proj": ((18432, 1536), 24),
    "mla.kv_a_proj_with_mqa": ((576, 7168), 24),
    "mla.kv_b_proj": ((24576, 512), 24),
    "mla.g_proj": ((12288, 7168), 24),
    "mla.o_proj": ((7168, 12288), 24),
    "dsa.indexer.wq_b": ((4096, 1536), 24),
    "dsa.indexer.wk": ((128, 7168), 24),
    "dsa.indexer.weights_proj": ((32, 7168), 24),
    "mlp.gate_proj": ((33792, 7168), 1),
    "mlp.up_proj": ((33792, 7168), 1),
    "mlp.down_proj": ((7168, 33792), 1),
    "shared.gate_proj": ((6144, 7168), 92),
    "shared.up_proj": ((6144, 7168), 92),
    "shared.down_proj": ((7168, 6144), 92),
    "moe.routed_expert_down_proj": ((3584, 7168), 92),
    "moe.routed_expert_up_proj": ((7168, 3584), 92),
    "lm_head": ((163840, 7168), 1),
}

_DROP = object()


def _cfg(**text_overrides):
    cfg = copy.deepcopy(K31_CONFIG)
    for key, value in text_overrides.items():
        if value is _DROP:
            cfg["text_config"].pop(key, None)
        else:
            cfg["text_config"][key] = value
    return cfg


def test_families_match_the_checkpoint():
    c = kimi_k31_dense_projection_contract(K31_CONFIG)
    assert set(c.families) == set(EXPECTED)
    for name, (shape, count) in EXPECTED.items():
        f = c.families[name]
        assert (f.shape, f.count) == (shape, count), name
    assert len(c.shape_families()) == 18


def test_layer_indices_are_zero_based_and_partition_the_decoder():
    c = kimi_k31_dense_projection_contract(K31_CONFIG)
    kda = c.families["kda.q_proj"].layers
    mla = c.families["mla.q_a_proj"].layers
    assert kda[:4] == (0, 1, 2, 4) and mla[:3] == (3, 7, 11) and mla[-2:] == (91, 92)
    assert sorted(kda + mla) == list(range(93))
    # g_proj / o_proj share one key on both attention types; together they cover every layer.
    for p in ("g_proj", "o_proj"):
        both = c.families[f"kda.{p}"].layers + c.families[f"mla.{p}"].layers
        assert sorted(both) == list(range(93))
    assert c.families["mlp.down_proj"].layers == (0,)
    assert c.families["shared.down_proj"].layers == tuple(range(1, 93))
    assert c.families["kda.b_proj"].keys(K31_TEXT_PREFIX)[0] == (
        "language_model.model.layers.0.self_attn.b_proj.weight"
    )
    assert c.families["lm_head"].keys(K31_TEXT_PREFIX) == ("language_model.lm_head.weight",)


def test_fused_rollout_projections():
    c = kimi_k31_dense_projection_contract(K31_CONFIG)
    expected = {
        "kda.fused_qkvg_proj": 49152,
        "kda.fused_qkv_proj": 36864,
        "mla.fused_qkv_a_proj_with_mqa": 2112,
        "shared.gate_up_proj": 12288,
        "mlp.gate_up_proj": 67584,
    }
    assert {n: f.out_features for n, f in c.fused.items()} == expected
    for f in c.fused.values():
        assert f.in_features == 7168 and f.engine == "sglang"
        assert sum(c.families[p].out_features for p in f.parts) == f.out_features


def test_gemm_shapes_per_direction():
    f = kimi_k31_dense_projection_contract(K31_CONFIG).families["mlp.down_proj"]
    assert f.gemms() == {"fwd": (7168, 33792), "dx": (33792, 7168), "dw": (7168, 0)}


def test_excluded_projections_fail_closed():
    c = kimi_k31_dense_projection_contract(K31_CONFIG)
    for name in ("moe.router_gate", "attn_res_proj", "moe.routed_experts", "lm_head.selected_logp"):
        with pytest.raises(KeyError, match="not covered by item 09"):
            c.family(name)
    assert c.family("lm_head").shape == (163840, 7168)


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"dtype": "float16"}, "bfloat16"),
        ({"hidden_size": _DROP}, "hidden_size"),
        ({"hidden_size": True}, "hidden_size"),
        ({"moe_layer_freq": 2}, "moe_layer_freq"),
        (
            {"linear_attn_config": {"num_heads": 96, "head_dim": 128, "kda_layers": [0, 1]}},
            "1-based",
        ),
        (
            {"linear_attn_config": {"num_heads": 96, "head_dim": 128, "kda_layers": _KDA[:-1]}},
            "partition",
        ),
        ({"dtype": _DROP}, "must pin dtype"),
        ({"first_k_dense_replace": _DROP}, "first_k_dense_replace"),
        ({"first_k_dense_replace": 94}, "first_k_dense_replace"),
        ({"moe_layer_freq": _DROP}, "moe_layer_freq"),
        ({"linear_attn_config": [4, 8]}, "linear_attn_config must be a mapping"),
        (
            # a repeated layer keeps the lengths adding up to 93 while layer 93 is uncovered
            {
                "linear_attn_config": {
                    "num_heads": 96,
                    "head_dim": 128,
                    "kda_layers": _KDA[:-1] + [_KDA[0]],
                    "full_attn_layers": _FULL[:-1] + [_KDA[-1]],
                }
            },
            "repeats a layer",
        ),
    ],
)
def test_unqualified_configs_fail_closed(overrides, match):
    with pytest.raises(ValueError, match=match):
        kimi_k31_dense_projection_contract(_cfg(**overrides))


def test_tied_and_top_level_dtype_fail_closed():
    cfg = _cfg()
    cfg["tie_word_embeddings"] = True
    with pytest.raises(ValueError, match="tied"):
        kimi_k31_dense_projection_contract(cfg)
    cfg = _cfg(dtype=_DROP)
    cfg["dtype"] = "float32"
    with pytest.raises(ValueError, match="bfloat16"):
        kimi_k31_dense_projection_contract(cfg)
    with pytest.raises(ValueError, match="text_config must be a mapping"):
        kimi_k31_dense_projection_contract({"text_config": None})


def test_dw_route_depends_on_the_token_count():
    kw = {"sm90_compiled": True, "sm_major": 9}
    assert det_gemm_dw_route(12288, 1, **kw) == "small_k"
    assert det_gemm_dw_route(12288, 31, **kw) == "small_k"
    assert det_gemm_dw_route(12288, 32, **kw) == "sm90"
    assert det_gemm_dw_route(12288, 129, **kw) == "scalar"  # tokens % 32 != 0
    assert det_gemm_dw_route(12288, 4096, **kw) == "sm90"
    assert det_gemm_dw_route(12288, 32768 + 32, **kw) == "scalar"  # more than 1024 leaves
    assert det_gemm_dw_route(96, 4096, **kw) == "scalar"  # kda.b_proj: N % 64 != 0


def test_tree_route_mirrors_the_kernel_dispatch():
    kw = {"sm90_compiled": True, "sm_major": 9}
    assert det_gemm_tree_route(12288, 7168, **kw) == "sm90"
    assert det_gemm_tree_route(96, 7168, **kw) == "scalar"  # N % 64 != 0 (kda.b_proj)
    assert det_gemm_tree_route(32, 7168, **kw) == "scalar"  # indexer weights_proj
    assert det_gemm_tree_route(7168, 33792, **kw) == "scalar"  # K / 32 > 1024 (mlp.down_proj)
    assert det_gemm_tree_route(7168, 32768, **kw) == "sm90"  # exactly 1024 leaves
    assert det_gemm_tree_route(7168, 163840, **kw) == "scalar"  # lm_head dx
    assert det_gemm_tree_route(7168, 100, **kw) == "scalar"  # K % 32 != 0
    assert det_gemm_tree_route(12288, 7168, sm90_compiled=False, sm_major=9) == "scalar"
    assert det_gemm_tree_route(12288, 7168, sm90_compiled=True, sm_major=8) == "scalar"


def test_nosplitk_padding_table_covers_only_known_shapes():
    from rl_engine.contracts.operators.dense_projections import NOSPLITK_PAD_OUT

    shapes = kimi_k31_dense_projection_contract(K31_CONFIG).shape_families()
    assert dict(NOSPLITK_PAD_OUT) == {(96, 7168): 128}
    for shape, pad in NOSPLITK_PAD_OUT.items():
        assert shape in shapes and pad > shape[0]


def test_scalar_leaf_widths():
    assert set(scalar_leaf_widths(7168)) == {28}  # not the SM90 path's 32
    assert set(scalar_leaf_widths(4096)) == {32}
    assert set(scalar_leaf_widths(33792)) == {16, 17}
    assert sum(scalar_leaf_widths(33792)) == 33792


def test_family_validation():
    with pytest.raises(ValueError, match="layer indices"):
        ProjectionFamily("x", "lm_head", "model.layers.{i}.w", 8, 8)
    with pytest.raises(ValueError, match="single instance"):
        ProjectionFamily("x", "lm_head", "lm_head.weight", 8, 8, (0,))
    with pytest.raises(ValueError, match="group"):
        ProjectionFamily("x", "nope", "lm_head.weight", 8, 8)
    with pytest.raises(ValueError, match="out_features"):
        ProjectionFamily("x", "lm_head", "lm_head.weight", 0, 8)
