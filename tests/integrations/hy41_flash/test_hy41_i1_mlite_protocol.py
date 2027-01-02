# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for Hy4.1-flash I1 Megatron-Lite model protocol (RFC #1408 row 23, native part)."""

from __future__ import annotations

import hashlib
import json
import socket
from pathlib import Path
from typing import Any

import pytest
import torch

from rl_engine.integrations.hy41_flash.mlite_checkpoint import (
    canonicalize_release_key,
    export_hf_weights,
    load_hf_weights,
    map_checkpoint_to_native,
)
from rl_engine.integrations.hy41_flash.mlite_config import (
    HY41_MLITE_IMPL,
    HY41_MLITE_MODEL_NAME,
    Hy41FlashConfig,
    Hy41ModelProtocolError,
)
from rl_engine.integrations.hy41_flash.mlite_model import (
    HY41_ENGRAM_RMSNORM_EPS,
    Hy41FlashModel,
    Hy41ProviderSlots,
)
from rl_engine.integrations.hy41_flash.mlite_registry import (
    is_hy41_mlite_registered,
    register_hy41_mlite_model,
    resolve_hy41_runtime_key,
    unregister_hy41_mlite_model,
)

_PRIMES = (101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179)


def _mlite_available() -> bool:
    try:
        import megatron.lite  # noqa: F401
        import safetensors  # noqa: F401

        return True
    except Exception:
        return False


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_reduced_text_config(*, layout: str = "F4") -> dict[str, Any]:
    """Build F4 (SSWW) or F12 (SSWWWSWWWSWW) shrunk fixture text_config."""
    if layout == "F4":
        layer_types = ["deepseek_sparse_attention"] * 2 + ["sliding_attention"] * 2
        engram_ids = [2]
        n_experts, top_k = 8, 4
    elif layout == "F12":
        layer_types = (
            ["deepseek_sparse_attention"] * 2
            + ["sliding_attention"] * 3
            + ["deepseek_sparse_attention"]
            + ["sliding_attention"] * 3
            + ["deepseek_sparse_attention"]
            + ["sliding_attention"] * 2
        )
        engram_ids = [2, 12]
        n_experts, top_k = 16, 4
    else:
        raise ValueError(layout)

    num_layers = len(layer_types)
    return {
        "model_type": "hy_v4_flash",
        "vocab_size": 512,
        "hidden_size": 128,
        "intermediate_size": 256,
        "moe_intermediate_size": 64,
        "routed_expert_hidden_size": 64,
        "num_hidden_layers": num_layers,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "swa_num_attention_heads": 4,
        "q_lora_rank": 64,
        "kv_lora_rank": 64,
        "qk_nope_head_dim": 32,
        "qk_rope_head_dim": 64,
        "v_head_dim": 64,
        "swa_qk_nope_head_dim": 32,
        "swa_qk_rope_head_dim": 64,
        "swa_v_head_dim": 64,
        "layer_types": layer_types,
        "mlp_layer_types": ["dense"] + ["sparse"] * (num_layers - 1),
        "first_k_dense_replace": 1,
        "n_routed_experts": n_experts,
        "n_shared_experts": 1,
        "num_experts_per_tok": top_k,
        "routed_scaling_factor": 3.998,
        "norm_topk_prob": True,
        "swiglu_limit": 10.0,
        "sliding_window": 512,
        "index_topk": 2048,
        "index_head_dim": 32,
        "index_n_heads": 4,
        "compressed_indexer_compress_ratio": 4,
        "compressed_indexer_group_topk": 512,
        "enable_ihc": True,
        "hc_mult": 4,
        "hc_magnitude": 2.0,
        "hc_eps": 1e-6,
        "gated_mla": True,
        "learnable_sink": True,
        "sandwich_norm": True,
        "enable_lm_head_fp32": True,
        "engram_layer_ids": engram_ids,
        "engram_max_ngram_size": 3,
        "engram_n_embed_per_ngram": 32,
        "engram_n_head_per_ngram": 8,
        "engram_layer_head_vocab_sizes": {
            str(lid): [list(_PRIMES[:8]), list(_PRIMES[8:])] for lid in engram_ids
        },
        "engram_pad_id": 0,
        "engram_seed": 0,
        "engram_lookup_table_size": 512,
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": False,
        "rope_parameters": {
            "deepseek_sparse_attention": {
                "rope_type": "default",
                "rope_theta": 10_000_000,
                "mrope_section": [12, 10, 10],
                "mrope_interleaved": True,
            },
            "sliding_attention": {
                "rope_type": "default",
                "rope_theta": 10_000,
                "mrope_section": [12, 10, 10],
                "mrope_interleaved": True,
            },
        },
    }


def _make_vl_config(*, layout: str = "F4") -> dict[str, Any]:
    return {
        "model_type": "hy_v4_flash",
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "text_config": _make_reduced_text_config(layout=layout),
        "vision_config": {"model_type": "hy_v4_flash", "hidden_size": 64},
        "tie_word_embeddings": False,
        "rl_kernel_fixture": f"RL-Kernel {layout} reduced fixture (not release weights)",
    }


def _deterministic_state_dict(model: Hy41FlashModel, seed: int = 23) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for name, tensor in model.state_dict().items():
        if tensor.dtype == torch.int32:
            out[name] = torch.arange(tensor.numel(), dtype=torch.int32).reshape_as(tensor)
            continue
        h = hashlib.sha256(f"{seed}:{name}".encode()).digest()
        gen = torch.Generator().manual_seed(int.from_bytes(h[:8], "little") >> 1)
        scale = 0.05 if tensor.ndim >= 2 else 0.1
        if name.endswith("weight") and "norm" in name:
            val = torch.ones(tensor.shape, dtype=torch.float32)
        elif name.endswith("hc_scale") or name.endswith("hc_head_scale"):
            val = torch.ones(tensor.shape, dtype=torch.float32)
        else:
            val = torch.randn(tensor.shape, generator=gen, dtype=torch.float32) * scale
        out[name] = val.to(tensor.dtype).contiguous()
    return out


def _write_reduced_checkpoint(
    root: Path, *, layout: str = "F4", vl: bool = True
) -> Hy41FlashConfig:
    from safetensors.torch import save_file

    raw_cfg = _make_vl_config(layout=layout) if vl else _make_reduced_text_config(layout=layout)
    cfg = Hy41FlashConfig.from_hf_dict(raw_cfg)
    model = Hy41FlashModel(cfg)
    weights = _deterministic_state_dict(model, seed=23 if layout == "F4" else 123)
    # Include non-text ViT & DFly2.1 release keys to prove explicit skip-logging.
    weights["vision_tower.patch_embed.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)
    weights["dfly_layers.0.self_attn.q_proj.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(raw_cfg, indent=2), encoding="utf-8")
    save_file(weights, str(root / "model.safetensors"), metadata={"format": "pt"})
    return cfg


def test_hy41_config_parsing_f4_f12_release_and_negative_controls_cpu():
    """Parse flat & VL configs (F4/F12/42L) and fail closed on invalid/DS configs."""
    cfg_flat = Hy41FlashConfig.from_hf_dict(_make_reduced_text_config(layout="F4"))
    cfg_vl = Hy41FlashConfig.from_hf_dict(_make_vl_config(layout="F4"))
    assert not cfg_flat.is_vl_wrapper and cfg_vl.is_vl_wrapper
    assert cfg_flat.config_fingerprint() == cfg_vl.config_fingerprint()
    assert cfg_vl.engram_layer_ids == (2,)
    assert cfg_vl.engram_zero_based_indices == (1,)
    assert [s.attention_type for s in cfg_vl.layer_specs] == [
        "indexed_attention",
        "indexed_attention",
        "sliding_attention",
        "sliding_attention",
    ]
    assert [s.num_attention_heads for s in cfg_vl.layer_specs] == [2, 2, 4, 4]
    assert [s.rope_theta for s in cfg_vl.layer_specs] == [1e7, 1e7, 1e4, 1e4]

    cfg_f12 = Hy41FlashConfig.from_hf_dict(_make_vl_config(layout="F12"))
    assert cfg_f12.num_hidden_layers == 12
    assert sum(1 for s in cfg_f12.layer_specs if s.is_sparse) == 4
    assert sum(1 for s in cfg_f12.layer_specs if s.is_swa) == 8
    assert cfg_f12.engram_zero_based_indices == (1, 11)

    # Negative controls: DSv4 model_type, double-decremented Engram ID, swapped rope_theta,
    # disabled FP32 LM head, mixed provider slots.
    bad_ds = dict(_make_reduced_text_config(), model_type="deepseek_v4")
    with pytest.raises(Hy41ModelProtocolError, match="deepseek_v4"):
        Hy41FlashConfig.from_hf_dict(bad_ds)

    bad_engram = dict(_make_reduced_text_config(), engram_layer_ids=[0])
    with pytest.raises(Hy41ModelProtocolError, match="1-based"):
        Hy41FlashConfig.from_hf_dict(bad_engram)

    bad_rope = _make_reduced_text_config()
    bad_rope["rope_parameters"]["deepseek_sparse_attention"]["rope_theta"] = 10_000
    bad_rope["rope_parameters"]["sliding_attention"]["rope_theta"] = 10_000_000
    with pytest.raises(Hy41ModelProtocolError, match="Swapped"):
        Hy41FlashConfig.from_hf_dict(bad_rope)

    bad_head = dict(_make_reduced_text_config(), enable_lm_head_fp32=False)
    with pytest.raises(Hy41ModelProtocolError, match="enable_lm_head_fp32"):
        Hy41FlashConfig.from_hf_dict(bad_head)

    with pytest.raises(Hy41ModelProtocolError, match="Mixed provider mode"):
        Hy41ProviderSlots(mode="eager", attention_fn=lambda *a: None)

    # Strict mode must reject empty, partially populated, and non-callable hook tables.
    with pytest.raises(Hy41ModelProtocolError, match="missing"):
        Hy41ProviderSlots(mode="strict")
    with pytest.raises(Hy41ModelProtocolError, match="missing"):
        Hy41ProviderSlots(mode="strict", attention_fn=lambda *a, **kw: None)
    with pytest.raises(Hy41ModelProtocolError, match="lora_fn"):
        Hy41ProviderSlots(
            mode="strict",
            attention_fn=lambda *a, **kw: None,
            router_fn=lambda *a, **kw: None,
            ihc_fn=lambda *a, **kw: None,
            engram_fn=lambda *a, **kw: None,
        )
    with pytest.raises(Hy41ModelProtocolError, match="non-callable"):
        Hy41ProviderSlots(
            mode="strict",
            attention_fn="not_callable",  # type: ignore[arg-type]
            router_fn=lambda *a, **kw: None,
            ihc_fn=lambda *a, **kw: None,
            engram_fn=lambda *a, **kw: None,
            lora_fn=lambda *a, **kw: None,
        )

    # Fully populated strict slots are accepted and dispatch all 5 hooks with zero native fallback.
    called: dict[str, int] = {"attn": 0, "router": 0, "ihc": 0, "engram": 0, "lora": 0}

    def _strict_attn(q, k, v, sink, spec, sample_mask):
        del k, sink, spec, sample_mask
        called["attn"] += 1
        return torch.zeros_like(v)

    def _strict_router(flat, gate_mod):
        called["router"] += 1
        return gate_mod(flat)

    def _strict_ihc(hc_mod, streams):
        called["ihc"] += 1
        return hc_mod(streams)

    def _strict_engram(eng_mod, streams, input_ids, **kwargs):
        called["engram"] += 1
        return eng_mod(streams, input_ids, **kwargs)

    def _strict_lora(x, base_out, lora_a, lora_b, scale):
        del x, lora_a, lora_b, scale
        called["lora"] += 1
        return base_out

    full_slots = Hy41ProviderSlots(
        mode="strict",
        attention_fn=_strict_attn,
        router_fn=_strict_router,
        ihc_fn=_strict_ihc,
        engram_fn=_strict_engram,
        lora_fn=_strict_lora,
    )
    strict_model = Hy41FlashModel(cfg_vl, providers=full_slots).float().eval()
    strict_model.attach_unmerged_lora(("model.layers.0.self_attn.q_a_proj",), rank=2, alpha=4.0)
    with torch.no_grad():
        strict_out = strict_model(torch.tensor([[1, 2, 3, 4]], dtype=torch.int64))
    assert strict_out["logits"].shape == (1, 4, cfg_vl.vocab_size)
    assert all(count > 0 for count in called.values()), f"Unused strict hook(s): {called}"


def test_hy41_checkpoint_map_slice_transpose_and_negative_controls_cpu():
    """Verify reversible checkpoint round-trip, unpacked experts, TF #50903 remap & guards."""
    cfg = Hy41FlashConfig.from_hf_dict(_make_vl_config(layout="F4"))
    model = Hy41FlashModel(cfg)
    raw = _deterministic_state_dict(model, seed=42)
    raw["vision_tower.patch_embed.weight"] = torch.zeros(4, 4)
    raw["dfly_layers.0.proj.weight"] = torch.zeros(4, 4)

    # 1. Canonical release load -> export round-trip is bit-identical.
    report = load_hf_weights(model, raw, cfg)
    assert "vision_tower.patch_embed.weight" in report.skipped_keys
    assert "dfly_layers.0.proj.weight" in report.skipped_keys
    exported = dict(export_hf_weights([model], cfg, cpu=True))
    for k, v in exported.items():
        assert torch.equal(v, raw[k]), f"round-trip mismatch on {k}"

    # 2. Unpacked per-expert export -> reload packs back identically!
    unpacked = dict(export_hf_weights([model], cfg, unpack_experts=True, cpu=True))
    assert "model.layers.1.mlp.experts.0.gate_proj.weight" in unpacked
    model_reloaded = Hy41FlashModel(cfg)
    rep_unpack = load_hf_weights(model_reloaded, unpacked, cfg)
    assert len(rep_unpack.packed_expert_groups) > 0
    for k, v in model.state_dict().items():
        assert torch.equal(model_reloaded.state_dict()[k], v)

    # 3. Transposed expert tensor with explicit opt-in transposes back identically;
    #    canonical square down_proj is NOT corrupted when gate_up_proj is canonical!
    dn_key = "model.layers.1.mlp.experts.down_proj"
    assert exported[dn_key].shape[1] == exported[dn_key].shape[2]  # square [E, 64, 64]
    mapped_canon, rep_canon = map_checkpoint_to_native(
        exported, model.state_dict(), cfg, allow_transposed_experts=True
    )
    assert dn_key not in rep_canon.transposed_keys
    assert torch.equal(mapped_canon[dn_key], exported[dn_key])

    transposed = dict(exported)
    gu_key = "model.layers.1.mlp.experts.gate_up_proj"
    transposed[gu_key] = exported[gu_key].transpose(1, 2).contiguous()
    transposed[dn_key] = exported[dn_key].transpose(1, 2).contiguous()
    mapped_t, rep_t = map_checkpoint_to_native(
        transposed, model.state_dict(), cfg, allow_transposed_experts=True
    )
    assert gu_key in rep_t.transposed_keys and dn_key in rep_t.transposed_keys
    assert torch.equal(mapped_t[gu_key], exported[gu_key])
    assert torch.equal(mapped_t[dn_key], exported[dn_key])

    # Additional canonicalize_release_key parity checks: bare norm.weight, VL lm_head,
    # 1-based engram.* -> 0-based engram_layer.*, mlp.router.gate, hc_* without .hc_pre.
    assert canonicalize_release_key("norm.weight") == "model.norm.weight"
    assert canonicalize_release_key("language_model.lm_head.weight") == "lm_head.weight"
    assert (
        canonicalize_release_key("language_model.model.layers.0.self_attn.o_proj.weight")
        == "model.layers.0.self_attn.o_proj.weight"
    )
    assert (
        canonicalize_release_key("model.layers.2.engram.value_proj.weight")
        == "model.layers.1.engram_layer.value_proj.weight"
    )
    assert (
        canonicalize_release_key("model.layers.1.mlp.router.gate.weight")
        == "model.layers.1.mlp.gate.weight"
    )
    assert (
        canonicalize_release_key("model.layers.0.hc_attn_layer.hc_fn")
        == "model.layers.0.hc_attn_layer.hc_pre.hc_fn"
    )

    # Unpacked expert key targeting dense layer 0 raises Hy41ModelProtocolError (not KeyError).
    bad_dense_exp = dict(exported)
    for e in range(cfg.n_routed_experts):
        bad_dense_exp[f"model.layers.0.mlp.experts.{e}.down_proj.weight"] = torch.zeros(64, 64)
    with pytest.raises(Hy41ModelProtocolError, match="does not expect routed experts"):
        map_checkpoint_to_native(bad_dense_exp, model.state_dict(), cfg)

    # Compressed lookup_table (< vocab_size) pads cleanly with lookup_table[pad_id].
    short_tbl_raw = dict(exported)
    short_tbl_raw["model.layers.1.engram_layer.lookup_table"] = torch.arange(100, dtype=torch.int32)
    mapped_short, _ = map_checkpoint_to_native(short_tbl_raw, model.state_dict(), cfg)
    assert mapped_short["model.layers.1.engram_layer.lookup_table"].shape == (cfg.vocab_size,)
    assert int(mapped_short["model.layers.1.engram_layer.lookup_table"][-1].item()) == 0

    # 4. Transformers #50903 alias remapping (VL prefix, indexer selector/key_compressor, hc_head).
    assert (
        canonicalize_release_key("model.language_model.layers.1.mlp.pre_expert_proj.weight")
        == "model.layers.1.mlp.routed_expert_down_proj.weight"
    )
    assert (
        canonicalize_release_key("model.layers.0.self_attn.gate_proj.weight")
        == "model.layers.0.self_attn.linear_gate.weight"
    )
    assert (
        canonicalize_release_key("model.layers.0.attn_hc.fn")
        == "model.layers.0.hc_attn_layer.hc_pre.hc_fn"
    )
    assert (
        canonicalize_release_key("model.layers.0.self_attn.indexer.selector.weights_proj.weight")
        == "model.layers.0.self_attn.compressed_indexer.head_weight_projection.weight"
    )
    assert (
        canonicalize_release_key(
            "model.layers.0.self_attn.indexer.key_compressor.value_proj.weight"
        )
        == "model.layers.0.self_attn.compressed_indexer.key_value_projection.weight"
    )
    assert (
        canonicalize_release_key("model.layers.0.self_attn.indexer.key_compressor.gate_proj.weight")
        == "model.layers.0.self_attn.compressed_indexer.key_gate_projection.weight"
    )
    assert (
        canonicalize_release_key("model.layers.0.self_attn.indexer.key_compressor.norm.weight")
        == "model.layers.0.self_attn.compressed_indexer.key_norm.weight"
    )
    assert (
        canonicalize_release_key("model.layers.0.self_attn.indexer.key_compressor.position_bias")
        == "model.layers.0.self_attn.compressed_indexer.intra_group_ape"
    )
    assert canonicalize_release_key("hc_head.hc_fn") == "model.hc_head.hc_head_fn"
    assert canonicalize_release_key("hc_head.hc_base") == "model.hc_head.hc_head_base"
    assert canonicalize_release_key("hc_head.hc_scale") == "model.hc_head.hc_head_scale"
    assert canonicalize_release_key("model.hc_head.hc_fn") == "model.hc_head.hc_head_fn"
    assert canonicalize_release_key("model.hc_head.hc_base") == "model.hc_head.hc_head_base"
    assert canonicalize_release_key("model.hc_head.hc_scale") == "model.hc_head.hc_head_scale"

    # Full Transformers #50903 renamed checkpoint loads bit-identically into Hy41FlashModel.
    tf50903_raw: dict[str, torch.Tensor] = {}
    for k, v in exported.items():
        nk = (
            k.replace(
                "self_attn.compressed_indexer.head_weight_projection.",
                "self_attn.indexer.selector.weights_proj.",
            )
            .replace(
                "self_attn.compressed_indexer.key_value_projection.",
                "self_attn.indexer.key_compressor.value_proj.",
            )
            .replace(
                "self_attn.compressed_indexer.key_gate_projection.",
                "self_attn.indexer.key_compressor.gate_proj.",
            )
            .replace(
                "self_attn.compressed_indexer.key_norm.",
                "self_attn.indexer.key_compressor.norm.",
            )
            .replace(
                "self_attn.compressed_indexer.intra_group_ape",
                "self_attn.indexer.key_compressor.position_bias",
            )
            .replace("model.hc_head.hc_head_fn", "hc_head.hc_fn")
            .replace("model.hc_head.hc_head_base", "hc_head.hc_base")
            .replace("model.hc_head.hc_head_scale", "hc_head.hc_scale")
        )
        tf50903_raw[nk] = v
    model_tf = Hy41FlashModel(cfg)
    rep_tf = load_hf_weights(model_tf, tf50903_raw, cfg)
    assert len(rep_tf.remapped_aliases) >= 5
    for k, v in model.state_dict().items():
        assert torch.equal(model_tf.state_dict()[k], v)

    # 5. Negative controls: DSv4 fallback key, unknown key, missing slice, duplicate slice.
    with pytest.raises(Hy41ModelProtocolError, match="DeepSeek-V4"):
        canonicalize_release_key("layers.0.attn_norm.weight")

    bad_unknown = dict(exported, **{"model.layers.0.self_attn.bogus.weight": torch.zeros(2)})
    with pytest.raises(Hy41ModelProtocolError, match="Unknown Hy4.1-flash"):
        map_checkpoint_to_native(bad_unknown, model.state_dict(), cfg)

    bad_missing = {
        k: v for k, v in exported.items() if k != "model.layers.0.self_attn.o_proj.weight"
    }
    with pytest.raises(Hy41ModelProtocolError, match="Missing"):
        map_checkpoint_to_native(bad_missing, model.state_dict(), cfg)

    bad_incomplete_exp = {
        k: v for k, v in unpacked.items() if k != "model.layers.1.mlp.experts.0.gate_proj.weight"
    }
    with pytest.raises(Hy41ModelProtocolError, match="Incomplete expert slices"):
        map_checkpoint_to_native(bad_incomplete_exp, model.state_dict(), cfg)

    bad_dup = dict(unpacked)
    bad_dup[gu_key] = exported[gu_key]
    with pytest.raises(Hy41ModelProtocolError, match="Duplicate expert representation"):
        map_checkpoint_to_native(bad_dup, model.state_dict(), cfg)


def test_hy41_unmerged_lora_zero_b_identity_and_base_export_isolation_cpu():
    """Zero-B unmerged LoRA matches base bit-identically and never pollutes base HF export."""
    cfg = Hy41FlashConfig.from_hf_dict(_make_vl_config(layout="F4"))
    base_model = Hy41FlashModel(cfg).float()
    lora_model = Hy41FlashModel(cfg).float()
    weights = _deterministic_state_dict(base_model, seed=77)
    load_hf_weights(base_model, weights, cfg)
    load_hf_weights(lora_model, weights, cfg)

    targets = (
        "model.layers.0.self_attn.q_a_proj",
        "model.layers.0.self_attn.linear_gate",
        "model.layers.1.mlp.routed_expert_down_proj",
        "model.layers.1.mlp.experts.0.gate_proj",
    )
    lora_model.attach_unmerged_lora(targets, rank=4, alpha=8.0, dtype=torch.float32)
    lora_model.freeze_base_and_engram()

    toks = torch.tensor([[1, 7, 15, 23, 31, 42]], dtype=torch.int64)
    base_model.eval()
    lora_model.eval()
    with torch.no_grad():
        logits_base = base_model(toks)["logits"]
        logits_zero_b = lora_model(toks)["logits"]
        assert torch.equal(logits_base, logits_zero_b)

        # Base HF export remains bit-identical and excludes LoRA / .base. wrappers.
        exported_with_lora = dict(export_hf_weights([lora_model], cfg, cpu=True))
        assert set(exported_with_lora.keys()) == set(weights.keys())
        for k, v in exported_with_lora.items():
            assert torch.equal(v, weights[k]), f"base export drifted on {k}"

        # Nonzero LoRA B perturbs logits while keeping base parameters untouched.
        lora_model._attached_lora_targets[targets[0]].lora_b.fill_(0.05)
        logits_nonzero = lora_model(toks)["logits"]
        assert float((logits_nonzero - logits_base).abs().max().item()) > 0.0

        # Packed THD sequences stay isolated across sequence boundaries (incl. Engram n-grams).
        s0 = torch.tensor([[7, 19, 31, 43, 10, 20]], dtype=torch.int64)
        s1 = torch.tensor([[11, 23, 37, 53, 67, 12, 22]], dtype=torch.int64)
        l0 = base_model(s0)["logits"][0]
        l1 = base_model(s1)["logits"][0]
        packed = torch.cat([s0, s1], dim=1)
        lp = base_model(packed, seq_lens=torch.tensor([6, 7], dtype=torch.int64))["logits"][0]
        assert float((l0 - lp[:6]).abs().max().item()) < 1e-5
        assert float((l1 - lp[6:]).abs().max().item()) < 1e-5

        # Non-bool or mismatched-shape ple_mask must fail closed (avoiding bitwise ~ on ints).
        with pytest.raises(Hy41ModelProtocolError, match="torch.bool"):
            base_model(toks, ple_mask=torch.ones_like(toks, dtype=torch.int64))
        with pytest.raises(Hy41ModelProtocolError, match="torch.bool"):
            base_model(toks, ple_mask=torch.ones_like(toks, dtype=torch.float32))
        with pytest.raises(Hy41ModelProtocolError, match="must have shape"):
            base_model(toks, ple_mask=torch.ones((1, toks.shape[1] - 1), dtype=torch.bool))


def test_hy41_engram_hash_multipliers_recomputed_for_compressed_lookup_table_cpu():
    """Loading a compressed Engram lookup_table recomputes hash_multipliers (vLLM parity)."""
    import numpy as np

    cfg = Hy41FlashConfig.from_hf_dict(_make_vl_config(layout="F4"))
    model = Hy41FlashModel(cfg)
    engram = model.model.layers[1].engram_layer
    assert engram is not None

    stale_mults = engram.hash_multipliers.clone()
    raw = _deterministic_state_dict(model, seed=91)
    # Real checkpoints compress vocab_size (512) into a smaller range (e.g., 137 IDs).
    compressed_vocab_size = 137
    compressed_table = torch.arange(cfg.vocab_size, dtype=torch.int32) % compressed_vocab_size
    raw["model.layers.1.engram_layer.lookup_table"] = compressed_table

    load_hf_weights(model, raw, cfg)
    expected_bound = max(1, (np.iinfo(np.int64).max // compressed_vocab_size) // 2)
    expected_mults = torch.tensor(
        (
            np.random.default_rng(cfg.engram_seed + 10007 * 2).integers(
                0, expected_bound, size=cfg.engram_max_ngram_size, dtype=np.int64
            )
            * 2
            + 1
        ).tolist(),
        dtype=torch.int64,
    )
    assert not torch.equal(engram.hash_multipliers, stale_mults)
    assert torch.equal(engram.hash_multipliers, expected_mults)

    # Also verify direct load_state_dict refreshes hash_multipliers identically.
    model2 = Hy41FlashModel(cfg)
    model2.load_state_dict(model.state_dict())
    assert torch.equal(model2.model.layers[1].engram_layer.hash_multipliers, expected_mults)

    # Also verify compressed_indexer.key_norm stays FP32 on export even when export_dtype=bfloat16.
    exported_bf16 = dict(export_hf_weights([model], cfg, export_dtype="bfloat16", cpu=True))
    assert (
        exported_bf16["model.layers.0.self_attn.compressed_indexer.key_norm.weight"].dtype
        == torch.float32
    )

    # Verify Engram RMSNorm eps matches vLLM 0b62ea77 `torch.finfo(torch.float32).eps`.
    expected_eps = float(torch.finfo(torch.float32).eps)
    assert HY41_ENGRAM_RMSNORM_EPS == expected_eps
    assert all(n.eps == expected_eps for n in engram.lookup_per_head_norms)
    assert all(n.eps == expected_eps for n in engram.norm_key)
    assert all(n.eps == expected_eps for n in engram.norm_query)

    # Verify 1-D [T] and 2-D [3, T] position_ids work on packed 1-D and 2-D [1, T] THD batches.
    model_fp32 = Hy41FlashModel(cfg).float().eval()
    toks_1d = torch.tensor([3, 7, 11, 15, 19, 23, 27, 31], dtype=torch.int64)
    seq_lens = torch.tensor([5, 3], dtype=torch.int64)
    pos_1d = torch.tensor([0, 1, 2, 3, 4, 0, 1, 2], dtype=torch.int64)
    pos_3d_unbatched = torch.stack([pos_1d, pos_1d, pos_1d], dim=0)
    with torch.no_grad():
        out_default = model_fp32(toks_1d, seq_lens=seq_lens)["logits"]
        out_1d_pos = model_fp32(toks_1d, position_ids=pos_1d, seq_lens=seq_lens)["logits"]
        out_3d_pos = model_fp32(toks_1d, position_ids=pos_3d_unbatched, seq_lens=seq_lens)["logits"]
        out_2d_1d_pos = model_fp32(toks_1d.unsqueeze(0), position_ids=pos_1d, seq_lens=seq_lens)[
            "logits"
        ]
        out_2d_3d_pos = model_fp32(
            toks_1d.unsqueeze(0), position_ids=pos_3d_unbatched, seq_lens=seq_lens
        )["logits"]
    assert torch.equal(out_default, out_1d_pos)
    assert torch.equal(out_default, out_3d_pos)
    assert torch.equal(out_default, out_2d_1d_pos)
    assert torch.equal(out_default, out_2d_3d_pos)

    # Engram zeroes out engram_pad_id tokens AND isolates packed n-grams strictly via seq_lens
    # (never leaking across samples even with continuation position_ids or repeated VL MRoPE pos).
    streams = torch.randn(1, 6, cfg.hc_mult, cfg.hidden_size)
    ids_with_pad = torch.tensor([[10, 20, cfg.engram_pad_id, 30, 40, 50]], dtype=torch.int64)
    out_eng_pad = engram(streams, ids_with_pad)
    assert float(out_eng_pad[0, 2].abs().max().item()) == 0.0
    ple_packed = engram.build_ple_input_ids(
        torch.tensor([[10, 11, 12, 20, 21, 22]], dtype=torch.int64),
        position_ids=torch.tensor([[0, 1, 2, 10, 11, 12]], dtype=torch.int64),
        seq_lens=[3, 3],
    )
    assert ple_packed[0, 3].tolist() == [20, cfg.engram_pad_id, cfg.engram_pad_id]

    # rms_norm_eps propagates to post_fc2_norm, hc_attn_layer.hc_pre, and hc_head.
    raw_eps = _make_reduced_text_config(layout="F4")
    raw_eps["rms_norm_eps"] = 2e-6
    model_eps = Hy41FlashModel(Hy41FlashConfig.from_hf_dict(raw_eps))
    assert model_eps.model.layers[0].mlp.post_fc2_norm.eps == pytest.approx(2e-6)
    assert model_eps.model.layers[0].hc_attn_layer.hc_pre.rms_eps == pytest.approx(2e-6)
    assert model_eps.model.hc_head.rms_eps == pytest.approx(2e-6)

    # Atomic attach_unmerged_lora: partial failure must leave zero mutated submodules!
    model_atomic = Hy41FlashModel(cfg)
    with pytest.raises(Hy41ModelProtocolError):
        model_atomic.attach_unmerged_lora(
            ("model.layers.0.self_attn.q_a_proj", "model.layers.0.mlp.gate"), rank=4
        )
    assert isinstance(model_atomic.model.layers[0].self_attn.q_a_proj, torch.nn.Linear)
    assert not model_atomic._attached_lora_targets

    # _forward_step [1, T] packed rolling & prompt-masked SFT label rolling + recompute="none".
    from rl_engine.integrations.hy41_flash.mlite_protocol import (
        _parse_recompute_enabled,
        _roll_labels_per_sequence,
        _should_roll_labels,
    )

    assert _parse_recompute_enabled(["none"]) is False
    assert _parse_recompute_enabled("none") is False
    assert _parse_recompute_enabled(["layer"]) is True
    sft_ids = torch.tensor([10, 11, 12, 20, 21, 22], dtype=torch.int64)
    sft_lbl = torch.tensor([-100, -100, 12, -100, 21, 22], dtype=torch.int64)
    assert _should_roll_labels(sft_lbl, sft_ids, object()) is True
    assert _roll_labels_per_sequence(sft_lbl, [3, 3]).tolist() == [-100, 12, -100, 21, 22, -100]


@pytest.mark.skipif(not _mlite_available(), reason="requires NVIDIA megatron.lite")
def test_hy41_opt_in_mlite_registry_and_negative_controls():
    """Verify opt-in registration leaves deepseek_v4 intact and rejects bad aliases/DS fallback."""
    from megatron.lite.model import registry

    unregister_hy41_mlite_model()
    assert not is_hy41_mlite_registered()
    assert "deepseek_v4" in registry.MODEL_PACKAGES
    with pytest.raises(ValueError, match="No runtime"):
        registry.resolve_runtime_model_name(HY41_MLITE_MODEL_NAME, HY41_MLITE_IMPL)

    try:
        register_hy41_mlite_model()
        assert is_hy41_mlite_registered()
        assert resolve_hy41_runtime_key(HY41_MLITE_MODEL_NAME, HY41_MLITE_IMPL) == "hy41_flash"
        assert registry.resolve_model_type_from_hf({"model_type": "hy_v4_flash"}) == "hy41_flash"
        # Existing DeepSeek-V4 entry stays completely untouched.
        assert registry.resolve_runtime_model_name("deepseek_v4", "lite") == "deepseek_v4"

        # Negative controls: unknown alias & DeepSeek fallback rejected fail-closed.
        with pytest.raises(Hy41ModelProtocolError, match="DeepSeek fallback"):
            resolve_hy41_runtime_key("deepseek_v4", "lite")
        with pytest.raises(Hy41ModelProtocolError, match="Unsupported Hy4.1-flash"):
            resolve_hy41_runtime_key("hy41_flash", "vllm")
        with pytest.raises(Hy41ModelProtocolError, match="Unsupported Hy4.1-flash"):
            resolve_hy41_runtime_key("hy4_unknown", "lite")
    finally:
        unregister_hy41_mlite_model()


@pytest.mark.skipif(
    not (_mlite_available() and torch.cuda.is_available()),
    reason="requires NVIDIA megatron.lite and CUDA GPU",
)
@pytest.mark.parametrize("layout", ["F4", "F12"])
def test_hy41_real_mlite_runtime_f4_f12_fwd_bwd_and_unmerged_lora(tmp_path: Path, layout: str):
    """Run reduced F4/F12 Hy4.1-flash fwd+bwd in real MegatronLiteRuntime on GPU."""
    import torch.distributed as dist
    from megatron.lite.runtime import create_runtime
    from megatron.lite.runtime.backends.mlite.config import MegatronLiteConfig
    from megatron.lite.runtime.contracts import (
        LossContext,
        OptimizerConfig,
        PackedBatch,
        ParallelConfig,
        RuntimeConfig,
    )

    ckpt_dir = tmp_path / f"hy41_{layout.lower()}"
    _write_reduced_checkpoint(ckpt_dir, layout=layout, vl=True)

    register_hy41_mlite_model()
    started_pg = False
    try:
        if not dist.is_initialized():
            dist.init_process_group(
                backend="nccl",
                init_method=f"tcp://127.0.0.1:{_free_port()}",
                world_size=1,
                rank=0,
            )
            started_pg = True

        lora_targets = (
            "model.layers.0.self_attn.q_a_proj",
            "model.layers.0.self_attn.linear_gate",
            "model.layers.1.mlp.routed_expert_down_proj",
            "model.layers.1.mlp.routed_expert_up_proj",
            "model.layers.1.mlp.experts.0.gate_proj",
        )
        rt_cfg = MegatronLiteConfig(
            model_name=HY41_MLITE_MODEL_NAME,
            impl=HY41_MLITE_IMPL,
            hf_path=str(ckpt_dir),
            parallel=ParallelConfig(tp=1, ep=1, pp=1, cp=1),
            optimizer=OptimizerConfig(lr=1e-2, weight_decay=0.0),
            load_hf_weights=True,
            impl_cfg={
                "optimizer": "adamw",
                "lora_targets": lora_targets,
                "lora_rank": 4,
                "lora_alpha": 8.0,
                "freeze_base_and_engram": True,
                "dtype": "bfloat16",
                "deterministic": True,
            },
        )
        runtime = create_runtime(
            RuntimeConfig(backend="mlite", hf_path=str(ckpt_dir), backend_cfg=rt_cfg)
        )
        handle = runtime.build_model()
        model = handle._model
        assert isinstance(model, Hy41FlashModel)

        # Verify base & Engram are strictly frozen while only LoRA A/B require grad.
        trainable = [n for n, p in model.named_parameters() if p.requires_grad]
        assert len(trainable) == 2 * len(lora_targets)
        assert all("lora_a" in n or "lora_b" in n for n in trainable)
        # Mandatory FP32 compressed_indexer.key_norm must remain FP32 under BF16 build.
        assert model.deterministic is True
        # Also verify explicit deterministic=False propagates cleanly through ImplConfig.
        rt_cfg_nondet = MegatronLiteConfig(
            model_name=HY41_MLITE_MODEL_NAME,
            impl=HY41_MLITE_IMPL,
            hf_path=str(ckpt_dir),
            parallel=ParallelConfig(tp=1, ep=1, pp=1, cp=1),
            optimizer=OptimizerConfig(lr=1e-2, weight_decay=0.0),
            load_hf_weights=False,
            impl_cfg={
                "optimizer": "adamw",
                "dtype": "bfloat16",
                "deterministic": False,
            },
        )
        rt_nondet = create_runtime(
            RuntimeConfig(backend="mlite", hf_path=str(ckpt_dir), backend_cfg=rt_cfg_nondet)
        )
        assert rt_nondet.build_model()._model.deterministic is False
        assert (
            model.model.layers[0].self_attn.compressed_indexer.key_norm.weight.dtype
            == torch.float32
        )

        # Snapshot base embedding & Engram weights before step.
        base_embed_before = model.model.embed_tokens.weight.detach().clone()
        engram_before = model.model.layers[1].engram_layer.value_proj.weight.detach().clone()
        lora_b_before = model._attached_lora_targets[lora_targets[0]].lora_b.detach().clone()

        # Run real MegatronLiteRuntime forward_backward on packed THD batch (2 sequences)
        # including explicit 1-D position_ids to verify THD unsqueezing.
        dev = torch.device("cuda:0")
        toks = torch.randint(1, 500, (18,), device=dev, dtype=torch.int64)
        mask = torch.ones((18,), device=dev, dtype=torch.float32)
        mask[:3] = 0.0
        pos_1d = torch.cat(
            [
                torch.arange(10, device=dev, dtype=torch.int64),
                torch.arange(8, device=dev, dtype=torch.int64),
            ],
            dim=0,
        )
        batch = PackedBatch(
            input_ids=toks,
            labels=toks.clone(),
            loss_mask=mask,
            position_ids=pos_1d,
            seq_lens=torch.tensor([10, 8], device=dev, dtype=torch.int64),
        )
        lctx = LossContext(temperature=1.0, calculate_entropy=True, return_log_probs=True)

        def loss_fn(raw_out, runtime_batch, loss_context):
            del runtime_batch, loss_context
            loss = raw_out["loss"]
            return loss, {"loss": float(loss.detach().item())}

        with runtime.train_mode(handle):
            runtime.zero_grad(handle)
            res = runtime.forward_backward(handle, [(batch, lctx)], loss_fn=loss_fn)
            assert torch.isfinite(torch.as_tensor(res.model_output.loss)).all()
            runtime.optimizer_step(handle)

        # Frozen base & Engram stay byte-identical; LoRA B moved from zero!
        assert torch.equal(model.model.embed_tokens.weight.detach(), base_embed_before)
        assert torch.equal(
            model.model.layers[1].engram_layer.value_proj.weight.detach(), engram_before
        )
        lora_b_after = model._attached_lora_targets[lora_targets[0]].lora_b.detach()
        assert float((lora_b_after - lora_b_before).abs().max().item()) > 0.0

        # Exported unmerged LoRA tensors match PEFT canonical naming.
        adapter_out = model.export_unmerged_lora_tensors(cpu=True)
        assert len(adapter_out) == 2 * len(lora_targets)
        assert f"base_model.model.{lora_targets[0]}.lora_B.weight" in adapter_out
    finally:
        unregister_hy41_mlite_model()
        if started_pg and dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_hy41_fp32_tf32_guard_and_sparse_packed_gt2048_with_mrope_gpu():
    """Verify global allow_tf32=True invariance and packed >2048 IndexPool sparsity + MRoPE."""
    dev = torch.device("cuda:0")
    raw_cfg = _make_reduced_text_config(layout="F4")
    # Real IndexPool 128-dim head with 64-dim interleaved MRoPE tail.
    raw_cfg["index_head_dim"] = 128
    raw_cfg["index_n_heads"] = 4
    cfg = Hy41FlashConfig.from_hf_dict(raw_cfg)

    model = Hy41FlashModel(cfg, deterministic=True).to(device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        model.model.hc_head.to(torch.float32)
        for layer in model.model.layers:
            layer.hc_attn_layer.to(torch.float32)
            layer.hc_mlp_layer.to(torch.float32)
            layer.self_attn.learnable_sink_param.data = (
                layer.self_attn.learnable_sink_param.data.float()
            )
            if layer.self_attn.compressed_indexer is not None:
                ci = layer.self_attn.compressed_indexer
                ci.key_value_projection.to(torch.float32)
                ci.key_gate_projection.to(torch.float32)
                ci.key_norm.to(torch.float32)
                ci.intra_group_ape.data = ci.intra_group_ape.data.float()
            if hasattr(layer.mlp, "gate"):
                layer.mlp.gate.to(torch.float32)
            if layer.engram_layer is not None:
                layer.engram_layer.lookup_table.data = layer.engram_layer.lookup_table.data.to(
                    torch.int32
                )
    weights = _deterministic_state_dict(model, seed=1619)
    load_hf_weights(model, weights, cfg)
    assert model.model.layers[0].self_attn.compressed_indexer.key_norm.weight.dtype == torch.float32
    model.attach_unmerged_lora(
        ("model.layers.0.self_attn.q_a_proj", "model.layers.1.mlp.routed_expert_down_proj"),
        rank=4,
        alpha=8.0,
        dtype=torch.float32,
        init_b_std=0.05,
    )
    model.freeze_base_and_engram()

    # 1. Global allow_tf32=True MUST match allow_tf32=False bitwise on fwd + bwd, NEVER
    #    mutate process-global CUDA/cuDNN TF32 flags transiently, and stay invariant under
    #    concurrent flag toggling from another thread!
    import threading

    toks_small = torch.randint(1, 500, (1, 24), device=dev, dtype=torch.int64)
    labels_small = toks_small.clone()
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    observed_mid_flags: list[tuple[bool, bool]] = []

    def _observe_global_flags(_mod, _inp, _out):
        observed_mid_flags.append(
            (bool(torch.backends.cuda.matmul.allow_tf32), bool(torch.backends.cudnn.allow_tf32))
        )

    hook_handle = model.model.hc_head.register_forward_hook(_observe_global_flags)
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model.zero_grad(set_to_none=True)
        out_off = model(toks_small, labels=labels_small)
        out_off["loss"].backward()
        grads_off = {
            n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None
        }

        observed_mid_flags.clear()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        model.zero_grad(set_to_none=True)
        out_on = model(toks_small, labels=labels_small)
        out_on["loss"].backward()
        # Global TF32 flags must NEVER be mutated (not even transiently inside forward).
        assert observed_mid_flags == [(True, True)]
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True
        grads_on = {
            n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None
        }

        assert torch.equal(out_off["logits"], out_on["logits"])
        assert torch.equal(out_off["loss"], out_on["loss"])
        for name, g_off in grads_off.items():
            assert torch.equal(g_off, grads_on[name]), f"TF32 leaked into grad for {name}"

        # Concurrent thread toggling process-global TF32 flags must NOT perturb outputs/grads.
        stop_toggle = threading.Event()

        def _toggle_tf32() -> None:
            flag = True
            while not stop_toggle.is_set():
                torch.backends.cuda.matmul.allow_tf32 = flag
                torch.backends.cudnn.allow_tf32 = flag
                flag = not flag

        toggler = threading.Thread(target=_toggle_tf32, daemon=True)
        toggler.start()
        try:
            model.zero_grad(set_to_none=True)
            out_conc = model(toks_small, labels=labels_small)
            out_conc["loss"].backward()
            grads_conc = {
                n: p.grad.detach().clone()
                for n, p in model.named_parameters()
                if p.grad is not None
            }
        finally:
            stop_toggle.set()
            toggler.join(timeout=5.0)
        assert torch.equal(out_off["logits"], out_conc["logits"])
        assert torch.equal(out_off["loss"], out_conc["loss"])
        for name, g_off in grads_off.items():
            assert torch.equal(g_off, grads_conc[name]), f"Concurrent TF32 toggle perturbed {name}"
    finally:
        hook_handle.remove()
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn

    # Also verify FP32 deterministic=True model is 0-bit invariant to global allow_tf32=True!
    model_fp32_tf = Hy41FlashModel(cfg, deterministic=True).to(device=dev, dtype=torch.float32)
    load_hf_weights(model_fp32_tf, _deterministic_state_dict(model_fp32_tf, seed=1619), cfg)
    model_fp32_tf.eval()
    try:
        with torch.no_grad():
            torch.backends.cuda.matmul.allow_tf32 = False
            logits_fp32_off = model_fp32_tf(toks_small)["logits"]
            torch.backends.cuda.matmul.allow_tf32 = True
            logits_fp32_on = model_fp32_tf(toks_small)["logits"]
        assert torch.equal(logits_fp32_off, logits_fp32_on)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul

    # 2. Packed sequence > 2,048 tokens with non-multiple-of-4 sample lengths [2054, 19]:
    #    - Sample 0 (2054 > 2048, 2054 % 4 == 2) exercises actual Top-511 sparse eviction.
    #    - Sample 1 (19) starts at non-4-aligned offset 2054 and must stay 100% isolated.
    #    - IndexPool MRoPE rotates trailing 64 dims of q and pooled group_keys.
    model.eval()
    ci = model.model.layers[0].self_attn.compressed_indexer
    assert ci is not None
    gen = torch.Generator(device=dev).manual_seed(2049)
    l0, l1 = 2054, 19
    h0 = torch.randn(1, l0, cfg.hidden_size, device=dev, dtype=torch.bfloat16, generator=gen)
    h1 = torch.randn(1, l1, cfg.hidden_size, device=dev, dtype=torch.bfloat16, generator=gen)
    q0 = torch.randn(1, l0, cfg.q_lora_rank, device=dev, dtype=torch.bfloat16, generator=gen)
    q1 = torch.randn(1, l1, cfg.q_lora_rank, device=dev, dtype=torch.bfloat16, generator=gen)
    h_pack = torch.cat([h0, h1], dim=1)
    q_pack = torch.cat([q0, q1], dim=1)

    with torch.no_grad():
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            mask_pack = ci.select_mask(h_pack, q_pack, seq_lens=[l0, l1])
            mask_s0 = ci.select_mask(h0, q0)
            mask_s1 = ci.select_mask(h1, q1)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul

    # Zero cross-sample leakage and exact parity with standalone samples!
    assert not bool(mask_pack[0, :l0, l0:].any().item())
    assert not bool(mask_pack[0, l0:, :l0].any().item())
    assert torch.equal(mask_pack[0, :l0, :l0], mask_s0[0])
    assert torch.equal(mask_pack[0, l0:, l0:], mask_s1[0])

    # Confirm actual sparse eviction occurred on sample 0 (last token sees 511*4 + 2 = 2046 < 2054).
    last_row_active = int(mask_s0[0, l0 - 1].sum().item())
    assert last_row_active == (cfg.compressed_indexer_group_topk - 1) * 4 + (l0 % 4)
    assert last_row_active < l0

    # Confirm IndexPool Interleaved MRoPE leaves channels 0..63 untouched and rotates 64..127,
    # and actually affects sparse Top-511 group selection when 3D MRoPE positions differ!
    x_probe = torch.randn(1, 2, 8, 128, device=dev, dtype=torch.float32)
    pos_3d = torch.stack(
        [
            torch.arange(8, device=dev, dtype=torch.int64),
            torch.arange(8, device=dev, dtype=torch.int64) * 3,
            torch.arange(8, device=dev, dtype=torch.int64) * 7,
        ],
        dim=0,
    ).unsqueeze(1)
    x_rot = ci._apply_indexer_mrope(x_probe, pos_3d)
    assert torch.equal(x_rot[..., :64], x_probe[..., :64])
    assert not torch.equal(x_rot[..., 64:], x_probe[..., 64:])

    # Changing positions (3D MRoPE vs flat zeros) must alter selected Top-511 mask on >2048 tokens!
    pos_zero = torch.zeros((1, l0), device=dev, dtype=torch.int64)
    pos_3d_long = torch.stack(
        [
            torch.arange(l0, device=dev, dtype=torch.int64),
            torch.arange(l0, device=dev, dtype=torch.int64) * 5,
            torch.arange(l0, device=dev, dtype=torch.int64) * 11,
        ],
        dim=0,
    ).unsqueeze(1)
    mask_zero_pos = ci.select_mask(h0, q0, position_ids=pos_zero)
    mask_3d_pos = ci.select_mask(h0, q0, position_ids=pos_3d_long)
    assert not torch.equal(mask_zero_pos, mask_3d_pos)

    # Full end-to-end Hy41FlashModel forward on packed [2054, 19] matches standalone samples
    # with zero cross-sample leakage (tested in FP32 to separate isolation from eager BF16
    # cuBLAS batch-size variance, plus finite BF16 forward smoke).
    t0 = torch.randint(1, 500, (1, l0), device=dev, dtype=torch.int64, generator=gen)
    t1 = torch.randint(1, 500, (1, l1), device=dev, dtype=torch.int64, generator=gen)
    t_pack = torch.cat([t0, t1], dim=1)
    with torch.no_grad():
        logits_bf16 = model(t_pack, seq_lens=[l0, l1])["logits"]
        assert torch.isfinite(logits_bf16).all()

    model_fp32 = Hy41FlashModel(cfg, deterministic=True).to(device=dev, dtype=torch.float32)
    load_hf_weights(model_fp32, _deterministic_state_dict(model_fp32, seed=1619), cfg)
    model_fp32.eval()
    with torch.no_grad():
        logits_pack = model_fp32(t_pack, seq_lens=[l0, l1])["logits"][0]
        logits_s0 = model_fp32(t0)["logits"][0]
        logits_s1 = model_fp32(t1)["logits"][0]
    assert float((logits_pack[:l0] - logits_s0).abs().max().item()) < 1e-4
    assert float((logits_pack[l0:] - logits_s1).abs().max().item()) < 1e-4


def _make_rfc1408_f12_text_config() -> dict[str, Any]:
    """Build RFC #1408 F12 text_config: Top-16 routing, 32/64 heads, real MLA dims."""
    cfg = _make_reduced_text_config(layout="F12")
    cfg.update(
        {
            "hidden_size": 256,
            "intermediate_size": 256,
            "moe_intermediate_size": 64,
            "routed_expert_hidden_size": 64,
            "num_attention_heads": 32,
            "num_key_value_heads": 32,
            "swa_num_attention_heads": 64,
            "q_lora_rank": 1536,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "swa_qk_nope_head_dim": 192,
            "swa_qk_rope_head_dim": 64,
            "swa_v_head_dim": 256,
            "index_head_dim": 128,
            "index_n_heads": 16,
            "index_topk": 2048,
            "compressed_indexer_compress_ratio": 4,
            "compressed_indexer_group_topk": 512,
            "n_routed_experts": 32,
            "num_experts_per_tok": 16,
        }
    )
    return cfg


@pytest.mark.skipif(
    not (_mlite_available() and torch.cuda.is_available()),
    reason="requires NVIDIA megatron.lite and CUDA GPU",
)
def test_hy41_real_mlite_runtime_rfc1408_f12_top16_32_64h_mla_gt2048_gpu(tmp_path: Path):
    """Run RFC #1408 F12 (Top-16, 32/64H, real MLA dims, >2,048 valid tokens) in mLite."""
    import torch.distributed as dist
    from megatron.lite.runtime import create_runtime
    from megatron.lite.runtime.backends.mlite.config import MegatronLiteConfig
    from megatron.lite.runtime.contracts import (
        LossContext,
        OptimizerConfig,
        PackedBatch,
        ParallelConfig,
        RuntimeConfig,
    )

    raw_cfg = {
        "model_type": "hy_v4_flash",
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "text_config": _make_rfc1408_f12_text_config(),
        "vision_config": {"model_type": "hy_v4_flash", "hidden_size": 64},
        "tie_word_embeddings": False,
        "rl_kernel_fixture": "RL-Kernel RFC #1408 F12 (Top-16, 32/64H, real MLA dims)",
    }
    ckpt_dir = tmp_path / "hy41_rfc1408_f12"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "config.json").write_text(json.dumps(raw_cfg, indent=2), encoding="utf-8")

    register_hy41_mlite_model()
    started_pg = False
    try:
        if not dist.is_initialized():
            dist.init_process_group(
                backend="nccl",
                init_method=f"tcp://127.0.0.1:{_free_port()}",
                world_size=1,
                rank=0,
            )
            started_pg = True

        lora_targets = (
            "model.layers.0.self_attn.q_a_proj",
            "model.layers.2.self_attn.linear_gate",
            "model.layers.1.mlp.routed_expert_down_proj",
            "model.layers.11.mlp.experts.0.gate_proj",
        )
        rt_cfg = MegatronLiteConfig(
            model_name=HY41_MLITE_MODEL_NAME,
            impl=HY41_MLITE_IMPL,
            hf_path=str(ckpt_dir),
            parallel=ParallelConfig(tp=1, ep=1, pp=1, cp=1),
            optimizer=OptimizerConfig(lr=1e-2, weight_decay=0.0),
            load_hf_weights=False,
            impl_cfg={
                "optimizer": "adamw",
                "recompute": ["layer"],
                "lora_targets": lora_targets,
                "lora_rank": 4,
                "lora_alpha": 8.0,
                "freeze_base_and_engram": True,
                "dtype": "bfloat16",
                "deterministic": True,
            },
        )
        runtime = create_runtime(
            RuntimeConfig(backend="mlite", hf_path=str(ckpt_dir), backend_cfg=rt_cfg)
        )
        handle = runtime.build_model()
        model = handle._model
        assert isinstance(model, Hy41FlashModel)
        assert model.recompute_layers is True

        # Verify exact RFC #1408 F12 architecture parameters on the built model.
        cfg = model.config
        assert cfg.num_hidden_layers == 12
        assert sum(1 for s in cfg.layer_specs if s.is_sparse) == 4
        assert sum(1 for s in cfg.layer_specs if s.is_swa) == 8
        assert cfg.engram_zero_based_indices == (1, 11)
        assert cfg.num_attention_heads == 32 and cfg.swa_num_attention_heads == 64
        assert cfg.q_lora_rank == 1536 and cfg.kv_lora_rank == 512
        assert cfg.qk_nope_head_dim == 192 and cfg.qk_rope_head_dim == 64 and cfg.v_head_dim == 256
        assert cfg.index_head_dim == 128 and cfg.index_n_heads == 16 and cfg.index_topk == 2048
        assert cfg.num_experts_per_tok == 16 and cfg.n_routed_experts == 32

        # Seed small deterministic non-zero router weights so Top-16 routes across experts cleanly.
        gen_init = torch.Generator(device="cuda:0").manual_seed(1408)
        with torch.no_grad():
            for layer in model.model.layers:
                if hasattr(layer.mlp, "gate"):
                    layer.mlp.gate.weight.normal_(mean=0.0, std=0.02, generator=gen_init)

        # Packed THD batch with >2,048 valid tokens: [2056, 16] -> 2055 + 15 = 2070 valid tokens.
        dev = torch.device("cuda:0")
        seq_lens = torch.tensor([2056, 16], device=dev, dtype=torch.int64)
        total_tokens = int(seq_lens.sum().item())
        toks = torch.randint(1, 500, (total_tokens,), device=dev, dtype=torch.int64)
        mask = torch.ones((total_tokens,), device=dev, dtype=torch.float32)
        pos_1d = torch.cat(
            [
                torch.arange(2056, device=dev, dtype=torch.int64),
                torch.arange(16, device=dev, dtype=torch.int64),
            ],
            dim=0,
        )
        # After per-sequence left-shift, valid masked tokens = (2056 - 1) + (16 - 1) = 2070 > 2048.
        valid_tokens = sum(int(length) - 1 for length in seq_lens.tolist())
        assert valid_tokens > 2048

        batch = PackedBatch(
            input_ids=toks,
            labels=toks.clone(),
            loss_mask=mask,
            position_ids=pos_1d,
            seq_lens=seq_lens,
        )
        lctx = LossContext(temperature=1.0, calculate_entropy=False, return_log_probs=True)

        base_embed_before = model.model.embed_tokens.weight.detach().clone()
        engram_before = model.model.layers[11].engram_layer.value_proj.weight.detach().clone()
        lora_b_before = model._attached_lora_targets[lora_targets[0]].lora_b.detach().clone()

        def loss_fn(raw_out, runtime_batch, loss_context):
            del runtime_batch, loss_context
            loss = raw_out["loss"]
            assert raw_out["log_probs"].shape == (1, total_tokens)
            assert int((raw_out["log_probs"] != 0).sum().item()) == valid_tokens
            return loss, {"loss": float(loss.detach().item())}

        with runtime.train_mode(handle):
            runtime.zero_grad(handle)
            res = runtime.forward_backward(handle, [(batch, lctx)], loss_fn=loss_fn)
            assert torch.isfinite(torch.as_tensor(res.model_output.loss)).all()
            runtime.optimizer_step(handle)

        assert torch.equal(model.model.embed_tokens.weight.detach(), base_embed_before)
        assert torch.equal(
            model.model.layers[11].engram_layer.value_proj.weight.detach(), engram_before
        )
        lora_b_after = model._attached_lora_targets[lora_targets[0]].lora_b.detach()
        assert float((lora_b_after - lora_b_before).abs().max().item()) > 0.0
    finally:
        unregister_hy41_mlite_model()
        if started_pg and dist.is_initialized():
            dist.destroy_process_group()


def test_hy41_checkpoint_square_gate_up_proj_infers_transposition_from_down_proj_cpu():
    """Square gate_up_proj (L == 2*I) must infer transposition from non-square down_proj."""
    from rl_engine.integrations.hy41_flash.mlite_checkpoint import map_checkpoint_to_native

    # routed_expert_hidden_size (64) == 2 * moe_intermediate_size (32) -> gate_up is [E, 64, 64].
    cfg_dict = _make_reduced_text_config(layout="F4")
    cfg_dict["moe_intermediate_size"] = 32
    cfg_dict["routed_expert_hidden_size"] = 64
    cfg = Hy41FlashConfig.from_hf_dict(cfg_dict)
    model = Hy41FlashModel(cfg)
    expected = model.state_dict()

    gu_key = "model.layers.1.mlp.experts.gate_up_proj"
    dn_key = "model.layers.1.mlp.experts.down_proj"
    n_exp = cfg.n_routed_experts
    assert expected[gu_key].shape == (n_exp, 64, 64)
    assert expected[dn_key].shape == (n_exp, 64, 32)

    # Asymmetric sentinel tensor for square gate_up_proj so transposition is strictly observable.
    torch.manual_seed(1619)
    canon_gu = torch.randn_like(expected[gu_key])
    canon_dn = torch.randn_like(expected[dn_key])
    assert not torch.equal(canon_gu, canon_gu.transpose(1, 2))

    # 1. Transposed checkpoint: both gate_up_proj and down_proj are transposed -> both restored!
    raw_transposed = {k: v.clone() for k, v in expected.items()}
    raw_transposed[gu_key] = canon_gu.transpose(1, 2).contiguous()
    raw_transposed[dn_key] = canon_dn.transpose(1, 2).contiguous()
    mapped_t, rep_t = map_checkpoint_to_native(
        raw_transposed, expected, cfg, allow_transposed_experts=True
    )
    assert torch.equal(mapped_t[gu_key], canon_gu)
    assert torch.equal(mapped_t[dn_key], canon_dn)
    assert gu_key in rep_t.transposed_keys and dn_key in rep_t.transposed_keys

    # 2. Canonical checkpoint: down_proj is canonical -> square gate_up_proj is NOT transposed!
    raw_canon = {k: v.clone() for k, v in expected.items()}
    raw_canon[gu_key] = canon_gu.clone()
    raw_canon[dn_key] = canon_dn.clone()
    mapped_c, rep_c = map_checkpoint_to_native(
        raw_canon, expected, cfg, allow_transposed_experts=True
    )
    assert torch.equal(mapped_c[gu_key], canon_gu)
    assert torch.equal(mapped_c[dn_key], canon_dn)
    assert not rep_c.transposed_keys

    # 3. Conflicting non-square sibling layouts on the same layer must fail closed!
    cfg_ns_dict = _make_reduced_text_config(layout="F4")
    cfg_ns_dict["moe_intermediate_size"] = 24
    cfg_ns_dict["routed_expert_hidden_size"] = 40
    cfg_ns = Hy41FlashConfig.from_hf_dict(cfg_ns_dict)
    exp_ns = Hy41FlashModel(cfg_ns).state_dict()
    raw_conflict = {k: v.clone() for k, v in exp_ns.items()}
    raw_conflict[gu_key] = exp_ns[gu_key].transpose(1, 2).contiguous()  # transposed
    # down_proj stays canonical -> conflict!
    with pytest.raises(Hy41ModelProtocolError, match="Conflicting packed expert layouts"):
        map_checkpoint_to_native(raw_conflict, exp_ns, cfg_ns, allow_transposed_experts=True)
