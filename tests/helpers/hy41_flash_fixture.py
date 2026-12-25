# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Synthetic Hy4.1-flash checkpoint in the F4 layout of RFC #1408, and adapters for it.

SHRUNK, RANDOM WEIGHTS: this checks wiring, not the release's numbers or quality. Kept from
the release: the four layer kinds (``SSWW``; layer 0 dense, layers 1-3 MoE; Engram on the
second layer), names, dtypes, and every size a kernel depends on (latent KV 512 + 64, head
dims 192 / 64 / 256, window 512, IndexPool 4 x 512 with 16 heads of 128, four iHC streams).
Shrunk: width 3072 -> 512, heads 32 / 64 -> 4 / 8, q rank 1024 -> 256, latent 1536 -> 256,
512 experts top-16 -> 32 top-4, vocabulary 120832 -> 4096, Engram tables.

Command line: ``python tests/helpers/hy41_flash_fixture.py OUT [--vl]``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib

import torch
from safetensors.torch import save_file

from rl_engine.integrations.hy41_flash.lora_targets import EXPERT_PROJECTIONS, FlashLoraLayout

MARK = "RL-Kernel F4 fixture (SSWW): shrunk, random weights; not the Hy4.1-flash release"
ENGRAM_LAYER = 2  # 1-based, as in the release config
_PRIMES = (101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179)

# The text config's fields that differ from the release, or that decide a shape here.
TEXT_CONFIG = dict(
    vocab_size=4096,
    hidden_size=512,
    intermediate_size=1024,
    moe_intermediate_size=256,
    routed_expert_hidden_size=256,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=4,
    swa_num_attention_heads=8,
    q_lora_rank=256,
    kv_lora_rank=512,
    qk_nope_head_dim=192,
    qk_rope_head_dim=64,
    qk_head_dim=256,
    head_dim=64,
    v_head_dim=256,
    swa_qk_nope_head_dim=192,
    swa_qk_rope_head_dim=64,
    swa_qk_head_dim=256,
    swa_v_head_dim=256,
    layer_types=["deepseek_sparse_attention"] * 2 + ["sliding_attention"] * 2,
    mlp_layer_types=["dense"] + ["sparse"] * 3,
    first_k_dense_replace=1,
    n_routed_experts=32,
    n_shared_experts=1,
    num_experts_per_tok=4,
    n_group=1,
    topk_group=1,
    routed_scaling_factor=3.998,
    norm_topk_prob=True,
    swiglu_limit=10.0,
    sliding_window=512,
    window_size=[511, 0],
    index_topk=2048,
    index_head_dim=128,
    index_n_heads=16,
    use_compressed_indexer=True,
    compressed_indexer_compress_ratio=4,
    compressed_indexer_num_attention_heads=16,
    compressed_indexer_head_dim=128,
    compressed_indexer_group_topk=512,
    compressed_indexer_candidate_topk=2048,
    compressed_indexer_key_pooling="gated",
    compressed_indexer_reuse_fine_indexer=False,
    compressed_indexer_skip_fine_select=True,
    enable_ihc=True,
    hc_mult=4,
    hc_magnitude=2.0,
    hc_eps=1e-6,
    gated_mla=True,
    gating_type="elementwise",
    learnable_sink=True,
    sandwich_norm=True,
    enable_lm_head_fp32=True,
    engram_layer_ids=[ENGRAM_LAYER],
    engram_max_ngram_size=3,
    engram_n_embed_per_ngram=128,
    engram_n_head_per_ngram=8,
    engram_layer_head_vocab_sizes={str(ENGRAM_LAYER): [list(_PRIMES[:8]), list(_PRIMES[8:])]},
    engram_pad_id=4002,
    engram_seed=0,
    engram_fp8_embedding=False,
    engram_lookup_table_size=4096,  # read by the Transformers reference only
    num_nextn_predict_layers=0,
    max_position_embeddings=8192,
    rms_norm_eps=1e-5,
    hidden_act="silu",
    tie_word_embeddings=False,
    bos_token_id=4000,
    pad_token_id=4002,
    eos_token_id=4025,
    rope_parameters={
        kind: dict(
            rope_type="default",
            rope_theta=theta,
            mrope_section=[12, 10, 10],
            mrope_interleaved=True,
        )
        for kind, theta in (
            ("deepseek_sparse_attention", 10_000_000),
            ("sliding_attention", 10_000),
        )
    },
)

_VISION_CONFIG = dict(
    model_type="hy_v4_flash",
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=1,
    num_attention_heads=2,
    num_channels=3,
    patch_size=16,
    spatial_merge_size=2,
    out_hidden_size=TEXT_CONFIG["hidden_size"],
    text_hidden_size=TEXT_CONFIG["hidden_size"],
    hidden_act="gelu",
    rms_norm_eps=1e-5,
)


def fixture_config(vl: bool = False) -> dict:
    """``config.json``: flat for the text architecture, nested as in the release with ``vl``."""
    common = dict(model_type="hy_v4_flash", dtype="bfloat16", rl_kernel_fixture=MARK)
    if not vl:
        return dict(TEXT_CONFIG, architectures=["HYV4FlashForCausalLM"], **common)
    return dict(
        architectures=["HYV4FlashForConditionalGeneration"],
        text_config=dict(TEXT_CONFIG, model_type="hy_v4_flash", dtype="bfloat16"),
        vision_config=dict(_VISION_CONFIG),
        image_start_token_id=4018,
        image_end_token_id=4019,
        image_token_id=4020,
        image_newline_token_id=4021,
        video_start_token_id=4022,
        video_end_token_id=4023,
        video_token_id=4024,
        tie_word_embeddings=False,
        **common,
    )


def _random(name: str, shape, std: float, seed: int, dtype) -> torch.Tensor:
    """Normal values that depend only on the seed and the tensor's own name."""
    digest = hashlib.sha256(f"{seed}:{name}".encode()).digest()
    generator = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") >> 1)
    return (torch.randn(*shape, generator=generator) * std).to(dtype)


def fixture_weights(seed: int = 0) -> dict[str, torch.Tensor]:
    """Every text weight of the shrunk model under its release name."""
    c = TEXT_CONFIG
    hidden, latent = c["hidden_size"], c["routed_expert_hidden_size"]
    layout = FlashLoraLayout.from_config(c)
    out: dict[str, torch.Tensor] = {}
    bf16, fp32 = torch.bfloat16, torch.float32

    def linear(name, n_in, n_out, dtype=bf16, gain=1.0):
        out[name + ".weight"] = _random(name, (n_out, n_in), gain * n_in**-0.5, seed, dtype)

    def ones(name, n, dtype=bf16):
        out[name] = torch.ones(n, dtype=dtype)

    out["model.embed_tokens.weight"] = _random(
        "model.embed_tokens", (c["vocab_size"], hidden), 1.0, seed, bf16
    )
    linear("lm_head", hidden, c["vocab_size"], gain=2.0)
    ones("model.norm.weight", hidden)
    streams = c["hc_mult"]
    out["model.hc_head.hc_head_fn"] = _random(
        "hc_head", (streams, streams * hidden), 0.01, seed, fp32
    )
    out["model.hc_head.hc_head_base"] = torch.zeros(streams)
    out["model.hc_head.hc_head_scale"] = torch.ones(1)

    for i in range(c["num_hidden_layers"]):
        root = f"model.layers.{i}."
        attn = root + "self_attn."
        for name in ("input_layernorm", "post_attention_layernorm"):
            ones(f"{root}{name}.weight", hidden)
        for name in ("hc_attn_layer", "hc_mlp_layer"):
            pre = f"{root}{name}.hc_pre."
            shape = (2 * streams, streams * hidden)
            out[pre + "hc_fn"] = _random(pre, shape, 0.01, seed, fp32)
            out[pre + "hc_base"] = torch.zeros(2 * streams)
            out[pre + "hc_scale"] = torch.ones(2)
        for target in layout.layer_targets(i):
            if target.expert is None:
                linear(target.name, target.in_features, target.out_features)
        ones(attn + "q_a_layernorm.weight", c["q_lora_rank"])
        ones(attn + "kv_a_layernorm.weight", c["kv_lora_rank"])
        ones(attn + "post_proj_norm.weight", hidden)
        out[attn + "learnable_sink_param"] = torch.zeros(layout.heads[i])
        if c["layer_types"][i] != "sliding_attention":
            dim, heads = c["index_head_dim"], c["index_n_heads"]
            idx = attn + "compressed_indexer."
            linear(idx + "query_projection", c["q_lora_rank"], heads * dim)
            linear(idx + "head_weight_projection", hidden, heads)
            linear(idx + "token_key_projection", hidden, dim)
            linear(idx + "key_value_projection", dim, dim, fp32)
            linear(idx + "key_gate_projection", dim, dim, fp32)
            ones(idx + "token_key_norm.weight", dim)
            ones(idx + "key_norm.weight", dim)
            shape = (c["compressed_indexer_compress_ratio"], dim)
            out[idx + "intra_group_ape"] = _random(idx + "ape", shape, 0.02, seed, fp32)
        mlp = root + "mlp."
        if layout.dense[i]:
            ones(mlp + "post_fc2_norm.weight", hidden)
        else:
            experts, width = c["n_routed_experts"], c["moe_intermediate_size"]
            ones(mlp + "combine_output_norm.weight", hidden)
            linear(mlp + "gate", hidden, experts, fp32)
            out[mlp + "gate.e_score_correction_bias"] = torch.zeros(experts)
            out[mlp + "experts.gate_up_proj"] = _random(
                mlp + "gate_up", (experts, 2 * width, latent), latent**-0.5, seed, bf16
            )
            out[mlp + "experts.down_proj"] = _random(
                mlp + "down", (experts, latent, width), width**-0.5, seed, bf16
            )
        if i + 1 == ENGRAM_LAYER:
            _engram(out, root + "engram_layer.", seed)
    return out


def _engram(out: dict[str, torch.Tensor], root: str, seed: int) -> None:
    c, bf16 = TEXT_CONFIG, torch.bfloat16
    hidden, streams = c["hidden_size"], c["hc_mult"]
    dim = c["engram_n_embed_per_ngram"] // c["engram_n_head_per_ngram"]
    total = c["engram_n_embed_per_ngram"] * (c["engram_max_ngram_size"] - 1)
    out[root + "lookup_table"] = torch.arange(c["vocab_size"], dtype=torch.int32)
    # Transformers round-trips each row through FP8 and vLLM does not. Rows of
    # +-1.75 * {1, 1/2, 1/4} with a 1.75 maximum are exact in both.
    raw = _random(root + "table", (sum(_PRIMES), dim), 1.0, seed, torch.float32)
    level = torch.where(raw.abs() > 1, 1.0, torch.where(raw.abs() > 0.5, 0.5, 0.25))
    level[:, 0] = 1.0
    out[root + "multi_head_embedding.embedding.weight"] = (1.75 * level * raw.sign()).to(bf16)
    for h in range(len(_PRIMES)):
        out[f"{root}lookup_per_head_norms.{h}.weight"] = torch.ones(dim, dtype=bf16)
    for name in ["value_proj"] + [f"key_projs.{s}" for s in range(streams)]:
        out[f"{root}{name}.weight"] = _random(root + name, (hidden, total), total**-0.5, seed, bf16)
        out[f"{root}{name}.bias"] = torch.zeros(hidden, dtype=bf16)
    for s in range(streams):
        for name in ("norm_key", "norm_query"):
            out[f"{root}{name}.{s}.weight"] = torch.ones(hidden, dtype=bf16)
        out[f"{root}unified_per_hc_scales.{s}"] = torch.full((hidden,), 0.125, dtype=bf16)
    out[root + "unified_pre_gamma"] = torch.full((hidden,), 0.25, dtype=bf16)


def write_checkpoint(out_dir, *, vl: bool = False, seed: int = 0) -> pathlib.Path:
    """Write the fixture. ``vl`` nests the config as the release does; the vision tower has
    no weights, so vLLM must run with ``language_model_only``."""
    root = pathlib.Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(fixture_config(vl), indent=2))
    save_file(
        {k: v.contiguous() for k, v in fixture_weights(seed).items()},
        root / "model.safetensors",
        metadata={"format": "pt", "note": MARK},
    )
    return root


def target_groups(config=TEXT_CONFIG, layers=None) -> dict[str, list[str]]:
    """Each supported target on its own: a label and the checkpoint modules it covers, in all
    layers or in ``layers``."""
    layout = FlashLoraLayout.from_config(config)
    groups: dict[str, list[str]] = {}
    for i, kind in enumerate(config["layer_types"]):
        if layers is not None and i not in layers:
            continue
        attention = "window" if kind == "sliding_attention" else "sparse"
        for target in layout.layer_targets(i):
            part, *middle, leaf = target.name.split(".")[3:]
            if part == "self_attn":
                label = f"{attention}.{leaf}"
            elif target.expert is not None:
                label = f"experts.{leaf}"
            elif middle:
                label = f"shared_experts.{leaf}"
            else:
                label = f"dense.{leaf}" if layout.dense[i] else leaf
            groups.setdefault(label, []).append(target.name)
    return groups


def adapter_tensors(
    names, *, rank: int = 4, seed: int = 1, gain: float = 1.0, config=TEXT_CONFIG, scales=None
) -> dict[str, torch.Tensor]:
    """LoRA A/B for ``names``; ``gain=0`` gives a zero B. Experts need all three projections of
    all experts, so an adapted expert's other projections are added with a zero B.

    With ``gain=1`` the entries of ``B A`` are as large as the fixture's weights;
    ``scales`` gives a further factor per module name, for other weights."""
    layout = FlashLoraLayout.from_config(config)
    known = layout.targets()
    active, every = set(names), dict.fromkeys(names)
    for module in dict.fromkeys(known[n].module for n in names if known[n].expert is not None):
        for expert in range(layout.experts):
            every.update(dict.fromkeys(f"{module}.{expert}.{p}" for p in EXPERT_PROJECTIONS))
    tensors = {}
    for name in every:
        t = known[name]
        a = _random(f"{name}.A", (rank, t.in_features), t.in_features**-0.5, seed, torch.float32)
        scale = gain * (scales[name] if scales else 1.0) if name in active else 0.0
        b = _random(f"{name}.B", (t.out_features, rank), rank**-0.5, seed, torch.float32) * scale
        tensors[f"base_model.model.{name}.lora_A.weight"] = a.contiguous()
        tensors[f"base_model.model.{name}.lora_B.weight"] = b.contiguous()
    return tensors


def write_adapter(out_dir, names, *, rank: int = 4, **kwargs):
    root = pathlib.Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    tensors = adapter_tensors(names, rank=rank, **kwargs)
    leaves = sorted({k.split(".")[-3] for k in tensors})
    config = dict(
        peft_type="LORA",
        r=rank,
        lora_alpha=rank,
        target_modules=leaves,
        bias="none",
        rl_kernel_fixture=MARK,
    )
    save_file(tensors, root / "adapter_model.safetensors", metadata={"format": "pt"})
    (root / "adapter_config.json").write_text(json.dumps(config, indent=2))
    return root


def weight_scales(checkpoint, names) -> dict[str, float]:
    """``std(W) * sqrt(in_features)`` of each module in a checkpoint, for :func:`adapter_tensors`.
    One value per expert projection and layer, from expert 0."""
    from safetensors import safe_open

    root = pathlib.Path(checkpoint)
    files = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    scales: dict[str, float] = {}
    seen: dict[tuple[str, str], float] = {}
    for name in names:
        module, _, leaf = name.rpartition(".")
        expert = module.rpartition(".")[2].isdigit()
        key = (module.rpartition(".")[0], leaf) if expert else (module, leaf)
        if key not in seen:
            stored = name + ".weight"
            if expert:
                stored = f"{key[0]}.{'down_proj' if leaf == 'down_proj' else 'gate_up_proj'}"
            with safe_open(root / files[stored], framework="pt") as f:
                weight = f.get_slice(stored)[0] if expert else f.get_tensor(stored)
            if expert and leaf != "down_proj":
                weight = weight.chunk(2, dim=0)[0 if leaf == "gate_proj" else 1]
            seen[key] = float(weight.float().std()) * weight.shape[-1] ** 0.5
        scales[name] = seen[key]
    return scales


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out")
    parser.add_argument("--vl", action="store_true")
    args = parser.parse_args()
    print(write_checkpoint(args.out, vl=args.vl))
