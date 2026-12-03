# SPDX-License-Identifier: Apache-2.0
"""Toy-size DeepSeek-V4.1 checkpoint generator for the ROCm port (development on small GPUs).

Follows the CUDA release's loader (``rl_engine/models/deepseek_v41/loader.py`` on ``main``:
``checkpoint_spec``, ``random_checkpoint``, ``mxfp8_quantize``) and its ``toy_config`` topology
(7 layers, one of every layer role), but SHRINKS the dimensions so the whole model fits a 16 GB
GPU: the release keeps hidden size 5120 and needs ~47 GB for the experts alone. Tensor names,
dtypes and layouts are the release's:

- dense MXFP8: ``<name>.weight`` E4M3 ``[N, K]`` + ``<name>.scale`` E8M0 ``[ceil(N/32), K/32]``;
- routed experts, packed MXFP4: ``<name>.weight`` int8 ``[N, K/2]`` (low nibble first) +
  ``<name>.scale`` E8M0 ``[N, K/32]``;
- Engram table rows: E4M3 ``[rows, head_dim]`` + E8M0 ``[rows, head_dim/32]``, also written to
  ``engram-<layer>-rows.safetensors`` (the resident-row file the ROCm model reads);
- BF16 / FP32 tensors carry no scale.

Dimensions kept at the release values: the MoE numerical profile (384 routed experts, top-6, one
shared expert, sqrtsoftplus, scaling 1.5, swiglu limit 10), ``head_dim`` 512,
``qk_rope_head_dim`` 64, ``index_head_dim`` 128, ``sliding_window`` 128,
``candidate_block_size`` 8, ``hc_mult`` 4 and the RoPE / YaRN parameters. Shrunk: hidden size
(1024), MoE width (256), attention heads (16, 4 output groups), the LoRA ranks (256), indexer
heads / top-k, the candidate block count, the vocabulary and the Engram sizes.

Every tensor is drawn from a generator seeded by ``(seed, tensor name)``, so a checkpoint is
bitwise reproducible and independent of how many layers are written.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from rl_engine.models.deepseek_v41.config import DeepSeekV41Config

E8M0 = torch.float8_e8m0fnu
E4M3 = torch.float8_e4m3fn
MX_BLOCK = 32
FP8_MAX = 448.0

_SHARD_BYTES = 256 * 2**20

_QUANT = {
    "quant_method": "fp8",
    "activation_scheme": "dynamic",
    "weight_block_size": [32, 32],
    "scale_fmt": "ue8m0",
    "expert_dtype": "fp4",
}

_TEXT = {
    "model_type": "deepseek_v41_text",
    "vocab_size": 2048,
    "hidden_size": 1024,
    "moe_intermediate_size": 256,
    "num_hidden_layers": 7,
    "num_attention_heads": 16,
    "num_key_value_heads": 1,
    "head_dim": 512,
    "qk_rope_head_dim": 64,
    "q_lora_rank": 256,
    "o_lora_rank": 256,
    "o_groups": 4,
    "hidden_act": "silu",
    "swiglu_limit": 10.0,
    "rms_norm_eps": 1e-20,
    "attention_bias": False,
    "attention_dropout": 0.0,
    "initializer_range": 0.02,
    "use_cache": True,
    "tie_word_embeddings": False,
    "max_position_embeddings": 1048576,
    "rope_theta": 10000,
    "rope_scaling": {
        "rope_type": "yarn",
        "factor": 16,
        "beta_fast": 32,
        "beta_slow": 1,
        "original_max_position_embeddings": 65536,
    },
    "n_routed_experts": 384,
    "n_shared_experts": 1,
    "num_experts_per_tok": 6,
    "scoring_func": "sqrtsoftplus",
    "topk_method": "noaux_tc",
    "norm_topk_prob": True,
    "routed_scaling_factor": 1.5,
    "sliding_window": 128,
    "compress_ratios": [0, 2, 2, 1, 1, 1, 1],
    "compress_rope_theta": 160000,
    "kv_source_layer_ids": [1, 3],
    "index_source_layer_ids": [1, 3, 5],
    "index_n_heads": 8,
    "index_head_dim": 128,
    "index_topk": 64,
    "candidate_source_layer_id": 3,
    "candidate_topk_blocks": 16,
    "candidate_block_size": 8,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "hc_eps": 1e-06,
    "engram_layer_ids": [1],
    "engram_max_ngram_size": 4,
    "engram_vocab_size": 2000,
    "engram_n_heads": 4,
    "engram_head_dim": 64,
    "engram_pad_token_id": 2,
    "engram_compressed_vocab_size": 1500,
    "num_nextn_predict_layers": 0,
}


def engram_table_sizes(text: dict[str, Any]) -> list[int]:
    """Rows of each Engram layer's table: the sum of the hash primes, drawn as in
    ``EngramHash`` (globally unique primes over layers, n-grams and heads, from
    ``engram_vocab_size`` upwards)."""
    from sympy import nextprime

    seen: set[int] = set()
    sizes = []
    for _ in text["engram_layer_ids"]:
        total = 0
        for _ in range(text["engram_max_ngram_size"] - 1):
            current = text["engram_vocab_size"] - 1
            for _ in range(text["engram_n_heads"]):
                current = int(nextprime(current))
                while current in seen:
                    current = int(nextprime(current))
                seen.add(current)
                total += current
        sizes.append(total)
    return sizes


def toy_config(**overrides: Any) -> dict[str, Any]:
    """Composite HF config (``model_type`` ``deepseek_v41``) of the toy model.

    ``overrides`` replace ``text_config`` fields; ``engram_num_embeddings`` is derived from the
    final Engram fields unless given.
    """
    text = copy.deepcopy(_TEXT)
    text.update(copy.deepcopy(overrides))
    if "engram_num_embeddings" not in overrides:
        text["engram_num_embeddings"] = engram_table_sizes(text)
    return {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "dtype": "bfloat16",
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 2,
        "quantization_config": dict(_QUANT),
        "text_config": text,
    }


def _parse(config) -> DeepSeekV41Config:
    return config if isinstance(config, DeepSeekV41Config) else DeepSeekV41Config(config)


def checkpoint_spec(config, layers: int | None = None) -> dict[str, tuple]:
    """``{name: (shape, dtype, kind)}`` of every tensor the ROCm model loads, for the first
    ``layers`` layers (all by default). ``config`` is a composite config dict or a
    :class:`DeepSeekV41Config`. ``kind`` selects the random generator (see
    :func:`random_checkpoint`); ``"scale"`` entries are produced together with their weight."""
    cfg = _parse(config)
    t = cfg.text
    bf, f32 = torch.bfloat16, torch.float32
    h, hc = t["hidden_size"], t["hc_mult"]
    heads, hd = t["num_attention_heads"], t["head_dim"]
    mix = (2 + hc) * hc
    spec: dict[str, tuple] = {
        "embed.weight": ((t["vocab_size"], h), bf, "embed"),
        "head.weight": ((t["vocab_size"], h), bf, "linear"),
        "norm.weight": ((h,), bf, "norm"),
    }

    def mxfp8(name, n, k):
        spec[f"{name}.weight"] = ((n, k), E4M3, "mxfp8")
        spec[f"{name}.scale"] = ((-(-n // MX_BLOCK), k // MX_BLOCK), E8M0, "scale")

    def fp4(name, n, k):
        spec[f"{name}.weight"] = ((n, k // 2), torch.int8, "fp4")
        spec[f"{name}.scale"] = ((n, k // MX_BLOCK), E8M0, "scale")

    n_layers = t["num_hidden_layers"] if layers is None else layers
    for i in range(n_layers):
        p, a = f"layers.{i}.", f"layers.{i}.attn."
        plan = cfg.layer_plan(i)
        spec[a + "attn_sink"] = ((heads,), f32, "small")
        spec[a + "q_norm.weight"] = ((t["q_lora_rank"],), bf, "norm")
        spec[a + "kv_norm.weight"] = ((hd,), bf, "norm")
        mxfp8(a + "wq_a", t["q_lora_rank"], h)
        mxfp8(a + "wkv", hd, h)
        mxfp8(a + "wq_b", heads * hd, t["q_lora_rank"])
        mxfp8(a + "wo_a", t["o_groups"] * t["o_lora_rank"], heads * hd // t["o_groups"])
        mxfp8(a + "wo_b", h, t["o_groups"] * t["o_lora_rank"])
        if plan.owns_kv:
            c, ix, d = a + "compressor.", a + "indexer.", t["index_head_dim"]
            spec[c + "norm.weight"] = ((hd,), bf, "norm")
            spec[c + "wkv.weight"] = ((hd, h), bf, "linear")
            if plan.compress_ratio == 2:
                spec[c + "wgate.weight"] = ((hd, h), bf, "linear")
            spec[ix + "wk.weight"] = ((d, hd), bf, "linear")
            spec[ix + "k_norm.weight"] = ((d,), bf, "norm")
        if plan.owns_index:
            ix, d = a + "indexer.", t["index_head_dim"]
            spec[ix + "weights_proj.weight"] = ((t["index_n_heads"], h), bf, "linear")
            mxfp8(ix + "wq_b", t["index_n_heads"] * d, t["q_lora_rank"])
        if plan.engram:
            e = p + "engram."
            rows = t["engram_num_embeddings"][t["engram_layer_ids"].index(i)]
            ed = t["engram_head_dim"]
            cols = (t["engram_max_ngram_size"] - 1) * t["engram_n_heads"] * ed
            spec[e + "embed.weight"] = ((rows, ed), E4M3, "engram_rows")
            spec[e + "embed.scale"] = ((rows, ed // MX_BLOCK), E8M0, "scale")
            spec[e + "q_weight"] = ((hc, h), bf, "norm")
            spec[e + "k_weight"] = ((hc, h), bf, "norm")
            mxfp8(e + "wkv", (hc + 1) * h, cols)
        spec[p + "attn_norm.weight"] = ((h,), bf, "norm")
        spec[p + "ffn_norm.weight"] = ((h,), bf, "norm")
        spec[p + "ffn.gate.weight"] = ((t["n_routed_experts"], h), bf, "linear")
        spec[p + "ffn.gate.bias"] = ((t["n_routed_experts"],), f32, "gate_bias")
        f = t["moe_intermediate_size"]
        for j in range(t["n_routed_experts"]):
            x = f"{p}ffn.experts.{j}."
            fp4(x + "w1", f, h)
            fp4(x + "w3", f, h)
            fp4(x + "w2", h, f)
        fs = f * t["n_shared_experts"]
        mxfp8(p + "ffn.shared_experts.w1", fs, h)
        mxfp8(p + "ffn.shared_experts.w3", fs, h)
        mxfp8(p + "ffn.shared_experts.w2", h, fs)
        for site in ("attn", "ffn"):
            spec[f"{p}hc_{site}_fn"] = ((mix, hc * h), f32, "hc_fn")
            spec[f"{p}hc_{site}_base"] = ((mix,), f32, "small")
            spec[f"{p}hc_{site}_scale"] = ((3,), f32, "small")
    return spec


def mxfp8_quantize(w: Tensor) -> tuple[Tensor, Tensor]:
    """E4M3 codes and E8M0 scales of ``w`` ``[N, K]`` per 32 x 32 block (the release rule: scale
    = the smallest power of two with ``amax / scale <= 448``, amax floored at 1e-4)."""
    from rl_engine.reference.gemm.dsv41_mxfp8 import mxfp8_quantize as quantize

    return quantize(w)


def _mxfp8_rows(w: Tensor) -> tuple[Tensor, Tensor]:
    """Engram rows: one E8M0 scale per 32 consecutive values of a row."""
    n, k = w.shape
    blocks = w.float().view(n, k // MX_BLOCK, MX_BLOCK)
    amax = blocks.abs().amax(-1).clamp(min=1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / FP8_MAX)))
    q = (blocks / scale[..., None]).clamp(-FP8_MAX, FP8_MAX).to(E4M3)
    return q.view(n, k), scale.to(E8M0)


def _generator(seed: int, name: str) -> torch.Generator:
    digest = hashlib.sha256(f"{seed}:{name}".encode()).digest()
    return torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") >> 1)


def _tensors(name: str, shape: tuple, dtype, kind: str, seed: int) -> dict[str, Tensor]:
    """The tensor ``name`` (and its ``.scale`` for quantized kinds), drawn from its own
    generator."""
    from rl_engine.moe.mx_format import mx_quantize

    g = _generator(seed, name)

    def randn(*s):
        return torch.randn(*s, generator=g)

    base = name[: -len(".weight")] if name.endswith(".weight") else name
    if kind == "mxfp8":
        n, k = shape
        q, s = mxfp8_quantize(randn(n, k) / k**0.5)
        return {name: q, base + ".scale": s}
    if kind == "fp4":
        n, k = shape[0], shape[1] * 2
        mx = mx_quantize(randn(n, k) / k**0.5, "e2m1")
        return {name: mx.codes.view(torch.int8), base + ".scale": mx.scales.view(E8M0)}
    if kind == "engram_rows":
        q, s = _mxfp8_rows(randn(*shape))
        return {name: q, base + ".scale": s}
    if kind == "norm":
        return {name: (1 + 0.1 * randn(*shape)).to(dtype)}
    if kind == "embed":
        return {name: randn(*shape).to(dtype)}
    if kind in ("linear", "hc_fn"):
        return {name: (randn(*shape) / shape[-1] ** 0.5).to(dtype)}
    if kind == "gate_bias":
        return {name: (0.02 * randn(*shape)).to(dtype)}
    if kind == "small":
        return {name: (0.1 * randn(*shape)).to(dtype)}
    raise ValueError(f"unknown tensor kind {kind!r} for {name}")


def _token_map(t: dict[str, Any], seed: int) -> Tensor:
    """Random int64 compressed-token map covering exactly ``[0, engram_compressed_vocab_size)``."""
    g = _generator(seed, "token_map")
    vocab, compressed = t["vocab_size"], t["engram_compressed_vocab_size"]
    head = torch.randperm(compressed, generator=g)
    tail = torch.randint(0, compressed, (vocab - compressed,), generator=g)
    return torch.cat((head, tail))[torch.randperm(vocab, generator=g)].to(torch.int64)


def _nbytes(name, shape, dtype, kind, spec) -> int:
    n = torch.Size(shape).numel() * torch.empty((), dtype=dtype).element_size()
    if kind in ("mxfp8", "fp4", "engram_rows"):
        s_shape, s_dtype, _ = spec[name[: -len(".weight")] + ".scale"]
        n += torch.Size(s_shape).numel() * torch.empty((), dtype=s_dtype).element_size()
    return n


def random_checkpoint(
    directory,
    config: dict[str, Any] | None = None,
    *,
    seed: int = 0,
    layers: int | None = None,
) -> Path:
    """Write a random toy checkpoint to ``directory`` and return its path.

    Layout: ``config.json``, ``model-NNNNN-of-NNNNN.safetensors`` shards (about 256 MiB each),
    ``model.safetensors.index.json``, ``token-map.safetensors`` and one
    ``engram-<layer>-rows.safetensors`` per Engram layer. Dense weights are N(0, 1/sqrt(K))
    quantized like the release (MXFP8 32 x 32; routed experts MXFP4); norms and Engram gains
    1 + N(0, 0.1); the embedding N(0, 1); the router bias N(0, 0.02); mHC ``fn`` N(0, 1/sqrt(K));
    other small floats N(0, 0.1); Engram rows N(0, 1) as MXFP8 rows. ``layers`` writes only the
    first layers (default: all).
    """
    from safetensors.torch import save_file

    config = toy_config() if config is None else config
    cfg = _parse(config)
    spec = checkpoint_spec(cfg, layers)
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2) + "\n")

    # Plan the shards from the spec's byte sizes first, so every file gets its final name.
    plan: list[list[str]] = [[]]
    size = 0
    for name, (shape, dtype, kind) in spec.items():
        if kind == "scale":
            continue
        nbytes = _nbytes(name, shape, dtype, kind, spec)
        if plan[-1] and size + nbytes > _SHARD_BYTES:
            plan.append([])
            size = 0
        plan[-1].append(name)
        size += nbytes
    weight_map: dict[str, str] = {}
    total = 0
    engram_rows: dict[int, dict[str, Tensor]] = {}
    for n, names in enumerate(plan, 1):
        fname = f"model-{n:05d}-of-{len(plan):05d}.safetensors"
        shard: dict[str, Tensor] = {}
        for name in names:
            shape, dtype, kind = spec[name]
            made = _tensors(name, shape, dtype, kind, seed)
            for key, value in made.items():
                if value.shape != spec[key][0] or value.dtype != spec[key][1]:
                    raise AssertionError(f"{key}: {value.shape} {value.dtype} != spec")
                weight_map[key] = fname
                total += value.numel() * value.element_size()
            shard.update(made)
            if kind == "engram_rows":
                layer = int(name.split(".")[1])
                engram_rows[layer] = {
                    "original_row_ids": torch.arange(shape[0], dtype=torch.int64),
                    **made,
                }
        save_file(shard, str(out / fname), metadata={"format": "pt"})
        del shard
    index = {"metadata": {"total_size": total}, "weight_map": weight_map}
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
    for layer, rows in engram_rows.items():
        save_file(rows, str(out / f"engram-{layer}-rows.safetensors"), metadata={"format": "pt"})
    save_file(
        {"token_map": _token_map(cfg.text, seed)},
        str(out / "token-map.safetensors"),
        metadata={"format": "pt"},
    )
    return out
