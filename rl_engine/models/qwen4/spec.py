# SPDX-License-Identifier: Apache-2.0
"""QW4-01: offline Qwen/Qwen4-35B-A3B metadata and text output contract."""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

MODEL_ID = "Qwen/Qwen4-35B-A3B"
REVISIONS = {
    "huggingface": "849378c8db0d4537b7c6731738147378729d8920",
    "modelscope": "04cbdb17f3178938b2528c7056c7115056fa285c",
}
# Both sources publish identical bytes for each file.
CONFIG_SHA256 = "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba"
TOKENIZER_SHA256 = "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15"

LAYER_TYPES = ("linear_attention", "linear_attention", "linear_attention", "full_attention") * 10
OFFICIAL_FINGERPRINT: dict[str, Any] = {
    "model_type": "qwen4_moe_text",
    "hidden_size": 2048,
    "num_hidden_layers": 40,
    "vocab_size": 248320,
    "tie_word_embeddings": False,
    "rms_norm_eps": 1e-6,
    "max_position_embeddings": 1048576,
    "full_attention_interval": 4,
    "layer_types": list(LAYER_TYPES),
    "bos_token_id": 248044,
    "eos_token_id": 248044,
    "pad_token_id": None,
    # Gated DeltaNet.
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "mamba_ssm_dtype": "float32",
    # QSA and its MQA indexer. The serialized budget is in tokens.
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "partial_rotary_factor": 0.25,
    "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 10000000,
        "partial_rotary_factor": 0.25,
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
    },
    "output_gate_type": "sigmoid",
    "indexer_n_heads": 4,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 128,
    "indexer_compress_ratio": 4,
    "indexer_budget": 2048,
    "hc_count": 4,
    "hc_lowrank": 256,
    "ple_layer_ids": [2],
    "ngram_size": 3,
    "ngram_vocab_size_base": 10_000_000,
    "split_ngram_parts": 128,
    "heads_per_ngram": 8,
    "ple_embed_dim": 2048,
    "ple_conv_kernel_size": 4,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "hidden_act": "silu",
    "router_aux_loss_coef": 0.001,
}

# Optional profiles describe the checkpoint; neither participates in the text-only pass.
MTP_PROFILE: dict[str, Any] = {
    "num_hidden_layers": 1,
    "hybrid": True,
    "layer_types": ["full_attention"],
    "rope_theta": 10000000,
    "mtp_use_hidden_state_from_layer": None,
}
VISION_PROFILE: dict[str, Any] = {
    "model_type": "qwen4_moe_vision",
    "depth": 27,
    "hidden_size": 1152,
    "out_hidden_size": 2048,
    "num_heads": 16,
    "intermediate_size": 4304,
    "patch_size": 16,
    "temporal_patch_size": 2,
    "spatial_merge_size": 2,
    "num_position_embeddings": 2304,
    "hidden_act": "gelu_pytorch_tanh",
    "deepstack_visual_indexes": [],
}

# RFC #923 §2 semantics that a text runtime must preserve. These are not HF config keys.
TEXT_SEMANTICS: dict[str, Any] = {
    "qk_norm": True,
    "rotary_dim": 64,
    "indexer_budget_blocks": 512,
    "include_current_partial_block": True,
    "kv_cache_dtype": "fp4",
    "kv_scale_dtype": "e4m3",
    "kv_scale_group_size": 16,
    "kv_quantize_after": "qk_norm_and_rope",
    "hc_sublayers": ["attention", "moe"],
    "router": "softmax",
    "num_shared_experts": 1,
    "shared_expert_gate": "sigmoid",
    "expert_activation": "swiglu",
    "lm_head_weight_shape": [248320, 2048],
    "lm_head_tied": False,
    "output": "raw_logits",
    "logits_last_dim": 248320,
    "selected_token_logprob": "gather_log_softmax_over_vocab",
    "output_pipeline": ["hc_reduce", "final_rms_norm", "lm_head"],
}
TOKENIZER_FINGERPRINT: dict[str, Any] = {
    "tokenizer_class": "Qwen4Tokenizer",
    "auto_map": {"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]},
    "model_max_length": 1048576,
    "pad_token": "<|endoftext|>",
    "eos_token": "<|im_end|>",
    "added_tokens_decoder": {
        "248044": {"content": "<|endoftext|>", "special": True},
        "248046": {"content": "<|im_end|>", "special": True},
    },
}


def _check(actual: Any, expected: Any, path: str) -> None:
    """Match required JSON fields, including types, explicit nulls and array order."""
    if type(actual) is not type(expected):
        raise ValueError(f"{path}: expected {type(expected).__name__}, got {type(actual).__name__}")
    if isinstance(expected, dict):
        for key, value in expected.items():
            if key not in actual:
                raise ValueError(f"{path}.{key}: missing")
            _check(actual[key], value, f"{path}.{key}")
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError(f"{path}: expected {len(expected)} entries, got {len(actual)}")
        for index, value in enumerate(expected):
            _check(actual[index], value, f"{path}[{index}]")
    elif actual != expected:
        raise ValueError(f"{path}: expected {expected!r}, got {actual!r}")


def validate_text_semantics(contract: dict) -> None:
    """Check a caller's declared text runtime contract (no kernel execution)."""
    _check(contract, TEXT_SEMANTICS, "text_semantics")


def validate_architecture(config: dict, tokenizer: dict, *, trust_remote_code: bool) -> None:
    """Check decoded checkpoint metadata and tokenizer loader policy."""
    _check(trust_remote_code, True, "trust_remote_code")
    _check(
        config,
        {
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "tie_word_embeddings": False,
            "text_config": OFFICIAL_FINGERPRINT,
            "vision_config": VISION_PROFILE,
        },
        "config",
    )
    _check(
        config["text_config"],
        {
            "mtp": MTP_PROFILE,
            "mtp_num_hidden_layers": 1,
            "mtp_use_dedicated_embeddings": False,
        },
        "config.text_config",
    )
    _check(tokenizer, TOKENIZER_FINGERPRINT, "tokenizer")
    vocab_size = OFFICIAL_FINGERPRINT["vocab_size"]
    for token_id in tokenizer["added_tokens_decoder"]:
        if not token_id.isascii() or not token_id.isdecimal() or int(token_id) >= vocab_size:
            raise ValueError(f"tokenizer.added_tokens_decoder: out-of-vocabulary ID {token_id!r}")


@dataclass(frozen=True)
class Qwen4Spec:
    """Provenance and ordered text layers from a verified metadata pair."""

    source: str
    revision: str
    layer_types: tuple[str, ...]

    @classmethod
    def from_metadata(
        cls,
        source: str,
        revision: str,
        config_bytes: bytes,
        tokenizer_bytes: bytes,
        *,
        trust_remote_code: bool,
    ) -> Qwen4Spec:
        """Verify the immutable source revision and exact file bytes before decoding."""
        if source not in REVISIONS:
            raise ValueError(f"unknown source: {source!r}")
        _check(revision, REVISIONS[source], f"{source}.revision")
        for name, data, digest in (
            ("config.json", config_bytes, CONFIG_SHA256),
            ("tokenizer_config.json", tokenizer_bytes, TOKENIZER_SHA256),
        ):
            _check(sha256(data).hexdigest(), digest, f"{source}/{name} SHA256")
        config = json.loads(config_bytes)
        validate_architecture(
            config, json.loads(tokenizer_bytes), trust_remote_code=trust_remote_code
        )
        return cls(source, revision, tuple(config["text_config"]["layer_types"]))
