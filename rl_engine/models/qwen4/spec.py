# SPDX-License-Identifier: Apache-2.0
"""QW4-01 text fingerprint + QW4-57/58 vision profile for Qwen4-35B-A3B."""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Mapping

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
    # Keys must match released config.json so QW4-01 validate_architecture
    # can _check fixture vision_config against this profile.
    "model_type": "qwen4_moe_vision",
    "depth": 27,
    "hidden_size": 1152,
    "out_hidden_size": 2048,
    "num_heads": 16,
    "intermediate_size": 4304,
    "in_channels": 3,
    "initializer_range": 0.02,
    "patch_size": 16,
    "temporal_patch_size": 2,
    "spatial_merge_size": 2,
    "num_position_embeddings": 2304,
    "hidden_act": "gelu_pytorch_tanh",
    "deepstack_visual_indexes": [],
}

# HF defaults omitted from released config.json (QW4-57/58 VisionSpec only).
VISION_ROPE_PARAMETERS: dict[str, Any] = {
    "rope_type": "axial",
    "rope_theta": 10000.0,
}
VISION_INTERPOLATION_MODE = "bilinear"
VISION_INTERPOLATION_ALIGN_CORNERS = True

# Compatibility aliases used by QW4-57+ imports.
HF_MODEL_ID = MODEL_ID
HF_REVISION = REVISIONS["huggingface"]
MODELSCOPE_REVISION = REVISIONS["modelscope"]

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

@dataclass(frozen=True)
class Qwen4VisionSpec:
    """Fail-closed vision-tower dimensions for Qwen4-35B-A3B."""

    depth: int
    hidden_size: int
    out_hidden_size: int
    intermediate_size: int
    num_heads: int
    in_channels: int
    patch_size: int
    temporal_patch_size: int
    spatial_merge_size: int
    num_position_embeddings: int
    hidden_act: str
    rope_theta: float
    rope_type: str
    interpolation_mode: str
    interpolation_align_corners: bool

    @property
    def head_dim(self) -> int:
        if self.hidden_size % self.num_heads != 0:
            raise ValueError(
                f"hidden_size {self.hidden_size} not divisible by num_heads {self.num_heads}"
            )
        return self.hidden_size // self.num_heads

    @property
    def num_grid_per_side(self) -> int:
        side = int(self.num_position_embeddings**0.5)
        if side * side != self.num_position_embeddings:
            raise ValueError(
                f"num_position_embeddings {self.num_position_embeddings} is not a square"
            )
        return side

    @property
    def spatial_merge_unit(self) -> int:
        return self.spatial_merge_size * self.spatial_merge_size

    @classmethod
    def from_profile(cls, profile: Mapping[str, Any] | None = None) -> Qwen4VisionSpec:
        p = dict(VISION_PROFILE if profile is None else profile)
        rope = dict(p.get("rope_parameters") or VISION_ROPE_PARAMETERS)
        return cls(
            depth=int(p["depth"]),
            hidden_size=int(p["hidden_size"]),
            out_hidden_size=int(p["out_hidden_size"]),
            intermediate_size=int(p["intermediate_size"]),
            num_heads=int(p["num_heads"]),
            in_channels=int(p.get("in_channels", 3)),
            patch_size=int(p["patch_size"]),
            temporal_patch_size=int(p["temporal_patch_size"]),
            spatial_merge_size=int(p["spatial_merge_size"]),
            num_position_embeddings=int(p["num_position_embeddings"]),
            hidden_act=str(p["hidden_act"]),
            rope_theta=float(rope["rope_theta"]),
            rope_type=str(rope["rope_type"]),
            interpolation_mode=str(
                p.get("interpolation_mode", VISION_INTERPOLATION_MODE)
            ),
            interpolation_align_corners=bool(
                p.get(
                    "interpolation_align_corners",
                    VISION_INTERPOLATION_ALIGN_CORNERS,
                )
            ),
        )

    @classmethod
    def from_config_dict(cls, config: Mapping[str, Any]) -> Qwen4VisionSpec:
        vision = config.get("vision_config", config)
        merged = dict(VISION_PROFILE)
        merged.update(dict(vision))
        if not merged.get("rope_parameters"):
            merged["rope_parameters"] = dict(VISION_ROPE_PARAMETERS)
        return cls.from_profile(merged)

    def validate_against(self, other: Mapping[str, Any], *, label: str = "config") -> None:
        expected = {
            "depth": self.depth,
            "hidden_size": self.hidden_size,
            "out_hidden_size": self.out_hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_heads": self.num_heads,
            "in_channels": self.in_channels,
            "patch_size": self.patch_size,
            "temporal_patch_size": self.temporal_patch_size,
            "spatial_merge_size": self.spatial_merge_size,
            "num_position_embeddings": self.num_position_embeddings,
            "hidden_act": self.hidden_act,
        }
        for key, want in expected.items():
            got = other.get(key)
            if got != want:
                raise ValueError(f"{label}.{key}={got!r} != pinned {want!r}")
