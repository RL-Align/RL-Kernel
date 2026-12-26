# SPDX-License-Identifier: Apache-2.0
"""Offline QW4-01 checks against unmodified files from the pinned release."""

import json
from pathlib import Path

import pytest

from rl_engine.models.qwen4.spec import (
    REVISIONS,
    TEXT_SEMANTICS,
    Qwen4Spec,
    validate_architecture,
    validate_text_semantics,
)

FIXTURES = Path(__file__).parent / "fixtures"
CONFIG = (FIXTURES / "config.json").read_bytes()
TOKENIZER = (FIXTURES / "tokenizer_config.json").read_bytes()


@pytest.mark.parametrize("source", ["huggingface", "modelscope"])
def test_released_metadata(source):
    spec = Qwen4Spec.from_metadata(
        source, REVISIONS[source], CONFIG, TOKENIZER, trust_remote_code=True
    )
    assert spec.source == source
    assert spec.layer_types == (("linear_attention",) * 3 + ("full_attention",)) * 10
    assert len(spec.layer_types) == 40
    assert spec.layer_types.count("full_attention") == 10


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("architectures", ["Qwen4ForCausalLM"]),
        ("model_type", "qwen4_moe_text"),
        ("tie_word_embeddings", True),
        ("text_config.num_hidden_layers", 4),
        ("text_config.layer_types", ["linear_attention"] * 3 + ["full_attention"]),
        ("text_config.layer_types", (["full_attention"] + ["linear_attention"] * 3) * 10),
        ("text_config.full_attention_interval", 3),
        ("text_config.vocab_size", 248319),
        ("text_config.hidden_size", 1024),
        ("text_config.rms_norm_eps", 1e-5),
        ("text_config.max_position_embeddings", 32768),
        ("text_config.linear_num_key_heads", 8),
        ("text_config.linear_conv_kernel_dim", 3),
        ("text_config.mamba_ssm_dtype", "bfloat16"),
        ("text_config.head_dim", 128),
        ("text_config.rope_parameters.mrope_section", [11, 10, 11]),
        ("text_config.rope_parameters.mrope_interleaved", 1),
        ("text_config.indexer_budget", 512),
        ("text_config.indexer_kv_heads", True),
        ("text_config.hc_count", 2),
        ("text_config.hc_lowrank", 128),
        ("text_config.ple_layer_ids", [1]),
        ("text_config.ple_embed_dim", 1024),
        ("text_config.num_experts_per_tok", 4),
        ("text_config.shared_expert_intermediate_size", 256),
        ("text_config.router_aux_loss_coef", 0.0),
        ("text_config.mtp.hybrid", False),
        ("vision_config.deepstack_visual_indexes", [1]),
        ("text_config.eos_token_id", 248046),
    ],
)
def test_architecture_drift(field, value):
    config = json.loads(CONFIG)
    target = config
    *parents, key = field.split(".")
    for parent in parents:
        target = target[parent]
    target[key] = value
    with pytest.raises(ValueError, match=field):
        validate_architecture(config, json.loads(TOKENIZER), trust_remote_code=True)


def test_missing_null_field():
    config = json.loads(CONFIG)
    del config["text_config"]["pad_token_id"]
    with pytest.raises(ValueError, match="pad_token_id: missing"):
        validate_architecture(config, json.loads(TOKENIZER), trust_remote_code=True)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("tokenizer_class", "Qwen3Tokenizer"),
        ("pad_token", "<|im_end|>"),
        ("eos_token", "<|endoftext|>"),
        ("auto_map", {}),
    ],
)
def test_tokenizer_drift(key, value):
    tokenizer = json.loads(TOKENIZER)
    tokenizer[key] = value
    with pytest.raises(ValueError, match=key):
        validate_architecture(json.loads(CONFIG), tokenizer, trust_remote_code=True)


def test_missing_expected_eos_id():
    tokenizer = json.loads(TOKENIZER)
    del tokenizer["added_tokens_decoder"]["248046"]
    with pytest.raises(ValueError, match=r"added_tokens_decoder\.248046: missing"):
        validate_architecture(json.loads(CONFIG), tokenizer, trust_remote_code=True)


def test_added_token_outside_vocabulary():
    tokenizer = json.loads(TOKENIZER)
    tokenizer["added_tokens_decoder"]["248320"] = tokenizer["added_tokens_decoder"]["248044"]
    with pytest.raises(ValueError, match="out-of-vocabulary ID '248320'"):
        validate_architecture(json.loads(CONFIG), tokenizer, trust_remote_code=True)


@pytest.mark.parametrize(
    ("source", "revision", "config", "tokenizer", "trust", "error"),
    [
        ("other", REVISIONS["huggingface"], CONFIG, TOKENIZER, True, "source"),
        ("modelscope", REVISIONS["huggingface"], CONFIG, TOKENIZER, True, "revision"),
        (
            "huggingface",
            REVISIONS["huggingface"],
            CONFIG + b" ",
            TOKENIZER,
            True,
            "config.json SHA256",
        ),
        (
            "huggingface",
            REVISIONS["huggingface"],
            CONFIG,
            TOKENIZER + b" ",
            True,
            "tokenizer_config.json SHA256",
        ),
        ("huggingface", REVISIONS["huggingface"], CONFIG, TOKENIZER, False, "trust_remote_code"),
    ],
)
def test_metadata_rejected(source, revision, config, tokenizer, trust, error):
    with pytest.raises(ValueError, match=error):
        Qwen4Spec.from_metadata(source, revision, config, tokenizer, trust_remote_code=trust)


def test_text_output_contract():
    expected = {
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
    assert TEXT_SEMANTICS == expected
    validate_text_semantics(expected)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("qk_norm", False),
        ("include_current_partial_block", False),
        ("kv_cache_dtype", "bf16"),
        ("kv_scale_group_size", 32),
        ("hc_sublayers", ["attention"]),
        ("shared_expert_gate", "softmax"),
        ("lm_head_tied", True),
        ("logits_last_dim", 248319),
        ("output", "probabilities"),
    ],
)
def test_runtime_semantics_drift(field, value):
    with pytest.raises(ValueError, match=field):
        validate_text_semantics({**TEXT_SEMANTICS, field: value})
