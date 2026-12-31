# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Frozen GLM-5.4 15-layer model specification and fixture data contracts.

RFC #1388 work item 04 (``capacity_and_fixture``). This module owns the model
identity: frozen dimensions, loop topology, indexer/MLP layer patterns, gate
aliases, and the BF16/MXFP8 tensor schema used by the fixture validation
harness under :mod:`rl_engine.validation.fixtures.glm_loop`.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from rl_engine.moe.mx_format import MX_BLOCK

SCHEMA_VERSION = "glm54-fixture.v1"

DEFAULT_LAYOUT = (7, 4, 2, 4)
SOURCE_LAYOUT = (26, 28, 2, 24)
DEFAULT_EXPERTS = 16
TINY_EXPERTS = 4
DEFAULT_SOURCE_EXPERTS = 256
MODEL_PREFIX = "model.language_model."
DEFAULT_SHARD_TARGET_BYTES = 2 * 1024**3
METADATA_SCALE_GB = 0.05

TINY_DIMS: dict[str, Any] = {
    "vocab_size": 128,
    "hidden_size": 64,
    "intermediate_size": 128,
    "moe_intermediate_size": 32,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "n_routed_experts": TINY_EXPERTS,
    "num_experts_per_tok": 2,
    "q_lora_rank": 32,
    "kv_lora_rank": 16,
    "qk_nope_head_dim": 8,
    "qk_rope_head_dim": 8,
    "v_head_dim": 8,
    "index_topk": 8,
    "index_n_heads": 2,
    "index_head_dim": 16,
    "loop_swa_window": 4,
    "mrope_section": [1, 1, 2],
}

FULL_DIMS: dict[str, Any] = {
    "vocab_size": 154880,
    "hidden_size": 6144,
    "intermediate_size": 12288,
    "moe_intermediate_size": 2048,
    "num_attention_heads": 64,
    "num_key_value_heads": 64,
    "n_routed_experts": DEFAULT_EXPERTS,
    "num_experts_per_tok": 8,
    "q_lora_rank": 2048,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 192,
    "qk_rope_head_dim": 64,
    "v_head_dim": 256,
    "index_topk": 2048,
    "index_n_heads": 32,
    "index_head_dim": 128,
    "loop_swa_window": 128,
    "mrope_section": [8, 12, 12],
}

INDEXER_TYPES_15 = [
    "full",
    "full",
    "full",
    "shared",
    "shared",
    "shared",
    "full",
    "shared",
    "shared",
    "shared",
    "full",
    "shared",
    "shared",
    "shared",
    "full",
]
MLP_LAYER_TYPES_15 = [
    "dense",
    "dense",
    "dense",
    "sparse",
    "sparse",
    "sparse",
    "sparse",
    "sparse",
    "sparse",
    "sparse",
    "sparse",
    "sparse",
    "sparse",
    "sparse",
    "sparse",
]


_LAYER_RE = re.compile(r"^(model\.language_model\.layers\.)(\d+)\.(.+)$")
_EXPERT_RE = re.compile(r"^(.*mlp\.experts\.)(\d+)(\..+)$")
_GATE_NAME_RE = re.compile(r"^model\.language_model\.loop_region_gate_1_(\d+)\.(weight|bias)$")
_GATE_MODULE_RE = re.compile(r"^model\.language_model\.loop_region_gate_1_(\d+)$")
_CONFIG_GATE_RE = re.compile(r"^model\.language_model\.loop_damp_gates\.(\d+)$")

_DTYPE_NAMES = {
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
    torch.float8_e4m3fn: "float8_e4m3fn",
    torch.uint8: "uint8",
    torch.int32: "int32",
    torch.int64: "int64",
}
_NAME_DTYPES = {v: k for k, v in _DTYPE_NAMES.items()}


class FixtureError(ValueError):
    """Raised when a fixture config, archive, remap, or tensor violates its contract."""


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def _dtype_name(dtype: torch.dtype) -> str:
    return _DTYPE_NAMES.get(dtype, str(dtype))


def _dtype_from_name(name: str) -> torch.dtype:
    if name not in _NAME_DTYPES:
        raise FixtureError(f"unsupported dtype name {name!r}")
    return _NAME_DTYPES[name]


def _numel(shape: Sequence[int]) -> int:
    out = 1
    for dim in shape:
        out *= int(dim)
    return out


def _modules_to_not_convert_from_text(tc: Mapping[str, Any]) -> list[str]:
    layers = int(tc["num_hidden_layers"])
    cycles = int(tc["loop_cycles"])
    indexer_types = list(tc["indexer_types"])
    mlp_types = list(tc["mlp_layer_types"])
    entries = [
        f"{MODEL_PREFIX}embed_tokens",
        f"{MODEL_PREFIX}norm",
        "lm_head",
    ]
    for cycle in range(cycles):
        entries.append(f"{MODEL_PREFIX}loop_damp_gates.{cycle}")
        entries.append(f"{MODEL_PREFIX}loop_damp_gates.{cycle}.bias")
    for layer in range(layers):
        p = f"{MODEL_PREFIX}layers.{layer}."
        entries.extend(
            [
                f"{p}input_layernorm",
                f"{p}post_attention_layernorm",
                f"{p}self_attn.q_a_layernorm",
                f"{p}self_attn.kv_a_layernorm",
            ]
        )
        if indexer_types[layer] == "full":
            entries.extend(
                [
                    f"{p}self_attn.indexer.weights_proj",
                    f"{p}self_attn.indexer.k_norm",
                    f"{p}self_attn.indexer.k_norm.bias",
                ]
            )
        if mlp_types[layer] == "sparse":
            entries.extend(
                [
                    f"{p}mlp.gate",
                    f"{p}mlp.gate.e_score_correction_bias",
                ]
            )
    return entries


def fixture_config(
    *,
    layout: tuple[int, int, int, int] = DEFAULT_LAYOUT,
    experts: int | None = None,
    format: str = "bf16",
    tiny: bool = False,
) -> dict[str, Any]:
    """Build the frozen 15-layer fixture config (BF16 or MXFP8 variant)."""
    layout_values = tuple(int(v) for v in layout)
    if len(layout_values) != 4:
        raise FixtureError(f"layout must be (prelude, loop, cycles, coda), got {layout_values}")
    layout_tuple: tuple[int, int, int, int] = (
        layout_values[0],
        layout_values[1],
        layout_values[2],
        layout_values[3],
    )
    if layout_tuple != DEFAULT_LAYOUT:
        raise FixtureError(
            f"row 04 supports only the frozen 15-layer layout {DEFAULT_LAYOUT}, got {layout_tuple}"
        )
    if format not in ("bf16", "mxfp8"):
        raise FixtureError(f"unsupported fixture format {format!r}")
    if tiny:
        if experts is not None and int(experts) != TINY_EXPERTS:
            raise FixtureError(f"tiny fixture requires n_routed_experts={TINY_EXPERTS}")
        dims = dict(TINY_DIMS)
        dims["mrope_section"] = list(dims["mrope_section"])
    else:
        if experts is None:
            experts = DEFAULT_EXPERTS
        if int(experts) != DEFAULT_EXPERTS:
            raise FixtureError(f"15-layer fixture requires n_routed_experts={DEFAULT_EXPERTS}")
        dims = dict(FULL_DIMS)
        dims["mrope_section"] = list(dims["mrope_section"])
    prelude, loop_layers, cycles, coda = layout_tuple
    num_layers = prelude + loop_layers + coda
    if num_layers != len(INDEXER_TYPES_15):
        raise FixtureError("layout does not produce the frozen 15 physical layers")
    if cycles != 2:
        raise FixtureError("frozen fixture requires exactly two loop cycles")

    tc: dict[str, Any] = {
        "model_type": "glm_loop_text",
        "vocab_size": dims["vocab_size"],
        "hidden_size": dims["hidden_size"],
        "intermediate_size": dims["intermediate_size"],
        "moe_intermediate_size": dims["moe_intermediate_size"],
        "num_hidden_layers": num_layers,
        "num_attention_heads": dims["num_attention_heads"],
        "num_key_value_heads": dims["num_key_value_heads"],
        "n_routed_experts": dims["n_routed_experts"],
        "num_experts_per_tok": dims["num_experts_per_tok"],
        "n_shared_experts": 1,
        "routed_scaling_factor": 2.5,
        "scoring_func": "sigmoid",
        "topk_method": "noaux_tc",
        "first_k_dense_replace": 3,
        "q_lora_rank": dims["q_lora_rank"],
        "kv_lora_rank": dims["kv_lora_rank"],
        "qk_nope_head_dim": dims["qk_nope_head_dim"],
        "qk_rope_head_dim": dims["qk_rope_head_dim"],
        "v_head_dim": dims["v_head_dim"],
        "rms_norm_eps": 1e-05,
        "rope_parameters": {
            "mrope_section": dims["mrope_section"],
            "partial_rotary_factor": 1.0,
            "rope_theta": 8000000,
            "rope_type": "default",
        },
        "max_position_embeddings": 1048576,
        "index_topk": dims["index_topk"],
        "index_n_heads": dims["index_n_heads"],
        "index_head_dim": dims["index_head_dim"],
        "indexer_rope_interleave": True,
        "loop_prelude_layers": prelude,
        "loop_layers": loop_layers,
        "loop_cycles": cycles,
        "loop_coda_layers": coda,
        "loop_swa_window": dims["loop_swa_window"],
        "indexer_types": list(INDEXER_TYPES_15),
        "mlp_layer_types": list(MLP_LAYER_TYPES_15),
        "num_nextn_predict_layers": 0,
    }
    config: dict[str, Any] = {
        "architectures": ["GlmLoopForConditionalGeneration"],
        "model_type": "glm_loop",
        "text_config": tc,
        "tie_word_embeddings": False,
    }
    if format == "mxfp8":
        config["quantization_config"] = {
            "quant_method": "mxfp8",
            "fmt": "e4m3",
            "scale_fmt": "ue8m0",
            "weight_block_size": [1, 32],
            "activation_scheme": "dynamic",
            "modules_to_not_convert": _modules_to_not_convert_from_text(tc),
        }
    return config


def is_tiny_config(config: Mapping[str, Any]) -> bool:
    tc = text_config(config)
    try:
        return (
            int(tc["hidden_size"]) == TINY_DIMS["hidden_size"]
            and int(tc["vocab_size"]) == TINY_DIMS["vocab_size"]
            and int(tc["n_routed_experts"]) == TINY_EXPERTS
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise FixtureError(f"fixture config has invalid size fields: {exc}") from exc


def config_format(config: Mapping[str, Any]) -> str:
    return "mxfp8" if "quantization_config" in config else "bf16"


def fixture_id(config: Mapping[str, Any]) -> str:
    tc = text_config(config)
    try:
        experts = int(tc["n_routed_experts"])
    except (KeyError, TypeError, ValueError) as exc:
        raise FixtureError(f"fixture config has invalid size fields: {exc}") from exc
    suffix = "-tiny" if is_tiny_config(config) else ""
    return f"glm54-15layer-e{experts}{suffix}"


def _dict_diffs(expected: Any, actual: Any, path: str = "") -> list[str]:
    diffs: list[str] = []
    if isinstance(expected, Mapping) and isinstance(actual, Mapping):
        for key in sorted(set(expected) | set(actual)):
            sub = f"{path}.{key}" if path else str(key)
            if key not in expected:
                diffs.append(f"unexpected key {sub}")
            elif key not in actual:
                diffs.append(f"missing key {sub}")
            else:
                diffs.extend(_dict_diffs(expected[key], actual[key], sub))
    elif expected != actual:
        diffs.append(f"{path or '<root>'}: expected {expected!r}, got {actual!r}")
    return diffs


def validate_fixture_config(config: Mapping[str, Any], *, format: str | None = None) -> str:
    """Validate that ``config`` exactly matches the frozen fixture definition.

    Returns the inferred/validated format.
    """
    if not isinstance(config, Mapping):
        raise FixtureError("fixture config must be a mapping")
    tc = config.get("text_config")
    if not isinstance(tc, Mapping):
        raise FixtureError("fixture config requires a text_config mapping")
    inferred = config_format(config)
    if format is None:
        format = inferred
    elif format != inferred:
        raise FixtureError(
            f"config does not match requested format {format!r}: "
            f"{'has' if inferred == 'mxfp8' else 'lacks'} quantization_config"
        )
    if format not in ("bf16", "mxfp8"):
        raise FixtureError(f"unsupported fixture format {format!r}")
    try:
        layout = (
            int(tc["loop_prelude_layers"]),
            int(tc["loop_layers"]),
            int(tc["loop_cycles"]),
            int(tc["loop_coda_layers"]),
        )
        experts = int(tc["n_routed_experts"])
    except (KeyError, TypeError, ValueError) as exc:
        raise FixtureError(f"fixture config missing/invalid loop fields: {exc}") from exc
    try:
        tiny = (
            int(tc.get("hidden_size", -1)) == TINY_DIMS["hidden_size"]
            and int(tc.get("vocab_size", -1)) == TINY_DIMS["vocab_size"]
            and experts == TINY_EXPERTS
        )
    except (TypeError, ValueError) as exc:
        raise FixtureError(f"fixture config has invalid size fields: {exc}") from exc
    try:
        expected = fixture_config(layout=layout, experts=experts, format=format, tiny=tiny)
    except FixtureError:
        raise
    if canonical_json(config) != canonical_json(expected):
        diffs = _dict_diffs(expected, config)
        detail = "; ".join(diffs[:5]) if diffs else "canonical config mismatch"
        raise FixtureError(f"fixture config does not match the frozen definition: {detail}")
    return format


def text_config(config: Mapping[str, Any]) -> Mapping[str, Any]:
    tc = config.get("text_config")
    if not isinstance(tc, Mapping):
        raise FixtureError("fixture config requires a text_config mapping")
    return tc


def num_layers(config: Mapping[str, Any]) -> int:
    tc = text_config(config)
    return int(tc["num_hidden_layers"])


def num_slots(config: Mapping[str, Any]) -> int:
    tc = text_config(config)
    return (
        int(tc["loop_prelude_layers"])
        + int(tc["loop_layers"]) * int(tc["loop_cycles"])
        + int(tc["loop_coda_layers"])
    )


def config_gate_module(cycle: int) -> str:
    return f"{MODEL_PREFIX}loop_damp_gates.{cycle}"


def shard_gate_module(cycle: int) -> str:
    return f"{MODEL_PREFIX}loop_region_gate_1_{cycle}"


def expected_gate_name_map(config: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    cycles = int(text_config(config)["loop_cycles"])
    config_to_shard = {config_gate_module(c): shard_gate_module(c) for c in range(cycles)}
    shard_to_config = {v: k for k, v in config_to_shard.items()}
    return {"config_to_shard": config_to_shard, "shard_to_config": shard_to_config}


def resolve_gate_alias(name: str) -> str:
    """Resolve a config-level loop gate module/tensor name to its shard name."""
    if name.startswith(f"{MODEL_PREFIX}loop_damp_gates."):
        suffix = name[len(f"{MODEL_PREFIX}loop_damp_gates.") :]
        if suffix and suffix[0].isdigit():
            cycle_digits = ""
            rest = ""
            for idx, ch in enumerate(suffix):
                if ch.isdigit():
                    cycle_digits += ch
                else:
                    rest = suffix[idx:]
                    break
            if cycle_digits:
                return f"{MODEL_PREFIX}loop_region_gate_1_{cycle_digits}{rest}"
    return name


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    group: str
    is_qweight: bool
    quantized: bool
    scale_name: str | None = None
    is_scale: bool = False
    params: int = 0

    @property
    def dtype_name(self) -> str:
        return _dtype_name(self.dtype)


def _qweight_name(name: str) -> str:
    if not name.endswith(".weight"):
        raise FixtureError(f"q-weight name must end with .weight: {name}")
    return name


def tensor_schema(config: Mapping[str, Any], format: str) -> dict[str, TensorSpec]:
    """Return ``{entry_name: TensorSpec}`` for ``config`` and ``format``.

    Entries include ``weight_scale_inv`` companions for MXFP8. Counts for the
    15-layer fixture are 817 logical tensors (708 q-weights + 109 unquantized)
    in BF16, and 1,525 entries (817 + 708 scales) in MXFP8.
    """
    validate_fixture_config(config, format=format)
    if format not in ("bf16", "mxfp8"):
        raise FixtureError(f"unsupported fixture format {format!r}")
    tc = text_config(config)
    h = int(tc["hidden_size"])
    vocab = int(tc["vocab_size"])
    inter = int(tc["intermediate_size"])
    moe_inter = int(tc["moe_intermediate_size"])
    q_lora = int(tc["q_lora_rank"])
    kv_lora = int(tc["kv_lora_rank"])
    heads = int(tc["num_attention_heads"])
    qk_nope = int(tc["qk_nope_head_dim"])
    qk_rope = int(tc["qk_rope_head_dim"])
    v_dim = int(tc["v_head_dim"])
    n_experts = int(tc["n_routed_experts"])
    idx_heads = int(tc["index_n_heads"])
    idx_dim = int(tc["index_head_dim"])
    layers = int(tc["num_hidden_layers"])
    cycles = int(tc["loop_cycles"])
    indexer_types = list(tc["indexer_types"])
    mlp_types = list(tc["mlp_layer_types"])

    schema: dict[str, TensorSpec] = {}

    def add(
        name: str,
        shape: tuple[int, ...],
        group: str,
        *,
        is_qweight: bool = False,
    ) -> None:
        if name in schema:
            raise FixtureError(f"duplicate tensor name in schema: {name}")
        if is_qweight:
            _qweight_name(name)
            weight_dtype = torch.float8_e4m3fn if format == "mxfp8" else torch.bfloat16
            quantized = format == "mxfp8"
            scale_name = f"{name}_scale_inv" if format == "mxfp8" else None
            schema[name] = TensorSpec(
                name=name,
                shape=tuple(shape),
                dtype=weight_dtype,
                group=group,
                is_qweight=True,
                quantized=quantized,
                scale_name=scale_name,
                params=_numel(shape),
            )
            if scale_name is not None:
                n_out, k_in = shape[0], shape[-1]
                scale_shape = (n_out, math.ceil(k_in / MX_BLOCK))
                schema[scale_name] = TensorSpec(
                    name=scale_name,
                    shape=scale_shape,
                    dtype=torch.uint8,
                    group="scale",
                    is_qweight=False,
                    quantized=False,
                    scale_name=None,
                    is_scale=True,
                    params=0,
                )
        else:
            schema[name] = TensorSpec(
                name=name,
                shape=tuple(shape),
                dtype=torch.bfloat16,
                group=group,
                is_qweight=False,
                quantized=False,
                scale_name=None,
                params=_numel(shape),
            )

    for layer in range(layers):
        p = f"{MODEL_PREFIX}layers.{layer}."
        # norms (4 per layer)
        add(f"{p}input_layernorm.weight", (h,), "norms")
        add(f"{p}post_attention_layernorm.weight", (h,), "norms")
        add(f"{p}self_attn.q_a_layernorm.weight", (q_lora,), "norms")
        add(f"{p}self_attn.kv_a_layernorm.weight", (kv_lora,), "norms")
        # attention projections (5 q-weights per layer)
        add(f"{p}self_attn.q_a_proj.weight", (q_lora, h), "attention", is_qweight=True)
        add(
            f"{p}self_attn.q_b_proj.weight",
            (heads * (qk_nope + qk_rope), q_lora),
            "attention",
            is_qweight=True,
        )
        add(
            f"{p}self_attn.kv_a_proj_with_mqa.weight",
            (kv_lora + qk_rope, h),
            "attention",
            is_qweight=True,
        )
        add(
            f"{p}self_attn.kv_b_proj.weight",
            (heads * (qk_nope + v_dim), kv_lora),
            "attention",
            is_qweight=True,
        )
        add(
            f"{p}self_attn.o_proj.weight",
            (h, heads * v_dim),
            "attention",
            is_qweight=True,
        )
        # MLP / MoE
        if mlp_types[layer] == "dense":
            add(f"{p}mlp.gate_proj.weight", (inter, h), "dense_mlp", is_qweight=True)
            add(f"{p}mlp.up_proj.weight", (inter, h), "dense_mlp", is_qweight=True)
            add(f"{p}mlp.down_proj.weight", (h, inter), "dense_mlp", is_qweight=True)
        elif mlp_types[layer] == "sparse":
            add(f"{p}mlp.gate.weight", (n_experts, h), "router")
            add(f"{p}mlp.gate.e_score_correction_bias", (n_experts,), "router")
            add(
                f"{p}mlp.shared_experts.gate_proj.weight",
                (moe_inter, h),
                "shared_experts",
                is_qweight=True,
            )
            add(
                f"{p}mlp.shared_experts.up_proj.weight",
                (moe_inter, h),
                "shared_experts",
                is_qweight=True,
            )
            add(
                f"{p}mlp.shared_experts.down_proj.weight",
                (h, moe_inter),
                "shared_experts",
                is_qweight=True,
            )
            for expert in range(n_experts):
                ep = f"{p}mlp.experts.{expert}."
                add(
                    f"{ep}gate_proj.weight",
                    (moe_inter, h),
                    "routed_experts",
                    is_qweight=True,
                )
                add(
                    f"{ep}up_proj.weight",
                    (moe_inter, h),
                    "routed_experts",
                    is_qweight=True,
                )
                add(
                    f"{ep}down_proj.weight",
                    (h, moe_inter),
                    "routed_experts",
                    is_qweight=True,
                )
        else:
            raise FixtureError(f"unknown mlp layer type {mlp_types[layer]!r}")
        # DSA indexer for full layers: 2 q-weights + 3 unquantized tensors.
        if indexer_types[layer] == "full":
            ip = f"{p}self_attn.indexer."
            add(f"{ip}wq_b.weight", (idx_heads * idx_dim, q_lora), "indexer", is_qweight=True)
            add(f"{ip}wk.weight", (idx_dim, h), "indexer", is_qweight=True)
            add(f"{ip}weights_proj.weight", (idx_heads, h), "indexer")
            add(f"{ip}k_norm.weight", (idx_dim,), "indexer")
            add(f"{ip}k_norm.bias", (idx_dim,), "indexer")
        elif indexer_types[layer] != "shared":
            raise FixtureError(f"unknown indexer type {indexer_types[layer]!r}")
    # global tensors
    add(f"{MODEL_PREFIX}embed_tokens.weight", (vocab, h), "global")
    add(f"{MODEL_PREFIX}norm.weight", (h,), "global")
    add("lm_head.weight", (vocab, h), "global")
    # loop damp gates (2 cycles x weight/bias)
    for cycle in range(cycles):
        gp = f"{MODEL_PREFIX}loop_region_gate_1_{cycle}."
        add(f"{gp}weight", (1, h), "loop_gates")
        add(f"{gp}bias", (1,), "loop_gates")
    return schema


@dataclass(frozen=True)
class SchemaStats:
    logical_tensors: int
    q_weight_tensors: int
    unquantized_tensors: int
    scale_tensors: int
    entry_count: int
    params: int
    qweight_params: int
    unquantized_params: int
    payload_bytes: int
    e4m3_bytes: int
    scale_bytes: int
    unquantized_bytes: int
    group_counts: dict[str, int]
    group_params: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "tensor_counts": {
                "logical": self.logical_tensors,
                "q_weight": self.q_weight_tensors,
                "unquantized": self.unquantized_tensors,
                "scale": self.scale_tensors,
                "entries": self.entry_count,
            },
            "params": self.params,
            "qweight_params": self.qweight_params,
            "unquantized_params": self.unquantized_params,
            "payload_bytes": self.payload_bytes,
            "e4m3_bytes": self.e4m3_bytes,
            "scale_bytes": self.scale_bytes,
            "unquantized_bytes": self.unquantized_bytes,
            "group_counts": dict(self.group_counts),
            "group_params": dict(self.group_params),
        }


def _dtype_itemsize(dtype: torch.dtype) -> int:
    if dtype in (torch.bfloat16,):
        return 2
    if dtype in (torch.float8_e4m3fn, torch.uint8):
        return 1
    if dtype == torch.float32:
        return 4
    raise FixtureError(f"unsupported fixture dtype {dtype}")


def schema_stats(config: Mapping[str, Any], format: str) -> SchemaStats:
    schema = tensor_schema(config, format)
    logical = q_count = unq_count = scale_count = 0
    params = q_params = unq_params = 0
    payload = e4m3_bytes = scale_bytes = unq_bytes = 0
    group_counts: dict[str, int] = {}
    group_params: dict[str, int] = {}
    for spec in schema.values():
        nbytes = _numel(spec.shape) * _dtype_itemsize(spec.dtype)
        payload += nbytes
        if spec.is_scale:
            scale_count += 1
            scale_bytes += nbytes
            continue
        logical += 1
        group_counts[spec.group] = group_counts.get(spec.group, 0) + 1
        group_params[spec.group] = group_params.get(spec.group, 0) + spec.params
        params += spec.params
        if spec.is_qweight:
            q_count += 1
            q_params += spec.params
            if format == "mxfp8":
                e4m3_bytes += nbytes
        else:
            unq_count += 1
            unq_params += spec.params
            unq_bytes += nbytes
    return SchemaStats(
        logical_tensors=logical,
        q_weight_tensors=q_count,
        unquantized_tensors=unq_count,
        scale_tensors=scale_count,
        entry_count=len(schema),
        params=params,
        qweight_params=q_params,
        unquantized_params=unq_params,
        payload_bytes=payload,
        e4m3_bytes=e4m3_bytes if format == "mxfp8" else 0,
        scale_bytes=scale_bytes,
        unquantized_bytes=unq_bytes,
        group_counts=group_counts,
        group_params=group_params,
    )


def schema_sha256(config: Mapping[str, Any], format: str) -> str:
    schema = tensor_schema(config, format)
    rows = [
        {
            "name": spec.name,
            "shape": list(spec.shape),
            "dtype": spec.dtype_name,
            "group": spec.group,
            "is_qweight": spec.is_qweight,
            "quantized": spec.quantized,
            "scale_name": spec.scale_name,
            "is_scale": spec.is_scale,
            "params": spec.params,
        }
        for spec in (schema[name] for name in sorted(schema))
    ]
    return canonical_sha256(rows)


def expand_modules_to_not_convert(config: Mapping[str, Any], *, format: str = "mxfp8") -> set[str]:
    """Expand ``modules_to_not_convert`` to the exact unquantized tensor set."""
    if format != "mxfp8":
        raise FixtureError("modules_to_not_convert expansion is defined for mxfp8 only")
    quantization_config = config.get("quantization_config", {})
    if not isinstance(quantization_config, Mapping):
        raise FixtureError("quantization_config must be a mapping")
    modules = quantization_config.get("modules_to_not_convert", [])
    if not isinstance(modules, Sequence) or isinstance(modules, (str, bytes)):
        raise FixtureError("modules_to_not_convert must be a sequence")
    entries = list(modules)
    schema = tensor_schema(config, format)
    unquantized = {
        spec.name for spec in schema.values() if not spec.is_scale and not spec.is_qweight
    }
    all_weight_names = {spec.name for spec in schema.values() if not spec.is_scale}
    resolved_entries: list[str] = []
    expanded: set[str] = set()
    for entry in entries:
        if not isinstance(entry, str) or not entry:
            raise FixtureError(f"invalid modules_to_not_convert entry {entry!r}")
        resolved = resolve_gate_alias(entry)
        if resolved not in all_weight_names and resolved not in unquantized:
            # Allow module prefixes that match exactly one or more weight/bias names.
            candidates = {
                name
                for name in all_weight_names
                if name == resolved or name == f"{resolved}.weight" or name == f"{resolved}.bias"
            }
            if not candidates:
                raise FixtureError(
                    f"modules_to_not_convert entry matches no fixture tensor: {entry!r}"
                )
        matched = {
            name
            for name in all_weight_names
            if name == resolved or name == f"{resolved}.weight" or name == f"{resolved}.bias"
        }
        if not matched:
            raise FixtureError(f"modules_to_not_convert entry matches no tensor: {entry!r}")
        resolved_entries.append(resolved)
        expanded.update(matched)
    missing = sorted(unquantized - expanded)
    extra = sorted(expanded - unquantized)
    if missing or extra:
        raise FixtureError(
            "modules_to_not_convert expansion does not equal unquantized tensors: "
            f"missing={missing[:5]} extra={extra[:5]}"
        )
    if len(entries) != len(set(entries)):
        raise FixtureError("modules_to_not_convert contains duplicate entries")
    expected_count = 109
    if len(unquantized) != expected_count:
        raise FixtureError(
            f"frozen fixture must have {expected_count} unquantized tensors, got {len(unquantized)}"
        )
    return expanded
