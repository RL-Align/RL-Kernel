# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Explicit reversible Hy4.1-flash checkpoint mapping for Megatron-Lite (RFC #1408 row 23).

Maps between:
1. Official HF / ModelScope release names (``model.layers.N.self_attn.linear_gate.weight``,
   ``model.layers.N.mlp.routed_expert_{down,up}_proj.weight``, packed
   ``model.layers.N.mlp.experts.{gate_up_proj,down_proj}``, ``hc_attn_layer.hc_pre.hc_*``,
   ``post_proj_norm``, ``post_fc2_norm``, ``combine_output_norm``, ``engram_layer.*``),
2. Transformers PR #50903 alias names (``self_attn.gate_proj``, ``pre_expert_proj``,
   ``post_expert_proj``, ``attn_hc.{fn,base,scale}``, ``post_self_attn_layernorm``,
   ``post_mlp_layernorm``, ``post_experts_norm``, ``self_attn.sinks``,
   ``self_attn.indexer.*``), and
3. Native mLite :class:`Hy41FlashModel` ``state_dict`` keys.

Fail-closed invariants:
- Rejects DeepSeek-V4 checkpoint keys (never silently maps DS keys into Hy).
- Rejects unknown text keys, missing required slices, duplicate keys/slices, and
  shape/dtype mismatches.
- Explicitly logs skipped vision-tower (``vit``/``visual``/``vision_tower``/``merger``)
  and draft-head (``dfly_layers``/``mtp_layers``) keys with structured reasons.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from rl_engine.integrations.hy41_flash.mlite_config import Hy41FlashConfig, Hy41ModelProtocolError

logger = logging.getLogger(__name__)

CONTRACT = "hy41-i1-mlite-checkpoint-v1"

_SKIP_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"^(model\.)?(vit|visual|vision_tower|merger)(\.|$)"),
        "vision_tower_excluded_from_text_decoder",
    ),
    (
        re.compile(r"^(model\.)?(dfly_layers|mtp_layers)(\.|$)"),
        "dfly21_drafter_excluded_from_text_decoder",
    ),
)

_DSV4_FORBIDDEN_RE = re.compile(
    r"^(embed\.weight|head\.weight|hc_head_(fn|base|scale)|"
    r"layers\.\d+\.(attn_norm|ffn_norm|attn\.|ffn\.|hc_attn_|hc_ffn_))"
)

# Per-layer suffix remapping from Transformers #50903 names -> canonical release names.
_TF50903_LAYER_RENAMES: tuple[tuple[str, str], ...] = (
    ("self_attn.gate_proj.", "self_attn.linear_gate."),
    ("self_attn.sinks", "self_attn.learnable_sink_param"),
    ("self_attn.indexer.wq_b.", "self_attn.compressed_indexer.query_projection."),
    (
        "self_attn.indexer.selector.weights_proj.",
        "self_attn.compressed_indexer.head_weight_projection.",
    ),
    ("self_attn.indexer.weights_proj.", "self_attn.compressed_indexer.head_weight_projection."),
    ("self_attn.indexer.wk.", "self_attn.compressed_indexer.token_key_projection."),
    (
        "self_attn.indexer.key_compressor.value_proj.",
        "self_attn.compressed_indexer.key_value_projection.",
    ),
    (
        "self_attn.indexer.key_compressor.gate_proj.",
        "self_attn.compressed_indexer.key_gate_projection.",
    ),
    (
        "self_attn.indexer.key_compressor.norm.",
        "self_attn.compressed_indexer.key_norm.",
    ),
    (
        "self_attn.indexer.key_compressor.position_bias",
        "self_attn.compressed_indexer.intra_group_ape",
    ),
    (
        "self_attn.indexer.compressor.value_proj.",
        "self_attn.compressed_indexer.key_value_projection.",
    ),
    (
        "self_attn.indexer.compressor.gate_proj.",
        "self_attn.compressed_indexer.key_gate_projection.",
    ),
    ("self_attn.indexer.k_norm.", "self_attn.compressed_indexer.token_key_norm."),
    ("self_attn.indexer.compressor.norm.", "self_attn.compressed_indexer.key_norm."),
    (
        "self_attn.indexer.compressor.position_bias",
        "self_attn.compressed_indexer.intra_group_ape",
    ),
    ("post_self_attn_layernorm.", "self_attn.post_proj_norm."),
    ("post_mlp_layernorm.", "mlp.post_fc2_norm."),
    ("mlp.pre_expert_proj.", "mlp.routed_expert_down_proj."),
    ("mlp.post_expert_proj.", "mlp.routed_expert_up_proj."),
    ("mlp.post_experts_norm.", "mlp.combine_output_norm."),
    ("mlp.router.gate.", "mlp.gate."),
    ("ple_layer.", "engram_layer."),
    ("hc_attn_layer.hc_fn", "hc_attn_layer.hc_pre.hc_fn"),
    ("hc_attn_layer.hc_base", "hc_attn_layer.hc_pre.hc_base"),
    ("hc_attn_layer.hc_scale", "hc_attn_layer.hc_pre.hc_scale"),
    ("hc_mlp_layer.hc_fn", "hc_mlp_layer.hc_pre.hc_fn"),
    ("hc_mlp_layer.hc_base", "hc_mlp_layer.hc_pre.hc_base"),
    ("hc_mlp_layer.hc_scale", "hc_mlp_layer.hc_pre.hc_scale"),
    ("attn_hc.fn", "hc_attn_layer.hc_pre.hc_fn"),
    ("attn_hc.base", "hc_attn_layer.hc_pre.hc_base"),
    ("attn_hc.scale", "hc_attn_layer.hc_pre.hc_scale"),
    ("ffn_hc.fn", "hc_mlp_layer.hc_pre.hc_fn"),
    ("ffn_hc.base", "hc_mlp_layer.hc_pre.hc_base"),
    ("ffn_hc.scale", "hc_mlp_layer.hc_pre.hc_scale"),
)

_HC_HEAD_LEAF_RENAMES: dict[str, str] = {
    "hc_fn": "hc_head_fn",
    "hc_base": "hc_head_base",
    "hc_scale": "hc_head_scale",
    "fn": "hc_head_fn",
    "base": "hc_head_base",
    "scale": "hc_head_scale",
}

_UNPACKED_EXPERT_RE = re.compile(
    r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$"
)
_LAYER_PREFIX_RE = re.compile(r"^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.(.+)$")

# Release suffixes that MUST stay FP32 on export for numerical parity.
_FP32_SUFFIXES: tuple[str, ...] = (
    ".hc_head_fn",
    ".hc_head_base",
    ".hc_head_scale",
    ".hc_pre.hc_fn",
    ".hc_pre.hc_base",
    ".hc_pre.hc_scale",
    ".learnable_sink_param",
    ".mlp.gate.weight",
    ".mlp.gate.e_score_correction_bias",
    ".compressed_indexer.key_value_projection.weight",
    ".compressed_indexer.key_gate_projection.weight",
    ".compressed_indexer.key_norm.weight",
    ".compressed_indexer.intra_group_ape",
)


@dataclass
class CheckpointLoadReport:
    """Structured audit record for one Hy4.1-flash checkpoint load/map operation."""

    loaded_keys: list[str] = field(default_factory=list)
    skipped_keys: dict[str, str] = field(default_factory=dict)
    remapped_aliases: dict[str, str] = field(default_factory=dict)
    packed_expert_groups: list[str] = field(default_factory=list)
    transposed_keys: list[str] = field(default_factory=list)


def EXPERT_CLASSIFIER(name: str) -> bool:
    """Return True for routed-expert parameters (excluding shared experts)."""
    return ".experts." in name and ".shared_experts." not in name


def PLACEMENT_FN(param_name: str) -> list[Any]:
    """DTensor sharding placement hook for Megatron-Lite checkpointing (TP=1 native)."""
    from torch.distributed.tensor import Replicate, Shard

    if EXPERT_CLASSIFIER(param_name):
        return [Replicate(), Replicate(), Shard(0), Replicate()]
    return [Replicate(), Replicate(), Replicate(), Replicate()]


def classify_skip_reason(key: str) -> str | None:
    """Return explicit skip reason for non-text release keys, or ``None`` if text."""
    for pat, reason in _SKIP_PATTERNS:
        if pat.match(key):
            return reason
    return None


def canonicalize_release_key(raw_key: str) -> str:
    """Normalize a release or Transformers #50903 checkpoint key to canonical release name.

    Refuses DeepSeek-V4 checkpoint keys fail-closed.
    """
    if _DSV4_FORBIDDEN_RE.match(raw_key):
        raise Hy41ModelProtocolError(
            f"DeepSeek-V4 checkpoint key {raw_key!r} is forbidden in Hy4.1-flash protocol"
        )
    # Strip optional VL wrapper `model.language_model.(model.)?` / `language_model.(model.)?`
    key = raw_key
    for prefix in (
        "model.language_model.model.",
        "language_model.model.",
        "model.language_model.",
        "language_model.",
    ):
        if key.startswith(prefix):
            rest = key.removeprefix(prefix)
            key = rest if rest == "lm_head.weight" else f"model.{rest}"
            break

    # Top-level exact aliases
    if key in ("embed_tokens.weight", "model.embed_tokens.weight"):
        return "model.embed_tokens.weight"
    if key in ("norm.weight", "model.norm.weight"):
        return "model.norm.weight"
    if key in ("lm_head.weight", "model.lm_head.weight"):
        return "lm_head.weight"
    if key.startswith("hc_head."):
        key = "model." + key
    if key.startswith("model.hc_head."):
        hc_leaf = key.removeprefix("model.hc_head.")
        return "model.hc_head." + _HC_HEAD_LEAF_RENAMES.get(hc_leaf, hc_leaf)

    m = _LAYER_PREFIX_RE.match(key)
    if m is None:
        return key
    layer_idx_str, suffix = m.group(1), m.group(2)
    # vLLM 0b62ea77 also accepts 1-based `model.layers.{id}.engram.{leaf}` -> 0-based engram_layer.
    if suffix.startswith("engram."):
        lid_1based = int(layer_idx_str)
        if lid_1based < 1:
            raise Hy41ModelProtocolError(
                f"1-based engram key {raw_key!r} has invalid layer index {lid_1based}"
            )
        return f"model.layers.{lid_1based - 1}.engram_layer.{suffix.removeprefix('engram.')}"
    for src, dst in _TF50903_LAYER_RENAMES:
        if suffix == src or suffix.startswith(src):
            suffix = dst + suffix[len(src) :]
            break
    return f"model.layers.{layer_idx_str}.{suffix}"


def _read_safetensors_dir(path: str | Path) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    root = Path(path)
    index_path = root / "model.safetensors.index.json"
    single_path = root / "model.safetensors"
    tensors: dict[str, torch.Tensor] = {}

    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        by_shard: dict[str, list[str]] = {}
        for key, shard in weight_map.items():
            by_shard.setdefault(shard, []).append(key)
        for shard, keys in sorted(by_shard.items()):
            shard_file = root / shard
            if not shard_file.is_file():
                raise Hy41ModelProtocolError(f"Missing checkpoint shard file: {shard_file}")
            with safe_open(str(shard_file), framework="pt", device="cpu") as f:
                for key in keys:
                    if key in tensors:
                        raise Hy41ModelProtocolError(
                            f"Duplicate checkpoint key across shards: {key!r}"
                        )
                    tensors[key] = f.get_tensor(key)
        return tensors

    if single_path.is_file():
        with safe_open(str(single_path), framework="pt", device="cpu") as f:
            for key in f.keys():
                tensors[key] = f.get_tensor(key)
        return tensors

    raise FileNotFoundError(f"No model.safetensors or model.safetensors.index.json found in {root}")


def map_checkpoint_to_native(
    raw_tensors: Mapping[str, torch.Tensor],
    expected_state_dict: Mapping[str, torch.Tensor],
    config: Hy41FlashConfig,
    *,
    allow_transposed_experts: bool = False,
) -> tuple[dict[str, torch.Tensor], CheckpointLoadReport]:
    """Map HF release or Transformers #50903 tensors into exact native model keys.

    Supports both packed experts (``experts.gate_up_proj`` / ``experts.down_proj``)
    and unpacked per-expert tensors (``experts.E.{gate_proj,up_proj,down_proj}.weight``),
    verifying complete coverage with zero missing, duplicate, or unknown text keys.
    """
    report = CheckpointLoadReport()
    mapped: dict[str, torch.Tensor] = {}
    unpacked_experts: dict[tuple[int, str], dict[int, torch.Tensor]] = {}
    deferred_gate_up_proj: dict[int, tuple[str, torch.Tensor]] = {}
    deferred_down_proj: dict[int, tuple[str, torch.Tensor]] = {}

    for raw_key, tensor in raw_tensors.items():
        skip_reason = classify_skip_reason(raw_key)
        if skip_reason is not None:
            report.skipped_keys[raw_key] = skip_reason
            logger.info("Skipping non-text Hy4.1-flash key %s (%s)", raw_key, skip_reason)
            continue

        canon = canonicalize_release_key(raw_key)
        if canon != raw_key:
            report.remapped_aliases[raw_key] = canon

        # Handle unpacked per-expert weights -> pack into native [E, 2*I, L] / [E, L, I]
        um = _UNPACKED_EXPERT_RE.match(canon)
        if um is not None:
            layer_idx, exp_idx, leaf = int(um.group(1)), int(um.group(2)), um.group(3)
            if exp_idx < 0 or exp_idx >= config.n_routed_experts:
                raise Hy41ModelProtocolError(
                    f"Expert index {exp_idx} out of range [0, {config.n_routed_experts}) "
                    f"in key {raw_key!r}"
                )
            bucket = unpacked_experts.setdefault((layer_idx, leaf), {})
            if exp_idx in bucket:
                raise Hy41ModelProtocolError(
                    f"Duplicate expert slice ({layer_idx}, {exp_idx}, {leaf}) from {raw_key!r}"
                )
            bucket[exp_idx] = tensor
            continue

        if (
            canon in mapped
            or any(k == canon for k, _ in deferred_gate_up_proj.values())
            or any(k == canon for k, _ in deferred_down_proj.values())
        ):
            raise Hy41ModelProtocolError(
                f"Duplicate canonical checkpoint key {canon!r} (from {raw_key!r})"
            )
        if canon not in expected_state_dict:
            raise Hy41ModelProtocolError(
                f"Unknown Hy4.1-flash checkpoint key {raw_key!r} (canonical={canon!r})"
            )

        expected = expected_state_dict[canon]
        val = tensor
        # Support compressed lookup_table (0 < len < vocab_size) by padding with pad_id entry.
        if canon.endswith(".engram_layer.lookup_table") and val.ndim == 1:
            if val.dtype.is_floating_point or val.dtype == torch.bool:
                raise Hy41ModelProtocolError(
                    f"Engram lookup_table {canon!r} must have integer dtype, got {val.dtype}"
                )
            if val.numel() == 0 or val.numel() > expected.numel():
                raise Hy41ModelProtocolError(
                    f"Shape mismatch for {canon!r}: got {tuple(val.shape)}, "
                    f"expected length in [1, {expected.numel()}]"
                )
            if int(val.min().item()) < 0:
                raise Hy41ModelProtocolError(
                    f"Engram lookup_table {canon!r} contains negative token ID"
                )
            if val.numel() < expected.numel():
                if config.engram_pad_id >= val.numel():
                    raise Hy41ModelProtocolError(
                        f"engram_pad_id={config.engram_pad_id} out of range for compressed "
                        f"lookup_table length {val.numel()}"
                    )
                padded = torch.full(
                    expected.shape,
                    int(val[config.engram_pad_id].item()),
                    dtype=val.dtype,
                    device=val.device,
                )
                padded[: val.numel()] = val
                val = padded
        elif allow_transposed_experts and canon.endswith(".experts.gate_up_proj"):
            lm = _LAYER_PREFIX_RE.match(canon)
            if lm is not None:
                deferred_gate_up_proj[int(lm.group(1))] = (canon, val)
                continue
        elif allow_transposed_experts and canon.endswith(".experts.down_proj"):
            lm = _LAYER_PREFIX_RE.match(canon)
            if lm is not None:
                deferred_down_proj[int(lm.group(1))] = (canon, val)
                continue

        if tuple(val.shape) != tuple(expected.shape):
            raise Hy41ModelProtocolError(
                f"Shape mismatch for {canon!r}: got {tuple(val.shape)}, "
                f"expected {tuple(expected.shape)}"
            )
        mapped[canon] = val

    # Resolve packed gate_up_proj and down_proj transposition symmetrically per layer:
    # at least one of [E, 2*I, L] (gate_up_proj) or [E, L, I] (down_proj) is always non-square
    # for positive L, I, so inferring layer layout from non-square sibling(s) handles BOTH
    # square down_proj (L == I) and square gate_up_proj (L == 2*I) cleanly and fails closed on
    # conflicting per-layer layouts.
    for layer_idx in sorted(set(deferred_gate_up_proj) | set(deferred_down_proj)):
        layer_items: list[tuple[str, torch.Tensor]] = []
        if layer_idx in deferred_gate_up_proj:
            layer_items.append(deferred_gate_up_proj[layer_idx])
        if layer_idx in deferred_down_proj:
            layer_items.append(deferred_down_proj[layer_idx])

        layout_votes: set[bool] = set()
        for canon, val in layer_items:
            expected = expected_state_dict[canon]
            if val.ndim != 3 or expected.ndim != 3 or expected.shape[1] == expected.shape[2]:
                continue
            if tuple(val.shape) == tuple(expected.shape):
                layout_votes.add(False)
            elif val.shape == (expected.shape[0], expected.shape[2], expected.shape[1]):
                layout_votes.add(True)

        if len(layout_votes) > 1:
            raise Hy41ModelProtocolError(
                f"Conflicting packed expert layouts on layer {layer_idx}: "
                "one projection is canonical while its sibling is transposed."
            )
        layer_transposed = bool(layout_votes) and next(iter(layout_votes))

        for canon, val in layer_items:
            expected = expected_state_dict[canon]
            is_square = expected.ndim == 3 and expected.shape[1] == expected.shape[2]
            should_transpose = (
                val.ndim == 3
                and val.shape == (expected.shape[0], expected.shape[2], expected.shape[1])
                and (
                    (not is_square and tuple(val.shape) != tuple(expected.shape))
                    or (is_square and layer_transposed)
                )
            )
            if should_transpose:
                val = val.transpose(1, 2).contiguous()
                report.transposed_keys.append(canon)
            if tuple(val.shape) != tuple(expected.shape):
                raise Hy41ModelProtocolError(
                    f"Shape mismatch for {canon!r}: got {tuple(val.shape)}, "
                    f"expected {tuple(expected.shape)}"
                )
            mapped[canon] = val

    # Assemble unpacked per-expert buckets into packed native tensors, verifying completeness.
    packed_layers = sorted({layer for layer, _ in unpacked_experts})
    for layer_idx in packed_layers:
        gate_bucket = unpacked_experts.get((layer_idx, "gate_proj"), {})
        up_bucket = unpacked_experts.get((layer_idx, "up_proj"), {})
        down_bucket = unpacked_experts.get((layer_idx, "down_proj"), {})
        n_exp = config.n_routed_experts

        if gate_bucket or up_bucket:
            gu_key = f"model.layers.{layer_idx}.mlp.experts.gate_up_proj"
            if gu_key not in expected_state_dict:
                raise Hy41ModelProtocolError(
                    f"Layer {layer_idx} does not expect routed experts ({gu_key!r})"
                )
            if gu_key in mapped:
                raise Hy41ModelProtocolError(
                    f"Duplicate expert representation: both packed and unpacked for {gu_key!r}"
                )
            if len(gate_bucket) != n_exp or len(up_bucket) != n_exp:
                raise Hy41ModelProtocolError(
                    f"Incomplete expert slices for layer {layer_idx}: "
                    f"gate={len(gate_bucket)}/{n_exp}, up={len(up_bucket)}/{n_exp}"
                )
            rows = [torch.cat([gate_bucket[e], up_bucket[e]], dim=0) for e in range(n_exp)]
            packed_gu = torch.stack(rows, dim=0).contiguous()
            if tuple(packed_gu.shape) != tuple(expected_state_dict[gu_key].shape):
                raise Hy41ModelProtocolError(
                    f"Packed shape mismatch for {gu_key!r}: {tuple(packed_gu.shape)} != "
                    f"{tuple(expected_state_dict[gu_key].shape)}"
                )
            mapped[gu_key] = packed_gu
            report.packed_expert_groups.append(gu_key)

        if down_bucket:
            dn_key = f"model.layers.{layer_idx}.mlp.experts.down_proj"
            if dn_key not in expected_state_dict:
                raise Hy41ModelProtocolError(
                    f"Layer {layer_idx} does not expect routed experts ({dn_key!r})"
                )
            if dn_key in mapped:
                raise Hy41ModelProtocolError(
                    f"Duplicate expert representation: both packed and unpacked for {dn_key!r}"
                )
            if len(down_bucket) != n_exp:
                raise Hy41ModelProtocolError(
                    f"Incomplete down_proj expert slices for layer {layer_idx}: "
                    f"{len(down_bucket)}/{n_exp}"
                )
            packed_dn = torch.stack([down_bucket[e] for e in range(n_exp)], dim=0).contiguous()
            if tuple(packed_dn.shape) != tuple(expected_state_dict[dn_key].shape):
                raise Hy41ModelProtocolError(
                    f"Packed shape mismatch for {dn_key!r}: {tuple(packed_dn.shape)} != "
                    f"{tuple(expected_state_dict[dn_key].shape)}"
                )
            mapped[dn_key] = packed_dn
            report.packed_expert_groups.append(dn_key)

    if (
        config.tie_word_embeddings
        and "lm_head.weight" in expected_state_dict
        and "lm_head.weight" not in mapped
        and "model.embed_tokens.weight" in mapped
    ):
        mapped["lm_head.weight"] = mapped["model.embed_tokens.weight"]

    missing = sorted(set(expected_state_dict.keys()) - set(mapped.keys()))
    if missing:
        raise Hy41ModelProtocolError(
            f"Missing {len(missing)} required Hy4.1-flash checkpoint keys: {missing[:6]}"
        )

    report.loaded_keys = sorted(mapped.keys())
    return mapped, report


def _export_dtype_for_key(key: str, tensor: torch.Tensor, export_dtype: str | None) -> torch.dtype:
    if export_dtype not in (None, "bfloat16", "float32"):
        raise Hy41ModelProtocolError(
            f"Unsupported export_dtype={export_dtype!r}; expected None, 'bfloat16', or 'float32'"
        )
    if key.endswith(".lookup_table"):
        return torch.int32
    if any(key.endswith(suf) for suf in _FP32_SUFFIXES):
        return torch.float32
    if export_dtype == "bfloat16":
        return torch.bfloat16
    if export_dtype == "float32":
        return torch.float32
    return tensor.dtype


def _is_lora_state_key(key: str) -> bool:
    return (
        ".adapter.lora_" in key
        or ".lora_a" in key
        or ".lora_b" in key
        or key.startswith("_lora_modules.")
    )


def _strip_lora_base_wrapper(key: str) -> str:
    """Normalize wrapped ``<proj>.base.weight`` -> canonical ``<proj>.weight``."""
    return key.replace(".base.weight", ".weight").replace(".base.bias", ".bias")


def load_hf_weights(
    chunk: nn.Module,
    hf_path: str | Path | Mapping[str, torch.Tensor],
    model_cfg: Hy41FlashConfig,
    ps: Any = None,
    *,
    allow_transposed_experts: bool = False,
) -> CheckpointLoadReport:
    """Load HF/ModelScope or Transformers #50903 checkpoint weights into ``chunk``."""
    del ps
    raw_tensors = dict(hf_path) if isinstance(hf_path, Mapping) else _read_safetensors_dir(hf_path)
    expected: dict[str, torch.Tensor] = {}
    for k, v in chunk.state_dict().items():
        if _is_lora_state_key(k):
            continue
        expected[_strip_lora_base_wrapper(k)] = v
    mapped, report = map_checkpoint_to_native(
        raw_tensors,
        expected,
        model_cfg,
        allow_transposed_experts=allow_transposed_experts,
    )
    with torch.no_grad():
        for name, dst in expected.items():
            src = mapped[name]
            dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
        for mod in chunk.modules():
            refresh_fn = getattr(mod, "refresh_hash_multipliers", None)
            if callable(refresh_fn):
                refresh_fn()
    return report


def export_hf_weights(
    chunks: list[nn.Module],
    model_cfg: Hy41FlashConfig,
    ps: Any = None,
    *,
    unpack_experts: bool = False,
    export_dtype: str | None = None,
    cpu: bool = True,
    **kwargs: Any,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield canonical release HF ``(name, tensor)`` pairs from mLite chunk(s)."""
    del model_cfg, ps, kwargs
    for chunk in chunks:
        for raw_name, tensor in chunk.state_dict().items():
            if _is_lora_state_key(raw_name):
                continue
            name = _strip_lora_base_wrapper(raw_name)
            target_dtype = _export_dtype_for_key(name, tensor, export_dtype)
            out = tensor.detach().to(dtype=target_dtype)
            if cpu:
                out = out.cpu()
            if unpack_experts and name.endswith(".mlp.experts.gate_up_proj"):
                prefix = name.removesuffix(".gate_up_proj")
                for e in range(out.shape[0]):
                    gate, up = out[e].chunk(2, dim=0)
                    yield f"{prefix}.{e}.gate_proj.weight", gate.contiguous()
                    yield f"{prefix}.{e}.up_proj.weight", up.contiguous()
            elif unpack_experts and name.endswith(".mlp.experts.down_proj"):
                prefix = name.removesuffix(".down_proj")
                for e in range(out.shape[0]):
                    yield f"{prefix}.{e}.down_proj.weight", out[e].contiguous()
            else:
                yield name, out.contiguous()


def save_hf_weights(
    chunks: list[nn.Module],
    path: str | Path,
    model_cfg: Hy41FlashConfig,
    ps: Any = None,
    **kwargs: Any,
) -> Path:
    """Save canonical release safetensors checkpoint to ``path``."""
    from safetensors.torch import save_file

    out_dir = Path(path)
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu = bool(kwargs.pop("cpu", True))
    tensors = dict(export_hf_weights(chunks, model_cfg, ps, cpu=cpu, **kwargs))
    out_file = out_dir / "model.safetensors"
    save_file(tensors, str(out_file), metadata={"format": "pt", "contract": CONTRACT})
    return out_file


__all__ = [
    "CONTRACT",
    "EXPERT_CLASSIFIER",
    "PLACEMENT_FN",
    "CheckpointLoadReport",
    "canonicalize_release_key",
    "classify_skip_reason",
    "export_hf_weights",
    "load_hf_weights",
    "map_checkpoint_to_native",
    "save_hf_weights",
]
