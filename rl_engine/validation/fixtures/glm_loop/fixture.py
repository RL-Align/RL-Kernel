# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""GLM-5.4 15-layer fixture generation, loader, validation, and round-trip harness.

RFC #1388 work item 04 (``capacity_and_fixture``). This module is CPU-only and
does not import CUDA. It builds synthetic or source-sliced fixture archives for
the frozen 15-layer configuration defined in
:mod:`rl_engine.models.glm_loop.spec`, with validation and round-trip checks.
Model identity and slot topology live in the model package; fixture
generation, loading, and validation live in this validation-fixtures package.

Dependencies on RFC #1388 row 01 (``checkpoint_identity``, PR #1401) and row 03
(``architecture_fingerprint``, PR #1407) are optional and read-only:

* when ``rl_engine.models.glm_loop.architecture_fingerprint`` is importable its
  ``build_slot_records`` / ``verify_weights`` are used and cross-checked against
  the independent reference in this package;
* when ``rl_engine.models.glm_loop.checkpoint_identity`` is importable its
  ``map_scales`` / ``verify_files`` are used for MXFP8 scale maps and sliced
  source verification.

Neither dependency module is created or modified here. The local compatibility
implementations mirror the documented interfaces so CPU tests pass on a base
that predates those PRs, and automatically exercise the real modules once they
land.

Synthetic bytes use a deterministic CPU-dispatch-independent generator
(``GENERATOR_VERSION`` v2): chunked ``torch.rand`` uniform draws mapped to
N(0,1) with ``clamp`` + ``erfinv``. Output bytes are identical across
``ATEN_CPU_CAPABILITY`` settings (default/avx2/avx512); ``torch.randn`` and
``torch.special.ndtri`` are not used because their CPU kernels vary with
dispatch.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import json
import math
import os
import re
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from rl_engine.models.glm_loop.spec import (
    _GATE_NAME_RE,
    _LAYER_RE,
    DEFAULT_EXPERTS,
    DEFAULT_LAYOUT,
    DEFAULT_SOURCE_EXPERTS,
    FULL_DIMS,
    INDEXER_TYPES_15,
    MLP_LAYER_TYPES_15,
    MODEL_PREFIX,
    SCHEMA_VERSION,
    SOURCE_LAYOUT,
    TINY_DIMS,
    TINY_EXPERTS,
    FixtureError,
    SchemaStats,
    TensorSpec,
    _dict_diffs,
    _dtype_itemsize,
    _numel,
    canonical_json,
    canonical_sha256,
    config_format,
    config_gate_module,
    expand_modules_to_not_convert,
    expected_gate_name_map,
    fixture_config,
    fixture_id,
    is_tiny_config,
    num_layers,
    num_slots,
    resolve_gate_alias,
    schema_sha256,
    schema_stats,
    shard_gate_module,
    tensor_schema,
    text_config,
    validate_fixture_config,
)
from rl_engine.models.glm_loop.topology import (
    HAS_ARCHITECTURE_FINGERPRINT,
    SlotRecord,
    _records_for_row03,
    _slot_layout,
    active_slot_record_source,
    build_slot_records,
    compat_build_slot_records,
    reference_slot_records,
    rows_to_slot_records,
    slot_rows,
    slots_sha256,
    validate_slot_records,
)
from rl_engine.moe.mx_format import MX_BLOCK, e4m3_decode, e8m0_decode, mx_quantize
from rl_engine.validation.fixtures.glm_loop.remap import (
    RemapPlan,
    fixture_to_source_name,
    remap_plan,
    source_expert_map,
    source_to_fixture_name,
    validate_remap_plan,
)

REPORT_SCHEMA_VERSION = "rlkernel.glm54_fixture_build_report.v1"
GENERATOR_VERSION = "glm54-fixture-generator.v2"
NORMAL_CHUNK_ELEMENTS = 8_000_000
BASE_SEED = 20261224
SEED_POLICY = (
    "sha256(f'{seed}:{schema_version}:{tensor_name}')[:8] little-endian; "
    "format is not part of the seed; bf16/mxfp8 derive from the same fp32 source"
)

DEFAULT_SHARD_TARGET_BYTES = 2 * 1024**3
METADATA_SCALE_GB = 0.05

__all__ = [
    "BASE_SEED",
    "DEFAULT_EXPERTS",
    "DEFAULT_LAYOUT",
    "DEFAULT_SHARD_TARGET_BYTES",
    "DEFAULT_SOURCE_EXPERTS",
    "FULL_DIMS",
    "GENERATOR_VERSION",
    "HAS_ARCHITECTURE_FINGERPRINT",
    "HAS_CHECKPOINT_IDENTITY",
    "INDEXER_TYPES_15",
    "METADATA_SCALE_GB",
    "MLP_LAYER_TYPES_15",
    "MODEL_PREFIX",
    "NORMAL_CHUNK_ELEMENTS",
    "REPORT_SCHEMA_VERSION",
    "SCHEMA_VERSION",
    "SEED_POLICY",
    "SOURCE_LAYOUT",
    "TINY_DIMS",
    "TINY_EXPERTS",
    "FixtureArchive",
    "FixtureError",
    "FixtureManifest",
    "FixtureReport",
    "RemapPlan",
    "RoundtripReport",
    "SchemaStats",
    "SlotRecord",
    "TensorSpec",
    "active_slot_record_source",
    "build_slot_records",
    "canonical_json",
    "canonical_sha256",
    "compat_build_slot_records",
    "compat_verify_weights",
    "config_format",
    "config_gate_module",
    "dequantize_mxfp8_rows",
    "estimated_synthetic_peak_bytes",
    "estimated_synthetic_peak_gib",
    "expand_modules_to_not_convert",
    "expected_gate_name_map",
    "fixture_config",
    "fixture_id",
    "fixture_to_source_name",
    "generate_logical_fp32",
    "generate_normal_fp32",
    "golden_manifest_data",
    "is_tiny_config",
    "load_fixture",
    "map_scales",
    "num_layers",
    "num_slots",
    "payload_sha256",
    "quantize_mxfp8_rows",
    "reference_slot_records",
    "remap_plan",
    "resolve_gate_alias",
    "roundtrip_fixture",
    "rows_to_slot_records",
    "schema_sha256",
    "schema_stats",
    "shard_gate_module",
    "slot_rows",
    "slots_sha256",
    "source_expert_map",
    "source_to_fixture_name",
    "tensor_schema",
    "tensor_seed",
    "tensor_sha256",
    "tensors_bitwise_equal",
    "text_config",
    "tiny_golden_hashes",
    "validate_fixture",
    "validate_fixture_config",
    "validate_remap_plan",
    "validate_slot_records",
    "verify_weights_records",
    "write_fixture",
]


def _unique_object(pairs: Iterable[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise FixtureError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _load_json_unique(path: Path) -> Any:
    try:
        text = path.read_text()
    except OSError as exc:
        raise FixtureError(f"cannot read {path}: {exc}") from exc
    try:
        return json.loads(text, object_pairs_hook=_unique_object)
    except FixtureError:
        raise
    except json.JSONDecodeError as exc:
        raise FixtureError(f"invalid JSON in {path}: {exc}") from exc


def _load_optional_module(name: str) -> Any | None:
    try:
        return importlib.import_module(f"rl_engine.models.glm_loop.{name}")
    except ImportError:  # pragma: no cover
        return None


_arch_fp = _load_optional_module("architecture_fingerprint")
_ckpt_id = _load_optional_module("checkpoint_identity")
HAS_CHECKPOINT_IDENTITY = _ckpt_id is not None

_VERIFY_WEIGHTS_STATUS_KEYS = frozenset(
    {
        "ok",
        "verified",
        "valid",
        "success",
        "status",
        "state",
        "errors",
        "failures",
        "missing",
        "extra",
    }
)


def _interpret_verify_weights_result(result: Any) -> str | None:
    """Fail-closed interpretation of row 03 ``verify_weights`` return values."""
    if result is None or result is True:
        return None
    if result is False:
        return "verify_weights returned False"
    if isinstance(result, Mapping):
        if not result:
            return "verify_weights returned an empty mapping"
        reason = _verify_status_reason(result)
        if reason is not None:
            return reason
        if any(key in result for key in _VERIFY_WEIGHTS_STATUS_KEYS):
            return None
        return f"unrecognized verify_weights result mapping: {result!r}"
    if isinstance(result, (list, tuple)):
        if not result:
            return None
        return f"verify_weights returned non-empty {type(result).__name__}: {result!r}"
    return f"unexpected verify_weights result type {type(result).__name__}: {result!r}"


def verify_weights_records(records: Sequence[SlotRecord], names: Iterable[str]) -> None:
    """Use row 03 ``verify_weights`` when importable, else validate locally."""
    name_list = list(names)
    if _arch_fp is not None and hasattr(_arch_fp, "verify_weights"):
        result = _arch_fp.verify_weights(  # type: ignore[attr-defined]
            _records_for_row03(records), name_list
        )
        reason = _interpret_verify_weights_result(result)
        if reason is not None:
            raise FixtureError(f"row03 verify_weights rejected fixture weights: {reason}")
        return
    compat_verify_weights(records, name_list)


def compat_verify_weights(records: Sequence[SlotRecord], names: Iterable[str]) -> None:
    """Local compatibility mirror of row 03 ``verify_weights``."""
    name_list = list(names)
    if len(name_list) != len(set(name_list)):
        dupes = sorted({n for n in name_list if name_list.count(n) > 1})
        raise FixtureError(f"duplicate weight names: {dupes[:5]}")
    if not records:
        raise FixtureError("verify_weights requires slot records")
    layers = sorted({r.layer for r in records})
    if layers != list(range(max(layers) + 1)):
        raise FixtureError(f"slot records cover non-contiguous layers: {layers}")
    num_layers = max(layers) + 1

    global_expected = {
        f"{MODEL_PREFIX}embed_tokens.weight",
        f"{MODEL_PREFIX}norm.weight",
        "lm_head.weight",
    }
    gate_names: set[str] = set()
    for record in records:
        if record.gate:
            gate = str(record.gate)
            if not gate.startswith(MODEL_PREFIX):
                gate = f"{MODEL_PREFIX}{gate}"
            gate_names.add(gate)
    gate_tensors = {f"{gate}.weight" for gate in gate_names} | {
        f"{gate}.bias" for gate in gate_names
    }

    by_layer: dict[int, set[str]] = {i: set() for i in range(num_layers)}
    globals_found: set[str] = set()
    gates_found: set[str] = set()
    for name in name_list:
        if name in global_expected:
            globals_found.add(name)
            continue
        match = _GATE_NAME_RE.match(name)
        if match:
            gate_root = f"{MODEL_PREFIX}loop_region_gate_1_{match.group(1)}"
            gates_found.add(f"{gate_root}.{match.group(2)}")
            continue
        match = _LAYER_RE.match(name)
        if not match:
            raise FixtureError(f"unrecognized fixture weight name: {name}")
        layer = int(match.group(2))
        if layer not in by_layer:
            raise FixtureError(f"weight {name} references unknown layer {layer}")
        by_layer[layer].add(match.group(3))
    if globals_found != global_expected:
        raise FixtureError(
            f"global weight set mismatch: missing={sorted(global_expected - globals_found)} "
            f"extra={sorted(globals_found - global_expected)}"
        )
    if gates_found != gate_tensors:
        raise FixtureError(
            f"loop gate weight set mismatch: expected={sorted(gate_tensors)} "
            f"got={sorted(gates_found)}"
        )

    base_suffixes = {
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "self_attn.q_a_layernorm.weight",
        "self_attn.kv_a_layernorm.weight",
        "self_attn.q_a_proj.weight",
        "self_attn.q_b_proj.weight",
        "self_attn.kv_a_proj_with_mqa.weight",
        "self_attn.kv_b_proj.weight",
        "self_attn.o_proj.weight",
    }
    dense_suffixes = {
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.down_proj.weight",
    }
    sparse_suffixes = {
        "mlp.gate.weight",
        "mlp.gate.e_score_correction_bias",
        "mlp.shared_experts.gate_proj.weight",
        "mlp.shared_experts.up_proj.weight",
        "mlp.shared_experts.down_proj.weight",
    }
    indexer_suffixes = {
        "self_attn.indexer.wq_b.weight",
        "self_attn.indexer.wk.weight",
        "self_attn.indexer.weights_proj.weight",
        "self_attn.indexer.k_norm.weight",
        "self_attn.indexer.k_norm.bias",
    }
    expert_re = re.compile(r"^mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")
    expert_counts: list[int] = []
    for layer in range(num_layers):
        layer_records = [r for r in records if r.layer == layer]
        visit0 = [r for r in layer_records if r.visit == 0]
        if not visit0:
            raise FixtureError(f"layer {layer} has no first-visit slot record")
        dense = visit0[0].dense
        is_full = visit0[0].index_source == visit0[0].slot
        expected = set(base_suffixes)
        if dense:
            expected |= dense_suffixes
        else:
            expected |= sparse_suffixes
        if is_full:
            expected |= indexer_suffixes
        found = by_layer[layer]
        experts_found = [s for s in found if s.startswith("mlp.experts.")]
        non_expert_found = found - set(experts_found)
        missing = expected - non_expert_found
        extra = non_expert_found - expected
        if missing or extra:
            raise FixtureError(
                f"layer {layer} weight set mismatch: missing={sorted(missing)} "
                f"extra={sorted(extra)}"
            )
        if dense:
            if experts_found:
                raise FixtureError(f"dense layer {layer} must not have routed expert weights")
            continue
        parsed: dict[int, set[str]] = {}
        for suffix in experts_found:
            match = expert_re.match(suffix)
            if not match:
                raise FixtureError(f"layer {layer} unrecognized expert weight: {suffix}")
            expert = int(match.group(1))
            parsed.setdefault(expert, set()).add(match.group(2))
        if not parsed:
            raise FixtureError(f"sparse layer {layer} has no routed expert weights")
        indices = sorted(parsed)
        count = len(indices)
        if indices != list(range(count)):
            raise FixtureError(f"layer {layer} expert ids are not contiguous: {indices}")
        for expert, mods in parsed.items():
            if mods != {"gate_proj", "up_proj", "down_proj"}:
                raise FixtureError(
                    f"layer {layer} expert {expert} missing projections: {sorted(mods)}"
                )
        expert_counts.append(count)
    if len(set(expert_counts)) != 1:
        raise FixtureError(f"inconsistent routed expert counts across layers: {expert_counts}")


def tensor_seed(name: str, *, seed: int = BASE_SEED, schema_version: str = SCHEMA_VERSION) -> int:
    digest = hashlib.sha256(f"{seed}:{schema_version}:{name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def generate_normal_fp32(
    shape: tuple[int, ...],
    *,
    seed: int,
    chunk_elements: int = NORMAL_CHUNK_ELEMENTS,
) -> torch.Tensor:
    """Deterministic N(0,1) FP32 tensor independent of CPU dispatch configuration.

    Generates uniforms with ``torch.rand`` (serial MT19937 stream, byte-identical
    across ``ATEN_CPU_CAPABILITY`` settings) in bounded chunks, then maps them to
    a standard normal with ``clamp`` and ``torch.erfinv(2u - 1) * sqrt(2)``.
    This avoids ``torch.randn`` and ``torch.special.ndtri``, whose CPU kernels
    vary with dispatch (for example AVX2/AVX512 versus default).
    """
    if (
        isinstance(chunk_elements, bool)
        or not isinstance(chunk_elements, int)
        or chunk_elements <= 0
    ):
        raise FixtureError("chunk_elements must be a positive integer")
    total = 1
    for dim in shape:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
            raise FixtureError(f"invalid normal tensor shape {shape!r}")
        total *= dim
    out = torch.empty(total, dtype=torch.float32)
    if total == 0:
        return out.view(shape)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    normal_scale = math.sqrt(2.0)
    for start in range(0, total, chunk_elements):
        end = min(start + chunk_elements, total)
        u = torch.rand(end - start, generator=gen, dtype=torch.float32)
        u.clamp_(1e-7, 1.0 - 1e-7)
        u.mul_(2.0).sub_(1.0)
        torch.erfinv(u, out=u)
        u.mul_(normal_scale)
        out[start:end] = u
    return out.view(shape)


def generate_logical_fp32(
    name: str,
    spec: TensorSpec,
    *,
    seed: int = BASE_SEED,
    schema_version: str = SCHEMA_VERSION,
) -> torch.Tensor:
    """Deterministic FP32 source values shared by BF16 and MXFP8 formats."""
    x = generate_normal_fp32(
        spec.shape,
        seed=tensor_seed(name, seed=seed, schema_version=schema_version),
    )
    if len(spec.shape) == 2:
        in_features = spec.shape[1]
        if in_features <= 0:
            raise FixtureError(f"invalid linear in_features for {name}")
        # In-place scaling avoids a second full-size FP32 allocation for the
        # ~1.9 GB embed/lm_head tensors (peak host RAM budget <= 8 GiB).
        x.mul_(1.0 / math.sqrt(float(in_features)))
    elif len(spec.shape) == 1:
        if name.endswith("e_score_correction_bias"):
            x.mul_(0.01)
        elif name.endswith(".bias") and "loop_region_gate" in name:
            x.zero_()
        elif name.endswith("k_norm.bias"):
            x.mul_(0.1)
        elif name.endswith("norm.weight"):
            x.mul_(0.1).add_(1.0)
        else:
            raise FixtureError(f"no deterministic init rule for 1D tensor {name}")
    else:
        raise FixtureError(f"unexpected tensor rank for {name}: {spec.shape}")
    if not bool(torch.isfinite(x).all()):
        raise FixtureError(f"non-finite values generated for {name}")
    return x


def quantize_mxfp8_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize FP32 [N, K] rows to (E4M3 float8 [N, K], U8 E8M0 scales [N, ceil(K/32)])."""
    if x.ndim != 2:
        raise FixtureError(f"mxfp8 row quantization expects 2D input, got {tuple(x.shape)}")
    if not bool(torch.isfinite(x).all()):
        raise FixtureError("non-finite values in mxfp8 quantization input")
    k = x.shape[1]
    padded = (-k) % MX_BLOCK
    xp = torch.nn.functional.pad(x, (0, padded)) if padded else x
    mx = mx_quantize(xp, "e4m3")
    codes = mx.codes if not padded else mx.codes[:, :k]
    scales = mx.scales
    if bool((scales == 255).any()):
        raise FixtureError("E8M0 NaN code 255 is not allowed in fixture scales")
    if not bool(torch.isfinite(e4m3_decode(codes)).all()):
        raise FixtureError("non-finite E4M3 codes generated")
    weight = codes.contiguous().view(torch.float8_e4m3fn)
    return weight, scales.contiguous()


def dequantize_mxfp8_rows(weight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Decode per-row block-32 MXFP8 (E4M3 + E8M0 code) to FP32."""
    if weight.ndim != 2 or scales.ndim != 2:
        raise FixtureError("mxfp8 dequantize expects 2D weight and scale tensors")
    if weight.shape[0] != scales.shape[0]:
        raise FixtureError(f"weight rows {weight.shape[0]} != scale rows {scales.shape[0]}")
    if scales.shape[1] != math.ceil(weight.shape[1] / MX_BLOCK):
        raise FixtureError(
            f"scale shape {tuple(scales.shape)} incompatible with weight {tuple(weight.shape)}"
        )
    if weight.dtype != torch.float8_e4m3fn:
        raise FixtureError(f"expected float8_e4m3fn weight, got {weight.dtype}")
    if scales.dtype != torch.uint8:
        raise FixtureError(f"expected uint8 E8M0 scales, got {scales.dtype}")
    codes = weight.view(torch.uint8)
    elems = e4m3_decode(codes)
    scale = e8m0_decode(scales)
    expanded = scale.repeat_interleave(MX_BLOCK, dim=-1)[:, : weight.shape[1]]
    return elems * expanded


def tensor_bytes(tensor: torch.Tensor) -> bytes:
    t = tensor.contiguous().reshape(-1)
    if t.dtype != torch.uint8:
        t = t.view(torch.uint8)
    return memoryview(t.numpy()).tobytes()


def tensor_sha256(tensor: torch.Tensor) -> str:
    t = tensor.contiguous().reshape(-1)
    if t.dtype != torch.uint8:
        t = t.view(torch.uint8)
    return hashlib.sha256(memoryview(t.numpy())).hexdigest()


def tensors_bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
        return False
    return tensor_sha256(a) == tensor_sha256(b)


def payload_sha256(tensor_hashes: Mapping[str, str]) -> str:
    lines = "".join(f"{name}:{tensor_hashes[name]}\n" for name in sorted(tensor_hashes))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def _normalize_scale_map(raw: Any, schema: Mapping[str, TensorSpec]) -> dict[str, str]:
    expected_weights = {s.name for s in schema.values() if s.is_qweight}
    expected_by_scale = {s.scale_name: s.name for s in schema.values() if s.scale_name}
    if not isinstance(raw, Mapping):
        raise FixtureError(f"map_scales must return a mapping, got {type(raw).__name__}")
    result: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            raise FixtureError(f"map_scales key must be a string: {key!r}")
        if isinstance(value, str):
            # Accept either weight -> scale or scale -> weight direction.
            if key.endswith("_scale_inv") and not value.endswith("_scale_inv"):
                scale_name, weight_name = key, value
            elif value.endswith("_scale_inv") and not key.endswith("_scale_inv"):
                weight_name, scale_name = key, value
            else:
                raise FixtureError(
                    f"map_scales entry has invalid weight/scale names: {key!r} -> {value!r}"
                )
        else:
            # Row 01 may return weight -> scale tensor; accept keys as weights.
            if key.endswith("_scale_inv"):
                if key not in expected_by_scale:
                    raise FixtureError(f"unknown scale tensor in map_scales: {key}")
                weight_name = expected_by_scale[key]
                scale_name = key
            else:
                if key not in expected_weights:
                    raise FixtureError(f"unknown quantized weight in map_scales: {key}")
                weight_name = key
                scale_name = f"{key}_scale_inv"
        if weight_name not in expected_weights:
            raise FixtureError(f"map_scales references unknown weight: {weight_name}")
        expected_scale = f"{weight_name}_scale_inv"
        if scale_name != expected_scale:
            raise FixtureError(
                f"map_scales maps {weight_name} to {scale_name}, expected {expected_scale}"
            )
        if weight_name in result:
            raise FixtureError(f"duplicate weight in map_scales: {weight_name}")
        result[weight_name] = scale_name
    missing = sorted(expected_weights - set(result))
    extra = sorted(set(result) - expected_weights)
    if missing or extra:
        raise FixtureError(f"map_scales mismatch: missing={missing[:5]} extra={extra[:5]}")
    return result


def _compat_map_scales(root: str | Path) -> dict[str, str]:
    root = Path(root)
    config = _load_json_unique(root / "config.json")
    if not isinstance(config, Mapping):
        raise FixtureError("config.json must contain a JSON object")
    format = validate_fixture_config(config)
    if format != "mxfp8":
        raise FixtureError("map_scales requires an mxfp8 fixture/config")
    quant = config.get("quantization_config")
    if not isinstance(quant, Mapping) or quant.get("quant_method") != "mxfp8":
        raise FixtureError("mxfp8 config requires quantization_config.quant_method == 'mxfp8'")
    # Validate modules_to_not_convert semantics (config gate aliases included).
    expand_modules_to_not_convert(config, format="mxfp8")
    schema = tensor_schema(config, "mxfp8")
    index_path = root / "model.safetensors.index.json"
    index = _load_json_unique(index_path)
    weight_map = index.get("weight_map") if isinstance(index, Mapping) else None
    if not isinstance(weight_map, Mapping):
        raise FixtureError("model.safetensors.index.json requires a weight_map mapping")
    names = set(weight_map)
    expected_scales = {s.scale_name for s in schema.values() if s.scale_name}
    expected_weights = {s.name for s in schema.values() if s.is_qweight}
    unquantized = {s.name for s in schema.values() if not s.is_scale and not s.is_qweight}
    scales_found = {name for name in names if name.endswith("_scale_inv")}
    weights_found = {name for name in names if not name.endswith("_scale_inv")}
    for scale in scales_found:
        base = scale[: -len("_scale_inv")]
        if base in unquantized:
            raise FixtureError(f"unquantized tensor unexpectedly has a scale: {base}")
    missing_scales = expected_scales - scales_found
    if missing_scales:
        raise FixtureError(f"missing weight_scale_inv entries: {sorted(missing_scales)[:5]}")
    extra_scales = scales_found - expected_scales
    if extra_scales:
        raise FixtureError(f"unexpected scale entries: {sorted(extra_scales)[:5]}")
    missing_weights = expected_weights - weights_found
    if missing_weights:
        raise FixtureError(f"missing q-weight entries: {sorted(missing_weights)[:5]}")
    mapping: dict[str, str] = {}
    for weight in sorted(expected_weights):
        scale = f"{weight}_scale_inv"
        if scale not in names:
            raise FixtureError(f"weight {weight} is missing scale {scale}")
        mapping[weight] = scale
    return mapping


def map_scales(root: str | Path) -> dict[str, str]:
    """Row 01 ``map_scales`` adapter: returns ``{weight_name: scale_name}``."""
    root = Path(root)
    if _ckpt_id is not None and hasattr(_ckpt_id, "map_scales"):
        try:
            raw = _ckpt_id.map_scales(root)  # type: ignore[attr-defined]
        except Exception as exc:  # pragma: no cover - dependency error path
            raise FixtureError(f"row01 map_scales failed: {exc}") from exc
        config = _load_json_unique(root / "config.json")
        format = validate_fixture_config(config)
        if format != "mxfp8":
            raise FixtureError("map_scales requires an mxfp8 fixture root")
        schema = tensor_schema(config, "mxfp8")
        return _normalize_scale_map(raw, schema)
    return _compat_map_scales(root)


# ---------------------------------------------------------------------------
# Manifest / report helpers
# ---------------------------------------------------------------------------


def _format_summary(config: Mapping[str, Any], format: str) -> dict[str, Any]:
    stats = schema_stats(config, format)
    summary: dict[str, Any] = {
        "config_sha256": canonical_sha256(config),
        "schema_sha256": schema_sha256(config, format),
        "tensor_counts": {
            "logical": stats.logical_tensors,
            "q_weight": stats.q_weight_tensors,
            "unquantized": stats.unquantized_tensors,
            "scale": stats.scale_tensors,
            "entries": stats.entry_count,
        },
        "params": stats.params,
        "qweight_params": stats.qweight_params,
        "unquantized_params": stats.unquantized_params,
        "payload_bytes": stats.payload_bytes,
    }
    if format == "bf16":
        summary["dtypes"] = {"weight": "bfloat16", "unquantized": "bfloat16"}
    else:
        summary["dtypes"] = {
            "weight": "float8_e4m3fn",
            "scale": "uint8",
            "scale_format": "ue8m0",
            "block_size": [1, MX_BLOCK],
            "unquantized": "bfloat16",
        }
        summary["e4m3_bytes"] = stats.e4m3_bytes
        summary["scale_bytes"] = stats.scale_bytes
        summary["unquantized_bytes"] = stats.unquantized_bytes
    summary["group_counts"] = dict(stats.group_counts)
    return summary


def build_manifest_data(
    config: Mapping[str, Any],
    format: str,
    *,
    seed: int | None,
    provenance: str,
    source_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    validate_fixture_config(config, format=format)
    if provenance not in ("synthetic", "sliced"):
        raise FixtureError(f"unsupported provenance {provenance!r}")
    tc = text_config(config)
    plan = remap_plan(config)
    records = reference_slot_records(config)
    stats = schema_stats(config, format)
    layout = list(_slot_layout(config))
    data: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generator_version": GENERATOR_VERSION,
        "fixture_id": fixture_id(config),
        "format": format,
        "provenance": provenance,
        "synthetic": provenance == "synthetic",
        "seed": seed if provenance == "synthetic" else None,
        "seed_policy": SEED_POLICY if provenance == "synthetic" else "not_applicable_sliced",
        "config_sha256": canonical_sha256(config),
        "schema_sha256": schema_sha256(config, format),
        "layout": layout,
        "source_layout": list(SOURCE_LAYOUT),
        "source_experts": DEFAULT_SOURCE_EXPERTS,
        "num_layers": int(tc["num_hidden_layers"]),
        "num_slots": num_slots(config),
        "n_routed_experts": int(tc["n_routed_experts"]),
        "indexer_types": list(tc["indexer_types"]),
        "mlp_layer_types": list(tc["mlp_layer_types"]),
        "layer_map": list(plan.layer_map),
        "expert_map": list(plan.expert_map),
        "source_slot_map": list(plan.source_slot_map),
        "slots": slot_rows(records),
        "slots_sha256": slots_sha256(records),
        "gate_name_map": expected_gate_name_map(config),
        "tensor_counts": {
            "logical": stats.logical_tensors,
            "q_weight": stats.q_weight_tensors,
            "unquantized": stats.unquantized_tensors,
            "scale": stats.scale_tensors,
            "entries": stats.entry_count,
        },
        "params": stats.params,
        "payload_bytes": stats.payload_bytes,
        "format_spec": _format_summary(config, format),
    }
    if provenance == "sliced":
        if source_info is None:
            raise FixtureError("sliced provenance requires source_info")
        data["source"] = dict(source_info)
    return data


def golden_manifest_data() -> dict[str, Any]:
    """Multi-format golden metadata committed at fixture_manifest.json."""
    config_bf16 = fixture_config(format="bf16")
    config_mxfp8 = fixture_config(format="mxfp8")
    plan = remap_plan(config_bf16)
    records = reference_slot_records(config_bf16)
    tc = text_config(config_bf16)
    return {
        "schema_version": SCHEMA_VERSION,
        "generator_version": GENERATOR_VERSION,
        "fixture_id": fixture_id(config_bf16),
        "seed": BASE_SEED,
        "seed_policy": SEED_POLICY,
        "layout": list(DEFAULT_LAYOUT),
        "source_layout": list(SOURCE_LAYOUT),
        "source_experts": DEFAULT_SOURCE_EXPERTS,
        "num_layers": int(tc["num_hidden_layers"]),
        "num_slots": num_slots(config_bf16),
        "n_routed_experts": int(tc["n_routed_experts"]),
        "indexer_types": list(tc["indexer_types"]),
        "mlp_layer_types": list(tc["mlp_layer_types"]),
        "layer_map": list(plan.layer_map),
        "expert_map": list(plan.expert_map),
        "source_slot_map": list(plan.source_slot_map),
        "slots": slot_rows(records),
        "slots_sha256": slots_sha256(records),
        "gate_name_map": expected_gate_name_map(config_bf16),
        "formats": {
            "bf16": _format_summary(config_bf16, "bf16"),
            "mxfp8": _format_summary(config_mxfp8, "mxfp8"),
        },
    }


@dataclass(frozen=True)
class FixtureManifest:
    path: Path
    data: Mapping[str, Any]

    @property
    def format(self) -> str:
        return str(self.data["format"])

    @property
    def provenance(self) -> str:
        return str(self.data["provenance"])

    @property
    def fixture_id(self) -> str:
        return str(self.data["fixture_id"])

    @property
    def seed(self) -> Any:
        return self.data.get("seed")

    @property
    def config_sha256(self) -> str:
        return str(self.data["config_sha256"])

    @property
    def schema_sha256(self) -> str:
        return str(self.data["schema_sha256"])

    @property
    def payload_bytes(self) -> int:
        return int(self.data["payload_bytes"])

    def as_dict(self) -> dict[str, Any]:
        return json.loads(canonical_json(self.data))

    def __getitem__(self, key: str) -> Any:
        return self.data[key]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_tensor_against_spec(name: str, tensor: torch.Tensor, spec: TensorSpec) -> None:
    if tuple(tensor.shape) != tuple(spec.shape):
        raise FixtureError(
            f"tensor {name} shape mismatch: expected {tuple(spec.shape)}, got {tuple(tensor.shape)}"
        )
    if tensor.dtype != spec.dtype:
        raise FixtureError(
            f"tensor {name} dtype mismatch: expected {spec.dtype_name}, got {tensor.dtype}"
        )
    if spec.is_scale:
        if bool((tensor == 255).any()):
            raise FixtureError(f"tensor {name} contains forbidden E8M0 NaN code 255")
    elif tensor.dtype == torch.float8_e4m3fn:
        if not bool(torch.isfinite(e4m3_decode(tensor.view(torch.uint8))).all()):
            raise FixtureError(f"tensor {name} contains non-finite E4M3 codes")
    else:
        if not bool(torch.isfinite(tensor).all()):
            raise FixtureError(f"tensor {name} contains non-finite values")


class _SourceSlicer:
    """Reads and slices a verified source checkpoint for sliced fixtures."""

    def __init__(
        self,
        source_root: Path,
        config: Mapping[str, Any],
        format: str,
        *,
        source_release: str | None = None,
        source_repo: str | None = None,
        source_verify: bool = True,
    ) -> None:
        self.root = Path(source_root)
        self.config = config
        self.format = format
        self.stack = contextlib.ExitStack()
        source_config_path = self.root / "config.json"
        if not source_config_path.is_file():
            raise FixtureError(f"sliced source is missing config.json: {self.root}")
        self.source_config = _load_json_unique(source_config_path)
        if not isinstance(self.source_config, Mapping):
            raise FixtureError("sliced source config.json must be a JSON object")
        stc = self.source_config.get("text_config", self.source_config)
        if not isinstance(stc, Mapping):
            raise FixtureError("sliced source text_config must be a mapping")
        self.source_text = stc
        try:
            self.source_layout = (
                int(stc["loop_prelude_layers"]),
                int(stc["loop_layers"]),
                int(stc["loop_cycles"]),
                int(stc["loop_coda_layers"]),
            )
            self.source_experts = int(stc["n_routed_experts"])
        except (KeyError, TypeError, ValueError) as exc:
            raise FixtureError(f"sliced source config missing loop fields: {exc}") from exc
        if self.source_layout != SOURCE_LAYOUT or self.source_experts != DEFAULT_SOURCE_EXPERTS:
            raise FixtureError(
                "sliced fixture requires the frozen full source layout "
                f"{SOURCE_LAYOUT} with {DEFAULT_SOURCE_EXPERTS} routed experts; got "
                f"layout={self.source_layout}, experts={self.source_experts}"
            )
        self.plan = remap_plan(
            config,
            source_layout=self.source_layout,
            source_experts=self.source_experts,
        )
        self._check_source_roles(config)
        self._check_source_format()
        index_path = self.root / "model.safetensors.index.json"
        if not index_path.is_file():
            raise FixtureError(f"sliced source is missing index: {index_path}")
        self.index = _load_json_unique(index_path)
        weight_map = self.index.get("weight_map") if isinstance(self.index, Mapping) else None
        if not isinstance(weight_map, Mapping):
            raise FixtureError("sliced source index requires a weight_map mapping")
        self.weight_map = weight_map
        self.source_files = sorted(set(weight_map.values()))
        self.requested_files = sorted(
            set(self.source_files) | {"config.json", "model.safetensors.index.json"}
        )
        self._close_source = self.stack.close
        from rl_engine.integrations.common.original_checkpoint import OriginalCheckpointSource

        try:
            self.source = OriginalCheckpointSource(str(self.root), self.stack)
        except Exception as exc:
            self.stack.close()
            raise FixtureError(f"cannot open sliced source index: {exc}") from exc
        self.verified = False
        self.verification: dict[str, Any] = {}
        if source_verify:
            try:
                info = _verify_source_files(
                    self.root,
                    source_release,
                    format=format,
                    names=self.requested_files,
                    repo=source_repo,
                )
            except Exception:
                self.stack.close()
                raise
            if not isinstance(info, Mapping) or info.get("verified") is not True:
                self.stack.close()
                raise FixtureError("row01 verify_files did not verify the sliced source")
            self.verified = True
            self.verification = dict(info)
        else:
            self.verification = {
                "repo": source_repo,
                "release": source_release,
                "revision": None,
                "verified": False,
                "verified_files": [],
            }
        self.source_info: dict[str, Any] = {
            "repo": self.verification.get("repo"),
            "release": self.verification.get("release"),
            "revision": self.verification.get("revision"),
            "format": format,
            "verified": bool(self.verification.get("verified", False)),
            "verified_files": list(self.verification.get("verified_files", [])),
            "requested_files": list(self.requested_files),
            "layer_map": list(self.plan.layer_map),
            "expert_map": list(self.plan.expert_map),
            "source_slot_map": list(self.plan.source_slot_map),
        }
        self.tensor_hashes: dict[str, str] = {}
        self.sliced_source_hashes: dict[str, dict[str, str]] = {}

    def close(self) -> None:
        self._close_source()

    def __enter__(self) -> "_SourceSlicer":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _check_source_roles(self, config: Mapping[str, Any]) -> None:
        tc = text_config(config)
        stc = self.source_text
        source_indexer = stc.get("indexer_types")
        source_mlp = stc.get("mlp_layer_types")
        if not isinstance(source_indexer, Sequence) or len(source_indexer) != (
            self.source_layout[0] + self.source_layout[1] + self.source_layout[3]
        ):
            raise FixtureError(
                "sliced source config requires indexer_types covering all physical layers"
            )
        if not isinstance(source_mlp, Sequence) or len(source_mlp) != len(source_indexer):
            raise FixtureError(
                "sliced source config requires mlp_layer_types covering all physical layers"
            )
        for key in (
            "hidden_size",
            "vocab_size",
            "intermediate_size",
            "moe_intermediate_size",
            "q_lora_rank",
            "kv_lora_rank",
            "qk_nope_head_dim",
            "qk_rope_head_dim",
            "v_head_dim",
            "num_attention_heads",
            "index_n_heads",
            "index_head_dim",
        ):
            if int(stc.get(key, -1)) != int(tc[key]):
                raise FixtureError(
                    f"sliced source {key}={stc.get(key)!r} does not match fixture {tc[key]!r}"
                )
        fixture_indexer = list(tc["indexer_types"])
        fixture_mlp = list(tc["mlp_layer_types"])
        for fixture_layer, source_layer in enumerate(self.plan.layer_map):
            if source_indexer[source_layer] != fixture_indexer[fixture_layer]:
                raise FixtureError(
                    f"sliced source layer {source_layer} indexer type "
                    f"{source_indexer[source_layer]!r} != fixture layer {fixture_layer} "
                    f"type {fixture_indexer[fixture_layer]!r}"
                )
            if source_mlp[source_layer] != fixture_mlp[fixture_layer]:
                raise FixtureError(
                    f"sliced source layer {source_layer} mlp type "
                    f"{source_mlp[source_layer]!r} != fixture layer {fixture_layer} "
                    f"type {fixture_mlp[fixture_layer]!r}"
                )

    def _check_source_format(self) -> None:
        quant = (
            self.source_config.get("quantization_config")
            if isinstance(self.source_config, Mapping)
            else None
        )
        source_format = "mxfp8" if isinstance(quant, Mapping) else "bf16"
        if source_format != self.format:
            raise FixtureError(
                f"sliced mode copies source codes without requantization: source format "
                f"{source_format!r} != target format {self.format!r}"
            )

    def _read_source_tensor(self, source_name: str, *, scale: bool = False) -> torch.Tensor:
        if source_name not in self.weight_map:
            raise FixtureError(f"sliced source index is missing tensor {source_name}")
        try:
            tensor = self.source.get_tensor(source_name)
        except Exception as exc:
            raise FixtureError(f"cannot read sliced source tensor {source_name}: {exc}") from exc
        if not scale and tensor.dtype == torch.uint8 and self.format == "mxfp8":
            tensor = tensor.view(torch.float8_e4m3fn)
        if scale and tensor.dtype != torch.uint8:
            if hasattr(torch, "float8_e8m0fnu") and tensor.dtype == torch.float8_e8m0fnu:
                tensor = tensor.view(torch.uint8)
            else:
                raise FixtureError(
                    f"sliced source scale {source_name} has unsupported dtype {tensor.dtype}"
                )
        return tensor

    def _slice_router_rows(self, name: str, tensor: torch.Tensor, spec: TensorSpec) -> torch.Tensor:
        rows = torch.tensor(self.plan.expert_map, dtype=torch.long)
        if tensor.ndim == 1:
            out = tensor[rows]
        elif tensor.ndim == 2:
            out = tensor.index_select(0, rows)
        else:
            raise FixtureError(f"unexpected router tensor rank for {name}: {tuple(tensor.shape)}")
        return out.contiguous()

    def unit(self, name: str, schema: Mapping[str, TensorSpec]) -> list[tuple[str, torch.Tensor]]:
        spec = schema[name]
        if spec.is_scale:
            raise FixtureError(f"internal error: slicer called for scale entry {name}")
        source_name = fixture_to_source_name(name, self.plan, self.config)
        is_router = name.endswith("mlp.gate.weight") or name.endswith(
            "mlp.gate.e_score_correction_bias"
        )
        out: list[tuple[str, torch.Tensor]] = []
        raw = self._read_source_tensor(source_name)
        raw_sha = tensor_sha256(raw)
        if is_router:
            sliced = self._slice_router_rows(name, raw, spec)
        else:
            sliced = raw.contiguous()
        _check_tensor_against_spec(name, sliced, spec)
        self.tensor_hashes[name] = tensor_sha256(sliced)
        if is_router and raw_sha != self.tensor_hashes[name]:
            self.sliced_source_hashes[name] = {
                "source_name": source_name,
                "source_sha256": raw_sha,
                "slice_sha256": self.tensor_hashes[name],
            }
        out.append((name, sliced))
        if spec.scale_name is not None:
            scale_spec = schema[spec.scale_name]
            source_scale = f"{source_name}_scale_inv"
            scale_raw = self._read_source_tensor(source_scale, scale=True)
            scale = scale_raw.contiguous()
            _check_tensor_against_spec(spec.scale_name, scale, scale_spec)
            scale_sha = tensor_sha256(scale)
            self.tensor_hashes[spec.scale_name] = scale_sha
            if is_router and scale_sha != raw_sha:
                # not expected for router (unquantized), keep guard explicit
                pass
            out.append((spec.scale_name, scale))
        return out

    def finalize_source_info(self) -> dict[str, Any]:
        info = dict(self.source_info)
        info["tensor_hashes"] = dict(sorted(self.tensor_hashes.items()))
        if self.sliced_source_hashes:
            info["sliced_source_hashes"] = dict(sorted(self.sliced_source_hashes.items()))
        return info


_VERIFY_SUCCESS_STATUS = frozenset(
    {"ok", "pass", "passed", "success", "succeeded", "verified", "valid", "true"}
)
_VERIFY_FAILURE_STATUS = frozenset(
    {
        "fail",
        "failed",
        "error",
        "mismatch",
        "missing",
        "invalid",
        "false",
        "blocked",
        "unverified",
        "rejected",
    }
)
_VERIFY_STATUS_KEYS = frozenset(
    {
        "verified",
        "ok",
        "valid",
        "success",
        "status",
        "state",
        "errors",
        "failures",
        "missing",
        "extra",
        "error",
        "reason",
        "message",
        "files",
        "verified_files",
        "release",
        "revision",
        "repo",
        "repository",
        "source_repo",
        "requested_files",
    }
)


def _verify_status_reason(value: Mapping[str, Any]) -> str | None:
    """Return a failure reason if a verify_files result/status mapping is unsuccessful."""
    for key in ("verified", "ok", "valid", "success"):
        if key in value and value[key] is not True:
            return f"{key}={value[key]!r}"
    for key in ("status", "state"):
        if key in value:
            status = value[key]
            normalized = status.strip().lower() if isinstance(status, str) else None
            if normalized not in _VERIFY_SUCCESS_STATUS:
                return f"{key}={status!r}"
    for key in ("errors", "failures", "missing", "extra", "error"):
        if key in value and value[key]:
            return f"{key}={value[key]!r}"
    if any(
        key in value
        for key in (
            "verified",
            "ok",
            "valid",
            "success",
            "status",
            "state",
            "errors",
            "failures",
            "files",
            "verified_files",
        )
    ):
        return None
    # Mapping-style per-file statuses: {filename: bool | status mapping | hash}.
    failed: list[str] = []
    for name, status in value.items():
        if status is False or status is None:
            failed.append(str(name))
            continue
        if isinstance(status, Mapping):
            reason = _verify_status_reason(status) or _verify_entry_reason(status)
            if reason:
                failed.append(f"{name}: {reason}")
        elif isinstance(status, str) and status.lower() in _VERIFY_FAILURE_STATUS:
            failed.append(f"{name}: {status}")
    if failed:
        return "failed entries: " + ", ".join(failed[:5])
    return None


def _verify_entry_reason(entry: Mapping[str, Any]) -> str | None:
    if "error" in entry and entry["error"]:
        return f"error={entry['error']!r}"
    return None


def _interpret_verify_files_result(
    result: Any, names: Sequence[str]
) -> tuple[list[str], str | None]:
    """Interpret row 01 ``verify_files`` return value as (files, failure_reason).

    Supports explicit success/failure booleans, status mappings (``verified`` /
    ``ok`` / ``valid`` / ``success`` / ``errors`` / ``failures``), per-file status
    mappings, lists of verified file names or per-file status entries, and the
    raise-on-failure ``None`` convention.
    """
    fallback = [str(name) for name in names]
    if result is None or result is True:
        return fallback, None
    if result is False:
        return [], "verify_files returned False"
    if isinstance(result, str):
        if result:
            return [result], None
        return [], "verify_files returned an empty string"
    if isinstance(result, Mapping):
        reason = _verify_status_reason(result)
        if reason is not None:
            return [], reason
        explicit = None
        if "files" in result:
            explicit = result["files"]
        elif "verified_files" in result:
            explicit = result["verified_files"]
        if explicit is not None:
            if not isinstance(explicit, (list, tuple, set)) or any(
                not isinstance(item, str) or not item for item in explicit
            ):
                return [], f"invalid verified files list: {explicit!r}"
            return [str(item) for item in explicit], None
        filename_keys = [str(key) for key in result if str(key) not in _VERIFY_STATUS_KEYS]
        if filename_keys:
            return filename_keys, None
        return fallback, None
    if isinstance(result, (list, tuple)):
        files: list[str] = []
        for entry in result:
            if isinstance(entry, str):
                if entry:
                    files.append(entry)
                else:
                    return [], "verify_files returned an empty file entry"
            elif isinstance(entry, Mapping):
                reason = _verify_status_reason(entry)
                if reason is not None:
                    return [], reason
                reason = _verify_entry_reason(entry)
                if reason is not None:
                    return [], reason
                name = entry.get("file") or entry.get("filename") or entry.get("name")
                if isinstance(name, str) and name:
                    files.append(name)
                elif any(key in entry for key in ("verified", "ok", "valid", "success")):
                    continue
                else:
                    return [], f"unrecognized verify_files entry: {entry!r}"
            else:
                return [], f"unrecognized verify_files entry: {entry!r}"
        if not result:
            return [], "verify_files returned an empty result list"
        return files or fallback, None
    return [], f"unrecognized verify_files result type {type(result).__name__}"


def _verify_source_files(
    source_root: Path,
    release: str | None,
    *,
    format: str,
    names: Sequence[str],
    repo: str | None = None,
) -> dict[str, Any]:
    """Verify source files with row 01 ``verify_files``; unavailable -> FixtureError."""
    if _ckpt_id is None or not hasattr(_ckpt_id, "verify_files"):
        raise FixtureError(
            "sliced fixture requires row 01 checkpoint_identity.verify_files "
            "(RFC #1388 PR #1401), which is not available in this base"
        )
    if release is None:
        release = "GLM-5.4-BF16" if format == "bf16" else "GLM-5.4"
    try:
        result = _ckpt_id.verify_files(  # type: ignore[attr-defined]
            Path(source_root), release, names=tuple(names)
        )
    except Exception as exc:
        raise FixtureError(f"row01 verify_files failed for {source_root}: {exc}") from exc
    result_map = result if isinstance(result, Mapping) else {}

    def _result_str(*keys: str) -> str | None:
        for key in keys:
            value = result_map.get(key)
            if isinstance(value, str) and value:
                return value
        return None

    releases = getattr(_ckpt_id, "RELEASES", None)
    release_entry = None
    if isinstance(releases, Mapping):
        entry = releases.get(release)
        if isinstance(entry, Mapping):
            release_entry = entry
    revision = _result_str("revision", "revision_id", "commit")
    if revision is None and isinstance(release_entry, Mapping):
        for key in ("revision", "revision_id", "commit"):
            value = release_entry.get(key)
            if isinstance(value, str) and value:
                revision = value
                break
    repo_value = _result_str("repo", "repository", "source_repo") or repo
    if not isinstance(repo_value, str) or not repo_value:
        if isinstance(release_entry, Mapping):
            for key in ("repo", "repository", "model_id", "repo_id"):
                value = release_entry.get(key)
                if isinstance(value, str) and value:
                    repo_value = value
                    break
    release_value = _result_str("release") or release
    verified_files, failure = _interpret_verify_files_result(result, names)
    if failure is not None:
        raise FixtureError(
            f"row01 verify_files did not verify sliced source {source_root}: {failure}"
        )
    if not verified_files:
        raise FixtureError(f"row01 verify_files reported no verified files for {source_root}")
    requested = [str(name) for name in names]
    verified_set = set(verified_files)
    missing = [name for name in requested if name not in verified_set]
    if missing:
        raise FixtureError(
            f"row01 verify_files did not cover all requested source files for "
            f"{source_root}: missing={missing[:5]}"
        )
    if not isinstance(repo_value, str) or not repo_value:
        raise FixtureError(
            "row01 verify_files did not provide a source repo; pass --source-repo or "
            "return repo from verify_files"
        )
    if not isinstance(revision, str) or not revision:
        raise FixtureError(
            f"row01 verify_files did not provide a source revision for release {release_value!r}"
        )
    if not isinstance(release_value, str) or not release_value:
        raise FixtureError("row01 verify_files did not provide a source release")
    return {
        "repo": repo_value,
        "release": release_value,
        "revision": revision,
        "verified": True,
        "verified_files": verified_files,
    }


def _flush_shard(
    root: Path,
    index: int,
    tensors: Mapping[str, torch.Tensor],
    metadata: Mapping[str, str],
) -> tuple[Path, int, str]:
    from safetensors.torch import save_file

    tmp = root / f".tmp-shard-{index:05d}.safetensors"
    ordered = {name: tensors[name].contiguous() for name in tensors}
    save_file(ordered, str(tmp), metadata=dict(metadata))
    size = tmp.stat().st_size
    digest = _sha256_file(tmp)
    return tmp, size, digest


def _unit_output_bytes(name: str, schema: Mapping[str, TensorSpec]) -> int:
    spec = schema[name]
    total = _numel(spec.shape) * _dtype_itemsize(spec.dtype)
    if spec.scale_name is not None:
        scale_spec = schema[spec.scale_name]
        total += _numel(scale_spec.shape) * _dtype_itemsize(scale_spec.dtype)
    return total


def estimated_synthetic_peak_bytes(
    config: Mapping[str, Any],
    format: str,
    *,
    shard_target_bytes: int = DEFAULT_SHARD_TARGET_BYTES,
) -> int:
    """Conservative tensor-level peak bytes for synthetic streaming generation.

    Models the pre-generation shard flush plus one unit's transient FP32 source,
    MX quantization intermediates, and output tensors. It excludes Python/torch
    process and allocator overhead; the capacity budget reserves 8 GiB total.
    """
    schema = tensor_schema(config, format)
    units = sorted(name for name in schema if not schema[name].is_scale)
    current = 0
    peak = 0
    for name in units:
        spec = schema[name]
        out_bytes = _unit_output_bytes(name, schema)
        if current and current + out_bytes > shard_target_bytes:
            current = 0
        n_elems = _numel(spec.shape)
        fp32_bytes = n_elems * 4
        if format == "mxfp8" and spec.is_qweight:
            if spec.scale_name is None:
                raise FixtureError(f"mxfp8 q-weight missing scale name: {name}")
            scale_bytes = _numel(schema[spec.scale_name].shape)
            # x(fp32) + scaled(fp32) + clamped(fp32) + e4m3 codes + scales.
            provider_peak = fp32_bytes * 3 + n_elems + scale_bytes
        else:
            # fp32 source + bf16 output tensor.
            provider_peak = fp32_bytes + out_bytes
        peak = max(peak, current + provider_peak)
        current += out_bytes
        if current >= shard_target_bytes:
            current = 0
    return peak


def estimated_synthetic_peak_gib(
    config: Mapping[str, Any],
    format: str,
    *,
    shard_target_bytes: int = DEFAULT_SHARD_TARGET_BYTES,
) -> float:
    return estimated_synthetic_peak_bytes(
        config, format, shard_target_bytes=shard_target_bytes
    ) / float(1024**3)


def _write_sharded_fixture(
    root: Path,
    schema: Mapping[str, TensorSpec],
    provider: Callable[[str], list[tuple[str, torch.Tensor]]],
    *,
    metadata: Mapping[str, str],
    shard_target_bytes: int,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Stream tensor units into <= target-size shards; returns index and shard map."""
    if shard_target_bytes <= 0:
        raise FixtureError("shard_target_bytes must be positive")
    units = [name for name in sorted(schema) if not schema[name].is_scale]
    seen_scales: set[str] = set()
    current: dict[str, torch.Tensor] = {}
    current_bytes = 0
    shards_meta: list[dict[str, Any]] = []
    weight_map: dict[str, str] = {}
    total_payload = 0
    tensor_hashes: dict[str, str] = {}

    def flush() -> None:
        nonlocal current, current_bytes
        if not current:
            return
        shard_idx = len(shards_meta)
        tmp, size, digest = _flush_shard(root, shard_idx, current, metadata)
        names = list(current.keys())
        shards_meta.append({"tmp": tmp, "bytes": size, "sha256": digest, "names": names})
        for name in names:
            weight_map[name] = f"model-{shard_idx:05d}-of-00000.safetensors"
        current = {}
        current_bytes = 0

    for name in units:
        # Flush the current shard *before* generating the next unit when the
        # predicted output would cross the target; otherwise a previous ~1.8 GiB
        # BF16 tensor would be pinned while the next FP32 source is generated.
        predicted_bytes = _unit_output_bytes(name, schema)
        if current and current_bytes + predicted_bytes > shard_target_bytes:
            flush()
        pairs = provider(name)
        # Drop any scale entries already yielded via their weight unit.
        filtered: list[tuple[str, torch.Tensor]] = []
        for entry_name, tensor in pairs:
            if entry_name.endswith("_scale_inv"):
                if entry_name in seen_scales:
                    continue
                seen_scales.add(entry_name)
                if entry_name not in schema:
                    raise FixtureError(f"provider emitted unknown scale {entry_name}")
            _check_tensor_against_spec(entry_name, tensor, schema[entry_name])
            tensor_hashes[entry_name] = tensor_sha256(tensor)
            filtered.append((entry_name, tensor.contiguous()))
        if not filtered:
            raise FixtureError(f"provider emitted no tensors for unit {name}")
        unit_bytes = sum(t.numel() * t.element_size() for _, t in filtered)
        if current and current_bytes + unit_bytes > shard_target_bytes:
            flush()
        for entry_name, tensor in filtered:
            current[entry_name] = tensor
            current_bytes += tensor.numel() * tensor.element_size()
        # Drop this unit's local references before the next provider call so a
        # flushed previous unit is not kept alive by pairs/filtered/tensor.
        del pairs, filtered, tensor
        if current_bytes >= shard_target_bytes:
            flush()
    flush()
    if not shards_meta:
        raise FixtureError("fixture schema produced no tensors")
    total_shards = len(shards_meta)
    for idx, meta in enumerate(shards_meta):
        final_name = f"model-{idx:05d}-of-{total_shards:05d}.safetensors"
        final_path = root / final_name
        os.replace(meta["tmp"], final_path)
        meta["filename"] = final_name
        del meta["tmp"]
    for meta in shards_meta:
        for name in meta["names"]:
            weight_map[name] = meta["filename"]
        total_payload += sum(
            (
                schema[name].params * _dtype_itemsize(schema[name].dtype)
                if not schema[name].is_scale
                else _numel(schema[name].shape) * _dtype_itemsize(schema[name].dtype)
            )
            for name in meta["names"]
        )
    expected_entries = {s.name for s in schema.values()}
    if set(tensor_hashes) != expected_entries:
        missing = sorted(expected_entries - set(tensor_hashes))[:5]
        extra = sorted(set(tensor_hashes) - expected_entries)[:5]
        raise FixtureError(f"writer entry mismatch: missing={missing} extra={extra}")
    index_doc = {
        "metadata": {"total_size": int(total_payload), "format": metadata.get("format", "")},
        "weight_map": {name: weight_map[name] for name in sorted(weight_map)},
    }
    index_path = root / "model.safetensors.index.json"
    tmp_index = root / ".tmp-index.json"
    tmp_index.write_text(json.dumps(index_doc, indent=2, sort_keys=True) + "\n")
    os.replace(tmp_index, index_path)
    shard_report = {
        meta["filename"]: {"bytes": int(meta["bytes"]), "sha256": meta["sha256"]}
        for meta in shards_meta
    }
    build_info = {
        "index_doc": index_doc,
        "shards": shard_report,
        "tensors": dict(sorted(tensor_hashes.items())),
        "payload_bytes": int(total_payload),
        "payload_sha256": payload_sha256(tensor_hashes),
    }
    return weight_map, build_info


def _readme_text(manifest: Mapping[str, Any], config: Mapping[str, Any]) -> str:
    provenance = manifest["provenance"]
    marker = "synthetic-v1" if provenance == "synthetic" else "sliced-v1"
    lines = [
        f"# {manifest['fixture_id']} ({manifest['format']})",
        "",
        f"This directory is a generated GLM-5.4 15-layer fixture ({marker}).",
        f"provenance: {provenance}",
        f"seed: {manifest.get('seed')}",
        f"schema_version: {manifest['schema_version']}",
        f"generator_version: {manifest['generator_version']}",
        f"config_sha256: {canonical_sha256(config)}",
        "",
        "Weights are generated artifacts and are never committed to the repository.",
    ]
    if provenance == "synthetic":
        lines.append(
            "These are synthetic weights for plumbing, remap, and loader checks; they are "
            "not official zai-org/GLM-5.4 weights and make no numerical parity claim."
        )
    else:
        lines.append(
            "Weights are sliced from a verified source checkpoint; see fixture_manifest.json "
            "source metadata for the source mapping and verified files."
        )
    return "\n".join(lines) + "\n"


def _build_synthetic_provider(
    schema: Mapping[str, TensorSpec], format: str, seed: int
) -> Callable[[str], list[tuple[str, torch.Tensor]]]:
    def provider(name: str) -> list[tuple[str, torch.Tensor]]:
        spec = schema[name]
        x = generate_logical_fp32(name, spec, seed=seed)
        if format == "mxfp8" and spec.is_qweight:
            weight, scales = quantize_mxfp8_rows(x)
            if spec.scale_name is None:
                raise FixtureError(f"mxfp8 q-weight missing scale name: {name}")
            return [(name, weight), (spec.scale_name, scales)]
        tensor = x.to(torch.bfloat16).contiguous()
        return [(name, tensor)]

    return provider


def write_fixture(
    root: str | Path,
    config: Mapping[str, Any],
    format: str,
    *,
    seed: int = BASE_SEED,
    source: str | Path | None = None,
    source_verify: bool = True,
    source_release: str | None = None,
    source_repo: str | None = None,
    shard_target_bytes: int = DEFAULT_SHARD_TARGET_BYTES,
) -> FixtureManifest:
    """Write a complete fixture directory (config, shards, index, manifest, report)."""
    validate_fixture_config(config, format=format)
    root = Path(root)
    if root.exists():
        if not root.is_dir():
            raise FixtureError(f"fixture output path is not a directory: {root}")
        if any(root.iterdir()):
            raise FixtureError(f"refusing to overwrite non-empty fixture directory: {root}")
    root.mkdir(parents=True, exist_ok=True)
    schema = tensor_schema(config, format)
    stats = schema_stats(config, format)
    # Keep a single metadata key: safetensors serializes metadata maps in
    # nondeterministic hash order when multiple keys are present, which would
    # make shard bytes/hashes unstable across identical builds.
    metadata = {
        "rlk_fixture": "sliced-v1" if source is not None else "synthetic-v1",
    }
    slicer: _SourceSlicer | None = None
    try:
        if source is not None:
            slicer = _SourceSlicer(
                Path(source),
                config,
                format,
                source_release=source_release,
                source_repo=source_repo,
                source_verify=source_verify,
            )
            provider = lambda name: slicer.unit(name, schema)  # noqa: E731
            provenance = "sliced"
            manifest_seed: int | None = None
        else:
            provider = _build_synthetic_provider(schema, format, seed)
            provenance = "synthetic"
            manifest_seed = int(seed)
        _, build_info = _write_sharded_fixture(
            root,
            schema,
            provider,
            metadata=metadata,
            shard_target_bytes=shard_target_bytes,
        )
        source_info = slicer.finalize_source_info() if slicer is not None else None
    finally:
        if slicer is not None:
            slicer.close()
    manifest_data = build_manifest_data(
        config,
        format,
        seed=manifest_seed,
        provenance=provenance,
        source_info=source_info,
    )
    if build_info["payload_bytes"] != stats.payload_bytes:
        raise FixtureError(
            f"written payload {build_info['payload_bytes']} != schema payload {stats.payload_bytes}"
        )
    manifest_path = root / "fixture_manifest.json"
    manifest_path.write_text(json.dumps(manifest_data, indent=2, sort_keys=True) + "\n")
    report = {
        "schema": REPORT_SCHEMA_VERSION,
        "fixture_id": manifest_data["fixture_id"],
        "format": format,
        "provenance": provenance,
        "seed": manifest_seed,
        "config_sha256": manifest_data["config_sha256"],
        "schema_sha256": manifest_data["schema_sha256"],
        "payload_bytes": build_info["payload_bytes"],
        "payload_sha256": build_info["payload_sha256"],
        "shards": build_info["shards"],
        "tensors": build_info["tensors"],
    }
    (root / "fixture_build_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    (root / "config.json").write_text(json.dumps(dict(config), indent=2, sort_keys=True) + "\n")
    (root / "README.md").write_text(_readme_text(manifest_data, config))
    return FixtureManifest(path=manifest_path, data=manifest_data)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


class FixtureArchive:
    """Lazy ``name -> tensor`` view of a fixture directory (CPU-only)."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self._stack = contextlib.ExitStack()
        self.config: dict[str, Any] = _load_json_unique(self.root / "config.json")
        self.format = validate_fixture_config(self.config)
        self.schema = tensor_schema(self.config, self.format)
        self.manifest = FixtureManifest(
            path=self.root / "fixture_manifest.json",
            data=_load_manifest_checked(self.root, self.config, self.format, self.schema),
        )
        self._index = _load_index_checked(self.root, self.schema)
        self._weight_map: dict[str, str] = self._index["weight_map"]
        from rl_engine.integrations.common.original_checkpoint import OriginalCheckpointSource

        try:
            self._source = OriginalCheckpointSource(str(self.root), self._stack)
        except Exception as exc:
            self._stack.close()
            raise FixtureError(f"cannot open fixture index at {self.root}: {exc}") from exc

    def close(self) -> None:
        self._stack.close()

    def __enter__(self) -> "FixtureArchive":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._weight_map))

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys())

    def __len__(self) -> int:
        return len(self._weight_map)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._weight_map

    def __getitem__(self, name: str) -> torch.Tensor:
        return self.tensor(name)

    def _require_spec(self, name: str) -> TensorSpec:
        if name not in self.schema:
            raise KeyError(name)
        return self.schema[name]

    def tensor(self, name: str) -> torch.Tensor:
        spec = self._require_spec(name)
        try:
            value = self._source.get_tensor(name)
        except KeyError:
            raise
        except Exception as exc:
            raise FixtureError(f"cannot read fixture tensor {name}: {exc}") from exc
        _check_tensor_against_spec(name, value, spec)
        return value

    def get_slice(self, name: str) -> Any:
        spec = self._require_spec(name)
        try:
            handle = self._source.get_slice(name)
        except Exception as exc:
            raise FixtureError(f"cannot open fixture slice {name}: {exc}") from exc
        shape = tuple(handle.get_shape())
        if shape != tuple(spec.shape):
            raise FixtureError(
                f"tensor {name} shape mismatch: expected {tuple(spec.shape)}, got {shape}"
            )
        return handle

    def shape(self, name: str) -> tuple[int, ...]:
        spec = self._require_spec(name)
        try:
            shape = tuple(self._source.shape(name))
        except Exception as exc:
            raise FixtureError(f"cannot read fixture shape for {name}: {exc}") from exc
        if shape != tuple(spec.shape):
            raise FixtureError(
                f"tensor {name} shape mismatch: expected {tuple(spec.shape)}, got {shape}"
            )
        return shape

    def dequantized_bf16(self, name: str) -> torch.Tensor:
        spec = self._require_spec(name)
        if spec.is_scale:
            raise FixtureError(f"{name} is a scale tensor, not a weight")
        raw = self.tensor(name)
        if not spec.quantized:
            if raw.dtype != torch.bfloat16:
                raise FixtureError(
                    f"non-quantized fixture tensor {name} has dtype {raw.dtype}, expected bf16"
                )
            return raw
        if spec.scale_name is None:
            raise FixtureError(f"quantized tensor {name} is missing its scale name")
        scale = self.tensor(spec.scale_name)
        fp32 = dequantize_mxfp8_rows(raw, scale)
        return fp32.to(torch.bfloat16)


def _load_manifest_checked(
    root: Path,
    config: Mapping[str, Any],
    format: str,
    schema: Mapping[str, TensorSpec],
) -> dict[str, Any]:
    manifest_path = root / "fixture_manifest.json"
    if not manifest_path.is_file():
        raise FixtureError(f"missing fixture_manifest.json in {root}")
    raw = _load_json_unique(manifest_path)
    if not isinstance(raw, Mapping):
        raise FixtureError("fixture_manifest.json must contain a JSON object")
    data = dict(raw)
    required = (
        "schema_version",
        "generator_version",
        "fixture_id",
        "format",
        "provenance",
        "synthetic",
        "seed",
        "seed_policy",
        "config_sha256",
        "schema_sha256",
        "layout",
        "source_layout",
        "source_experts",
        "num_layers",
        "num_slots",
        "n_routed_experts",
        "indexer_types",
        "mlp_layer_types",
        "layer_map",
        "expert_map",
        "source_slot_map",
        "slots",
        "slots_sha256",
        "gate_name_map",
        "tensor_counts",
        "params",
        "payload_bytes",
        "format_spec",
    )
    for key in required:
        if key not in data:
            raise FixtureError(f"fixture_manifest.json missing required key {key!r}")

    def _m_str(key: str) -> str:
        value = data[key]
        if not isinstance(value, str):
            raise FixtureError(f"manifest {key} must be a string")
        return value

    def _m_int(key: str) -> int:
        value = data[key]
        if isinstance(value, bool) or not isinstance(value, int):
            raise FixtureError(f"manifest {key} must be an integer")
        return int(value)

    def _m_int_list(key: str) -> list[int]:
        value = data[key]
        if not isinstance(value, (list, tuple)) or any(
            isinstance(item, bool) or not isinstance(item, int) for item in value
        ):
            raise FixtureError(f"manifest {key} must be a list of integers")
        return [int(item) for item in value]

    def _m_str_list(key: str) -> list[str]:
        value = data[key]
        if not isinstance(value, (list, tuple)) or any(not isinstance(item, str) for item in value):
            raise FixtureError(f"manifest {key} must be a list of strings")
        return [str(item) for item in value]

    schema_version = _m_str("schema_version")
    generator_version = _m_str("generator_version")
    fixture_id_value = _m_str("fixture_id")
    format_value = _m_str("format")
    provenance = _m_str("provenance")
    seed_policy = _m_str("seed_policy")
    config_sha = _m_str("config_sha256")
    schema_sha = _m_str("schema_sha256")
    slots_sha = _m_str("slots_sha256")
    source_experts = _m_int("source_experts")
    num_layers_value = _m_int("num_layers")
    num_slots_value = _m_int("num_slots")
    n_routed_experts = _m_int("n_routed_experts")
    params_value = _m_int("params")
    payload_bytes_value = _m_int("payload_bytes")
    layout_values = _m_int_list("layout")
    source_layout_values = _m_int_list("source_layout")
    indexer_types_values = _m_str_list("indexer_types")
    mlp_types_values = _m_str_list("mlp_layer_types")
    layer_map_values = _m_int_list("layer_map")
    expert_map_values = _m_int_list("expert_map")
    source_slot_map_values = _m_int_list("source_slot_map")
    if not isinstance(data["slots"], (list, tuple)):
        raise FixtureError("manifest slots must be a list")
    if not isinstance(data["tensor_counts"], Mapping):
        raise FixtureError("manifest tensor_counts must be a mapping")
    if not isinstance(data["gate_name_map"], Mapping):
        raise FixtureError("manifest gate_name_map must be a mapping")
    if not isinstance(data["format_spec"], Mapping):
        raise FixtureError("manifest format_spec must be a mapping")
    if not isinstance(data["synthetic"], bool):
        raise FixtureError("manifest synthetic flag must be a boolean")

    if schema_version != SCHEMA_VERSION:
        raise FixtureError(
            f"unsupported fixture schema_version {schema_version!r}; expected {SCHEMA_VERSION!r}"
        )
    if generator_version != GENERATOR_VERSION:
        raise FixtureError(
            f"unexpected generator_version {generator_version!r}; expected {GENERATOR_VERSION!r}"
        )
    if format_value != format:
        raise FixtureError(f"manifest format {format_value!r} != config format {format!r}")
    if provenance not in ("synthetic", "sliced"):
        raise FixtureError(f"invalid manifest provenance {provenance!r}")
    if data["synthetic"] != (provenance == "synthetic"):
        raise FixtureError("manifest synthetic flag disagrees with provenance")
    expected_seed_policy = SEED_POLICY if provenance == "synthetic" else "not_applicable_sliced"
    if seed_policy != expected_seed_policy:
        raise FixtureError("manifest seed_policy does not match provenance")
    if provenance == "synthetic":
        if not isinstance(data["seed"], int) or isinstance(data["seed"], bool):
            raise FixtureError("synthetic manifest seed must be an integer")
        if "source" in data:
            raise FixtureError("synthetic manifest must not contain a source block")
    else:
        if data["seed"] is not None:
            raise FixtureError("sliced manifest seed must be null")
        _validate_sliced_source_block(data, schema, format, root, None)
    if layout_values != list(_slot_layout(config)):
        raise FixtureError("manifest layout does not match config loop layout")
    if source_layout_values != list(SOURCE_LAYOUT):
        raise FixtureError("manifest source_layout does not match frozen full layout")
    if source_experts != DEFAULT_SOURCE_EXPERTS:
        raise FixtureError("manifest source_experts does not match frozen 256 experts")
    if num_layers_value != int(text_config(config)["num_hidden_layers"]):
        raise FixtureError("manifest num_layers does not match config")
    if num_slots_value != num_slots(config):
        raise FixtureError("manifest num_slots does not match config")
    if n_routed_experts != int(text_config(config)["n_routed_experts"]):
        raise FixtureError("manifest n_routed_experts does not match config")
    if indexer_types_values != list(text_config(config)["indexer_types"]):
        raise FixtureError("manifest indexer_types does not match config")
    if mlp_types_values != list(text_config(config)["mlp_layer_types"]):
        raise FixtureError("manifest mlp_layer_types does not match config")
    if config_sha != canonical_sha256(config):
        raise FixtureError("manifest config_sha256 does not match config.json")
    if schema_sha != schema_sha256(config, format):
        raise FixtureError("manifest schema_sha256 does not match tensor schema")
    if fixture_id_value != fixture_id(config):
        raise FixtureError(
            f"manifest fixture_id {fixture_id_value!r} != expected {fixture_id(config)!r}"
        )
    stats = schema_stats(config, format)
    expected_counts = {
        "logical": stats.logical_tensors,
        "q_weight": stats.q_weight_tensors,
        "unquantized": stats.unquantized_tensors,
        "scale": stats.scale_tensors,
        "entries": stats.entry_count,
    }
    if data["tensor_counts"] != expected_counts:
        raise FixtureError(
            f"manifest tensor_counts {data['tensor_counts']} != expected {expected_counts}"
        )
    if params_value != stats.params:
        raise FixtureError(f"manifest params {params_value} != expected {stats.params}")
    if payload_bytes_value != stats.payload_bytes:
        raise FixtureError(
            f"manifest payload_bytes {payload_bytes_value} != expected {stats.payload_bytes}"
        )
    expected_plan = remap_plan(config)
    if layer_map_values != list(expected_plan.layer_map):
        raise FixtureError("manifest layer_map does not match deterministic remap")
    if expert_map_values != list(expected_plan.expert_map):
        raise FixtureError("manifest expert_map does not match deterministic remap")
    if source_slot_map_values != list(expected_plan.source_slot_map):
        raise FixtureError("manifest source_slot_map does not match deterministic remap")
    records = reference_slot_records(config)
    try:
        manifest_records = rows_to_slot_records(data["slots"])
    except (TypeError, ValueError, KeyError) as exc:
        raise FixtureError(f"manifest slots are malformed: {exc}") from exc
    validate_slot_records(manifest_records, config)
    if list(manifest_records) != list(records):
        raise FixtureError("manifest slot rows do not match reference slot records")
    if slots_sha != slots_sha256(records):
        raise FixtureError("manifest slots_sha256 does not match reference slots")
    if data["gate_name_map"] != expected_gate_name_map(config):
        raise FixtureError("manifest gate_name_map does not match config gate aliases")
    if data["format_spec"] != _format_summary(config, format):
        raise FixtureError("manifest format_spec does not match schema summary")
    return data


def _load_index_checked(root: Path, schema: Mapping[str, TensorSpec]) -> dict[str, Any]:
    index_path = root / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FixtureError(f"missing model.safetensors.index.json in {root}")
    index = _load_json_unique(index_path)
    if not isinstance(index, Mapping):
        raise FixtureError("model.safetensors.index.json must contain a JSON object")
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, Mapping):
        raise FixtureError("model.safetensors.index.json requires weight_map")
    for name, filename in weight_map.items():
        if (
            not isinstance(name, str)
            or not isinstance(filename, str)
            or Path(filename).name != filename
            or not filename.endswith(".safetensors")
        ):
            raise FixtureError(f"invalid index entry {name!r} -> {filename!r}")
    expected = set(schema)
    actual = set(weight_map)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise FixtureError(
            f"index weight_map does not match schema: missing={missing[:5]} extra={extra[:5]}"
        )
    referenced = set(weight_map.values())
    for filename in sorted(referenced):
        if not (root / filename).is_file():
            raise FixtureError(f"index references missing shard: {filename}")
    present = {path.name for path in root.glob("*.safetensors")}
    extra_shards = sorted(present - referenced)
    if extra_shards:
        raise FixtureError(f"unreferenced shard files present: {extra_shards}")
    meta = index.get("metadata")
    if not isinstance(meta, Mapping) or "total_size" not in meta:
        raise FixtureError("index metadata requires total_size")
    if int(meta["total_size"]) != sum(
        _numel(spec.shape) * _dtype_itemsize(spec.dtype) for spec in schema.values()
    ):
        raise FixtureError("index metadata.total_size does not match schema payload")
    return dict(index)


def load_fixture(root: str | Path) -> FixtureArchive:
    """Lazily open and metadata-validate a fixture directory."""
    return FixtureArchive(root)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FixtureReport:
    root: Path
    fixture_id: str
    format: str
    provenance: str
    logical_tensors: int
    scale_tensors: int
    entry_count: int
    params: int
    payload_bytes: int
    slots_checked: int
    scales_mapped: int | None
    report_verified: bool
    checks: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "root": str(self.root),
            "fixture_id": self.fixture_id,
            "format": self.format,
            "provenance": self.provenance,
            "logical_tensors": self.logical_tensors,
            "scale_tensors": self.scale_tensors,
            "entry_count": self.entry_count,
            "params": self.params,
            "payload_bytes": self.payload_bytes,
            "slots_checked": self.slots_checked,
            "scales_mapped": self.scales_mapped,
            "report_verified": self.report_verified,
            "checks": list(self.checks),
        }


@dataclass(frozen=True)
class RoundtripReport:
    root: Path
    out: Path
    format: str
    entries_compared: int
    bitwise_equal: bool
    payload_sha256_source: str
    payload_sha256_out: str
    checks: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "root": str(self.root),
            "out": str(self.out),
            "format": self.format,
            "entries_compared": self.entries_compared,
            "bitwise_equal": self.bitwise_equal,
            "payload_sha256_source": self.payload_sha256_source,
            "payload_sha256_out": self.payload_sha256_out,
            "checks": list(self.checks),
        }


def _check_readme(root: Path, provenance: str) -> None:
    readme = root / "README.md"
    if not readme.is_file():
        raise FixtureError(f"missing fixture README.md in {root}")
    text = readme.read_text().lower()
    if provenance == "synthetic" and "synthetic" not in text:
        raise FixtureError("synthetic fixture README must mark synthetic provenance")
    if provenance == "sliced" and "sliced" not in text:
        raise FixtureError("sliced fixture README must mark sliced provenance")


def _check_shard_metadata(
    root: Path, index: Mapping[str, Any], format: str, provenance: str
) -> None:
    from safetensors import safe_open

    expected_marker = "synthetic-v1" if provenance == "synthetic" else "sliced-v1"
    shards = sorted(set(index["weight_map"].values()))
    for filename in shards:
        try:
            with safe_open(str(root / filename), framework="pt") as handle:
                metadata = handle.metadata() or {}
        except Exception as exc:
            raise FixtureError(f"cannot open shard {filename}: {exc}") from exc
        if metadata.get("rlk_fixture") != expected_marker:
            raise FixtureError(
                f"shard {filename} rlk_fixture metadata {metadata.get('rlk_fixture')!r} "
                f"!= {expected_marker!r}"
            )


def _validate_sliced_source_block(
    manifest: Mapping[str, Any],
    schema: Mapping[str, TensorSpec],
    format: str,
    root: Path,
    tensor_hashes: Mapping[str, str] | None,
) -> None:
    source = manifest.get("source")
    if not isinstance(source, Mapping):
        raise FixtureError("sliced fixture manifest requires a source block")
    if source.get("verified") is not True:
        raise FixtureError("sliced fixture requires source.verified=true from row 01 verify_files")
    for key in (
        "repo",
        "release",
        "revision",
        "layer_map",
        "expert_map",
        "source_slot_map",
        "verified_files",
        "requested_files",
        "format",
    ):
        if key not in source:
            raise FixtureError(f"sliced source metadata missing {key!r}")
    for key in ("repo", "release", "revision"):
        value = source[key]
        if not isinstance(value, str) or not value:
            raise FixtureError(f"sliced source {key} must be a non-empty string")
    verified_files = source["verified_files"]
    if (
        not isinstance(verified_files, list)
        or not verified_files
        or any(not isinstance(item, str) or not item for item in verified_files)
    ):
        raise FixtureError("sliced source verified_files must be a non-empty list of names")
    requested_files = source["requested_files"]
    if (
        not isinstance(requested_files, list)
        or not requested_files
        or any(not isinstance(item, str) or not item for item in requested_files)
    ):
        raise FixtureError("sliced source requested_files must be a non-empty list of names")
    missing_verified = [name for name in requested_files if name not in set(verified_files)]
    if missing_verified:
        raise FixtureError(
            "sliced source verified_files does not cover requested_files: "
            f"missing={missing_verified[:5]}"
        )
    if source["format"] != format:
        raise FixtureError(
            f"sliced source format {source['format']!r} != fixture format {format!r}"
        )
    if list(source["layer_map"]) != list(manifest["layer_map"]):
        raise FixtureError("sliced source layer_map disagrees with manifest layer_map")
    if list(source["expert_map"]) != list(manifest["expert_map"]):
        raise FixtureError("sliced source expert_map disagrees with manifest expert_map")
    if list(source["source_slot_map"]) != list(manifest["source_slot_map"]):
        raise FixtureError("sliced source source_slot_map disagrees with manifest")
    hashes = source.get("tensor_hashes")
    if not isinstance(hashes, Mapping):
        raise FixtureError("sliced source metadata requires tensor_hashes")
    expected_names = set(schema)
    if set(hashes) != expected_names:
        raise FixtureError(
            "sliced source tensor_hashes must cover exactly the fixture entries: "
            f"missing={sorted(expected_names - set(hashes))[:5]} "
            f"extra={sorted(set(hashes) - expected_names)[:5]}"
        )
    if tensor_hashes is not None:
        for name, digest in tensor_hashes.items():
            if hashes.get(name) != digest:
                raise FixtureError(
                    f"sliced source tensor hash mismatch for {name}: "
                    f"manifest {hashes.get(name)!r} != actual {digest!r}"
                )
    sliced = source.get("sliced_source_hashes")
    if sliced is not None and not isinstance(sliced, Mapping):
        raise FixtureError("sliced source sliced_source_hashes must be a mapping")
    for name, info in (sliced or {}).items():
        if name not in schema or not isinstance(info, Mapping):
            raise FixtureError(f"invalid sliced_source_hashes entry {name!r}")
        if tensor_hashes is not None and info.get("slice_sha256") != tensor_hashes.get(name):
            raise FixtureError(f"sliced source slice hash mismatch for {name}")
    if not (root / "fixture_build_report.json").is_file() and not tensor_hashes:
        # Report presence is checked separately when hashes are required.
        pass


def validate_fixture(
    root: str | Path,
    *,
    check_weights: bool = True,
    require_hashes: bool = True,
) -> FixtureReport:
    """Validate a fixture directory; raises FixtureError on any failure."""
    root = Path(root)
    archive = load_fixture(root)
    with archive:
        config = archive.config
        format = archive.format
        manifest = dict(archive.manifest.data)
        schema = archive.schema
        stats = schema_stats(config, format)
        checks: list[str] = ["config", "manifest", "schema", "remap", "slots"]

        # Manifest must match the deterministic builder for its provenance.
        provenance = str(manifest["provenance"])
        if provenance == "synthetic":
            expected_manifest = build_manifest_data(
                config, format, seed=manifest["seed"], provenance="synthetic"
            )
            if manifest != expected_manifest:
                diffs = _dict_diffs(expected_manifest, manifest)
                raise FixtureError(
                    "manifest does not match deterministic synthetic manifest: "
                    + ("; ".join(diffs[:5]) if diffs else "mismatch")
                )
        else:
            base_manifest = build_manifest_data(
                config, format, seed=None, provenance="sliced", source_info=manifest.get("source")
            )
            if {k: v for k, v in manifest.items() if k != "source"} != {
                k: v for k, v in base_manifest.items() if k != "source"
            }:
                diffs = _dict_diffs(
                    {k: v for k, v in base_manifest.items() if k != "source"},
                    {k: v for k, v in manifest.items() if k != "source"},
                )
                raise FixtureError(
                    "manifest does not match deterministic sliced manifest: "
                    + ("; ".join(diffs[:5]) if diffs else "mismatch")
                )
        _check_readme(root, provenance)
        _check_shard_metadata(root, archive._index, format, provenance)

        # Remap invariants and row03 cross-check.
        plan = remap_plan(config)
        validate_remap_plan(
            plan,
            config,
            source_layout=tuple(manifest["source_layout"]),
            source_experts=int(manifest["source_experts"]),
        )
        records = reference_slot_records(config)
        compat_records = compat_build_slot_records(config)
        if list(compat_records) != list(records):
            raise FixtureError("compat slot records disagree with independent reference")
        active_records = build_slot_records(config)
        if list(active_records) != list(records):
            raise FixtureError("active slot records disagree with independent reference")
        validate_slot_records(active_records, config)
        checks.append("row03_cross_check")

        # MXFP8 metadata: modules_to_not_convert and scale naming.
        scales_mapped: int | None = None
        if format == "mxfp8":
            expanded = expand_modules_to_not_convert(config, format="mxfp8")
            if len(expanded) != 109:
                raise FixtureError(
                    f"modules_to_not_convert must expand to 109 tensors, got {len(expanded)}"
                )
            checks.append("modules_to_not_convert")

        logical_names = [name for name in sorted(schema) if not schema[name].is_scale]
        verify_weights_records(active_records, logical_names)
        checks.append("weights")

        report_path = root / "fixture_build_report.json"
        report: dict[str, Any] | None = None
        report_shards: Mapping[str, Any] | None = None
        if require_hashes:
            if not report_path.is_file():
                raise FixtureError(
                    "fixture_build_report.json is required for hash verification "
                    "(15-layer/full fixtures must not pass without a report; "
                    "pass require_hashes=False to skip)"
                )
            report_raw = _load_json_unique(report_path)
            if not isinstance(report_raw, Mapping):
                raise FixtureError("fixture_build_report.json must contain a JSON object")
            report = dict(report_raw)
            if report.get("schema") != REPORT_SCHEMA_VERSION:
                raise FixtureError(f"unexpected build report schema {report.get('schema')!r}")
            for key, expected in (
                ("fixture_id", manifest["fixture_id"]),
                ("format", format),
                ("provenance", provenance),
                ("seed", manifest["seed"]),
                ("config_sha256", manifest["config_sha256"]),
                ("schema_sha256", manifest["schema_sha256"]),
            ):
                if report.get(key) != expected:
                    raise FixtureError(f"build report {key} {report.get(key)!r} != {expected!r}")
            if int(report.get("payload_bytes", -1)) != stats.payload_bytes:
                raise FixtureError(
                    f"build report payload_bytes {report.get('payload_bytes')} != "
                    f"{stats.payload_bytes}"
                )
            report_shards = report.get("shards")
            if not isinstance(report_shards, Mapping):
                raise FixtureError("build report requires shards mapping")
            referenced_shards = sorted(set(archive._weight_map.values()))
            if sorted(report_shards) != referenced_shards:
                raise FixtureError(
                    f"build report shards {sorted(report_shards)} != index shards "
                    f"{referenced_shards}"
                )
            for filename, meta in report_shards.items():
                if not isinstance(meta, Mapping):
                    raise FixtureError(f"build report shard entry malformed: {filename}")

        tensor_hashes: dict[str, str] | None = {} if (require_hashes and check_weights) else None
        if check_weights:
            report_tensors: Mapping[str, Any] | None = None
            if report is not None and "tensors" in report:
                if not isinstance(report["tensors"], Mapping):
                    raise FixtureError("build report tensors must be a mapping")
                report_tensors = report["tensors"]
                expected_names = set(schema)
                if set(report_tensors) != expected_names:
                    raise FixtureError(
                        "build report tensor hashes do not cover schema: "
                        f"missing={sorted(expected_names - set(report_tensors))[:5]} "
                        f"extra={sorted(set(report_tensors) - expected_names)[:5]}"
                    )
            for name in sorted(schema):
                tensor = archive.tensor(name)
                if tensor_hashes is not None:
                    digest = tensor_sha256(tensor)
                    tensor_hashes[name] = digest
                    if report_tensors is not None:
                        reported = report_tensors.get(name)
                        if reported != digest:
                            raise FixtureError(
                                f"tensor {name} sha256 mismatch: report {reported!r} "
                                f"!= actual {digest!r}"
                            )
            if report is not None:
                if report_tensors is None:
                    if "payload_sha256" in report:
                        # Cannot recompute per-tensor digest without hashes; reject
                        # a report that claims a summary it cannot substantiate.
                        raise FixtureError("build report payload_sha256 requires per-tensor hashes")
                else:
                    if report.get("payload_sha256") != payload_sha256(
                        {k: str(v) for k, v in report_tensors.items()}
                    ):
                        raise FixtureError("build report payload_sha256 mismatch")
                    if tensor_hashes is not None:
                        if payload_sha256(tensor_hashes) != report.get("payload_sha256"):
                            raise FixtureError("fixture payload_sha256 does not match build report")
                checks.append("hashes")
            if format == "mxfp8":
                mapping = map_scales(root)
                expected_qweights = {s.name for s in schema.values() if s.is_qweight}
                if set(mapping) != expected_qweights:
                    raise FixtureError(
                        f"map_scales returned {len(mapping)} entries; expected "
                        f"{len(expected_qweights)}"
                    )
                for weight, scale in mapping.items():
                    if scale != f"{weight}_scale_inv":
                        raise FixtureError(f"map_scales maps {weight} to unexpected scale {scale}")
                scales_mapped = len(mapping)
                checks.append("scales")
            else:
                if any(name.endswith("_scale_inv") for name in archive._weight_map):
                    raise FixtureError("bf16 fixture must not contain _scale_inv tensors")
                checks.append("no_scales")
        else:
            if format == "mxfp8":
                mapping = map_scales(root)
                expected_qweights = {s.name for s in schema.values() if s.is_qweight}
                if set(mapping) != expected_qweights:
                    raise FixtureError("map_scales mismatch")
                scales_mapped = len(mapping)
                checks.append("scales")
        if report_shards is not None:
            for filename, meta in report_shards.items():
                path = root / filename
                if int(meta.get("bytes", -1)) != path.stat().st_size:
                    raise FixtureError(
                        f"shard {filename} size {path.stat().st_size} != report {meta.get('bytes')}"
                    )
                actual_sha = _sha256_file(path)
                if meta.get("sha256") != actual_sha:
                    raise FixtureError(
                        f"shard {filename} sha256 mismatch: report {meta.get('sha256')} "
                        f"!= actual {actual_sha}"
                    )
        if provenance == "sliced":
            _validate_sliced_source_block(manifest, schema, format, root, tensor_hashes)
            checks.append("source")
        return FixtureReport(
            root=root,
            fixture_id=str(manifest["fixture_id"]),
            format=format,
            provenance=provenance,
            logical_tensors=stats.logical_tensors,
            scale_tensors=stats.scale_tensors,
            entry_count=stats.entry_count,
            params=stats.params,
            payload_bytes=stats.payload_bytes,
            slots_checked=len(records),
            scales_mapped=scales_mapped,
            report_verified=bool(require_hashes and check_weights and report is not None),
            checks=tuple(checks),
        )


# ---------------------------------------------------------------------------
# Round-trip
# ---------------------------------------------------------------------------


def _write_fixture_from_tensors(
    root: Path,
    archive: FixtureArchive,
    *,
    shard_target_bytes: int = DEFAULT_SHARD_TARGET_BYTES,
) -> None:
    if root.exists():
        if not root.is_dir():
            raise FixtureError(f"roundtrip output is not a directory: {root}")
        if any(root.iterdir()):
            raise FixtureError(f"refusing to overwrite non-empty directory: {root}")
    root.mkdir(parents=True, exist_ok=True)
    schema = archive.schema
    manifest = dict(archive.manifest.data)
    provenance = str(manifest["provenance"])
    metadata = {
        "rlk_fixture": "sliced-v1" if provenance == "sliced" else "synthetic-v1",
    }

    def provider(name: str) -> list[tuple[str, torch.Tensor]]:
        spec = schema[name]
        tensor = archive.tensor(name)
        if spec.scale_name is not None:
            scale_name = spec.scale_name
            scale = archive.tensor(scale_name)
            return [(name, tensor), (scale_name, scale)]
        return [(name, tensor)]

    _, build_info = _write_sharded_fixture(
        root,
        schema,
        provider,
        metadata=metadata,
        shard_target_bytes=shard_target_bytes,
    )
    (root / "config.json").write_text(json.dumps(archive.config, indent=2, sort_keys=True) + "\n")
    (root / "fixture_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    report = {
        "schema": REPORT_SCHEMA_VERSION,
        "fixture_id": manifest["fixture_id"],
        "format": archive.format,
        "provenance": provenance,
        "seed": manifest.get("seed"),
        "config_sha256": manifest["config_sha256"],
        "schema_sha256": manifest["schema_sha256"],
        "payload_bytes": build_info["payload_bytes"],
        "payload_sha256": build_info["payload_sha256"],
        "shards": build_info["shards"],
        "tensors": build_info["tensors"],
    }
    (root / "fixture_build_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    (root / "README.md").write_text(_readme_text(manifest, archive.config))


def roundtrip_fixture(
    root: str | Path,
    out: str | Path,
    *,
    shard_target_bytes: int = DEFAULT_SHARD_TARGET_BYTES,
) -> RoundtripReport:
    """Load, re-save, reload, and compare every tensor bitwise."""
    root = Path(root)
    out = Path(out)
    src = load_fixture(root)
    with src:
        src_report_path = root / "fixture_build_report.json"
        if not src_report_path.is_file():
            raise FixtureError("roundtrip requires fixture_build_report.json for comparison")
        src_report = _load_json_unique(src_report_path)
        if not isinstance(src_report, Mapping):
            raise FixtureError("invalid source build report")
        _write_fixture_from_tensors(
            out,
            src,
            shard_target_bytes=shard_target_bytes,
        )
        dst = load_fixture(out)
        with dst:
            if set(src.keys()) != set(dst.keys()):
                raise FixtureError("roundtrip key set mismatch")
            for name in src.keys():
                a = src.tensor(name)
                b = dst.tensor(name)
                if not tensors_bitwise_equal(a, b):
                    raise FixtureError(f"roundtrip tensor mismatch for {name}")
            entries = len(src.keys())
            format = src.format
    out_report_path = out / "fixture_build_report.json"
    out_report = _load_json_unique(out_report_path)
    if not isinstance(out_report, Mapping):
        raise FixtureError("invalid roundtrip build report")
    src_payload = str(src_report.get("payload_sha256"))
    out_payload = str(out_report.get("payload_sha256"))
    if src_payload != out_payload:
        raise FixtureError(f"roundtrip payload_sha256 mismatch: {src_payload} != {out_payload}")
    validate_fixture(out)
    return RoundtripReport(
        root=root,
        out=out,
        format=format,
        entries_compared=entries,
        bitwise_equal=True,
        payload_sha256_source=src_payload,
        payload_sha256_out=out_payload,
        checks=("load", "write", "reload", "bitwise_tensors", "payload_sha256", "validate"),
    )


# ---------------------------------------------------------------------------
# Golden helpers
# ---------------------------------------------------------------------------


def tiny_golden_hashes(seed: int = BASE_SEED) -> dict[str, Any]:
    """Compute the committed tiny fixture golden summaries for both formats."""
    formats: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="glm54-tiny-golden-") as tmp:
        base = Path(tmp)
        for fmt in ("bf16", "mxfp8"):
            config = fixture_config(format=fmt, tiny=True)
            root = base / fmt
            manifest = write_fixture(root, config, fmt, seed=seed)
            report = _load_json_unique(root / "fixture_build_report.json")
            if not isinstance(report, Mapping):
                raise FixtureError("invalid tiny build report")
            formats[fmt] = {
                "fixture_id": manifest.fixture_id,
                "config_sha256": manifest.config_sha256,
                "schema_sha256": manifest.schema_sha256,
                "manifest_sha256": canonical_sha256(manifest.as_dict()),
                "payload_bytes": manifest.payload_bytes,
                "payload_sha256": report["payload_sha256"],
                "shards": report["shards"],
            }
    return {
        "schema_version": SCHEMA_VERSION,
        "generator_version": GENERATOR_VERSION,
        "seed": seed,
        "formats": formats,
    }
