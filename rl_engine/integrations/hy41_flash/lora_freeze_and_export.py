# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Frozen base/Engram audit and unmerged PEFT LoRA export for Hy4.1-flash I2 (RFC #1408 row 24).

Enforces the P0 Hy4.1-flash LoRA training invariants:
1. All base weights, embeddings, LM head, iHC gates, IndexPool indexers, MoE routers,
   and Engram tables/projections are strictly frozen (``requires_grad=False``) and absent
   from every optimizer parameter group.
2. Only canonical release-named unmerged LoRA ``A`` / ``B`` weights are trainable and
   exported — never merged base weights or ``modules_to_save``.
3. Exported PEFT artifacts (``adapter_config.json`` + ``adapter_model.safetensors`` +
   ``adapter_manifest.json``) produce the exact same SHA-256 ``adapter_digest`` used by
   the rollout prefix-cache guard (RFC #1408 row 25 / PR #1470).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

CONTRACT = "hy41-i2-lora-freeze-export-v1"
MANIFEST_SCHEMA_VERSION = "hy41-peft-export-manifest-v1"
RFC1408_MANIFEST_SCHEMA_VERSION = "hy41-adapter-manifest-v1"
RFC1408_CANONICAL_ORIENTATION = "A:[r,in],B:[out,r]"
EXPERT_PROJECTIONS: tuple[str, ...] = ("gate_proj", "down_proj", "up_proj")

# Mirrors RFC #1408 row 25 (PR #1470) lora_targets.py rejected patterns so training
# never accepts a target the rollout cannot apply verbatim.
_FORBIDDEN_TARGET_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"(.*\.)?(lm_head|embed_tokens)", "lm_head and embed_tokens are frozen"),
    (r"layers\.\d+\.self_attn\.(compressed_)?indexer(\..+)?", "IndexPool indexer is frozen"),
    (r"layers\.\d+\.mlp\.gate(\..+)?", "MoE router is frozen"),
    (r"layers\.\d+\.engram_layer(\..+)?", "Engram tables and projections are frozen"),
    (r"(layers\.\d+\.hc_\w+|hc_head)(\..+)?", "iHC hyper-connection gates are frozen"),
    (r"(dfly_layers|mtp_layers)(\..+)?", "draft/MTP layers are outside P0 text-only LoRA"),
    (r"(vit|visual|vision_tower)(\..+)?", "vision tower is frozen"),
    (
        r"layers\.\d+\.mlp\.experts(\.gate_up_proj|\.down_proj)?",
        "packed expert adapters are forbidden; name per-expert experts.E.{gate,down,up}_proj",
    ),
    (
        r"layers\.\d+\.self_attn\.gate_proj",
        "Transformers #50903 alias; use release name self_attn.linear_gate",
    ),
    (
        r"layers\.\d+\.mlp\.(pre|post)_expert_proj",
        "Transformers #50903 alias; use release name mlp.routed_expert_{down,up}_proj",
    ),
    (r"language_model\..+", "use canonical release names starting with model.layers.<N>."),
)

_ALLOWED_TARGET_PATTERNS: tuple[str, ...] = (
    (
        r"model\.layers\.\d+\.self_attn\."
        r"(q_a_proj|kv_a_proj_with_mqa|q_b_proj|kv_b_proj|linear_gate|o_proj)"
    ),
    r"model\.layers\.\d+\.mlp\.(gate_proj|up_proj|down_proj)",
    r"model\.layers\.\d+\.mlp\.shared_experts\.(gate_proj|up_proj|down_proj)",
    r"model\.layers\.\d+\.mlp\.routed_expert_(down|up)_proj",
    r"model\.layers\.\d+\.mlp\.experts\.\d+\.(gate_proj|down_proj|up_proj)",
)

_EXPERT_TARGET_RE = re.compile(
    r"^(model\.layers\.(\d+)\.mlp\.experts)\.(\d+)\.(gate_proj|down_proj|up_proj)$"
)
_LAYER_IDX_RE = re.compile(r"^model\.layers\.(\d+)\.")
_PEFT_LORA_KEY_RE = re.compile(r"^base_model\.model\.(.+)\.lora_([AB])\.weight$")


class Hy41TrainingIntegrationError(RuntimeError):
    """Fail-closed violation of the Hy4.1-flash I2 verl+mLite training contract."""


@dataclass(frozen=True)
class FreezeAuditReport:
    """Result of auditing frozen base/Engram weights and optimizer parameter groups."""

    total_parameters: int
    frozen_parameters: int
    trainable_lora_parameters: int
    engram_parameters_frozen: int
    optimizer_tracked_parameters: int
    trainable_names: tuple[str, ...]


@dataclass(frozen=True)
class AdapterManifest:
    """Versioned adapter-only manifest consumed by I4 publish and rollout verification."""

    schema_version: str
    adapter_version: int
    adapter_digest: str
    base_model_digest: str
    config_fingerprint: str
    lora_rank: int
    lora_alpha: float
    unmerged: bool
    targets: tuple[str, ...]
    tensor_shapes: dict[str, list[int]]
    tensor_digests: dict[str, str]
    global_step: int
    adapter_dtype: str = "bf16"
    producer: str = "hy41_i2_verl_mlite"
    pair_checksums: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["targets"] = list(self.targets)
        return payload

    def to_rfc1408_manifest_dict(self, *, shard: str = "tp0") -> dict[str, Any]:
        """Convert this PEFT export descriptor into RFC #1408 ``entries`` schema (#1504)."""
        if not shard:
            raise Hy41TrainingIntegrationError("shard must be a non-empty identifier")
        entries: list[dict[str, Any]] = []
        for target in self.targets:
            lm = _LAYER_IDX_RE.match(target)
            if lm is None:
                raise Hy41TrainingIntegrationError(
                    f"Cannot extract layer index from LoRA target {target!r}"
                )
            layer_idx = int(lm.group(1))
            key_a = f"base_model.model.{target}.lora_A.weight"
            key_b = f"base_model.model.{target}.lora_B.weight"
            if key_a not in self.tensor_shapes or key_b not in self.tensor_shapes:
                raise Hy41TrainingIntegrationError(
                    f"Missing lora_A/lora_B shapes for target {target!r}"
                )
            shape_a = self.tensor_shapes[key_a]
            shape_b = self.tensor_shapes[key_b]
            if len(shape_a) != 2 or len(shape_b) != 2 or shape_a[0] != shape_b[1]:
                raise Hy41TrainingIntegrationError(
                    f"Invalid LoRA shapes for {target!r}: A={shape_a}, B={shape_b}"
                )
            pair_digest = self.pair_checksums.get(target)
            if not pair_digest or len(pair_digest) != 64:
                raise Hy41TrainingIntegrationError(
                    f"Missing canonical #1504 adapter_pair_checksum for target {target!r}"
                )
            entries.append(
                {
                    "frozen_base_digest": self.base_model_digest,
                    "target": target,
                    "layer": layer_idx,
                    "shard": shard,
                    "shape": [int(shape_b[0]), int(shape_a[1])],
                    "dtype": self.adapter_dtype,
                    "rank": int(self.lora_rank),
                    "alpha": float(self.lora_alpha),
                    "orientation": RFC1408_CANONICAL_ORIENTATION,
                    "unmerged": True,
                    "checksum": pair_digest,
                    "version": int(self.adapter_version),
                }
            )
        return {
            "schema_version": RFC1408_MANIFEST_SCHEMA_VERSION,
            "frozen_base_digest": self.base_model_digest,
            "version": int(self.adapter_version),
            "adapter_digest": self.adapter_digest,
            "entries": entries,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> AdapterManifest:
        if payload.get("schema_version") != MANIFEST_SCHEMA_VERSION:
            raise Hy41TrainingIntegrationError(
                f"Unsupported adapter manifest schema {payload.get('schema_version')!r}; "
                f"expected {MANIFEST_SCHEMA_VERSION!r}"
            )
        if not bool(payload.get("unmerged", False)):
            raise Hy41TrainingIntegrationError(
                "Hy4.1-flash adapter manifest must have unmerged=True"
            )
        return cls(
            schema_version=str(payload["schema_version"]),
            adapter_version=int(payload["adapter_version"]),
            adapter_digest=str(payload["adapter_digest"]),
            base_model_digest=str(payload["base_model_digest"]),
            config_fingerprint=str(payload["config_fingerprint"]),
            lora_rank=int(payload["lora_rank"]),
            lora_alpha=float(payload["lora_alpha"]),
            unmerged=True,
            targets=tuple(str(t) for t in payload["targets"]),
            tensor_shapes={
                str(k): [int(d) for d in v] for k, v in payload["tensor_shapes"].items()
            },
            tensor_digests={str(k): str(v) for k, v in payload["tensor_digests"].items()},
            global_step=int(payload["global_step"]),
            adapter_dtype=str(payload.get("adapter_dtype", "bf16")),
            producer=str(payload.get("producer", "hy41_i2_verl_mlite")),
            pair_checksums={
                str(k): str(v) for k, v in (payload.get("pair_checksums") or {}).items()
            },
        )

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return out

    @classmethod
    def load(cls, path: str | Path) -> AdapterManifest:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def compute_adapter_pair_checksum(lora_a: torch.Tensor, lora_b: torch.Tensor) -> str:
    """Compute #1504's canonical SHA-256 hex checksum of an unmerged ``(A, B)`` LoRA pair.

    Delegates directly to ``rl_engine.models.hy41_flash.lora.adapter_pair_checksum`` when
    co-installed, and falls back to the byte-identical definition otherwise.
    """
    try:
        from rl_engine.models.hy41_flash.lora import adapter_pair_checksum
    except ImportError:
        h = hashlib.sha256()
        for tag, t in ((b"A:", lora_a), (b"B:", lora_b)):
            t_cpu = t.detach().contiguous().cpu()
            h.update(tag)
            h.update(str(tuple(t_cpu.shape)).encode("ascii"))
            h.update(str(t_cpu.dtype).encode("ascii"))
            h.update(t_cpu.view(torch.uint8).numpy().tobytes())
        return h.hexdigest()
    return str(adapter_pair_checksum(lora_a, lora_b))


def _tensor_sha256(tensor: torch.Tensor) -> str:
    cpu_t = tensor.detach().cpu().contiguous()
    raw = cpu_t.view(torch.uint8).numpy().tobytes()
    h = hashlib.sha256()
    h.update(str(cpu_t.dtype).encode("utf-8"))
    h.update(str(tuple(cpu_t.shape)).encode("utf-8"))
    h.update(raw)
    return h.hexdigest()


def is_lora_parameter_name(name: str) -> bool:
    """Return True only for unmerged LoRA A/B parameters."""
    return (
        ".adapter.lora_a" in name
        or ".adapter.lora_b" in name
        or name.endswith(".lora_a")
        or name.endswith(".lora_b")
        or ".lora_A." in name
        or ".lora_B." in name
    )


def validate_lora_target_names(
    targets: Iterable[str],
    *,
    n_routed_experts: int | None = None,
) -> tuple[str, ...]:
    """Validate canonical release LoRA target names and fail closed on forbidden/incomplete sets."""
    target_list = tuple(targets)
    if not target_list:
        raise Hy41TrainingIntegrationError("At least one Hy4.1-flash LoRA target is required.")
    if len(set(target_list)) != len(target_list):
        raise Hy41TrainingIntegrationError("Duplicate Hy4.1-flash LoRA target names are forbidden.")

    problems: list[str] = []
    expert_layers: dict[str, set[tuple[int, str]]] = {}
    for target in target_list:
        below = target.removeprefix("model.")
        rejected_reason = None
        for pattern, reason in _FORBIDDEN_TARGET_PATTERNS:
            if re.fullmatch(pattern, below):
                rejected_reason = reason
                break
        if rejected_reason is not None:
            problems.append(f"{target}: {rejected_reason}")
            continue
        if not any(re.fullmatch(pat, target) for pat in _ALLOWED_TARGET_PATTERNS):
            problems.append(f"{target}: not a recognized canonical Hy4.1-flash release LoRA target")
            continue
        m = _EXPERT_TARGET_RE.match(target)
        if m is not None:
            expert_layers.setdefault(m.group(1), set()).add((int(m.group(3)), m.group(4)))

    if n_routed_experts is not None and expert_layers:
        expected_pairs = {
            (e, proj) for e in range(int(n_routed_experts)) for proj in EXPERT_PROJECTIONS
        }
        for prefix, present in sorted(expert_layers.items()):
            missing = sorted(expected_pairs - present)
            if missing:
                first_e, first_p = missing[0]
                problems.append(
                    f"{prefix}: {len(missing)} expert LoRA projections missing (first "
                    f"{prefix}.{first_e}.{first_p}); rollout vLLM requires all "
                    f"{n_routed_experts} experts x {EXPERT_PROJECTIONS}"
                )

    if problems:
        joined = "\n  ".join(problems[:10])
        raise Hy41TrainingIntegrationError(f"Invalid Hy4.1-flash LoRA target set:\n  {joined}")
    return target_list


def build_expert_layer_lora_targets(layer_idx: int, n_routed_experts: int) -> tuple[str, ...]:
    """Return the complete per-expert LoRA target list for one MoE layer."""
    prefix = f"model.layers.{int(layer_idx)}.mlp.experts"
    return tuple(
        f"{prefix}.{e}.{proj}" for e in range(int(n_routed_experts)) for proj in EXPERT_PROJECTIONS
    )


def audit_frozen_base_and_engram(
    model: nn.Module,
    optimizer: Any = None,
    *,
    expected_targets: Iterable[str] | None = None,
) -> FreezeAuditReport:
    """Verify every base & Engram parameter is frozen and optimizer only tracks LoRA A/B."""
    seen_ids: set[int] = set()
    total_params = 0
    frozen_params = 0
    engram_frozen = 0
    trainable_names: list[str] = []
    trainable_ids: set[int] = set()
    leaked_base: list[str] = []
    leaked_engram: list[str] = []

    for name, param in model.named_parameters():
        pid = id(param)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        total_params += 1
        is_lora = is_lora_parameter_name(name)
        is_engram = "engram_layer" in name
        if is_lora:
            if not param.requires_grad:
                raise Hy41TrainingIntegrationError(
                    f"LoRA parameter {name!r} has requires_grad=False; training cannot update it."
                )
            trainable_names.append(name)
            trainable_ids.add(pid)
        else:
            if param.requires_grad:
                if is_engram:
                    leaked_engram.append(name)
                else:
                    leaked_base.append(name)
            else:
                frozen_params += 1
                if is_engram:
                    engram_frozen += 1

    if leaked_engram:
        raise Hy41TrainingIntegrationError(
            f"Engram parameters must stay frozen, found trainable: {leaked_engram[:5]}"
        )
    if leaked_base:
        raise Hy41TrainingIntegrationError(
            f"Base parameters must stay frozen, found trainable: {leaked_base[:5]}"
        )
    if not trainable_names:
        raise Hy41TrainingIntegrationError(
            "No trainable LoRA parameters found; attach unmerged LoRA before training."
        )

    if expected_targets is not None:
        expected_list = tuple(expected_targets)
        if len(trainable_names) != 2 * len(expected_list):
            raise Hy41TrainingIntegrationError(
                f"Expected {2 * len(expected_list)} trainable LoRA A/B params for "
                f"{len(expected_list)} targets, found {len(trainable_names)}."
            )

    opt_tracked_ids: set[int] = set()
    if optimizer is not None:
        param_groups = getattr(optimizer, "param_groups", None)
        if param_groups is None:
            raise Hy41TrainingIntegrationError("Optimizer does not expose param_groups for audit.")
        for group in param_groups:
            for p in group.get("params", ()):
                pid = id(p)
                if pid not in trainable_ids:
                    raise Hy41TrainingIntegrationError(
                        "Optimizer param_groups contains a frozen base/Engram parameter."
                    )
                opt_tracked_ids.add(pid)
        missing_from_opt = trainable_ids - opt_tracked_ids
        if missing_from_opt:
            raise Hy41TrainingIntegrationError(
                f"{len(missing_from_opt)} trainable LoRA parameter(s) are missing from optimizer."
            )

    return FreezeAuditReport(
        total_parameters=total_params,
        frozen_parameters=frozen_params,
        trainable_lora_parameters=len(trainable_names),
        engram_parameters_frozen=engram_frozen,
        optimizer_tracked_parameters=len(opt_tracked_ids),
        trainable_names=tuple(sorted(trainable_names)),
    )


def _canonicalize_frozen_key(name: str) -> str:
    """Strip unmerged LoRA ``.base.`` wrapper segment so base digests match unwrapped models."""
    return name.replace(".base.weight", ".weight").replace(".base.bias", ".bias")


def snapshot_frozen_digests(model: nn.Module) -> dict[str, str]:
    """Hash every frozen base & Engram parameter and buffer before an optimizer step."""
    digests: dict[str, str] = {}
    seen_ids: set[int] = set()
    for name, param in model.named_parameters():
        if id(param) in seen_ids or is_lora_parameter_name(name):
            continue
        seen_ids.add(id(param))
        digests[f"param:{_canonicalize_frozen_key(name)}"] = _tensor_sha256(param)
    for name, buf in model.named_buffers():
        if id(buf) in seen_ids:
            continue
        seen_ids.add(id(buf))
        digests[f"buffer:{_canonicalize_frozen_key(name)}"] = _tensor_sha256(buf)
    return digests


def compute_base_model_digest(model: nn.Module) -> str:
    """Compute a deterministic SHA-256 over all frozen base & Engram parameters/buffers."""
    digests = snapshot_frozen_digests(model)
    h = hashlib.sha256()
    for key in sorted(digests):
        h.update(key.encode("utf-8"))
        h.update(b"=")
        h.update(digests[key].encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def verify_frozen_weights_unchanged(model: nn.Module, before_digests: Mapping[str, str]) -> None:
    """Raise fail-closed if ANY frozen base or Engram tensor changed after an optimizer step."""
    after_digests = snapshot_frozen_digests(model)
    if set(after_digests.keys()) != set(before_digests.keys()):
        raise Hy41TrainingIntegrationError(
            "Frozen parameter/buffer key set mutated during training step."
        )
    mutated = [k for k, v in before_digests.items() if after_digests[k] != v]
    if mutated:
        raise Hy41TrainingIntegrationError(
            f"Frozen base/Engram tensor(s) mutated during optimizer step: {mutated[:5]}"
        )


def _extract_lora_tensors(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extract canonical PEFT-named unmerged LoRA A/B tensors from a Hy4.1-flash model."""
    exporter = getattr(model, "export_unmerged_lora_tensors", None)
    if callable(exporter):
        tensors = exporter(cpu=True)
    else:
        tensors = {}
        for name, param in model.named_parameters():
            if not is_lora_parameter_name(name):
                continue
            cleaned = name.replace(".adapter.lora_a", ".lora_A.weight").replace(
                ".adapter.lora_b", ".lora_B.weight"
            )
            if not cleaned.startswith("base_model.model."):
                cleaned = f"base_model.model.{cleaned}"
            tensors[cleaned] = param.detach().cpu().contiguous()

    if not tensors:
        raise Hy41TrainingIntegrationError(
            "Model produced zero unmerged LoRA tensors; refusing empty adapter export."
        )
    for key, val in tensors.items():
        if _PEFT_LORA_KEY_RE.fullmatch(key) is None:
            raise Hy41TrainingIntegrationError(
                f"Adapter export refused non-LoRA or malformed key {key!r}."
            )
        if not bool(torch.isfinite(val).all().item()):
            raise Hy41TrainingIntegrationError(
                f"Adapter tensor {key!r} contains non-finite values."
            )
    return dict(sorted(tensors.items()))


def snapshot_lora_weights(model: nn.Module) -> dict[str, torch.Tensor]:
    """Clone current unmerged LoRA A/B tensors on CPU for effective-update checks."""
    return {k: v.clone() for k, v in _extract_lora_tensors(model).items()}


def verify_effective_lora_update(
    model: nn.Module,
    before_lora: Mapping[str, torch.Tensor],
    *,
    min_max_abs_delta: float = 1e-12,
) -> dict[str, float]:
    """Verify the effective LoRA delta ``B @ A`` actually changed after an optimizer step.

    Checks both per-tensor movement and the effective weight update ``(B_after @ A_after) -
    (B_before @ A_before)`` (scaled by ``adapter.scale`` when attached) so a silent no-op
    where only ``A`` moves while ``B == 0`` fails closed.
    """
    after_lora = _extract_lora_tensors(model)
    if set(after_lora.keys()) != set(before_lora.keys()):
        raise Hy41TrainingIntegrationError("LoRA tensor key set changed during optimizer step.")

    per_tensor_deltas: dict[str, float] = {}
    targets: set[str] = set()
    max_raw_delta = 0.0
    for key in sorted(after_lora):
        m = _PEFT_LORA_KEY_RE.fullmatch(key)
        if m is not None:
            targets.add(m.group(1))
        delta = float((after_lora[key].float() - before_lora[key].float()).abs().max().item())
        per_tensor_deltas[key] = delta
        if delta > max_raw_delta:
            max_raw_delta = delta

    attached_targets = getattr(model, "_attached_lora_targets", None)
    max_effective_delta = 0.0
    for target in sorted(targets):
        key_a = f"base_model.model.{target}.lora_A.weight"
        key_b = f"base_model.model.{target}.lora_B.weight"
        if key_a not in after_lora or key_b not in after_lora:
            raise Hy41TrainingIntegrationError(
                f"Incomplete LoRA pair for target {target!r} during effective-update check."
            )
        scale = 1.0
        if isinstance(attached_targets, Mapping) and target in attached_targets:
            scale = float(getattr(attached_targets[target], "scale", 1.0))
        eff_before = before_lora[key_b].float() @ before_lora[key_a].float()
        eff_after = after_lora[key_b].float() @ after_lora[key_a].float()
        eff_delta = float(((eff_after - eff_before).abs().max().item()) * abs(scale))
        if eff_delta > max_effective_delta:
            max_effective_delta = eff_delta

    if max_effective_delta <= float(min_max_abs_delta):
        raise Hy41TrainingIntegrationError(
            f"Zero effective LoRA update detected (effective B@A max_abs_delta="
            f"{max_effective_delta:.3e} <= {min_max_abs_delta:.3e}, "
            f"raw_param_max_delta={max_raw_delta:.3e}); refusing silent no-op training step."
        )
    return per_tensor_deltas


def compute_peft_adapter_digest(adapter_dir: str | Path) -> str:
    """SHA-256 over ``adapter_config.json`` + ``adapter_model.safetensors``.

    Matches ``rl_engine.integrations.hy41_flash.prefix_cache.adapter_digest`` (PR #1470)
    byte-for-byte so training export and rollout cache invalidation share one digest.
    """
    root = Path(adapter_dir)
    config = json.loads((root / "adapter_config.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8"))
    with open(root / "adapter_model.safetensors", "rb") as f:
        while chunk := f.read(1 << 22):
            digest.update(chunk)
    return digest.hexdigest()


def _dtype_label(dtype: torch.dtype) -> str:
    if dtype == torch.bfloat16:
        return "bf16"
    if dtype == torch.float32:
        return "fp32"
    if dtype == torch.float16:
        return "fp16"
    return str(dtype).removeprefix("torch.")


def export_unmerged_lora_adapter(
    model: nn.Module,
    output_dir: str | Path,
    *,
    adapter_version: int,
    lora_rank: int,
    lora_alpha: float,
    base_model_digest: str,
    config_fingerprint: str,
    global_step: int,
    n_routed_experts: int | None = None,
    dtype: torch.dtype | None = torch.bfloat16,
    model_config: Any = None,
) -> AdapterManifest:
    """Export adapter-only PEFT files + ``AdapterManifest`` with verified SHA-256 digests."""
    from safetensors.torch import save_file

    if int(adapter_version) < 0:
        raise Hy41TrainingIntegrationError(f"adapter_version must be >= 0, got {adapter_version}")

    raw_tensors = _extract_lora_tensors(model)
    target_set: set[str] = set()
    tensors_to_save: dict[str, torch.Tensor] = {}
    tensor_shapes: dict[str, list[int]] = {}
    tensor_digests: dict[str, str] = {}
    exported_dtypes: set[torch.dtype] = set()

    for key, val in raw_tensors.items():
        m = _PEFT_LORA_KEY_RE.fullmatch(key)
        assert m is not None
        target_name = m.group(1)
        target_set.add(target_name)
        out_t = val.to(dtype=dtype).contiguous() if dtype is not None else val.contiguous()
        exported_dtypes.add(out_t.dtype)
        tensors_to_save[key] = out_t
        tensor_shapes[key] = list(out_t.shape)
        tensor_digests[key] = _tensor_sha256(out_t)

    validated_targets = validate_lora_target_names(
        sorted(target_set), n_routed_experts=n_routed_experts
    )
    if len(exported_dtypes) != 1:
        dtype_names = sorted(_dtype_label(dt) for dt in exported_dtypes)
        raise Hy41TrainingIntegrationError(
            f"Mixed LoRA tensor dtypes are forbidden in a single adapter export: {dtype_names}"
        )
    resolved_dtype = next(iter(exported_dtypes))

    pair_checksums: dict[str, str] = {}
    for target in validated_targets:
        key_a = f"base_model.model.{target}.lora_A.weight"
        key_b = f"base_model.model.{target}.lora_B.weight"
        if key_a not in tensors_to_save or key_b not in tensors_to_save:
            raise Hy41TrainingIntegrationError(
                f"Incomplete LoRA pair for target {target!r}: expected both lora_A and lora_B"
            )
        pair_checksums[target] = compute_adapter_pair_checksum(
            tensors_to_save[key_a], tensors_to_save[key_b]
        )

    peft_config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": int(lora_rank),
        "lora_alpha": float(lora_alpha),
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "modules_to_save": None,
        "target_modules": list(validated_targets),
        "hy41_unmerged": True,
        "hy41_adapter_version": int(adapter_version),
    }

    # Cross-check against PR #1470's rollout adapter validator BEFORE writing files
    # (resolving #1619's model.config or explicit model_config directly).
    cfg_obj = model_config
    if cfg_obj is None:
        cfg_obj = getattr(model, "config", None)
    if cfg_obj is None:
        legacy_cfg = getattr(model, "cfg", None)
        if legacy_cfg is not None:
            cfg_obj = getattr(legacy_cfg, "raw_text_config", legacy_cfg)
    if cfg_obj is not None:
        try:
            from rl_engine.integrations.hy41_flash.lora_targets import (
                FlashLoraLayout,
                LoraTargetError,
                check_adapter,
            )
        except ImportError:
            pass
        else:
            try:
                layout = FlashLoraLayout.from_config(cfg_obj)
                check_adapter(layout, {k: v.shape for k, v in tensors_to_save.items()}, peft_config)
            except LoraTargetError as exc:
                raise Hy41TrainingIntegrationError(
                    f"Rollout adapter layout validation failed: {exc}"
                ) from exc

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "adapter_config.json").write_text(
        json.dumps(peft_config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    save_file(
        tensors_to_save,
        str(out_root / "adapter_model.safetensors"),
        metadata={
            "format": "pt",
            "hy41_unmerged": "true",
            "hy41_adapter_version": str(int(adapter_version)),
            "base_model_digest": str(base_model_digest),
        },
    )

    digest = compute_peft_adapter_digest(out_root)
    manifest = AdapterManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        adapter_version=int(adapter_version),
        adapter_digest=digest,
        base_model_digest=str(base_model_digest),
        config_fingerprint=str(config_fingerprint),
        lora_rank=int(lora_rank),
        lora_alpha=float(lora_alpha),
        unmerged=True,
        targets=validated_targets,
        tensor_shapes=tensor_shapes,
        tensor_digests=tensor_digests,
        global_step=int(global_step),
        adapter_dtype=_dtype_label(resolved_dtype),
        pair_checksums=pair_checksums,
    )
    manifest.save(out_root / "adapter_manifest.json")
    return manifest


__all__ = [
    "CONTRACT",
    "EXPERT_PROJECTIONS",
    "MANIFEST_SCHEMA_VERSION",
    "RFC1408_CANONICAL_ORIENTATION",
    "RFC1408_MANIFEST_SCHEMA_VERSION",
    "AdapterManifest",
    "FreezeAuditReport",
    "Hy41TrainingIntegrationError",
    "audit_frozen_base_and_engram",
    "build_expert_layer_lora_targets",
    "compute_adapter_pair_checksum",
    "compute_base_model_digest",
    "compute_peft_adapter_digest",
    "export_unmerged_lora_adapter",
    "is_lora_parameter_name",
    "snapshot_frozen_digests",
    "snapshot_lora_weights",
    "validate_lora_target_names",
    "verify_effective_lora_update",
    "verify_frozen_weights_unchanged",
]
