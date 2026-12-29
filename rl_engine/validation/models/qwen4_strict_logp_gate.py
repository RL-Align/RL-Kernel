# SPDX-License-Identifier: Apache-2.0
"""QW4-53: Strict Qwen4-35B-A3B rollout-vs-actor logprob and first-drift gate."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import torch

from rl_engine.contracts.numerical import ContractResolveError
from rl_engine.contracts.profiles.precision.qwen4 import PrecisionPair
from rl_engine.validation.common.logprob_drift import summarize_logprob_drift

try:
    from rl_engine.runtime.provenance.qwen4_trace import OperatorTraceRecord as _Qw402TraceRecord
    from rl_engine.runtime.provenance.qwen4_trace import hash_tensor as _qw402_hash_tensor
except ImportError:  # PR #1002 (QW4-02) not yet merged into test-qwen4-35b-a3b
    _Qw402TraceRecord = None
    _qw402_hash_tensor = None

VALID_LAYER_TYPES = frozenset({"embedding", "gdn", "qsa", "ple", "output", "mtp", "vit"})
_SELECTION_KEYS = ("route_replay", "qsa_selected_block", "kv_fp4_scale", "gdn_state")
STRICT_TRAINER_MODE = "sync_colocate"
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_EXECUTION_FIELDS = ("accumulation_dtype", "schedule_id", "split_policy")
_STATE_HASH_FIELDS = (
    "route_replay_hash",
    "qsa_selected_block_hash",
    "kv_fp4_scale_hash",
    "gdn_state_hash",
    "ple_conv_state_hash",
    "weight_hash",
)
_REQUIRED_STR_FIELDS = (
    "sublayer",
    "tensor_role",
    "requested_backend",
    "actual_backend",
    "kernel_id",
    "tensor_hash",
)
_STATE_HASH_TO_COUNTER: dict[str, tuple[str, str | None]] = {
    "route_replay_hash": ("route_replay", "route_mismatches"),
    "qsa_selected_block_hash": ("qsa_selected_block", "block_selection_mismatches"),
    "kv_fp4_scale_hash": ("kv_fp4_scale", None),
    "gdn_state_hash": ("gdn_state", None),
}
_TRACE_REQUIRED_KEYS = (
    "layer_id",
    "layer_type",
    "sublayer",
    "tensor_role",
    "requested_backend",
    "actual_backend",
    "kernel_id",
    "fallback_used",
    "tensor_hash",
)
_TRACE_OPTIONAL_KEYS = ("hc_stream", *_STATE_HASH_FIELDS, *_EXECUTION_FIELDS)
_LOGPROB_FLOAT_FIELDS = (
    "mismatch_rate",
    "max_abs_diff",
    "mean_abs_diff",
    "p95_abs_diff",
    "p99_abs_diff",
    "k3_kl",
    "pearson",
)
REQUIRED_STATE_HASHES_BY_LAYER_TYPE: dict[str, tuple[str, ...]] = {
    "gdn": ("gdn_state_hash",),
    "qsa": ("qsa_selected_block_hash", "kv_fp4_scale_hash"),
    "ple": ("ple_conv_state_hash", "weight_hash"),
}


def _is_non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _layer_bucket(
    layer_acc: dict[tuple[int, str], dict[str, Any]], layer_id: int, layer_type: str
) -> dict[str, Any]:
    return layer_acc.setdefault(
        (layer_id, layer_type),
        {
            "layer_id": layer_id,
            "layer_type": layer_type,
            "nodes_compared": 0,
            "nodes_differ": 0,
            "rollout_kernel_ids": set(),
            "actor_kernel_ids": set(),
            "route_mismatches": 0,
            "block_selection_mismatches": 0,
        },
    )


def _finalize_layers(layer_acc: dict[tuple[int, str], dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            **row,
            "rollout_kernel_ids": sorted(row["rollout_kernel_ids"]),
            "actor_kernel_ids": sorted(row["actor_kernel_ids"]),
        }
        for _, row in sorted(layer_acc.items())
    ]


def tensor_sha256(tensor: torch.Tensor) -> str:
    """SHA256 digest compatible with QW4-02 (#1002) hash_tensor: JSON [dtype, shape]\\0 + bytes."""
    if _qw402_hash_tensor is not None:
        return _qw402_hash_tensor(tensor)
    if not isinstance(tensor, torch.Tensor):
        raise ValueError("tensor: expected a torch.Tensor")
    x = tensor.detach().cpu()
    meta = json.dumps(
        [str(x.dtype), list(x.shape)], sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    flat = x.resolve_conj().resolve_neg().contiguous().reshape(-1)
    if flat.numel() == 1 and flat.stride(0) != 1:
        flat = flat.clone(memory_format=torch.contiguous_format)
    h = hashlib.sha256(meta.encode() + b"\0")
    if flat.numel():
        h.update(memoryview(flat.view(torch.uint8).numpy()))
    return h.hexdigest()


def hash_token_rows(tensor: torch.Tensor) -> list[str]:
    """Per-token-row canonical hashes aligning [B, T, ...] (VeOmni) with [T, ...] (vLLM)."""
    if not isinstance(tensor, torch.Tensor) or tensor.ndim < 2:
        raise ValueError("hash_token_rows requires a torch.Tensor with ndim >= 2")
    rows = (
        tensor.detach()
        .cpu()
        .resolve_conj()
        .resolve_neg()
        .contiguous()
        .reshape(-1, tensor.shape[-1])
    )
    if rows.shape[0] == 0:
        return []
    if _qw402_hash_tensor is not None:
        return [_qw402_hash_tensor(rows[i]) for i in range(rows.shape[0])]
    meta = json.dumps(
        [str(rows.dtype), [rows.shape[1]]], sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    prefix = hashlib.sha256(meta.encode() + b"\0")
    if rows.shape[1] == 0:
        return [prefix.hexdigest()] * rows.shape[0]
    if rows.numel() == 1 and rows.stride(-1) != 1:
        rows = rows.clone(memory_format=torch.contiguous_format)
    mv = memoryview(rows.view(torch.uint8).numpy()).cast("B")
    row_bytes = rows.shape[1] * rows.element_size()
    copy_hash = prefix.copy
    out: list[str] = []
    append = out.append
    for off in range(0, rows.shape[0] * row_bytes, row_bytes):
        h = copy_hash()
        h.update(mv[off : off + row_bytes])
        append(h.hexdigest())
    return out


@dataclass(frozen=True)
class LayerTraceRecord:
    """One traced operator/tensor checkpoint aligned with RFC #923 §3/§4."""

    layer_id: int
    layer_type: str
    sublayer: str
    hc_stream: int | None
    tensor_role: str
    requested_backend: str
    actual_backend: str
    kernel_id: str
    fallback_used: bool
    tensor_hash: str
    route_replay_hash: str | None = None
    qsa_selected_block_hash: str | None = None
    kv_fp4_scale_hash: str | None = None
    gdn_state_hash: str | None = None
    ple_conv_state_hash: str | None = None
    weight_hash: str | None = None
    accumulation_dtype: str | None = None
    schedule_id: str | None = None
    split_policy: str | None = None

    def __post_init__(self) -> None:
        if type(self.layer_id) is not int:
            raise ValueError("layer_id must be an integer")
        if self.hc_stream is not None and type(self.hc_stream) is not int:
            raise ValueError("hc_stream must be an integer or None")
        if not isinstance(self.layer_type, str) or self.layer_type not in VALID_LAYER_TYPES:
            raise ValueError(f"unknown Qwen4 layer_type: {self.layer_type!r}")
        if type(self.fallback_used) is not bool:
            raise ValueError("fallback_used must be a boolean")
        for field_name in _REQUIRED_STR_FIELDS:
            if not _is_non_empty_str(getattr(self, field_name)):
                raise ValueError(f"{field_name} must be a non-empty string")
        for name in _EXECUTION_FIELDS:
            value = getattr(self, name)
            if value is not None and not _is_non_empty_str(value):
                raise ValueError(f"{name} must be a non-empty string when provided")
        required = list(REQUIRED_STATE_HASHES_BY_LAYER_TYPE.get(self.layer_type, ()))
        sublayer_lower = self.sublayer.lower()
        if "moe" in sublayer_lower or "router" in sublayer_lower:
            required.append("route_replay_hash")
        missing = [f for f in required if not _is_non_empty_str(getattr(self, f))]
        if missing:
            raise ValueError(
                f"layer {self.layer_id} ({self.layer_type}/{self.sublayer}) missing required "
                f"provenance hashes: {missing}"
            )

    @property
    def site_key(self) -> tuple[int, str, str, int | None, str]:
        return (self.layer_id, self.layer_type, self.sublayer, self.hc_stream, self.tensor_role)

    @classmethod
    def from_mapping(cls, data: LayerTraceRecord | Mapping[str, Any]) -> LayerTraceRecord:
        if isinstance(data, cls):
            return data
        if _Qw402TraceRecord is not None and isinstance(data, _Qw402TraceRecord):
            data = asdict(data)
        if not isinstance(data, Mapping):
            raise ValueError("trace record must be a mapping")
        kwargs = {k: data[k] for k in _TRACE_REQUIRED_KEYS}
        kwargs.update({k: data.get(k) for k in _TRACE_OPTIONAL_KEYS})
        return cls(**kwargs)


@dataclass(frozen=True)
class WeightVersionMeta:
    """Trainer mode and weight-version provenance checked by the strict gate."""

    trainer_mode: str
    actor_weight_version: int
    rollout_weight_version: int
    refit_acked: bool = False
    actor_weight_sha256: str | None = None
    rollout_weight_sha256: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.trainer_mode, str):
            raise ValueError(f"trainer_mode must be a string, got {self.trainer_mode!r}")
        if (
            type(self.actor_weight_version) is not int
            or type(self.rollout_weight_version) is not int
        ):
            raise ValueError(
                f"weight versions must be integers, got actor={self.actor_weight_version!r}, "
                f"rollout={self.rollout_weight_version!r}"
            )
        if type(self.refit_acked) is not bool:
            raise ValueError(f"refit_acked must be a boolean, got {self.refit_acked!r}")
        for name, val in (
            ("actor_weight_sha256", self.actor_weight_sha256),
            ("rollout_weight_sha256", self.rollout_weight_sha256),
        ):
            if val is not None and not isinstance(val, str):
                raise ValueError(f"{name} must be a string or None, got {val!r}")

    @classmethod
    def from_mapping(cls, data: WeightVersionMeta | Mapping[str, Any]) -> WeightVersionMeta:
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping):
            raise ValueError(f"weight_version must be a mapping, got {type(data).__name__}")
        if "samples" in data:
            raise ValueError(
                "validate trainer samples first and pass only the weight_version summary"
            )
        if "weight_sha256" in data:
            raise ValueError(
                "legacy weight_sha256 is ambiguous. Provide actor_weight_sha256 and "
                "rollout_weight_sha256"
            )
        missing = [k for k in ("actor_weight_version", "rollout_weight_version") if k not in data]
        if missing:
            raise ValueError(f"weight_version missing required keys: {missing}")
        mode = data.get("trainer_mode", data.get("mode", ""))
        if "mode" in data and mode != data["mode"]:
            raise ValueError("trainer_mode and mode disagree")
        return cls(
            trainer_mode=mode,
            actor_weight_version=data["actor_weight_version"],
            rollout_weight_version=data["rollout_weight_version"],
            refit_acked=data.get("refit_acked", False),
            actor_weight_sha256=data.get("actor_weight_sha256"),
            rollout_weight_sha256=data.get("rollout_weight_sha256"),
        )

    def validate_strict(self) -> list[str]:
        reasons: list[str] = []
        if self.trainer_mode != STRICT_TRAINER_MODE:
            reasons.append(
                f"trainer_mode={self.trainer_mode!r} is ineligible for strict gate "
                f"(expected {STRICT_TRAINER_MODE!r})"
            )
        if not self.refit_acked:
            reasons.append("colocated weight refit not acknowledged (refit_acked=False)")
        if self.actor_weight_version < 0 or self.rollout_weight_version < 0:
            reasons.append(
                f"negative weight version: actor={self.actor_weight_version}, "
                f"rollout={self.rollout_weight_version}"
            )
        if self.actor_weight_version != self.rollout_weight_version:
            reasons.append(
                f"weight_version mismatch: actor={self.actor_weight_version} != "
                f"rollout={self.rollout_weight_version}"
            )
        for name, digest in (
            ("actor_weight_sha256", self.actor_weight_sha256),
            ("rollout_weight_sha256", self.rollout_weight_sha256),
        ):
            if not digest or not _SHA256_RE.fullmatch(digest):
                reasons.append(
                    f"{name} must be a 64-character lowercase hex digest, got {digest!r}"
                )
        if (
            self.actor_weight_sha256
            and self.rollout_weight_sha256
            and self.actor_weight_sha256 != self.rollout_weight_sha256
        ):
            reasons.append(
                f"weight_sha256 mismatch: actor={self.actor_weight_sha256} != "
                f"rollout={self.rollout_weight_sha256}"
            )
        return reasons


@dataclass(frozen=True)
class FirstDrift:
    index: int
    layer_id: int
    layer_type: str
    sublayer: str
    hc_stream: int | None
    tensor_role: str
    reason: str
    rollout_kernel_id: str
    actor_kernel_id: str
    rollout_value: Any
    actor_value: Any


def _pearson(lhs: torch.Tensor, rhs: torch.Tensor) -> float:
    if lhs.numel() < 2:
        return 1.0 if torch.equal(lhs, rhs) else 0.0
    ld = lhs.double().reshape(-1)
    rd = rhs.double().reshape(-1)
    x = ld - ld.mean()
    y = rd - rd.mean()
    denom = math.sqrt(float(torch.dot(x, x).item() * torch.dot(y, y).item()))
    if denom == 0.0:
        return 1.0 if torch.equal(lhs, rhs) else 0.0
    return float(torch.dot(x, y).item() / denom)


def _token_mask(value: Any) -> torch.Tensor:
    mask = torch.as_tensor(value).detach().cpu()
    if mask.dtype != torch.bool and not ((mask == 0) | (mask == 1)).all():
        raise ValueError("token mask must contain only zeros and ones")
    return mask.bool()


def resolve_token_mask(payload: Mapping[str, Any]) -> torch.Tensor | None:
    """Resolve mask aliases consistently for both single and paired dumps."""
    response = payload.get("response_mask")
    active = payload.get("active_mask")
    if response is None:
        return None if active is None else _token_mask(active)
    mask = _token_mask(response)
    if active is not None and not torch.equal(mask, _token_mask(active)):
        raise ValueError("payload response_mask and active_mask disagree")
    return mask


def compare_selected_logprobs(
    rollout_logprobs: torch.Tensor,
    actor_logprobs: torch.Tensor,
    *,
    active_mask: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Compare selected-token logprobs by exact FP32 bit equality plus verl-style stats."""
    r = torch.as_tensor(rollout_logprobs).detach().cpu()
    a = torch.as_tensor(actor_logprobs).detach().cpu()
    if r.dtype != torch.float32 or a.dtype != torch.float32:
        raise ValueError(f"expected float32 logprobs, got rollout={r.dtype}, actor={a.dtype}")
    if r.shape != a.shape:
        raise ValueError(
            f"logprob shape mismatch: rollout={tuple(r.shape)} vs actor={tuple(a.shape)}"
        )

    if active_mask is not None:
        m = _token_mask(active_mask)
        if m.shape != r.shape:
            raise ValueError(
                f"active_mask shape {tuple(m.shape)} != logprob shape {tuple(r.shape)}"
            )
        r_active = r[m]
        a_active = a[m]
    else:
        r_active = r.reshape(-1)
        a_active = a.reshape(-1)

    count = int(r_active.numel())
    if count == 0:
        raise ValueError("empty active token set for selected-token logprob comparison")

    r_bits = r_active.contiguous().view(torch.int32)
    a_bits = a_active.contiguous().view(torch.int32)
    if torch.equal(r_bits, a_bits):
        if not torch.isfinite(r_active).all():
            raise ValueError("non-finite values (NaN/Inf) in selected-token logprobs")
        return {
            "tokens_compared": count,
            "mismatch_count": 0,
            "mismatch_rate": 0.0,
            "max_abs_diff": 0.0,
            "mean_abs_diff": 0.0,
            "p95_abs_diff": 0.0,
            "p99_abs_diff": 0.0,
            "k3_kl": 0.0,
            "pearson": 1.0,
        }
    if not (torch.isfinite(r_active).all() and torch.isfinite(a_active).all()):
        raise ValueError("non-finite values (NaN/Inf) in selected-token logprobs")
    mismatch_count = int((r_bits != a_bits).sum().item())

    drift = summarize_logprob_drift(a_active, r_active)
    a_d = a_active.double()
    r_d = r_active.double()
    delta = a_d - r_d
    if float(delta.max().item()) > 700.0:
        k3_kl = float("inf")
    else:
        k3_kl = float((torch.exp(delta) - 1.0 - delta).mean().item())

    return {
        "tokens_compared": count,
        "mismatch_count": mismatch_count,
        "mismatch_rate": mismatch_count / count,
        "max_abs_diff": drift.max_abs,
        "mean_abs_diff": drift.mean_abs,
        "p95_abs_diff": drift.p95_abs,
        "p99_abs_diff": drift.p99_abs,
        "k3_kl": k3_kl,
        "pearson": _pearson(a_d, r_d),
    }


def _check_backend_violation(side: str, rec: LayerTraceRecord) -> str | None:
    if rec.fallback_used:
        return f"{side}_fallback_used ({rec.requested_backend}->{rec.actual_backend})"
    if rec.requested_backend != rec.actual_backend:
        return f"{side}_backend_mismatch ({rec.requested_backend}!={rec.actual_backend})"
    return None


def find_first_drift(
    rollout_traces: Sequence[LayerTraceRecord | Mapping[str, Any]],
    actor_traces: Sequence[LayerTraceRecord | Mapping[str, Any]],
) -> tuple[
    FirstDrift | None, list[dict[str, Any]], list[str], dict[str, int], list[dict[str, Any]]
]:
    """Compare aligned Qwen4 traces; kernel/backend differences are annotations, not drift."""
    r_list = [LayerTraceRecord.from_mapping(x) for x in rollout_traces]
    a_list = [LayerTraceRecord.from_mapping(x) for x in actor_traces]
    reasons: list[str] = []
    if len(r_list) != len(a_list):
        reasons.append(f"trace length mismatch: rollout={len(r_list)} vs actor={len(a_list)}")

    first_drift: FirstDrift | None = None
    layer_acc: dict[tuple[int, str], dict[str, Any]] = {}
    selection_mismatches = dict.fromkeys(_SELECTION_KEYS, 0)
    annotations: list[dict[str, Any]] = []

    for idx, (r, a) in enumerate(zip(r_list, a_list, strict=False)):
        bucket = _layer_bucket(layer_acc, r.layer_id, r.layer_type)
        bucket["nodes_compared"] += 1
        bucket["rollout_kernel_ids"].add(r.kernel_id)
        bucket["actor_kernel_ids"].add(a.kernel_id)

        node_reason: str | None = None
        r_val: Any = None
        a_val: Any = None

        if r.site_key != a.site_key:
            node_reason, r_val, a_val = "site_key_mismatch", r.site_key, a.site_key
        else:
            for side, rec in (("rollout", r), ("actor", a)):
                violation = _check_backend_violation(side, rec)
                if violation is not None:
                    reasons.append(f"layer {rec.layer_id}/{rec.sublayer}: {violation}")

            execution = {
                f"{side}_{field}": getattr(rec, field)
                for field in _EXECUTION_FIELDS
                if getattr(r, field) != getattr(a, field)
                for side, rec in (("rollout", r), ("actor", a))
            }
            if execution or r.actual_backend != a.actual_backend or r.kernel_id != a.kernel_id:
                annotations.append(
                    {
                        "index": idx,
                        "layer_id": r.layer_id,
                        "layer_type": r.layer_type,
                        "sublayer": r.sublayer,
                        "rollout_backend": r.actual_backend,
                        "actor_backend": a.actual_backend,
                        "rollout_kernel_id": r.kernel_id,
                        "actor_kernel_id": a.kernel_id,
                        **execution,
                    }
                )

            for field in _STATE_HASH_FIELDS:
                rv, av = getattr(r, field), getattr(a, field)
                if rv != av:
                    if field in _STATE_HASH_TO_COUNTER:
                        sel_key, layer_key = _STATE_HASH_TO_COUNTER[field]
                        selection_mismatches[sel_key] += 1
                        if layer_key is not None:
                            bucket[layer_key] += 1
                    if node_reason is None:
                        node_reason, r_val, a_val = f"{field}_mismatch", rv, av

            if node_reason is None and r.tensor_hash != a.tensor_hash:
                node_reason, r_val, a_val = "tensor_hash_mismatch", r.tensor_hash, a.tensor_hash

        if node_reason is not None:
            bucket["nodes_differ"] += 1
            if first_drift is None:
                first_drift = FirstDrift(
                    index=idx,
                    layer_id=r.layer_id,
                    layer_type=r.layer_type,
                    sublayer=r.sublayer,
                    hc_stream=r.hc_stream,
                    tensor_role=r.tensor_role,
                    reason=node_reason,
                    rollout_kernel_id=r.kernel_id,
                    actor_kernel_id=a.kernel_id,
                    rollout_value=r_val,
                    actor_value=a_val,
                )

    return first_drift, _finalize_layers(layer_acc), reasons, selection_mismatches, annotations


def _empty_logprobs_summary() -> dict[str, Any]:
    return {
        "tokens_compared": 0,
        "mismatch_count": 0,
        **{k: (0.0 if k == "mismatch_rate" else float("nan")) for k in _LOGPROB_FLOAT_FIELDS},
    }


def _check_provenance(
    weight_version: WeightVersionMeta | Mapping[str, Any],
    precision_pair: PrecisionPair | Mapping[str, Any] | None,
    require_release_profile: bool,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, list[str]]:
    reasons: list[str] = []
    wv: WeightVersionMeta | None = None
    wv_dict: dict[str, Any] | None = None
    try:
        wv = WeightVersionMeta.from_mapping(weight_version)
        wv_dict = asdict(wv)
        reasons.extend(wv.validate_strict())
    except (KeyError, TypeError, ValueError) as exc:
        reasons.append(f"weight_version: {exc}")

    precision_summary: dict[str, Any] | None = None
    if precision_pair is None:
        if require_release_profile:
            reasons.append("precision_profile: missing precision_pair for release gate")
    else:
        try:
            pair = (
                precision_pair
                if isinstance(precision_pair, PrecisionPair)
                else PrecisionPair.from_dict(dict(precision_pair))
            )
            precision_summary = pair.to_dict()
            pair.check_gate(strict=True, release=require_release_profile)
            if wv is not None and (
                wv.actor_weight_sha256 != pair.train.weight_sha256
                or wv.rollout_weight_sha256 != pair.rollout.weight_sha256
            ):
                reasons.append(
                    f"weight_sha256 mismatch between weight_version "
                    f"(actor={wv.actor_weight_sha256}, rollout={wv.rollout_weight_sha256}) and "
                    f"precision_pair (train={pair.train.weight_sha256}, "
                    f"rollout={pair.rollout.weight_sha256})"
                )
        except (ContractResolveError, TypeError, ValueError) as exc:
            reasons.append(f"precision_profile: {exc}")
    return wv_dict, precision_summary, reasons


def _check_release_coverage(layers: list[dict[str, Any]], num_layers: int) -> None:
    """Check the backbone independently of optional PLE, embedding and output sites."""
    if type(num_layers) is not int or num_layers not in (4, 40):
        raise ValueError("num_layers must be 40 (full model) or 4 (fixture)")
    expected = {(i, "qsa" if i % 4 == 3 else "gdn") for i in range(num_layers)}
    observed = {
        (row["layer_id"], row["layer_type"])
        for row in layers
        if row["layer_type"] in ("gdn", "qsa") and row["nodes_compared"] > 0
    }
    if observed != expected:
        raise ValueError(
            f"invalid backbone coverage: missing={sorted(expected - observed)}, "
            f"unexpected={sorted(observed - expected)}"
        )


def evaluate_qwen4_strict_logp_gate(
    *,
    rollout_logprobs: torch.Tensor,
    actor_logprobs: torch.Tensor,
    weight_version: WeightVersionMeta | Mapping[str, Any],
    active_mask: torch.Tensor | None = None,
    rollout_traces: Sequence[LayerTraceRecord | Mapping[str, Any]] = (),
    actor_traces: Sequence[LayerTraceRecord | Mapping[str, Any]] = (),
    precision_pair: PrecisionPair | Mapping[str, Any] | None = None,
    require_release_profile: bool = False,
    require_traces: bool = True,
    num_layers: int = 40,
    expected_layer_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Run the full Qwen4 strict zero-mismatch logprob gate and return a JSON-ready report."""
    wv_dict, precision_summary, reasons = _check_provenance(
        weight_version, precision_pair, require_release_profile
    )
    try:
        if require_release_profile and not (
            isinstance(rollout_logprobs, torch.Tensor) and isinstance(actor_logprobs, torch.Tensor)
        ):
            raise ValueError("release evidence requires typed float32 tensors")
        logprobs = compare_selected_logprobs(
            rollout_logprobs, actor_logprobs, active_mask=active_mask
        )
        if logprobs["mismatch_count"] > 0:
            reasons.append(
                f"selected_logprob bit mismatch: {logprobs['mismatch_count']} / "
                f"{logprobs['tokens_compared']} tokens differ "
                f"(max_abs={logprobs['max_abs_diff']:.3e}, k3_kl={logprobs['k3_kl']:.3e})"
            )
        if not math.isfinite(logprobs["k3_kl"]):
            reasons.append(f"selected_logprob non-finite k3_kl: {logprobs['k3_kl']}")
    except (TypeError, ValueError) as exc:
        logprobs = _empty_logprobs_summary()
        reasons.append(f"selected_logprob: {exc}")

    first_drift: FirstDrift | None = None
    layers: list[dict[str, Any]] = []
    selection_mismatches = dict.fromkeys(_SELECTION_KEYS, 0)
    kernel_annotations: list[dict[str, Any]] = []
    try:
        first_drift, layers, trace_reasons, selection_mismatches, kernel_annotations = (
            find_first_drift(rollout_traces, actor_traces)
        )
        reasons.extend(trace_reasons)
        if (require_traces or require_release_profile) and not layers:
            reasons.append(
                "trace evidence missing: rollout_traces and actor_traces must be non-empty"
            )
        if require_release_profile:
            _check_release_coverage(layers, num_layers)
        if expected_layer_ids is not None:
            observed_layers = {row["layer_id"] for row in layers}
            missing_layers = sorted(set(expected_layer_ids) - observed_layers)
            if missing_layers:
                reasons.append(f"missing expected layer coverage: {missing_layers}")
    except (KeyError, TypeError, ValueError) as exc:
        reasons.append(f"trace: {exc}")

    if first_drift is not None:
        reasons.append(
            f"first_drift at layer={first_drift.layer_id} ({first_drift.layer_type}) "
            f"sublayer={first_drift.sublayer} role={first_drift.tensor_role}: {first_drift.reason}"
        )

    return {
        "passed": len(reasons) == 0,
        "failure_reasons": reasons,
        "weight_version": wv_dict,
        "precision": precision_summary,
        "logprobs": logprobs,
        "first_drift": None if first_drift is None else asdict(first_drift),
        "layers": layers,
        "selection_mismatches": selection_mismatches,
        "kernel_annotations": kernel_annotations,
    }


def evaluate_rollout_logprob_diff_payload(
    payload: Mapping[str, Any],
    *,
    require_release_profile: bool = False,
    require_traces: bool = True,
    num_layers: int = 40,
) -> dict[str, Any]:
    """Evaluate a verl rollout_logprob_diff.py payload under strict Qwen4 rules."""
    rollout_lp = payload.get("rollout_log_probs")
    if rollout_lp is None:
        rollout_lp = payload.get("old_log_probs")
    actor_lp = payload.get("actor_log_probs")
    if rollout_lp is None or actor_lp is None:
        raise ValueError(
            "payload must provide rollout_log_probs (or old_log_probs) and actor_log_probs "
            "(ref_log_probs is a reference model logprob and cannot substitute for actor_log_probs)"
        )
    if "weight_version" not in payload:
        raise ValueError("payload missing required 'weight_version' provenance for strict gate")
    return evaluate_qwen4_strict_logp_gate(
        rollout_logprobs=rollout_lp,
        actor_logprobs=actor_lp,
        active_mask=resolve_token_mask(payload),
        weight_version=payload["weight_version"],
        rollout_traces=payload.get("rollout_traces", ()),
        actor_traces=payload.get("actor_traces", ()),
        precision_pair=payload.get("precision_pair"),
        require_release_profile=require_release_profile,
        require_traces=require_traces,
        num_layers=num_layers,
    )


def _count(row: Mapping[str, Any], key: str) -> int:
    value = row[key]
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError(f"invalid {key}")
    return value


def _validate_rank(
    report: Mapping[str, Any], *, require_release_profile: bool = False
) -> dict[str, Any]:
    """Validate saved evidence before any arithmetic or sorting, including failed ranks."""
    passed = report["passed"]
    if type(passed) is not bool:
        raise ValueError("passed must be a boolean")
    errors = report["failure_reasons"]
    if not isinstance(errors, list) or not all(isinstance(e, str) for e in errors):
        raise ValueError("invalid failure_reasons")
    lp = report["logprobs"]
    tokens = _count(lp, "tokens_compared")
    mismatch = _count(lp, "mismatch_count")
    if mismatch > tokens:
        raise ValueError("mismatch_count exceeds tokens_compared")
    clean = tokens > 0 and mismatch == 0 and not errors
    for field in _LOGPROB_FLOAT_FIELDS:
        value = lp[field]
        if type(value) not in (int, float):
            raise ValueError(f"invalid {field}")
        allow_inf = field == "k3_kl" and not passed and math.isinf(value) and value > 0
        if tokens and not math.isfinite(value) and not allow_inf:
            raise ValueError(f"invalid {field}")
        clean &= math.isfinite(value) and math.isclose(value, 1.0 if field == "pearson" else 0.0)

    if not isinstance(report["selection_mismatches"], Mapping) or report[
        "selection_mismatches"
    ].keys() != set(_SELECTION_KEYS):
        raise ValueError("invalid selection_mismatches")
    for key in _SELECTION_KEYS:
        clean &= _count(report["selection_mismatches"], key) == 0
    layers = report["layers"]
    if not isinstance(layers, list):
        raise ValueError("invalid layers")
    for row in layers:
        if type(row["layer_id"]) is not int or row["layer_type"] not in VALID_LAYER_TYPES:
            raise ValueError("invalid layer identity")
        for key in ("rollout_kernel_ids", "actor_kernel_ids"):
            ids = row[key]
            if not isinstance(ids, list) or not ids or not all(_is_non_empty_str(x) for x in ids):
                raise ValueError(f"invalid {key}")
        # Legitimate train vs rollout kernel differences are annotations, not numeric drift.
        clean &= _count(row, "nodes_compared") > 0
        for key in ("nodes_differ", "route_mismatches", "block_selection_mismatches"):
            clean &= _count(row, key) == 0
    drift = report["first_drift"]
    if drift is not None:
        FirstDrift(**drift)
        if type(drift["layer_id"]) is not int or type(drift["index"]) is not int:
            raise ValueError("invalid drift position")
    if passed and (
        not clean
        or not layers
        or drift is not None
        or report.get("diagnostic_only", False) is not False
    ):
        raise ValueError("verdict contradicts its drift evidence")
    weight, precision, reasons = _check_provenance(
        report["weight_version"], report.get("precision"), require_release_profile
    )
    if passed and reasons:
        raise ValueError(", ".join(reasons))
    return {**report, "weight_version": weight, "precision": precision}


def _weighted_avg(reports: Sequence[Mapping[str, Any]], key: str, total_tokens: int) -> float:
    if not total_tokens:
        return float("nan")
    return (
        sum(r["logprobs"][key] * r["logprobs"]["tokens_compared"] for r in reports) / total_tokens
    )


def merge_gate_reports(
    reports: Sequence[Mapping[str, Any]],
    *,
    require_release_profile: bool = False,
    num_layers: int = 40,
) -> dict[str, Any]:
    """Merge per-rank gate reports, keeping original rank indices on invalid input."""
    if not reports:
        raise ValueError("reports must be non-empty")
    valid: dict[int, Mapping[str, Any]] = {}
    failure_reasons: list[str] = []
    per_rank = []
    for idx, report in enumerate(reports):
        try:
            report = _validate_rank(report, require_release_profile=require_release_profile)
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            failure_reasons.append(f"rank {idx} invalid report: {exc}")
            per_rank.append({"passed": False, "mismatch_count": 0, "tokens_compared": 0})
            continue
        valid[idx] = report
        lp = report["logprobs"]
        per_rank.append(
            {
                "passed": report["passed"],
                "mismatch_count": lp["mismatch_count"],
                "tokens_compared": lp["tokens_compared"],
            }
        )
        if not report["passed"]:
            failure_reasons.extend(
                f"rank {idx} {msg}" for msg in report["failure_reasons"] or ["failed"]
            )
    ref = next(iter(valid.values()), {})
    ref_wv, ref_prec = ref.get("weight_version"), ref.get("precision")
    for idx, r in valid.items():
        if r["weight_version"] != ref_wv:
            failure_reasons.append(f"rank {idx} weight_version mismatch")
        if r.get("precision") != ref_prec:
            failure_reasons.append(f"rank {idx} precision mismatch")
    valid_lp = [r for r in valid.values() if r["logprobs"]["tokens_compared"] > 0]
    total_tokens = sum(r["logprobs"]["tokens_compared"] for r in valid_lp)
    total_mismatch = sum(r["logprobs"]["mismatch_count"] for r in valid_lp)

    layer_acc: dict[tuple[int, str], dict[str, Any]] = {}
    for report in valid.values():
        for row in report["layers"]:
            acc = _layer_bucket(layer_acc, row["layer_id"], row["layer_type"])
            for k in (
                "nodes_compared",
                "nodes_differ",
                "route_mismatches",
                "block_selection_mismatches",
            ):
                acc[k] += row[k]
            acc["rollout_kernel_ids"].update(row["rollout_kernel_ids"])
            acc["actor_kernel_ids"].update(row["actor_kernel_ids"])

    layers = _finalize_layers(layer_acc)
    if require_release_profile:
        try:
            _check_release_coverage(layers, num_layers)
        except ValueError as exc:
            failure_reasons.append(str(exc))

    drifts = [
        {**r["first_drift"], "rank": rank_idx}
        for rank_idx, r in valid.items()
        if r.get("first_drift") is not None
    ]
    earliest_drift = (
        min(drifts, key=lambda d: (d["index"], d["layer_id"], d["rank"])) if drifts else None
    )
    return {
        "passed": not failure_reasons,
        "failure_reasons": failure_reasons,
        "weight_version": ref_wv,
        "precision": ref_prec,
        "logprobs": {
            "tokens_compared": total_tokens,
            "excluded_ranks": [i for i, r in enumerate(per_rank) if not r["tokens_compared"]],
            "mismatch_count": total_mismatch,
            "mismatch_rate": total_mismatch / total_tokens if total_tokens else 0.0,
            "max_abs_diff": max(
                (r["logprobs"]["max_abs_diff"] for r in valid_lp), default=float("nan")
            ),
            "mean_abs_diff": _weighted_avg(valid_lp, "mean_abs_diff", total_tokens),
            "p95_abs_diff": max(
                (r["logprobs"]["p95_abs_diff"] for r in valid_lp), default=float("nan")
            ),
            "p99_abs_diff": max(
                (r["logprobs"]["p99_abs_diff"] for r in valid_lp), default=float("nan")
            ),
            "k3_kl": _weighted_avg(valid_lp, "k3_kl", total_tokens),
            "pearson": min((r["logprobs"]["pearson"] for r in valid_lp), default=float("nan")),
        },
        "first_drift": earliest_drift,
        "layers": layers,
        "selection_mismatches": {
            k: sum(r["selection_mismatches"][k] for r in valid.values()) for k in _SELECTION_KEYS
        },
        "per_rank": per_rank,
    }
