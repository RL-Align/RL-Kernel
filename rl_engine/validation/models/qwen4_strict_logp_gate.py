# SPDX-License-Identifier: Apache-2.0
"""QW4-53: Strict Qwen4-35B-A3B rollout-vs-actor logprob and first-drift gate."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import torch

from rl_engine.contracts.numerical import ContractResolveError
from rl_engine.contracts.profiles.precision.qwen4 import PrecisionPair
from rl_engine.validation.common.logprob_drift import summarize_logprob_drift

VALID_LAYER_TYPES = frozenset({"embedding", "gdn", "qsa", "ple", "output", "mtp", "vit"})
STRICT_TRAINER_MODE = "sync_colocate"
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_STATE_HASH_FIELDS = (
    "route_replay_hash",
    "qsa_selected_block_hash",
    "kv_fp4_scale_hash",
    "gdn_state_hash",
    "ple_conv_state_hash",
    "weight_hash",
)
REQUIRED_STATE_HASHES_BY_LAYER_TYPE: dict[str, tuple[str, ...]] = {
    "gdn": ("gdn_state_hash",),
    "qsa": ("qsa_selected_block_hash", "kv_fp4_scale_hash"),
    "ple": ("ple_conv_state_hash", "weight_hash"),
}


def tensor_sha256(tensor: torch.Tensor) -> str:
    """Deterministic SHA256 digest over tensor dtype, shape, and raw contiguous bytes."""
    flat = tensor.detach().contiguous().cpu().flatten()
    if flat.numel() == 1 and flat.stride(0) != 1:
        flat = flat.clone(memory_format=torch.contiguous_format)
    h = hashlib.sha256()
    h.update(str(tensor.dtype).encode())
    h.update(repr(tuple(tensor.shape)).encode())
    if flat.numel():
        h.update(memoryview(flat.view(torch.uint8).numpy()))
    return h.hexdigest()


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

    def __post_init__(self) -> None:
        if type(self.layer_id) is not int:
            raise ValueError("layer_id must be an integer")
        if self.hc_stream is not None and type(self.hc_stream) is not int:
            raise ValueError("hc_stream must be an integer or None")
        if not isinstance(self.layer_type, str) or self.layer_type not in VALID_LAYER_TYPES:
            raise ValueError(f"unknown Qwen4 layer_type: {self.layer_type!r}")
        if type(self.fallback_used) is not bool:
            raise ValueError("fallback_used must be a boolean")
        for field_name in (
            "sublayer",
            "tensor_role",
            "requested_backend",
            "actual_backend",
            "kernel_id",
            "tensor_hash",
        ):
            val = getattr(self, field_name)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        required = list(REQUIRED_STATE_HASHES_BY_LAYER_TYPE.get(self.layer_type, ()))
        sublayer_lower = self.sublayer.lower()
        if "moe" in sublayer_lower or "router" in sublayer_lower:
            required.append("route_replay_hash")
        missing = [
            f
            for f in required
            if not isinstance(getattr(self, f), str) or not getattr(self, f).strip()
        ]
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
        if not isinstance(data, Mapping):
            raise ValueError("trace record must be a mapping")
        return cls(
            layer_id=data["layer_id"],
            layer_type=data["layer_type"],
            sublayer=data["sublayer"],
            hc_stream=data.get("hc_stream"),
            tensor_role=data["tensor_role"],
            requested_backend=data["requested_backend"],
            actual_backend=data["actual_backend"],
            kernel_id=data["kernel_id"],
            fallback_used=data["fallback_used"],
            tensor_hash=data["tensor_hash"],
            route_replay_hash=data.get("route_replay_hash"),
            qsa_selected_block_hash=data.get("qsa_selected_block_hash"),
            kv_fp4_scale_hash=data.get("kv_fp4_scale_hash"),
            gdn_state_hash=data.get("gdn_state_hash"),
            ple_conv_state_hash=data.get("ple_conv_state_hash"),
            weight_hash=data.get("weight_hash"),
        )


@dataclass(frozen=True)
class WeightVersionMeta:
    """Trainer mode and weight-version provenance checked by the strict gate."""

    trainer_mode: str
    actor_weight_version: int
    rollout_weight_version: int
    refit_acked: bool = False
    weight_sha256: str | None = None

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
        if self.weight_sha256 is not None and not isinstance(self.weight_sha256, str):
            raise ValueError(f"weight_sha256 must be a string or None, got {self.weight_sha256!r}")

    @classmethod
    def from_mapping(cls, data: WeightVersionMeta | Mapping[str, Any]) -> WeightVersionMeta:
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping):
            raise ValueError(f"weight_version must be a mapping, got {type(data).__name__}")
        missing = [k for k in ("actor_weight_version", "rollout_weight_version") if k not in data]
        if missing:
            raise ValueError(f"weight_version missing required keys: {missing}")
        mode = data.get("trainer_mode")
        if mode is None:
            mode = data.get("mode", "")
        elif "mode" in data and mode != data["mode"]:
            raise ValueError("trainer_mode and mode disagree")
        return cls(
            trainer_mode=mode,
            actor_weight_version=data["actor_weight_version"],
            rollout_weight_version=data["rollout_weight_version"],
            refit_acked=data.get("refit_acked", False),
            weight_sha256=data.get("weight_sha256"),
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
        if not self.weight_sha256 or not _SHA256_RE.fullmatch(self.weight_sha256):
            reasons.append(
                f"weight_sha256 must be a 64-character lowercase hex digest, "
                f"got {self.weight_sha256!r}"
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
    ld = lhs.double()
    rd = rhs.double()
    x = ld - ld.mean()
    y = rd - rd.mean()
    denom = float(torch.linalg.norm(x).item() * torch.linalg.norm(y).item())
    if denom == 0.0:
        return 1.0 if torch.equal(lhs, rhs) else 0.0
    return float((x * y).sum().item() / denom)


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
    r = torch.as_tensor(rollout_logprobs).detach().cpu().float()
    a = torch.as_tensor(actor_logprobs).detach().cpu().float()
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
    if not (torch.isfinite(r_active).all() and torch.isfinite(a_active).all()):
        raise ValueError("non-finite values (NaN/Inf) in selected-token logprobs")

    r_bits = r_active.contiguous().view(torch.int32)
    a_bits = a_active.contiguous().view(torch.int32)
    mismatch_count = int((r_bits != a_bits).sum().item())

    drift = summarize_logprob_drift(a_active, r_active)
    delta = a_active.double() - r_active.double()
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
        "pearson": _pearson(a_active, r_active),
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
) -> tuple[FirstDrift | None, list[dict[str, Any]], list[str], dict[str, int]]:
    """Compare aligned Qwen4 traces to find first drift and per-layer summaries."""
    r_list = [LayerTraceRecord.from_mapping(x) for x in rollout_traces]
    a_list = [LayerTraceRecord.from_mapping(x) for x in actor_traces]
    reasons: list[str] = []
    if len(r_list) != len(a_list):
        reasons.append(f"trace length mismatch: rollout={len(r_list)} vs actor={len(a_list)}")

    first_drift: FirstDrift | None = None
    layer_acc: dict[tuple[int, str], dict[str, Any]] = {}
    selection_mismatches = {
        "route_replay": 0,
        "qsa_selected_block": 0,
        "kv_fp4_scale": 0,
        "gdn_state": 0,
    }

    for idx, (r, a) in enumerate(zip(r_list, a_list, strict=False)):
        key = (r.layer_id, r.layer_type)
        bucket = layer_acc.setdefault(
            key,
            {
                "layer_id": r.layer_id,
                "layer_type": r.layer_type,
                "nodes_compared": 0,
                "nodes_differ": 0,
                "rollout_kernel_ids": set(),
                "actor_kernel_ids": set(),
                "route_mismatches": 0,
                "block_selection_mismatches": 0,
            },
        )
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
                    if node_reason is None:
                        node_reason, r_val, a_val = violation, r.actual_backend, a.actual_backend

            if node_reason is None and r.actual_backend != a.actual_backend:
                node_reason, r_val, a_val = (
                    "actual_backend_mismatch",
                    r.actual_backend,
                    a.actual_backend,
                )
            if node_reason is None and r.kernel_id != a.kernel_id:
                node_reason, r_val, a_val = "kernel_id_mismatch", r.kernel_id, a.kernel_id

            for field in _STATE_HASH_FIELDS:
                rv, av = getattr(r, field), getattr(a, field)
                if rv != av:
                    if field == "route_replay_hash":
                        selection_mismatches["route_replay"] += 1
                        bucket["route_mismatches"] += 1
                    elif field == "qsa_selected_block_hash":
                        selection_mismatches["qsa_selected_block"] += 1
                        bucket["block_selection_mismatches"] += 1
                    elif field == "kv_fp4_scale_hash":
                        selection_mismatches["kv_fp4_scale"] += 1
                    elif field == "gdn_state_hash":
                        selection_mismatches["gdn_state"] += 1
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

    layers = [
        {
            **row,
            "rollout_kernel_ids": sorted(row["rollout_kernel_ids"]),
            "actor_kernel_ids": sorted(row["actor_kernel_ids"]),
        }
        for _, row in sorted(layer_acc.items())
    ]
    return first_drift, layers, reasons, selection_mismatches


def _empty_logprobs_summary() -> dict[str, Any]:
    return {
        "tokens_compared": 0,
        "mismatch_count": 0,
        "mismatch_rate": 0.0,
        "max_abs_diff": float("nan"),
        "mean_abs_diff": float("nan"),
        "p95_abs_diff": float("nan"),
        "p99_abs_diff": float("nan"),
        "k3_kl": float("nan"),
        "pearson": float("nan"),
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
            # check_gate(strict=True) already requires identical endpoint snapshots.
            if wv is not None and wv.weight_sha256 != pair.train.weight_sha256:
                reasons.append(
                    f"weight_sha256 mismatch between weight_version ({wv.weight_sha256}) and "
                    f"precision_pair (train={pair.train.weight_sha256}, "
                    f"rollout={pair.rollout.weight_sha256})"
                )
        except (ContractResolveError, TypeError, ValueError) as exc:
            reasons.append(f"precision_profile: {exc}")
    return wv_dict, precision_summary, reasons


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
) -> dict[str, Any]:
    """Run the full Qwen4 strict zero-mismatch logprob gate and return a JSON-ready report."""
    wv_dict, precision_summary, reasons = _check_provenance(
        weight_version, precision_pair, require_release_profile
    )
    try:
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
    selection_mismatches = {
        "route_replay": 0,
        "qsa_selected_block": 0,
        "kv_fp4_scale": 0,
        "gdn_state": 0,
    }
    try:
        first_drift, layers, trace_reasons, selection_mismatches = find_first_drift(
            rollout_traces, actor_traces
        )
        if (require_traces or require_release_profile) and not layers:
            reasons.append(
                "trace evidence missing: rollout_traces and actor_traces must be non-empty"
            )
        reasons.extend(trace_reasons)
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
    }


def evaluate_rollout_logprob_diff_payload(
    payload: Mapping[str, Any],
    *,
    require_release_profile: bool = False,
    require_traces: bool = True,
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
    )


def merge_gate_reports(reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Merge multi-rank Qwen4 strict gate reports (mirrors check_dsv4_vllm_gate.merge_reports)."""
    if not reports:
        raise ValueError("reports must be non-empty")
    valid_lp_reports = [r for r in reports if int(r["logprobs"]["tokens_compared"]) > 0]
    total_tokens = sum(int(r["logprobs"]["tokens_compared"]) for r in valid_lp_reports)
    total_mismatch = sum(int(r["logprobs"]["mismatch_count"]) for r in valid_lp_reports)
    weighted_mean_abs = (
        sum(
            float(r["logprobs"]["mean_abs_diff"]) * int(r["logprobs"]["tokens_compared"])
            for r in valid_lp_reports
        )
        / total_tokens
        if total_tokens
        else float("nan")
    )
    weighted_k3_kl = (
        sum(
            float(r["logprobs"]["k3_kl"]) * int(r["logprobs"]["tokens_compared"])
            for r in valid_lp_reports
        )
        / total_tokens
        if total_tokens
        else float("nan")
    )

    layer_map: dict[tuple[int, str], dict[str, Any]] = {}
    for report in reports:
        for row in report.get("layers", ()):
            key = (int(row["layer_id"]), str(row["layer_type"]))
            acc = layer_map.setdefault(
                key,
                {
                    "layer_id": key[0],
                    "layer_type": key[1],
                    "nodes_compared": 0,
                    "nodes_differ": 0,
                    "rollout_kernel_ids": set(),
                    "actor_kernel_ids": set(),
                    "route_mismatches": 0,
                    "block_selection_mismatches": 0,
                },
            )
            acc["nodes_compared"] += int(row["nodes_compared"])
            acc["nodes_differ"] += int(row["nodes_differ"])
            acc["rollout_kernel_ids"].update(row.get("rollout_kernel_ids", ()))
            acc["actor_kernel_ids"].update(row.get("actor_kernel_ids", ()))
            acc["route_mismatches"] += int(row.get("route_mismatches", 0))
            acc["block_selection_mismatches"] += int(row.get("block_selection_mismatches", 0))

    merged_layers = [
        {
            **row,
            "rollout_kernel_ids": sorted(row["rollout_kernel_ids"]),
            "actor_kernel_ids": sorted(row["actor_kernel_ids"]),
        }
        for _, row in sorted(layer_map.items())
    ]

    drifts = [
        {**r["first_drift"], "rank": rank_idx}
        for rank_idx, r in enumerate(reports)
        if r.get("first_drift") is not None
    ]
    earliest_drift = (
        min(drifts, key=lambda d: (d["layer_id"], d["index"], d["rank"])) if drifts else None
    )

    sel_keys = ("route_replay", "qsa_selected_block", "kv_fp4_scale", "gdn_state")
    merged_sel = {
        k: sum(int(r.get("selection_mismatches", {}).get(k, 0)) for r in reports) for k in sel_keys
    }
    failure_reasons = [msg for r in reports for msg in r.get("failure_reasons", ())]
    ref_wv = reports[0]["weight_version"]
    ref_prec = reports[0].get("precision")
    # The merge CLI also accepts saved JSON. Check its verdict against the evidence.
    for rank_idx, r in enumerate(reports):
        lp = r["logprobs"]
        if type(r["passed"]) is not bool:
            failure_reasons.append(f"rank {rank_idx} passed must be a boolean")
        elif r["passed"]:
            if (
                type(lp["tokens_compared"]) is not int
                or lp["tokens_compared"] <= 0
                or type(lp["mismatch_count"]) is not int
                or lp["mismatch_count"] != 0
                or r.get("first_drift") is not None
            ):
                failure_reasons.append(f"rank {rank_idx} verdict contradicts its drift evidence")
            _, _, errors = _check_provenance(r["weight_version"], r.get("precision"), False)
            failure_reasons.extend(f"rank {rank_idx} {msg}" for msg in errors)
    for rank_idx, r in enumerate(reports[1:], start=1):
        if r["weight_version"] != ref_wv:
            failure_reasons.append(
                f"rank {rank_idx} weight_version mismatch: {r['weight_version']!r} != {ref_wv!r}"
            )
        if r.get("precision") != ref_prec:
            failure_reasons.append(
                f"rank {rank_idx} precision mismatch: {r.get('precision')!r} != {ref_prec!r}"
            )
    return {
        "passed": all(r["passed"] is True for r in reports) and not failure_reasons,
        "failure_reasons": failure_reasons,
        "weight_version": ref_wv,
        "precision": ref_prec,
        "logprobs": {
            "tokens_compared": total_tokens,
            "mismatch_count": total_mismatch,
            "mismatch_rate": total_mismatch / total_tokens if total_tokens else 0.0,
            "max_abs_diff": max(
                (float(r["logprobs"]["max_abs_diff"]) for r in valid_lp_reports),
                default=float("nan"),
            ),
            "mean_abs_diff": weighted_mean_abs,
            "p95_abs_diff": max(
                (float(r["logprobs"]["p95_abs_diff"]) for r in valid_lp_reports),
                default=float("nan"),
            ),
            "p99_abs_diff": max(
                (float(r["logprobs"]["p99_abs_diff"]) for r in valid_lp_reports),
                default=float("nan"),
            ),
            "k3_kl": weighted_k3_kl,
            "pearson": min(
                (float(r["logprobs"]["pearson"]) for r in valid_lp_reports),
                default=float("nan"),
            ),
        },
        "first_drift": earliest_drift,
        "layers": merged_layers,
        "selection_mismatches": merged_sel,
        "per_rank": [
            {
                "passed": r["passed"] is True,
                "mismatch_count": int(r["logprobs"]["mismatch_count"]),
                "tokens_compared": int(r["logprobs"]["tokens_compared"]),
            }
            for r in reports
        ],
    }
