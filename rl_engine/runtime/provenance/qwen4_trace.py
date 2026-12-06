# SPDX-License-Identifier: Apache-2.0
"""QW4-02 ordered operator observations. Layer numbers are zero-based within each stack."""

from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict, dataclass, fields
from hashlib import sha256
from itertools import zip_longest
from typing import Any

import torch

from rl_engine.runtime.provenance.identity import stable_operator_path

HC = ("hc_combine", "hc_norm", "hc_lowrank_mix")
EMBEDDING = ("token_embedding", "hc_expand")
MOE = ("moe_router", "moe_routed_experts", "moe_shared_expert", "moe_combine")
GDN = ("gdn_proj", "gdn_conv", "gdn_gates", "gdn_scan", "gdn_out_norm", "gdn_out_proj")
QSA = (
    "qsa_qkv",
    "qsa_qk_norm",
    "qsa_mrope",
    "qsa_kv_fp4",
    "qsa_indexer",
    "qsa_block_select",
    "qsa_sparse_attn",
    "qsa_out_gate",
    "qsa_out_proj",
)
PLE = ("ple_ngram", "ple_proj", "ple_conv")
OUTPUT = ("hc_reduce", "final_norm", "final_rms_norm", "lm_head", "selected_token_logprob")
HC_STAGES = HC + ("hc_expand", "hc_reduce")
SUBLAYERS = {
    "embedding": EMBEDDING,
    "gdn": HC + GDN + MOE,
    "qsa": HC + QSA + MOE,
    "ple": PLE,
    "output": OUTPUT,
    "mtp": ("mtp_attention", "mtp_proj") + MOE,
    "vit": ("vit_attention", "vit_mlp", "vit_norm"),
}


def _digest(value, name):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError(f"{name}: expected lowercase SHA256 hex")


def _strings(obj, names):
    for name in names:
        value = getattr(obj, name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name}: expected a non-empty identifier")


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def resolve_kernel_id(operator_or_id: object) -> str:
    """Resolve an operator instance via runtime.provenance.identity or accept an ID string."""
    if isinstance(operator_or_id, str):
        if not operator_or_id.strip():
            raise ValueError("kernel_id: expected a non-empty identifier")
        return operator_or_id
    if operator_or_id is None or isinstance(
        operator_or_id, (bool, int, float, bytes, dict, list, tuple, set, type)
    ):
        raise ValueError("kernel_id: expected a non-empty identifier or operator instance")
    return str(stable_operator_path(operator_or_id))


def hash_tensor(tensor: torch.Tensor) -> str:
    """Hash logical values in row-major order, preserving dtype, shape and scalar bits."""
    if not isinstance(tensor, torch.Tensor):
        raise ValueError("tensor: expected a torch.Tensor")
    x = tensor.detach().cpu()
    metadata: list[Any] = [str(x.dtype), list(x.shape)]
    if x.layout != torch.strided:
        x = x.to_dense()
    if x.is_quantized:
        # Equal integer codes with different quantizers need distinct fingerprints.
        metadata.append(str(x.qscheme()))
        if x.qscheme() in (torch.per_tensor_affine, torch.per_tensor_symmetric):
            metadata.extend([x.q_scale(), x.q_zero_point()])
        else:
            metadata.extend(
                [
                    x.q_per_channel_axis(),
                    hash_tensor(x.q_per_channel_scales()),
                    hash_tensor(x.q_per_channel_zero_points()),
                ]
            )
        x = x.int_repr()
    x = x.resolve_conj().resolve_neg().contiguous().reshape(-1)
    if x.numel() == 0:
        raw = torch.empty(0, dtype=torch.uint8)
    else:
        # A one-element strided slice counts as contiguous even with a non-unit stride.
        if x.stride(0) != 1:
            x = x.clone(memory_format=torch.contiguous_format)
        raw = x.view(torch.uint8)
        if sys.byteorder == "big" and x.element_size() > 1:
            # Complex numbers store two adjacent real scalars, each with its own byte order.
            width = x.element_size() // (2 if x.is_complex() else 1)
            raw = raw.reshape(-1, width).flip([1]).reshape(-1)
    digest = sha256(_json(metadata).encode() + b"\0")
    digest.update(raw.numpy().tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class Topology:
    fsdp: int
    ep: int
    sp: int
    ple_parallel: int
    tp: int

    def __post_init__(self):
        for name, degree in asdict(self).items():
            if type(degree) is not int or degree <= 0:
                raise ValueError(f"topology.{name}: expected a positive integer")


@dataclass(frozen=True)
class RuntimeProvenance:
    checkpoint_revision: str
    weight_hash: str
    requested_backend: str
    actual_backend: str
    kernel_schedule_id: str
    accumulator_dtype: str
    quant_scale_rounding_id: str
    gdn_state_dtype: str
    qsa_indexer_dtype: str
    ple_placement: str
    ple_dtype: str
    split_policy: str
    topology: Topology
    fallback_state: bool

    def __post_init__(self):
        _strings(
            self,
            (
                "checkpoint_revision",
                "requested_backend",
                "actual_backend",
                "kernel_schedule_id",
                "accumulator_dtype",
                "quant_scale_rounding_id",
                "ple_placement",
                "split_policy",
            ),
        )
        _digest(self.weight_hash, "weight_hash")
        if self.gdn_state_dtype not in ("float32", "bfloat16"):
            raise ValueError("gdn_state_dtype must be float32 or bfloat16")
        if self.qsa_indexer_dtype not in ("bfloat16", "fp8"):
            raise ValueError("qsa_indexer_dtype must be bfloat16 or fp8")
        if self.ple_dtype not in ("bfloat16", "fp8"):
            raise ValueError("ple_dtype must be bfloat16 or fp8")
        if not isinstance(self.topology, Topology):
            raise ValueError("topology must be a Topology")
        if type(self.fallback_state) is not bool:
            raise ValueError("fallback_state must be boolean")


@dataclass(frozen=True)
class OperatorTraceRecord:
    layer_id: int
    layer_type: str
    sublayer: str
    hc_stream: int | None
    tensor_role: str
    requested_backend: str
    actual_backend: str
    kernel_id: str
    fallback_used: bool
    accumulation_dtype: str
    schedule_id: str
    split_policy: str
    tensor_hash: str
    weight_hash: str
    route_replay_hash: str | None = None
    qsa_selected_block_hash: str | None = None
    kv_fp4_scale_hash: str | None = None
    gdn_state_hash: str | None = None
    ple_conv_state_hash: str | None = None

    @property
    def key(self):
        return self.layer_id, self.layer_type, self.sublayer, self.hc_stream, self.tensor_role

    def __post_init__(self):
        _strings(
            self,
            (
                "layer_type",
                "tensor_role",
                "requested_backend",
                "actual_backend",
                "kernel_id",
                "accumulation_dtype",
                "schedule_id",
                "split_policy",
            ),
        )
        layer, kind = self.layer_id, self.layer_type
        if type(layer) is not int or kind not in SUBLAYERS:
            raise ValueError(f"invalid layer_id/layer_type: {layer!r}, {kind!r}")
        limits = {
            "embedding": 1,
            "gdn": 40,
            "qsa": 40,
            "ple": 40,
            "output": 40,
            "mtp": 1,
            "vit": 27,
        }
        if not 0 <= layer < limits[kind]:
            raise ValueError(f"layer_id {layer} outside {kind} stack")
        if kind in ("gdn", "qsa") and (kind == "qsa") != (layer % 4 == 3):
            raise ValueError(f"layer_type {kind} conflicts with backbone layer_id {layer}")
        if kind == "ple" and layer != 2:
            raise ValueError("PLE requires layer_id 2")
        if kind == "output" and layer not in (3, 39):
            raise ValueError("output requires terminal backbone layer_id 3 or 39")
        allowed = SUBLAYERS[kind]
        if kind == "qsa" and layer == 39:
            allowed += OUTPUT
        if self.sublayer not in allowed:
            raise ValueError(f"sublayer {self.sublayer!r} outside {kind} layer {layer}")
        if self.hc_stream is not None and (
            type(self.hc_stream) is not int
            or not 0 <= self.hc_stream < 4
            or self.sublayer not in HC_STAGES
        ):
            raise ValueError("hc_stream must be None or a stream index 0..3 at an HC stage")
        if type(self.fallback_used) is not bool:
            raise ValueError("fallback_used must be boolean")
        _digest(self.tensor_hash, "tensor_hash")
        _digest(self.weight_hash, "weight_hash")
        # Require a digest where the state is observed; earlier projections may not have it yet.
        for name, applicable, required in (
            ("gdn_state_hash", kind == "gdn", self.sublayer == "gdn_scan"),
            ("ple_conv_state_hash", kind == "ple", self.sublayer == "ple_conv"),
            (
                "route_replay_hash",
                self.sublayer in MOE,
                self.sublayer in ("moe_router", "moe_routed_experts"),
            ),
            (
                "qsa_selected_block_hash",
                kind == "qsa",
                self.sublayer in ("qsa_block_select", "qsa_sparse_attn"),
            ),
            ("kv_fp4_scale_hash", kind == "qsa", self.sublayer == "qsa_kv_fp4"),
        ):
            value = getattr(self, name)
            if value is not None and not applicable:
                raise ValueError(f"{name} forbidden at {self.key}")
            if required or value is not None:
                _digest(value, name)


@dataclass(frozen=True)
class OperatorTrace:
    header: RuntimeProvenance
    records: tuple[OperatorTraceRecord, ...]

    def __post_init__(self):
        if not isinstance(self.header, RuntimeProvenance):
            raise ValueError("invalid provenance header")
        if not isinstance(self.records, tuple) or not self.records:
            raise ValueError("records must be a non-empty ordered tuple")
        if not all(isinstance(row, OperatorTraceRecord) for row in self.records):
            raise ValueError("invalid operator record")

    def to_json(self) -> str:
        payload = asdict(self)
        return _json({"payload": payload, "sha256": sha256(_json(payload).encode()).hexdigest()})

    @classmethod
    def from_json(cls, data: str, *, expected_sha256: str | None = None) -> OperatorTrace:
        """An independently retained payload digest also detects a replaced envelope."""
        if not isinstance(data, str):
            raise ValueError("trace JSON must be a string")
        if expected_sha256 is not None:
            _digest(expected_sha256, "expected_sha256")
        try:
            envelope = json.loads(data)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid trace JSON: {exc}") from exc
        if (
            not isinstance(envelope, dict)
            or set(envelope) != {"payload", "sha256"}
            or not isinstance(envelope["payload"], dict)
            or not isinstance(envelope["sha256"], str)
        ):
            raise ValueError("invalid trace envelope")
        payload = envelope["payload"]
        digest = sha256(_json(payload).encode()).hexdigest()
        if envelope["sha256"] != digest or expected_sha256 not in (None, digest):
            raise ValueError("trace SHA256 mismatch")
        if (
            set(payload) != {"header", "records"}
            or not isinstance(payload["header"], dict)
            or not isinstance(payload["records"], list)
            or not all(isinstance(row, dict) for row in payload["records"])
        ):
            raise ValueError("invalid trace payload")
        header = dict(payload["header"])
        if not isinstance(header.get("topology"), dict):
            raise ValueError("invalid trace topology")
        try:
            header["topology"] = Topology(**header["topology"])
            return cls(
                RuntimeProvenance(**header),
                tuple(OperatorTraceRecord(**row) for row in payload["records"]),
            )
        except (KeyError, TypeError) as exc:
            raise ValueError(f"invalid trace schema: {exc}") from exc


def assert_strict_provenance(trace: OperatorTrace) -> None:
    """Reject fallback and backend substitution at both run and operator scope."""
    if not isinstance(trace, OperatorTrace):
        raise ValueError("trace must be an OperatorTrace")
    issues = []
    header = trace.header
    if header.fallback_state:
        issues.append("header.fallback_state")
    if header.requested_backend != header.actual_backend:
        issues.append(f"header backend: {header.requested_backend} -> {header.actual_backend}")
    for index, record in enumerate(trace.records):
        if record.fallback_used:
            issues.append(f"record[{index}].fallback_used")
        if record.requested_backend != record.actual_backend:
            issues.append(
                f"record[{index}] backend: {record.requested_backend} -> "
                f"{record.actual_backend}"
            )
    if issues:
        raise ValueError("; ".join(issues))


@dataclass(frozen=True)
class TraceComparison:
    aligned: bool
    index: int | None = None
    train_key: tuple[Any, ...] | None = None
    rollout_key: tuple[Any, ...] | None = None
    differences: tuple[str, ...] = ()


def compare_traces(train: OperatorTrace, rollout: OperatorTrace) -> TraceComparison:
    """Compare header first, then observations in visit order (including repeated keys)."""
    if not isinstance(train, OperatorTrace) or not isinstance(rollout, OperatorTrace):
        raise ValueError("compare_traces expects two OperatorTrace instances")
    differences = tuple(
        f"header.{f.name}"
        for f in fields(train.header)
        if getattr(train.header, f.name) != getattr(rollout.header, f.name)
    )
    if differences:
        return TraceComparison(False, differences=differences)
    for index, (left, right) in enumerate(zip_longest(train.records, rollout.records)):
        if left is None or right is None:
            return TraceComparison(
                False,
                index,
                left.key if left is not None else None,
                right.key if right is not None else None,
                ("missing_record",),
            )
        differences = tuple(
            f.name for f in fields(left) if getattr(left, f.name) != getattr(right, f.name)
        )
        if differences:
            return TraceComparison(False, index, left.key, right.key, differences)
    return TraceComparison(True)
