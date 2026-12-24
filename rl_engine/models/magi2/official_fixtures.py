# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Official MAGI-2 Preview layer fixtures for T2VA (RFC #1114 row 03).

Pure schema, limit, weight-slice, and validation logic for the row 03 capture.
No SandAI checkout, CUDA, or multi-GB weights are required to import or test this
module; the opt-in runtime driver lives in ``official_fixtures_runner``.

Contract (RFC #1114 row 03 + review clarifications):
- The official SandAI code runs at ``CP1/EP1`` with only the input/output adapters
  and layers 0-2 loaded (layers 0-1 dense, layer 2 the first MoE layer).
- Seeds 17, 18, 19 with both CFG branches give six calibration inputs. Seed 42 is
  held out and never contributes to a published limit.
- Forward inputs/outputs are saved as released (BF16) and in FP32. Gradients are
  saved for the adapters and the two dense layers only; layer 2's released routed
  expert kernel is forward-only. Module taps additionally cover ``mlp`` in all
  three layers, ``moe_mlp`` and ``_route`` in layer 2, and all weights of layer 2
  and the adapters.
- Limits are published per tensor name as twice the largest observed difference
  over the six calibration inputs, in relative L2 and in maximum absolute error
  divided by the reference RMS. A relative L2 limit of 1 or more is recorded as
  invalid (it would pass an all-zero tensor) instead of being published as usable.
- Weight slices use the canonical Preview weight keys, dtypes, and SHA-256
  digests; the effective router bias copied from ``expert_bias_ema`` is tracked
  separately from the stored ``expert_bias`` hash.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from rl_engine.models.magi2.checkpoint_identity import (
    MODEL_ID,
    SANDAI_CODE_REVISION,
    SANDAI_WEIGHTS_REPO,
    SANDAI_WEIGHTS_REVISION,
    expected_preview_weight_keys,
)
from rl_engine.models.magi2.evidence import TensorRecord, TensorSummary, tensor_digest

FIXTURE_SCHEMA_VERSION = "magi2-preview-fixtures-v1"
ROW_NUMBER = "03"
ROW_NAME = "official_fixtures_t2va"

REDUCED_NUM_LAYERS = 3
REDUCED_MM_LAYERS: tuple[int, ...] = (0, 1)
REDUCED_MOE_LAYERS: tuple[int, ...] = (2,)
REDUCED_LAYERS: tuple[int, ...] = (0, 1, 2)
DENSE_LAYERS: tuple[int, ...] = (0, 1)
MOE_LAYER = 2

CALIBRATION_SEEDS: tuple[int, ...] = (17, 18, 19)
HELD_OUT_SEED = 42
CFG_BRANCHES: tuple[str, ...] = ("positive", "negative")
PRECISIONS: tuple[str, ...] = ("released_bf16", "fp32")
PUBLISHED_SEEDS: tuple[int, ...] = (CALIBRATION_SEEDS[0], HELD_OUT_SEED)
MIN_CALIBRATION_INPUTS = 6
_SUMMARY_VERIFY_NUMEL_LIMIT = 1 << 20
STRUCTURAL_FORWARD_TENSORS: tuple[str, ...] = ("layers.2.mlp.moe_mlp._route.expert_ids",)
CONSTANT_OUTPUT_GRADIENT_TENSORS: tuple[str, ...] = (
    "pre_adapter.output_grad",
    "post_adapter.output_grad",
    "layers.0.output_grad",
    "layers.1.output_grad",
)

# Required per-layer/module tap tensor names. ``mlp`` exists in every layer;
# ``moe_mlp`` and ``_route`` only in the first MoE layer (layer 2).
REQUIRED_FORWARD_TENSORS: tuple[str, ...] = (
    "pre_adapter.input",
    "pre_adapter.output",
    "post_adapter.input",
    "post_adapter.output",
    "layers.0.input",
    "layers.0.output",
    "layers.1.input",
    "layers.1.output",
    "layers.2.input",
    "layers.2.output",
    "layers.0.mlp.input",
    "layers.0.mlp.output",
    "layers.1.mlp.input",
    "layers.1.mlp.output",
    "layers.2.mlp.input",
    "layers.2.mlp.output",
    "layers.2.mlp.moe_mlp.input",
    "layers.2.mlp.moe_mlp.output",
    "layers.2.mlp.moe_mlp._route.expert_weights",
    "layers.2.mlp.moe_mlp._route.expert_ids",
)
REQUIRED_GRADIENT_TENSORS: tuple[str, ...] = CONSTANT_OUTPUT_GRADIENT_TENSORS
_NON_PARAMETER_WEIGHT_GRADIENT_EXCLUSIONS: frozenset[str] = frozenset({"pre_adapter.rope.bands"})
_PARAMETER_GRADIENT_LAYERS: frozenset[int] = frozenset(DENSE_LAYERS)

EXPECTED_WEIGHT_SLICE_KEYS: frozenset[str] = expected_preview_weight_keys(
    num_layers=REDUCED_NUM_LAYERS,
    mm_layers=REDUCED_MM_LAYERS,
    moe_layers=REDUCED_MOE_LAYERS,
)

_ROUTER_BIAS_SUFFIX = "mlp.moe_mlp.router.expert_bias"
_ROUTER_BIAS_EMA_SUFFIX = "mlp.moe_mlp.router.expert_bias_ema"


class FixtureValidationError(ValueError):
    """Raised when row 03 fixture metadata or artifacts violate the contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise FixtureValidationError(message)


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    )


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _finite(value: Any, name: str) -> float:
    _require(
        isinstance(value, (int, float)) and not isinstance(value, bool),
        f"{name} must be a number, got {type(value).__name__}",
    )
    value_f = float(value)
    _require(math.isfinite(value_f), f"{name} must be finite, got {value!r}")
    return value_f


def _dtype_name(tensor: torch.Tensor) -> str:
    return str(tensor.dtype).replace("torch.", "")


def expected_parameter_gradient_names(
    weight_slice_keys: Sequence[str] | Mapping[str, Any] = EXPECTED_WEIGHT_SLICE_KEYS,
) -> frozenset[str]:
    """Derive parameter-gradient names for adapters + dense layers 0/1.

    Gradient tensors come from the trainable parameters in the exported slices.
    ``pre_adapter.rope.bands`` is a buffer, not a parameter, and therefore has
    no gradient entry.
    """
    names: set[str] = set()
    for key in weight_slice_keys:
        if key in _NON_PARAMETER_WEIGHT_GRADIENT_EXCLUSIONS:
            continue
        if key.startswith(("pre_adapter.", "post_adapter.")):
            names.add(f"{key}.grad")
            continue
        prefix = "block.layers."
        if not key.startswith(prefix):
            continue
        parts = key.split(".", 3)
        if len(parts) != 4:
            continue
        try:
            layer = int(parts[2])
        except ValueError:
            continue
        if layer in _PARAMETER_GRADIENT_LAYERS:
            names.add(f"layers.{layer}.{parts[3]}.grad")
    return frozenset(names)


# ---------------------------------------------------------------------------
# Reduced model / weight key selection
# ---------------------------------------------------------------------------


def build_reduced_arch_config(arch_config: Mapping[str, Any]) -> dict[str, Any]:
    """Return the Preview arch config restricted to adapters + layers 0-2.

    Every other architecture field is preserved so layers 0-2 see the released
    widths, heads, sinks, mHC, and MoE parameters.
    """
    moe_config = dict(arch_config.get("moe_config") or {})
    moe_layers = tuple(arch_config.get("moe_layers", moe_config.get("moe_layers", ())))
    mm_layers = tuple(arch_config.get("mm_layers", ()))
    _require(
        MOE_LAYER in moe_layers,
        f"released config must place the first MoE layer at index {MOE_LAYER}; got {moe_layers}",
    )
    _require(
        all(layer in mm_layers for layer in REDUCED_MM_LAYERS),
        f"released config must keep layers {REDUCED_MM_LAYERS} dense; got mm_layers={mm_layers}",
    )
    reduced = dict(arch_config)
    reduced["num_layers"] = REDUCED_NUM_LAYERS
    reduced["mm_layers"] = list(REDUCED_MM_LAYERS)
    moe_config["moe_layers"] = list(REDUCED_MOE_LAYERS)
    reduced["moe_config"] = moe_config
    return reduced


def build_reduced_engine_config(engine_config: Mapping[str, Any]) -> dict[str, Any]:
    """Return the released engine config with the required ``CP1/EP1`` override."""
    reduced = dict(engine_config)
    reduced["cp_size"] = 1
    reduced["ep_size"] = 1
    reduced["dp_size"] = 1
    reduced["cp_strategy"] = "none"
    return reduced


def select_preview_weight_keys(keys: Sequence[str]) -> tuple[str, ...]:
    """Select adapters + layers 0-2 keys from a Preview checkpoint key sequence."""
    selected: list[str] = []
    for key in keys:
        if key.startswith(("pre_adapter.", "post_adapter.")):
            selected.append(key)
            continue
        if key.startswith("block.layers."):
            parts = key.split(".", 3)
            try:
                layer = int(parts[2])
            except (IndexError, ValueError):
                continue
            if layer in REDUCED_LAYERS:
                selected.append(key)
    return tuple(sorted(set(selected)))


def required_weight_slice_keys() -> frozenset[str]:
    return EXPECTED_WEIGHT_SLICE_KEYS


def classify_weight_key(key: str) -> str:
    """Classify a canonical Preview weight key as ``adapter``/``dense``/``moe``."""
    if key.startswith(("pre_adapter.", "post_adapter.")):
        return "adapter"
    if key.startswith("block.layers."):
        parts = key.split(".", 3)
        if len(parts) >= 3:
            try:
                layer = int(parts[2])
            except ValueError:
                layer = -1
            if layer in DENSE_LAYERS:
                return "dense"
            if layer == MOE_LAYER:
                return "moe"
    raise FixtureValidationError(f"unexpected weight key outside adapters/layers 0-2: {key!r}")


# ---------------------------------------------------------------------------
# Limits and run-to-run drift
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TensorLimit:
    """Published per-tensor limit from the six calibration inputs."""

    tensor_key: str
    calibration_inputs: tuple[str, ...]
    rel_l2_limit: float
    max_abs_over_ref_rms_limit: float
    valid: bool
    reason: str | None = None

    def __post_init__(self) -> None:
        _require(bool(self.tensor_key), "limit tensor_key must be non-empty")
        _require(
            self.tensor_key not in STRUCTURAL_FORWARD_TENSORS,
            f"structural tensor {self.tensor_key!r} must not carry a numeric limit",
        )
        _require(
            len(self.calibration_inputs) == MIN_CALIBRATION_INPUTS,
            f"limit {self.tensor_key!r} needs exactly {MIN_CALIBRATION_INPUTS} "
            f"calibration inputs, got {len(self.calibration_inputs)}",
        )
        _require(
            len(set(self.calibration_inputs)) == len(self.calibration_inputs),
            f"limit {self.tensor_key!r} has duplicate calibration inputs",
        )
        _finite(self.rel_l2_limit, f"{self.tensor_key}.rel_l2_limit")
        _finite(
            self.max_abs_over_ref_rms_limit,
            f"{self.tensor_key}.max_abs_over_ref_rms_limit",
        )
        _require(
            self.rel_l2_limit >= 0.0 and self.max_abs_over_ref_rms_limit >= 0.0,
            f"limit {self.tensor_key!r} must be non-negative",
        )
        if self.rel_l2_limit >= 1.0:
            _require(
                not self.valid and bool(self.reason),
                f"limit {self.tensor_key!r} has relative L2 limit >= 1 and must be "
                "recorded invalid with a reason",
            )
        elif self.valid:
            _require(
                self.reason is None,
                f"valid limit {self.tensor_key!r} must not carry an invalid reason",
            )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TensorLimit":
        return cls(
            tensor_key=data["tensor_key"],
            calibration_inputs=tuple(data["calibration_inputs"]),
            rel_l2_limit=data["rel_l2_limit"],
            max_abs_over_ref_rms_limit=data["max_abs_over_ref_rms_limit"],
            valid=data["valid"],
            reason=data.get("reason"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "tensor_key": self.tensor_key,
            "calibration_inputs": list(self.calibration_inputs),
            "rel_l2_limit": self.rel_l2_limit,
            "max_abs_over_ref_rms_limit": self.max_abs_over_ref_rms_limit,
            "valid": self.valid,
            "reason": self.reason,
        }


def _pair_difference_stats(released: torch.Tensor, fp32: torch.Tensor) -> tuple[float, float]:
    """Return ``(rel_l2, max_abs_over_ref_rms)`` computed in float64."""
    _require(
        isinstance(released, torch.Tensor) and isinstance(fp32, torch.Tensor),
        "limit comparison expects torch.Tensor pairs",
    )
    _require(
        released.shape == fp32.shape,
        f"limit comparison shape mismatch: {tuple(released.shape)} vs {tuple(fp32.shape)}",
    )
    if released.numel() == 0:
        return 0.0, 0.0
    ref = fp32.detach().to(device="cpu", dtype=torch.float64)
    got = released.detach().to(device="cpu", dtype=torch.float64)
    _require(bool(torch.isfinite(ref).all()), "FP32 reference contains non-finite values")
    _require(bool(torch.isfinite(got).all()), "released tensor contains non-finite values")
    diff = got - ref
    ref_norm = float(torch.linalg.vector_norm(ref).item())
    ref_abs_max = float(ref.abs().max().item())
    diff_norm = float(torch.linalg.vector_norm(diff).item())
    diff_abs_max = float(diff.abs().max().item())
    if ref_abs_max == 0.0:
        _require(
            diff_abs_max == 0.0,
            "reference is all zeros but released tensor is not all zeros",
        )
        return 0.0, 0.0
    rel_l2 = diff_norm / ref_norm if ref_norm > 0.0 else 0.0
    ref_rms = ref_norm / math.sqrt(ref.numel())
    max_abs_over_rms = diff_abs_max / ref_rms
    return rel_l2, max_abs_over_rms


def compute_limit_stats(
    tensor_key: str,
    calibration_pairs: Sequence[tuple[str, torch.Tensor, torch.Tensor]],
) -> tuple[tuple[str, ...], float, float]:
    """Return ``(input_ids, max_rel_l2, max_abs_over_ref_rms)`` over pairs."""
    _require(bool(tensor_key), "tensor_key must be non-empty")
    sample_ids = [sample_id for sample_id, _, _ in calibration_pairs]
    _require(
        len(set(sample_ids)) == len(sample_ids),
        f"duplicate calibration sample id for tensor {tensor_key!r}",
    )
    max_rel_l2 = 0.0
    max_abs_rms = 0.0
    for sample_id, released, fp32 in calibration_pairs:
        _require(bool(sample_id), "calibration sample id must be non-empty")
        rel_l2, max_abs_rms_value = _pair_difference_stats(released, fp32)
        max_rel_l2 = max(max_rel_l2, rel_l2)
        max_abs_rms = max(max_abs_rms, max_abs_rms_value)
    return tuple(sample_ids), max_rel_l2, max_abs_rms


def make_tensor_limit(
    tensor_key: str,
    calibration_inputs: Sequence[str],
    max_rel_l2: float,
    max_abs_over_ref_rms: float,
) -> TensorLimit:
    """Build a published limit from already-aggregated maximum differences."""
    _require(
        len(calibration_inputs) == MIN_CALIBRATION_INPUTS,
        f"tensor {tensor_key!r} needs exactly {MIN_CALIBRATION_INPUTS} calibration "
        f"inputs, got {len(calibration_inputs)}",
    )
    _require(
        len(set(calibration_inputs)) == len(calibration_inputs),
        f"duplicate calibration input for tensor {tensor_key!r}",
    )
    rel_l2_limit = 2.0 * max_rel_l2
    max_abs_limit = 2.0 * max_abs_over_ref_rms
    valid = rel_l2_limit < 1.0
    reason = (
        None
        if valid
        else "relative L2 limit >= 1 would pass an all-zero tensor; rely on operator check"
    )
    return TensorLimit(
        tensor_key=tensor_key,
        calibration_inputs=tuple(calibration_inputs),
        rel_l2_limit=rel_l2_limit,
        max_abs_over_ref_rms_limit=max_abs_limit,
        valid=valid,
        reason=reason,
    )


def compute_tensor_limit(
    tensor_key: str,
    calibration_pairs: Sequence[tuple[str, torch.Tensor, torch.Tensor]],
) -> TensorLimit:
    """Compute one published limit from ``(sample_id, released, fp32)`` pairs."""
    _require(
        len(calibration_pairs) == MIN_CALIBRATION_INPUTS,
        f"tensor {tensor_key!r} needs exactly {MIN_CALIBRATION_INPUTS} calibration "
        f"inputs, got {len(calibration_pairs)}",
    )
    sample_ids, max_rel_l2, max_abs_rms = compute_limit_stats(tensor_key, calibration_pairs)
    return make_tensor_limit(tensor_key, sample_ids, max_rel_l2, max_abs_rms)


def compute_tensor_limits(
    per_tensor_pairs: Mapping[str, Sequence[tuple[str, torch.Tensor, torch.Tensor]]],
) -> dict[str, TensorLimit]:
    return {
        key: compute_tensor_limit(key, pairs) for key, pairs in sorted(per_tensor_pairs.items())
    }


@dataclass(frozen=True)
class RouteAgreementRecord:
    """Exact released-vs-FP32 route index agreement for one calibration input."""

    input_id: str
    exact_match_count: int
    total_count: int
    agreement_fraction: float

    def __post_init__(self) -> None:
        _require(bool(self.input_id), "route agreement input_id must be non-empty")
        _require(
            isinstance(self.exact_match_count, int) and self.exact_match_count >= 0,
            "route agreement exact_match_count must be a non-negative integer",
        )
        _require(
            isinstance(self.total_count, int) and self.total_count > 0,
            "route agreement total_count must be positive",
        )
        _require(
            self.exact_match_count <= self.total_count,
            "route agreement exact_match_count exceeds total_count",
        )
        fraction = _finite(self.agreement_fraction, "route_agreement.agreement_fraction")
        _require(
            0.0 <= fraction <= 1.0,
            "route agreement fraction must be in [0, 1]",
        )
        _require(
            math.isclose(
                fraction,
                self.exact_match_count / self.total_count,
                rel_tol=0.0,
                abs_tol=1e-12,
            ),
            "route agreement fraction does not match counts",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_id": self.input_id,
            "exact_match_count": self.exact_match_count,
            "total_count": self.total_count,
            "agreement_fraction": self.agreement_fraction,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RouteAgreementRecord":
        return cls(
            input_id=data["input_id"],
            exact_match_count=int(data["exact_match_count"]),
            total_count=int(data["total_count"]),
            agreement_fraction=data["agreement_fraction"],
        )


@dataclass(frozen=True)
class DriftRecord:
    """Run-to-run drift for one tensor key (same precision, repeated capture)."""

    tensor_key: str
    run_a_sha256: str
    run_b_sha256: str
    bitwise_equal: bool
    max_abs_diff: float
    rel_l2: float
    nonfinite: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "tensor_key": self.tensor_key,
            "run_a_sha256": self.run_a_sha256,
            "run_b_sha256": self.run_b_sha256,
            "bitwise_equal": self.bitwise_equal,
            "max_abs_diff": self.max_abs_diff,
            "rel_l2": self.rel_l2,
            "nonfinite": self.nonfinite,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DriftRecord":
        return cls(
            tensor_key=data["tensor_key"],
            run_a_sha256=data["run_a_sha256"],
            run_b_sha256=data["run_b_sha256"],
            bitwise_equal=data["bitwise_equal"],
            max_abs_diff=data["max_abs_diff"],
            rel_l2=data["rel_l2"],
            nonfinite=data.get("nonfinite", False),
        )


def compute_drift(
    run_a: Mapping[str, torch.Tensor],
    run_b: Mapping[str, torch.Tensor],
) -> dict[str, DriftRecord]:
    """Compare two repeated captures tensor-by-tensor; report, never hide, drift."""
    _require(
        set(run_a) == set(run_b),
        f"drift comparison key mismatch: {sorted(set(run_a) ^ set(run_b))}",
    )
    records: dict[str, DriftRecord] = {}
    for key in sorted(run_a):
        a = run_a[key].detach().to("cpu").contiguous()
        b = run_b[key].detach().to("cpu").contiguous()
        _require(
            a.shape == b.shape and a.dtype == b.dtype,
            f"drift comparison shape/dtype mismatch for {key!r}",
        )
        sha_a = tensor_digest(a)
        sha_b = tensor_digest(b)
        af = a.to(torch.float64)
        bf = b.to(torch.float64)
        nonfinite = not (bool(torch.isfinite(af).all()) and bool(torch.isfinite(bf).all()))
        if nonfinite or a.numel() == 0:
            max_abs = 0.0 if a.numel() == 0 else float("inf")
            rel_l2 = 0.0 if a.numel() == 0 else float("inf")
            nonfinite = nonfinite
        else:
            diff = af - bf
            max_abs = float(diff.abs().max().item())
            ref_norm = float(torch.linalg.vector_norm(af).item())
            diff_norm = float(torch.linalg.vector_norm(diff).item())
            rel_l2 = diff_norm / ref_norm if ref_norm > 0.0 else 0.0
        records[key] = DriftRecord(
            tensor_key=key,
            run_a_sha256=sha_a,
            run_b_sha256=sha_b,
            bitwise_equal=sha_a == sha_b and bool(torch.equal(a, b)),
            max_abs_diff=max_abs,
            rel_l2=rel_l2,
            nonfinite=nonfinite,
        )
    return records


# ---------------------------------------------------------------------------
# Artifact references and manifest records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TensorRef:
    """Reference to one tensor slice stored inside a raw ``.pt`` capture artifact."""

    name: str
    artifact: str
    subtensor: str
    record: TensorRecord
    slice_axis: int | None = None
    slice_start: int | None = None
    slice_end: int | None = None
    gather_axis: int | None = None
    gather_indices_artifact: str | None = None

    def __post_init__(self) -> None:
        _require(bool(self.name), "tensor ref name must be non-empty")
        _require(bool(self.artifact), "tensor ref artifact path must be non-empty")
        _require(bool(self.subtensor), "tensor ref subtensor key must be non-empty")
        _require(
            isinstance(self.record, TensorRecord),
            "tensor ref record must be a TensorRecord",
        )
        _require(
            self.record.key == self.name,
            f"tensor ref name {self.name!r} != record.key {self.record.key!r}",
        )
        if (self.slice_axis is None) != (self.slice_start is None):
            raise FixtureValidationError("slice_axis and slice_start must be set together")
        if self.slice_axis is not None:
            _require(
                self.slice_axis >= 0
                and self.slice_start >= 0
                and self.slice_end >= self.slice_start,
                f"invalid slice spec for {self.name!r}",
            )
        _require(
            (self.gather_axis is None) == (self.gather_indices_artifact is None),
            f"gather_axis and gather_indices_artifact must be set together for {self.name!r}",
        )
        _require(
            self.gather_axis is None or self.slice_axis is None,
            f"tensor ref {self.name!r} cannot combine slice and gather",
        )
        if self.gather_axis is not None:
            _require(
                self.gather_axis >= 0
                and bool(self.gather_indices_artifact)
                and not Path(self.gather_indices_artifact).is_absolute(),
                f"invalid gather spec for {self.name!r}",
            )

    @property
    def has_slice(self) -> bool:
        return self.slice_axis is not None

    @property
    def has_gather(self) -> bool:
        return self.gather_axis is not None

    def _extract_with_payload(
        self,
        artifact_root: str | Path,
        payload: Mapping[str, Any] | None = None,
        indices_cache: dict[Path, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        _require(not Path(self.artifact).is_absolute(), "artifact path must be relative")
        path = Path(artifact_root) / self.artifact
        if payload is None:
            _require(path.is_file(), f"missing capture artifact: {path}")
            payload = torch.load(path, map_location="cpu", weights_only=True)
        _require(isinstance(payload, Mapping), f"artifact {path} must be a mapping")
        tensors = payload.get("tensors")
        _require(
            isinstance(tensors, Mapping) and self.subtensor in tensors,
            f"artifact {path} missing tensor key {self.subtensor!r}",
        )
        tensor = tensors[self.subtensor]
        _require(isinstance(tensor, torch.Tensor), f"tensor {self.subtensor!r} is not a tensor")
        if self.has_slice:
            _require(
                self.slice_axis < tensor.ndim,
                f"slice axis {self.slice_axis} out of range for {self.name!r}",
            )
            index = [slice(None)] * tensor.ndim
            index[self.slice_axis] = slice(self.slice_start, self.slice_end)
            tensor = tensor[tuple(index)]
        if self.has_gather:
            _require(
                self.gather_axis < tensor.ndim,
                f"gather axis {self.gather_axis} out of range for {self.name!r}",
            )
            idx_path = Path(artifact_root) / self.gather_indices_artifact
            _require(idx_path.is_file(), f"missing gather-index artifact: {idx_path}")
            if indices_cache is not None and idx_path in indices_cache:
                indices = indices_cache[idx_path]
            else:
                index_payload = torch.load(idx_path, map_location="cpu", weights_only=True)
                indices = index_payload["tensors"]["indices"]
                if indices_cache is not None:
                    indices_cache[idx_path] = indices
            _require(
                indices.ndim == 1,
                f"gather indices for {self.name!r} must be 1-D",
            )
            tensor = tensor.index_select(self.gather_axis, indices.to(torch.int64))
        return tensor.contiguous()

    def extract(self, artifact_root: str | Path) -> torch.Tensor:
        return self._extract_with_payload(artifact_root)

    def verify(
        self,
        artifact_root: str | Path,
        *,
        payload: Mapping[str, Any] | None = None,
        indices_cache: dict[Path, torch.Tensor] | None = None,
    ) -> None:
        tensor = self._extract_with_payload(
            artifact_root, payload=payload, indices_cache=indices_cache
        )
        _require(
            _dtype_name(tensor) == self.record.dtype,
            f"dtype mismatch for {self.name!r}: expected {self.record.dtype}, "
            f"got {_dtype_name(tensor)}",
        )
        _require(
            tuple(tensor.shape) == tuple(self.record.shape),
            f"shape mismatch for {self.name!r}: expected {tuple(self.record.shape)}, "
            f"got {tuple(tensor.shape)}",
        )
        digest = tensor_digest(tensor)
        _require(
            digest == self.record.sha256,
            f"digest mismatch for {self.name!r}: expected {self.record.sha256}, got {digest}",
        )
        # The SHA256 digest already covers every byte; recomputing the
        # float64 summary is redundant for multi-GB parameter/activation tensors
        # and dominates verification time, so only compare it for smaller views.
        if tensor.numel() <= _SUMMARY_VERIFY_NUMEL_LIMIT:
            summary = TensorSummary.from_tensor(tensor)
            _require(
                summary == self.record.summary,
                f"summary mismatch for {self.name!r}",
            )

    @classmethod
    def from_tensor(
        cls,
        *,
        name: str,
        artifact: str,
        subtensor: str,
        tensor: torch.Tensor,
        slice_axis: int | None = None,
        slice_start: int | None = None,
        slice_end: int | None = None,
        gather_axis: int | None = None,
        gather_indices_artifact: str | None = None,
        modality: str = "shared",
    ) -> "TensorRef":
        record = TensorRecord.from_tensor(
            tensor,
            key=name,
            modality=modality,
            layout="contiguous",
            device=str(tensor.device),
        )
        return cls(
            name=name,
            artifact=artifact,
            subtensor=subtensor,
            record=record,
            slice_axis=slice_axis,
            slice_start=slice_start,
            slice_end=slice_end,
            gather_axis=gather_axis,
            gather_indices_artifact=gather_indices_artifact,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "artifact": self.artifact,
            "subtensor": self.subtensor,
            "record": self.record.to_dict(),
            "slice_axis": self.slice_axis,
            "slice_start": self.slice_start,
            "slice_end": self.slice_end,
            "gather_axis": self.gather_axis,
            "gather_indices_artifact": self.gather_indices_artifact,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TensorRef":
        return cls(
            name=data["name"],
            artifact=data["artifact"],
            subtensor=data["subtensor"],
            record=TensorRecord.from_dict(data["record"]),
            slice_axis=data.get("slice_axis"),
            slice_start=data.get("slice_start"),
            slice_end=data.get("slice_end"),
            gather_axis=data.get("gather_axis"),
            gather_indices_artifact=data.get("gather_indices_artifact"),
        )


@dataclass(frozen=True)
class FixtureRequest:
    """Sealed inputs for one T2VA request (one noise seed)."""

    seed: int
    role: str  # "calibration" | "held_out"
    prompt: str
    negative_prompt: str
    sealed_tensors: Mapping[str, TensorRef]
    timestep: float
    packed_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require(self.role in ("calibration", "held_out"), f"invalid role {self.role!r}")
        _require(bool(self.prompt), "request prompt must be non-empty")
        _finite(self.timestep, "request timestep")
        for key in (
            "positive_text",
            "negative_text",
            "video_noise",
            "audio_noise",
            "token_sequence",
            "coords_mapping",
            "modality_mapping",
            "time_token_sequence",
            "cu_seqlens",
        ):
            _require(
                key in self.sealed_tensors,
                f"request seed {self.seed} missing sealed tensor {key!r}",
            )
        _require(
            isinstance(self.sealed_tensors, Mapping),
            "sealed_tensors must be a mapping",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "role": self.role,
            "prompt": self.prompt,
            "negative_prompt": self.negative_prompt,
            "timestep": self.timestep,
            "packed_metadata": _jsonable(self.packed_metadata),
            "sealed_tensors": {
                key: ref.to_dict() for key, ref in sorted(self.sealed_tensors.items())
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FixtureRequest":
        return cls(
            seed=int(data["seed"]),
            role=data["role"],
            prompt=data["prompt"],
            negative_prompt=data["negative_prompt"],
            timestep=float(data["timestep"]),
            packed_metadata=dict(data.get("packed_metadata") or {}),
            sealed_tensors={
                key: TensorRef.from_dict(value) for key, value in data["sealed_tensors"].items()
            },
        )


@dataclass(frozen=True)
class FixtureSample:
    """One branch/seed/precision tensor sample used for limits and downstream rows."""

    sample_id: str
    seed: int
    role: str
    branch: str
    precision: str
    tensors: Mapping[str, TensorRef]
    capture_index: str

    def __post_init__(self) -> None:
        _require(bool(self.sample_id), "sample_id must be non-empty")
        _require(self.role in ("calibration", "held_out"), f"invalid role {self.role!r}")
        _require(self.branch in CFG_BRANCHES, f"invalid CFG branch {self.branch!r}")
        _require(self.precision in PRECISIONS, f"invalid precision {self.precision!r}")
        _require(bool(self.tensors), f"sample {self.sample_id} has no tensors")
        _require(bool(self.capture_index), "capture_index path required")
        for name, ref in self.tensors.items():
            _require(
                isinstance(ref, TensorRef) and ref.name == name,
                f"sample {self.sample_id} tensor {name!r} mismatch",
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "seed": self.seed,
            "role": self.role,
            "branch": self.branch,
            "precision": self.precision,
            "capture_index": self.capture_index,
            "tensors": {name: ref.to_dict() for name, ref in sorted(self.tensors.items())},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FixtureSample":
        return cls(
            sample_id=data["sample_id"],
            seed=int(data["seed"]),
            role=data["role"],
            branch=data["branch"],
            precision=data["precision"],
            capture_index=data["capture_index"],
            tensors={name: TensorRef.from_dict(value) for name, value in data["tensors"].items()},
        )


@dataclass(frozen=True)
class WeightSliceRecord:
    """Metadata for one exported canonical Preview weight slice."""

    canonical_key: str
    source_key: str
    shard: str
    dtype: str
    shape: tuple[int, ...]
    effective_sha256: str
    transform: str = "identity"
    artifact: str | None = None
    stored_sha256: str | None = None

    def __post_init__(self) -> None:
        category = classify_weight_key(self.canonical_key)
        _require(category in ("adapter", "dense", "moe"), f"invalid slice category {category!r}")
        _require(bool(self.source_key), "source_key must be non-empty")
        _require(bool(self.shard), "shard must be non-empty")
        _require(self.dtype in ("bfloat16", "float32"), f"unsupported slice dtype {self.dtype!r}")
        _require(bool(self.shape), "shape must be non-empty")
        _require(_is_sha256(self.effective_sha256), "invalid effective_sha256")
        _require(
            self.transform in ("identity", "copy_expert_bias_ema"),
            f"invalid weight transform {self.transform!r}",
        )
        if self.transform == "copy_expert_bias_ema":
            _require(
                self.canonical_key.endswith(_ROUTER_BIAS_SUFFIX),
                "copy_expert_bias_ema is only valid for the router expert_bias key",
            )
            _require(
                self.source_key.endswith(_ROUTER_BIAS_EMA_SUFFIX),
                "copy_expert_bias_ema source must be expert_bias_ema",
            )
            _require(
                _is_sha256(self.stored_sha256),
                "stored_sha256 is required for copied router bias",
            )
        else:
            _require(self.stored_sha256 is None, "identity transform must not set stored_sha256")
        if self.artifact is not None:
            _require(not Path(self.artifact).is_absolute(), "artifact path must be relative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "canonical_key": self.canonical_key,
            "source_key": self.source_key,
            "shard": self.shard,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "effective_sha256": self.effective_sha256,
            "transform": self.transform,
            "artifact": self.artifact,
            "stored_sha256": self.stored_sha256,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "WeightSliceRecord":
        return cls(
            canonical_key=data["canonical_key"],
            source_key=data["source_key"],
            shard=data["shard"],
            dtype=data["dtype"],
            shape=tuple(int(d) for d in data["shape"]),
            effective_sha256=data["effective_sha256"],
            transform=data.get("transform", "identity"),
            artifact=data.get("artifact"),
            stored_sha256=data.get("stored_sha256"),
        )

    def to_tensor_record(self, artifact_root: str | Path) -> TensorRecord:
        """Materialize the TensorRecord for this slice from its exported artifact."""
        _require(self.artifact is not None, f"slice {self.canonical_key!r} has no artifact")
        path = Path(artifact_root) / self.artifact
        _require(path.is_file(), f"missing weight slice artifact: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        _require(
            isinstance(payload, Mapping) and "tensors" in payload, f"invalid slice file {path}"
        )
        tensor = payload["tensors"][self.canonical_key]
        record = TensorRecord.from_tensor(tensor, key=self.canonical_key, modality="shared")
        _require(
            record.sha256 == self.effective_sha256,
            f"weight slice digest mismatch for {self.canonical_key!r}",
        )
        return record


@dataclass(frozen=True)
class OfficialFixtureManifest:
    """Versioned row 03 manifest referencing raw captures, limits, and weight slices."""

    schema_version: str
    rfc_row: str
    row_name: str
    model_id: str
    code_revision: str
    weights_revision: str
    weights_repo: str
    architecture: Mapping[str, Any]
    runtime: Mapping[str, Any]
    requests: tuple[FixtureRequest, ...]
    samples: tuple[FixtureSample, ...]
    gradient_samples: tuple[FixtureSample, ...]
    limits: Mapping[str, TensorLimit]
    gradient_limits: Mapping[str, TensorLimit]
    weight_slices: Mapping[str, WeightSliceRecord]
    drift: Mapping[str, Mapping[str, DriftRecord]]
    constant_output_gradients: tuple[str, ...] = CONSTANT_OUTPUT_GRADIENT_TENSORS
    route_agreement: Mapping[str, RouteAgreementRecord] = field(default_factory=dict)
    manifest_digest: str = "0" * 64

    def __post_init__(self) -> None:
        _require(
            self.schema_version == FIXTURE_SCHEMA_VERSION,
            f"unsupported fixture schema {self.schema_version!r}",
        )
        _require(self.rfc_row == ROW_NUMBER, f"unexpected RFC row {self.rfc_row!r}")
        _require(self.row_name == ROW_NAME, f"unexpected row name {self.row_name!r}")
        _require(bool(self.model_id), "model_id required")
        _require(self.code_revision == SANDAI_CODE_REVISION, "code revision mismatch")
        _require(self.weights_revision == SANDAI_WEIGHTS_REVISION, "weights revision mismatch")
        _require(self.weights_repo == SANDAI_WEIGHTS_REPO, "weights repo mismatch")
        _require(bool(self.requests), "manifest must include requests")
        _require(bool(self.samples), "manifest must include forward samples")
        _require(_is_sha256(self.manifest_digest), "manifest_digest must be sha256")

    def _payload_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "rfc_row": self.rfc_row,
            "row_name": self.row_name,
            "model_id": self.model_id,
            "code_revision": self.code_revision,
            "weights_revision": self.weights_revision,
            "weights_repo": self.weights_repo,
            "architecture": _jsonable(self.architecture),
            "runtime": _jsonable(self.runtime),
            "requests": [req.to_dict() for req in self.requests],
            "samples": [sample.to_dict() for sample in self.samples],
            "gradient_samples": [sample.to_dict() for sample in self.gradient_samples],
            "limits": {k: v.to_dict() for k, v in sorted(self.limits.items())},
            "gradient_limits": {k: v.to_dict() for k, v in sorted(self.gradient_limits.items())},
            "weight_slices": {k: v.to_dict() for k, v in sorted(self.weight_slices.items())},
            "drift": {
                precision: {key: record.to_dict() for key, record in sorted(records.items())}
                for precision, records in sorted(self.drift.items())
            },
            "constant_output_gradients": list(self.constant_output_gradients),
            "route_agreement": {
                key: record.to_dict() for key, record in sorted(self.route_agreement.items())
            },
        }

    def compute_digest(self) -> str:
        return _sha256_text(_canonical_json(self._payload_dict()))

    @classmethod
    def create(
        cls,
        *,
        schema_version: str = FIXTURE_SCHEMA_VERSION,
        rfc_row: str = ROW_NUMBER,
        row_name: str = ROW_NAME,
        model_id: str = MODEL_ID,
        code_revision: str = SANDAI_CODE_REVISION,
        weights_revision: str = SANDAI_WEIGHTS_REVISION,
        weights_repo: str = SANDAI_WEIGHTS_REPO,
        architecture: Mapping[str, Any],
        runtime: Mapping[str, Any],
        requests: Sequence[FixtureRequest],
        samples: Sequence[FixtureSample],
        gradient_samples: Sequence[FixtureSample],
        limits: Mapping[str, TensorLimit],
        gradient_limits: Mapping[str, TensorLimit],
        weight_slices: Mapping[str, WeightSliceRecord],
        drift: Mapping[str, Mapping[str, DriftRecord]],
        constant_output_gradients: Sequence[str] = CONSTANT_OUTPUT_GRADIENT_TENSORS,
        route_agreement: Mapping[str, RouteAgreementRecord] | None = None,
    ) -> "OfficialFixtureManifest":
        manifest = cls(
            schema_version=schema_version,
            rfc_row=rfc_row,
            row_name=row_name,
            model_id=model_id,
            code_revision=code_revision,
            weights_revision=weights_revision,
            weights_repo=weights_repo,
            architecture=dict(architecture),
            runtime=dict(runtime),
            requests=tuple(requests),
            samples=tuple(samples),
            gradient_samples=tuple(gradient_samples),
            limits=dict(limits),
            gradient_limits=dict(gradient_limits),
            weight_slices=dict(weight_slices),
            drift={precision: dict(records) for precision, records in drift.items()},
            constant_output_gradients=tuple(constant_output_gradients),
            route_agreement=dict(route_agreement or {}),
        )
        manifest = replace(manifest, manifest_digest=manifest.compute_digest())
        manifest.validate(verify_artifacts=False)
        return manifest

    def to_json(self) -> str:
        payload = self._payload_dict()
        payload["manifest_digest"] = self.manifest_digest
        return json.dumps(payload, sort_keys=True, indent=2)

    @classmethod
    def from_json(cls, text: str) -> "OfficialFixtureManifest":
        data = json.loads(text)
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "OfficialFixtureManifest":
        return cls(
            schema_version=data["schema_version"],
            rfc_row=data["rfc_row"],
            row_name=data["row_name"],
            model_id=data["model_id"],
            code_revision=data["code_revision"],
            weights_revision=data["weights_revision"],
            weights_repo=data["weights_repo"],
            architecture=dict(data.get("architecture") or {}),
            runtime=dict(data.get("runtime") or {}),
            requests=tuple(FixtureRequest.from_dict(x) for x in data["requests"]),
            samples=tuple(FixtureSample.from_dict(x) for x in data["samples"]),
            gradient_samples=tuple(FixtureSample.from_dict(x) for x in data["gradient_samples"]),
            limits={k: TensorLimit.from_dict(v) for k, v in data["limits"].items()},
            gradient_limits={
                k: TensorLimit.from_dict(v) for k, v in data["gradient_limits"].items()
            },
            weight_slices={
                k: WeightSliceRecord.from_dict(v) for k, v in data["weight_slices"].items()
            },
            drift={
                precision: {key: DriftRecord.from_dict(rec) for key, rec in records.items()}
                for precision, records in data["drift"].items()
            },
            constant_output_gradients=tuple(
                data.get("constant_output_gradients") or CONSTANT_OUTPUT_GRADIENT_TENSORS
            ),
            route_agreement={
                key: RouteAgreementRecord.from_dict(rec)
                for key, rec in (data.get("route_agreement") or {}).items()
            },
            manifest_digest=data.get("manifest_digest", "0" * 64),
        )

    def validate(
        self,
        *,
        artifact_root: str | Path | None = None,
        verify_artifacts: bool = True,
        expected_calibration_seeds: Sequence[int] = CALIBRATION_SEEDS,
        expected_held_out_seed: int = HELD_OUT_SEED,
    ) -> None:
        expected_digest = self.compute_digest()
        _require(
            self.manifest_digest == expected_digest,
            f"manifest digest mismatch: expected {expected_digest}, got {self.manifest_digest}",
        )
        expected_cal = set(expected_calibration_seeds)
        _require(
            len(expected_cal) >= 3,
            "noise seeds 17, 18, 19 (or equivalent three) are required for six inputs",
        )
        request_by_seed: dict[int, FixtureRequest] = {}
        for request in self.requests:
            _require(
                request.seed not in request_by_seed,
                f"duplicate request seed {request.seed}",
            )
            request_by_seed[request.seed] = request
            if request.seed == expected_held_out_seed:
                _require(request.role == "held_out", "held-out seed must have held_out role")
            elif request.seed in expected_cal:
                _require(
                    request.role == "calibration",
                    f"seed {request.seed} must have calibration role",
                )
            else:
                raise FixtureValidationError(f"unexpected request seed {request.seed}")
        _require(
            set(request_by_seed) >= expected_cal | {expected_held_out_seed},
            "manifest must seal calibration seeds and the held-out seed",
        )
        _require(
            any(req.role == "held_out" for req in self.requests),
            "manifest must include the held-out request",
        )
        self._validate_runtime()
        self._validate_weight_slices()
        self._validate_samples(
            self.samples,
            requests=request_by_seed,
            layer_tensors=True,
            require_gradients=False,
        )
        published_seeds = {sorted(expected_cal)[0], expected_held_out_seed}
        forward_coverage = {
            (sample.seed, sample.precision, sample.branch) for sample in self.samples
        }
        for seed in published_seeds:
            for precision in PRECISIONS:
                for branch in CFG_BRANCHES:
                    _require(
                        (seed, precision, branch) in forward_coverage,
                        f"missing forward sample seed={seed} precision={precision} "
                        f"branch={branch}",
                    )

        _require(
            bool(self.gradient_samples),
            "manifest must include gradient samples",
        )
        self._validate_samples(
            self.gradient_samples,
            requests=request_by_seed,
            layer_tensors=False,
            require_gradients=True,
        )
        gradient_coverage = {
            (sample.seed, sample.precision, sample.branch) for sample in self.gradient_samples
        }
        for seed in published_seeds:
            for precision in PRECISIONS:
                for branch in CFG_BRANCHES:
                    _require(
                        (seed, precision, branch) in gradient_coverage,
                        f"missing gradient sample seed={seed} precision={precision} "
                        f"branch={branch}",
                    )

        cal_samples = [s for s in self.samples if s.role == "calibration"]
        _require(
            cal_samples,
            "manifest must include at least one calibration fixture sample",
        )
        by_key: dict[str, set[str]] = {}
        for sample in cal_samples:
            input_id = calibration_input_id(sample.seed, sample.branch)
            for name in sample.tensors:
                by_key.setdefault(name, set()).add(input_id)
        structural = set(STRUCTURAL_FORWARD_TENSORS)
        for name in structural:
            _require(
                name not in self.limits,
                f"structural tensor {name!r} must not carry a numeric limit",
            )
        _require(bool(self.limits), "manifest must include forward limits")
        expected_forward_names = set(by_key) - structural
        seed17_inputs = {
            calibration_input_id(sorted(expected_cal)[0], branch) for branch in CFG_BRANCHES
        }
        for name, limit in self.limits.items():
            _require(name in by_key, f"limit for unknown tensor {name!r}")
            self._validate_limit_calibration_inputs(limit, expected_cal, expected_held_out_seed)
            _require(
                by_key[name].issubset(set(limit.calibration_inputs)),
                f"limit calibration inputs for {name!r} omit recorded samples",
            )
            _require(
                seed17_inputs.issubset(by_key[name]),
                f"calibration samples for {name!r} must cover seed17 both branches",
            )
        _require(
            set(self.limits) == expected_forward_names,
            f"forward limits must cover every non-structural tensor exactly; "
            f"missing={sorted(expected_forward_names - set(self.limits))} "
            f"extra={sorted(set(self.limits) - expected_forward_names)}",
        )

        constant_grads = tuple(self.constant_output_gradients)
        _require(
            len(set(constant_grads)) == len(constant_grads)
            and set(constant_grads) == set(CONSTANT_OUTPUT_GRADIENT_TENSORS),
            f"constant_output_gradients must list exactly {CONSTANT_OUTPUT_GRADIENT_TENSORS}",
        )
        _require(bool(self.gradient_limits), "manifest must include gradient limits")
        for name in constant_grads:
            _require(
                name not in self.gradient_limits,
                f"constant output gradient {name!r} must not carry a numeric limit",
            )
        grad_cal = [s for s in self.gradient_samples if s.role == "calibration"]
        grad_by_key: dict[str, set[str]] = {}
        for sample in grad_cal:
            input_id = calibration_input_id(sample.seed, sample.branch)
            for name in sample.tensors:
                grad_by_key.setdefault(name, set()).add(input_id)
        seed17_inputs = {
            calibration_input_id(sorted(expected_cal)[0], branch) for branch in CFG_BRANCHES
        }
        for name, limit in self.gradient_limits.items():
            _require(name in grad_by_key, f"gradient limit for unknown tensor {name!r}")
            self._validate_limit_calibration_inputs(limit, expected_cal, expected_held_out_seed)
            _require(
                grad_by_key[name].issubset(set(limit.calibration_inputs)),
                f"gradient limit calibration inputs for {name!r} omit recorded samples",
            )
            _require(
                seed17_inputs.issubset(grad_by_key[name]),
                f"gradient calibration samples for {name!r} must cover seed17 both branches",
            )
        expected_gradient_names = set(grad_by_key) - set(constant_grads)
        _require(
            set(self.gradient_limits) == expected_gradient_names,
            f"gradient limits must cover every non-constant gradient exactly; "
            f"missing={sorted(expected_gradient_names - set(self.gradient_limits))} "
            f"extra={sorted(set(self.gradient_limits) - expected_gradient_names)}",
        )
        self._validate_route_agreement(expected_cal)
        self._validate_gradient_tensor_names()
        self._validate_drift(
            expected_calibration_seeds=expected_cal,
            expected_held_out_seed=expected_held_out_seed,
        )

        if verify_artifacts:
            _require(artifact_root is not None, "artifact_root required to verify artifacts")
            self.verify_artifacts(artifact_root)

    def _required_forward_names(self) -> tuple[str, ...]:
        return tuple(
            name for name in REQUIRED_FORWARD_TENSORS if name not in STRUCTURAL_FORWARD_TENSORS
        )

    def _validate_runtime(self) -> None:
        _require(isinstance(self.runtime, Mapping), "runtime must be a mapping")
        _require(bool(self.runtime), "runtime must not be empty")
        for key in ("device", "torch", "cuda", "topology", "cp_size", "ep_size", "env"):
            _require(key in self.runtime, f"runtime missing required key {key!r}")
        _require(bool(self.runtime["device"]), "runtime.device must be non-empty")
        _require(bool(self.runtime["torch"]), "runtime.torch must be non-empty")
        _require(bool(self.runtime["topology"]), "runtime.topology must be non-empty")
        _require(
            isinstance(self.runtime["env"], Mapping),
            "runtime.env must be a mapping",
        )
        for key in ("kernels", "versions", "tf32"):
            _require(
                isinstance(self.runtime.get(key), Mapping) and bool(self.runtime[key]),
                f"runtime.{key} must be a non-empty mapping",
            )

    def _validate_route_agreement(self, expected_calibration_seeds: set[int]) -> None:
        expected_inputs = {
            calibration_input_id(seed, branch)
            for seed in expected_calibration_seeds
            for branch in CFG_BRANCHES
        }
        _require(
            set(self.route_agreement) == expected_inputs,
            "route_agreement must cover exactly the six calibration inputs; "
            f"missing={sorted(expected_inputs - set(self.route_agreement))} "
            f"extra={sorted(set(self.route_agreement) - expected_inputs)}",
        )
        for key, record in self.route_agreement.items():
            _require(
                record.input_id == key,
                f"route agreement key {key!r} != record input_id {record.input_id!r}",
            )

    @staticmethod
    def _validate_limit_calibration_inputs(
        limit: TensorLimit,
        expected_calibration_seeds: set[int],
        expected_held_out_seed: int,
    ) -> None:
        _require(
            len(limit.calibration_inputs) == MIN_CALIBRATION_INPUTS,
            f"limit {limit.tensor_key!r} must have exactly {MIN_CALIBRATION_INPUTS} inputs",
        )
        for input_id in limit.calibration_inputs:
            parts = input_id.split("/")
            _require(
                len(parts) == 2 and parts[0].startswith("seed") and parts[1] in CFG_BRANCHES,
                f"limit {limit.tensor_key!r} has malformed input id {input_id!r}",
            )
            try:
                seed = int(parts[0][4:])
            except ValueError:
                raise FixtureValidationError(
                    f"limit {limit.tensor_key!r} has malformed input seed in {input_id!r}"
                ) from None
            _require(
                seed != expected_held_out_seed,
                f"held-out seed {expected_held_out_seed} must not contribute to limits",
            )
            _require(
                seed in expected_calibration_seeds,
                f"limit {limit.tensor_key!r} uses non-calibration seed {seed}",
            )
        expected_inputs = {
            calibration_input_id(seed, branch)
            for seed in expected_calibration_seeds
            for branch in CFG_BRANCHES
        }
        _require(
            set(limit.calibration_inputs) == expected_inputs,
            f"limit {limit.tensor_key!r} must name exactly the six calibration inputs",
        )

    def _validate_samples(
        self,
        samples: Sequence[FixtureSample],
        *,
        requests: Mapping[int, FixtureRequest],
        layer_tensors: bool,
        require_gradients: bool,
    ) -> None:
        seen_ids: set[str] = set()
        seeds_with_precision: dict[tuple[int, str], set[str]] = {}
        for sample in samples:
            _require(
                sample.sample_id not in seen_ids,
                f"duplicate sample_id {sample.sample_id!r}",
            )
            seen_ids.add(sample.sample_id)
            _require(sample.seed in requests, f"sample seed {sample.seed} has no request")
            request = requests[sample.seed]
            _require(
                sample.role == request.role,
                f"sample {sample.sample_id} role {sample.role!r} != request role {request.role!r}",
            )
            seeds_with_precision.setdefault((sample.seed, sample.precision), set()).add(
                sample.branch
            )
            if layer_tensors:
                missing = [n for n in REQUIRED_FORWARD_TENSORS if n not in sample.tensors]
                _require(
                    not missing,
                    f"sample {sample.sample_id} missing required layer/module tensors: {missing}",
                )
                # Dense layers must never leak layer 2 gradients into forward samples.
                if sample.precision == "released_bf16":
                    _require(
                        any("layers.2" in name for name in sample.tensors),
                        f"sample {sample.sample_id} missing layer 2 tensors",
                    )
            if require_gradients:
                missing_g = [n for n in REQUIRED_GRADIENT_TENSORS if n not in sample.tensors]
                _require(
                    not missing_g,
                    f"gradient sample {sample.sample_id} missing {missing_g}",
                )
                # Layer 2 is forward-only in the released MoE kernel: no official grads.
                for name in sample.tensors:
                    if name.startswith("layers.2.") and name.endswith(".grad"):
                        raise FixtureValidationError(
                            f"layer 2 has no official gradient, found {name!r}"
                        )
                _require(
                    any(
                        n.startswith("pre_adapter.") and n.endswith(".grad") for n in sample.tensors
                    ),
                    f"gradient sample {sample.sample_id} missing adapter gradients",
                )
                _require(
                    any(
                        name.startswith("layers.0.") and name.endswith(".grad")
                        for name in sample.tensors
                    )
                    and any(
                        name.startswith("layers.1.") and name.endswith(".grad")
                        for name in sample.tensors
                    ),
                    f"gradient sample {sample.sample_id} missing dense layer gradients",
                )
        for (seed, precision), branches in seeds_with_precision.items():
            _require(
                branches == set(CFG_BRANCHES),
                f"seed {seed} precision {precision} must include both CFG branches, "
                f"got {sorted(branches)}",
            )

    def _validate_gradient_tensor_names(self) -> None:
        expected = expected_parameter_gradient_names(self.weight_slices) | set(
            CONSTANT_OUTPUT_GRADIENT_TENSORS
        )
        for sample in self.gradient_samples:
            actual = set(sample.tensors)
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            _require(
                not missing and not extra,
                f"gradient sample {sample.sample_id} must contain exactly the expected "
                f"adapter/dense parameter gradients plus constant output gradients; "
                f"missing={missing} extra={extra}",
            )

    def _validate_weight_slices(self) -> None:
        _require(
            set(self.weight_slices) == set(EXPECTED_WEIGHT_SLICE_KEYS),
            "weight slices must cover exactly adapters + layers 0-2 canonical keys; "
            f"missing={sorted(set(EXPECTED_WEIGHT_SLICE_KEYS) - set(self.weight_slices))} "
            f"extra={sorted(set(self.weight_slices) - set(EXPECTED_WEIGHT_SLICE_KEYS))}",
        )
        for key, record in self.weight_slices.items():
            _require(
                record.canonical_key == key,
                f"weight slice key {key!r} != canonical_key {record.canonical_key!r}",
            )
            _require(
                record.canonical_key in EXPECTED_WEIGHT_SLICE_KEYS,
                f"weight slice {key!r} outside adapters + layers 0-2",
            )
        router_bias_key = f"block.layers.{MOE_LAYER}.{_ROUTER_BIAS_SUFFIX}"
        _require(router_bias_key in self.weight_slices, "missing layer 2 router bias slice")

    def _validate_drift(
        self,
        *,
        expected_calibration_seeds: set[int],
        expected_held_out_seed: int,
    ) -> None:
        published_seeds = {sorted(expected_calibration_seeds)[0], expected_held_out_seed}
        constant_grads = set(self.constant_output_gradients)
        for precision in PRECISIONS:
            _require(
                precision in self.drift and self.drift[precision],
                f"missing run-to-run drift for precision {precision!r}",
            )
            records = self.drift[precision]
            expected_forward = {
                f"seed{sample.seed}/{sample.branch}/{name}"
                for sample in self.samples
                if sample.precision == precision and sample.seed in published_seeds
                for name in sample.tensors
            }
            expected_gradient = {
                f"grad/seed{sample.seed}/{sample.branch}/{name}"
                for sample in self.gradient_samples
                if sample.precision == precision and sample.seed in published_seeds
                for name in sample.tensors
                if name not in constant_grads
            }
            _require(
                bool(expected_forward),
                f"missing forward samples to check drift for precision {precision!r}",
            )
            _require(
                bool(expected_gradient),
                f"missing gradient samples to check drift for precision {precision!r}",
            )
            expected_keys = expected_forward | expected_gradient
            missing = sorted(expected_keys - set(records))
            extra = sorted(set(records) - expected_keys)
            _require(
                not missing and not extra,
                f"drift records for precision {precision!r} must cover every published "
                f"forward and gradient tensor; missing={missing} extra={extra}",
            )
        for precision, records in self.drift.items():
            _require(precision in PRECISIONS, f"unexpected drift precision {precision!r}")
            for key, record in records.items():
                _require(
                    record.tensor_key == key,
                    f"drift key {key!r} != record key {record.tensor_key!r}",
                )
                _require(
                    _is_sha256(record.run_a_sha256) and _is_sha256(record.run_b_sha256),
                    f"drift record {key!r} has invalid digest",
                )

    def verify_artifacts(self, artifact_root: str | Path) -> None:
        root = Path(artifact_root)
        # Group refs by backing artifact so large packed gradient files are loaded once.
        refs: list[TensorRef] = []
        for request in self.requests:
            refs.extend(request.sealed_tensors.values())
        for sample in self.samples + self.gradient_samples:
            refs.extend(sample.tensors.values())
        by_artifact: dict[str, list[TensorRef]] = {}
        for ref in refs:
            by_artifact.setdefault(ref.artifact, []).append(ref)
        indices_cache: dict[Path, torch.Tensor] = {}
        for artifact, group in by_artifact.items():
            path = root / artifact
            _require(path.is_file(), f"missing capture artifact: {path}")
            payload = torch.load(path, map_location="cpu", weights_only=True)
            _require(isinstance(payload, Mapping), f"artifact {path} must be a mapping")
            for ref in group:
                ref.verify(root, payload=payload, indices_cache=indices_cache)
            del payload
        weight_by_artifact: dict[str, list[tuple[str, WeightSliceRecord]]] = {}
        for key, record in self.weight_slices.items():
            _require(
                record.artifact is not None,
                f"weight slice {key!r} is missing its artifact path",
            )
            weight_by_artifact.setdefault(record.artifact, []).append((key, record))
        for artifact, group in weight_by_artifact.items():
            path = root / artifact
            _require(path.is_file(), f"missing weight slice artifact: {path}")
            payload = torch.load(path, map_location="cpu", weights_only=True)
            _require(
                isinstance(payload, Mapping) and isinstance(payload.get("tensors"), Mapping),
                f"invalid slice file {path}",
            )
            tensors = payload["tensors"]
            for key, record in group:
                _require(key in tensors, f"weight slice file {path} missing {key!r}")
                tensor = tensors[key]
                _require(isinstance(tensor, torch.Tensor), f"weight slice {key!r} is not a tensor")
                _require(
                    _dtype_name(tensor) == record.dtype,
                    f"weight slice dtype mismatch for {key!r}",
                )
                _require(
                    tuple(tensor.shape) == tuple(record.shape),
                    f"weight slice shape mismatch for {key!r}",
                )
                _require(
                    tensor_digest(tensor) == record.effective_sha256,
                    f"weight slice digest mismatch for {key!r}",
                )
            del payload


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


# ---------------------------------------------------------------------------
# Convenience builders for the runtime driver
# ---------------------------------------------------------------------------


def calibration_input_id(seed: int, branch: str) -> str:
    _require(branch in CFG_BRANCHES, f"invalid branch {branch!r}")
    return f"seed{seed:02d}/{branch}"


def sample_id(seed: int, branch: str, precision: str) -> str:
    _require(precision in PRECISIONS, f"invalid precision {precision!r}")
    return f"{calibration_input_id(seed, branch)}/{precision}"


def role_for_seed(seed: int) -> str:
    if seed == HELD_OUT_SEED:
        return "held_out"
    if seed in CALIBRATION_SEEDS:
        return "calibration"
    raise FixtureValidationError(f"unexpected seed {seed}")


def partition_calibration_pairs(
    samples: Sequence[FixtureSample],
    *,
    require_all_tensors_present: bool = True,
) -> dict[str, list[tuple[str, TensorRef, TensorRef]]]:
    """Pair calibration released/FP32 refs by tensor name for limit computation."""
    keyed: dict[tuple[int, str, str, str], TensorRef] = {}
    for sample in samples:
        for name, ref in sample.tensors.items():
            keyed[(sample.seed, sample.branch, sample.precision, name)] = ref
    pairs: dict[str, list[tuple[str, TensorRef, TensorRef]]] = {}
    calibration = sorted({(s.seed, s.branch) for s in samples if s.role == "calibration"})
    for seed, branch in calibration:
        names = {
            name
            for (s_seed, s_branch, precision, name) in keyed
            if s_seed == seed and s_branch == branch and precision == "released_bf16"
        }
        if require_all_tensors_present:
            fp32_names = {
                name
                for (s_seed, s_branch, precision, name) in keyed
                if s_seed == seed and s_branch == branch and precision == "fp32"
            }
            _require(
                names == fp32_names,
                f"seed {seed} branch {branch} has mismatched tensor names between precisions",
            )
        for name in sorted(names):
            released = keyed.get((seed, branch, "released_bf16", name))
            fp32 = keyed.get((seed, branch, "fp32", name))
            if released is None or fp32 is None:
                continue
            pairs.setdefault(name, []).append((calibration_input_id(seed, branch), released, fp32))
    return pairs


def compute_limit_stats_from_samples(
    samples: Sequence[FixtureSample],
    *,
    artifact_root: str | Path,
    exclude_tensor_names: Sequence[str] = STRUCTURAL_FORWARD_TENSORS,
) -> dict[str, tuple[tuple[str, ...], float, float]]:
    """Per-tensor aggregated differences for whatever calibration samples are given."""
    pairs = partition_calibration_pairs(samples, require_all_tensors_present=True)
    excluded = set(exclude_tensor_names)
    stats: dict[str, tuple[tuple[str, ...], float, float]] = {}
    for name, ref_pairs in sorted(pairs.items()):
        if name in excluded:
            continue
        value_pairs = [
            (sid, released.extract(artifact_root), fp32.extract(artifact_root))
            for sid, released, fp32 in ref_pairs
        ]
        stats[name] = compute_limit_stats(name, value_pairs)
    return stats


def compute_limits_from_samples(
    samples: Sequence[FixtureSample],
    *,
    artifact_root: str | Path,
    exclude_tensor_names: Sequence[str] = STRUCTURAL_FORWARD_TENSORS,
) -> dict[str, TensorLimit]:
    """Compute per-tensor limits from recorded calibration sample refs."""
    cal = [s for s in samples if s.role == "calibration"]
    _require(
        len(cal) >= MIN_CALIBRATION_INPUTS,
        f"need at least {MIN_CALIBRATION_INPUTS} calibration samples, got {len(cal)}",
    )
    pairs = partition_calibration_pairs(cal)
    excluded = set(exclude_tensor_names)
    limits: dict[str, TensorLimit] = {}
    for name, ref_pairs in sorted(pairs.items()):
        if name in excluded:
            continue
        value_pairs = [
            (sid, released.extract(artifact_root), fp32.extract(artifact_root))
            for sid, released, fp32 in ref_pairs
        ]
        limits[name] = compute_tensor_limit(name, value_pairs)
    return limits


def build_weight_slice_records(
    effective_state: Mapping[str, torch.Tensor],
    *,
    shards: Mapping[str, str],
    stored_tensors: Mapping[str, torch.Tensor] | None = None,
    artifact_prefix: str | None = None,
) -> dict[str, WeightSliceRecord]:
    """Build canonical weight-slice records for adapters + layers 0-2.

    ``stored_tensors`` must contain the raw stored tensors when the effective
    router bias was copied from ``expert_bias_ema`` so the stored hash can be kept
    separate from the effective hash.
    """
    _require(
        set(effective_state) == set(EXPECTED_WEIGHT_SLICE_KEYS),
        "effective state must contain exactly adapters + layers 0-2 canonical keys",
    )
    records: dict[str, WeightSliceRecord] = {}
    stored = stored_tensors or {}
    for key in sorted(EXPECTED_WEIGHT_SLICE_KEYS):
        tensor = effective_state[key].detach().to("cpu").contiguous()
        dtype = _dtype_name(tensor)
        transform = "identity"
        source_key = key
        stored_sha: str | None = None
        if key.endswith(_ROUTER_BIAS_SUFFIX):
            source_key = key[: -len(_ROUTER_BIAS_SUFFIX)] + _ROUTER_BIAS_EMA_SUFFIX
            transform = "copy_expert_bias_ema"
            stored_tensor = stored.get(key, tensor)
            stored_sha = tensor_digest(stored_tensor.detach().to("cpu").contiguous())
        records[key] = WeightSliceRecord(
            canonical_key=key,
            source_key=source_key,
            shard=shards[key],
            dtype=dtype,
            shape=tuple(int(d) for d in tensor.shape),
            effective_sha256=tensor_digest(tensor),
            transform=transform,
            stored_sha256=stored_sha,
        )
    return records


def write_weight_slices(
    effective_state: Mapping[str, torch.Tensor],
    *,
    output_dir: str | Path,
    rel_path: str = "weights/layer_0_2_and_adapters.pt",
) -> str:
    """Persist exported canonical weight tensors relative to ``output_dir``."""
    out = Path(output_dir)
    path = out / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    selected = {
        key: effective_state[key].detach().to("cpu").contiguous()
        for key in sorted(EXPECTED_WEIGHT_SLICE_KEYS)
    }
    torch.save({"tensors": selected}, path)
    return rel_path


def verify_weight_slice_digests(
    weight_slices: Mapping[str, WeightSliceRecord],
    artifact_root: str | Path,
) -> None:
    """Reject any missing or digest-mismatched weight slice artifact."""
    for key, record in sorted(weight_slices.items()):
        _require(
            record.artifact is not None,
            f"weight slice {key!r} is missing its artifact path",
        )
        tensor_record = record.to_tensor_record(artifact_root)
        _require(
            tensor_record.dtype == record.dtype,
            f"weight slice dtype mismatch for {key!r}",
        )
        _require(
            tensor_record.shape == tuple(record.shape),
            f"weight slice shape mismatch for {key!r}",
        )


__all__ = [
    "CALIBRATION_SEEDS",
    "CFG_BRANCHES",
    "CONSTANT_OUTPUT_GRADIENT_TENSORS",
    "DENSE_LAYERS",
    "DriftRecord",
    "EXPECTED_WEIGHT_SLICE_KEYS",
    "FIXTURE_SCHEMA_VERSION",
    "FixtureRequest",
    "FixtureSample",
    "FixtureValidationError",
    "HELD_OUT_SEED",
    "MOE_LAYER",
    "MIN_CALIBRATION_INPUTS",
    "OfficialFixtureManifest",
    "PRECISIONS",
    "PUBLISHED_SEEDS",
    "REDUCED_LAYERS",
    "REQUIRED_FORWARD_TENSORS",
    "REQUIRED_GRADIENT_TENSORS",
    "ROW_NAME",
    "ROW_NUMBER",
    "RouteAgreementRecord",
    "STRUCTURAL_FORWARD_TENSORS",
    "TensorLimit",
    "TensorRef",
    "WeightSliceRecord",
    "build_reduced_arch_config",
    "build_reduced_engine_config",
    "build_weight_slice_records",
    "calibration_input_id",
    "classify_weight_key",
    "compute_drift",
    "compute_limit_stats",
    "compute_limit_stats_from_samples",
    "compute_limits_from_samples",
    "compute_tensor_limit",
    "make_tensor_limit",
    "compute_tensor_limits",
    "expected_parameter_gradient_names",
    "partition_calibration_pairs",
    "required_weight_slice_keys",
    "role_for_seed",
    "sample_id",
    "select_preview_weight_keys",
    "verify_weight_slice_digests",
    "write_weight_slices",
]
