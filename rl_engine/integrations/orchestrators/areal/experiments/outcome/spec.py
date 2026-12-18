# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Run specification for one training-outcome run (one arm, one phase, one seed).

Layout and engine settings come from ``configs/integrations/orchestrators/areal/baseline_v0.yaml``;
steps, mode, sampling, batch, staleness and checkpoint cadence come from the protocol phase
(``run_arm`` fills them); command-line values override single fields (smoke and calibration
runs only). Every arm of a comparison uses the same files, so only arm and seed differ.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

SPEC_SCHEMA = "rlkernel.areal.outcome.run_spec.v2"
REPO_ROOT = Path(__file__).resolve().parents[6]
DEFAULT_BASELINE = REPO_ROOT / "configs/integrations/orchestrators/areal/baseline_v0.yaml"
MODES = ("async", "sync")
VLLM_EXECUTIONS = ("graph", "eager")
# Given per run, never by the shared baseline file.
PER_RUN_FIELDS = ("run_id", "arm", "model", "train_data")


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    arm: str
    model: str
    train_data: str
    mode: str = "async"
    seed: int = 1
    steps: int = 300
    phase: str = "pilot_a"
    baseline_id: str = "areal-baseline-v0"
    protocol_id: str = ""
    protocol_version: str = ""
    model_name: str = ""
    # layout
    n_nodes: int = 2
    n_gpus_per_node: int = 4
    train_tp: int = 4
    train_cp: int = 1
    rollout_tp: int = 4
    rollout_dp: int = 1
    scheduler: str = "ray"
    # rollout engine
    vllm_execution: str = "graph"
    max_num_seqs: int = 128
    # sampling and batch
    temperature: float = 1.0
    top_p: float = 1.0
    batch_size: int = 32
    n_samples: int = 8
    max_prompt_length: int = 1024
    max_new_tokens: int = 8192
    max_offpolicyness: int = 1
    max_tokens_per_mb: int = 16384
    lm_head_chunk_size: int = 4096
    # held-out evaluation: an HF checkpoint every ``checkpoint_every`` updates
    checkpoint_every: int = 10
    # AReaL config keys (dotted) applied last; the same for every arm of a comparison
    config_overrides: Mapping[str, Any] = field(default_factory=dict)
    extra_env: Mapping[str, str] = field(default_factory=dict)

    @property
    def n_gpus(self) -> int:
        """Every GPU of the allocation, training and rollout: the GPU-hour basis."""

        return self.n_nodes * self.n_gpus_per_node

    def validate(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if self.vllm_execution not in VLLM_EXECUTIONS:
            raise ValueError(f"vllm_execution must be one of {VLLM_EXECUTIONS}")
        for name in (
            "steps", "n_nodes", "n_gpus_per_node", "train_tp", "train_cp", "rollout_tp",
            "rollout_dp", "max_num_seqs", "batch_size", "n_samples", "max_prompt_length",
            "max_new_tokens", "max_tokens_per_mb", "lm_head_chunk_size", "checkpoint_every",
        ):  # fmt: skip
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if self.mode == "async" and self.max_offpolicyness <= 0:
            raise ValueError("async mode needs max_offpolicyness >= 1")
        if "dapo-math-17k" not in self.train_data.lower():
            # AReaL selects its DAPO loader by this path token.
            raise ValueError("train_data must be a path containing 'dapo-math-17k'")
        used = self.train_tp * self.train_cp + self.rollout_tp * self.rollout_dp
        if used > self.n_gpus:
            raise ValueError(f"layout uses {used} GPUs, the allocation has {self.n_gpus}")
        if not self.run_id or "/" in self.run_id:
            raise ValueError("run_id must be a non-empty name without '/'")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["config_overrides"] = dict(self.config_overrides)
        payload["extra_env"] = dict(self.extra_env)
        payload["schema"] = SPEC_SCHEMA
        payload["n_gpus"] = self.n_gpus
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> RunSpec:
        names = {item.name for item in fields(cls)}
        return cls(**{key: value for key, value in payload.items() if key in names})


def _flatten_baseline(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Map the grouped baseline file onto flat ``RunSpec`` field names."""

    flat: dict[str, Any] = {}
    for key, value in raw.items():
        if key in ("schema_version", "notes"):
            continue
        if key in ("layout", "rollout", "sampling", "batch", "async", "evaluation"):
            if not isinstance(value, Mapping):
                raise ValueError(f"baseline section {key!r} must be a mapping")
            flat.update(value)
        else:
            flat[key] = value
    names = {item.name for item in fields(RunSpec)} - set(PER_RUN_FIELDS)
    unknown = sorted(set(flat) - names)
    if unknown:
        raise ValueError(f"baseline file has unknown or per-run keys {unknown}")
    return flat


def load_baseline(path: str | Path | None = None) -> dict[str, Any]:
    path = Path(path) if path is not None else DEFAULT_BASELINE
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        raw = json.loads(text)
    else:
        import yaml

        raw = yaml.safe_load(text)
    if not isinstance(raw, Mapping) or raw.get("schema_version") != 1:
        raise ValueError(f"{path.name}: expected a mapping with schema_version: 1")
    return _flatten_baseline(raw)


def build_spec(
    *,
    run_id: str,
    arm: str,
    model: str,
    train_data: str,
    baseline: Mapping[str, Any] | None = None,
    **overrides: Any,
) -> RunSpec:
    values = dict(load_baseline() if baseline is None else baseline)
    values.update({key: value for key, value in overrides.items() if value is not None})
    spec = RunSpec(run_id=run_id, arm=arm, model=model, train_data=train_data, **values)
    spec.validate()
    return spec


def with_overrides(spec: RunSpec, **changes: Any) -> RunSpec:
    updated = replace(spec, **changes)
    updated.validate()
    return updated


__all__ = [
    "DEFAULT_BASELINE",
    "MODES",
    "RunSpec",
    "SPEC_SCHEMA",
    "build_spec",
    "load_baseline",
    "with_overrides",
]
