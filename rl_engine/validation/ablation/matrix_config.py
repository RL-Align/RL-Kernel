# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Declarative ablation-matrix config loading (Task 12 PR1, L1-C).

A matrix config file pins one experiment's full ablation plan as plain JSON:
the case rows plus the optional plan metadata (model, samples, dump spec,
parallel layout, G5 inclusion) that the later runner stages consume. This
loader only parses and type-checks; it never touches GPUs, checkpoints or
the sample file itself, so the scaffold is verifiable on a CPU-only box.

All case-row semantics are delegated to ``selection.ablation_case_from_dict``
so the group/unit vocabulary, coupling constraints and error type
(``GroupSelectionError``) are defined exactly once in ``selection.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from rl_engine.validation.ablation._common import read_json_object
from rl_engine.validation.ablation.selection import (
    AblationCase,
    GroupSelectionError,
    ablation_case_from_dict,
)

__all__ = [
    "MATRIX_CONFIG_SCHEMA_VERSION",
    "load_ablation_matrix_config",
]

MATRIX_CONFIG_SCHEMA_VERSION = "ablation.matrix_config.v1"

_OBJECT_METADATA_KEYS = ("model", "dump_spec")
_STRING_METADATA_KEYS = ("experiment_id", "description", "g5_note")


def load_ablation_matrix_config(path: str | Path) -> tuple[AblationCase, ...]:
    """Load the ablation case rows from a matrix config JSON file.

    The file must be a JSON object with the supported ``schema_version`` and
    a non-empty ``cases`` array of mappings, each parsed by the existing
    ``ablation_case_from_dict`` validator. Duplicate or empty ``case_id``s are
    rejected here. Any optional plan metadata block present is type-checked
    without requiring the referenced GPU resources or paths to exist. When
    ``include_g5`` is explicitly ``False``, any case enabling G5 is rejected.
    """

    source = Path(path)
    payload = read_json_object(source, error_cls=GroupSelectionError)

    raw_version = payload.get("schema_version")
    if raw_version != MATRIX_CONFIG_SCHEMA_VERSION:
        raise GroupSelectionError(
            f"matrix config {source} has unsupported schema_version {raw_version!r}; "
            f"expected {MATRIX_CONFIG_SCHEMA_VERSION!r}"
        )

    raw_cases = payload.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise GroupSelectionError(f"matrix config {source} must define a non-empty 'cases' array")

    cases: list[AblationCase] = []
    seen: set[str] = set()
    for index, raw_case in enumerate(raw_cases):
        if not isinstance(raw_case, Mapping):
            raise GroupSelectionError(f"matrix config case #{index} must be a JSON object")
        case = ablation_case_from_dict(raw_case)
        if not case.case_id.strip():
            raise GroupSelectionError(f"matrix config case #{index} has an empty case_id")
        if case.case_id in seen:
            raise GroupSelectionError(
                f"duplicate case_id {case.case_id!r} in matrix config {source}"
            )
        seen.add(case.case_id)
        cases.append(case)

    _validate_plan_metadata(payload, source)
    if payload.get("include_g5") is False:
        for case in cases:
            if "G5" in case.selection.enabled_groups():
                raise GroupSelectionError(
                    f"matrix config {source} sets include_g5=false but case "
                    f"{case.case_id!r} enables G5"
                )
    return tuple(cases)


def _validate_plan_metadata(payload: Mapping[str, Any], source: Path) -> None:
    """Type-check the optional plan metadata block without touching the filesystem."""

    for key in _OBJECT_METADATA_KEYS:
        value = payload.get(key)
        if value is not None and not isinstance(value, Mapping):
            raise GroupSelectionError(f"matrix config {source} metadata {key!r} must be an object")

    for key in _STRING_METADATA_KEYS:
        value = payload.get(key)
        if value is not None and not isinstance(value, str):
            raise GroupSelectionError(f"matrix config {source} metadata {key!r} must be a string")

    samples = payload.get("samples")
    if samples is not None:
        if not isinstance(samples, str) or not samples.strip():
            raise GroupSelectionError(
                f"matrix config {source} metadata 'samples' must be a non-empty string"
            )

    parallel = payload.get("parallel")
    if parallel is not None:
        if not isinstance(parallel, Mapping):
            raise GroupSelectionError(
                f"matrix config {source} metadata 'parallel' must be an object"
            )
        for key in ("tp", "cp"):
            value = parallel.get(key)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 1
            ):
                raise GroupSelectionError(
                    f"matrix config {source} metadata parallel.{key} must be an integer >= 1"
                )

    include_g5 = payload.get("include_g5")
    if include_g5 is not None and not isinstance(include_g5, bool):
        raise GroupSelectionError(f"matrix config {source} metadata 'include_g5' must be a boolean")
