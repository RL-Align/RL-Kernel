# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Typed read access to the task 16 protocol for the outcome scripts.

The protocol (``configs/integrations/orchestrators/areal/protocol_v0.yaml``) is loaded and
validated by ``rl_engine.integrations.orchestrators.areal.experiments.protocol``; this view
only names the values the launch, evaluation and report scripts read, so a schema change
shows up in one place.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rl_engine.integrations.orchestrators.areal.experiments import protocol as protocol_module


@dataclass(frozen=True)
class Benchmark:
    id: str
    samples_per_problem: int
    role: str  # primary | secondary | smoke
    problems: int | None = None


class ProtocolView:
    def __init__(self, data: Mapping[str, Any], source: str | None = None) -> None:
        self.data = data
        self.source = source

    # identity ------------------------------------------------------------------------
    @property
    def protocol_id(self) -> str:
        return str(self.data["protocol_id"])

    @property
    def version(self) -> str:
        return str(self.data["protocol_version"])

    @property
    def status(self) -> str:
        return str(self.data.get("status", ""))

    @property
    def label(self) -> str:
        return f"{self.protocol_id} {self.version} ({self.status})"

    # model, data ---------------------------------------------------------------------
    @property
    def model_name(self) -> str:
        return str(self.data["model"]["name"])

    @property
    def max_prompt_tokens(self) -> int:
        return int(self.data["data"]["max_prompt_tokens"])

    @property
    def grader(self) -> str:
        """Training-reward grader id (``data.reward.grader``)."""

        return str(self.data["data"]["reward"]["grader"])

    @property
    def prompt_suffix(self) -> str:
        return str(self.data["data"]["prompt_suffix"])

    @property
    def decontamination_min_prompts(self) -> int:
        return int(self.data["data"]["train"]["decontamination_ignore_grams_in_min_prompts"])

    @property
    def eval_grader(self) -> Mapping[str, Any]:
        """Held-out grader block (``evaluation.grader``: id, extraction, equivalence, ...)."""

        return self.data["evaluation"]["grader"]

    # evaluation ----------------------------------------------------------------------
    @property
    def benchmarks(self) -> tuple[Benchmark, ...]:
        return tuple(
            Benchmark(
                id=str(b["id"]),
                samples_per_problem=int(b["samples_per_problem"]),
                role=str(b["role"]),
                problems=b.get("problems"),
            )
            for b in self.data["evaluation"]["benchmarks"]
        )

    @property
    def benchmark_ids(self) -> tuple[str, ...]:
        return tuple(b.id for b in self.benchmarks)

    @property
    def scored_benchmarks(self) -> tuple[str, ...]:
        """Benchmarks that can decide anything (primary and secondary; not smoke)."""

        return tuple(b.id for b in self.benchmarks if b.role != "smoke")

    def benchmark(self, benchmark_id: str) -> Benchmark:
        for item in self.benchmarks:
            if item.id == benchmark_id:
                return item
        raise KeyError(benchmark_id)

    @property
    def cadence(self) -> int:
        return int(self.data["evaluation"]["cadence_steps"])

    @property
    def eval_at_step_0(self) -> bool:
        return bool(self.data["evaluation"]["eval_at_step_0"])

    @property
    def eval_seed(self) -> int:
        return int(self.data["evaluation"]["seed"])

    @property
    def eval_sampling(self) -> Mapping[str, Any]:
        return self.data["evaluation"]["sampling"]

    # targets and decisions -----------------------------------------------------------
    @property
    def primary(self) -> str:
        return str(self.data["targets"]["primary_benchmark"])

    @property
    def baseline_arm(self) -> str:
        return str(self.data["targets"]["baseline_arm"])

    @property
    def gain_fraction(self) -> float:
        return float(self.data["targets"]["fraction_of_b0_gain"])

    @property
    def final_window(self) -> int:
        return int(self.data["targets"]["final_window_evals"])

    def min_gain(self, benchmark_id: str) -> float:
        return float(self.data["targets"]["min_b0_gain"].get(benchmark_id, 0.0))

    @property
    def frozen_targets(self) -> Mapping[str, float]:
        return self.data["targets"].get("frozen_targets") or {}

    def margin(self, benchmark_id: str) -> float | None:
        value = self.data["score_margin"].get(benchmark_id)
        return None if value is None else float(value)

    @property
    def consecutive(self) -> int:
        return int(self.data["time_to_target"]["consecutive_evals"])

    @property
    def clock(self) -> str:
        return str(self.data["time_to_target"]["clock"])

    @property
    def faster_time_ratio(self) -> float:
        return float(self.data["pilot_decision"]["faster_time_ratio"])

    @property
    def fewer_steps_ratio(self) -> float:
        return float(self.data["pilot_decision"]["fewer_steps_ratio"])

    # phases, budget ------------------------------------------------------------------
    def phase(self, name: str) -> Mapping[str, Any]:
        return self.data["phases"][name]

    @property
    def calibration(self) -> Mapping[str, Any]:
        return self.data["budget_rules"]["calibration"]

    @property
    def checkpoint_keep_every(self) -> int:
        return int(self.data["budget_rules"]["checkpoint_keep_every_steps"])

    def arm_overrides(self, arm: str, phase: str, seed: int) -> dict[str, Any]:
        return protocol_module.arm_overrides(self.data, arm, phase, seed)

    def eval_steps(self, last_step: int) -> list[int]:
        steps = list(range(self.cadence, last_step + 1, self.cadence))
        return ([0] if self.eval_at_step_0 else []) + steps


def load_view(path: str | Path | None = None) -> ProtocolView:
    """Load and validate the protocol (task 16's loader); default: protocol_v0.yaml."""

    data = protocol_module.load_protocol(path)
    source = Path(path).name if path is not None else protocol_module.DEFAULT_PROTOCOL_PATH.name
    return ProtocolView(data, source=source)


__all__ = ["Benchmark", "ProtocolView", "load_view"]
