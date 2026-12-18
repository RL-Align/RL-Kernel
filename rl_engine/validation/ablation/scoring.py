# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Scoring interface and in-memory reference scorer for fixed-input ablation."""

from __future__ import annotations

import contextlib
import os
from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

import torch

from rl_engine.reference.logprob.logp import NativeLogpOp
from rl_engine.runtime.operators import selected_logprobs_with_operator
from rl_engine.validation.ablation._common import (
    freeze_json_value,
    freeze_str_mapping,
    parse_score_dtype,
    score_dtype_name,
)
from rl_engine.validation.ablation.fixed_input import FixedInputManifest
from rl_engine.validation.ablation.selection import (
    AblationCase,
    GroupSelection,
    selection_case_env,
    selection_from_environment,
)
from rl_engine.validation.cross_config.schema import (
    CanonicalScoringBatch,
    MaterializationStatus,
    RuntimeProvenance,
    ScorerSpec,
    ScoreSide,
)

__all__ = [
    "BaseCaseScorer",
    "REFERENCE_SCORER_IMPLEMENTATION_FINGERPRINT",
    "ReferenceScorerError",
    "ReferenceTorchScorer",
    "ScorerExecutionError",
    "ScoringContext",
    "SideScore",
]

REFERENCE_SCORER_IMPLEMENTATION_FINGERPRINT = "ablation.reference_torch_scorer.v1"


class ReferenceScorerError(RuntimeError):
    """The scorer was asked for something it cannot do honestly."""


class ScorerExecutionError(ReferenceScorerError):
    """An isolated engine scorer failed, timed out, or broke strict readback."""


@contextlib.contextmanager
def _selection_environment(exported: Mapping[str, str]):
    previous = {name: os.environ.get(name) for name in exported}
    for name, value in exported.items():
        os.environ[name] = value
    try:
        yield
    finally:
        for name, previous_value in previous.items():
            if previous_value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = previous_value


def _observe_in_process_env() -> dict[str, Any]:
    selection = selection_from_environment(os.environ)
    env_keys_present = sorted(
        key
        for key in os.environ
        if key.startswith(("RL_KERNEL_", "VIME_RL_KERNEL_"))
        and key != "RL_KERNEL_ABLATION_RUN_TOKEN"
    )
    return {
        "selection": selection.to_dict(),
        "env_keys_present": env_keys_present,
    }


@dataclass(frozen=True)
class ScoringContext:
    """Execution context handed by the runner to isolated engine scorers."""

    manifest: FixedInputManifest
    case: AblationCase
    attempt_dir: Path
    readback_dir: Path
    runtime_env: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "attempt_dir", Path(self.attempt_dir))
        object.__setattr__(self, "readback_dir", Path(self.readback_dir))
        object.__setattr__(self, "runtime_env", freeze_str_mapping(self.runtime_env))


@dataclass(frozen=True)
class SideScore:
    """One side's numbers plus the evidence of how they were produced."""

    selected_logprobs: torch.Tensor
    active_mask: torch.Tensor
    scorer: ScorerSpec
    provenance: RuntimeProvenance
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        mask = self.active_mask.detach().clone().to(dtype=torch.bool)
        logprobs = self.selected_logprobs.detach().clone()
        if logprobs.shape != mask.shape:
            raise ValueError(
                f"selected_logprobs shape {tuple(logprobs.shape)} must match "
                f"active_mask shape {tuple(mask.shape)}"
            )
        inactive = ~mask
        if bool(inactive.any().item()):
            logprobs = logprobs.masked_fill(inactive.to(device=logprobs.device), 0.0)
        object.__setattr__(self, "selected_logprobs", logprobs)
        object.__setattr__(self, "active_mask", mask)
        object.__setattr__(self, "metadata", freeze_json_value(dict(self.metadata)))


class BaseCaseScorer(ABC):
    """Canonical seam for scoring one side under a fixed-input context."""

    @abstractmethod
    def score(
        self,
        batch: CanonicalScoringBatch,
        selection: GroupSelection,
        *,
        context: Optional[ScoringContext] = None,
    ) -> SideScore: ...

    def apply_runtime_env(self, env: Mapping[str, str]) -> AbstractContextManager[None]:
        """Hook for in-process scorers that need parent os.environ scoped for scoring."""

        del env
        return contextlib.nullcontext()

    def execution_identity(self) -> dict[str, Any]:
        """Serializable identity used by the runner to gate attempt resume."""

        return {
            "scorer_class": f"{type(self).__module__}.{type(self).__qualname__}",
            "engine": "base",
            "engine_version": "",
            "construction_options": {},
            "require_strict_readback": False,
            "synthetic": True,
        }


@dataclass
class ReferenceTorchScorer(BaseCaseScorer):
    """Deterministic teacher-forced scorer usable on CPU or a single GPU."""

    side: ScoreSide
    model: Any
    model_id: str = "reference-model"
    device: str = "cpu"
    temperature: float = 1.0
    score_dtype: torch.dtype = torch.float32
    world_size: int = 1
    topology: Mapping[str, Any] = field(default_factory=dict)
    logp_operator: Optional[Any] = None

    def __post_init__(self) -> None:
        if not callable(self.model):
            raise ReferenceScorerError("model must be callable")
        if self.world_size < 1:
            raise ReferenceScorerError("world_size must be >= 1")
        if isinstance(self.score_dtype, str):
            self.score_dtype = parse_score_dtype(self.score_dtype, error_cls=ReferenceScorerError)
        else:
            score_dtype_name(self.score_dtype, error_cls=ReferenceScorerError)
        if self.logp_operator is None:
            self.logp_operator = NativeLogpOp()

    @property
    def implementation_fingerprint(self) -> str:
        return REFERENCE_SCORER_IMPLEMENTATION_FINGERPRINT

    def apply_runtime_env(self, env: Mapping[str, str]) -> AbstractContextManager[None]:
        return _selection_environment(env)

    def execution_identity(self) -> dict[str, Any]:
        return {
            "scorer_class": f"{type(self).__module__}.{type(self).__qualname__}",
            "engine": "reference-torch",
            "engine_version": str(torch.__version__),
            "construction_options": {
                "model_id": self.model_id,
                "device": self.device,
                "temperature": float(self.temperature),
                "score_dtype": score_dtype_name(self.score_dtype, error_cls=ReferenceScorerError),
                "world_size": int(self.world_size),
                "topology": dict(self.topology),
                "logp_operator": type(self.logp_operator).__name__,
            },
            "require_strict_readback": False,
            "synthetic": True,
        }

    def score(
        self,
        batch: CanonicalScoringBatch,
        selection: GroupSelection,
        *,
        context: Optional[ScoringContext] = None,
    ) -> SideScore:
        del context
        summary_selection = selection.summary_unit_selection()
        with torch.no_grad():
            logits = self._forward_logits(batch)
            selected, logp_backend = self._selected_logprobs(logits, batch, summary_selection)

        dtype_name = score_dtype_name(self.score_dtype, error_cls=ReferenceScorerError)
        observed_selection = _observe_in_process_env()
        spec = ScorerSpec(
            side=self.side,
            backend_id="reference-torch",
            dtype=dtype_name,
            device=self.device,
            world_size=self.world_size,
            topology=dict(self.topology),
            construction_options={
                "model_id": self.model_id,
                "logp_operator": type(self.logp_operator).__name__,
                "temperature": self.temperature,
            },
        )
        provenance = RuntimeProvenance(
            requested=selection.to_dict(),
            normalized={"case_env": selection_case_env(selection)},
            materialized={},
            actual={
                "attention": "reference-model-forward",
                "ffn": "reference-model-forward",
                "logp": logp_backend,
            },
            status=MaterializationStatus.APPLIED,
            implementation_fingerprint=self.implementation_fingerprint,
            rank=0,
            world_size=self.world_size,
            evidence={
                "side": self.side.value,
                "units_switchable": ("logp",),
                "observed_selection": observed_selection,
            },
        )
        return SideScore(
            selected_logprobs=selected,
            active_mask=batch.active_mask,
            scorer=spec,
            provenance=provenance,
            metadata={"observed_selection": observed_selection},
        )

    def _forward_logits(self, batch: CanonicalScoringBatch) -> torch.Tensor:
        device = torch.device(self.device)
        input_ids = batch.input_ids.to(device)
        attention_mask = batch.attention_mask.to(device)
        position_ids = None if batch.position_ids is None else batch.position_ids.to(device)
        output = self.model(input_ids, attention_mask, position_ids)
        logits = output.logits if hasattr(output, "logits") else output
        if not isinstance(logits, torch.Tensor) or logits.ndim != 3:
            raise ReferenceScorerError("model must produce logits [batch, sequence, vocab]")
        if logits.shape[:2] != batch.input_ids.shape:
            raise ReferenceScorerError(
                f"logits shape {tuple(logits.shape)} does not match the batch shape "
                f"{tuple(batch.input_ids.shape)}"
            )
        return logits

    def _selected_logprobs(
        self,
        logits: torch.Tensor,
        batch: CanonicalScoringBatch,
        summary_selection: GroupSelection,
    ) -> tuple[torch.Tensor, str]:
        if summary_selection.implementation_for("logp") == "rl_kernel":
            if not callable(self.logp_operator):
                raise ReferenceScorerError(
                    "the logp unit selected rl_kernel but no logp operator is available"
                )
            selected = selected_logprobs_with_operator(
                self.logp_operator,
                logits,
                batch.selected_token_ids,
                active_mask=batch.active_mask,
                temperature=self.temperature,
                output_dtype=self.score_dtype,
            )
            backend = f"rl_kernel/reference:{type(self.logp_operator).__name__}"
            return selected, backend

        scaled = logits.float() / float(self.temperature)
        log_probs = torch.log_softmax(scaled, dim=-1)
        gathered = log_probs.gather(
            -1, batch.selected_token_ids.to(logits.device).unsqueeze(-1)
        ).squeeze(-1)
        selected = gathered.to(dtype=self.score_dtype, device=logits.device).masked_fill(
            ~batch.active_mask.to(logits.device), 0.0
        )
        return selected, "native/torch-log-softmax"
