# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Isolated subprocess Megatron-Core training scorer for fixed-input ablation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from rl_engine.validation.ablation.engines.subprocess_scorer import SubprocessEngineScorer
from rl_engine.validation.ablation.readback import ReadbackCollector
from rl_engine.validation.ablation.scoring import ScorerExecutionError, ScoringContext
from rl_engine.validation.ablation.selection import GroupSelection
from rl_engine.validation.cross_config.schema import CanonicalScoringBatch, ScoreSide

__all__ = ["MegatronTrainingScorer"]


class MegatronTrainingScorer(SubprocessEngineScorer):
    """Score fixed inputs using a real Megatron-Core model in a fresh subprocess."""

    def __init__(
        self,
        *,
        python_executable: Optional[str] = None,
        timeout_seconds: float = 600.0,
        require_strict_readback: bool = True,
        extra_env: Mapping[str, str] | Iterable[tuple[str, str]] = (),
        collector: Optional[ReadbackCollector] = None,
        dtype: str = "bfloat16",
        make_vocab_size_divisible_by: int = 128,
        seed: int = 0,
        trust_remote_code: bool = False,
    ) -> None:
        super().__init__(
            ScoreSide.TRAINING,
            python_executable=python_executable,
            timeout_seconds=timeout_seconds,
            require_strict_readback=require_strict_readback,
            extra_env=extra_env,
            collector=collector,
        )
        if not isinstance(dtype, str) or not dtype.strip():
            raise ScorerExecutionError("dtype must be a non-empty string")
        if int(make_vocab_size_divisible_by) < 1:
            raise ScorerExecutionError("make_vocab_size_divisible_by must be >= 1")
        self.dtype = dtype.strip()
        self.make_vocab_size_divisible_by = int(make_vocab_size_divisible_by)
        self.seed = int(seed)
        self.trust_remote_code = bool(trust_remote_code)

    @property
    def backend_id(self) -> str:
        return "megatron-training"

    @property
    def worker_module(self) -> str:
        return "rl_engine.validation.ablation.engines.megatron_worker"

    @property
    def implementation_fingerprint(self) -> str:
        return "ablation.megatron_training_scorer.v1"

    def construction_options(
        self,
        context: Optional[ScoringContext] = None,
        selection: Optional[GroupSelection] = None,
    ) -> dict[str, Any]:
        del context, selection
        return {
            "dtype": self.dtype,
            "make_vocab_size_divisible_by": self.make_vocab_size_divisible_by,
            "seed": self.seed,
            "trust_remote_code": self.trust_remote_code,
        }

    def validate_preflight(
        self,
        batch: CanonicalScoringBatch,
        selection: GroupSelection,
        context: ScoringContext,
    ) -> None:
        super().validate_preflight(batch, selection, context)

    def build_worker_args(
        self,
        request_path: Path,
        batch_path: Path,
        output_path: Path,
        context: ScoringContext,
    ) -> list[str]:
        args = super().build_worker_args(request_path, batch_path, output_path, context)
        args.extend(
            [
                "--dtype",
                self.dtype,
                "--make-vocab-size-divisible-by",
                str(self.make_vocab_size_divisible_by),
                "--seed",
                str(self.seed),
            ]
        )
        if self.trust_remote_code:
            args.append("--trust-remote-code")
        return args
