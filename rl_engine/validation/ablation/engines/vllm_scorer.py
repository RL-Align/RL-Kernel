# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Isolated subprocess vLLM rollout scorer for fixed-input ablation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from rl_engine.validation.ablation.engines.subprocess_scorer import SubprocessEngineScorer
from rl_engine.validation.ablation.readback import ReadbackCollector
from rl_engine.validation.ablation.scoring import ScorerExecutionError, ScoringContext
from rl_engine.validation.ablation.selection import GroupSelection
from rl_engine.validation.cross_config.schema import CanonicalScoringBatch, ScoreSide

__all__ = ["VllmRolloutScorer"]


class VllmRolloutScorer(SubprocessEngineScorer):
    """Score fixed inputs using a real vLLM rollout engine in a fresh subprocess."""

    def __init__(
        self,
        *,
        python_executable: Optional[str] = None,
        timeout_seconds: float = 600.0,
        require_strict_readback: bool = True,
        extra_env: Mapping[str, str] | Iterable[tuple[str, str]] = (),
        collector: Optional[ReadbackCollector] = None,
        dtype: str = "bfloat16",
        gpu_memory_utilization: float = 0.7,
        max_model_len: Optional[int] = None,
        enforce_eager: bool = True,
        enable_prefix_caching: bool = False,
        disable_v1_multiprocessing: bool = True,
        trust_remote_code: bool = False,
    ) -> None:
        super().__init__(
            ScoreSide.ROLLOUT,
            python_executable=python_executable,
            timeout_seconds=timeout_seconds,
            require_strict_readback=require_strict_readback,
            extra_env=extra_env,
            collector=collector,
        )
        if not isinstance(dtype, str) or not dtype.strip():
            raise ScorerExecutionError("dtype must be a non-empty string")
        if not 0.0 < float(gpu_memory_utilization) <= 1.0:
            raise ScorerExecutionError("gpu_memory_utilization must be in (0.0, 1.0]")
        if max_model_len is not None and int(max_model_len) < 1:
            raise ScorerExecutionError("max_model_len must be >= 1")
        self.dtype = dtype.strip()
        self.gpu_memory_utilization = float(gpu_memory_utilization)
        self.max_model_len = None if max_model_len is None else int(max_model_len)
        self.enforce_eager = bool(enforce_eager)
        self.enable_prefix_caching = bool(enable_prefix_caching)
        self.disable_v1_multiprocessing = bool(disable_v1_multiprocessing)
        self.trust_remote_code = bool(trust_remote_code)

    @property
    def backend_id(self) -> str:
        return "vllm-rollout"

    @property
    def worker_module(self) -> str:
        return "rl_engine.validation.ablation.engines.vllm_worker"

    @property
    def implementation_fingerprint(self) -> str:
        return "ablation.vllm_rollout_scorer.v1"

    def construction_options(
        self,
        context: Optional[ScoringContext] = None,
        selection: Optional[GroupSelection] = None,
    ) -> dict[str, Any]:
        del context, selection
        return {
            "dtype": self.dtype,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "max_model_len": self.max_model_len,
            "enforce_eager": self.enforce_eager,
            "enable_prefix_caching": self.enable_prefix_caching,
            "disable_v1_multiprocessing": self.disable_v1_multiprocessing,
            "trust_remote_code": self.trust_remote_code,
        }

    def build_worker_env(
        self, context: ScoringContext, selection: GroupSelection
    ) -> dict[str, str]:
        env = super().build_worker_env(context, selection)
        if (
            self.disable_v1_multiprocessing
            and "VLLM_ENABLE_V1_MULTIPROCESSING" not in self.extra_env
        ):
            env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        return env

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
                "--gpu-memory-utilization",
                str(self.gpu_memory_utilization),
                "--enforce-eager" if self.enforce_eager else "--no-enforce-eager",
                (
                    "--enable-prefix-caching"
                    if self.enable_prefix_caching
                    else "--no-enable-prefix-caching"
                ),
            ]
        )
        if self.max_model_len is not None:
            args.extend(["--max-model-len", str(self.max_model_len)])
        if self.trust_remote_code:
            args.append("--trust-remote-code")
        return args

    def validate_preflight(
        self,
        batch: CanonicalScoringBatch,
        selection: GroupSelection,
        context: ScoringContext,
    ) -> None:
        super().validate_preflight(batch, selection, context)
        from rl_engine.validation.ablation.runner import AblationRunnerError

        manifest = context.manifest
        tp_size = manifest.parallel.tp_size
        vocab_contract = manifest.model.vocab_contract
        logp_uses_rl_kernel = (
            selection.summary_unit_selection().implementation_for("logp") == "rl_kernel"
        )
        if logp_uses_rl_kernel:
            if vocab_contract is None:
                raise AblationRunnerError(
                    "rollout rl_kernel logp requires manifest.model.vocab_contract"
                )
            if not vocab_contract.is_strict_rollout_compatible(tp_size):
                raise AblationRunnerError(
                    "manifest.model.vocab_contract "
                    f"(real={vocab_contract.real_vocab_size}, "
                    f"padded={vocab_contract.padded_vocab_size}) "
                    f"is not strict-rollout compatible with tp_size={tp_size}"
                )

        if self.max_model_len is not None:
            valid_lengths = [int(row.sum().item()) for row in batch.attention_mask.bool()]
            max_recovered_prompt_len = max(
                (length + 1 for length in valid_lengths if length > 0), default=1
            )
            if self.max_model_len < max_recovered_prompt_len + 1:
                raise AblationRunnerError(
                    f"max_model_len ({self.max_model_len}) must be >= max_recovered_prompt_len + 1 "
                    f"({max_recovered_prompt_len + 1})"
                )

    def build_command(
        self,
        request_path: Path,
        batch_path: Path,
        output_path: Path,
        context: ScoringContext,
    ) -> list[str]:
        args = self.build_worker_args(request_path, batch_path, output_path, context)
        return [self.python_executable, "-m", self.worker_module, *args]
