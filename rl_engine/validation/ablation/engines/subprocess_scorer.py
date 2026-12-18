# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Subprocess-isolated template-method scorer for real inference/training engines."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

import torch

from rl_engine.validation.ablation._common import freeze_str_mapping, score_dtype_name
from rl_engine.validation.ablation.fixed_input import FixedInputError
from rl_engine.validation.ablation.readback import (
    ReadbackCollector,
    ReadbackVerificationError,
)
from rl_engine.validation.ablation.scoring import (
    BaseCaseScorer,
    ScorerExecutionError,
    ScoringContext,
    SideScore,
)
from rl_engine.validation.ablation.selection import (
    GROUP_ENV_VARS,
    RUNTIME_MODE_ENV,
    GroupSelection,
)
from rl_engine.validation.cross_config.schema import (
    CanonicalScoringBatch,
    MaterializationStatus,
    RuntimeProvenance,
    ScorerSpec,
    ScoreSide,
)

__all__ = [
    "RUN_TOKEN_ENV",
    "SubprocessEngineScorer",
    "WORKER_BATCH_FILENAME",
    "WORKER_OUTPUT_FILENAME",
    "WORKER_REQUEST_FILENAME",
    "normalize_worker_runtime_env",
]

WORKER_REQUEST_FILENAME = "worker_request.json"
WORKER_BATCH_FILENAME = "worker_batch.pt"
WORKER_OUTPUT_FILENAME = "worker_output.pt"
RUN_TOKEN_ENV = "RL_KERNEL_ABLATION_RUN_TOKEN"

_LOG_TAIL_LINES = 40
_PROMPT_LOGP_KEYS = (
    "prompt_logp_route",
    "prompt_tokens_scored",
    "prompt_logp_calls",
    "prompt_logp_fallback",
)
_FORBIDDEN_EXTRA_ENV_PREFIXES = ("RL_KERNEL_", "VIME_RL_KERNEL_")
_FORBIDDEN_EXTRA_ENV_KEYS = frozenset({"RL_KERNEL_READBACK_DIR", RUN_TOKEN_ENV})
_WHITELISTED_HOST_ENV_KEYS = frozenset(
    {
        "PATH",
        "LD_LIBRARY_PATH",
        "CUDA_HOME",
        "CUDA_PATH",
        "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "HF_HOME",
        "HF_HUB_OFFLINE",
        "HF_DATASETS_OFFLINE",
        "TRANSFORMERS_CACHE",
        "TRANSFORMERS_OFFLINE",
        "TRITON_CACHE_DIR",
        "TORCH_EXTENSIONS_DIR",
        "TORCH_HOME",
        "VLLM_CACHE_ROOT",
        "VLLM_CONFIG_ROOT",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "TMPDIR",
        "TEMP",
        "TMP",
        "HOME",
        "USER",
        "LOGNAME",
        "LANG",
        "LC_ALL",
        "PYTHONPATH",
        "PYTHONNOUSERSITE",
        "PYTHONUNBUFFERED",
        "PYTHONDONTWRITEBYTECODE",
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "MASTER_ADDR",
        "MASTER_PORT",
    }
)
_WHITELISTED_HOST_ENV_PREFIXES = ("NCCL_", "TORCH_NCCL_", "GLOO_", "RCCL_")


def _read_log_tail(log_path: Path, max_lines: int = _LOG_TAIL_LINES) -> str:
    if not log_path.is_file():
        return "(worker log was not created)"
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines:
        return "(worker log is empty)"
    return "\n".join(lines[-max_lines:])


def _validate_extra_env(extra_env: Mapping[str, str]) -> Mapping[str, str]:
    frozen = freeze_str_mapping(extra_env)
    forbidden = sorted(
        key
        for key in frozen
        if key in _FORBIDDEN_EXTRA_ENV_KEYS or key.startswith(_FORBIDDEN_EXTRA_ENV_PREFIXES)
    )
    if forbidden:
        from rl_engine.validation.ablation.runner import AblationRunnerError

        raise AblationRunnerError(
            "extra_env cannot override harness-managed keys: " + ", ".join(forbidden)
        )
    return frozen


def _coerce_extra_env(
    extra_env: Mapping[str, str] | Iterable[tuple[str, str]],
) -> Mapping[str, str]:
    pairs = extra_env.items() if isinstance(extra_env, Mapping) else extra_env
    return _validate_extra_env({str(key): str(value) for key, value in pairs})


def normalize_worker_runtime_env(
    env: dict[str, str],
    *,
    selection: Optional[GroupSelection] = None,
) -> dict[str, Any]:
    """Bridge legacy RL_KERNEL_MODE for unit integration without altering group mode."""

    if selection is not None and selection.granularity == "unit":
        for group_key in GROUP_ENV_VARS.values():
            env.pop(group_key, None)

    requested_mode = env.get(RUNTIME_MODE_ENV, "").strip().lower()
    if requested_mode == "relaxed":
        effective_mode = "strict"
        env[RUNTIME_MODE_ENV] = effective_mode
        bridged = True
    elif requested_mode == "observe":
        effective_mode = "off"
        env[RUNTIME_MODE_ENV] = effective_mode
        bridged = True
    else:
        effective_mode = requested_mode
        bridged = False

    return {
        "runtime_mode_bridged": bridged,
        "requested_rl_kernel_mode": requested_mode,
        "effective_rl_kernel_mode": effective_mode,
    }


def _extract_prompt_logp_evidence(metadata: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    raw_evidence = metadata.get("prompt_logp_evidence")
    evidence: dict[str, Any] = dict(raw_evidence) if isinstance(raw_evidence, Mapping) else {}
    for key in _PROMPT_LOGP_KEYS:
        if key in metadata and key not in evidence:
            evidence[key] = metadata[key]
    return evidence or None


class SubprocessEngineScorer(BaseCaseScorer, ABC):
    """Deep template-method scorer executing each case/side in a fresh subprocess."""

    def __init__(
        self,
        side: ScoreSide,
        *,
        python_executable: Optional[str] = None,
        timeout_seconds: float = 600.0,
        require_strict_readback: bool = True,
        extra_env: Mapping[str, str] | Iterable[tuple[str, str]] = (),
        collector: Optional[ReadbackCollector] = None,
    ) -> None:
        self.side = ScoreSide(side)
        self.python_executable = python_executable or sys.executable
        if timeout_seconds <= 0:
            raise ScorerExecutionError("timeout_seconds must be positive")
        self.timeout_seconds = float(timeout_seconds)
        self.require_strict_readback = bool(require_strict_readback)
        self.extra_env = _coerce_extra_env(extra_env)
        self.collector = collector if collector is not None else ReadbackCollector()

    @property
    @abstractmethod
    def backend_id(self) -> str: ...

    @property
    @abstractmethod
    def worker_module(self) -> str: ...

    @property
    @abstractmethod
    def implementation_fingerprint(self) -> str: ...

    def world_size(self, context: ScoringContext) -> int:
        return context.manifest.parallel.world_size

    def device_label(self, context: ScoringContext) -> str:
        del context
        return "cuda"

    def topology_metadata(self, context: ScoringContext) -> dict[str, Any]:
        return context.manifest.parallel.to_dict()

    def construction_options(
        self,
        context: Optional[ScoringContext] = None,
        selection: Optional[GroupSelection] = None,
    ) -> dict[str, Any]:
        del context, selection
        return {}

    def execution_identity(self) -> dict[str, Any]:
        try:
            options = self.construction_options(None, None)
        except TypeError:
            options = {}
        return {
            "scorer_class": f"{type(self).__module__}.{type(self).__qualname__}",
            "engine": self.backend_id,
            "python_executable": self.python_executable,
            "construction_options": options,
            "require_strict_readback": self.require_strict_readback,
            "extra_env": dict(self.extra_env),
            "synthetic": False,
        }

    def build_worker_env(
        self, context: ScoringContext, selection: GroupSelection
    ) -> dict[str, str]:
        _validate_extra_env(self.extra_env)
        env: dict[str, str] = {}
        for key, value in os.environ.items():
            if key in _WHITELISTED_HOST_ENV_KEYS or key.startswith(_WHITELISTED_HOST_ENV_PREFIXES):
                env[key] = value
        env.update(context.runtime_env)
        env.update(self.extra_env)
        normalize_worker_runtime_env(env, selection=selection)
        return env

    def build_worker_args(
        self,
        request_path: Path,
        batch_path: Path,
        output_path: Path,
        context: ScoringContext,
    ) -> list[str]:
        del context
        return [
            "--request",
            str(request_path),
            "--batch",
            str(batch_path),
            "--output",
            str(output_path),
        ]

    def build_command(
        self,
        request_path: Path,
        batch_path: Path,
        output_path: Path,
        context: ScoringContext,
    ) -> list[str]:
        args = self.build_worker_args(request_path, batch_path, output_path, context)
        world_size = self.world_size(context)
        if world_size == 1:
            return [self.python_executable, "-m", self.worker_module, *args]
        return [
            self.python_executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={world_size}",
            "-m",
            self.worker_module,
            *args,
        ]

    def validate_preflight(
        self,
        batch: CanonicalScoringBatch,
        selection: GroupSelection,
        context: ScoringContext,
    ) -> None:
        """Fail closed before launching a subprocess on unsupported topology or contracts."""

        del batch, selection
        from rl_engine.validation.ablation.runner import AblationRunnerError

        manifest = context.manifest
        if int(manifest.parallel.cp) > 1:
            raise AblationRunnerError(
                f"{self.backend_id} does not support context parallelism "
                f"(cp={manifest.parallel.cp})"
            )
        if bool(manifest.parallel.sequence_parallel):
            raise AblationRunnerError(f"{self.backend_id} does not support sequence_parallel=True")
        try:
            vocab_contract = manifest.model.vocab_contract
        except FixedInputError as exc:
            raise AblationRunnerError(f"invalid vocab_contract in manifest: {exc}") from exc
        if (
            vocab_contract is not None
            and vocab_contract.padded_vocab_size % manifest.parallel.tp_size != 0
        ):
            raise AblationRunnerError(
                f"vocab_contract.padded_vocab_size ({vocab_contract.padded_vocab_size}) "
                f"must be divisible by tp_size ({manifest.parallel.tp_size})"
            )

    def score(
        self,
        batch: CanonicalScoringBatch,
        selection: GroupSelection,
        *,
        context: Optional[ScoringContext] = None,
    ) -> SideScore:
        if context is None:
            raise ScorerExecutionError(
                f"{type(self).__name__} requires a ScoringContext for isolated execution"
            )
        self.validate_preflight(batch, selection, context)

        work_dir = context.attempt_dir / "workers" / self.side.value
        work_dir.mkdir(parents=True, exist_ok=True)
        context.readback_dir.mkdir(parents=True, exist_ok=True)
        log_path = context.attempt_dir / "logs" / f"{self.side.value}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)

        request_path = work_dir / WORKER_REQUEST_FILENAME
        batch_path = work_dir / WORKER_BATCH_FILENAME
        output_path = work_dir / WORKER_OUTPUT_FILENAME

        self._write_worker_inputs(request_path, batch_path, output_path, batch, selection, context)
        worker_env = self.build_worker_env(context, selection)
        requested_mode = context.runtime_env.get(RUNTIME_MODE_ENV, "").strip().lower()
        effective_mode = worker_env.get(RUNTIME_MODE_ENV, "").strip().lower()
        mode_bridged = bool(requested_mode and requested_mode != effective_mode)

        cmd = self.build_command(request_path, batch_path, output_path, context)
        self._execute_worker(cmd, worker_env, log_path)
        selected_logprobs, active_mask, metadata = self._load_worker_output(
            output_path, batch, log_path
        )

        prompt_logp_evidence = _extract_prompt_logp_evidence(metadata)
        expected_active_tokens = int(batch.active_mask.bool().sum().item())
        try:
            evidence = self.collector.collect(
                context.readback_dir,
                side=self.side,
                selection=selection,
                enforce=self.require_strict_readback,
                prompt_logp_evidence=prompt_logp_evidence,
                expected_active_tokens=expected_active_tokens,
                tp_world=context.manifest.parallel.tp,
                cp_world=context.manifest.parallel.cp,
            )
        except ReadbackVerificationError as exc:
            raise ScorerExecutionError(
                f"{self.backend_id} strict readback validation failed: {exc}"
            ) from exc

        if evidence.fallback_detected:
            status = MaterializationStatus.FALLBACK
        elif not evidence.files or not evidence.valid:
            status = MaterializationStatus.UNOBSERVABLE
        else:
            status = MaterializationStatus.APPLIED

        actual_backends = {
            unit: (backends[0] if len(backends) == 1 else list(backends))
            for unit, backends in evidence.per_unit_backends.items()
        }
        spec = ScorerSpec(
            side=self.side,
            backend_id=self.backend_id,
            dtype=score_dtype_name(selected_logprobs.dtype, error_cls=ScorerExecutionError),
            device=str(metadata.get("device") or self.device_label(context)),
            world_size=self.world_size(context),
            topology=self.topology_metadata(context),
            construction_options={
                **self.construction_options(context, selection),
                **{key: value for key, value in metadata.items() if key != "device"},
            },
        )

        worker_env_sha256 = hashlib.sha256(
            json.dumps(worker_env, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        normalized: dict[str, Any] = {
            "worker_env": dict(worker_env),
            "worker_env_sha256": worker_env_sha256,
            "runtime_mode_bridged": mode_bridged,
            "requested_rl_kernel_mode": requested_mode,
            "effective_rl_kernel_mode": effective_mode,
        }
        materialized: dict[str, Any] = {"worker_metadata": metadata}
        for passthrough_key in (
            "observed_selection",
            "prompt_logp_evidence",
            "checkpoint_verification",
        ):
            if passthrough_key in metadata:
                materialized[passthrough_key] = metadata[passthrough_key]

        provenance_evidence: dict[str, Any] = {
            "side": self.side.value,
            "log_path": str(log_path),
            "readback": evidence.to_dict(),
        }
        for passthrough_key in (
            "observed_selection",
            "prompt_logp_evidence",
            "checkpoint_verification",
        ):
            if passthrough_key in metadata:
                provenance_evidence[passthrough_key] = metadata[passthrough_key]

        provenance = RuntimeProvenance(
            requested=selection.to_dict(),
            normalized=normalized,
            materialized=materialized,
            actual=actual_backends,
            status=status,
            implementation_fingerprint=self.implementation_fingerprint,
            rank=0,
            world_size=self.world_size(context),
            evidence=provenance_evidence,
        )
        return SideScore(
            selected_logprobs=selected_logprobs,
            active_mask=active_mask,
            scorer=spec,
            provenance=provenance,
            metadata=metadata,
        )

    def _write_worker_inputs(
        self,
        request_path: Path,
        batch_path: Path,
        output_path: Path,
        batch: CanonicalScoringBatch,
        selection: GroupSelection,
        context: ScoringContext,
    ) -> None:
        request_payload = {
            "case_id": context.case.case_id,
            "side": self.side.value,
            "readback_dir": str(context.readback_dir),
            "batch_path": str(batch_path),
            "output_path": str(output_path),
            "manifest": context.manifest.to_dict(),
            "selection": selection.to_dict(),
        }
        request_path.write_text(
            json.dumps(request_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        torch.save(
            {
                key: tensor.detach().cpu().contiguous()
                for key, tensor in batch.to_tensor_dict().items()
            },
            batch_path,
        )

    def _execute_worker(
        self,
        cmd: list[str],
        worker_env: Mapping[str, str],
        log_path: Path,
    ) -> None:
        run_token = uuid.uuid4().hex
        launch_env = dict(worker_env)
        launch_env[RUN_TOKEN_ENV] = run_token
        proc: Optional[subprocess.Popen[bytes]] = None
        try:
            with log_path.open("w", encoding="utf-8") as log_handle:
                proc = subprocess.Popen(
                    cmd,
                    env=launch_env,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                returncode = proc.wait(timeout=self.timeout_seconds)
        except subprocess.TimeoutExpired as exc:
            if proc is not None:
                self._terminate_process_tree(proc, run_token=run_token)
            tail = _read_log_tail(log_path)
            raise ScorerExecutionError(
                f"{self.backend_id} worker timed out after {self.timeout_seconds}s "
                f"(log: {log_path}):\n{tail}"
            ) from exc
        except OSError as exc:
            raise ScorerExecutionError(f"failed to launch {self.backend_id} worker: {exc}") from exc

        if returncode != 0:
            # A crashed worker can leave orphaned children (vLLM V1 engine
            # workers, NCCL helpers) holding GPU memory; sweep them by run
            # token exactly like the timeout path does before failing.
            self._sweep_run_token_processes(run_token)
            tail = _read_log_tail(log_path)
            raise ScorerExecutionError(
                f"{self.backend_id} worker exited with code {returncode} "
                f"(log: {log_path}):\n{tail}"
            )

    def _terminate_process_tree(
        self,
        proc: subprocess.Popen[bytes],
        *,
        run_token: str,
    ) -> None:
        pgid = proc.pid
        grace = min(5.0, max(0.5, self.timeout_seconds * 0.1))
        try:
            os.killpg(pgid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, AttributeError, OSError):
            try:
                proc.terminate()
            except OSError:
                pass
        try:
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, AttributeError, OSError):
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass

        self._sweep_run_token_processes(run_token)

    @staticmethod
    def _sweep_run_token_processes(run_token: str) -> None:
        proc_root = Path("/proc")
        if not proc_root.is_dir():
            return
        needle = f"{RUN_TOKEN_ENV}={run_token}".encode("utf-8")
        self_pid = os.getpid()
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            if pid == self_pid:
                continue
            try:
                raw_env = (entry / "environ").read_bytes()
            except (FileNotFoundError, PermissionError, ProcessLookupError, OSError):
                continue
            if needle in raw_env.split(b"\x00"):
                try:
                    os.kill(pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    continue

    def _load_worker_output(
        self,
        output_path: Path,
        batch: CanonicalScoringBatch,
        log_path: Path,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        if not output_path.is_file():
            tail = _read_log_tail(log_path)
            raise ScorerExecutionError(
                f"{self.backend_id} worker did not write {output_path} "
                f"(log: {log_path}):\n{tail}"
            )
        try:
            payload = torch.load(output_path, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise ScorerExecutionError(
                f"failed to load worker output {output_path}: {exc}"
            ) from exc
        if not isinstance(payload, Mapping):
            raise ScorerExecutionError(f"worker output must be a mapping: {output_path}")
        selected_logprobs = payload.get("selected_logprobs")
        active_mask = payload.get("active_mask")
        if not isinstance(selected_logprobs, torch.Tensor) or not isinstance(
            active_mask, torch.Tensor
        ):
            raise ScorerExecutionError(
                f"worker output must contain tensor 'selected_logprobs' and 'active_mask': "
                f"{output_path}"
            )
        if selected_logprobs.shape != batch.selected_token_ids.shape:
            raise ScorerExecutionError(
                f"worker selected_logprobs shape {tuple(selected_logprobs.shape)} "
                f"does not match batch shape {tuple(batch.selected_token_ids.shape)}"
            )
        if active_mask.shape != batch.active_mask.shape:
            raise ScorerExecutionError(
                f"worker active_mask shape {tuple(active_mask.shape)} "
                f"does not match batch shape {tuple(batch.active_mask.shape)}"
            )
        raw_metadata = payload.get("metadata") or {}
        if not isinstance(raw_metadata, Mapping):
            raise ScorerExecutionError(f"worker output metadata must be a mapping: {output_path}")
        return selected_logprobs, active_mask, dict(raw_metadata)
