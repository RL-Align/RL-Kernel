# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Launch the outcome arms through the AReaL adapter (``orchestrators/areal/launch.py``).

Every arm gets the same AReaL config, the same trainer wrapper (``run_trainer``) and the same
AReaL hook (``actor.megatron.numerics_backend``); only what the hook loads differs:

=======  ==============================================================================
B0, B0+  ``native_backend``: Transformer Engine's fused RoPE, every operator native
B1       the adapter's ``strict``, variant ``strict-groups``: G1-G5, fail closed
B2       the adapter's ``relaxed`` with the arm's preset: its groups, the others native
=======  ==============================================================================

B1 uses ``strict-groups`` because the default strict variant selects attention, FFN and logp
only and leaves RoPE unaligned on CUDA, so its same-version log-probabilities differ.

Needs an AReaL with the numerics-backend hook and its consistency statistics. The config keys
that are not arm-specific are the ones the prototype set for pilot a.
"""

from __future__ import annotations

import copy
import json
import os
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from rl_engine.integrations.orchestrators.areal import launch as adapter
from rl_engine.integrations.orchestrators.areal.config import ArealConfig
from rl_engine.integrations.orchestrators.areal.experiments.outcome import (
    native_backend,
    relaxed,
    run_trainer,
)
from rl_engine.integrations.orchestrators.areal.experiments.outcome.arms import Arm, ArmUnavailable
from rl_engine.integrations.orchestrators.areal.experiments.outcome.launcher import (
    CONFIG_FILE,
    STATS_FILE,
    TRAIN_SCRIPT,
    LaunchPlan,
    apply_settings,
    checkpoint_root,
    outcome_settings,
)
from rl_engine.integrations.orchestrators.areal.experiments.outcome.spec import RunSpec
from rl_engine.runtime.groups import OperatorGroup

RPC_CMD = "python3 -m areal.infra.rpc.rpc_server"
G1, G2, G3, G4, G5 = (OperatorGroup(f"G{n}") for n in range(1, 6))
# Removed from the controller's environment for every arm; the arm then sets what it needs.
SCRUBBED_PREFIXES = ("RL_KERNEL_", "VIME_RL_KERNEL_")
SCRUBBED_NAMES = ("VLLM_PLUGINS", "VLLM_ATTENTION_BACKEND", "VLLM_USE_V2_MODEL_RUNNER")
CUTE_CACHE_DIR = "FLASH_ATTENTION_CUTE_DSL_CACHE_DIR"


def read_vocab_size(model: str | Path) -> int:
    vocab = json.loads((Path(model) / "config.json").read_text(encoding="utf-8")).get("vocab_size")
    if type(vocab) is not int or vocab <= 0:
        raise ValueError("the model's config.json must declare a positive integer vocab_size")
    return vocab


def vllm_server_args(spec: RunSpec) -> dict[str, Any]:
    """vLLM options AReaL's config has no field for: full decode graphs, no torch.compile."""

    if spec.vllm_execution == "eager":
        return {}
    compilation = {
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "cudagraph_capture_sizes": list(range(1, spec.max_num_seqs + 1)),
        "max_cudagraph_capture_size": spec.max_num_seqs,
    }
    return {
        "optimization_level": 0,
        "compilation_config": json.dumps(compilation, separators=(",", ":")),
    }


def engine_environment(config: ArealConfig, spec: RunSpec) -> dict[str, str]:
    """Process-start settings of the enabled groups' kernels; native groups add none."""

    env = {
        "VLLM_PLUGINS": "rl_kernel",
        "VLLM_USE_V2_MODEL_RUNNER": "0",
        "RL_KERNEL_VLLM_CUDAGRAPH_MAX_CAPTURE_SIZE": str(spec.max_num_seqs),
    }
    if config.group_enabled(G2) or config.group_enabled(G4):
        # The deterministic GEMM; cuBLAS reads both sizes when the process starts.
        env["RL_KERNEL_DET_GEMM_BACKEND"] = "cublaslt_nosplitk"
        env["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
        env["CUBLASLT_WORKSPACE_SIZE"] = "1"
        # Same cuBLASLt call and bits, without the per-call set-up on the host.
        env["RL_KERNEL_DET_GEMM_LT_CACHE"] = "1"
    if config.group_enabled(G3):
        env["VLLM_ATTENTION_BACKEND"] = "FLASH_ATTN"
        # FA4 compiles each kernel on first use; the persistent cache reloads the same ones.
        env["FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED"] = "1"
        if os.environ.get(CUTE_CACHE_DIR):
            env[CUTE_CACHE_DIR] = os.environ[CUTE_CACHE_DIR]
    if config.group_enabled(G5):
        env["NCCL_NVLS_ENABLE"] = "0"
    return env


def scrubbed_environment(environ: Mapping[str, str]) -> dict[str, str]:
    return {
        key: value
        for key, value in environ.items()
        if not key.startswith(SCRUBBED_PREFIXES) and key not in SCRUBBED_NAMES
    }


def layout_settings(spec: RunSpec, *, arm_dir: Path, trial_name: str) -> dict[str, Any]:
    """The layout and engine keys of every arm, as the prototype set them for pilot a."""

    context = f"c{spec.train_cp}" if spec.train_cp > 1 else ""
    return {
        "trial_name": trial_name,
        "seed": spec.seed,
        "total_train_steps": spec.steps,
        "enable_offload": False,
        "cluster.n_nodes": spec.n_nodes,
        "cluster.n_gpus_per_node": spec.n_gpus_per_node,
        "cluster.fileroot": str(arm_dir / "fileroot"),
        "cluster.name_resolve.type": "nfs",
        "cluster.name_resolve.nfs_record_root": str(arm_dir / "name_resolve"),
        "scheduler.type": spec.scheduler,
        "actor.path": spec.model,
        "actor.backend": f"megatron:d1p1t{spec.train_tp}{context}",
        "actor.dtype": "bfloat16",
        "actor.disable_dropout": True,
        "actor.kl_ctl": 0.0,
        "actor.recompute_logprob": True,
        "actor.use_decoupled_loss": True,
        "actor.prox_logp_method": "recompute",
        "actor.mb_spec.max_tokens_per_mb": spec.max_tokens_per_mb,
        "actor.megatron.enable_chunked_logits": True,
        "actor.megatron.lm_head_loss_chunk_size": spec.lm_head_chunk_size,
        "actor.megatron.entropy_requires_grad": False,
        "rollout.backend": f"vllm:d{spec.rollout_dp}p1t{spec.rollout_tp}",
        "rollout.max_head_offpolicyness": spec.max_offpolicyness if spec.mode == "async" else 0,
        "train_dataset.batch_size": spec.batch_size,
        "valid_dataset.batch_size": spec.batch_size,
        "vllm.seed": spec.seed,
        "vllm.max_num_seqs": spec.max_num_seqs,
        "vllm.enforce_eager": spec.vllm_execution == "eager",
        "recover.mode": "disabled",
        "stats_logger.wandb.mode": "disabled",
        "stats_logger.fileroot": str(arm_dir / "fileroot"),
    }


def _with_worker_specs(config: dict[str, Any], env: Mapping[str, str]) -> dict[str, Any]:
    """One worker spec per role, both from the example's actor, with AReaL's own command."""

    config = copy.deepcopy(config)
    base = config["actor"].get("scheduling_spec")
    first = (
        dict(base[0])
        if isinstance(base, list) and base and isinstance(base[0], Mapping)
        else {"task_type": "worker", "port_count": 2, "gpu": 1, "mem": 32}
    )
    for role in ("actor", "rollout"):
        spec = {**copy.deepcopy(first), "cmd": RPC_CMD, "env_vars": dict(env)}
        config[role]["scheduling_spec"] = [spec]
    return config


class AdapterLauncher:
    """Launch every arm through the AReaL adapter's numerics-backend hook."""

    name = "adapter"

    def _arm_config(self, arm: Arm, **options: Any) -> ArealConfig:
        if arm.numerics == "strict":
            return ArealConfig(mode="strict", variant="strict-groups", **options)
        config = ArealConfig(mode="relaxed", preset=arm.preset, groups=arm.groups, **options)
        if arm.native_fused_kernels and not config.group_enabled(G1):
            return ArealConfig(
                mode="relaxed",
                preset=arm.preset,
                groups=config.groups,
                native_rope_fusion=True,
                **options,
            )
        return config

    def unsupported_reason(self, arm: Arm) -> str | None:
        if arm.is_native:
            return None
        try:
            self._arm_config(arm)
        except ValueError as error:
            return str(error)
        return None

    def plan(
        self,
        spec: RunSpec,
        arm: Arm,
        run_dir: Path,
        *,
        areal_root: Path,
        base_config: Mapping[str, Any],
    ) -> LaunchPlan:
        reason = self.unsupported_reason(arm)
        if reason:
            raise ArmUnavailable(f"arm {arm.name}: {reason}")
        arm_dir = (run_dir / "launch").resolve()
        arm_dir.mkdir(parents=True, exist_ok=True)
        trial = f"{spec.run_id}-{time.strftime('%Y%m%d-%H%M%S')}"
        config = apply_settings(
            base_config,
            {
                **layout_settings(spec, arm_dir=arm_dir, trial_name=trial),
                **outcome_settings(spec, arm, arm_dir=arm_dir),
            },
        )
        config.pop("ref", None)  # kl_ctl is 0: no reference model to score
        config = _with_worker_specs(config, {})

        env = {run_trainer.STATS_ENV: str(arm_dir / STATS_FILE)}
        server_args = vllm_server_args(spec)
        if server_args:
            env[run_trainer.VLLM_SERVER_ARGS_ENV] = json.dumps(server_args, separators=(",", ":"))
        selection = None
        if arm.is_native:
            env["VLLM_PLUGINS"] = ""
            if arm.native_fused_kernels:
                config["actor"]["megatron"]["numerics_backend"] = native_backend.IMPORT_PATH
        else:
            config, adapter_env, resolved = self._attach(spec, arm, config, arm_dir)
            env.update(adapter_env)
            env.update(engine_environment(resolved, spec))
            if arm.numerics == "relaxed":
                selection = relaxed.selection_record(resolved.plan.group_plan)
        env.update({str(key): str(value) for key, value in spec.extra_env.items()})
        config = _with_worker_specs(config, env)

        return LaunchPlan(
            launcher=self.name,
            arm_dir=arm_dir,
            config=config,
            env={**scrubbed_environment(os.environ), **env},
            arm_env=env,
            command=[
                sys.executable, "-m", run_trainer.__name__, str(TRAIN_SCRIPT),
                "--config", str(arm_dir / CONFIG_FILE),
            ],
            cwd=areal_root,
            trial_name=trial,
            checkpoint_root=checkpoint_root(config),
            selection=selection,
        )  # fmt: skip

    def _attach(
        self, spec: RunSpec, arm: Arm, config: Mapping[str, Any], arm_dir: Path
    ) -> tuple[dict[str, Any], dict[str, str], ArealConfig]:
        """``config`` with the adapter's hook, the exported environment, and the selection."""

        chosen = self._arm_config(arm)
        vocab = read_vocab_size(spec.model) if chosen.requires_canonical_layout else None
        work = arm_dir / "adapter"
        work.mkdir(parents=True, exist_ok=True)
        source = work / "input.yaml"
        source.write_text(yaml.safe_dump(dict(config), sort_keys=False), encoding="utf-8")
        try:
            prepared = adapter.prepare(
                areal_config=source,
                mode=chosen.mode,
                variant=chosen.variant,
                preset=chosen.preset,
                groups=chosen.groups,
                native_rope_fusion=chosen.native_rope_fusion,
                injection="native",
                readback_dir=str(arm_dir / "readback"),
                work_dir=work / "generated",
                script=str(TRAIN_SCRIPT),
                real_vocab_size=vocab,
                canonical_vocab_size=vocab,
            )
        except SystemExit as error:
            raise ArmUnavailable(f"arm {arm.name}: {error}") from error
        rewritten = yaml.safe_load(prepared.yaml_path.read_text(encoding="utf-8"))
        return rewritten, dict(prepared.environment), chosen


__all__ = [
    "AdapterLauncher",
    "engine_environment",
    "layout_settings",
    "read_vocab_size",
    "scrubbed_environment",
    "vllm_server_args",
]
