# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""GPU subprocess entry points for strictly forward-only smoke probes."""

from __future__ import annotations

import argparse
import json
import math
import os
import runpy
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence
from unittest.mock import patch

import numpy as np
import torch

from rl_engine.integrations.orchestrators.areal import mismatch
from rl_engine.integrations.orchestrators.areal.config import (
    CANONICAL_TP_FIELD,
    CANONICAL_VOCAB_FIELD,
    MODE_FIELD,
    READBACK_FIELD,
    REAL_VOCAB_FIELD,
    ArealConfig,
    check_vocab_layout,
    tied_qwen_embeddings,
)
from rl_engine.integrations.orchestrators.areal.install import export_rollout_environment

ROLLOUT_PARALLEL_SIZE = 1
MAX_LOGP_ABS_DIFF_AVG = 0.1
MAX_LOGP_ABS_DIFF_MAX = 2.0
MAX_EXTREME_FRAC_TAU2 = 0.05
_PROBE_STEP = 1


def _write(path: Path, result: dict[str, Any]) -> None:
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _token_ids(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(type(token) is int and token >= 0 for token in value)
    )


def _finite_number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def _bounded(value: Any, maximum: float) -> bool:
    number = _finite_number(value)
    return number is not None and 0 <= number <= maximum


def _canonicalize_fp32_zeros(tensor: torch.Tensor) -> np.ndarray:
    values = tensor.detach().cpu().to(dtype=torch.float32).numpy().copy()
    values[values == 0.0] = 0.0
    return values


_TOLERANCE_LIMITS = (
    ("logp_abs_diff_avg", MAX_LOGP_ABS_DIFF_AVG),
    ("logp_abs_diff_max", MAX_LOGP_ABS_DIFF_MAX),
    ("extreme_frac_tau2", MAX_EXTREME_FRAC_TAU2),
)


def _tolerance_metric_issues(payload: Mapping[str, Any]) -> list[str]:
    issues = [
        f"forward probe requires finite {key} in [0, {limit}]"
        for key, limit in _TOLERANCE_LIMITS
        if not _bounded(payload.get(key), limit)
    ]
    if not issues and payload["logp_abs_diff_max"] < payload["logp_abs_diff_avg"]:
        issues.append("forward probe maximum logprob difference is below the average")
    return issues


def forward_tolerance_verdict(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate aggregate tolerance thresholds for a forward comparison probe."""

    generated = payload.get("generated_tokens")
    passed = type(generated) is int and generated > 0 and not _tolerance_metric_issues(payload)
    return {
        "passed": passed,
        "max_logp_abs_diff_avg": MAX_LOGP_ABS_DIFF_AVG,
        "max_logp_abs_diff_max": MAX_LOGP_ABS_DIFF_MAX,
        "max_extreme_frac_tau2": MAX_EXTREME_FRAC_TAU2,
    }


def forward_zero_mismatch_verdict(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate Task 10 same-version zero-mismatch invariants for a forward probe."""

    generated = payload.get("generated_tokens")
    unequal = payload.get("unequal_logp_tokens")
    avg_diff = _finite_number(payload.get("logp_abs_diff_avg"))
    max_diff = _finite_number(payload.get("logp_abs_diff_max"))
    train_ver = payload.get("training_policy_version")
    roll_ver = payload.get("rollout_policy_version")
    same_version = (
        type(train_ver) is int
        and type(roll_ver) is int
        and train_ver >= 0
        and train_ver == roll_ver
    )
    finite_metrics = avg_diff is not None and max_diff is not None
    passed = (
        type(generated) is int
        and generated > 0
        and same_version
        and finite_metrics
        and type(unequal) is int
        and unequal == 0
        and avg_diff == 0.0
        and max_diff == 0.0
    )
    return {
        "passed": passed,
        "generated_tokens": generated if type(generated) is int else 0,
        "same_version": same_version,
        "unequal_logp_tokens": unequal if type(unequal) is int else None,
        "logp_abs_diff_max": max_diff if finite_metrics else None,
    }


def validate_forward_probe(payload: Any) -> None:
    if not isinstance(payload, Mapping):
        raise ValueError("forward probe must contain a comparison summary")
    prompts = payload.get("prompt_token_ids")
    responses = payload.get("response_token_ids")
    if not (
        isinstance(prompts, list)
        and isinstance(responses, list)
        and prompts
        and len(prompts) == len(responses)
        and all(_token_ids(ids) for ids in (*prompts, *responses))
    ):
        raise ValueError("forward probe requires matching non-empty prompt and response sequences")
    generated = payload.get("generated_tokens")
    unequal = payload.get("unequal_logp_tokens")
    if type(generated) is not int or generated != sum(map(len, responses)):
        raise ValueError("forward probe generated_tokens must match response token counts")
    if type(unequal) is not int or not 0 <= unequal <= generated:
        raise ValueError("forward probe has an invalid unequal_logp_tokens count")
    for key, expected in (
        ("step", _PROBE_STEP),
        ("training_policy_version", _PROBE_STEP - 1),
        ("rollout_policy_version", _PROBE_STEP - 1),
    ):
        if type(payload.get(key)) is not int or payload[key] != expected:
            raise ValueError(f"forward probe requires {key}={expected}")
    issues = _tolerance_metric_issues(payload)
    if issues:
        raise ValueError(issues[0])
    if payload.get("tolerance_passed") is False or (
        isinstance(payload.get("tolerance"), Mapping)
        and payload["tolerance"].get("passed") is False
    ):
        raise ValueError("forward probe failed aggregate tolerance thresholds")


def validate_forward_zero_mismatch(payload: Any) -> None:
    """Enforce zero token-level logprob drift on the same-version forward probe."""

    if not isinstance(payload, Mapping):
        raise ValueError("forward probe must contain a comparison summary")
    verdict = forward_zero_mismatch_verdict(payload)
    if verdict["generated_tokens"] <= 0:
        raise ValueError("forward probe zero-mismatch check requires generated_tokens > 0")
    if not verdict["same_version"]:
        raise ValueError(
            "forward probe zero-mismatch check requires matching non-negative policy versions"
        )
    if verdict["logp_abs_diff_max"] is None:
        raise ValueError("forward probe zero-mismatch check requires finite logprob metrics")
    if (
        verdict["unequal_logp_tokens"] != 0
        or verdict["logp_abs_diff_max"] != 0.0
        or float(payload["logp_abs_diff_avg"]) != 0.0
    ):
        raise ValueError(
            "forward probe failed zero-mismatch check: "
            f"unequal_logp_tokens={verdict['unequal_logp_tokens']}, "
            f"logp_abs_diff_avg={float(payload['logp_abs_diff_avg'])}, "
            f"logp_abs_diff_max={verdict['logp_abs_diff_max']}"
        )
    if payload.get("zero_mismatch_passed") is False or (
        isinstance(payload.get("zero_mismatch"), Mapping)
        and payload["zero_mismatch"].get("passed") is False
    ):
        raise ValueError("forward probe zero_mismatch verdict reported failure")


def validate_rollout_probe(payload: Any) -> None:
    if not isinstance(payload, Mapping):
        raise ValueError("rollout probe must contain sampled tokens and logprobs")
    tokens, logprobs = payload.get("token_ids"), payload.get("logprobs")
    if (
        not isinstance(tokens, list)
        or not _token_ids(tokens)
        or len(tokens) != 4
        or not (
            isinstance(logprobs, list)
            and len(logprobs) == len(tokens)
            and all(type(value) in (int, float) and math.isfinite(value) for value in logprobs)
        )
    ):
        raise ValueError("strict rollout must return four token IDs and finite sampled logprobs")


def _forward_differences(
    batch: Sequence[Mapping[str, torch.Tensor]],
    scored: Sequence[torch.Tensor],
    *,
    training_policy_version: int,
    rollout_policy_version: int,
) -> dict[str, Any]:
    train_chunks: list[np.ndarray] = []
    roll_chunks: list[np.ndarray] = []
    train_ver_chunks: list[np.ndarray] = []
    roll_ver_chunks: list[np.ndarray] = []
    prompts = []
    responses = []
    for trajectory, train_logp in zip(batch, scored, strict=True):
        rollout_logp = trajectory["logprobs"]
        tokens = trajectory["input_ids"]
        loss_mask = trajectory["loss_mask"]
        attention_mask = trajectory["attention_mask"]
        versions = trajectory["versions"]
        if (
            tokens.ndim != 2
            or not tokens.numel()
            or any(
                tensor.shape != tokens.shape
                for tensor in (train_logp, rollout_logp, loss_mask, attention_mask, versions)
            )
        ):
            raise ValueError("compute_logp and rollout prompt/response token shapes differ")
        for ids, train, rollout, loss, attention, version in zip(
            tokens, train_logp, rollout_logp, loss_mask, attention_mask, versions, strict=True
        ):
            length = int(attention.count_nonzero().item())
            if length < 2 or not attention[:length].bool().all().item():
                raise ValueError("forward probe requires a non-empty unpadded token sequence")
            loss = loss[:length].bool()
            prompt_length = length - int(loss.count_nonzero().item())
            if not 0 < prompt_length < length or not loss[prompt_length:].all().item():
                raise ValueError("forward probe requires a non-empty prompt and response per row")
            if not (version[prompt_length:length] == rollout_policy_version).all().item():
                raise ValueError("forward probe sampled tokens from a different rollout policy")
            prompts.append(ids[:prompt_length].tolist())
            responses.append(ids[prompt_length:length].tolist())
            aligned_train = _canonicalize_fp32_zeros(train[prompt_length - 1 : length - 1])
            aligned_roll = _canonicalize_fp32_zeros(rollout[prompt_length:length])
            roll_ver = version[prompt_length:length].detach().cpu().to(dtype=torch.int64).numpy()
            train_ver = np.full(roll_ver.shape, training_policy_version, dtype=np.int64)
            train_chunks.append(aligned_train)
            roll_chunks.append(aligned_roll)
            train_ver_chunks.append(train_ver)
            roll_ver_chunks.append(roll_ver)
    if not train_chunks:
        raise ValueError("compute_logp returned no trajectories")
    train_fp32 = np.concatenate(train_chunks)
    roll_fp32 = np.concatenate(roll_chunks)
    if not (np.isfinite(train_fp32).all() and np.isfinite(roll_fp32).all()):
        raise ValueError("expected finite training and rollout logprobs on generated tokens")
    comparison = mismatch.compare(
        train_fp32,
        roll_fp32,
        policy_version=np.concatenate(train_ver_chunks),
        behaviour_version=np.concatenate(roll_ver_chunks),
    )
    absolute = torch.from_numpy(np.abs(train_fp32 - roll_fp32))
    summary: dict[str, Any] = {
        "step": _PROBE_STEP,
        "training_policy_version": training_policy_version,
        "rollout_policy_version": rollout_policy_version,
        "prompt_token_ids": prompts,
        "response_token_ids": responses,
        "generated_tokens": int(comparison.tokens),
        "unequal_logp_tokens": int(comparison.mismatched),
        "logp_abs_diff_avg": float(absolute.mean().item()),
        "logp_abs_diff_max": float(absolute.max().item()),
        "extreme_frac_tau2": float((absolute > math.log(2.0)).float().mean().item()),
    }
    tolerance = forward_tolerance_verdict(summary)
    zero_mismatch = {
        **forward_zero_mismatch_verdict(summary),
        "same_version_tokens": int(comparison.same_version.tokens),
        "mismatch_rate": float(comparison.mismatch_rate),
    }
    summary["tolerance"] = tolerance
    summary["tolerance_passed"] = tolerance["passed"]
    summary["zero_mismatch"] = zero_mismatch
    summary["zero_mismatch_passed"] = zero_mismatch["passed"]
    return summary


class _ForwardComplete(Exception):
    pass


def _run_areal_entrypoint(argv: Sequence[str]) -> None:
    from areal import PPOTrainer
    from areal.api.io_struct import FinetuneSpec
    from areal.infra.rpc.rtensor import RTensor

    entrypoint = Path(os.environ["RLK_SMOKE_TRAIN_ENTRYPOINT"])
    output = os.getenv("RLK_SMOKE_PROBE_OUTPUT")

    class SmokeTrainer(PPOTrainer):
        def __init__(self, config: Any, *args: Any, **kwargs: Any) -> None:
            super().__init__(config, *args, **kwargs)
            cap = config.total_train_steps
            spec = self.stats_logger.ft_spec

            # StatsLogger derives its denominator from dataset length alone.
            class SmokeFinetuneSpec(FinetuneSpec):
                @property
                def total_train_steps(self) -> int:
                    return min(super().total_train_steps, cap)

            self.stats_logger.ft_spec = SmokeFinetuneSpec(
                total_train_epochs=spec.total_train_epochs,
                dataset_size=spec.dataset_size,
                train_batch_size=spec.train_batch_size,
            )

        def train(self, *args: Any, **kwargs: Any) -> None:
            if output is None:
                super().train(*args, **kwargs)
                return
            compute_logp = self.actor.compute_logp

            def score(data: list[dict[str, Any]]) -> None:
                training_version, rollout_version = (
                    self.actor.get_version(),
                    self.rollout.get_version(),
                )
                if (training_version, rollout_version) != (_PROBE_STEP - 1, _PROBE_STEP - 1):
                    raise ValueError(
                        "forward probe requires aligned initial training and rollout policies"
                    )
                fields = ("input_ids", "logprobs", "loss_mask", "attention_mask", "versions")
                logp_inputs = [{key: traj[key] for key in fields} for traj in data]
                result = compute_logp(data)
                if result is None:
                    raise RuntimeError("Megatron compute_logp returned no result")
                local_data, local_result = RTensor.localize((logp_inputs, result))
                summary = _forward_differences(
                    local_data,
                    local_result,
                    training_policy_version=training_version,
                    rollout_policy_version=rollout_version,
                )
                _write(Path(output), summary)
                validate_forward_probe(summary)
                validate_forward_zero_mismatch(summary)
                raise _ForwardComplete

            def block_update(*_args: Any, **_kwargs: Any) -> None:
                raise RuntimeError("forward smoke reached PPO update before compute_logp")

            try:
                with (
                    patch.object(self.actor, "compute_logp", score),
                    patch.object(self.actor, "ppo_update", block_update),
                ):
                    super().train(*args, **kwargs)
            except _ForwardComplete:
                return
            raise RuntimeError("AReaL did not reach Megatron compute_logp")

    with (
        patch.object(sys, "path", [str(entrypoint.parent), *sys.path]),
        patch.object(sys, "argv", [str(entrypoint), *argv]),
    ):
        entry = runpy.run_path(str(entrypoint))["main"]
        if entry.__globals__.get("PPOTrainer") is not PPOTrainer:
            raise RuntimeError("GPU smoke requires an AReaL entrypoint using PPOTrainer")
        entry.__globals__["PPOTrainer"] = SmokeTrainer
        entry(list(argv))
    if output is not None and not Path(output).is_file():
        raise RuntimeError("AReaL did not produce forward comparison evidence")


def _probe_rollout(argv: Sequence[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--padded-vocab", type=int, required=True)
    parser.add_argument("--gpu-memory-utilization", type=float, required=True)
    parser.add_argument("--readback-dir", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(list(argv))
    model_config = json.loads((args.model / "config.json").read_text(encoding="utf-8"))
    vocab = model_config["vocab_size"]
    check_vocab_layout(
        vocab,
        args.padded_vocab,
        tied_embeddings=tied_qwen_embeddings(model_config),
    )
    config = ArealConfig.from_mapping(
        {
            MODE_FIELD: "strict",
            READBACK_FIELD: args.readback_dir,
            CANONICAL_TP_FIELD: ROLLOUT_PARALLEL_SIZE,
            CANONICAL_VOCAB_FIELD: args.padded_vocab,
            REAL_VOCAB_FIELD: vocab,
        }
    )
    os.environ.update(export_rollout_environment(config))
    os.environ["VLLM_ATTENTION_BACKEND"] = "FLASH_ATTN"

    from vllm import LLM, SamplingParams

    llm = LLM(
        model=str(args.model),
        dtype="bfloat16",
        enforce_eager=True,
        enable_sleep_mode=False,
        max_model_len=512,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=ROLLOUT_PARALLEL_SIZE,
        seed=1,
        generation_config="vllm",
        max_num_seqs=4,
        max_num_batched_tokens=512,
    )
    (request,) = llm.generate(
        ["What is 2 + 3?"],
        SamplingParams(temperature=1.0, ignore_eos=True, max_tokens=4, logprobs=1, seed=1),
        use_tqdm=False,
    )
    (completion,) = request.outputs
    if completion.logprobs is None:
        raise RuntimeError("strict rollout did not return sampled token logprobs")
    logprobs = [
        candidates[token].logprob
        for token, candidates in zip(completion.token_ids, completion.logprobs, strict=True)
    ]
    summary = {"token_ids": list(completion.token_ids), "logprobs": logprobs}
    validate_rollout_probe(summary)
    _write(args.output, summary)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--config"]:
        _run_areal_entrypoint(sys.argv[1:])
    else:
        _probe_rollout(sys.argv[1:])
