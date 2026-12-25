# SPDX-License-Identifier: Apache-2.0
"""Muse-Glimmer strict LoRA GRPO recipe for Miles 95d7d277 (plan 6.5, W9; items 5, 8, 15, 19, 23, 26).

Ported from [I] origin/test-Inkling ae646522b ``rl_engine/integrations/orchestrators/miles/inkling2_recipe.py``
(``plan()`` returns cwd/argv/env/manifest; one pinned entry for both arms, strict differs only in
environment) and [Q] bb9c1fecb ``rl_engine/integrations/orchestrators/miles/config.py`` (YAML run
config with a closed key set). Muse changes: synchronous ``train.py``, TorchTitan
``rlk_muse_glimmer`` trainer, explicit fully qualified LoRA targets, strict SGLang serving flags
(smoke-tested at the pins, ``~/rlk-muse/out-miles/v021/smoke.md`` section 1), one optimizer update
per rollout step, the exact gate as custom TIS, the pluggable M2 reward, TP1 only.

Torch-free; :func:`load_config` refuses unknown keys, :func:`miles_argv` refuses TP>1.
"""

from __future__ import annotations

import os
import shlex
from collections.abc import Mapping
from typing import Any

from rl_engine.integrations.orchestrators.miles import env as menv
from rl_engine.integrations.orchestrators.miles import hooks as hn

TOPOLOGIES = ("disagg", "colocate")
NODE_GPUS = 8  # one node (--actor-num-nodes 1): the 8x H100 box of plan item 23
# Closed key set of configs/integrations/orchestrators/miles/muse_glimmer_*.yaml
DEFAULTS: dict[str, Any] = {
    "topology": "disagg",
    "trainer_gpus": 1,
    "rollout_gpus": 1,
    "tp": 1,
    "rollout_batch_size": 8,
    "n_samples_per_prompt": 8,
    "rollout_max_response_len": 256,
    "rollout_max_prompt_len": 1024,
    "seq_length": 2048,
    "sglang_context_length": 4096,
    "sglang_mem_fraction_static": 0.6,
    "sglang_chunked_prefill_size": 512,
    "sglang_server_concurrency": 512,
    # plan item 25: strict decode CUDA graphs over pure-decode buckets up to this batch (gated at 64 on
    # m10-L4 and m15-L4: graph == eager bitwise per bucket); 0 = eager decode. Prefill/mixed run eager.
    "sglang_decode_graph_max_bs": 64,
    "lora_rank": 32,
    "lora_alpha": 64,
    "lora_targets": list(hn.ALLOWED_TARGETS),
    "lr": 1e-5,
    "weight_decay": 0.0,
    "adam_beta1": 0.9,
    "adam_beta2": 0.98,
    "eps_clip": 0.2,
    "eps_clip_high": 0.28,
    "micro_batch_size": 1,
    "update_weight_buffer_size": 536870912,
    "input_key": "prompt",
    "label_key": "label",
    "metadata_key": "metadata",
    "apply_chat_template": True,
    "seed": 1234,
    "titan_model_flavor": "cut",
    "dump_details": True,  # --dump-details <out>/dump: the offline recount (miles_run_report.py)
    "extra_args": [],
}


class RecipeError(ValueError):
    """The run config is invalid or not a strict-qualified recipe."""


def load_config(path: str | None, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    cfg = dict(DEFAULTS)
    if path:
        import yaml

        with open(path) as fh:
            data = yaml.safe_load(fh) or {}
        if not isinstance(data, dict):
            raise RecipeError(f"{path}: a mapping is required")
        unknown = sorted(set(data) - set(DEFAULTS))
        if unknown:
            raise RecipeError(f"{path}: unknown keys {unknown} (fail closed)")
        cfg.update(data)
    for k, v in (overrides or {}).items():
        if k not in DEFAULTS:
            raise RecipeError(f"unknown override {k!r}")
        cfg[k] = v
    if cfg["topology"] not in TOPOLOGIES:
        raise RecipeError(f"topology must be one of {TOPOLOGIES}")
    menv.require_tp1(cfg["tp"], "muse_glimmer recipe")
    layout(cfg)  # GPU counts, engine count, DP size and the one-update split (plan items 23, 26)
    if cfg["seq_length"] <= cfg["rollout_max_response_len"]:
        raise RecipeError("seq_length must exceed rollout_max_response_len (plan item 8)")
    if cfg["seq_length"] < cfg["rollout_max_prompt_len"] + cfg["rollout_max_response_len"]:
        raise RecipeError("seq_length must hold the longest prompt plus the whole response")
    if cfg["sglang_context_length"] > 131072:
        raise RecipeError("context above 131072 is not certified (W11)")
    mbs = cfg["sglang_decode_graph_max_bs"]
    if type(mbs) is not int or not 0 <= mbs <= 512:
        raise RecipeError("sglang_decode_graph_max_bs must be an int in [0, 512] (0 = eager decode)")
    if cfg["sglang_chunked_prefill_size"] != -1 and cfg["sglang_chunked_prefill_size"] % 512:
        raise RecipeError("chunked prefill must be a multiple of 512 or -1 (plan 6.1 guards)")
    for t in cfg["lora_targets"]:
        if t not in hn.ALLOWED_TARGETS:
            raise RecipeError(f"LoRA target {t!r} not in {hn.ALLOWED_TARGETS}")
    return cfg


def layout(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The deployment of plan item 23 as numbers (fail closed): N strict SGLang TP1 engines, one per rollout
    GPU, and a TorchTitan FSDP2 DP-M trainer, one rank per trainer GPU; disaggregated = separate GPUs (Miles
    places the trainer on the first ``trainer_gpus`` GPUs, the engines on the next ``rollout_gpus``). One
    optimizer update per rollout step at any DP (item 26): global batch = rollout batch, split evenly over
    DP x micro batch. 1+1 is M2/M3; 4+4 is the 8x final run."""
    for key in ("trainer_gpus", "rollout_gpus", "tp", "micro_batch_size", "rollout_batch_size", "n_samples_per_prompt"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise RecipeError(f"{key} must be a positive int, got {cfg[key]!r}")
    menv.require_tp1(cfg["tp"], "muse_glimmer layout")
    if cfg["rollout_gpus"] % cfg["tp"]:
        raise RecipeError(f"rollout_gpus {cfg['rollout_gpus']} is not a multiple of the engine TP {cfg['tp']}")
    engines = cfg["rollout_gpus"] // cfg["tp"]
    dp = cfg["trainer_gpus"]  # TP1 trainer: FSDP2 dp_shard = world (Miles _parallelism_config, no replicate)
    total = cfg["trainer_gpus"] + cfg["rollout_gpus"] if cfg["topology"] == "disagg" else cfg["trainer_gpus"]
    if total > NODE_GPUS:
        raise RecipeError(f"{total} GPUs > {NODE_GPUS} on one node (trainer {cfg['trainer_gpus']} + rollout "
                          f"{cfg['rollout_gpus']})")
    if cfg["topology"] == "colocate" and cfg["rollout_gpus"] != cfg["trainer_gpus"]:
        raise RecipeError("colocate shares the GPUs: rollout_gpus must equal trainer_gpus")
    gbs = cfg["rollout_batch_size"] * cfg["n_samples_per_prompt"]
    if gbs % (dp * cfg["micro_batch_size"]):
        raise RecipeError(f"global batch {gbs} does not split evenly over DP {dp} x micro batch "
                          f"{cfg['micro_batch_size']} (one update per rollout step, item 26)")
    trainer = list(range(cfg["trainer_gpus"]))
    rollout = list(range(total - cfg["rollout_gpus"], total))
    return dict(
        topology=cfg["topology"], total_gpus=total, trainer_gpus=trainer, engine_gpus=rollout,
        engines=engines, engine_tp=cfg["tp"], trainer_dp=dp, trainer_tp=1,
        global_batch=gbs, samples_per_dp_rank=gbs // dp, microbatches_per_dp_rank=gbs // dp // cfg["micro_batch_size"],
        optimizer_updates_per_rollout_step=1,
    )


# strict-v1 SGLang flags verified at sglang-miles 0a126aaf (smoke.md section 1), Miles' --sglang- prefix
def sglang_args(cfg: Mapping[str, Any]) -> list[str]:
    mbs = cfg.get("sglang_decode_graph_max_bs", 0)
    # item 25: the strict decode-graph mode (graphs.require_graph_config checks the resolved args;
    # RL_KERNEL_MUSE_SGLANG_GRAPHS=decode is set by the launcher from the same key)
    decode = (["--sglang-cuda-graph-backend-decode", "full", "--sglang-cuda-graph-max-bs-decode", str(mbs)]
              if mbs else ["--sglang-disable-decode-cuda-graph"])
    return [
        "--sglang-dtype", "bfloat16",
        "--sglang-kv-cache-dtype", "bfloat16",
        "--sglang-page-size", "16",
        "--sglang-disable-radix-cache",
        "--sglang-disable-prefill-cuda-graph",
        *decode,
        "--sglang-disable-hybrid-swa-memory",
        "--sglang-language-model-only",
        "--sglang-context-length", str(cfg["sglang_context_length"]),
        "--sglang-mem-fraction-static", str(cfg["sglang_mem_fraction_static"]),
        "--sglang-chunked-prefill-size", str(cfg["sglang_chunked_prefill_size"]),
        "--sglang-server-concurrency", str(cfg["sglang_server_concurrency"]),
    ]


def miles_argv(
    cfg: Mapping[str, Any],
    *,
    model: str,
    data: str,
    reward_fn: str,
    steps: int,
    out: str,
    strict: bool = True,
) -> list[str]:
    """The ``train.py`` argument vector (without the interpreter).

    ``reward_fn`` is ``<module>.<function>`` importable from the rollout workers' PYTHONPATH (the
    launcher puts the file's directory there). ``strict=False`` is the native arm (no gate hook,
    native LoRA name): only for plumbing runs, never a gated run.
    """
    if type(steps) is not int or steps < 1:
        raise RecipeError("steps must be a positive int")
    gbs = cfg["rollout_batch_size"] * cfg["n_samples_per_prompt"]
    argv = [
        "--hf-checkpoint", model,
        "--prompt-data", data,
        "--input-key", cfg["input_key"],
        "--label-key", cfg["label_key"],
        "--metadata-key", cfg["metadata_key"],
        *(["--apply-chat-template"] if cfg["apply_chat_template"] else []),
        "--rollout-shuffle",
        "--custom-rm-path", reward_fn,
        "--num-rollout", str(steps),
        # items 26-27: exactly one optimizer update per rollout step (probes/m2/m2_invariants.py)
        "--rollout-batch-size", str(cfg["rollout_batch_size"]),
        "--n-samples-per-prompt", str(cfg["n_samples_per_prompt"]),
        "--global-batch-size", str(gbs),
        "--num-steps-per-rollout", "1",
        "--update-weights-interval", "1",
        "--rollout-max-response-len", str(cfg["rollout_max_response_len"]),
        "--rollout-max-prompt-len", str(cfg["rollout_max_prompt_len"]),
        "--rollout-temperature", "1",
        "--rollout-top-p", "1",
        "--rollout-seed", str(cfg["seed"]),
        "--seed", str(cfg["seed"]),
        "--advantage-estimator", "grpo",
        "--kl-coef", "0",
        "--entropy-coef", "0",
        "--eps-clip", str(cfg["eps_clip"]),
        "--eps-clip-high", str(cfg["eps_clip_high"]),
        "--optimizer", "adam",
        "--lr", str(cfg["lr"]),
        "--lr-decay-style", "constant",
        "--weight-decay", str(cfg["weight_decay"]),
        "--adam-beta1", str(cfg["adam_beta1"]),
        "--adam-beta2", str(cfg["adam_beta2"]),
        "--lora-rank", str(cfg["lora_rank"]),
        "--lora-alpha", str(cfg["lora_alpha"]),
        "--lora-dropout", "0",
        "--lora-type", "lora",
        "--target-modules", ",".join(cfg["lora_targets"]),
        "--train-backend", "torchtitan",
        "--titan-model-name", menv.TITAN_MODEL_NAME if strict else "muse_glimmer",
        "--titan-model-flavor", str(cfg["titan_model_flavor"]),
        "--seq-length", str(cfg["seq_length"]),
        "--tensor-model-parallel-size", str(cfg["tp"]),
        "--pipeline-model-parallel-size", "1",
        "--context-parallel-size", "1",
        "--micro-batch-size", str(cfg["micro_batch_size"]),
        "--log-probs-backend", "torch",
        "--update-weight-buffer-size", str(cfg["update_weight_buffer_size"]),
        "--actor-num-nodes", "1",
        "--actor-num-gpus-per-node", str(cfg["trainer_gpus"]),
        "--rollout-num-gpus-per-engine", str(cfg["tp"]),
        "--save-debug-rollout-data", os.path.join(out, "rollout", "{rollout_id}.pt"),
        *sglang_args(cfg),
    ]
    if strict:
        argv += ["--get-mismatch-metrics", "--custom-tis-function-path", hn.GATE_PATH]
    if cfg["dump_details"]:
        argv += ["--dump-details", os.path.join(out, "dump")]
    if cfg["topology"] == "disagg":
        argv += [
            "--rollout-num-gpus", str(cfg["rollout_gpus"]),
            "--update-weight-transfer-mode", "broadcast",
        ]
    else:
        argv += ["--colocate", "--lora-base-cpu-backup"]
    argv += [str(a) for a in cfg["extra_args"]]
    return argv


def shell(argv: list[str]) -> str:
    return " ".join(shlex.quote(a) for a in argv)
