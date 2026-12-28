# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 rows 53/55: one arm of a matched Miles Kimi-K3.1 run on a reduced fixture or
the released checkpoint.

Runs inside the Miles Kimi-K3.1 image with the pinned Miles checkout importable. It drives Miles'
own W4A16 single-LoRA recipe (``scripts/kimi_k31_w4a16_lora_common.py``: score-centering loss
over the sampler's top-128 candidates, routing replay, MXFP4 experts in the trainer and on Marlin
in SGLang) through Miles' ``scripts/run_kimi_k3._train`` on a reduced release-schema fixture (row
54's ``kimi-k31.hf-fixture.v1``: the K3.1-Pro tensor names, dtypes and shapes at 4 or 13 layers,
896 MXFP4 routed experts, seeded synthetic weights). Changes against the 32xH200 recipe, the same
in both arms and recorded in ``launch.json``:

* model: the fixture, registered into Miles' launcher tables in this process only (Megatron args:
  Miles' ``kimi-k31`` args with ``MODEL_ARGS_NUM_LAYERS``);
* ``--use-rollout-logprobs`` dropped: the trainer recomputes every rollout's logprobs (the
  independent logp #992 requires of the strict arm, and row 54's recompute); ``--ci-test`` and its
  ``--ci-disable-*`` switches dropped (their checks are fixed to the released model's numbers);
* ``--use-miles-router``: the image's sgl-router (0.3.2) does not forward SGLang's flat base64
  top-k logprobs that Miles e48b551 requests; Miles' router forwards bodies unchanged;
* hardware / layout: ``--hardware`` (B200 by default), ``--num-nodes`` x ``--gpus-per-node``
  (8 by default), Miles' derived reduced-layer layout unless ``--tp`` / ``--ep`` /
  ``--rollout-tp`` pin it (Miles' own ``tp_size_override`` / ``ep_size_override`` /
  ``rollout_tp_size``; on 2 x 4 GPUs Miles would otherwise span TP8 across both nodes);
* reward: ``deterministic_random`` (the pruned model scores 0 on dapo-math, which zeroes every
  advantage; Miles' own K3.1 4-layer CI makes the same substitution);
* small batch (``--rollout-batch-size`` prompts x ``--n-samples``) and ``--num-rollout`` steps;
* ``--sglang-disable-radix-cache`` (the strict SGLang KDA seam does not write radix snapshots);
* fixed ``--seed`` / ``--rollout-seed``; no checkpoint saving;
* with ``--fixed-response-len`` (timing runs, same in every arm): every response has exactly
  ``--max-response-len`` tokens (``ignore_eos``), so the arms do equal work.

The arm is chosen *only* by the environment the caller exports (``RL_KERNEL_KIMI_K31_STRICT=1``
for strict); ``RL_KERNEL_KIMI_K31_PERF_DIR`` turns the row-55 probe on in both arms.

``--layers 93`` runs the released checkpoint instead of a fixture (row 53's full-model cell): Miles'
own ``run_kimi_k31_w4a16_lora_32xh200`` recipe with its layout (4 x 8 GPUs, PP4 TP4 CP2 EP8;
rollout TP32 EP32 attention DP4), reward and workload; of the changes above only the
arm-independent switches apply (dropped flags, Miles router, radix cache off, seeds, no saving).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

LAYERS = (4, 13, 93)
FULL_LAYERS = 93  # the released checkpoint: row 53's full-model cell
# rl_engine.integrations.orchestrators.miles.kimi_k31_megatron.fixed_length.PATH (a test compares)
FIXED_LENGTH_GENERATE = (
    "rl_engine.integrations.orchestrators.miles.kimi_k31_megatron.fixed_length.generate"
)
DROPPED_FROM_RECIPE = (
    "--use-rollout-logprobs",
    "--ci-test",
    "--ci-disable-logprobs-checker",
    "--ci-disable-weight-update-checker",
)


def drop_flags(train_args: str, flags: tuple[str, ...] = DROPPED_FROM_RECIPE) -> str:
    """Remove bare (value-less) recipe switches from Miles' resolved argument string."""
    import shlex

    tokens = shlex.split(train_args)
    return " ".join(shlex.quote(t) for t in tokens if t not in flags)


# --loss policy: the recipe's score-centering switches -> Miles' GRPO policy loss (row 54's
# ``--loss policy``). Its logprob goes through ``math_utils.compute_log_probs``; the recipe's goes
# through score centering's ``selected_log_probs_and_entropy``. Item 39 binds both to ``logp``.
LOSS_SWAP = {"--loss-type": "policy_loss"}
LOSS_DROPPED = ("--rollout-top-logprobs-num", "--score-centering-is")


def swap_loss(train_args: str) -> str:
    """Replace the recipe's score-centering loss by ``policy_loss`` in Miles' argument string."""
    import shlex

    tokens, out, i = shlex.split(train_args), [], 0
    seen = set()
    while i < len(tokens):
        t = tokens[i]
        if t in LOSS_SWAP:
            out += [t, LOSS_SWAP[t]]
            seen.add(t)
            i += 2
        elif t in LOSS_DROPPED:
            seen.add(t)
            i += 2
        else:
            out.append(t)
            i += 1
    missing = set(LOSS_SWAP) - seen
    if missing:
        raise ValueError(f"recipe has no {sorted(missing)}")
    return " ".join(shlex.quote(t) for t in out)


def fixed_length_args(enabled: bool) -> str:
    return f"--custom-generate-function-path {FIXED_LENGTH_GENERATE} " if enabled else ""


def _plain(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except TypeError:
        return str(value)


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--miles-src", type=Path, required=True)
    p.add_argument(
        "--model",
        type=Path,
        required=True,
        help="fixture or full native MXFP4 checkpoint directory",
    )
    p.add_argument("--layers", type=int, choices=LAYERS, required=True)
    p.add_argument(
        "--data-dir", type=Path, required=True, help="holds dapo-math-17k/dapo-math-17k.jsonl"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--num-nodes", type=int, default=1)
    p.add_argument("--hardware", choices=("B200", "H100", "H200"), default="B200")
    p.add_argument("--gpus-per-node", type=int, default=8)
    p.add_argument("--tp", type=int, default=None, help="Megatron TP (Miles tp_size_override)")
    p.add_argument("--ep", type=int, default=None, help="Megatron EP (Miles ep_size_override)")
    p.add_argument("--rollout-tp", type=int, default=None, help="SGLang TP per engine")
    p.add_argument(
        "--cp",
        type=int,
        choices=(1, 2),
        default=None,
        help="full-checkpoint cell only: Megatron CP (recipe 2). CP1 keeps TP4 PP4 EP8 and gives "
        "DP2 on the same 32 GPUs; strict KDA has no CP contract (RFC #924 item 34)",
    )
    p.add_argument("--num-rollout", type=int, default=6)
    p.add_argument("--rollout-batch-size", type=int, default=None, help="fixture 8; full: recipe")
    p.add_argument("--n-samples", type=int, default=None, help="fixture 8; full: recipe")
    p.add_argument("--max-response-len", type=int, default=None, help="3072 (recipe)")
    p.add_argument(
        "--fixed-response-len",
        action="store_true",
        help="ignore EOS: every response has exactly --max-response-len tokens",
    )
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument(
        "--extra-args",
        default="",
        help="appended Miles flags; only for a separately labelled arm "
        "(e.g. an already-aligned mode), "
        "never for the native / strict pair",
    )
    p.add_argument(
        "--loss",
        choices=("recipe", "policy"),
        default="recipe",
        help="policy: Miles' GRPO policy_loss instead of the recipe's score_centering "
        "(same in both arms; a separately labelled cell)",
    )
    p.add_argument("--dry-run", action="store_true", help="write launch.json and stop")
    a = p.parse_args()

    sys.path.insert(0, str(a.miles_src))
    os.chdir(a.miles_src)
    import scripts.run_kimi_k3 as k3
    from scripts.kimi_k31_w4a16_lora_common import W4A16LoraArgs, train_w4a16_lora

    text = json.loads((a.model / "config.json").read_text())["text_config"]
    if int(text["num_hidden_layers"]) != a.layers:
        raise SystemExit(f"--layers {a.layers} but the checkpoint has {text['num_hidden_layers']}")
    experts = int(text["num_experts"])
    if a.layers == FULL_LAYERS:
        args = _full_checkpoint_args(a, experts)
    else:
        args = _fixture_args(a, k3, W4A16LoraArgs, experts)
    refuse_strict_cp(args)
    _run(a, args, train_w4a16_lora)


def refuse_strict_cp(args: Any, env: Mapping[str, str] | None = None) -> None:
    """Stop a strict arm with CP > 1 before Ray starts. Strict KDA (short conv and recurrence)
    refuses a context-parallel split (RFC #924 item 34, not implemented); without this check
    the arm only fails at its first training step, after the whole rollout."""
    from rl_engine.integrations.common.kimi_k31_strict_env import strict_enabled

    cp = int(getattr(args, "context_parallel_size", 1) or 1)
    if cp > 1 and strict_enabled(env):
        raise SystemExit(
            f"strict arm with context_parallel_size={cp}: strict KDA has no context-parallel "
            "contract (RFC #924 item 34); run the cell with --cp 1"
        )


def _full_checkpoint_args(a: argparse.Namespace, experts: int) -> Any:
    """Row 53's full-model cell: Miles' own 32-GPU recipe (``run_kimi_k31_w4a16_lora_32xh200``:
    PP4 x TP4 x CP2 with EP8 per stage; one TP32 EP32 rollout engine with attention DP4) on the
    real native MXFP4 checkpoint, unchanged except for the arm-independent switches listed in the
    module docstring. The recipe's reward (deepscaler) and workload stay. The recipe accepts only
    its own ``H200`` profile, which for Kimi-K3.1 sets nothing but 8 GPUs per node, so it keeps that
    profile; ``--hardware`` (``launch.json`` ``hardware``) records the GPU the cell ran on.
    ``--cp 1`` is the one layout change it takes (strict KDA has no CP contract, RFC #924 item 34):
    TP4 PP4 EP8 stay, DP becomes 2; ``launch.json`` ``layout_deviation`` records it."""
    from scripts.run_kimi_k31_w4a16_lora_32xh200 import ScriptArgs as Recipe32

    if experts != 896 or a.num_nodes != 4 or a.gpus_per_node != 8:
        raise SystemExit("the full-checkpoint cell is the recipe's 4 x 8 GPU, 896-expert layout")
    if a.tp is not None or a.ep is not None or a.rollout_tp is not None:
        raise SystemExit("the full-checkpoint cell keeps the recipe's layout; drop --tp/--ep")
    recipe = Recipe32.__dataclass_fields__
    cp = getattr(a, "cp", None) or recipe["context_parallel_size"].default
    batch = a.rollout_batch_size or recipe["rollout_batch_size"].default
    samples = a.n_samples or recipe["n_samples_per_prompt"].default
    return Recipe32(
        hf_checkpoint=str(a.model),
        data_dir=str(a.data_dir),
        model_dir=str(a.model.parent),
        save_dir=str(a.out / "save"),
        output_dir=str(a.out / "miles-output"),
        run_id=a.run_id,
        num_rollout=a.num_rollout,
        rollout_batch_size=batch,
        n_samples_per_prompt=samples,
        global_batch_size=batch * samples,
        rollout_max_response_len=a.max_response_len or recipe["rollout_max_response_len"].default,
        skip_saving=True,
        context_parallel_size=cp,
        extra_args=_extra(a, experts),
    )


def _extra(a: argparse.Namespace, experts: int) -> str:
    return (
        f"--seed {a.seed} --rollout-seed {a.seed} --sglang-disable-radix-cache "
        "--use-miles-router "
        f"{'--num-experts ' + str(experts) + ' ' if experts != 896 else ''}"
        f"{fixed_length_args(a.fixed_response_len)}"
        f"{a.extra_args}"
    )


def _fixture_args(a: argparse.Namespace, k3: Any, W4A16LoraArgs: Any, experts: int) -> Any:
    a.rollout_batch_size = a.rollout_batch_size or 8
    a.n_samples = a.n_samples or 8
    a.max_response_len = a.max_response_len or 3072
    name = f"Kimi-K3.1-{a.layers}layer-{experts}e-fixture"
    k3._DEFAULT_MODEL_ORG[name] = ""
    k3._MEGATRON_MODEL_TYPE[name] = "kimi-k31"  # K3 args + K3.1 spec; layers from the env
    k3._NUM_LAYERS[name] = a.layers
    k3._NUM_EXPERTS[name] = experts
    os.environ["MODEL_ARGS_NUM_LAYERS"] = str(a.layers)

    extra = _extra(a, experts)
    return W4A16LoraArgs(
        model_name=name,  # type: ignore[arg-type]
        hardware=a.hardware,
        num_nodes=a.num_nodes,
        num_gpus_per_node=a.gpus_per_node,
        tp_size_override=a.tp,
        ep_size_override=a.ep,
        rollout_tp_size=a.rollout_tp,
        hf_checkpoint=str(a.model),
        data_dir=str(a.data_dir),
        model_dir=str(a.model.parent),
        save_dir=str(a.out / "save"),
        output_dir=str(a.out / "miles-output"),
        run_id=a.run_id,
        reward_model="deterministic_random",
        num_rollout=a.num_rollout,
        rollout_batch_size=a.rollout_batch_size,
        n_samples_per_prompt=a.n_samples,
        global_batch_size=a.rollout_batch_size * a.n_samples,
        rollout_max_response_len=a.max_response_len,
        rollout_max_concurrency=a.rollout_batch_size * a.n_samples,
        skip_saving=True,
        extra_args=extra,
    )


def _run(a: argparse.Namespace, args: Any, train_w4a16_lora: Any) -> None:
    captured: dict[str, Any] = {}
    from miles.utils.external_utils.command_utils.ray_backend import backend as ray_backend

    native_inner = ray_backend.RayCommandBackend._execute_train_inner

    def execute_train_inner(self: Any, *, request: Any, config: Any, guard: Any) -> None:
        captured["recipe_train_args"] = request.train_args
        # ExecuteTrainRequest is a frozen pydantic model
        train_args = drop_flags(request.train_args)
        if a.loss == "policy":
            train_args = swap_loss(train_args)
        request = request.model_copy(update={"train_args": train_args})
        captured["train_args"] = request.train_args
        captured["dropped_from_recipe"] = list(DROPPED_FROM_RECIPE)
        captured["loss"] = a.loss
        if a.loss == "policy":
            captured["loss_swap"] = {"replaced": LOSS_SWAP, "dropped": list(LOSS_DROPPED)}
        captured["megatron_model_type"] = request.megatron_model_type
        captured["extra_env_vars"] = dict(request.extra_env_vars)
        captured["config_extra_env_vars"] = config.extra_env_vars
        _write_launch(a, args, captured)
        if not a.dry_run:
            native_inner(self, request=request, config=config, guard=guard)

    backend_cls: Any = ray_backend.RayCommandBackend
    backend_cls._execute_train_inner = execute_train_inner
    a.out.mkdir(parents=True, exist_ok=True)
    train_w4a16_lora(args)


def _layout_deviation(a: argparse.Namespace, args: Any) -> dict[str, Any]:
    """Full-checkpoint cell: recipe fields this run changed ({} when it runs the recipe as is)."""
    if a.layers != FULL_LAYERS or getattr(a, "cp", None) is None:
        return {}
    recipe = type(args).__dataclass_fields__["context_parallel_size"].default
    if args.context_parallel_size == recipe:
        return {}
    return {"context_parallel_size": {"recipe": recipe, "run": args.context_parallel_size}}


def _write_launch(a: argparse.Namespace, args: Any, captured: dict[str, Any]) -> None:
    launch = {
        "schema": "kimi-k31.miles-arm-launch.v1",
        "run_id": a.run_id,
        "layers": a.layers,
        "num_nodes": a.num_nodes,
        "hardware": a.hardware,
        "arm_extra_args": a.extra_args,
        "layout_deviation": _layout_deviation(a, args),
        "fixed_response_len": args.rollout_max_response_len if a.fixed_response_len else None,
        "script_args": {f.name: _plain(getattr(args, f.name)) for f in dataclasses.fields(args)},
        "derived": {
            "tensor_parallel_size": args.tensor_parallel_size,
            "expert_parallel_size": args.expert_parallel_size,
            "pipeline_parallel_size": args.pipeline_parallel_size,
            "context_parallel_size": args.context_parallel_size,
            "rollout_tp_size": args.rollout_tp_size,
            "rollout_ep_size": args.rollout_ep_size,
            "rollout_attn_dp_size": args.rollout_attn_dp_size,
            "num_gpus": args.num_gpus,
        },
        "arm_env": {
            k: v for k, v in sorted(os.environ.items()) if k.startswith("RL_KERNEL_KIMI_K31_")
        },
        **captured,
    }
    (a.out / "launch.json").write_text(json.dumps(launch, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
