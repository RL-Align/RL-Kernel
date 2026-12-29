# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 row 54: one Miles Kimi-K3.1 W4A16 LoRA RL run on a reduced fixture.

Runs Miles' own launcher (``scripts/run_kimi_k3.py`` ``_train``: Ray, Megatron trainer,
colocated SGLang rollout, Miles' weight-update session) with the published K3.1 W4A16
LoRA recipe (``scripts/kimi_k31_w4a16_lora_common.py``: rank-32 LoRA on all linear layers
incl. the routed experts, MXFP4 experts read as published by the trainer's raw bridge and
by SGLang's Marlin runner, score-centering loss, routing replay) on a reduced checkpoint
from :mod:`rl_engine.validation.kimi_k31.hf_fixture`. Differences from the recipe, all
listed in ``launch.json``:

* the fixture checkpoint and its layer count (``MODEL_ARGS_NUM_LAYERS``), 896 experts;
* no ``--use-rollout-logprobs``: Miles then recomputes every rollout's logprobs with a
  forward-only pass on the trainer before the optimizer step (row 54's independent,
  same-version recompute), and the score-centering ``old_log_probs`` come from it;
* no ``--ci-test`` (its checks are fixed to the released model's numbers);
* ``--use-miles-router``: the recipe's top-k rollout logprobs (score-centering loss) need
  SGLang's base64 flat ``output_top_logprobs``, which the image's sgl-router (0.3.2) does not
  forward; Miles' own router forwards request and response bodies unchanged;
* ``--sglang-disable-radix-cache`` in both arms (item 40's strict seams refuse radix
  track snapshots), small batches, a synthetic prompt set, ``deterministic_random`` reward
  (a random-weight model scores 0 on any task, which zeroes every advantage).

The arm is chosen only by the environment: ``--arm strict`` adds item 39's
``RL_KERNEL_KIMI_K31_STRICT=1`` (trainer binding, and item 40's SGLang package through the
bootstrap). Both arms set ``RL_KERNEL_KIMI_K31_MULTIUPDATE_DIR`` so row 54's observer
records every step. ``--control`` selects a negative control.

Run from inside the Miles image, with the Miles checkout as the working directory::

    python3 <rlk>/scripts/kimi_k31_multiupdate_run.py --fixture <dir> --layers 4 \\
        --num-rollout 4 --arm strict --out <run dir>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

RLK = Path(__file__).resolve().parents[1]
BOOT = RLK / "rl_engine/integrations/orchestrators/miles/kimi_k31_megatron/bootstrap"
PREFIX = "RL_KERNEL_KIMI_K31_"
#: ARITH contracts with every seam strict (eager rollout)
FULL_STRICT = ("v4", "v5")


def synthetic_prompts(path: Path, n: int = 64) -> None:
    """dapo-math-shaped rows (``prompt`` messages, ``label``); content only feeds the sampler."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n):
        a, b = 17 * i + 3, 29 * i + 11
        q = (
            f"Problem {i}: let x = {a} and y = {b}. Compute x * y + x - y, then explain each "
            "step of the computation in detail before giving the final answer."
        )
        rows.append({"prompt": [{"role": "user", "content": q}], "label": str(a * b + a - b)})
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def recipe_args(a: argparse.Namespace) -> str:
    """The W4A16 recipe's ``_recipe_train_args`` minus ``--use-rollout-logprobs`` / ``--ci-*``.

    ``--loss policy`` swaps the recipe's score-centering loss for Miles' default GRPO policy
    loss. Score centering asks the rollout for the top-128 logprobs; item 40's strict SGLang
    ``logp`` seam serves them from #1008 4577efc9b on (earlier heads refused them, and a
    strict arm there needed ``--loss policy``).
    Both losses' trainer logprobs go through item 39's ``logp`` seam.
    """
    loss = (
        "--loss-type score_centering --rollout-top-logprobs-num 128 --score-centering-is none "
        if a.loss == "recipe"
        else "--loss-type policy_loss "
    )
    s = (
        "--sglang-kv-cache-dtype bfloat16 "
        "--sglang-chunked-prefill-size 4096 " + loss + "--disable-grpo-std-normalization "
        "--calculate-per-token-loss "
        "--use-rollout-routing-replay "
        "--no-enable-sample-ownership-checker "
        "--update-weights-timeout 3600 "
        "--update-weight-engine-request-timeout 1800 "
        "--sglang-disable-radix-cache "
        "--use-miles-router "
        f"--seed {a.seed} "
    )
    if a.sglang_mem_fraction_static is not None:
        # argparse keeps the last value, so this overrides the launcher's own flag
        s += f"--sglang-mem-fraction-static {a.sglang_mem_fraction_static} "
    if a.arm == "strict" and a.arith in FULL_STRICT:
        # the v4 / v5 MLA / MoE / TP-reduce seams are eager code, except v5 plain decode, which can
        # run in CUDA graphs; SGLang's K3 all-reduce fusion must stay off (the launcher's env
        # sets SGLANG_K3_AR_FUSION=0)
        s += f"--sglang-disable-{'prefill-' if a.decode_graph else ''}cuda-graph "
    return s


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--layers", type=int, required=True)
    p.add_argument("--num-rollout", type=int, required=True, help="updates + 1")
    p.add_argument("--arm", choices=("native", "strict"), required=True)
    p.add_argument("--control", choices=("none", "stale_adapter", "skip_sync"), default="none")
    p.add_argument("--control-sync", type=int, default=2)
    p.add_argument("--loss", choices=("recipe", "policy"), default="recipe")
    p.add_argument(
        "--arith",
        default=None,
        help="strict arm: RL_KERNEL_KIMI_K31_ARITH (v1-v5); default: the bindings' own default",
    )
    p.add_argument(
        "--mlp-row-slices",
        type=int,
        choices=(8, 16, 32),
        default=8,
        help="strict v5: canonical K slices of the MLP down_proj; a multiple of the rollout TP "
        "(RL_KERNEL_KIMI_K31_MLP_ROW_SLICES)",
    )
    p.add_argument(
        "--decode-graph",
        action="store_true",
        help="strict v5: decode in CUDA graphs (prefill stays eager), over caches of "
        "--response-len + 1024 positions per request",
    )
    p.add_argument(
        "--backend",
        action="append",
        default=[],
        metavar="GROUP=BACKEND",
        help="strict arm: per-group override (RL_KERNEL_KIMI_K31_<GROUP>_BACKEND), repeatable; "
        "e.g. --backend moe=native for the per-seam ablation",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--nodes", type=int, default=1)
    p.add_argument("--gpus-per-node", type=int, default=8)
    p.add_argument("--tp", type=int, default=None, help="trainer TP (default min(8, gpus))")
    p.add_argument("--ep", type=int, default=None)
    p.add_argument("--rollout-tp", type=int, default=None)
    p.add_argument("--rollout-batch-size", type=int, default=4)
    p.add_argument("--n-samples", type=int, default=4)
    p.add_argument("--response-len", type=int, default=2304)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument(
        "--hardware",
        default="auto",
        help="Miles' hardware profile (auto detects; B200 evidence ran with B200, H100 with H100)",
    )
    p.add_argument(
        "--sglang-mem-fraction-static",
        type=float,
        default=None,
        help="override the launcher's fixture default (0.7); the 13-layer fixture at rollout "
        "TP4 on a 95 GB GPU needs more, since its weights alone take about 61 GB per GPU",
    )
    p.add_argument(
        "--lora-base-cpu-backup",
        choices=("on", "off"),
        default="on",
        help="on (the recipe default): SGLang keeps a pinned host copy of the frozen base across "
        "pauses. off: the trainer keeps that copy instead and re-sends the base at every weight "
        "sync, so SGLang's release no longer copies its weights to host (13 layers at rollout "
        "TP4: about 61 GB per GPU)",
    )
    p.add_argument("--dry-run", action="store_true", help="write launch.json only")
    a = p.parse_args(argv)
    if a.decode_graph and (a.arm, a.arith) != ("strict", "v5"):
        p.error("--decode-graph needs --arm strict --arith v5")
    if a.mlp_row_slices != 8 and (a.arm, a.arith) != ("strict", "v5"):
        p.error("--mlp-row-slices needs --arm strict --arith v5")

    miles = Path.cwd()
    sys.path[:0] = [str(miles), str(miles / "scripts" / "models")]
    import scripts.run_kimi_k3 as rk  # Miles' launcher

    name = f"Kimi-K3.1-{a.layers}layer-fixture"
    rk._DEFAULT_MODEL_ORG[name] = ""
    rk._MEGATRON_MODEL_TYPE[name] = "kimi-k31"  # K3 args + K3.1 spec; layers from the env below
    rk._NUM_LAYERS[name] = a.layers
    rk._NUM_EXPERTS[name] = 896
    os.environ["MODEL_ARGS_NUM_LAYERS"] = str(a.layers)

    out = a.out.resolve()
    evidence = out / "evidence"
    data_dir = out / "data"
    synthetic_prompts(data_dir / "dapo-math-17k" / "dapo-math-17k.jsonl")

    env = {
        f"{PREFIX}MULTIUPDATE_DIR": str(evidence),
        f"{PREFIX}MULTIUPDATE_CONTROL": a.control,
        f"{PREFIX}MULTIUPDATE_CONTROL_SYNC": str(a.control_sync),
        f"{PREFIX}READBACK_DIR": str(out / "readback"),
    }
    if a.arm == "strict":
        env.update({f"{PREFIX}STRICT": "1", f"{PREFIX}MODE": "strict"})
        if a.arith:
            env[f"{PREFIX}ARITH"] = a.arith
        if a.arith in FULL_STRICT:
            env["SGLANG_K3_AR_FUSION"] = "0"
        if a.mlp_row_slices != 8:
            env[f"{PREFIX}MLP_ROW_SLICES"] = str(a.mlp_row_slices)
        if a.decode_graph:
            env[f"{PREFIX}GRAPH_CTX"] = str(a.response_len + 1024)
        if str(RLK) not in sys.path:
            sys.path.insert(0, str(RLK))
        from rl_engine.integrations.common import kimi_k31_strict_env as contract

        for spec in a.backend:
            group, _, backend = spec.partition("=")
            if group not in contract.OP_GROUPS or not backend:
                p.error(
                    f"--backend {spec!r}: expected GROUP=BACKEND, GROUP in {contract.OP_GROUPS}"
                )
            env[contract.backend_env_var(group)] = backend
    for k in list(os.environ):
        if k.startswith(PREFIX):
            del os.environ[k]
    os.environ.update(env)
    sglang_path = "/sgl-workspace/sglang/python"
    pythonpath = os.pathsep.join([str(BOOT), str(RLK), str(miles), sglang_path])
    os.environ["PYTHONPATH"] = pythonpath + os.pathsep + os.environ.get("PYTHONPATH", "")

    gpus = a.nodes * a.gpus_per_node
    tp = a.tp or min(8, gpus)
    args = rk.ScriptArgs(
        mode="normal",
        model_name=name,  # type: ignore[arg-type]
        train_mode="lora",
        task="dapo-math",
        hardware=a.hardware,  # type: ignore[arg-type]
        num_nodes=a.nodes,
        num_gpus_per_node=a.gpus_per_node,
        hf_checkpoint=str(a.fixture),
        ref_load=str(a.fixture),  # W4A16 raw bridge: the trainer reads the MXFP4 checkpoint itself
        data_dir=str(data_dir),
        model_dir=str(out / "models"),
        save_dir=str(out / "save"),
        sglang_path=sglang_path,
        tp_size_override=tp,
        ep_size_override=a.ep or tp,
        rollout_tp_size=a.rollout_tp or min(8, gpus),
        lora_rank=32,
        lora_alpha=64,
        lora_base_cpu_backup=a.lora_base_cpu_backup == "on",
        reward_model="deterministic_random",
        num_rollout=a.num_rollout,
        rollout_batch_size=a.rollout_batch_size,
        n_samples_per_prompt=a.n_samples,
        global_batch_size=a.rollout_batch_size * a.n_samples,
        rollout_max_response_len=a.response_len,
        rollout_max_concurrency=16,
        sglang_max_total_tokens=16 * (a.response_len + 1024),
        max_tokens_per_gpu=8192,
        lr=a.lr,
        check_lora_weight_equal=a.control != "skip_sync",
        skip_saving=True,
        distributed_timeout_minutes=60,
        extra_args=recipe_args(a),
        extra_env_vars=" ".join(
            f"{k}={v}"
            for k, v in {
                **env,
                "PYTHONPATH": pythonpath,
                "MILES_TEST_R3_THRESHOLD": "0.1",
                "NCCL_RAS_ENABLE": "0",
                "MODEL_ARGS_NUM_LAYERS": str(a.layers),
            }.items()
        ),
    )
    launch = {
        "model_name": name,
        "fixture": str(a.fixture),
        "layers": a.layers,
        "arm": a.arm,
        "control": a.control,
        "control_sync": a.control_sync,
        "loss": a.loss,
        "arith": a.arith or "default",
        "num_rollout": a.num_rollout,
        "hardware": args.hardware,
        "lora_base_cpu_backup": args.lora_base_cpu_backup,
        "nodes": a.nodes,
        "gpus_per_node": a.gpus_per_node,
        "trainer": {
            "tp": args.tensor_parallel_size,
            "ep": args.expert_parallel_size,
            "pp": 1,
            "cp": 1,
        },
        "rollout": {"tp": args.rollout_tp_size, "ep": args.rollout_ep_size},
        "env": env,
        "recipe_args": recipe_args(a),
        "dropped_from_recipe": [
            "--use-rollout-logprobs",
            "--ci-test",
            "--ci-disable-logprobs-checker",
            "--ci-disable-weight-update-checker",
        ],
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "launch.json").write_text(json.dumps(launch, indent=2) + "\n")
    print(json.dumps(launch, indent=2), flush=True)
    if a.dry_run:
        return 0
    rk._train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
