#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""GSM8K train-rollout drift and end-to-end time of the Qwen3-Next ablation rows.

Run it from a passed certified l2 run's source clone, after the chain:

    python benchmarks/models/qwen3_next/qwen3_next_ablation_bench.py --run <l2 run dir> \\
        --out <dir> --questions <gsm8k-test-questions.jsonl> --rows A0,A1,A2

Rows are ``A0`` (the certified strict profile, ``VLLM_BATCH_INVARIANT=1``) and the rows of
``rl_engine/models/qwen3_next/qwen3_next_ablation.py`` (qualification mode, BI=0, one strict
component replaced by each engine's own provider). Every row x step runs in its own process
on the same four GPUs.

Steps:
- ``sample`` (once, A0): the certified strict engine samples one response per question for
  the first 64 GSM8K test questions in the model's chat template (temperature 1, seed 1234,
  stop at EOS, at most the strict engine's 1040-token sequence budget). The tokens are
  frozen in ``gsm8k-tokens.json``; every row scores these same tokens, so the rows compare.
- ``gsm8k-rollout``: the row's rollout engine (vLLM scheduler, continuous batching) is
  forced through the frozen responses; each token's logprob is taken from the logits of the
  decode step that produced it (``qwen3_next_forced_logprobs``).
- ``gsm8k-replay``: the row's VIME actor scores the same prompt + response sequences
  (stock-gap's packed replay, strict TP4 layout).
- ``time-rollout``: the speed test's ``long`` rollout (512-token prompts, 512 tokens
  generated greedily) at batch 1 and 64.
- ``time-replay``: the speed test's replay shapes, certified and long workloads.
- ``time-train``: one timed ``train_one_step`` of the speed test's long training shape after
  a warm-up step.

``report.json`` holds per row: rollout vs replay (``pair_metrics``), each side against A0's
same side, and the timings.
"""

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools/validation/models/qwen3_next"))

from benchmarks.models.qwen3_next import qwen3_next_e2e_bench as bench  # noqa: E402
from benchmarks.models.qwen3_next import qwen3_next_stock_gap as gap  # noqa: E402
from benchmarks.models.qwen3_next.ablation_bench_cases import (  # noqa: E402
    GSM8K_GROUP,
    MAX_SEQUENCE,
    REFERENCE_ROW,
    ROLLOUT_SHAPES,
    STEPS,
    analyze,
    parse_rows,
    row_environment,
    row_identity,
    sampling_budget,
)
from benchmarks.models.qwen3_next.e2e_bench_cases import STRICT_ARM  # noqa: E402
from benchmarks.models.qwen3_next.stock_gap_cases import SAMPLING, STOP_TOKEN_IDS  # noqa: E402

MICRO_BATCH = 16
REPLAY_WORKLOADS = ("certified", "long")


# --------------------------------------------------------------------------- rollout


def rollout_arguments(identity, row, *, max_model_len, kv_cache_bytes, forced=False):
    """The row's rollout engine: the strict engine arguments with vLLM's own scheduler."""
    from rl_engine.integrations.engines.rollout.vllm.qwen3_next_native_rollout import (
        engine_arguments,
    )
    from rl_engine.integrations.engines.rollout.vllm.qwen3_next_vllm_model import (
        register_shared_model,
    )
    from rl_engine.integrations.orchestrators.vime.experiments.qwen3_next.profile import (
        activate_for_identity,
    )

    mode = activate_for_identity(identity)
    if mode != ("certified" if row == REFERENCE_ROW else "qualification"):
        raise RuntimeError(f"Row {row} activated the {mode} provider profile")
    arguments = engine_arguments(identity, register_shared_model())
    for name in ("scheduler_cls", "long_prefill_token_threshold", "logits_processors"):
        arguments.pop(name)
    arguments.update(max_model_len=max_model_len, kv_cache_memory_bytes=kv_cache_bytes)
    if forced:
        arguments["logits_processors"] = [
            "rl_engine.integrations.engines.rollout.vllm.qwen3_next_forced_logprobs"
            ":ForceResponseTokens"
        ]
    return arguments


def sample_worker(manifest, identity, row, prompts):
    from vllm import LLM, SamplingParams

    if row != REFERENCE_ROW:
        raise ValueError("The frozen GSM8K responses are sampled by the certified A0 engine")
    arguments = rollout_arguments(identity, row, max_model_len=MAX_SEQUENCE, kv_cache_bytes=4 << 30)
    engine = LLM(**arguments)
    try:
        params = [
            SamplingParams(
                **SAMPLING,
                max_tokens=sampling_budget(len(prompt)),
                stop_token_ids=list(STOP_TOKEN_IDS),
                detokenize=False,
            )
            for prompt in prompts
        ]
        start = time.perf_counter()
        output = engine.generate(
            [{"prompt_token_ids": prompt} for prompt in prompts], params, use_tqdm=False
        )
        seconds = time.perf_counter() - start
    finally:
        engine.llm_engine.engine_core.shutdown()
    responses = [list(item.outputs[0].token_ids) for item in output]
    if any(not row_tokens for row_tokens in responses):
        raise RuntimeError("A sampled response is empty")
    return {
        "engine_arguments": bench._public_arguments(arguments),
        "seconds": seconds,
        "prompts": prompts,
        "responses": responses,
        "finish_reasons": [item.outputs[0].finish_reason for item in output],
    }


def forced_rollout_worker(manifest, identity, row, tokens):
    from vllm import LLM, SamplingParams

    prompts, responses = tokens["prompts"], tokens["responses"]
    arguments = rollout_arguments(
        identity, row, max_model_len=MAX_SEQUENCE, kv_cache_bytes=4 << 30, forced=True
    )
    engine = LLM(**arguments)
    try:
        spec = {
            "prompt_lengths": {str(i): len(p) for i, p in enumerate(prompts)},
            "responses": {str(i): r for i, r in enumerate(responses)},
        }
        if len(engine.collective_rpc("configure_forced_trace", args=(spec,))) != 4:
            raise RuntimeError("Every TP worker must install the forced-logprob trace")
        params = [
            SamplingParams(
                temperature=0,
                max_tokens=len(response),
                ignore_eos=True,
                detokenize=False,
                extra_args={"forced_response": {"sample": i, "tokens": response}},
            )
            for i, response in enumerate(responses)
        ]
        start = time.perf_counter()
        output = engine.generate(
            [{"prompt_token_ids": prompt} for prompt in prompts], params, use_tqdm=False
        )
        seconds = time.perf_counter() - start
        if [list(item.outputs[0].token_ids) for item in output] != responses:
            raise RuntimeError("The engine did not reproduce the forced responses")
        records = engine.collective_rpc("collect_forced_trace")
    finally:
        engine.llm_engine.engine_core.shutdown()
    values = records[0]["values"]
    if any(record["values"] != values for record in records[1:]):
        raise RuntimeError("TP ranks recorded different rollout logprobs")
    return {
        "engine_arguments": bench._public_arguments(arguments),
        "seconds": seconds,
        "logprobs": [values[str(i)] for i in range(len(responses))],
    }


def timing_rollout_worker(manifest, identity, row, repeats):
    arguments = rollout_arguments(identity, row, max_model_len=2048, kv_cache_bytes=8 << 30)
    return bench.rollout_worker(
        manifest, identity, STRICT_ARM, "long", repeats, arguments=arguments, shapes=ROLLOUT_SHAPES
    )


# --------------------------------------------------------------------------- VIME actor


def _activate_replay(row):
    from rl_engine.models.qwen3_next import qwen3_next_ablation as ablation

    if row == REFERENCE_ROW:
        return
    ablation.activate(row, engine="vime")
    if ablation.active("logprob"):
        # VIME's own logprob, on the FP32 logits its model wrapper hands its loss.
        from vime.backends.megatron_utils import loss as vime_loss
        from vime.utils.ppo_utils import calculate_log_probs_and_entropy as native

        def on_fp32_logits(logits, tokens, tp_group, **kwargs):
            return native(logits.float(), tokens, tp_group, **kwargs)

        vime_loss.calculate_log_probs_and_entropy = on_fp32_logits


def _actor_rank(rank, step, manifest, row, payload, staging, workload="long"):
    import torch
    import torch.distributed as dist

    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="4")
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{staging}/rendezvous",
        rank=rank,
        world_size=4,
        timeout=timedelta(minutes=90),
        device_id=torch.device("cuda", rank),
    )
    try:
        _activate_replay(row)
        if step == "gsm8k-replay":
            results, owner, provider = gap.replay_groups(
                manifest, STRICT_ARM, "gsm8k", payload, MICRO_BATCH
            )
            if owner:
                Path(staging, f"rank-{rank}.json").write_text(
                    json.dumps({"provider": provider, "groups": results})
                )
        elif step == "time-replay":
            records = bench.replay_shapes(manifest, STRICT_ARM, workload, payload)
            if rank == 0:
                Path(staging, "rank-0.json").write_text(json.dumps(records))
        else:
            records = bench.train_shapes(manifest, STRICT_ARM, "long", payload)
            if rank == 0:
                Path(staging, "rank-0.json").write_text(json.dumps(records))
        dist.barrier()
    except BaseException:
        # Exit instead of tearing down a group whose peers may sit in a collective.
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(3)
    finally:
        dist.destroy_process_group()


def _staging(result_path, name):
    """A fresh rank directory per attempt: a preempted attempt leaves its own behind."""
    return result_path.with_name(f"{result_path.stem}-{name}-{os.getpid()}")


def actor_worker(step, manifest, row, payload, result_path):
    import torch.multiprocessing as mp

    if step == "time-replay":
        # Megatron's parallel state is process-global: one actor (one workload) per spawn.
        start, shapes = time.perf_counter(), {}
        for workload in REPLAY_WORKLOADS:
            staging = _staging(result_path, f"{workload}-ranks")
            staging.mkdir(parents=True, exist_ok=False)
            mp.spawn(
                _actor_rank,
                args=(step, manifest, row, payload, str(staging), workload),
                nprocs=4,
                join=True,
            )
            shapes[workload] = json.loads((staging / "rank-0.json").read_text())
        return {"wall_s": time.perf_counter() - start, "shapes": shapes}
    staging = _staging(result_path, "ranks")
    staging.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    mp.spawn(_actor_rank, args=(step, manifest, row, payload, str(staging)), nprocs=4, join=True)
    seconds = time.perf_counter() - start
    if step != "gsm8k-replay":
        return {"wall_s": seconds, "shapes": json.loads((staging / "rank-0.json").read_text())}
    records = [json.loads(path.read_text()) for path in sorted(staging.glob("rank-*.json"))]
    provider, merged = gap.merge_rank_scores(records, payload)
    return {"wall_s": seconds, "provider": provider, "logprobs": merged[GSM8K_GROUP]}


# --------------------------------------------------------------------------- workers


def worker_main(args):
    manifest, identity = bench.load_run(args.run)
    identity = row_identity(identity, args.row)
    record = {
        "row": args.row,
        "step": args.worker,
        "provider_build": bench.provider_build(manifest),
        "batch_invariant_env": os.environ.get("VLLM_BATCH_INVARIANT"),
    }
    tokens_path = args.out / "gsm8k-tokens.json"
    if args.worker == "sample":
        prompts = json.loads((args.out / "gsm8k-prompts.json").read_text())
        record.update(sample_worker(manifest, identity, args.row, prompts))
    elif args.worker == "gsm8k-rollout":
        tokens = json.loads(tokens_path.read_text())
        record.update(forced_rollout_worker(manifest, identity, args.row, tokens))
    elif args.worker == "gsm8k-replay":
        tokens = json.loads(tokens_path.read_text())
        payload = {
            "groups": {
                GSM8K_GROUP: {"prompts": tokens["prompts"], "responses": tokens["responses"]}
            }
        }
        record.update(actor_worker(args.worker, manifest, args.row, payload, args.result))
    elif args.worker == "time-rollout":
        record.update(timing_rollout_worker(manifest, identity, args.row, args.repeats))
    else:
        record.update(actor_worker(args.worker, manifest, args.row, args.repeats, args.result))
    args.result.write_text(json.dumps(record, indent=2))
    return 0


def run_worker(manifest, base_env, out, row, step, args):
    result = out / "workers" / f"{row}-{step}.json"
    log = out / "logs" / f"{row}-{step}.log"
    if result.is_file():
        return json.loads(result.read_text())
    if not bench.wait_gpus_idle():
        raise RuntimeError("GPUs are busy before a worker")
    command = [
        manifest["python"],
        str(Path(manifest["source"]) / "benchmarks/models/qwen3_next/qwen3_next_ablation_bench.py"),
        "--worker",
        step,
        "--row",
        row,
        "--run",
        str(Path(args.run).resolve()),
        "--out",
        str(out),
        "--result",
        str(result),
        "--repeats",
        str(args.repeats),
    ]
    with log.open("w") as handle:
        try:
            code = subprocess.run(
                command,
                cwd=manifest["source"],
                env=row_environment(base_env, row),
                stdout=handle,
                stderr=subprocess.STDOUT,
                timeout=args.timeout,
            ).returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
    if code or not result.is_file():
        return {"row": row, "step": step, "error": f"exit {code}; see logs/{log.name}"}
    return json.loads(result.read_text())


def orchestrate(args):
    from qwen3_next_run import stage_environment

    out = args.out.resolve()
    for directory in ("workers", "logs"):
        (out / directory).mkdir(parents=True, exist_ok=True)
    manifest, _identity = bench.load_run(args.run)
    base_env = stage_environment(manifest, out, "ablation-bench")
    prompts_path = out / "gsm8k-prompts.json"
    if not prompts_path.is_file():
        inputs = gap.build_inputs(manifest, "gsm8k", args.questions)
        prompts_path.write_text(json.dumps(inputs[GSM8K_GROUP]))
    tokens_path = out / "gsm8k-tokens.json"
    if "sample" in args.steps and not tokens_path.is_file():
        sampled = run_worker(manifest, base_env, out, REFERENCE_ROW, "sample", args)
        if "error" in sampled:
            raise SystemExit(f"Sampling the frozen GSM8K responses failed: {sampled['error']}")
        tokens_path.write_text(
            json.dumps({key: sampled[key] for key in ("prompts", "responses", "finish_reasons")})
        )
    records = {}
    for row in args.rows:
        for step in args.steps:
            if step == "sample":
                continue
            if step.startswith("gsm8k") and not tokens_path.is_file():
                raise SystemExit("Run the sample step first")
            started = time.time()
            records[f"{row}/{step}"] = run_worker(manifest, base_env, out, row, step, args)
            print(f"{row} {step}: {time.time() - started:.0f} s", flush=True)
    tokens = json.loads(tokens_path.read_text()) if tokens_path.is_file() else None
    report = {
        "schema_version": 1,
        "source_commit": manifest["source_commit"],
        "rows": args.rows,
        "steps": args.steps,
        "repeats": args.repeats,
        "versions": json.loads(
            subprocess.run(
                [manifest["python"], str(Path(bench.__file__)), "--versions"],
                cwd=manifest["source"],
                env=base_env,
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        ),
        **analyze(records, tokens),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--questions", type=Path)
    parser.add_argument("--rows", type=parse_rows, default=None)
    parser.add_argument("--steps", type=lambda v: v.split(","), default=list(STEPS))
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=3 * 3600)
    parser.add_argument("--worker", choices=STEPS)
    parser.add_argument("--row")
    parser.add_argument("--result", type=Path)
    args = parser.parse_args(argv)
    if args.worker:
        if args.row is None or args.result is None:
            parser.error("--worker needs --row and --result")
        parse_rows(args.row)
        return args
    if args.rows is None:
        parser.error("--rows is required")
    unknown = [step for step in args.steps if step not in STEPS]
    if unknown:
        parser.error(f"Unknown steps {unknown}")
    if args.questions is None and not (args.out / "gsm8k-prompts.json").is_file():
        parser.error("--questions is required for the GSM8K steps")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.worker:
        return worker_main(args)
    return orchestrate(args)


if __name__ == "__main__":
    raise SystemExit(main())
