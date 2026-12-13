#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Train-rollout logprob gap of the stock Qwen3-Next path, with the strict path as reference.

Run it after a passing certified chain at the same commit, on the same four GPUs:

    python tools/validation/models/qwen3_next/qwen3_next_run.py --stage all --until l2 ...
    python benchmarks/models/qwen3_next/qwen3_next_stock_gap.py --run <l2 run dir> \
        --out <dir> --questions <gsm8k-test-questions.jsonl>

Steps per workload (each in its own process, on the same four GPUs):
1. ``rollout-primary``: stock vLLM (CUDA graphs, the speed test's ``native_graph`` engine at
   TP4) samples the responses at temperature 1 and returns each sampled token's raw
   logprob (``vllm_decode``). The same engine then reads every prompt + response as a
   prompt and returns the response tokens' prompt logprobs (``vllm_prefill``).
2. ``rollout-repeat``: a second stock rollout of the same prompts and seed; run-to-run
   agreement of the tokens and of the logprobs over the common prefix.
3. ``replay-native``: stock VIME at its recipe layout (TP2 + sequence parallel / EP4 /
   ETP1 / DP2) scores the primary rollout's tokens with VIME's own logprob (``vime_stock``).
4. ``replay-strict``: the strict VIME path (TP4, certified profile and RL-Kernel logprob
   provider) scores the same tokens (``vime_strict``). The l2 stage of this commit shows
   the strict rollout and the strict replay agree bit for bit, so ``vime_strict`` stands for
   both strict sides.

Workloads: ``synthetic`` (the speed test's long prompts, 512 sampled tokens, batches 1 / 16
/ 64) and ``gsm8k`` (the first 64 GSM8K test questions in the model's chat template, up to
1024 tokens, stopping at EOS). Weights are the pinned base checkpoint.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import traceback
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools/validation/models/qwen3_next"))

from benchmarks.models.qwen3_next import qwen3_next_e2e_bench as bench  # noqa: E402
from benchmarks.models.qwen3_next.e2e_bench_cases import (  # noqa: E402
    STOCK_VIME_LAYOUT,
    STRICT_ARM,
    actor_layout,
    arm_environment,
    packed_lengths,
)
from benchmarks.models.qwen3_next.stock_gap_cases import (  # noqa: E402
    GAP_WORKLOADS,
    PAIRS,
    SAMPLING,
    SOURCES,
    STOP_TOKEN_IDS,
    chat_prompt_ids,
    gsm8k_questions,
    micro_batches,
    packed_positions,
    pair_metrics,
    prompt_logprobs_of_response,
    repeat_metrics,
    sampled_logprobs,
    synthetic_prompts,
)

GSM8K_COUNT = 64
# step -> (worker kind, arm whose environment it runs in)
STEPS = {
    "rollout-primary": ("rollout", "native_graph"),
    "rollout-repeat": ("rollout", "native_graph"),
    "replay-native": ("replay", "native"),
    "replay-strict": ("replay", STRICT_ARM),
}


def build_inputs(manifest, workload, questions):
    """Prompt token IDs per group of ``workload``."""
    spec = GAP_WORKLOADS[workload]
    if workload == "synthetic":
        return {
            group: synthetic_prompts(count, spec["prompt_length"])
            for group, count in spec["groups"]
        }
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(manifest["checkpoint"])
    texts = gsm8k_questions(Path(questions).read_text().splitlines(), GSM8K_COUNT)
    ((group, count),) = spec["groups"]
    rows = [chat_prompt_ids(tokenizer, text) for text in texts[:count]]
    if max(len(row) for row in rows) + spec["max_tokens"] + 1 > spec["max_model_len"]:
        raise ValueError("A GSM8K prompt does not fit the engine length with its response")
    return {group: rows}


# --------------------------------------------------------------------------- rollout


def engine_arguments(manifest, workload):
    """The speed test's stock CUDA-graph engine, sized for this workload."""
    spec = GAP_WORKLOADS[workload]
    checkpoint = manifest["checkpoint"]
    return dict(
        model=checkpoint,
        tokenizer=checkpoint,
        skip_tokenizer_init=True,
        trust_remote_code=False,
        tensor_parallel_size=4,
        pipeline_parallel_size=1,
        enable_expert_parallel=manifest["topology"]["ep"] == 4,
        distributed_executor_backend="mp",
        dtype="bfloat16",
        seed=1234,
        enforce_eager=False,
        enable_prefix_caching=False,
        max_model_len=spec["max_model_len"],
        max_num_seqs=64,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.85,
        kv_cache_memory_bytes=spec["kv_cache_bytes"],
        generation_config="vllm",
    )


def rollout_worker(manifest, workload, inputs, score_prefill):
    from vllm import LLM, SamplingParams

    spec = GAP_WORKLOADS[workload]
    arguments = engine_arguments(manifest, workload)
    engine = LLM(**arguments)
    sample = SamplingParams(
        **SAMPLING,
        max_tokens=spec["max_tokens"],
        ignore_eos=spec["ignore_eos"],
        stop_token_ids=[] if spec["ignore_eos"] else list(STOP_TOKEN_IDS),
        logprobs=0,
        detokenize=False,
    )
    prefill = SamplingParams(temperature=1.0, max_tokens=1, prompt_logprobs=0, detokenize=False)
    groups = {}
    try:
        engine.generate(
            [{"prompt_token_ids": inputs[next(iter(inputs))][0]}], sample, use_tqdm=False
        )
        for group, rows in inputs.items():
            output = engine.generate(
                [{"prompt_token_ids": row} for row in rows], sample, use_tqdm=False
            )
            responses = [list(item.outputs[0].token_ids) for item in output]
            record = {
                "responses": responses,
                "finish_reasons": [item.outputs[0].finish_reason for item in output],
                "vllm_decode": [
                    sampled_logprobs(tokens, item.outputs[0].logprobs)
                    for tokens, item in zip(responses, output, strict=True)
                ],
            }
            if any(not tokens for tokens in responses):
                raise RuntimeError("A response has no tokens to compare")
            if score_prefill:
                scored = engine.generate(
                    [{"prompt_token_ids": row + tokens} for row, tokens in zip(rows, responses)],
                    prefill,
                    use_tqdm=False,
                )
                record["vllm_prefill"] = [
                    prompt_logprobs_of_response(len(row), tokens, item.prompt_logprobs)
                    for row, tokens, item in zip(rows, responses, scored, strict=True)
                ]
            groups[group] = record
        # raw_logprobs (vLLM's default) is the model's distribution before sampling settings.
        mode = engine.llm_engine.model_config.logprobs_mode
    finally:
        engine.llm_engine.engine_core.shutdown()
    return {
        "engine_arguments": bench._public_arguments(arguments),
        "logprobs_mode": mode,
        "groups": groups,
    }


# --------------------------------------------------------------------------- replay


def replay_groups(manifest, arm, workload, data, micro_batch):
    import torch
    from megatron.core import mpu
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.utils import get_model_config
    from vime.backends.megatron_utils import loss as vime_loss

    from rl_engine.integrations.orchestrators.vime.providers.qwen3_next_vime_runtime import (
        create_actor,
    )

    spec = GAP_WORKLOADS[workload]
    layout = actor_layout(manifest["topology"]["ep"], arm)
    _, model, _, _ = create_actor(
        manifest["checkpoint"],
        training=False,
        ep=layout["ep"],
        providers=arm == STRICT_ARM,
        seq_length=spec["max_model_len"],
        tp=layout["tp"],
    )
    dp_rank, dp_size = mpu.get_data_parallel_rank(), mpu.get_data_parallel_world_size()
    if dp_size != layout["dp"]:
        raise RuntimeError(f"Expected data parallel {layout['dp']}, Megatron built {dp_size}")
    if get_model_config(model[0]).sequence_parallel != layout["sp"]:
        raise RuntimeError(f"Expected sequence parallel {layout['sp']}")
    model[0].eval()
    raw = model[0]
    while hasattr(raw, "module"):
        raw = raw.module
    group = mpu.get_tensor_model_parallel_group()
    multiple = layout["tp"] if layout["sp"] else 1
    captured = []
    raw.output_layer.register_forward_hook(
        lambda _module, _inputs, output: captured.append(
            output[0] if isinstance(output, tuple) else output
        )
    )
    # Looked up at call time: the RL-Kernel provider when installed, else VIME's own.
    provider = vime_loss.calculate_log_probs_and_entropy
    results = {}
    for name, item in data["groups"].items():
        rows = [prompt + response for prompt, response in zip(item["prompts"], item["responses"])]
        scored = results.setdefault(name, {})
        for forward in micro_batches(list(range(len(rows))), micro_batch, dp_size):
            mine = forward[dp_rank]
            indices = mine if mine is not None else next(part for part in forward if part)[:1]
            batch = [rows[i] for i in indices]
            lengths = packed_lengths([len(row) for row in batch], multiple)
            flat = [token for row in batch for token in row]
            flat += [0] * (sum(lengths) - len(flat))
            cu = torch.tensor(
                [0, *torch.tensor(lengths).cumsum(0).tolist()], device="cuda", dtype=torch.int32
            )
            packed = PackedSeqParams(
                cu_seqlens_q=cu,
                cu_seqlens_kv=cu,
                max_seqlen_q=max(lengths),
                max_seqlen_kv=max(lengths),
                qkv_format="thd",
            )
            positions, spans = packed_positions(
                [len(item["prompts"][i]) for i in indices], [len(row) for row in batch]
            )
            targets = torch.tensor(
                [token for i in indices for token in item["responses"][i]], device="cuda"
            )
            captured.clear()
            with torch.no_grad():
                model[0](
                    input_ids=torch.tensor(flat, device="cuda").reshape(1, -1),
                    position_ids=None,
                    attention_mask=None,
                    labels=None,
                    packed_seq_params=packed,
                )
                if len(captured) != 1:
                    raise RuntimeError("Expected exactly one LM-head output per forward")
                logits = captured[0].reshape(-1, captured[0].shape[-1])[
                    torch.tensor(positions, device="cuda")
                ]
                selected, _entropy = provider(logits, targets, group, with_entropy=True)
            values = selected.reshape(-1).float().cpu().tolist()
            if mine is not None:
                for index, (begin, end) in zip(indices, spans, strict=True):
                    scored[str(index)] = values[begin:end]
    owner = mpu.get_tensor_model_parallel_rank() == 0
    return results, owner, f"{provider.__module__}.{provider.__qualname__}"


def _replay_rank(rank, manifest, arm, workload, tokens_path, micro_batch, staging):
    import torch
    import torch.distributed as dist

    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="4")
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{staging}/rendezvous",
        rank=rank,
        world_size=4,
        timeout=timedelta(minutes=60),
        device_id=torch.device("cuda", rank),
    )
    try:
        data = json.loads(Path(tokens_path).read_text())
        results, owner, provider = replay_groups(manifest, arm, workload, data, micro_batch)
        if owner:
            Path(staging, f"rank-{rank}.json").write_text(
                json.dumps({"provider": provider, "groups": results})
            )
        dist.barrier()
    except BaseException:
        # Exit instead of tearing down a group whose peers may sit in a collective.
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(3)
    finally:
        dist.destroy_process_group()


def merge_rank_scores(rank_records, data):
    """One logprob list per sequence from the data-parallel owners' files, each exactly once."""
    providers = {record["provider"] for record in rank_records}
    if len(providers) != 1:
        raise RuntimeError(f"Ranks used different logprob providers: {sorted(providers)}")
    merged = {}
    for name, item in data["groups"].items():
        found = {}
        for record in rank_records:
            for index, values in record["groups"].get(name, {}).items():
                if index in found and found[index] != values:
                    raise RuntimeError(f"Two ranks scored sequence {index} of {name} differently")
                found[index] = values
        count = len(item["responses"])
        if sorted(found, key=int) != [str(i) for i in range(count)]:
            raise RuntimeError(f"Group {name}: scored {len(found)} of {count} sequences")
        for i in range(count):
            if len(found[str(i)]) != len(item["responses"][i]):
                raise RuntimeError(f"Group {name}, sequence {i}: wrong number of logprobs")
        merged[name] = [found[str(i)] for i in range(count)]
    return providers.pop(), merged


def replay_worker(manifest, arm, workload, tokens_path, micro_batch, result_path):
    import torch.multiprocessing as mp

    staging = result_path.with_name(result_path.stem + "-ranks")
    staging.mkdir(parents=True, exist_ok=False)
    mp.spawn(
        _replay_rank,
        args=(manifest, arm, workload, str(tokens_path), micro_batch, str(staging)),
        nprocs=4,
        join=True,
    )
    records = [json.loads(path.read_text()) for path in sorted(staging.glob("rank-*.json"))]
    data = json.loads(Path(tokens_path).read_text())
    provider, scores = merge_rank_scores(records, data)
    return {
        "layout": actor_layout(manifest["topology"]["ep"], arm),
        "provider": provider,
        "micro_batch": micro_batch,
        "groups": scores,
    }


# --------------------------------------------------------------------------- orchestration


def worker_main(args):
    manifest, _identity = bench.load_run(args.run)
    kind, arm = STEPS[args.step]
    record = {"step": args.step, "workload": args.workload}
    if arm == STRICT_ARM:
        record["provider_build"] = bench.provider_build(manifest)
    if kind == "rollout":
        inputs = json.loads(args.inputs.read_text())
        record.update(
            rollout_worker(manifest, args.workload, inputs, args.step == "rollout-primary")
        )
    else:
        record.update(
            replay_worker(manifest, arm, args.workload, args.inputs, args.micro_batch, args.result)
        )
    args.result.write_text(json.dumps(record))
    return 0


# Set on the stock rollout engine only (see ``step_environment``) and recorded in the report.
ROLLOUT_COMPILE_SETTINGS = {
    "VLLM_USE_AOT_COMPILE": "0",
    "TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER": "0",
}


def step_environment(base_env, cache_root, step, workload):
    """The arm's environment with a fresh vLLM compile cache for this step.

    When one TP rank fails to load its cached graph it recompiles and waits in a collective
    that the ranks which loaded theirs never enter, and the engine hangs. Two things cause
    that: vLLM's default cache (``~/.cache/vllm``) is shared by every job, and on a shared
    filesystem one rank may not yet see a file that another rank on the node is writing.
    Each step gets an empty cache under ``cache_root``, which should be on node-local disk
    (``--vllm-cache``).

    Fresh local caches still left one TP rank failing with "CUDA driver error: file not
    found" while it compiled: Inductor's static CUDA launcher loads each compiled Triton
    kernel from a file, which can vanish under it. The stock rollout engine therefore runs
    with that launcher off, so Triton loads kernels from memory, and with vLLM's AOT compile
    off. Both change how kernels are compiled and loaded, not which kernels run.
    """
    kind, arm = STEPS[step]
    env = arm_environment(base_env, arm)
    env["VLLM_CACHE_ROOT"] = str(Path(cache_root) / f"{step}-{workload}")
    if kind == "rollout":
        env.update(ROLLOUT_COMPILE_SETTINGS)
    return env


def run_step(manifest, base_env, script, out, step, workload, inputs, args):
    name = f"{step}-{workload}"
    if not bench.wait_gpus_idle():
        raise RuntimeError(f"{name}: GPUs still busy before the worker")
    result = out / "workers" / f"{name}.json"
    log = out / "logs" / f"{name}.log"
    command = [
        manifest["python"],
        str(script),
        "--step",
        step,
        "--workload",
        workload,
        "--inputs",
        str(inputs),
        "--micro-batch",
        str(args.micro_batch),
        "--run",
        str(Path(args.run).resolve()),
        "--result",
        str(result),
    ]
    with log.open("w") as handle:
        code = subprocess.run(
            command,
            cwd=manifest["source"],
            env=step_environment(
                base_env, args.vllm_cache or out / "cache" / "vllm", step, workload
            ),
            stdout=handle,
            stderr=subprocess.STDOUT,
            timeout=args.timeout,
        ).returncode
    if code or not result.is_file():
        raise RuntimeError(f"{name}: worker exited with {code}; see logs/{log.name}")
    if not bench.wait_gpus_idle():
        raise RuntimeError(f"{name}: GPUs still busy after the worker")
    return json.loads(result.read_text())


def analyze(primary, repeat, native, strict, inputs):
    """Per-group and pooled metrics of every pair, plus the rollout repeat."""
    groups = {}
    pooled = {source: [] for source in SOURCES}
    for name in inputs:
        sources = {
            "vllm_decode": primary["groups"][name]["vllm_decode"],
            "vllm_prefill": primary["groups"][name]["vllm_prefill"],
            "vime_stock": native["groups"][name],
            "vime_strict": strict["groups"][name],
        }
        for source, rows in sources.items():
            pooled[source].extend(rows)
        responses = primary["groups"][name]["responses"]
        reasons = primary["groups"][name]["finish_reasons"]
        groups[name] = {
            "response_tokens": [len(row) for row in responses],
            "finish_reasons": {reason: reasons.count(reason) for reason in sorted(set(reasons))},
            "pairs": {pair: pair_metrics(sources[a], sources[b]) for pair, a, b in PAIRS},
            "rollout_repeat": repeat_metrics(
                responses,
                sources["vllm_decode"],
                repeat["groups"][name]["responses"],
                repeat["groups"][name]["vllm_decode"],
            ),
        }
    return {
        "groups": groups,
        "all": {pair: pair_metrics(pooled[a], pooled[b]) for pair, a, b in PAIRS},
    }


def orchestrate(args):
    from qwen3_next_run import stage_environment

    out = args.out.resolve()
    if (out / "report.json").exists() or any((out / "workers").glob("*")):
        raise SystemExit(f"--out {out} already holds a stock-gap run")
    if "gsm8k" in args.workloads and args.questions is None:
        raise SystemExit("--questions is required for the gsm8k workload")
    manifest, identity = bench.load_run(args.run)
    for directory in ("workers", "logs", "inputs"):
        (out / directory).mkdir(parents=True, exist_ok=True)
    base_env = stage_environment(manifest, out, "stock-gap")
    script = Path(manifest["source"]) / "benchmarks/models/qwen3_next/qwen3_next_stock_gap.py"
    probe = subprocess.run(
        [manifest["python"], str(script.with_name("qwen3_next_e2e_bench.py")), "--versions"],
        cwd=manifest["source"],
        env=base_env,
        capture_output=True,
        text=True,
        check=True,
    )
    workloads, records = {}, {}
    for workload in args.workloads:
        prompts = build_inputs(manifest, workload, args.questions)
        prompt_path = out / "inputs" / f"{workload}-prompts.json"
        prompt_path.write_text(json.dumps(prompts))
        steps = {}
        for step in ("rollout-primary", "rollout-repeat"):
            steps[step] = run_step(
                manifest, base_env, script, out, step, workload, prompt_path, args
            )
            print(f"{step} {workload}: done", flush=True)
        tokens = {
            "groups": {
                name: {
                    "prompts": rows,
                    "responses": steps["rollout-primary"]["groups"][name]["responses"],
                }
                for name, rows in prompts.items()
            }
        }
        token_path = out / "inputs" / f"{workload}-tokens.json"
        token_path.write_text(json.dumps(tokens))
        for step in ("replay-native", "replay-strict"):
            steps[step] = run_step(
                manifest, base_env, script, out, step, workload, token_path, args
            )
            print(f"{step} {workload}: done", flush=True)
        workloads[workload] = analyze(
            steps["rollout-primary"],
            steps["rollout-repeat"],
            steps["replay-native"],
            steps["replay-strict"],
            prompts,
        )
        records[workload] = {
            "engine_arguments": steps["rollout-primary"]["engine_arguments"],
            "logprobs_mode": steps["rollout-primary"]["logprobs_mode"],
            "rollout_compile_environment": dict(ROLLOUT_COMPILE_SETTINGS),
            "replay": {
                step: {key: steps[step][key] for key in ("layout", "provider", "micro_batch")}
                for step in ("replay-native", "replay-strict")
            },
            "inputs_sha256": hashlib.sha256(token_path.read_bytes()).hexdigest(),
        }
    report = {
        "schema_version": 1,
        "scope": "qwen3_next_stock_gap",
        "rl_kernel_commit": manifest["source_commit"],
        "source_tree": manifest["source_tree"],
        "tracked_tree_dirty": False,
        "l2_run_id": manifest["run_id"],
        "identity_sha256": hashlib.sha256(
            json.dumps(identity, sort_keys=True).encode()
        ).hexdigest(),
        "topology": manifest["topology"],
        "versions": json.loads(probe.stdout),
        "settings": {
            "sampling": SAMPLING,
            "workloads": {name: GAP_WORKLOADS[name] for name in args.workloads},
            "questions_sha256": (
                hashlib.sha256(Path(args.questions).read_bytes()).hexdigest()
                if args.questions
                else None
            ),
            "pairs": [{"name": name, "a": a, "b": b} for name, a, b in PAIRS],
            "delta": "logprob(b) - logprob(a) per response token",
            "stock_vime_layout": STOCK_VIME_LAYOUT,
            "steps": records,
        },
        "workloads": workloads,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", type=Path, help="passed certified l2 stage run directory")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--questions", type=Path, help="GSM8K test questions as JSONL")
    parser.add_argument("--workloads", type=lambda v: v.split(","), default=list(GAP_WORKLOADS))
    parser.add_argument("--micro-batch", type=int, default=16)
    parser.add_argument("--timeout", type=int, default=3 * 3600)
    parser.add_argument(
        "--vllm-cache",
        type=Path,
        help="node-local directory for the per-step vLLM compile caches (default: OUT/cache/vllm)",
    )
    parser.add_argument("--step", choices=tuple(STEPS))
    parser.add_argument("--workload", choices=tuple(GAP_WORKLOADS))
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args(argv)
    if args.micro_batch < 1:
        parser.error("--micro-batch must be positive")
    if args.step:
        if None in (args.workload, args.inputs, args.result, args.run):
            parser.error("--step needs --workload, --inputs, --result and --run")
        return args
    if args.run is None or args.out is None:
        parser.error("--run and --out are required")
    unknown = [w for w in args.workloads if w not in GAP_WORKLOADS]
    if unknown:
        parser.error(f"unknown workloads: {unknown}")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.step:
        return worker_main(args)
    return orchestrate(args)


if __name__ == "__main__":
    raise SystemExit(main())
