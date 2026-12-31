# SPDX-License-Identifier: Apache-2.0
"""Optional Qwen4 MTP experiment. Run each arm in a fresh process on the same GPUs.

python -m benchmarks.e2e.qwen4_mtp run MODEL prompts.json off.json
python -m benchmarks.e2e.qwen4_mtp run MODEL prompts.json on.json --mtp
python -m benchmarks.e2e.qwen4_mtp compare off.json on.json

prompts.json is a list of nonempty lists of token IDs. This command measures
greedy text decoding, independently of strict rollout and release checks.
"""

import argparse
import json
import math
import os
import struct
import time
from pathlib import Path
from statistics import median


def engine_options(*, mtp, tp, memory, offload, max_len, gpu_ple=False, cuda_graphs=False):
    options = dict(
        dtype="bfloat16",
        kv_cache_dtype="nvfp4",
        language_model_only=True,
        skip_tokenizer_init=True,
        enforce_eager=not cuda_graphs,
        enable_prefix_caching=False,
        tensor_parallel_size=tp,
        max_model_len=max_len,
        gpu_memory_utilization=memory,
        cpu_offload_gb=offload,
        seed=923,
        logprobs_mode="raw_logprobs",
        disable_log_stats=False,
    )
    if gpu_ple:
        options["engram_config"] = {"cpu_offload": False, "disk_offload": False}
    elif offload:
        options.update(engram_config={"disk_offload": True}, cpu_offload_params=["experts"])
    if mtp:
        options.update(
            speculative_config={"method": "mtp", "num_speculative_tokens": 3},
            per_request_spec_decode_metrics="summary",
        )
    return options


def completion(request, length, mtp):
    (output,) = request.outputs
    ids = list(output.token_ids)
    if not request.finished or len(ids) != length or not output.logprobs:
        raise ValueError("incomplete fixed-length generation")
    logp = [row[token].logprob for token, row in zip(ids, output.logprobs, strict=True)]
    if not all(map(math.isfinite, logp)):
        raise ValueError("non-finite sampled logprob")
    row = {"ids": ids, "logp": logp}
    if mtp:
        metrics = output.spec_decode_metrics
        if metrics is None or metrics.num_spec_tokens != 3 or not metrics.num_draft_tokens:
            raise RuntimeError("missing three-token MTP verification metrics")
        row["drafted"] = metrics.num_draft_tokens
        # RequestSpecDecodeMetrics.histogram[j] counts verification steps
        # accepting j drafts. The target's bonus token is outside the histogram.
        row["accepted"] = sum(i * n for i, n in enumerate(metrics.histogram))
    return row


def run(args):
    import torch
    import vllm

    if os.getenv("RL_KERNEL_QWEN4_ROLLOUT", "0") not in ("", "0"):
        raise ValueError("run the optional profile outside the Qwen4 rollout plugin")
    prompts = json.loads(args.prompts.read_text())
    if (
        not isinstance(prompts, list)
        or not prompts
        or any(
            not isinstance(ids, list)
            or not ids
            or any(type(t) is not int or not 0 <= t < 248320 for t in ids)
            for ids in prompts
        )
    ):
        raise ValueError("expected lists of Qwen4 token IDs")
    if args.tokens < 4 or args.repeat < 1 or args.warmup < 1:
        raise ValueError("need >=4 generated tokens, warmup and timed repetitions")
    options = engine_options(
        mtp=args.mtp,
        tp=args.tp,
        memory=args.memory,
        offload=args.offload,
        gpu_ple=args.gpu_ple,
        cuda_graphs=args.cuda_graphs,
        max_len=max(512, max(map(len, prompts)) + args.tokens + 3),
    )
    options["max_num_seqs"] = len(prompts)
    model = str(args.model.resolve(strict=True))
    engine = vllm.LLM(model=model, **options)
    params = vllm.SamplingParams(
        temperature=0, max_tokens=args.tokens, ignore_eos=True, logprobs=0, detokenize=False
    )
    inputs = [{"prompt_token_ids": ids} for ids in prompts]
    samples = []
    for i in range(args.warmup + args.repeat):
        start = time.perf_counter()
        outputs = engine.generate(inputs, params, use_tqdm=False)
        elapsed = time.perf_counter() - start
        if i >= args.warmup:
            samples.append(
                dict(
                    seconds=elapsed, outputs=[completion(o, args.tokens, args.mtp) for o in outputs]
                )
            )
    return dict(
        model=model,
        options=options,
        prompts=prompts,
        tokens=args.tokens,
        warmup=args.warmup,
        torch=torch.__version__,
        vllm=vllm.__version__,
        gpus=[str(torch.cuda.get_device_properties(i).uuid) for i in range(args.tp)],
        samples=samples,
    )


def compare(off, on):
    a, b = dict(off), dict(on)
    left, right = a.pop("samples"), b.pop("samples")
    expected = dict(
        a["options"],
        speculative_config={"method": "mtp", "num_speculative_tokens": 3},
        per_request_spec_decode_metrics="summary",
    )
    if "speculative_config" in a["options"] or b != dict(a, options=expected):
        raise ValueError("expected matched target-only and three-token MTP runs")
    if not left or len(left) != len(right):
        raise ValueError("expected paired, non-empty runs")
    for sample in left + right:
        if not math.isfinite(sample["seconds"]) or sample["seconds"] <= 0:
            raise ValueError("invalid generation time")
        if len(sample["outputs"]) != len(a["prompts"]):
            raise ValueError("missing request output")
        for result in sample["outputs"]:
            if (
                len(result["ids"]) != a["tokens"]
                or len(result["logp"]) != a["tokens"]
                or not all(map(math.isfinite, result["logp"]))
            ):
                raise ValueError("incomplete or non-finite scores")
    compared = mismatch = divergent = drafted = accepted = 0
    for x, y in zip(left, right, strict=True):
        for base, spec in zip(x["outputs"], y["outputs"], strict=True):
            if not spec["drafted"] or not 0 <= spec["accepted"] <= spec["drafted"]:
                raise ValueError("invalid MTP counters")
            drafted += spec["drafted"]
            accepted += spec["accepted"]
            for t, u, p, q in zip(
                base["ids"], spec["ids"], base["logp"], spec["logp"], strict=True
            ):
                if t != u:
                    divergent += 1
                    break  # Later tokens have different conditioning histories.
                compared += 1
                mismatch += struct.pack("!f", p) != struct.pack("!f", q)

    def summarize(samples):
        times = [s["seconds"] for s in samples]
        tokens = sum(len(o["ids"]) for s in samples for o in s["outputs"])
        return dict(
            output_tokens_per_s=tokens / math.fsum(times), median_batch_ms=median(times) * 1000
        )

    baseline, mtp = summarize(left), summarize(right)
    return dict(
        target=baseline,
        mtp=mtp,
        speedup=mtp["output_tokens_per_s"] / baseline["output_tokens_per_s"],
        drafted=drafted,
        accepted=accepted,
        acceptance=accepted / drafted,
        divergent_sequences=divergent,
        common_prefix_tokens=compared,
        fp32_logprob_mismatches=mismatch,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    bench = sub.add_parser("run")
    for name in ("model", "prompts", "output"):
        bench.add_argument(name, type=Path)
    bench.add_argument("--mtp", action="store_true")
    bench.add_argument("--tp", type=int, default=1)
    bench.add_argument("--memory", type=float, default=0.9)
    placement = bench.add_mutually_exclusive_group()
    placement.add_argument("--gpu-ple", action="store_true", help="keep PLE and experts on GPU")
    bench.add_argument("--cuda-graphs", action="store_true", help="allow vLLM graph capture")
    placement.add_argument(
        "--offload", type=float, default=0, help="expert CPU offload GiB plus disk PLE"
    )
    bench.add_argument("--tokens", type=int, default=64)
    bench.add_argument("--warmup", type=int, default=1)
    bench.add_argument("--repeat", type=int, default=3)
    pair = sub.add_parser("compare")
    pair.add_argument("off", type=Path)
    pair.add_argument("on", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        args.output.write_text(json.dumps(run(args), allow_nan=False))
    else:
        report = compare(json.loads(args.off.read_text()), json.loads(args.on.read_text()))
        print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
