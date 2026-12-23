# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""vLLM load, rollout, logprob return and disk weight reload on a tiny random checkpoint."""

import math
import sys


def run(llm, prompts, sampling):
    rows = []
    for output in llm.generate(prompts, sampling, use_tqdm=False):
        completion = output.outputs[0]
        ids = list(completion.token_ids)
        logprobs = [completion.logprobs[i][t].logprob for i, t in enumerate(ids)]
        mask = completion.sampling_mask
        rows.append((ids, logprobs, mask))
    return rows


def finite_logprobs(logprobs):
    return bool(logprobs) and all(math.isfinite(x) and x <= 0 for x in logprobs)


def mask_aligned(ids, mask):
    return (
        mask is not None
        and mask.logprobs is not None
        and len(mask.token_ids) == len(mask.logprobs) == len(ids)
        and all(len(a) == len(b) for a, b in zip(mask.token_ids, mask.logprobs))
        # the sampled token is always part of the support it was sampled from
        and all(token in row for token, row in zip(ids, mask.token_ids))
    )


def changed_logprobs(before, after):
    return [a[1] != b[1] for a, b in zip(before, after)]


def restored_bits(before, restored):
    return [a[:2] == b[:2] for a, b in zip(before, restored)]


def failures(before, after, restored):
    """Why the rollout check fails; empty when it passes."""
    found = []
    for label, rows in (("before", before), ("after", after), ("restored", restored)):
        if not rows or len(rows) != len(before):
            found.append(f"{label}: {len(rows)} completions")
        for i, (ids, logprobs, mask) in enumerate(rows):
            if not finite_logprobs(logprobs):
                found.append(f"{label} {i}: logprobs are not all finite and <= 0")
            if not mask_aligned(ids, mask):
                found.append(f"{label} {i}: sampling mask is not aligned")
    if not all(changed_logprobs(before, after)):
        found.append("reload_weights did not change every completion's logprobs")
    if not all(restored_bits(before, restored)):
        found.append("reload_weights did not restore every completion bit for bit")
    return found


def main():
    from vllm import LLM, SamplingParams

    first, second = sys.argv[1], sys.argv[2]
    llm = LLM(
        model=first,
        max_model_len=512,
        max_num_seqs=4,
        gpu_memory_utilization=0.2,
        enable_prefix_caching=False,
        logprobs_mode="processed_logprobs",
        return_sampling_mask=True,
        return_sampling_mask_logprobs=True,
        limit_mm_per_prompt={"image": 0, "video": 0},
        seed=0,
    )
    prompts = [
        {"prompt_token_ids": list(range(100, 120))},
        {"prompt_token_ids": list(range(200, 400))},
    ]
    sampling = SamplingParams(
        max_tokens=8, temperature=1.0, top_p=0.95, logprobs=1, ignore_eos=True, seed=0
    )
    before = run(llm, prompts, sampling)
    for i, (ids, logprobs, mask) in enumerate(before):
        print("SMOKE rollout", i, "tokens", len(ids), "finite", finite_logprobs(logprobs))
        print("SMOKE logprob", i, [round(x, 4) for x in logprobs[:4]])
        rows = None if mask is None else len(mask.token_ids)
        print("SMOKE sampling_mask", i, "rows", rows, "logprobs_aligned", mask_aligned(ids, mask))
    llm.collective_rpc(
        "reload_weights", kwargs={"weights_path": second, "is_checkpoint_format": True}
    )
    after = run(llm, prompts, sampling)
    print("SMOKE reload_weights changed_logprobs", changed_logprobs(before, after))
    llm.collective_rpc(
        "reload_weights", kwargs={"weights_path": first, "is_checkpoint_format": True}
    )
    restored = run(llm, prompts, sampling)
    print("SMOKE reload_weights restored_bits", restored_bits(before, restored))
    found = failures(before, after, restored)
    for failure in found:
        print("SMOKE FAIL", failure)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
