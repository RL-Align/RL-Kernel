# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""vLLM load, rollout, logprob return and disk weight reload on a tiny random checkpoint."""

import sys

from vllm import LLM, SamplingParams


def run(llm, prompts, sampling):
    rows = []
    for output in llm.generate(prompts, sampling, use_tqdm=False):
        completion = output.outputs[0]
        ids = list(completion.token_ids)
        logprobs = [completion.logprobs[i][t].logprob for i, t in enumerate(ids)]
        mask = completion.sampling_mask
        rows.append((ids, logprobs, mask))
    return rows


def main():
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
        print(
            "SMOKE rollout",
            i,
            "tokens",
            len(ids),
            "finite",
            all(x == x and x <= 0 for x in logprobs),
        )
        print("SMOKE logprob", i, [round(x, 4) for x in logprobs[:4]])
        rows = None if mask is None else len(mask.token_ids)
        aligned = (
            mask is not None
            and mask.logprobs is not None
            and all(len(a) == len(b) for a, b in zip(mask.token_ids, mask.logprobs))
        )
        print("SMOKE sampling_mask", i, "rows", rows, "logprobs_aligned", aligned)
    llm.collective_rpc(
        "reload_weights", kwargs={"weights_path": second, "is_checkpoint_format": True}
    )
    after = run(llm, prompts, sampling)
    changed = [a[1] != b[1] for a, b in zip(before, after)]
    print("SMOKE reload_weights changed_logprobs", changed)
    llm.collective_rpc(
        "reload_weights", kwargs={"weights_path": first, "is_checkpoint_format": True}
    )
    restored = run(llm, prompts, sampling)
    print("SMOKE reload_weights restored_bits", [a[:2] == b[:2] for a, b in zip(before, restored)])


if __name__ == "__main__":
    main()
