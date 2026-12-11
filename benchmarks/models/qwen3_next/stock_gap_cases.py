# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Inputs, packing and metrics of the stock train-rollout logprob gap (no GPU, no vLLM).

One rollout's sampled tokens are scored four ways: stock vLLM while decoding, stock vLLM
re-reading the whole sequence as a prompt (prefill), stock VIME at its recipe layout, and
the strict VIME path (TP4, certified), whose logprobs equal the strict rollout's bit for
bit (the l2 stage of the same commit). ``delta = logprob(b) - logprob(a)`` per response
token for a pair ``(a, b)``.
"""

import math

from benchmarks.models.qwen3_next.e2e_bench_cases import synthetic_row

# Qwen3-Next-80B-A3B-Instruct: <|im_end|> and <|endoftext|>.
STOP_TOKEN_IDS = (151645, 151643)
GSM8K_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "seed": 1234}

GAP_WORKLOADS = {
    # The speed test's long workload: 512 synthetic prompt tokens, 512 sampled tokens.
    "synthetic": {
        "max_model_len": 2048,
        "kv_cache_bytes": 8 << 30,
        "groups": [("p512-b1", 1), ("p512-b16", 16), ("p512-b64", 64)],
        "prompt_length": 512,
        "max_tokens": 512,
        "ignore_eos": True,
    },
    # The first 64 GSM8K test questions in the model's chat template; stops at EOS.
    "gsm8k": {
        "max_model_len": 2048,
        "kv_cache_bytes": 8 << 30,
        "groups": [("gsm8k-64", 64)],
        "max_tokens": 1024,
        "ignore_eos": False,
    },
}

SOURCES = ("vllm_decode", "vllm_prefill", "vime_stock", "vime_strict")
# (name, a, b): delta = b - a. The first source of each pair is the reference side.
PAIRS = (
    ("rollout_vs_stock_trainer", "vllm_decode", "vime_stock"),
    ("rollout_decode_vs_prefill", "vllm_decode", "vllm_prefill"),
    ("rollout_vs_strict", "vllm_decode", "vime_strict"),
    ("stock_trainer_vs_strict", "vime_stock", "vime_strict"),
)
POSITION_BUCKET = 64
RATIO_BAND = (0.5, 2.0)
PROB_THRESHOLD = 1e-2


def synthetic_prompts(count, length):
    """The speed test's synthetic prompts: row ``i`` is the same for every batch size."""
    return [synthetic_row(length, index) for index in range(count)]


def gsm8k_questions(lines, count):
    """The first ``count`` questions of a JSONL file of ``{"index", "question"}`` records."""
    import json

    rows = [json.loads(line) for line in lines if line.strip()]
    rows.sort(key=lambda row: row["index"])
    if len(rows) < count or [row["index"] for row in rows[:count]] != list(range(count)):
        raise ValueError(f"Expected questions 0..{count - 1} in order")
    return [row["question"] for row in rows[:count]]


def chat_prompt_ids(tokenizer, question):
    """Token IDs of one user turn in the model's chat template, ready for the reply."""
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": question + GSM8K_SUFFIX}],
        add_generation_prompt=True,
        tokenize=True,
    )
    if hasattr(ids, "keys"):  # newer transformers return a BatchEncoding
        ids = ids["input_ids"]
    if not ids or not all(isinstance(token, int) for token in ids):
        raise ValueError("The chat template must give a flat list of token IDs")
    return list(ids)


def sampled_logprobs(token_ids, logprob_rows):
    """The sampled token's logprob at every step of a vLLM ``logprobs=0`` output."""
    if len(token_ids) != len(logprob_rows):
        raise ValueError("vLLM returned a logprob row per generated token")
    values = []
    for token, row in zip(token_ids, logprob_rows, strict=True):
        if row is None or token not in row:
            raise ValueError("Each logprob row must contain the sampled token")
        values.append(float(row[token].logprob))
    return values


def prompt_logprobs_of_response(prompt_length, response, prompt_logprob_rows):
    """Response-token logprobs from vLLM ``prompt_logprobs=0`` over prompt + response."""
    if len(prompt_logprob_rows) != prompt_length + len(response):
        raise ValueError("vLLM returned a prompt logprob row per prompt token")
    values = []
    for offset, token in enumerate(response):
        row = prompt_logprob_rows[prompt_length + offset]
        if row is None or token not in row:
            raise ValueError("Each prompt logprob row must contain its own token")
        values.append(float(row[token].logprob))
    return values


def micro_batches(indices, size, dp_size):
    """Sequence indices per forward and data-parallel rank, round-robin within each forward.

    Every rank runs the same number of forwards (the MoE all-to-all spans the
    data-parallel ranks); a rank without a sequence in a forward gets ``None`` and runs a
    filler copy whose result is discarded.
    """
    if size < 1 or dp_size < 1:
        raise ValueError("Micro-batch and data-parallel sizes must be positive")
    plan = []
    for start in range(0, len(indices), size):
        chunk = list(indices[start : start + size])
        plan.append([chunk[rank::dp_size] or None for rank in range(dp_size)])
    return plan


def packed_positions(prompt_lengths, sequence_lengths):
    """Packed rows whose logits predict each response token, and the response spans.

    Row ``start + p - 1`` predicts token ``p``; the response of a sequence starts at its
    prompt length. Returns ``(positions, spans)`` with ``spans[i] = (begin, end)`` into
    ``positions`` for sequence ``i``.
    """
    positions, spans, start = [], [], 0
    for prompt, total in zip(prompt_lengths, sequence_lengths, strict=True):
        if not 0 < prompt < total:
            raise ValueError("Every sequence needs a prompt and at least one response token")
        begin = len(positions)
        positions.extend(range(start + prompt - 1, start + total - 1))
        spans.append((begin, len(positions)))
        start += total
    return positions, spans


def _quantile(sorted_values, q):
    if not sorted_values:
        return None
    index = min(len(sorted_values) - 1, max(0, math.ceil(q * len(sorted_values)) - 1))
    return sorted_values[index]


def pair_metrics(a_rows, b_rows):
    """Token, KL, sequence-ratio and position metrics of ``delta = b - a``.

    ``a_rows`` / ``b_rows`` are per-sequence lists of response-token logprobs. The KL
    estimates treat ``a`` as the sampling distribution (true for the vLLM decode side).
    """
    if len(a_rows) != len(b_rows) or any(
        len(x) != len(y) for x, y in zip(a_rows, b_rows, strict=True)
    ):
        raise ValueError("Both sides must score the same tokens")
    deltas, equal, prob_over, prob_sum, k1, k3, outside = [], 0, 0, 0.0, 0.0, 0.0, 0
    sequence_log_ratios, buckets = [], {}
    for x_row, y_row in zip(a_rows, b_rows, strict=True):
        total = 0.0
        for position, (x, y) in enumerate(zip(x_row, y_row, strict=True)):
            delta = y - x
            deltas.append(abs(delta))
            equal += x == y
            prob = abs(math.exp(y) - math.exp(x))
            prob_sum += prob
            prob_over += prob > PROB_THRESHOLD
            k1 += -delta
            k3 += math.expm1(delta) - delta
            outside += not RATIO_BAND[0] <= math.exp(delta) <= RATIO_BAND[1]
            total += delta
            bucket = buckets.setdefault(position // POSITION_BUCKET, [0, 0.0, 0.0])
            bucket[0] += 1
            bucket[1] += abs(delta)
            bucket[2] = max(bucket[2], abs(delta))
        sequence_log_ratios.append(total)
    count = len(deltas)
    if not count:
        raise ValueError("No response tokens to compare")
    ordered = sorted(deltas)
    sequence_abs = sorted(abs(value) for value in sequence_log_ratios)
    log_band = (math.log(RATIO_BAND[0]), math.log(RATIO_BAND[1]))
    return {
        "tokens": count,
        "sequences": len(a_rows),
        "bitwise_equal_fraction": equal / count,
        "abs_delta": {
            "mean": sum(deltas) / count,
            "p50": _quantile(ordered, 0.5),
            "p90": _quantile(ordered, 0.9),
            "p99": _quantile(ordered, 0.99),
            "max": ordered[-1],
        },
        "abs_prob_delta_mean": prob_sum / count,
        "prob_delta_over_threshold_fraction": prob_over / count,
        "kl_k1": k1 / count,
        "kl_k3": k3 / count,
        "token_ratio_outside_band_fraction": outside / count,
        "sequence_log_ratio_abs": {
            "p50": _quantile(sequence_abs, 0.5),
            "p99": _quantile(sequence_abs, 0.99),
            "max": sequence_abs[-1],
        },
        "sequence_ratio_outside_band_fraction": sum(
            not log_band[0] <= value <= log_band[1] for value in sequence_log_ratios
        )
        / len(sequence_log_ratios),
        "by_position": [
            {
                "start": index * POSITION_BUCKET,
                "tokens": tokens,
                "abs_delta_mean": total / tokens,
                "abs_delta_max": largest,
            }
            for index, (tokens, total, largest) in sorted(buckets.items())
        ],
    }


def repeat_metrics(first_tokens, first_logprobs, second_tokens, second_logprobs):
    """Run-to-run agreement of two stock rollouts of the same prompts and seed.

    Logprobs are compared over each sequence's common prefix of sampled tokens (after the
    first differing token the two runs condition on different text).
    """
    identical, prefix_a, prefix_b, first_divergence = 0, [], [], []
    for tok_a, lp_a, tok_b, lp_b in zip(
        first_tokens, first_logprobs, second_tokens, second_logprobs, strict=True
    ):
        common = 0
        while common < min(len(tok_a), len(tok_b)) and tok_a[common] == tok_b[common]:
            common += 1
        if tok_a == tok_b:
            identical += 1
        else:
            first_divergence.append(common)
        prefix_a.append(lp_a[:common])
        prefix_b.append(lp_b[:common])
    return {
        "sequences": len(first_tokens),
        "identical_token_sequences": identical,
        "first_divergence_positions": sorted(first_divergence),
        "common_prefix": pair_metrics(prefix_a, prefix_b),
    }
