# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Arms, schedule, reward and metrics of the multi-step mitigation comparison (no GPU).

Every arm runs the same GRPO loop: a rollout engine samples ``SAMPLES_PER_PROMPT`` answers
to each of ``PROMPTS_PER_STEP`` GSM8K questions, the trainer recomputes the old logprobs,
and one optimizer step follows. The stock arms differ only in the switches of VIME's own
policy loss (TIS, IcePop masking), in VIME's rollout routing replay (R3) and in the
precision; the strict arm runs RL-Kernel's strict rollout and trainer.
"""

import math
import random
import re
import struct

from benchmarks.models.qwen3_next.stock_gap_cases import pair_metrics

PROMPTS_PER_STEP = 8
SAMPLES_PER_PROMPT = 4
MAX_RESPONSE_TOKENS = 768
MAX_MODEL_LEN = 2048
PREFILTER_SAMPLES = 8
DIAGNOSTIC_EVERY = 10
GRAD_SPIKE_FACTOR = 5.0

ICEPOP = "vime.backends.megatron_utils.loss.icepop_function"

# Policy settings every arm shares, applied over the pinned VIME policy profile. Old logprobs
# are the trainer's own recompute (VIME's default), so the rollout logprobs enter only through
# the mismatch metrics and the corrections below.
# The batch shape is the real one: VIME sizes Megatron's LR schedule as
# num_rollout * rollout_batch_size * n_samples_per_prompt // global_batch_size steps, which
# must be positive even with the constant schedule.
BASE_POLICY = {
    "use_rollout_logprobs": False,
    "global_batch_size": PROMPTS_PER_STEP * SAMPLES_PER_PROMPT,
    "rollout_batch_size": PROMPTS_PER_STEP,
    "n_samples_per_prompt": SAMPLES_PER_PROMPT,
}

ARMS = {
    "s0": {
        "label": "stock BF16, no correction",
        "path": "stock",
        "dtype": "bfloat16",
        "policy": {},
        "r3": False,
    },
    "s1_tis": {
        "label": "stock BF16 + token TIS (C=2)",
        "path": "stock",
        "dtype": "bfloat16",
        "policy": {"use_tis": True, "tis_clip": 2.0, "tis_clip_low": 0.0},
        "r3": False,
    },
    "s2_icepop": {
        "label": "stock BF16 + IcePop token mask [0.5, 2]",
        "path": "stock",
        "dtype": "bfloat16",
        "policy": {
            "use_tis": True,
            "tis_clip": 2.0,
            "tis_clip_low": 0.5,
            "custom_tis_function_path": ICEPOP,
        },
        "r3": False,
    },
    "s3_r3": {
        "label": "stock BF16 + rollout routing replay (R3)",
        "path": "stock",
        "dtype": "bfloat16",
        "policy": {"use_routing_replay": True, "use_rollout_routing_replay": True},
        "r3": True,
    },
    "s4_fp16": {
        "label": "stock FP16 rollout and training",
        "path": "stock",
        "dtype": "float16",
        "policy": {},
        "r3": False,
    },
    "strict": {
        "label": "RL-Kernel strict (TP4)",
        "path": "strict",
        "dtype": "bfloat16",
        "policy": {},
        "r3": False,
    },
}


def arm_policy(arm):
    """VIME policy attributes of ``arm``: the shared settings plus the arm's switches."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}")
    return {**BASE_POLICY, **ARMS[arm]["policy"]}


# --------------------------------------------------------------------------- prompts


def qa_records(lines):
    """``{index, question, answer}`` rows of a GSM8K JSONL, in index order, checked."""
    import json

    rows = [json.loads(line) for line in lines if line.strip()]
    rows.sort(key=lambda row: row["index"])
    if [row["index"] for row in rows] != list(range(len(rows))):
        raise ValueError("GSM8K rows must be indexed 0..n-1")
    for row in rows:
        if not isinstance(row.get("question"), str) or not isinstance(row.get("answer"), str):
            raise ValueError("Every row needs a question and an answer")
    return rows


def prefilter_keep(correct_counts, samples=PREFILTER_SAMPLES):
    """Questions answered correctly in some but not all of ``samples`` tries.

    A group whose samples all get the same reward has zero GRPO advantage and no gradient.
    """
    keep = []
    for index, count in sorted(correct_counts.items()):
        if not 0 <= count <= samples:
            raise ValueError(f"Question {index}: {count} correct of {samples}")
        if 0 < count < samples:
            keep.append(index)
    return keep


def step_schedule(pool, steps, per_step=PROMPTS_PER_STEP, seed=0):
    """Question indices per step: shuffled passes over ``pool``, the same for every arm."""
    if len(pool) < per_step:
        raise ValueError(f"The prompt pool has {len(pool)} questions, fewer than {per_step}")
    if len(set(pool)) != len(pool):
        raise ValueError("The prompt pool repeats a question")
    rng = random.Random(seed)
    stream, schedule = [], []
    for _ in range(steps):
        step, deferred = [], []
        while len(step) < per_step:
            if not stream:
                stream = list(pool)
                rng.shuffle(stream)
            index = stream.pop(0)
            # Across a pass boundary a question may come up again too soon: it waits for the
            # next step instead of repeating within this one.
            (deferred if index in step else step).append(index)
        stream = deferred + stream
        schedule.append(step)
    return schedule


def sample_seed(base, step, prompt_slot, sample):
    """Per-request sampling seed: identical across arms for the same step and slot."""
    return (base * 1_000_003 + step * 10_007 + prompt_slot * SAMPLES_PER_PROMPT + sample) % (
        2**31 - 1
    )


# --------------------------------------------------------------------------- reward

_BOXED = re.compile(r"\\boxed\s*\{")


def last_boxed(text):
    """Content of the last ``\\boxed{...}`` in ``text`` (balanced braces), or None."""
    starts = [match.end() for match in _BOXED.finditer(text)]
    if not starts:
        return None
    start = starts[-1]
    depth = 1
    for position in range(start, len(text)):
        if text[position] == "{":
            depth += 1
        elif text[position] == "}":
            depth -= 1
            if depth == 0:
                return text[start:position]
    return None


def normalize_number(text):
    """A GSM8K answer string as a number, or None when it is not one."""
    value = text.strip()
    value = re.sub(r"\\text\{([^}]*)\}", r"\1", value)
    value = re.sub(r"\\(?:,|!|;|:|\s)", "", value)
    value = value.replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "")
    value = value.replace(",", "").replace(" ", "")
    value = re.sub(r"^\\?(?:dfrac|frac)\{(-?\d+)\}\{(\d+)\}$", r"\1/\2", value)
    value = re.sub(r"[a-zA-Z]+\.?$", "", value).rstrip(".")
    try:
        if re.fullmatch(r"-?\d+/\d+", value):
            numerator, denominator = value.split("/")
            return int(numerator) / int(denominator)
        return float(value)
    except (ValueError, ZeroDivisionError):
        return None


def gsm8k_reward(response_text, answer, finish_reason):
    """1.0 when the last boxed answer equals the reference number, else 0.0.

    A response cut at the length limit scores 0. (VIME's deepscaler reward needs
    ``pylatexenc``, which the pinned training environment does not ship.)
    """
    if finish_reason != "stop":
        return 0.0
    boxed = last_boxed(response_text)
    if boxed is None:
        return 0.0
    got, want = normalize_number(boxed), normalize_number(answer)
    if got is None or want is None:
        return 0.0
    return 1.0 if math.isclose(got, want, rel_tol=0.0, abs_tol=1e-6) else 0.0


def group_normalized(raw_rewards, group_size=SAMPLES_PER_PROMPT, std_normalization=True):
    """GRPO reward normalization of VIME's rollout manager (``_post_process_rewards``).

    Per group of ``group_size`` consecutive samples: subtract the mean and, with
    ``std_normalization``, divide by the (unbiased) standard deviation + 1e-6.
    """
    if len(raw_rewards) % group_size:
        raise ValueError("Rewards must come in whole groups")
    out = []
    for start in range(0, len(raw_rewards), group_size):
        group = [float(value) for value in raw_rewards[start : start + group_size]]
        mean = sum(group) / len(group)
        centered = [value - mean for value in group]
        if std_normalization:
            variance = sum(value * value for value in centered) / (len(group) - 1)
            centered = [value / (math.sqrt(variance) + 1e-6) for value in centered]
        out.extend(centered)
    return out


def mixed_group_fraction(raw_rewards, group_size=SAMPLES_PER_PROMPT):
    """Fraction of groups whose samples do not all get the same reward."""
    groups = [
        raw_rewards[start : start + group_size] for start in range(0, len(raw_rewards), group_size)
    ]
    return sum(len(set(group)) > 1 for group in groups) / len(groups)


# --------------------------------------------------------------------------- data parallel


def dp_partition(count, dp_size):
    """Sample indices per data-parallel rank, round-robin, equal counts (MoE all-to-all)."""
    if count % dp_size:
        raise ValueError(f"{count} samples do not split evenly over {dp_size} ranks")
    return [list(range(rank, count, dp_size)) for rank in range(dp_size)]


# --------------------------------------------------------------------------- routing replay


def check_routed_experts(shape, total_length, layers, topk):
    """vLLM's routed experts of one sample: one row per token except the last (VIME's layout)."""
    if tuple(shape) != (total_length - 1, layers, topk):
        raise ValueError(
            f"Routed experts {tuple(shape)} do not match ({total_length - 1}, {layers}, {topk})"
        )


def replay_row_mask(total_lengths, tp_size, tp_rank, sequence_parallel, pad_multiplier=1):
    """Which rows of VIME's replay layout hold a real routed token (no CP).

    Mirrors ``prepare_routed_experts_for_routing_replay``: each sequence gets one pad row
    for its last token (vLLM never routes it), the packed rows are padded to a multiple of
    ``tp_size * pad_multiplier``, and sequence parallel keeps this rank's slice.
    """
    rows = []
    for length in total_lengths:
        rows += [True] * (length - 1) + [False]
    pad_size = tp_size * pad_multiplier
    rows += [False] * (-len(rows) % pad_size)
    if sequence_parallel:
        size = len(rows) // tp_size
        rows = rows[tp_rank * size : (tp_rank + 1) * size]
    return rows


def routing_agreement(rollout_rows, trainer_rows, mask):
    """Agreement of two routings of the same tokens for one layer.

    ``*_rows`` are per-token lists of expert IDs (top-k, any order); ``mask`` selects the
    real tokens. Returns the count, the fraction of tokens with the identical expert set and
    the mean fraction of shared experts.
    """
    if not len(rollout_rows) == len(trainer_rows) == len(mask):
        raise ValueError("Both routings and the mask must cover the same rows")
    tokens, identical, shared = 0, 0, 0.0
    for a, b, keep in zip(rollout_rows, trainer_rows, mask, strict=True):
        if not keep:
            continue
        sa, sb = set(int(x) for x in a), set(int(x) for x in b)
        if len(sa) != len(a) or len(sb) != len(b) or len(a) != len(b):
            raise ValueError("A routing row repeats an expert or the top-k sizes differ")
        tokens += 1
        identical += sa == sb
        shared += len(sa & sb) / len(sa)
    return {"tokens": tokens, "identical": identical, "shared_sum": shared}


def merge_agreement(parts):
    """Pool per-layer/per-rank agreement counts into fractions."""
    tokens = sum(part["tokens"] for part in parts)
    if not tokens:
        return {"tokens": 0, "identical_set_fraction": None, "shared_expert_fraction": None}
    return {
        "tokens": tokens,
        "identical_set_fraction": sum(part["identical"] for part in parts) / tokens,
        "shared_expert_fraction": sum(part["shared_sum"] for part in parts) / tokens,
    }


# --------------------------------------------------------------------------- step metrics


def _fp32_bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def gap_metrics(rollout_logprobs, trainer_logprobs):
    """Train-rollout gap of one step; ``delta = trainer - rollout`` per response token.

    The rollout side is the sampling distribution, so k1/k3 estimate KL(rollout || trainer).
    Non-finite logprobs are refused (``-inf`` on both sides would compare equal and turn every
    mean into NaN), and ``bitwise_equal_fraction`` counts equal FP32 bit patterns, so ``+0.0``
    and ``-0.0`` differ. The zero-gap gate of the strict arm reads this fraction.
    """
    for side, rows in (("rollout", rollout_logprobs), ("trainer", trainer_logprobs)):
        for sequence, row in enumerate(rows):
            for position, value in enumerate(row):
                if not math.isfinite(value):
                    raise ValueError(
                        f"Non-finite {side} logprob {value} at sequence {sequence}, "
                        f"position {position}"
                    )
    metrics = pair_metrics(rollout_logprobs, trainer_logprobs)
    equal = sum(
        _fp32_bits(x) == _fp32_bits(y)
        for x_row, y_row in zip(rollout_logprobs, trainer_logprobs, strict=True)
        for x, y in zip(x_row, y_row, strict=True)
    )
    metrics["bitwise_equal_fraction"] = equal / metrics["tokens"]
    return metrics


def stability_summary(steps, spike_factor=GRAD_SPIKE_FACTOR):
    """Run-level stability from per-step records (``grad_norm``, ``reward_mean``, ...)."""
    norms = [step["grad_norm"] for step in steps if step.get("grad_norm") is not None]
    finite = [value for value in norms if math.isfinite(value)]
    ordered = sorted(finite)
    median = ordered[len(ordered) // 2] if ordered else None
    spikes = [
        step["step"]
        for step in steps
        if median
        and step.get("grad_norm") is not None
        and math.isfinite(step["grad_norm"])
        and step["grad_norm"] > spike_factor * median
    ]
    rewards = [step["reward_mean"] for step in steps]
    window = max(1, len(rewards) // 10)
    first = sum(rewards[:window]) / window if rewards else None
    last = sum(rewards[-window:]) / window if rewards else None
    return {
        "steps": len(steps),
        "non_finite_grad_steps": [
            step["step"]
            for step in steps
            if step.get("grad_norm") is not None and not math.isfinite(step["grad_norm"])
        ],
        "skipped_update_steps": [step["step"] for step in steps if step.get("update_skipped")],
        "grad_norm_median": median,
        "grad_norm_spike_steps": spikes,
        "reward_first_window_mean": first,
        "reward_last_window_mean": last,
        "window": window,
    }
