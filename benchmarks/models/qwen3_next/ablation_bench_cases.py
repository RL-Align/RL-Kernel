# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Rows, environments and analysis of the Qwen3-Next ablation bench (CPU-only helpers)."""

import copy
import statistics

from benchmarks.models.qwen3_next.stock_gap_cases import GAP_WORKLOADS, pair_metrics
from rl_engine.models.qwen3_next import qwen3_next_ablation as ablation

REFERENCE_ROW = "A0"
ROW_NAMES = (REFERENCE_ROW, *ablation.ROWS)
# The strict engine's sequence budget (SharedAttentionBuilder and the certified profile).
MAX_SEQUENCE = 1040
((GSM8K_GROUP, _),) = GAP_WORKLOADS["gsm8k"]["groups"]
# The speed test's long rollout at its smallest and largest batch.
ROLLOUT_SHAPES = [(512, 1, 512), (512, 64, 512)]
STEPS = ("sample", "gsm8k-rollout", "gsm8k-replay", "time-rollout", "time-replay", "time-train")


def parse_rows(value):
    """Comma-separated rows; each is A0 or exactly one ablation row, without repeats."""
    rows = value.split(",") if isinstance(value, str) else list(value)
    for row in rows:
        if row != REFERENCE_ROW:
            ablation.parse(row)
    if len(set(rows)) != len(rows) or not rows:
        raise ValueError(f"Rows must be distinct and non-empty: {rows}")
    return rows


def row_identity(identity, row):
    """A0 keeps the certified identity; an ablation row is its qualification twin."""
    if row == REFERENCE_ROW:
        if "scheduler_profile_certificate" not in identity:
            raise ValueError("A0 must run the certified identity")
        return identity
    ablation.parse(row)
    if "ablation" in identity["provider_config"]:
        raise ValueError("Derive ablation rows from the strict identity")
    derived = copy.deepcopy(identity)
    derived.pop("scheduler_profile_certificate", None)
    derived["provider_config"]["ablation"] = row
    return derived


def row_environment(base, row):
    """A0: the certified stage environment. Ablation rows: qualification mode (BI=0)."""
    env = dict(base)
    if row == REFERENCE_ROW:
        if env.get("VLLM_BATCH_INVARIANT") != "1" or not env.get("QWEN_SHARED_PROFILE_RESULT"):
            raise ValueError("A0 needs the certified l2 stage environment")
        return env
    env["VLLM_BATCH_INVARIANT"] = "0"
    env.pop("QWEN_SHARED_PROFILE_RESULT", None)
    return env


def sampling_budget(prompt_length):
    """Tokens a response may take within the strict engine's sequence budget."""
    budget = MAX_SEQUENCE - prompt_length
    if budget < 1:
        raise ValueError("A GSM8K prompt does not fit the strict engine's sequence budget")
    return budget


def _median(values):
    return statistics.median(values) if values else None


def timing_summary(records, row):
    """Headline seconds per phase/shape for one row (medians over repeats)."""
    summary = {}
    rollout = records.get(f"{row}/time-rollout", {})
    if "shapes" in rollout:
        summary["rollout_total_s"] = {
            shape: _median(item["total_values_s"]) for shape, item in rollout["shapes"].items()
        }
        summary["rollout_prefill_s"] = {
            shape: _median(item["prefill_values_s"]) for shape, item in rollout["shapes"].items()
        }
    replay = records.get(f"{row}/time-replay", {})
    if "shapes" in replay:
        summary["replay_s"] = {
            f"{workload}/{shape}": _median(item["values_s"])
            for workload, shapes in replay["shapes"].items()
            for shape, item in shapes.items()
        }
    train = records.get(f"{row}/time-train", {})
    if "shapes" in train:
        summary["train"] = {
            shape: {
                "step_s": _median(item["step_values_s"]),
                "optimizer_s": _median(item["optimizer_values_s"]),
                "forward_backward_s": _median(
                    [s - o for s, o in zip(item["step_values_s"], item["optimizer_values_s"])]
                ),
            }
            for shape, item in train["shapes"].items()
        }
    return summary


def _ratios(summary, reference):
    """row / A0 for every headline both measured."""

    def flat(values):
        out = {}
        for phase in ("rollout_total_s", "replay_s"):
            for shape, value in values.get(phase, {}).items():
                out[f"{phase}/{shape}"] = value
        for shape, item in values.get("train", {}).items():
            out[f"train_forward_backward_s/{shape}"] = item["forward_backward_s"]
        return out

    left, right = flat(reference), flat(summary)
    return {
        key: right[key] / left[key]
        for key in sorted(set(left) & set(right))
        if left[key] and right[key] is not None
    }


def analyze(records, tokens):
    """Per row: GSM8K drift pairs and timing, each against A0 where A0 was measured."""
    rows = sorted({key.split("/")[0] for key in records}, key=ROW_NAMES.index)
    errors = {key: value["error"] for key, value in records.items() if "error" in value}

    def logprobs(row, step):
        value = records.get(f"{row}/{step}", {})
        return value.get("logprobs") if "error" not in value else None

    reference = {
        "rollout": logprobs(REFERENCE_ROW, "gsm8k-rollout"),
        "replay": logprobs(REFERENCE_ROW, "gsm8k-replay"),
    }
    reference_timing = timing_summary(records, REFERENCE_ROW)
    results = {}
    for row in rows:
        rollout, replay = logprobs(row, "gsm8k-rollout"), logprobs(row, "gsm8k-replay")
        pairs = {}
        if rollout is not None and replay is not None:
            pairs["rollout_vs_replay"] = pair_metrics(rollout, replay)
        if row != REFERENCE_ROW:
            if rollout is not None and reference["rollout"] is not None:
                pairs["rollout_vs_strict_rollout"] = pair_metrics(reference["rollout"], rollout)
            if replay is not None and reference["replay"] is not None:
                pairs["replay_vs_strict_replay"] = pair_metrics(reference["replay"], replay)
        timing = timing_summary(records, row)
        results[row] = {
            "label": "strict (certified)" if row == REFERENCE_ROW else ablation.label(row),
            "title": "strict" if row == REFERENCE_ROW else ablation.ROWS[row].title,
            "gsm8k": pairs,
            "timing": timing,
            "timing_vs_strict": (
                _ratios(timing, reference_timing) if row != REFERENCE_ROW and timing else {}
            ),
        }
    inputs = None
    if tokens is not None:
        reasons = tokens["finish_reasons"]
        inputs = {
            "sequences": len(tokens["responses"]),
            "response_tokens": sum(len(row) for row in tokens["responses"]),
            "finish_reasons": {reason: reasons.count(reason) for reason in sorted(set(reasons))},
        }
    return {"gsm8k_inputs": inputs, "results": results, "errors": errors}
