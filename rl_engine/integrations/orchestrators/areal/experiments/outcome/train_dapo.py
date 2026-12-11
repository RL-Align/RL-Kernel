# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""AReaL training entry point of the #872 runs: DAPO-Math-17k with the pinned grader.

Like AReaL's ``examples/math/boba_grpo.py``: ``RLVRWorkflow`` with a custom reward function
and prompt tokenisation, no evaluator (held-out evaluation runs offline on checkpoints).

- prompt: the plain-text DAPO answer-line prompt (``prompt_text``), tokenised without a
  chat template, as the protocol requires (``model.chat_template: none``);
- reward: ``grader.dapo_reward_fn`` (``dapo_answer_line_v1``, +1 / -1);
- data: ``prepare_data.py``'s ``dapo-math-17k/train.jsonl``; prompts longer than
  ``train_dataset.max_length`` tokens are dropped and counted.

Run through the launcher (``run_arm``), which passes ``--config <config.yaml>``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

MODULE = "rl_engine.integrations.orchestrators.areal.experiments.outcome.train_dapo"
GRADER = "rl_engine.integrations.orchestrators.areal.experiments.outcome.grader"


def get_input_ids_fn(data: Any, tokenizer: Any, enable_thinking: bool) -> list[int]:
    """Plain-text prompt to token ids; no chat template, no special tokens added."""

    return list(tokenizer(str(data), add_special_tokens=False)["input_ids"])


def data_extract_prompt_fn(data: dict[str, Any]) -> str:
    return str(data["prompt_text"])


def load_rows(path: str | Path) -> list[dict[str, Any]]:
    root = Path(path)
    files = [root] if root.is_file() else sorted(root.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no *.jsonl under {root}")
    rows: list[dict[str, Any]] = []
    for file in files:
        with file.open(encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle if line.strip())
    return rows


def filter_by_length(
    rows: list[dict[str, Any]], tokenizer: Any, max_length: int | None
) -> tuple[list[dict[str, Any]], int]:
    if not max_length:
        return rows, 0
    kept = [
        r for r in rows if len(get_input_ids_fn(r["prompt_text"], tokenizer, False)) <= max_length
    ]
    return kept, len(rows) - len(kept)


def build_dataset(path: str | Path, tokenizer: Any, max_length: int | None) -> Any:
    from datasets import Dataset

    rows, dropped = filter_by_length(load_rows(path), tokenizer, max_length)
    print(
        f"[RL-Kernel][outcome] training prompts: {len(rows)} kept, {dropped} longer than "
        f"{max_length} tokens dropped",
        flush=True,
    )
    return Dataset.from_list(
        [{"prompt_text": r["prompt_text"], "answer": r["label"]} for r in rows]
    )


def main(args: list[str]) -> None:
    from areal import PPOTrainer
    from areal.api.cli_args import GRPOConfig, load_expr_config
    from areal.utils.hf_utils import load_hf_tokenizer

    config, _ = load_expr_config(args, GRPOConfig)
    tokenizer = load_hf_tokenizer(config.tokenizer_path)
    train_dataset = build_dataset(
        config.train_dataset.path, tokenizer, config.train_dataset.max_length
    )
    workflow_kwargs = dict(
        reward_fn=f"{GRADER}.dapo_reward_fn",
        gconfig=config.gconfig,
        tokenizer=config.tokenizer_path,
        enable_thinking=False,
        get_input_ids_fn=f"{MODULE}.get_input_ids_fn",
        data_extract_prompt_fn=f"{MODULE}.data_extract_prompt_fn",
    )
    with PPOTrainer(config, train_dataset=train_dataset, valid_dataset=None) as trainer:
        trainer.train(
            workflow="areal.workflow.rlvr.RLVRWorkflow",
            workflow_kwargs=workflow_kwargs,
            eval_workflow=None,
        )


if __name__ == "__main__":
    main(sys.argv[1:])
