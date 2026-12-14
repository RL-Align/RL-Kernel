# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Held-out evaluation of a run's HF checkpoints (protocol ``evaluation`` section).

Training writes an HF checkpoint every ``evaluation.cadence_steps`` updates
(``<fileroot>/checkpoints/.../epoch{e}epochstep{s}globalstep{g}``). This runner evaluates
each one offline with one native vLLM engine (``VLLM_PLUGINS`` empty, the same for every
arm), outside the training clock, and writes one file per benchmark and checkpoint::

    <run>/eval/<benchmark>/step_<updates>.json

- ``updates`` = optimizer steps the weights have seen (``g + 1``; the base model is 0);
- prompts: the plain-text DAPO answer-line prompt, no chat template (protocol
  ``model.chat_template: none``);
- sampling: ``evaluation.sampling`` and ``evaluation.seed``; ``samples_per_problem`` per
  benchmark (avg@n);
- scoring: the protocol's ``evaluation.grader`` (``dapo_answer_line_math_verify_v1``:
  answer-line extraction, strict match OR math-verify 0.8.0 equivalence) as ``score``, and
  the strict ``dapo_answer_line_v1`` as ``score_strict`` (``also_report``); 1/0 per sample;
- fields: ``reporting.per_eval`` (score, std_over_samples, mean_response_tokens,
  truncation_rate), ``score_strict`` and per-problem results.

    python -m rl_engine.integrations.orchestrators.areal.experiments.outcome.eval_heldout \\
        --run-dir <run> --data <data root> [--base-model <hf dir>] [--shard 0/8]

Shards (one per GPU, ``CUDA_VISIBLE_DEVICES`` set by the caller) split the checkpoints;
finished files are skipped, so a rerun resumes. ``--delete-after-eval`` removes a checkpoint
once all its benchmarks are written, keeping every ``budget_rules.checkpoint_keep_every_steps``
and the last one.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rl_engine.integrations.orchestrators.areal.experiments.outcome import grader
from rl_engine.integrations.orchestrators.areal.experiments.outcome.protocol_view import (
    ProtocolView,
    load_view,
)

SCHEMA = "rlkernel.areal.outcome.eval.v3"
CHECKPOINT_RE = re.compile(r"^epoch(\d+)epochstep(\d+)globalstep(\d+)$")


@dataclass(frozen=True)
class Checkpoint:
    path: Path | None  # None = the base model given separately
    updates: int
    global_step: int | None

    @property
    def label(self) -> str:
        return f"step_{self.updates:05d}"


def find_checkpoints(root: Path) -> list[Checkpoint]:
    """Every complete AReaL HF checkpoint directory below ``root``, by update count."""

    found: dict[int, Checkpoint] = {}
    if root.is_dir():
        for path in root.rglob("epoch*epochstep*globalstep*"):
            match = CHECKPOINT_RE.match(path.name)
            if not match or not path.is_dir() or not (path / "config.json").is_file():
                continue
            global_step = int(match.group(3))
            found[global_step + 1] = Checkpoint(path, global_step + 1, global_step)
    return [found[key] for key in sorted(found)]


def select(
    checkpoints: Sequence[Checkpoint], *, wanted: Iterable[int] | None, shard: tuple[int, int]
) -> list[Checkpoint]:
    index, count = shard
    wanted_set = None if wanted is None else set(wanted)
    chosen = [c for c in checkpoints if wanted_set is None or c.updates in wanted_set]
    return [c for position, c in enumerate(chosen) if position % count == index]


def keep_checkpoint(updates: int, last: int | None, keep_every: int) -> bool:
    return updates == last or (keep_every > 0 and updates % keep_every == 0)


def summarize_benchmark(
    name: str,
    problems: Sequence[Mapping[str, Any]],
    completions: Sequence[Sequence[Mapping[str, Any]]],
    grade_fn: Callable[[str, str], Mapping[str, float]] = grader.eval_grade,
) -> dict[str, Any]:
    """avg@n of ``completions[i]`` (the n samples of problem i) against its label.

    ``grade_fn`` returns ``{"score": ..., "score_strict": ...}`` per sample.
    """

    if len(problems) != len(completions):
        raise ValueError(f"{name}: {len(problems)} problems but {len(completions)} results")
    per_problem: list[dict[str, Any]] = []
    sample_columns: list[list[float]] = []
    tokens: list[int] = []
    truncated = 0
    for problem, outs in zip(problems, completions):
        if not outs:
            raise ValueError(f"{name}: problem {problem.get('source_index')} has no samples")
        grades = [grade_fn(str(out["text"]), str(problem["label"])) for out in outs]
        scores = [g["score"] for g in grades]
        strict = [g["score_strict"] for g in grades]
        for k, value in enumerate(scores):
            if len(sample_columns) <= k:
                sample_columns.append([])
            sample_columns[k].append(value)
        tokens.extend(int(out.get("n_tokens", 0)) for out in outs)
        truncated += sum(1 for out in outs if out.get("finish_reason") == "length")
        per_problem.append(
            {
                "id": problem.get("source_index"),
                "n": len(scores),
                "correct": sum(scores),
                "accuracy": sum(scores) / len(scores),
                "accuracy_strict": sum(strict) / len(strict),
            }
        )
    # Score of each sample index over all problems; their spread is the sampling noise.
    sample_scores = [statistics.fmean(column) for column in sample_columns]
    return {
        "benchmark": name,
        "score": statistics.fmean(item["accuracy"] for item in per_problem),
        "score_strict": statistics.fmean(item["accuracy_strict"] for item in per_problem),
        "metric": "avg_at_n",
        "std_over_samples": statistics.pstdev(sample_scores) if len(sample_scores) > 1 else 0.0,
        "mean_response_tokens": statistics.fmean(tokens) if tokens else 0.0,
        "truncation_rate": truncated / len(tokens) if tokens else 0.0,
        "n_problems": len(per_problem),
        "samples": len(tokens),
        "per_problem": per_problem,
    }


def load_problems(data_root: Path, name: str) -> list[dict[str, Any]]:
    path = data_root / "heldout" / f"{name}.jsonl"
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def result_path(run_dir: Path, name: str, checkpoint: Checkpoint) -> Path:
    return run_dir / "eval" / name / f"{checkpoint.label}.json"


class VllmGenerator:
    """One native vLLM engine per checkpoint, plain-text prompts."""

    def __init__(self, *, tp: int, gpu_memory_utilization: float, max_model_len: int) -> None:
        self.tp = tp
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_model_len = max_model_len

    def generate(
        self, model: Path, prompts: Sequence[str], *, n: int, view: ProtocolView
    ) -> list[list[dict[str, Any]]]:
        from vllm import LLM, SamplingParams

        llm = LLM(
            model=str(model),
            tensor_parallel_size=self.tp,
            gpu_memory_utilization=self.gpu_memory_utilization,
            max_model_len=self.max_model_len,
            seed=view.eval_seed,
        )
        try:
            sampling = view.eval_sampling
            params = SamplingParams(
                n=n,
                temperature=float(sampling["temperature"]),
                top_p=float(sampling["top_p"]),
                max_tokens=int(sampling["max_new_tokens"]),
                seed=view.eval_seed,
            )
            outputs = llm.generate(list(prompts), params)
            return [
                [
                    {
                        "text": choice.text,
                        "n_tokens": len(choice.token_ids),
                        "finish_reason": choice.finish_reason,
                    }
                    for choice in output.outputs
                ]
                for output in outputs
            ]
        finally:
            del llm
            try:
                import gc

                import torch

                gc.collect()
                torch.cuda.empty_cache()
            except Exception:
                pass


def evaluate_checkpoint(
    checkpoint: Checkpoint,
    *,
    model_path: Path,
    run_dir: Path,
    data_root: Path,
    view: ProtocolView,
    generate: Callable[..., list[list[dict[str, Any]]]],
    benchmarks: Sequence[str] | None = None,
    overwrite: bool = False,
) -> list[Path]:
    """Evaluate the protocol's benchmarks on one checkpoint; returns the files written."""

    written: list[Path] = []
    for bench in view.benchmarks:
        if benchmarks is not None and bench.id not in benchmarks:
            continue
        target = result_path(run_dir, bench.id, checkpoint)
        if target.is_file() and not overwrite:
            continue
        problems = load_problems(data_root, bench.id)
        started = time.time()
        completions = generate(
            model_path,
            [p["prompt_text"] for p in problems],
            n=bench.samples_per_problem,
            view=view,
        )
        result = summarize_benchmark(bench.id, problems, completions)
        result.update(
            {
                "schema": SCHEMA,
                "updates": checkpoint.updates,
                "global_step": checkpoint.global_step,
                "checkpoint": checkpoint.path.name if checkpoint.path else "base",
                "role": bench.role,
                "samples_per_problem": bench.samples_per_problem,
                "sampling": dict(view.eval_sampling),
                "seed": view.eval_seed,
                "protocol": view.label,
                "grader": str(view.eval_grader["id"]),
                "grader_also_report": view.eval_grader.get("also_report"),
                "equivalence": f"math-verify=={grader.math_verify_version()}",
                "grader_sha256": grader.implementation_sha256(),
                "eval_seconds": time.time() - started,
            }
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(".json.partial")
        partial.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        partial.replace(target)
        written.append(target)
    return written


def check_graders(view: ProtocolView) -> None:
    """The protocol's evaluation grader must be the one implemented here, at its pinned version."""

    block = view.eval_grader
    if block["id"] != grader.EVAL_GRADER_ID or block["extraction"] != grader.GRADER_ID:
        raise SystemExit(
            f"protocol evaluation.grader {block['id']} / {block['extraction']} is not "
            f"implemented here ({grader.EVAL_GRADER_ID} / {grader.GRADER_ID})"
        )
    wanted = str(block["equivalence"]).partition("==")[2]
    installed = grader.math_verify_version()
    if wanted and installed != wanted:
        raise SystemExit(f"math-verify {installed} installed, the protocol pins {wanted}")


def _shard(raw: str) -> tuple[int, int]:
    index, _, count = raw.partition("/")
    i, n = int(index), int(count or 1)
    if not 0 <= i < n:
        raise argparse.ArgumentTypeError("--shard must be i/n with 0 <= i < n")
    return i, n


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="prepare_data.py --out root")
    parser.add_argument("--checkpoints", type=Path, help="default: <run-dir>/launch/fileroot")
    parser.add_argument("--base-model", type=Path, help="evaluate it as updates=0")
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--benchmarks", help="comma-separated subset (default: all)")
    parser.add_argument("--all-checkpoints", action="store_true", help="ignore the cadence")
    parser.add_argument("--shard", type=_shard, default=(0, 1))
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-model-len", type=int, default=0)
    parser.add_argument(
        "--delete-after-eval",
        action="store_true",
        help="remove evaluated checkpoints except every keep_every-th and the last",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="list what would run")
    args = parser.parse_args(argv)

    view = load_view(args.protocol)
    check_graders(view)
    benchmarks = args.benchmarks.split(",") if args.benchmarks else None
    root = args.checkpoints or args.run_dir / "launch" / "fileroot"
    checkpoints = find_checkpoints(root)
    last = checkpoints[-1].updates if checkpoints else None
    if args.base_model:
        checkpoints.insert(0, Checkpoint(None, 0, None))
    wanted = (
        None
        if args.all_checkpoints
        else [c.updates for c in checkpoints if c.updates % view.cadence == 0]
    )
    todo = select(checkpoints, wanted=wanted, shard=args.shard)
    print(
        f"[eval] {len(checkpoints)} checkpoints, shard {args.shard}: "
        f"{[c.updates for c in todo]}",
        flush=True,
    )
    if args.dry_run:
        return 0
    max_len = args.max_model_len or (
        int(view.eval_sampling["max_new_tokens"]) + view.max_prompt_tokens + 64
    )
    generator = VllmGenerator(
        tp=args.tp, gpu_memory_utilization=args.gpu_memory_utilization, max_model_len=max_len
    )
    names = [b.id for b in view.benchmarks if benchmarks is None or b.id in benchmarks]
    for checkpoint in todo:
        model = checkpoint.path if checkpoint.path is not None else args.base_model
        written = evaluate_checkpoint(
            checkpoint,
            model_path=model,
            run_dir=args.run_dir,
            data_root=args.data,
            view=view,
            generate=generator.generate,
            benchmarks=benchmarks,
            overwrite=args.overwrite,
        )
        print(f"[eval] {checkpoint.label}: wrote {[p.parent.name for p in written]}", flush=True)
        complete = all(result_path(args.run_dir, n, checkpoint).is_file() for n in names)
        if (
            args.delete_after_eval
            and complete
            and checkpoint.path is not None
            and not keep_checkpoint(checkpoint.updates, last, view.checkpoint_keep_every)
        ):
            shutil.rmtree(checkpoint.path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
