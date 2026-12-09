# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Runnable vLLM-Ascend ordinary MoE decode baseline CLI (#563 task 47).

Example on Ascend A3 (reduced 4-layer Qwen3.6-35B-A3B checkpoint):

    python -m benchmarks.e2e.ascend_moe_decode_baseline \\
        --model-path /path/to/qwen36-4layer \\
        --model-id Qwen3.6-35B-A3B-4L \\
        --prompt-token-ids 1,4,7,12,19,23,42 \\
        --max-new-tokens 3 \\
        --block-size 16 \\
        --graph-mode eager \\
        --ffn-case P/R --attention-case P/P --logp-case P/P \\
        --repeats 2 \\
        --output reports/experiments/ascend_moe_decode_baseline.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

from rl_engine.integrations.engines.rollout.vllm.moe_decode_baseline import (
    OrdinaryMoEDecodeBaselineReport,
    OrdinaryMoEDecodeConfig,
    _verify_integration_and_projections,
    build_vllm_llm_kwargs,
    compare_decode_reports_bitwise,
    run_vllm_ordinary_moe_decode_baseline,
    write_baseline_report_json,
)
from rl_engine.integrations.engines.rollout.vllm.runtime import (
    configure_vllm_environment,
    install_vllm_integration,
)
from rl_engine.runtime.plan import IntegrationPlan


def parse_prompt_token_ids(raw_prompts: Sequence[str]) -> tuple[tuple[int, ...], ...]:
    """Parse comma-separated integer token-ID prompts into validated tuples."""

    if not raw_prompts:
        raise ValueError("at least one --prompt-token-ids argument is required")
    parsed: list[tuple[int, ...]] = []
    for idx, item in enumerate(raw_prompts):
        tokens = tuple(int(tok.strip()) for tok in item.split(",") if tok.strip())
        if not tokens:
            raise ValueError(f"--prompt-token-ids[{idx}] parsed to an empty sequence")
        parsed.append(tokens)
    return tuple(parsed)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the Task 47 vLLM-Ascend ordinary MoE decode baseline."
    )
    parser.add_argument("--model-path", required=True, help="Local model checkpoint directory.")
    parser.add_argument(
        "--model-id",
        default="Qwen3.6-35B-A3B",
        help="Logical model identifier recorded in the baseline report.",
    )
    parser.add_argument(
        "--prompt-token-ids",
        action="append",
        required=True,
        help="Comma-separated prompt token IDs (repeatable for multi-request batch).",
    )
    parser.add_argument("--max-new-tokens", type=int, default=3)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument(
        "--graph-mode",
        choices=("eager", "acl_graph_static_pad"),
        default="eager",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--attention-case", default="P/P")
    parser.add_argument("--ffn-case", default="P/R")
    parser.add_argument("--logp-case", default="P/P")
    parser.add_argument(
        "--repeats",
        type=int,
        default=2,
        help="Number of repeated runs to compare for raw-byte determinism (>= 1).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output JSON path for persisting the baseline report.",
    )
    return parser


def _default_llm_factory(llm_kwargs: dict[str, Any]) -> Any:
    from vllm import LLM

    return LLM(**llm_kwargs)


def _worker_route_snapshot(model, *, verify=False):
    from rl_engine.integrations.common.state import get_active_integration

    integration = get_active_integration("vllm")
    if integration is None:
        raise RuntimeError("no active vLLM integration on the model worker")
    if verify:
        hooks, _, routes = _verify_integration_and_projections(
            integration=integration, model=model, projection_counter=None
        )
        return hooks, routes
    return {
        name: int(entry["call_count"])
        for name, entry in integration.readback()["operators"].items()
    }


def execute_decode_baseline_benchmark(
    *,
    model_path: str,
    config: OrdinaryMoEDecodeConfig,
    plan: IntegrationPlan,
    prompt_token_ids: Sequence[Sequence[int]],
    repeats: int = 2,
    max_model_len: int | None = None,
    gpu_memory_utilization: float = 0.9,
    output_path: str | Path | None = None,
    llm_factory: Callable[[dict[str, Any]], Any] | None = None,
    env_configurator: Callable[[IntegrationPlan], Any] | None = configure_vllm_environment,
    integration_installer: Callable[[IntegrationPlan], Any] | None = install_vllm_integration,
    sampling_params_factory: Callable[[OrdinaryMoEDecodeConfig], Any] | None = None,
) -> tuple[OrdinaryMoEDecodeBaselineReport, dict[str, Any] | None, Path | None]:
    """Run the Task 47 baseline end-to-end, verify repeats, and optionally write JSON."""

    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")

    if env_configurator is not None:
        env_configurator(plan)
    integration = integration_installer(plan) if integration_installer is not None else None

    llm_kwargs = build_vllm_llm_kwargs(
        config,
        model_path=model_path,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
    )
    make_llm = llm_factory if llm_factory is not None else _default_llm_factory
    llm = make_llm(llm_kwargs)

    reports: list[OrdinaryMoEDecodeBaselineReport] = []
    if integration is not None:
        apply_model = getattr(llm, "apply_model", None) or llm.llm_engine.apply_model
    for _ in range(repeats):
        if integration is not None:
            (before,) = apply_model(_worker_route_snapshot)
        report = run_vllm_ordinary_moe_decode_baseline(
            llm,
            config,
            prompt_token_ids,
            sampling_params_factory=sampling_params_factory,
        )
        if integration is not None:
            ((hooks, routes),) = apply_model(partial(_worker_route_snapshot, verify=True))
            for name, route in routes.items():
                requested = plan.implementation_for(name, "rollout").value
                route["call_count"] -= before.get(name, 0)
                if route["requested"] != requested or route["call_count"] <= 0:
                    raise RuntimeError(f"worker route mismatch for {name}: {route}, {requested=}")
            if "moe_ffn_calls" in hooks and routes["ffn"]["requested"] == "rl_kernel":
                hooks["moe_ffn_calls"] = routes["ffn"]["call_count"]
            report = replace(report, hook_summary=hooks, operator_routing=routes)
        reports.append(report)

    repeat_comparison: dict[str, Any] | None = None
    if repeats > 1:
        comparisons: list[dict[str, Any]] = []
        all_passed = True
        for run_idx in range(1, repeats):
            cmp_res = compare_decode_reports_bitwise(reports[0], reports[run_idx])
            comparisons.append({"run_index": run_idx, **cmp_res})
            if not cmp_res["passed"]:
                all_passed = False
        repeat_comparison = {
            "repeats": repeats,
            "passed": all_passed,
            "comparisons": comparisons,
        }
        if not all_passed:
            raise RuntimeError(
                f"ordinary MoE decode baseline failed bitwise repeat check: {repeat_comparison}"
            )

    written_path: Path | None = None
    if output_path is not None:
        written_path = write_baseline_report_json(
            reports[0],
            output_path,
            repeat_comparison=repeat_comparison,
            metadata={
                "model_path": model_path,
                "plan": plan.to_dict(),
                "llm_kwargs": llm_kwargs,
            },
        )
    return reports[0], repeat_comparison, written_path


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    prompts = parse_prompt_token_ids(args.prompt_token_ids)
    config = OrdinaryMoEDecodeConfig(
        model_id=args.model_id,
        max_new_tokens=args.max_new_tokens,
        block_size=args.block_size,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        seed=args.seed,
        graph_mode=args.graph_mode,
    )
    plan = IntegrationPlan.from_case_ids(
        attention=args.attention_case,
        ffn=args.ffn_case,
        logp=args.logp_case,
    )
    report, repeat_cmp, written_path = execute_decode_baseline_benchmark(
        model_path=args.model_path,
        config=config,
        plan=plan,
        prompt_token_ids=prompts,
        repeats=args.repeats,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        output_path=args.output,
    )
    summary = {
        "schema_version": report.schema_version,
        "model_id": report.config.model_id,
        "graph_mode": report.config.graph_mode,
        "generated_token_ids": [list(seq) for seq in report.generated_token_ids],
        "performance": report.performance.to_dict(),
        "operator_routing": {k: dict(v) for k, v in report.operator_routing.items()},
        "repeat_comparison": repeat_cmp,
        "output_path": str(written_path) if written_path is not None else None,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
