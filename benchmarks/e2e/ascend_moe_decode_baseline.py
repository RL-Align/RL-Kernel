# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Runnable vLLM-Ascend ordinary MoE decode baseline CLI (#563 task 47).

Example on Ascend A3 (reduced 4-layer hybrid Qwen3.6-35B-A3B checkpoint):

    python -m benchmarks.e2e.ascend_moe_decode_baseline \\
        --model-path /path/to/qwen36-4layer \\
        --model-id Qwen3.6-35B-A3B-4L \\
        --prompt-token-ids 1,4,7,12,19,23,42 \\
        --max-new-tokens 3 \\
        --block-size 16 \\
        --graph-mode eager \\
        --allow-unbound-linear-attention \\
        --ffn-case P/R --attention-case P/P --logp-case P/P \\
        --repeats 2 \\
        --output reports/experiments/ascend_moe_decode_baseline.json
"""

from __future__ import annotations

import argparse
import inspect
import json
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

from rl_engine.integrations.common.state import get_active_integration
from rl_engine.integrations.engines.rollout.vllm.adapter import BestEffortUndoStack
from rl_engine.integrations.engines.rollout.vllm.moe_decode_baseline import (
    OrdinaryMoEDecodeBaselineReport,
    OrdinaryMoEDecodeConfig,
    _verify_integration_and_projections,
    build_vllm_llm_kwargs,
    compare_decode_reports_bitwise,
    run_vllm_ordinary_moe_decode_baseline,
    validate_ascend_decode_plan_config,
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
        choices=("eager",),
        default="eager",
        help="Execution graph mode (eager only; PR #916 enforces enforce_eager=True).",
    )
    parser.add_argument(
        "--allow-unbound-linear-attention",
        action="store_true",
        default=False,
        help=(
            "Explicitly opt in to running hybrid linear-attention (GDN) models "
            "(e.g. 4-layer Qwen3.6) without strict GDN hooks; default is fail-closed."
        ),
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


def _worker_route_snapshot(
    model,
    *,
    verify: bool = False,
    allow_unbound_linear_attention: bool = False,
):
    from rl_engine.integrations.common.state import get_active_integration

    integration = get_active_integration("vllm")
    if integration is None:
        raise RuntimeError("no active vLLM integration on the model worker")
    if verify:
        hooks, _, routes = _verify_integration_and_projections(
            integration=integration,
            model=model,
            projection_counter=None,
            allow_unbound_linear_attention=allow_unbound_linear_attention,
        )
        return hooks, routes
    return {
        name: int(entry["call_count"])
        for name, entry in integration.readback().get("operators", {}).items()
    }


def _invoke_integration_installer(
    installer: Callable[..., Any],
    plan: IntegrationPlan,
    *,
    allow_unbound_linear_attention: bool,
) -> Any:
    sig = inspect.signature(installer)
    params = sig.parameters
    accepts_kwarg = "allow_unbound_linear_attention" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if accepts_kwarg:
        return installer(
            plan,
            allow_unbound_linear_attention=allow_unbound_linear_attention,
        )
    if allow_unbound_linear_attention:
        raise TypeError(
            "integration_installer does not accept allow_unbound_linear_attention=True"
        )
    return installer(plan)


def _validate_worker_routes(
    routes: dict[str, dict[str, Any]],
    *,
    before: dict[str, int],
    plan: IntegrationPlan,
) -> None:
    """Verify per-module worker execution deltas against the active Ascend plan.

    Under PR #916 (77d1fe47e), Ascend installs rollout hooks only for modules
    with ``Implementation.RL_KERNEL`` and leaves ``Implementation.PRODUCTION``
    modules unhooked. Therefore ``rl_kernel`` routes must record positive
    non-fallback calls, while unhooked ``production`` routes validly remain at
    zero calls with ``actual=None`` (and must never execute an ``rlkernel.*``
    backend). If a ``production`` route does have hooks installed, it must
    record positive calls.
    """

    for name, route in routes.items():
        requested = plan.implementation_for(name, "rollout").value
        route["call_count"] -= before.get(name, 0)
        if route["requested"] != requested or route["call_count"] < 0:
            raise RuntimeError(f"worker route mismatch for {name}: {route}, {requested=}")
        if requested == "rl_kernel":
            if route["call_count"] <= 0 or not route.get("actual") or route.get("fallback"):
                raise RuntimeError(f"worker route mismatch for {name}: {route}, {requested=}")
        else:
            actual = route.get("actual")
            if isinstance(actual, str) and actual.startswith("rlkernel."):
                raise RuntimeError(f"worker route mismatch for {name}: {route}, {requested=}")
            if route.get("installed_hooks") and route["call_count"] <= 0:
                raise RuntimeError(f"worker route mismatch for {name}: {route}, {requested=}")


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
    integration_installer: Callable[..., Any] | None = install_vllm_integration,
    sampling_params_factory: Callable[[OrdinaryMoEDecodeConfig], Any] | None = None,
) -> tuple[OrdinaryMoEDecodeBaselineReport, dict[str, Any] | None, Path | None]:
    """Run the Task 47 baseline end-to-end, verify repeats, and optionally write JSON."""

    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")

    validate_ascend_decode_plan_config(config, plan)
    llm_kwargs = build_vllm_llm_kwargs(
        config,
        model_path=model_path,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
    )

    prev_integration = get_active_integration("vllm")
    if env_configurator is not None:
        env_configurator(plan)

    with BestEffortUndoStack(label="decode baseline integration cleanup") as cleanup:
        integration = (
            _invoke_integration_installer(
                integration_installer,
                plan,
                allow_unbound_linear_attention=config.allow_unbound_linear_attention,
            )
            if integration_installer is not None
            else None
        )
        if (
            integration is not None
            and integration is not prev_integration
            and callable(getattr(integration, "uninstall", None))
        ):
            cleanup.callback(integration.uninstall)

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
                ((hooks, routes),) = apply_model(
                    partial(
                        _worker_route_snapshot,
                        verify=True,
                        allow_unbound_linear_attention=config.allow_unbound_linear_attention,
                    )
                )
                _validate_worker_routes(routes, before=before, plan=plan)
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
                    "ordinary MoE decode baseline failed bitwise repeat check: "
                    f"{repeat_comparison}"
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
                    "allow_unbound_linear_attention": config.allow_unbound_linear_attention,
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
        allow_unbound_linear_attention=args.allow_unbound_linear_attention,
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
        "allow_unbound_linear_attention": report.config.allow_unbound_linear_attention,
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
