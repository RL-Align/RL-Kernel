# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Unified CLI for the fixed-input ablation harness."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from rl_engine.validation.ablation._common import SUPPORTED_SCORE_DTYPES, parse_score_dtype
from rl_engine.validation.ablation.dumper import (
    SUPPORTED_DIGEST_MODES,
    CheckpointInputDumper,
    DumpSpec,
    load_samples_jsonl,
    verify_checkpoint_weights,
)
from rl_engine.validation.ablation.fixed_input import (
    FixedInputError,
    FixedInputParallelLayout,
    FixedInputRecord,
    load_fixed_input,
)
from rl_engine.validation.ablation.matrix_config import load_ablation_matrix_config
from rl_engine.validation.ablation.pareto import (
    DEFAULT_QUALITY_METRIC,
    QUALITY_METRICS,
    build_pareto_report,
    render_pareto_markdown,
    write_pareto_report,
)
from rl_engine.validation.ablation.report import (
    DEFAULT_CLIP_EPSILON,
    DEFAULT_TIS_CAP,
    AblationReportError,
    build_matrix_report,
    discover_recorded_cases,
    render_markdown,
    validate_report_thresholds,
    verify_matrix_reproducibility,
    write_report,
)
from rl_engine.validation.ablation.runner import (
    MATRIX_MANIFEST_FILENAME,
    AblationRunnerError,
    load_matrix_manifest,
    run_matrix,
)
from rl_engine.validation.ablation.scoring import ReferenceTorchScorer
from rl_engine.validation.ablation.selection import AblationCase, build_default_matrix
from rl_engine.validation.ablation.smoke import run_smoke
from rl_engine.validation.cross_config.artifacts import ArtifactStore
from rl_engine.validation.cross_config.schema import ScoreSide


def _add_matrix_filter_args(
    parser: argparse.ArgumentParser,
    *,
    default_granularity: Optional[str],
) -> None:
    parser.add_argument(
        "--granularity",
        choices=("group", "unit"),
        default=default_granularity,
        help="ablation configuration granularity",
    )
    parser.add_argument(
        "--no-g5",
        action="store_true",
        help="use the single-GPU dense-no-g5 matrix when granularity=group",
    )
    parser.add_argument(
        "--cases",
        default=None,
        help="comma-separated subset of case_ids to include",
    )


def _configure_dump_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--root", type=Path, required=True, help="ArtifactStore root directory")
    parser.add_argument("--experiment-id", required=True, help="fixed-input experiment id")
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="local HF checkpoint directory"
    )
    parser.add_argument("--samples", type=Path, required=True, help="path to samples JSONL file")
    parser.add_argument("--limit", type=int, default=None, help="max samples to load")
    parser.add_argument(
        "--max-seq-len", type=int, default=2048, help="maximum full sequence length"
    )
    parser.add_argument("--tp", type=int, default=1, help="tensor parallel size")
    parser.add_argument("--cp", type=int, default=1, help="context parallel size")
    parser.add_argument(
        "--sequence-parallel",
        action="store_true",
        help="enable sequence parallelism in parallel layout metadata",
    )
    parser.add_argument(
        "--digest-mode",
        choices=SUPPORTED_DIGEST_MODES,
        default="full_sha256",
        help="checkpoint digest calculation mode",
    )
    parser.add_argument(
        "--vocab-divisible-by",
        type=int,
        default=128,
        help="vocabulary padding alignment factor",
    )
    parser.add_argument(
        "--padded-vocab-size",
        type=int,
        default=None,
        help="explicit padded vocabulary size override",
    )
    parser.add_argument(
        "--no-strict-vocab-padding",
        action="store_false",
        dest="require_strict_vocab_padding",
        default=True,
        help="allow padded_vocab_size == real_vocab_size when already aligned",
    )
    parser.add_argument(
        "--post-update",
        action="store_false",
        dest="pre_update_state",
        default=True,
        help="tag manifest as post-update instead of frozen pre-update state",
    )
    parser.add_argument("--revision", default=None, help="optional checkpoint revision tag")
    parser.add_argument(
        "--allow-missing-weights",
        action="store_true",
        help="allow config-only checkpoint digests without weight files",
    )
    parser.add_argument(
        "--score-dtype",
        choices=SUPPORTED_SCORE_DTYPES,
        default="float32",
        help="canonical score dtype",
    )
    parser.add_argument("--temperature", type=float, default=1.0, help="scoring temperature")
    parser.add_argument(
        "--pad-multiple", type=int, default=1, help="batch sequence length padding multiple"
    )
    parser.add_argument("--model-name", default=None, help="optional model identifier override")
    parser.add_argument("--scenario-id", default="", help="optional scenario identifier")
    parser.add_argument(
        "--tokenizer-id", default=None, help="optional tokenizer identifier override"
    )
    return parser


def _run_dump_args(args: argparse.Namespace) -> dict[str, Any]:
    samples = load_samples_jsonl(args.samples, limit=args.limit)
    spec = DumpSpec(
        max_seq_len=args.max_seq_len,
        digest_mode=args.digest_mode,
        vocab_divisible_by=args.vocab_divisible_by,
        padded_vocab_size=args.padded_vocab_size,
        require_strict_vocab_padding=args.require_strict_vocab_padding,
        pre_update_state=args.pre_update_state,
        revision=args.revision,
        allow_missing_weights=args.allow_missing_weights,
        temperature=args.temperature,
        score_dtype=args.score_dtype,
        pad_multiple=args.pad_multiple,
    )
    result = CheckpointInputDumper(spec).dump(
        root=args.root,
        experiment_id=args.experiment_id,
        checkpoint_dir=args.checkpoint,
        samples=samples,
        model_name=args.model_name,
        scenario_id=args.scenario_id,
        tokenizer_id=args.tokenizer_id,
        parallel=FixedInputParallelLayout(
            tp=args.tp,
            cp=args.cp,
            sequence_parallel=args.sequence_parallel,
        ),
    )
    return {
        "experiment_id": result.manifest.experiment_id,
        "attempt_id": result.attempt_dir.name,
        "attempt_dir": str(result.attempt_dir),
        "fixed_input_fingerprint": result.fixed_input_fingerprint,
        "model_id": result.manifest.model.model_id,
        "checkpoint_digest": result.manifest.model.checkpoint_digest,
        "real_vocab_size": result.manifest.model.real_vocab_size,
        "padded_vocab_size": result.manifest.model.padded_vocab_size,
        "num_samples": int(result.batch.input_ids.shape[0]),
        "seq_len": int(result.batch.input_ids.shape[1]),
        "active_tokens": int(result.batch.active_mask.sum().item()),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m rl_engine.validation.ablation",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)

    dump_parser = commands.add_parser(
        "dump", help="materialize and seal fixed input from a checkpoint and JSONL samples"
    )
    _configure_dump_parser(dump_parser)

    run_parser = commands.add_parser(
        "run", help="score sealed fixed input across ablation configurations"
    )
    run_parser.add_argument("--root", type=Path, required=True, help="artifact store root")
    run_parser.add_argument("--experiment-id", required=True, help="fixed-input experiment id")
    run_parser.add_argument(
        "--engine",
        choices=("vllm-megatron", "reference"),
        default="vllm-megatron",
        help="scorer engine pair",
    )
    run_parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="local HF checkpoint directory (required for --engine reference)",
    )
    _add_matrix_filter_args(run_parser, default_granularity=None)
    run_parser.add_argument(
        "--matrix-config",
        type=Path,
        default=None,
        help="path to an ablation matrix config JSON; mutually exclusive with "
        "--granularity/--no-g5/--cases",
    )
    run_parser.add_argument("--dtype", default="bfloat16", help="model execution dtype")
    run_parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.35,
        help="vLLM GPU memory utilization fraction",
    )
    run_parser.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="vLLM max model length (default: auto max(2048, max_prompt_len + 1))",
    )
    run_parser.add_argument(
        "--python-executable",
        default=None,
        help="Python interpreter for isolated engine worker subprocesses",
    )
    run_parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=600.0,
        help="per-worker subprocess timeout in seconds",
    )
    run_parser.add_argument(
        "--allow-unverified-strict",
        action="store_true",
        help="skip strict readback enforcement in engine scorers (diagnostic only)",
    )
    run_parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="allow executing remote code when engine scorers load model checkpoints",
    )

    report_parser = commands.add_parser(
        "report", help="render the matrix report from sealed attempts"
    )
    report_parser.add_argument("root", type=Path, help="artifact store root")
    report_parser.add_argument("experiment_id", help="the fixed-input experiment id")
    _add_matrix_filter_args(report_parser, default_granularity=None)
    report_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="write matrix_report.json and matrix_report.md here",
    )
    report_parser.add_argument(
        "--clip-epsilon",
        type=float,
        default=DEFAULT_CLIP_EPSILON,
        help="PPO clip epsilon for clip_rate",
    )
    report_parser.add_argument(
        "--tis-cap",
        type=float,
        default=DEFAULT_TIS_CAP,
        help="TIS upper cap for tis_trunc_rate",
    )

    pareto_parser = commands.add_parser(
        "pareto", help="render the deterministic cost-quality Pareto frontier"
    )
    pareto_parser.add_argument("root", type=Path, help="artifact store root")
    pareto_parser.add_argument("experiment_id", help="the fixed-input experiment id")
    _add_matrix_filter_args(pareto_parser, default_granularity=None)
    pareto_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="write pareto_report.json and pareto_report.md here",
    )
    pareto_parser.add_argument(
        "--clip-epsilon",
        type=float,
        default=DEFAULT_CLIP_EPSILON,
        help="PPO clip epsilon for clip_rate",
    )
    pareto_parser.add_argument(
        "--tis-cap",
        type=float,
        default=DEFAULT_TIS_CAP,
        help="TIS upper cap for tis_trunc_rate",
    )
    pareto_parser.add_argument(
        "--quality-metric",
        choices=QUALITY_METRICS,
        default=DEFAULT_QUALITY_METRIC,
        help="quality axis minimized by the Pareto frontier",
    )

    repro_parser = commands.add_parser(
        "reproducibility", help="compare two independent runs of the same matrix"
    )
    repro_parser.add_argument("root_a", type=Path, help="first artifact store root")
    repro_parser.add_argument("root_b", type=Path, help="second artifact store root")
    repro_parser.add_argument("experiment_id", help="the fixed-input experiment id")
    _add_matrix_filter_args(repro_parser, default_granularity=None)
    repro_parser.add_argument(
        "--no-check-readback",
        action="store_true",
        help="skip readback fallback and backend consistency comparison",
    )

    smoke_parser = commands.add_parser(
        "smoke", help="synthetic quick self-check (not dual-engine measurement)"
    )
    smoke_parser.add_argument("--root", type=Path, required=True, help="output root")
    smoke_parser.add_argument("--device", default="cpu", help="torch device for scoring")
    smoke_parser.add_argument("--seed", type=int, default=7, help="smoke seed")
    smoke_parser.add_argument(
        "--granularity",
        choices=("group", "unit"),
        default="unit",
        help="matrix granularity for synthetic smoke",
    )
    smoke_parser.add_argument(
        "--no-repeat",
        action="store_true",
        help="skip the second independent run and the reproducibility check",
    )
    smoke_parser.add_argument(
        "--simulate-divergence",
        action="store_true",
        help="add a deterministic labeled perturbation to non-strict training "
        "scores to exercise the mismatch path; a simulation, never a measurement",
    )
    return parser


def _matrix_granularity(cases: Sequence[AblationCase]) -> str:
    granularities = {case.selection.granularity for case in cases}
    return next(iter(granularities)) if len(granularities) == 1 else "mixed"


def _parse_case_ids(raw_cases: str) -> tuple[str, ...]:
    tokens = [token.strip() for token in raw_cases.split(",")]
    if not tokens or any(not token for token in tokens):
        raise ValueError(f"--cases must be a non-empty comma-separated list; got {raw_cases!r}")
    seen: set[str] = set()
    ordered: list[str] = []
    for token in tokens:
        if token not in seen:
            seen.add(token)
            ordered.append(token)
    return tuple(ordered)


def _select_cases_from_matrix(
    matrix: tuple[AblationCase, ...],
    requested_ids: Optional[tuple[str, ...]],
) -> tuple[AblationCase, ...]:
    if requested_ids is None:
        return matrix
    by_id = {case.case_id: case for case in matrix}
    missing = [case_id for case_id in requested_ids if case_id not in by_id]
    if missing:
        raise ValueError(f"unknown case_id(s): {', '.join(missing)}; available: {', '.join(by_id)}")
    return tuple(by_id[case_id] for case_id in requested_ids)


def _resolve_cases_for_args(
    args: argparse.Namespace,
    *,
    parser: argparse.ArgumentParser,
    stores: Sequence[ArtifactStore] = (),
    experiment_id: str = "",
) -> Optional[tuple[AblationCase, ...]]:
    granularity: Optional[str] = args.granularity
    include_g5 = not args.no_g5
    raw_cases: Optional[str] = args.cases
    if args.no_g5 and granularity == "unit":
        parser.error("--no-g5 is only valid with --granularity group")
    if granularity is None and not args.no_g5 and raw_cases is None:
        return None
    try:
        requested_ids = _parse_case_ids(raw_cases) if raw_cases is not None else None
        if granularity is not None or args.no_g5:
            resolved_granularity = granularity or "group"
            matrix = build_default_matrix(
                granularity=resolved_granularity,
                include_g5=include_g5,
            )
            return _select_cases_from_matrix(matrix, requested_ids)

        manifests = []
        discovered: dict[str, AblationCase] = {}
        for store in stores:
            manifest_path = store.experiment_dir(experiment_id) / MATRIX_MANIFEST_FILENAME
            if manifest_path.exists():
                manifests.append(load_matrix_manifest(store, experiment_id))
            discovered.update(discover_recorded_cases(store, experiment_id))

        if not manifests:
            parser.error(
                "cannot resolve --cases without --granularity or a persisted matrix.json; "
                "specify --granularity"
            )

        first = manifests[0]
        for other in manifests[1:]:
            if (
                other.granularity != first.granularity
                or other.include_g5 != first.include_g5
                or other.case_ids != first.case_ids
            ):
                parser.error(
                    "persisted matrix.json manifests disagree across stores; specify --granularity"
                )

        if first.granularity in ("group", "unit"):
            matrix = build_default_matrix(
                granularity=first.granularity,
                include_g5=first.include_g5,
            )
        else:
            matrix = tuple(discovered[cid] for cid in first.case_ids if cid in discovered)
        return _select_cases_from_matrix(matrix, requested_ids)
    except (ValueError, AblationRunnerError) as exc:
        parser.error(str(exc))


def _build_reference_model(checkpoint_path: Path, *, dtype_name: str) -> Any:
    from transformers import AutoModelForCausalLM

    torch_dtype = parse_score_dtype(dtype_name, error_cls=ValueError)
    return AutoModelForCausalLM.from_pretrained(
        str(checkpoint_path),
        local_files_only=True,
        torch_dtype=torch_dtype,
    ).eval()


def _build_engine_scorers(
    args: argparse.Namespace,
    record: FixedInputRecord,
    *,
    parser: argparse.ArgumentParser,
) -> tuple[Any, Any]:
    try:
        parse_score_dtype(args.dtype, error_cls=ValueError)
    except ValueError as exc:
        parser.error(str(exc))

    if args.engine == "vllm-megatron":
        from rl_engine.validation.ablation.engines import MegatronTrainingScorer, VllmRolloutScorer

        require_strict = not args.allow_unverified_strict
        return (
            VllmRolloutScorer(
                python_executable=args.python_executable,
                timeout_seconds=args.timeout_seconds,
                require_strict_readback=require_strict,
                dtype=args.dtype,
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_model_len=args.max_model_len,
                trust_remote_code=args.trust_remote_code,
            ),
            MegatronTrainingScorer(
                python_executable=args.python_executable,
                timeout_seconds=args.timeout_seconds,
                require_strict_readback=require_strict,
                dtype=args.dtype,
                trust_remote_code=args.trust_remote_code,
            ),
        )

    if args.checkpoint is None:
        parser.error("--engine reference requires --checkpoint")
    resolved_ckpt = Path(args.checkpoint).resolve()
    if not resolved_ckpt.is_dir():
        parser.error(f"--checkpoint directory does not exist: {resolved_ckpt}")
    sealed_ckpt = record.manifest.model.checkpoint_path
    if sealed_ckpt and Path(sealed_ckpt).resolve() != resolved_ckpt:
        parser.error(
            f"--checkpoint ({resolved_ckpt}) does not match sealed checkpoint_path "
            f"({Path(sealed_ckpt).resolve()})"
        )
    try:
        verify_checkpoint_weights(record.manifest)
    except FixedInputError as exc:
        parser.error(f"sealed checkpoint failed weight verification: {exc}")

    score_dtype = parse_score_dtype(record.manifest.probability.score_dtype, error_cls=ValueError)
    model = _build_reference_model(resolved_ckpt, dtype_name=args.dtype)
    return (
        ReferenceTorchScorer(
            side=ScoreSide.ROLLOUT,
            model=model,
            model_id=record.manifest.model.model_id,
            device="cpu",
            temperature=float(record.manifest.probability.temperature),
            score_dtype=score_dtype,
        ),
        ReferenceTorchScorer(
            side=ScoreSide.TRAINING,
            model=model,
            model_id=record.manifest.model.model_id,
            device="cpu",
            temperature=float(record.manifest.probability.temperature),
            score_dtype=score_dtype,
        ),
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "dump":
        summary = _run_dump_args(args)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    if args.command == "run":
        matrix_cases: Optional[tuple[AblationCase, ...]] = None
        if args.matrix_config is not None:
            for flag_name, combined in (
                ("--granularity", args.granularity is not None),
                ("--no-g5", args.no_g5),
                ("--cases", args.cases is not None),
            ):
                if combined:
                    parser.error(f"--matrix-config cannot be combined with {flag_name}")
            try:
                matrix_cases = load_ablation_matrix_config(args.matrix_config)
            except ValueError as exc:
                parser.error(str(exc))
        elif args.granularity is None:
            args.granularity = "group"
        store = ArtifactStore(args.root)
        record = load_fixed_input(store, args.experiment_id)
        if matrix_cases is not None:
            cases: Optional[tuple[AblationCase, ...]] = matrix_cases
            granularity_label = _matrix_granularity(matrix_cases)
        else:
            cases = _resolve_cases_for_args(
                args,
                parser=parser,
                stores=(store,),
                experiment_id=args.experiment_id,
            )
            granularity_label = args.granularity
        rollout_scorer, training_scorer = _build_engine_scorers(args, record, parser=parser)
        results = run_matrix(
            store,
            manifest=record.manifest,
            batch=record.batch,
            rollout_scorer=rollout_scorer,
            training_scorer=training_scorer,
            cases=cases,
        )
        summary = {
            "experiment_id": args.experiment_id,
            "engine": args.engine,
            "granularity": granularity_label,
            "cases": [
                {
                    "case_id": res.case.case_id,
                    "attempt_id": res.attempt_id,
                    "status": res.summary.get("status"),
                    "resumed": res.resumed,
                    "runtime_granularity": res.summary.get("runtime_granularity"),
                    "fallback_detected": res.summary.get("fallback_detected"),
                }
                for res in results
            ],
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    if args.command == "report":
        try:
            validate_report_thresholds(args.clip_epsilon, args.tis_cap)
        except ValueError as exc:
            parser.error(str(exc))
        store = ArtifactStore(args.root)
        cases = _resolve_cases_for_args(
            args,
            parser=parser,
            stores=(store,),
            experiment_id=args.experiment_id,
        )
        try:
            report = build_matrix_report(
                store,
                args.experiment_id,
                cases=cases,
                clip_epsilon=args.clip_epsilon,
                tis_cap=args.tis_cap,
            )
        except (ValueError, AblationReportError) as exc:
            parser.error(str(exc))
        print(render_markdown(report))
        if args.output_dir is not None:
            paths = write_report(report, args.output_dir)
            print(f"wrote {paths['json']} and {paths['markdown']}", file=sys.stderr)
        return 0

    if args.command == "pareto":
        try:
            validate_report_thresholds(args.clip_epsilon, args.tis_cap)
        except ValueError as exc:
            parser.error(str(exc))
        store = ArtifactStore(args.root)
        cases = _resolve_cases_for_args(
            args,
            parser=parser,
            stores=(store,),
            experiment_id=args.experiment_id,
        )
        try:
            report = build_matrix_report(
                store,
                args.experiment_id,
                cases=cases,
                clip_epsilon=args.clip_epsilon,
                tis_cap=args.tis_cap,
            )
            pareto_report = build_pareto_report(report, quality_metric=args.quality_metric)
        except (ValueError, AblationReportError) as exc:
            parser.error(str(exc))
        print(render_pareto_markdown(pareto_report))
        if args.output_dir is not None:
            paths = write_pareto_report(pareto_report, args.output_dir)
            print(f"wrote {paths['json']} and {paths['markdown']}", file=sys.stderr)
        return 0 if any(row.pareto_optimal is not None for row in pareto_report.rows) else 1

    if args.command == "reproducibility":
        store_a = ArtifactStore(args.root_a)
        store_b = ArtifactStore(args.root_b)
        cases = _resolve_cases_for_args(
            args,
            parser=parser,
            stores=(store_a, store_b),
            experiment_id=args.experiment_id,
        )
        repro_report = verify_matrix_reproducibility(
            store_a,
            store_b,
            args.experiment_id,
            cases=cases,
            check_readback=not args.no_check_readback,
        )
        print(json.dumps(repro_report.to_dict(), indent=2, sort_keys=True))
        return 0 if repro_report.reproducible else 1

    result = run_smoke(
        args.root,
        device=args.device,
        seed=args.seed,
        repeat=not args.no_repeat,
        simulate_divergence=args.simulate_divergence,
        granularity=args.granularity,
    )
    print(render_markdown(result.report))
    print(json.dumps(result.summary_dict(), indent=2, sort_keys=True))
    print(f"report directory: {result.output_dir}", file=sys.stderr)
    verdict = result.strict_row_zero and (result.reproducible is None or result.reproducible)
    return 0 if verdict else 1


if __name__ == "__main__":
    raise SystemExit(main())
