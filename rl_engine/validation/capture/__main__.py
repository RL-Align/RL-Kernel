# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Command-line interface for Task 68 capture validation and comparison."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, NoReturn, Sequence

from rl_engine.validation.capture.artifacts import (
    strict_json_dumps,
    validate_capture_dir,
    write_strict_json,
)
from rl_engine.validation.capture.comparison import compare_captures
from rl_engine.validation.capture.schema import (
    CAPTURE_COMPARE_SCHEMA_VERSION,
    CAPTURE_VALIDATE_SCHEMA_VERSION,
    SYNTHETIC_DISCLAIMER,
    CompareStatus,
)


class _CaptureArgumentError(ValueError):
    pass


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise _CaptureArgumentError(message)


def build_parser() -> argparse.ArgumentParser:
    parser = _ArgumentParser(
        prog="python -m rl_engine.validation.capture",
        description=__doc__,
    )
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate", help="validate one capture directory")
    validate.add_argument("capture_dir", type=Path, help="Capture directory to validate")

    compare = commands.add_parser("compare", help="compare rollout and train captures")
    compare.add_argument("--rollout", type=Path, required=True, help="Rollout capture directory")
    compare.add_argument("--train", type=Path, required=True, help="Train capture directory")
    compare.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    return parser


def _error_type(exc: BaseException) -> str:
    return f"{type(exc).__module__}.{type(exc).__qualname__}"


def _error_payload(schema_version: str, exc: BaseException) -> dict[str, Any]:
    return {
        "schema_version": schema_version,
        "status": CompareStatus.INVALID.value,
        "error_type": _error_type(exc),
        "error": str(exc),
        "disclaimer": SYNTHETIC_DISCLAIMER,
    }


def _emit(payload: dict[str, Any], output: Path | None) -> None:
    if output is None:
        sys.stdout.write(strict_json_dumps(payload) + "\n")
        sys.stdout.flush()
        return
    write_strict_json(output, payload)


def _validate_command(args: argparse.Namespace) -> int:
    try:
        manifest = validate_capture_dir(args.capture_dir)
    except Exception as exc:
        payload = _error_payload(CAPTURE_VALIDATE_SCHEMA_VERSION, exc)
        payload["valid"] = False
        payload["errors"] = [str(exc)]
        try:
            _emit(payload, None)
        except Exception as emit_exc:  # pragma: no cover - stdout is normally writable
            print(f"capture validate output error: {emit_exc}", file=sys.stderr)
            return 2
        print(
            f"capture validate error: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 2

    payload = {
        "schema_version": CAPTURE_VALIDATE_SCHEMA_VERSION,
        "status": "valid",
        "valid": True,
        "capture_id": manifest.capture_id,
        "side": manifest.side.value,
        "route_tag": manifest.route_tag.value,
        "errors": [],
        "disclaimer": SYNTHETIC_DISCLAIMER,
    }
    try:
        _emit(payload, None)
    except Exception as exc:  # pragma: no cover - stdout is normally writable
        print(f"capture validate output error: {exc}", file=sys.stderr)
        return 2
    print(f"capture validate: valid ({manifest.capture_id})", file=sys.stderr)
    return 0


def _compare_command(args: argparse.Namespace) -> int:
    try:
        report = compare_captures(args.rollout, args.train)
    except Exception as exc:
        payload = _error_payload(CAPTURE_COMPARE_SCHEMA_VERSION, exc)
        try:
            _emit(payload, args.output)
        except Exception as write_exc:
            try:
                _emit(_error_payload(CAPTURE_COMPARE_SCHEMA_VERSION, write_exc), None)
            except Exception:  # pragma: no cover - stdout is normally writable
                pass
            print(f"capture compare output error: {write_exc}", file=sys.stderr)
            return 2
        print(f"capture compare error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    try:
        _emit(report, args.output)
    except Exception as exc:
        try:
            _emit(_error_payload(CAPTURE_COMPARE_SCHEMA_VERSION, exc), None)
        except Exception:  # pragma: no cover - stdout is normally writable
            pass
        print(f"capture compare output error: {exc}", file=sys.stderr)
        return 2

    status = report.get("status")
    if status == CompareStatus.PASS.value:
        print("capture compare: pass", file=sys.stderr)
        return 0
    if status == CompareStatus.MISMATCH.value:
        locator = report.get("locator") or {}
        print(
            "capture compare: mismatch at "
            f"tensor={locator.get('tensor_name')} layer={locator.get('layer')} "
            f"token={locator.get('token')} expert={locator.get('expert')} "
            f"slot={locator.get('slot')} flat_index={locator.get('flat_index')}",
            file=sys.stderr,
        )
        return 1
    problems = list(report.get("identity_errors", []))
    problems.extend(report.get("artifact_errors", []))
    anti_copy = report.get("anti_copy") or {}
    problems.extend(anti_copy.get("errors", []))
    detail = "; ".join(problems) if problems else "invalid capture comparison"
    print(f"capture compare: invalid: {detail}", file=sys.stderr)
    return 2


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    try:
        args = build_parser().parse_args(raw_argv)
    except _CaptureArgumentError as exc:
        schema_version = (
            CAPTURE_VALIDATE_SCHEMA_VERSION
            if raw_argv[:1] == ["validate"]
            else CAPTURE_COMPARE_SCHEMA_VERSION
        )
        payload = _error_payload(schema_version, exc)
        try:
            _emit(payload, None)
        except Exception:  # pragma: no cover - stdout is normally writable
            pass
        print(f"capture CLI error: {exc}", file=sys.stderr)
        return 2
    if args.command == "validate":
        return _validate_command(args)
    return _compare_command(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
