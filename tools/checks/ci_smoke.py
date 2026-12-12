# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CI smoke check for the compiled CUDA extension (``rl_engine._C``).

Exits non-zero with a clear message when either failure mode from issue #191
occurs, so GPU CI cannot pass while silently running only native fallbacks:

  * Bug A - the extension did not build at all (e.g. PEP 517 build isolation hid
    torch from ``setup.py``), so ``from rl_engine import _C`` raises ImportError.
  * Bug B - the extension built for the wrong GPU architecture; the import
    succeeds (``dlopen`` does not check arch) but the first kernel launch raises
    ``cudaErrorNoKernelImageForDevice`` once the stream is synchronized.

Uses only ``fused_logp`` - the op registered unconditionally in ``csrc/bindings/ops.cpp`` -
so it does not require ``KERNEL_ALIGN_FORCE_SM90=1`` / a Hopper build.

``--miles`` additionally checks the Miles training/rollout environment: the
expected device architecture (``--expect-sm 9.0``, ``sm_90`` or ``90``), the
interpreter and extension actually in use, and that the Miles, Megatron,
SGLang, Transformer Engine and FLA packages import. Miles mode reports all
check results, including when CUDA is unavailable. The default mode fails fast.
"""
import argparse
import re
import sys
from collections.abc import Sequence
from importlib import import_module
from types import ModuleType

import torch

_MILES_IMPORTS = ("miles", "megatron.core", "sglang", "transformer_engine", "fla")
_DOTTED_SM_PATTERN = re.compile(r"^([1-9]\d*)\.(\d)$", re.ASCII)
_COMPACT_SM_PATTERN = re.compile(r"^([1-9]\d+)$", re.ASCII)


def _normalize_sm(value: str) -> str:
    """Normalize a compute capability to its digits: ``sm_9.0`` and ``90`` both read as 90."""

    text = value.strip().lower()
    if text.startswith("sm_"):
        text = text[3:]
    elif text.startswith("sm"):
        text = text[2:]
    if text.isascii():
        dotted = _DOTTED_SM_PATTERN.fullmatch(text)
        if dotted is not None:
            return f"{dotted.group(1)}{dotted.group(2)}"
        compact = _COMPACT_SM_PATTERN.fullmatch(text)
        if compact is not None:
            return compact.group(1)
    raise ValueError(f"invalid compute capability {value!r}; expected 9.0, sm_90 or 90")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fail-fast smoke check for rl_engine._C.")
    parser.add_argument(
        "--miles",
        action="store_true",
        help="also check the Miles training/rollout environment",
    )
    parser.add_argument(
        "--expect-sm",
        metavar="SM",
        help="expected device capability for --miles: 9.0, sm_90 or 90",
    )
    args = parser.parse_args(argv)
    if args.expect_sm is not None and not args.miles:
        parser.error("--expect-sm requires --miles")
    return args


def _describe_cuda_device() -> tuple[str, str]:
    name = torch.cuda.get_device_name()
    major, minor = torch.cuda.get_device_capability()
    sm = f"sm_{major}{minor}"
    print(f"[smoke] torch: {torch.__version__} (cuda {torch.version.cuda})")
    print(f"[smoke] device: {name}")
    print(f"[smoke] capability: {sm}")
    return name, sm


def _load_miles_extension() -> ModuleType | None:
    try:
        extension = import_module("rl_engine._C")
    except Exception as exc:
        print(
            f"[smoke] FATAL: import rl_engine._C failed: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        extension = None

    package = sys.modules.get("rl_engine")
    if package is not None:
        print(f"[smoke] rl_engine file: {getattr(package, '__file__', None)}")
    if extension is not None:
        print(f"[smoke] _C file: {getattr(extension, '__file__', None)}")
    return extension


def _check_expected_sm(expect_sm: str | None, device: tuple[str, str] | None) -> str:
    if expect_sm is None:
        return "SKIP"
    try:
        expected = f"sm_{_normalize_sm(expect_sm)}"
    except ValueError as exc:
        print(f"[smoke] FATAL: --expect-sm: {exc}", file=sys.stderr)
        return "FAIL"
    if device is None:
        return "SKIP"

    name, actual = device
    print(f"[smoke] expected: {expected}")
    if expected != actual:
        print(
            f"[smoke] FATAL: expected {expected} but device is {actual} ({name})", file=sys.stderr
        )
        return "FAIL"
    return "PASS"


def _check_miles_imports() -> bool:
    passed = True
    for name in _MILES_IMPORTS:
        try:
            module = import_module(name)
        except Exception as exc:
            passed = False
            print(
                f"[smoke] FATAL: import {name} failed: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
        else:
            print(f"[smoke] import {name}: OK ({getattr(module, '__file__', None)})")
    return passed


def _check_fused_logp(extension: ModuleType, sm: str) -> bool:
    """Launch the kernel and synchronize to catch asynchronous CUDA errors."""
    try:
        logits = torch.randn(4, 32, device="cuda", dtype=torch.float32)
        token_ids = torch.randint(0, 32, (4,), device="cuda", dtype=torch.long)
        out = extension.fused_logp(logits, token_ids)
        torch.cuda.synchronize()
        shape = tuple(out.shape)
    except Exception as exc:
        print(
            f"[smoke] FATAL: rl_engine._C built but fused_logp failed to launch on {sm}.\n"
            "        The extension was likely compiled for a different architecture; "
            "set TORCH_CUDA_ARCH_LIST / TARGET_SM to match this GPU.\n"
            f"        Underlying error: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return False

    if shape != (4,):
        print(f"[smoke] FATAL: unexpected fused_logp output shape {shape}", file=sys.stderr)
        return False

    print(f"[smoke] OK: rl_engine._C built and fused_logp ran on {sm}.")
    return True


def _run_miles_smoke(expect_sm: str | None) -> int:
    print(f"[smoke] python: {sys.executable}")
    print(f"[smoke] prefix: {sys.prefix}")
    print(f"[smoke] torch file: {torch.__file__}")

    device = None
    if torch.cuda.is_available():
        try:
            device = _describe_cuda_device()
        except Exception as exc:
            print(
                f"[smoke] FATAL: CUDA device query failed: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            cuda_status = "FAIL"
        else:
            cuda_status = "PASS"
    else:
        print("[smoke] CUDA is not available in this CI environment", file=sys.stderr)
        cuda_status = "UNAVAILABLE"

    extension = _load_miles_extension()
    extension_status = "PASS" if extension is not None else "FAIL"
    fused_logp_status = "SKIP"
    if extension is not None and device is not None:
        fused_logp_status = "PASS" if _check_fused_logp(extension, device[1]) else "FAIL"

    sm_status = _check_expected_sm(expect_sm, device)
    imports_status = "PASS" if _check_miles_imports() else "FAIL"
    print(
        f"[smoke] summary: cuda={cuda_status} extension={extension_status} "
        f"fused_logp={fused_logp_status} expect-sm={sm_status} miles-imports={imports_status}",
        flush=True,
    )
    if "FAIL" in (cuda_status, extension_status, fused_logp_status, sm_status, imports_status):
        return 1
    return 2 if cuda_status == "UNAVAILABLE" else 0


def _run_default_smoke() -> int:
    if not torch.cuda.is_available():
        print("[smoke] FATAL: CUDA is not available in this CI environment", file=sys.stderr)
        return 2

    _, sm = _describe_cuda_device()
    try:
        from rl_engine import _C
    except ImportError as exc:
        print(
            "[smoke] FATAL: compiled extension rl_engine._C is missing - the CUDA "
            "kernels were not built.\n"
            "        Likely PEP 517 build isolation hid torch from setup.py; install "
            "with `pip install --no-build-isolation -e .`.\n"
            f"        Underlying error: {exc}",
            file=sys.stderr,
        )
        return 1
    print(f"[smoke] _C file: {getattr(_C, '__file__', None)}")
    return 0 if _check_fused_logp(_C, sm) else 1


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.miles:
        return _run_miles_smoke(args.expect_sm)
    return _run_default_smoke()


if __name__ == "__main__":
    sys.exit(main())
