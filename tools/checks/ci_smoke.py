# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CI fail-fast smoke check for the compiled CUDA extension (``rl_engine._C``).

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
SGLang, Transformer Engine and FLA packages import. Without ``--miles`` the
behaviour is unchanged.
"""
import argparse
import importlib
import re
import sys
from collections.abc import Sequence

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


def _check_miles_environment(cc: tuple[int, int], expect_sm: str | None) -> int:
    print(f"[smoke] python: {sys.executable}")
    print(f"[smoke] prefix: {sys.prefix}")
    print(f"[smoke] torch file: {torch.__file__}")
    try:
        import rl_engine
    except Exception as exc:
        print(
            f"[smoke] FATAL: import rl_engine failed: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1
    print(f"[smoke] rl_engine file: {getattr(rl_engine, '__file__', None)}")

    if expect_sm is not None:
        try:
            expected = _normalize_sm(expect_sm)
        except ValueError as exc:
            print(f"[smoke] FATAL: --expect-sm: {exc}", file=sys.stderr)
            return 1
        actual = f"{cc[0]}{cc[1]}"
        print(f"[smoke] expected: sm_{expected}")
        if expected != actual:
            print(
                f"[smoke] FATAL: expected sm_{expected} but device is sm_{actual} "
                f"({torch.cuda.get_device_name()})",
                file=sys.stderr,
            )
            return 1

    failed = False
    for name in _MILES_IMPORTS:
        try:
            module = importlib.import_module(name)
        except Exception as exc:
            failed = True
            print(
                f"[smoke] FATAL: import {name} failed: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
        else:
            print(f"[smoke] import {name}: OK ({getattr(module, '__file__', None)})")
    return 1 if failed else 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)

    if not torch.cuda.is_available():
        print("[smoke] FATAL: CUDA is not available in this CI environment", file=sys.stderr)
        return 2

    print(f"[smoke] torch: {torch.__version__} (cuda {torch.version.cuda})")
    print(f"[smoke] device: {torch.cuda.get_device_name()}")
    cc = torch.cuda.get_device_capability()
    print(f"[smoke] capability: sm_{cc[0]}{cc[1]}")

    if args.miles:
        status = _check_miles_environment(cc, args.expect_sm)
        if status:
            return status

    # (1) Import check -> catches Bug A (no .so was compiled at all).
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

    # (2) Real launch + synchronize -> catches Bug B (arch mismatch only surfaces
    #     on launch, asynchronously, so the sync is required to raise it here).
    try:
        logits = torch.randn(4, 32, device="cuda", dtype=torch.float32)
        token_ids = torch.randint(0, 32, (4,), device="cuda", dtype=torch.long)
        out = _C.fused_logp(logits, token_ids)
        torch.cuda.synchronize()
    # Broad on purpose: an arch mismatch raises a CUDA RuntimeError (not ImportError),
    # and any launch failure whatsoever must fail the smoke check loudly.
    except Exception as exc:
        print(
            "[smoke] FATAL: rl_engine._C built but fused_logp failed to launch on "
            f"sm_{cc[0]}{cc[1]}.\n"
            "        The extension was likely compiled for a different architecture; "
            "set TORCH_CUDA_ARCH_LIST / TARGET_SM to match this GPU.\n"
            f"        Underlying error: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1

    if tuple(out.shape) != (4,):
        print(
            f"[smoke] FATAL: unexpected fused_logp output shape {tuple(out.shape)}", file=sys.stderr
        )
        return 1

    print(f"[smoke] OK: rl_engine._C built and fused_logp ran on sm_{cc[0]}{cc[1]}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
