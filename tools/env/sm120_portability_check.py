#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Report which backend the KernelRegistry picks on this GPU for each Qwen4-path op.

GPU mode (a CUDA device is visible): prints the device arch, its shared-memory
opt-in limit (table value and what the driver reports), and for every op type
on the Qwen4-35B-A3B path the backend ``kernel_registry.get_op`` returns plus
the result of a tiny smoke call (shape/finite check only; this is a
"does it launch on this arch" probe, not a numerical acceptance test).
``--no-smoke`` only materialises the backends.

Simulation mode (no GPU, or ``--simulate``): uses ``RL_KERNEL_FORCE_CC`` (or
``--cc``, default 12.0) and reports the cuda candidate lists the registry
would build for that arch, which entries the arch rules filter, and the first
candidate whose module imports here. Nothing is executed.

Output is one JSON document on stdout (``--out`` also writes it to a file).

    python tools/env/sm120_portability_check.py
    RL_KERNEL_FORCE_CC=12.0 python tools/env/sm120_portability_check.py --assume-sm90-build
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
# Keep stdout for the JSON report; RL-Kernel logs go to stderr.
os.environ.setdefault("RL_KERNEL_LOG_STREAM", "stderr")

import torch  # noqa: E402

from rl_engine.platforms import cuda_arch  # noqa: E402
from rl_engine.runtime.registry import KernelRegistry, OpBackend, kernel_registry  # noqa: E402

QWEN4_PATH_OP_TYPES = (
    "embedding",
    "rms_norm",
    "rope",
    "attention",
    "attn",
    "det_gemm",
    "silu",
    "swiglu",
    "lm_head",
    "logp",
    "logp_deterministic",
    "batch_invariant_logp",
    "linear_logp",
)

# Symbols an SM90 build (KERNEL_ALIGN_FORCE_SM90=1, KERNEL_ALIGN_DET_GEMM_SM90=1)
# exports; used by --assume-sm90-build to show what the arch rules remove.
_SM90_BUILD_SYMBOLS = (
    "fused_logp",
    "fused_logp_sm90",
    "fused_linear_logp_sm90",
    "batch_invariant_logp_sm90",
    "embedding_sm90_forward",
    "lm_head_sm90_forward",
    "rope_apply_sm90",
    "deterministic_logp_forward_fp32",
    "deterministic_attention_forward",
    "deterministic_attention_backward",
    "silu_forward",
    "swiglu_forward",
    "det_gemm_fwd",
)


def _smoke_inputs(op_type: str, device: torch.device) -> Optional[Callable[[Any], Any]]:
    bf16 = torch.bfloat16
    gen = torch.Generator(device="cpu").manual_seed(0)

    def rand(*shape, dtype=bf16):
        return torch.randn(*shape, generator=gen).to(device=device, dtype=dtype)

    tokens = torch.tensor([1, 5, 7, 2], device=device)
    calls: Dict[str, Callable[[Any], Any]] = {
        "embedding": lambda op: op(tokens, rand(32, 64)),
        "rms_norm": lambda op: op(rand(4, 64), rand(64)),
        "rope": lambda op: op(rand(1, 2, 4, 64), torch.arange(4, device=device)),
        # head dim 128: the CUDA deterministic attention kernel only takes D=128.
        "attention": lambda op: op(rand(1, 2, 8, 128), rand(1, 2, 8, 128), rand(1, 2, 8, 128)),
        "attn": lambda op: op(rand(1, 8, 2, 64), rand(1, 8, 2, 64), rand(1, 8, 2, 64), causal=True),
        "det_gemm": lambda op: op(rand(16, 64), rand(64, 64)),
        "silu": lambda op: op(rand(4, 64)),
        "swiglu": lambda op: op(rand(4, 64), rand(4, 64)),
        "lm_head": lambda op: op(rand(4, 64), rand(256, 64)),
        "logp": lambda op: op(rand(4, 256), tokens),
        "logp_deterministic": lambda op: op(rand(4, 256), tokens),
        "batch_invariant_logp": lambda op: op(rand(4, 256), tokens),
        "linear_logp": lambda op: op(rand(4, 64), rand(256, 64), tokens),
    }
    return calls.get(op_type)


def _backend_name(registry: KernelRegistry, op: Any) -> Optional[str]:
    for name, instance in registry._instance_cache.items():
        if instance is op:
            return name
    return None


def _summarize(value: Any) -> Dict[str, Any]:
    tensors = value if isinstance(value, (tuple, list)) else (value,)
    out = []
    for tensor in tensors:
        if isinstance(tensor, torch.Tensor):
            finite = bool(torch.isfinite(tensor.float()).all().item()) if tensor.numel() else True
            out.append({"shape": list(tensor.shape), "dtype": str(tensor.dtype), "finite": finite})
    return {"outputs": out}


def _extension_fatbin(arch: Optional[Any]) -> Optional[Dict[str, Any]]:
    """What the fatbin probe reads from rl_engine._C (compare: cuobjdump -lelf)."""

    path = cuda_arch.module_binary_path("rl_engine._C")
    archs = cuda_arch.cuda_binary_archs(path) if path else None
    if archs is None:
        return None
    return {
        "path": path,
        **archs.describe(),
        "runs_on_this_device": archs.runs_on(arch) if arch else None,
    }


def run_gpu(args: argparse.Namespace) -> Dict[str, Any]:
    device = torch.device("cuda", torch.cuda.current_device())
    arch = cuda_arch.current_arch(device)
    props = torch.cuda.get_device_properties(device)
    reported = getattr(props, "shared_memory_per_block_optin", None)
    report: Dict[str, Any] = {
        "mode": "gpu",
        "arch": arch.to_dict() if arch else None,
        "smem": {
            "table_max_optin_bytes": arch.max_smem_optin_bytes if arch else None,
            "device_reported_optin_bytes": reported,
            "consistent": (reported is None or arch is None)
            or int(reported) == arch.max_smem_optin_bytes,
        },
        "registry_arch": kernel_registry.cuda_arch.to_dict() if kernel_registry.cuda_arch else None,
        "extension_fatbin": _extension_fatbin(arch),
        "filtered": kernel_registry.arch_filtered_backends,
        "ops": {},
    }
    for op_type in QWEN4_PATH_OP_TYPES:
        entry: Dict[str, Any] = {
            "candidates": [b.name for b in kernel_registry._priority_map["cuda"].get(op_type, [])]
        }
        try:
            op = kernel_registry.get_op(op_type)
        except Exception as exc:  # no functional backend at all
            entry.update(selected=None, smoke={"status": "no_backend", "error": str(exc)})
            report["ops"][op_type] = entry
            continue
        entry["selected"] = _backend_name(kernel_registry, op) or type(op).__name__
        call = _smoke_inputs(op_type, device)
        if call is None or args.no_smoke:
            entry["smoke"] = {"status": "materialized"}
        else:
            try:
                result = call(op)
                torch.cuda.synchronize(device)
                entry["smoke"] = {"status": "ok", **_summarize(result)}
            except Exception as exc:
                entry["smoke"] = {
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "trace": traceback.format_exc(limit=3) if args.verbose else None,
                }
        report["ops"][op_type] = entry
    report["arch_fallbacks"] = kernel_registry.arch_fallbacks
    return report


class _UngatedRegistry(KernelRegistry):
    """Registry whose cuda lists are the static base lists, whatever the host GPU."""

    def _adjust_priority_for_hardware(self):
        self._arch_filtered = []
        self._cuda_arch = None


def run_simulation(args: argparse.Namespace) -> Dict[str, Any]:
    cc_text = args.cc or os.getenv(cuda_arch.FORCE_CC_ENV) or "12.0"
    major, minor = cuda_arch.parse_cc(cc_text)
    arch = cuda_arch.make_arch(major, minor, source="env")
    extension = None
    if args.assume_sm90_build:
        extension = type("AssumedSM90Build", (), {s: None for s in _SM90_BUILD_SYMBOLS})()
    else:
        try:
            from rl_engine.backends.extension import _C, _EXT_AVAILABLE

            extension = _C if _EXT_AVAILABLE else None
        except ImportError:
            extension = None
    registry = _UngatedRegistry()
    priority, filtered = registry.cuda_candidates_for_arch(
        arch,
        extension=extension,
        sm90_logp_enabled=os.getenv("RL_KERNEL_ENABLE_EXPERIMENTAL_SM90_LOGP") == "1"
        or args.assume_sm90_build,
        binary_probe=cuda_arch.module_binary_runs_on,
    )
    report: Dict[str, Any] = {
        "mode": "simulation",
        "arch": arch.to_dict(),
        "smem": {"table_max_optin_bytes": arch.max_smem_optin_bytes},
        "assumed_extension": (
            "sm90_build"
            if args.assume_sm90_build
            else ("loaded" if extension is not None else "absent")
        ),
        "filtered": filtered,
        "ops": {},
    }
    for op_type in QWEN4_PATH_OP_TYPES:
        candidates = priority.get(op_type, [])
        importable = None
        for backend in candidates:
            try:
                if registry._load_backend(backend) is not None:
                    importable = backend
                    break
            except Exception:
                continue
        report["ops"][op_type] = {
            "candidates": [b.name for b in candidates],
            "first_choice": candidates[0].name if candidates else None,
            "first_importable_here": importable.name if isinstance(importable, OpBackend) else None,
            "smoke": {"status": "skipped (simulation)"},
        }
    return report


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--simulate", action="store_true", help="force simulation mode")
    parser.add_argument("--cc", help="compute capability to simulate (default: env or 12.0)")
    parser.add_argument(
        "--assume-sm90-build",
        action="store_true",
        help="simulate a _C that exports every SM90 entry point (shows what gets filtered)",
    )
    parser.add_argument("--no-smoke", action="store_true", help="GPU mode: materialise only")
    parser.add_argument("--verbose", action="store_true", help="include tracebacks")
    parser.add_argument("--out", help="also write the JSON report to this path")
    args = parser.parse_args(argv)

    simulate = args.simulate or not torch.cuda.is_available() or torch.version.hip is not None
    report = run_simulation(args) if simulate else run_gpu(args)
    text = json.dumps(report, indent=2, sort_keys=False)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
    if not simulate:
        failed = [
            op
            for op, entry in report["ops"].items()
            if entry["smoke"]["status"] not in {"ok", "materialized"}
        ]
        return 1 if failed else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
