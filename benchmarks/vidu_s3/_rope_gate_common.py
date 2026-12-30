# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Shared plumbing for the Vidu S3 RoPE gates (RFC #1015 rows 09/10).

``import_released`` loads the released ``rope`` and RMSNorm modules from a local
``shengshu-ai/Vidu-S3`` clone at run time, for the optional bitwise comparison
against the released kernels. Nothing from that clone is copied into this
repository or into the JSON report.
"""

from __future__ import annotations

import importlib
import json
import os
import pathlib
import platform
import sys
import types
from typing import Any

import torch


class Report:
    def __init__(self, row: str) -> None:
        self.row = row
        self.checks: list[dict[str, Any]] = []

    def bitwise(self, name: str, ours: torch.Tensor, ref: torch.Tensor) -> bool:
        same = ours.shape == ref.shape and ours.dtype == ref.dtype
        equal = bool(same and torch.equal(ours, ref))
        diff = (
            float((ours.float() - ref.float()).abs().max())
            if ours.shape == ref.shape and ours.numel()
            else None
        )
        mism = int((ours != ref).sum()) if same else None
        self.checks.append(
            {
                "check": name,
                "kind": "bitwise",
                "pass": equal,
                "max_abs_diff": diff,
                "mismatched": mism,
                "numel": ref.numel(),
                "dtype": str(ref.dtype),
            }
        )
        print(f"[{'PASS' if equal else 'FAIL'}] {name}: max|d|={diff} mism={mism}", flush=True)
        return equal

    def close(self, name: str, ours: torch.Tensor, ref: torch.Tensor, tol: float, **extra) -> bool:
        if ours.shape != ref.shape:
            return self.flag(name, False, shapes=[list(ours.shape), list(ref.shape)], **extra)
        err = float(
            (ours.double() - ref.double()).abs().max() / ref.double().abs().max().clamp_min(1e-30)
        )
        ok = err <= tol
        self.checks.append(
            {"check": name, "kind": "relative", "pass": ok, "rel_err": err, "tol": tol, **extra}
        )
        print(
            f"[{'PASS' if ok else 'FAIL'}] {name}: rel_err={err:.3e} tol={tol} {extra}", flush=True
        )
        return ok

    def flag(self, name: str, ok: bool, **extra) -> bool:
        self.checks.append({"check": name, "kind": "flag", "pass": bool(ok), **extra})
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {extra}", flush=True)
        return ok

    def write(self, path: str | None, **meta) -> bool:
        passed = bool(self.checks) and all(c["pass"] for c in self.checks)
        dev = torch.cuda.get_device_properties(0)
        out = {
            "row": self.row,
            "all_pass": passed,
            "n_checks": len(self.checks),
            "n_fail": sum(not c["pass"] for c in self.checks),
            "device": dev.name,
            "sm": f"{dev.major}{dev.minor}",
            "torch": torch.__version__,
            "triton": importlib.import_module("triton").__version__,
            "python": platform.python_version(),
            "triton_ptxas_blackwell": os.environ.get("TRITON_PTXAS_BLACKWELL_PATH", "bundled"),
            **meta,
            "checks": self.checks,
        }
        if path:
            pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
            pathlib.Path(path).write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(f"{self.row}: {len(self.checks) - out['n_fail']}/{len(self.checks)} pass", flush=True)
        return passed


def import_released(clone: str) -> types.SimpleNamespace:
    """Released ``rope``/``dense``/``moe`` modules from a local clone (attention libs stubbed)."""
    stubs = (
        ("flash_attn", ("flash_attn_func",)),
        ("sageattention", ("sageattn_qk_int8_pv_fp8_cuda", "sageattn_qk_int8_pv_fp8_cuda_sm90")),
    )
    for name, attrs in stubs:
        module = types.ModuleType(name)
        for attr in attrs:
            setattr(module, attr, None)
        sys.modules.setdefault(name, module)
    package = types.ModuleType("vs3_released")
    package.__path__ = [str(pathlib.Path(clone) / "engine" / "transformer")]
    sys.modules["vs3_released"] = package
    return types.SimpleNamespace(
        rope=importlib.import_module("vs3_released.triton_ops.rope"),
        dense=importlib.import_module("vs3_released.modules.dense"),
        moe=importlib.import_module("vs3_released.modules.moe"),
    )
