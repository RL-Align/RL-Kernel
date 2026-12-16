# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Inspect the QW4-15 row fold on gfx950 without loading a GPU."""

import argparse
import hashlib
import inspect
import re
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from rl_engine.backends.rocm.norm import gated_rmsnorm


def _require(condition, message):
    if not condition:
        raise SystemExit(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    _require(
        not any(out.glob("gfx950-ordered-fold-*")),
        f"{out}: lowering artifacts already exist; use a fresh output directory",
    )
    source = Path(inspect.getfile(gated_rmsnorm))
    print(
        "triton",
        triton.__version__,
        "source_sha256",
        hashlib.sha256(source.read_bytes()).hexdigest(),
    )
    kernel = gated_rmsnorm._rmsnorm_gated_dw_fold
    for dtype in ("fp32", "bf16"):
        signature = dict(
            zip(kernel.arg_names, ("*fp32", f"*{dtype}", "i32", "i32", "i32"), strict=True)
        )
        compiled = triton.compile(
            ASTSource(kernel, signature),
            target=GPUTarget("hip", "gfx950", 64),
            options={"num_warps": 1, "enable_fp_fusion": False},
        )
        ir = compiled.asm["llir"]
        additions = re.findall(r"^.* = fadd .*", ir, re.MULTILINE)
        _require(
            additions and all("fadd float " in line for line in additions),
            f"{dtype}: expected FP32 additions without reassociation: {additions}",
        )
        _require(
            "phi float" in ir and "br i1" in ir and "llvm.vector.reduce" not in ir,
            f"{dtype}: expected a loop-carried scalar FP32 fold",
        )
        _require('"denormal-fp-math-f32"="ieee"' in ir, f"{dtype}: expected IEEE FP32 denormals")
        asm = compiled.asm["amdgcn"]
        _require(
            "v_add_f32" in asm and "v_fma_f32" not in asm,
            f"{dtype}: expected ordered FP32 device additions without FMA",
        )
        if dtype == "bf16":
            _require("v_cvt_pk_bf16_f32" in asm, "bf16: expected BF16 conversion")
        for artifact in ("ttir", "llir", "amdgcn", "hsaco"):
            content = compiled.asm[artifact]
            path = out / f"gfx950-ordered-fold-{dtype}.{artifact}"
            path.write_bytes(content if isinstance(content, bytes) else content.encode())
        print(dtype, compiled.hash, "ordered FP32 additions", len(additions))


if __name__ == "__main__":
    main()
