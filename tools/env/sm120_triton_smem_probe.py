#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Ahead-of-time compile registry-reachable Triton kernels and report their shared memory.

Runs without a GPU: Triton compiles each kernel for an explicit
``GPUTarget("cuda", cc, 32)`` with the bundled ptxas, and the ``shared``
field of the compiled metadata is the exact static + dynamic shared memory
the launch will request on that target. Each entry is compared with the
opt-in budget of the target (``rl_engine.platforms.cuda_arch``), e.g.
101376 B on sm_120. Exit status 1 if any kernel exceeds its budget, 2 if any compile fails
(the fit of that kernel is then unknown, so the run must not look like a pass).

The cases use the launch configuration of the wrapper in
``rl_engine/backends/shared/triton/**`` (block sizes, warps, stages) and
Qwen4-35B-A3B-sized constexprs where a constexpr depends on the shape
(hidden 2048, rotary dim 64 / head dim 256, vocab 248320 is tiled by
``BLOCK_V`` so it does not enter shared memory). Pointer arguments are
specialised as 16-byte aligned, as the runtime launcher does for aligned
tensors, so that Triton pipelines the loads like it does at run time.

    python tools/env/sm120_triton_smem_probe.py               # sm_90,100,103,120
    python tools/env/sm120_triton_smem_probe.py --targets 120
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ.setdefault("RL_KERNEL_LOG_STREAM", "stderr")

import triton  # noqa: E402
from triton.backends.compiler import GPUTarget  # noqa: E402
from triton.compiler import ASTSource  # noqa: E402

from rl_engine.platforms.cuda_arch import make_arch, parse_cc  # noqa: E402

_TRITON = "rl_engine.backends.shared.triton"


def _case(name, module, kernel, ptrs, constexprs, *, num_warps=4, num_stages=3, floats=()):
    return {
        "name": name,
        "module": f"{_TRITON}.{module}",
        "kernel": kernel,
        "ptrs": ptrs,
        "constexprs": constexprs,
        "num_warps": num_warps,
        "num_stages": num_stages,
        "floats": tuple(floats),
    }


CASES: List[Dict[str, Any]] = [
    _case(
        "batch_invariant_logp.fwd (BLOCK_V=1024)",
        "logprob.batch_invariant_logp",
        "_batch_invariant_logp_kernel",
        {"logits_ptr": "bf16", "target_ptr": "i64", "output_ptr": "fp32", "lse_ptr": "fp32"},
        {"ignore_index": -100, "BLOCK_V": 1024},
    ),
    _case(
        "batch_invariant_logp.bwd (BLOCK_V=1024)",
        "logprob.batch_invariant_logp",
        "_batch_invariant_logp_bwd_kernel",
        {
            "logits_ptr": "bf16",
            "target_ptr": "i64",
            "lse_ptr": "fp32",
            "grad_out_ptr": "fp32",
            "grad_logits_ptr": "bf16",
        },
        {"ignore_index": -100, "BLOCK_V": 1024},
    ),
    _case(
        "linear_logp.fwd (32x64x64)",
        "logprob.linear_logp",
        "_linear_logp_fwd_kernel",
        {
            "h_ptr": "bf16",
            "w_ptr": "bf16",
            "b_ptr": "bf16",
            "t_ptr": "i32",
            "logp_ptr": "fp32",
            "lse_ptr": "fp32",
        },
        {"HAS_BIAS": False, "BLOCK_N": 32, "BLOCK_V": 64, "BLOCK_D": 64},
    ),
    _case(
        "linear_logp.det_partial (32x64x64)",
        "logprob.linear_logp",
        "_det_linear_logp_partial_kernel",
        {
            "h_ptr": "bf16",
            "w_ptr": "bf16",
            "b_ptr": "bf16",
            "t_ptr": "fp32",
            "tgt_ptr": "i32",
            "logits_ptr": "fp32",
            "part_max_ptr": "fp32",
            "part_sum_ptr": "fp32",
            "part_zt_ptr": "fp32",
        },
        {
            "HAS_BIAS": False,
            "HAS_TEMP": False,
            "STORE_LOGITS": False,
            "BLOCK_N": 32,
            "BLOCK_V": 64,
            "BLOCK_D": 64,
        },
    ),
    _case(
        "vocab_parallel.tile_stats (BLOCK_V=1024)",
        "logprob.vocab_parallel_logp",
        "_vocab_tile_stats_kernel",
        {"logits_ptr": "bf16", "max_ptr": "fp32", "sum_ptr": "fp32"},
        {"BLOCK_V": 1024},
    ),
    _case(
        "ratio_kl.fwd (BLOCK_V=2048)",
        "loss.ratio_kl",
        "_ratio_kl_fwd_kernel",
        {
            "policy_ptr": "bf16",
            "ref_ptr": "bf16",
            "action_ptr": "i64",
            "mask_ptr": "i32",
            "old_ptr": "fp32",
            "ratio_ptr": "fp32",
            "kl_ptr": "fp32",
            "diff_ptr": "fp32",
            "logz_ptr": "fp32",
        },
        {"BLOCK_V": 2048},
    ),
    _case(
        "rmsnorm.fwd (H=2048)",
        "norm.rmsnorm",
        "_rmsnorm_fwd_kernel",
        {"X": "bf16", "W": "bf16", "Y": "bf16", "RSTD": "fp32"},
        {"T": 0, "H": 2048, "EPS": 1e-6, "BLOCK_H": 2048},
    ),
    _case(
        "rope (rotary dim 64)",
        "rope.rope",
        "_rope_kernel",
        {"x_ptr": "bf16", "cos_ptr": "fp32", "sin_ptr": "fp32", "out_ptr": "bf16"},
        {"SIN_SIGN": 1.0, "HALF": 32},
    ),
    _case(
        "rope (head dim 256)",
        "rope.rope",
        "_rope_kernel",
        {"x_ptr": "bf16", "cos_ptr": "fp32", "sin_ptr": "fp32", "out_ptr": "bf16"},
        {"SIN_SIGN": 1.0, "HALF": 128},
    ),
    _case(
        "swiglu.fwd (BLOCK=1024)",
        "activation.swiglu",
        "_swiglu_fwd_kernel",
        {"gate_ptr": "bf16", "up_ptr": "bf16", "y_ptr": "bf16"},
        {"BLOCK": 1024},
    ),
    _case(
        "det_gemm.tree_leaf (64x64x32, K=2048)",
        "gemm.det_gemm",
        "_det_gemm_tree_leaf_kernel",
        {
            "a_ptr": "bf16",
            "b_ptr": "bf16",
            "workspace_ptr": "fp32",
            "leaf_starts_ptr": "i32",
            "leaf_lengths_ptr": "i32",
            "leaf_nodes_ptr": "i32",
        },
        {
            "N": 2048,
            "K": 2048,
            "stride_am": 2048,
            "stride_ak": 1,
            "stride_bk": 2048,
            "stride_bn": 1,
            "BLOCK_M": 64,
            "BLOCK_N": 64,
            "BLOCK_K": 32,
            "N_FASTEST": False,
        },
    ),
    _case(
        "det_gemm.fp32 (64x64x32)",
        "gemm.det_gemm",
        "_det_gemm_fp32_kernel",
        {"a_ptr": "fp32", "b_ptr": "fp32", "c_ptr": "fp32"},
        {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "PROMOTE_INPUTS": False},
    ),
]


def compile_shared_bytes(case: Dict[str, Any], cc: int) -> int:
    module = importlib.import_module(case["module"])
    fn = getattr(module, case["kernel"])
    params = list(inspect.signature(fn.fn).parameters)
    signature: Dict[str, str] = {}
    attrs: Dict[tuple, list] = {}
    for index, param in enumerate(params):
        if param in case["constexprs"]:
            signature[param] = "constexpr"
        elif param in case["ptrs"]:
            signature[param] = "*" + case["ptrs"][param]
            attrs[(index,)] = [["tt.divisibility", 16]]
        elif param in case["floats"]:
            signature[param] = "fp32"
        else:
            signature[param] = "i32"
    constexprs = {(params.index(k),): v for k, v in case["constexprs"].items()}
    src = ASTSource(fn, signature, constexprs=constexprs, attrs=attrs)
    compiled = triton.compile(
        src,
        target=GPUTarget("cuda", cc, 32),
        options={"num_warps": case["num_warps"], "num_stages": case["num_stages"]},
    )
    return int(compiled.metadata.shared)


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--targets", default="90,100,103,120", help="comma-separated compute capabilities"
    )
    parser.add_argument("--filter", default="", help="only cases whose name contains this")
    args = parser.parse_args(argv)
    targets = [parse_cc(t) for t in args.targets.split(",") if t.strip()]
    rows = []
    over = False
    errored = False
    for case in CASES:
        if args.filter and args.filter not in case["name"]:
            continue
        row: Dict[str, Any] = {
            "kernel": case["name"],
            "num_warps": case["num_warps"],
            "num_stages": case["num_stages"],
        }
        for major, minor in targets:
            arch = make_arch(major, minor)
            try:
                shared = compile_shared_bytes(case, arch.cc)
                fits = shared <= arch.max_smem_optin_bytes
                over |= not fits
                row[arch.sm] = {
                    "shared_bytes": shared,
                    "budget_bytes": arch.max_smem_optin_bytes,
                    "fits": fits,
                }
            except Exception as exc:  # report, do not hide, compile failures
                errored = True
                last_line = (str(exc).splitlines() or [""])[-1]
                row[arch.sm] = {"error": f"{type(exc).__name__}: {last_line}"}
        rows.append(row)
    print(json.dumps({"triton": triton.__version__, "kernels": rows}, indent=2))
    if errored:
        return 2
    return 1 if over else 0


if __name__ == "__main__":
    sys.exit(main())
