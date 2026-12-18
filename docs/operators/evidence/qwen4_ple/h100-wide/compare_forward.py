# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Run as a standalone process. Temporarily swaps the projection for paired timings."""

import json
from pathlib import Path
import torch
from benchmarks.operators.embedding.profile_qwen4_ple import (
    controlled,
    paired,
    fixture,
    require_same_bytes,
)
from rl_engine.kernels.ops.cuda.engram import qwen4_ple as ple
from rl_engine.kernels.ops.pytorch.engram.qwen4_ple import PLEWeights
from rl_engine.backends.shared.triton.gemm.det_gemm import _triton_gemm_fp32

new = ple._wide_project


def old(x, w):
    return _triton_gemm_fp32(x, w.t())


def compare(t, seed):
    table, ids, (x, wk, wv, nk, nq, nc, w, s) = fixture("cuda", t, 2048, seed)
    weights = PLEWeights(table, wk, wv, nk, nq, nc, w)
    embed = ple.ple_lookup_cuda(table, ids)

    def run(fn):
        ple._wide_project = fn
        try:
            return ple.ple_forward_cuda(x, ids, weights, (t,), state=s)
        finally:
            ple._wide_project = new

    for weight in (wk, wv):
        require_same_bytes("fp32", (new(embed, weight),), (old(embed, weight),))
    require_same_bytes("out", run(new), run(old))
    return paired({"old": lambda: run(old), "new": lambda: run(new)}, 6, 40)


if __name__ == "__main__":
    with controlled("cuda"), torch.no_grad():
        reports = {}
        for seed in (92314, 92315, 92316):
            for t in (1, 2, 8, 15, 16, 17, 128, 2048):
                q = compare(t, seed)
                reports[f"{seed}-{t}"] = q
                print(seed, t, [round(v["median"]["wall_us"]) for v in q.values()], flush=True)
        Path("forward.json").write_text(json.dumps(reports))
