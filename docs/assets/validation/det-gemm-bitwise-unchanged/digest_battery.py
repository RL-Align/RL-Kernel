# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Dump SHA digests of det_gemm outputs over a shape battery: python this.py out.json.

Run it against two builds (e.g. before/after a det_gemm kernel change) and `cmp` the files.
"""

import hashlib
import json
import sys

import torch
from rl_engine.backends.extension import _C

out = sys.argv[1]
torch.manual_seed(1234)


def h(t):
    return (
        hashlib.sha256(
            t.cpu().contiguous().view(torch.uint8).numpy().tobytes()
        ).hexdigest()[:16]
        if t.dtype != torch.float32
        else hashlib.sha256(t.cpu().contiguous().numpy().tobytes()).hexdigest()[:16]
    )


R = {}


def r(*s):
    return (torch.randn(*s, device="cuda") * 0.5).bfloat16()


Ms = [1, 8, 25, 100, 128, 129, 256, 1000, 3072, 4096, 8192]
NKs = [
    (12288, 4096),
    (4096, 4096),
    (3072, 4096),
    (4096, 1024),
    (64, 32),
    (128, 64),
    (4096, 14336),
    (96, 4096),
    (4096, 96),
]
for N, K in NKs:
    w = r(N, K)
    wkn = w.t().contiguous()
    for M in Ms:
        if M * max(N, K) > 8192 * 12288:
            continue
        a = r(M, K)
        dc = r(M, N)
        key = f"{M},{N},{K}"
        R[key + ":fwd_rt"] = h(_C.det_gemm_fwd_rhs_transposed(a, w))
        R[key + ":fwd"] = h(_C.det_gemm_fwd(a, wkn))
        R[key + ":da"] = h(_C.det_gemm_da(dc, wkn))
        R[key + ":db_t"] = h(_C.det_gemm_db_transposed(a, dc))
        R[key + ":db"] = h(_C.det_gemm_db(a, dc))
        # offset (misaligned-view) input
        big = r(M + 3, K)
        R[key + ":fwd_rt_view"] = h(_C.det_gemm_fwd_rhs_transposed(big[3:], w))
torch.cuda.synchronize()
json.dump(R, open(out, "w"), indent=0)
print(len(R), "digests")
