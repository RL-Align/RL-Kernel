# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Check the F4 kernels actually launched on NVIDIA, including backward and paged decode."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import triton

from rl_engine.ops.attention import gated_attention as ops

KERNELS = (
    "fwd_monolithic",
    "bwd_preprocess",
    "bwd_delta",
    "bwd_dq",
    "bwd_dkdv_partial",
    "bwd_combine",
    "check_pages",
    "write_kv_cache",
    "fwd_split_partial",
    "fwd_split_merge",
)


def trace_backend(backend: str, output: Path) -> list[str]:
    length = 513
    kw = dict(device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q = torch.randn(length, 32, 128, **kw)
    k = torch.randn(length, 2, 128, **kw)
    v = torch.randn_like(k, requires_grad=True)
    gate = torch.randn(length, 4096, **kw)
    cu = torch.tensor([0, length], device="cuda", dtype=torch.int32)
    one = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    slots = torch.arange(length, device="cuda")
    pages = (length + 15) // 16
    table = torch.arange(pages, device="cuda", dtype=torch.int32)[None]
    kc = k.new_empty(pages, 16, 2, 128)
    vc = torch.empty_like(kc)

    def run():
        y = ops.global_gated_attention(q, k, v, gate, cu, length, backend=backend)
        torch.autograd.grad(y, (q, k, v, gate), torch.ones_like(y))
        with torch.no_grad():
            ops.write_kv_cache(k, v, kc, vc, slots, backend=backend)
            last = ops.global_gated_attention_paged(
                q[-1:],
                gate[-1:],
                kc,
                vc,
                cu_seqlens_q=one,
                block_table=table,
                seq_lens=cu[1:],
                max_seqlen_q=1,
                backend=backend,
            )
        return y[-1:].detach(), last

    run()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        train, decode = run()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(output / f"f4-{backend}.json"))
    if not torch.equal(train.view(torch.int16), decode.view(torch.int16)):
        raise RuntimeError(f"{backend}: training/decode mismatch")
    names = {e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA}
    prefix = "rlk_gated_attention::" if backend == "cuda" else "_"
    matched = []
    for kernel in KERNELS:
        expected = prefix + kernel + "_kernel"
        hits = [
            name
            for name in names
            if expected in name and (backend == "cuda" or "rlk_gated_attention::" not in name)
        ]
        if not hits:
            raise RuntimeError(f"Missing {expected} in {backend} trace: {sorted(names)}")
        matched.extend(hits)
    return sorted(matched)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    output = parser.parse_args().out
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(501)
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "cuda": torch.version.cuda,
        "kernels": {b: trace_backend(b, output) for b in ("cuda", "triton")},
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
