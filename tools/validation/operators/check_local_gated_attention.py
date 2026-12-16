# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Profile the F3 kernels and compare packed training to windowed SDPA on BF16 inputs."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from benchmarks.operators.attention.benchmark_global_gated_attention import _qkvg, _timed
from rl_engine.contracts.operators.gated_attention import LOCAL_WINDOW, PAGE_SIZE
from rl_engine.ops.attention.local_gated_attention import (
    LocalKVCache,
    local_gated_attention,
    local_gated_attention_paged,
)
from tools.validation.operators.trace_global_gated_attention import KERNELS


def validate(backend, root):
    n = 2561
    q, k, v, g = _qkvg(n, seed=4)
    cu = torch.tensor([0, n], dtype=torch.int32, device=q.device)

    def step():
        xs = [t.detach().requires_grad_() for t in (q, k, v, g)]
        y = local_gated_attention(*xs, cu, n, backend=backend)
        torch.autograd.grad(y, xs, torch.ones_like(y))
        cache = LocalKVCache(device=q.device, backend=backend, max_append=1280)
        parts = [
            cache.append(*(t[start:end] for t in (q, k, v, g)))
            for start, end in ((0, 1280), (1280, 2560), (2560, 2561))
        ]
        assert torch.equal(y.view(torch.int16), torch.cat(parts).view(torch.int16))
        # This cache fits the entire sequence. Replay its last row through
        # the external page-table interface, including device-side validation.
        table = torch.arange((n + PAGE_SIZE - 1) // PAGE_SIZE, device=q.device, dtype=torch.int32)
        replay = local_gated_attention_paged(
            q[-1:],
            g[-1:],
            cache.k,
            cache.v,
            cu_seqlens_q=torch.tensor([0, 1], device=q.device, dtype=torch.int32),
            block_table=table[None],
            seq_lens=cu[1:],
            max_seqlen_q=1,
            backend=backend,
        )
        assert torch.equal(replay.view(torch.int16), y[-1:].view(torch.int16))

    step()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        step()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(root / f"local-{backend}.json"))
    names = {e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA}
    prefix = "rlk_gated_attention::" if backend == "cuda" else "_"
    for kernel in KERNELS:
        assert any(
            prefix + kernel + "_kernel" in name
            and (backend == "cuda" or "rlk_gated_attention::" not in name)
            for name in names
        ), kernel
    return sorted(KERNELS)


def bench(n):
    x = _qkvg(n, seed=3)
    cu = torch.tensor([0, n], dtype=torch.int32, device="cuda")
    dy = torch.randn_like(x[-1])
    pos = torch.arange(n, device="cuda")
    distance = pos[:, None] - pos[None, :]
    mask = (distance >= 0) & (distance < LOCAL_WINDOW)
    row = {"tokens": n}
    for backend in ("cuda", "triton", "sdpa"):

        def step(be=backend):
            q, k, v, g = [t.detach().requires_grad_() for t in x]
            if be == "sdpa":
                out = F.scaled_dot_product_attention(
                    *(t.transpose(0, 1)[None] for t in (q, k, v)), attn_mask=mask, enable_gqa=True
                )
                y = out[0].transpose(0, 1).reshape(n, -1) * torch.sigmoid(g)
            else:
                y = local_gated_attention(q, k, v, g, cu, n, backend=be)
            torch.autograd.grad(y, (q, k, v, g), dy)

        row[backend + "_ms"] = _timed(step, 2, 5)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(42)
    result = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "kernels": {b: validate(b, args.out) for b in ("cuda", "triton")},
        "train": [bench(n) for n in (2048, 4096)],
    }
    (args.out / "summary.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
