# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Attention candidates for the H3 grid (RFC #420 ``cuda_perf_closeout``, step 1).

The grid needs an attention whose forward and input gradients are, at the H3 shape
``[B, S, H, 128]`` BF16, non-causal:

* **repeatable**: the same bytes on every run (forward, dQ, dK, dV);
* **batch invariant**: a sample's bytes do not depend on the other samples of its batch (the
  rollout batches, the training passes do not);
* **head-shard invariant**: a head's bytes do not depend on how many heads share the launch (TP
  runs 56 / tp heads, Ulysses CP 56 / (tp * cp), the canonical run 56);

and should be accurate (error against an FP64 reference not worse than #553's) and fast. This tool
measures every candidate on one GPU and writes a JSON report:

* ``h3_full`` (#553, today's row), through ``ring_attention.local_attention``;
* ``h3_flash`` (#576, Triton); it pins 56 heads, so the 14- and 7-head runs relax that constant
  for the measurement only (the kernels take the head count as a parameter);
* torch SDPA with one backend each (flash, cuDNN, memory-efficient), with and without
  ``torch.use_deterministic_algorithms``;
* FlashAttention 4 (CuTe DSL) as bundled by vLLM, ``deterministic`` off and on, ``num_splits=1``;
* FlexAttention (``torch.compile``d, no score or mask modification).

vLLM's FA2 / FA3 builds are forward only (no backward), so they cannot serve the actor and are
not run; FlashInfer likewise.

    python tools/validation/models/h3_attention_candidates.py --seq 4296 --out <dir>
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import statistics
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

D = 128
SCALE = 1.0 / math.sqrt(D)


# --- candidates: (q, k, v) BSHD BF16 -> BSHD BF16, autograd through q, k, v ------------------


def _h3_full(q, k, v):
    from rl_engine.backends.cuda.model_specific.minimax_h3 import ring_attention as ring

    return ring.local_attention(q, k, v)


def _h3_flash(q, k, v):
    from rl_engine.backends.shared.triton.attention import h3_flash

    # measurement only: the kernels take H as a parameter; the constant is left at this call's
    # head count so that the backward of the same call sees it too, and ``main`` restores it after
    # the candidate's measurement (``_keep_h3_flash_heads``)
    h3_flash.HEADS = q.shape[2]
    return h3_flash.H3FlashAttentionOp()(q, k, v)


@contextlib.contextmanager
def _keep_h3_flash_heads():
    from rl_engine.backends.shared.triton.attention import h3_flash

    before = h3_flash.HEADS
    try:
        yield
    finally:
        h3_flash.HEADS = before


_h3_flash.scope = _keep_h3_flash_heads  # type: ignore[attr-defined]


def _sdpa(backend_name, deterministic):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    backend = getattr(SDPBackend, backend_name)

    def run(q, k, v):
        with sdpa_kernel([backend]):
            out = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=SCALE
            )
        return out.transpose(1, 2)

    # the backward reads the setting too, so ``measure`` holds it over each whole forward and
    # backward (``_deterministic``), not this forward call alone
    run.deterministic_algorithms = deterministic  # type: ignore[attr-defined]
    return run


@contextlib.contextmanager
def _deterministic():
    before = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(before, warn_only=warn)


def _fa4(deterministic):
    def run(q, k, v):
        from vllm.vllm_flash_attn.cute.interface import flash_attn_func

        out = flash_attn_func(
            q, k, v, softmax_scale=SCALE, causal=False, num_splits=1, deterministic=deterministic
        )
        return out[0] if isinstance(out, tuple) else out

    return run


_FLEX = None


def _flex(q, k, v):
    global _FLEX
    if _FLEX is None:
        from torch.nn.attention.flex_attention import flex_attention

        _FLEX = torch.compile(flex_attention, dynamic=False)
    out = _FLEX(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=SCALE)
    return out.transpose(1, 2)


CANDIDATES = {
    "h3_full_553": _h3_full,
    "h3_flash_576": _h3_flash,
    "sdpa_flash": _sdpa("FLASH_ATTENTION", False),
    "sdpa_flash_detalg": _sdpa("FLASH_ATTENTION", True),
    "sdpa_cudnn": _sdpa("CUDNN_ATTENTION", False),
    "sdpa_cudnn_detalg": _sdpa("CUDNN_ATTENTION", True),
    "sdpa_efficient": _sdpa("EFFICIENT_ATTENTION", False),
    "sdpa_efficient_detalg": _sdpa("EFFICIENT_ATTENTION", True),
    "fa4": _fa4(False),
    "fa4_deterministic": _fa4(True),
    "flex": _flex,
}


# --- measurements ----------------------------------------------------------------------------


def _inputs(b, s, h, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def t():
        return torch.randn(b, s, h, D, generator=g, device="cuda").to(torch.bfloat16)

    return t(), t(), t(), t()  # q, k, v, grad_out


def _run(fn, q, k, v, go):
    """Forward and input gradients, all BF16, detached."""

    q, k, v = (x.detach().clone().requires_grad_(True) for x in (q, k, v))
    out = fn(q, k, v)
    out.backward(go)
    return [t.detach() for t in (out, q.grad, k.grad, v.grad)]


def _equal(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def _timed(fn, repeats):
    fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times)


def _fp64(q, k, v, go):
    """FP64 attention and its input gradients, one head at a time: the FP64 scores of every head
    at once are 14 x 2.65 GiB at 18,867 rows, several times over through softmax and backward."""

    parts = []
    for h in range(q.shape[2]):
        qh, kh, vh = (x[:, :, h : h + 1].detach().double().requires_grad_(True) for x in (q, k, v))
        p = (torch.einsum("bshd,bthd->bhst", qh, kh) * SCALE).softmax(-1)
        out = torch.einsum("bhst,bthd->bshd", p, vh)
        out.backward(go[:, :, h : h + 1].double())
        parts.append([t.detach() for t in (out, qh.grad, kh.grad, vh.grad)])
        del p, out
    return [torch.cat(ts, dim=2) for ts in zip(*parts, strict=True)]


def _rel(a, ref):
    a, ref = a.double(), ref.double()
    return float((a - ref).norm() / ref.norm())


def measure(name, fn, seq, heads_full, heads_local, repeats) -> dict:
    r: dict = {"candidate": name}
    q, k, v, go = _inputs(1, seq, heads_full, 11)
    # 1. repeat: three runs, every output byte-equal
    first = _run(fn, q, k, v, go)
    r["repeat_bitwise"] = all(_equal(first, _run(fn, q, k, v, go)) for _ in range(2))
    # 2. head shards: the first `n` heads alone equal the same heads of the full launch
    r["head_shard_bitwise"] = {}
    for n in heads_local:
        part = _run(fn, *(x[:, :, :n].contiguous() for x in (q, k, v, go)))
        r["head_shard_bitwise"][str(n)] = _equal(part, [t[:, :, :n] for t in first])
    # 3. batch: sample 0 of a batch of two equals sample 0 alone (at the smallest local count)
    n = min(heads_local)
    qa, ka, va, goa = (x[:, :, :n].contiguous() for x in (q, k, v, go))
    qb, kb, vb, gob = _inputs(1, seq, n, 23)
    batch = _run(
        fn,
        *(torch.cat([x, y]).contiguous() for x, y in ((qa, qb), (ka, kb), (va, vb), (goa, gob))),
    )
    alone = _run(fn, qa, ka, va, goa)
    r["batch_bitwise"] = _equal([t[:1] for t in batch], alone)
    # 4. accuracy against FP64 and against #553 (n heads)
    ref = _fp64(qa, ka, va, goa)
    r["rel_l2_vs_fp64"] = dict(
        zip(("out", "dq", "dk", "dv"), (_rel(a, b) for a, b in zip(alone, ref)))
    )
    # 5. time and peak memory per local head count (B = 1)
    r["ms"] = {}
    for n in heads_local:
        x = [t[:, :, :n].contiguous() for t in (q, k, v, go)]
        xg = [t.detach().clone().requires_grad_(True) for t in x[:3]]

        def fwd():
            with torch.no_grad():
                fn(*x[:3])

        def fwd_bwd():
            for t in xg:
                t.grad = None
            fn(*xg).backward(x[3])

        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        r["ms"][str(n)] = {
            "forward": _timed(fwd, repeats),
            "forward_backward": _timed(fwd_bwd, repeats),
            "peak_extra_mib": (torch.cuda.max_memory_allocated() - base) / 2**20,
        }
    r["ok"] = True
    return r, alone


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seq", type=int, default=4296)
    ap.add_argument("--heads-full", type=int, default=56)
    ap.add_argument("--heads-local", default="14,7")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--candidates", default=",".join(CANDIDATES))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    heads_local = [int(x) for x in args.heads_local.split(",")]
    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(),
        "capability": torch.cuda.get_device_capability(),
        "seq": args.seq,
        "heads_full": args.heads_full,
        "heads_local": heads_local,
        "candidates": [],
    }
    reference = None
    results = {}
    # the baseline first, so every other candidate is compared with it whatever the order given
    names = sorted(args.candidates.split(","), key=lambda n: n != "h3_full_553")
    for name in names:
        try:
            fn = CANDIDATES[name]
            det = getattr(fn, "deterministic_algorithms", False)
            scope = getattr(fn, "scope", contextlib.nullcontext)
            with scope(), _deterministic() if det else contextlib.nullcontext():
                r, alone = measure(name, fn, args.seq, args.heads_full, heads_local, args.repeats)
            if name == "h3_full_553":
                reference = alone
            if reference is not None:
                r["bitwise_vs_553"] = _equal(alone, reference)
                r["max_abs_vs_553"] = [
                    float((a.float() - b.float()).abs().max()) for a, b in zip(alone, reference)
                ]
        except Exception as e:  # report and go on: an unsupported candidate is a result
            r = {
                "candidate": name,
                "ok": False,
                "error": f"{type(e).__name__}: {e}"[:600],
                "trace": traceback.format_exc()[-2000:],
            }
        torch.cuda.empty_cache()
        results[name] = r
        report["candidates"].append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "trace"}), flush=True)
        (args.out / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
