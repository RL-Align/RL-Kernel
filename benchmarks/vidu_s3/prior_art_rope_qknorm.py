# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Prior-art probe for RFC #1015 rows 09/10 (reuse rule, RFC #420).

The Vidu 3-axis split-half rotation is a NeoX rotation after a fixed channel
permutation: the first halves of the three axes, then the second halves. The
phase-table columns are already in that order, so 1-D NeoX kernels that take a
per-token cos/sin cache can express it. This runner measures such kernels on
the Vidu Q/K chain ``rope(rms_norm(x, w)) + r_embed[0]``:

* ``ours``: the strict fused kernel;
* ``vllm.fused_qk_norm_rope``: vLLM's fused Q/K RMSNorm + NeoX RoPE (permuted
  channels and weight, positions = token index), identity added in torch;
* ``flashinfer.rmsnorm+rope``: FlashInfer ``rmsnorm`` then
  ``apply_rope_with_cos_sin_cache`` (permuted), identity added in torch;
* ``vllm.rms_norm`` / ``flashinfer.rmsnorm`` alone against the golden norm.

Mini and Pro use the phase tables and the norm of their presets. The library
kernels multiply the bf16 weight in fp32, which is the Mini order, so they have
one path for both variants.

For each it records forward bit equality with the eager golden (which is
bitwise the released chain, see the row-09 gate), the forward error against an
fp64 reference, batch invariance (a token prefix and a head subset computed
alone must give the same bits), and latency. ``fwd_us`` includes the per-call
channel permutation (and vLLM's QKV packing) that these APIs need, not the
constants (positions, cos/sin cache, permuted weight), which are built once per
input shape. Missing libraries are reported as unavailable rather than failing.

usage: python benchmarks/vidu_s3/prior_art_rope_qknorm.py --out prior_art.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import statistics
import sys
import traceback

_HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE.parents[1]), str(_HERE)]

import torch  # noqa: E402

from rl_engine.backends.cuda.vidu_s3 import rope_tables as tables  # noqa: E402
from rl_engine.backends.cuda.vidu_s3.qk_norm_rope import qk_norm_rope  # noqa: E402
from rl_engine.models.vidu_s3.config import preset  # noqa: E402
from rl_engine.reference.vidu_s3 import ops as golden_ops  # noqa: E402
from rl_engine.reference.vidu_s3 import rope as golden  # noqa: E402

BF = torch.bfloat16
EPS = 1e-6
# Channel order that turns the (32, 48, 48) split-half axes into one NeoX rotation.
FIRST = [*range(0, 16), *range(32, 56), *range(80, 104)]
SECOND = [*range(16, 32), *range(56, 80), *range(104, 128)]
PERM = FIRST + SECOND


def timed(fn, iters=30):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1e3)
    return statistics.median(ts)


def golden_chain(x, w, phases, embed, wf32):
    n = golden_ops.rms_norm(x, w, eps=EPS, weight_in_fp32=wf32)
    return golden.apply_rotary(n, phases) + embed[0]


def fp64_chain(x, w, phases, embed):
    x64 = x.double()
    n = x64 * torch.rsqrt(x64.square().mean(-1, keepdim=True) + EPS) * w.double()
    perm = torch.tensor(PERM, device=x.device)
    inv = torch.argsort(perm)
    p = n[..., perm]
    c, s = phases.cos.double()[:, None, :], phases.sin.double()[:, None, :]
    lo, hi = p[..., :64], p[..., 64:]
    rot = torch.cat((lo * c - hi * s, hi * c + lo * s), -1)
    return rot[..., inv] + embed[0].double()


class Constants:
    """What an adapter needs besides ``x``, rebuilt only when the inputs change."""

    def __init__(self):
        self.key = None

    def update(self, w, phases):
        key = (w, phases.cos, phases.sin)
        if self.key is None or any(a is not b for a, b in zip(key, self.key)):
            self.key = key  # keeps the tensors alive, so identity cannot be recycled
            self.perm = torch.tensor(PERM, device=w.device)
            self.inv = torch.argsort(self.perm)
            self.cache = torch.cat((phases.cos, phases.sin), 1).contiguous()
            self.pos = torch.arange(phases.cos.shape[0], device=w.device, dtype=torch.long)
            self.wp = w[self.perm].contiguous()
        return self


def make_vllm():
    from vllm import _custom_ops as vops

    constants = Constants()

    def run(x, w, phases, embed, wf32):
        c = constants.update(w, phases)
        # The op handles Q and K in one call: give each half of the heads.
        t, heads, d = x.shape
        h = heads // 2
        xp = x[..., c.perm]
        qkv = torch.cat((xp, torch.zeros_like(xp[:, :h])), 1).reshape(t, 3 * h * d).contiguous()
        vops.fused_qk_norm_rope(qkv, h, h, h, d, EPS, c.wp, c.wp, c.cache, True, c.pos)
        qk = qkv.reshape(t, 3 * h, d)[:, :heads]
        return qk[..., c.inv] + embed[0]

    def norm(x, w, wf32):
        out = torch.empty_like(x)
        vops.rms_norm(out, x, w, EPS)
        return out

    return run, norm


def make_flashinfer():
    import flashinfer

    constants = Constants()

    def run(x, w, phases, embed, wf32):
        c = constants.update(w, phases)
        t, h, d = x.shape
        n = flashinfer.norm.rmsnorm(x.reshape(-1, d), w, EPS).reshape(t, h, d)
        np_ = n[..., c.perm]
        q, k = (part.reshape(t, h // 2 * d).contiguous() for part in np_.split(h // 2, 1))
        q, k = flashinfer.rope.apply_rope_with_cos_sin_cache(c.pos, q, k, d, c.cache, True)
        qk = torch.cat((q.reshape(t, h // 2, d), k.reshape(t, h // 2, d)), 1)
        return qk[..., c.inv] + embed[0]

    def norm(x, w, wf32):
        t, h, d = x.shape
        return flashinfer.norm.rmsnorm(x.reshape(-1, d), w, EPS).reshape(t, h, d)

    return run, norm


def ours(x, w, phases, embed, wf32):
    return qk_norm_rope(x, w, phases, weight_in_fp32=wf32, r_embed=embed)


def evaluate(name, fn, x, w, phases, embed, wf32, ref, ref64):
    out = fn(x, w, phases, embed, wf32)
    mism = int((out != ref).sum())
    t = x.shape[0]
    cut = t // 2 + 7
    part = golden.RotaryPhases(phases.cos[:cut], phases.sin[:cut], phases.widths)
    prefix = fn(x[:cut].contiguous(), w, part, embed, wf32)
    heads = fn(x[:, 3:5].contiguous(), w, phases, embed, wf32)
    return {
        "impl": name,
        "variant": "mini" if wf32 else "pro",
        # The golden is the reference itself: nothing to compare.
        "bitwise_vs_golden": None if fn is golden_chain else mism == 0,
        "mismatched": mism,
        "numel": out.numel(),
        "max_abs_diff": float((out.float() - ref.float()).abs().max()),
        "rel_err_vs_fp64": float((out.double() - ref64).abs().max() / ref64.abs().max()),
        "bi_token_prefix": bool(torch.equal(prefix, out[:cut])),
        "bi_head_subset": bool(torch.equal(heads, out[:, 3:5])),
        "fwd_us": timed(lambda: fn(x, w, phases, embed, wf32)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = torch.device("cuda")
    gen = torch.Generator().manual_seed(0)
    grid = (3, 60, 104)
    t = math.prod(grid)
    x = (torch.randn(t, 32, 128, generator=gen) * 3 + 0.5).to(BF).to(dev)
    w = (1 + 0.2 * torch.randn(128, generator=gen)).to(BF).to(dev)
    embed = (0.5 * torch.randn(8, 128, generator=gen)).to(BF).to(dev)
    rows, norms = [], []
    impls = {"ours": (ours, None)}
    # FlashInfer's import points Triton at the system ptxas; keep the strict kernels on
    # the ptxas the gates use (unset = Triton's bundled one).
    ptxas = os.environ.get("TRITON_PTXAS_BLACKWELL_PATH")
    for lib, factory in (("vllm", make_vllm), ("flashinfer", make_flashinfer)):
        try:
            impls[lib] = factory()
        except Exception as exc:  # noqa: BLE001 - optional library
            rows.append({"impl": lib, "unavailable": f"{type(exc).__name__}: {exc}"})
    if ptxas is None:
        os.environ.pop("TRITON_PTXAS_BLACKWELL_PATH", None)
    else:
        os.environ["TRITON_PTXAS_BLACKWELL_PATH"] = ptxas
    for variant in ("mini", "pro"):
        numerics = preset(f"avatar-{variant}").numerics
        wf32 = numerics.rmsnorm_weight_in_fp32
        phases = tables.video_rotary((grid,), 16, 128, dev, mode=numerics.rope_mode)
        ref64 = fp64_chain(x, w, phases, embed)
        ref = golden_chain(x, w, phases, embed, wf32)
        golden_entry = evaluate("eager_golden", golden_chain, x, w, phases, embed, wf32, ref, ref64)
        rows.append(golden_entry)
        for name, (run, norm) in impls.items():
            try:
                rows.append(evaluate(name, run, x, w, phases, embed, wf32, ref, ref64))
            except Exception as exc:  # noqa: BLE001
                rows.append({"impl": name, "error": traceback.format_exc(limit=2), "exc": str(exc)})
            if norm is not None:
                try:
                    got = norm(x, w, wf32)
                    want = golden_ops.rms_norm(x, w, eps=EPS, weight_in_fp32=wf32)
                    norms.append(
                        {
                            "impl": f"{name}.rms_norm",
                            "variant": "mini" if wf32 else "pro",
                            "mismatched": int((got != want).sum()),
                            "numel": got.numel(),
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    norms.append({"impl": f"{name}.rms_norm", "error": str(exc)})
        print(json.dumps(rows[-len(impls) - 1 :], indent=1), flush=True)
    report = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "shape": [t, 32, 128],
        "chain": rows,
        "norm_only": norms,
    }
    for mod in ("vllm", "flashinfer"):
        try:
            report[f"{mod}_version"] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            pass
    print(json.dumps(norms, indent=1))
    if args.out:
        pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
