# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 rows 11/12 gate: Vidu S3 joint attention on the strict FA4 core.

Standalone (B200 and H100): writes one JSON report. For each Vidu S3 attention
shape (Pro video / audio, Mini video, caption self, reference per image) at two
grids it checks, bit for bit:

* ``repeat``: forward and backward twice give the same bytes;
* ``segments``: pre-concatenated buffer == variant segment list == a finer
  physical split of every segment (forward and trainable-segment grads);
* ``batch``: the problem at slot 0 / middle / last of a batch of 2 and 4
  decoy problems == the unbatched launch (out, dQ, dK, dV);
* ``rows``: the first ``n`` query rows alone == the same rows of the full
  query (out, dQ), for three ``n``;
* ``self_replay``: frozen segments (history, caption, refs) receive no
  gradient; the window's dQ/dK/dV equal the non-detached run's.

It also reports accuracy against a float64 reference and latency for the
strict FA4 joint path, the eager golden (fp32), main's Triton deterministic
attention (materialises ``[B,H,Sq,Skv]``) and SDPA (non-strict reference).
``pass`` covers the bitwise checks only.

Usage: ``python benchmarks/vidu_s3/joint_attention_gate.py --out report.json``
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import pathlib
import platform
import time
from collections.abc import Callable, Iterator, Sequence

import torch
import torch.nn.functional as F

from rl_engine.models.vidu_s3 import joint_attention as ja
from rl_engine.models.vidu_s3.config import NUMERICS
from rl_engine.models.vidu_s3.joint_attention import (
    SCALE,
    BatchPlacement,
    JointAttention,
    concat_segments,
    fa4_attention,
    readback,
)
from rl_engine.reference.vidu_s3 import ops

BF = torch.bfloat16
D = 128


def make_case(name: str, hw: int, heads: int, seed: int) -> tuple[torch.Tensor, list]:
    """Query and named segments with Vidu S3 proportions (19-frame cache, 3-frame chunk)."""
    g = torch.Generator(device="cuda").manual_seed(seed)

    def x(n: int) -> torch.Tensor:
        return torch.randn(n, heads, D, generator=g, device="cuda").to(BF)

    hist_f, audio, caption = 16, 25, 77
    lens = {
        "hist_video": hist_f * hw,
        "hist_audio": 8 + 25 * 5,
        "refs": 3 * hw,
        "video": 3 * hw,
        "audio": audio,
        "caption": caption,
    }
    order = {
        "pro_video": NUMERICS["avatar-pro"].video_kv_order,
        "mini_video": NUMERICS["avatar-mini"].video_kv_order,
        "pro_audio": NUMERICS["avatar-pro"].audio_kv_order,
        "caption_self": ("caption",),
        "refs_per_image": ("refs",),
    }[name]
    q_len = {
        "pro_video": 3 * hw,
        "mini_video": 3 * hw,
        "pro_audio": audio,
        "caption_self": caption,
        "refs_per_image": hw,
    }[name]
    segs = [(n, x(lens[n]), x(lens[n])) for n in order]
    return x(q_len), segs


def run(
    q: torch.Tensor, segs: list, *, attn: Callable, trainable: Sequence[str] | None = None
) -> tuple[torch.Tensor, dict[str, torch.Tensor | None]]:
    """Forward + backward with a fixed upstream gradient; returns (out, grads)."""
    trainable = [n for n, _, _ in segs] if trainable is None else list(trainable)
    q = q.detach().clone().requires_grad_(True)
    leaves = []
    for n, k, v in segs:
        req = n in trainable
        leaves.append(
            (n, k.detach().clone().requires_grad_(req), v.detach().clone().requires_grad_(req))
        )
    out = attn(q, leaves)
    g = torch.Generator(device="cuda").manual_seed(1234)
    do = torch.randn(out.shape, generator=g, device="cuda").to(out.dtype)
    out.backward(do)
    grads: dict[str, torch.Tensor | None] = {"q": q.grad}
    for n, k, v in leaves:
        grads[f"{n}.k"], grads[f"{n}.v"] = k.grad, v.grad
    return out.detach(), grads


def same(a: torch.Tensor | None, b: torch.Tensor | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return a.shape == b.shape and torch.equal(a.view(torch.int16), b.view(torch.int16))


def same_all(r1: tuple, r2: tuple, keys: Sequence[str] | None = None) -> bool:
    (o1, g1), (o2, g2) = r1, r2
    keys = list(g1) if keys is None else keys
    return same(o1, o2) and all(same(g1.get(k), g2.get(k)) for k in keys)


@contextlib.contextmanager
def unpinned_forward() -> Iterator[None]:
    """Let FA4 pick its 2-CTA forward again (diagnostic arm only)."""
    saved = ja.single_cta_forward
    ja.single_cta_forward = contextlib.nullcontext  # type: ignore[assignment]
    try:
        yield
    finally:
        ja.single_cta_forward = saved


def split_finer(segs: list, pieces: int = 3) -> list:
    """Physically split every segment into ``pieces`` chunks (logical KV unchanged)."""
    out = []
    for n, k, v in segs:
        cuts = [len(k) * i // pieces for i in range(pieces + 1)]
        for i in range(pieces):
            s, e = cuts[i], cuts[i + 1]
            if e > s:
                out.append((f"{n}#{i}", k[s:e], v[s:e]))
    return out


def check_case(name: str, hw: int, heads: int) -> dict:
    q, segs = make_case(name, hw, heads, seed=hw * 31 + heads)
    strict = JointAttention("fa4")  # no order check: finer splits rename segments
    base = run(q, segs, attn=strict)
    res: dict = {"case": name, "hw": hw, "heads": heads, "q_len": len(q)}
    res["kv_len"] = sum(len(k) for _, k, _ in segs)
    res["repeat"] = same_all(base, run(q, segs, attn=strict))

    # segments: buffer vs list vs finer split (compare out, dQ and the concatenated grads)
    k_buf, v_buf = concat_segments(segs)
    buf = run(q, [("kv", k_buf, v_buf)], attn=strict)
    fine_segs = split_finer(segs)
    fine = run(q, fine_segs, attn=strict)

    def cat_grads(r: tuple, names: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        gr = r[1]
        return (
            torch.cat([gr[f"{n}.k"] for n in names]),
            torch.cat([gr[f"{n}.v"] for n in names]),
        )

    names = [n for n, _, _ in segs]
    fine_names = [n for n, _, _ in fine_segs]
    gk, gv = cat_grads(base, names)
    fk, fv = cat_grads(fine, fine_names)
    res["segments"] = (
        same(base[0], buf[0])
        and same(base[0], fine[0])
        and same(base[1]["q"], buf[1]["q"])
        and same(base[1]["q"], fine[1]["q"])
        and same(gk, buf[1]["kv.k"])
        and same(gv, buf[1]["kv.v"])
        and same(gk, fk)
        and same(gv, fv)
    )

    # batch placement
    batch = {}
    for size in (2, 4):
        for slot in sorted({0, size // 2, size - 1}):
            placed = JointAttention("fa4", placement=BatchPlacement(size, slot, seed=size))
            batch[f"B{size}s{slot}"] = same_all(base, run(q, segs, attn=placed))
    res["batch"] = batch

    # row independence (out and dQ of the first n rows)
    rows = {}
    for n in sorted({1, 17, len(q) // 2 + 3} & set(range(1, len(q) + 1))):
        sub = run(q[:n], segs, attn=strict)
        rows[str(n)] = same(sub[0], base[0][:n]) and same(sub[1]["q"], base[1]["q"][:n])
    res["rows"] = rows
    # diagnostic (not gated): the same check with FA4's default 2-CTA forward switch
    with unpinned_forward():
        full = run(q, segs, attn=strict)
        res["rows_fa4_default_schedule"] = {
            n: same(run(q[: int(n)], segs, attn=strict)[0], full[0][: int(n)]) for n in rows
        }

    # Self-Replay grad routing
    if name in ("pro_video", "mini_video", "pro_audio"):
        replay = JointAttention("fa4", self_replay=True)
        window = [n for n in names if n not in replay.frozen]
        # leaves of frozen segments do require grad here: self_replay must cut them
        r = run(q, segs, attn=replay)
        frozen_none = all(
            r[1][f"{n}.k"] is None and r[1][f"{n}.v"] is None for n in names if n in replay.frozen
        )
        window_eq = same(r[0], base[0]) and all(
            same(r[1][k], base[1][k]) for k in ["q", *(f"{n}.{t}" for n in window for t in "kv")]
        )
        res["self_replay"] = {"frozen_grads_none": frozen_none, "window_grads_equal": window_eq}
    res["pass"] = (
        res["repeat"]
        and res["segments"]
        and all(batch.values())
        and all(rows.values())
        and all(res.get("self_replay", {"ok": True}).values())
    )
    return res


def accuracy_and_latency(name: str, hw: int, heads: int, with_det: bool) -> dict:
    q, segs = make_case(name, hw, heads, seed=7)
    k, v = concat_segments(segs)
    scale64 = 1.0 / math.sqrt(D)
    s = torch.einsum("thd,shd->hts", q.double(), k.double()) * scale64
    ref = torch.einsum("hts,shd->thd", s.softmax(-1), v.double())

    arms: dict[str, Callable[[], torch.Tensor]] = {
        "fa4_joint": lambda: fa4_attention(q, k, v),
        "golden_eager_fp32": lambda: ops.attention(q, k, v),
        "sdpa": lambda: F.scaled_dot_product_attention(
            q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None], scale=SCALE
        )[0].transpose(0, 1),
    }
    if with_det:
        from rl_engine.backends.shared.triton.attention.deterministic_attn import (
            TritonDeterministicAttentionOp,
        )

        det = TritonDeterministicAttentionOp(require_bitwise_libm=False)
        arms["main_triton_deterministic"] = lambda: det(
            q.transpose(0, 1)[None],
            k.transpose(0, 1)[None],
            v.transpose(0, 1)[None],
            causal=False,
            scale=SCALE,
        )[0].transpose(0, 1)
    out: dict = {"case": name, "hw": hw, "heads": heads, "q_len": len(q), "kv_len": len(k)}
    for arm, fn in arms.items():
        try:
            y = fn()
            err = (y.double() - ref).abs()
            torch.cuda.synchronize()
            for _ in range(2):
                fn()
            torch.cuda.synchronize()
            times = []
            for _ in range(10):
                t0 = time.perf_counter()
                fn()
                torch.cuda.synchronize()
                times.append((time.perf_counter() - t0) * 1e3)
            times.sort()
            out[arm] = {
                "max_abs_err": err.max().item(),
                "mean_abs_err": err.mean().item(),
                "fwd_ms_median": times[len(times) // 2],
            }
        except Exception as exc:  # report, do not hide
            out[arm] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--grids", default="48,330", help="tokens per frame (h*w) to test")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    grids = [int(x) for x in args.grids.split(",")]
    cases = ["pro_video", "mini_video", "pro_audio", "caption_self", "refs_per_image"]
    report: dict = {
        "gate": "vidu_s3.joint_attention (RFC #1015 rows 11/12)",
        "device": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "strict": readback(),
        "checks": [],
        "accuracy_latency": [],
    }
    t0 = time.time()
    for hw in grids:
        for heads in (2, 32):
            for case in cases:
                report["checks"].append(check_case(case, hw, heads))
    for hw in grids:
        for case in ("pro_video", "pro_audio", "caption_self"):
            report["accuracy_latency"].append(
                accuracy_and_latency(case, hw, 32, with_det=hw <= 330)
            )
    report["seconds"] = round(time.time() - t0, 1)
    report["pass"] = all(c["pass"] for c in report["checks"])
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    print(json.dumps({"pass": report["pass"], "checks": len(report["checks"])}))
    for c in report["checks"]:
        if not c["pass"]:
            print("FAIL", json.dumps(c))


if __name__ == "__main__":
    main()
