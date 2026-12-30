# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 rows 11/12 prior-art survey: batch invariance, accuracy, latency.

Every importable attention implementation that could serve the Vidu S3 joint
attention (non-causal, unmasked, ``Sq != Skv``, BF16, head_dim 128) is run on
the shapes of ``joint_attention_gate.py`` (KV already concatenated) and judged
on the same bitwise dimensions:

* ``repeat``: forward (and backward, if the arm has one) twice;
* ``batch``: the problem at every slot of a batch of 2 and 4 equal-shape decoy
  problems == the batch-of-1 launch (out, and dQ/dK/dV when differentiable);
* ``rows``: the first ``n`` query rows alone == the same rows of the full
  query (out, and dQ), ``n`` in {1, 17, Lq/2+3, Lq-1}.

It also reports max/mean abs error of out and dQ against a float64 reference
and the median forward / forward+backward latency. Arms that do not import or
do not accept the shape report the error instead of a verdict.

Arms: ``fa4_joint`` (this PR: FA4 with the 2-CTA forward held off),
``fa4_default`` (FA4 schedule untouched), ``sdpa_flash`` / ``sdpa_efficient`` /
``sdpa_cudnn`` (torch SDPA backends), ``te_fused`` (Transformer Engine
``DotProductAttention``, cuDNN fused, deterministic), ``flashinfer_single``,
``flashinfer_ragged`` and ``flashinfer_ragged_nosplit`` (FlashInfer prefill,
forward only), ``golden_eager`` (fp32 eager) and ``main_triton_det``
(main's Triton deterministic attention).

Run in an env with Transformer Engine (the prior-art venv) for ``te_fused``;
FlashInfer JIT needs ``ninja`` on PATH.

Usage: ``python benchmarks/vidu_s3/joint_attention_prior_art.py --out prior_art.json``
"""

from __future__ import annotations

import os

# Transformer Engine reads these at import / first call.
os.environ.setdefault("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
os.environ.setdefault("NVTE_FLASH_ATTN", "0")
os.environ.setdefault("NVTE_FUSED_ATTN", "1")

import sys  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import argparse  # noqa: E402
import contextlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import pathlib  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from collections.abc import Callable  # noqa: E402
from dataclasses import dataclass  # noqa: E402

import torch  # noqa: E402

from benchmarks.vidu_s3.joint_attention_gate import make_case  # noqa: E402
from rl_engine.models.vidu_s3 import joint_attention as ja  # noqa: E402
from rl_engine.models.vidu_s3.joint_attention import SCALE, concat_segments  # noqa: E402

BF = torch.bfloat16
Batched = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]  # [B,T,H,D]


@dataclass
class Arm:
    name: str
    fn: Batched
    grad: bool
    batch: bool = True  # accepts B > 1
    source: str = ""


# ----------------------------------------------------------------------------- arms


def _fa4(pinned: bool) -> Batched:
    def fn(q, k, v):
        ctx = ja.single_cta_forward() if pinned else contextlib.nullcontext()
        with ctx:
            return (
                ja.fa4_core()
                .forward_bshd_with_lse(
                    q.contiguous(), k.contiguous(), v.contiguous(), causal=False, scale=SCALE
                )
                .out
            )

    return fn


def _sdpa(backend_name: str) -> Batched:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    backend = getattr(SDPBackend, backend_name)

    def fn(q, k, v):
        with sdpa_kernel([backend]):
            out = torch.nn.functional.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=SCALE
            )
        return out.transpose(1, 2)

    return fn


def _te() -> Batched:
    import transformer_engine.pytorch as te

    modules: dict[int, torch.nn.Module] = {}

    def fn(q, k, v):
        heads = q.shape[2]
        if heads not in modules:
            modules[heads] = te.DotProductAttention(
                heads,
                q.shape[3],
                attn_mask_type="no_mask",
                qkv_format="bshd",
                attention_dropout=0.0,
                softmax_scale=SCALE,
            ).cuda()
        out = modules[heads](q.contiguous(), k.contiguous(), v.contiguous())
        return out.view(q.shape)

    return fn


def _flashinfer_single() -> Batched:
    import flashinfer

    def fn(q, k, v):
        if q.shape[0] != 1:
            raise ValueError("single prefill takes one problem")
        return flashinfer.single_prefill_with_kv_cache(
            q[0], k[0], v[0], causal=False, sm_scale=SCALE
        )[None]

    return fn


def _flashinfer_ragged(disable_split_kv: bool) -> Batched:
    import flashinfer

    workspace = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(workspace, "NHD")
    planned: tuple | None = None

    def fn(q, k, v):
        nonlocal planned
        b, tq, h, d = q.shape
        tk = k.shape[1]
        if planned != (b, tq, tk, h, d):  # one plan per shape, as a serving loop would
            wrapper.plan(
                torch.arange(b + 1, dtype=torch.int32, device="cuda") * tq,
                torch.arange(b + 1, dtype=torch.int32, device="cuda") * tk,
                h,
                h,
                d,
                causal=False,
                sm_scale=SCALE,
                q_data_type=BF,
                disable_split_kv=disable_split_kv,
            )
            planned = (b, tq, tk, h, d)
        out = wrapper.run(q.reshape(b * tq, h, d), k.reshape(b * tk, h, d), v.reshape(b * tk, h, d))
        return out.view(b, tq, h, d)

    return fn


def _golden(q, k, v):
    s = torch.einsum("bthd,bshd->bhts", q.float(), k.float()) * SCALE
    return torch.einsum("bhts,bshd->bthd", s.softmax(-1), v.float()).to(q.dtype)


def _main_triton_det() -> Batched:
    from rl_engine.backends.shared.triton.attention.deterministic_attn import (
        TritonDeterministicAttentionOp,
    )

    op = TritonDeterministicAttentionOp(require_bitwise_libm=False)

    def fn(q, k, v):
        out = op(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=False, scale=SCALE)
        return out.transpose(1, 2)

    return fn


def build_arms(names: list[str]) -> tuple[list[Arm], dict[str, str]]:
    makers: dict[str, Callable[[], Arm]] = {
        "fa4_joint": lambda: Arm("fa4_joint", _fa4(True), True, source="vllm.vllm_flash_attn.cute"),
        "fa4_default": lambda: Arm(
            "fa4_default", _fa4(False), True, source="vllm.vllm_flash_attn.cute"
        ),
        "sdpa_flash": lambda: Arm("sdpa_flash", _sdpa("FLASH_ATTENTION"), True, source="torch"),
        "sdpa_efficient": lambda: Arm(
            "sdpa_efficient", _sdpa("EFFICIENT_ATTENTION"), True, source="torch"
        ),
        "sdpa_cudnn": lambda: Arm("sdpa_cudnn", _sdpa("CUDNN_ATTENTION"), True, source="torch"),
        "te_fused": lambda: Arm("te_fused", _te(), True, source="transformer_engine"),
        # Forward only: TE's deterministic fused backward may have no cuDNN plan.
        "te_fused_fwd": lambda: Arm("te_fused_fwd", _te(), False, source="transformer_engine"),
        "flashinfer_single": lambda: Arm(
            "flashinfer_single", _flashinfer_single(), False, batch=False, source="flashinfer"
        ),
        "flashinfer_ragged": lambda: Arm(
            "flashinfer_ragged", _flashinfer_ragged(False), False, source="flashinfer"
        ),
        "flashinfer_ragged_nosplit": lambda: Arm(
            "flashinfer_ragged_nosplit", _flashinfer_ragged(True), False, source="flashinfer"
        ),
        "golden_eager": lambda: Arm("golden_eager", _golden, True, source="rl_engine (eager fp32)"),
        "main_triton_det": lambda: Arm(
            "main_triton_det", _main_triton_det(), True, source="rl_engine (#147 Triton)"
        ),
    }
    arms, errors = [], {}
    for n in names:
        try:
            arms.append(makers[n]())
        except Exception as exc:
            errors[n] = f"{type(exc).__name__}: {exc}"[:400]
    return arms, errors


# ----------------------------------------------------------------------------- checks


def _eq(a: torch.Tensor | None, b: torch.Tensor | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return a.shape == b.shape and torch.equal(
        a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)
    )


def _run(arm: Arm, q, k, v, grad: bool):
    """Batched [B,T,H,D] forward (+ backward with a fixed dO). Returns (out, dq, dk, dv)."""
    if not grad:
        with torch.no_grad():
            return arm.fn(q, k, v), None, None, None
    q, k, v = (x.detach().clone().requires_grad_(True) for x in (q, k, v))
    out = arm.fn(q, k, v)
    g = torch.Generator(device="cuda").manual_seed(4321)
    do = torch.randn(out.shape[1:], generator=g, device="cuda").to(out.dtype).expand_as(out)
    out.backward(do.contiguous())
    return out.detach(), q.grad, k.grad, v.grad


def _decoys(x: torch.Tensor, size: int, slot: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    parts = [torch.randn(x.shape, generator=g, device="cuda").to(x.dtype) for _ in range(size - 1)]
    parts.insert(slot, x)
    return torch.stack(parts)


def bi_checks(arm: Arm, q, k, v) -> dict:
    grad = arm.grad
    base = _run(arm, q[None], k[None], v[None], grad)
    again = _run(arm, q[None], k[None], v[None], grad)
    res: dict = {"repeat_fwd": _eq(base[0], again[0])}
    if grad:
        res["repeat_bwd"] = all(_eq(a, b) for a, b in zip(base[1:], again[1:]))
    if arm.batch:
        batch = {}
        for size in (2, 4):
            for slot in sorted({0, size // 2, size - 1}):
                r = _run(
                    arm,
                    _decoys(q, size, slot, 11 + size),
                    _decoys(k, size, slot, 12 + size),
                    _decoys(v, size, slot, 13 + size),
                    grad,
                )
                ok = _eq(r[0][slot], base[0][0])
                if grad:
                    ok = ok and all(_eq(a[slot], b[0]) for a, b in zip(r[1:], base[1:]))
                batch[f"B{size}s{slot}"] = ok
        res["batch"] = batch
    rows = {}
    for n in sorted({1, 17, len(q) // 2 + 3, len(q) - 1} & set(range(1, len(q)))):
        r = _run(arm, q[None, :n], k[None], v[None], grad)
        ok = _eq(r[0][0], base[0][0, :n])
        if grad:
            ok = ok and _eq(r[1][0], base[1][0, :n])
        rows[str(n)] = ok
    res["rows"] = rows
    flat = [
        res["repeat_fwd"],
        res.get("repeat_bwd", True),
        *res.get("batch", {}).values(),
        *rows.values(),
    ]
    res["bitwise_all"] = all(flat)
    return res


def accuracy(arm: Arm, q, k, v) -> dict:
    q64, k64, v64 = (x.double().detach().requires_grad_(True) for x in (q, k, v))
    s = torch.einsum("thd,shd->hts", q64, k64) * (1.0 / math.sqrt(q.shape[-1]))
    ref = torch.einsum("hts,shd->thd", s.softmax(-1), v64)
    g = torch.Generator(device="cuda").manual_seed(4321)
    do = torch.randn(ref.shape, generator=g, device="cuda").to(BF)
    out: dict = {}
    if arm.grad:
        ref.backward(do.double())
    o, dq, _, _ = _run(arm, q[None], k[None], v[None], arm.grad)
    err = (o[0].double() - ref.detach()).abs()
    out["out_max_abs_err"], out["out_mean_abs_err"] = err.max().item(), err.mean().item()
    if arm.grad and dq is not None:
        e = (dq[0].double() - q64.grad).abs()
        out["dq_max_abs_err"], out["dq_mean_abs_err"] = e.max().item(), e.mean().item()
    return out


def latency(arm: Arm, q, k, v, reps: int = 20) -> dict:
    def timed(fn: Callable[[], object]) -> float:
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        ts.sort()
        return ts[len(ts) // 2]

    out = {"fwd_ms": timed(lambda: _run(arm, q[None], k[None], v[None], False))}
    if arm.grad:
        out["fwd_bwd_ms"] = timed(lambda: _run(arm, q[None], k[None], v[None], True))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--arms",
        default="fa4_joint,fa4_default,sdpa_flash,sdpa_efficient,sdpa_cudnn,te_fused,"
        "te_fused_fwd,flashinfer_single,flashinfer_ragged,flashinfer_ragged_nosplit,"
        "golden_eager,main_triton_det",
    )
    ap.add_argument("--grids", default="48,330")
    ap.add_argument("--cases", default="pro_video,mini_video,pro_audio,caption_self,refs_per_image")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    arms, errors = build_arms(args.arms.split(","))
    versions: dict[str, str | None] = {}
    for mod in ("vllm", "flashinfer", "transformer_engine"):
        try:
            import importlib.metadata as md

            versions[mod] = md.version({"flashinfer": "flashinfer-python"}.get(mod, mod))
        except Exception:
            versions[mod] = None
    report: dict = {
        "survey": "vidu_s3.joint_attention prior art (RFC #1015 rows 11/12)",
        "device": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "torch": torch.__version__,
        "torch_cudnn": torch.backends.cudnn.version(),
        "python": platform.python_version(),
        "versions": versions,
        "nvte": {k: os.environ[k] for k in os.environ if k.startswith("NVTE_")},
        "arm_errors": errors,
        "arms": {a.name: {"source": a.source, "grad": a.grad, "batch": a.batch} for a in arms},
        "results": [],
    }
    t0 = time.time()
    for hw in [int(x) for x in args.grids.split(",")]:
        for case in args.cases.split(","):
            q, segs = make_case(case, hw, 32, seed=hw * 7 + 3)
            k, v = concat_segments(segs)
            for arm in arms:
                row: dict = {
                    "case": case,
                    "hw": hw,
                    "q_len": len(q),
                    "kv_len": len(k),
                    "arm": arm.name,
                }
                try:
                    row.update(bi_checks(arm, q, k, v))
                    row.update(accuracy(arm, q, k, v))
                    row.update(latency(arm, q, k, v))
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"[:400]
                    row["trace"] = traceback.format_exc()[-1200:]
                report["results"].append(row)
                print(
                    case,
                    hw,
                    arm.name,
                    row.get("bitwise_all", row.get("error", "")[:80]),
                    flush=True,
                )
    report["seconds"] = round(time.time() - t0, 1)
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
