# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 23: audit of the SageAttention path the released Vidu S3 engine takes.

usage: python benchmarks/vidu_s3/row23_sage_audit.py --out row23.json [--quick]
                [--upstream <Vidu-S3 checkout>]

Run it inside the released engine's environment (``sageattention`` 2.2.0 and ``flash_attn``
importable); it needs no RL-Kernel package and reads no weights. Inputs are random BF16
tensors in the shapes the engine feeds (head_dim 128, 32 heads, one sequence per call).

Sections
--------
``pin``        the capability dispatch of the pinned ``attention.py`` (which kernel at which
               compute capability, with which arguments) and the SageAttention version.
``quantisers`` the INT8 Q / K quantisers against the PyTorch statement in ``sage_reference``,
               bitwise (runs on any GPU that runs Triton): scales and codes, ``smooth_k``,
               partial windows, ragged lengths.
``sharing``    which rows share a scale: changing one Q row changes its 16-row window only;
               K scales and the K mean depend on the whole sequence.
``kernel``     compute capability 9.0 only: the real ``sageattn_qk_int8_pv_fp8_cuda_sm90``
               against fp64: determinism, error against the dequantised-attention bound,
               and the invariances the strict profile needs (rows of Q, appended K / V, one
               sequence vs two concatenated), each *reported*, since Sage is an audit arm.
``baseline``   BF16 ``flash_attn_func`` against fp64 on the same inputs (the strict arm's
               error scale for row 46).

Gated checks: pin, quantiser bit-equality, sharing, determinism of the kernel. Everything
else is reported. A GPU that is not SM90 skips ``kernel`` and says so.
"""

from __future__ import annotations

import os
import re
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import argparse  # noqa: E402
import ast  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import traceback  # noqa: E402
from importlib import metadata  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from benchmarks.vidu_s3 import sage_reference as ref  # noqa: E402
from benchmarks.vidu_s3._gate import Gate  # noqa: E402

H, D = 32, 128

# What the pinned engine does, per compute capability (from ``attention.py``).
EXPECTED_DISPATCH = {
    "(9, 0)": "sageattn_qk_int8_pv_fp8_cuda_sm90 per_thread fp32+fp32 smooth_k=True",
    "(8, 9)": "sageattn_qk_int8_pv_fp8_cuda per_thread fp32+fp32 smooth_k=True smooth_v=False",
    "(12, x)": "sageattn_qk_int8_pv_fp8_cuda per_warp fp32+fp32 smooth_k=True smooth_v=False",
    "(10, 0)/(10, 3)": "flash_attn_func",
}


# (query rows, key rows) of the kernel and baseline sections
SHAPES = [(1024, 1024), (2048, 3072), (4096, 4096), (512, 6000)]


def rand(shape, seed, scale=1.0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16).cuda()


def rel(a: torch.Tensor, exact: torch.Tensor) -> float:
    return ((a.double() - exact).norm() / exact.norm()).item()


# ----------------------------------------------------------------------------- pin


def one_sequence_per_call(source: str) -> bool:
    """True if every attention call in ``source`` adds the batch axis itself (``q[None]``)."""
    calls = [
        n
        for n in ast.walk(ast.parse(source))
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id in ("sage_attention", "flash_attn_func")
    ]

    def adds_batch_axis(arg: ast.expr) -> bool:
        return (
            isinstance(arg, ast.Subscript)
            and isinstance(arg.slice, ast.Constant)
            and arg.slice.value is None
        )

    return bool(calls) and all(
        len(c.args) == 3 and all(adds_batch_axis(a) for a in c.args) for c in calls
    )


def pin_section(gate: Gate, upstream: str | None) -> dict[str, Any]:
    info: dict[str, Any] = {}
    try:
        info["sageattention"] = metadata.version("sageattention")
    except metadata.PackageNotFoundError:
        info["sageattention"] = None
    gate.flag(
        "pin.sageattention_2_2_0", info["sageattention"] == "2.2.0", got=info["sageattention"]
    )
    if upstream:
        modules = pathlib.Path(upstream) / "engine/transformer/modules"
        text = (modules / "attention.py").read_text()
        checks = {
            "sm90_per_thread": bool(
                re.search(
                    r"capability == \(9, 0\):\s+return sageattn_qk_int8_pv_fp8_cuda_sm90\(.*?"
                    r'qk_quant_gran="per_thread", pv_accum_dtype="fp32\+fp32", smooth_k=True',
                    text,
                    re.S,
                )
            ),
            "sm89_per_thread": 'granularity = "per_thread" if capability == (8, 9)' in text,
            "sm12x_per_warp": '"per_warp"' in text and "(12, 0), (12, 1)" in text,
            "sm10x_flash": "capability in ((10, 0), (10, 3))" in text and "flash_attn_func" in text,
            # backbone blocks only: the refiner passes its own batch axis (HND layout)
            "batch_one_per_call": all(
                one_sequence_per_call((modules / name).read_text())
                for name in ("dense.py", "moe.py")
            ),
        }
        for k, ok in checks.items():
            gate.flag(f"pin.dispatch.{k}", ok)
        info["dispatch"] = EXPECTED_DISPATCH
    return info


# ----------------------------------------------------------------------------- quantisers


def quantiser_section(gate: Gate, quick: bool) -> None:
    from sageattention.triton.quant_per_thread import per_thread_int8

    lengths = [64, 128, 200, 1000] if quick else [16, 64, 100, 128, 129, 777, 2048, 4400]
    for n in lengths:
        q, k = rand((1, n, H, D), n), rand((1, n + 37, H, D), n + 1, 3.0)
        km = k.mean(dim=1, keepdim=True)
        qi, qs, ki, ks = per_thread_int8(
            q, k, km, tensor_layout="NHD", BLKQ=64, WARPQ=16, BLKK=128, WARPK=128
        )
        rq, rqs = ref.quant_q_per_thread(q)
        # the kernel allocates scales for whole 64-row blocks; only 16-row windows that
        # exist are written (the tail is uninitialised memory)
        qs = qs[..., : rqs.shape[-1]]
        rk, rks = ref.quant_k_per_thread(ref.smooth_k(k))
        gate.flag(
            f"quant.q.scales.L{n}",
            torch.equal(qs, rqs),
            kind="bitwise",
            mismatched=int((qs != rqs).sum()),
        )
        gate.flag(
            f"quant.q.codes.L{n}",
            torch.equal(qi, rq),
            kind="bitwise",
            mismatched=int((qi != rq).sum()),
            numel=qi.numel(),
        )
        gate.flag(
            f"quant.k.scales.L{n + 37}",
            torch.equal(ks, rks),
            kind="bitwise",
            mismatched=int((ks != rks).sum()),
        )
        gate.flag(
            f"quant.k.codes.L{n + 37}",
            torch.equal(ki, rk),
            kind="bitwise",
            mismatched=int((ki != rk).sum()),
            numel=ki.numel(),
        )


def sharing_section(gate: Gate) -> None:
    from sageattention.triton.quant_per_thread import per_thread_int8

    n = 512

    def codes(q, k):
        km = k.mean(dim=1, keepdim=True)
        return per_thread_int8(
            q, k, km, tensor_layout="NHD", BLKQ=64, WARPQ=16, BLKK=128, WARPK=128
        )

    q, k = rand((1, n, H, D), 1), rand((1, n, H, D), 2)
    qi, qs, ki, ks = codes(q, k)
    # change the largest-magnitude row of window 3 (rows 48..63): only its own thread's scale and
    # codes may move, and only in rows with the same (row mod 8)
    q2 = q.clone()
    r = 50
    q2[0, r] = q2[0, r] * 4
    qi2, qs2, _, _ = codes(q2, k)
    moved_rows = sorted({int(i) for i in (qi2 != qi).any(dim=-1).any(dim=-1).nonzero()[:, 1]})
    window = {rr for rr in range(48, 64) if rr % 8 == r % 8}
    gate.flag(
        "sharing.q_row_change_moves_only_its_thread_group",
        set(moved_rows) <= window and r in moved_rows,
        moved_rows=moved_rows,
        group=sorted(window),
    )
    gate.flag(
        "sharing.q_other_windows_untouched",
        torch.equal(qi2[:, :48], qi[:, :48]) and torch.equal(qi2[:, 64:], qi[:, 64:]),
    )
    # a K row moves the K mean, hence every K code
    k2 = k.clone()
    k2[0, 5] = k2[0, 5] + 1.0
    _, _, ki2, ks2 = codes(q, k2)
    gate.flag(
        "sharing.k_row_change_moves_many_rows",
        int((ki2 != ki).any(dim=-1).any(dim=-1).sum()) > 1,
        rows_changed=int((ki2 != ki).any(dim=-1).any(dim=-1).sum()),
        kind="reported",
        gated=False,
    )
    # two images in one call versus one call each: windows straddle the boundary
    a, b = rand((1, 200, H, D), 3), rand((1, 100, H, D), 4)
    qa, _, _, _ = codes(a, a)
    qb, _, _, _ = codes(b, b)
    qab, _, _, _ = codes(torch.cat([a, b], 1), torch.cat([a, b], 1))
    gate.flag(
        "sharing.two_images_in_one_call_differ_from_two_calls",
        not (torch.equal(qab[:, :200], qa) and torch.equal(qab[:, 200:], qb)),
        kind="reported",
        gated=False,
        note="engine quantises per sequence (one call each); batching sequences changes bytes",
    )


# ----------------------------------------------------------------------------- kernel / baseline


def kernel_section(gate: Gate, quick: bool) -> dict[str, Any]:
    from sageattention import sageattn_qk_int8_pv_fp8_cuda_sm90 as sage

    def call(q, k, v):
        return sage(
            q,
            k,
            v,
            tensor_layout="NHD",
            is_causal=False,
            qk_quant_gran="per_thread",
            pv_accum_dtype="fp32+fp32",
            smooth_k=True,
        )

    out: dict[str, Any] = {}
    shapes = [(1024, 1024)] if quick else SHAPES
    for lq, lkv in shapes:
        q, k, v = (
            rand((1, lq, H, D), lq),
            rand((1, lkv, H, D), lkv + 1),
            rand((1, lkv, H, D), lkv + 2),
        )
        o1, o2 = call(q, k, v), call(q, k, v)
        gate.flag(f"kernel.deterministic.{lq}x{lkv}", torch.equal(o1, o2), kind="deterministic")
        exact = ref.attention_fp64(q, k, v)
        quantised = ref.attention_quantised(q, k, v)
        err = rel(o1, exact)
        out[f"{lq}x{lkv}"] = {
            "sage_rel_l2": err,
            "quantisation_only_rel_l2": rel(quantised, exact),
            "sage_vs_quantised_rel_l2": rel(o1, quantised),
            "bf16_cast_floor_rel_l2": rel(exact.to(torch.bfloat16), exact),
        }
        gate.flag(
            f"kernel.error_vs_fp64.{lq}x{lkv}",
            err < 0.05,
            kind="accuracy",
            rel_l2=err,
            bound=0.05,
            gated=False,
        )
        # invariances (reported)
        half = call(q[:, : lq // 2].contiguous(), k, v)
        gate.flag(
            f"kernel.invariance.q_rows_split.{lq}x{lkv}",
            torch.equal(half, o1[:, : lq // 2]),
            kind="invariant",
            gated=False,
        )
        k2 = torch.cat([k, rand((1, 128, H, D), 9)], 1)
        v2 = torch.cat([v, rand((1, 128, H, D), 10)], 1)
        o3 = call(q, k2, v2)
        gate.flag(
            f"kernel.invariance.kv_appended.{lq}x{lkv}",
            torch.equal(o3, o1),
            kind="invariant",
            gated=False,
        )
    return out


def baseline_section(gate: Gate, quick: bool) -> dict[str, Any]:
    from flash_attn import flash_attn_func

    out: dict[str, Any] = {}
    for lq, lkv in [(1024, 1024)] if quick else SHAPES:
        q, k, v = (
            rand((1, lq, H, D), lq),
            rand((1, lkv, H, D), lkv + 1),
            rand((1, lkv, H, D), lkv + 2),
        )
        o = flash_attn_func(q, k, v, causal=False)
        e = rel(o, ref.attention_fp64(q, k, v))
        out[f"{lq}x{lkv}"] = {"flash_attn_bf16_rel_l2": e}
        gate.flag(
            f"baseline.flash_attn_vs_fp64.{lq}x{lkv}",
            e < 0.01,
            kind="accuracy",
            rel_l2=e,
            gated=False,  # the error scale of the strict arm, reported only
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--upstream", help="released Vidu-S3 checkout (pins the dispatch table)")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("needs a CUDA device")
    torch.backends.cuda.matmul.allow_tf32 = False
    cap = tuple(torch.cuda.get_device_capability())
    gate = Gate("vidu_s3_row23_sage_audit")
    extra: dict[str, Any] = {}
    sections: list[tuple[str, Any]] = [
        ("pin", lambda: extra.update(pin=pin_section(gate, a.upstream))),
        ("quantisers", lambda: quantiser_section(gate, a.quick)),
        ("sharing", lambda: sharing_section(gate)),
        ("baseline", lambda: extra.update(baseline=baseline_section(gate, a.quick))),
    ]
    if cap == (9, 0):
        sections.append(("kernel", lambda: extra.update(kernel=kernel_section(gate, a.quick))))
    else:
        gate.note(f"compute capability {cap}: the SM90 kernel section is skipped (H100 only)")
    for name, fn in sections:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            torch.cuda.synchronize()
            traceback.print_exc()
            gate.flag(f"section.{name}", False, error=f"{type(exc).__name__}: {exc}"[:300])
    report = gate.report()
    report.update(extra)
    report["kernel_section_ran"] = cap == (9, 0)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(f"{gate.name}: gated {report['gated_pass']}/{report['gated']} pass={report['pass']}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
