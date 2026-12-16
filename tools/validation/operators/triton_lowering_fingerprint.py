#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Fingerprint how Triton lowers the strict GEMM kernels for a target architecture.

A strict kernel's bytes are fixed by its source only as far as the source fixes the order of the
floating-point operations. What Triton chooses (the instruction behind ``tl.dot``, the tree behind
a ``tl.sum``) can change with the Triton version. This tool makes that visible without the target
GPU: it calls the production wrappers, lets the real JIT specialize and compile each launch for a
forced architecture, and records per launch

* the floating-point instruction mix of the PTX and a SHA-256 of the ordered FP / MMA mnemonics
  (``fp_sequence_sha256``: equal sequences are the tripwire for equal bytes);
* a SHA-256 of the PTX with comments, ``.version``, ``.target`` and debug lines removed;
* the launch options, and whether ``enable_fp_fusion=False`` was passed.

    # one environment (one torch / Triton build); no kernel is launched and no GPU memory is used
    python tools/validation/operators/triton_lowering_fingerprint.py emit --arch 90 --arch 100 \\
        --out fp-<env>.json
    # two environments, or base against head
    python tools/validation/operators/triton_lowering_fingerprint.py diff fp-a.json fp-b.json
    # launch every entry as lowered for --arch on the local GPU and record output digests
    python tools/validation/operators/triton_lowering_fingerprint.py emit --arch 90 --execute \\
        --out run-<env>.json

``--execute`` with a foreign ``--arch`` keeps the foreign PTX and only assembles it for the local
GPU. Every FP instruction in these kernels carries an explicit rounding mode, which the assembler
may neither contract nor reorder, so the bytes are the target's. It fails (and says so per entry)
for PTX that uses an instruction the local GPU does not have, such as ``wgmma`` on SM100.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import pathlib
import re
import sys
import tempfile
import traceback
from collections import Counter
from collections.abc import Callable, Iterator
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCHEMA = "triton-lowering-fingerprint-v1"
BASELINE = pathlib.Path(__file__).with_name("triton_lowering_baseline.json")
_FP_BASES = frozenset(
    {"fma", "add", "sub", "mul", "div", "neg", "abs", "min", "max", "sqrt", "rsqrt", "rcp"}
)
_FP_TYPE = re.compile(r"^(?:b?f16|f32|f64)(?:x\d+)?$")  # f32x2: SM100's packed pairs
_MACHINE = ("mma.sync", "wgmma.", "tcgen05.", "shfl.sync")
_DROP = ("//", ".version", ".target", ".loc", ".file")
_ABSENT = object()

# --- PTX fingerprint -----------------------------------------------------------------------------


def fp_tokens(ptx: str) -> list[str]:
    """The ordered floating-point, conversion, tensor-core and shuffle mnemonics of a PTX text."""

    out = []
    for line in ptx.splitlines():
        parts = line.split()
        if parts and parts[0].startswith("@"):  # a predicated instruction: "@%p1 fma.rn.f32 ..."
            parts = parts[1:]
        if not parts:
            continue
        token = parts[0].rstrip(";")
        pieces = token.split(".")
        if token.startswith(_MACHINE):
            out.append(token)
        elif pieces[0] in _FP_BASES or pieces[0] == "cvt":
            if any(_FP_TYPE.match(piece) for piece in pieces[1:]):
                out.append(token)
    return out


def fingerprint(ptx: str) -> dict[str, Any]:
    tokens = fp_tokens(ptx)
    body = []
    for line in ptx.splitlines():
        text = line.split("//", 1)[0].strip()
        if text and not line.lstrip().startswith(_DROP):
            body.append(" ".join(text.split()))
    target = next((line.strip() for line in ptx.splitlines() if line.startswith(".target")), None)
    return {
        "target": target,
        "mix": dict(sorted(Counter(tokens).items())),
        "fp_sequence_sha256": hashlib.sha256("\n".join(tokens).encode()).hexdigest(),
        "ptx_sha256": hashlib.sha256("\n".join(body).encode()).hexdigest(),
    }


def mix_count(mix: dict[str, int], prefix: str) -> int:
    return sum(n for token, n in mix.items() if token.startswith(prefix))


# --- capture -------------------------------------------------------------------------------------


@contextlib.contextmanager
def lowering(arch: int | None, *, execute: bool = False) -> Iterator[list[dict[str, Any]]]:
    """Record every Triton launch made inside the block, compiled for ``arch``.

    Without ``execute`` each launch is compiled and not run, and Triton never touches the device.
    Kernels compiled inside the block are dropped from the in-process cache on exit, so later
    launches in the same process compile for the real device again. The tree GEMM's plan cache
    is restored too: a compile-only call holds CPU tensors, and the plan it builds would
    otherwise be cached under the current CUDA device and handed to later real launches.
    """

    from triton.backends.compiler import GPUTarget
    from triton.runtime import driver
    from triton.runtime.jit import JITFunction

    from rl_engine.backends.shared.triton.gemm import det_gemm

    with det_gemm._TREE_PLAN_LOCK:
        tree_plans = dict(det_gemm._TREE_PLANS)
    drv = driver.active
    records: list[dict[str, Any]] = []
    touched: list[Any] = []
    patched: dict[str, Any] = {}

    def patch(name: str, value: Any) -> None:
        patched[name] = drv.__dict__.get(name, _ABSENT)
        setattr(drv, name, value)

    if arch is not None:
        patch("get_current_target", lambda: GPUTarget("cuda", arch, 32))
    if not execute:
        patch("get_current_device", lambda: 0)
        patch("get_current_stream", lambda device: 0)
    original_run = JITFunction.run
    restore_cubin = _assemble_for_local_gpu(arch) if execute and arch is not None else None

    def run(self: Any, *args: Any, grid: Any, warmup: bool, **kwargs: Any) -> Any:
        if not any(self is seen for seen in touched):
            touched.append(self)
            self.device_caches.clear()  # an earlier compile fixed this function's target
        kernel = original_run(self, *args, grid=grid, warmup=warmup or not execute, **kwargs)
        options = {
            key: value if isinstance(value, bool | int | str | type(None)) else repr(value)
            for key, value in kwargs.items()
        }
        records.append(
            {
                "kernel": self.fn.__name__,
                "options": options,
                "fp_fusion_disabled": kwargs.get("enable_fp_fusion") is False,
                "num_warps": int(kernel.metadata.num_warps),
                **fingerprint(kernel.asm["ptx"]),
            }
        )
        return kernel

    JITFunction.run = run
    try:
        yield records
    finally:
        JITFunction.run = original_run
        if restore_cubin is not None:
            restore_cubin()
        for name, previous in patched.items():
            if previous is _ABSENT:
                drv.__dict__.pop(name, None)
            else:
                setattr(drv, name, previous)
        for fn in touched:
            fn.device_caches.clear()
        with det_gemm._TREE_PLAN_LOCK:
            det_gemm._TREE_PLANS.clear()
            det_gemm._TREE_PLANS.update(tree_plans)


def _assemble_for_local_gpu(arch: int) -> Callable[[], None] | None:
    """For a foreign ``arch``: keep its PTX, assemble the cubin for the local GPU."""

    import torch
    from triton.backends.nvidia.compiler import CUDABackend

    major, minor = torch.cuda.get_device_capability()
    local = major * 10 + minor
    if local == arch:
        return None
    original = CUDABackend.make_cubin

    def make_cubin(self: Any, src: str, metadata: Any, opt: Any, capability: int) -> Any:
        src = re.sub(r"^\.target sm_\d+", f".target sm_{local}", src, flags=re.MULTILINE)
        return original(self, src, metadata, opt, local)

    CUDABackend.make_cubin = make_cubin

    def restore() -> None:
        CUDABackend.make_cubin = original

    return restore


# --- entries: the production wrappers on fixed shapes --------------------------------------------


def entries() -> dict[str, Callable[[Callable[..., Any]], Any]]:
    """name -> call(draw) -> output tensor. ``draw(shape, seed, dtype, scale)`` makes an operand."""

    import torch

    from rl_engine.backends.cuda.gemm.h3_projection_fp32 import FixedFP32Backend as ProjectionMMA
    from rl_engine.backends.shared.triton.gemm import det_gemm as dg
    from rl_engine.backends.shared.triton.gemm import h3_projection as hp
    from rl_engine.backends.shared.triton.gemm import video_input_projection_fp32 as vin
    from rl_engine.backends.shared.triton.gemm import video_output_projection_fp32 as vout
    from rl_engine.backends.shared.triton.gemm.h3_down_fp32_backend import (
        FixedFP32Backend as DownMMA,
    )

    hidden, patch, bf16, fp32 = 5376, 96, torch.bfloat16, torch.float32
    table: dict[str, Callable[[Callable[..., Any]], Any]] = {
        # FP32 operands, 128-term K chunks, then the in-order compensated merge
        "fp32_chunk.head_forward": lambda d: vout.projection_gemm_fp32(
            d((4096, hidden), 1), d((hidden, patch), 2, scale=hidden**-0.5)
        ),
        "fp32_chunk.ragged_rows": lambda d: vout.projection_gemm_fp32(
            d((65, hidden), 3), d((hidden, patch), 2, scale=hidden**-0.5)
        ),
        "fp32_chunk.weight_gradient": lambda d: vout.projection_gemm_fp32(
            d((patch, 4096), 4), d((4096, hidden), 5, scale=hidden**-0.5)
        ),
        "fp32_chunk.default_tile": lambda d: dg._triton_chunked_gemm_fp32(
            d((333, 1000), 6), d((1000, 200), 7, scale=1000**-0.5)
        ),
        # FP32 operands, the whole K in one program
        "fp32_full_k.plain": lambda d: vout.projection_gemm_fp32(
            d((4096, patch), 8), d((patch, hidden), 9, scale=patch**-0.5)
        ),
        "fp32_full_k.aligned_bias": lambda d: vin.projection_gemm_fp32(
            d((4096, patch), 8), d((patch, hidden), 9, scale=patch**-0.5), bias=d((hidden,), 10)
        ),
        "fp32_full_k.compensated": lambda d: dg._triton_gemm(
            d((257, 1000), 11), d((1000, 130), 12, scale=1000**-0.5), output_dtype=fp32
        ),
        # BF16 operands promoted to FP32: the interim GEMM rows off SM90
        "fp32_full_k.bf16_promoted": lambda d: dg._triton_gemm_fp32(
            d((4096, 1344), 13, bf16), d((1344, hidden), 14, bf16, scale=1344**-0.5)
        ),
        # BF16 operands on the tensor cores, FP32 accumulate (O / gate_up / down rows)
        "bf16_mma.projection": lambda d: ProjectionMMA().gemm(
            d((4096, 1344), 13, bf16), d((1344, hidden), 14, bf16, scale=1344**-0.5)
        ),
        "bf16_mma.down": lambda d: DownMMA().gemm(
            d((4096, 3584), 15, bf16), d((3584, 1344), 16, bf16, scale=3584**-0.5)
        ),
        # the H3 projection rows (QKV, text context: BF16; LoRA: FP32 "ieee")
        "h3_projection.bf16": lambda d: hp.gemm(
            d((4096, hidden), 17, bf16), d((hidden, 1344), 18, bf16, scale=hidden**-0.5)
        ),
        "h3_projection.bf16_bias": lambda d: hp.gemm(
            d((4096, hidden), 17, bf16),
            d((hidden, 1344), 18, bf16, scale=hidden**-0.5),
            bias=d((1344,), 19, bf16),
        ),
        "h3_projection.ieee": lambda d: hp.gemm(
            d((4096, hidden), 20), d((hidden, 64), 21, scale=hidden**-0.5)
        ),
        "h3_projection.ieee_bias": lambda d: hp.gemm(
            d((4096, 64), 22), d((64, hidden), 23, scale=0.125), bias=d((hidden,), 24)
        ),
        # the canonical midpoint tree (scalar leaves, explicit tree between kernels)
        "tree.bf16": lambda d: dg._triton_tree_gemm(
            d((256, 1000), 25, bf16), d((1000, 96), 26, bf16, scale=1000**-0.5)
        ),
        "tree.fp32": lambda d: dg._triton_tree_gemm(
            d((1, 4096), 27), d((4096, hidden), 28), output_dtype=fp32, preserve_a_strides=True
        ),
    }
    return table


def _draw(device: str, as_cuda: bool) -> Callable[..., Any]:
    import torch

    class _CompileOnly(torch.Tensor):
        """A CPU tensor that passes ``is_cuda`` checks: it is compiled against, never launched."""

        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    def draw(shape: tuple[int, ...], seed: int, dtype: Any = torch.float32, scale: float = 1.0):
        gen = torch.Generator().manual_seed(seed)
        value = (torch.randn(shape, generator=gen) * scale).to(dtype).to(device)
        return value.as_subclass(_CompileOnly) if as_cuda else value

    return draw


def _sha(tensor: Any) -> str:
    import torch

    raw = tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _launches(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Distinct compiled kernels in first-launch order, each with its launch count."""

    out: dict[tuple[str, str], dict[str, Any]] = {}
    for record in records:
        key = (record["kernel"], record["ptx_sha256"])
        if key in out:
            out[key]["launches"] += 1
        else:
            out[key] = {**record, "launches": 1}
    return list(out.values())


def emit(
    archs: list[int | None], *, execute: bool = False, names: list[str] | None = None
) -> dict[str, Any]:
    import torch
    import triton

    table = entries()
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "triton": triton.__version__,
        "torch": torch.__version__,
        "execute": execute,
        "archs": {},
    }
    if execute:
        report["device_capability"] = list(torch.cuda.get_device_capability())
    draw = _draw("cuda" if execute else "cpu", as_cuda=not execute)
    for arch in archs:
        per_arch: dict[str, Any] = {}
        for name in names or list(table):
            entry: dict[str, Any] = {}
            try:
                with lowering(arch, execute=execute) as records:
                    output = table[name](draw)
                    if execute:
                        entry["output_sha256"] = _sha(output)
                entry["kernels"] = _launches(records)
            except Exception as exc:  # one entry must not hide the others
                traceback.print_exc()
                entry["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            per_arch[name] = entry
            print(arch, name, entry.get("error") or f"{len(entry['kernels'])} kernels", flush=True)
        report["archs"]["native" if arch is None else f"sm_{arch}"] = per_arch
    return report


# --- diff ----------------------------------------------------------------------------------------


def diff(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Entries whose FP sequence or output digest differ (``differ``), and PTX-only changes."""

    differ: dict[str, Any] = {}
    ptx_only: list[str] = []
    equal: list[str] = []
    for arch in sorted(set(a["archs"]) & set(b["archs"])):
        ea, eb = a["archs"][arch], b["archs"][arch]
        for name in sorted(set(ea) | set(eb)):
            key = f"{arch}/{name}"
            x, y = ea.get(name), eb.get(name)
            if x is None or y is None or "error" in x or "error" in y:
                differ[key] = {
                    "a": "absent" if x is None else x.get("error", "ok"),
                    "b": "absent" if y is None else y.get("error", "ok"),
                }
                continue
            ka, kb = x["kernels"], y["kernels"]
            reasons: dict[str, Any] = {}
            if [k["kernel"] for k in ka] != [k["kernel"] for k in kb]:
                reasons["kernels"] = [[k["kernel"] for k in ka], [k["kernel"] for k in kb]]
            else:
                for i, (p, q) in enumerate(zip(ka, kb, strict=True)):
                    if p["fp_sequence_sha256"] != q["fp_sequence_sha256"]:
                        changed = {
                            token: [p["mix"].get(token, 0), q["mix"].get(token, 0)]
                            for token in sorted(set(p["mix"]) | set(q["mix"]))
                            if p["mix"].get(token, 0) != q["mix"].get(token, 0)
                        }
                        reasons[f"{i}:{p['kernel']}"] = changed or "same mix, other order"
            if x.get("output_sha256") != y.get("output_sha256"):
                reasons["output_sha256"] = [x.get("output_sha256"), y.get("output_sha256")]
            if reasons:
                differ[key] = reasons
            elif [k["ptx_sha256"] for k in ka] != [k["ptx_sha256"] for k in kb]:
                ptx_only.append(key)
            else:
                equal.append(key)
    return {
        "a": {"triton": a["triton"], "torch": a["torch"]},
        "b": {"triton": b["triton"], "torch": b["torch"]},
        "differ": differ,
        "fp_sequence_equal_ptx_differs": ptx_only,
        "equal": equal,
    }


def baseline_view(report: dict[str, Any]) -> dict[str, Any]:
    """What the checked-in baseline keeps of an ``emit`` report: FP sequences per entry."""

    return {
        arch: {
            name: [[k["kernel"], k["fp_sequence_sha256"]] for k in entry["kernels"]]
            for name, entry in per_arch.items()
            if "kernels" in entry
        }
        for arch, per_arch in report["archs"].items()
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    em = sub.add_parser("emit", help="compile (or run) every entry and write its fingerprints")
    em.add_argument("--arch", type=int, action="append", help="90, 100, ...; default: the device")
    em.add_argument("--execute", action="store_true", help="launch and record output digests")
    em.add_argument("--entries", default="", help="comma-separated entry names (default: all)")
    em.add_argument("--out", type=pathlib.Path, required=True)
    em.add_argument("--update-baseline", action="store_true", help=f"record into {BASELINE.name}")
    df = sub.add_parser("diff", help="compare two emit files")
    df.add_argument("a", type=pathlib.Path)
    df.add_argument("b", type=pathlib.Path)
    df.add_argument("--out", type=pathlib.Path)
    args = ap.parse_args(argv)
    if args.command == "diff":
        result = diff(json.loads(args.a.read_text()), json.loads(args.b.read_text()))
        text = json.dumps(result, indent=1) + "\n"
        if args.out:
            args.out.write_text(text)
        print(text)
        return 1 if result["differ"] else 0
    if args.execute:
        # a foreign-arch cubin assembled for this GPU must not land in the shared kernel cache
        os.environ["TRITON_CACHE_DIR"] = tempfile.mkdtemp(prefix="triton-lowering-")
    names = [n for n in args.entries.split(",") if n] or None
    report = emit(args.arch or [None], execute=args.execute, names=names)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    if args.update_baseline:
        if args.execute or names:
            raise SystemExit("the baseline takes a full compile-only emit")
        stored = json.loads(BASELINE.read_text()) if BASELINE.exists() else {"schema": SCHEMA}
        stored.setdefault("triton", {})[report["triton"]] = baseline_view(report)
        BASELINE.write_text(json.dumps(stored, indent=1, sort_keys=True) + "\n")
    failed = [
        f"{arch}/{name}"
        for arch, per_arch in report["archs"].items()
        for name, entry in per_arch.items()
        if "error" in entry
    ]
    print("failed:", failed or "none")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
