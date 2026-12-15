# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 37 ``quantized_collectives_audit``: audit arm, never strict (CUDA, P2).

Run with torchrun on one node (4 GPUs cover TP 1, 2, 4; TP 8 needs 8)::

    torchrun --nproc-per-node 4 \
        benchmarks/vidu_s3/row37_quantized_collectives_audit.py --out OUT.json

For each TP layout and each layer (0 dense, 1 MoE) the strict Pro Avatar block of rows 34/35 runs
with BF16/FP32 collectives, then again with each audit arm of
:mod:`rl_engine.models.vidu_s3.quantized_collectives`:

* ``qkv_int8``: the video QKV input crosses GPUs as INT8 rows + FP32 row scale;
* ``moe_fused``: the MoE combines locally and reduce-scatters BF16 once (layer 1 only);
* ``qkv_int8+moe_fused``: both.

Recorded per cell: payload bytes received per collective, the collective count, and the drift of
every output stream against the strict output of the same TP size (relative L2, max abs,
fraction of elements that differ). Bytes and counts come from the tensors that cross the
wire, not from a formula.

Gated (``gated_pass``): the strict profile cannot select an arm, a strict run never reaches
the audit arithmetic and moves only BF16/FP32 payloads, the collective count of every arm equals
the strict count, and ``moe_fused`` at TP 1 (no cross-rank sum) equals strict bit for bit.
Everything else, drift included, is report-only; no bitwise property is claimed for an arm.

The report digest covers ``results`` only. The measurement repeats ``--repeat`` times in one
process; the sbatch wrapper compares digests of two separate processes as well.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import platform
import sys
import time
from dataclasses import replace
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.distributed import vidu_s3_ws2_matrix as ws2  # noqa: E402
from rl_engine.models.vidu_s3 import parallel as par  # noqa: E402
from rl_engine.models.vidu_s3 import quantized_collectives as qc  # noqa: E402
from rl_engine.models.vidu_s3 import tp_block  # noqa: E402
from rl_engine.models.vidu_s3.config import ViduS3Config, preset  # noqa: E402

SCHEMA = "rlkernel.vs3.row37_quantized_collectives_audit.v1"
ARM_SETS: dict[str, frozenset[str]] = {
    "qkv_int8": frozenset({qc.QKV_INT8}),
    "moe_fused": frozenset({qc.MOE_FUSED}),
    "qkv_int8+moe_fused": frozenset({qc.QKV_INT8, qc.MOE_FUSED}),
}
NOT_CLAIMED = [
    "No bitwise property is claimed for any audit arm: INT8 rows and BF16 partial sums change the "
    "outputs, and the drift numbers are reports, not gates.",
    "qkv_int8 measures the activation wire format only. The released consumer is a W4A8 INT8 "
    "tensor-core GEMM with checkpoint-derived W4 weights and an input smoothing vector; here the "
    "rows are dequantized to BF16 (smoothing = 1) and fed to the strict BF16 GEMM.",
    "quantize_rows is a torch re-implementation of the released Triton rule; it is not "
    "bit-compared with the released kernel (not importable here).",
    "moe_fused sums BF16 partials with the backend's reduce-scatter; on NCCL the order is "
    "chosen by NCCL and not fixed by this code, on gloo it is all_reduce + slice.",
    "Bytes are logical payload received from other ranks (padding and protocol overhead "
    "excluded). Times are not measured.",
    "Synthetic weights and inputs of the released Pro geometry; no real-weight arm.",
    "The dense FFN reduce-scatter (released BF16 NCCL sum) is not an audit arm here: its drift "
    "is the released-recipe row already reported with the strict TP block.",
    "SM90 results are only comparable with SM90 results; this report carries one architecture.",
]


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def digest_of(obj: Any) -> str:
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def output_tensors(out: tp_block.StrictAvatarOutput) -> dict[str, Tensor]:
    named: dict[str, Tensor | None] = {
        "video": out.video,
        "audio": out.audio,
        "caption": out.caption,
        "refs": out.refs,
        "raw_k": out.current[0],
        "v": out.current[1],
        "raw_ak": out.current[2],
        "av": out.current[3],
    }
    for tag, pair in (("caption_kv", out.caption_kv), ("reference_kv", out.reference_kv)):
        if pair is not None:
            named[f"{tag}_k"], named[f"{tag}_v"] = pair
    return {k: v for k, v in named.items() if v is not None}


def agree(a: Any, b: Any) -> float | None:
    if a is None or b is None:
        return None
    same = a.indices.sort(-1).values == b.indices.sort(-1).values
    return float(same.all(-1).float().mean())


def run_cell(call, arms: frozenset[str], cfg: ViduS3Config):
    log = qc.CollectiveLog()
    before = qc.audit_call_counts()
    with qc.instrument(log, arms, cfg):
        out = call()
    if arms == frozenset():
        assert qc.audit_call_counts() == before, "strict run reached the audit arithmetic"
    return out, log


def gather_world(item: Any, world: int) -> list[Any]:
    parts: list[Any] = [None] * world
    dist.all_gather_object(parts, item)
    return parts


def measure(args: argparse.Namespace, cfg: ViduS3Config, rank: int, world: int, device) -> dict:
    tps = [t for t in (int(x) for x in args.tp.split(",")) if t <= world and world % t == 0]
    tp_groups: dict[int, par.TPGroup] = {}
    for size in tps:
        mine = ws2.make_group(world, rank, size, False)
        tp_groups[size] = par.TPGroup(size, mine[0], mine[1]) if size > 1 else par.SINGLE
    gates: dict[str, Any] = {}
    out: dict[str, Any] = {"tp": {}}

    # fail-closed selection (pure python)
    refusals = {}
    for name, fn in {
        "strict_with_arm": lambda: qc.select_collectives("strict", ("qkv_int8",)),
        "strict_with_unknown": lambda: qc.select_collectives("strict", ("fp8",)),
        "audit_unknown_arm": lambda: qc.select_collectives("audit", ("fp8",)),
        "unknown_profile": lambda: qc.select_collectives("fast", ()),
    }.items():
        try:
            fn()
            refusals[name] = False
        except ValueError:
            refusals[name] = True
    gates["selection_fails_closed"] = (
        all(refusals.values()) and qc.select_collectives("strict") == frozenset()
    )
    gates["strict_never_calls_audit_arithmetic"] = True
    gates["strict_payloads_are_bf16_fp32"] = True
    gates["arm_collective_counts_equal_strict"] = True
    gates["moe_fused_tp1_equals_strict"] = True
    gates["strict_counts_independent_of_tp"] = True
    strict_calls: dict[int, dict[str, int]] = {}

    for layer in (int(x) for x in args.layers.split(",")):
        w = ws2.gpu_weights(cfg, layer, args.seed, device)
        fx = ws2.fixture(cfg, w, args.seed + layer, device)
        for size in tps:
            tp = tp_groups[size]
            call = ws2.run_block(cfg, w, layer, fx, tp)
            strict_out, strict_log = run_cell(call, frozenset(), cfg)
            s = strict_log.summary()
            gates["strict_payloads_are_bf16_fp32"] &= set(s["dtypes"]) <= {"bfloat16", "float32"}
            strict_calls.setdefault(layer, s["calls"])
            gates["strict_counts_independent_of_tp"] &= s["calls"] == strict_calls[layer]
            ref = output_tensors(strict_out)
            cell: dict[str, Any] = {"strict": {"collectives": s}, "arms": {}}
            for name, arms in ARM_SETS.items():
                if qc.MOE_FUSED in arms and not cfg.is_moe_layer(layer):
                    cell["arms"][name] = {"not_applicable": "dense layer has no MoE"}
                    continue
                got_out, log = run_cell(call, qc.select_collectives("audit", sorted(arms)), cfg)
                got = output_tensors(got_out)
                stats = {k: qc.tensor_stats(got[k], ref[k]) for k in ref}
                per_rank = gather_world(stats, world)[:size]
                drift = {k: qc.combine_stats([p[k] for p in per_rank]) for k in ref}
                row: dict[str, Any] = {"collectives": log.summary(), "drift": drift}
                if "wire_roundtrip" in log.extra:
                    rt = gather_world(log.extra["wire_roundtrip"], world)[:size]
                    row["wire_roundtrip"] = qc.combine_stats(rt)
                row["router_index_sets_agree"] = {
                    "video": agree(got_out.routing, strict_out.routing),
                    "refs": agree(got_out.ref_routing, strict_out.ref_routing),
                }
                row["bytes_vs_strict"] = bytes_vs_strict(s, row["collectives"], arms)
                gates["arm_collective_counts_equal_strict"] &= (
                    row["collectives"]["total_calls"] == s["total_calls"]
                )
                if name == "moe_fused" and size == 1:
                    gates["moe_fused_tp1_equals_strict"] &= all(
                        d["frac_changed"] == 0.0 for d in drift.values()
                    )
                cell["arms"][name] = row
            out["tp"].setdefault(str(size), {})[f"layer{layer}"] = cell
        del w, fx
    gates["pass"] = all(v is True for k, v in gates.items() if k != "pass")
    out["gates"] = gates
    out["config"] = {
        "hidden": cfg.hidden_size,
        "heads": cfg.num_attention_heads,
        "experts": cfg.num_experts,
        "top_k": cfg.top_k,
        "tp_sizes_run": tps,
        "tp_sizes_not_run": [t for t in par.SUPPORTED_TP if t not in tps],
        "video_tokens": ws2.FRAMES * ws2.GRID[0] * ws2.GRID[1],
        "seed": args.seed,
    }
    return out


def bytes_vs_strict(strict: dict, arm: dict, arms: frozenset[str]) -> dict[str, Any]:
    """Payload of the replaced collective(s) in the arm against the strict one it replaces."""
    res: dict[str, Any] = {}
    if qc.QKV_INT8 in arms:
        base = strict["events"][0][1]  # first event of a block call: the video QKV gather
        now = next(e[1] for e in arm["events"] if e[0] == "gather_quantized_rows")
        res["qkv_gather"] = {
            "strict_bf16": base,
            "int8": now,
            "ratio": now / base if base else None,
        }
    if qc.MOE_FUSED in arms:
        fused = [e[1] for e in arm["events"] if e[0] == "reduce_scatter_bf16_fused"]
        base = sum(e[1] for e in strict["events"] if e[0] == qc.ROUTES_RS)
        res["moe_reduce_scatter"] = {
            "strict_fp32": base,
            "fused_bf16": sum(fused),
            "ratio": sum(fused) / base if base else None,
        }
    return res


def env_info(device: str) -> dict[str, Any]:
    info: dict[str, Any] = {"torch": torch.__version__, "python": platform.python_version()}
    if device.startswith("cuda") and torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(device=p.name, capability=f"{p.major}.{p.minor}", cuda=torch.version.cuda)
    else:
        info["device"] = "cpu"
    return info


def small_cfg() -> ViduS3Config:
    return replace(
        preset("avatar-pro"),
        hidden_size=1024,
        num_attention_heads=8,
        num_layers=4,
        ffn_hidden_size=512,
        condition_ffn_hidden_size=256,
        num_experts=16,
        expert_hidden_size=64,
        top_k=4,
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--layers", default="0,1")
    ap.add_argument("--tp", default="1,2,4,8")
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--repeat", type=int, default=2, help="in-process repeats (digests compared)")
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--small", action="store_true", help="reduced config (CPU smoke runs)")
    return ap


def run(args: argparse.Namespace) -> int:
    cuda = args.device == "cuda"
    dist.init_process_group("nccl" if cuda else "gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    if cuda:
        local = int(os.environ.get("LOCAL_RANK", rank % torch.cuda.device_count()))
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
    else:
        device = torch.device("cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = small_cfg() if args.small else preset("avatar-pro")
    results, digests = [], []
    t0 = time.time()
    for i in range(max(2, args.repeat)):
        results.append(measure(args, cfg, rank, world, device))
        digests.append(digest_of(results[-1]))
        if rank == 0:
            print(f"[repeat {i} {time.time() - t0:6.1f}s] digest {digests[-1]}", flush=True)
    reproducible = len(set(digests)) == 1
    gated = bool(results[0]["gates"]["pass"])
    if rank == 0:
        report = {
            "schema": SCHEMA,
            "row": 37,
            "name": "quantized_collectives_audit",
            "profile": "audit (report-only); the strict profile keeps BF16 collectives",
            "args": {k: v for k, v in vars(args).items() if k != "out"},
            "env": {**env_info(args.device), "world": world},
            "results": results[0],
            "not_claimed": NOT_CLAIMED,
            "digest": digests[0],
            "digests": digests,
            "reproducible": reproducible,
            "gated_pass": gated,
        }
        for tpk, layers in results[0]["tp"].items():
            for lk, cell in layers.items():
                for arm, row in cell["arms"].items():
                    if "drift" in row:
                        v = row["drift"]["video"]
                        print(
                            f"TP{tpk} {lk} {arm:<20} video rel_l2={v['rel_l2']:.3e} "
                            f"max_abs={v['max_abs']:.3e} bytes={row['bytes_vs_strict']}",
                            flush=True,
                        )
        print(f"gates: {json.dumps(results[0]['gates'])}", flush=True)
        print(
            f"row 37: gated_pass={gated} reproducible={reproducible} digest={digests[0]}",
            flush=True,
        )
        if args.out:
            path = pathlib.Path(args.out)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=1, sort_keys=True))
    dist.barrier()
    dist.destroy_process_group()
    return 0 if (gated and reproducible) else 1


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
