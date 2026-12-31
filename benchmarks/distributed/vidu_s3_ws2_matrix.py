# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Vidu S3 WS2 gate (RFC #1015 rows 34-36): strict TP1/2/4/8 and EP, bitwise.

Run with torchrun on one or more 8-GPU nodes::

    torchrun --nproc-per-node 8 benchmarks/distributed/vidu_s3_ws2_matrix.py --out OUT.json

Every rank computes the strict TP1 block on the full fixture itself, then runs
each cell on its shard and compares its slice of every output with the TP1
slice bit for bit. Cells:

* ``block-tp{n}``: Pro Avatar block (layer 0 dense, layer 1 MoE) at TP ``n``,
  groups of consecutive ranks; ``block-tp{n}-xnode`` uses strided groups that
  span nodes when the world is larger than one node (sizes 1 and the full world
  are left out: they would repeat the plain cell). Group sizes that do not divide
  the world size are dropped with a message.
* ``block-tp{n}-ep``: same block, MoE expert-parallel over the TP group on the
  local token shard (row 36 inside the block).
* ``moe-ep{r}``: MoE FFN alone, EP over ``r`` ranks (up to the world size).
* ``router-tp{n}``: FP32 router logits and the selected experts (row 35).
* ``moe-grad-tp{n}[-xnode]`` / ``moe-grad-ep{r}``: MoE output and every gradient
  (input, ``fc1``, ``fc2``, router ``proj`` / ``gate``) with TP-sliced or EP
  experts against the strict TP1 backward (row 36); ``moe-grad-tp1-rerun``
  checks run-to-run determinism.
* ``released-row-tp{n}``: reported only. The released row-parallel recipe
  (BF16 partials + NCCL sum) against its own TP1 (``strict-row-tp{n}``: the
  strict recipe against its TP1, gated), showing why the strict
  path exists.
* ``strict-tp1-vs-golden`` / ``strict-grad-vs-autograd`` (``--golden``):
  reported only. How far the strict block sits from the golden block, and the
  strict MoE backward from torch autograd of the golden MoE.

The fixture is synthetic by default (seeded on the GPU). ``--weights DIR``
loads real Pro blocks; that arm writes pass/fail and diff sizes only, no
tensor digests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import platform
import re
import time
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor

from rl_engine.models.vidu_s3 import moe_grad
from rl_engine.models.vidu_s3 import parallel as par
from rl_engine.models.vidu_s3 import tp_block
from rl_engine.models.vidu_s3.config import ViduS3Config, preset
from rl_engine.reference.vidu_s3 import block as golden
from rl_engine.reference.vidu_s3 import ops
from rl_engine.reference.vidu_s3.block import block_weight_shapes

SCHEMA = "rlkernel.vs3.ws2_matrix.v1"
GRID, FRAMES, AUDIO, PAST_FRAMES, PAST_AUDIO, CAPTION = (6, 11), 3, 25, 3, 25, 77
REF_GRIDS = ((1, 9, 6), (1, 7, 5))  # two pinned reference images, 89 tokens


# ----------------------------------------------------------------------------- fixture


def gpu_weights(
    cfg: ViduS3Config, layer: int, seed: int, device: torch.device
) -> dict[str, Tensor]:
    """Synthetic weights with the released shapes, seeded per key on the GPU."""
    out: dict[str, Tensor] = {}
    for i, (name, (shape, dtype)) in enumerate(sorted(block_weight_shapes(cfg, layer).items())):
        g = torch.Generator(device=device).manual_seed(seed * 100003 + layer * 1009 + i)
        t = torch.randn(shape, generator=g, device=device, dtype=torch.float32)
        if name.endswith("layernorm.weight"):
            t = 1 + 0.02 * t
        elif name.endswith("expert_bias"):
            t = 0.01 * t
        elif "adamod" in name:
            t = 0.02 * t
        elif name.endswith("r_embed.weight"):
            t = 0.1 * t
        elif "experts" in name:
            t = t / math.sqrt(shape[1])
        else:
            t = t / math.sqrt(shape[-1])
        out[name] = t.to(dtype)
        del t
    return out


def fixture(cfg: ViduS3Config, w: dict[str, Tensor], seed: int, device: torch.device) -> dict:
    g = torch.Generator(device=device).manual_seed(seed)
    hd, h, d = cfg.hidden_size, cfg.num_attention_heads, cfg.head_dim
    tv = FRAMES * GRID[0] * GRID[1]
    th = PAST_FRAMES * GRID[0] * GRID[1]
    tr = sum(f * a * b for f, a, b in REF_GRIDS)

    def rnd(*shape: int) -> Tensor:
        return torch.randn(*shape, generator=g, device=device).to(torch.bfloat16)

    emb = tuple(rnd(1, hd).cpu() for _ in cfg.numerics.timesteps)
    cpu_w = {k: v.cpu() for k, v in w.items() if "adamod" in k}
    tables = {
        k: v.to(device) for k, v in golden.modulation_tables(cfg, cpu_w, emb, last=False).items()
    }
    pos = golden.avatar_positions(
        cfg,
        frames=FRAMES,
        grid=GRID,
        past_frames=PAST_FRAMES,
        past_audio=PAST_AUDIO,
        audio_tokens=AUDIO,
        reference_grids=REF_GRIDS,
        device=device,
    )
    return {
        "streams": (rnd(tv, hd), rnd(AUDIO, hd), rnd(CAPTION, hd)),
        "history": [(rnd(th, h, d), rnd(th, h, d), rnd(PAST_AUDIO, h, d), rnd(PAST_AUDIO, h, d))],
        "tables": tables,
        "pos": pos,
        "sizes": tp_block.StreamSizes(tv, AUDIO, CAPTION, tr),
        "moe_in": rnd(tv, hd),
        "moe_g": rnd(tv, hd),
        "refs": rnd(tr, hd),
    }


# ----------------------------------------------------------------------------- comparison


def _bytes(t: Tensor) -> Tensor:
    return t.detach().contiguous().view(-1).view(torch.uint8)


def compare(name: str, got: Tensor | None, ref: Tensor | None) -> dict[str, Any]:
    if got is None or ref is None:
        return {"name": name, "equal": got is None and ref is None}
    if got.shape != ref.shape or got.dtype != ref.dtype:
        return {"name": name, "equal": False, "shape": [list(got.shape), list(ref.shape)]}
    equal = bool(torch.equal(_bytes(got), _bytes(ref)))
    row: dict[str, Any] = {"name": name, "equal": equal}
    if not equal:
        if got.is_floating_point():
            diff = (got.float() - ref.float()).abs()
            row["max_abs"] = float(diff.max())
            row["mismatch"] = int((diff > 0).sum())
        else:
            row["mismatch"] = int((got != ref).sum())
        row["numel"] = got.numel()
    return row


def digest(t: Tensor) -> str:
    return hashlib.sha256(_bytes(t).cpu().numpy().tobytes()).hexdigest()[:16]


def kv_rows(names: tuple[str, str], got: Any, ref: Any, heads: slice) -> list[dict]:
    """Compare an optional ``(k, v)`` pair; one side missing is a mismatch, not a skip."""
    if got is None and ref is None:
        return []
    return [
        compare(name, None if got is None else got[i], None if ref is None else ref[i][:, heads])
        for i, name in enumerate(names)
    ]


def routing_rows(tag: str, got: Any, ref: Any, pick: Any) -> list[dict]:
    """Compare an optional routing with ``pick`` of the reference; one-sided is a mismatch."""
    if got is None and ref is None:
        return []
    return [
        compare(
            f"{tag}_{part}",
            getattr(got, part, None),
            None if ref is None else pick(getattr(ref, part)),
        )
        for part in ("logits", "indices", "weights")
    ]


def block_rows(
    out: tp_block.StrictAvatarOutput, ref: tp_block.StrictAvatarOutput, tp: par.TPGroup, ep: bool
) -> list[dict]:
    hs = par.head_slice(ref.current[0].shape[1], tp)
    rows = [
        compare("video", out.video, par.split_sequence(ref.video, tp)),
        compare("audio", out.audio, par.split_sequence(ref.audio, tp)),
        compare(
            "caption",
            out.caption,
            None if ref.caption is None else par.split_sequence(ref.caption, tp),
        ),
    ]
    for name, a, b in zip(("raw_k", "v", "raw_ak", "av"), out.current, ref.current):
        rows.append(compare(name, a, b[:, hs]))
    rows += kv_rows(("caption_k", "caption_v"), out.caption_kv, ref.caption_kv, hs)
    rows.append(
        compare("refs", out.refs, None if ref.refs is None else par.split_sequence(ref.refs, tp))
    )
    rows += kv_rows(("ref_k", "ref_v"), out.reference_kv, ref.reference_kv, hs)
    pick = (lambda t: par.split_sequence(t, tp)) if ep else (lambda t: t)
    for tag, got_r, ref_r in (
        ("router", out.routing, ref.routing),
        ("ref_router", out.ref_routing, ref.ref_routing),
    ):
        rows += routing_rows(tag, got_r, ref_r, pick)
    return rows


def cached_ref_rows(call, out: tp_block.StrictAvatarOutput) -> list[dict]:
    """Re-run with the reference K/V this call produced: video/audio/caption must not move."""
    again = call(reference_kv=out.reference_kv)
    return [
        compare("cached_ref_video", again.video, out.video),
        compare("cached_ref_audio", again.audio, out.audio),
        compare("cached_ref_caption", again.caption, out.caption),
    ]


# ----------------------------------------------------------------------------- runners


def timed(fn, repeat: int) -> tuple[Any, float]:
    out = fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeat):
        out = fn()
    torch.cuda.synchronize()
    return out, (time.perf_counter() - t0) * 1e3 / max(repeat, 1)


def run_block(cfg, w, layer, fx, tp: par.TPGroup, ep: tp_block.EPGroup | None = None):
    sw = tp_block.shard_block_weights(cfg, w, layer, tp, ep)
    hs = par.head_slice(cfg.num_attention_heads, tp)
    streams = tuple(par.split_sequence(s, tp) for s in fx["streams"])
    refs = par.split_sequence(fx["refs"], tp)
    hist = [tuple(t[:, hs].contiguous() for t in entry) for entry in fx["history"]]

    def call(reference_kv=None):
        return tp_block.pro_avatar_block_tp(
            cfg,
            sw,
            layer,
            fx["tables"],
            *streams,
            1,
            fx["pos"],
            hist,
            fx["sizes"],
            tp,
            ep=ep,
            refs=None if reference_kv is not None else refs,
            reference_kv=reference_kv,
        )

    return call


def groups(world: int, size: int, strided: bool) -> list[list[int]]:
    if strided:
        stride = world // size
        return [[g + j * stride for j in range(size)] for g in range(stride)]
    return [list(range(g * size, (g + 1) * size)) for g in range(world // size)]


def group_sizes(arg: str, world: int) -> tuple[list[int], list[int]]:
    """``(kept, dropped)`` group sizes: only a divisor of the world size covers every rank."""
    sizes = [int(x) for x in arg.split(",")]
    return [n for n in sizes if world % n == 0], [n for n in sizes if world % n]


def tp_layouts(world: int, nodes: int, tps: list[int]) -> list[tuple[int, bool]]:
    """``(size, strided)`` cells; strided sizes 1 and ``world`` would repeat the plain cell."""
    plain = [(n, False) for n in tps]
    return plain + ([(n, True) for n in tps if 1 < n < world] if nodes > 1 else [])


_GROUPS: dict[tuple[int, bool], tuple[int, Any]] = {}


def make_group(world: int, rank: int, size: int, strided: bool):
    """Create every group of this layout (collective, once) and return this rank's."""
    if (size, strided) in _GROUPS:
        return _GROUPS[(size, strided)]
    mine = None
    for ranks in groups(world, size, strided):
        pg = dist.new_group(ranks) if size > 1 else None
        if rank in ranks:
            mine = (ranks.index(rank), pg)
    assert mine is not None
    _GROUPS[(size, strided)] = mine
    return mine


def strict_row(x: Tensor, w: Tensor, tp: par.TPGroup) -> tuple[Tensor, Tensor]:
    """The strict row-parallel product and its TP1 result, on this rank's tokens."""
    k = x.shape[1] // tp.size
    ks = slice(tp.rank * k, (tp.rank + 1) * k)
    got = par.row_linear_scatter(x[:, ks].contiguous(), w[:, ks].t().contiguous(), tp, x.shape[1])
    ref = par.row_linear_scatter(x, w.t().contiguous(), par.SINGLE, x.shape[1])
    return got, par.split_sequence(ref, tp)


def released_row(x: Tensor, w: Tensor, tp_rank: int, size: int, pg) -> Tensor:
    """Released recipe: BF16 partial per rank, NCCL sum (all-reduce form)."""
    k = x.shape[1] // size
    ks = slice(tp_rank * k, (tp_rank + 1) * k)
    y = F.linear(x[:, ks], w[:, ks])
    if size > 1:
        dist.all_reduce(y, group=pg)
    return y


def grad_rows(
    got: moe_grad.MoETrainOutput, ref: moe_grad.MoETrainOutput, tokens: slice, **sl: Any
) -> list[dict]:
    g, r = got.grads, ref.grads
    return [
        compare("out", got.out, ref.out[tokens]),
        compare("grad_x", g.x, r.x[tokens]),
        compare("grad_fc1", g.fc1, r.fc1[sl["fc1"]]),
        compare("grad_fc2", g.fc2, r.fc2[sl["fc2"]]),
        compare("grad_proj", g.proj, r.proj[sl["proj"]]),
        compare("grad_gate", g.gate, r.gate[sl["gate"]]),
    ]


def skipped_cell(name: str, layer: int, exc: BaseException) -> dict:
    """A reported-only cell that ran out of GPU memory: recorded as skipped so the gated cells
    after it still run (the full-size golden comparisons need more memory than the gated cells)."""
    m = re.search(r"Tried to allocate [0-9.]+ [KMGT]iB", str(exc))
    return {
        "cell": name,
        "layer": layer,
        "reported_only": True,
        "skipped": "cuda_oom",
        "rows": [{"name": "skipped", "reason": "cuda_oom", "detail": m.group(0) if m else ""}],
    }


def grad_cells(cfg, w, layer, fx, ref_w, world, rank, nodes, tps, eps, args, record) -> None:
    """Row 36 gradients: TP-sliced experts and EP against the strict TP1 backward."""
    x, g_out = fx["moe_in"], fx["moe_g"]
    total, hd, eh = x.shape[0], cfg.hidden_size, cfg.expert_hidden_size
    ref = moe_grad.moe_tp_train(cfg, ref_w, x, g_out, total, par.SINGLE)
    rerun = moe_grad.moe_tp_train(cfg, ref_w, x, g_out, total, par.SINGLE)
    rows = grad_rows(
        rerun,
        ref,
        slice(None),
        fc1=slice(None),
        fc2=slice(None),
        proj=slice(None),
        gate=slice(None),
    )
    record(
        {
            "cell": "moe-grad-tp1-rerun",
            "layer": layer,
            "equal": all(r["equal"] for r in rows),
            "rows": rows,
        }
    )
    del rerun
    if args.golden:
        try:
            leaves = {
                k: w[n].clone().requires_grad_()
                for k, n in (
                    ("proj", moe_grad.PROJ),
                    ("gate", moe_grad.GATE),
                    ("fc1", moe_grad.FC1),
                    ("fc2", moe_grad.FC2),
                )
            }
            xg = x.clone().requires_grad_()
            out, _ = ops.moe(
                xg,
                leaves["proj"],
                leaves["gate"],
                w[moe_grad.BIAS],
                leaves["fc1"],
                leaves["fc2"],
                cfg.top_k,
            )
            (out.float() * g_out.float()).sum().backward()

            def rel(a: Tensor, b: Tensor | None) -> float:
                assert b is not None
                return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))

            rows = [{"name": "out_equal", "equal": bool(torch.equal(out, ref.out))}]
            rows += [
                {"name": f"rel_{k}", "rel": rel(getattr(ref.grads, k), t.grad)}
                for k, t in leaves.items()
            ]
            rows.append({"name": "rel_x", "rel": rel(ref.grads.x, xg.grad)})
            record(
                {
                    "cell": "strict-grad-vs-autograd",
                    "layer": layer,
                    "reported_only": True,
                    "rows": rows,
                }
            )
            del leaves, xg, out
        except torch.OutOfMemoryError as exc:
            record(skipped_cell("strict-grad-vs-autograd", layer, exc))
            leaves, xg, out = {}, None, None  # drop what the failed attempt holds
        torch.cuda.empty_cache()

    for size, strided in tp_layouts(world, nodes, tps):
        tp_rank, pg = make_group(world, rank, size, strided)
        tp = par.TPGroup(size, tp_rank, pg)
        tw = tp_block.shard_block_weights(cfg, w, layer, tp)
        xs, gs = par.split_sequence(x, tp), par.split_sequence(g_out, tp)
        got, ms = timed(lambda: moe_grad.moe_tp_train(cfg, tw, xs, gs, total, tp), args.repeat)
        counts = par.sequence_counts(total, size)
        start = par.sequence_offsets(counts)[tp_rank]
        cols = slice(tp_rank * eh // size, (tp_rank + 1) * eh // size)
        hdr = slice(tp_rank * hd // size, (tp_rank + 1) * hd // size)
        rows = grad_rows(
            got,
            ref,
            slice(start, start + counts[tp_rank]),
            fc1=(slice(None), slice(None), cols),
            fc2=(slice(None), cols),
            proj=hdr,
            gate=(slice(None), hdr),
        )
        suffix = "-xnode" if strided else ""
        record(
            {
                "cell": f"moe-grad-tp{size}{suffix}",
                "layer": layer,
                "ms": ms,
                "equal": all(r["equal"] for r in rows),
                "rows": rows,
            }
        )
    for size in eps:
        ep_rank, pg = make_group(world, rank, size, False)
        ep = tp_block.EPGroup(size, ep_rank, pg)
        ew = tp_block.shard_block_weights(cfg, w, layer, par.SINGLE, ep)
        counts = par.sequence_counts(total, size)
        start = par.sequence_offsets(counts)[ep_rank]
        sl = slice(start, start + counts[ep_rank])
        got, ms = timed(
            lambda: moe_grad.moe_ep_train(cfg, ew, x[sl], g_out[sl], total, ep), args.repeat
        )
        rows = grad_rows(
            got,
            ref,
            sl,
            fc1=ep.owned(cfg.num_experts),
            fc2=ep.owned(cfg.num_experts),
            proj=slice(None),
            gate=slice(None),
        )
        record(
            {
                "cell": f"moe-grad-ep{size}",
                "layer": layer,
                "ms": ms,
                "equal": all(r["equal"] for r in rows),
                "rows": rows,
            }
        )
    del ref
    torch.cuda.empty_cache()


def summarize_cells(cells: list[dict]) -> dict[str, dict]:
    """Per-cell verdict over all ranks. A rank that skipped a cell compared nothing, so it is
    never counted as equal and the cell does not pass."""
    summary: dict[str, dict] = {}
    for c in cells:
        s = summary.setdefault(
            f"{c['cell']}/L{c['layer']}",
            {
                "cell": c["cell"],
                "layer": c["layer"],
                "ranks": 0,
                "equal_ranks": 0,
                "reported_only": c.get("reported_only", False),
                "ms_max": 0.0,
                "skipped_ranks": 0,
            },
        )
        skipped = "skipped" in c
        equal = c.get("equal", all(r.get("equal", True) for r in c["rows"]))
        s["ranks"] += 1
        s["skipped_ranks"] += int(skipped)
        s["equal_ranks"] += int(equal and not skipped)
        s["ms_max"] = max(s["ms_max"], c.get("ms", 0.0))
    for s in summary.values():
        s["pass"] = s["equal_ranks"] == s["ranks"]
    return summary


# ----------------------------------------------------------------------------- main


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="0,1")
    ap.add_argument("--tp", default="1,2,4,8")
    ap.add_argument("--ep", default="1,2,4,8,16")
    ap.add_argument("--weights", default=None, help="Pro BF16 backbone dir (real-weight arm)")
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument(
        "--golden", action="store_true", help="also diff strict TP1 vs the golden block"
    )
    ap.add_argument(
        "--gpu-mem-gib",
        type=float,
        default=None,
        help="cap each rank's allocator at this many GiB (emulate a smaller GPU, e.g. 80 for H100)",
    )
    args = ap.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", rank % torch.cuda.device_count()))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    if args.gpu_mem_gib is not None:
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, args.gpu_mem_gib * 2**30 / total), device
        )
    per_node = int(os.environ.get("LOCAL_WORLD_SIZE", torch.cuda.device_count()))
    nodes = world // per_node
    cfg = preset("avatar-pro")
    real = args.weights is not None
    cells: list[dict] = []
    t_start = time.time()

    def record(cell: dict) -> None:
        cell["rank"] = rank
        cells.append(cell)
        if rank == 0:
            status = (
                "SKIP " + cell["skipped"]
                if "skipped" in cell
                else ("PASS" if cell.get("equal", True) else "FAIL")
            )
            print(
                f"[{time.time() - t_start:7.1f}s] {cell['cell']:<24} L{cell.get('layer')} {status}",
                flush=True,
            )

    tps, no_tp = group_sizes(args.tp, world)
    eps, no_ep = group_sizes(args.ep, world)
    if rank == 0 and (no_tp or no_ep):
        print(
            f"skip TP sizes {no_tp} and EP sizes {no_ep}: they do not divide the world size"
            f" {world}",
            flush=True,
        )

    for layer in (int(x) for x in args.layers.split(",")):
        if real:
            from rl_engine.models.vidu_s3.loader import load_block

            w = {
                k: v.to(device)
                for k, v in load_block(args.weights, cfg, layer, device="cpu").items()
            }
        else:
            w = gpu_weights(cfg, layer, args.seed, device)
        fx = fixture(cfg, w, args.seed + layer, device)
        ref_call = run_block(cfg, w, layer, fx, par.SINGLE, None)
        ref, ref_ms = timed(ref_call, args.repeat)
        again = ref_call()
        rerun = block_rows(again, ref, par.SINGLE, False)
        record(
            {
                "cell": "block-tp1-rerun",
                "layer": layer,
                "ms": ref_ms,
                "equal": all(r["equal"] for r in rerun),
                "rows": rerun,
            }
        )
        if not real:
            cells[-1]["digests"] = {
                "video": digest(ref.video),
                "audio": digest(ref.audio),
                **(
                    {"router_indices": digest(ref.routing.indices)}
                    if ref.routing is not None
                    else {}
                ),
            }

        if args.golden:
            try:
                gv, ga, gc = fx["streams"]
                g_out = golden.pro_avatar_block(
                    cfg,
                    w,
                    layer,
                    fx["tables"],
                    gv,
                    ga,
                    fx["refs"],
                    gc,
                    1,
                    fx["pos"],
                    fx["history"],
                )
                rows = [
                    compare("video", ref.video, g_out.video),
                    compare("audio", ref.audio, g_out.audio),
                ]
                if g_out.caption is not None:
                    rows.append(compare("caption", ref.caption, g_out.caption))
                rows.append(compare("refs", ref.refs, g_out.refs))
                if ref.ref_routing is not None and "refs" in g_out.routing:
                    agree = (
                        ref.ref_routing.indices.sort(-1).values
                        == g_out.routing["refs"].indices.sort(-1).values
                    )
                    rows.append(
                        {
                            "name": "ref_router_index_sets_agree",
                            "fraction": float(agree.all(-1).float().mean()),
                        }
                    )
                if ref.routing is not None and "video" in g_out.routing:
                    agree = (
                        ref.routing.indices.sort(-1).values
                        == g_out.routing["video"].indices.sort(-1).values
                    )
                    rows.append(
                        {
                            "name": "router_index_sets_agree",
                            "fraction": float(agree.all(-1).float().mean()),
                        }
                    )
                record(
                    {
                        "cell": "strict-tp1-vs-golden",
                        "layer": layer,
                        "reported_only": True,
                        "rows": rows,
                    }
                )
            except torch.OutOfMemoryError as exc:
                record(skipped_cell("strict-tp1-vs-golden", layer, exc))
                g_out = None  # drop whatever the failed attempt still holds
            torch.cuda.empty_cache()

        for size, strided in tp_layouts(world, nodes, tps):
            tp_rank, pg = make_group(world, rank, size, strided)
            tp = par.TPGroup(size, tp_rank, pg)
            suffix = "-xnode" if strided else ""
            call = run_block(cfg, w, layer, fx, tp, None)
            out, ms = timed(call, args.repeat)
            rows = block_rows(out, ref, tp, False) + cached_ref_rows(call, out)
            record(
                {
                    "cell": f"block-tp{size}{suffix}",
                    "layer": layer,
                    "ms": ms,
                    "equal": all(r["equal"] for r in rows),
                    "rows": rows,
                }
            )
            if cfg.is_moe_layer(layer):
                ep = tp_block.EPGroup(size, tp_rank, pg)
                call = run_block(cfg, w, layer, fx, tp, ep)
                out, ms = timed(call, args.repeat)
                rows = block_rows(out, ref, tp, True) + cached_ref_rows(call, out)
                record(
                    {
                        "cell": f"block-tp{size}-ep{suffix}",
                        "layer": layer,
                        "ms": ms,
                        "equal": all(r["equal"] for r in rows),
                        "rows": rows,
                    }
                )
                # row 35 on its own: logits over the gathered tokens
                x = fx["moe_in"]
                lw = tp_block.shard_block_weights(cfg, w, layer, tp)
                r_ref = tp_block.route(
                    cfg, tp_block.shard_block_weights(cfg, w, layer, par.SINGLE), x, par.SINGLE
                )
                r_got = tp_block.route(cfg, lw, x, tp)
                rows = [
                    compare("logits", r_got.logits, r_ref.logits),
                    compare("indices", r_got.indices, r_ref.indices),
                    compare("weights", r_got.weights, r_ref.weights),
                ]
                record(
                    {
                        "cell": f"router-tp{size}{suffix}",
                        "layer": layer,
                        "equal": all(r["equal"] for r in rows),
                        "rows": rows,
                    }
                )
                del lw
            if not strided:
                xa = fx["streams"][1]
                wa = w["self_attention.a_proj.weight"]
                row = compare("a_proj", *strict_row(xa, wa, tp))
                record(
                    {
                        "cell": f"strict-row-tp{size}",
                        "layer": layer,
                        "equal": row["equal"],
                        "rows": [row],
                    }
                )
                y = released_row(xa, wa, tp_rank, size, pg)
                y1 = F.linear(xa, wa)
                record(
                    {
                        "cell": f"released-row-tp{size}",
                        "layer": layer,
                        "reported_only": True,
                        "rows": [compare("a_proj", y, y1)],
                    }
                )

        if cfg.is_moe_layer(layer):
            x = fx["moe_in"]
            ref_w = tp_block.shard_block_weights(cfg, w, layer, par.SINGLE)
            moe_ref, r_ref = tp_block.moe_tp(cfg, ref_w, x, x.shape[0], par.SINGLE)
            for size in eps:
                ep_rank, pg = make_group(world, rank, size, False)
                ep = tp_block.EPGroup(size, ep_rank, pg)
                view = par.TPGroup(1, 0)
                ew = tp_block.shard_block_weights(cfg, w, layer, view, ep)
                counts = par.sequence_counts(x.shape[0], size)
                start = par.sequence_offsets(counts)[ep_rank]
                sl = slice(start, start + counts[ep_rank])
                (got, r_got), ms = timed(lambda: tp_block.moe_ep(cfg, ew, x[sl], ep), args.repeat)
                rows = [
                    compare("moe_out", got, moe_ref[sl]),
                    compare("indices", r_got.indices, r_ref.indices[sl]),
                    compare("weights", r_got.weights, r_ref.weights[sl]),
                ]
                record(
                    {
                        "cell": f"moe-ep{size}",
                        "layer": layer,
                        "ms": ms,
                        "equal": all(r["equal"] for r in rows),
                        "rows": rows,
                    }
                )
                del ew
            grad_cells(cfg, w, layer, fx, ref_w, world, rank, nodes, tps, eps, args, record)
            del ref_w
        del w, fx, ref
        torch.cuda.empty_cache()

    gathered: list[list[dict]] = [[] for _ in range(world)] if rank == 0 else []
    dist.gather_object(cells, gathered if rank == 0 else None, dst=0)
    ok = True
    if rank == 0:
        flat = [c for per in gathered for c in per]
        summary = summarize_cells(flat)
        ok = all(s["pass"] for s in summary.values() if not s["reported_only"])
        report = {
            "schema": SCHEMA,
            "world": world,
            "nodes": nodes,
            "gpu": torch.cuda.get_device_name(device),
            "torch": torch.__version__,
            "triton": __import__("triton").__version__,
            "python": platform.python_version(),
            "weights": "real" if real else "synthetic",
            "fixture": {
                "grid": GRID,
                "frames": FRAMES,
                "audio": AUDIO,
                "caption": CAPTION,
                "past_frames": PAST_FRAMES,
                "past_audio": PAST_AUDIO,
                "reference_grids": REF_GRIDS,
                "seed": args.seed,
            },
            "gpu_mem_gib_cap": args.gpu_mem_gib,
            "gated_pass": ok,
            "summary": sorted(summary.values(), key=lambda s: (s["layer"], s["cell"])),
            "cells": flat,
        }
        pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)
        print(f"gated_pass={ok} -> {args.out}", flush=True)
    flag = torch.tensor([int(ok)], device=device)
    dist.broadcast(flag, 0)
    dist.destroy_process_group()
    return 0 if bool(flag.item()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
