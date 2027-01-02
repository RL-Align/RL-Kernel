# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 54 gate: full 29-layer Pro BF16 under TP and EP == the TP1 reference.

One streaming session (the one of ``row54_full_pro_gate.py``) runs on a whole released Pro
backbone with the strict TP / EP blocks (rows 34-36), once per layout:

* ``--layout tp1`` is one process with the blocks placed on ``--gpus`` cards, because the
  backbone does not fit one card. Every block still runs on one card with TP1 arithmetic. The
  digests of the run are the reference; pass its ``--out`` file to the other layouts.
* ``--layout tp`` splits heads, tokens and FFN width over the ranks (TP2 / TP4 / TP8).
* ``--layout ep`` gives every rank whole experts instead of slices; attention and the condition
  FFNs stay TP.

Each layout checks two things on every rank, over whole tensors (hidden states gathered over
tokens, KV over heads): its rollout has the bytes of the TP1 rollout, and its own no-grad windowed
replays have the bytes of its rollout. Entries are per chunk, step, layer and stream.

Forward only. The strict GEMMs of these blocks have no autograd; the MoE backward under TP / EP is
the row 36 gate, and full-model weight gradients are in ``row54_full_pro_gate.py`` (one card per
block). The strict GEMMs also differ from the eager ones of that gate, so digests of the two gates
are not comparable. The conditioning inputs are seeded random tensors.

Usage::

    python benchmarks/vidu_s3/row54_full_layout_gate.py --layout tp1 --weights <root> --out tp1.json
    torchrun --nproc-per-node 4 benchmarks/vidu_s3/row54_full_layout_gate.py --layout tp \
        --weights <root> --reference tp1.json --out tp4.json
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from benchmarks.vidu_s3.row53_full_mini_gate import session_for  # noqa: E402
from benchmarks.vidu_s3.row54_full_pro_gate import VARIANTS, split_layers  # noqa: E402
from rl_engine.models.vidu_s3 import parallel as par  # noqa: E402
from rl_engine.models.vidu_s3 import streaming as S  # noqa: E402
from rl_engine.models.vidu_s3.config import ViduS3Config  # noqa: E402
from rl_engine.models.vidu_s3.tp_block import EPGroup  # noqa: E402
from rl_engine.models.vidu_s3.tp_streaming import TPFixture, build_tp_fixture  # noqa: E402
from rl_engine.validation.models.vidu_s3_trajectory import (  # noqa: E402
    Entry,
    EntryKey,
    Ledger,
    gate_report,
)

SAME_RUN = ("variant", "layers", "session", "chunks", "grid", "torch", "capability")


def ledger_from_json(data: dict[str, Any]) -> Ledger:
    """Inverse of :meth:`Ledger.to_json` (digests only, no tensors)."""

    def entries(items: list[dict[str, Any]]) -> list[Entry]:
        return [
            Entry(EntryKey(**e["key"]), e["dtype"], tuple(e["shape"]), e["digest"]) for e in items
        ]

    return Ledger(data["label"], entries=entries(data["entries"]), noise=entries(data["noise"]))


def check_same_run(run: dict[str, Any], reference: dict[str, Any]) -> None:
    """The reference must be the TP1 run of the same model, session and software."""
    if reference["layout"] != "tp1":
        raise ValueError(f"the reference layout is {reference['layout']}, not tp1")
    diff = {k: (run[k], reference[k]) for k in SAME_RUN if run[k] != reference[k]}
    if diff:
        raise ValueError(f"the reference is a different run: {diff}")


def pro_tp_fixture(
    ckpt: pathlib.Path,
    cfg: ViduS3Config,
    ids: tuple[int, ...],
    tp: par.TPGroup,
    ep: EPGroup | None,
    device: torch.device,
    layer_devices: list[torch.device] | None,
) -> TPFixture:
    from rl_engine.models.vidu_s3.loader import load_block, load_globals

    globals_ = {
        k: v
        for k, v in load_globals(ckpt, device=device).items()
        if k.split(".")[0] in ("patch_embed", "final_layer", "timestep_embed")
    }
    where = dict(zip(ids, layer_devices or [device] * len(ids)))
    return build_tp_fixture(
        cfg,
        lambda layer: load_block(ckpt, cfg, layer, device=str(where[layer])),
        globals_,
        layer_ids=ids,
        tp=tp,
        ep=ep,
        device=device,
        layer_devices=layer_devices,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", required=True, help="root holding <variant>/backbone/bf16/")
    ap.add_argument("--variant", choices=VARIANTS, default="avatar-pro")
    ap.add_argument("--layout", choices=("tp1", "tp", "ep"), required=True)
    ap.add_argument("--reference", default=None, help="the --out file of the tp1 run")
    ap.add_argument("--layers", type=int, default=None, help="smoke: first N blocks only")
    ap.add_argument("--gpus", type=int, default=None, help="tp1: cards to spread the blocks over")
    ap.add_argument("--grid", type=int, nargs=2, default=(3, 4), metavar=("H", "W"))
    args = ap.parse_args()
    if (args.layout == "tp1") != (args.reference is None):
        ap.error("--reference is required for tp / ep and refused for tp1")
    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    if (args.layout == "tp1") != (world == 1):
        ap.error("tp1 is one process; tp / ep need torchrun with 2, 4 or 8 ranks")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    tp, ep = par.SINGLE, None
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
        tp = par.TPGroup(world, rank, dist.group.WORLD)
        ep = EPGroup(world, rank, dist.group.WORLD) if args.layout == "ep" else None

    ckpt = pathlib.Path(args.weights) / args.variant / "backbone" / "bf16"
    cfg = ViduS3Config.from_json(ckpt / "config.json", args.variant)
    ids = tuple(range(cfg.num_layers if args.layers is None else args.layers))
    where = None
    if world == 1:
        gpus = args.gpus or torch.cuda.device_count()
        where = [torch.device("cuda", d) for d in split_layers(len(ids), gpus)]
    t0 = time.time()
    fx = pro_tp_fixture(ckpt, cfg, ids, tp, ep, device, where)
    load_seconds = round(time.time() - t0, 1)
    session, inputs, windows = session_for(cfg, None, str(device), tuple(args.grid))
    run: dict[str, Any] = {
        "gate": "vidu_s3.full_layout_gate (RFC #1015 row 54)",
        "device": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "variant": args.variant,
        "layout": args.layout if world == 1 else f"{args.layout}{world}",
        "ranks": world,
        "cards": world if where is None else len(set(where)),
        "layers": len(ids),
        "full_model": len(ids) == cfg.num_layers,
        "session": session,
        "chunks": inputs.num_chunks,
        "grid": list(args.grid),
        "load_seconds": load_seconds,
    }
    reports: dict[str, dict[str, Any]] = {}
    with S.deterministic_algorithms():
        t1 = time.time()
        ro = S.rollout(fx, inputs, label=run["layout"])
        run["rollout_seconds"] = round(time.time() - t1, 1)
        if args.reference is not None:
            reference = json.loads(pathlib.Path(args.reference).read_text())
            check_same_run(run, reference)
            reports["rollout == tp1"] = gate_report(
                ledger_from_json(reference["ledger"]), ro.ledger
            )
        t1 = time.time()
        for window in windows:
            rp = S.replay(fx, inputs, ro.trace, window, grad=False)
            reports[f"replay {window} == rollout"] = S.parity_report(ro.ledger, rp.ledger, window)
        run["replay_seconds"] = round(time.time() - t1, 1)
    run["peak_memory_gib"] = [
        round(torch.cuda.max_memory_allocated(d) / 2**30, 1)
        for d in (range(run["cards"]) if where is not None else [device])
    ]
    passed = [r["pass"] for r in reports.values()]
    ranks_ok = [all(passed)]
    if world > 1:
        gathered: list[Any] = [None] * world
        dist.all_gather_object(gathered, (all(passed), run["peak_memory_gib"][0]))
        ranks_ok = [g[0] for g in gathered]
        run["peak_memory_gib"] = [g[1] for g in gathered]
    run["evicted"] = ro.evicted
    run["checks"] = reports
    run["ranks_passed"] = sum(ranks_ok)
    run["all_checks_pass"] = all(ranks_ok)
    run["pass"] = bool(run["full_model"] and all(ranks_ok))
    if not all(passed):
        for name, r in reports.items():
            if not r["pass"]:
                print(f"rank {rank}: {name}: {r['first_drift']} {r['noise_drift']}", flush=True)
    if rank == 0:
        if args.layout == "tp1":
            run["ledger"] = ro.ledger.to_json()
        pathlib.Path(args.out).write_text(json.dumps(run, indent=1, sort_keys=True))
        shown = ("layout", "all_checks_pass", "pass", "ranks_passed", "layers", "load_seconds")
        shown += ("rollout_seconds", "replay_seconds", "peak_memory_gib")
        compared = {name: r["compared_entries"] for name, r in reports.items()}
        print(json.dumps({k: run[k] for k in shown} | {"compared": compared}), flush=True)
    if world > 1:
        dist.destroy_process_group()
    if not all(ranks_ok):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
