# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""One cell of the Kimi-K3.1 pipeline matrix (RFC #924 item 33, ``k31-pipeline-v1``).

Run under ``torchrun --nproc-per-node <pp>`` (or plain ``python`` for ``--pp 1``). Every rank
holds one stage (TP = 1). Phases, in order:

1. ``eval``: forward of every pass without gradients (the rollout-side recompute);
2. ``train``: forward + backward of every pass (GPipe or 1F1B), LoRA grads accumulate in pass order;
3. ``step``: global LoRA grad-norm clip (same bits for every split) and AdamW on each stage's LoRA;
   adapter-only sync export, rollout-side reimport, per-key digests;
4. ``post``: forward of every pass with the updated adapters.

Writes ``<out>/<name>/rank<R>.pt`` (logp, LoRA grads, updated adapters, layer traces) and
``rank<R>.json`` (stage, wire, digests, timings, provenance). ``ws2_k31_pp_compare.py`` compares
cells against the PP1 cell. With ``--control kind:layer`` a negative control runs; refusals are
recorded, not raised.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import time
from pathlib import Path
from typing import Any

import torch

from rl_engine.models.kimi_k31.pipeline_map import plan_stages, validate_stage_map
from rl_engine.validation.models import k31_pipeline as kp

DEFAULT_PASSES = "2560+512,512+2560,3072,1024+1024+1024"


def parse_passes(spec: str) -> list[list[int]]:
    return [[int(x) for x in p.split("+")] for p in spec.split(",")]


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pp", type=int, required=True)
    ap.add_argument("--layers", type=int, default=13)
    ap.add_argument("--policy", default="block_aligned", choices=("block_aligned", "even_layers"))
    ap.add_argument("--cuts", default="", help="comma list of stage start layers (1..pp-1)")
    ap.add_argument("--schedule", default="gpipe", choices=kp.SCHEDULES)
    ap.add_argument("--dims", default="k31", choices=("k31", "tiny"))
    ap.add_argument("--passes", default=DEFAULT_PASSES)
    ap.add_argument("--control", default="", help="kind:layer[:row], e.g. wire_hidden:7")
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if world != args.pp:
        raise SystemExit(f"world size {world} != pp {args.pp} (TP = 1 in this matrix)")
    nccl = kp.set_nccl_env(args.pp)
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    if args.pp > 1:
        import torch.distributed as dist

        dist.init_process_group(
            "nccl", device_id=device, timeout=datetime.timedelta(minutes=20)
        )

    cuts = tuple(int(c) for c in args.cuts.split(",") if c)
    stage_map = plan_stages(args.layers, args.pp, policy=args.policy, cuts=cuts or None)
    stage = stage_map.stages[rank]
    dims = kp.FixtureDims.k31() if args.dims == "k31" else kp.FixtureDims.tiny()
    control = None
    if args.control:
        kind, layer, *row = args.control.split(":")
        control = kp.Control(kind, int(layer), int(row[0]) if row else 0)

    out = Path(args.out) / args.name
    out.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "contract": kp.CONTRACT,
        "name": args.name,
        "rank": rank,
        "args": vars(args),
        "stage_map": validate_stage_map(stage_map),
        "stage": stage.to_dict(),
        "dims": dims.to_dict(),
        "nccl_env": nccl,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(device),
        "capability": list(torch.cuda.get_device_capability(device)),
        "control": args.control or None,
        "phases": {},
    }
    try:
        import rl_engine._C as C

        summary["rl_engine_C"] = os.path.realpath(C.__file__)
    except ImportError as exc:  # strict kernels below then fail closed
        summary["rl_engine_C"] = f"unavailable: {exc}"
    if "nccl" in dir(torch.cuda) and args.pp > 1:
        summary["nccl_version"] = ".".join(map(str, torch.cuda.nccl.version()))

    t0 = time.perf_counter()
    fixture = kp.K31PipelineFixture(dims, stage, device=device)
    _sync(device)
    summary["build_s"] = time.perf_counter() - t0
    summary["lora_keys"] = [k for k, _ in fixture.lora_named_parameters()]
    passes = kp.make_requests(parse_passes(args.passes), dims.vocab, device)
    summary["passes"] = [list(p.seqlens) for p in passes]
    pipe = kp.Pipeline(fixture, stage_map, control=control)
    saved: dict[str, Any] = {}
    refused = (kp.HandoffError, kp.WireSpecError, kp.AttnResStateError)

    def phase(name: str, train: bool) -> bool:
        pipe.trace = kp.Trace()
        torch.cuda.reset_peak_memory_stats(device)
        _sync(device)
        t = time.perf_counter()
        try:
            res = pipe.run(passes, train=train, schedule=args.schedule)
        except refused as exc:
            summary["phases"][name] = {"refused": f"{type(exc).__name__}: {exc}"}
            return False
        _sync(device)
        summary["phases"][name] = {
            "seconds": time.perf_counter() - t,
            "peak_gib": torch.cuda.max_memory_allocated(device) / 2**30,
            "handoffs": res.reports if rank == 0 else None,
            "losses": [float(x) for x in res.losses],
        }
        if stage.last:
            saved[f"logp_{name}"] = [x.float().cpu() for x in res.logp]
        saved[f"trace_{name}"] = pipe.trace.to_cpu()
        return True

    ok = phase("eval", False)
    named = fixture.lora_named_parameters()
    if ok:
        ok = phase("train", True)
    if ok:
        saved["grads"] = {k: p.grad.detach().cpu().clone() for k, p in named if p.grad is not None}
        summary["grad_digests"] = {
            k: kp.digest(p.grad) for k, p in named if p.grad is not None
        }

        def gathered(value):
            return pipe._gather(value)

        norm, coef = kp.grad_norm_clip_(named, gathered, args.max_grad_norm)
        opt = torch.optim.AdamW(
            [p for _, p in named], lr=args.lr, foreach=False, fused=False, weight_decay=0.01
        )
        opt.step()
        opt.zero_grad(set_to_none=True)
        exported = fixture.export_sync()
        roundtrip = fixture.reimport_sync(exported)
        sync = {k: kp.digest(v) for k, v in sorted(exported.items())}
        summary["step"] = {
            "grad_norm": norm,
            "clip_coef": coef,
            "sync_digests": sync,
            "sync_roundtrip_equal": all(
                torch.equal(exported[k], roundtrip[k]) for k in exported
            )
            and set(exported) == set(roundtrip),
            "sync_bytes": int(sum(v.numel() * v.element_size() for v in exported.values())),
        }
        manifest = pipe._gather({k: (stage.pp_rank, d) for k, d in sync.items()})
        if rank == 0:
            merged: dict[str, Any] = {}
            dup = []
            for m in manifest:
                for k, v in m.items():
                    if k in merged:
                        dup.append(k)
                    merged[k] = v
            expected = kp.expected_lora_keys(args.layers, dims)
            summary["sync_manifest"] = {
                "keys": len(merged),
                "duplicates": dup,
                "missing": sorted(set(expected) - set(merged)),
                "extra": sorted(set(merged) - set(expected)),
                "wrong_owner": sorted(
                    k for k, (owner, _) in merged.items() if stage_map.owner(k) != owner
                ),
                "digests": {k: d for k, (_, d) in sorted(merged.items())},
            }
        saved["adapters_post"] = {k: v.cpu() for k, v in exported.items()}
        ok = phase("post", False)

    torch.save(saved, out / f"rank{rank}.pt")
    (out / f"rank{rank}.json").write_text(json.dumps(summary, indent=1, default=str))
    if args.pp > 1:
        import torch.distributed as dist

        dist.barrier()
        dist.destroy_process_group()
    print(f"[{args.name}] rank {rank} done: " + ", ".join(
        f"{k}={'refused' if 'refused' in v else round(v['seconds'], 2)}"
        for k, v in summary["phases"].items()
    ), flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
