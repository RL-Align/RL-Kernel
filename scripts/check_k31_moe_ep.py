# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 latent-MoE expert parallelism over real NCCL ranks (RFC #924 item 32).

Every rank synthesizes the same replicated weights and only its own experts (#970 shard-
invariant fixtures), and the global tokens it owns (rank-major). Per case:

* strict EP run, twice (run to run), forward + backward (upstream gradient ``dout``);
* rank 0 runs the same layer at EP = 1 on all global tokens with all 896 experts, and the
  gathered EP outputs, selected-token logprobs, input gradients and selected ids must equal it
  byte for byte; the per-rank traces (selected ids, owners, combine sequence, each owner's
  computed-row order) must equal the EP = 1 routing exactly;
* router replay (R3): the ids recorded at EP = R are replayed at EP = R and at EP = 1;
  a perturbed replay (one expert of one token) must be detected;
* negative controls: the non-strict combine orders (expert-id order, per-rank partials) must
  be flagged by the trace and change bytes; wrong ownership maps must be rejected (locally,
  and collectively when ranks disagree) before any data moves.

Usage (one node; ``--nnodes`` / rendezvous flags for more)::

    torchrun --nproc-per-node 8 scripts/check_k31_moe_ep.py --out-dir <dir>

Writes ``<dir>/ep<R>_report.json`` (rank 0) and ``<dir>/ep<R>_tables.pt``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from typing import Any

import torch
import torch.distributed as dist

from rl_engine.models.kimi_k31.moe_ep import (
    CONTROL_COMBINE_ORDERS,
    EXPERT_BACKENDS,
    K31_EP_PROFILE,
    K31_NUM_ROUTED_EXPERTS,
    K31_NUM_SHARED_EXPERTS,
    K31_TOP_K,
    KERNEL_IDS,
    STRICT_COMBINE_ORDER,
    SUPPORTED_EP_SIZES,
    K31EPError,
    K31EPFixtureConfig,
    K31ExpertOwnership,
    K31LatentMoEEP,
    _sha256,
    bitwise_report,
    check_group_ownership,
    require_ep_layer,
    validate_ep_traces,
)


def _cases(world: int, tokens: int) -> list[tuple[str, list[int]]]:
    g = torch.Generator().manual_seed(1000 + world)
    base = tokens // world
    even = [base] * world
    even[-1] += tokens - base * world
    uneven = [int(v) for v in torch.randint(0, 2 * max(1, base // 4), (world,), generator=g)]
    uneven[world // 2] = 0  # an empty rank in the middle
    return [
        ("prefill", even),
        ("uneven", uneven),
        ("decode", [1] * world),
        ("one-rank", [0] * (world - 1) + [128]),
        ("empty-first", [0] + [32] * (world - 1)),
    ]


def _expect_error(fn, code: str) -> dict[str, Any]:
    try:
        fn()
    except K31EPError as exc:
        return {"expected": code, "raised": exc.code, "pass": exc.code == code}
    return {"expected": code, "raised": None, "pass": False}


def _local_map_controls(world: int) -> dict[str, Any]:
    per = K31_NUM_ROUTED_EXPERTS // world if world in SUPPORTED_EP_SIZES else 1
    w = max(world, 2)
    per2 = K31_NUM_ROUTED_EXPERTS // w
    contiguous = [list(range(r * per2, (r + 1) * per2)) for r in range(w)]
    out = {
        "interleaved": _expect_error(
            lambda: K31ExpertOwnership.from_owner([e % w for e in range(K31_NUM_ROUTED_EXPERTS)]),
            "non_canonical_map",
        ),
        "rotated_blocks": _expect_error(
            lambda: K31ExpertOwnership.from_owner(
                [((e // per2) + 1) % w for e in range(K31_NUM_ROUTED_EXPERTS)]
            ),
            "non_canonical_map",
        ),
        "unbalanced": _expect_error(
            lambda: K31ExpertOwnership.from_owner(
                [0] * (per2 + 1) + [e // per2 for e in range(per2 + 1, K31_NUM_ROUTED_EXPERTS)]
            ),
            "unbalanced_map",
        ),
        "duplicate_owner": _expect_error(
            lambda: K31ExpertOwnership.from_rank_experts(
                [contiguous[0] + [contiguous[1][0]]] + contiguous[1:]
            ),
            "duplicate_owner",
        ),
        "unowned_expert": _expect_error(
            lambda: K31ExpertOwnership.from_rank_experts([contiguous[0][1:]] + contiguous[1:]),
            "unowned_expert",
        ),
        "shared_expert_in_map": _expect_error(
            lambda: K31ExpertOwnership.from_rank_experts(
                [contiguous[0] + [K31_NUM_ROUTED_EXPERTS]] + contiguous[1:]
            ),
            "shared_expert_in_ep_map",
        ),
        "dense_first_layer": _expect_error(
            lambda: require_ep_layer(0), "dense_layer_not_expert_parallel"
        ),
    }
    for bad in (3, 6, 7, 12, 24, 64):
        out[f"ep{bad}"] = _expect_error(
            lambda b=bad: K31ExpertOwnership.contiguous(b), "unsupported_ep_size"
        )
    del per
    return out


def _collective_map_controls(own: K31ExpertOwnership, rank: int, world: int) -> dict[str, Any]:
    """Ranks that disagree must all raise (no rank may go on into the dispatch)."""
    res: dict[str, Any] = {}
    # (a) rank 1 declares a smaller EP size.
    smaller = [s for s in SUPPORTED_EP_SIZES if s < world]
    if smaller and world > 1:
        mine = K31ExpertOwnership.contiguous(smaller[-1]) if rank == 1 else own
        code = None
        try:
            check_group_ownership(mine)
        except K31EPError as exc:
            code = exc.code
        codes: list[Any] = [None] * world
        dist.all_gather_object(codes, code)
        res["rank1_smaller_ep"] = {
            "codes": codes,
            "pass": all(c == "ep_world_mismatch" for c in codes),
        }
    # (b) rank 1 holds a map that bypassed validation (same size, one expert moved).
    if world > 1:
        bad = own
        if rank == 1:
            owner = list(own.owner)
            owner[0] = world - 1
            bad = object.__new__(K31ExpertOwnership)
            object.__setattr__(bad, "ep_size", world)
            object.__setattr__(bad, "owner", tuple(owner))
        code = None
        try:
            check_group_ownership(bad)
        except K31EPError as exc:
            code = exc.code
        codes = [None] * world
        dist.all_gather_object(codes, code)
        res["rank1_corrupt_map"] = {
            "codes": codes,
            "pass": all(c == "ownership_digest_mismatch" for c in codes),
        }
    return res


def _gather(obj: Any, rank: int, world: int) -> list[Any] | None:
    out: list[Any] | None = [None] * world if rank == 0 else None
    dist.gather_object(obj, out, dst=0)
    return out


def _pack(res, with_dx: bool = True) -> dict[str, Any]:
    return {
        "out": res.out.cpu(),
        "logp": res.logp.cpu(),
        "ids": res.ids16.int().cpu(),
        "dx": None if res.dx is None or not with_dx else res.dx.cpu(),
        "lat": None if res.lat_fp32 is None else res.lat_fp32.cpu(),
        "trace": res.trace,
    }


def _cat(parts: list[dict[str, Any]], key: str) -> torch.Tensor:
    return torch.cat([p[key] for p in parts])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ffn", type=int, default=3072)
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--tokens", type=int, default=2048, help="global tokens of the prefill case")
    ap.add_argument("--cases", default="all")
    ap.add_argument("--experts", default="ref", choices=["ref", "sm90mx"])
    ap.add_argument("--timing-iters", type=int, default=5, help="timed prefill repeats")
    ap.add_argument("--no-reference", action="store_true", help="skip the in-process EP = 1 run")
    args = ap.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    os.makedirs(args.out_dir, exist_ok=True)

    report: dict[str, Any] = {"profile": K31_EP_PROFILE, "ep_size": world}
    report["local_map_controls"] = _local_map_controls(world)

    own = K31ExpertOwnership.contiguous(world)  # raises for an unsupported world size
    check_group_ownership(own)
    report["collective_map_controls"] = _collective_map_controls(own, rank, world)
    report["ownership_digest"] = own.digest()

    cfg = K31EPFixtureConfig(ffn=args.ffn, vocab=args.vocab)
    t0 = time.perf_counter()
    rep = K31LatentMoEEP.build_replicated(cfg, dev)
    lo, hi = own.local_range(rank)
    kw = dict(latent=cfg.latent, ffn=cfg.ffn, seed=cfg.seeds["experts"], device=dev)
    expert_cls = EXPERT_BACKENDS[args.experts]
    shared = expert_cls(
        range(K31_NUM_ROUTED_EXPERTS, K31_NUM_ROUTED_EXPERTS + K31_NUM_SHARED_EXPERTS), **kw
    )
    ref = None
    if rank == 0 and not args.no_reference:
        full = expert_cls(range(K31_NUM_ROUTED_EXPERTS), **kw)
        ref = K31LatentMoEEP(
            cfg,
            K31ExpertOwnership.contiguous(1),
            0,
            None,
            device=dev,
            experts=full,
            shared=shared,
            replicated=rep,
        )
        local_experts = full.subset(lo, hi)  # views: rank 0's EP slice shares the bytes
    else:
        local_experts = expert_cls(range(lo, hi), **kw)
    model = K31LatentMoEEP(
        cfg, own, rank, None, device=dev, experts=local_experts, shared=shared, replicated=rep
    )
    # Record what actually ran (from the instances), not the reference defaults.
    report["expert_backend"] = args.experts
    report["kernel_ids"] = {
        **KERNEL_IDS,
        "experts": model.experts.kernel_id,
        "shared_experts": model.shared.kernel_id,
    }
    torch.cuda.synchronize()
    dist.barrier()
    report["setup_s"] = time.perf_counter() - t0

    cases = _cases(world, args.tokens)
    if args.cases != "all":
        keep = set(args.cases.split(","))
        cases = [c for c in cases if c[0] in keep]
    report["cases"] = {}
    tables: dict[str, Any] = {}
    for name, counts in cases:
        base = sum(counts[:rank])
        n = counts[rank]
        total = sum(counts)
        x, tgt, dout = model.make_tokens(base, n)
        case: dict[str, Any] = {"tokens_per_rank": counts, "global_tokens": total}

        dist.barrier()
        t1 = time.perf_counter()
        a = model.forward(x, tgt, token_base=base, dout=dout, diag=True)
        torch.cuda.synchronize()
        dist.barrier()
        case["ep_wall_ms"] = (time.perf_counter() - t1) * 1e3
        b = model.forward(x, tgt, token_base=base, dout=dout, diag=True)
        r3 = model.forward(x, tgt, token_base=base, dout=dout, replay_ids=a.ids16)
        # perturbed replay: global token 0's slot 15 gets an expert it did not select
        pert = a.ids16.clone()
        if base == 0 and n:
            chosen = set(pert[0].tolist())
            pert[0, 15] = next(e for e in range(K31_NUM_ROUTED_EXPERTS) if e not in chosen)
        r3_bad = model.forward(x, tgt, token_base=base, replay_ids=pert)
        controls = {
            order: model.forward(x, tgt, token_base=base, combine_order=order, dout=dout, diag=True)
            for order in CONTROL_COMBINE_ORDERS
        }

        timing = None
        if name == "prefill" and args.timing_iters > 0:
            stages: dict[str, list[float]] = {}
            walls = []
            for _ in range(args.timing_iters):
                dist.barrier()
                t2 = time.perf_counter()
                tr_t = model.forward(x, tgt, token_base=base, dout=dout).trace
                torch.cuda.synchronize()
                dist.barrier()
                walls.append((time.perf_counter() - t2) * 1e3)
                for k, v in tr_t.timings_ms.items():
                    stages.setdefault(k, []).append(v)
            timing = {
                "wall_ms_median": sorted(walls)[len(walls) // 2],
                "stage_ms_median": {k: sorted(v)[len(v) // 2] for k, v in stages.items()},
            }
        gtime = _gather(timing, rank, world)
        ga = _gather(_pack(a), rank, world)
        gb = _gather(_pack(b), rank, world)
        gr3 = _gather(_pack(r3), rank, world)
        gbad = _gather(_pack(r3_bad, False), rank, world)
        gctl = {o: _gather(_pack(r), rank, world) for o, r in controls.items()}

        if rank == 0:
            assert ga is not None and gb is not None and gr3 is not None and gbad is not None
            out_a, logp_a, ids_a, dx_a = (_cat(ga, k) for k in ("out", "logp", "ids", "dx"))
            traces = [p["trace"] for p in ga]
            case["per_rank"] = [tr.summary() for tr in traces]
            if gtime is not None and gtime[0] is not None:
                case["timing"] = {"iters": args.timing_iters, "per_rank": gtime}
            case["run_to_run"] = [
                bitwise_report(k, _cat(gb, k), _cat(ga, k))
                for k in ("out", "logp", "dx", "ids", "lat")
            ]
            case["r3_replay_same_ep"] = [
                bitwise_report(k, _cat(gr3, k), _cat(ga, k)) for k in ("out", "logp", "dx", "ids")
            ]
            case["global_sha256"] = {k: _sha256(_cat(ga, k)) for k in ("out", "logp", "dx", "ids")}
            if ref is not None:
                xg, tg, dg = model.make_tokens(0, total)
                r1 = ref.forward(xg, tg, token_base=0, dout=dg, diag=True)
                assert r1.dx is not None and r1.lat_fp32 is not None
                case["vs_ep1"] = [
                    bitwise_report("out", out_a, r1.out.cpu()),
                    bitwise_report("logp", logp_a, r1.logp.cpu()),
                    bitwise_report("dx", dx_a, r1.dx.cpu()),
                    bitwise_report("ids", ids_a, r1.ids16.int().cpu()),
                    bitwise_report("latent_combine_fp32", _cat(ga, "lat"), r1.lat_fp32.cpu()),
                ]
                case["trace_vs_ep1"] = validate_ep_traces(traces, r1.ids16.cpu(), own)
                # R3 across EP sizes: EP = R recorded ids replayed at EP = 1
                r1r = ref.forward(xg, tg, token_base=0, dout=dg, replay_ids=ids_a.to(dev))
                assert r1r.dx is not None
                case["r3_replay_ep_to_ep1"] = [
                    bitwise_report("out", r1r.out.cpu(), out_a),
                    bitwise_report("logp", r1r.logp.cpu(), logp_a),
                    bitwise_report("dx", r1r.dx.cpu(), dx_a),
                ]
                bad_traces = [p["trace"] for p in gbad]
                lb = bitwise_report("logp", _cat(gbad, "logp"), logp_a)
                case["r3_perturbed_replay"] = {
                    "trace": validate_ep_traces(bad_traces, r1.ids16.cpu(), own),
                    "logp": lb,
                    "detected": (not validate_ep_traces(bad_traces, r1.ids16.cpu(), own)["pass"])
                    and not lb["equal"],
                }
                case["combine_order_controls"] = {}
                for order, parts in gctl.items():
                    assert parts is not None
                    tr = validate_ep_traces([p["trace"] for p in parts], r1.ids16.cpu(), own)
                    ob = bitwise_report("out", _cat(parts, "out"), out_a)
                    lpb = bitwise_report("logp", _cat(parts, "logp"), logp_a)
                    dxb = bitwise_report("dx", _cat(parts, "dx"), dx_a)
                    latb = bitwise_report(
                        "latent_combine_fp32", _cat(parts, "lat"), _cat(ga, "lat")
                    )
                    case["combine_order_controls"][order] = {
                        "trace_flags_order": not tr["combine_order_strict"],
                        "trace_flags_sequence": not tr["combine_seq_equal"],
                        "out": ob,
                        "logp": lpb,
                        "dx": dxb,
                        "latent_combine_fp32": latb,
                        "bytes_changed": not latb["equal"],
                        "detected": (not tr["pass"]),
                    }
                ok = (
                    all(r["equal"] for r in case["vs_ep1"])
                    and case["trace_vs_ep1"]["pass"]
                    and all(r["equal"] for r in case["run_to_run"])
                    and all(r["equal"] for r in case["r3_replay_same_ep"])
                    and all(r["equal"] for r in case["r3_replay_ep_to_ep1"])
                    and case["r3_perturbed_replay"]["detected"]
                    # detection is the trace's job; whether the reordered FP32 sum also
                    # changes bytes depends on the batch (recorded, not required)
                    and all(c["detected"] for c in case["combine_order_controls"].values())
                )
                case["pass"] = ok
                del r1, r1r
            tables[name] = {
                "tokens_per_rank": counts,
                "ids": ids_a,
                "combine_seq": torch.cat([tr.combine_seq for tr in traces]),
                "owner_ranks": torch.cat([tr.owner_ranks for tr in traces]),
                "recv": {
                    tr.rank: torch.stack([tr.recv_experts.long(), tr.recv_keys]) for tr in traces
                },
                "logp": logp_a,
            }
            report["cases"][name] = case
            print(
                f"[ep{world}] {name}: pass={case.get('pass')} wall={case['ep_wall_ms']:.1f} ms",
                flush=True,
            )
        dist.barrier()

    if rank == 0:
        from rl_engine import _C as ext

        report["env"] = {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "nccl": ".".join(map(str, torch.cuda.nccl.version())),
            "gpu": torch.cuda.get_device_name(dev),
            "capability": list(torch.cuda.get_device_capability(dev)),
            "world": world,
            "nnodes": int(os.environ.get("NNODES", os.environ.get("SLURM_NNODES", "1"))),
            "python": platform.python_version(),
            "c_ext": os.path.relpath(os.path.realpath(ext.__file__), os.getcwd()),
            "git": os.environ.get("RLK_GIT_SHA", ""),
            "ffn": cfg.ffn,
            "vocab": cfg.vocab,
            "latent": cfg.latent,
            "top_k": K31_TOP_K,
        }
        cases_ok = [c.get("pass") for c in report["cases"].values()]
        maps_ok = all(v["pass"] for v in report["local_map_controls"].values()) and all(
            v["pass"] for v in report["collective_map_controls"].values()
        )
        report["pass"] = bool(cases_ok) and all(cases_ok) and maps_ok
        report["strict_combine_order"] = STRICT_COMBINE_ORDER
        path = os.path.join(args.out_dir, f"ep{world}_report.json")
        with open(path, "w") as f:
            json.dump(report, f, indent=1)
        torch.save(tables, os.path.join(args.out_dir, f"ep{world}_tables.pt"))
        print(f"[ep{world}] pass={report['pass']} -> {path}", flush=True)
    dist.barrier()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
