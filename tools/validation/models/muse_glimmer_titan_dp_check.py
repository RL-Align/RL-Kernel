# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""FSDP2 data-parallel check of the strict TorchTitan Muse package (plan 6.3 / item 23 pieces).

Run under torchrun with world >= 2 (one GPU per rank), no Miles trainer::

    $PY -m torch.distributed.run --nproc-per-node 2 \
        tools/validation/models/muse_glimmer_titan_dp_check.py --cut <cut> --out <dir>

Every rank builds the package (``standalone.build_model``, LoRA r32/a64), sets the same nonzero
rank-32 adapter, wraps it with torchtitan's own ``apply_fsdp_to_decoder`` (the call
``Decoder._apply_fsdp`` makes inside Miles: bf16 params, fp32 reduce, mesh ``dp_shard``), and
loads an L1 ``MuseModel`` reference of the same cut on its GPU. Then, per rank:

  score     a batch common to all ranks and a rank-own batch: TorchTitan forward + lm_head ==
            L1 ``forward_train`` + ``MuseHead.selected_logprob`` (int32 view, position 0 of
            each sequence skipped, equal counts, FP64 k3); the common batch is int32-equal
            across ranks
  backward  two identical backward passes on the rank-own batch give byte-identical (reduced,
            sharded and gathered) LoRA grads; the grad digest is written so a second launch
            can be compared byte for byte (``--compare <other report>``)
  step      one AdamW update on the sharded LoRA parameters; the exported adapter (gathered,
            BF16) digest == ``trainer_adapter_sha256``, equal on every rank, changed by the
            step; the post-step forward == L1 with exactly the exported adapter
  memory    peak allocated / reserved per rank

Writes ``<out>/<cut>-dp<world>-report.json`` (rank 0). Exit 0 only if every check passes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from rl_engine.integrations.common.logprob_gate import compare_logprobs  # noqa: E402
from rl_engine.integrations.engines.train.torchtitan.models.muse_glimmer.model import (  # noqa: E402
    lora_tensors,
    trainer_adapter_sha256,
)
from rl_engine.integrations.engines.train.torchtitan.models.muse_glimmer.standalone import (  # noqa: E402
    build_model,
)
from rl_engine.models.muse_glimmer.lora import MuseLora, adapter_sha256, init_adapters  # noqa: E402
from rl_engine.models.muse_glimmer.model import MuseModel, MuseWeights  # noqa: E402
from rl_engine.models.muse_glimmer.paged import MuseStepLayout  # noqa: E402

LENS = (1, 2, 17, 64, 511, 512, 513, 1000, 2047, 2048, 2049, 3000)
BWD_LENS = (2, 17, 64, 513, 1000, 2049)


def log(msg: str) -> None:
    r = dist.get_rank() if dist.is_initialized() else 0
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())}][rank{r}] {msg}", flush=True)


def packed(lens, vocab, seed):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab, (sum(lens),), generator=g)
    pos = torch.cat([torch.arange(n) for n in lens])
    rows, tg, first = [], [], 0
    for n in lens:  # position 0 of a sequence has no logprob: score tokens 1..n-1
        rows += list(range(first, first + n - 1))
        tg += list(range(first + 1, first + n))
        first += n
    return ids, pos, torch.tensor(rows), ids[torch.tensor(tg, dtype=torch.long)]


def titan_logprob(model, ids, pos, rows, targets):
    hidden = model(ids[None].cuda(), pos[None].cuda())[0]
    return model.lm_head(hidden.index_select(0, rows.cuda()), targets.cuda())


def ref_logprob(ref, lens, ids, rows, targets, lora):
    layout = MuseStepLayout.from_lens(list(lens), device="cuda")
    with torch.no_grad():
        h = ref.forward_train(ids.cuda(), layout, lora=lora)
        return ref.selected_logprob(h.index_select(0, rows.cuda()).contiguous(), targets.cuda())


def gate(a, b, lens) -> dict:
    g = compare_logprobs(a.float().cpu(), b.float().cpu()).as_dict()
    g["expected"] = sum(n - 1 for n in lens)
    g["counts_equal"] = int(a.numel()) == int(b.numel()) == g["expected"]
    if not g["counts_equal"]:
        g["status"] = "FAIL"
    return g


def int32_sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().float().contiguous().view(torch.int32).cpu().numpy().tobytes()).hexdigest()


def set_lora(model, tensors):
    with torch.no_grad():
        for block in model.layers.values():
            for target in model._rlk.lora.targets:
                c, p = target.split(".")
                mod = getattr(getattr(block, c), p)
                base = f"model.language_model.layers.{block.index}.{target}"
                mod.lora_a.weight.copy_(tensors[f"{base}.lora_A.weight"])
                mod.lora_b.weight.copy_(tensors[f"{base}.lora_B.weight"])


def nonzero_adapter(cfg, lcfg, seed):
    t = init_adapters(cfg, lcfg, seed=seed)
    g = torch.Generator().manual_seed(seed + 1)
    for k in list(t):
        if k.endswith("lora_B.weight"):
            t[k] = torch.randn(t[k].shape, generator=g) * 0.02
    return t


def full(t):
    from torch.distributed.tensor import DTensor

    return t.full_tensor() if isinstance(t, DTensor) else t


def local(t):
    from torch.distributed.tensor import DTensor

    return t.to_local() if isinstance(t, DTensor) else t


def grads_digest(named: dict) -> tuple[str, dict]:
    h = hashlib.sha256()
    per = {}
    for k in sorted(named):
        b = named[k].detach().contiguous().cpu()
        raw = b.view(torch.int32 if b.dtype == torch.float32 else torch.int16).numpy().tobytes()
        h.update(k.encode())
        h.update(raw)
        per[k] = hashlib.sha256(raw).hexdigest()[:16]
    return h.hexdigest(), per


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cut", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--tag", default="")
    ap.add_argument("--compare", default="", help="an earlier report of the same cut: grads/export bytes must match")
    ap.add_argument("--dump-grads", default="", help="rank 0 saves the gathered fp32 LoRA grads (diagnostic)")
    ap.add_argument("--same-batch", action="store_true",
                    help="every rank uses rank 0's own/backward batch: the reduced grads must then equal a world-1 run's")
    args = ap.parse_args(argv)

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    rank, world = dist.get_rank(), dist.get_world_size()
    cut = Path(args.cut)
    name = cut.name
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res: dict = {"rank": rank, "device": torch.cuda.get_device_name(), "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES")}
    checks: dict[str, bool] = {}

    from torch.distributed.device_mesh import init_device_mesh
    from torchtitan.distributed.fsdp import apply_fsdp_to_decoder

    t0 = time.time()
    model = build_model(cut, device="cuda", seq_len=args.seq_len, lora=(32, 64.0))
    cfg, lcfg, variant = model.rlk_config, model._rlk.lora, model.rlk_variant
    tensors = nonzero_adapter(cfg, lcfg, seed=11)
    set_lora(model, tensors)
    res["build_s"] = round(time.time() - t0, 2)
    res["variant"] = variant
    res["layers"] = cfg.num_layers
    res["lora_dtypes"] = sorted({str(p.dtype) for n, p in model.named_parameters() if ".lora_" in n})
    res["base_dtypes"] = sorted({str(p.dtype) for n, p in model.named_parameters() if ".lora_" not in n})
    adapter0 = {k: v.to(torch.bfloat16) for k, v in tensors.items()}
    res["adapter0_sha256"] = adapter_sha256(adapter0)

    mesh = init_device_mesh("cuda", (world,), mesh_dim_names=("dp_shard",))
    apply_fsdp_to_decoder(model, mesh, param_dtype=torch.bfloat16, reduce_dtype=torch.float32, pp_enabled=False)
    sharded = [n for n, p in model.named_parameters() if type(p).__name__ == "DTensor"]
    res["fsdp"] = {"world": world, "dtensor_params": len(sharded), "params": len(list(model.parameters())),
                   "fsdp_root": type(model).__name__, "lora_local_shape_example": None}
    for n, p in model.named_parameters():
        if ".lora_" in n:
            res["fsdp"]["lora_local_shape_example"] = [n, list(local(p).shape), list(p.shape), str(p.placements)]
            break
    checks["fsdp_all_params_sharded"] = len(sharded) == res["fsdp"]["params"]
    log(f"built {res['build_s']}s layers={cfg.num_layers} variant={variant} fsdp={res['fsdp']}")

    t0 = time.time()
    ref = MuseModel(MuseWeights.from_checkpoint(cut, variant, device="cuda"), backend="cuda", rope_length=args.seq_len)
    res["ref_load_s"] = round(time.time() - t0, 2)
    ref_lora0 = MuseLora.from_tensors({k: v.cuda() for k, v in adapter0.items()}, cfg, lcfg)
    contract = model.rlk_contract
    res["contract"] = contract

    # ---- score: common batch + rank-own batch
    common = packed(LENS, cfg.vocab, args.seed)
    brank = 0 if args.same_batch else rank
    own = packed(LENS, cfg.vocab, args.seed + 100 + brank)
    with torch.no_grad():
        lp_c = titan_logprob(model, *common)
        lp_o = titan_logprob(model, *own)
    g_c = gate(lp_c, ref_logprob(ref, LENS, common[0], common[2], common[3], ref_lora0), LENS)
    g_o = gate(lp_o, ref_logprob(ref, LENS, own[0], own[2], own[3], ref_lora0), LENS)
    shas = [None] * world
    dist.all_gather_object(shas, int32_sha(lp_c))
    res["score"] = {"common_vs_l1": g_c, "own_vs_l1": g_o, "common_int32_sha": shas[rank],
                    "common_equal_across_ranks": len(set(shas)) == 1}
    checks["score_common"] = g_c["status"] == "PASS"
    checks["score_own"] = g_o["status"] == "PASS"
    checks["score_common_equal_across_ranks"] = len(set(shas)) == 1
    log(f"score common {g_c['status']} {g_c['mismatches']}/{g_c['tokens']} own {g_o['status']} "
        f"{g_o['mismatches']}/{g_o['tokens']} ranks_equal={len(set(shas)) == 1}")

    # ---- backward x2 on the rank-own batch (FSDP2 reduce-scatter, fp32 reduce)
    bids, bpos, brows, btg = packed(BWD_LENS, cfg.vocab, args.seed + 1 + 17 * brank)
    adv = torch.randn(brows.numel(), generator=torch.Generator().manual_seed(5 + brank)).cuda()
    lparams = {n: p for n, p in model.named_parameters() if ".lora_" in n}

    def one_backward():
        model.zero_grad(set_to_none=True)
        lp = titan_logprob(model, bids, bpos, brows, btg)
        # torchtitan's apply_fsdp_to_decoder sets gradient_divide_factor 1.0 (SUM reduce-scatter); Miles scales
        # the loss by 1 / (dp_replicate * dp_shard * cp) instead ([MI] torchtitan_utils/trainer.py:346): same here
        (-(lp * adv).sum() * (1.0 / world)).backward()
        torch.cuda.synchronize()
        return lp.detach(), {n: local(p.grad).detach().clone() for n, p in lparams.items()}

    from rl_engine.ops.autograd.backward_runtime import reset_backward_runtime, snapshot_backward_runtime

    reset_backward_runtime()
    lp1, g1 = one_backward()
    bwd_rt = {k: (v["kernel_id"], v["execution_count"]) for k, v in snapshot_backward_runtime().items()}
    lp2, g2 = one_backward()
    local_identical = all(torch.equal(g1[k].view(torch.int32) if g1[k].dtype == torch.float32 else g1[k].view(torch.int16),
                                      g2[k].view(torch.int32) if g2[k].dtype == torch.float32 else g2[k].view(torch.int16))
                          for k in g1)
    lp_identical = torch.equal(lp1.float().view(torch.int32), lp2.float().view(torch.int32))
    gfull = {n: full(p.grad).detach() for n, p in lparams.items()}  # collective: same order on every rank
    gdig, gper = grads_digest(gfull)
    if args.dump_grads and rank == 0:
        torch.save({k: v.cpu() for k, v in gfull.items()} | {"__local1__": {k: v.cpu() for k, v in g1.items()}},
                   args.dump_grads)
    gd_all = [None] * world
    dist.all_gather_object(gd_all, gdig)
    nonzero = sum(int(bool(v.abs().sum() > 0)) for v in gfull.values())
    res["backward"] = {
        "two_backward_local_shards_byte_identical": local_identical,
        "two_backward_logprob_identical": lp_identical,
        "grad_dtypes": sorted({str(v.dtype) for v in gfull.values()}),
        "grad_tensors": len(gfull), "nonzero_grad_tensors": nonzero,
        "reduced_grad_sha256": gdig, "reduced_grad_equal_across_ranks": len(set(gd_all)) == 1,
        "per_param_grad_sha16": gper,
        "backward_runtime": bwd_rt,
        "gen1_fixed_leaf_backward_seen": any("fixed_leaf" in v[0] for v in bwd_rt.values()),
        "tokens": int(brows.numel()),
        "loss_scale": 1.0 / world,
    }
    checks["backward_byte_identical_x2"] = local_identical and lp_identical
    checks["backward_reduced_grad_equal_across_ranks"] = len(set(gd_all)) == 1
    checks["backward_nonzero_grads"] = nonzero == len(gfull) and len(gfull) > 0
    checks["backward_no_gen1_fixed_leaf"] = not res["backward"]["gen1_fixed_leaf_backward_seen"]
    log(f"backward identical={local_identical} lp_identical={lp_identical} grad_sha={gdig[:16]} "
        f"ranks_equal={len(set(gd_all)) == 1} nonzero={nonzero}/{len(gfull)}")

    # ---- one optimizer update on the sharded LoRA parameters
    before = trainer_adapter_sha256(model)
    opt = torch.optim.AdamW(list(lparams.values()), lr=1e-3)
    opt.step()
    after = trainer_adapter_sha256(model)  # same cache key family as before the step: must not be stale
    after_fresh = trainer_adapter_sha256(model, step="mgpu-post-step")  # a new key: computed from the bytes
    exported = {k: v.detach().to(torch.bfloat16) for k, v in lora_tensors(model).items()}
    exp_sha = adapter_sha256(exported)
    ex_all = [None] * world
    dist.all_gather_object(ex_all, exp_sha)
    ref_lora1 = MuseLora.from_tensors({k: v.cuda() for k, v in exported.items()}, cfg, lcfg)
    with torch.no_grad():
        lp_after = titan_logprob(model, *own)
    g_a = gate(lp_after, ref_logprob(ref, LENS, own[0], own[2], own[3], ref_lora1), LENS)
    res["step"] = {"adapter_before": before, "adapter_after": after, "export_sha256": exp_sha,
                   "adapter_after_fresh_key": after_fresh, "cached_digest_fresh": after == after_fresh,
                   "export_equals_trainer_digest": exp_sha == after, "digest_changed_by_step": before != after,
                   "before_equals_adapter0": before == res["adapter0_sha256"],
                   "export_equal_across_ranks": len(set(ex_all)) == 1, "after_step_vs_l1_exported": g_a}
    checks["step_export_equals_trainer_digest"] = exp_sha == after
    checks["step_digest_changed"] = before != after
    checks["step_cached_digest_fresh"] = after == after_fresh
    checks["step_before_equals_adapter0"] = before == res["adapter0_sha256"]
    checks["step_export_equal_across_ranks"] = len(set(ex_all)) == 1
    checks["step_after_vs_l1"] = g_a["status"] == "PASS"
    log(f"step export={exp_sha[:16]} changed={before != after} after-step {g_a['status']} "
        f"{g_a['mismatches']}/{g_a['tokens']}")

    torch.cuda.synchronize()
    res["memory"] = {"peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                     "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                     "note": "includes the L1 reference model on the same GPU"}
    res["checks"] = checks
    res["status"] = "PASS" if all(checks.values()) else "FAIL"

    all_res = [None] * world
    dist.all_gather_object(all_res, res)
    rc = 0 if all(r["status"] == "PASS" for r in all_res) else 1
    if rank == 0:
        report = {"cut": str(cut), "world": world, "tag": args.tag, "same_batch": args.same_batch, "lens": LENS, "bwd_lens": BWD_LENS,
                  "env": {k: v for k, v in os.environ.items() if k.startswith(("RL_KERNEL_", "CUBLAS"))},
                  "finished": time.strftime("%FT%TZ", time.gmtime()), "ranks": all_res}
        if args.compare:
            other = json.loads(Path(args.compare).read_text())
            cmp = {}
            for i, r in enumerate(all_res):  # a world-1 report: every rank against its single rank
                o = other["ranks"][min(i, len(other["ranks"]) - 1)]
                cmp[f"rank{r['rank']}"] = {
                    "reduced_grad_sha_equal": r["backward"]["reduced_grad_sha256"] == o["backward"]["reduced_grad_sha256"],
                    "export_sha_equal": r["step"]["export_sha256"] == o["step"]["export_sha256"],
                    "common_score_sha_equal": r["score"]["common_int32_sha"] == o["score"]["common_int32_sha"],
                }
            report["compare"] = {"other": args.compare, "other_world": other["world"], "per_rank": cmp,
                                 "status": "PASS" if all(all(v.values()) for v in cmp.values()) else "FAIL"}
            if report["compare"]["status"] != "PASS":
                rc = 1
        report["status"] = "PASS" if rc == 0 else "FAIL"
        path = out / f"{name}-dp{world}{('-' + args.tag) if args.tag else ''}-report.json"
        path.write_text(json.dumps(report, indent=1, default=str))
        log(f"REPORT {path} status={report['status']} per-rank={[r['status'] for r in all_res]} "
            f"compare={report.get('compare', {}).get('status')}")
        for r in all_res:
            bad = [k for k, v in r["checks"].items() if not v]
            log(f"rank{r['rank']} peak_alloc={r['memory']['peak_allocated_gib']:.2f} GiB failed={bad}")
    dist.barrier()
    dist.destroy_process_group()
    return rc


if __name__ == "__main__":
    sys.exit(main())
