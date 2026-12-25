# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""GPU ladder of the strict TorchTitan Muse package (plan W7 / M1c), no Miles trainer.

Ported in spirit from [I] origin/test-Inkling ae646522b ``scripts/inkling2_sglang_strict_check.py``
(one process loads the model once and runs every probe mode) and
``tests/integrations/orchestrators/miles/test_strict_v3_scoring.py`` (trainer scores =
``lm_head(rows, targets)``).

Rungs (``--rungs``, comma list, run in order on ONE loaded model):
  load      build through torchtitan (meta -> to_empty -> init -> adapter.from_hf), state-dict
            names 1:1 with the checkpoint, lm_head padding rows zero, crop == checkpoint bytes
  score     fixed packed sequences: TorchTitan forward + lm_head == L1 forward_train +
            MuseHead.selected_logprob, int32 view, position 0 of each sequence skipped
  lora      the same with Miles' LoRATransform adapters: B == 0 equals the base bits, then a
            nonzero rank-32 adapter equals L1 with ``MuseLora.from_tensors`` of the same tensors
  backward  two identical backward passes give byte-identical LoRA grads; FP64 oracle grads
            (rel Frobenius < 1e-2); one AdamW step changes the adapter and the next forward equals
            L1 at exactly the stepped tensors
  perf      strict forward / forward+backward time (CUDA events, median)

The L1 reference loads the cut once; reference logprobs are cached on disk keyed by
(cut, tokens, adapter, contract). Writes ``<out>/<cut>-report.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from rl_engine.integrations.common.logprob_gate import compare_logprobs  # noqa: E402
from rl_engine.integrations.engines.train.torchtitan.models.muse_glimmer import (  # noqa: E402
    state_dict_adapter as sda,
)
from rl_engine.integrations.engines.train.torchtitan.models.muse_glimmer.model import (  # noqa: E402
    lora_tensors,
    trainer_adapter_sha256,
)
from rl_engine.integrations.engines.train.torchtitan.models.muse_glimmer.standalone import (  # noqa: E402
    build_model,
)
from rl_engine.models.muse_glimmer.lora import (  # noqa: E402
    MuseLora,
    MuseLoraConfig,
    adapter_sha256,
    init_adapters,
)
from rl_engine.models.muse_glimmer.model import MuseModel, MuseWeights  # noqa: E402
from rl_engine.models.muse_glimmer.paged import MuseStepLayout  # noqa: E402

LENS = (1, 2, 17, 64, 511, 512, 513, 1000, 2047, 2048, 2049, 3000)
BWD_LENS = (2, 17, 64, 513, 1000)
OUT = Path.home() / "rlk-muse/out-miles/track-t"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())}] {msg}", flush=True)


def sha16(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else str(p).encode())
    return h.hexdigest()[:16]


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
    return model.lm_head(hidden.index_select(0, rows.cuda()), targets.cuda()), hidden


def ref_logprob(ref, lens, ids, rows, targets, lora, key, cache_dir):
    path = cache_dir / f"{key}.pt"
    if path.exists():
        return torch.load(path), True
    layout = MuseStepLayout.from_lens(list(lens), device="cuda")
    with torch.no_grad():
        h = ref.forward_train(ids.cuda(), layout, lora=lora)
        lp = ref.selected_logprob(h.index_select(0, rows.cuda()).contiguous(), targets.cuda())
    lp = lp.cpu()
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.save(lp, path)
    return lp, False


def gate(a, b) -> dict:
    return compare_logprobs(a.float().cpu(), b.float().cpu()).as_dict()


def cuda_time(fn, iters=3):
    times = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    return statistics.median(times), times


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


def oracle_grads(cut, text, sem, params, lcfg, lens, ids, rows, targets, adv, dtype=torch.float64):
    """LoRA grads of the independent eager oracle (effective W + scale * B @ A): FP64 is the
    accuracy reference; ``dtype=bfloat16`` is a naive BF16 eager baseline of the same math."""
    from safetensors import safe_open

    import tests.models.muse_glimmer.l1_oracle as oracle_mod
    from tests.models.muse_glimmer.l1_oracle import MuseOracle

    saved_dtype = oracle_mod.F64
    oracle_mod.F64 = dtype
    try:
        return _oracle_grads(MuseOracle, safe_open, cut, text, sem, params, lcfg, lens, ids, rows,
                             targets, adv, dtype)
    finally:
        oracle_mod.F64 = saved_dtype


def _oracle_grads(MuseOracle, safe_open, cut, text, sem, params, lcfg, lens, ids, rows, targets,
                  adv, dtype):
    index = json.loads((Path(cut) / "model.safetensors.index.json").read_text())["weight_map"]
    handles = {}

    def raw(name):
        shard = index[name]
        if shard not in handles:
            handles[shard] = safe_open(str(Path(cut) / shard), framework="pt", device="cpu")
        return handles[shard].get_tensor(name)

    leaves = {k: v.detach().to(dtype).cuda().requires_grad_(True) for k, v in params.items()}
    scale = lcfg.scale

    def get(name):
        w = raw(name)
        module = name.removesuffix(".weight")
        a = leaves.get(f"{module}.lora_A.weight")
        if a is None:
            return w
        b = leaves[f"{module}.lora_B.weight"]
        return w.cuda().to(dtype) + scale * (b @ a)

    oracle = MuseOracle(get, text, sem, device="cuda")
    h = oracle.hidden(ids.cuda(), list(lens))
    lp = oracle.selected_logprob(h.index_select(0, rows.cuda()), targets.cuda())
    loss = -(lp * adv.cuda().to(dtype)).sum()
    loss.backward()
    return {k: v.grad.detach() for k, v in leaves.items()}, lp.detach()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cut", required=True)
    ap.add_argument("--rungs", default="load,score,lora,backward,perf")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args(argv)
    cut = Path(args.cut)
    name = cut.name
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rungs = args.rungs.split(",")
    report = {"cut": str(cut), "rungs": {}, "env": {k: v for k, v in os.environ.items()
                                                    if k.startswith(("RL_KERNEL_", "CUBLAS"))}}
    report["started"] = time.strftime("%FT%TZ", time.gmtime())
    want_lora = any(r in rungs for r in ("lora", "backward", "perf"))

    t0 = time.time()
    model = build_model(cut, device="cuda", seq_len=args.seq_len, lora=(32, 64.0) if want_lora else None)
    build_s = time.time() - t0
    cfg = model.rlk_config
    log(f"titan model built+loaded in {build_s:.1f}s layers={cfg.num_layers} variant={model.rlk_variant}")
    variant = model.rlk_variant
    t0 = time.time()
    ref = MuseModel(MuseWeights.from_checkpoint(cut, variant, device="cuda"), backend="cuda",
                    rope_length=args.seq_len)
    log(f"L1 reference loaded in {time.time() - t0:.1f}s")
    cache = out / "refcache"

    if "load" in rungs:
        state = model.state_dict()
        base = {k: v for k, v in state.items() if ".lora_" not in k}
        adapter = type(model).state_dict_adapter_cls(model.config, str(cut))
        hf = adapter.to_hf(base)
        index = json.loads((cut / "model.safetensors.index.json").read_text())["weight_map"]
        text_keys = {k for k in index if k.startswith("model.language_model.") or k == "lm_head.weight"}
        text_keys = {k for k in text_keys if ".visual" not in k}
        lm = model.lm_head.weight
        pad_zero = bool((lm[cfg.vocab:] == 0).all()) if lm.shape[0] > cfg.vocab else True
        crop_eq = torch.equal(hf["lm_head.weight"].view(torch.int16).cpu(),
                              ref.weights.lm_head.view(torch.int16).cpu())
        same_bytes = all(
            torch.equal(hf[k].view(torch.int16), getattr_hf(ref, k).view(torch.int16))
            for k in hf
        )
        dtypes = sorted({str(v.dtype) for k, v in state.items() if ".lora_" not in k})
        lora_dtypes = sorted({str(v.dtype) for k, v in state.items() if ".lora_" in k})
        r = {
            "build_s": round(build_s, 2),
            "params": len(state),
            "base_dtypes": dtypes,
            "lora_dtypes": lora_dtypes,
            "names_equal_checkpoint": set(hf) == text_keys,
            "missing": sorted(text_keys - set(hf))[:5],
            "extra": sorted(set(hf) - text_keys)[:5],
            "lm_head_rows": int(lm.shape[0]),
            "vocab": cfg.vocab,
            "pad_rows_zero": pad_zero,
            "crop_equals_checkpoint": crop_eq,
            "all_tensors_equal_l1_load": same_bytes,
            "trainable": sorted({k.split(".")[-2] for k, v in model.named_parameters() if v.requires_grad}),
            "contract": None,
        }
        r["status"] = "PASS" if (r["names_equal_checkpoint"] and pad_zero and crop_eq and same_bytes
                                 and dtypes == ["torch.bfloat16"]) else "FAIL"
        report["rungs"]["load"] = r
        log(f"load: {json.dumps(r)}")

    ids, pos, rows, targets = packed(LENS, cfg.vocab, args.seed)
    tok_key = sha16(ids.numpy().tobytes(), str(LENS))

    def score(label, lora_ref, adapter_tag):
        with torch.no_grad():
            lp, _ = titan_logprob(model, ids, pos, rows, targets)
        contract = model.rlk_contract
        key = f"{name}-{tok_key}-{adapter_tag}-{sha16(contract)}"
        rlp, hit = ref_logprob(ref, LENS, ids, rows, targets, lora_ref, key, cache)
        g = gate(lp, rlp)
        g.update(compared=int(rows.numel()), expected=sum(n - 1 for n in LENS), cache_hit=hit,
                 contract=contract, label=label)
        log(f"{label}: {json.dumps(g)}")
        return g, lp

    if "score" in rungs:
        ref_b0 = None
        if model._rlk.lora is not None:
            b0 = {k: torch.zeros_like(v) if k.endswith("lora_B.weight") else v
                  for k, v in init_adapters(cfg, model._rlk.lora, seed=0).items()}
            set_lora(model, b0)
            b0_16 = {k: v.to(torch.bfloat16) for k, v in b0.items()}
            ref_b0 = MuseLora.from_tensors({k: v.cuda() for k, v in b0_16.items()}, cfg,
                                           model._rlk.lora)
            g, lp_b0 = score("score-B0(trainer==L1 same adapters)", ref_b0,
                             "b0-" + adapter_sha256(b0_16)[:16])
            # info: B == 0 against the adapter-free L1 base (bitwise only where the base dense
            # GEMM and the LoRA host share one contract: gen 1, or gen-2 seg8 + lora)
            key = f"{name}-{tok_key}-base-{sha16(model.rlk_contract)}"
            base_lp, _ = ref_logprob(ref, LENS, ids, rows, targets, None, key, cache)
            g["b0_vs_adapter_free_base"] = gate(lp_b0, base_lp)
        else:
            g, _ = score("score-base", None, "base")
        report["rungs"]["score"] = g
        if "load" in report["rungs"]:
            report["rungs"]["load"]["contract"] = model.rlk_contract
        pyt = Path.home() / "rlk-muse/out-miles/track-s"
        report["rungs"]["score"]["track_s_reference"] = (
            "absent" if not pyt.exists() else sorted(p.name for p in pyt.glob("**/*.pt"))[:5]
        )

    lcfg = model._rlk.lora
    if "lora" in rungs:
        tensors = nonzero_adapter(cfg, lcfg, seed=7)
        set_lora(model, tensors)
        bf16 = {k: v.to(torch.bfloat16) for k, v in tensors.items()}
        digest = adapter_sha256(bf16)
        ref_lora = MuseLora.from_tensors({k: v.cuda() for k, v in bf16.items()}, cfg, lcfg)
        g, _ = score("score-lora", ref_lora, digest[:16])
        g["adapter_sha256"] = digest
        g["trainer_adapter_sha256"] = trainer_adapter_sha256(model)
        g["digest_equal"] = g["adapter_sha256"] == g["trainer_adapter_sha256"]
        report["rungs"]["lora"] = g

    if "backward" in rungs:
        r = {}
        tensors = nonzero_adapter(cfg, lcfg, seed=11)
        set_lora(model, tensors)
        bids, bpos, brows, btg = packed(BWD_LENS, cfg.vocab, args.seed + 1)
        adv = torch.randn(brows.numel(), generator=torch.Generator().manual_seed(5))
        params = {k: v for k, v in lora_tensors(model).items()}

        def one_backward():
            model.zero_grad(set_to_none=True)
            lp, _ = titan_logprob(model, bids, bpos, brows, btg)
            loss = -(lp * adv.cuda()).sum()
            loss.backward()
            torch.cuda.synchronize()
            return lp.detach(), {k: p.grad.detach().clone() for k, p in params.items()}

        from rl_engine.ops.autograd.backward_runtime import (
            reset_backward_runtime,
            snapshot_backward_runtime,
        )

        reset_backward_runtime()
        lp1, g1 = one_backward()
        r["backward_runtime"] = {k: (v["kernel_id"], v["execution_count"])
                                 for k, v in snapshot_backward_runtime().items()}
        r["gen1_fixed_leaf_backward_seen"] = any(
            "fixed_leaf" in v[0] for v in r["backward_runtime"].values()
        )
        lp2, g2 = one_backward()
        identical = all(torch.equal(g1[k].view(torch.int32), g2[k].view(torch.int32)) for k in g1)
        r["two_backward_byte_identical"] = identical
        r["grad_dtypes"] = sorted({str(v.dtype) for v in g1.values()})
        r["nonzero_grad_tensors"] = sum(int(bool(v.abs().sum() > 0)) for v in g1.values())
        r["grad_tensors"] = len(g1)
        manifest = cfg.variant
        from rl_engine.models.muse_glimmer.workload import load_manifest

        sem = load_manifest(variant=manifest).raw["frozen_semantics"]
        text = json.loads((cut / "config.json").read_text())["text_config"]
        try:
            og, olp = oracle_grads(cut, text, sem, params, lcfg, BWD_LENS, bids, brows, btg, adv)
            rels = {}
            for k in g1:
                a, b = g1[k].double(), og[k]
                rels[k] = float((a - b).norm() / b.norm().clamp_min(1e-300))
            worst = max(rels, key=rels.get)
            r["fp64_rel_frobenius_max"] = rels[worst]
            r["fp64_rel_frobenius_worst"] = worst
            r["fp64_rel_frobenius_median"] = statistics.median(rels.values())
            r["fp64_logprob_rel"] = float((lp1.double() - olp).norm() / olp.norm())
            # baseline: the same grads from naive BF16 eager math, against the same FP64 grads
            bg, blp = oracle_grads(cut, text, sem, params, lcfg, BWD_LENS, bids, brows, btg, adv,
                                   dtype=torch.bfloat16)
            brels = {k: float((bg[k].double() - og[k]).norm() / og[k].norm().clamp_min(1e-300))
                     for k in g1}
            r["bf16_eager_rel_frobenius_max"] = max(brels.values())
            r["bf16_eager_rel_frobenius_median"] = statistics.median(brels.values())
            r["bf16_eager_logprob_rel"] = float((blp.double() - olp).norm() / olp.norm())
            r["strict_over_bf16_eager_worst"] = rels[worst] / max(brels[worst], 1e-300)
            # GRPO-shaped loss: one advantage per sequence (info; the status uses per-token)
            starts = torch.tensor([0, *itertools.accumulate(BWD_LENS)][:-1])
            seq_of_row = torch.searchsorted(starts, brows.cpu(), right=True) - 1
            adv_seq = torch.randn(len(BWD_LENS), generator=torch.Generator().manual_seed(6))[seq_of_row]
            adv_tok = adv
            adv = adv_seq
            _, gs = one_backward()
            ogs, _ = oracle_grads(cut, text, sem, params, lcfg, BWD_LENS, bids, brows, btg, adv_seq)
            adv = adv_tok
            srels = {k: float((gs[k].double() - ogs[k]).norm() / ogs[k].norm().clamp_min(1e-300))
                     for k in gs}
            r["seq_adv_fp64_rel_frobenius_max"] = max(srels.values())
            r["seq_adv_fp64_rel_frobenius_median"] = statistics.median(srels.values())
        except Exception as exc:  # noqa: BLE001 - reported, and the rung FAILs
            r["fp64_error"] = f"{type(exc).__name__}: {exc}"
        # one optimizer step, then the next forward must use exactly the stepped weights
        before = trainer_adapter_sha256(model)
        opt = torch.optim.AdamW(list(params.values()), lr=1e-3)
        opt.step()
        after = trainer_adapter_sha256(model)
        r["digest_changed_by_step"] = before != after
        stepped = {k: v.detach().to(torch.bfloat16) for k, v in lora_tensors(model).items()}
        r["stepped_digest_equal_export"] = adapter_sha256(stepped) == after
        ref_lora = MuseLora.from_tensors({k: v.cuda() for k, v in stepped.items()}, cfg, lcfg)
        g, _ = score("score-after-step", ref_lora, after[:16])
        r["after_step_gate"] = g
        r["status"] = "PASS" if (
            identical
            and r.get("fp64_rel_frobenius_max", 1.0) < 1e-2
            and r["digest_changed_by_step"]
            and g["status"] == "PASS"
        ) else "FAIL"
        r["backward_kernels"] = backward_kernel_note()
        report["rungs"]["backward"] = r
        log(f"backward: {json.dumps(r)}")

    if "perf" in rungs:
        r = {}
        tokens = int(ids.numel())

        def fwd():
            with torch.no_grad():
                titan_logprob(model, ids, pos, rows, targets)

        adv = torch.randn(rows.numel(), generator=torch.Generator().manual_seed(9)).cuda()

        def step():
            model.zero_grad(set_to_none=True)
            lp, _ = titan_logprob(model, ids, pos, rows, targets)
            (-(lp * adv).sum()).backward()

        fwd()
        step()
        torch.cuda.synchronize()
        fm, fl = cuda_time(fwd)
        sm, sl = cuda_time(step)
        r.update(tokens=tokens, strict_fwd_ms=fm, strict_fwd_bwd_ms=sm, fwd_tok_s=tokens / fm * 1e3,
                 step_tok_s=tokens / sm * 1e3, fwd_all=fl, step_all=sl,
                 peak_mem_gb=torch.cuda.max_memory_allocated() / 2**30)
        try:
            del ref  # free the L1 copy before the native model
            torch.cuda.empty_cache()
            nat = native_perf(cfg, LENS, ids, pos, rows, targets)
            r.update(nat)
            r["fwd_strict_over_native_time"] = fm / nat["native_fwd_ms"]
            r["step_strict_over_native_time"] = sm / nat["native_fwd_bwd_ms"]
        except Exception as exc:  # noqa: BLE001 - reported verbatim
            import traceback

            r["native_error"] = f"{type(exc).__name__}: {exc}"
            r["native_traceback"] = traceback.format_exc()[-2000:]
        report["rungs"]["perf"] = r
        log(f"perf: {json.dumps({k: v for k, v in r.items() if k != 'native_traceback'})}")

    if "fsdp" in rungs:
        # FSDP2 at world 1, wrapped like torchtitan's apply_fsdp_to_decoder (per block,
        # [norm, lm_head], tok_embeddings, root; bf16 params, fp32 reduce): the DTensor /
        # unshard paths of the strict forward give the same bits as the plain module
        r = {}
        try:
            import torch.distributed as dist
            from torch.distributed.device_mesh import init_device_mesh
            from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

            if not dist.is_initialized():
                os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
                os.environ.setdefault("MASTER_PORT", str(29500 + os.getpid() % 1000))
                dist.init_process_group("nccl", rank=0, world_size=1)
            mesh = init_device_mesh("cuda", (1,), mesh_dim_names=("dp_shard",))
            mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
            with torch.no_grad():
                before, _ = titan_logprob(model, ids, pos, rows, targets)
            fully_shard(model.tok_embeddings, mesh=mesh, mp_policy=mp)
            fully_shard([model.norm, model.lm_head], mesh=mesh, mp_policy=mp)
            for block in model.layers.values():
                fully_shard(block, mesh=mesh, mp_policy=mp)
            fully_shard(model, mesh=mesh, mp_policy=mp)
            with torch.no_grad():
                after, _ = titan_logprob(model, ids, pos, rows, targets)
            r["fsdp_vs_plain"] = gate(after, before)
            model.zero_grad(set_to_none=True)
            lp, _ = titan_logprob(model, bids if "bids" in dir() else ids, bpos if "bpos" in dir() else pos,
                                  brows if "brows" in dir() else rows, btg if "btg" in dir() else targets)
            lp.sum().backward()
            grads = [p.grad for n, p in model.named_parameters() if ".lora_" in n]
            r["lora_grads_present"] = sum(g is not None for g in grads)
            r["lora_params"] = len(grads)
            r["status"] = "PASS" if (r["fsdp_vs_plain"]["status"] == "PASS"
                                     and r["lora_grads_present"] == len(grads)) else "FAIL"
        except Exception as exc:  # noqa: BLE001 - reported verbatim
            import traceback

            r["status"] = "FAIL"
            r["error"] = f"{type(exc).__name__}: {exc}"
            r["traceback"] = traceback.format_exc()[-3000:]
        report["rungs"]["fsdp"] = r
        log(f"fsdp: {json.dumps({k: v for k, v in r.items() if k != 'traceback'})}")

    report["finished"] = time.strftime("%FT%TZ", time.gmtime())
    path = out / f"{name}-report.json"
    path.write_text(json.dumps(report, indent=1, default=str))
    statuses = {k: v.get("status") for k, v in report["rungs"].items()}
    log(f"REPORT {path} statuses={statuses}")
    return 0 if all(s in ("PASS", None) for s in statuses.values()) else 1


def native_perf(cfg, lens, ids, pos, rows, targets, rank=32, alpha=64.0) -> dict:
    """Native torchtitan 45e33cd4 ``muse_glimmer`` (fused wqkv/w13, flex attention as Miles
    selects it, ``miles/backends/torchtitan_utils/config.py:57``) at the
    cut's shape, random BF16 base, torchtitan LoRATransform rank 32 on every linear except the
    head/embedding; logprob = FP32 log_softmax of its own soft-capped lm_head, in row chunks."""
    from torchtitan.config.transform import LoRATransform
    from torchtitan.config.transform.apply import transform_model_config_
    from torchtitan.models.common.linear import Linear
    from torchtitan.models.muse_glimmer import flavors

    tc = flavors._muse_glimmer_config(
        dim=cfg.hidden, n_layers=cfg.num_layers, n_heads=cfg.q_heads, n_kv_heads=cfg.kv_heads,
        head_dim=cfg.head_dim, vocab_size=cfg.vocab, max_context_length=8192,
        window_pattern=[2048, 2048, 2048, 0], output_multiplier=cfg.output_multiplier,
        attn_backend="flex", enable_sp=False,
    )
    targets_fqn = sorted(
        fqn for fqn, _, _, _ in tc.traverse(Linear.Config)
        if fqn.startswith("layers.") and "gate" not in fqn.rsplit(".", 1)[-1]
    )
    tc = transform_model_config_(tc, [LoRATransform(rank=rank, alpha=alpha, target_modules=targets_fqn)])
    saved = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            model = tc.build()
    finally:
        torch.set_default_dtype(saved)
    model.to_empty(device="cuda")
    with torch.no_grad():
        model.init_weights(buffer_device=torch.device("cuda"))
    for n, p in model.named_parameters():
        p.requires_grad_(".lora_" in n)
    model._skip_lm_head = True
    # Miles' call shape (miles/backends/torchtitan_utils/trainer.py:172-195): flat tokens and
    # positions, metadata from preprocess_inputs' _get_attention_metadata
    tok, posc = ids.cuda(), pos.cuda()
    meta = model._get_attention_metadata(positions=posc)
    rows_c, tg_c = rows.cuda(), targets.cuda()
    adv = torch.randn(rows.numel(), generator=torch.Generator().manual_seed(9)).cuda()

    def logprob():
        h = model(tok, positions=posc, attention_metadata=meta)
        h = (h[0] if h.dim() == 3 else h).index_select(0, rows_c)
        out = []
        for lo in range(0, h.shape[0], 2048):
            z = model.lm_head(h[lo: lo + 2048]).float()
            out.append(torch.log_softmax(z, -1).gather(1, tg_c[lo: lo + 2048, None])[:, 0])
        return torch.cat(out)

    def fwd():
        with torch.no_grad():
            logprob()

    def step():
        model.zero_grad(set_to_none=True)
        (-(logprob() * adv).sum()).backward()

    fwd()
    step()
    torch.cuda.synchronize()
    fm, fl = cuda_time(fwd)
    sm, sl = cuda_time(step)
    n = int(ids.numel())
    return dict(native_fwd_ms=fm, native_fwd_bwd_ms=sm, native_fwd_tok_s=n / fm * 1e3,
                native_step_tok_s=n / sm * 1e3, native_fwd_all=fl, native_step_all=sl,
                lora_targets=len(targets_fqn))


def getattr_hf(ref, name):
    w = ref.weights
    if name == "lm_head.weight":
        return w.lm_head
    if name.endswith("embed_tokens.weight"):
        return w.embed_tokens
    if name == "model.language_model.norm.weight":
        return w.norm
    from rl_engine.models.muse_glimmer.model import _LAYER_NAMES

    rest = name.removeprefix("model.language_model.layers.")
    i, suffix = rest.split(".", 1)
    attr = {v: k for k, v in _LAYER_NAMES.items()}[suffix]
    return getattr(w.layers[int(i)], attr)


def backward_kernel_note() -> dict:
    from rl_engine.backends.cuda.gemm import det_gemm as cg

    return {
        "base_dX": "fixed_leaf_linear backward (_DetLinearFn fixed_leaf_tree=True: _C.det_gemm_fwd)"
        if not os.environ.get("RL_KERNEL_MUSE_GEN2") == "1" else "gen2 (see L1 readback)",
        "cublaslt_ready": bool(getattr(cg, "_cublaslt_contract_ready", lambda: None)()),
    }


if __name__ == "__main__":
    sys.exit(main())
