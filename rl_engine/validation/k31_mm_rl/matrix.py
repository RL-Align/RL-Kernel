# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Consistency matrix of the item-60 multimodal RL chain (#230 taxonomy).

``Env`` loads the real tensors once; ``Matrix`` evaluates the rows of
``rl_engine.contracts.diagnostics.k31_mm_rl`` and returns JSON-able dicts. Every comparison goes
through :func:`rl_engine.validation.k31_mm_rl.drift.compare_artifacts`, so a row that drifts reports
the first divergent (stage, layer, op, token, element) with stage in vision / merge / chain / logp.
"""

from __future__ import annotations

import copy
import hashlib
import time
from typing import Callable, Dict, Optional

import torch
from torch import Tensor

from rl_engine.contracts.operators.k31_moonvit import StrictConfig
from rl_engine.ops.loss.k31_mm_rl_loss import IGNORE_INDEX
from rl_engine.validation.k31_chain import weights as W
from rl_engine.validation.k31_chain.chain import HFOps, StrictOps, _blas
from rl_engine.validation.k31_chain.config import DIMS
from rl_engine.validation.k31_mm_rl import data as D
from rl_engine.validation.k31_mm_rl.chain import MMChain
from rl_engine.validation.k31_mm_rl.drift import Artifacts, compare_artifacts
from rl_engine.validation.k31_mm_rl.lora import AdapterSet, GradStore, adapter_checksum
from rl_engine.validation.k31_mm_rl.rl import MMRL, REWARD_RULE, Layout, RolloutRun, img_first_ids
from rl_engine.validation.k31_mm_rl.vision import VisionStack, unpinned_sdpa


def _digest(reduced: dict) -> str:
    h = hashlib.sha256()
    for n in sorted(reduced):
        for t in reduced[n]:
            h.update(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def _tbytes(t: Tensor) -> bytes:
    return t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()


class Fix:
    """A set of sequences plus everything derived from their rollout."""

    def __init__(self, name: str, seqs, n_gen: int, group: int):
        self.name, self.seqs, self.n_gen, self.group = name, seqs, n_gen, group
        self.run: Optional[RolloutRun] = None
        self.lay: Optional[Layout] = None
        self.image_names: Dict[int, str] = {}
        first = img_first_ids(seqs)
        for r, s in enumerate(seqs):
            for k, nm in enumerate(s.prompt.image_names):
                self.image_names[first[r] + k] = nm

    def fresh_seqs(self):
        out = copy.copy(self.seqs)
        return [D.Seq(s.index, s.prompt, s.group, list(s.gen)) for s in out]


class Env:
    def __init__(self, with_vision: bool = True, log: Callable[[str], None] = lambda s: None):
        self.log = log
        t0 = time.time()
        self.w = W.ChainWeights(layers=4)
        self.embed = D.MMEmbedder(self.w)
        self.vision = VisionStack() if with_vision else None
        self.rl = MMRL(self.w, self.embed, self.vision, D.SamplingContext())
        self.image_cache: dict = {}
        self.load_seconds = time.time() - t0

    def fixture(self, name, specs, group, n_gen, seed=11) -> Fix:
        prompts = [
            D.build_prompt(s, self.w.embed_window, seed + i, image_cache=self.image_cache)
            for i, s in enumerate(specs)
        ]
        return Fix(name, D.make_seqs(prompts, group), n_gen, group)


class Matrix:
    def __init__(self, env: Env, chunk: int = 200, log: Callable[[str], None] = lambda s: None):
        self.env, self.rl, self.chunk, self.log = env, env.rl, chunk, log
        self.embed = env.embed
        self.rows: Dict[str, dict] = {}
        self._snap = None
        self._child: dict = {}
        self.fix_v1: Optional[Fix] = None

    # ------------------------------------------------------------------------ artifacts
    def _ctx(self, fix: Fix):
        self.rl.ctx = D.SamplingContext(gen_tokens=fix.n_gen)

    def rollout(self, fix: Fix, **kw) -> RolloutRun:
        self._ctx(fix)
        run = self.rl.rollout(fix.seqs, chunk=self.chunk, with_records=True, **kw)
        return run

    def base(self, fix: Fix) -> None:
        """Rollout under the current adapters; layout carries the rollout logp as ``old_logp``."""
        if fix.run is None:
            fix.run = self.rollout(fix)
            fix.lay = self.rl.layout(fix.seqs, fix.n_gen, fix.run.out.logp)
            self.log(f"{fix.name}: rollout {fix.run.out.seconds:.1f}s")

    def art_rollout(self, fix: Fix, run: Optional[RolloutRun] = None) -> Artifacts:
        run = run or fix.run
        lay, seqs, dev = fix.lay, fix.seqs, self.rl.dev
        total, H = lay.fx.total, DIMS.hidden
        emb = torch.zeros(total, H, dtype=torch.bfloat16, device=dev)
        pos = torch.full((total,), -1, dtype=torch.int32, device=dev)
        lab = torch.full((total,), IGNORE_INDEX, dtype=torch.int64, device=dev)
        filled = torch.zeros(total, dtype=torch.bool, device=dev)
        canon = torch.zeros(total, dtype=torch.float32, device=dev)
        first = img_first_ids(seqs)
        for r, s in enumerate(seqs):
            a, b = lay.fx.cu[r], lay.fx.cu[r + 1]
            if r not in run.embs:
                continue
            gen = torch.tensor(s.gen[:-1], dtype=torch.int64, device=dev)
            emb[a:b] = torch.cat([run.embs[r], self.embed(gen)]) if gen.numel() else run.embs[r]
            lp = s.prompt.expanded_len
            unexp = torch.full((s.ids.numel() - 1,), IGNORE_INDEX, dtype=torch.int64)
            sp = s.prompt.ids.numel()
            unexp[sp - 1 :] = s.ids[sp:]
            fl = [run.feats[first[r] + k] for k in range(len(s.prompt.images))]
            _, labels_r, pos_r = self.rl.rollout_full_merge(s, fl, unexp)
            lab[a:b], pos[a:b], filled[a:b] = labels_r, pos_r, True
            canon[a + lp - 1 : a + lp - 1 + fix.n_gen] = run.out.logp[r]
        return Artifacts(
            run.out.store,
            canon,
            lay.gen_rows & filled,
            emb,
            filled,
            pos,
            lab,
            run.feats,
            run.records,
        )

    def art_trainer(
        self, fix: Fix, groups, conf=StrictConfig(), *, copy_feats=None, swap=None,
        mask=None, targets=None, labels=None, ctx=None,
    ) -> Artifacts:  # fmt: skip
        recs: dict = {}
        with ctx if ctx is not None else _null():
            out = self.rl.recompute(
                fix.seqs, fix.lay, groups, conf=conf, copy_feats=copy_feats, swap=swap,
                records=recs, mask=mask, targets=targets,
            )  # fmt: skip
        lab = (fix.lay.labels if labels is None else labels).to(torch.int64)
        m = fix.lay.gen_rows if mask is None else mask
        return Artifacts(
            out["store"], out["logp"], m, out["emb"], out["filled"], out["pos"], lab,
            out["feats"], recs,
        )  # fmt: skip

    def cmp(self, a: Artifacts, b: Artifacts, fix: Fix) -> dict:
        return compare_artifacts(a, b, fix.lay.fx.cu, fix.image_names)

    # ------------------------------------------------------------------------ WS1 rows
    def A0(self, fix: Fix, tag: str = "A0") -> dict:
        self.base(fix)
        n = len(fix.seqs)
        rep = self.cmp(self.art_rollout(fix), self.art_trainer(fix, [list(range(n))]), fix)
        rep["fixture"] = fix.name
        rep["tokens_equal_note"] = "trainer consumes the rollout's sampled tokens"
        self.rows[tag] = rep
        return rep

    def C0(self, fix: Fix) -> dict:
        """Batch composition: images packed with other neighbours; other chunking."""
        self.base(fix)
        n = len(fix.seqs)
        base_t = self.art_trainer(fix, [list(range(n))])
        out = {}
        for name, groups in (
            ("trainer_each_alone", [[r] for r in range(n)]),
            ("trainer_two_packs", [list(range(0, n, 2)), list(range(1, n, 2))]),
        ):
            a = self.art_trainer(fix, groups)
            out[name] = self.cmp(a, base_t, fix)
        sub = list(range(min(2, n)))
        run = self.rl.rollout(fix.seqs, chunk=self.chunk, requests=sub, with_records=True)
        a = self.art_rollout(fix, run)
        base_r = self.art_rollout(fix)
        out["rollout_subset"] = self.cmp(a, base_r, fix)
        run2 = self.rl.rollout(fix.seqs, chunk=317)
        out["rollout_other_chunk"] = self.cmp(self.art_rollout(fix, run2), base_r, fix)
        for r in range(n):  # restore tokens overwritten by the (identical) re-runs
            fix.seqs[r].gen = list(fix.run.out.tokens[r])
        row = {"cases": {k: _slim(v) for k, v in out.items()},
               "bitwise_zero": all(v["bitwise_zero"] for v in out.values())}  # fmt: skip
        self.rows["C0"] = row
        return row

    def C1(self, fix: Fix) -> dict:
        """Request / image reorder: pack order, slots and pages."""
        self.base(fix)
        n = len(fix.seqs)
        base_t = self.art_trainer(fix, [list(range(n))])
        rev = list(reversed(range(n)))
        out = {"trainer_reversed": self.cmp(self.art_trainer(fix, [rev]), base_t, fix)}
        run = self.rl.rollout(fix.seqs, chunk=self.chunk, requests=rev, seed=11, with_records=True)
        a = self.art_rollout(fix, run)
        out["rollout_reversed_new_pages_slots"] = self.cmp(a, self.art_rollout(fix), fix)
        out["tokens_identical_under_reorder"] = {
            "bitwise_zero": all(fix.seqs[r].gen == fix.run.out.tokens[r] for r in range(n))
        }
        row = {"cases": {k: _slim(v) for k, v in out.items()},
               "bitwise_zero": all(v["bitwise_zero"] for v in out.values())}  # fmt: skip
        self.rows["C1"] = row
        return row

    def C2(self, fix: Fix) -> dict:
        self.base(fix)
        n = len(fix.seqs)
        base_t = self.art_trainer(fix, [list(range(n))])
        out = {"trainer_rerun": self.cmp(self.art_trainer(fix, [list(range(n))]), base_t, fix)}
        run = self.rl.rollout(fix.seqs, chunk=self.chunk, with_records=True)
        out["rollout_rerun"] = self.cmp(self.art_rollout(fix, run), self.art_rollout(fix), fix)
        row = {"cases": {k: _slim(v) for k, v in out.items()},
               "bitwise_zero": all(v["bitwise_zero"] for v in out.values())}  # fmt: skip
        self.rows["C2"] = row
        return row

    # ------------------------------------------------------------------------ ablations
    def ablation(self, key: str, fix: Fix) -> dict:
        self.base(fix)
        n = len(fix.seqs)
        every = [list(range(n))]
        roll = self.art_rollout(fix)
        info: dict = {}
        if key == "M1":  # default cuBLAS in the trainer ViT (child process, strict env unset)
            child = self._cublas_child_feats(fix)
            per_mode = {}
            rep = None
            for mode in ("packed", "alone"):
                r_m = self.cmp(roll, self.art_trainer(fix, every, copy_feats=child[mode]), fix)
                per_mode[mode] = _slim(r_m)
                if rep is None or (rep["bitwise_zero"] and not r_m["bitwise_zero"]):
                    rep = r_m
            info["per_pack_mode"] = per_mode
            info["method"] = (
                "trainer ViT features from a CHILD process without CUBLAS_WORKSPACE_CONFIG / "
                "CUBLASLT_WORKSPACE_SIZE (default cuBLAS, split-K allowed): one packed pass over "
                "all images, and every image alone"
            )
            info["same_process_default_cublas_bitwise_equal"] = self._same_process_cublas(fix, roll)
        elif key == "M2":  # unpinned attention backend in the trainer ViT
            with unpinned_sdpa():
                dflt = self.cmp(roll, self.art_trainer(fix, every), fix)
            info["dispatcher_default_bitwise_zero"] = dflt["bitwise_zero"]
            tr = None
            for be in ("efficient", "math"):
                with unpinned_sdpa(be):
                    tr = self.art_trainer(fix, every)
                rep = self.cmp(roll, tr, fix)
                info["forced_backend"] = be
                if not rep["bitwise_zero"]:
                    break
            tr2 = self.art_trainer(fix, every, conf=StrictConfig(attention="deterministic"))
            info["deterministic_core_backend"] = _slim(self.cmp(roll, tr2, fix))
        elif key == "M3":  # copied rollout features hide the (real) cuBLAS-default ViT drift
            child = self._cublas_child_feats(fix)
            honest = None
            for mode in ("packed", "alone"):
                honest = self.art_trainer(fix, every, copy_feats=child[mode])
                if not self.cmp(roll, honest, fix)["bitwise_zero"]:
                    break
            copied = self.art_trainer(fix, every, copy_feats=fix.run.feats)
            rep = self.cmp(roll, copied, fix)
            indep = self.cmp(roll, honest, fix)
            info["independent_reencode_same_ablation"] = _slim(indep)
            info["copy_hides_drift"] = bool(rep["bitwise_zero"] and not indep["bitwise_zero"])
        elif key == "M4":  # image order swapped during the merge
            ids = sorted(fix.image_names)
            by = {}
            for k in ids:
                by.setdefault(fix.image_names[k], []).append(k)
            pair = (by["sq448"][-1], by["sq448b"][0])
            tr = self.art_trainer(fix, every, swap=pair)
            rep = self.cmp(roll, tr, fix)
            info["swapped_image_ids"] = list(pair)
        elif key == "M5":  # loss mask includes the soft tokens
            lay = fix.lay
            buggy = torch.where(lay.soft, lay.targets, lay.labels.to(torch.int64)).to(torch.int32)
            mask = lay.gen_rows | lay.soft
            tr = self.art_trainer(fix, every, mask=mask, labels=buggy)
            rep = self.cmp(roll, tr, fix)
            adv = torch.randn(n, generator=torch.Generator().manual_seed(5)).to(self.rl.dev)
            good = self.rl.loss(lay, tr.logp, adv)
            bad = self.rl._loss(lay, tr.logp, adv, True, buggy)
            info["loss_contract"] = float(good.loss)
            info["loss_with_soft_tokens"] = float(bad.loss)
            info["soft_rows_with_gradient"] = int(((bad.dlogp != 0) & lay.soft).sum())
            info["active_rows_contract"] = int(good.stats[0])
            info["active_rows_with_soft"] = int(bad.stats[0])
        else:
            raise KeyError(key)
        rep["detected"] = not rep["bitwise_zero"]
        rep.update(info)
        rep["fixture"] = fix.name
        self.rows[key] = rep
        return rep

    def _cublas_child_feats(self, fix: Fix) -> dict:
        if fix.name not in self._child:
            import os
            import tempfile

            from rl_engine.validation.k31_mm_rl.vit_child import run_child

            with tempfile.TemporaryDirectory() as td:
                self._child[fix.name] = run_child(fix.name, os.path.join(td, "feats.pt"))
        return self._child[fix.name]

    def _same_process_cublas(self, fix: Fix, roll: Artifacts) -> bool:
        """Default cuBLAS INSIDE the strict process (workspace env set): reported, not claimed."""
        n = len(fix.seqs)
        tr = self.art_trainer(
            fix, [list(range(n))], ctx=_blas("cublas"), conf=StrictConfig(gemm="cublas")
        )
        return bool(self.cmp(roll, tr, fix)["bitwise_zero"])

    def stale_policy(self, fix: Fix, v1: AdapterSet) -> dict:
        """Rollout under v0 adapters, trainer under v1: first drift = the first LoRA op."""
        self.base(fix)
        n = len(fix.seqs)
        keep = self.rl.train_adapters
        self.rl.set_trainer_adapters(v1)
        try:
            tr = self.art_trainer(fix, [list(range(n))])
        finally:
            self.rl.set_trainer_adapters(keep)
        rep = self.cmp(self.art_rollout(fix), tr, fix)
        rep["detected"] = not rep["bitwise_zero"]
        d = (tr.logp - fix.lay.old_logp)[fix.lay.gen_rows]
        rep["logp_max_abs_diff_v1_vs_v0"] = float(d.abs().max())
        rep["logp_rows_differing"] = int((d != 0).sum())
        rep["fixture"] = fix.name
        self.rows["M6"] = rep
        return rep

    # ------------------------------------------------------------------------ update rows
    def _fresh_state(self) -> None:
        """Back to the v0 snapshot (masters, fresh AdamW) with v0 adapters on the trainer side."""
        if self._snap is None:
            self._snap = self.rl.state.snapshot()
        self.rl.state.reset(self._snap)
        self.rl.set_trainer_adapters(self.rl.state.adapters())

    def _update(self, fix: Fix, groups, *, ranks=None, order_mode="tree") -> dict:
        """One real update from v0: grads under ``groups`` then the fixed-tree reduction + AdamW.

        ``ranks`` (emulated DP): list of sequence-id lists, each rank owns its own GradStore and
        the loss sees the all-gathered logp. ``order_mode``: ``tree`` single store;
        ``rank_partials`` per-rank tree partials then one add (contiguous aligned blocks);
        ``gather`` stores merged in canonical order (interleaved ownership).
        """
        self.base(fix)
        n = len(fix.seqs)
        self._fresh_state()
        _, adv = self.rl.advantages(fix.seqs, fix.group)
        st = self.rl.state
        t0 = time.time()
        if ranks is None:
            gs = GradStore()
            out = self.rl.grad_pass(fix.seqs, fix.lay, adv, groups, store=gs)
            reduced = gs.reduce(st.names, n)
        else:
            pre = self.rl.recompute(fix.seqs, fix.lay, [list(range(n))], record=False)
            stores = []
            for g in ranks:
                gs = GradStore()
                out = self.rl.grad_pass(
                    fix.seqs, fix.lay, adv, [g], store=gs, global_logp=pre["logp"]
                )
                stores.append(gs)
            if order_mode == "rank_partials":
                parts = [s.reduce(st.names, n) for s in stores]
                reduced = {
                    k: (parts[0][k][0] + parts[1][k][0], parts[0][k][1] + parts[1][k][1])
                    for k in st.names
                }
            else:
                allg = GradStore()
                for s in stores:
                    allg.merge(s)
                reduced = allg.reduce(st.names, n)
        res = self.rl.step_from(reduced)
        digest = _digest(reduced)
        info = {
            "grad_digest": digest,
            "master_digest": st.master_digest(),
            "adapter_checksum_v1": adapter_checksum(st.adapters()),
            "loss": float(out["loss"]),
            "grad_norm": res.grad_norm,
            "adapter_delta_rel": res.adapter_delta_rel,
            "seconds": time.time() - t0,
        }
        self._fresh_state()
        return info

    def update_rows(self, fix: Fix) -> dict:
        """U0 re-run, U1 reorder, U2 micro-batches, W2 / W2g emulated 2-rank DP."""
        n = len(fix.seqs)
        ref = self._update(fix, [list(range(n))])
        cases = {
            "U0": self._update(fix, [list(range(n))]),
            "U1": self._update(fix, [list(reversed(range(n)))]),
            "U2": self._update(fix, [list(range(0, n, 2)), list(range(1, n, 2))]),
            "W2": self._update(
                fix, None, ranks=[list(range(n // 2)), list(range(n // 2, n))],
                order_mode="rank_partials",
            ),
            "W2g": self._update(
                fix, None, ranks=[list(range(0, n, 2)), list(range(1, n, 2))], order_mode="gather",
            ),
        }  # fmt: skip
        for k, v in cases.items():
            v["grads_bitwise_equal_ref"] = v["grad_digest"] == ref["grad_digest"]
            v["weights_bitwise_equal_ref"] = v["master_digest"] == ref["master_digest"]
            v["bitwise_zero"] = v["grads_bitwise_equal_ref"] and v["weights_bitwise_equal_ref"]
            v["fixture"] = fix.name
            self.rows[k] = v
        self.rows["update_ref"] = ref
        self.rows["W2"]["emulation"] = (
            "2 DP ranks emulated on ONE GPU (no NCCL): rank-local gradient stores, all-gathered "
            "logp, fixed-order reduction"
        )
        return {k: cases[k]["bitwise_zero"] for k in cases}

    def policy_update_flow(self, fix: Fix) -> dict:
        """The real v0 -> v1 update, adapter-only sync, v1 rollout + trainer (A0p) and M6."""
        self.base(fix)
        n = len(fix.seqs)
        self._fresh_state()
        v0_adapters = self.rl.state.adapters()
        _, adv = self.rl.advantages(fix.seqs, fix.group)
        gs = GradStore()
        out = self.rl.grad_pass(fix.seqs, fix.lay, adv, [list(range(n))], store=gs)
        res = self.rl.step_from(gs.reduce(self.rl.state.names, n))
        v1_adapters = self.rl.state.adapters()
        flow = {
            "reward_rule": REWARD_RULE,
            "mean_reward": float(self.rl.advantages(fix.seqs, fix.group)[0].mean()),
            "loss": float(out["loss"]),
            "loss_stats": [float(x) for x in out["stats"]],
            "grad_norm": res.grad_norm,
            "adapter_delta_l2": res.adapter_delta_l2,
            "adapter_delta_rel": res.adapter_delta_rel,
            "checksum_v0": adapter_checksum(v0_adapters),
            "checksum_v1": adapter_checksum(v1_adapters),
            "versions": [v0_adapters.version, v1_adapters.version],
            "adapters_changed": not adapters_equal_data(v0_adapters, v1_adapters),
            "timings": {**out["timings"], **res.timings},
        }
        # M6 before the sync: rollout holds v0, the trainer v1
        flow["M6"] = self.stale_policy(fix, v1_adapters)
        # adapter-only sync v0 -> v1
        self.rl.set_trainer_adapters(v1_adapters)
        sync = self.rl.sync()
        sync["checksum_matches_trainer"] = sync["sha256"] == adapter_checksum(v1_adapters)
        flow["sync"] = sync
        # rollout + trainer under v1
        fix1 = Fix(fix.name + "_v1", [D.Seq(s.index, s.prompt, s.group) for s in fix.seqs],
                   fix.n_gen, fix.group)  # fmt: skip
        flow["A0p"] = self.A0(fix1, "A0p")
        d = (fix1.lay.old_logp - fix.lay.old_logp)[fix.lay.gen_rows & fix1.lay.gen_rows]
        flow["v1_logp_differs_from_v0"] = bool((d != 0).any())
        flow["v1_vs_v0_logp_max_abs"] = float(d.abs().max())
        flow["tokens_changed_under_v1"] = int(
            sum(a.gen != b.gen for a, b in zip(fix.seqs, fix1.seqs))
        )
        flow["v1_fixture"] = fix1.name
        self.rows["flow"] = flow
        self.fix_v1 = fix1
        return flow

    def text_only(self, fix: Fix) -> dict:
        rep = self.A0(fix, "T0")
        rep["note"] = "text-only control; separate from the multimodal rows"
        return rep

    # ------------------------------------------------------------------------ reference
    def reference_rows(self, fix: Fix) -> dict:
        """Strict vs the HF-transcription reference at every stage (a different contract)."""
        self.base(fix)
        out: dict = {}
        first = img_first_ids(fix.seqs)
        # vision: strict vs HF transcription, per image (small grids only)
        vis = {}
        seen = set()
        for r, s in enumerate(fix.seqs):
            for k, im in enumerate(s.prompt.images):
                nm = s.prompt.image_names[k]
                if nm in seen or im.grid_thw[1] * im.grid_thw[2] > 4096:
                    continue
                seen.add(nm)
                ref, _ = self.env.vision.reference([im])
                st = fix.run.feats[first[r] + k].float()
                rf = ref.float()
                vis[nm] = {
                    "rel_fro": float((st - rf).norm() / rf.norm()),
                    "max_abs": float((st - rf).abs().max()),
                    "bytes_differ_frac": float(
                        (fix.run.feats[first[r] + k].view(torch.int16) != ref.view(torch.int16))
                        .float().mean()
                    ),
                }  # fmt: skip
        out["vision"] = vis
        # merge: pure gather, HF transcription bit for bit
        from rl_engine.reference.multimodal.k31_hf_merge import (
            hf_merge_input_ids_with_image_features,
        )

        s = fix.seqs[-1]
        ids = s.prompt.ids.to(self.rl.dev)[None]
        fl = [fix.run.feats[first[len(fix.seqs) - 1] + k] for k in range(len(s.prompt.images))]
        ref_e = hf_merge_input_ids_with_image_features(
            fl, self.embed(ids), ids, torch.ones_like(ids), None
        )[0]
        out["merge_equal_to_hf_transcription"] = bool(
            torch.equal(
                ref_e[0].view(torch.int16), fix.run.embs[len(fix.seqs) - 1].view(torch.int16)
            )
        )
        # chain: strict (no adapters) vs HF-transcription chain on identical merged embeddings
        sub = [0, len(fix.seqs) - 1]
        em = self.rl.trainer_embeddings(fix.seqs, sub)
        lay = fix.lay
        res = {}
        for nm, ops in (("strict", StrictOps()), ("hf_reference", HFOps())):
            ch = MMChain(self.env.w, ops)
            res[nm] = ch.recompute(lay.fx, em.emb, sub, lay.targets, lay.gen_rows)
        a = Artifacts(res["strict"].store, res["strict"].logp_canon, lay.gen_rows)
        b = Artifacts(res["hf_reference"].store, res["hf_reference"].logp_canon, lay.gen_rows)
        rep = self.cmp(a, b, fix)
        rows = lay.gen_rows
        rows2 = torch.zeros_like(rows)
        for r in sub:
            rows2[lay.fx.cu[r] : lay.fx.cu[r + 1]] = True
        m = rows & rows2
        d = (a.logp - b.logp).abs()[m]
        out["chain"] = {
            "bitwise_zero": rep["bitwise_zero"],
            "first_drift": rep["first_drift"],
            "logp_max_abs_diff": float(d.max()),
            "logp_mean_abs_diff": float(d.mean()),
            "logp_rows": int(m.sum()),
            "note": "different contracts; reported, no zero claim",
        }
        self.rows["HF"] = out
        return out


# --------------------------------------------------------------------------- helpers


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def _slim(rep: dict) -> dict:
    keep = {k: rep[k] for k in ("bitwise_zero", "first_drift") if k in rep}
    keep["stages"] = {
        k: {"bitwise_zero": v.get("bitwise_zero")} for k, v in rep.get("stages", {}).items()
    }
    return keep


def adapters_equal_data(a: AdapterSet, b: AdapterSet) -> bool:
    """Tensor bytes equal (versions ignored)."""
    return all(
        torch.equal(x.view(torch.int16), y.view(torch.int16))
        for n in a.names()
        for x, y in ((a.a[n], b.a[n]), (a.b[n], b.b[n]))
    )
