# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The multimodal RL step of item 60: rollout, independent trainer recompute, one real update.

``MMRL`` owns the base chain weights, the vision stack, the trainable LoRA state and the two sides'
operator sets (trainer adapters / rollout adapters are separate tensors that only meet through the
adapter-only sync). One RL step is:

1. ROLLOUT under policy ``v``: per request vision encode + HF-layout merge, chunked prefill and
   seeded decode through the hybrid cache; records tokens and raw selected-token logp.
2. REWARD (:func:`reward_fn`) of the generated tokens, group-normalised advantages.
3. TRAINER recompute: re-encode the images with the packed strict encoder (the rollout's
   features are NOT reused), packed varlen prefill over prompt + generated tokens, independent
   selected-token logp, fused masked clipped-PG loss (new CUDA kernel), backward into the LoRA
   adapters with per-sequence gradients, fixed-tree reduction, one AdamW step.
4. SYNC the adapters only (byte payload + sha256), policy version v -> v + 1.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from rl_engine.contracts.operators.k31_moonvit import StrictConfig
from rl_engine.ops.loss.k31_mm_rl_loss import (
    IGNORE_INDEX,
    LossOut,
    group_advantages,
    k31_mm_rl_grpo_loss,
    k31_mm_rl_grpo_loss_reference,
)
from rl_engine.ops.multimodal.k31_vision_merge import (
    expand_placeholders,
    merge_packed,
    merge_vision_embeddings,
    pack_batch,
)
from rl_engine.validation.k31_chain.boundaries import BoundaryStore
from rl_engine.validation.k31_chain.config import DIMS
from rl_engine.validation.k31_chain.weights import ChainWeights
from rl_engine.validation.k31_mm_rl.chain import MMChain, MMFixture, RolloutOut, build_layout
from rl_engine.validation.k31_mm_rl.data import CONTRACT, MMEmbedder, SamplingContext, Seq
from rl_engine.validation.k31_mm_rl.lora import (
    DEFAULT_TARGETS,
    AdapterSet,
    GradStore,
    LoraOps,
    LoraTrainState,
    sync_adapters,
)
from rl_engine.validation.k31_mm_rl.vision import Records, VisionStack

REWARD_RULE = (
    "reward(seq) = (number of generated tokens with id < 4096) / N "
    "(a deterministic function of the generated token ids only)"
)


def reward_fn(tokens: Sequence[int]) -> float:
    """Documented deterministic reward: the fraction of generated tokens below id 4096."""
    return float(sum(1 for t in tokens if t < 4096)) / max(len(tokens), 1)


def img_first_ids(seqs: Sequence[Seq]) -> List[int]:
    out, k = [], 0
    for s in seqs:
        out.append(k)
        k += len(s.prompt.images)
    return out


@dataclass
class Layout:
    """Canonical-row arrays of a set of sequences (all on the device)."""

    fx: MMFixture
    targets: Tensor  # int64 [total] next-token id of every input row
    labels: Tensor  # int32 [total] contract RL labels (-100 outside generated rows)
    soft: Tensor  # bool [total] soft-token rows
    gen_rows: Tensor  # bool [total] rows that predict a generated token (the logp rows)
    old_logp: Tensor  # float32 [total] rollout logp on the gen rows, 0 elsewhere
    cu32: Tensor  # int32 [S + 1]
    img_first: List[int]  # canonical image id of each sequence's first image


@dataclass
class Embeds:
    emb: Tensor  # [rows, H] bf16 merged embeddings, pack order
    pos: Tensor  # int32 position ids, pack order
    soft: Tensor  # bool soft-token rows, pack order
    feats: Dict[int, Tensor]  # canonical image id -> projected features (bf16)
    records: Records = field(default_factory=dict)


@dataclass
class RolloutRun:
    out: RolloutOut
    embs: Dict[int, Tensor]  # per sequence merged PROMPT rows actually fed
    feats: Dict[int, Tensor]
    records: Records
    vision_seconds: float


@dataclass
class StepResult:
    loss: float
    grad_norm: float
    adapter_delta_l2: float
    adapter_delta_rel: float
    master_digest: str
    reduced: dict
    stats: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)


class MMRL:
    def __init__(
        self,
        weights: ChainWeights,
        embedder: MMEmbedder,
        vision: Optional[VisionStack],
        ctx: SamplingContext = SamplingContext(),
        targets=DEFAULT_TARGETS,
        lr: float = 5e-3,
    ):
        self.w, self.embed, self.vision, self.ctx = weights, embedder, vision, ctx
        self.dev = weights.device
        self.state = LoraTrainState(weights.layers, targets, lr=lr)
        self.grads = GradStore()
        reg = self.state.registry
        self.train_adapters: AdapterSet = self.state.adapters()
        self.train_ops = LoraOps(self.train_adapters, reg, self.grads)
        self.train_chain = MMChain(weights, self.train_ops)
        self.rollout_adapters: AdapterSet = self.train_adapters.clone()
        self.rollout_ops = LoraOps(self.rollout_adapters, reg, None)
        self.rollout_chain = MMChain(weights, self.rollout_ops)
        self.sync_log: List[dict] = []

    # ---------------------------------------------------------------------- policy versions
    def set_trainer_adapters(self, ad: AdapterSet) -> None:
        self.train_adapters = ad
        self.train_ops.adapters = ad

    def set_rollout_adapters(self, ad: AdapterSet) -> None:
        self.rollout_adapters = ad
        self.rollout_ops.adapters = ad

    def sync(self) -> dict:
        """Adapter-only sync trainer -> rollout; both sides then hold the same version."""
        t0 = time.time()
        ad = self.state.adapters()
        rollout_set, digest, nbytes = sync_adapters(ad, self.dev)
        self.set_trainer_adapters(ad)
        self.set_rollout_adapters(rollout_set)
        info = {
            "version": ad.version,
            "sha256": digest,
            "bytes": nbytes,
            "tensors": 2 * len(ad.names()),
            "seconds": time.time() - t0,
        }
        self.sync_log.append(info)
        return info

    # ---------------------------------------------------------------------- layout
    def layout(
        self, seqs: Sequence[Seq], n_gen: int, old: Optional[Dict[int, Tensor]] = None
    ) -> Layout:
        fx = build_layout(seqs, n_gen)
        tg, lb, sf, gr = [], [], [], []
        for s in seqs:
            full = expand_placeholders(s.ids, s.prompt.grids, CONTRACT).input_ids
            inp = expand_placeholders(s.ids[:-1], s.prompt.grids, CONTRACT)
            lp, rows = s.prompt.expanded_len, s.input_len
            assert inp.input_ids.numel() == rows and full.numel() == rows + 1
            tgt = full[1:]
            gen = torch.zeros(rows, dtype=torch.bool)
            gen[lp - 1 :] = True
            soft = inp.image_ids >= 0
            lab = torch.where(gen & ~soft, tgt, torch.full_like(tgt, IGNORE_INDEX))
            tg.append(tgt), lb.append(lab), sf.append(soft), gr.append(gen)
        old_lp = torch.zeros(fx.total, dtype=torch.float32)
        if old is not None:
            for r, s in enumerate(seqs):
                a = fx.cu[r] + s.prompt.expanded_len - 1
                old_lp[a : a + n_gen] = old[r].detach().cpu()
        d = self.dev
        return Layout(
            fx,
            torch.cat(tg).to(d),
            torch.cat(lb).to(torch.int32).to(d),
            torch.cat(sf).to(d),
            torch.cat(gr).to(d),
            old_lp.to(d),
            torch.tensor(fx.cu, dtype=torch.int32, device=d),
            img_first_ids(seqs),
        )

    # ---------------------------------------------------------------------- embeddings
    def rollout_embeddings(
        self,
        seqs: Sequence[Seq],
        reqs: Sequence[int],
        conf: StrictConfig = StrictConfig(),
        records: Optional[Records] = None,
    ):
        """Per request: its OWN vision encode + HF-layout merge of the prompt.

        Returns ``(prompt_emb, position_ids, feats)``: dicts keyed by sequence (feats by image id).
        """
        d = self.dev
        first = img_first_ids(seqs)
        embs, poss, feats = {}, {}, {}
        for r in reqs:
            p = seqs[r].prompt
            ids = p.ids.to(d)[None]
            text = self.embed(ids)
            if p.images:
                fl = self.vision.encode_per_request([p.images], conf, records, first[r])[0]
                for k, f in enumerate(fl):
                    feats[first[r] + k] = f
                e, _, _, pos = merge_vision_embeddings(text, ids, torch.ones_like(ids), fl, None)
                embs[r], poss[r] = e[0], pos[0].to(torch.int32)
            else:
                embs[r] = text[0]
                poss[r] = torch.arange(text.shape[1], dtype=torch.int32, device=d)
        return embs, poss, feats

    def rollout_full_merge(self, s: Seq, feats_list: Sequence[Tensor], lab_unexp: Tensor):
        """HF-layout merge of prompt + generated tokens with labels (the WS1 gate)."""
        d = self.dev
        ids = s.ids[:-1].to(d)[None]
        text = self.embed(ids)
        if feats_list:
            e, _, lab, pos = merge_vision_embeddings(
                text, ids, torch.ones_like(ids), list(feats_list), lab_unexp.to(d)[None]
            )
            return e[0], lab[0], pos[0].to(torch.int32)
        n = ids.shape[1]
        return text[0], lab_unexp.to(d), torch.arange(n, dtype=torch.int32, device=d)

    def trainer_embeddings(
        self,
        seqs: Sequence[Seq],
        order: Sequence[int],
        conf: StrictConfig = StrictConfig(),
        records: Optional[Records] = None,
        copy_feats: Optional[Dict[int, Tensor]] = None,
        swap: Optional[Tuple[int, int]] = None,
    ) -> Embeds:
        """Independent trainer side: ONE packed strict ViT pass over the images of ``order``
        (unless ``copy_feats`` hands in the rollout's features: the copy ablation), then the packed
        varlen merge."""
        d = self.dev
        first = img_first_ids(seqs)
        images, keys = [], []
        for r in order:
            for k, im in enumerate(seqs[r].prompt.images):
                images.append(im)
                keys.append(first[r] + k)
        recs: Records = {} if records is None else records  # recording only when asked
        if copy_feats is not None:
            blocks = [copy_feats[k] for k in keys]
        elif images:
            f, counts = self.vision.encode(images, conf, keys, records)
            blocks = list(torch.split(f, counts))
        else:
            blocks = []
        feats = dict(zip(keys, blocks))  # the encoder output; the swap is a MERGE bug
        if swap is not None:
            i, j = keys.index(swap[0]), keys.index(swap[1])
            if blocks[i].shape != blocks[j].shape:
                raise ValueError("swapped images must have the same soft-token count")
            blocks[i], blocks[j] = blocks[j], blocks[i]
        batch = pack_batch(
            [seqs[r].ids[:-1] for r in order], [seqs[r].prompt.grids for r in order], CONTRACT
        )
        text = self.embed(batch.input_ids.to(d))
        emb = merge_packed(text, batch, torch.cat(blocks, dim=0)) if blocks else text
        return Embeds(emb, batch.position_ids.to(d), (batch.image_ids >= 0).to(d), feats, recs)

    # ---------------------------------------------------------------------- rollout
    def rollout(
        self,
        seqs: Sequence[Seq],
        *,
        conf: StrictConfig = StrictConfig(),
        chunk: int = 200,
        requests: Optional[Sequence[int]] = None,
        seed: int = 3,
        record: bool = True,
        with_records: bool = False,
    ) -> RolloutRun:
        """Rollout of ``requests`` (default all) under the CURRENT rollout adapters."""
        fx = build_layout(seqs, self.ctx.gen_tokens)
        reqs = list(range(len(seqs))) if requests is None else list(requests)
        recs: Records = {}
        torch.cuda.synchronize()
        t0 = time.time()
        embs, _, feats = self.rollout_embeddings(seqs, reqs, conf, recs if with_records else None)
        torch.cuda.synchronize()
        t_vis = time.time() - t0
        out = self.rollout_chain.generate(
            fx,
            seqs,
            embs,
            self.embed,
            self.ctx,
            requests=reqs,
            chunk=chunk,
            seed=seed,
            record=record,
        )
        for r in reqs:
            seqs[r].gen = list(out.tokens[r])
        return RolloutRun(out, embs, feats, recs, t_vis)

    # ---------------------------------------------------------------------- trainer
    def recompute(
        self,
        seqs: Sequence[Seq],
        lay: Layout,
        groups: Sequence[Sequence[int]],
        *,
        conf: StrictConfig = StrictConfig(),
        copy_feats: Optional[Dict[int, Tensor]] = None,
        swap: Optional[Tuple[int, int]] = None,
        records: Optional[Records] = None,
        mask: Optional[Tensor] = None,
        targets: Optional[Tensor] = None,
        record: bool = True,
    ):
        """Forward-only trainer recompute, one packed pass per group; merged boundary store."""
        total = lay.fx.total
        merged: Optional[BoundaryStore] = (
            BoundaryStore(total, str(self.dev), "train") if record else None
        )
        canon = torch.zeros(total, dtype=torch.float32, device=self.dev)
        emb_all = torch.zeros(total, DIMS.hidden, dtype=torch.bfloat16, device=self.dev)
        filled = torch.zeros(total, dtype=torch.bool, device=self.dev)
        pos_all = torch.full((total,), -1, dtype=torch.int32, device=self.dev)
        feats: Dict[int, Tensor] = {}
        secs = {"vision_merge_s": 0.0, "forward_s": 0.0}
        for g in groups:
            torch.cuda.synchronize()
            t0 = time.time()
            em = self.trainer_embeddings(seqs, g, conf, records, copy_feats, swap)
            torch.cuda.synchronize()
            secs["vision_merge_s"] += time.time() - t0
            tout = self.train_chain.recompute(
                lay.fx, em.emb, g, lay.targets if targets is None else targets,
                lay.gen_rows if mask is None else mask, grad=False, record=record,
            )  # fmt: skip
            secs["forward_s"] += tout.seconds
            canon[tout.sel_pos] = tout.logp_canon[tout.sel_pos]
            rows = torch.cat(
                [torch.arange(lay.fx.cu[r], lay.fx.cu[r + 1], device=self.dev) for r in g]
            )
            emb_all[rows], filled[rows], pos_all[rows] = em.emb, True, em.pos
            feats.update(em.feats)
            if merged is not None:
                _merge_store(merged, tout.store)
        return {
            "store": merged, "logp": canon, "emb": emb_all, "filled": filled, "pos": pos_all,
            "feats": feats, "seconds": secs,
        }  # fmt: skip

    # ---------------------------------------------------------------------- RL update
    def advantages(self, seqs: Sequence[Seq], group_size: int) -> Tuple[Tensor, Tensor]:
        rewards = torch.tensor(
            [reward_fn(s.gen) for s in seqs], dtype=torch.float32, device=self.dev
        )
        return rewards, group_advantages(rewards, group_size)

    def loss(self, lay: Layout, logp: Tensor, adv: Tensor, use_kernel: bool = True) -> LossOut:
        fn = k31_mm_rl_grpo_loss if use_kernel else k31_mm_rl_grpo_loss_reference
        return fn(logp, lay.old_logp, lay.labels, lay.cu32, adv)

    def grad_pass(
        self,
        seqs: Sequence[Seq],
        lay: Layout,
        adv: Tensor,
        groups: Sequence[Sequence[int]],
        *,
        conf: StrictConfig = StrictConfig(),
        use_kernel: bool = True,
        store: Optional[GradStore] = None,
        mask: Optional[Tensor] = None,
        targets: Optional[Tensor] = None,
        labels_override: Optional[Tensor] = None,
        global_logp: Optional[Tensor] = None,
    ) -> dict:
        """Forward + loss + per-sequence LoRA gradients for ``groups`` (lists of sequence ids).

        One group: a single forward with autograd. Several groups (micro-batches or emulated DP
        ranks): a forward-only pass first (the loss needs every sequence's logp: the 'all-gather'),
        then forward + backward per group.
        """
        gs = self.grads if store is None else store
        self.train_ops.store = gs
        m = lay.gen_rows if mask is None else mask
        tg = lay.targets if targets is None else targets
        t: dict = {}
        torch.cuda.synchronize()
        if len(groups) == 1 and global_logp is None:
            g = groups[0]
            t0 = time.time()
            em = self.trainer_embeddings(seqs, g, conf)
            torch.cuda.synchronize()
            t["vision_merge_s"] = time.time() - t0
            tout = self.train_chain.recompute(lay.fx, em.emb, g, tg, m, grad=True, grad_store=gs)
            t["forward_s"] = tout.seconds
            t0 = time.time()
            lo = self._loss(lay, tout.logp_canon, adv, use_kernel, labels_override)
            torch.cuda.synchronize()
            t["loss_s"] = time.time() - t0
            t0 = time.time()
            tout.logp_rows.backward(lo.dlogp[tout.sel_pos])
            torch.cuda.synchronize()
            t["backward_s"] = time.time() - t0
            logp, fwd_store = tout.logp_canon, tout.store
        else:
            if global_logp is None:
                pre = self.recompute(seqs, lay, groups, conf=conf, mask=m, targets=tg, record=False)
                logp = pre["logp"]
                t.update(pre["seconds"])
            else:
                logp = global_logp
            t0 = time.time()
            lo = self._loss(lay, logp, adv, use_kernel, labels_override)
            torch.cuda.synchronize()
            t["loss_s"] = time.time() - t0
            t0 = time.time()
            for g in groups:
                em = self.trainer_embeddings(seqs, g, conf)
                tout = self.train_chain.recompute(
                    lay.fx, em.emb, g, tg, m, grad=True, record=False, grad_store=gs
                )
                tout.logp_rows.backward(lo.dlogp[tout.sel_pos])
                del tout, em
            torch.cuda.synchronize()
            t["backward_s"] = time.time() - t0
            fwd_store = None
        return {"loss": lo.loss.clone(), "dlogp": lo.dlogp, "stats": lo.stats, "logp": logp,
                "timings": t, "store": fwd_store}  # fmt: skip

    def _loss(self, lay, logp, adv, use_kernel, labels_override):
        if labels_override is None:
            return self.loss(lay, logp, adv, use_kernel)
        fn = k31_mm_rl_grpo_loss if use_kernel else k31_mm_rl_grpo_loss_reference
        return fn(logp, lay.old_logp, labels_override, lay.cu32, adv)

    def step(self, gs: GradStore, num_seq: int) -> StepResult:
        """Fixed-tree reduction over canonical sequence ids + ONE AdamW step (v -> v + 1)."""
        t0 = time.time()
        reduced = gs.reduce(self.state.names, num_seq)
        torch.cuda.synchronize()
        return self.step_from(reduced, time.time() - t0)

    def step_from(self, reduced: dict, t_red: float = 0.0) -> StepResult:
        """ONE AdamW step from already tree-reduced gradients."""
        t0 = time.time()
        info = self.state.step(reduced)
        torch.cuda.synchronize()
        return StepResult(
            0.0, info["grad_norm"], info["adapter_delta_l2"], info["adapter_delta_rel"],
            self.state.master_digest(), reduced,
            timings={"reduce_s": t_red, "optimizer_s": time.time() - t0},
        )  # fmt: skip


def _merge_store(dst: BoundaryStore, src: BoundaryStore) -> None:
    """Union of two stores' filled rows (keys of ``src`` appended in program order)."""
    for key in src.order:
        sel = src.filled[key]
        if key not in dst.buf:
            dst.buf[key] = torch.zeros_like(src.buf[key])
            dst.filled[key] = torch.zeros_like(src.filled[key])
            dst.order.append(key)
            dst.meta[key] = src.meta[key]
        dst.buf[key][sel] = src.buf[key][sel]
        dst.filled[key] |= sel
        dst._fp.pop(key, None)
