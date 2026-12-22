# SPDX-License-Identifier: Apache-2.0
"""Row-bounded GRPO statistics. Caller owns projection and advantage normalization."""

import math
from contextlib import nullcontext
from typing import NamedTuple

import torch
from torch.utils.checkpoint import checkpoint

from rl_engine.reference.loss.grpo_loss import NativeGRPOLossOp
from rl_engine.reference.loss.ratio_kl import NativeRatioKLOp


class LossStats(NamedTuple):
    loss: torch.Tensor
    policy: torch.Tensor
    kl: torch.Tensor
    entropy: torch.Tensor
    logp: torch.Tensor
    kl_kind: str
    backend: str


class ChunkedGRPO:
    device_type = "cpu"
    backend = "pytorch.chunked_grpo"

    _sampled_stats = None

    def from_statistics(
        self,
        logp,
        entropy,
        reference,
        old,
        advantages,
        mask,
        *,
        kl_kind="sampled",
        beta=0.0,
        clip_eps=0.2,
        entropy_coef=0.0,
        sequence_mean=False,
    ):
        """Consume selected logps or an explicitly computed per-token KL(policy || ref).

        Inputs must use the same support and temperature. Sequence mode excludes
        empty sequences, as in PER_SEQUENCE_THEN_MEAN. No implicit DP averaging.
        """
        if logp.device.type != self.device_type or logp.ndim != 2 or mask.dtype != torch.bool:
            raise ValueError("expected [batch, sequence] logp and boolean mask on backend device")
        if (
            any(
                t.shape != logp.shape or t.device != logp.device
                for t in (entropy, reference, old, mask)
            )
            or advantages.shape != logp.shape[:1]
        ):
            raise ValueError("statistics must match logp and advantages must be per sequence")
        if entropy_coef and logp.requires_grad and not entropy.requires_grad:
            raise ValueError("entropy regularization needs differentiable entropy")
        if (
            mask
            & ~(
                torch.isfinite(logp)
                & torch.isfinite(entropy)
                & torch.isfinite(reference)
                & torch.isfinite(old)
            )
        ).any():
            raise ValueError("non-finite active distribution")
        old = old.detach().float()
        logp = logp.float().masked_fill(~mask, 0)
        if kl_kind == "sampled":
            ratio, terms = NativeRatioKLOp.from_logps(logp, reference.detach().float(), old, mask)
        elif kl_kind == "full":
            ratio = (logp - old).masked_fill(~mask, 0).exp()
            terms = reference
        else:
            raise ValueError("unknown KL estimator")
        op = NativeGRPOLossOp()
        total, policy, kl = op.reduce_terms(
            ratio,
            terms,
            advantages.detach(),
            mask,
            clip_eps=clip_eps,
            beta=beta,
            sequence_mean=sequence_mean,
        )
        reduce = op._sequence_mean if sequence_mean else op._masked_mean
        h = reduce(entropy.float(), mask)
        return LossStats(
            total - entropy_coef * h if entropy_coef else total,
            policy,
            kl,
            h,
            logp,
            kl_kind,
            self.backend,
        )

    def __call__(
        self,
        logits,
        ids,
        old,
        advantages,
        mask,
        *,
        ref_logits=None,
        ref_logp=None,
        chunk_rows=8,
        temperature=1.0,
        real_vocab=None,
        vocab_mask=None,
        kl_kind="sampled",
        entropy_grad=True,
        profiler=None,
        **loss_options,
    ):
        """Use one FP32 log-softmax per policy row for selection, entropy and full KL.

        vocab_mask is the exact dense replay support shared by policy and reference.
        Full KL needs detached reference logits. A cached sampled reference must
        already include the same replay mask and temperature.
        """
        if (
            logits.device.type != self.device_type
            or logits.ndim != 3
            or not logits.is_floating_point()
        ):
            raise ValueError("expected floating [B,S,V] logits on backend device")
        if (
            type(chunk_rows) is not int
            or chunk_rows < 1
            or not math.isfinite(temperature)
            or temperature <= 0
        ):
            raise ValueError("invalid chunk_rows or temperature")
        if ids.dtype not in (torch.int32, torch.int64) or mask.dtype != torch.bool:
            raise TypeError("expected integer targets and boolean mask")
        shape = logits.shape[:2]
        if any(t.shape != shape or t.device != logits.device for t in (ids, old, mask)):
            raise ValueError("target, old and mask must match logits")
        if (ref_logits is None) == (ref_logp is None) or (kl_kind == "full" and ref_logits is None):
            raise ValueError("provide exactly one reference, full KL requires ref_logits")
        if ref_logp is not None and ref_logp.shape != shape:
            raise ValueError("invalid reference logp shape")
        for value in (ref_logits, vocab_mask):
            if value is not None and (value.shape != logits.shape or value.device != logits.device):
                raise ValueError("reference and vocabulary mask must match logits")
        if vocab_mask is not None and vocab_mask.dtype != torch.bool:
            raise TypeError("vocab_mask must be boolean")
        v = logits.size(-1) if real_vocab is None else real_vocab
        if type(v) is not int or not 0 < v <= logits.size(-1):
            raise ValueError("invalid real vocabulary")
        safe = ids.long().masked_fill(~mask, 0)
        bad = (safe < 0) | (safe >= v)
        if vocab_mask is not None:
            bad |= mask & ~vocab_mask.gather(-1, safe.clamp(0, v - 1).unsqueeze(-1)).squeeze(-1)
        if bad.any():
            raise ValueError("target outside active vocabulary")
        if not entropy_grad and loss_options.get("entropy_coef", 0):
            raise ValueError("metric-only entropy cannot regularize loss")

        def region(name):
            return profiler.region(name) if profiler is not None else nullcontext()

        if (
            self._sampled_stats is not None
            and kl_kind == "sampled"
            and vocab_mask is None
            and v == logits.size(-1)
            and temperature == 1.0
        ):
            with region("sampled_stats"):
                stats = self._sampled_stats(logits, safe, mask, ref_logits, ref_logp, chunk_rows)
            if stats is not None:
                logp, h, stat = stats
                with region("loss"):
                    result = self.from_statistics(
                        logp,
                        h if entropy_grad else h.detach(),
                        stat,
                        old,
                        advantages,
                        mask,
                        kl_kind=kl_kind,
                        **loss_options,
                    )
                return result._replace(backend="ascend.grpo_stats_ascend")

        def block(x, target, active, ref, support):
            def normalize(z):
                z = z[:, :v].float() / temperature
                if support is not None:
                    z = z.masked_fill(~support[:, :v], -torch.inf)
                z = z.masked_fill(~active[:, None], 0)
                # NPU log_softmax changes its reduction order with the row count.
                # Keep the reduction shape fixed even for a short final chunk.
                if z.device.type == "npu" and z.size(0) > 1:
                    return torch.cat([row.log_softmax(-1) for row in z.split(1)])
                return z.log_softmax(-1)

            with region("logp"):
                lp = normalize(x)
                selected = lp.gather(1, target[:, None]).squeeze(1)
            with region("entropy"):
                p = lp.exp()
                finite_lp = lp.masked_fill(lp == -torch.inf, 0)
                h = -(p * finite_lp).sum(-1)
            with region("kl"):
                if ref_logits is None:
                    stat = ref
                else:
                    other = normalize(ref)
                    if kl_kind == "full":
                        gap = (finite_lp - other).masked_fill(lp == -torch.inf, 0)
                        stat = (p * gap).sum(-1)
                    else:
                        stat = other.gather(1, target[:, None]).squeeze(1)
            return selected, h if entropy_grad else h.detach(), stat

        # Split views share the original storage. Checkpoint only the row-local
        # statistics, so backward never replays a collective or a projection.
        def chunks(t):
            return t.view(-1, *t.shape[2:]).split(chunk_rows)

        parts = chunks(logits)
        reference = ref_logits if ref_logits is not None else ref_logp
        blocks = zip(
            parts,
            chunks(safe),
            chunks(mask),
            chunks(reference.detach()),
            chunks(vocab_mask) if vocab_mask is not None else [None] * len(parts),
            strict=True,
        )
        outputs = [
            (
                checkpoint(
                    block,
                    *args,
                    use_reentrant=False,
                    preserve_rng_state=False,
                    context_fn=lambda: (nullcontext(), region("recompute")),
                )
                if torch.is_grad_enabled() and logits.requires_grad
                else block(*args)
            )
            for args in blocks
        ]
        logp, h, stat = [torch.cat(col).view(shape) for col in zip(*outputs, strict=True)]
        with region("loss"):
            return self.from_statistics(
                logp, h, stat, old, advantages, mask, kl_kind=kl_kind, **loss_options
            )

    def vocab_parallel(
        self,
        logits,
        ids,
        old,
        advantages,
        ref_logp,
        *,
        contract,
        tp_group,
        chunk_rows=8,
        num_vocab_tiles=64,
        entropy_grad=True,
        **options,
    ):
        """Pre-scaled local logits, contract-owned padding, sampled KL only.

        TP uses the existing tile merge and rank-ordered entropy. Do not
        checkpoint the collective: backward must remain rank-local.
        """
        from dataclasses import replace

        import torch.distributed as dist

        from rl_engine.reference.logprob.vocab_parallel_logp import VocabParallelLogprobOp

        sh = contract.sharding
        active = torch.tensor(contract.mask.active_mask, device=logits.device)
        valid = (
            logits.device.type == self.device_type
            and type(chunk_rows) is int
            and chunk_rows > 0
            and ids.ndim == 2
            and ids.dtype in (torch.int32, torch.int64)
            and ids.device == logits.device
            and ids.numel() == active.numel()
            and all(t.shape == ids.shape and t.device == logits.device for t in (old, ref_logp))
            and advantages.shape == ids.shape[:1]
            and logits.is_contiguous()
            and logits.shape == (*ids.shape, sh.local_vocab_size)
            and str(logits.dtype)
            == {"fp32": "torch.float32", "bf16": "torch.bfloat16", "fp16": "torch.float16"}.get(
                contract.dtype.value
            )
            and not bool(
                (active & ((ids.flatten() < 0) | (ids.flatten() >= sh.real_vocab_size))).any()
            )
            and options.get("kl_kind", "sampled") == "sampled"
        )
        if tp_group is not None:
            peers = [None] * dist.get_world_size(tp_group)
            valid = (
                valid and sh.tp_rank == dist.get_rank(tp_group) and sh.tp_world_size == len(peers)
            )
            signature = (
                valid,
                contract.cross_rank_fingerprint(),
                chunk_rows,
                num_vocab_tiles,
                ids.shape,
                ids.detach().cpu().flatten().tolist(),
            )
            dist.all_gather_object(peers, signature, group=tp_group)
            valid = valid and all(p == signature for p in peers)
        if not valid or (sh.tp_world_size > 1 and tp_group is None):
            raise ValueError("incompatible TP loss inputs or chunk settings")
        op = VocabParallelLogprobOp()
        ys, hs = [], []
        parts = logits.view(-1, sh.local_vocab_size).split(chunk_rows)
        for index, x in enumerate(parts):
            start = index * chunk_rows
            end = min(ids.numel(), start + chunk_rows)
            mask = replace(
                contract.mask,
                num_tokens=end - start,
                active_mask=contract.mask.active_mask[start:end],
            )
            if mask.active_token_count != mask.num_tokens:
                x = x.masked_fill(~active[start:end, None], 0)
            y, _, h = op.apply_with_entropy(
                x,
                ids.flatten()[start:end],
                contract=replace(contract, mask=mask),
                tp_group=tp_group,
                num_vocab_tiles=num_vocab_tiles,
                with_entropy_grad=entropy_grad,
            )
            ys.append(y)
            hs.append(h)
        return self.from_statistics(
            torch.cat(ys).view_as(ids),
            torch.cat(hs).view_as(ids),
            ref_logp,
            old,
            advantages,
            active.view_as(ids),
            **options,
        )
