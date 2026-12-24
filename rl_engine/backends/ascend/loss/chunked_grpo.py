# SPDX-License-Identifier: Apache-2.0
"""Ascend sampled statistics and the general torch_npu GRPO composition."""

import torch

from rl_engine.ops.loss.chunked_grpo import ChunkedGRPO, LossStats

try:
    from rl_engine import _C_npu
except ImportError:
    _C_npu = None


class _SampledStats(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, ids, active, chunk_rows):
        x = logits.flatten(0, 1)
        labels = ids.flatten().int().contiguous()
        stats = _C_npu.grpo_stats_ascend(x, labels, chunk_rows)
        ctx.chunk_rows = chunk_rows
        ctx.save_for_backward(logits, ids, active, stats)
        return tuple(stats[:, i].view_as(ids).masked_fill(~active, 0) for i in (0, 1))

    @staticmethod
    def backward(ctx, dy, dh):
        logits, ids, active, stats = ctx.saved_tensors
        x = logits.flatten(0, 1)
        if not torch.is_grad_enabled():
            labels = ids.masked_fill(~active, -1).flatten().int().contiguous()
            metadata = torch.cat((stats, dy.reshape(-1, 1), dh.reshape(-1, 1)), dim=1)
            dx = _C_npu.grpo_grad_ascend(x, labels, metadata, ctx.chunk_rows)
            return dx.view_as(logits), None, None, None

        # Higher derivatives need a live normalizer and entropy.
        dx = torch.empty_like(x)
        for start in range(0, len(x), ctx.chunk_rows):
            rows = slice(start, start + ctx.chunk_rows)
            valid = active.reshape(-1, 1)[rows]
            target = ids.reshape(-1, 1)[rows]
            g = dy.reshape(-1, 1)[rows]
            h = dh.reshape(-1, 1)[rows]
            z = x[rows].float().masked_fill(~valid, 0)
            lp = torch.cat([row.log_softmax(-1) for row in z.split(1)])
            p = lp.exp()
            entropy = -(p * lp.masked_fill(lp == -torch.inf, 0)).sum(-1, keepdim=True)
            # dH/dz = -p * (log p + H). One target per row needs no atomics.
            grad = -p * (g + h * (lp.masked_fill(lp == -torch.inf, 0) + entropy))
            grad = grad.scatter(1, target, grad.gather(1, target) + g)
            dx[rows].copy_(grad.masked_fill(~valid, 0))
        return dx.view_as(logits), None, None, None


class AscendChunkedGRPO(ChunkedGRPO):
    device_type = "npu"
    backend = "ascend.torch_npu.chunked_grpo"

    def from_statistics(
        self, logp, entropy, reference, old, advantages, mask, *,
        kl_kind="sampled", beta=0.0, clip_eps=0.2, entropy_coef=0.0, sequence_mean=False,
    ):
        # Dense sampled batches share a single denominator. Keep masked and
        # sequence reductions on the general path, including its validation.
        if (
            logp.device.type == "npu"
            and logp.ndim == 2
            and logp.numel()
            and mask.dtype == torch.bool
            and mask.device == logp.device
            and mask.shape == logp.shape
            and kl_kind == "sampled"
            and not sequence_mean
            and all(t.shape == logp.shape and t.device == logp.device and t.dtype == torch.float32
                    for t in (logp, entropy, reference, old))
            and advantages.shape == logp.shape[:1]
            and not (entropy_coef and logp.requires_grad and not entropy.requires_grad)
            and bool(mask.all())
        ):
            if not torch.isfinite(torch.stack((logp, entropy, reference, old))).all():
                raise ValueError("non-finite active distribution")
            ratio = (logp - old.detach()).exp()
            gap = reference.detach() - logp
            adv = advantages.detach().float().reshape(-1, 1)
            clipped = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
            # Preserve the reference sum followed by division and the VJP
            # at equal clipped/unclipped terms.
            count = logp.numel()
            policy = (-torch.minimum(ratio * adv, clipped * adv)).sum() / count
            kl = (gap.exp() - gap - 1.0).sum() / count
            h = entropy.sum() / count
            total = policy + beta * kl
            return LossStats(
                total - entropy_coef * h if entropy_coef else total,
                policy, kl, h, logp, kl_kind, self.backend,
            )
        return super().from_statistics(
            logp, entropy, reference, old, advantages, mask, kl_kind=kl_kind,
            beta=beta, clip_eps=clip_eps, entropy_coef=entropy_coef, sequence_mean=sequence_mean,
        )

    @staticmethod
    def _sampled_stats(logits, ids, active, ref_logits, ref_logp, chunk_rows):
        if not hasattr(_C_npu, "grpo_grad_ascend"):
            return None
        if not logits.numel() or logits.size(-1) > torch.iinfo(torch.int32).max:
            return None
        for value in (logits, ref_logits):
            if value is not None and (
                value.dtype not in (torch.float32, torch.bfloat16) or not value.is_contiguous()
            ):
                return None
        logp, entropy = _SampledStats.apply(logits, ids, active, chunk_rows)
        if ref_logits is not None:
            ref_logp, _ = _SampledStats.apply(ref_logits.detach(), ids, active, chunk_rows)
        return logp, entropy, ref_logp.detach()
