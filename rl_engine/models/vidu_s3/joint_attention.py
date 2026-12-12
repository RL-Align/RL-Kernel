# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Vidu S3 joint attention over named KV segments (RFC #1015 rows 11/12).

Every Vidu S3 attention is non-causal and unmasked with scale ``1/sqrt(128)``.
What makes it *joint* is the key/value sequence: an explicit concatenation of
segments in a per-variant order (``ViduS3Numerics.video_kv_order``), for example
Pro video ``[hist_video, hist_audio, refs, video, audio, caption]``. Caption
tokens attend only to the caption, reference images attend (per image) to all
references.

:class:`JointAttention` is the strict entry. It takes the query and the
segments as ``(name, key, value)`` triples and

* fails closed if the names are not a subsequence of one of the configured
  orders (a reordered concatenation is a different attention);
* forms the logical KV by one ``torch.cat`` in segment order, so a
  pre-concatenated buffer and any physical split of it give the same bytes
  (the kernel never sees the segmentation);
* runs the repo's strict FlashAttention-4 core (no split-KV, deterministic
  backward, FP32 accumulation, one downcast) or the eager golden;
* with ``self_replay=True`` detaches the history / caption / reference
  segments, so a training replay's gradients reach only the current window's
  Q/K/V (row 12);
* optionally places the problem at a fixed slot of a batch of synthetic decoy
  problems (:class:`BatchPlacement`), which is how the streaming-vs-replay gate
  varies batch placement for the attention launch.

Why FA4 and not a new kernel: the reuse decision and its batch-invariance
evidence are in ``benchmarks/vidu_s3/joint_attention_gate.py``.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
from torch import Tensor

from rl_engine.reference.vidu_s3 import ops

HEAD_DIM = 128
SCALE = 1.0 / math.sqrt(HEAD_DIM)
CONTRACT = "vidu-s3-joint-attention-v1"

Segment = tuple[str, Tensor, Tensor]
Backend = Literal["fa4", "golden"]

# Segments that belong to the prefix / conditions, never to the replayed window.
# Editing: the committed sink / window frames and the prefilled reference ("ref").
FROZEN_SEGMENTS = frozenset(
    {"hist_video", "hist_audio", "refs", "caption", "sink", "window", "ref"}
)
# Single-segment self attentions (caption stream, reference stream).
SELF_ORDERS: tuple[tuple[str, ...], ...] = (("caption",), ("refs",))

_CORE: Any = None


def fa4_core() -> Any:
    """The process's strict FA4 core; raises ``StrictFlashAttentionUnavailable`` without FA4."""
    global _CORE
    if _CORE is None:
        from rl_engine.backends.cuda.attention.flash_attn import StrictFlashAttention4Core

        _CORE = StrictFlashAttention4Core()
    return _CORE


def is_subsequence(names: Sequence[str], order: Sequence[str]) -> bool:
    it = iter(order)
    return all(any(n == o for o in it) for n in names)


def check_order(names: Sequence[str], orders: Iterable[Sequence[str]]) -> None:
    """``names`` must be duplicate-free and appear in one ``order`` in the same relative order."""
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate KV segment in {list(names)}")
    if not any(is_subsequence(names, order) for order in orders):
        raise ValueError(f"KV segments {list(names)} do not follow any configured order")


def concat_segments(segments: Sequence[Segment]) -> tuple[Tensor, Tensor]:
    """Logical KV of a segment list; one segment is returned as is (no copy)."""
    if not segments:
        raise ValueError("joint attention needs at least one KV segment")
    keys = [k for _, k, _ in segments]
    values = [v for _, _, v in segments]
    for name, k, v in segments:
        if k.shape != v.shape or k.ndim != 3:
            raise ValueError(f"segment {name}: K {tuple(k.shape)} and V {tuple(v.shape)} differ")
    if len(segments) == 1:
        return keys[0], values[0]
    return torch.cat(keys), torch.cat(values)


@dataclass
class BatchPlacement:
    """Run every attention as slot ``slot`` of a ``size``-problem batch of decoys.

    Decoys are equal-shape random problems drawn from a counter-seeded generator,
    so a placement is reproducible. Only the real slot carries autograd.
    """

    size: int
    slot: int
    seed: int = 0
    calls: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if not 0 <= self.slot < self.size:
            raise ValueError("slot must be in [0, size)")

    def stack(self, q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        g = torch.Generator(device=q.device).manual_seed(self.seed * 1_000_003 + self.calls)
        self.calls += 1

        def batch(x: Tensor) -> Tensor:
            parts = [
                torch.randn(x.shape, generator=g, device=x.device, dtype=torch.float32).to(x.dtype)
                for _ in range(self.size - 1)
            ]
            parts.insert(self.slot, x)
            return torch.stack(parts)

        return batch(q), batch(k), batch(v)


@dataclass
class JointAttention:
    """Strict Vidu S3 attention; plug into ``Kernels(joint_attention=...)``."""

    backend: Backend = "fa4"
    orders: tuple[tuple[str, ...], ...] = ()
    self_replay: bool = False
    frozen: frozenset[str] = FROZEN_SEGMENTS
    placement: BatchPlacement | None = None
    calls: int = field(default=0, init=False)

    @classmethod
    def for_numerics(cls, numerics: Any, **kwargs: Any) -> JointAttention:
        orders = tuple(o for o in (numerics.video_kv_order, numerics.audio_kv_order) if o)
        return cls(orders=orders + SELF_ORDERS, **kwargs)

    def __call__(self, q: Tensor, segments: Sequence[Segment]) -> Tensor:
        names = [name for name, _, _ in segments]
        if self.orders:
            check_order(names, self.orders)
        if self.self_replay:
            segments = [
                (n, k.detach(), v.detach()) if n in self.frozen else (n, k, v)
                for n, k, v in segments
            ]
        k, v = concat_segments(segments)
        if q.ndim != 3 or q.shape[1:] != k.shape[1:]:
            raise ValueError(f"q {tuple(q.shape)} does not match KV {tuple(k.shape)}")
        if q.shape[-1] != HEAD_DIM:
            raise ValueError(f"Vidu S3 attention is head_dim {HEAD_DIM} only")
        self.calls += 1
        if self.backend == "golden":
            if self.placement is not None:
                raise ValueError("the eager golden has no batched entry; use backend='fa4'")
            return ops.attention(q, k, v)
        if self.backend != "fa4":
            raise ValueError(f"unknown joint attention backend {self.backend!r}")
        return fa4_attention(q, k, v, placement=self.placement)


@contextlib.contextmanager
def single_cta_forward() -> Iterator[None]:
    """Pin FA4's SM100 forward to 1-CTA MMA for the duration of a launch.

    FA4 switches the non-causal SM100 forward to 2-CTA instructions once
    ``seqlen_q > 2 * tile_m``; the two schedules round differently, so a row's
    bytes would depend on how many query rows share the launch. The backward
    schedule (2-CTA at head_dim 128 whatever the shape) is left alone. The
    switch is FA4's own module flag, read at call time.
    """
    import importlib

    utils: Any = importlib.import_module(fa4_core().api_source.rsplit(".", 1)[0] + ".utils")
    if not isinstance(getattr(utils, "_fa_disable_2cta_enabled", None), bool):
        raise RuntimeError("FA4 build has no 2-CTA switch; cannot pin the forward schedule")
    previous = utils._fa_disable_2cta_enabled
    utils._fa_disable_2cta_enabled = True
    try:
        yield
    finally:
        utils._fa_disable_2cta_enabled = previous


def fa4_attention(
    q: Tensor, k: Tensor, v: Tensor, *, placement: BatchPlacement | None = None
) -> Tensor:
    """``[T, H, 128]`` BF16 non-causal attention on the strict FA4 core (autograd to Q/K/V)."""
    for name, t in (("q", q), ("k", k), ("v", v)):
        if t.dtype != torch.bfloat16 or not t.is_cuda:
            raise ValueError(f"strict joint attention takes BF16 CUDA tensors ({name})")
    if placement is None:
        qb, kb, vb, slot = q[None], k[None], v[None], 0
    else:
        qb, kb, vb = placement.stack(q, k, v)
        slot = placement.slot
    core = fa4_core()
    with single_cta_forward():
        result = core.forward_bshd_with_lse(
            qb.contiguous(), kb.contiguous(), vb.contiguous(), causal=False, scale=SCALE
        )
    return result.out[slot]


def readback() -> dict[str, Any]:
    """Provenance of the strict path, for gate reports."""
    c = fa4_core()
    return {
        "contract": CONTRACT,
        "backend": c.backend_id,
        "api_source": c.api_source,
        "package_version": c.package_version,
        "num_splits": c.num_splits,
        "deterministic_backward": c.deterministic_backward,
        "forward_2cta": False,
        "scale": SCALE,
    }
