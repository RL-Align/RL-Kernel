# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Block-causal chunk KV cache of the released Vidu S3 runtimes (RFC #1015 row 13).

One :class:`ChunkKV` per committed chunk (chunk 0 is the 1-frame head, every
later chunk ``chunk_frames`` frames). Per layer it stores exactly what the
released runtime keeps:

* Avatar Pro: ``(raw_k, v, raw_audio_k, audio_v)``, K *before* the QK norm, so
  every use re-norms and re-ropes it at compacted history positions;
* Avatar Mini: ``(k, v, audio_k, audio_v)``, K normed and un-roped;
* Editing: ``(k, v)``; sink chunks (``chunk_index < sink_frames``) store K
  already roped at their own, fixed positions, window chunks store the normed
  un-roped K, re-roped on every use at positions starting at ``sink_frames``
  (:meth:`BlockCausalKVCache.editing_history`).

Positions are compacted: history frames are ``0..past_frames-1`` whatever was
evicted, and the current chunk starts at ``past_frames``.

Eviction keeps the head and the sink chunks and drops the oldest window chunks
once the total exceeds ``cache_frames``. Avatar Pro spells the rule in frames
(``moe_backbone.forward_step``), Mini and Editing in chunks
(``cache[:sink_chunks] + cache[-window_chunks:]``); for whole chunks both keep
the same entries, and the cache reproduces each variant's own spelling.

Which evaluation commits a chunk is :meth:`commit_step`: the last Euler
evaluation (input ``t = timesteps[1]``, 0.75) or, for the sink-clean body
chunk(s), a ``t = 0`` re-run on the denoised latent. The head commits at t=0.

:class:`ConditionCache` holds the Avatar Pro caption KV (reused until a new
prompt) and reference KV (reused only for the same references object when the
request asks to cache references).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple

from torch import Tensor

from rl_engine.models.vidu_s3.config import ViduS3Numerics

Layout = Literal["avatar-pro", "avatar-mini", "editing"]
LayerKV = tuple[Tensor, ...]


class ChunkKV(NamedTuple):
    chunk: int
    frames: int
    audio_tokens: int
    layers: tuple[LayerKV, ...]
    commit_step: int
    roped: bool = False  # Editing sink entries store roped K


def layout_for(variant: str) -> Layout:
    if variant == "avatar-pro":
        return "avatar-pro"
    if variant == "avatar-mini":
        return "avatar-mini"
    if variant.startswith("editing"):
        return "editing"
    raise ValueError(f"unknown Vidu S3 variant {variant!r}")


@dataclass
class BlockCausalKVCache:
    numerics: ViduS3Numerics
    num_layers: int
    layout: Layout
    sink_clean: bool = True
    entries: list[ChunkKV] = field(default_factory=list)
    chunk_index: int = 0
    pending_head_video: tuple[tuple[Tensor, Tensor], ...] | None = None
    evicted: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        n = self.numerics
        if self.layout == "avatar-pro" and not n.history_stores_raw_k:
            raise ValueError("Avatar Pro history stores raw K")
        if self.layout == "avatar-mini" and n.history_stores_raw_k:
            raise ValueError("Avatar Mini history stores normed K")

    # ------------------------------------------------------------------ geometry
    @property
    def sink_chunks(self) -> int:
        return 1 + (self.numerics.sink_frames - 1) // self.numerics.chunk_frames

    @property
    def window_chunks(self) -> int:
        n = self.numerics
        return (n.cache_frames - n.sink_frames) // n.chunk_frames

    def frames_of(self, chunk: int) -> int:
        if self.layout == "editing":
            return 1
        return 1 if chunk == 0 else self.numerics.chunk_frames

    @property
    def past_frames(self) -> int:
        return sum(e.frames for e in self.entries)

    @property
    def past_audio(self) -> int:
        return sum(e.audio_tokens for e in self.entries)

    @property
    def kept_chunks(self) -> tuple[int, ...]:
        return tuple(e.chunk for e in self.entries)

    # ------------------------------------------------------------------ commit rules
    def is_clean_sink(self, chunk: int) -> bool:
        """Body chunk whose committed KV comes from a t=0 re-run on its denoised latent."""
        if self.layout == "editing" or not self.sink_clean or chunk == 0:
            return False
        return chunk <= (self.numerics.sink_frames - 1) // self.numerics.chunk_frames

    def commit_step(self, chunk: int) -> int:
        """Timestep index of the evaluation whose KV is committed for ``chunk``."""
        if self.layout == "editing":
            return 1  # every frame, the first included, is denoised: last evaluation commits
        if chunk == 0 or self.is_clean_sink(chunk):
            return 0
        return 1  # the last evaluation: input t = timesteps[1]

    def keep_indices(self, frames: Sequence[int]) -> list[int]:
        """Entries kept after appending; ``frames`` lists every entry, the new one last."""
        n = self.numerics
        if self.layout == "avatar-pro":
            total, start, keep = sum(frames), 0, []
            for i, count in enumerate(frames):
                if total > n.cache_frames and start >= n.sink_frames:
                    total -= count
                else:
                    keep.append(i)
                start += count
            return keep
        count = len(frames)
        if self.layout == "editing":
            sink, window = n.sink_frames, n.cache_frames - n.sink_frames
        else:
            sink, window = self.sink_chunks, self.window_chunks
        if count <= sink + window:
            return list(range(count))
        return list(range(sink)) + list(range(count - window, count))

    def commit(
        self,
        layers: Sequence[LayerKV],
        *,
        audio_tokens: int,
        commit_step: int,
        detach: bool = False,
    ) -> ChunkKV:
        """Append this chunk's KV, evict by the variant's rule, advance ``chunk_index``."""
        if len(layers) != self.num_layers:
            raise ValueError(f"expected {self.num_layers} layers, got {len(layers)}")
        width = 2 if self.layout == "editing" else 4
        if any(len(kv) != width for kv in layers):
            raise ValueError(f"{self.layout} layer KV holds {width} tensors")
        chunk = self.chunk_index
        stored = tuple(tuple(t.detach() if detach else t for t in kv) for kv in layers)
        roped = self.layout == "editing" and chunk < self.numerics.sink_frames
        entry = ChunkKV(chunk, self.frames_of(chunk), audio_tokens, stored, commit_step, roped)
        candidate = [*self.entries, entry]
        keep = self.keep_indices([e.frames for e in candidate])
        self.evicted += [e.chunk for i, e in enumerate(candidate) if i not in keep]
        self.entries = [candidate[i] for i in keep]
        self.chunk_index += 1
        return entry

    # ------------------------------------------------------------------ I0 renoise hook
    @property
    def head_swap_chunk(self) -> int:
        """Chunk before which a staged noisy head replaces the clean I0 video KV."""
        return 1 + (self.numerics.cache_frames - 1) // self.numerics.chunk_frames

    def stage_head_video(self, video_kv: Sequence[tuple[Tensor, Tensor]]) -> None:
        self.pending_head_video = tuple(video_kv)

    def before_chunk(self) -> None:
        """Apply the staged head swap once the rolling window has filled (released rule)."""
        if self.pending_head_video is None or self.chunk_index != self.head_swap_chunk:
            return
        head = self.entries[0]
        if head.chunk != 0:
            raise RuntimeError("head entry was evicted")
        layers = tuple((k, v, *kv[2:]) for (k, v), kv in zip(self.pending_head_video, head.layers))
        self.entries[0] = head._replace(layers=layers)
        self.pending_head_video = None

    # ------------------------------------------------------------------ reads
    def pro_history(self, layer: int) -> tuple[LayerKV, ...]:
        """Golden ``pro_avatar_block`` history: raw K, V, raw audio K, audio V per chunk."""
        if self.layout != "avatar-pro":
            raise ValueError("pro_history is the Avatar Pro layout")
        return tuple(e.layers[layer] for e in self.entries)

    def mini_video_history(self, layer: int) -> tuple[tuple[Tensor, Tensor], ...]:
        if self.layout != "avatar-mini":
            raise ValueError("mini_video_history is the Avatar Mini layout")
        return tuple((e.layers[layer][0], e.layers[layer][1]) for e in self.entries)

    def mini_audio_history(self, layer: int) -> tuple[tuple[Tensor, Tensor], ...]:
        if self.layout != "avatar-mini":
            raise ValueError("mini_audio_history is the Avatar Mini layout")
        return tuple((e.layers[layer][2], e.layers[layer][3]) for e in self.entries)

    def editing_history(
        self, layer: int, rotary: Callable[[Tensor, Any], Tensor], window_phases: Any
    ) -> tuple[list[Tensor], list[Tensor]]:
        """Sink K as stored (roped at fixed positions), window K re-roped at ``sink..past-1``.

        This is the Editing extension point: ``rotary`` is the variant's rotation
        (fused for Editing Pro) and ``window_phases`` the table built for
        ``max(0, past_frames - sink_frames)`` frames starting at ``sink_frames``.
        """
        if self.layout != "editing":
            raise ValueError("editing_history is the Editing layout")
        sink = self.numerics.sink_frames
        keys = [e.layers[layer][0] for e in self.entries[:sink]]
        values = [e.layers[layer][1] for e in self.entries[:sink]]
        window = self.entries[sink:]
        if window:
            import torch

            keys.append(rotary(torch.cat([e.layers[layer][0] for e in window]), window_phases))
            values.append(torch.cat([e.layers[layer][1] for e in window]))
        return keys, values


@dataclass
class ConditionCache:
    """Avatar Pro caption / reference KV caches (per layer)."""

    prompt_key: Any = None
    caption: list[tuple[Tensor, Tensor]] | None = None
    references: Any = None
    reference: list[tuple[Tensor, Tensor]] | None = None
    # Row 27 evidence: how often the reference KV was reused, rebuilt, or dropped.
    reference_hits: int = 0
    reference_stores: int = 0
    reference_drops: int = 0

    def caption_kv(self, prompt_key: Any) -> list[tuple[Tensor, Tensor]] | None:
        """Cached caption KV for ``prompt_key``; a different prompt invalidates the cache."""
        if self.caption is not None and prompt_key == self.prompt_key:
            return self.caption
        self.prompt_key, self.caption = prompt_key, None
        return None

    def store_caption(self, prompt_key: Any, kv: Sequence[tuple[Tensor, Tensor]]) -> None:
        self.prompt_key, self.caption = prompt_key, list(kv)

    def reference_kv(self, references: Any, cache: bool) -> list[tuple[Tensor, Tensor]] | None:
        """Reused only for the very same references object while caching is requested."""
        if cache and self.reference is not None and references is self.references:
            self.reference_hits += 1
            return self.reference
        if self.reference is not None:
            self.reference_drops += 1  # a reference update (or caching off) invalidates
        self.references, self.reference = None, None
        return None

    def store_references(self, references: Any, kv: Sequence[tuple[Tensor, Tensor]]) -> None:
        self.references, self.reference = references, list(kv)
        self.reference_stores += 1
