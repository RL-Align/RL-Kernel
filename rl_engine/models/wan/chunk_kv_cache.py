# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""K/V cache of a Streaming Wan rollout (RFC #1354 row 07).

A chunk runs once per denoising step and once more on its clean latents at timestep 0. Only the K/V
of the timestep-0 pass become history. They may overwrite those of a denoising step.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from rl_engine.models.wan.stream_record import CacheEntry


@dataclass(frozen=True)
class CacheRule:
    """How K is stored and which history a chunk reads."""

    rotated: bool  # whether K is stored after the rotation
    max_frames: int | None = None  # a longer history is cut to its first frame and the last ones

    def frames(self, start_frame: int) -> tuple[int, ...]:
        """History frames that the chunk at ``start_frame`` reads."""
        if self.max_frames is None or start_frame <= self.max_frames:
            return tuple(range(start_frame))
        return (0, *range(start_frame - self.max_frames + 1, start_frame))


SELF_FORCING = CacheRule(rotated=True)
TEMPACT = CacheRule(rotated=False, max_frames=9)


class ChunkKVCache:
    """K/V of the latent frames of a stream, for every block.

    ``storage`` is ``[blocks, 2, pages, page_size, heads, head_dim]``, K before V. Row ``i`` of
    ``page_table`` lists the pages of batch entry ``i``. Contiguous storage is one page per entry.
    """

    def __init__(
        self,
        rule: CacheRule,
        storage: Tensor,
        page_table: Tensor,
        *,
        frame_tokens: int,
        adapter_version: str | None,
    ) -> None:
        self.rule = rule
        self.storage = storage
        self.page_table = page_table
        self.frame_tokens = frame_tokens
        self.reset(adapter_version)

    def reset(self, adapter_version: str | None) -> None:
        """Forget all K/V, for a new stream or a new adapter."""
        self.adapter_version = adapter_version
        self._clean_frames = [0] * len(self.storage)
        self._text: dict[int, tuple[Hashable, tuple[Tensor, Tensor]]] = {}

    def _slots(self, frames: Sequence[int]) -> tuple[Tensor, Tensor]:
        """Page and offset of every token of these frames."""
        device, page_size = self.page_table.device, self.storage.shape[3]
        starts = torch.tensor(frames, dtype=torch.long, device=device) * self.frame_tokens
        tokens = (starts[:, None] + torch.arange(self.frame_tokens, device=device)).flatten()
        return self.page_table[:, tokens // page_size], tokens % page_size

    def write(
        self, block: int, start_frame: int, keys: Tensor, values: Tensor, *, clean: bool
    ) -> None:
        """Store the K/V ``[batch, tokens, heads, head_dim]`` of the chunk after the history.

        ``clean`` marks the timestep-0 pass, which makes the chunk history.
        """
        if start_frame != self._clean_frames[block]:
            raise ValueError(
                f"block {block}: the chunk at frame {start_frame} does not follow "
                f"the {self._clean_frames[block]} frames of the history"
            )
        frames = range(start_frame, start_frame + keys.shape[1] // self.frame_tokens)
        slots = self._slots(frames)
        for stored, kv in zip(self.storage[block], (keys, values), strict=True):
            stored[slots] = kv.detach()
        if clean:
            self._clean_frames[block] = frames.stop

    def read(self, block: int, start_frame: int) -> CacheEntry:
        """History of the chunk at ``start_frame``. The chunk takes the next positions."""
        if start_frame > self._clean_frames[block]:
            raise ValueError(f"block {block}: a chunk before {start_frame} had no timestep-0 pass")
        frames = self.rule.frames(start_frame)
        slots = self._slots(frames)
        keys, values = (stored[slots] for stored in self.storage[block])
        # K that is stored rotated keeps the positions of its frames.
        positions = frames if self.rule.rotated else tuple(range(len(frames)))
        return CacheEntry(frames, positions, self.rule.rotated, self.adapter_version, keys, values)

    def read_text(
        self, block: int, prompt_id: Hashable, compute: Callable[[], tuple[Tensor, Tensor]]
    ) -> tuple[Tensor, Tensor]:
        """K/V of the text, reused until the prompt changes or the cache is reset."""
        if block not in self._text or self._text[block][0] != prompt_id:
            self._text[block] = prompt_id, compute()
        return self._text[block][1]
