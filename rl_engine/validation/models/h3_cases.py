# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Deterministic MiniMax-H3 (RFC #420) test inputs shared by tests and scripts."""

from __future__ import annotations

import torch

from rl_engine.models.minimax_h3 import packed_layout as pl


def h3_timesteps(num: int, *, seed: int = 0, device: str = "cuda") -> torch.Tensor:
    """Return seeded FP32 timesteps of shape ``(num,)`` on ``device``.

    Requires positive ``num``; the first value is 0 and the last is 1 when
    ``num > 1``, with all remaining values sampled uniformly in [0, 1].
    """

    generator = torch.Generator(device="cpu").manual_seed(seed)
    t = torch.rand(num, generator=generator)
    t[0] = 0.0
    if num > 1:
        t[-1] = 1.0
    return t.to(device)


def h3_packed_layout(
    seq_len: int, num_timesteps: int, *, seed: int = 0, device: str = "cuda"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return seeded int64 timestep indices and modality tags, each shape ``(seq_len,)``.

    Each row independently samples a timestep in ``[0, num_timesteps)`` and
    a video/text/audio tag in ``[0, 3)``. The first three rows cover all tags
    when available; both tensors are returned on ``device``.
    """

    generator = torch.Generator(device="cpu").manual_seed(seed)
    token_tags = torch.randint(0, 3, (seq_len,), generator=generator)
    timestep_indices = torch.randint(0, num_timesteps, (seq_len,), generator=generator)
    token_tags[: min(3, seq_len)] = torch.arange(min(3, seq_len))
    return timestep_indices.to(device), token_tags.to(device)


def h3_block_layout(
    seq_len: int, num_timesteps: int, *, seed: int = 0, device: str = "cuda"
) -> tuple[torch.Tensor, torch.Tensor]:
    """(timestep_indices, token_tags) for block-structured packing, as H3 packs requests.

    Each timestep owns one contiguous run of text, video and audio blocks (about
    5% / 80% / 15% of its tokens), so table rows form contiguous position runs.
    ``h3_packed_layout`` is the interleaved stress case.
    """

    if not 1 <= num_timesteps <= seq_len:
        raise ValueError(
            f"num_timesteps must be in [1, seq_len={seq_len}] (every timestep owns at least one "
            f"row); got {num_timesteps}"
        )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    cuts = torch.sort(torch.randperm(seq_len - 1, generator=generator)[: num_timesteps - 1] + 1)
    edges = [0, *cuts.values.tolist(), seq_len]
    timestep_indices = torch.empty(seq_len, dtype=torch.long)
    token_tags = torch.empty(seq_len, dtype=torch.long)
    for t, (lo, hi) in enumerate(zip(edges, edges[1:])):
        text, audio = (hi - lo) // 20, (hi - lo) * 3 // 20
        timestep_indices[lo:hi] = t
        token_tags[lo:hi] = 0  # video
        token_tags[lo : lo + text] = 1
        token_tags[hi - audio : hi] = 2
    return timestep_indices.to(device), token_tags.to(device)


_spatial_grid = pl.spatial_position_grid  # the H3-Image position test reads it from here


def h3_fl2va_layout(
    *,
    num_text_tokens: int,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    num_audio_latents: int,
    device: str = "cuda",
) -> dict[str, torch.Tensor]:
    """Packed text/audio/video rows of a text-only FL2VA request, laid out as diffusers packs them.

    Replays ``position_ids``/``token_tags`` of the pinned pipeline's FL2VA
    layout step (no keyframe anchors): text rows on the time axis at their row
    index, channel-major audio rows pinned to the width extremes, then the video
    frames on the non-uniform ``5/3 * (1, 4, 4, 4, 4)`` clock. ``position_ids``
    is ``(S, 3)`` float64 as the pipeline makes it; the rotary module casts it.
    ``timestep_indices`` puts text on table row 0 and the generated media on
    row 1, a two-timestep stand-in for the conditioning rows.
    """

    _, patch_h, patch_w = pl.PATCH_SIZE
    rows_per_frame = (latent_height // patch_h) * (latent_width // patch_w)
    num_audio_rows = num_audio_latents * pl.AUDIO_CHANNELS
    num_video_rows = num_latent_frames * rows_per_frame
    seq_len = num_text_tokens + num_audio_rows + num_video_rows
    audio_start = num_text_tokens
    video_start = audio_start + num_audio_rows

    position_ids = torch.zeros(seq_len, 3, dtype=torch.float64)
    position_ids[:num_text_tokens, 0] = torch.arange(num_text_tokens, dtype=torch.float64)
    frame_grid, width_grid = pl.frame_position_grid(latent_height, latent_width)
    text_end = float(num_text_tokens)
    audio_rows = slice(audio_start, video_start)
    pl.fill_audio_positions(position_ids, audio_rows, num_audio_latents, text_end, width_grid)
    video = torch.empty(num_latent_frames, rows_per_frame, 3, dtype=torch.float64)
    video[:, :, 0] = pl.temporal_position_grid(num_latent_frames, text_end)[:, None]
    video[:, :, 1:] = frame_grid[None]
    position_ids[video_start:] = video.reshape(-1, 3)

    token_tags = torch.full((seq_len,), pl.VIDEO_TAG, dtype=torch.long)
    token_tags[:num_text_tokens] = pl.TEXT_TAG
    token_tags[audio_rows] = pl.AUDIO_TAG
    timestep_indices = torch.ones(seq_len, dtype=torch.long)
    timestep_indices[:num_text_tokens] = 0
    return {
        "position_ids": position_ids.to(device),
        "token_tags": token_tags.to(device),
        "timestep_indices": timestep_indices.to(device),
    }


# Named FL2VA layouts for the one-block replay: (text, latent frames, latent H, latent W, audio).
H3_BLOCK_LAYOUTS = {
    # 32 + 2*20 + 2*(8*12) = 264 rows: the CI-sized case.
    "tiny": dict(
        num_text_tokens=32,
        num_latent_frames=2,
        latent_height=16,
        latent_width=24,
        num_audio_latents=20,
    ),
    # 77 + 2*40 + 3*(16*16) = 925 rows: a non-power-of-two, three-frame case.
    "small": dict(
        num_text_tokens=77,
        num_latent_frames=3,
        latent_height=32,
        latent_width=32,
        num_audio_latents=40,
    ),
    # 120 + 2*80 + 5*(18*32) = 3160 rows: a 16:9 five-frame case.
    "medium": dict(
        num_text_tokens=120,
        num_latent_frames=5,
        latent_height=36,
        latent_width=64,
        num_audio_latents=80,
    ),
}
