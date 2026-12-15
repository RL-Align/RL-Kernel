# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Streaming-rollout driver shared by the row 49 and row 50 ablations.

Wraps ``rl_engine.models.vidu_s3.streaming`` (tiny Avatar fixtures, golden eager kernels,
no grad) with the knobs the released runtime does not expose:

* geometry: ``sink_frames`` / ``cache_frames`` / ``chunk_frames`` / ``timesteps`` replaced
  on the numerics (:func:`make_cfg`); weights depend only on the model shapes, so every
  geometry shares one set of weights;
* a *shared per-frame noise stream*, so two geometries (or step tables) denoise the same
  frames from the same noise and their latents are comparable
  (:class:`StreamInputs`, the sealed generator is bypassed);
* ``kv_mode`` for the history RoPE (the released rule is ``released``):

  - ``released``: history K is (raw / un-roped) and re-roped at every use at *compacted*
    positions ``0..past-1``, the current chunk right after it;
  - ``cached_roped``: history K keeps the rotation of its commit time (what a cache of
    roped K stores): entries keep the compact position they had when committed, which goes
    stale once older chunks are evicted;
  - ``absolute``: re-rope at the absolute stream position, no compaction (a gap opens
    between the sink and the window after the first eviction);

* ``sink_clean``: the sink body chunk's t=0 re-run on the denoised latent (released) or not.

All three modes agree bit for bit until the first eviction (positions coincide), and the
modes act on video and audio history alike. Nothing here changes library code; the
position tables are swapped by temporarily wrapping ``streaming.avatar_positions``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import torch

from benchmarks.vidu_s3 import _ablation as A
from rl_engine.models.vidu_s3 import streaming as S
from rl_engine.models.vidu_s3.config import ViduS3Config
from rl_engine.reference.vidu_s3.block import GOLDEN, Kernels
from rl_engine.reference.vidu_s3.rope import RotaryPhases, temporal_rotary, video_rotary
from rl_engine.validation.models.vidu_s3_trajectory import EntryKey, Ledger

BF = torch.bfloat16
KV_MODES = ("released", "cached_roped", "absolute")


def make_cfg(
    variant: str,
    layers: int = 2,
    *,
    sink: int | None = None,
    cache: int | None = None,
    chunk: int | None = None,
    timesteps: tuple[float, ...] | None = None,
) -> ViduS3Config:
    """Tiny Avatar config with the released geometry unless overridden (validated)."""
    cfg = S.tiny_config(variant, layers)
    n = cfg.numerics
    n = replace(
        n,
        sink_frames=n.sink_frames if sink is None else sink,
        cache_frames=n.cache_frames if cache is None else cache,
        chunk_frames=n.chunk_frames if chunk is None else chunk,
        timesteps=n.timesteps if timesteps is None else tuple(timesteps),
    )
    return replace(cfg, numerics=n)


def geometry_for_chunk(chunk: int) -> tuple[int, int]:
    """``(sink, cache)`` frames for chunk length ``chunk``: head + one chunk, head + 6 chunks.

    chunk 3 gives the released Avatar 4 / 19.
    """
    return 1 + chunk, 1 + 6 * chunk


@dataclass
class StreamInputs:
    inputs: S.AvatarInputs
    noise: torch.Tensor  # [body_frames, tokens, C] fp32 per-frame noise
    chunk: int


def make_inputs(
    cfg: ViduS3Config,
    *,
    body_frames: int,
    chunk: int,
    grid: tuple[int, int] = (2, 3),
    seed: int = 0,
    audio_per_frame: int = 2,
    head_audio: int = 2,
    caption_tokens: int = 5,
    device: str = "cpu",
) -> StreamInputs:
    """Per-frame content (noise, audio) independent of ``chunk``; chunking only slices it."""
    if body_frames % chunk:
        raise ValueError("body frames must be a whole number of chunks")
    g = torch.Generator().manual_seed(seed * 7919 + 17)
    h, c = cfg.hidden_size, cfg.video_channels
    tokens = grid[0] * grid[1]

    def hidden(n: int) -> torch.Tensor:
        return torch.randn(n, h, generator=g).to(BF).to(device)

    head = torch.randn(tokens, c, generator=g).to(device)
    audio_all = hidden(head_audio + body_frames * audio_per_frame)
    caption = hidden(caption_tokens)
    grids = ((1, grid[0], grid[1]), (1, 1, 2))
    refs = S.References(
        [torch.randn(math.prod(s), c, generator=g).to(device) for s in grids], grids
    )
    noise = torch.randn(body_frames, tokens, c, generator=g).to(device)
    n_chunks = body_frames // chunk
    step = chunk * audio_per_frame
    audio = (audio_all[:head_audio],) + tuple(
        audio_all[head_audio + i * step : head_audio + (i + 1) * step] for i in range(n_chunks)
    )
    prompts: tuple[Any, ...] = (caption,) + (None,) * n_chunks
    references: tuple[Any, ...] = (refs,) * (n_chunks + 1)
    inputs = S.AvatarInputs(grid, head, audio, prompts, references, seed)
    return StreamInputs(inputs, noise, chunk)


# ----------------------------------------------------------------------------- session


class _Session(S._Session):
    def __init__(self, *args, kv_mode: str, noise: torch.Tensor, **kw):
        super().__init__(*args, **kw)
        if kv_mode not in KV_MODES:
            raise ValueError(f"kv_mode must be one of {KV_MODES}")
        self.kv_mode, self.noise_all, self.cursor = kv_mode, noise, 0
        self.commit_pos: dict[int, tuple[int, int]] = {}  # compact (video, audio) start at commit
        self.abs_pos: dict[int, tuple[int, int]] = {}  # absolute (video, audio) start
        self.abs_frames = self.abs_audio = 0

    def draw_noise(self, chunk: int) -> torch.Tensor:
        frames = self.cache.frames_of(chunk)
        noise = self.noise_all[self.cursor : self.cursor + frames].reshape(
            -1, self.noise_all.shape[-1]
        )
        self.cursor += frames
        if self.fx.cfg.numerics.noise_bf16_round:
            noise = noise.to(BF).float()
        self.ledger.record_noise(noise, chunk=chunk)
        return noise.to(self.fx.device)

    def commit(self, chunk: int, step: int, currents: list) -> None:
        self.commit_pos[chunk] = (self.cache.past_frames, self.cache.past_audio)
        self.abs_pos[chunk] = (self.abs_frames, self.abs_audio)
        frames, tokens = self.cache.frames_of(chunk), len(self.inputs.audio[chunk])
        super().commit(chunk, step, currents)
        self.abs_frames += frames
        self.abs_audio += tokens


def _cat(parts: list[RotaryPhases]) -> RotaryPhases:
    return RotaryPhases(
        torch.cat([p.cos for p in parts]), torch.cat([p.sin for p in parts]), parts[0].widths
    )


def _positions(sess: _Session, original):
    def fn(
        cfg,
        *,
        frames,
        grid,
        past_frames,
        past_audio,
        audio_tokens,
        reference_grids=(),
        device="cpu",
    ):
        pos = original(
            cfg,
            frames=frames,
            grid=grid,
            past_frames=past_frames,
            past_audio=past_audio,
            audio_tokens=audio_tokens,
            reference_grids=reference_grids,
            device=device,
        )
        mode = sess.kv_mode
        if mode == "released" or not sess.cache.entries:
            return pos
        d, rope = cfg.head_dim, cfg.numerics.rope_mode
        h, w = grid
        starts = sess.commit_pos if mode == "cached_roped" else sess.abs_pos
        vid, aud = [], []
        for e in sess.cache.entries:
            vs, au = starts[e.chunk]
            vid.append(video_rotary(((e.frames, h, w),), vs, d, device, mode=rope))
            aud.append(
                temporal_rotary(
                    au,
                    e.audio_tokens,
                    cfg.audio_rope_width,
                    device,
                    mode=rope,
                    interpolation=cfg.rope_interpolate_factor,
                )
            )
        new = {"history_video": _cat(vid), "history_audio": _cat(aud)}
        if mode == "absolute":
            new["video"] = video_rotary(((frames, h, w),), sess.abs_frames, d, device, mode=rope)
            new["audio"] = temporal_rotary(
                sess.abs_audio,
                audio_tokens,
                cfg.audio_rope_width,
                device,
                mode=rope,
                interpolation=cfg.rope_interpolate_factor,
            )
        return pos._replace(**new)

    return fn


# ----------------------------------------------------------------------------- stream


@dataclass
class StreamResult:
    ledger: Ledger
    latents: list[torch.Tensor]  # final latent per chunk (head first)
    evicted: list[int]
    steps: int  # len(timesteps) - 1: Euler evaluations per body chunk

    def body_latent(self) -> torch.Tensor:
        """All body-chunk latents as one ``[frames * tokens, C]`` tensor (fp64)."""
        return torch.cat([x.double() for x in self.latents[1:]])


def stream(
    fx: S.AvatarFixture,
    si: StreamInputs,
    *,
    kv_mode: str = "released",
    sink_clean: bool = True,
    kernels: Kernels = GOLDEN,
) -> StreamResult:
    ledger = Ledger("abl", keep=True)
    with torch.no_grad():
        sess = _Session(
            fx,
            si.inputs,
            kernels,
            ledger,
            record_layers=False,
            sink_clean=sink_clean,
            kv_mode=kv_mode,
            noise=si.noise,
        )
        original = S.avatar_positions
        S.avatar_positions = _positions(sess, original)  # type: ignore[assignment]
        try:
            latent, _ = sess.run_head()
            latents = [latent]
            for chunk in range(1, si.inputs.num_chunks):
                latent, _ = sess.evaluate_chunk(chunk, sess.draw_noise(chunk))
                latents.append(latent)
        finally:
            S.avatar_positions = original  # type: ignore[assignment]
    return StreamResult(
        ledger, latents, list(sess.cache.evicted), len(fx.cfg.numerics.timesteps) - 1
    )


def first_velocity(res: StreamResult, chunk: int) -> torch.Tensor:
    """Velocity of the first Euler evaluation (t = 1) of body chunk ``chunk``."""
    t = res.ledger.tensor(EntryKey(chunk, res.steps, -1, "video", "velocity"))
    assert t is not None
    return t


def compare_chunks(ref: StreamResult, got: StreamResult) -> dict[str, Any]:
    """Per-chunk velocity / latent drift of ``got`` from ``ref`` (same chunk geometry)."""
    rows = []
    for c in range(1, len(ref.latents)):
        rows.append(
            {
                "chunk": c,
                "velocity_rel_l2": A.rel_l2(first_velocity(got, c), first_velocity(ref, c)),
                "latent_rel_l2": A.rel_l2(got.latents[c], ref.latents[c]),
            }
        )
    bad = [r["chunk"] for r in rows if r["latent_rel_l2"] or r["velocity_rel_l2"]]
    lat = [r["latent_rel_l2"] for r in rows]
    return {
        "first_drift_chunk": bad[0] if bad else None,
        "final_latent_rel_l2": lat[-1],
        "max_latent_rel_l2": max(lat),
        "mean_latent_rel_l2": sum(lat) / len(lat),
        "final_velocity_rel_l2": rows[-1]["velocity_rel_l2"],
        "evicted": got.evicted,
        "per_chunk": rows,
    }
