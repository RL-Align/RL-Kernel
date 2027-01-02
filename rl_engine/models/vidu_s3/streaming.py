# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Vidu S3 Avatar streaming rollout and windowed training replay (RFC #1015 row 14).

The released runtime only does inference; the replay contract is ours.

**Rollout** (:func:`rollout`): no-grad, chunk by chunk with the block-causal
cache (:mod:`.kv_cache`). Chunk 0 is the clean head frame evaluated at t=0.
Every body chunk draws its noise from the sealed CPU generator and runs the
Euler loop over the configured timesteps from 1 down to 0 (Avatar:
``1 -> .953125 -> .75 -> 0``). The committed KV is the one of the last
evaluation (input t=.75), or, for the sink-clean body chunk, of a t=0 re-run on
the denoised latent. Avatar Pro evaluates the caption/audio/reference streams
inside every evaluation (caption and, on request, reference KV cached); Mini
computes them once per chunk at t=0 (``conditions_once_per_chunk``).

**Replay** (:func:`replay`) of chunk window ``[a, b]``:

* the prefix KV is *recomputed* from the committed latents the rollout
  exported (one evaluation per prefix chunk at its commit step, applying the
  same eviction), never copied from the rollout;
* window chunks re-draw the same noise from the same seed (prefix draws are
  consumed and discarded) and re-run every Euler evaluation with grad enabled;
  committed window KV is stored detached, and with a ``JointAttention`` in
  ``self_replay`` mode the history / caption / reference segments are detached
  inside attention, so gradients reach only the evaluated chunk's Q/K/V.

**History once per chunk.** Every evaluation of a chunk reads the same history: the
committed KV and its positions change only at a commit or a head swap. The normed and
roped history K (and the phase tables) are therefore built once per chunk and reused by
its later evaluations. That holds where the history carries no gradient, i.e. without
grad or with ``self_replay``; otherwise each evaluation rebuilds it. The bytes are the
same either way (``cache_history=False`` switches the reuse off).

Both paths write a :class:`~rl_engine.validation.models.vidu_s3_trajectory.Ledger`;
:func:`parity_report` compares every window entry plus the recomputed prefix
KV and the noise draws, and reports the first drift.

Fixtures are functional: per-layer weight dicts with the checkpoint key names
(:func:`~rl_engine.reference.vidu_s3.block.random_block_weights` or a real slice
from :func:`~rl_engine.models.vidu_s3.loader.load_block`) plus the global
embed / final / timestep weights. Caption and audio enter as hidden states (the
text encoder and audio embed are out of scope); video and reference latents go
through ``patch_embed``.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import torch
from torch import Tensor

from rl_engine.models.vidu_s3.config import ViduS3Config
from rl_engine.models.vidu_s3.cuda_graph import GraphCache
from rl_engine.models.vidu_s3.kv_cache import BlockCausalKVCache, ConditionCache, layout_for
from rl_engine.models.vidu_s3.references import check_references
from rl_engine.reference.vidu_s3 import ops
from rl_engine.reference.vidu_s3.block import (
    GOLDEN,
    AvatarPositions,
    Kernels,
    ReadyHistory,
    avatar_positions,
    editing_positions,
    editing_reference_positions,
    final_layer,
    fused_rotary,
    mini_avatar_block,
    mini_avatar_conditions,
    mini_editing_block,
    mini_editing_prefill,
    modulation_tables,
    patch_embed,
    pro_avatar_block,
    pro_editing_block,
    pro_editing_prefill,
    pro_editing_source,
    random_block_weights,
    ready_mini_history,
    ready_pro_history,
    timestep_embeddings,
)
from rl_engine.validation.models.vidu_s3_trajectory import EntryKey, Ledger, gate_report

BF = torch.bfloat16
Weights = Mapping[str, Tensor]

# Embed and head weights a replay's loss reaches. The audio embed feeds the loss only through
# KV segments that Self-Replay detaches, so it has no gradient there.
GLOBAL_GRAD_NAMES = (
    "patch_embed.0.weight",
    "patch_embed.0.bias",
    "patch_embed.1.weight",
    "final_layer.linear.weight",
    "final_layer.linear.bias",
)


# ----------------------------------------------------------------------------- fixtures


def tiny_config(variant: str, layers: int = 2) -> ViduS3Config:
    """Small geometry (hidden 256, 2 heads of 128, 8 experts top-2 for Pro).

    The Editing variants have no audio stream and no reference table.
    """
    kw: dict[str, Any] = dict(
        variant=variant,
        hidden_size=256,
        num_attention_heads=2,
        num_layers=layers,
    )
    if variant.startswith("avatar"):
        kw.update(
            reference_embeddings=8,
            dac_channels=64,
            speech_channels=768,
            rope_interpolate_factor=25 / 3,
        )
    if variant.endswith("pro"):
        kw.update(
            ffn_hidden_size=512,
            condition_ffn_hidden_size=384,
            num_experts=8,
            expert_hidden_size=64,
            top_k=2,
        )
    else:
        kw.update(ffn_hidden_size=320)
    return ViduS3Config(**kw)


def strict_moe_geometry(cfg: ViduS3Config) -> ViduS3Config:
    """``cfg`` at the smallest size the strict MoE takes: 32 experts, top-8, width 2048."""
    return replace(cfg, hidden_size=2048, num_attention_heads=16, num_experts=32, top_k=8)


def global_weight_shapes(cfg: ViduS3Config) -> dict[str, tuple[int, ...]]:
    h, c = cfg.hidden_size, cfg.video_channels
    a = cfg.dac_channels + cfg.speech_channels
    # The audio embed comes last: the draws of the others do not move.
    audio = {"a_embed.0.weight": (h, a), "a_embed.0.bias": (h,), "a_embed.1.weight": (h,)}
    return {
        "patch_embed.0.weight": (h, c),
        "patch_embed.0.bias": (h,),
        "patch_embed.1.weight": (h,),
        "final_layer.linear.weight": (c, h),
        "final_layer.linear.bias": (c,),
        "final_layer.adaln_modulation.1.weight": (h, h),
        "final_layer.adaln_modulation.1.bias": (h,),
        "timestep_embed.linear1.weight": (h, 256),
        "timestep_embed.linear1.bias": (h,),
        "timestep_embed.linear2.weight": (h, h),
        "timestep_embed.linear2.bias": (h,),
        **(audio if a else {}),
    }


def random_global_weights(
    cfg: ViduS3Config, *, seed: int, device: torch.device | str = "cpu"
) -> dict[str, Tensor]:
    """Synthetic embed / final / timestep weights (no released information)."""
    g = torch.Generator(device="cpu").manual_seed(seed * 1000 + 999)
    out = {}
    for name, shape in global_weight_shapes(cfg).items():
        if name.endswith("embed.1.weight"):
            t = 1 + 0.02 * torch.randn(shape, generator=g)
        elif name.endswith("bias"):
            t = 0.02 * torch.randn(shape, generator=g)
        elif "adaln_modulation" in name:
            t = 0.02 * torch.randn(shape, generator=g)
        else:
            t = torch.randn(shape, generator=g) / math.sqrt(shape[-1])
        out[name] = t.to(BF).to(device)
    return out


def trainable_globals(globals_: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """``globals_`` with fresh leaves for the embed and velocity-head weights."""
    return {
        k: t.detach().clone().requires_grad_(True) if k in GLOBAL_GRAD_NAMES else t
        for k, t in globals_.items()
    }


@dataclass
class AvatarFixture:
    cfg: ViduS3Config
    layer_ids: tuple[int, ...]
    blocks: tuple[dict[str, Tensor], ...]
    globals: dict[str, Tensor]
    tables: tuple[dict[str, Tensor], ...]
    final_scale: Tensor
    device: torch.device
    # Optional per-layer placement (Pro only): block ``i`` and its tables live on
    # ``layer_devices[i]`` and the activations move there before the block runs. Every block is
    # still computed on one device with the single-GPU arithmetic, so the bytes do not change;
    # it is how a 266 GB Pro backbone fits on several cards for the row 54 gate.
    layer_devices: tuple[torch.device, ...] | None = None

    @property
    def is_pro(self) -> bool:
        return self.cfg.is_pro

    @property
    def session_type(self) -> type[_Session]:
        """The forward that runs this fixture (the TP fixture brings its own)."""
        return _Session

    def trainable(self, *, embed_head: bool = False) -> AvatarFixture:
        """Copy whose float block weights require grad (the replay's training view).

        AdaLN weights stay frozen: the forward reads ``tables``, precomputed from them.
        ``embed_head`` also trains the patch embed and the velocity head.
        """
        blocks = tuple(
            {
                k: (
                    t.detach().clone().requires_grad_(True)
                    if t.is_floating_point() and "adamod" not in k
                    else t
                )
                for k, t in w.items()
            }
            for w in self.blocks
        )
        return AvatarFixture(
            self.cfg,
            self.layer_ids,
            blocks,
            trainable_globals(self.globals) if embed_head else self.globals,
            self.tables,
            self.final_scale,
            self.device,
            self.layer_devices,
        )


def build_fixture(
    cfg: ViduS3Config,
    blocks: Sequence[dict[str, Tensor]],
    globals_: dict[str, Tensor],
    *,
    layer_ids: Sequence[int] | None = None,
    device: torch.device | str = "cpu",
    layer_devices: Sequence[torch.device | str] | None = None,
) -> AvatarFixture:
    """Precompute timestep embeddings and AdaLN tables on CPU (``precompute_adaln``).

    ``layer_devices`` (one per block) places each block and its tables on its own device;
    ``device`` then holds the globals, the final scale and the conditioning inputs.
    """
    device = torch.device(device)
    ids = tuple(range(len(blocks))) if layer_ids is None else tuple(layer_ids)
    placed = None if layer_devices is None else tuple(torch.device(d) for d in layer_devices)
    if placed is not None and len(placed) != len(ids):
        raise ValueError(f"{len(placed)} layer devices for {len(ids)} blocks")
    cpu_globals = {k: v.detach().cpu() for k, v in globals_.items()}
    emb = timestep_embeddings(cfg, cpu_globals, cfg.numerics.timesteps)
    tables = []
    for n, (layer, w) in enumerate(zip(ids, blocks)):
        cpu_w = {k: v.detach().cpu() for k, v in w.items() if "adamod" in k}
        t = modulation_tables(cfg, cpu_w, emb, last=layer == cfg.num_layers - 1)
        tdev = device if placed is None else placed[n]
        tables.append({k: v.to(tdev) for k, v in t.items()})
    final_scale = ops.final_scale_table(
        emb,
        cpu_globals["final_layer.adaln_modulation.1.weight"],
        cpu_globals["final_layer.adaln_modulation.1.bias"],
    ).to(device)
    return AvatarFixture(
        cfg,
        ids,
        tuple(
            {k: v.to(device if placed is None else placed[n]) for k, v in w.items()}
            for n, w in enumerate(blocks)
        ),
        {k: v.to(device) for k, v in globals_.items()},
        tuple(tables),
        final_scale,
        device,
        placed,
    )


def random_fixture(
    cfg: ViduS3Config, *, seed: int = 0, device: torch.device | str = "cpu"
) -> AvatarFixture:
    blocks = [random_block_weights(cfg, i, seed=seed) for i in range(cfg.num_layers)]
    return build_fixture(cfg, blocks, random_global_weights(cfg, seed=seed), device=device)


class References:
    """A references object; caches key on its identity (``request.references is ...``)."""

    def __init__(self, latents: Sequence[Tensor], grids: Sequence[tuple[int, int, int]]):
        if len(latents) != len(grids):
            raise ValueError("one grid per reference latent")
        self.latents = tuple(latents)
        self.grids = tuple(grids)


@dataclass
class AvatarInputs:
    """Per-chunk conditioning of one streaming session (chunk 0 = head)."""

    grid: tuple[int, int]
    head: Tensor  # [h*w, C] fp32 clean head latent
    audio: tuple[Tensor, ...]  # per chunk [A_c, hidden] bf16 audio hidden states, or features
    prompts: tuple[Tensor | None, ...]  # per chunk caption hidden, None = keep the last
    references: tuple[References | None, ...]  # per chunk references object
    seed: int
    cache_references: bool = True
    # ``audio`` holds [A_c, dac + speech] features and the session runs the audio embed.
    audio_features: bool = False

    @property
    def num_chunks(self) -> int:
        return len(self.audio)

    def prompt_at(self, chunk: int) -> tuple[int, Tensor]:
        """(index of the chunk that set the prompt, caption hidden) in force at ``chunk``."""
        for c in range(chunk, -1, -1):
            p = self.prompts[c]
            if p is not None:
                return c, p
        raise ValueError("chunk 0 must carry a prompt")


def random_inputs(
    cfg: ViduS3Config,
    *,
    chunks: int,
    grid: tuple[int, int] = (2, 3),
    seed: int = 0,
    head_audio: int = 2,
    body_audio: int = 5,
    caption_tokens: int = 5,
    prompt_changes: Sequence[int] = (),
    reference_changes: Sequence[int] = (),
    with_references: bool = True,
    num_references: int = 2,
    cache_references: bool = True,
    audio_features: bool = False,
    device: torch.device | str = "cpu",
) -> AvatarInputs:
    """``chunks`` body chunks after the head; prompts / references may change at given chunks.

    ``num_references`` images (own H/W grids, ids ``1..num_references``) are in force from the head.
    """
    if any(not 1 <= i <= chunks for i in (*prompt_changes, *reference_changes)):
        raise ValueError("prompt / reference changes must name body chunks 1..chunks")
    g = torch.Generator(device="cpu").manual_seed(seed * 7919 + 17)
    h, c = cfg.hidden_size, cfg.video_channels
    tokens = grid[0] * grid[1]

    audio_width = cfg.dac_channels + cfg.speech_channels if audio_features else h

    def hidden(n: int, width: int = h) -> Tensor:
        return torch.randn(n, width, generator=g).to(BF).to(device)

    def refs() -> References:
        shapes = ((1, *grid), (1, 1, 2), (1, 2, 2), (1, 1, 1), (1, 2, 1), (1, 3, 1), (1, 1, 3))
        grids = tuple(shapes[i % len(shapes)] for i in range(num_references))
        lat = [torch.randn(math.prod(s), c, generator=g).to(device) for s in grids]
        return References(lat, grids)

    head = torch.randn(tokens, c, generator=g).to(device)
    audio = tuple(
        hidden(head_audio if i == 0 else body_audio, audio_width) for i in range(chunks + 1)
    )
    prompts: list[Tensor | None] = [None] * (chunks + 1)
    prompts[0] = hidden(caption_tokens)
    for i in prompt_changes:
        prompts[i] = hidden(caption_tokens + 1)
    references: list[References | None] = [None] * (chunks + 1)
    if with_references:
        current = refs()
        for i in range(chunks + 1):
            if i in reference_changes:
                current = refs()
            references[i] = current
    return AvatarInputs(
        grid,
        head,
        audio,
        tuple(prompts),
        tuple(references),
        seed,
        cache_references,
        audio_features,
    )


@dataclass
class EditingInputs:
    """One Editing session: source frames, one or two references, one caption.

    Chunk ``t`` is one target frame; ``source[t]`` is its frame-aligned in-context
    source frame (``[h*w, C]``, the released runtime feeds frame ``t`` of the source
    video, or its only frame when the source is a single image).
    """

    grid: tuple[int, int]
    source: tuple[Tensor, ...]
    references: References
    caption: Tensor  # [L, hidden] bf16 caption hidden states
    seed: int

    @property
    def num_chunks(self) -> int:
        return len(self.source)


def random_editing_inputs(
    cfg: ViduS3Config,
    *,
    chunks: int,
    grid: tuple[int, int] = (2, 3),
    seed: int = 0,
    references: int = 2,
    caption_tokens: int = 5,
    device: torch.device | str = "cpu",
) -> EditingInputs:
    """Synthetic Editing session; reference grids differ per image (own H/W)."""
    if not 1 <= references <= 2:
        raise ValueError("Editing takes one or two reference images")
    g = torch.Generator(device="cpu").manual_seed(seed * 7919 + 29)
    h, c = cfg.hidden_size, cfg.video_channels
    grids = [(1, grid[0], grid[1]), (1, 1, 2)][:references]
    lat = [torch.randn(math.prod(s), c, generator=g).to(device) for s in grids]
    source = tuple(torch.randn(grid[0] * grid[1], c, generator=g).to(device) for _ in range(chunks))
    caption = torch.randn(caption_tokens, h, generator=g).to(BF).to(device)
    return EditingInputs(grid, source, References(lat, grids), caption, seed)


# ----------------------------------------------------------------------------- trace


@dataclass
class ChunkTrace:
    chunk: int
    commit_step: int
    committed_latent: Tensor  # the evaluation input whose KV was committed
    adapter_version: int | None = None  # adapter that generated the chunk (set by the provider)


@dataclass
class RolloutResult:
    ledger: Ledger
    trace: list[ChunkTrace]
    latents: list[Tensor]  # final latent per chunk (head = its clean latent)
    evicted: list[int]
    condition_stats: dict[str, int] = field(default_factory=dict)
    cache: BlockCausalKVCache | None = None  # final KV window (identity evidence, row 07)


@dataclass
class ReplayResult:
    ledger: Ledger
    velocities: list[Tensor] = field(default_factory=list)  # window velocities (with grad)
    condition_stats: dict[str, int] = field(default_factory=dict)
    trace: list[ChunkTrace] = field(default_factory=list)  # window chunks as this replay ran them


# ----------------------------------------------------------------------------- shared engine


def _on_device(device: torch.device) -> contextlib.AbstractContextManager[Any]:
    """Make ``device`` current: kernels that launch on the current card need it."""
    return torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()


class _Layers:
    """The layers of a fixture and where they run: no stream state, so a CUDA Graph can keep one.

    One device per block here; the TP session keeps token slices and local heads instead.
    """

    def __init__(self, fx: AvatarFixture, kernels: Kernels):
        self.fx, self.kernels = fx, kernels

    def _shard(self, t: Tensor) -> Tensor:
        """The tokens of a full stream that this process holds."""
        return t

    def _whole(self, t: Tensor, total: int) -> Tensor:
        """The full ``[total, ...]`` stream of a :meth:`_shard` slice."""
        return t

    def _layer_device(self, i: int) -> torch.device:
        fx = self.fx
        return fx.device if fx.layer_devices is None else fx.layer_devices[i]

    def _avatar_block(self, i: int, *streams: Any, totals: Sequence[int], **kv: Any) -> Any:
        del totals
        fx = self.fx
        return pro_avatar_block(
            fx.cfg,
            fx.blocks[i],
            fx.layer_ids[i],
            fx.tables[i],
            *streams,
            **kv,
            kernels=self.kernels,
        )

    def _editing_prefill(self, i: int, refs: Tensor, caption: Tensor, pos: Any) -> Any:
        fx = self.fx
        return pro_editing_prefill(
            fx.cfg,
            fx.blocks[i],
            fx.layer_ids[i],
            fx.tables[i],
            refs,
            caption,
            pos,
            kernels=self.kernels,
        )

    def _editing_source(self, i: int, source: Tensor, pos: Any) -> Any:
        fx = self.fx
        return pro_editing_source(
            fx.cfg, fx.blocks[i], fx.layer_ids[i], fx.tables[i], source, pos, kernels=self.kernels
        )

    def _editing_target(self, i: int, *args: Any, cache_sink: bool) -> Any:
        fx = self.fx
        return pro_editing_block(
            fx.cfg,
            fx.blocks[i],
            fx.layer_ids[i],
            fx.tables[i],
            *args,
            cache_sink=cache_sink,
            kernels=self.kernels,
        )

    def _trace_at(self, chunk: int, step: int, layer: int) -> None:
        """Announce the block about to run to the operator trace (row 04), if there is one."""
        if self.kernels.trace is not None:
            self.kernels.trace.at(chunk, step, layer)

    def _run_pro(
        self, args: Any, chunk: int, step: int, pos: Mapping[torch.device, Any], seen: Any
    ) -> Any:
        """All Pro Avatar layers of one evaluation, a pure function of ``args``.

        ``pos`` holds the phase tables per device; ``seen(layer, stream, tokens)`` gets every
        hidden state. Returns the fp32 velocity and the current, new caption and new reference KV.
        """
        fx, cfg = self.fx, self.fx.cfg
        video, audio, ref_tokens, caption, history, caption_kv, reference_kv = args
        x = patch_embed(cfg, fx.globals, video.to(BF), kernels=self.kernels)
        refs = ref_tokens if ref_tokens is not None else x[:0]
        currents: list[tuple[Tensor, Tensor, Tensor, Tensor]] = []
        new_caption: list[tuple[Tensor, Tensor]] = []
        new_refs: list[tuple[Tensor, Tensor]] = []
        totals = (len(x), len(audio), 0 if caption is None else len(caption), len(refs))
        x, audio, refs = self._shard(x), self._shard(audio), self._shard(refs)
        caption = None if caption is None else self._shard(caption)
        for i in range(len(fx.blocks)):
            dev = self._layer_device(i)
            if dev != x.device:
                x, audio, refs = x.to(dev), audio.to(dev), refs.to(dev)
                caption = None if caption is None else caption.to(dev)
            self._trace_at(chunk, step, i)
            with _on_device(dev):
                out = self._avatar_block(
                    i,
                    x,
                    audio,
                    refs,
                    caption,
                    step,
                    pos[dev],
                    history[i],
                    totals=totals,
                    caption_kv=None if caption_kv is None else caption_kv[i],
                    reference_kv=None if reference_kv is None else reference_kv[i],
                )
            x, audio, caption = out.video, out.audio, out.caption
            refs = refs if out.refs is None else out.refs  # None: cached reference K/V
            currents.append(out.current)
            if out.caption_kv is not None:
                new_caption.append(out.caption_kv)
            if out.reference_kv is not None:
                new_refs.append(out.reference_kv)
            if seen is not None:
                seen(i, "video", self._whole(x, totals[0]))
                seen(i, "audio", self._whole(audio, totals[1]))
                if totals[3]:
                    seen(i, "refs", self._whole(refs, totals[3]))
        x = self._whole(x, totals[0]).to(fx.device)
        velocity = final_layer(
            cfg, fx.globals, fx.final_scale, x, step, kernels=self.kernels
        ).float()
        return velocity, currents, new_caption, new_refs

    def _run_mini(self, args: Any, chunk: int, step: int, pos: Any, seen: Any) -> Any:
        """All Mini Avatar layers of one evaluation, a pure function of ``args``."""
        fx, cfg = self.fx, self.fx.cfg
        video, history, conditions, raw_audio = args
        x = patch_embed(cfg, fx.globals, video, kernels=self.kernels)
        currents = []
        for i, (w, tables) in enumerate(zip(fx.blocks, fx.tables)):
            self._trace_at(chunk, step, i)
            x, kv = mini_avatar_block(
                cfg,
                w,
                tables,
                x,
                step,
                conditions[i],
                history[i],
                pos,
                kernels=self.kernels,
            )
            currents.append((*kv, *raw_audio[i]))
            if seen is not None:
                seen(i, "video", x)
        velocity = final_layer(cfg, fx.globals, fx.final_scale, x, step, kernels=self.kernels)
        return velocity, currents


class _Session(_Layers):
    """Cache + conditions state shared by rollout and replay; one per path."""

    def __init__(
        self,
        fx: AvatarFixture,
        inputs: AvatarInputs | EditingInputs,
        kernels: Kernels,
        ledger: Ledger,
        *,
        record_layers: bool = True,
        detach_commits: bool = False,
        sink_clean: bool = True,
        cache_history: bool = True,
        graphs: GraphCache | None = None,
    ):
        if graphs is not None and kernels.trace is not None:
            raise ValueError("an operator trace needs eager runs: a replayed graph calls no kernel")
        super().__init__(fx, kernels)
        self.ledger = ledger
        self.inputs: Any = inputs  # AvatarInputs for Avatar fixtures, EditingInputs for Editing
        if graphs is not None and any(d != fx.device for d in fx.layer_devices or ()):
            raise ValueError("a CUDA Graph is captured on one device, but layer_devices has more")
        self.graphs = graphs  # None: eager; else every evaluation replays a CUDA Graph (row 39)
        self._positions: dict[Any, AvatarPositions] = {}
        self.cache = BlockCausalKVCache(
            fx.cfg.numerics, len(fx.blocks), layout_for(fx.cfg.variant), sink_clean=sink_clean
        )
        self.cond = ConditionCache()
        self.record_layers = record_layers
        self.detach_commits = detach_commits
        # a trace names the calls of every evaluation, so it reuses no prepared history
        self.cache_history = cache_history and kernels.trace is None
        self._ready: dict[int, ReadyHistory] = {}  # per layer, valid until the next commit
        self._pos: AvatarPositions | None = None
        self.generator = torch.Generator(device="cpu").manual_seed(inputs.seed)
        self.timesteps = fx.cfg.numerics.timesteps
        # Mini per-chunk conditions
        self.mini_conditions: list[Any] = []
        self.mini_audio: list[tuple[Tensor, Tensor]] = []
        self.mini_pos: Any = None
        self.editing = not fx.cfg.is_avatar
        self.edit_conditions: list[Any] = []
        # Editing Pro: per-layer (K, V) of the current source frame, computed once per chunk
        self.edit_source_kv: list[tuple[Tensor, Tensor]] = []
        if self.editing:
            self.prefill_editing()
        else:
            unique = {id(r): r for r in self.inputs.references if r is not None}
            for refs in unique.values():
                check_references(fx.cfg, refs.grids)

    # .................................................................. helpers
    def _record(self, t: Tensor, *, chunk: int, step: int, layer: int, stream: str, name: str):
        self.ledger.record(t, chunk=chunk, step=step, layer=layer, stream=stream, name=name)

    def draw_noise(self, chunk: int) -> Tensor:
        h, w = self.inputs.grid
        frames = self.cache.frames_of(chunk)
        noise = ops.chunk_noise(
            self.generator,
            frames * h * w,
            self.fx.cfg.video_channels,
            bf16_round=self.fx.cfg.numerics.noise_bf16_round,
        )
        self.ledger.record_noise(noise, chunk=chunk)
        return noise.to(self.fx.device)

    def _new_history(self) -> None:
        """The committed KV or its positions changed: drop what was derived from them."""
        self._ready.clear()
        self._pos = None

    def _history(self, i: int, w: Weights, pos: AvatarPositions) -> Any:
        """Layer ``i``'s video history, prepared once per chunk when it carries no gradient."""
        pro = self.fx.is_pro
        raw: Any = self.cache.pro_history(i) if pro else self.cache.mini_video_history(i)
        attention = self.kernels.joint_attention
        frozen = not torch.is_grad_enabled() or getattr(attention, "self_replay", False)
        if not raw or not self.cache_history or not frozen:
            return raw
        if i not in self._ready:
            ready: Any = ready_pro_history if pro else ready_mini_history
            with torch.no_grad():
                self._ready[i] = ready(self.fx.cfg, w, raw, pos, kernels=self.kernels)
        return self._ready[i]

    def _ref_tokens(self, refs: References) -> Tensor:
        lat = torch.cat([x.to(self.fx.device) for x in refs.latents]).to(BF)
        return patch_embed(self.fx.cfg, self.fx.globals, lat, kernels=self.kernels)

    def _audio(self, chunk: int) -> Tensor:
        """The chunk's audio hidden states, embedded here when the inputs are features."""
        audio = self.inputs.audio[chunk]
        if not self.inputs.audio_features:
            return audio
        tokens = audio.to(self.fx.device, BF)
        return patch_embed(self.fx.cfg, self.fx.globals, tokens, "a_embed", kernels=self.kernels)

    # .................................................................. graph hook
    def _evaluate(self, run: str, args: Any, chunk: int, step: int, pos: Any, key: Any) -> Any:
        """``_run_pro`` / ``_run_mini``, eager or as the CUDA Graph of ``key`` (row 39).

        A graph bakes in what it closes over. The weights and kernels are keyed by identity (the
        cache keeps both alive); ``key`` and the shapes of ``args`` must name everything else.
        """

        def record(layer: int, stream: str, t: Tensor) -> None:
            self._record(t, chunk=chunk, step=step, layer=layer, stream=stream, name="hidden")

        if self.graphs is None:
            return getattr(self, run)(
                args, chunk, step, pos, record if self.record_layers else None
            )
        layers = _Layers(self.fx, self.kernels)  # the graph must not own the whole session
        keep = self.record_layers

        def core(a: Any) -> Any:
            hidden: list[tuple[int, str, Tensor]] = []
            seen = (lambda *h: hidden.append(h)) if keep else None
            return getattr(layers, run)(a, chunk, step, pos, seen), hidden

        sig = (id(self.fx), id(self.kernels), run, step, keep, key, self._shapes(args))
        out, hidden = self.graphs.run(sig, core, args)
        for h in hidden:
            record(*h)
        return out

    def _positions_for(self, **kw: Any) -> AvatarPositions:
        """The phase tables of one evaluation; memoised under graphs (host work, built outside)."""
        build = self.kernels.positions or avatar_positions
        if self.graphs is None:
            return build(self.fx.cfg, device=self.fx.device, **kw)
        sig = tuple(tuple(v) if isinstance(v, (list, tuple)) else v for _, v in sorted(kw.items()))
        if sig not in self._positions:
            self._positions[sig] = build(self.fx.cfg, device=self.fx.device, **kw)
        return self._positions[sig]

    @staticmethod
    def _shapes(tree: Any) -> tuple:
        """Shape signature of every tensor leaf; the part of a graph key the data decides."""
        from torch.utils import _pytree as pytree

        return tuple(
            tuple(x.shape) if isinstance(x, Tensor) else x for x in pytree.tree_flatten(tree)[0]
        )

    # .................................................................. Pro
    def pro_forward(self, video: Tensor, chunk: int, step: int) -> tuple[Tensor, list]:
        """One Pro evaluation; returns (fp32 velocity, per-layer current KV)."""
        fx, cfg, inputs = self.fx, self.fx.cfg, self.inputs
        prompt_key, prompt = inputs.prompt_at(chunk)
        caption_kv = self.cond.caption_kv(prompt_key)
        refs_obj = inputs.references[chunk]
        reference_kv = (
            self.cond.reference_kv(refs_obj, inputs.cache_references)
            if refs_obj is not None
            else None
        )
        if refs_obj is None:
            self.cond.reference_kv(None, False)
        computed_refs = refs_obj if reference_kv is None else None
        ref_tokens = self._ref_tokens(computed_refs) if computed_refs is not None else None
        caption: Tensor | None = prompt if caption_kv is None else None
        audio = self._audio(chunk)
        where: dict[str, Any] = {
            "frames": self.cache.frames_of(chunk),
            "grid": inputs.grid,
            "past_frames": self.cache.past_frames,
            "past_audio": self.cache.past_audio,
            "audio_tokens": len(audio),
            "reference_grids": computed_refs.grids if computed_refs is not None else (),
        }
        # References are computed in the first evaluation of a chunk or in every one, so its
        # tables serve the later evaluations too. A graph names its own tables by ``where``.
        first = self._pos
        if first is None or not self.cache_history or self.graphs is not None:
            first = self._pos = self._positions_for(**where)
        pos = {fx.device: first}
        history = []
        for i, w in enumerate(fx.blocks):
            dev = self._layer_device(i)
            if dev not in pos:
                pos[dev] = avatar_positions(cfg, device=dev, **where)
            with _on_device(dev):
                history.append(self._history(i, w, pos[dev]))
        args = (video, audio, ref_tokens, caption, history, caption_kv, reference_kv)
        # equal-size references of another grid have other positions, which the graph bakes in
        key = (*(tuple(v) if isinstance(v, list) else v for v in where.values()),)
        velocity, currents, new_caption, new_refs = self._evaluate(
            "_run_pro", args, chunk, step, pos, (key, self.cache_history)
        )
        if caption_kv is None:
            self.cond.store_caption(prompt_key, [(k.detach(), v.detach()) for k, v in new_caption])
        if computed_refs is not None and inputs.cache_references:
            self.cond.store_references(
                computed_refs, [(k.detach(), v.detach()) for k, v in new_refs]
            )
        return velocity, currents

    # .................................................................. Mini
    def mini_prepare(self, chunk: int) -> None:
        """``prepare_conditions``: caption/audio/reference streams once per chunk at t=0."""
        fx, cfg, inputs = self.fx, self.fx.cfg, self.inputs
        _, caption = inputs.prompt_at(chunk)
        audio = self._audio(chunk)
        refs_obj = inputs.references[chunk]
        refs = self._ref_tokens(refs_obj) if refs_obj is not None else None
        pos = self._positions_for(
            frames=self.cache.frames_of(chunk),
            grid=inputs.grid,
            past_frames=self.cache.past_frames,
            past_audio=self.cache.past_audio,
            audio_tokens=len(audio),
            reference_grids=refs_obj.grids if refs_obj is not None else (),
        )
        self.mini_conditions, self.mini_audio, self.mini_pos = [], [], pos
        for i, (layer, w, tables) in enumerate(zip(fx.layer_ids, fx.blocks, fx.tables)):
            self._trace_at(chunk, -1, i)
            out = mini_avatar_conditions(
                cfg,
                w,
                layer,
                tables,
                caption,
                audio,
                refs,
                self.cache.mini_audio_history(i),
                pos,
                kernels=self.kernels,
            )
            caption, audio, refs = out.caption, out.audio, out.refs
            self.mini_conditions.append(out.conditions)
            self.mini_audio.append(out.raw_audio)
            if self.record_layers:
                self._record(audio, chunk=chunk, step=-1, layer=i, stream="audio", name="hidden")
                self._record(
                    caption, chunk=chunk, step=-1, layer=i, stream="caption", name="hidden"
                )
                if refs is not None:
                    self._record(refs, chunk=chunk, step=-1, layer=i, stream="refs", name="hidden")

    def mini_forward(self, video_bf16: Tensor, chunk: int, step: int) -> tuple[Tensor, list]:
        pos = self.mini_pos
        history = [self._history(i, w, pos) for i, w in enumerate(self.fx.blocks)]
        args = (video_bf16, history, self.mini_conditions, self.mini_audio)
        key = (
            self.cache.frames_of(chunk),
            self.inputs.grid,
            self.cache.past_frames,
            self.cache_history,
        )
        return self._evaluate("_run_mini", args, chunk, step, pos, key)

    def condition_stats(self) -> dict[str, int]:
        """Reference-KV cache traffic of this session (Pro caches; Mini recomputes per chunk)."""
        c = self.cond
        return {
            "reference_hits": c.reference_hits,
            "reference_stores": c.reference_stores,
            "reference_drops": c.reference_drops,
        }

    # .................................................................. Editing
    def _store_conditions(self, i: int, cond: Any) -> None:
        cond = type(cond)(
            tuple(t.detach() for t in cond.reference), tuple(t.detach() for t in cond.caption)
        )
        self.edit_conditions.append(cond)
        for name, t in (
            ("ref_k", cond.reference[0]),
            ("ref_v", cond.reference[1]),
            ("caption_k", cond.caption[0]),
            ("caption_v", cond.caption[1]),
        ):
            self._record(t, chunk=-1, step=-1, layer=i, stream="kv", name=name)

    def prefill_editing(self) -> None:
        """``prefill_editing``: reference and caption streams at t=0, once per session."""
        fx, cfg, inputs = self.fx, self.fx.cfg, self.inputs
        with torch.no_grad():
            refs = self._ref_tokens(inputs.references)
            caption = inputs.caption.to(fx.device)
            pos = editing_reference_positions(cfg, inputs.references.grids, fx.device)
            for i, (layer, w, tables) in enumerate(zip(fx.layer_ids, fx.blocks, fx.tables)):
                self._trace_at(-1, -1, i)  # prefill: chunk -1, as in the ledger
                if not fx.is_pro:
                    refs, caption, cond = mini_editing_prefill(
                        cfg, w, layer, tables, refs, caption, pos, kernels=self.kernels
                    )
                    self._store_conditions(i, cond)
                    continue
                dev = self._layer_device(i)
                if dev != refs.device:
                    refs, caption = refs.to(dev), caption.to(dev)
                    pos = editing_reference_positions(cfg, inputs.references.grids, dev)
                with _on_device(dev):
                    out = self._editing_prefill(i, refs, caption, pos)
                refs, caption = out.refs, out.caption
                self._store_conditions(i, out.conditions)

    def _editing_positions(self, device: torch.device) -> Any:
        return editing_positions(
            self.fx.cfg, grid=self.inputs.grid, cached=len(self.cache.entries), device=device
        )

    def prepare_editing_source(self, chunk: int) -> None:
        """Editing Pro: the source stream of frame ``chunk``, once for all its evaluations."""
        fx = self.fx
        tokens = self.inputs.source[chunk].to(fx.device).to(BF)
        src = patch_embed(fx.cfg, fx.globals, tokens, kernels=self.kernels)
        total = len(src)
        src = self._shard(src)
        pos = self._editing_positions(fx.device)
        self.edit_source_kv = []
        for i in range(len(fx.blocks)):
            dev = self._layer_device(i)
            if dev != src.device:
                src, pos = src.to(dev), self._editing_positions(dev)
            self._trace_at(chunk, -1, i)
            with _on_device(dev):
                out = self._editing_source(i, src, pos)
            src = out.source
            self.edit_source_kv.append(out.kv)
            if self.record_layers:
                whole = self._whole(src, total)
                self._record(whole, chunk=chunk, step=-1, layer=i, stream="source", name="hidden")

    def pro_editing_forward(self, video_bf16: Tensor, chunk: int, step: int) -> tuple[Tensor, list]:
        """One Editing Pro evaluation of frame ``chunk``: the target stream only."""
        fx, cfg = self.fx, self.fx.cfg
        x = patch_embed(cfg, fx.globals, video_bf16, kernels=self.kernels)
        total = len(x)
        x = self._shard(x)
        pos = self._editing_positions(fx.device)
        rotary = fused_rotary(self.kernels)
        currents = []
        for i in range(len(fx.blocks)):
            dev = self._layer_device(i)
            if dev != x.device:
                x, pos = x.to(dev), self._editing_positions(dev)
            self._trace_at(chunk, step, i)
            with _on_device(dev):
                out = self._editing_target(
                    i,
                    x,
                    step,
                    self.edit_source_kv[i],
                    self.edit_conditions[i],
                    self.cache.editing_history(i, rotary, pos.window),
                    pos,
                    cache_sink=chunk < cfg.numerics.sink_frames,
                )
            x = out.target
            currents.append(out.current)
            if self.record_layers:
                whole = self._whole(x, total)
                self._record(whole, chunk=chunk, step=step, layer=i, stream="video", name="hidden")
        x = self._whole(x, total).to(fx.device)
        velocity = final_layer(
            cfg, fx.globals, fx.final_scale, x, step, kernels=self.kernels
        ).float()
        return velocity, currents

    def editing_forward(self, video_bf16: Tensor, chunk: int, step: int) -> tuple[Tensor, list]:
        """One Editing evaluation of ``chunk``; returns (fp32 velocity, per-layer committed KV)."""
        fx, cfg, inputs = self.fx, self.fx.cfg, self.inputs
        if fx.is_pro:
            return self.pro_editing_forward(video_bf16, chunk, step)
        pos = self._editing_positions(fx.device)
        cache_sink = chunk < cfg.numerics.sink_frames
        x = patch_embed(cfg, fx.globals, video_bf16, kernels=self.kernels)
        src = patch_embed(
            cfg, fx.globals, inputs.source[chunk].to(fx.device).to(BF), kernels=self.kernels
        )
        currents = []
        for i, (w, tables) in enumerate(zip(fx.blocks, fx.tables)):
            self._trace_at(chunk, step, i)
            history = self.cache.editing_history(i, self.kernels.rotary, pos.window)
            out = mini_editing_block(
                cfg,
                w,
                tables,
                x,
                src,
                step,
                self.edit_conditions[i],
                history,
                pos,
                cache_sink=cache_sink,
                kernels=self.kernels,
            )
            x, src = out.target, out.source
            currents.append(out.current)
            if self.record_layers:
                self._record(x, chunk=chunk, step=step, layer=i, stream="video", name="hidden")
                self._record(src, chunk=chunk, step=step, layer=i, stream="source", name="hidden")
        velocity = final_layer(
            cfg, fx.globals, fx.final_scale, x, step, kernels=self.kernels
        ).float()
        return velocity, currents

    # .................................................................. commit
    def commit(self, chunk: int, step: int, currents: list) -> None:
        names = ("k", "v", "audio_k", "audio_v")
        for i, kv in enumerate(currents):
            for name, t in zip(names, kv):
                self._record(t, chunk=chunk, step=step, layer=i, stream="kv", name=name)
        self.cache.commit(
            [tuple(kv) for kv in currents],
            audio_tokens=0 if self.editing else len(self.inputs.audio[chunk]),
            commit_step=step,
            detach=self.detach_commits,
        )
        self._new_history()

    # .................................................................. chunks
    def run_head(self) -> tuple[Tensor, ChunkTrace]:
        head = self.inputs.head.to(self.fx.device)
        if self.fx.is_pro:
            _, cur = self.pro_forward(head, 0, 0)
            latent = head
        else:
            self.mini_prepare(0)
            latent = head.to(BF)
            _, cur = self.mini_forward(latent, 0, 0)
        self.commit(0, 0, cur)
        return latent, ChunkTrace(0, 0, latent.detach())

    def prepare_streams(self, chunk: int) -> None:
        """Run the streams that are computed once per chunk (none for Avatar Pro, Editing Mini)."""
        if self.editing and self.fx.is_pro:
            self.prepare_editing_source(chunk)
        elif not self.editing and not self.fx.is_pro:
            self.mini_prepare(chunk)

    def evaluate_chunk(
        self, chunk: int, noise: Tensor, velocities: list[Tensor] | None = None
    ) -> tuple[Tensor, ChunkTrace]:
        """The Euler loop of one body chunk, committing per the released rule."""
        self.cache.before_chunk()
        self._new_history()
        ts = self.timesteps
        clean = self.cache.is_clean_sink(chunk)
        commit_step = self.cache.commit_step(chunk)
        video = noise
        committed: Tensor | None = None
        self.prepare_streams(chunk)
        for step in range(len(ts) - 1, 0, -1):
            t, next_t = ts[step], ts[step - 1]
            if self.editing:
                inp = video.to(BF)
                velocity, cur = self.editing_forward(inp, chunk, step)
                video = ops.euler_step_pro(video, velocity, t, next_t)  # fp32 latent and velocity
            elif self.fx.is_pro:
                inp = video
                velocity, cur = self.pro_forward(inp, chunk, step)
                video = ops.euler_step_pro(video, velocity, t, next_t)
            else:
                inp = video.to(BF)
                velocity, cur = self.mini_forward(inp, chunk, step)
                video = ops.euler_step_mini(video, velocity, t, next_t)
            if velocities is not None:
                velocities.append(velocity)
            self._record(
                velocity, chunk=chunk, step=step, layer=-1, stream="video", name="velocity"
            )
            self._record(video, chunk=chunk, step=step, layer=-1, stream="video", name="latent")
            if step == commit_step and not clean:
                committed = inp
                self.commit(chunk, step, cur)
        if not self.fx.is_pro and not self.editing:
            video = video.to(BF)
        if clean:
            committed = video
            if self.fx.is_pro:
                _, cur = self.pro_forward(video, chunk, 0)
            else:
                _, cur = self.mini_forward(video, chunk, 0)
            self.commit(chunk, 0, cur)
        assert committed is not None
        return video, ChunkTrace(chunk, commit_step, committed.detach())

    def recompute_prefix_chunk(self, trace: ChunkTrace) -> None:
        """Rebuild one prefix chunk's committed KV from its committed latent (no grad)."""
        chunk, step = trace.chunk, trace.commit_step
        if chunk > 0:
            self.cache.before_chunk()
            self._new_history()
        latent = trace.committed_latent.to(self.fx.device)
        self.prepare_streams(chunk)
        if self.editing:
            _, cur = self.editing_forward(latent.to(BF), chunk, step)
        elif self.fx.is_pro:
            _, cur = self.pro_forward(latent, chunk, step)
        else:
            _, cur = self.mini_forward(latent.to(BF), chunk, step)
        self.commit(chunk, step, cur)


# ----------------------------------------------------------------------------- drivers


def rollout(
    fx: AvatarFixture,
    inputs: AvatarInputs | EditingInputs,
    *,
    kernels: Kernels = GOLDEN,
    label: str = "rollout",
    keep: bool = False,
    record_layers: bool = True,
    ledger: Ledger | None = None,
    before_chunk: Callable[[int], None] | None = None,
    cache_history: bool = True,
    graphs: GraphCache | None = None,
) -> RolloutResult:
    """No-grad streaming generation of the head plus ``inputs.num_chunks - 1`` body chunks.

    ``ledger`` replaces the default one (a long stream keeps its copies on the host);
    ``before_chunk(chunk)`` runs before every chunk, the head included. With ``graphs`` every
    Avatar evaluation (one block stack plus final layer) replays a CUDA Graph keyed by the
    stored sequence lengths (row 39); bytes equal the eager rollout.
    """
    ledger = Ledger(label, keep=keep) if ledger is None else ledger
    with torch.no_grad():
        s = fx.session_type(
            fx,
            inputs,
            kernels,
            ledger,
            record_layers=record_layers,
            cache_history=cache_history,
            graphs=graphs,
        )
        latents: list[Tensor] = []
        trace: list[ChunkTrace] = []
        if not s.editing:  # Editing has no clean head: every frame is a denoised chunk
            if before_chunk is not None:
                before_chunk(0)
            latent, tr = s.run_head()
            latents, trace = [latent], [tr]
        for chunk in range(0 if s.editing else 1, inputs.num_chunks):
            if before_chunk is not None:
                before_chunk(chunk)
            noise = s.draw_noise(chunk)
            latent, tr = s.evaluate_chunk(chunk, noise)
            latents.append(latent)
            trace.append(tr)
    evicted = list(s.cache.evicted)
    return RolloutResult(ledger, trace, latents, evicted, s.condition_stats(), s.cache)


def replay(
    fx: AvatarFixture,
    inputs: AvatarInputs | EditingInputs,
    trace: Sequence[ChunkTrace],
    window: tuple[int, int],
    *,
    kernels: Kernels = GOLDEN,
    label: str = "replay",
    keep: bool = False,
    grad: bool = True,
    record_layers: bool = True,
    ledger: Ledger | None = None,
    cache_history: bool = True,
) -> ReplayResult:
    """Training-side replay of body chunks ``[a, b]`` (``1 <= a <= b``; Editing from 0)."""
    a, b = window
    first = 0 if isinstance(inputs, EditingInputs) else 1
    if not first <= a <= b < inputs.num_chunks:
        raise ValueError(f"window {window} outside body chunks {first}..{inputs.num_chunks - 1}")
    ledger = Ledger(label, keep=keep) if ledger is None else ledger
    s = fx.session_type(
        fx,
        inputs,
        kernels,
        ledger,
        record_layers=record_layers,
        detach_commits=True,
        cache_history=cache_history,
    )
    result = ReplayResult(ledger)
    with torch.no_grad():
        for tr in trace[:a]:
            s.recompute_prefix_chunk(tr)
        for chunk in range(first, a):
            s.draw_noise(chunk)  # consume the prefix draws; the ledger proves the order
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        for chunk in range(a, b + 1):
            noise = s.draw_noise(chunk)
            _, tr = s.evaluate_chunk(chunk, noise, result.velocities)
            result.trace.append(tr)
    result.condition_stats = s.condition_stats()
    return result


def window_keys(reference: Ledger, window: tuple[int, int]) -> list[EntryKey]:
    """Every rollout entry of the window plus the committed KV of every prefix chunk."""
    a, b = window
    return [
        e.key
        for e in reference.entries
        if a <= e.key.chunk <= b or (e.key.chunk < a and e.key.stream == "kv")
    ]


def parity_report(reference: Ledger, candidate: Ledger, window: tuple[int, int]) -> dict:
    """Gate verdict of one replay window against the rollout (noise draws ``1..b``)."""
    a, b = window
    trimmed = Ledger(reference.label, entries=reference.entries)
    trimmed._tensors = reference._tensors
    trimmed.noise = [n for n in reference.noise if n.key.chunk <= b]
    report = gate_report(trimmed, candidate, keys=window_keys(reference, window))
    report["window"] = [a, b]
    return report


@contextlib.contextmanager
def deterministic_algorithms() -> Iterator[None]:
    """Fail loudly if any op in the gate has no deterministic implementation."""
    prev = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True, warn_only=False)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(prev)


def grad_digests(fx: AvatarFixture, names: Sequence[str]) -> dict[str, str | None]:
    from rl_engine.validation.models.vidu_s3_trajectory import tensor_digest

    out: dict[str, str | None] = {}
    for i, w in enumerate(fx.blocks):
        for n in names:
            t = w.get(n)
            out[f"{i}.{n}"] = None if t is None or t.grad is None else tensor_digest(t.grad)
    return out


def embed_head_grad_digests(fx: AvatarFixture) -> dict[str, str | None]:
    """Gradient digests of :data:`GLOBAL_GRAD_NAMES`; ``None`` where no gradient arrived."""
    from rl_engine.validation.models.vidu_s3_trajectory import tensor_digest

    grads = {n: fx.globals[n].grad for n in GLOBAL_GRAD_NAMES}
    return {n: None if g is None else tensor_digest(g) for n, g in grads.items()}


def probe_loss(velocities: Sequence[Tensor], seed: int = 0) -> Tensor:
    """Fixed random projection of the window velocities (a stand-in for the RL loss)."""
    total: Tensor | None = None
    for i, v in enumerate(velocities):
        g = torch.Generator(device="cpu").manual_seed(seed * 101 + i)
        probe = torch.randn(v.shape, generator=g).to(v.device)
        term = (v.float() * probe).sum()
        total = term if total is None else total + term
    assert total is not None
    return total
