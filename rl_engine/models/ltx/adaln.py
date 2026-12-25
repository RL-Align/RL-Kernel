# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""LTX-2.5 timestep embedding and AdaLN values (RFC #1208 row 10).

Reference: Lightricks/LTX-2 at c3a7efb18256cba2d76cc32f5b47811d7c9ad642 (Apache-2.0 code):
``adaln.py``, ``timestep_embedding.py``, ``transformer_args.py`` and ``transformer.py`` in
``ltx_core/model/transformer``. The forward keeps the reference's order and cast points, because
both change bits: FP32 up to the sinusoid, then each step rounds to the dtype of the weights.

A token's timestep is its mask value times sigma. Each mask value of a sample is embedded in a call
of its own, with one row, because the bits of the BF16 linears can depend on the number of rows.
So a token's values do not depend on other tokens or samples. The reference embeds all timesteps in
one call: distinct ones in the pipeline, one per token in the trainer, and one per sample for prompt
and gate. The bits are equal if that call has one row.

A WS1 tier (``docs/contracts/ws1-numerical-precision-standard.md``) applies to one operation on the
inputs that it receives, for its value and its gradients. The embedding MLP, ``state_rms_norm`` and
every gradient that sums over tokens are a *reduction*. The rest is *elementwise*; for the FP32
cosine and sine, the input is the FP32 angle. The way from sigma to a modulated tensor is not graded
as one operation. In BF16 the tests hold the whole MLP to its tier with one timestep and an RMS near
1. With several timesteps or larger weights, the gradients of its weights can miss it, in one dense
call as in the reference too. So each linear is also graded on the tensors that it received.

Two sums in the backward are added in FP32, in a fixed order, and rounded once: over the tokens of a
modulation row, and over the calls of an embedder. In BF16 both can miss the tier. The first one,
as in the reference, did so at 6,144 tokens, and the second one at 6 timesteps. The sum over the
blocks, which share the rows, is autograd's, in BF16.

Not checked: the values of sigma, which needs a host sync per call, and whether a tensor of the
right shape belongs to this step, stream and block. The ledger and row 08 cover those. Prompt values
of one sample are accepted for several, which row 18 must bind. A forgotten prompt embedder is not
detected, which rows 08 and 20 cover.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from rl_engine.ops.autograd.embedding import deterministic_embedding_grad_weight

SINUSOID_WIDTH = 256
MAX_PERIOD = 10000
# Samples x mask values: four guidance passes in one batch, and four values for image conditioning.
MAX_TIMESTEPS = 16
# First row in the learned tables. A block table holds shift, scale and gate per site. An
# audio-video table holds scale and shift per direction, and one gate in row 4.
BLOCK_SITES = {"self_attention": 0, "feed_forward": 3, "text_query": 6}
AV_DIRECTIONS = {"audio_to_video": 0, "video_to_audio": 2}


class AdaLNInputError(ValueError):
    """Raised when an input does not fit the timestep embedding or the AdaLN tables."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AdaLNInputError(message)


def _check(name: str, value: Any, shape: tuple, dtype: Any = None, device: Any = None) -> None:
    """Reject anything but a tensor like this. ``None`` allows any size, float dtype or device."""
    got = type(value).__name__
    if isinstance(value, torch.Tensor):
        got = f"{value.dtype} {list(value.shape)} on {value.device}"
        fits = value.ndim == len(shape) and value.numel() > 0
        fits = fits and all(want in (None, size) for want, size in zip(shape, value.shape))
        fits = fits and (value.dtype == dtype if dtype else value.is_floating_point())
        if fits and device in (None, value.device):
            return
    where = f" on {device}" if device else ""
    raise AdaLNInputError(f"{name} must be {dtype or 'float'} {list(shape)}{where}, got {got}")


def _require_limit(samples: int, values: int) -> None:
    hint = ". Splitting the batch does not change the values" if samples > 1 else ""
    limit = f"at most {MAX_TIMESTEPS} samples x mask values per call"
    _require(samples * values <= MAX_TIMESTEPS, f"{limit}, got {samples} x {values}{hint}")


@dataclass(frozen=True)
class MaskTable:
    """The distinct values ``[K]`` of a denoise mask, and the ``[B, T]`` index of each token.

    A value that no token uses changes no result. The values are checked, which needs a host sync
    on a GPU, so build one table per run and not per step.
    """

    values: torch.Tensor
    index: torch.Tensor

    def __post_init__(self) -> None:
        values, index = self.values, self.index
        _check("values", values, (None,), torch.float32)
        _check("index", index, (None, None), torch.int64, values.device)
        # NaN fails both comparisons.
        _require(bool(((values >= 0) & (values <= 1)).all()), "mask values must be in [0, 1]")
        _require(len(values.unique()) == len(values), "mask values must be distinct")
        _require(bool(((index >= 0) & (index < len(values))).all()), "index is out of range")


def compact_mask(denoise_mask: torch.Tensor) -> MaskTable:
    """Tabulate a ``[B, T, 1]`` FP32 denoise mask, so that ``values[index]`` rebuilds it."""
    _check("denoise_mask", denoise_mask, (None, None, 1), torch.float32)
    table = MaskTable(*torch.unique(denoise_mask[..., 0], return_inverse=True))
    _require_limit(1, len(table.values))
    return table


@dataclass(frozen=True)
class TimestepEmbedder:
    """``linear_1`` and ``linear_2`` of ``emb.timestep_embedder``, and ``linear``, of one AdaLN."""

    weight_1: torch.Tensor
    bias_1: torch.Tensor
    weight_2: torch.Tensor
    bias_2: torch.Tensor
    weight_3: torch.Tensor
    bias_3: torch.Tensor


@dataclass(frozen=True)
class StreamEmbedders:
    """The embedders of one stream, all of one width, dtype and device.

    ``block`` gives nine rows per timestep, or six if the header turns ``cross_attention_adaln``
    off. ``prompt`` is ``None`` then, or if the header turns ``use_prompt_adaln_single`` off.
    """

    block: TimestepEmbedder
    av_scale_shift: TimestepEmbedder
    av_gate: TimestepEmbedder
    prompt: TimestepEmbedder | None

    def __post_init__(self) -> None:
        _require(isinstance(self.block, TimestepEmbedder), "block must be a TimestepEmbedder")
        first, last = self.block.weight_1, self.block.bias_3
        _check("block.weight_1", first, (None, SINUSOID_WIDTH))
        _check("block.bias_3", last, (None,))
        _require(first.dtype in (torch.bfloat16, torch.float32), "embedders must be BF16 or FP32")
        width, like = len(first), (first.dtype, first.device)
        nine = len(last) == 9 * width
        _require(nine or self.prompt is None, "prompt must be None if block has no nine rows")
        rows = {"block": 9 if nine else 6, "av_scale_shift": 4, "av_gate": 1, "prompt": 2}
        for name, count in rows.items():
            embedder, out = getattr(self, name), count * width
            if name == "prompt" and embedder is None:
                continue
            _require(isinstance(embedder, TimestepEmbedder), f"{name} must be a TimestepEmbedder")
            square = ((width, SINUSOID_WIDTH), (width,), (width, width), (width,))
            for (field, x), shape in zip(vars(embedder).items(), (*square, (out, width), (out,))):
                _check(f"{name}.{field}", x, shape, *like)


@dataclass(frozen=True)
class StreamModulation:
    """One stream's result of ``prepare_stream``, with one row per timestep.

    ``index`` ``[B, T]`` selects a token's row, but ``av_gate`` and ``prompt`` have one per sample.
    """

    block: torch.Tensor
    embedding: torch.Tensor
    av_scale_shift: torch.Tensor
    av_gate: torch.Tensor
    prompt: torch.Tensor | None
    index: torch.Tensor

    @property
    def has_text_values(self) -> bool:
        return self.block.shape[1] == 9 * self.embedding.shape[1]


def _angles(timesteps: torch.Tensor) -> torch.Tensor:
    half = SINUSOID_WIDTH // 2
    steps = torch.arange(half, dtype=torch.float32, device=timesteps.device)
    return timesteps[:, None] * torch.exp(-math.log(MAX_PERIOD) * steps / half)


def _sinusoid(timesteps: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    angles = _angles(timesteps)
    return torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).to(dtype)


def _embed_rows(timesteps: torch.Tensor, embedder: TimestepEmbedder) -> tuple[torch.Tensor, ...]:
    """The modulation and the embedding of all timesteps in one call."""
    x = _sinusoid(timesteps, embedder.weight_1.dtype)
    x = F.silu(F.linear(x, embedder.weight_1, embedder.bias_1))
    embedding = F.linear(x, embedder.weight_2, embedder.bias_2)
    return F.linear(F.silu(embedding), embedder.weight_3, embedder.bias_3), embedding


class _PerCall(torch.autograd.Function):
    """One view of a parameter per call, whose backward adds in FP32 in call order.

    Autograd adds the gradients of a tensor that several calls use in the tensor's own dtype. Unlike
    autograd, this holds the gradients of all calls until the last one is there.
    """

    @staticmethod
    def forward(ctx: Any, parameter: torch.Tensor, calls: int) -> tuple[torch.Tensor, ...]:
        return tuple(parameter.view_as(parameter) for _ in range(calls))

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, *gradients: torch.Tensor) -> tuple[torch.Tensor, None]:
        total = gradients[0]
        for gradient in gradients[1:]:
            total = total.float() + gradient
        return total.to(gradients[0].dtype), None


def _embed(timesteps: torch.Tensor, embedder: TimestepEmbedder) -> tuple[torch.Tensor, ...]:
    calls = zip(*(_PerCall.apply(x, len(timesteps)) for x in vars(embedder).values()))
    rows = [_embed_rows(t, TimestepEmbedder(*x)) for t, x in zip(timesteps.split(1), calls)]
    return tuple(torch.cat(parts) for parts in zip(*rows))


def prepare_stream(
    embedders: StreamEmbedders,
    tokens: MaskTable,
    *,
    sigma: torch.Tensor,
    other_sigma: torch.Tensor,
    timestep_scale: float,
    av_gate_scale: float,
) -> StreamModulation:
    """Embed the timesteps of one stream, once per model call and not per block.

    ``sigma`` and ``other_sigma`` are the FP32 ``[B]`` sigmas of this stream and of the other one,
    which only the audio-video gate uses. Swapped sigmas show only if they differ. A frozen stream
    has sigma 0 and a mask of zeros. The scales are the header's ``timestep_scale_multiplier`` and
    ``av_ca_timestep_scale_multiplier``.
    """
    samples, count = len(tokens.index), len(tokens.values)
    _require_limit(samples, count)
    device = embedders.block.weight_1.device
    _check("tokens.values", tokens.values, (count,), torch.float32, device)
    # FSDP casts sigma to BF16, which would silently change the timesteps.
    _check("sigma", sigma, (samples,), torch.float32, device)
    _check("other_sigma", other_sigma, (samples,), torch.float32, device)
    for name, scale in (("timestep_scale", timestep_scale), ("av_gate_scale", av_gate_scale)):
        valid = type(scale) in (int, float) and 0 < scale < math.inf
        _require(valid, f"{name} must be a positive number, got {scale!r}")

    timesteps = (tokens.values * sigma[:, None] * timestep_scale).flatten()
    block, embedding = _embed(timesteps, embedders.block)
    av_scale_shift, _ = _embed(timesteps, embedders.av_scale_shift)
    # sigma * av_gate_scale would differ in the last bit.
    gate_timesteps = other_sigma * timestep_scale * (av_gate_scale / timestep_scale)
    av_gate, _ = _embed(gate_timesteps, embedders.av_gate)
    prompt = None
    if embedders.prompt is not None:
        prompt, _ = _embed(sigma * timestep_scale, embedders.prompt)
    index = tokens.index + count * torch.arange(samples, device=device)[:, None]
    return StreamModulation(block, embedding, av_scale_shift, av_gate, prompt, index)


class ShiftScaleGate(NamedTuple):
    """The values of one site: ``[B, T, D]``, or ``[B, 1, D]`` when they belong to a sample."""

    shift: torch.Tensor
    scale: torch.Tensor
    gate: torch.Tensor | None = None


class _TokenRows(torch.autograd.Function):
    """``rows[index]``, whose backward adds the tokens of a row in FP32 and in token order."""

    # Not index_add_, whose order depends on PyTorch's deterministic flag.

    @staticmethod
    def forward(ctx: Any, rows: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(index)
        ctx.shape, ctx.dtype = rows.shape, rows.dtype
        return rows[index]

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor, None]:
        (index,) = ctx.saved_tensors
        gradient = gradient.float().reshape(index.numel(), -1)
        shape = (ctx.shape[0], gradient.shape[1])
        summed = deterministic_embedding_grad_weight(
            index.flatten(), gradient, weight_shape=shape, weight_dtype=ctx.dtype
        )
        return summed.reshape(ctx.shape), None


def _cast_table(table: torch.Tensor, rows: int, stream: StreamModulation) -> torch.Tensor:
    like = stream.embedding
    _check("table", table, (rows, like.shape[1]), device=like.device)
    return table.to(like.dtype)


def _token_values(
    table: torch.Tensor, modulation: torch.Tensor, index: torch.Tensor, first: int, count: int
) -> tuple[torch.Tensor, ...]:
    rows = slice(first, first + count)
    selected = modulation.reshape(len(modulation), -1, table.shape[1])[:, rows]
    return (table[rows] + _TokenRows.apply(selected, index)).unbind(2)


def block_values(table: torch.Tensor, stream: StreamModulation, site: str) -> ShiftScaleGate:
    """The values of a site in ``BLOCK_SITES``, from the block's ``scale_shift_table``.

    With ``cross_attention_adaln`` off, the text query is normalized but has no values and no gate.
    """
    _require(site in BLOCK_SITES, f"site must be one of {tuple(BLOCK_SITES)}, got {site!r}")
    _require(stream.has_text_values or site != "text_query", "the text query has no values")
    table = _cast_table(table, 9 if stream.has_text_values else 6, stream)
    return ShiftScaleGate(*_token_values(table, stream.block, stream.index, BLOCK_SITES[site], 3))


def prompt_values(table: torch.Tensor, stream: StreamModulation) -> ShiftScaleGate:
    """The ``[B, 1, D]`` shift and scale of the text context, from ``prompt_scale_shift_table``.

    Without a prompt embedder only the table is left, ``[1, 1, D]``. The context is not normalized.
    """
    _require(stream.has_text_values, "the text context has no values")
    values = _cast_table(table, 2, stream)[None, None]
    if stream.prompt is not None:
        values = values + stream.prompt.reshape(-1, 1, 2, table.shape[1])
    return ShiftScaleGate(*values.unbind(2))


def av_values(table: torch.Tensor, stream: StreamModulation, direction: str) -> ShiftScaleGate:
    """The values of a direction in ``AV_DIRECTIONS``, from ``scale_shift_table_a2v_ca_*``.

    The query takes the table and the modulation of the stream that receives, and the context those
    of the other stream. The ``[B, 1, D]`` gate is always the one of what ``stream`` receives, so
    the caller must take it from the query's call, as the reference does.
    """
    sites = AV_DIRECTIONS
    _require(direction in sites, f"direction must be one of {tuple(sites)}, got {direction!r}")
    table = _cast_table(table, 5, stream)
    scale, shift = _token_values(table, stream.av_scale_shift, stream.index, sites[direction], 2)
    return ShiftScaleGate(shift, scale, (table[4] + stream.av_gate)[:, None])


def output_values(table: torch.Tensor, stream: StreamModulation) -> ShiftScaleGate:
    """The shift and scale of the output head, from the model's ``scale_shift_table``."""
    embedding = _TokenRows.apply(stream.embedding, stream.index)
    return ShiftScaleGate(*(_cast_table(table, 2, stream) + embedding[:, :, None]).unbind(2))


def state_rms_norm(x: torch.Tensor, *, eps: float) -> torch.Tensor:
    """Normalize a state over its last dimension, without a weight, before its modulation.

    ``eps`` is the header's ``norm_eps``. It is added to the mean square, so a wrong one shows only
    in a state of low energy. The text context has no norm, and the output head has a LayerNorm.
    """
    _check("x", x, (None, None, None))
    _require(isinstance(eps, float) and 0 < eps < 1, f"eps must be a float in (0, 1), got {eps!r}")
    return F.rms_norm(x, (x.shape[-1],), None, eps)


def apply_shift_scale(
    x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, *, samplewise: bool = False
) -> torch.Tensor:
    """Return ``x * (1 + scale) + shift`` for a normalized state, or for the text context.

    Shift and scale have the shape of ``x``. With ``samplewise=True`` they are ``[B, 1, D]`` or
    ``[1, 1, D]``, as from ``prompt_values``.

    Not checked: a swapped shift and scale, and a sample's values expanded to all tokens. Rows 15 to
    18 must compare with the reference, with unequal shift and scale and with two mask values.
    """
    _check("x", x, (None, None, None))
    for name, value in (("shift", shift), ("scale", scale)):
        shape = tuple(x.shape)
        if samplewise:
            shared = isinstance(value, torch.Tensor) and value.shape[:1] == (1,)
            shape = (1 if shared else len(x), 1, x.shape[2])
        _check(name, value, shape, x.dtype, x.device)
    return x * (1 + scale) + shift
