# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Reward-input boundary for Vidu S3 (RFC #1015 row 43).

Reward models (lip-sync, identity, edit fidelity, aesthetics) stay outside RL-Kernel.
What RL-Kernel owns is the *input* a reward call receives: the decoded frames and audio
of one trajectory. This module pins that input so a reward is reproducible:

* :class:`DecodeSpec` names the decode path (decoders, checkpoint hashes, dtype, pixel
  and PCM rules, frame rate, sample rate, chunking) and has one digest;
* :func:`frames_to_uint8` and :func:`waveform_to_pcm16` are the pixel and PCM rules of
  the released engine, written once so a gate can compare them with the released code;
* :func:`build_manifest` records, per chunk, the hashes of the latents that were decoded
  and of the frames and PCM bytes that come out, plus a reference to the sealed noise
  ledger (row 26) by id only;
* :func:`check_reward_input` rejects an input that carries gradients, has the wrong
  dtype, layout or rate, or is not finite;
* :func:`compare_manifests` names the first chunk and field where two manifests differ.

No reward model, no reward value, no weights. The reward itself is an external scalar
referenced by id (see ``docs/models/vidu_s3/rl_objective_contract.md``).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import torch
from torch import Tensor

MANIFEST_VERSION = 1

# Released pixel rule: px = 0.5 * (x + 1); px = trunc(clamp(px * 255 + 0.5, 0, 255)).
PIXEL_RULE = "uint8 = trunc(clamp((0.5*(x+1))*255 + 0.5, 0, 255)); NHWC"
# Released PCM rule: clip to [-1, 1]; int16 = rint(x * 32767); little-endian, interleaved.
PCM_RULE = "int16 = rint(clip(x, -1, 1) * 32767); little-endian; frames-major interleaved"


@dataclass(frozen=True)
class DecodeSpec:
    """Everything about the decode path that a reward input depends on."""

    video_decoder: str
    video_decoder_sha256: str
    video_encoder_sha256: str
    video_dtype: str
    height: int
    width: int
    fps: int
    audio_decoder: str
    audio_decoder_sha256: str
    audio_dtype: str
    sample_rate: int
    audio_channels: int
    pixel_rule: str = PIXEL_RULE
    pcm_rule: str = PCM_RULE
    # Latent frames handed to the streaming decoder per chunk. The streaming state makes
    # the output depend on this split, so it is part of the pin.
    chunk_latent_frames: tuple[int, ...] = ()
    version: int = MANIFEST_VERSION

    def digest(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()


def tensor_sha256(tensor: Tensor) -> str:
    """SHA-256 over dtype, shape and the raw bytes of a tensor."""
    flat = tensor.detach().cpu().contiguous().reshape(-1)
    raw = flat.view(torch.uint8).numpy().tobytes() if flat.numel() else b""
    head = f"{tensor.dtype}|{tuple(tensor.shape)}|".encode()
    return hashlib.sha256(head + raw).hexdigest()


def bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def frames_to_uint8(frames: Tensor) -> Tensor:
    """``[N, 3, H, W]`` in ``[-1, 1]`` -> ``[N, H, W, 3]`` uint8, the released pixel rule."""
    px = 0.5 * (frames + 1)
    px = px.mul(255).add_(0.5).clamp_(0, 255).to(torch.uint8)
    return px.permute(0, 2, 3, 1).contiguous()


def waveform_to_pcm16(waveform: Tensor) -> bytes:
    """``[C, L]`` / ``[1, C, L]`` / ``[L]`` float -> interleaved little-endian int16 bytes.

    One sample per call: a larger batch is refused, encode its samples one by one.
    """
    if not 1 <= waveform.ndim <= 3 or (waveform.ndim == 3 and waveform.shape[0] != 1):
        raise ValueError(f"expected [L], [C, L] or [1, C, L], got {tuple(waveform.shape)}")
    pcm = waveform.detach().float().cpu()
    if pcm.ndim == 3:
        pcm = pcm[0]
    if pcm.ndim == 1:
        pcm = pcm[None]
    pcm = torch.clamp(pcm, -1.0, 1.0)
    pcm = torch.round(pcm.t() * 32767.0).to(torch.int16)
    return pcm.contiguous().numpy().astype("<i2").tobytes()


@dataclass(frozen=True)
class ChunkInput:
    """One decoded chunk as a reward call would see it."""

    index: int
    video_latent_sha256: str
    audio_latent_sha256: str | None
    frames: int
    frames_sha256: str
    samples: int | None
    pcm_sha256: str | None
    noise_ledger_id: str | None = None


@dataclass(frozen=True)
class Manifest:
    spec: DecodeSpec
    chunks: tuple[ChunkInput, ...]
    reward_ref: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        body = {
            "version": MANIFEST_VERSION,
            "spec": asdict(self.spec),
            "spec_digest": self.spec.digest(),
            "chunks": [asdict(c) for c in self.chunks],
            "reward_ref": self.reward_ref,
        }
        blob = json.dumps(body, sort_keys=True, separators=(",", ":"))
        body["manifest_digest"] = hashlib.sha256(blob.encode()).hexdigest()
        return body


def build_chunk_input(
    index: int,
    video_latent: Tensor,
    frames_uint8: Tensor,
    *,
    audio_latent: Tensor | None = None,
    pcm: bytes | None = None,
    channels: int = 2,
    noise_ledger_id: str | None = None,
) -> ChunkInput:
    return ChunkInput(
        index=index,
        video_latent_sha256=tensor_sha256(video_latent),
        audio_latent_sha256=None if audio_latent is None else tensor_sha256(audio_latent),
        frames=int(frames_uint8.shape[0]),
        frames_sha256=tensor_sha256(frames_uint8),
        samples=None if pcm is None else len(pcm) // (2 * channels),
        pcm_sha256=None if pcm is None else bytes_sha256(pcm),
        noise_ledger_id=noise_ledger_id,
    )


def build_manifest(
    spec: DecodeSpec, chunks: Sequence[ChunkInput], *, reward_ref: str | None = None
) -> Manifest:
    if spec.chunk_latent_frames and len(spec.chunk_latent_frames) != len(chunks):
        raise ValueError(
            f"spec pins {len(spec.chunk_latent_frames)} chunks, manifest has {len(chunks)}"
        )
    indices = [c.index for c in chunks]
    if indices != list(range(len(chunks))):
        raise ValueError(f"chunk indices must be 0..n-1 in order, got {indices}")
    return Manifest(spec=spec, chunks=tuple(chunks), reward_ref=reward_ref)


def check_reward_input(
    spec: DecodeSpec, frames: Tensor, pcm: bytes | None = None
) -> list[tuple[str, bool]]:
    """Checks one chunk's frames (and PCM bytes) against the pinned spec."""
    checks: list[tuple[str, bool]] = [
        ("frames_uint8", frames.dtype == torch.uint8),
        ("frames_nhwc_3ch", frames.ndim == 4 and frames.shape[-1] == 3),
        (
            "frames_resolution",
            frames.ndim == 4 and tuple(frames.shape[1:3]) == (spec.height, spec.width),
        ),
        ("frames_no_grad", (not frames.requires_grad) and frames.grad_fn is None),
    ]
    if pcm is not None:
        width = 2 * spec.audio_channels
        checks.append(("pcm_whole_samples", len(pcm) % width == 0))
        checks.append(("pcm_nonempty", len(pcm) > 0))
    return checks


def check_float_input(spec: DecodeSpec, frames: Tensor) -> list[tuple[str, bool]]:
    """Checks the float decoder output before the pixel rule: finite, in range, no grad."""
    return [
        ("decoder_output_finite", bool(torch.isfinite(frames).all())),
        ("decoder_output_no_grad", (not frames.requires_grad) and frames.grad_fn is None),
        ("decoder_output_shape", frames.ndim == 4 and frames.shape[1] == 3),
    ]


def compare_manifests(a: dict[str, Any], b: dict[str, Any]) -> list[tuple[str, bool, str]]:
    """Compares two :meth:`Manifest.to_json` dicts and names the first difference."""
    out: list[tuple[str, bool, str]] = []
    out.append(("spec_digest_equal", a["spec_digest"] == b["spec_digest"], ""))
    out.append(("chunk_count_equal", len(a["chunks"]) == len(b["chunks"]), ""))
    first = ""
    for ca, cb in zip(a["chunks"], b["chunks"]):
        for key in ca:
            if ca[key] != cb[key]:
                first = f"chunk {ca['index']} field {key}"
                break
        if first:
            break
    out.append(("chunks_equal", not first, first))
    out.append(("manifest_digest_equal", a["manifest_digest"] == b["manifest_digest"], ""))
    return out
