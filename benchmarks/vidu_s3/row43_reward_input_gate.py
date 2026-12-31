# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 43 gate: the reward-input boundary on the released decoders.

Runs the released streaming LightVAE video decoder and the released DAC audio decoder on
fixed-seed synthetic latents (no engine run; this gate tests the decode path, not the
quality of a trajectory) and checks that what a reward model would receive is pinned:

* two fresh decoder instances give bitwise-equal frames and PCM bytes, chunk by chunk;
* the released pixel and PCM conversions equal the reference rules of
  ``rl_engine.validation.models.vidu_s3_reward_boundary`` bit for bit;
* decoder outputs are finite, detached and the right shape; the frame counts follow the
  released ``1 + 4 (T - 1)`` / ``4 T`` rule;
* the manifest (spec digest, checkpoint hashes, latent / frame / PCM hashes) is identical
  between the two instances, and with ``--against`` between two processes.

Reported, never gated: whether decoding all latent frames in one call equals the chunked
decode (it is the reason the chunk split is part of the pinned spec).

Usage (native engine env, one GPU)::

    python benchmarks/vidu_s3/row43_reward_input_gate.py --upstream <engine checkout> \
        --model-root <dir> --out report.json --manifest-out manifest.json [--against other.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import torch  # noqa: E402

from benchmarks.vidu_s3._gate import Gate  # noqa: E402
from rl_engine.validation.models import vidu_s3_reward_boundary as rb  # noqa: E402

VIDEO_CHUNKS = (3, 3, 3)
AUDIO_LATENT_STEPS = 30
LATENT_HW = 32  # Wan2.2 VAE stride 16 -> 512 x 512
AVATAR_FPS = 24


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def video_latents() -> list[torch.Tensor]:
    out = []
    for i, t in enumerate(VIDEO_CHUNKS):
        g = torch.Generator().manual_seed(4300 + i)
        out.append(torch.randn(48, t, LATENT_HW, LATENT_HW, generator=g))
    return out


def audio_latents() -> list[torch.Tensor]:
    out = []
    for i in range(len(VIDEO_CHUNKS)):
        g = torch.Generator().manual_seed(4400 + i)
        out.append(torch.randn(64, AUDIO_LATENT_STEPS, generator=g))
    return out


def build_video(upstream_cfg: dict):
    from engine.video_vae.wvae import WVAEProcessor

    vae = WVAEProcessor(
        upstream_cfg["vae"],
        use_light_decoder=True,
        studentPath=upstream_cfg["light"],
        pruning_rate=0.75,
        use_ema=True,
        decoder_only=False,
        dtype="bf16",
        parallel=False,
    )
    vae.initialize()
    return vae


def decode_video(vae, latents: list[torch.Tensor]):
    """Streaming decode of every chunk; returns raw float, released uint8 and reference uint8."""
    raw, released, reference = [], [], []
    try:
        for z in latents:
            frames = vae.streaming_decode_chunk(z)
            raw.append(frames)
            released.append(torch.from_numpy(vae.diff_to_uint8_pixels(frames)))
            reference.append(rb.frames_to_uint8(frames.detach()).cpu())
    finally:
        vae.streaming_decode_finish()
    return raw, released, reference


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--model-root", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--manifest-out", default=None)
    ap.add_argument("--against", default=None, help="manifest of another process to compare with")
    a = ap.parse_args()

    sys.path.insert(0, a.upstream)
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        os.environ.setdefault("MASTER_PORT", str(s.getsockname()[1]))
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")

    from engine.audio_vae import DacAudioVAE

    root = a.model_root
    cfg = {
        "vae": os.path.join(root, "local/video_vae/Wan2.2_VAE.pth"),
        "light": os.path.join(root, "lightvae/decoder.safetensors"),
        "dac": os.path.join(root, "audio_vae"),
    }
    g = Gate("vidu_s3_reward_input_boundary")
    vlat, alat = video_latents(), audio_latents()

    vae_sha = file_sha256(cfg["vae"])
    light_sha = file_sha256(cfg["light"])
    dac_sha = file_sha256(os.path.join(cfg["dac"], "model.safetensors"))
    # The pinned frame counts of the released chunking: 1 + 4 (T - 1) first, then 4 T.
    expected_frames = [1 + 4 * (t - 1) if i == 0 else 4 * t for i, t in enumerate(VIDEO_CHUNKS)]
    spec = rb.DecodeSpec(
        video_decoder="lightvae_streaming_p0.75_ema",
        video_decoder_sha256=light_sha,
        video_encoder_sha256=vae_sha,
        video_dtype="bf16",
        height=LATENT_HW * 16,
        width=LATENT_HW * 16,
        fps=AVATAR_FPS,
        audio_decoder="dac_vae_48k",
        audio_decoder_sha256=dac_sha,
        audio_dtype="fp32",
        sample_rate=48000,
        audio_channels=2,
        chunk_latent_frames=VIDEO_CHUNKS,
    )
    g.flag("spec_digest_stable", spec.digest() == rb.DecodeSpec(**vars(spec)).digest())

    runs = []
    for inst in ("a", "b"):
        vae = build_video(cfg)
        raw, released, reference = decode_video(vae, vlat)
        dac = DacAudioVAE.from_config({"path": cfg["dac"], "device": "cuda", "dtype": "fp32"})
        pcm_reference: list[bytes] = []
        wave_raw: list[torch.Tensor] = []
        for z in alat:
            wave = dac.decode(z.cuda())
            wave_raw.append(wave)
            pcm_reference.append(rb.waveform_to_pcm16(wave))
        runs.append(
            dict(
                vae=vae,
                raw=raw,
                released=released,
                reference=reference,
                wave=wave_raw,
                pcm=pcm_reference,
            )
        )
        del dac
    ra, rb_ = runs

    # 1. Fresh instances agree bitwise, chunk by chunk.
    g.flag(
        "video_frames_bitwise_across_instances",
        all(torch.equal(x, y) for x, y in zip(ra["released"], rb_["released"])),
    )
    g.flag(
        "video_float_bitwise_across_instances",
        all(torch.equal(x, y) for x, y in zip(ra["raw"], rb_["raw"])),
    )
    g.flag("pcm_bytes_bitwise_across_instances", ra["pcm"] == rb_["pcm"])

    # 2. Released conversions == reference rules.
    g.flag(
        "released_pixel_rule_equals_reference",
        all(torch.equal(x, y) for x, y in zip(ra["released"], ra["reference"])),
    )
    try:
        from engine.runtime.front import _waveform_bytes

        released_pcm = [_waveform_bytes(w) for w in ra["wave"]]
        g.flag("released_pcm_rule_equals_reference", released_pcm == ra["pcm"])
    except Exception as exc:  # noqa: BLE001 - reported as a failed check
        g.flag("released_pcm_rule_equals_reference", False, error=type(exc).__name__)

    # 3. Output shape, finiteness, detachment, frame counts.
    counts = [int(x.shape[0]) for x in ra["released"]]
    g.flag("frame_counts_follow_released_rule", counts == expected_frames, counts=counts)
    flags = []
    for raw, frames, pcm in zip(ra["raw"], ra["released"], ra["pcm"]):
        flags += [ok for _, ok in rb.check_float_input(spec, raw)]
        flags += [ok for _, ok in rb.check_reward_input(spec, frames, pcm)]
    g.flag("reward_input_checks_all_pass", all(flags), n=len(flags))
    g.flag(
        "decoder_outputs_detached",
        all(not t.requires_grad for t in ra["raw"])
        and all(not w.requires_grad for w in ra["wave"]),
    )

    # 4. Manifest equality between instances.
    def manifest(run: dict) -> dict:
        chunks = [
            rb.build_chunk_input(
                i, vlat[i], run["released"][i], audio_latent=alat[i], pcm=run["pcm"][i]
            )
            for i in range(len(vlat))
        ]
        return rb.build_manifest(spec, chunks, reward_ref="external-reward-id").to_json()

    ma, mb = manifest(ra), manifest(rb_)
    for name, ok, why in rb.compare_manifests(ma, mb):
        g.flag(f"manifest_{name}", ok, why=why)
    g.digests["manifest"] = ma["manifest_digest"]
    g.digests["spec"] = ma["spec_digest"]
    if a.manifest_out:
        with open(a.manifest_out, "w") as f:
            json.dump(ma, f, indent=1, sort_keys=True)
    if a.against:
        with open(a.against) as f:
            other = json.load(f)
        for name, ok, why in rb.compare_manifests(ma, other):
            g.flag(f"across_processes_{name}", ok, why=why)

    # 5. Reported only: one call over all latent frames vs the chunked decode.
    vae = build_video(cfg)
    try:
        whole = vae.streaming_decode_chunk(torch.cat(vlat, dim=1))
        whole_u8 = torch.from_numpy(vae.diff_to_uint8_pixels(whole))
    finally:
        vae.streaming_decode_finish()
    chunked = torch.cat(ra["released"], dim=0)
    g.flag(
        "whole_decode_equals_chunked_decode",
        bool(whole_u8.shape == chunked.shape and torch.equal(whole_u8, chunked)),
        gated=False,
        kind="report",
        frames=int(whole_u8.shape[0]),
    )
    g.note(
        f"synthetic fixed-seed latents; {len(vlat)} chunks, frame counts {counts}, "
        f"{LATENT_HW * 16}x{LATENT_HW * 16}, pcm samples per chunk "
        f"{AUDIO_LATENT_STEPS * 960}"
    )
    return g.finish(a.out)


if __name__ == "__main__":
    sys.exit(main())
