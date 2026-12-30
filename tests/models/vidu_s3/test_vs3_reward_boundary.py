# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU tests of the Vidu S3 reward-input boundary (RFC #1015 row 43)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from rl_engine.validation.models import vidu_s3_reward_boundary as rb


def _spec(**kw) -> rb.DecodeSpec:
    base = dict(
        video_decoder="lightvae_streaming",
        video_decoder_sha256="a" * 64,
        video_encoder_sha256="b" * 64,
        video_dtype="bf16",
        height=16,
        width=16,
        fps=24,
        audio_decoder="dac",
        audio_decoder_sha256="c" * 64,
        audio_dtype="fp32",
        sample_rate=48000,
        audio_channels=2,
        chunk_latent_frames=(3, 3),
    )
    base.update(kw)
    return rb.DecodeSpec(**base)


def _chunk(i: int, seed: int = 0) -> rb.ChunkInput:
    g = torch.Generator().manual_seed(seed + i)
    lat = torch.randn(48, 3, 2, 2, generator=g)
    frames = rb.frames_to_uint8(torch.rand(5, 3, 16, 16, generator=g) * 2 - 1)
    pcm = rb.waveform_to_pcm16(torch.rand(2, 480, generator=g) * 2 - 1)
    return rb.build_chunk_input(i, lat, frames, pcm=pcm)


def test_pixel_rule_matches_released_formula() -> None:
    x = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0, 3.0, -3.0]).reshape(1, 1, 1, 7).repeat(1, 3, 1, 1)
    got = rb.frames_to_uint8(x)[0, 0, :, 0].tolist()
    # px = 0.5*(x+1); trunc(clamp(px*255+0.5, 0, 255))
    assert got == [0, 64, 128, 191, 255, 255, 0]


def test_pcm_rule_clips_rounds_and_interleaves() -> None:
    wave = torch.tensor([[0.0, 1.0, -1.0, 2.0], [0.5, -0.5, 0.25, -2.0]])
    pcm = np.frombuffer(rb.waveform_to_pcm16(wave), dtype="<i2")
    assert pcm.tolist() == [0, 16384, 32767, -16384, -32767, 8192, 32767, -32767]
    assert rb.waveform_to_pcm16(wave[None]) == rb.waveform_to_pcm16(wave)


def test_tensor_hash_sees_dtype_shape_and_bytes() -> None:
    t = torch.arange(8, dtype=torch.float32)
    assert rb.tensor_sha256(t) == rb.tensor_sha256(t.clone())
    assert rb.tensor_sha256(t) != rb.tensor_sha256(t.reshape(2, 4))
    assert rb.tensor_sha256(t) != rb.tensor_sha256(t.to(torch.float64))
    u = t.clone()
    u[3] += 1e-6
    assert rb.tensor_sha256(t) != rb.tensor_sha256(u)
    assert rb.tensor_sha256(t.bfloat16())  # bf16 is hashable


def test_spec_digest_changes_with_every_field() -> None:
    base = _spec().digest()
    assert base == _spec().digest()
    for f in dataclasses.fields(rb.DecodeSpec):
        value = getattr(_spec(), f.name)
        if isinstance(value, str):
            new = value + "x"
        elif isinstance(value, int):
            new = value + 1
        else:
            new = value + (9,)
        assert _spec(**{f.name: new}).digest() != base, f.name


def test_manifest_is_reproducible_and_order_checked() -> None:
    a = rb.build_manifest(_spec(), [_chunk(0), _chunk(1)], reward_ref="r0").to_json()
    b = rb.build_manifest(_spec(), [_chunk(0), _chunk(1)], reward_ref="r0").to_json()
    assert a == b
    assert all(ok for _, ok, _ in rb.compare_manifests(a, b))
    with pytest.raises(ValueError, match="indices"):
        rb.build_manifest(_spec(chunk_latent_frames=(3, 3)), [_chunk(1), _chunk(0)])
    with pytest.raises(ValueError, match="pins 2 chunks"):
        rb.build_manifest(_spec(), [_chunk(0)])


def test_compare_names_first_differing_chunk_and_field() -> None:
    a = rb.build_manifest(_spec(), [_chunk(0), _chunk(1)]).to_json()
    other = [_chunk(0), _chunk(1, seed=7)]
    b = rb.build_manifest(_spec(), other).to_json()
    res = {name: (ok, why) for name, ok, why in rb.compare_manifests(a, b)}
    assert res["chunks_equal"][0] is False
    assert res["chunks_equal"][1].startswith("chunk 1 field ")
    assert res["manifest_digest_equal"][0] is False
    assert res["spec_digest_equal"][0] is True


def test_reward_input_checks_catch_grad_dtype_and_layout() -> None:
    spec = _spec()
    good = rb.frames_to_uint8(torch.zeros(2, 3, 16, 16))
    assert all(ok for _, ok in rb.check_reward_input(spec, good, b"\0" * 8))
    bad_dtype = {n: ok for n, ok in rb.check_reward_input(spec, good.float())}
    assert bad_dtype["frames_uint8"] is False
    bad_res = {n: ok for n, ok in rb.check_reward_input(spec, good[:, :8])}
    assert bad_res["frames_resolution"] is False
    odd = {n: ok for n, ok in rb.check_reward_input(spec, good, b"\0" * 5)}
    assert odd["pcm_whole_samples"] is False

    x = torch.zeros(1, 3, 4, 4, requires_grad=True)
    out = {n: ok for n, ok in rb.check_float_input(spec, x * 2)}
    assert out["decoder_output_no_grad"] is False
    assert all(ok for _, ok in rb.check_float_input(spec, torch.zeros(1, 3, 4, 4)))
    nan = torch.zeros(1, 3, 4, 4)
    nan[0, 0, 0, 0] = float("nan")
    assert dict(rb.check_float_input(spec, nan))["decoder_output_finite"] is False


def test_manifest_carries_no_tensor_values() -> None:
    body = rb.build_manifest(_spec(), [_chunk(0), _chunk(1)]).to_json()
    text = repr(body)
    assert "tensor(" not in text
    for chunk in body["chunks"]:
        assert len(chunk["frames_sha256"]) == 64
        assert chunk["samples"] == 480


@pytest.mark.parametrize("shape", [(2, 2, 8), (0, 2, 8), (1, 1, 2, 8), ()])
def test_pcm_refuses_batches_instead_of_dropping_samples(shape) -> None:
    with pytest.raises(ValueError, match="expected"):
        rb.waveform_to_pcm16(torch.zeros(shape))
