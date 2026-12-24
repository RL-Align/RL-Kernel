# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU/GPU tests for Kandinsky time embeddings and block modulation (RFC #1209 row 12)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.kandinsky.checkpoint import load_lite_manifest
from rl_engine.models.kandinsky.schedule import (
    KANDINSKY_LITE_EULER_CONFIG,
    StaticShiftEulerSchedule,
)
from rl_engine.models.kandinsky.time_modulation import (
    BlockModulationParams,
    Kandinsky6Modulation,
    Kandinsky6TextEmbeddings,
    Kandinsky6TimeEmbeddings,
    KandinskyFusedBlockModulation,
    KandinskyFusedBlockModulationOutput,
    KandinskyTimeModulation,
    ModulationParams,
    TimeModulationError,
    TimestepEmbedding,
    Timesteps,
    get_timestep_embedding,
)

_CONTRACT = load_contract()

# Pinned 50-step grid reference timesteps: first, middle and final.
_REFERENCE_TIMESTEP_INDICES = (0, 25, 49)
_PINNED_REFERENCE_TIMESTEPS = (1000.0, 829.0320434570312, 24.414066314697266)

_MODEL_DIM = 12
_MODEL_DIM_A = 8
_TIME_DIM = 6
_TIME_DIM_A = 6
_TEXT_DIM = 5
_BATCH = 3


def _ws1_tol(judgment: str, op_class: str, dtype: torch.dtype) -> dict[str, float]:
    """WS1 tier from the shared contract; no row-private thresholds."""
    spec = resolve_tolerance(_CONTRACT, judgment=judgment, op_class=op_class, dtype=dtype)
    return {"atol": spec.atol, "rtol": spec.rtol}


ELEMENTWISE_TOL = _ws1_tol("forward_accuracy", "elementwise", torch.float32)
REDUCTION_TOL = _ws1_tol("forward_accuracy", "reduction", torch.float32)
GRADIENT_TOL = _ws1_tol("gradient_accuracy", "reduction", torch.float32)
BF16_ELEMENTWISE_TOL = _ws1_tol("forward_accuracy", "elementwise", torch.bfloat16)
BF16_GRADIENT_TOL = _ws1_tol("gradient_accuracy", "reduction", torch.bfloat16)


def _reference_timesteps() -> torch.Tensor:
    schedule = StaticShiftEulerSchedule.build(KANDINSKY_LITE_EULER_CONFIG, 50)
    indices = torch.tensor(_REFERENCE_TIMESTEP_INDICES, dtype=torch.long)
    timesteps = schedule.timesteps[indices]
    assert torch.equal(
        timesteps,
        torch.tensor(_PINNED_REFERENCE_TIMESTEPS, dtype=torch.float32),
    )
    return timesteps


def _fused_block_time_embeddings() -> tuple[torch.Tensor, torch.Tensor]:
    """Build video/audio time embeddings from the first/middle/final timesteps."""
    reference = _reference_timesteps()
    state = torch.get_rng_state()
    try:
        torch.manual_seed(101)
        video_embeddings = Kandinsky6TimeEmbeddings(_MODEL_DIM, _TIME_DIM)
        torch.manual_seed(103)
        audio_embeddings = Kandinsky6TimeEmbeddings(_MODEL_DIM_A, _TIME_DIM_A)
        video = video_embeddings(reference).detach()
        audio = audio_embeddings(reference.flip(0)).detach()
    finally:
        torch.set_rng_state(state)
    assert video.shape == (_BATCH, _TIME_DIM)
    assert audio.shape == (_BATCH, _TIME_DIM_A)
    assert not torch.equal(video, audio)
    return video, audio


def _pinned_timestep_embedding(
    timesteps: torch.Tensor,
    embedding_dim: int,
    *,
    flip_sin_to_cos: bool = True,
    downscale_freq_shift: float = 0.0,
    scale: float = 1.0,
    max_period: int = 10000,
) -> torch.Tensor:
    """Independent copy of the pinned Diffusers timestep embedding math."""
    half_dim = embedding_dim // 2
    exponent = -math.log(max_period) * torch.arange(
        start=0,
        end=half_dim,
        dtype=torch.float32,
        device=timesteps.device,
    )
    exponent = exponent / (half_dim - downscale_freq_shift)
    emb = torch.exp(exponent)
    emb = timesteps[:, None].float() * emb[None, :]
    emb = scale * emb
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if flip_sin_to_cos:
        emb = torch.cat([emb[:, half_dim:], emb[:, :half_dim]], dim=-1)
    if embedding_dim % 2 == 1:
        emb = F.pad(emb, (0, 1, 0, 0))
    return emb


def _reference_time_embeddings(
    timesteps: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    *,
    cast_dtype: torch.dtype | None = None,
    compute_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    embed = _pinned_timestep_embedding(timesteps, w1.shape[1])
    if cast_dtype is not None:
        embed = embed.to(cast_dtype)
    if compute_dtype is not None:
        embed = embed.to(compute_dtype)
        w1, b1, w2, b2 = (tensor.to(compute_dtype) for tensor in (w1, b1, w2, b2))
    return F.linear(F.silu(F.linear(embed, w1, b1)), w2, b2)


def _reference_text_embeddings(
    x: torch.Tensor,
    w_in: torch.Tensor,
    b_in: torch.Tensor,
    norm_w: torch.Tensor,
    norm_b: torch.Tensor,
    *,
    compute_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if compute_dtype is not None:
        x = x.to(compute_dtype)
        w_in, b_in, norm_w, norm_b = (
            tensor.to(compute_dtype) for tensor in (w_in, b_in, norm_w, norm_b)
        )
    return F.layer_norm(F.linear(x, w_in, b_in), (w_in.shape[0],), norm_w, norm_b, eps=1e-5)


def _reference_modulation(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    input_cast: torch.dtype | None = None,
    compute_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if input_cast is not None:
        x = x.to(input_cast)
    if compute_dtype is not None:
        x = x.to(compute_dtype)
        weight = weight.to(compute_dtype)
        bias = bias.to(compute_dtype)
    return F.linear(F.silu(x), weight, bias)


def _reference_time_modulation(
    timesteps: torch.Tensor,
    pooled: torch.Tensor,
    params: dict[str, torch.Tensor],
    *,
    cast_dtype: torch.dtype | None = None,
    compute_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    outputs = []
    for prefix in ("video", "audio"):
        time_emb = _reference_time_embeddings(
            timesteps,
            params[f"{prefix}_time_embeddings.timestep_embedder.linear_1.weight"],
            params[f"{prefix}_time_embeddings.timestep_embedder.linear_1.bias"],
            params[f"{prefix}_time_embeddings.timestep_embedder.linear_2.weight"],
            params[f"{prefix}_time_embeddings.timestep_embedder.linear_2.bias"],
            cast_dtype=cast_dtype,
            compute_dtype=compute_dtype,
        )
        pooled_emb = _reference_text_embeddings(
            pooled,
            params[f"{prefix}_pooled_text_embeddings.in_layer.weight"],
            params[f"{prefix}_pooled_text_embeddings.in_layer.bias"],
            params[f"{prefix}_pooled_text_embeddings.norm.weight"],
            params[f"{prefix}_pooled_text_embeddings.norm.bias"],
            compute_dtype=compute_dtype,
        )
        outputs.append(time_emb + pooled_emb)
    return outputs[0], outputs[1]


def _reference_block_modulation(
    timesteps: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> BlockModulationParams:
    raw = _reference_modulation(timesteps, weight, bias, compute_dtype=torch.float32)
    groups = torch.chunk(raw, 3, dim=-1)
    return BlockModulationParams(
        *(ModulationParams(*torch.chunk(group, 3, dim=-1)) for group in groups)
    )


def _reference_cross_modulation(
    t_v: torch.Tensor,
    t_a: torch.Tensor,
    params: dict[str, torch.Tensor],
    *,
    model_dim: int,
    model_dim_a: int,
    cross_gates: bool,
    fix_modulation: bool,
) -> tuple[ModulationParams, ModulationParams]:
    t_va_mod = t_a if not fix_modulation else t_v
    t_av_mod = t_v if not fix_modulation else t_a
    va_raw = _reference_modulation(
        t_va_mod,
        params["va_modulation.out_layer.weight"],
        params["va_modulation.out_layer.bias"],
        compute_dtype=torch.float32,
    )
    av_raw = _reference_modulation(
        t_av_mod,
        params["av_modulation.out_layer.weight"],
        params["av_modulation.out_layer.bias"],
        compute_dtype=torch.float32,
    )
    if cross_gates:
        va = ModulationParams(*torch.split(va_raw, [model_dim, model_dim, model_dim_a], dim=-1))
        av = ModulationParams(*torch.split(av_raw, [model_dim_a, model_dim_a, model_dim], dim=-1))
    else:
        va = ModulationParams(*torch.chunk(va_raw, 3, dim=-1))
        av = ModulationParams(*torch.chunk(av_raw, 3, dim=-1))
    return va, av


def _reference_fused_block_output(
    block: KandinskyFusedBlockModulation,
    t_v: torch.Tensor,
    t_a: torch.Tensor,
    params: dict[str, torch.Tensor],
) -> KandinskyFusedBlockModulationOutput:
    video = _reference_block_modulation(
        t_v,
        params["video_dec_block.visual_modulation.out_layer.weight"],
        params["video_dec_block.visual_modulation.out_layer.bias"],
    )
    audio = _reference_block_modulation(
        t_a,
        params["audio_dec_block.visual_modulation.out_layer.weight"],
        params["audio_dec_block.visual_modulation.out_layer.bias"],
    )
    va, av = _reference_cross_modulation(
        t_v,
        t_a,
        params,
        model_dim=block.model_dim,
        model_dim_a=block.model_dim_a,
        cross_gates=block.cross_gates,
        fix_modulation=block.fix_modulation,
    )
    return KandinskyFusedBlockModulationOutput(video=video, audio=audio, va=va, av=av)


def _flatten_modulation_output(
    output: KandinskyFusedBlockModulationOutput,
) -> dict[str, torch.Tensor]:
    flattened: dict[str, torch.Tensor] = {}
    for stream_name in ("video", "audio"):
        stream = getattr(output, stream_name)
        for group_name in ("self_attention", "cross_attention", "feed_forward"):
            params = getattr(stream, group_name)
            for field in ("shift", "scale", "gate"):
                flattened[f"{stream_name}.{group_name}.{field}"] = getattr(params, field)
    for cross_name in ("va", "av"):
        params = getattr(output, cross_name)
        for field in ("shift", "scale", "gate"):
            flattened[f"{cross_name}.{field}"] = getattr(params, field)
    return flattened


def _leaf_params(module: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().clone().requires_grad_(True)
        for name, parameter in module.named_parameters()
    }


def _detached_params(module: nn.Module) -> dict[str, torch.Tensor]:
    return {name: parameter.detach() for name, parameter in module.named_parameters()}


def _assert_close(candidate: torch.Tensor, reference: torch.Tensor, tol: dict) -> None:
    torch.testing.assert_close(
        candidate.detach().to(torch.float64),
        reference.detach().to(torch.float64),
        **tol,
    )


def _assert_not_close(candidate: torch.Tensor, reference: torch.Tensor, tol: dict) -> None:
    with pytest.raises(AssertionError):
        _assert_close(candidate, reference, tol)


def _module_grads(module: nn.Module) -> dict[str, torch.Tensor]:
    grads = {}
    for name, parameter in module.named_parameters():
        assert parameter.grad is not None, f"missing gradient for {name}"
        grads[name] = parameter.grad
    return grads


def test_get_timestep_embedding_matches_pinned_math():
    reference = _reference_timesteps()
    for dtype in (torch.float32, torch.bfloat16, torch.float64, torch.int64):
        timesteps = reference.to(dtype)
        for embedding_dim in (8, 9):
            got = get_timestep_embedding(timesteps, embedding_dim)
            want = _pinned_timestep_embedding(timesteps, embedding_dim)
            assert got.dtype == torch.float32
            assert got.device == timesteps.device
            assert tuple(got.shape) == (timesteps.numel(), embedding_dim)
            assert torch.equal(got, want)
            if embedding_dim % 2 == 1:
                assert torch.count_nonzero(got[:, -1]) == 0


def test_get_timestep_embedding_supports_pinned_parameters():
    timesteps = _reference_timesteps()
    got = get_timestep_embedding(
        timesteps,
        8,
        flip_sin_to_cos=False,
        downscale_freq_shift=1,
        scale=2.5,
        max_period=1000,
    )
    want = _pinned_timestep_embedding(
        timesteps,
        8,
        flip_sin_to_cos=False,
        downscale_freq_shift=1,
        scale=2.5,
        max_period=1000,
    )
    assert torch.equal(got, want)


def test_time_modulation_matches_fp32_reference_forward_and_gradients():
    torch.manual_seed(17)
    module = KandinskyTimeModulation(
        model_dim=_MODEL_DIM,
        time_dim=_TIME_DIM,
        model_dim_a=_MODEL_DIM_A,
        time_dim_a=_TIME_DIM_A,
        in_text_dim2=_TEXT_DIM,
    )
    timesteps = _reference_timesteps()
    generator = torch.Generator().manual_seed(29)
    pooled = torch.randn(_BATCH, _TEXT_DIM, generator=generator)
    upstream_video = torch.randn(_BATCH, _TIME_DIM, generator=generator)
    upstream_audio = torch.randn(_BATCH, _TIME_DIM_A, generator=generator)

    timestep_candidate = timesteps.clone().requires_grad_(True)
    pooled_candidate = pooled.clone().requires_grad_(True)
    output = module(timestep_candidate, pooled_candidate)
    assert output.video_temb is output.video
    assert output.audio_temb is output.audio
    assert output.video.shape == (_BATCH, _TIME_DIM)
    assert output.audio.shape == (_BATCH, _TIME_DIM_A)
    assert output.video.dtype == torch.float32
    assert output.audio.dtype == torch.float32
    loss_candidate = (output.video * upstream_video).sum() + (output.audio * upstream_audio).sum()
    loss_candidate.backward()

    timestep_reference = timesteps.clone().requires_grad_(True)
    pooled_reference = pooled.clone().requires_grad_(True)
    params_reference = _leaf_params(module)
    video_reference, audio_reference = _reference_time_modulation(
        timestep_reference,
        pooled_reference,
        params_reference,
        cast_dtype=torch.float32,
        compute_dtype=torch.float32,
    )
    loss_reference = (video_reference * upstream_video).sum() + (
        audio_reference * upstream_audio
    ).sum()
    loss_reference.backward()

    _assert_close(output.video, video_reference, ELEMENTWISE_TOL)
    _assert_close(output.audio, audio_reference, ELEMENTWISE_TOL)
    _assert_close(loss_candidate, loss_reference, REDUCTION_TOL)
    _assert_not_close(output.video, output.audio, ELEMENTWISE_TOL)
    _assert_close(
        timestep_candidate.grad,
        timestep_reference.grad,
        GRADIENT_TOL,
    )
    _assert_close(
        pooled_candidate.grad,
        pooled_reference.grad,
        GRADIENT_TOL,
    )
    candidate_grads = _module_grads(module)
    for name, reference_param in params_reference.items():
        _assert_close(candidate_grads[name], reference_param.grad, GRADIENT_TOL)


def test_pooled_clip_projection_contributes_to_both_streams():
    torch.manual_seed(31)
    module = KandinskyTimeModulation(
        model_dim=_MODEL_DIM,
        time_dim=_TIME_DIM,
        model_dim_a=_MODEL_DIM_A,
        time_dim_a=_TIME_DIM_A,
        in_text_dim2=_TEXT_DIM,
    )
    timesteps = _reference_timesteps()
    generator = torch.Generator().manual_seed(37)
    pooled = torch.randn(_BATCH, _TEXT_DIM, generator=generator)
    pooled_alt = pooled + torch.randn(_BATCH, _TEXT_DIM, generator=generator)

    output = module(timesteps, pooled)
    output_alt = module(timesteps, pooled_alt)
    video_time = module.video_time_embeddings(timesteps)
    video_pooled = module.video_pooled_text_embeddings(pooled)
    audio_time = module.audio_time_embeddings(timesteps)
    audio_pooled = module.audio_pooled_text_embeddings(pooled)

    _assert_close(output.video, video_time + video_pooled, ELEMENTWISE_TOL)
    _assert_close(output.audio, audio_time + audio_pooled, ELEMENTWISE_TOL)
    _assert_not_close(output.video, video_time, ELEMENTWISE_TOL)
    _assert_not_close(output.audio, audio_time, ELEMENTWISE_TOL)
    _assert_close(
        output_alt.video - output.video,
        module.video_pooled_text_embeddings(pooled_alt) - video_pooled,
        ELEMENTWISE_TOL,
    )
    _assert_close(
        output_alt.audio - output.audio,
        module.audio_pooled_text_embeddings(pooled_alt) - audio_pooled,
        ELEMENTWISE_TOL,
    )

    params = _detached_params(module)
    reference_video_pooled = _reference_text_embeddings(
        pooled,
        params["video_pooled_text_embeddings.in_layer.weight"],
        params["video_pooled_text_embeddings.in_layer.bias"],
        params["video_pooled_text_embeddings.norm.weight"],
        params["video_pooled_text_embeddings.norm.bias"],
        compute_dtype=torch.float32,
    )
    reference_audio_pooled = _reference_text_embeddings(
        pooled,
        params["audio_pooled_text_embeddings.in_layer.weight"],
        params["audio_pooled_text_embeddings.in_layer.bias"],
        params["audio_pooled_text_embeddings.norm.weight"],
        params["audio_pooled_text_embeddings.norm.bias"],
        compute_dtype=torch.float32,
    )
    _assert_close(video_pooled, reference_video_pooled, ELEMENTWISE_TOL)
    _assert_close(audio_pooled, reference_audio_pooled, ELEMENTWISE_TOL)
    assert module.video_pooled_text_embeddings.norm.elementwise_affine is True
    assert module.audio_pooled_text_embeddings.norm.elementwise_affine is True
    state_dict = module.state_dict()
    assert "video_pooled_text_embeddings.norm.weight" in state_dict
    assert "video_pooled_text_embeddings.norm.bias" in state_dict
    assert "audio_pooled_text_embeddings.norm.weight" in state_dict
    assert "audio_pooled_text_embeddings.norm.bias" in state_dict


@pytest.mark.parametrize("cross_gates", [False, True])
@pytest.mark.parametrize("fix_modulation", [False, True])
def test_fused_block_modulation_matches_fp32_reference_forward_and_gradients(
    cross_gates: bool,
    fix_modulation: bool,
):
    torch.manual_seed(41)
    block = KandinskyFusedBlockModulation(
        model_dim=_MODEL_DIM,
        time_dim=_TIME_DIM,
        model_dim_a=_MODEL_DIM_A,
        time_dim_a=_TIME_DIM_A,
        cross_gates=cross_gates,
        fix_modulation=fix_modulation,
    )
    video_timesteps, audio_timesteps = _fused_block_time_embeddings()

    video_candidate = video_timesteps.clone().requires_grad_(True)
    audio_candidate = audio_timesteps.clone().requires_grad_(True)
    output = block(video_candidate, audio_candidate)
    pieces = _flatten_modulation_output(output)
    generator = torch.Generator().manual_seed(43)
    upstream = {
        name: torch.randn(piece.shape, generator=generator) for name, piece in pieces.items()
    }
    loss_candidate = sum((piece * upstream[name]).sum() for name, piece in pieces.items())
    loss_candidate.backward()

    video_reference = video_timesteps.clone().requires_grad_(True)
    audio_reference = audio_timesteps.clone().requires_grad_(True)
    params_reference = _leaf_params(block)
    reference_output = _reference_fused_block_output(
        block,
        video_reference,
        audio_reference,
        params_reference,
    )
    reference_pieces = _flatten_modulation_output(reference_output)
    loss_reference = sum((piece * upstream[name]).sum() for name, piece in reference_pieces.items())
    loss_reference.backward()

    assert set(pieces) == set(reference_pieces)
    for name in pieces:
        _assert_close(pieces[name], reference_pieces[name], ELEMENTWISE_TOL)
    _assert_close(loss_candidate, loss_reference, REDUCTION_TOL)
    _assert_close(video_candidate.grad, video_reference.grad, GRADIENT_TOL)
    _assert_close(audio_candidate.grad, audio_reference.grad, GRADIENT_TOL)
    candidate_grads = _module_grads(block)
    for name, reference_param in params_reference.items():
        _assert_close(candidate_grads[name], reference_param.grad, GRADIENT_TOL)


@pytest.mark.parametrize("cross_gates", [False, True])
def test_cross_gates_split_shapes(cross_gates: bool):
    torch.manual_seed(47)
    block = KandinskyFusedBlockModulation(
        model_dim=_MODEL_DIM,
        time_dim=_TIME_DIM,
        model_dim_a=_MODEL_DIM_A,
        time_dim_a=_TIME_DIM_A,
        cross_gates=cross_gates,
        fix_modulation=True,
    )
    t_v, t_a = _fused_block_time_embeddings()
    output = block(t_v, t_a)
    assert tuple(output.video.self_attention.shift.shape) == (_BATCH, _MODEL_DIM)
    assert tuple(output.video.cross_attention.scale.shape) == (_BATCH, _MODEL_DIM)
    assert tuple(output.video.feed_forward.gate.shape) == (_BATCH, _MODEL_DIM)
    assert tuple(output.audio.self_attention.shift.shape) == (_BATCH, _MODEL_DIM_A)
    assert tuple(output.audio.cross_attention.scale.shape) == (_BATCH, _MODEL_DIM_A)
    assert tuple(output.audio.feed_forward.gate.shape) == (_BATCH, _MODEL_DIM_A)
    assert output.video_self_attention is output.video.self_attention
    assert output.video_cross_attention is output.video.cross_attention
    assert output.video_feed_forward is output.video.feed_forward
    assert output.audio_self_attention is output.audio.self_attention
    assert output.audio_cross_attention is output.audio.cross_attention
    assert output.audio_feed_forward is output.audio.feed_forward

    if cross_gates:
        expected_va = (_MODEL_DIM, _MODEL_DIM, _MODEL_DIM_A)
        expected_av = (_MODEL_DIM_A, _MODEL_DIM_A, _MODEL_DIM)
        assert block.va_modulation.num_params == 1
        assert block.av_modulation.num_params == 1
        assert block.va_modulation.out_layer.out_features == 2 * _MODEL_DIM + _MODEL_DIM_A
        assert block.av_modulation.out_layer.out_features == 2 * _MODEL_DIM_A + _MODEL_DIM
    else:
        expected_va = (_MODEL_DIM, _MODEL_DIM, _MODEL_DIM)
        expected_av = (_MODEL_DIM_A, _MODEL_DIM_A, _MODEL_DIM_A)
        assert block.va_modulation.num_params == 3
        assert block.av_modulation.num_params == 3
        assert block.va_modulation.out_layer.out_features == 3 * _MODEL_DIM
        assert block.av_modulation.out_layer.out_features == 3 * _MODEL_DIM_A
    assert (
        tuple(piece.shape[-1] for piece in (output.va.shift, output.va.scale, output.va.gate))
        == expected_va
    )
    assert (
        tuple(piece.shape[-1] for piece in (output.av.shift, output.av.scale, output.av.gate))
        == expected_av
    )


@pytest.mark.parametrize("cross_gates", [False, True])
def test_cross_gate_source_exchange_is_rejected(cross_gates: bool):
    torch.manual_seed(57)
    block = KandinskyFusedBlockModulation(
        model_dim=_MODEL_DIM,
        time_dim=_TIME_DIM,
        model_dim_a=_MODEL_DIM_A,
        time_dim_a=_TIME_DIM_A,
        cross_gates=cross_gates,
        fix_modulation=True,
    )
    t_v, t_a = _fused_block_time_embeddings()
    output = block(t_v, t_a)
    if cross_gates:
        # Pinned cross_gates=True: the video stream consumes av.gate (model_dim)
        # and the audio stream consumes va.gate (model_dim_a).
        video_gate, audio_gate = output.av.gate, output.va.gate
        wrong_video_gate, wrong_audio_gate = output.va.gate, output.av.gate
    else:
        video_gate, audio_gate = output.va.gate, output.av.gate
        wrong_video_gate, wrong_audio_gate = output.av.gate, output.va.gate
    assert tuple(video_gate.shape) == (_BATCH, _MODEL_DIM)
    assert tuple(audio_gate.shape) == (_BATCH, _MODEL_DIM_A)
    video_signal = torch.ones(_BATCH, _MODEL_DIM)
    audio_signal = torch.ones(_BATCH, _MODEL_DIM_A)
    assert torch.isfinite(video_signal * video_gate).all()
    assert torch.isfinite(audio_signal * audio_gate).all()
    with pytest.raises(RuntimeError):
        _ = video_signal * wrong_video_gate
    with pytest.raises(RuntimeError):
        _ = audio_signal * wrong_audio_gate


def test_pinned_precision_map_keeps_time_and_modulation_fp32():
    torch.manual_seed(63)
    module = KandinskyTimeModulation(
        model_dim=_MODEL_DIM,
        time_dim=_TIME_DIM,
        model_dim_a=_MODEL_DIM_A,
        time_dim_a=_TIME_DIM_A,
        in_text_dim2=_TEXT_DIM,
    ).to(torch.bfloat16)
    module.cast_to_pinned_precision(torch.bfloat16)
    for prefix in ("video_time_embeddings", "audio_time_embeddings"):
        for name, parameter in getattr(module, prefix).named_parameters():
            assert parameter.dtype == torch.float32, f"{prefix}.{name}"
    for prefix in ("video_pooled_text_embeddings", "audio_pooled_text_embeddings"):
        for name, parameter in getattr(module, prefix).named_parameters():
            assert parameter.dtype == torch.bfloat16, f"{prefix}.{name}"

    timesteps = _reference_timesteps()
    pooled = torch.randn(_BATCH, _TEXT_DIM, dtype=torch.bfloat16)
    output = module(timesteps, pooled)
    assert output.video.dtype == torch.float32
    assert output.audio.dtype == torch.float32
    params = _detached_params(module)
    for prefix, stream in (("video", output.video), ("audio", output.audio)):
        time_emb = _reference_time_embeddings(
            timesteps,
            params[f"{prefix}_time_embeddings.timestep_embedder.linear_1.weight"],
            params[f"{prefix}_time_embeddings.timestep_embedder.linear_1.bias"],
            params[f"{prefix}_time_embeddings.timestep_embedder.linear_2.weight"],
            params[f"{prefix}_time_embeddings.timestep_embedder.linear_2.bias"],
            cast_dtype=torch.float32,
            compute_dtype=torch.float32,
        )
        pooled_emb = _reference_text_embeddings(
            pooled,
            params[f"{prefix}_pooled_text_embeddings.in_layer.weight"],
            params[f"{prefix}_pooled_text_embeddings.in_layer.bias"],
            params[f"{prefix}_pooled_text_embeddings.norm.weight"],
            params[f"{prefix}_pooled_text_embeddings.norm.bias"],
        )
        _assert_close(stream, time_emb + pooled_emb, ELEMENTWISE_TOL)

    # Wrongly casting timestep embeddings to BF16 changes both dtype and values.
    wrong_time = KandinskyTimeModulation(
        _MODEL_DIM, _TIME_DIM, _MODEL_DIM_A, _TIME_DIM_A, _TEXT_DIM
    ).to(torch.bfloat16)
    wrong_time.load_state_dict(module.state_dict(), strict=True)
    wrong_output = wrong_time(timesteps, pooled)
    assert wrong_output.video.dtype == torch.bfloat16
    assert wrong_output.audio.dtype == torch.bfloat16

    block = KandinskyFusedBlockModulation(
        _MODEL_DIM,
        _TIME_DIM,
        _MODEL_DIM_A,
        _TIME_DIM_A,
        cross_gates=True,
        fix_modulation=True,
    ).to(torch.bfloat16)
    block.cast_to_pinned_precision(torch.bfloat16)
    assert all(parameter.dtype == torch.float32 for parameter in block.parameters())
    t_v, t_a = _fused_block_time_embeddings()
    block_output = block(t_v, t_a)
    assert all(
        piece.dtype == torch.float32 for piece in _flatten_modulation_output(block_output).values()
    )
    with pytest.raises(TimeModulationError, match="execution_dtype"):
        module.cast_to_pinned_precision(torch.int64)
    with pytest.raises(TimeModulationError, match="execution_dtype"):
        block.cast_to_pinned_precision(torch.int64)


@pytest.mark.parametrize("fix_modulation", [False, True])
def test_fix_modulation_routing_and_swapped_embedding_sensitivity(fix_modulation: bool):
    torch.manual_seed(53)
    block = KandinskyFusedBlockModulation(
        model_dim=_MODEL_DIM,
        time_dim=_TIME_DIM,
        model_dim_a=_MODEL_DIM_A,
        time_dim_a=_TIME_DIM_A,
        cross_gates=True,
        fix_modulation=fix_modulation,
    )
    t_v, t_a = _fused_block_time_embeddings()
    params = _detached_params(block)

    output = block(t_v, t_a)
    expected_va, expected_av = _reference_cross_modulation(
        t_v,
        t_a,
        params,
        model_dim=_MODEL_DIM,
        model_dim_a=_MODEL_DIM_A,
        cross_gates=True,
        fix_modulation=fix_modulation,
    )
    for field in ("shift", "scale", "gate"):
        _assert_close(getattr(output.va, field), getattr(expected_va, field), ELEMENTWISE_TOL)
        _assert_close(getattr(output.av, field), getattr(expected_av, field), ELEMENTWISE_TOL)

    # Wrong routing (always the swapped mapping) must fail first-sensitivity comparisons.
    wrong_va, wrong_av = _reference_cross_modulation(
        t_v,
        t_a,
        params,
        model_dim=_MODEL_DIM,
        model_dim_a=_MODEL_DIM_A,
        cross_gates=True,
        fix_modulation=not fix_modulation,
    )
    _assert_not_close(output.va.shift, wrong_va.shift, ELEMENTWISE_TOL)
    _assert_not_close(output.va.gate, wrong_va.gate, ELEMENTWISE_TOL)
    _assert_not_close(output.av.shift, wrong_av.shift, ELEMENTWISE_TOL)
    _assert_not_close(output.av.gate, wrong_av.gate, ELEMENTWISE_TOL)

    # Verify the explicit routing convention: True -> va(t_v)/av(t_a), False -> swapped.
    if fix_modulation:
        routed_va = _reference_modulation(
            t_v,
            params["va_modulation.out_layer.weight"],
            params["va_modulation.out_layer.bias"],
            compute_dtype=torch.float32,
        )
        routed_av = _reference_modulation(
            t_a,
            params["av_modulation.out_layer.weight"],
            params["av_modulation.out_layer.bias"],
            compute_dtype=torch.float32,
        )
    else:
        routed_va = _reference_modulation(
            t_a,
            params["va_modulation.out_layer.weight"],
            params["va_modulation.out_layer.bias"],
            compute_dtype=torch.float32,
        )
        routed_av = _reference_modulation(
            t_v,
            params["av_modulation.out_layer.weight"],
            params["av_modulation.out_layer.bias"],
            compute_dtype=torch.float32,
        )
    va_shift, va_scale, va_gate = torch.split(
        routed_va, [_MODEL_DIM, _MODEL_DIM, _MODEL_DIM_A], dim=-1
    )
    av_shift, av_scale, av_gate = torch.split(
        routed_av, [_MODEL_DIM_A, _MODEL_DIM_A, _MODEL_DIM], dim=-1
    )
    _assert_close(output.va.shift, va_shift, ELEMENTWISE_TOL)
    _assert_close(output.va.scale, va_scale, ELEMENTWISE_TOL)
    _assert_close(output.va.gate, va_gate, ELEMENTWISE_TOL)
    _assert_close(output.av.shift, av_shift, ELEMENTWISE_TOL)
    _assert_close(output.av.scale, av_scale, ELEMENTWISE_TOL)
    _assert_close(output.av.gate, av_gate, ELEMENTWISE_TOL)

    # Swapping the stream time embeddings must change both visual and cross outputs.
    swapped = block(t_a, t_v)
    expected_swapped = _reference_fused_block_output(block, t_a, t_v, params)
    for name, reference_piece in _flatten_modulation_output(expected_swapped).items():
        _assert_close(
            _flatten_modulation_output(swapped)[name],
            reference_piece,
            ELEMENTWISE_TOL,
        )
    _assert_not_close(
        output.video.self_attention.shift,
        swapped.video.self_attention.shift,
        ELEMENTWISE_TOL,
    )
    _assert_not_close(
        output.audio.cross_attention.scale,
        swapped.audio.cross_attention.scale,
        ELEMENTWISE_TOL,
    )
    _assert_not_close(output.va.shift, swapped.va.shift, ELEMENTWISE_TOL)
    _assert_not_close(output.av.scale, swapped.av.scale, ELEMENTWISE_TOL)


def test_fused_block_accepts_time_embedding_pair():
    torch.manual_seed(59)
    block = KandinskyFusedBlockModulation(
        model_dim=_MODEL_DIM,
        time_dim=_TIME_DIM,
        model_dim_a=_MODEL_DIM_A,
        time_dim_a=_TIME_DIM_A,
        cross_gates=True,
        fix_modulation=True,
    )
    t_v, t_a = _fused_block_time_embeddings()
    separate = _flatten_modulation_output(block(t_v, t_a))
    paired = _flatten_modulation_output(block((t_v, t_a)))
    for name in separate:
        assert torch.equal(separate[name], paired[name])


def test_time_embeddings_bf16_cast_order_is_exact():
    torch.manual_seed(61)
    module = Kandinsky6TimeEmbeddings(_MODEL_DIM, _TIME_DIM).to(torch.bfloat16)
    timesteps = _reference_timesteps()
    output = module(timesteps)
    assert output.dtype == torch.bfloat16

    params = _detached_params(module)
    w1 = params["timestep_embedder.linear_1.weight"]
    b1 = params["timestep_embedder.linear_1.bias"]
    w2 = params["timestep_embedder.linear_2.weight"]
    b2 = params["timestep_embedder.linear_2.bias"]
    expected = _reference_time_embeddings(
        timesteps,
        w1,
        b1,
        w2,
        b2,
        cast_dtype=torch.bfloat16,
    )
    assert torch.equal(output, expected)

    # Casting timesteps to BF16 before the FP32 sinusoid gives a different result.
    wrong_embed = _pinned_timestep_embedding(timesteps.to(torch.bfloat16), _MODEL_DIM).to(
        torch.bfloat16
    )
    wrong = F.linear(F.silu(F.linear(wrong_embed, w1, b1)), w2, b2)
    assert not torch.equal(output, wrong)


def test_modulation_bf16_cast_order_is_exact():
    torch.manual_seed(67)
    module = Kandinsky6Modulation(_TIME_DIM, _MODEL_DIM, 3).to(torch.bfloat16)
    x = torch.randn(4, _TIME_DIM)
    output = module(x)
    assert output.dtype == torch.bfloat16
    params = _detached_params(module)
    weight = params["out_layer.weight"]
    bias = params["out_layer.bias"]
    expected = _reference_modulation(x, weight, bias, input_cast=torch.bfloat16)
    assert torch.equal(output, expected)

    wrong = F.linear(F.silu(x).to(torch.bfloat16), weight, bias)
    assert not torch.equal(output, wrong)


def test_time_modulation_bf16_exact_and_fp32_reference_gradients():
    torch.manual_seed(71)
    module = KandinskyTimeModulation(
        model_dim=_MODEL_DIM,
        time_dim=_TIME_DIM,
        model_dim_a=_MODEL_DIM_A,
        time_dim_a=_TIME_DIM_A,
        in_text_dim2=_TEXT_DIM,
    ).to(torch.bfloat16)
    timesteps = _reference_timesteps()
    generator = torch.Generator().manual_seed(73)
    pooled = torch.randn(_BATCH, _TEXT_DIM, generator=generator, dtype=torch.bfloat16)
    output = module(timesteps, pooled)
    assert output.video.dtype == torch.bfloat16
    assert output.audio.dtype == torch.bfloat16

    params_bf16 = _detached_params(module)
    exact_video, exact_audio = _reference_time_modulation(
        timesteps,
        pooled,
        params_bf16,
        cast_dtype=torch.bfloat16,
    )
    assert torch.equal(output.video, exact_video)
    assert torch.equal(output.audio, exact_audio)

    timestep_candidate = timesteps.clone().requires_grad_(True)
    pooled_candidate = pooled.clone().requires_grad_(True)
    candidate_output = module(timestep_candidate, pooled_candidate)
    upstream_video = torch.randn(_BATCH, _TIME_DIM, generator=generator)
    upstream_audio = torch.randn(_BATCH, _TIME_DIM_A, generator=generator)
    loss_candidate = (candidate_output.video.float() * upstream_video).sum() + (
        candidate_output.audio.float() * upstream_audio
    ).sum()
    loss_candidate.backward()

    timestep_reference = timesteps.clone().requires_grad_(True)
    pooled_reference = pooled.float().clone().requires_grad_(True)
    params_reference = {
        name: parameter.float().clone().requires_grad_(True)
        for name, parameter in params_bf16.items()
    }
    video_reference, audio_reference = _reference_time_modulation(
        timestep_reference,
        pooled_reference,
        params_reference,
        cast_dtype=torch.bfloat16,
        compute_dtype=torch.float32,
    )
    loss_reference = (video_reference * upstream_video).sum() + (
        audio_reference * upstream_audio
    ).sum()
    loss_reference.backward()

    _assert_close(candidate_output.video, video_reference, BF16_ELEMENTWISE_TOL)
    _assert_close(candidate_output.audio, audio_reference, BF16_ELEMENTWISE_TOL)
    _assert_close(loss_candidate, loss_reference, BF16_ELEMENTWISE_TOL)
    _assert_close(timestep_candidate.grad, timestep_reference.grad, BF16_GRADIENT_TOL)
    _assert_close(
        pooled_candidate.grad.float(),
        pooled_reference.grad,
        BF16_GRADIENT_TOL,
    )
    candidate_grads = _module_grads(module)
    for name, reference_param in params_reference.items():
        _assert_close(
            candidate_grads[name].float(),
            reference_param.grad,
            BF16_GRADIENT_TOL,
        )


def test_lite_state_dict_suffixes_and_shapes_match_pinned_manifest():
    manifest = load_lite_manifest()
    component = manifest.component("transformer")
    pinned_tensors: dict[str, tuple[str, tuple[int, ...]]] = {}
    for pinned_file in component.files.values():
        pinned_tensors.update(pinned_file.tensors)
    assert component.config_expect["cross_gates"] is True
    assert component.config_expect["fix_modulation"] is True

    time_modulation = KandinskyTimeModulation(
        model_dim=component.config_expect["model_dim"],
        time_dim=component.config_expect["time_dim"],
        model_dim_a=component.config_expect["model_dim_a"],
        time_dim_a=component.config_expect["time_dim_a"],
        in_text_dim2=768,
    )
    stream_prefixes = (
        "video_time_embeddings.",
        "audio_time_embeddings.",
        "video_pooled_text_embeddings.",
        "audio_pooled_text_embeddings.",
    )
    expected_time_modulation = {
        name: shape
        for name, (_, shape) in pinned_tensors.items()
        if name.startswith(stream_prefixes)
    }
    time_modulation_state = time_modulation.state_dict()
    assert set(time_modulation_state) == set(expected_time_modulation)
    for name, shape in expected_time_modulation.items():
        assert tuple(time_modulation_state[name].shape) == shape
        assert time_modulation_state[name].dtype == torch.float32

    fused = KandinskyFusedBlockModulation(
        model_dim=component.config_expect["model_dim"],
        time_dim=component.config_expect["time_dim"],
        model_dim_a=component.config_expect["model_dim_a"],
        time_dim_a=component.config_expect["time_dim_a"],
        cross_gates=True,
        fix_modulation=True,
    )
    block_prefix = "visual_transformer_blocks.0."
    modulation_tokens = ("visual_modulation", "va_modulation", "av_modulation")
    expected_fused = {
        name[len(block_prefix) :]: shape
        for name, (_, shape) in pinned_tensors.items()
        if name.startswith(block_prefix) and any(token in name for token in modulation_tokens)
    }
    assert len(expected_fused) == 8
    fused_state = fused.state_dict()
    assert set(fused_state) == set(expected_fused)
    for name, shape in expected_fused.items():
        assert tuple(fused_state[name].shape) == shape
        assert fused_state[name].dtype == torch.float32


@pytest.mark.parametrize(
    ("factory", "match"),
    [
        (lambda: Kandinsky6TimeEmbeddings(7, 4), "model_dim must be even"),
        (lambda: Kandinsky6TimeEmbeddings(0, 4), "model_dim must be a positive integer"),
        (lambda: Kandinsky6TimeEmbeddings(8, 0), "time_dim must be a positive integer"),
        (lambda: Kandinsky6TimeEmbeddings(8.0, 4), "model_dim must be a positive integer"),
        (lambda: Kandinsky6TimeEmbeddings(True, 4), "model_dim must be a positive integer"),
        (lambda: Kandinsky6TextEmbeddings(0, 4), "text_dim must be a positive integer"),
        (lambda: Kandinsky6TextEmbeddings(4, -1), "model_dim must be a positive integer"),
        (lambda: Kandinsky6Modulation(0, 4, 1), "time_dim must be a positive integer"),
        (lambda: Kandinsky6Modulation(4, 0, 1), "model_dim must be a positive integer"),
        (lambda: Kandinsky6Modulation(4, 4, 0), "num_params must be a positive integer"),
        (lambda: KandinskyFusedBlockModulation(0, 4), "model_dim must be a positive integer"),
        (
            lambda: KandinskyFusedBlockModulation(4, 4, 0, 4),
            "model_dim_a must be a positive integer",
        ),
        (lambda: KandinskyFusedBlockModulation(4, 4, 4, 4, 1), "cross_gates must be a boolean"),
        (
            lambda: KandinskyFusedBlockModulation(4, 4, 4, 4, fix_modulation="yes"),
            "fix_modulation must be a boolean",
        ),
        (
            lambda: KandinskyTimeModulation(4, 4, in_text_dim2=0),
            "in_text_dim2 must be a positive integer",
        ),
        (
            lambda: KandinskyTimeModulation(4, 4, in_text_dim2=6, pooled_text_dim=8),
            "disagree",
        ),
        (lambda: Timesteps(8, flip_sin_to_cos=1), "flip_sin_to_cos must be a boolean"),
        (
            lambda: Timesteps(8, downscale_freq_shift=4.0),
            "half_dim - downscale_freq_shift must be positive",
        ),
        (lambda: Timesteps(8, scale=float("nan")), "scale must be a finite number"),
        (lambda: TimestepEmbedding(8, 4, act_fn="gelu"), "only the pinned silu activation"),
    ],
)
def test_rejects_invalid_configuration(factory, match):
    with pytest.raises(TimeModulationError, match=match):
        factory()


def test_rejects_invalid_timestep_embedding_inputs():
    with pytest.raises(TimeModulationError, match="must be a torch.Tensor"):
        get_timestep_embedding([1.0], 8)
    with pytest.raises(TimeModulationError, match="1-D"):
        get_timestep_embedding(torch.zeros(2, 2), 8)
    with pytest.raises(TimeModulationError, match="1-D"):
        get_timestep_embedding(torch.tensor(1.0), 8)
    with pytest.raises(TimeModulationError, match="real-valued"):
        get_timestep_embedding(torch.zeros(2, dtype=torch.complex64), 8)
    with pytest.raises(TimeModulationError, match="embedding_dim"):
        get_timestep_embedding(torch.zeros(2), 0)
    with pytest.raises(TimeModulationError, match="at least 2"):
        get_timestep_embedding(torch.zeros(2), 1)
    with pytest.raises(TimeModulationError, match="max_period must be positive"):
        get_timestep_embedding(torch.zeros(2), 8, max_period=0)
    with pytest.raises(TimeModulationError, match="max_period must be a finite number"):
        get_timestep_embedding(torch.zeros(2), 8, max_period=float("inf"))
    with pytest.raises(TimeModulationError, match="downscale_freq_shift"):
        get_timestep_embedding(torch.zeros(2), 8, downscale_freq_shift=4.0)


def test_rejects_invalid_module_inputs():
    torch.manual_seed(79)
    time_modulation = KandinskyTimeModulation(
        _MODEL_DIM, _TIME_DIM, _MODEL_DIM_A, _TIME_DIM_A, _TEXT_DIM
    )
    with pytest.raises(TimeModulationError, match="1-D"):
        time_modulation(torch.zeros(2, 2), torch.zeros(2, _TEXT_DIM))
    with pytest.raises(TimeModulationError, match="last dimension"):
        time_modulation(torch.zeros(2), torch.zeros(2, _TEXT_DIM + 1))
    with pytest.raises(TimeModulationError, match=r"shape \[B, in_text_dim2\]"):
        time_modulation(torch.zeros(2), torch.zeros(_TEXT_DIM))
    with pytest.raises(TimeModulationError, match="batch"):
        time_modulation(torch.zeros(2), torch.zeros(3, _TEXT_DIM))
    with pytest.raises(TimeModulationError, match="must be a torch.Tensor"):
        time_modulation(torch.zeros(2), [[0.0] * _TEXT_DIM] * 2)
    with pytest.raises(TimeModulationError, match="floating"):
        time_modulation(torch.zeros(2), torch.zeros(2, _TEXT_DIM, dtype=torch.int64))

    time_embeddings = Kandinsky6TimeEmbeddings(_MODEL_DIM, _TIME_DIM)
    with pytest.raises(TimeModulationError, match="1-D"):
        time_embeddings(torch.zeros(2, 1))
    with pytest.raises(TimeModulationError, match="real-valued"):
        time_embeddings(torch.zeros(2, dtype=torch.complex64))

    text_embeddings = Kandinsky6TextEmbeddings(_TEXT_DIM, _TIME_DIM)
    with pytest.raises(TimeModulationError, match="last dimension"):
        text_embeddings(torch.zeros(2, _TEXT_DIM + 1))
    with pytest.raises(TimeModulationError, match="floating"):
        text_embeddings(torch.zeros(2, _TEXT_DIM, dtype=torch.int64))

    modulation = Kandinsky6Modulation(_TIME_DIM, _MODEL_DIM, 1)
    with pytest.raises(TimeModulationError, match="last dimension"):
        modulation(torch.zeros(2, _TIME_DIM + 1))
    with pytest.raises(TimeModulationError, match="at least one dimension"):
        modulation(torch.tensor(1.0))
    with pytest.raises(TimeModulationError, match="floating"):
        modulation(torch.zeros(2, _TIME_DIM, dtype=torch.int64))

    block = KandinskyFusedBlockModulation(
        _MODEL_DIM, _TIME_DIM, _MODEL_DIM_A, _TIME_DIM_A, cross_gates=True
    )
    t_v = torch.zeros(_BATCH, _TIME_DIM)
    t_a = torch.zeros(_BATCH, _TIME_DIM_A)
    with pytest.raises(TimeModulationError, match="fused block modulation forward requires"):
        block(t_v)
    with pytest.raises(TimeModulationError, match="audio time embedding"):
        block(t_v, 3)
    with pytest.raises(TimeModulationError, match="fused block modulation forward requires"):
        block((t_v,))
    with pytest.raises(TimeModulationError, match="video time embedding"):
        block(torch.zeros(_BATCH, _TIME_DIM + 1), t_a)
    with pytest.raises(TimeModulationError, match="audio time embedding"):
        block(t_v, torch.zeros(_BATCH, _TIME_DIM_A + 1))

    unequal = KandinskyFusedBlockModulation(
        _MODEL_DIM,
        _TIME_DIM,
        _MODEL_DIM_A,
        _TIME_DIM_A + 2,
        cross_gates=True,
        fix_modulation=False,
    )
    with pytest.raises(TimeModulationError, match="requires time_dim == time_dim_a"):
        unequal(torch.zeros(_BATCH, _TIME_DIM), torch.zeros(_BATCH, _TIME_DIM_A + 2))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm GPU is required")
def test_gpu_time_modulation_and_fused_block_match_fp32_reference():
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(83)
    time_modulation = KandinskyTimeModulation(
        _MODEL_DIM, _TIME_DIM, _MODEL_DIM_A, _TIME_DIM_A, _TEXT_DIM
    ).to(device)
    timesteps = _reference_timesteps().to(device)
    generator = torch.Generator().manual_seed(89)
    pooled = torch.randn(_BATCH, _TEXT_DIM, generator=generator).to(device)
    upstream_video = torch.randn(_BATCH, _TIME_DIM, generator=generator).to(device)
    upstream_audio = torch.randn(_BATCH, _TIME_DIM_A, generator=generator).to(device)

    timestep_candidate = timesteps.clone().requires_grad_(True)
    pooled_candidate = pooled.clone().requires_grad_(True)
    output = time_modulation(timestep_candidate, pooled_candidate)
    assert output.video.device == device
    assert output.audio.device == device
    loss_candidate = (output.video * upstream_video).sum() + (output.audio * upstream_audio).sum()
    loss_candidate.backward()

    timestep_reference = timesteps.clone().requires_grad_(True)
    pooled_reference = pooled.clone().requires_grad_(True)
    params_reference = _leaf_params(time_modulation)
    video_reference, audio_reference = _reference_time_modulation(
        timestep_reference,
        pooled_reference,
        params_reference,
        cast_dtype=torch.float32,
        compute_dtype=torch.float32,
    )
    loss_reference = (video_reference * upstream_video).sum() + (
        audio_reference * upstream_audio
    ).sum()
    loss_reference.backward()

    _assert_close(output.video, video_reference, ELEMENTWISE_TOL)
    _assert_close(output.audio, audio_reference, ELEMENTWISE_TOL)
    _assert_close(timestep_candidate.grad, timestep_reference.grad, GRADIENT_TOL)
    _assert_close(pooled_candidate.grad, pooled_reference.grad, GRADIENT_TOL)
    for name, grad in _module_grads(time_modulation).items():
        assert grad.device == device
        _assert_close(grad, params_reference[name].grad, GRADIENT_TOL)

    torch.manual_seed(97)
    block = KandinskyFusedBlockModulation(
        _MODEL_DIM,
        _TIME_DIM,
        _MODEL_DIM_A,
        _TIME_DIM_A,
        cross_gates=True,
        fix_modulation=True,
    ).to(device)
    video_timesteps, audio_timesteps = _fused_block_time_embeddings()
    video_timesteps = video_timesteps.to(device)
    audio_timesteps = audio_timesteps.to(device)
    video_candidate = video_timesteps.clone().requires_grad_(True)
    audio_candidate = audio_timesteps.clone().requires_grad_(True)
    block_output = block(video_candidate, audio_candidate)
    pieces = _flatten_modulation_output(block_output)
    block_upstream = {
        name: torch.randn(piece.shape, generator=generator).to(device)
        for name, piece in pieces.items()
    }
    block_loss_candidate = sum(
        (piece * block_upstream[name]).sum() for name, piece in pieces.items()
    )
    block_loss_candidate.backward()

    video_reference = video_timesteps.clone().requires_grad_(True)
    audio_reference = audio_timesteps.clone().requires_grad_(True)
    block_params_reference = _leaf_params(block)
    block_reference = _reference_fused_block_output(
        block,
        video_reference,
        audio_reference,
        block_params_reference,
    )
    reference_pieces = _flatten_modulation_output(block_reference)
    block_loss_reference = sum(
        (piece * block_upstream[name]).sum() for name, piece in reference_pieces.items()
    )
    block_loss_reference.backward()

    for name, piece in pieces.items():
        assert piece.device == device
        _assert_close(piece, reference_pieces[name], ELEMENTWISE_TOL)
    _assert_close(video_candidate.grad, video_reference.grad, GRADIENT_TOL)
    _assert_close(audio_candidate.grad, audio_reference.grad, GRADIENT_TOL)
    for name, grad in _module_grads(block).items():
        assert grad.device == device
        _assert_close(grad, block_params_reference[name].grad, GRADIENT_TOL)


def test_matches_pinned_diffusers_time_modules_when_installed():
    transformer_kandinsky6 = pytest.importorskip(
        "diffusers.models.transformers.transformer_kandinsky6"
    )
    torch.manual_seed(7)
    model_dim, time_dim, text_dim = 32, 16, 24
    timesteps = torch.tensor([1000.0, 512.5, 24.414066314697266])
    pooled = torch.randn(3, text_dim)

    our_time = Kandinsky6TimeEmbeddings(model_dim, time_dim)
    ref_time = transformer_kandinsky6.Kandinsky6TimeEmbeddings(model_dim, time_dim)
    assert set(our_time.state_dict()) == set(ref_time.state_dict())
    ref_time.load_state_dict(our_time.state_dict(), strict=True)
    with torch.no_grad():
        got = our_time(timesteps)
        want = ref_time(timesteps)
    torch.testing.assert_close(got, want)

    our_text = Kandinsky6TextEmbeddings(text_dim, time_dim)
    ref_text = transformer_kandinsky6.Kandinsky6TextEmbeddings(text_dim, time_dim)
    assert set(our_text.state_dict()) == set(ref_text.state_dict())
    ref_text.load_state_dict(our_text.state_dict(), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(our_text(pooled), ref_text(pooled))

    our_mod = Kandinsky6Modulation(time_dim, model_dim, 3)
    ref_mod = transformer_kandinsky6.Kandinsky6Modulation(time_dim, model_dim, 3)
    assert set(our_mod.state_dict()) == set(ref_mod.state_dict())
    ref_mod.load_state_dict(our_mod.state_dict(), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(our_mod(want), ref_mod(want))
