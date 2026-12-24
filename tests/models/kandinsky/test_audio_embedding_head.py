# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU and accelerator tests for the Kandinsky Lite audio embedding head (RFC #1209 row 11)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.kandinsky.audio_embedding_head import (
    IN_AUDIO_DIM,
    LAYER_NORM_EPS,
    OUT_AUDIO_DIM,
    AudioEmbeddingHead,
    AudioEmbeddingHeadConfig,
    AudioEmbeddingHeadError,
    AudioInputProjection,
    AudioModulation,
    AudioVelocityHead,
    apply_scale_shift,
    channel_first_indices,
    channel_last_indices,
    to_channel_first,
    to_channel_last,
)
from rl_engine.models.kandinsky.av_layout import KANDINSKY_LITE_AUDIO_SPEC, AudioLayoutSpec
from rl_engine.models.kandinsky.checkpoint import load_lite_manifest

_CONTRACT = load_contract()


def _ws1_tol(judgment: str, op_class: str, dtype: torch.dtype) -> dict[str, float]:
    """WS1 tier from the shared contract; no row-private thresholds."""
    spec = resolve_tolerance(_CONTRACT, judgment=judgment, op_class=op_class, dtype=dtype)
    return {"atol": spec.atol, "rtol": spec.rtol}


FORWARD_FP32_TOL = _ws1_tol("forward_accuracy", "elementwise", torch.float32)
FORWARD_BF16_TOL = _ws1_tol("forward_accuracy", "elementwise", torch.bfloat16)
# Gradients of linear/attention-like projections are reductions over batch/sequence.
GRADIENT_FP32_TOL = _ws1_tol("gradient_accuracy", "reduction", torch.float32)
GRADIENT_BF16_TOL = _ws1_tol("gradient_accuracy", "reduction", torch.bfloat16)
CAST_ORDER_FP32_TOL = _ws1_tol("gradient_accuracy", "elementwise", torch.float32)

# The reduced fixture keeps pinned 40 audio channels and shrinks model/time dims.
REDUCED_CONFIG = AudioEmbeddingHeadConfig(model_dim_a=32, time_dim_a=16)
BATCH = 2
AUDIO_LENGTH = 7

# torch.cuda covers both NVIDIA CUDA and AMD ROCm builds.
DEVICES = [torch.device("cpu")]
if torch.cuda.is_available():
    DEVICES.append(torch.device("cuda"))
DEVICE_IDS = [f"{device.type}:{index}" for index, device in enumerate(DEVICES)]

_PARAM_NAMES = (
    "audio_embeddings.in_layer.weight",
    "audio_embeddings.in_layer.bias",
    "audio_embeddings.norm.weight",
    "audio_embeddings.norm.bias",
    "audio_out_layer.modulation.out_layer.weight",
    "audio_out_layer.modulation.out_layer.bias",
    "audio_out_layer.out_layer.weight",
    "audio_out_layer.out_layer.bias",
)


def _initialize_head(head: AudioEmbeddingHead, seed: int = 0) -> None:
    """Deterministic RMS-near-1 fixture weights so tolerances are not hidden by scale."""
    generator = torch.Generator().manual_seed(seed + 17)
    with torch.no_grad():
        for name, parameter in head.named_parameters():
            if name.endswith("norm.weight"):
                offset = 0.1 * torch.randn(parameter.shape, generator=generator)
                parameter.copy_(1.0 + offset)
            elif name.endswith(".bias"):
                parameter.copy_(0.05 * torch.randn(parameter.shape, generator=generator))
            else:
                assert parameter.ndim == 2, name
                scaled = torch.randn(parameter.shape, generator=generator) / math.sqrt(
                    parameter.shape[1]
                )
                parameter.copy_(scaled)


def _make_fixture(
    *,
    config: AudioEmbeddingHeadConfig = REDUCED_CONFIG,
    device: torch.device,
    seed: int = 0,
    audio_dtype: torch.dtype = torch.float32,
    time_embed_dtype: torch.dtype = torch.float32,
    pinned_precision: bool = False,
):
    head = AudioEmbeddingHead(config)
    _initialize_head(head, seed)
    if pinned_precision:
        head.cast_to_pinned_precision(torch.bfloat16)
    head = head.to(device)
    generator = torch.Generator().manual_seed(seed + 101)
    audio_channel_first = torch.randn(
        BATCH,
        config.in_audio_dim,
        AUDIO_LENGTH,
        generator=generator,
        dtype=torch.float32,
    ).to(device=device, dtype=audio_dtype)
    audio_channel_last = head.to_channel_last(audio_channel_first)
    time_embed = torch.randn(
        BATCH,
        config.time_dim_a,
        generator=generator,
        dtype=torch.float32,
    ).to(device=device, dtype=time_embed_dtype)
    grad_out = torch.randn(
        BATCH,
        AUDIO_LENGTH,
        config.out_audio_dim,
        generator=generator,
        dtype=torch.float32,
    ).to(device=device)
    return head, audio_channel_last, time_embed, grad_out, audio_channel_first


def _reference_forward(
    params: dict[str, torch.Tensor],
    audio_latents: torch.Tensor,
    time_embed: torch.Tensor,
    model_dim_a: int,
) -> torch.Tensor:
    """Independent functional implementation of the pinned cast and double-norm order."""
    in_weight = params["audio_embeddings.in_layer.weight"]
    in_bias = params["audio_embeddings.in_layer.bias"]
    norm_weight = params["audio_embeddings.norm.weight"]
    norm_bias = params["audio_embeddings.norm.bias"]
    mod_weight = params["audio_out_layer.modulation.out_layer.weight"]
    mod_bias = params["audio_out_layer.modulation.out_layer.bias"]
    out_weight = params["audio_out_layer.out_layer.weight"]
    out_bias = params["audio_out_layer.out_layer.bias"]

    embedded = F.linear(audio_latents, in_weight, in_bias)
    embedded = F.layer_norm(
        embedded,
        (model_dim_a,),
        norm_weight,
        norm_bias,
        eps=LAYER_NORM_EPS,
    )
    modulation = F.linear(F.silu(time_embed.to(mod_weight.dtype)), mod_weight, mod_bias)
    shift, scale = torch.chunk(modulation, 2, dim=-1)
    normed = F.layer_norm(embedded.float(), (model_dim_a,), eps=LAYER_NORM_EPS)
    if embedded.ndim > 2 and scale.ndim == 2:
        shape = (scale.shape[0],) + (1,) * (embedded.ndim - 2) + (scale.shape[-1],)
        scale = scale.reshape(shape)
        shift = shift.reshape(shape)
    x = (normed * (scale.float() + 1.0) + shift.float()).to(dtype=embedded.dtype)
    x = F.layer_norm(x, (model_dim_a,), eps=LAYER_NORM_EPS)
    return F.linear(x, out_weight, out_bias)


def _reference_params(
    head: AudioEmbeddingHead,
    dtype: torch.dtype | None,
) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().to(dtype=dtype).clone().requires_grad_(True)
        for name, parameter in head.named_parameters()
    }


def _reference_forward_backward(
    head: AudioEmbeddingHead,
    audio_latents: torch.Tensor,
    time_embed: torch.Tensor,
    grad_out: torch.Tensor,
    dtype: torch.dtype | None,
):
    config = head.config
    params = _reference_params(head, dtype)
    audio_ref = (
        audio_latents.detach().to(dtype=dtype).clone().requires_grad_(True)
        if dtype is not None
        else audio_latents.detach().clone().requires_grad_(True)
    )
    time_ref = time_embed.detach().to(dtype=dtype) if dtype is not None else time_embed.detach()
    output = _reference_forward(params, audio_ref, time_ref, config.model_dim_a)
    loss = (output.to(torch.float32) * grad_out.to(torch.float32)).sum()
    loss.backward()
    grads = {name: parameter.grad.detach() for name, parameter in params.items()}
    return output.detach(), audio_ref.grad.detach(), grads


def _candidate_forward_backward(
    head: AudioEmbeddingHead,
    audio_latents: torch.Tensor,
    time_embed: torch.Tensor,
    grad_out: torch.Tensor,
):
    head.zero_grad(set_to_none=True)
    audio_leaf = audio_latents.detach().clone().requires_grad_(True)
    output = head(audio_leaf, time_embed)
    loss = (output.to(torch.float32) * grad_out.to(torch.float32)).sum()
    loss.backward()
    grads = {name: parameter.grad.detach() for name, parameter in head.named_parameters()}
    return output.detach(), audio_leaf.grad.detach(), grads


def _assert_close(candidate: torch.Tensor, reference: torch.Tensor, tol: dict) -> None:
    torch.testing.assert_close(
        candidate.detach().to(device="cpu", dtype=torch.float64),
        reference.detach().to(device="cpu", dtype=torch.float64),
        **tol,
    )


def _assert_rms1_close(candidate: torch.Tensor, reference: torch.Tensor, tol: dict) -> None:
    """Compare after scaling both by the reference RMS so a fixed atol cannot hide errors."""
    candidate = candidate.detach()
    reference = reference.detach()
    scale = reference.float().square().mean().sqrt()
    assert float(scale) > 0
    _assert_close(candidate / scale, reference / scale, tol)


def _rms1_mismatch(candidate: torch.Tensor, reference: torch.Tensor, tol: dict) -> bool:
    try:
        _assert_rms1_close(candidate, reference, tol)
    except AssertionError:
        return True
    return False


def test_default_head_state_dict_matches_pinned_manifest():
    head = AudioEmbeddingHead()
    pinned = (
        load_lite_manifest()
        .component("transformer")
        .files["transformer/diffusion_pytorch_model.safetensors"]
        .tensors
    )
    pinned_audio = {
        name: value
        for name, value in pinned.items()
        if name.startswith(("audio_embeddings.", "audio_out_layer."))
    }
    state = head.state_dict()
    assert set(state) == set(pinned_audio)
    assert set(state) == set(_PARAM_NAMES)
    for name, (_, shape) in pinned_audio.items():
        assert tuple(state[name].shape) == shape
    assert head.config.in_audio_dim == IN_AUDIO_DIM
    assert head.config.out_audio_dim == OUT_AUDIO_DIM
    assert head.config.model_dim_a == 896
    assert head.config.time_dim_a == 512
    assert head.audio_layout == KANDINSKY_LITE_AUDIO_SPEC


def test_layout_conversion_index_fixture_catches_skipped_and_double_transpose():
    batch, channels, length = 2, KANDINSKY_LITE_AUDIO_SPEC.channels, AUDIO_LENGTH
    total = batch * channels * length
    channel_first = torch.arange(total, dtype=torch.int64).reshape(batch, channels, length)

    expected_indices = (
        torch.arange(total, dtype=torch.int64)
        .reshape(batch, channels, length)
        .transpose(1, 2)
        .contiguous()
    )
    indices = channel_last_indices(channel_first.shape)
    assert indices.shape == (batch, length, channels)
    assert torch.equal(indices, expected_indices)

    channel_last = to_channel_last(channel_first)
    assert channel_last.shape == (batch, length, channels)
    assert channel_last.is_contiguous()
    assert torch.equal(channel_first.reshape(-1)[indices], channel_last)
    assert int(channel_last[0, 0, 0]) == 0
    assert int(channel_last[0, 0, 1]) == length  # channel 1 at audio step 0
    assert int(channel_last[0, 1, 0]) == 1  # channel 0 at audio step 1
    assert int(channel_last[0, -1, -1]) == channels * length - 1
    assert torch.equal(to_channel_first(channel_last), channel_first)
    assert torch.equal(
        channel_last.reshape(-1)[channel_first_indices(channel_last.shape)],
        channel_first,
    )

    # Skipped transpose: a plain reshape keeps a different index mapping.
    naive = channel_first.reshape(batch, length, channels)
    naive_indices = torch.arange(total, dtype=torch.int64).reshape(batch, length, channels)
    assert int(naive_indices[0, 0, 1]) == 1
    assert int(naive_indices[0, 0, 1]) != int(indices[0, 0, 1])
    assert not torch.equal(naive_indices, indices)
    assert not torch.equal(naive, channel_last)
    assert not torch.equal(to_channel_first(naive), channel_first)

    # Double transpose is rejected because channel count and audio length differ.
    with pytest.raises(AudioEmbeddingHeadError, match="audio channels"):
        to_channel_last(channel_last)
    with pytest.raises(AudioEmbeddingHeadError, match="audio channels"):
        to_channel_first(to_channel_first(naive))

    head = AudioEmbeddingHead(AudioEmbeddingHeadConfig(model_dim_a=8, time_dim_a=4))
    assert torch.equal(head.to_channel_last(channel_first.float()), channel_last.float())
    assert torch.equal(head.to_channel_first(channel_last.float()), channel_first.float())


def test_forward_channel_first_matches_channel_last_and_rejects_transpose_errors():
    device = torch.device("cpu")
    head, audio_channel_last, time_embed, grad_out, audio_channel_first = _make_fixture(
        device=device
    )
    expected = head.to_channel_first(head(audio_channel_last, time_embed))
    got = head.forward_channel_first(audio_channel_first, time_embed)
    assert torch.equal(got, expected)

    grad_out_channel_first = head.to_channel_first(grad_out)
    audio_leaf = audio_channel_first.detach().clone().requires_grad_(True)
    out_cf = head.forward_channel_first(audio_leaf, time_embed)
    (out_cf.to(torch.float32) * grad_out_channel_first).sum().backward()
    cf_grad = audio_leaf.grad.detach()

    head.zero_grad(set_to_none=True)
    channel_last_leaf = head.to_channel_last(audio_channel_first.detach()).requires_grad_(True)
    out_cl = head(channel_last_leaf, time_embed)
    (out_cl.to(torch.float32) * grad_out).sum().backward()
    assert torch.equal(cf_grad, head.to_channel_first(channel_last_leaf.grad.detach()))

    # Skipped transpose: feed the naive reshape as channel-last.
    naive_channel_last = audio_channel_first.reshape(BATCH, AUDIO_LENGTH, head.config.in_audio_dim)
    skipped = head.to_channel_first(head(naive_channel_last, time_embed))
    assert skipped.shape == expected.shape
    assert _rms1_mismatch(skipped, expected, FORWARD_FP32_TOL)

    # Duplicate/wrong transpose enters the wrong layout validator.
    with pytest.raises(AudioEmbeddingHeadError):
        head(audio_channel_first, time_embed)
    with pytest.raises(AudioEmbeddingHeadError):
        head.forward_channel_first(audio_channel_last, time_embed)


def test_reduced_fixture_keeps_embeddings_and_velocity_rms_near_one():
    head, audio_channel_last, time_embed, _, _ = _make_fixture(device=torch.device("cpu"))
    with torch.no_grad():
        embedded = head.audio_embeddings(audio_channel_last)
        velocity = head(audio_channel_last, time_embed)
    embedded_rms = float(embedded.float().square().mean().sqrt())
    velocity_rms = float(velocity.float().square().mean().sqrt())
    assert 0.7 < embedded_rms < 1.3
    assert 0.7 < velocity_rms < 1.3


@pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
def test_forward_and_gradients_match_fp32_reference(device):
    head, audio_channel_last, time_embed, grad_out, _ = _make_fixture(device=device)
    output, input_grad, grads = _candidate_forward_backward(
        head, audio_channel_last, time_embed, grad_out
    )
    ref_output, ref_input_grad, ref_grads = _reference_forward_backward(
        head, audio_channel_last, time_embed, grad_out, torch.float32
    )

    assert output.shape == (BATCH, AUDIO_LENGTH, OUT_AUDIO_DIM)
    assert output.dtype == torch.float32
    assert input_grad.shape == audio_channel_last.shape
    _assert_rms1_close(output, ref_output, FORWARD_FP32_TOL)
    _assert_rms1_close(input_grad, ref_input_grad, GRADIENT_FP32_TOL)
    assert set(grads) == set(ref_grads) == set(_PARAM_NAMES)
    for name in _PARAM_NAMES:
        assert grads[name].shape == ref_grads[name].shape
        _assert_rms1_close(grads[name], ref_grads[name], GRADIENT_FP32_TOL)


@pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
def test_mixed_dtype_forward_and_gradients_match_fp32_reference(device):
    head, audio_channel_last, time_embed, grad_out, _ = _make_fixture(
        device=device,
        audio_dtype=torch.bfloat16,
        time_embed_dtype=torch.bfloat16,
        pinned_precision=True,
    )
    assert head.audio_embeddings.in_layer.weight.dtype == torch.bfloat16
    assert head.audio_embeddings.norm.weight.dtype == torch.bfloat16
    assert head.audio_out_layer.out_layer.weight.dtype == torch.bfloat16
    assert head.audio_out_layer.modulation.out_layer.weight.dtype == torch.float32

    output, input_grad, grads = _candidate_forward_backward(
        head, audio_channel_last, time_embed, grad_out
    )
    ref_output, ref_input_grad, ref_grads = _reference_forward_backward(
        head, audio_channel_last, time_embed, grad_out, torch.float32
    )
    assert output.dtype == torch.bfloat16
    assert input_grad.dtype == torch.bfloat16
    _assert_rms1_close(output, ref_output, FORWARD_BF16_TOL)
    _assert_rms1_close(input_grad, ref_input_grad, GRADIENT_BF16_TOL)
    for name in _PARAM_NAMES:
        _assert_rms1_close(grads[name], ref_grads[name], GRADIENT_BF16_TOL)

    # Cast-order reference executes the exact pinned casts on the mixed dtypes.
    cast_output, cast_input_grad, cast_grads = _reference_forward_backward(
        head, audio_channel_last, time_embed, grad_out, dtype=None
    )
    _assert_rms1_close(output, cast_output, FORWARD_FP32_TOL)
    _assert_rms1_close(input_grad, cast_input_grad, CAST_ORDER_FP32_TOL)
    for name in _PARAM_NAMES:
        _assert_rms1_close(grads[name], cast_grads[name], CAST_ORDER_FP32_TOL)


def test_modulation_casts_input_to_weight_dtype_before_silu():
    generator = torch.Generator().manual_seed(7)
    modulation_fp32 = AudioModulation(time_dim_a=16, model_dim_a=8, num_params=2)
    with torch.no_grad():
        modulation_fp32.out_layer.weight.copy_(
            torch.randn(modulation_fp32.out_layer.weight.shape, generator=generator) / math.sqrt(16)
        )
        modulation_fp32.out_layer.bias.copy_(
            0.05 * torch.randn(modulation_fp32.out_layer.bias.shape, generator=generator)
        )
    time_bf16 = torch.randn(2, 16, generator=generator, dtype=torch.float32).to(torch.bfloat16)
    got = modulation_fp32(time_bf16)
    expected = F.linear(
        F.silu(time_bf16.to(torch.float32)),
        modulation_fp32.out_layer.weight,
        modulation_fp32.out_layer.bias,
    )
    _assert_rms1_close(got, expected, FORWARD_FP32_TOL)
    wrong_order = F.linear(
        F.silu(time_bf16).to(torch.float32),
        modulation_fp32.out_layer.weight,
        modulation_fp32.out_layer.bias,
    )
    assert _rms1_mismatch(wrong_order, expected, FORWARD_FP32_TOL)

    modulation_bf16 = AudioModulation(time_dim_a=16, model_dim_a=8, num_params=2).to(torch.bfloat16)
    time_fp32 = torch.randn(2, 16, generator=generator, dtype=torch.float32)
    got_bf16 = modulation_bf16(time_fp32)
    expected_bf16 = F.linear(
        F.silu(time_fp32.to(torch.bfloat16)),
        modulation_bf16.out_layer.weight,
        modulation_bf16.out_layer.bias,
    )
    _assert_rms1_close(got_bf16, expected_bf16, FORWARD_BF16_TOL)
    wrong_bf16 = F.linear(
        F.silu(time_fp32).to(torch.bfloat16),
        modulation_bf16.out_layer.weight,
        modulation_bf16.out_layer.bias,
    )
    assert _rms1_mismatch(wrong_bf16, expected_bf16, FORWARD_FP32_TOL)


def test_apply_scale_shift_uses_fp32_affine_and_casts_back_to_x_dtype():
    generator = torch.Generator().manual_seed(11)
    normed = torch.randn(2, 3, 5, generator=generator, dtype=torch.float32)
    x = normed.to(torch.bfloat16)
    scale = torch.zeros(2, 5, dtype=torch.float32)
    shift = torch.zeros(2, 5, dtype=torch.float32)
    got = apply_scale_shift(normed, x, scale, shift)
    assert got.dtype == torch.bfloat16
    assert torch.equal(got, normed.to(torch.bfloat16))
    assert not torch.equal(got.float(), normed)

    # 2-D scale/shift broadcast across an arbitrarily ranked x.
    normed_4d = torch.randn(2, 3, 4, 5, generator=generator, dtype=torch.float32)
    x_4d = normed_4d.to(torch.bfloat16)
    scale_4d = 0.1 * torch.randn(2, 5, generator=generator, dtype=torch.float32)
    shift_4d = 0.1 * torch.randn(2, 5, generator=generator, dtype=torch.float32)
    got_4d = apply_scale_shift(normed_4d, x_4d, scale_4d, shift_4d)
    shape = (2, 1, 1, 5)
    expected_4d = (
        normed_4d * (scale_4d.reshape(shape).float() + 1.0) + shift_4d.reshape(shape).float()
    ).to(torch.bfloat16)
    assert torch.equal(got_4d, expected_4d)

    # Adding the unit offset in BF16 would round this tiny scale away.
    ones = torch.ones(1, 1, 4, dtype=torch.float32)
    scale_bf16 = torch.full((1, 4), 1e-3, dtype=torch.bfloat16)
    shift_bf16 = torch.zeros(1, 4, dtype=torch.bfloat16)
    got_scale = apply_scale_shift(ones, ones, scale_bf16, shift_bf16)
    expected_scale = (ones * (scale_bf16.float() + 1.0)).to(torch.float32)
    _assert_close(got_scale, expected_scale, FORWARD_FP32_TOL)
    bf16_addition = scale_bf16 + torch.ones_like(scale_bf16)
    wrong_scale = (ones * bf16_addition.float()).to(torch.float32)
    assert _rms1_mismatch(wrong_scale, expected_scale, FORWARD_FP32_TOL)


def test_cast_to_pinned_precision_keeps_modulation_fp32():
    head = AudioEmbeddingHead(REDUCED_CONFIG)
    head.cast_to_pinned_precision(torch.bfloat16)
    for name, parameter in head.named_parameters():
        if name.startswith("audio_out_layer.modulation."):
            assert parameter.dtype == torch.float32, name
        else:
            assert parameter.dtype == torch.bfloat16, name
    with pytest.raises(AudioEmbeddingHeadError, match="execution_dtype"):
        head.cast_to_pinned_precision(torch.int64)


def test_matches_pinned_diffusers_audio_submodules_when_installed():
    transformer_kandinsky6 = pytest.importorskip(
        "diffusers.models.transformers.transformer_kandinsky6"
    )
    config = REDUCED_CONFIG
    head, audio_channel_last, time_embed, _, _ = _make_fixture(
        config=config, device=torch.device("cpu")
    )
    reference_embeddings = transformer_kandinsky6.Kandinsky6TextEmbeddings(
        config.in_audio_dim, config.model_dim_a
    )
    reference_out_layer = transformer_kandinsky6.Kandinsky6OutLayerAudio(
        config.model_dim_a, config.time_dim_a, config.out_audio_dim
    )
    assert set(head.audio_embeddings.state_dict()) == set(reference_embeddings.state_dict())
    assert set(head.audio_out_layer.state_dict()) == set(reference_out_layer.state_dict())
    reference_embeddings.load_state_dict(head.audio_embeddings.state_dict(), strict=True)
    reference_out_layer.load_state_dict(head.audio_out_layer.state_dict(), strict=True)
    with torch.no_grad():
        expected = reference_out_layer(reference_embeddings(audio_channel_last), time_embed)
        got = head(audio_channel_last, time_embed)
    _assert_rms1_close(got, expected, FORWARD_FP32_TOL)


@pytest.mark.parametrize(
    "shape",
    [(40, AUDIO_LENGTH), (BATCH, 39, AUDIO_LENGTH), (BATCH, 40, 0), (BATCH, 40, 7, 1)],
)
def test_channel_last_conversion_rejects_invalid_shapes(shape):
    with pytest.raises(AudioEmbeddingHeadError):
        to_channel_last(torch.zeros(shape))


@pytest.mark.parametrize(
    "shape",
    [(AUDIO_LENGTH, 40), (BATCH, AUDIO_LENGTH, 39), (BATCH, 0, 40), (BATCH, 7, 40, 1)],
)
def test_channel_first_conversion_rejects_invalid_shapes(shape):
    with pytest.raises(AudioEmbeddingHeadError):
        to_channel_first(torch.zeros(shape))


@pytest.mark.parametrize("shape", [(40, 7), (2, 39, 7), (2, 40, 0), (2, -1, 7)])
def test_layout_index_helpers_reject_invalid_shapes(shape):
    with pytest.raises(AudioEmbeddingHeadError):
        channel_last_indices(shape)
    with pytest.raises(AudioEmbeddingHeadError):
        channel_first_indices(shape)


def test_layout_helpers_reject_non_tensors():
    with pytest.raises(TypeError, match="torch.Tensor"):
        to_channel_last([[1.0]])
    with pytest.raises(TypeError, match="torch.Tensor"):
        to_channel_first([[1.0]])


@pytest.mark.parametrize(
    "shape",
    [
        (BATCH, 40, AUDIO_LENGTH),
        (BATCH, AUDIO_LENGTH, 39),
        (BATCH, AUDIO_LENGTH),
        (BATCH, 0, 40),
        (BATCH, AUDIO_LENGTH, 40, 1),
    ],
)
def test_audio_embeddings_rejects_invalid_shapes(shape):
    projection = AudioInputProjection(40, 32)
    with pytest.raises(AudioEmbeddingHeadError):
        projection(torch.zeros(shape))


def test_audio_embeddings_rejects_non_floating_and_non_tensor_inputs():
    projection = AudioInputProjection(40, 32)
    with pytest.raises(AudioEmbeddingHeadError, match="floating"):
        projection(torch.zeros(BATCH, AUDIO_LENGTH, 40, dtype=torch.int32))
    with pytest.raises(TypeError, match="torch.Tensor"):
        projection([[1.0]])


def test_audio_embeddings_rejects_dtype_mismatch():
    projection = AudioInputProjection(40, 32).to(torch.bfloat16)
    with pytest.raises(AudioEmbeddingHeadError, match="dtype"):
        projection(torch.zeros(BATCH, AUDIO_LENGTH, 40, dtype=torch.float32))


@pytest.mark.parametrize(
    "shape",
    [(BATCH, AUDIO_LENGTH), (BATCH, AUDIO_LENGTH, 31), (BATCH, 0, 32), (BATCH, 7, 32, 1)],
)
def test_audio_out_layer_rejects_invalid_audio_embed_shapes(shape):
    velocity_head = AudioVelocityHead(32, 16, 40)
    with pytest.raises(AudioEmbeddingHeadError, match="audio_embed"):
        velocity_head(torch.zeros(shape), torch.zeros(BATCH, 16))


@pytest.mark.parametrize(
    ("time_shape", "message"),
    [
        ((BATCH,), "time_embed shape"),
        ((BATCH, 8, 16), "time_embed shape"),
        ((BATCH, 15), "time_dim_a"),
        ((BATCH + 1, 16), "batch"),
        ((BATCH, 0), "time_embed shape"),
    ],
)
def test_audio_out_layer_rejects_invalid_time_embeds(time_shape, message):
    velocity_head = AudioVelocityHead(32, 16, 40)
    audio_embed = torch.zeros(BATCH, AUDIO_LENGTH, 32)
    with pytest.raises(AudioEmbeddingHeadError, match=message):
        velocity_head(audio_embed, torch.zeros(time_shape))


def test_audio_out_layer_rejects_invalid_dtypes_and_non_tensors():
    velocity_head = AudioVelocityHead(32, 16, 40)
    audio_embed = torch.zeros(BATCH, AUDIO_LENGTH, 32)
    time_embed = torch.zeros(BATCH, 16)
    with pytest.raises(AudioEmbeddingHeadError, match="floating"):
        velocity_head(audio_embed.to(torch.int32), time_embed)
    with pytest.raises(AudioEmbeddingHeadError, match="floating"):
        velocity_head(audio_embed, time_embed.to(torch.int32))
    with pytest.raises(TypeError, match="torch.Tensor"):
        velocity_head([[1.0]], time_embed)
    with pytest.raises(TypeError, match="torch.Tensor"):
        velocity_head(audio_embed, [[1.0]])

    mixed = AudioVelocityHead(32, 16, 40)
    mixed.out_layer.to(torch.bfloat16)
    with pytest.raises(AudioEmbeddingHeadError, match="dtype"):
        mixed(audio_embed, time_embed)


def test_audio_modulation_rejects_invalid_time_embeds():
    modulation = AudioModulation(16, 8, 2)
    with pytest.raises(AudioEmbeddingHeadError, match="time_dim_a"):
        modulation(torch.zeros(BATCH, 15))
    with pytest.raises(AudioEmbeddingHeadError, match="time_embed shape"):
        modulation(torch.zeros(BATCH, 8, 16))
    with pytest.raises(AudioEmbeddingHeadError, match="floating"):
        modulation(torch.zeros(BATCH, 16, dtype=torch.int32))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("in_audio_dim", 0),
        ("out_audio_dim", -1),
        ("model_dim_a", True),
        ("time_dim_a", 1.5),
    ],
)
def test_config_rejects_invalid_dimensions(field, value):
    with pytest.raises(AudioEmbeddingHeadError, match=field):
        AudioEmbeddingHeadConfig(**{field: value})


def test_config_and_constructor_validation():
    with pytest.raises(AudioEmbeddingHeadError, match="in_audio_dim and out_audio_dim differ"):
        AudioEmbeddingHeadConfig(in_audio_dim=40, out_audio_dim=39)
    with pytest.raises(AudioEmbeddingHeadError, match="audio_layout"):
        AudioEmbeddingHeadConfig(audio_layout=object())
    with pytest.raises(AudioEmbeddingHeadError, match="in_audio_dim"):
        AudioEmbeddingHeadConfig(
            in_audio_dim=8,
            out_audio_dim=8,
            audio_layout=KANDINSKY_LITE_AUDIO_SPEC,
        )
    with pytest.raises(AudioEmbeddingHeadError, match="audio_layout"):
        AudioInputProjection(4, 8, layout=KANDINSKY_LITE_AUDIO_SPEC)
    with pytest.raises(AudioEmbeddingHeadError, match="config"):
        AudioEmbeddingHead("not-a-config")
    with pytest.raises(AudioEmbeddingHeadError, match="config"):
        AudioEmbeddingHead(REDUCED_CONFIG, model_dim_a=32)

    custom = AudioEmbeddingHeadConfig(in_audio_dim=4, out_audio_dim=4, model_dim_a=8, time_dim_a=4)
    assert custom.audio_layout == AudioLayoutSpec(channels=4)
    head = AudioEmbeddingHead(custom)
    audio_channel_first = torch.randn(BATCH, 4, AUDIO_LENGTH)
    assert head.to_channel_last(audio_channel_first).shape == (BATCH, AUDIO_LENGTH, 4)
    assert head.forward_channel_first(audio_channel_first, torch.randn(BATCH, 4)).shape == (
        BATCH,
        4,
        AUDIO_LENGTH,
    )
