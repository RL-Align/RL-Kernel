# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""QW4-57 parity: RL-Kernel ViT vs HF-faithful golden (and optional vLLM)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from rl_engine.models.qwen4.vision_geometry import (
    vision_cu_seqlens,
    vision_interpolation_indices_and_weights,
    vision_position_ids,
)
from rl_engine.models.qwen4.vision_vit import Qwen4VisionViT, make_synthetic_pixel_values
from rl_engine.models.qwen4.vision_weights import load_qwen4_vision_vit
from rl_engine.reference.vision.qwen4_hf_vision import Qwen4HfVisionViT
from tests.models.qwen4.vision_reference_utils import SPEC, assert_bits

UPSTREAM = Path(__file__).resolve().parents[3] / ".tmp_qwen4_upstream"
HAS_WEIGHTS = (UPSTREAM / "model-00033-of-00033.safetensors").is_file()
HAS_VLLM = importlib.util.find_spec("vllm") is not None


def _copy_vit_weights(dst: torch.nn.Module, src: torch.nn.Module) -> None:
    missing, unexpected = dst.load_state_dict(src.state_dict(), strict=True)
    assert not missing and not unexpected


def test_hf_golden_blocks_single_image_bitwise_random_weights() -> None:
    torch.manual_seed(7)
    # Compare blocks on identical embeddings. Production projects with a different operator.
    ours = Qwen4VisionViT(depth=2, frozen=True, linear_backend="pytorch").eval()
    golden = Qwen4HfVisionViT(depth=2).eval()
    _copy_vit_weights(golden, ours)

    grid = torch.tensor([[1, 4, 4]], dtype=torch.int32)
    pixels = make_synthetic_pixel_values(grid, dtype=torch.float32)
    with torch.no_grad():
        out_ours = ours.forward_layers(golden.embed_patches(pixels, grid), grid).last_hidden_state
        out_hf = golden(pixels, grid)
    assert out_ours.shape == out_hf.shape
    assert torch.equal(out_ours, out_hf)


def test_hf_golden_blocks_video_grid_close_random_weights() -> None:
    """T>1 yields multiple ``cu_seqlens`` segments.

    Production ViT runs LN/QKV/MLP per segment for packing bitwise invariance;
    the HF golden runs those linears over the full packed sequence. On pytorch
    GEMM that introduces <=1 ULP noise across segment boundaries, so this
    multi-segment case uses a tight allclose instead of ``torch.equal``.
    Single-image cases above remain bitwise.
    """
    torch.manual_seed(11)
    ours = Qwen4VisionViT(depth=1, frozen=True, linear_backend="pytorch").eval()
    golden = Qwen4HfVisionViT(depth=1).eval()
    _copy_vit_weights(golden, ours)

    grid = torch.tensor([[2, 4, 4]], dtype=torch.int32)
    pixels = make_synthetic_pixel_values(grid, dtype=torch.float32)
    with torch.no_grad():
        out_ours = ours.forward_layers(golden.embed_patches(pixels, grid), grid).last_hidden_state
        out_hf = golden(pixels, grid)
    assert out_ours.shape == (32, 1152)
    assert torch.allclose(out_ours, out_hf, rtol=0.0, atol=1e-6)


@pytest.mark.skipif(not HAS_WEIGHTS, reason="Qwen4 vision safetensors missing")
def test_hf_golden_blocks_real_weights_float32_bitwise() -> None:
    ours = load_qwen4_vision_vit(
        UPSTREAM,
        frozen=True,
        device="cpu",
        dtype=torch.float32,
        linear_backend="pytorch",
    )
    golden = Qwen4HfVisionViT().eval()
    _copy_vit_weights(golden, ours)

    grid = torch.tensor([[1, 8, 8]], dtype=torch.int32)
    pixels = make_synthetic_pixel_values(grid, dtype=torch.float32)
    with torch.no_grad():
        out_ours = ours.forward_layers(golden.embed_patches(pixels, grid), grid).last_hidden_state
        out_hf = golden(pixels, grid)
    assert out_ours.shape == (64, 1152)
    assert torch.equal(out_ours, out_hf)
    assert torch.isfinite(out_ours).all()


@pytest.mark.parametrize(
    "released",
    [
        pytest.param(False, id="small"),
        pytest.param(
            True,
            id="released",
            marks=pytest.mark.skipif(not HAS_WEIGHTS, reason="Qwen4 vision safetensors missing"),
        ),
    ],
)
@torch.no_grad()
def test_bf16_production_vs_hf_golden(released: bool) -> None:
    """Account for the BF16 gap exactly on one frame, without a drift tolerance."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(57)
        if released:
            ours = load_qwen4_vision_vit(
                UPSTREAM, frozen=True, device="cpu", dtype=torch.bfloat16, linear_backend="pytorch"
            )
        else:
            ours = Qwen4VisionViT(SPEC, linear_backend="pytorch").bfloat16().eval()
        golden = Qwen4HfVisionViT(ours.spec).bfloat16().eval()
    _copy_vit_weights(golden, ours)

    # Non-integral interpolation taps and nonzero axial positions exercise both casts.
    grid = torch.tensor([[1, 4, 6]])
    pixels = make_synthetic_pixel_values(grid, generator=torch.Generator().manual_seed(57))
    actual = ours(pixels, grid).last_hidden_state
    reference = golden(pixels, grid)

    # Reconstruct both input contracts from the same weights, independently of
    # either tower's embed_patches and rotary implementation.
    spec = ours.spec
    indices, weights = vision_interpolation_indices_and_weights(
        grid, spec.num_grid_per_side, spatial_merge_size=spec.spatial_merge_size
    )
    emb = golden.pos_embed(indices)
    early = (emb * weights.bfloat16().unsqueeze(-1)).sum(1)
    late = (emb.float() * weights.unsqueeze(-1)).sum(1).bfloat16()
    assert not torch.equal(early, late)
    proj = golden.patch_embed.proj
    linear = F.linear(pixels, proj.weight.flatten(1), proj.bias)
    patches = pixels.reshape(len(pixels), *proj.weight.shape[1:])
    conv = F.conv3d(patches, proj.weight, proj.bias, stride=proj.kernel_size).flatten(1)

    ids = vision_position_ids(grid, spec.spatial_merge_size)
    half = spec.head_dim // 2
    base = 1.0 / (spec.rope_theta ** (torch.arange(0, half, 2).float() / half))
    cu = vision_cu_seqlens(grid)

    def replay(hidden, freq):
        angles = (ids[..., None].float() * freq).flatten(1)
        rope = (angles.cos().repeat(1, 2), angles.sin().repeat(1, 2))
        for block in golden.blocks:
            hidden = block(hidden, cu, rope)
        return hidden

    # A single frame keeps GEMM grouping identical. Both full forwards above
    # run unmodified. Only the production replay uses model-dtype softmax,
    # since rounding an FP32 softmax can differ across CPU kernels.
    def native_attention(q, k, v, *, scaling):
        scores = (q @ k.transpose(-1, -2)) * scaling
        return (scores.softmax(dim=-1) @ v).transpose(1, 2).contiguous()

    assert_bits(reference, replay(conv + late, base.bfloat16().float()))
    with patch("rl_engine.reference.vision.qwen4_hf_vision._eager_attention", native_attention):
        assert_bits(actual, replay(linear + early, base))


@pytest.mark.skipif(not HAS_WEIGHTS, reason="Qwen4 vision safetensors missing")
def test_real_weights_bf16_forward_finite() -> None:
    """Released checkpoint is BF16; CPU fixture uses pytorch backend.

    NativeAttentionOp accumulates in BF16; the strict CUDA gate is the det-GEMM
    packing test. This check only asserts finiteness on the gold dtype path.
    """
    ours = load_qwen4_vision_vit(
        UPSTREAM,
        frozen=True,
        device="cpu",
        dtype=torch.bfloat16,
        linear_backend="pytorch",
    )
    grid = torch.tensor([[1, 4, 4]], dtype=torch.int32)
    pixels = make_synthetic_pixel_values(grid, dtype=torch.bfloat16)
    with torch.no_grad():
        out = ours(pixels, grid).last_hidden_state
    assert out.dtype == torch.bfloat16
    assert out.shape == (16, 1152)
    assert torch.isfinite(out.float()).all()


@pytest.mark.skipif(not HAS_VLLM, reason="vLLM not installed in this environment")
def test_vllm_vision_features_parity_placeholder() -> None:
    """Same-pixel feature parity vs live vLLM is gated on axial-RoPE landing.

    Geometry + HF eager stand-in live in ``test_vision_vit27_vllm.py``. Day-0
    ``Qwen3_VisionTransformer`` still uses ``partial_rotary_factor=0.5``, so a
    live import alone is not enough for Qwen4 feature equality.
    """
    import vllm  # noqa: F401

    pytest.skip(
        "vLLM importable, but Qwen4 axial-RoPE vision tower is not available yet; "
        "see test_vision_vit27_vllm.py (geometry + HF target are green)."
    )
