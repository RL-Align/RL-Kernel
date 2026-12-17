# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""QW4-57 parity: RL-Kernel ViT vs HF-faithful golden (and optional vLLM)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

from rl_engine.models.qwen4.vision_vit import Qwen4VisionViT, make_synthetic_pixel_values
from rl_engine.models.qwen4.vision_weights import load_qwen4_vision_vit
from rl_engine.reference.vision.qwen4_hf_vision import Qwen4HfVisionViT

UPSTREAM = Path(__file__).resolve().parents[3] / ".tmp_qwen4_upstream"
HAS_WEIGHTS = (UPSTREAM / "model-00033-of-00033.safetensors").is_file()
HAS_VLLM = importlib.util.find_spec("vllm") is not None


def _copy_vit_weights(dst: torch.nn.Module, src: torch.nn.Module) -> None:
    missing, unexpected = dst.load_state_dict(src.state_dict(), strict=True)
    assert not missing and not unexpected


def test_hf_golden_single_image_bitwise_random_weights() -> None:
    torch.manual_seed(7)
    # HF-eager gold path: both sides on F.linear (strict default is det-GEMM).
    ours = Qwen4VisionViT(depth=2, frozen=True, linear_backend="pytorch").eval()
    golden = Qwen4HfVisionViT(depth=2).eval()
    _copy_vit_weights(golden, ours)

    grid = torch.tensor([[1, 4, 4]], dtype=torch.int32)
    pixels = make_synthetic_pixel_values(grid, dtype=torch.float32)
    with torch.no_grad():
        out_ours = ours(pixels, grid).last_hidden_state
        out_hf = golden(pixels, grid)
    assert out_ours.shape == out_hf.shape
    assert torch.equal(out_ours, out_hf)


def test_hf_golden_video_grid_close_random_weights() -> None:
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
        out_ours = ours(pixels, grid).last_hidden_state
        out_hf = golden(pixels, grid)
    assert out_ours.shape == (32, 1152)
    assert torch.allclose(out_ours, out_hf, rtol=0.0, atol=1e-6)


@pytest.mark.skipif(not HAS_WEIGHTS, reason="Qwen4 vision safetensors missing")
def test_hf_golden_real_weights_float32_bitwise() -> None:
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
        out_ours = ours(pixels, grid).last_hidden_state
        out_hf = golden(pixels, grid)
    assert out_ours.shape == (64, 1152)
    assert torch.equal(out_ours, out_hf)
    assert torch.isfinite(out_ours).all()


@pytest.mark.skipif(not HAS_WEIGHTS, reason="Qwen4 vision safetensors missing")
def test_hf_golden_bf16_dtype_contract_matches_production_pytorch() -> None:
    """BF16 anchor: fixed HF-eager dtype path vs production pytorch backend.

    Softmax stays model-dtype (with fp32 probs); pos-emb interp weights cast to
    the embedding dtype. This is the BF16 contract while vLLM tower parity is
    still blocked on axial RoPE.
    """
    ours = load_qwen4_vision_vit(
        UPSTREAM,
        frozen=True,
        device="cpu",
        dtype=torch.bfloat16,
        linear_backend="pytorch",
    )
    golden = Qwen4HfVisionViT().to(dtype=torch.bfloat16).eval()
    _copy_vit_weights(golden, ours)
    grid = torch.tensor([[1, 4, 4]], dtype=torch.int32)
    pixels = make_synthetic_pixel_values(grid, dtype=torch.bfloat16)
    with torch.no_grad():
        out_ours = ours(pixels, grid).last_hidden_state
        out_hf = golden(pixels, grid)
    assert out_ours.dtype == torch.bfloat16
    assert out_ours.shape == out_hf.shape
    assert torch.equal(out_ours, out_hf)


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
