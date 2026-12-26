# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""QW4-57: Qwen4-35B-A3B 27-layer ViT contracts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from rl_engine.models.qwen4.spec import (
    HF_REVISION,
    VISION_PROFILE,
    Qwen4VisionSpec,
)
from rl_engine.models.qwen4.vision_geometry import (
    vision_cu_seqlens,
    vision_interpolation_indices_and_weights,
    vision_position_ids,
)
from rl_engine.models.qwen4.vision_vit import (
    Qwen4VisionRotaryEmbedding,
    Qwen4VisionViT,
    expected_token_count,
    head_dim_note,
    make_synthetic_pixel_values,
)
from rl_engine.models.qwen4.vision_weights import (
    load_qwen4_vision_vit,
    visual_weight_map,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
UPSTREAM = Path(__file__).resolve().parents[3] / ".tmp_qwen4_upstream"
HAS_WEIGHTS = (UPSTREAM / "model-00033-of-00033.safetensors").is_file()


def _has_cuda_det_gemm() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        from rl_engine.ops.gemm.det_gemm import DetGemmOp

        return bool(getattr(DetGemmOp(), "has_hardware_op", False))
    except Exception:
        return False


HAS_DET_GEMM = _has_cuda_det_gemm()
REQUIRES_DET_GEMM = pytest.mark.skipif(
    not HAS_DET_GEMM,
    reason="CUDA DetGemmOp / compiled _C extension unavailable",
)


def test_vision_profile_matches_released_fixture() -> None:
    config = json.loads((FIXTURES / "config.json").read_text())
    spec = Qwen4VisionSpec.from_config_dict(config)
    assert spec.depth == 27
    assert spec.hidden_size == 1152
    assert spec.head_dim == 72
    assert spec.out_hidden_size == 2048
    assert spec.num_grid_per_side == 48
    assert spec.hidden_act == "gelu_pytorch_tanh"
    spec.validate_against(config["vision_config"])
    assert VISION_PROFILE["depth"] == 27
    assert "849378c8" in HF_REVISION


def test_head_dim_note_mentions_cuda_gap() -> None:
    note = head_dim_note()
    assert "72" in note
    assert "128" in note


def test_geometry_cu_seqlens_and_positions() -> None:
    grid = torch.tensor([[1, 4, 4], [2, 2, 2]], dtype=torch.int32)
    cu = vision_cu_seqlens(grid)
    assert cu.tolist() == [0, 16, 20, 24]
    pos = vision_position_ids(grid, spatial_merge_size=2)
    assert pos.shape == (24, 2)
    # First image 4x4 merge2 → 4 blocks of 4 tokens in block-major order.
    assert pos[:4].tolist() == [[0, 0], [0, 1], [1, 0], [1, 1]]


def test_pos_embed_interpolation_weights_sum_to_one() -> None:
    grid = torch.tensor([[1, 8, 8]], dtype=torch.int32)
    side = 48
    indices, weights = vision_interpolation_indices_and_weights(
        grid, num_grid_per_side=side, align_corners=True, spatial_merge_size=2
    )
    assert indices.shape == (64, 4)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(64), atol=1e-5)
    # Concrete geometry contract (not just sum-to-one): corner + mid axis sample.
    # align_corners: src = index * (side-1) / (size-1); size=8 → factor 47/7.
    # Token 0 is patch (h,w)=(0,0) → exact corner of the 48² table.
    assert indices[0].tolist() == [0, 1, side, side + 1]
    assert torch.allclose(weights[0], torch.tensor([1.0, 0.0, 0.0, 0.0]))
    # Token with patch (0,1): w-axis src = 47/7, bilinear taps at floor/ceil.
    src_w = 47.0 / 7.0
    floor_w = int(src_w)
    frac = src_w - floor_w
    assert indices[1].tolist() == [
        floor_w,
        floor_w + 1,
        side + floor_w,
        side + floor_w + 1,
    ]
    assert torch.allclose(
        weights[1],
        torch.tensor([1.0 - frac, frac, 0.0, 0.0]),
        atol=1e-6,
    )


def test_embed_patches_rejects_short_batch_before_pos_add() -> None:
    """``grid_thw=[[1,2,2]]`` must not silently broadcast 1 patch → 4 tokens."""
    vit = Qwen4VisionViT(depth=1, frozen=True, linear_backend="pytorch").eval()
    grid = torch.tensor([[1, 2, 2]], dtype=torch.int32)
    assert expected_token_count(grid) == 4
    short = make_synthetic_pixel_values(grid, dtype=torch.float32)[:1]
    assert short.shape[0] == 1
    with pytest.raises(ValueError, match="expects 4 tokens"):
        vit.embed_patches(short, grid)
    with pytest.raises(ValueError, match="expects 4 tokens"):
        vit(short, grid)
    # Matched length still works (merge unit 2×2 → 4 tokens).
    ok = make_synthetic_pixel_values(grid, dtype=torch.float32)
    embedded = vit.embed_patches(ok, grid)
    assert embedded.shape == (4, 1152)


def test_rotary_inv_freq_stays_fp32_after_module_bf16_cast() -> None:
    """``Module.to(dtype=bf16)`` / BF16 load must not quantize rotary bases."""
    spec = Qwen4VisionSpec.from_profile()
    rope = Qwen4VisionRotaryEmbedding(spec)
    gold = rope.inv_freq.detach().cpu().clone()
    assert rope.inv_freq.dtype == torch.float32

    rope_bf16 = Qwen4VisionRotaryEmbedding(spec).to(dtype=torch.bfloat16)
    assert rope_bf16.inv_freq.dtype == torch.float32
    assert torch.equal(rope_bf16.inv_freq.cpu(), gold)

    pos = torch.tensor([[0, 0], [1, 2], [3, 5]], dtype=torch.long)
    cos_a, sin_a = rope(pos)
    cos_b, sin_b = rope_bf16(pos)
    assert torch.equal(cos_a, cos_b)
    assert torch.equal(sin_a, sin_b)

    # Full ViT path used by weight load (`vit.to(dtype=bf16)`).
    vit = Qwen4VisionViT(depth=1, frozen=True, linear_backend="pytorch").to(
        dtype=torch.bfloat16
    )
    assert vit.rotary_emb.inv_freq.dtype == torch.float32
    assert torch.equal(vit.rotary_emb.inv_freq.cpu(), gold)


def test_pos_embed_interp_weights_cast_to_embedding_dtype() -> None:
    """BF16 embeddings must not multiply against lingering FP32 interp weights."""
    vit = Qwen4VisionViT(depth=1, frozen=True, linear_backend="pytorch").to(
        dtype=torch.bfloat16
    )
    grid = torch.tensor([[1, 4, 4]], dtype=torch.int32)
    pixels = make_synthetic_pixel_values(grid, dtype=torch.bfloat16)
    with torch.no_grad():
        out = vit.embed_patches(pixels, grid)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out.float()).all()


def test_freeze_policy_explicit() -> None:
    vit = Qwen4VisionViT(depth=1, frozen=True, linear_backend="pytorch")
    assert vit.frozen_policy is True
    assert vit.training is False
    assert all(not p.requires_grad for p in vit.parameters())

    vit.apply_freeze_policy(False)
    assert vit.frozen_policy is False
    assert vit.training is True
    assert all(p.requires_grad for p in vit.parameters())


def test_single_block_forward_backward_shapes() -> None:
    torch.manual_seed(0)
    vit = Qwen4VisionViT(depth=1, frozen=False, linear_backend="pytorch")
    grid = torch.tensor([[1, 4, 4]], dtype=torch.int32)
    pixels = make_synthetic_pixel_values(grid, dtype=torch.float32)
    out = vit(pixels, grid)
    assert out.last_hidden_state.shape == (16, 1152)
    loss = out.last_hidden_state.float().pow(2).mean()
    loss.backward()
    grads = [p.grad for p in vit.parameters() if p.requires_grad]
    assert grads and all(g is not None for g in grads)


def test_packing_invariance_two_images() -> None:
    """Packed [A|B] features equal running A and B alone (Axis-A)."""
    torch.manual_seed(1)
    vit = Qwen4VisionViT(depth=2, frozen=True, linear_backend="pytorch")
    vit.eval()
    ga = torch.tensor([[1, 4, 4]], dtype=torch.int32)
    gb = torch.tensor([[1, 2, 2]], dtype=torch.int32)
    pa = make_synthetic_pixel_values(ga, dtype=torch.float32)
    pb = make_synthetic_pixel_values(gb, dtype=torch.float32)
    packed_grid = torch.cat([ga, gb], dim=0)
    packed_pixels = torch.cat([pa, pb], dim=0)

    with torch.no_grad():
        out_a = vit(pa, ga).last_hidden_state
        out_b = vit(pb, gb).last_hidden_state
        out_p = vit(packed_pixels, packed_grid).last_hidden_state

    assert out_p.shape[0] == out_a.shape[0] + out_b.shape[0]
    assert torch.equal(out_p[: out_a.shape[0]], out_a)
    assert torch.equal(out_p[out_a.shape[0] :], out_b)


@pytest.mark.skipif(not HAS_WEIGHTS, reason="Qwen4 vision safetensors missing")
def test_load_released_weights_and_forward() -> None:
    assert len(visual_weight_map(UPSTREAM)) == 333
    vit = load_qwen4_vision_vit(
        UPSTREAM,
        frozen=True,
        device="cpu",
        dtype=torch.bfloat16,
        linear_backend="pytorch",
    )
    assert vit.spec.depth == 27
    grid = torch.tensor([[1, 4, 4]], dtype=torch.int32)
    pixels = make_synthetic_pixel_values(grid, dtype=torch.bfloat16)
    with torch.no_grad():
        out = vit(pixels, grid)
    assert out.last_hidden_state.shape == (expected_token_count(grid), 1152)
    assert out.last_hidden_state.dtype == torch.bfloat16
    assert torch.isfinite(out.last_hidden_state.float()).all()


@pytest.mark.skipif(not HAS_WEIGHTS, reason="Qwen4 vision safetensors missing")
def test_per_layer_forward_finite_on_real_weights() -> None:
    vit = load_qwen4_vision_vit(
        UPSTREAM,
        frozen=True,
        device="cpu",
        dtype=torch.float32,
        linear_backend="pytorch",
    )
    grid = torch.tensor([[1, 4, 4]], dtype=torch.int32)
    pixels = make_synthetic_pixel_values(grid, dtype=torch.float32)
    embedded = vit.embed_patches(pixels, grid)
    prev = embedded
    with torch.no_grad():
        for layer in range(1, 4):  # first few layers; full 27 is covered by end-to-end test
            out = vit.forward_layers(embedded, grid, up_to_layer=layer).last_hidden_state
            assert out.shape == prev.shape
            assert torch.isfinite(out).all()
            assert not torch.equal(out, prev)
            prev = out


def test_default_linear_backend_is_det_gemm_for_strict_path() -> None:
    """Strict default is det-GEMM; HF gold opts into linear_backend='pytorch'."""
    vit = Qwen4VisionViT(depth=1, frozen=True)
    assert vit.linear_backend == "det_gemm"
    linears = [
        m for m in vit.modules() if m.__class__.__name__ == "Qwen4VisionLinear"
    ]
    assert linears and all(m.backend == "det_gemm" for m in linears)
    assert vit.patch_embed.linear_backend == "det_gemm"

    gold = Qwen4VisionViT(depth=1, frozen=True, linear_backend="pytorch")
    assert gold.linear_backend == "pytorch"
    assert gold.patch_embed.linear_backend == "pytorch"


def _k_tree_gemm_bf16(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Canonical FP32-leaf / BF16-node midpoint tree (same gold as Triton det-GEMM)."""
    leaf = 32
    a = a.detach().contiguous()
    b = b.detach().contiguous()

    def reduce_range(lo: int, hi: int) -> torch.Tensor:
        if hi - lo <= leaf:
            return (a[:, lo:hi].float() @ b[lo:hi, :].float()).to(torch.bfloat16)
        mid = lo + (hi - lo) // 2
        return reduce_range(lo, mid) + reduce_range(mid, hi)

    return reduce_range(0, a.size(1))


@REQUIRES_DET_GEMM
def test_det_gemm_linear_matches_k_tree_and_backend() -> None:
    """Projection-level: ViT QKV shape matches CUDA DetGemmOp.linear and K-tree gold."""
    from rl_engine.models.qwen4.vision_vit import Qwen4VisionLinear
    from rl_engine.ops.gemm.det_gemm import DetGemmOp

    torch.manual_seed(42)
    linear = Qwen4VisionLinear(1152, 3456, bias=True, backend="det_gemm")
    linear = linear.to(device="cuda", dtype=torch.bfloat16)
    x = torch.randn(16, 1152, device="cuda", dtype=torch.bfloat16)
    weight_t = linear.weight.t().contiguous()
    with torch.no_grad():
        got = linear(x)
        backend = DetGemmOp()
        via_op = backend.linear(x, linear.weight) + linear.bias
        via_tree = _k_tree_gemm_bf16(x, weight_t) + linear.bias
    assert torch.equal(got, via_op)
    assert torch.equal(got, via_tree)


def test_det_gemm_loader_refuses_triton_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Strict path must fail closed when CUDA DetGemmOp cannot be constructed."""
    import rl_engine.models.qwen4.vision_vit as vit_mod
    import rl_engine.ops.gemm.det_gemm as det_mod

    monkeypatch.setattr(vit_mod, "_DET_GEMM_OP", None)
    monkeypatch.setattr(vit_mod, "_DET_GEMM_BACKEND_ID", None)

    class _Boom:
        def __init__(self) -> None:
            raise RuntimeError("compiled extension unavailable")

    monkeypatch.setattr(det_mod, "DetGemmOp", _Boom)
    with pytest.raises(RuntimeError, match="refusing Triton/non-strict fallback"):
        vit_mod._load_det_gemm_op()


@REQUIRES_DET_GEMM
def test_det_gemm_linear_backend_packing_and_backward() -> None:
    """QW4-57 reuses det-GEMM for ViT projections (BF16 CUDA)."""
    torch.manual_seed(21)
    vit = (
        Qwen4VisionViT(depth=1, frozen=False)
        .to(device="cuda", dtype=torch.bfloat16)
        .train()
    )
    assert vit.linear_backend == "det_gemm"
    assert vit.resolve_det_gemm_provenance()
    assert all(
        getattr(m, "backend", None) == "det_gemm"
        for m in vit.modules()
        if m.__class__.__name__ == "Qwen4VisionLinear"
    )

    ga = torch.tensor([[1, 4, 4]], dtype=torch.int32, device="cuda")
    gb = torch.tensor([[1, 2, 2]], dtype=torch.int32, device="cuda")
    pa = make_synthetic_pixel_values(ga, dtype=torch.bfloat16, device="cuda")
    pb = make_synthetic_pixel_values(gb, dtype=torch.bfloat16, device="cuda")

    with torch.no_grad():
        out_a = vit(pa, ga).last_hidden_state
        out_b = vit(pb, gb).last_hidden_state
        out_p = vit(
            torch.cat([pa, pb], dim=0), torch.cat([ga, gb], dim=0)
        ).last_hidden_state
    assert torch.isfinite(out_a.float()).all()
    assert torch.equal(out_p[: out_a.shape[0]], out_a)
    assert torch.equal(out_p[out_a.shape[0] :], out_b)

    # Trainable path: gradients flow through det-GEMM linears.
    vit.zero_grad(set_to_none=True)
    loss = vit(pa, ga).last_hidden_state.float().pow(2).mean()
    loss.backward()
    grads = [p.grad for p in vit.parameters() if p.requires_grad]
    assert grads and all(g is not None for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


@REQUIRES_DET_GEMM
@pytest.mark.skipif(not HAS_WEIGHTS, reason="Qwen4 vision safetensors missing")
def test_det_gemm_real_weights_bf16_packing() -> None:
    """Strict path: released BF16 weights + det-GEMM packing invariance on CUDA."""
    vit = load_qwen4_vision_vit(
        UPSTREAM,
        frozen=True,
        device="cuda",
        dtype=torch.bfloat16,
    )
    assert vit.linear_backend == "det_gemm"
    assert vit.resolve_det_gemm_provenance()
    ga = torch.tensor([[1, 4, 4]], dtype=torch.int32, device="cuda")
    gb = torch.tensor([[1, 2, 2]], dtype=torch.int32, device="cuda")
    pa = make_synthetic_pixel_values(ga, dtype=torch.bfloat16, device="cuda")
    pb = make_synthetic_pixel_values(gb, dtype=torch.bfloat16, device="cuda")
    with torch.no_grad():
        out_a = vit(pa, ga).last_hidden_state
        out_b = vit(pb, gb).last_hidden_state
        out_p = vit(
            torch.cat([pa, pb], dim=0), torch.cat([ga, gb], dim=0)
        ).last_hidden_state
    assert out_a.shape == (16, 1152)
    assert torch.isfinite(out_a.float()).all()
    assert torch.equal(out_p[:16], out_a)
    assert torch.equal(out_p[16:], out_b)


@REQUIRES_DET_GEMM
def test_pytorch_and_det_gemm_are_distinct_contracts() -> None:
    """Document dual contract: default pytorch ≠ det_gemm at BF16 (expected)."""
    torch.manual_seed(9)
    grid = torch.tensor([[1, 4, 4]], dtype=torch.int32, device="cuda")
    pixels = make_synthetic_pixel_values(grid, dtype=torch.bfloat16, device="cuda")
    pytorch = (
        Qwen4VisionViT(depth=1, frozen=True, linear_backend="pytorch")
        .to(device="cuda", dtype=torch.bfloat16)
        .eval()
    )
    det = (
        Qwen4VisionViT(depth=1, frozen=True, linear_backend="det_gemm")
        .to(device="cuda", dtype=torch.bfloat16)
        .eval()
    )
    det.load_state_dict(pytorch.state_dict())
    with torch.no_grad():
        out_pt = pytorch(pixels, grid).last_hidden_state
        out_det = det(pixels, grid).last_hidden_state
    # Same weights, different GEMM trees → not a bitwise HF stand-in.
    assert out_pt.shape == out_det.shape
    assert torch.isfinite(out_det.float()).all()
    assert not torch.equal(out_pt, out_det)


def test_rocm_track_smoke_or_inconclusive() -> None:
    """QW4-57 platform column is CUDA+ROCm; skip unless HIP + a device exist."""
    hip = getattr(torch.version, "hip", None)
    if not hip:
        pytest.skip(
            "ROCm track INCONCLUSIVE: torch.version.hip is unset on this host; "
            "CUDA bring-up evidence only. Do not claim ROCm parity for QW4-57."
        )
    if not torch.cuda.is_available():
        pytest.skip(
            "ROCm track: torch.version.hip is set but no HIP/CUDA device is "
            "available; refuse a vacuous pass without a smoke forward."
        )
    # Minimal ROCm smoke when HIP + device are present: construct + one forward.
    # Use pytorch here so the smoke does not require a CUDA DetGemmOp build on HIP.
    vit = Qwen4VisionViT(depth=1, frozen=True, linear_backend="pytorch")
    grid = torch.tensor([[1, 4, 4]], dtype=torch.int32)
    pixels = make_synthetic_pixel_values(grid, dtype=torch.float32)
    vit = vit.to(device="cuda", dtype=torch.bfloat16)
    grid = grid.cuda()
    pixels = pixels.to(device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        out = vit(pixels, grid).last_hidden_state
    assert torch.isfinite(out.float()).all()
