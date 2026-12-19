# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""QW4-58 vision 2×2 merge + projector unit gates."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from rl_engine.models.qwen4.vision_merger import (
    Qwen4VisionPatchMerger,
    Qwen4VisionTower,
    merged_cu_seqlens,
    merged_token_count,
)
from rl_engine.models.qwen4.vision_vit import (
    Qwen4VisionLinear,
    make_synthetic_pixel_values,
)
from rl_engine.models.qwen4.vision_weights import (
    MERGER_PREFIX,
    load_qwen4_vision_merger,
    load_qwen4_vision_tower,
    load_visual_state_dict,
)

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


def test_merged_token_geometry() -> None:
    grid = torch.tensor([[1, 4, 4], [2, 2, 2]], dtype=torch.int32)
    # Frames: 4x4 → 4 tokens; then two 2x2 frames → 1+1 (not global 24//4).
    assert merged_token_count(grid) == 4 + 1 + 1
    cu = merged_cu_seqlens(grid)
    assert cu.tolist() == [0, 4, 5, 6]
    assert int(cu[-1].item()) == merged_token_count(grid)


def test_merged_token_count_matches_cu_seqlens_per_frame() -> None:
    """Reject grids where only the *global* token total is merge-divisible."""
    # Two frames of H*W=2: global T*H*W=4 is divisible by 4, but H=1 is illegal.
    bad = torch.tensor([[2, 1, 2]], dtype=torch.int32)
    with pytest.raises(ValueError, match="grid H/W must be divisible"):
        merged_token_count(bad)
    with pytest.raises(ValueError, match="grid H/W must be divisible"):
        merged_cu_seqlens(bad)


def test_merger_rejects_hw_not_independently_merge_aligned() -> None:
    """H×W may be divisible by merge² while H or W alone is not.

    Flink-ddd: ``[[1, 1, 4]]`` / ``[[1, 4, 1]]`` / ``[[1, 3, 4]]`` must fail
    closed before the merger silently packs incomplete 2×2 blocks.
    """
    merger = Qwen4VisionPatchMerger(frozen=True, linear_backend="pytorch")
    cases = (
        torch.tensor([[1, 1, 4]], dtype=torch.int32),
        torch.tensor([[1, 4, 1]], dtype=torch.int32),
        torch.tensor([[1, 3, 4]], dtype=torch.int32),
    )
    for grid in cases:
        n = int((grid[:, 0] * grid[:, 1] * grid[:, 2]).sum().item())
        # Sanity: product *is* divisible by the merge unit — the old check alone
        # would accept these; independent H/W validation must still reject.
        assert n % 4 == 0
        hidden = torch.randn(n, 1152)
        with pytest.raises(ValueError, match="grid H/W must be divisible"):
            merger(hidden, grid_thw=grid)
        with pytest.raises(ValueError, match="grid H/W must be divisible"):
            merged_token_count(grid)
        with pytest.raises(ValueError, match="grid H/W must be divisible"):
            merged_cu_seqlens(grid)


def test_merger_freeze_policy_explicit() -> None:
    merger = Qwen4VisionPatchMerger(frozen=True, linear_backend="pytorch")
    assert merger.frozen_policy is True
    assert merger.training is False
    assert all(not p.requires_grad for p in merger.parameters())

    merger.apply_freeze_policy(False)
    assert merger.frozen_policy is False
    assert merger.training is True
    assert all(p.requires_grad for p in merger.parameters())


def test_tower_freeze_policy_freezes_vit_and_merger() -> None:
    tower = Qwen4VisionTower(depth=1, frozen=True, linear_backend="pytorch")
    assert tower.frozen_policy is True
    assert tower.training is False
    assert tower.vit.frozen_policy is True
    assert tower.vit.training is False
    assert tower.merger.frozen_policy is True
    assert tower.merger.training is False
    assert all(not p.requires_grad for p in tower.parameters())

    tower.apply_freeze_policy(False)
    assert tower.frozen_policy is False
    assert tower.training is True
    assert tower.vit.frozen_policy is False
    assert tower.merger.frozen_policy is False
    assert all(p.requires_grad for p in tower.parameters())


def test_tower_component_freeze_independent() -> None:
    """ViT can stay frozen while merger trains (and the reverse)."""
    tower = Qwen4VisionTower(depth=1, frozen=True, linear_backend="pytorch")
    tower.apply_freeze_policy(vit_frozen=True, merger_frozen=False)
    assert tower.vit.frozen_policy is True
    assert tower.vit.training is False
    assert tower.merger.frozen_policy is False
    assert tower.merger.training is True
    assert tower.frozen_policy is False  # not jointly frozen
    assert tower.training is True  # parent trainable if any component is
    assert all(not p.requires_grad for p in tower.vit.parameters())
    assert all(p.requires_grad for p in tower.merger.parameters())

    tower.apply_freeze_policy(vit_frozen=False, merger_frozen=True)
    assert tower.vit.frozen_policy is False
    assert tower.vit.training is True
    assert tower.merger.frozen_policy is True
    assert tower.merger.training is False
    assert tower.training is True
    assert all(p.requires_grad for p in tower.vit.parameters())
    assert all(not p.requires_grad for p in tower.merger.parameters())


def test_default_merger_linear_backend_is_det_gemm_for_strict_path() -> None:
    merger = Qwen4VisionPatchMerger(frozen=True)
    assert merger.linear_backend == "det_gemm"
    linears = [m for m in merger.modules() if isinstance(m, Qwen4VisionLinear)]
    assert linears and all(m.backend == "det_gemm" for m in linears)
    gold = Qwen4VisionPatchMerger(frozen=True, linear_backend="pytorch")
    assert gold.linear_backend == "pytorch"


def test_merger_rejects_bad_token_count() -> None:
    merger = Qwen4VisionPatchMerger(frozen=True, linear_backend="pytorch")
    with pytest.raises(ValueError, match="not divisible"):
        merger(torch.randn(3, 1152))


def test_merger_forward_shape_and_grad() -> None:
    torch.manual_seed(0)
    merger = Qwen4VisionPatchMerger(frozen=False, linear_backend="pytorch")
    x = torch.randn(16, 1152, requires_grad=True)
    y = merger(x)
    assert y.shape == (4, 2048)
    y.pow(2).mean().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0
    grads = [p.grad for p in merger.parameters() if p.requires_grad]
    assert grads and all(g is not None for g in grads)


def test_tower_composes_vit_and_merger_shapes() -> None:
    torch.manual_seed(1)
    tower = Qwen4VisionTower(depth=1, frozen=True, linear_backend="pytorch")
    grid = torch.tensor([[1, 4, 4]], dtype=torch.int32)
    pixels = make_synthetic_pixel_values(grid, dtype=torch.float32)
    out = tower(pixels, grid)
    assert out.last_hidden_state.shape == (16, 1152)
    assert out.pooler_output.shape == (4, 2048)
    assert out.merged_cu_seqlens.tolist() == [0, 4]


def test_tower_video_temporal_frames_through_merger() -> None:
    """T=2 grid: per-frame merge units land in merged_cu_seqlens and pooler length."""
    torch.manual_seed(4)
    tower = Qwen4VisionTower(depth=1, frozen=True, linear_backend="pytorch").eval()
    grid = torch.tensor([[2, 4, 4]], dtype=torch.int32)  # two frames × 16 patches
    pixels = make_synthetic_pixel_values(grid, dtype=torch.float32)
    with torch.no_grad():
        out = tower(pixels, grid)
    assert out.last_hidden_state.shape == (32, 1152)
    assert out.pooler_output.shape == (8, 2048)  # 32 / 4
    assert out.merged_cu_seqlens.tolist() == [0, 4, 8]
    assert torch.isfinite(out.pooler_output).all()


def test_tower_packing_pooler_bitwise_packed_equals_per_image() -> None:
    """Packed pooler tokens must equal per-image pooler (LLM-consumed features)."""
    torch.manual_seed(2)
    tower = Qwen4VisionTower(depth=1, frozen=True, linear_backend="pytorch").eval()
    ga = torch.tensor([[1, 4, 4]], dtype=torch.int32)
    gb = torch.tensor([[1, 2, 2]], dtype=torch.int32)
    pa = make_synthetic_pixel_values(ga, dtype=torch.float32)
    pb = make_synthetic_pixel_values(gb, dtype=torch.float32)
    with torch.no_grad():
        a = tower(pa, ga)
        b = tower(pb, gb)
        packed = tower(torch.cat([pa, pb], dim=0), torch.cat([ga, gb], dim=0))
    assert torch.equal(packed.last_hidden_state[:16], a.last_hidden_state)
    assert torch.equal(packed.last_hidden_state[16:], b.last_hidden_state)
    assert packed.pooler_output.shape == (5, 2048)
    assert torch.equal(packed.pooler_output[:4], a.pooler_output)
    assert torch.equal(packed.pooler_output[4:], b.pooler_output)
    assert packed.merged_cu_seqlens.tolist() == [0, 4, 5]


@pytest.mark.skipif(not HAS_WEIGHTS, reason="Qwen4 vision safetensors missing")
def test_load_merger_real_weights_shape() -> None:
    merger = load_qwen4_vision_merger(
        UPSTREAM,
        frozen=True,
        device="cpu",
        dtype=torch.float32,
        linear_backend="pytorch",
    )
    y = merger(torch.randn(16, 1152, dtype=torch.float32))
    assert y.shape == (4, 2048)
    assert torch.isfinite(y).all()


@pytest.mark.skipif(not HAS_WEIGHTS, reason="Qwen4 vision safetensors missing")
def test_load_merger_reads_only_merger_keys() -> None:
    visual = load_visual_state_dict(
        UPSTREAM, include_merger=True, only_merger=True, device="cpu"
    )
    assert visual and all(k.startswith(MERGER_PREFIX) for k in visual)
    assert len(visual) == 6


@pytest.mark.skipif(not HAS_WEIGHTS, reason="Qwen4 vision safetensors missing")
def test_load_tower_real_weights_shapes() -> None:
    tower = load_qwen4_vision_tower(
        UPSTREAM,
        frozen=True,
        device="cpu",
        dtype=torch.float32,
        linear_backend="pytorch",
    )
    grid = torch.tensor([[1, 4, 4]], dtype=torch.int32)
    pixels = make_synthetic_pixel_values(grid, dtype=torch.float32)
    with torch.no_grad():
        out = tower(pixels, grid)
    assert out.last_hidden_state.shape == (16, 1152)
    assert out.pooler_output.shape == (4, 2048)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.skipif(not HAS_WEIGHTS, reason="Qwen4 vision safetensors missing")
def test_gpu_tower_real_weights_forward_and_shapes() -> None:
    """CUDA track smoke: real-weight tower forward on GPU (pytorch float32 path)."""
    tower = load_qwen4_vision_tower(
        UPSTREAM,
        frozen=True,
        device="cuda",
        dtype=torch.float32,
        linear_backend="pytorch",
    )
    grid = torch.tensor([[1, 4, 4]], dtype=torch.int32, device="cuda")
    pixels = make_synthetic_pixel_values(grid, dtype=torch.float32, device="cuda")
    with torch.no_grad():
        out = tower(pixels, grid)
    assert out.pooler_output.shape == (4, 2048)
    assert torch.isfinite(out.pooler_output).all()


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
def test_merger_det_gemm_fc_shapes_match_k_tree_and_backend() -> None:
    """Merger fc1 (4608→4608) and fc2 (4608→2048) match DetGemmOp.linear / K-tree."""
    from rl_engine.ops.gemm.det_gemm import DetGemmOp

    torch.manual_seed(42)
    for in_f, out_f in ((4608, 4608), (4608, 2048)):
        linear = Qwen4VisionLinear(in_f, out_f, bias=True, backend="det_gemm")
        linear = linear.to(device="cuda", dtype=torch.bfloat16)
        x = torch.randn(8, in_f, device="cuda", dtype=torch.bfloat16)
        weight_t = linear.weight.t().contiguous()
        with torch.no_grad():
            got = linear(x)
            backend = DetGemmOp()
            via_op = backend.linear(x, linear.weight) + linear.bias
            via_tree = _k_tree_gemm_bf16(x, weight_t) + linear.bias
        assert torch.equal(got, via_op), (in_f, out_f)
        assert torch.equal(got, via_tree), (in_f, out_f)


@REQUIRES_DET_GEMM
def test_merger_det_gemm_backend_smoke_and_dual_contract() -> None:
    """Strict default is det-GEMM; pytorch remains a distinct HF-gold contract."""
    torch.manual_seed(8)
    pt = Qwen4VisionPatchMerger(frozen=True, linear_backend="pytorch").to(
        device="cuda", dtype=torch.bfloat16
    )
    det = Qwen4VisionPatchMerger(frozen=True).to(device="cuda", dtype=torch.bfloat16)
    det.load_state_dict(pt.state_dict())
    x = torch.randn(16, 1152, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        out_pt = pt(x)
        out_det = det(x)
    assert out_pt.shape == out_det.shape == (4, 2048)
    assert torch.isfinite(out_det.float()).all()
    assert not torch.equal(out_pt, out_det)


@REQUIRES_DET_GEMM
@pytest.mark.skipif(not HAS_WEIGHTS, reason="Qwen4 vision safetensors missing")
def test_merger_det_gemm_real_weights_bf16_forward() -> None:
    """Released BF16 merger weights + det-GEMM forward finiteness on CUDA."""
    merger = load_qwen4_vision_merger(
        UPSTREAM,
        frozen=True,
        device="cuda",
        dtype=torch.bfloat16,
    )
    assert merger.linear_backend == "det_gemm"
    x = torch.randn(16, 1152, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        y = merger(x)
    assert y.shape == (4, 2048)
    assert torch.isfinite(y.float()).all()


def test_rocm_track_smoke_or_inconclusive() -> None:
    """QW4-58 platform column is CUDA+ROCm; skip unless HIP + a device exist."""
    hip = getattr(torch.version, "hip", None)
    if not hip:
        pytest.skip(
            "ROCm track INCONCLUSIVE: torch.version.hip is unset on this host; "
            "CUDA bring-up evidence only. Do not claim ROCm parity for QW4-58."
        )
    if not torch.cuda.is_available():
        pytest.skip(
            "ROCm track: torch.version.hip is set but no HIP/CUDA device is "
            "available; refuse a vacuous pass without a smoke forward."
        )
    merger = Qwen4VisionPatchMerger(frozen=True, linear_backend="pytorch").to(
        device="cuda", dtype=torch.bfloat16
    )
    x = torch.randn(16, 1152, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        y = merger(x)
    assert y.shape == (4, 2048)
    assert torch.isfinite(y.float()).all()
