# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""QW4-57 parity against official ``transformers>=5.26`` ``Qwen4MoeVisionModel``."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

from rl_engine.models.qwen4.spec import VISION_PROFILE, Qwen4VisionSpec
from rl_engine.models.qwen4.vision_vit import make_synthetic_pixel_values
from rl_engine.models.qwen4.vision_weights import load_qwen4_vision_vit

FIXTURES = Path(__file__).resolve().parent / "fixtures"
UPSTREAM = Path(__file__).resolve().parents[3] / ".tmp_qwen4_upstream"
HAS_WEIGHTS = (UPSTREAM / "model-00033-of-00033.safetensors").is_file()
VENV_TF = Path(__file__).resolve().parents[3] / ".venv_hf526"


def _ensure_official_transformers() -> None:
    """Prefer the local 5.26 venv when the process still has an older install."""
    try:
        import transformers

        if tuple(int(x) for x in transformers.__version__.split(".")[:2]) >= (5, 26):
            from transformers import Qwen4MoeVisionModel  # noqa: F401

            return
    except Exception:
        pass
    site = VENV_TF / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    if site.is_dir():
        sys.path.insert(0, str(site))
    import transformers

    if tuple(int(x) for x in transformers.__version__.split(".")[:2]) < (5, 26):
        pytest.skip(f"need transformers>=5.26, got {transformers.__version__}")
    from transformers import Qwen4MoeVisionModel  # noqa: F401


def _official_vision_model(depth: int | None = None, dtype: torch.dtype = torch.float32):
    _ensure_official_transformers()
    from transformers import Qwen4MoeVisionConfig, Qwen4MoeVisionModel

    profile = dict(VISION_PROFILE)
    if depth is not None:
        profile["depth"] = depth
    # released config omits rope_parameters; HF fills axial defaults
    cfg = Qwen4MoeVisionConfig(
        depth=int(profile["depth"]),
        hidden_size=int(profile["hidden_size"]),
        intermediate_size=int(profile["intermediate_size"]),
        num_heads=int(profile["num_heads"]),
        in_channels=int(profile["in_channels"]),
        patch_size=int(profile["patch_size"]),
        temporal_patch_size=int(profile["temporal_patch_size"]),
        spatial_merge_size=int(profile["spatial_merge_size"]),
        out_hidden_size=int(profile["out_hidden_size"]),
        num_position_embeddings=int(profile["num_position_embeddings"]),
        hidden_act=str(profile["hidden_act"]),
        deepstack_visual_indexes=list(profile.get("deepstack_visual_indexes") or []),
        # Default SDPA drifts by ~1 ULP vs the deterministic eager path.
        attn_implementation="eager",
    )
    model = Qwen4MoeVisionModel(cfg).to(dtype=dtype)
    model.eval()
    return model


def test_official_hf_config_matches_fixture() -> None:
    _ensure_official_transformers()
    from transformers import Qwen4MoeVisionConfig

    released = json.loads((FIXTURES / "config.json").read_text())["vision_config"]
    cfg = Qwen4MoeVisionConfig(**{k: v for k, v in released.items() if k != "model_type"})
    spec = Qwen4VisionSpec.from_profile()
    assert cfg.depth == spec.depth
    assert cfg.hidden_size == spec.hidden_size
    assert cfg.out_hidden_size == spec.out_hidden_size
    assert cfg.rope_parameters["rope_type"] == "axial"


def test_official_hf_random_weights_last_hidden_bitwise() -> None:
    torch.manual_seed(3)
    from rl_engine.models.qwen4.vision_vit import Qwen4VisionViT

    ours = Qwen4VisionViT(depth=2, frozen=True).eval()
    hf = _official_vision_model(depth=2, dtype=torch.float32)
    # HF module includes merger; ours is pre-merger only.
    missing, unexpected = hf.load_state_dict(ours.state_dict(), strict=False)
    assert not unexpected
    assert missing and all(k.startswith("merger.") for k in missing)

    grid = torch.tensor([[1, 4, 4]], dtype=torch.int64)
    pixels = make_synthetic_pixel_values(grid, dtype=torch.float32)
    with torch.no_grad():
        out_ours = ours(pixels, grid).last_hidden_state
        out_hf = hf(hidden_states=pixels, grid_thw=grid).last_hidden_state
    assert out_ours.shape == out_hf.shape
    assert torch.equal(out_ours, out_hf)


@pytest.mark.skipif(not HAS_WEIGHTS, reason="Qwen4 vision safetensors missing")
def test_official_hf_real_weights_float32_bitwise() -> None:
    ours = load_qwen4_vision_vit(UPSTREAM, frozen=True, device="cpu", dtype=torch.float32)
    hf = _official_vision_model(dtype=torch.float32)
    missing, unexpected = hf.load_state_dict(ours.state_dict(), strict=False)
    assert not unexpected
    assert missing and all(k.startswith("merger.") for k in missing)

    grid = torch.tensor([[1, 8, 8]], dtype=torch.int64)
    pixels = make_synthetic_pixel_values(grid, dtype=torch.float32)
    with torch.no_grad():
        out_ours = ours(pixels, grid).last_hidden_state
        out_hf = hf(hidden_states=pixels, grid_thw=grid).last_hidden_state
    assert torch.equal(out_ours, out_hf)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.skipif(not HAS_WEIGHTS, reason="Qwen4 vision safetensors missing")
def test_gpu_real_weights_forward_and_packing() -> None:
    """CUDA track: real-weight forward + packing invariance on GPU."""
    from rl_engine.models.qwen4.vision_vit import Qwen4VisionViT

    vit = load_qwen4_vision_vit(UPSTREAM, frozen=True, device="cuda", dtype=torch.float32)
    ga = torch.tensor([[1, 4, 4]], dtype=torch.int32, device="cuda")
    gb = torch.tensor([[1, 2, 2]], dtype=torch.int32, device="cuda")
    pa = make_synthetic_pixel_values(ga, dtype=torch.float32, device="cuda")
    pb = make_synthetic_pixel_values(gb, dtype=torch.float32, device="cuda")
    with torch.no_grad():
        out_a = vit(pa, ga).last_hidden_state
        out_b = vit(pb, gb).last_hidden_state
        out_p = vit(torch.cat([pa, pb], dim=0), torch.cat([ga, gb], dim=0)).last_hidden_state
    assert out_a.shape == (16, 1152)
    assert torch.isfinite(out_a).all()
    assert torch.equal(out_p[:16], out_a)
    assert torch.equal(out_p[16:], out_b)

    # Shallow random-weight GPU path also works (no checkpoint).
    small = Qwen4VisionViT(depth=1, frozen=True).cuda().eval()
    with torch.no_grad():
        out = small(pa, ga).last_hidden_state
    assert out.shape == (16, 1152)
    assert torch.isfinite(out).all()
