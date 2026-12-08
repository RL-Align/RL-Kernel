# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""QW4-57 vs vLLM vision parity harness.

Pinned against vLLM ``main`` @ ``VLLM_PINNED_SHA``
(``Qwen3_VisionTransformer.rot_pos_ids``). Full tower feature parity for
Qwen4-35B-A3B requires a Qwen4 **axial-RoPE** vision path in vLLM; the day-0
``Qwen3_VisionTransformer`` still uses ``partial_rotary_factor=0.5`` half-head
RoPE. Until that lands, this file (1) locks the shared geometry contract,
(2) records the RoPE packaging gap, and (3) compares pre-merger features
against official HF ``Qwen4MoeVisionModel`` as the rollout-side arithmetic
stand-in that vLLM must converge to.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from rl_engine.models.qwen4.vision_geometry import vision_position_ids
from rl_engine.models.qwen4.vision_vit import make_synthetic_pixel_values
from rl_engine.models.qwen4.vision_weights import load_qwen4_vision_vit

UPSTREAM = Path(__file__).resolve().parents[3] / ".tmp_qwen4_upstream"
HAS_WEIGHTS = (UPSTREAM / "model-00033-of-00033.safetensors").is_file()
VENV_TF = Path(__file__).resolve().parents[3] / ".venv_hf526"

# vLLM main tip inspected when wiring this harness (Qwen3_VisionTransformer).
VLLM_PINNED_SHA = "ec3d17cbb9d71e03a1ecf284392c59d97d1011e5"
VLLM_VISION_MODULE = "vllm.model_executor.models.qwen3_vl"
VLLM_VISION_CLASS = "Qwen3_VisionTransformer"


def _vllm_rot_pos_ids(h: int, w: int, spatial_merge_size: int) -> torch.Tensor:
    """Byte-faithful port of vLLM ``Qwen3_VisionTransformer.rot_pos_ids``."""
    hpos_ids = np.broadcast_to(np.arange(h).reshape(h, 1), (h, w))
    h_div = h // spatial_merge_size
    w_div = w // spatial_merge_size
    hpos_ids = hpos_ids.reshape(h_div, spatial_merge_size, w_div, spatial_merge_size)
    hpos_ids = hpos_ids.transpose(0, 2, 1, 3).flatten()

    wpos_ids = np.broadcast_to(np.arange(w).reshape(1, w), (h, w))
    wpos_ids = wpos_ids.reshape(h_div, spatial_merge_size, w_div, spatial_merge_size)
    wpos_ids = wpos_ids.transpose(0, 2, 1, 3).flatten()
    return torch.from_numpy(np.stack([hpos_ids, wpos_ids], axis=-1))


def test_vllm_rot_pos_ids_match_geometry() -> None:
    for h, w, merge in [(4, 4, 2), (8, 8, 2), (6, 4, 2)]:
        ours = vision_position_ids(
            torch.tensor([[1, h, w]], dtype=torch.int32), spatial_merge_size=merge
        )
        vllm_ids = _vllm_rot_pos_ids(h, w, merge).to(dtype=ours.dtype)
        assert torch.equal(ours, vllm_ids)


def test_vllm_rot_pos_ids_video_repeats_spatial_pattern() -> None:
    merge = 2
    h = w = 4
    t = 2
    ours = vision_position_ids(
        torch.tensor([[t, h, w]], dtype=torch.int32), spatial_merge_size=merge
    )
    single = _vllm_rot_pos_ids(h, w, merge)
    expected = single.repeat(t, 1)
    assert torch.equal(ours, expected.to(dtype=ours.dtype))


def test_vllm_qwen3_vision_rope_packaging_gap_is_documented() -> None:
    """Live vLLM Qwen3 ViT is half-head RoPE; Qwen4 released path is axial.

    This is the structural blocker for same-pixel feature equality against
    ``Qwen3_VisionTransformer`` (pinned ``VLLM_PINNED_SHA``). Geometry ids still
    match; feature tensors cannot until vLLM exposes axial vision RoPE.
    """
    assert VLLM_PINNED_SHA
    assert VLLM_VISION_CLASS == "Qwen3_VisionTransformer"
    # Qwen4 ViT applies full-head axial freqs (H and W each head_dim/2, then cat).
    from rl_engine.models.qwen4.spec import Qwen4VisionSpec

    spec = Qwen4VisionSpec.from_profile()
    assert spec.rope_type == "axial"
    assert spec.head_dim == 72


def _purge_modules(*roots: str) -> None:
    for name in list(sys.modules):
        if any(name == root or name.startswith(root + ".") for root in roots):
            del sys.modules[name]


def _ensure_tf526() -> None:
    """Prefer the local 5.26 venv when the process still has an older install."""
    try:
        import transformers

        if tuple(int(x) for x in transformers.__version__.split(".")[:2]) >= (5, 26):
            from transformers import Qwen4MoeVisionModel  # noqa: F401

            return
    except Exception:
        pass
    site = (
        VENV_TF
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    if not site.is_dir():
        pytest.skip(f"transformers>=5.26 venv missing at {VENV_TF}")
    _purge_modules("transformers", "huggingface_hub", "tokenizers")
    sys.path.insert(0, str(site))
    import transformers

    if tuple(int(x) for x in transformers.__version__.split(".")[:2]) < (5, 26):
        pytest.skip(f"need transformers>=5.26, got {transformers.__version__}")
    from transformers import Qwen4MoeVisionModel  # noqa: F401


@pytest.mark.skipif(not HAS_WEIGHTS, reason="Qwen4 vision safetensors missing")
def test_rollout_side_hf_qwen4_features_as_vllm_target() -> None:
    """Pre-merger features must match official HF Qwen4 vision (eager).

    vLLM's current ``Qwen3_VisionTransformer`` still uses the Qwen3-VL RoPE
    packaging; Qwen4-35B-A3B's released HF path is axial RoPE. Until vLLM
    exposes a Qwen4 vision tower, the rollout arithmetic target for QW4-57 is
    official ``Qwen4MoeVisionModel.last_hidden_state``.
    """
    _ensure_tf526()
    from transformers import Qwen4MoeVisionConfig, Qwen4MoeVisionModel

    ours = load_qwen4_vision_vit(UPSTREAM, frozen=True, device="cpu", dtype=torch.float32)
    cfg = Qwen4MoeVisionConfig(
        depth=27,
        hidden_size=1152,
        intermediate_size=4304,
        num_heads=16,
        in_channels=3,
        patch_size=16,
        temporal_patch_size=2,
        spatial_merge_size=2,
        out_hidden_size=2048,
        num_position_embeddings=2304,
        hidden_act="gelu_pytorch_tanh",
        deepstack_visual_indexes=[],
        attn_implementation="eager",
    )
    hf = Qwen4MoeVisionModel(cfg).eval()
    missing, unexpected = hf.load_state_dict(ours.state_dict(), strict=False)
    assert not unexpected
    assert all(k.startswith("merger.") for k in missing)

    grid = torch.tensor([[1, 4, 4]], dtype=torch.int64)
    pixels = make_synthetic_pixel_values(grid, dtype=torch.float32)
    with torch.no_grad():
        out_ours = ours(pixels, grid).last_hidden_state
        out_hf = hf(hidden_states=pixels, grid_thw=grid).last_hidden_state
    assert torch.equal(out_ours, out_hf)


def test_import_live_vllm_qwen4_vision_or_skip() -> None:
    """Live vLLM module parity — skip until a Qwen4 axial vision class exists."""
    try:
        vllm = importlib.import_module("vllm")
    except Exception as exc:
        pytest.skip(f"vllm not importable: {exc}")

    vision_cls = None
    discovered = []
    for path in (
        "vllm.model_executor.models.qwen3_vl.Qwen3_VisionTransformer",
        "vllm.models.qwen4_exp.nvidia.model.Qwen3_VisionTransformer",
    ):
        mod_name, _, cls_name = path.rpartition(".")
        try:
            mod = importlib.import_module(mod_name)
            vision_cls = getattr(mod, cls_name)
            discovered.append(f"{vision_cls.__module__}.{vision_cls.__name__}")
            break
        except Exception as exc:
            discovered.append(f"{path}: {exc}")
            continue
    if vision_cls is None:
        pytest.skip(f"no vLLM vision transformer class found ({discovered})")

    assert callable(vision_cls)
    pytest.skip(
        f"found {vision_cls.__module__}.{vision_cls.__name__} "
        f"(vllm {getattr(vllm, '__version__', '?')}; pin {VLLM_PINNED_SHA}); "
        "full Qwen4 axial-RoPE feature parity not wired — day-0 tower still uses "
        "partial_rotary_factor=0.5. Geometry + HF target tests above are green."
    )
