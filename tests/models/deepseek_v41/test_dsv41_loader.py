# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""DSv4.1 checkpoint layout: checkpoint_spec equals the release's tensors (names, dtypes,
shapes from its safetensors headers, release_tensors.json), MXFP8 32 x 32 dequantization
is exact, and random_checkpoint fills the toy config."""

from __future__ import annotations

import json
import pathlib

import pytest
import torch

from rl_engine.models.deepseek_v41 import Dsv41Config, release_config, toy_config
from rl_engine.models.deepseek_v41.loader import (
    E4M3,
    E8M0,
    audit_vision_shard_layout,
    checkpoint_spec,
    load_vision_tensors,
    mxfp8_dequant,
    mxfp8_quantize,
    random_checkpoint,
    random_vision_checkpoint,
    skipped,
    vision_checkpoint_spec,
)

RELEASE = json.loads(pathlib.Path(__file__).with_name("release_tensors.json").read_text())
DTYPES = {
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F8_E4M3": E4M3,
    "F8_E8M0": E8M0,
    "I8": torch.int8,
}


def _release(entries: dict) -> dict:
    return {n: (tuple(shape), DTYPES[dt]) for n, (dt, shape) in entries.items()}


def test_spec_equals_the_release_layout():
    cfg = Dsv41Config.from_dict(release_config())
    assert checkpoint_spec(cfg, experts=0) == _release(RELEASE["tensors"])
    per_layer = {int(k): v for k, v in RELEASE["expert_tensors_per_layer"].items()}
    assert per_layer == {i: 6 * cfg.n_routed_experts for i in range(cfg.num_hidden_layers)}
    full = checkpoint_spec(cfg, layers=1)
    sample = _release(RELEASE["expert_samples"])
    assert {n: full[n] for n in sample if n.startswith("layers.0.")} == {
        n: v for n, v in sample.items() if n.startswith("layers.0.")
    }


def test_skipped_names():
    assert skipped("mtp.0.attn.wq_a.weight") and skipped("vision.blocks.0.norm.weight")
    assert skipped("layers.3.ffn.gate.bias_vl") and skipped("image_newline")
    assert not skipped("layers.3.ffn.gate.bias") and not skipped("embed.weight")


def test_mxfp8_dequant_is_exact():
    gen = torch.Generator().manual_seed(0)
    w = torch.randn(96, 200, generator=gen) * torch.logspace(-4, 4, 96)[:, None]
    q, s = mxfp8_quantize(w)
    assert q.dtype == E4M3 and s.dtype == E8M0 and s.shape == (3, 7)
    d = mxfp8_dequant(q, s)
    exact = q.float() * s.float().repeat_interleave(32, 0).repeat_interleave(32, 1)[:, :200]
    assert d.dtype == torch.bfloat16 and torch.equal(d.float(), exact)
    rel = ((d.float() - w).abs() / w.abs().amax(1, keepdim=True)).max()
    assert float(rel) < 2**-4  # one E4M3 step at the block max


def test_random_toy_checkpoint_matches_its_spec():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = Dsv41Config.from_dict(toy_config())
    try:
        ckpt = random_checkpoint(cfg, experts=2, device=device)
    except (RuntimeError, ImportError) as exc:  # MXFP4 quantization may need CUDA
        pytest.skip(str(exc))
    spec = checkpoint_spec(cfg, experts=2)
    assert set(ckpt) == set(spec)
    for name, (shape, dtype) in spec.items():
        assert tuple(ckpt[name].shape) == shape and ckpt[name].dtype == dtype, name
    w = mxfp8_dequant(ckpt["layers.0.attn.wq_a.weight"], ckpt["layers.0.attn.wq_a.scale"])
    assert torch.isfinite(w.float()).all() and 0.5 < float(w.float().std() * 5120**0.5) < 2


def test_vision_checkpoint_spec_266_tensors():
    spec = vision_checkpoint_spec(n_layers=32)
    assert len(spec) == 266
    block_keys = [k for k in spec if k.startswith("vision.blocks.")]
    assert len(block_keys) == 256
    assert all(dt == torch.bfloat16 for _, dt in spec.values())
    block_bytes = sum(
        int(torch.Size(shape).numel()) * 2 for k, (shape, _) in spec.items() if k in block_keys
    )
    # 32 ViT blocks (hidden=1024, inter=2816) = ~822 MB BF16
    assert 800_000_000 < block_bytes < 840_000_000


def _write_synthetic_vision_shards(
    root: pathlib.Path,
    tensors: dict[str, torch.Tensor],
    *,
    multishard: bool,
    total_shards: int = 48,
) -> dict[str, str]:
    from safetensors.torch import save_file

    by_shard: dict[str, dict[str, torch.Tensor]] = {}
    weight_map: dict[str, str] = {}
    for name, tensor in tensors.items():
        if name.startswith(("image_start", "image_end", "image_newline")):
            shard = f"model-00002-of-{total_shards:05d}.safetensors"
        elif name.startswith("vision.blocks."):
            blk = int(name.split(".")[2])
            idx = blk + 3 if multishard else 1
            shard = f"model-{idx:05d}-of-{total_shards:05d}.safetensors"
        else:
            shard = f"model-00001-of-{total_shards:05d}.safetensors"
        by_shard.setdefault(shard, {})[name] = tensor.contiguous().cpu()
        weight_map[name] = shard
    total = 0
    for shard, payload in by_shard.items():
        save_file(payload, str(root / shard), metadata={"format": "pt"})
        total += sum(t.numel() * t.element_size() for t in payload.values())
    index = {"metadata": {"total_size": total}, "weight_map": weight_map}
    (root / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2), encoding="utf-8"
    )
    return weight_map


def test_multishard_vision_loader_34_shards_and_per_shard_unmap(tmp_path: pathlib.Path):
    from rl_engine.models.deepseek_v4.loader import SafetensorsDir

    # Use tiny dims so all 32 ViT blocks + 34 shards write and load in <1s on CPU
    dims = dict(n_layers=32, dim=16, inter_dim=32, patch_size=2, downsample_ratio=3, llm_dim=32)
    ref = random_vision_checkpoint(**dims, seed=7)
    _write_synthetic_vision_shards(tmp_path, ref, multishard=True)

    audit = audit_vision_shard_layout(tmp_path, n_layers=32, strict=True)
    assert audit["layout_kind"] == "multishard_00003_00034"
    assert audit["total_vision_tensors"] == 266
    assert audit["vision_block_tensors"] == 256
    assert audit["shards_touched"] == 34
    assert audit["all_blocks_relocated_out_of_shard1"] is True

    class _TrackingSafetensorsDir(SafetensorsDir):
        def __init__(self, path):
            super().__init__(path)
            self.peak_open = 0

        def __getitem__(self, name: str):
            val = super().__getitem__(name)
            self.peak_open = max(self.peak_open, len(self._open))
            return val

    src = _TrackingSafetensorsDir(tmp_path)
    loaded = load_vision_tensors(src, **dims, device="cpu", unmap_per_shard=True)
    assert src.peak_open == 1
    assert len(src._open) == 0
    assert set(loaded) == set(ref)
    for k, want in ref.items():
        assert torch.equal(loaded[k], want), k


def test_multishard_vision_loader_legacy_single_shard_compat(tmp_path: pathlib.Path):
    dims = dict(n_layers=32, dim=16, inter_dim=32, patch_size=2, downsample_ratio=3, llm_dim=32)
    ref = random_vision_checkpoint(**dims, seed=13)
    _write_synthetic_vision_shards(tmp_path, ref, multishard=False)

    audit = audit_vision_shard_layout(tmp_path, n_layers=32, strict=True)
    assert audit["layout_kind"] == "single_shard_00001"
    assert audit["shards_touched"] == 2
    assert audit["all_blocks_relocated_out_of_shard1"] is False

    loaded = load_vision_tensors(tmp_path, **dims, device="cpu", unmap_per_shard=True)
    for k, want in ref.items():
        assert torch.equal(loaded[k], want), k


def test_multishard_vision_loader_fails_closed(tmp_path: pathlib.Path):
    dims = dict(n_layers=2, dim=16, inter_dim=32, patch_size=2, downsample_ratio=3, llm_dim=32)
    ref = random_vision_checkpoint(**dims, seed=3)

    # Missing tensor fails closed
    bad_missing = {k: v for k, v in ref.items() if k != "vision.blocks.1.mlp.w2.weight"}
    with pytest.raises(ValueError, match="missing 1 vision tensors"):
        load_vision_tensors(bad_missing, **dims, device="cpu")

    # Wrong dtype fails closed
    bad_dtype = dict(ref)
    bad_dtype["vision.blocks.0.norm1.weight"] = bad_dtype["vision.blocks.0.norm1.weight"].float()
    with pytest.raises(TypeError, match="expected dtype torch.bfloat16"):
        load_vision_tensors(bad_dtype, **dims, device="cpu")

    # Wrong shape fails closed
    bad_shape = dict(ref)
    bad_shape["image_start"] = torch.zeros(12, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="expected shape"):
        load_vision_tensors(bad_shape, **dims, device="cpu")


def test_real_1214_index_vision_audit():
    import os

    meta_dir = os.environ.get("DSV41_1214_META")
    if not meta_dir or not pathlib.Path(meta_dir).is_dir():
        pytest.skip("set DSV41_1214_META to audit real 1214 model.safetensors.index.json")
    audit = audit_vision_shard_layout(meta_dir, n_layers=32, strict=True)
    assert audit["layout_kind"] == "multishard_00003_00034"
    assert audit["total_vision_tensors"] == 266
    assert audit["vision_block_tensors"] == 256
    assert audit["shards_touched"] == 34
    assert audit["all_blocks_relocated_out_of_shard1"] is True
    assert audit["block_to_shard"][0] == "model-00003-of-00048.safetensors"
    assert audit["block_to_shard"][31] == "model-00034-of-00048.safetensors"
