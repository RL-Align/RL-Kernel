# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Vidu S3 LoRA contract: targets, fail-closed validation, in-place sync (RFC #1015 row 29)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.models.vidu_s3 import lora as L
from rl_engine.models.vidu_s3.config import preset

SPEC = L.LoRASpec(rank=4, alpha=8.0)


def test_mini_targets_follow_block_shapes():
    cfg = preset("avatar-mini")
    t = L.lora_targets(cfg, [0])
    names = sorted(k.split(".", 2)[2] for k in t)
    assert "self_attention.x_qkv.weight" in names and "self_attention.c_proj.weight" in names
    assert all(
        not any(b in n for b in ("modulate", "layernorm", "r_embed", "router")) for n in names
    )
    # 3 streams x (qkv, proj) + 3 streams x (fc1, fc2) on a dense Mini block
    assert len(t) == 12
    assert t["vidu_blocks.0.x_mlp.linear_fc1.weight"].out_features == 2 * cfg.ffn_hidden_size


def test_last_block_has_no_c_stream_proj_or_mlp():
    cfg = preset("avatar-mini")
    names = {k.split(".", 2)[2] for k in L.lora_targets(cfg, [cfg.num_layers - 1])}
    assert "self_attention.c_proj.weight" not in names and "c_mlp.linear_fc1.weight" not in names


def test_pro_moe_block_has_expert_targets():
    cfg = preset("avatar-pro")
    t = L.lora_targets(cfg, [0, 1])
    assert not any(v.experts for k, v in t.items() if v.layer == 0)
    ex = {k: v for k, v in t.items() if v.experts}
    assert len(ex) == 2 and all(v.layer == 1 and v.experts == 256 for v in ex.values())


def test_kinds_filter_and_unknown_kind():
    cfg = preset("avatar-mini")
    assert all(v.kind == "qkv" for v in L.lora_targets(cfg, [0], ["qkv"]).values())
    with pytest.raises(L.AdapterError):
        L.lora_targets(cfg, [0], ["router"])


def test_init_is_zero_b_and_validates():
    cfg = preset("avatar-mini")
    ad = L.init_adapter(cfg, [0], SPEC, seed=0)
    L.validate_adapter(cfg, ad)
    assert all(not b.any() for _, b in ad.tensors.values())
    assert all(a.dtype == torch.bfloat16 for a, _ in ad.tensors.values())


def test_validate_fails_closed():
    cfg = preset("avatar-mini")
    ad = L.init_adapter(cfg, [0], SPEC, seed=0)
    key = next(iter(ad.tensors))
    a, b = ad.tensors.pop(key)
    with pytest.raises(L.AdapterError, match="missing target"):
        L.validate_adapter(cfg, ad)
    ad.tensors[key] = (a[:, :-1].contiguous(), b)
    with pytest.raises(L.AdapterError, match="shape"):
        L.validate_adapter(cfg, ad)
    ad.tensors[key] = (a.float(), b)
    with pytest.raises(L.AdapterError, match="dtype"):
        L.validate_adapter(cfg, ad)
    bad = a.detach().clone()
    bad[0, 0] = float("inf")
    ad.tensors[key] = (bad, b)
    with pytest.raises(L.AdapterError, match="non-finite"):
        L.validate_adapter(cfg, ad)
    ad.tensors[key] = (a, b)
    ad.tensors["vidu_blocks.0.nope.weight"] = (a, b)
    with pytest.raises(L.AdapterError, match="unknown target"):
        L.validate_adapter(cfg, ad)


def test_spec_rejects_bad_values():
    for kwargs in (
        {"rank": 0, "alpha": 1.0},
        {"rank": 2, "alpha": float("nan")},
        {"rank": 2, "alpha": -1.0},
    ):
        with pytest.raises(L.AdapterError):
            L.LoRASpec(**kwargs)
    assert L.LoRASpec(rank=8, alpha=16.0).scale == 2.0


def test_sync_is_in_place_and_refuses_spec_change():
    cfg = preset("avatar-mini")
    ad = L.init_adapter(cfg, [0], SPEC, seed=0, b_zero=False)
    roll = L.RolloutAdapter(ad)
    ptrs = roll.pointers()
    rec = roll.sync(ad)
    assert rec.pointers_unchanged and roll.pointers() == ptrs and roll.version == 0
    key = next(iter(ad.tensors))
    assert torch.equal(roll.buffers[key][0], ad.tensors[key][0].detach())
    d1 = rec.digest
    ad2 = L.init_adapter(cfg, [0], SPEC, seed=9, b_zero=False)
    ad2.version = 5
    rec2 = roll.sync(ad2)
    assert rec2.digest != d1 and roll.version == 5 and roll.pointers() == ptrs
    assert roll.sync(ad2).digest == rec2.digest  # idempotent
    with pytest.raises(L.AdapterError):
        roll.sync(L.init_adapter(cfg, [0], L.LoRASpec(rank=2, alpha=8.0), seed=1))
    with pytest.raises(L.AdapterError):
        roll.sync(L.init_adapter(cfg, [0, 1], SPEC, seed=1))
    # a bad last target is refused before any earlier buffer is written
    bad = L.init_adapter(cfg, [0], SPEC, seed=3, b_zero=False)
    last = list(bad.tensors)[-1]
    bad.tensors[last] = (bad.tensors[last][0], bad.tensors[last][1][:1])
    with pytest.raises(L.AdapterError):
        roll.sync(bad)
    assert roll.digest() == rec2.digest and roll.version == 5


def test_merged_weight_differs_from_unmerged_in_bf16():
    g = torch.Generator().manual_seed(0)
    w = (torch.randn(64, 32, generator=g) * 0.1).to(torch.bfloat16)
    a = (torch.randn(4, 32, generator=g) * 0.1).to(torch.bfloat16)
    b = (torch.randn(64, 4, generator=g) * 0.1).to(torch.bfloat16)
    wm = L.merged_weight(w, a, b, 2.0)
    assert wm.dtype == torch.bfloat16 and wm.shape == w.shape
    exact = w.float() + 2.0 * (b.float() @ a.float())
    assert not torch.equal(
        wm.float(), exact
    )  # the merge re-rounds to bf16: that is the cost measured


@pytest.mark.parametrize("variant", ["editing-mini", "editing-pro"])
def test_editing_backbones_have_no_audio_targets(variant):
    cfg = preset(variant)
    names = {k.split(".", 2)[2] for k in L.lora_targets(cfg)}
    assert "self_attention.x_qkv.weight" in names and "self_attention.c_qkv.weight" in names
    assert not [n for n in names if n.startswith(("self_attention.a_", "a_mlp."))]


@pytest.mark.parametrize("layer", [-1, 999])
def test_a_layer_outside_the_backbone_is_refused(layer):
    with pytest.raises(L.AdapterError, match="outside"):
        L.lora_targets(preset("avatar-mini"), [0, layer])


def test_an_adapter_without_targets_is_refused():
    with pytest.raises(L.AdapterError, match="no target"):
        L.validate_adapter(preset("avatar-mini"), L.Adapter(SPEC, {}))


@pytest.mark.parametrize("gemm", ["torch", "fast"])
def test_an_unknown_gemm_is_refused(gemm):
    x, w = torch.zeros(2, 8, dtype=torch.bfloat16), torch.zeros(4, 8, dtype=torch.bfloat16)
    a, b = w.new_zeros(2, 8), w.new_zeros(4, 2)
    with pytest.raises(L.AdapterError, match="gemm must be one of"):
        L.lora_linear(x, w, a, b, 1.0, gemm)
    with pytest.raises(L.AdapterError, match="gemm must be one of"):
        L.base_linear(x, w, gemm)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("gemm", ["tma", "tc", "ieee"])
def test_base_linear_is_the_zero_b_adapter_on_every_gemm(gemm):
    if gemm == "tma" and torch.cuda.get_device_capability() < (9, 0):
        pytest.skip("tma needs SM90")
    x, w, a = (
        torch.randn(s, device="cuda").to(torch.bfloat16) for s in ((5, 256), (64, 256), (4, 256))
    )
    base = L.base_linear(x, w, gemm)
    assert base.dtype == torch.bfloat16
    assert torch.equal(base, L.lora_linear(x, w, a, w.new_zeros(64, 4), 2.0, gemm))
