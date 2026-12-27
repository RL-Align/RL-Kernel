# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The strict MoE seam keeps the checkpoint MXFP4 bytes at the Marlin repack.

The hook sits on ``marlin_utils_fp4.prepare_moe_mxfp4_layer_for_marlin``, where both of the
image's MXFP4 MoE paths end (K3's ``Mxfp4MoEMethod`` and the compressed-tensors scheme). The
fake repack here mimics both of its modes: new tensors, or the parameters' own storage
(in-place reload). The real path runs in ``test_k31_v4_sglang_image_api.py``.
"""

from __future__ import annotations

import sys
import types

import pytest
import torch
from torch import nn

from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict import full_seams

E, H, INTER = 2, 64, 32


def _fake_repack(layer: nn.Module, reuse_parameter_storage: bool = False) -> None:
    for name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
        p = getattr(layer, name)
        if reuse_parameter_storage:
            p.data.fill_(0xAB)  # the runtime layout written over the checkpoint bytes
        else:
            setattr(layer, name, nn.Parameter(torch.full_like(p.data, 0xAB), requires_grad=False))


@pytest.fixture
def hooked(monkeypatch):
    mod = types.ModuleType("sglang.srt.layers.quantization.marlin_utils_fp4")
    mod.prepare_moe_mxfp4_layer_for_marlin = _fake_repack
    pkg = types.ModuleType("sglang.srt.layers.quantization")
    pkg.marlin_utils_fp4 = mod
    for name in ("sglang", "sglang.srt", "sglang.srt.layers"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    if "sglang.srt.layers.quantization" not in sys.modules:
        monkeypatch.setitem(sys.modules, "sglang.srt.layers.quantization", pkg)
    else:
        monkeypatch.setattr(sys.modules["sglang.srt.layers.quantization"], "marlin_utils_fp4", mod)
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    monkeypatch.setattr(full_seams, "_on", lambda seam: seam == "moe")
    full_seams._install_mxfp4_raw_keep()
    return mod


def _layer(inter: int = INTER, bias: float = 0.0) -> nn.Module:
    g = torch.Generator().manual_seed(3)
    m = nn.Module()
    m.hidden_size, m.intermediate_size_per_partition = H, inter

    def u8(*shape):
        return nn.Parameter(torch.randint(0, 255, shape, generator=g, dtype=torch.uint8), False)

    m.w13_weight = u8(E, 2 * inter, H // 2)
    m.w13_weight_scale = u8(E, 2 * inter, H // 32)
    m.w2_weight = u8(E, H, inter // 2)
    m.w2_weight_scale = u8(E, H, inter // 32)
    m.w13_weight_bias = nn.Parameter(torch.full((E, 2 * inter), bias), False)
    return m


_NAMES = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")


def _checkpoint(m):
    return [getattr(m, n).data.clone() for n in _NAMES]


@pytest.mark.parametrize("reuse", [False, True])
def test_keeps_the_checkpoint_bytes_through_the_repack(hooked, reuse):
    m = _layer()
    want = _checkpoint(m)
    hooked.prepare_moe_mxfp4_layer_for_marlin(m, reuse_parameter_storage=reuse)
    assert (m.w13_weight.data == 0xAB).all()  # the repack ran
    raw = full_seams._raw_bytes(m)  # what the strict forward reads (fingerprint checked)
    assert all(torch.equal(r, w) for r, w in zip(raw, want))
    assert "_rlk_mxfp4_raw" not in m._parameters and "_rlk_mxfp4_raw" not in m._modules


def test_positional_reuse_flag_is_honoured(hooked):
    m = _layer()
    want = _checkpoint(m)
    hooked.prepare_moe_mxfp4_layer_for_marlin(m, True)
    assert torch.equal(full_seams._raw_bytes(m)[0], want[0])


def test_padded_buffers_are_refused(hooked):
    m = _layer()
    m.intermediate_size_per_partition = INTER - 8  # buffer padded past the true I
    with pytest.raises(RuntimeError, match="padded"):
        hooked.prepare_moe_mxfp4_layer_for_marlin(m)


def test_nonzero_bias_is_refused(hooked):
    with pytest.raises(RuntimeError, match="bias"):
        hooked.prepare_moe_mxfp4_layer_for_marlin(_layer(bias=1.0))


def test_off_keeps_nothing(hooked, monkeypatch):
    monkeypatch.setattr(full_seams, "_on", lambda seam: False)
    m = _layer()
    hooked.prepare_moe_mxfp4_layer_for_marlin(m)
    with pytest.raises(RuntimeError, match="no raw MXFP4 bytes"):
        full_seams._raw_bytes(m)
