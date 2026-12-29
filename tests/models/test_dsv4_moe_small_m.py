# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""DSv4 PERF-08: Small-M persistent inline SM90 MoE GEMM (BN=64, 2 CTAs/SM).

- Verifies strict bitwise equivalence (``torch.equal``) across ``FC1_Z``, ``FC1_HQ``,
  and ``FC3_Y`` for ``small_m=True`` vs the baseline ``BN=128`` inline kernel across
  decode, tail, boundary, empty, skewed, padded static-EP, and prefill shapes.
- Verifies full ``Dsv4MoE`` forward (with and without LoRA) and batch invariance with
  ``RL_KERNEL_DSV4_MOE_SMALL_M=1``.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.moe.mx_format import mx_quantize


def _ready() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    if torch.cuda.get_device_capability()[0] != 9:
        return False
    try:
        import rl_engine._C as ext
        from rl_engine.kernels.ops.cuda.matmul.deepgemm import deepgemm_available
    except ImportError:
        return False
    need = ("sm90_moe_fc1_forward", "sm90_moe_fc1_swiglu_quant_forward", "sm90_moe_fc3_forward")
    return all(hasattr(ext, n) for n in need) and deepgemm_available()


_requires_sm90 = pytest.mark.skipif(
    not _ready(), reason="SM90, DeepGEMM, and a KERNEL_ALIGN_MOE_SM90=1 build"
)

E_LOCAL, H, F = 32, 1024, 256


def _same_bf16(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))


@_requires_sm90
@pytest.mark.parametrize(
    "q,valid,skew",
    [
        (0, 0, False),
        (48, 0, False),
        (48, 1, False),
        (48, 6, False),
        (48, 17, True),
        (64, 63, False),
        (64, 64, False),
        (129, 65, True),
        (384, 48, False),
        (384, 384, False),
        (1024, 512, True),
    ],
)
def test_small_m_kernels_bitexact(q: int, valid: int, skew: bool):
    from rl_engine.kernels.ops.cuda.moe import mxfp8_act_quant_fwd_cuda
    from rl_engine.moe.backends.sm90_fused_mlp import Sm90FusedMoeMlp
    from rl_engine.moe.contract import ExpertBatch

    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(3000 + q * 31 + valid + int(skew))
    w1 = mx_quantize(torch.randn(E_LOCAL, 2 * F, H, generator=g, device=dev) / H**0.5, "e2m1")
    w2 = mx_quantize(torch.randn(E_LOCAL, H, F, generator=g, device=dev) / F**0.5, "e2m1")
    counts = torch.zeros(E_LOCAL, dtype=torch.int32, device=dev)
    if valid > 0:
        if skew:
            counts[0] = valid // 2
            counts[E_LOCAL - 1] = valid - valid // 2
        else:
            for r in range(valid):
                counts[r % E_LOCAL] += 1
    offsets = torch.zeros(E_LOCAL + 1, dtype=torch.int32, device=dev)
    offsets[1:] = counts.cumsum(0)

    x = torch.randn(q, H, generator=g, device=dev).bfloat16()
    xq = (
        mxfp8_act_quant_fwd_cuda(x)
        if q > 0
        else type(w1)(
            torch.empty(0, H, dtype=torch.uint8, device=dev),
            torch.empty(0, H // 32, dtype=torch.uint8, device=dev),
            "e4m3",
            (0, H),
        )
    )
    p_s = torch.rand(q, generator=g, device=dev) if q > 0 else torch.empty(0, device=dev)
    shape_only = torch.zeros(1, 1, dtype=torch.bfloat16, device=dev)
    batch = ExpertBatch(
        x=shape_only.expand(q, H),
        expert_offsets=offsets,
        p_s=p_s,
        w1=w1,
        w2=w2,
        lora=None,
        output_slot=torch.zeros(1, dtype=torch.int32, device=dev).expand(q),
        numeric_profile="p5-sm90-fused-mlp-v1",
    )

    ref = Sm90FusedMoeMlp(persist_w8=False, small_m=False)
    sm = Sm90FusedMoeMlp(persist_w8=False, small_m=True)

    z0 = ref.fc1_z(batch, xq)
    z1 = sm.fc1_z(batch, xq)
    hq0 = ref.fc1_swiglu_quant(batch, xq)
    hq1 = sm.fc1_swiglu_quant(batch, xq)
    y0 = ref.fc3(batch, hq0)
    y1 = sm.fc3(batch, hq1)

    if valid > 0:
        assert torch.equal(z1[:valid], z0[:valid])
        assert torch.equal(hq1.codes[:valid], hq0.codes[:valid])
        assert torch.equal(hq1.scales[:valid], hq0.scales[:valid])
        assert _same_bf16(y1[:valid], y0[:valid])
    else:
        assert z1.shape == (q, 2 * F) and y1.shape == (q, H)


@_requires_sm90
@pytest.mark.parametrize("use_lora", [False, True])
def test_moe_forward_small_m_bitexact_and_batch_invariant(
    monkeypatch: pytest.MonkeyPatch, use_lora: bool
):
    from rl_engine.models.deepseek_v4.lora import LoraAdapter, MoeLora
    from rl_engine.models.deepseek_v4.moe import Dsv4MoE
    from rl_engine.models.deepseek_v4.router import Dsv4Router

    E, FS, SCALE, RANK = 256, 256, 1.5, 16
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(7)
    gate = (torch.randn(E, H, generator=g, device=dev) / H**0.5).bfloat16()
    bias = torch.randn(E, generator=g, device=dev) * 0.05
    w1 = mx_quantize(torch.randn(E, 2 * F, H, generator=g, device=dev) / H**0.5, "e2m1")
    w2 = mx_quantize(torch.randn(E, H, F, generator=g, device=dev) / F**0.5, "e2m1")
    s1 = (torch.randn(2 * FS, H, generator=g, device=dev) / H**0.5).bfloat16()
    s2 = (torch.randn(H, FS, generator=g, device=dev) / FS**0.5).bfloat16()
    lora = (
        MoeLora(
            fc1=LoraAdapter.init(H, 2 * F, RANK, 32, seed=1, zero_b=False),
            fc2=LoraAdapter.init(F, H, RANK, 32, seed=2, zero_b=False),
        )
        if use_lora
        else None
    )
    x = torch.randn(37, H, generator=g, device=dev).bfloat16()
    res = torch.randn(37, H, generator=g, device=dev).bfloat16()

    monkeypatch.setenv("RL_KERNEL_DSV4_PERSIST_W8", "0")
    monkeypatch.setenv("RL_KERNEL_DSV4_MOE_SMALL_M", "0")
    y_ref = Dsv4MoE(
        Dsv4Router(gate, bias=bias, routed_scaling_factor=SCALE), w1, w2, s1, s2, lora=lora
    ).forward(x, res)

    monkeypatch.setenv("RL_KERNEL_DSV4_MOE_SMALL_M", "1")
    moe_sm = Dsv4MoE(
        Dsv4Router(gate, bias=bias, routed_scaling_factor=SCALE), w1, w2, s1, s2, lora=lora
    )
    y_sm = moe_sm.forward(x, res)
    assert _same_bf16(y_sm, y_ref)

    for idx in (0, 17, 36):
        assert _same_bf16(y_sm[idx : idx + 1], moe_sm.forward(x[idx : idx + 1], res[idx : idx + 1]))


def test_provenance_reports_small_m_geometry():
    from rl_engine.moe.backends.sm90_fused_mlp import Sm90FusedMoeMlp

    for flag in (False, True):
        backend = object.__new__(Sm90FusedMoeMlp)
        backend._small_m = flag
        prov = backend.provenance()
        assert prov["small_m"] is flag
        assert prov["tiles"]["inline"] == {"BM": 64, "BN": 128, "BK": 128, "stages": 4}
        assert prov["tiles"]["inline_small_m"] == {"BM": 64, "BN": 64, "BK": 128, "stages": 3}
