# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""DSv4 PERF-06: Device-guarded valid-row execution for routed experts.

- ``moe_swiglu_quant(..., valid_rows=offsets[-1:])`` matches the unguarded kernel
  bit-for-bit on valid rows across empty, skewed, and heavily padded static-EP buffers.
- ``moe_lora_scale_add_bf16(y, delta, scale, valid_rows)`` matches
  ``(delta * scale + y.float()).to(torch.bfloat16)`` bit-for-bit (both vec4 and scalar paths).
- Full ``Dsv4MoE`` forward with ``RL_KERNEL_DSV4_MOE_VALID_ROW=1`` matches baseline
  bytewise and preserves batch invariance.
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
    need = ("moe_swiglu_quant", "moe_lora_scale_add_bf16", "sm90_moe_fc1_forward")
    return all(hasattr(ext, n) for n in need) and deepgemm_available()


pytestmark = pytest.mark.skipif(
    not _ready(), reason="SM90, DeepGEMM, and a KERNEL_ALIGN_MOE_SM90=1 build"
)

E, H, F, FS, SCALE, RANK = 256, 1024, 256, 256, 1.5, 16


def _same_bf16(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))


@pytest.mark.parametrize("q,valid", [(48, 0), (48, 1), (48, 6), (384, 48), (384, 192), (384, 384)])
def test_swiglu_quant_valid_rows_bitexact(q: int, valid: int):
    import rl_engine._C as ext

    g = torch.Generator(device="cuda").manual_seed(1000 + q + valid)
    z = torch.randn(q, 2 * F, generator=g, device="cuda")
    p_s = torch.rand(q, generator=g, device="cuda")
    z_add = torch.randn(q, 2 * F, generator=g, device="cuda")
    tok = torch.randint(0, q, (q,), generator=g, device="cuda", dtype=torch.int64)
    v = torch.tensor([valid], dtype=torch.int32, device="cuda")

    c0, s0, h0 = ext.moe_swiglu_quant(z, p_s, z_add, tok)
    c1, s1, h1 = ext.moe_swiglu_quant(z, p_s, z_add, tok, v)
    if valid > 0:
        assert torch.equal(c1[:valid], c0[:valid])
        assert torch.equal(s1[:valid], s0[:valid])
        assert _same_bf16(h1[:valid], h0[:valid])
    else:
        assert c1.shape == (q, F)


@pytest.mark.parametrize("cols", [1024, 1026])
@pytest.mark.parametrize("q,valid", [(48, 0), (48, 7), (384, 48), (384, 384)])
def test_lora_scale_add_bf16_bitexact(cols: int, q: int, valid: int):
    import rl_engine._C as ext

    g = torch.Generator(device="cuda").manual_seed(2000 + cols + q + valid)
    y = torch.randn(q, cols, generator=g, device="cuda").bfloat16()
    delta = torch.randn(q, cols, generator=g, device="cuda")
    scale = 2.0
    v = torch.tensor([valid], dtype=torch.int32, device="cuda")

    ref = (delta * scale).add_(y).to(torch.bfloat16)
    out = ext.moe_lora_scale_add_bf16(y, delta, scale, v)
    if valid > 0:
        assert _same_bf16(out[:valid], ref[:valid])
    else:
        assert out.shape == (q, cols)


def test_moe_forward_valid_row_bitexact_and_batch_invariant(monkeypatch: pytest.MonkeyPatch):
    from rl_engine.models.deepseek_v4.lora import LoraAdapter, MoeLora
    from rl_engine.models.deepseek_v4.moe import Dsv4MoE
    from rl_engine.models.deepseek_v4.router import Dsv4Router
    from rl_engine.moe.backends.sm90_fused_mlp import Sm90FusedMoeMlp

    g = torch.Generator(device="cuda").manual_seed(0)
    gate = (torch.randn(E, H, generator=g, device="cuda") / H**0.5).bfloat16()
    bias = torch.randn(E, generator=g, device="cuda") * 0.05
    w1 = mx_quantize(torch.randn(E, 2 * F, H, generator=g, device="cuda") / H**0.5, "e2m1")
    w2 = mx_quantize(torch.randn(E, H, F, generator=g, device="cuda") / F**0.5, "e2m1")
    s1 = (torch.randn(2 * FS, H, generator=g, device="cuda") / H**0.5).bfloat16()
    s2 = (torch.randn(H, FS, generator=g, device="cuda") / FS**0.5).bfloat16()
    lora = MoeLora(
        fc1=LoraAdapter.init(H, 2 * F, RANK, 32, seed=1, zero_b=False),
        fc2=LoraAdapter.init(F, H, RANK, 32, seed=2, zero_b=False),
        shared_fc1=LoraAdapter.init(H, 2 * FS, RANK, 32, seed=3, zero_b=False),
        shared_fc2=LoraAdapter.init(FS, H, RANK, 32, seed=4, zero_b=False),
    )
    moe = Dsv4MoE(
        router=Dsv4Router(gate, bias=bias, routed_scaling_factor=SCALE),
        w1=w1,
        w2=w2,
        shared_fc1=s1,
        shared_fc2=s2,
        lora=lora,
    )
    moe._routed = Sm90FusedMoeMlp(persist_w8=False)

    x = torch.randn(37, H, generator=g, device="cuda").bfloat16()
    res = torch.randn(37, H, generator=g, device="cuda").bfloat16()

    monkeypatch.setenv("RL_KERNEL_DSV4_MOE_VALID_ROW", "0")
    y_ref = moe.forward(x, res)

    monkeypatch.setenv("RL_KERNEL_DSV4_MOE_VALID_ROW", "1")
    y_new = moe.forward(x, res)
    assert _same_bf16(y_new, y_ref)

    for idx in (0, 17, 36):
        assert _same_bf16(y_new[idx : idx + 1], moe.forward(x[idx : idx + 1], res[idx : idx + 1]))
