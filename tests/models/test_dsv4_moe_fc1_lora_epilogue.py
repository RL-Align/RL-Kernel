# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""DSv4 PERF-07: LoRA-aware FC1 epilogue (SM90).

- ``sm90_moe_fc1_swiglu_quant_lora_forward`` matches ``moe_swiglu_quant(fc1_z(...), ...)``
  bit-for-bit on every valid row for ``h_codes``, ``h_scales``, and ``h_bf16``, in both
  inline (``persist_w8=0``) and pre-expanded (``persist_w8=1``) modes.
- Covers ``z_add=None`` (fc2-only LoRA), ``z_token=None`` (EP row-aligned), token gather
  (EP1), zero-B and nonzero adapters, skewed/empty experts, and padded static-EP buffers.
- Full ``Dsv4MoE`` forward with ``RL_KERNEL_DSV4_MOE_FC1_LORA_EPILOGUE=1`` matches baseline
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
    need = (
        "moe_swiglu_quant",
        "sm90_moe_fc1_forward",
        "sm90_moe_fc1_swiglu_quant_forward",
        "sm90_moe_fc1_swiglu_quant_lora_forward",
    )
    return all(hasattr(ext, n) for n in need) and deepgemm_available()


_requires_sm90 = pytest.mark.skipif(
    not _ready(), reason="SM90, DeepGEMM, and a KERNEL_ALIGN_MOE_SM90=1 build"
)

E, H, F, FS, SCALE, RANK = 256, 1024, 256, 256, 1.5, 16


def _make_moe(lora=None, seed=0, persist_w8=False):
    from rl_engine.models.deepseek_v4.moe import Dsv4MoE
    from rl_engine.models.deepseek_v4.router import Dsv4Router
    from rl_engine.moe.backends.sm90_fused_mlp import Sm90FusedMoeMlp

    g = torch.Generator(device="cuda").manual_seed(seed)
    gate = (torch.randn(E, H, generator=g, device="cuda") / H**0.5).bfloat16()
    bias = torch.randn(E, generator=g, device="cuda") * 0.05
    w1 = torch.randn(E, 2 * F, H, generator=g, device="cuda") / H**0.5
    w2 = torch.randn(E, H, F, generator=g, device="cuda") / F**0.5
    s1 = (torch.randn(2 * FS, H, generator=g, device="cuda") / H**0.5).bfloat16()
    s2 = (torch.randn(H, FS, generator=g, device="cuda") / FS**0.5).bfloat16()
    m = Dsv4MoE(
        router=Dsv4Router(gate, bias=bias, routed_scaling_factor=SCALE),
        w1=mx_quantize(w1, "e2m1"),
        w2=mx_quantize(w2, "e2m1"),
        shared_fc1=s1,
        shared_fc2=s2,
        lora=lora,
    )
    m._routed = Sm90FusedMoeMlp(persist_w8=persist_w8)
    return m


def _make_lora(*, fc1=True, fc2=True, zero_b=False, seed=1):
    from rl_engine.models.deepseek_v4.lora import LoraAdapter, MoeLora

    return MoeLora(
        fc1=LoraAdapter.init(H, 2 * F, RANK, 32, seed=seed, zero_b=zero_b) if fc1 else None,
        fc2=LoraAdapter.init(F, H, RANK, 32, seed=seed + 1, zero_b=zero_b) if fc2 else None,
        shared_fc1=LoraAdapter.init(H, 2 * FS, RANK, 32, seed=seed + 2, zero_b=zero_b),
        shared_fc2=LoraAdapter.init(FS, H, RANK, 32, seed=seed + 3, zero_b=zero_b),
    )


def _same_bf16(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))


@_requires_sm90
@pytest.mark.parametrize("persist_w8", [False, True])
@pytest.mark.parametrize("mode", ["token_gather", "row_aligned", "no_z_add"])
@pytest.mark.parametrize("t", [1, 17, 64, 129])
def test_fc1_lora_epilogue_bitexact(persist_w8: bool, mode: str, t: int):
    from rl_engine.kernels.ops.cuda.moe import build_plan_cuda, mxfp8_act_quant_fwd_cuda
    from rl_engine.kernels.ops.cuda.router import route_topk_cuda
    from rl_engine.models.deepseek_v4.lora import lora_delta
    from rl_engine.models.deepseek_v4.moe import _Rows
    from rl_engine.models.deepseek_v4.router import gate_logits

    lora = _make_lora(fc1=True, fc2=True, zero_b=False)
    moe = _make_moe(lora=lora, persist_w8=persist_w8)
    g = torch.Generator(device="cuda").manual_seed(100 + t)
    x = torch.randn(t, H, generator=g, device="cuda").bfloat16()
    w, ids = route_topk_cuda(gate_logits(x, moe.router.gate_weight), moe.router.bias, SCALE)
    plan = build_plan_cuda(ids, E)
    q = mxfp8_act_quant_fwd_cuda(x)
    rows = _Rows(
        q.codes.index_select(0, plan.token),
        q.scales.index_select(0, plan.token),
        w.reshape(-1).float().index_select(0, plan.perm),
        plan.expert_offsets,
    )
    batch, x_q = moe._expert_batch(rows, H)

    if mode == "token_gather":
        z_add = lora_delta(x, lora.fc1)
        z_token = plan.token
    elif mode == "row_aligned":
        z_add = lora_delta(x, lora.fc1).index_select(0, plan.token).contiguous()
        z_token = None
    else:
        z_add = None
        z_token = None

    z_ref = moe._routed.fc1_z(batch, x_q)
    ref_tok = (
        torch.arange(z_add.shape[0], device="cuda")
        if (z_add is not None and z_token is None)
        else z_token
    )
    hq_ref, h_ref = moe._routed.swiglu_quant(z_ref, rows.p_s, z_add, ref_tok)
    hq_new, h_new = moe._routed.fc1_swiglu_quant_lora(batch, x_q, z_add, z_token)

    assert torch.equal(hq_new.codes, hq_ref.codes)
    assert torch.equal(hq_new.scales, hq_ref.scales)
    assert _same_bf16(h_new, h_ref)

    if mode == "no_z_add":
        hq_base = moe._routed.fc1_swiglu_quant(batch, x_q)
        assert torch.equal(hq_new.codes, hq_base.codes)
        assert torch.equal(hq_new.scales, hq_base.scales)


@_requires_sm90
@pytest.mark.parametrize("persist_w8", [False, True])
def test_fc1_lora_epilogue_padded_and_empty(persist_w8: bool):
    from rl_engine.kernels.ops.cuda.moe import mxfp8_act_quant_fwd_cuda
    from rl_engine.models.deepseek_v4.moe import _Rows

    moe = _make_moe(lora=_make_lora(), persist_w8=persist_w8)
    g = torch.Generator(device="cuda").manual_seed(777)

    # All padded (0 valid rows, Q=48)
    q_total, valid = 48, 0
    x = torch.randn(q_total, H, generator=g, device="cuda").bfloat16()
    xq = mxfp8_act_quant_fwd_cuda(x)
    offsets = torch.zeros(E + 1, dtype=torch.int32, device="cuda")
    p_s = torch.rand(q_total, generator=g, device="cuda")
    z_add = torch.randn(q_total, 2 * F, generator=g, device="cuda")
    rows = _Rows(xq.codes, xq.scales, p_s, offsets)
    batch, x_q = moe._expert_batch(rows, H)
    hq_new, h_new = moe._routed.fc1_swiglu_quant_lora(batch, x_q, z_add, None)
    assert hq_new.codes.shape == (q_total, F)
    assert h_new.shape == (q_total, F)

    # Partial valid rows with skewed experts (19 valid rows, Q=192)
    q_total, valid = 192, 19
    counts = torch.zeros(E, dtype=torch.int32, device="cuda")
    counts[0] = 7
    counts[15] = 1
    counts[31] = 11
    offsets = torch.zeros(E + 1, dtype=torch.int32, device="cuda")
    offsets[1:] = counts.cumsum(0)
    x = torch.randn(q_total, H, generator=g, device="cuda").bfloat16()
    xq = mxfp8_act_quant_fwd_cuda(x)
    p_s = torch.rand(q_total, generator=g, device="cuda")
    z_add = torch.randn(q_total, 2 * F, generator=g, device="cuda")
    rows = _Rows(xq.codes, xq.scales, p_s, offsets)
    batch, x_q = moe._expert_batch(rows, H)
    ref_tok = torch.arange(q_total, device="cuda")
    hq_ref, h_ref = moe._routed.swiglu_quant(moe._routed.fc1_z(batch, x_q), p_s, z_add, ref_tok)
    hq_new, h_new = moe._routed.fc1_swiglu_quant_lora(batch, x_q, z_add, None)
    assert torch.equal(hq_new.codes[:valid], hq_ref.codes[:valid])
    assert torch.equal(hq_new.scales[:valid], hq_ref.scales[:valid])
    assert _same_bf16(h_new[:valid], h_ref[:valid])


@_requires_sm90
@pytest.mark.parametrize(
    "fc1,fc2,zero_b",
    [(True, True, False), (True, False, False), (False, True, False), (True, True, True)],
)
def test_moe_forward_bitexact_and_batch_invariant(
    monkeypatch: pytest.MonkeyPatch, fc1: bool, fc2: bool, zero_b: bool
):
    moe = _make_moe(lora=_make_lora(fc1=fc1, fc2=fc2, zero_b=zero_b), persist_w8=False)
    g = torch.Generator(device="cuda").manual_seed(42)
    x = torch.randn(37, H, generator=g, device="cuda").bfloat16()
    res = torch.randn(37, H, generator=g, device="cuda").bfloat16()

    monkeypatch.setenv("RL_KERNEL_DSV4_MOE_FC1_LORA_EPILOGUE", "0")
    y_ref = moe.forward(x, res)

    monkeypatch.setenv("RL_KERNEL_DSV4_MOE_FC1_LORA_EPILOGUE", "1")
    y_new = moe.forward(x, res)
    assert _same_bf16(y_new, y_ref)

    # Batch invariance: row t matches single-token forward
    for idx in (0, 17, 36):
        y_single = moe.forward(x[idx : idx + 1], res[idx : idx + 1])
        assert _same_bf16(y_new[idx : idx + 1], y_single)


def test_stale_extension_skips_fused_fc1_lora_epilogue(monkeypatch: pytest.MonkeyPatch):
    from types import SimpleNamespace

    from rl_engine.models.deepseek_v4.moe import Dsv4MoE
    from rl_engine.moe.backends.sm90_fused_mlp import Sm90FusedMoeMlp

    monkeypatch.setenv("RL_KERNEL_DSV4_MOE_FC1_LORA_EPILOGUE", "1")

    stale = object.__new__(Sm90FusedMoeMlp)
    stale._ext = SimpleNamespace()
    fresh = object.__new__(Sm90FusedMoeMlp)
    fresh._ext = SimpleNamespace(sm90_moe_fc1_swiglu_quant_lora_forward=object())

    moe_stale = object.__new__(Dsv4MoE)
    moe_stale._routed = stale
    moe_fresh = object.__new__(Dsv4MoE)
    moe_fresh._routed = fresh

    assert not stale.has_fused_fc1_lora()
    assert not moe_stale._use_fused_fc1_lora()
    assert fresh.has_fused_fc1_lora()
    assert moe_fresh._use_fused_fc1_lora()
