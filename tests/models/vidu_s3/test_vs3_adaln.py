# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Row 15: AdaLN step tables (released CPU bf16 contract) and their deterministic backward."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from rl_engine.models.vidu_s3.config import NUMERICS, preset
from rl_engine.reference.vidu_s3 import ops
from rl_engine.reference.vidu_s3.block import modulation_tables

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
BF = torch.bfloat16
H = 256


def _adaln():
    from rl_engine.backends.cuda.vidu_s3 import adaln

    return adaln


def _proj(seed=0, hidden=H):
    g = torch.Generator(device="cpu").manual_seed(seed)
    w = (0.02 * torch.randn(4 * hidden, hidden, generator=g)).to(BF)
    b = (0.02 * torch.randn(4 * hidden, generator=g)).to(BF)
    e = torch.randn(4, hidden, generator=g).to(BF)
    return e, w, b


def test_bf16_time_scale_rounds_like_the_release():
    adaln = _adaln()
    assert adaln.bf16_time_scale(0.953125) == 952.0
    assert adaln.bf16_time_scale(0.75) == 752.0
    assert adaln.bf16_time_scale(1.0) == 1000.0
    assert adaln.bf16_time_scale(0.0) == 0.0
    for t in NUMERICS["avatar-mini"].timesteps:
        time = torch.tensor([t], dtype=BF)
        assert adaln.bf16_time_scale(t) == float((time * 1000).float())


def test_timestep_embedding_uses_rounded_time():
    """The golden embedding feeds 952, not 953.125, into the sinusoid (row 25 contract)."""
    g = torch.Generator(device="cpu").manual_seed(3)
    w1 = (0.05 * torch.randn(H, 256, generator=g)).to(BF)
    b1 = torch.zeros(H, dtype=BF)
    w2 = (0.02 * torch.randn(H, H, generator=g)).to(BF)
    b2 = torch.zeros(H, dtype=BF)
    t = torch.tensor([0.953125], dtype=BF)
    got = ops.timestep_embedding(t, w1, b1, w2, b2, fp32_silu=False)
    index = torch.arange(128, dtype=torch.float32)
    frequency = torch.exp(-torch.log(torch.tensor(10000.0)) * index / 128)
    for stamp, expect_equal in ((952.0, True), (953.125, False)):
        phase = torch.tensor([stamp])[:, None] * frequency
        feats = torch.cat((phase.cos(), phase.sin()), -1).to(BF)
        manual = F.linear(F.silu(F.linear(feats, w1, b1)), w2, b2)
        assert torch.equal(got, manual) == expect_equal


@pytest.mark.parametrize("fp32_silu", [False, True])
def test_step_table_is_the_released_cpu_table(fp32_silu):
    adaln = _adaln()
    e, w, b = _proj()
    table = adaln.step_table(e, w, b, fp32_silu=fp32_silu)
    golden = ops.adaln_table(tuple(e[i : i + 1] for i in range(4)), w, b, fp32_silu=fp32_silu)
    assert table.dtype == BF and torch.equal(table, golden)
    assert torch.equal(
        adaln.step_table(e, w, b, fp32_silu=fp32_silu, dtype=torch.float32), golden.float()
    )
    # Each row is its own GEMM: a step's row does not depend on the other steps.
    for s in range(4):
        one = adaln.step_table(e[s : s + 1], w, b, fp32_silu=fp32_silu)
        assert torch.equal(one[0], table[s])


def test_released_rows_chunk_order_and_no_shift():
    adaln = _adaln()
    e, w, b = _proj(1)
    rows = adaln.released_rows(e[:1], w, b, fp32_silu=False)
    pre = F.linear(F.silu(e[:1]), w, b)
    s, g, ms, mg = pre.chunk(4, dim=-1)
    assert torch.equal(rows[0], (1 + s)[0])
    assert torch.equal(rows[1], g.tanh()[0])
    assert torch.equal(rows[2], (1 + ms)[0])
    assert torch.equal(rows[3], mg.tanh()[0])


def test_cpu_table_thread_count():
    """The CPU bf16 GEMV the release uses; record whether thread count changes bits."""
    adaln = _adaln()
    e, w, b = _proj(2, hidden=1024)
    before = torch.get_num_threads()
    try:
        tables = []
        for n in (1, 4):
            torch.set_num_threads(n)
            tables.append(adaln.step_table(e, w, b, fp32_silu=True))
    finally:
        torch.set_num_threads(before)
    assert torch.equal(tables[0], tables[1])


def test_block_tables_layout():
    adaln = _adaln()
    g = torch.Generator(device="cpu").manual_seed(4)
    wts = {}
    for stream in ("x", "c", "a"):
        wts[f"{stream}_adamod.modulate_proj.weight"] = (
            0.02 * torch.randn(4 * H, H, generator=g)
        ).to(BF)
        wts[f"{stream}_adamod.modulate_proj.bias"] = (0.02 * torch.randn(4 * H, generator=g)).to(BF)
    emb = torch.randn(5, H, generator=g).to(BF)
    bt = adaln.block_tables(emb, wts, fp32_silu=True, avatar=True)
    assert bt.table.shape == (7, 4, H)
    assert (bt.steps, bt.caption_row, bt.audio_row, bt.reference_row) == (5, 5, 6, 0)
    ref = modulation_tables(
        preset("avatar-mini"), wts, tuple(emb[i : i + 1] for i in range(5)), last=False
    )
    assert torch.equal(bt.table[:5], ref["x"])
    assert torch.equal(bt.table[5], ref["c"])
    assert torch.equal(bt.table[6], ref["a"])


@cuda
@pytest.mark.parametrize("fp32_silu", [False, True])
def test_backward_vs_fp64_and_deterministic(fp32_silu):
    adaln = _adaln()
    e, w, b = _proj(5)
    e, w, b = e.cuda(), w.cuda(), b.cuda()
    g = torch.Generator(device="cpu").manual_seed(6)
    cot = torch.randn(4, 4, H, generator=g).cuda()

    def run():
        leaves = [t.detach().clone().requires_grad_(True) for t in (e, w, b)]
        out = adaln.step_table(*leaves, fp32_silu=fp32_silu, dtype=torch.float32)
        out.backward(cot)
        return [leaf.grad for leaf in leaves]

    ours = run()
    for a, c in zip(ours, run()):
        assert torch.equal(a, c)
    leaves = [t.detach().double().requires_grad_(True) for t in (e, w, b)]
    s, gg, ms, mg = F.linear(F.silu(leaves[0]), leaves[1], leaves[2]).chunk(4, -1)
    ref = torch.stack((1 + s, gg.tanh(), 1 + ms, mg.tanh()), dim=1)
    ref.backward(cot.double())
    for name, o, leaf in zip(("temb", "weight", "bias"), ours, leaves):
        exact = leaf.grad
        rel = ((o.double() - exact).norm() / exact.norm()).item()
        # bf16 forward values (tanh of a bf16 GEMV) and a bf16 output grad bound the error.
        assert rel < 2e-2, (name, rel)


@cuda
@pytest.mark.parametrize("device,dtype", [("cpu", BF), ("cpu", torch.float32), ("cuda", BF)])
def test_bias_gradient_keeps_the_bias_device_and_dtype(device, dtype):
    e, w, b = _proj(7)
    cot = torch.randn(4, 4, H, generator=torch.Generator().manual_seed(8)).cuda()

    def run(bias):
        out = _adaln().step_table(
            e.cuda(), w.cuda().requires_grad_(True), bias, fp32_silu=True, dtype=torch.float32
        )
        out.backward(cot)
        return bias.grad

    got = run(b.clone().to(device, dtype).requires_grad_(True))
    assert (got.device.type, got.dtype) == (device, dtype)
    assert torch.equal(got.to("cuda", BF), run(b.cuda().requires_grad_(True)))


def test_cpu_weights_train_but_a_temb_gradient_is_refused():
    temb, w, b = _proj()
    w, b = w.requires_grad_(True), b.requires_grad_(True)
    _adaln().step_table(temb, w, b, fp32_silu=True).sum().backward()
    assert w.grad is not None and b.grad is not None
    table = _adaln().step_table(temb.requires_grad_(True), w, b, fp32_silu=True)
    with pytest.raises(RuntimeError, match="weight must be on CUDA"):
        table.sum().backward()
