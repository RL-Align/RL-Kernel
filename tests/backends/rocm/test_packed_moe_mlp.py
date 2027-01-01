# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""ROCm routed experts on gfx950: accurate, and a row depends on itself and its expert only."""

from __future__ import annotations

import pytest
import torch

from rl_engine.kernels.ops.cuda.matmul.deepgemm import deepgemm_available
from rl_engine.models.deepseek_v4.moe import _routed_backend
from rl_engine.moe import oracle
from rl_engine.moe.contract import ExpertBatch
from rl_engine.moe.mx_format import MXTensor, mx_dequantize, mx_quantize

pytestmark = pytest.mark.skipif(
    torch.version.hip is None or not deepgemm_available(), reason="gfx950 required"
)

E, H, F, ROWS = 48, 1024, 256, 4096


@pytest.fixture(scope="module")
def pool():
    """Rows sorted by expert (uneven, none for expert 5), and the weights."""
    torch.manual_seed(0)

    def randn(*shape):
        return torch.randn(shape, device="cuda")

    expert = (torch.rand(ROWS, device="cuda") ** 2 * E).long().sort().values
    return {
        "w1": mx_quantize(randn(E, 2 * F, H) / H**0.5, "e2m1"),
        "w2": mx_quantize(randn(E, H, F) / F**0.5, "e2m1"),
        "expert": torch.where(expert == 5, 6, expert),
        "x_q": mx_quantize(randn(ROWS, H).bfloat16(), "e4m3"),
        "p_s": torch.rand(ROWS, device="cuda"),
        "dy": randn(ROWS, H).bfloat16(),
        "z_add": randn(ROWS, 2 * F) * 5,  # reaches the clamps at 10
        "dh_add": randn(ROWS, F) * 0.1,
    }


def _run(pool, idx, padding=0):
    """All results for the pool rows ``idx`` (ascending), computed with garbage rows after them."""
    rows = len(idx) + padding

    def take(t):  # 0xFF is NaN in E4M3 and in E8M0
        return torch.cat((t[idx], t.new_full((padding, *t.shape[1:]), 255)))

    x_q = MXTensor(take(pool["x_q"].codes), take(pool["x_q"].scales), "e4m3", (rows, H))
    experts = torch.arange(E + 1, device="cuda")
    backend = _routed_backend()
    batch = ExpertBatch(
        x=torch.empty(rows, H, dtype=torch.bfloat16, device="cuda"),
        expert_offsets=torch.searchsorted(pool["expert"][idx], experts).int(),
        p_s=take(pool["p_s"]), w1=pool["w1"], w2=pool["w2"], lora=None,
        output_slot=torch.arange(rows, device="cuda").int(),
        numeric_profile=backend.numeric_profile,
    )  # fmt: skip
    z = backend.fc1_z(batch, x_q)
    h_q, h = backend.swiglu_quant(z, batch.p_s)
    dx, dp_s, dz = backend.backward(
        batch, x_q, take(pool["dy"]), take(pool["z_add"]), take(pool["dh_add"]), return_dz=True
    )
    out = dict(z=z, codes=h_q.codes, scales=h_q.scales, h=h, y=backend.fc3(batch, h_q))
    out.update(forward=backend.forward(batch, x_q), dx=dx, dp_s=dp_s, dz=dz)
    return {name: t[: len(idx)] for name, t in out.items()}


def test_rows_do_not_depend_on_the_batch(pool):
    full = _run(pool, torch.arange(ROWS, device="cuda"))
    assert torch.equal(full["forward"], full["y"])
    torch.manual_seed(1)
    for rows, padding in ((1, 0), (1, 130), (7, 0), (64, 130), (383, 0), (1000, 130), (2048, 0)):
        idx = torch.randperm(ROWS, device="cuda")[:rows].sort().values
        for name, t in _run(pool, idx, padding).items():
            want = full[name][idx]
            assert torch.equal(t.view(torch.uint8), want.view(torch.uint8)), (name, rows, padding)


def _error(got, want):
    return float((got.double() - want).abs().max() / want.abs().max())


def test_close_to_fp64_reference(pool):
    idx = torch.arange(0, ROWS, 8, device="cuda")
    out = _run(pool, idx)
    w1, w2 = (mx_dequantize(pool[name]).double() for name in ("w1", "w2"))

    def product(rows, w):
        return torch.stack([row @ w[e] for row, e in zip(rows.double(), pool["expert"][idx])])

    x = mx_dequantize(pool["x_q"])[idx]
    h = mx_dequantize(MXTensor(out["codes"], out["scales"], "e4m3", (len(idx), F)))
    # The FP8 x FP4 instruction rounds its FP32 sum coarser than an FP32 FMA.
    assert _error(out["z"], product(x, w1.mT)) < 5e-5
    assert _error(out["y"], product(h, w2.mT)) < 2**-8
    # The backward, from the backend's own z and dz.
    z = out["z"] + pool["z_add"][idx]
    _, saved = oracle.clamp_swiglu_weighted_fwd(z[:, :F], z[:, F:], pool["p_s"][idx])
    dh = (product(pool["dy"][idx], w2) + pool["dh_add"][idx]).bfloat16()
    dgate, dup, dp_s = oracle.clamp_swiglu_weighted_bwd(dh, saved)
    assert _error(out["dz"], torch.cat((dgate, dup), 1).double()) < 2**-7
    assert _error(out["dp_s"], dp_s.double()) < 1e-3
    assert _error(out["dx"], product(out["dz"], w1)) < 1e-6
