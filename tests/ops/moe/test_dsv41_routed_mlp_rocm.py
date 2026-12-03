# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""DSv4.1 routed-expert MLP on Triton (ROCm): ``TritonRoutedMoeMlp`` forward and dX backward.

Forward: byte-equal to the branch's existing Triton lane (``fused_mlp.routed_mlp_forward``),
the fused fc1 epilogue byte-equal to the separate one, and equal to the FP32 oracle.
Backward: against FP32 autograd through the dequantized weights (STE on the MXFP8 input),
batch-invariant row by row, deterministic, LoRA hooks (``z_add`` / ``dh_add``) checked.
"""

import pytest
import torch
import torch.nn.functional as F

from rl_engine.backends.rocm.moe.dsv41_routed_mlp import PROFILE, TritonRoutedMoeMlp
from rl_engine.kernels.ops.triton.moe.fused_mlp import routed_mlp_forward
from rl_engine.moe import oracle
from rl_engine.moe.contract import ExpertBatch
from rl_engine.moe.mx_format import MXTensor, mx_dequantize, mx_quantize

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (ROCm or CUDA)")
DEV = "cuda"
LIMIT = 10.0


def _weights(n_experts: int, hidden: int, ffn: int, seed: int = 0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    w1 = torch.randn(n_experts, 2 * ffn, hidden, device=DEV, generator=g) * 0.08
    w2 = torch.randn(n_experts, hidden, ffn, device=DEV, generator=g) * 0.08
    return mx_quantize(w1, "e2m1"), mx_quantize(w2, "e2m1")


def _batch(counts, w1, w2, seed: int = 1, x=None, p_s=None):
    hidden = w1.shape[2]
    off = torch.zeros(len(counts) + 1, dtype=torch.int32, device=DEV)
    off[1:] = torch.tensor(counts, device=DEV).cumsum(0)
    m = int(off[-1])
    g = torch.Generator(device=DEV).manual_seed(seed)
    if x is None:
        x = torch.randn(m, hidden, device=DEV, generator=g).bfloat16()
    if p_s is None:
        p_s = torch.rand(m, device=DEV, generator=g)
    batch = ExpertBatch(
        x=x,
        expert_offsets=off,
        p_s=p_s,
        w1=w1,
        w2=w2,
        lora=None,
        output_slot=torch.zeros(m, dtype=torch.int32, device=DEV),
        numeric_profile=PROFILE,
    )
    return batch, mx_quantize(x, "e4m3")


def _rows(x_q: MXTensor, lo: int, hi: int) -> MXTensor:
    return MXTensor(
        codes=x_q.codes[lo:hi].contiguous(),
        scales=x_q.scales[lo:hi].contiguous(),
        elem_format=x_q.elem_format,
        shape=(hi - lo, x_q.shape[1]),
    )


def _single(batch: ExpertBatch, x_q: MXTensor, row: int):
    """Row ``row`` alone, under its own expert."""
    off = batch.expert_offsets.tolist()
    e = max(i for i in range(len(off) - 1) if off[i] <= row)
    new = torch.zeros(len(off), dtype=torch.int32, device=DEV)
    new[e + 1 :] = 1
    one = ExpertBatch(
        x=batch.x[row : row + 1],
        expert_offsets=new,
        p_s=batch.p_s[row : row + 1],
        w1=batch.w1,
        w2=batch.w2,
        lora=None,
        output_slot=torch.zeros(1, dtype=torch.int32, device=DEV),
        numeric_profile=PROFILE,
    )
    return one, _rows(x_q, row, row + 1)


def _autograd(batch: ExpertBatch, x_q: MXTensor, dy, z_add=None, dh_add=None):
    """FP32 reference: ``dx`` (STE on the quantized input) and ``dp_s``."""
    w1, w2 = mx_dequantize(batch.w1).float(), mx_dequantize(batch.w2).float()
    xd = mx_dequantize(x_q).float()
    xs = batch.x.float().requires_grad_()
    ps = batch.p_s.float().clone().requires_grad_()
    ffn = w2.shape[2]
    off = batch.expert_offsets.tolist()
    loss = 0.0
    for e in range(len(off) - 1):
        lo, hi = off[e], off[e + 1]
        if lo == hi:
            continue
        z = (xd[lo:hi] + (xs[lo:hi] - xs[lo:hi].detach())) @ w1[e].t()
        if z_add is not None:
            z = z + z_add[lo:hi].float()
        gate, up = z[:, :ffn].clamp(max=LIMIT), z[:, ffn:].clamp(-LIMIT, LIMIT)
        h = F.silu(gate) * up * ps[lo:hi, None]
        loss = loss + ((h @ w2[e].t()) * dy[lo:hi].float()).sum()
        if dh_add is not None:
            loss = loss + (h * dh_add[lo:hi].float()).sum()
    loss.backward()
    return xs.grad, ps.grad


def _rel(a, b) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


COUNTS = {
    "mixed": [0, 30, 0, 65, 1, 100, 4, 40],
    "one": [0, 0, 1, 0],
    "sixteen": [16, 0, 0, 0],
    "seventeen": [0, 17, 0, 0],
}


# --------------------------------------------------------------------------- forward
@pytest.mark.parametrize("shape", [(256, 128), (512, 256)])
@pytest.mark.parametrize("case", list(COUNTS))
def test_forward_matches_existing_lane_and_oracle(shape, case):
    hidden, ffn = shape
    counts = COUNTS[case]
    w1, w2 = _weights(len(counts), hidden, ffn)
    batch, x_q = _batch(counts, w1, w2)
    pr = TritonRoutedMoeMlp()
    y = pr.forward(batch, x_q)
    assert y.dtype == torch.bfloat16 and y.shape == (batch.x.shape[0], hidden)
    assert torch.equal(y, routed_mlp_forward(x_q, w1, w2, batch.expert_offsets, batch.p_s))
    z = pr.fc1_z(batch, x_q)
    h_q, _ = pr.swiglu_quant(z, batch.p_s)
    fused = pr.fc1_swiglu_quant(batch, x_q)
    assert torch.equal(h_q.codes, fused.codes) and torch.equal(h_q.scales, fused.scales)
    ref = ExpertBatch(
        x=batch.x,
        expert_offsets=batch.expert_offsets,
        p_s=batch.p_s,
        w1=w1,
        w2=w2,
        lora=None,
        output_slot=batch.output_slot,
    )
    y_ref, _ = oracle.routed_expert_forward(ref)
    assert _rel(y, y_ref.to(DEV)) < 1e-2


def test_forward_and_backward_empty_batch():
    w1, w2 = _weights(4, 256, 128)
    batch, x_q = _batch([0, 0, 0, 0], w1, w2)
    pr = TritonRoutedMoeMlp()
    assert pr.forward(batch, x_q).shape == (0, 256)
    dx, dps = pr.backward(batch, x_q, torch.zeros(0, 256, device=DEV))
    assert dx.shape == (0, 256) and dps.shape == (0,)


def test_forward_is_batch_invariant():
    counts = COUNTS["mixed"]
    w1, w2 = _weights(len(counts), 256, 128)
    batch, x_q = _batch(counts, w1, w2)
    pr = TritonRoutedMoeMlp()
    y = pr.forward(batch, x_q)
    for row in (0, 29, 30, 95, 96, 180, 239):
        one, xq1 = _single(batch, x_q, row)
        assert torch.equal(pr.forward(one, xq1), y[row : row + 1]), row


# --------------------------------------------------------------------------- backward
@pytest.mark.parametrize("case", ["mixed", "seventeen"])
def test_backward_matches_autograd(case):
    counts = COUNTS[case]
    w1, w2 = _weights(len(counts), 256, 128)
    batch, x_q = _batch(counts, w1, w2)
    dy = torch.randn(batch.x.shape[0], 256, device=DEV).bfloat16()
    dx, dps, dz = TritonRoutedMoeMlp().backward(batch, x_q, dy, return_dz=True)
    assert dx.dtype == torch.float32 and dps.dtype == torch.float32 and dz.dtype == torch.bfloat16
    rdx, rdps = _autograd(batch, x_q, dy)
    assert _rel(dx, rdx) < 1e-2
    assert _rel(dps, rdps) < 1e-2


def test_backward_is_batch_invariant_and_deterministic():
    counts = COUNTS["mixed"]
    w1, w2 = _weights(len(counts), 256, 128)
    batch, x_q = _batch(counts, w1, w2)
    dy = torch.randn(batch.x.shape[0], 256, device=DEV).bfloat16()
    pr = TritonRoutedMoeMlp()
    dx, dps = pr.backward(batch, x_q, dy)
    dx2, dps2 = pr.backward(batch, x_q, dy)
    assert torch.equal(dx, dx2) and torch.equal(dps, dps2)
    for row in (0, 30, 94, 96, 239):
        one, xq1 = _single(batch, x_q, row)
        d1, p1 = pr.backward(one, xq1, dy[row : row + 1])
        assert torch.equal(d1, dx[row : row + 1]) and torch.equal(p1, dps[row : row + 1]), row


def test_backward_lora_hooks():
    counts = COUNTS["mixed"]
    w1, w2 = _weights(len(counts), 256, 128)
    batch, x_q = _batch(counts, w1, w2)
    m = batch.x.shape[0]
    dy = torch.randn(m, 256, device=DEV).bfloat16()
    pr = TritonRoutedMoeMlp()
    base = pr.backward(batch, x_q, dy, return_dz=True)
    zeros = pr.backward(
        batch,
        x_q,
        dy,
        z_add=torch.zeros(m, 256, device=DEV),
        dh_add=torch.zeros(m, 128, device=DEV),
        return_dz=True,
    )
    for a, b in zip(base, zeros, strict=True):
        assert torch.equal(a, b)
    z_add = torch.randn(m, 256, device=DEV) * 0.5
    dh_add = torch.randn(m, 128, device=DEV) * 0.1
    dx, dps = pr.backward(batch, x_q, dy, z_add=z_add, dh_add=dh_add)
    rdx, rdps = _autograd(batch, x_q, dy, z_add=z_add, dh_add=dh_add)
    assert _rel(dx, rdx) < 1e-2 and _rel(dps, rdps) < 1e-2


def test_swiglu_quant_token_add_is_gathered_add():
    pr = TritonRoutedMoeMlp()
    m, t, ffn = 50, 9, 128
    z = torch.randn(m, 2 * ffn, device=DEV) * 4
    p_s = torch.rand(m, device=DEV)
    z_add = torch.randn(t, 2 * ffn, device=DEV)
    token = torch.randint(0, t, (m,), device=DEV)
    hq, h = pr.swiglu_quant(z, p_s, z_add, token)
    hq2, h2 = pr.swiglu_quant(z + z_add[token], p_s)
    assert torch.equal(hq.codes, hq2.codes) and torch.equal(hq.scales, hq2.scales)
    assert torch.equal(h, h2)
    with pytest.raises(ValueError):
        pr.swiglu_quant(z, p_s, z_add, None)


def test_backward_fails_closed_outside_exact_scale_range():
    counts = [4, 4]
    w1, w2 = _weights(2, 256, 128)
    scales = w1.scales.clone()
    scales[0, 0, 0] = 1
    bad = MXTensor(codes=w1.codes, scales=scales, elem_format="e2m1", shape=w1.shape)
    batch, x_q = _batch(counts, bad, w2)
    with pytest.raises(NotImplementedError):
        TritonRoutedMoeMlp().backward(batch, x_q, torch.zeros(8, 256, device=DEV))


def test_provider_reports_profiles():
    pr = TritonRoutedMoeMlp()
    prov = pr.provenance(torch.device(DEV))
    assert prov["numeric_profile"] == PROFILE and prov["split_k"] == 1
    assert pr.capabilities()["backward"] is True
