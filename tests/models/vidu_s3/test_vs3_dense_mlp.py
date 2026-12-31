# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Row 17: strict dense GELU / SwiGLU MLPs with unmerged LoRA, on CUDA."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from rl_engine.reference.vidu_s3 import ops

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
BF = torch.bfloat16
K, FF, R = 512, 768, 16


def _dm():
    from rl_engine.backends.cuda.vidu_s3 import dense_mlp

    return dense_mlp


def _w(*shape, seed, std=None):
    g = torch.Generator(device="cpu").manual_seed(seed)
    std = std if std is not None else 1 / math.sqrt(shape[-1])
    return (std * torch.randn(*shape, generator=g)).to(BF).cuda()


def _weights(kind, seed=0):
    width = 2 * FF if kind == "swiglu" else FF
    return _w(width, K, seed=seed), _w(K, FF, seed=seed + 1)


def _lora(n_out, k_in, seed, scale=0.5):
    dm = _dm()
    return dm.LoRA(_w(R, k_in, seed=seed), _w(n_out, R, seed=seed + 1), scale)


GOLDEN = {"gelu": ops.gelu_mlp, "swiglu": ops.swiglu_mlp}


@cuda
def test_activations_bitwise_vs_torch():
    dm = _dm()
    g = torch.Generator(device="cpu").manual_seed(0)
    h = (torch.randn(257, 4096, generator=g) * 3).to(BF).cuda()
    h[0, :8] = torch.tensor([-5.3, -3.2, -1.0029, -1.003, 0.0, -0.0, 1.0029, 4.0]).to(BF)
    assert torch.equal(dm.gelu(h), F.gelu(h))
    gate, up = h.chunk(2, dim=-1)
    assert torch.equal(dm.swiglu(h), (F.silu(gate.float()) * up.float()).to(BF))
    for kind in ("gelu", "swiglu"):
        leaf = h.clone().requires_grad_(True)
        y = dm.gelu(leaf) if kind == "gelu" else dm.swiglu(leaf)
        d = torch.randn(y.shape, generator=g).to(BF).cuda()
        (ref,) = torch.autograd.grad(y, leaf, d)
        assert torch.equal(dm._act_bwd(kind, d, h).to(BF), ref)


@cuda
@pytest.mark.parametrize("kind", ["gelu", "swiglu"])
def test_torch_gemm_path_is_the_golden(kind):
    dm = _dm()
    w1, w2 = _weights(kind)
    x = _w(77, K, seed=9, std=1.0)
    with torch.no_grad():
        assert torch.equal(
            dm.dense_mlp(x, w1, w2, kind=kind, gemm="torch"), GOLDEN[kind](x, w1, w2)
        )


@cuda
@pytest.mark.parametrize("kind", ["gelu", "swiglu"])
@pytest.mark.parametrize("gemm", ["tma", "tc", "ieee"])
def test_forward_invariance_and_accuracy(kind, gemm):
    dm = _dm()
    w1, w2 = _weights(kind)
    x = _w(200, K, seed=3, std=1.0)
    out = dm.dense_mlp(x, w1, w2, kind=kind, gemm=gemm)
    for sl in (slice(0, 1), slice(5, 70), slice(199, 200)):
        assert torch.equal(dm.dense_mlp(x[sl], w1, w2, kind=kind, gemm=gemm), out[sl])
    assert torch.equal(dm.dense_mlp(x, w1, w2, kind=kind, gemm=gemm), out)
    ref = GOLDEN[kind](x.double(), w1.double(), w2.double()) if kind == "gelu" else None
    if ref is None:
        gate, up = F.linear(x.double(), w1.double()).chunk(2, -1)
        ref = F.linear(F.silu(gate) * up, w2.double())
    eager = GOLDEN[kind](x, w1, w2)
    err = (out.double() - ref).abs().max().item()
    err_eager = (eager.double() - ref).abs().max().item()
    assert err <= 2 * err_eager + 1e-6


@cuda
@pytest.mark.parametrize("kind", ["gelu", "swiglu"])
def test_zero_lora_is_the_base(kind):
    dm = _dm()
    w1, w2 = _weights(kind)
    x = _w(64, K, seed=4, std=1.0)
    l1 = _lora(w1.shape[0], K, seed=20)
    l2 = _lora(K, FF, seed=22)
    l1 = dm.LoRA(l1.a, torch.zeros_like(l1.b), l1.scale)
    l2 = dm.LoRA(l2.a, torch.zeros_like(l2.b), l2.scale)
    base = dm.dense_mlp(x, w1, w2, kind=kind)
    assert torch.equal(dm.dense_mlp(x, w1, w2, kind=kind, lora1=l1, lora2=l2), base)


def _run(dm, kind, gemm, x, w1, w2, l1, l2, cot):
    leaves = [t.detach().clone().requires_grad_(True) for t in (x, l1.a, l1.b, l2.a, l2.b)]
    out = dm.dense_mlp(
        leaves[0],
        w1,
        w2,
        kind=kind,
        gemm=gemm,
        lora1=dm.LoRA(leaves[1], leaves[2], l1.scale),
        lora2=dm.LoRA(leaves[3], leaves[4], l2.scale),
    )
    out.backward(cot)
    return out, [leaf.grad for leaf in leaves]


@cuda
@pytest.mark.parametrize("kind", ["gelu", "swiglu"])
@pytest.mark.parametrize("gemm", ["tma", "tc", "ieee"])
def test_lora_backward_deterministic_invariant_accurate(kind, gemm):
    dm = _dm()
    w1, w2 = _weights(kind)
    x = _w(96, K, seed=5, std=1.0)
    l1, l2 = _lora(w1.shape[0], K, seed=30), _lora(K, FF, seed=32)
    cot = _w(96, K, seed=6, std=1.0)
    out, grads = _run(dm, kind, gemm, x, w1, w2, l1, l2, cot)
    out2, grads2 = _run(dm, kind, gemm, x, w1, w2, l1, l2, cot)
    assert torch.equal(out, out2)
    for a, b in zip(grads, grads2):
        assert torch.equal(a, b)
    # dx of a token does not depend on the other tokens.
    _, part = _run(dm, kind, gemm, x[10:20], w1, w2, l1, l2, cot[10:20])
    assert torch.equal(part[0], grads[0][10:20])

    # fp64 autograd of the unrounded function.
    leaves = [t.detach().double().requires_grad_(True) for t in (x, l1.a, l1.b, l2.a, l2.b)]
    h = F.linear(leaves[0], w1.double()) + l1.scale * F.linear(
        F.linear(leaves[0], leaves[1]), leaves[2]
    )
    if kind == "gelu":
        a = F.gelu(h)
    else:
        gate, up = h.chunk(2, -1)
        a = F.silu(gate) * up
    o = F.linear(a, w2.double()) + l2.scale * F.linear(F.linear(a, leaves[3]), leaves[4])
    o.backward(cot.double())
    for name, ours, leaf in zip(("x", "A1", "B1", "A2", "B2"), grads, leaves):
        rel = ((ours.double() - leaf.grad).norm() / leaf.grad.norm()).item()
        assert rel < 2e-2, (name, rel)


@cuda
def test_rejects_lora_on_torch_path_and_bad_shapes():
    dm = _dm()
    w1, w2 = _weights("gelu")
    x = _w(4, K, seed=1)
    with pytest.raises(ValueError):
        dm.dense_mlp(x, w1, w2, kind="gelu", gemm="torch", lora1=_lora(FF, K, seed=2))
    with pytest.raises(ValueError):
        dm.dense_mlp(x, w1, w2, kind="swiglu")
    with pytest.raises(ValueError):
        dm.dense_mlp(x, w1, w2, kind="gelu", lora1=_lora(FF, K + 1, seed=2))


@cuda
@pytest.mark.parametrize("name", ["lora1.a", "lora1.b", "lora2.a", "lora2.b"])
def test_rejects_lora_tensors_off_the_input_device(name):
    dm = _dm()
    w1, w2 = _weights("gelu")
    loras = {"lora1": _lora(FF, K, seed=2), "lora2": _lora(K, FF, seed=4)}
    which, side = name.split(".")
    loras[which] = loras[which]._replace(**{side: getattr(loras[which], side).cpu()})
    with pytest.raises(ValueError, match=name):
        dm.dense_mlp(_w(4, K, seed=1), w1, w2, kind="gelu", **loras)


@cuda
def test_rejects_malformed_lora_and_operands_off_the_gpu():
    dm = _dm()
    x, w = _w(4, K, seed=1), dict(zip(("w1", "w2"), _weights("gelu")))
    good = _lora(FF, K, seed=2)
    for a, b in ((good.a.sum(), good.b), (good.a[0], good.b), (good.a, good.b.to(torch.int8))):
        with pytest.raises(ValueError, match="floating-point matrices"):
            dm.dense_mlp(x, w["w1"], w["w2"], kind="gelu", lora1=dm.LoRA(a, b, 1.0))
    for a, b in ((x, w["w1"].t().cpu()), (x.cpu(), w["w1"].t().cpu())):
        with pytest.raises(ValueError, match="share one GPU"):
            dm.mm(a, b, "tc")


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
@pytest.mark.parametrize("name", ["fc1", "fc2"])
def test_rejects_weights_on_another_gpu(name):
    w = dict(zip(("fc1", "fc2"), _weights("gelu")))
    w[name] = w[name].to("cuda:1")
    with pytest.raises(ValueError, match=name):
        _dm().dense_mlp(_w(4, K, seed=1), w["fc1"], w["fc2"], kind="gelu")
