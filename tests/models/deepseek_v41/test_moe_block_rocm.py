# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The DSv4.1 MoE block on ROCm Triton kernels (``moe_rocm.Dsv41MoE``): wiring, gradients,
LoRA, expert parallelism and loading, on a small synthetic layer.

* Wiring: the block's output is byte-equal to the goldens strung together by hand
  (golden router / plan / combine around the Triton routed experts and shared expert).
* Gradients: ``dx`` (and the LoRA ``A`` / ``B`` gradients) against FP32 autograd through the
  dequantized weights with straight-through quantizers.
* EP: R ranks are simulated by threads on one device (``dist`` patched with an in-process
  ``all_to_all_single`` / ``all_reduce``; one rank computes at a time). Output and ``dx``
  are byte-equal to EP = 1 for R = 2, 4 and 8, with a rank holding no tokens; the static
  exchange is byte-equal to the dynamic one.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from rl_engine.backends.rocm.gemm.dsv41_bf16_linear import Bf16Linear, mxfp8_dequant
from rl_engine.backends.rocm.moe.dsv41_router import gate_logits
from rl_engine.models.deepseek_v41 import moe_rocm
from rl_engine.models.deepseek_v41.lora_rocm import LoraAdapter, MoeLora
from rl_engine.models.deepseek_v41.moe_rocm import (
    Bf16SharedExpert,
    Dsv41MoE,
    Dsv41Router,
    _MoEBlockFn,
    load_moe,
    routed_backend,
)
from rl_engine.moe.contract import ExpertBatch
from rl_engine.moe.mx_format import MXTensor, mx_dequantize, mx_quantize
from rl_engine.reference.gemm import dsv41_mxfp8 as golden_mxfp8
from rl_engine.reference.moe import dsv41_route_plan as golden_plan
from rl_engine.reference.moe import dsv41_router as golden_router

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (ROCm or CUDA)")
DEV = "cuda"
E, H, FFN, FS = 16, 256, 128, 128
LIMIT = 10.0


# --------------------------------------------------------------------------- the layer
def _layer(seed: int = 0) -> SimpleNamespace:
    g = torch.Generator(device=DEV).manual_seed(seed)

    def rnd(*shape, s=1.0):
        return torch.randn(*shape, device=DEV, generator=g) * s

    w1_f = rnd(E, 2 * FFN, H, s=0.08)  # gate rows then up rows
    w2_f = rnd(E, H, FFN, s=0.08)
    sh = {
        n: golden_mxfp8.mxfp8_quantize(rnd(*shape, s=0.05))
        for n, shape in (("w1", (FS, H)), ("w3", (FS, H)), ("w2", (H, FS)))
    }
    return SimpleNamespace(
        gate=rnd(E, H, s=0.05).bfloat16(),
        bias=rnd(E, s=0.05),
        w1_f=w1_f,
        w2_f=w2_f,
        w1=mx_quantize(w1_f, "e2m1"),
        w2=mx_quantize(w2_f, "e2m1"),
        shared_mx=sh,
        shared=Bf16SharedExpert.from_mxfp8(sh["w1"], sh["w3"], sh["w2"]),
    )


def _slice(t: MXTensor, lo: int, hi: int) -> MXTensor:
    return MXTensor(
        t.codes[lo:hi].contiguous(),
        t.scales[lo:hi].contiguous(),
        t.elem_format,
        (hi - lo, *t.shape[1:]),
    )


def _moe(layer, *, w1=None, w2=None, **kw) -> Dsv41MoE:
    return Dsv41MoE(
        router=Dsv41Router(layer.gate, bias=layer.bias),
        w1=layer.w1 if w1 is None else w1,
        w2=layer.w2 if w2 is None else w2,
        shared_provider=layer.shared,
        **kw,
    )


def _x(t: int, seed: int = 1) -> torch.Tensor:
    g = torch.Generator(device=DEV).manual_seed(seed)
    return torch.randn(t, H, device=DEV, generator=g).bfloat16()


def _lora(seed: int = 3, zero_b: bool = False) -> MoeLora:
    def ad(i, o, s):
        a = LoraAdapter.init(i, o, rank=8, alpha=16.0, device=DEV, seed=s, zero_b=zero_b)
        a.a.requires_grad_(True)
        a.b.requires_grad_(True)
        return a

    return MoeLora(
        fc1=ad(H, 2 * FFN, seed),
        fc2=ad(FFN, H, seed + 1),
        shared_fc1=ad(H, 2 * FS, seed + 2),
        shared_fc2=ad(FS, H, seed + 3),
    )


def bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    view = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.dtype.itemsize]
    return torch.equal(a.contiguous().view(view), b.contiguous().view(view))


def _rel(a, b) -> float:
    a, b = a.detach().float(), b.detach().float()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def _cos(a, b) -> float:
    a, b = a.detach().float().flatten(), b.detach().float().flatten()
    return float(F.cosine_similarity(a, b, dim=0))


# --------------------------------------------------------------------------- FP32 reference
def _ste(q: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return q.detach() + (x - x.detach())


def _swiglu(z: torch.Tensor, f: int) -> torch.Tensor:
    return F.silu(z[:, :f].clamp(max=LIMIT)) * z[:, f:].clamp(-LIMIT, LIMIT)


def _lora_ref(x, a, b, alpha):
    return (x @ a.t()) @ b.t() * (alpha / a.shape[0])


def _reference(layer, x16, ids, residual=None, lora=None, lr=None):
    """FP32 block with STE quantizers; ``lr``: FP32 leaf copies of the LoRA tensors."""
    x = x16.float().requires_grad_()
    logits = x @ layer.gate.float().t()
    s = golden_router.sqrt_softplus(logits.gather(1, ids.long()))
    w = s / s.sum(1, keepdim=True) * 1.5
    xd = _ste(mx_dequantize(mx_quantize(x16, "e4m3")).float(), x)
    w1, w2 = mx_dequantize(layer.w1).float(), mx_dequantize(layer.w2).float()
    out = torch.zeros(x.shape[0], H, device=DEV)
    for e in range(E):
        tok, k = (ids == e).nonzero(as_tuple=True)
        if not tok.numel():
            continue
        z = xd[tok] @ w1[e].t()
        if lr is not None:
            z = z + _lora_ref(x[tok], lr["fc1.a"], lr["fc1.b"], lora.fc1.alpha)
        hp = _swiglu(z, FFN) * w[tok, k, None]
        hq = _ste(mx_dequantize(mx_quantize(hp.detach(), "e4m3")).float(), hp)
        y = hq @ w2[e].t()
        if lr is not None:
            y = y + _lora_ref(hp, lr["fc2.a"], lr["fc2.b"], lora.fc2.alpha)
        out = out.index_add(0, tok, y)
    sh = layer.shared
    xs = _ste(golden_mxfp8.mxfp8_fake_quant(x16).float(), x)
    z = xs @ sh.fc1.weight.float().t()
    if lr is not None:
        z = z + _lora_ref(x, lr["shared_fc1.a"], lr["shared_fc1.b"], lora.shared_fc1.alpha)
    h = _swiglu(z, FS)
    hs = _ste(golden_mxfp8.mxfp8_fake_quant(h.bfloat16()).float(), h)
    y = hs @ sh.fc2.weight.float().t()
    if lr is not None:
        y = y + _lora_ref(h, lr["shared_fc2.a"], lr["shared_fc2.b"], lora.shared_fc2.alpha)
    out = out + y
    if residual is not None:
        out = out + residual.float()
    return x, out


# --------------------------------------------------------------------------- wiring
@pytest.mark.parametrize("t", [1, 17, 64])
def test_forward_is_the_goldens_strung_together(t):
    layer = _layer()
    x, res = _x(t), _x(t, seed=2)
    out = _moe(layer)(x, res)
    logits = gate_logits(x, layer.gate)
    gw, gids = golden_router.route_topk(logits, layer.bias, 1.5)
    plan = golden_plan.build_plan(gids, E)
    xq = mx_quantize(x, "e4m3")
    token = plan.perm // 6
    q = token.numel()
    rows = MXTensor(xq.codes[token].contiguous(), xq.scales[token].contiguous(), "e4m3", (q, H))
    batch = ExpertBatch(
        x=x[token],
        expert_offsets=plan.expert_offsets,
        p_s=gw.reshape(-1)[plan.perm].contiguous(),
        w1=layer.w1,
        w2=layer.w2,
        lora=None,
        output_slot=torch.zeros(q, dtype=torch.int32, device=DEV),
        numeric_profile=moe_rocm.ROUTED_PROFILE,
    )
    y_rows = routed_backend().forward(batch, rows)
    ref = golden_plan.combine(y_rows, plan, layer.shared.forward(x)[0], res)
    assert bits_equal(out, ref)


def test_forward_matches_fp32_and_is_batch_invariant():
    layer = _layer()
    moe = _moe(layer)
    x = _x(70)
    out = moe(x)
    ids, weights = moe.last_route
    assert ids.dtype == torch.int32 and weights.shape == (70, 6)
    _, ref = _reference(layer, x, ids)
    assert _rel(out, ref) < 3e-2
    for lo, hi in ((0, 1), (3, 4), (5, 37), (69, 70)):
        assert bits_equal(moe(x[lo:hi]), out[lo:hi]), (lo, hi)
    assert bits_equal(moe(x), out)  # deterministic


def test_empty_input():
    moe = _moe(_layer())
    x = torch.empty(0, H, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    out = moe(x)
    assert out.shape == (0, H)
    out.sum().backward()
    assert x.grad.shape == (0, H)


def test_hash_routing_in_block():
    layer = _layer()
    table = torch.randint(0, E, (100, 6), device=DEV, dtype=torch.int32)
    moe = Dsv41MoE(Dsv41Router(layer.gate, tid2eid=table), layer.w1, layer.w2, layer.shared)
    x = _x(9)
    tokens = torch.randint(0, 100, (9,), device=DEV)
    moe(x, input_ids=tokens)
    gw, gids = golden_router.route_topk(
        gate_logits(x, layer.gate), None, 1.5, input_ids=tokens, tid2eid=table
    )
    assert torch.equal(moe.last_route[0], gids) and bits_equal(moe.last_route[1], gw)
    with pytest.raises(ValueError):
        moe(x)


# --------------------------------------------------------------------------- gradients
def test_backward_matches_fp32_autograd():
    layer = _layer()
    moe = _moe(layer)
    x = _x(48).requires_grad_()
    res = _x(48, seed=2).requires_grad_()
    out = moe(x, res)
    dout = _x(48, seed=5)
    out.backward(dout)
    xr, ref = _reference(layer, x.detach(), moe.last_route[0], residual=res.detach())
    ref.backward(dout.float())
    assert x.grad.dtype == torch.bfloat16
    assert _cos(x.grad, xr.grad) > 0.999 and _rel(x.grad, xr.grad) < 3e-2
    assert bits_equal(res.grad, dout)
    # batch-invariant backward: one row alone gives the same dx
    x1 = x.detach()[7:8].clone().requires_grad_()
    moe(x1).backward(dout[7:8])
    assert bits_equal(x1.grad, x.grad[7:8])


def test_lora_zero_b_changes_no_byte():
    layer = _layer()
    x = _x(33)
    assert bits_equal(_moe(layer, lora=_lora(zero_b=True))(x), _moe(layer)(x))


def test_lora_gradients_match_fp32_autograd():
    layer = _layer()
    lora = _lora()
    moe = _moe(layer, lora=lora)
    x = _x(40).requires_grad_()
    out = moe(x)
    dout = _x(40, seed=6)
    out.backward(dout)
    lr = {
        f"{n}.{p}": getattr(ad, p).detach().float().requires_grad_()
        for n, ad in lora.adapters()
        for p in ("a", "b")
    }
    xr, ref = _reference(layer, x.detach(), moe.last_route[0], lora=lora, lr=lr)
    assert _rel(out, ref) < 3e-2
    ref.backward(dout.float())
    assert _cos(x.grad, xr.grad) > 0.999 and _rel(x.grad, xr.grad) < 3e-2
    for n, ad in lora.adapters():
        for p in ("a", "b"):
            got, want = getattr(ad, p).grad, lr[f"{n}.{p}"].grad
            assert got is not None and got.dtype == torch.bfloat16, (n, p)
            assert _cos(got, want) > 0.999 and _rel(got, want) < 3e-2, (n, p)


# --------------------------------------------------------------------------- finite checks
def test_check_finite_modes():
    layer = _layer()
    x = _x(12)
    x[2, 5] = float("nan")
    with pytest.raises(ValueError):
        _moe(layer)(x)
    deferred = _moe(layer, check_finite="defer")
    deferred(_x(12))
    deferred.raise_if_nonfinite()  # clean input: nothing raised
    deferred(x)
    assert int(deferred.nonfinite.item()) == 1
    with pytest.raises(ValueError):
        deferred.raise_if_nonfinite()
    _moe(layer, check_finite=False)(x)
    with pytest.raises(ValueError):
        _moe(layer, check_finite="maybe")


# --------------------------------------------------------------------------- EP (threads)
class _Group:
    """An in-process EP group: ranks are threads; one rank computes at a time."""

    def __init__(self, world: int):
        self.world = world
        self.barrier = threading.Barrier(world, timeout=300)
        self.baton = threading.Lock()
        self.slots: list = [None] * world
        self.local = threading.local()

    @property
    def rank(self) -> int:
        return self.local.rank

    def _swap(self, payload, read):
        torch.cuda.synchronize()
        self.slots[self.rank] = payload
        self.baton.release()
        self.barrier.wait()
        self.baton.acquire()
        result = read(self.slots)
        torch.cuda.synchronize()
        self.baton.release()
        self.barrier.wait()
        self.baton.acquire()
        return result


class _FakeDist:
    def __init__(self, group: _Group):
        self.g = group

    def get_world_size(self, group=None):
        return self.g.world

    def get_rank(self, group=None):
        return self.g.rank

    def all_to_all_single(
        self, out, inp, output_split_sizes=None, input_split_sizes=None, group=None
    ):
        w, r = self.g.world, self.g.rank
        ins = input_split_sizes or [inp.shape[0] // w] * w
        outs = output_split_sizes or [out.shape[0] // w] * w
        chunks = list(torch.split(inp, ins))

        def read(slots):
            mine = [slots[s][r] for s in range(w)]
            assert [c.shape[0] for c in mine] == list(outs)
            return torch.cat(mine) if mine else out

        out.copy_(self.g._swap(chunks, read))

    def all_reduce(self, t, group=None):
        def read(slots):
            acc = slots[0].clone()
            for s in range(1, self.g.world):
                acc += slots[s]
            return acc

        t.copy_(self.g._swap(t, read))


class _Ctx:
    """Stands in for autograd's ctx (the CUDA autograd engine has one worker thread per
    device, so concurrent ``backward`` calls across rank threads would serialize)."""

    def __init__(self, needs):
        self.needs_input_grad = needs
        self._saved = ()

    def save_for_backward(self, *t):
        self._saved = t

    @property
    def saved_tensors(self):
        return self._saved


def _block(moe, x, dout=None):
    params = moe.lora_params()
    needs = (dout is not None, False, False, False) + (dout is not None,) * len(params)
    ctx = _Ctx(needs)
    with torch.no_grad():
        out = _MoEBlockFn.forward(ctx, x, None, None, moe, *params)
        if dout is None:
            return out, None
        grads = _MoEBlockFn.backward(ctx, dout)
    return out, (grads[0], *grads[4:])


def _run_ep(monkeypatch, layer, counts, *, lora=None, static=False, backward=True):
    world = len(counts)
    group = _Group(world)
    monkeypatch.setattr(moe_rocm, "dist", _FakeDist(group))
    local = E // world
    xs = [_x(c, seed=10 + r) for r, c in enumerate(counts)]
    douts = [_x(c, seed=20 + r) for r, c in enumerate(counts)]
    results: list = [None] * world
    errors: list = []

    def rank_main(r):
        group.local.rank = r
        torch.cuda.set_device(torch.device(DEV).index or 0)
        group.baton.acquire()
        try:
            moe = _moe(
                layer,
                w1=_slice(layer.w1, r * local, (r + 1) * local),
                w2=_slice(layer.w2, r * local, (r + 1) * local),
                ep_group=group,
                lora=lora,
                ep_static_tokens=max(counts) if static else None,
            )
            results[r] = _block(moe, xs[r], douts[r] if backward else None)
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)
            group.barrier.abort()
        finally:
            group.baton.release()

    threads = [threading.Thread(target=rank_main, args=(r,)) for r in range(world)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    if errors:
        raise errors[0]
    monkeypatch.undo()
    return torch.cat(xs), torch.cat(douts), results


@pytest.mark.parametrize(
    "counts",
    [
        [13, 18],
        [5, 0, 17, 9],
        # EP8 (2 of the 16 test experts per rank; the real layer is 384 / 8 = 48): empty
        # ranks and single-token (decode-like) ranks
        [0, 1, 9, 0, 17, 1, 4, 30],
    ],
)
def test_ep_is_byte_equal_to_ep1(monkeypatch, counts):
    layer = _layer()
    x, dout, results = _run_ep(monkeypatch, layer, counts)
    out1, grads1 = _block(_moe(layer), x, dout)
    assert bits_equal(torch.cat([o for o, _ in results]), out1)
    assert bits_equal(torch.cat([g[0] for _, g in results]), grads1[0])


@pytest.mark.parametrize("counts", [[5, 0, 17, 9], [0, 1, 9, 0, 17, 1, 4, 30]])
def test_ep_static_exchange_equals_dynamic(monkeypatch, counts):
    layer = _layer()
    x, _, static = _run_ep(monkeypatch, layer, counts, static=True, backward=False)
    out1, _ = _block(_moe(layer), x)
    assert bits_equal(torch.cat([o for o, _ in static]), out1)


def test_ep_lora(monkeypatch):
    """The CUDA release's contract (``scripts/check_dsv4_moe_ep.py --lora`` on ``main``):
    outputs byte-equal to EP = 1; ``dx`` and the routed adapters' gradients the same run to
    run and equal to EP = 1 within relative L2 1e-3, because the adapters' FP32 backward
    GEMMs (``torch.mm``) may pick their kernel from the row count, which EP changes."""
    layer = _layer()
    counts = [11, 3, 0, 20]
    lora = _lora()
    x, dout, results = _run_ep(monkeypatch, layer, counts, lora=lora)
    _, _, again = _run_ep(monkeypatch, layer, counts, lora=lora)
    for (o, g), (o2, g2) in zip(results, again, strict=True):
        assert bits_equal(o, o2) and all(bits_equal(a, b) for a, b in zip(g, g2, strict=True))
    out1, grads1 = _block(_moe(layer, lora=lora), x, dout)
    assert bits_equal(torch.cat([o for o, _ in results]), out1)
    assert _rel(torch.cat([g[0] for _, g in results]), grads1[0]) < 1e-3
    for i, (name, _) in enumerate(lora.adapters()):
        for j in range(2):
            k = 1 + 2 * i + j
            if name in ("fc1", "fc2"):  # all-reduced over the EP group: every rank holds it
                for _, g in results[1:]:
                    assert bits_equal(g[k], results[0][1][k]), name
                assert _rel(results[0][1][k], grads1[k]) < 1e-3, (name, j)
            else:  # shared-expert adapters: data-parallel, per-rank BF16 grads summed
                got = sum(g[k].float() for _, g in results)
                assert _rel(got, grads1[k]) < 1e-2, (name, j)


# --------------------------------------------------------------------------- load_moe
class _Checkpoint:
    def __init__(self, layer, layer_id: int):
        p = f"layers.{layer_id}.ffn"
        self.t = {p + ".gate.weight": layer.gate, p + ".gate.bias": layer.bias}
        self.proj = {}
        for e in range(E):
            for n, w in (
                ("w1", layer.w1_f[e, :FFN]),
                ("w3", layer.w1_f[e, FFN:]),
                ("w2", layer.w2_f[e]),
            ):
                q = mx_quantize(w, "e2m1")
                self.proj[f"{p}.experts.{e}.{n}"] = (q.codes, q.scales)
        for n, v in layer.shared_mx.items():
            self.proj[f"{p}.shared_experts.{n}"] = v

    def tensor(self, key, device=None):
        return self.t[key]

    def projection(self, prefix, device=None):
        return self.proj[prefix]


TEXT = {
    "n_routed_experts": E,
    "num_experts_per_tok": 6,
    "n_shared_experts": 1,
    "scoring_func": "sqrtsoftplus",
    "routed_scaling_factor": 1.5,
    "swiglu_limit": 10.0,
}


def test_load_moe(monkeypatch):
    layer = _layer()
    ck = _Checkpoint(layer, 3)
    moe = load_moe(ck, TEXT, 3, DEV)
    assert torch.equal(moe.w1.codes, layer.w1.codes) and torch.equal(moe.w1.scales, layer.w1.scales)
    assert torch.equal(moe.w2.codes, layer.w2.codes)
    assert torch.equal(moe.shared_provider.fc1.weight, layer.shared.fc1.weight)
    x = _x(21)
    assert bits_equal(moe(x), _moe(layer)(x))
    with pytest.raises(ValueError):
        load_moe(ck, {**TEXT, "scoring_func": "softmax"}, 3, DEV)
    group = _Group(2)
    group.local.rank = 1
    monkeypatch.setattr(moe_rocm, "dist", _FakeDist(group))
    half = load_moe(ck, TEXT, 3, DEV, ep_group=group)
    assert torch.equal(half.w1.codes, layer.w1.codes[E // 2 :])
    bad = dict(ck.proj)
    c, s = bad["layers.3.ffn.experts.0.w2"]
    s = s.clone()
    s.view(-1)[0] = 255
    ck.proj["layers.3.ffn.experts.0.w2"] = (c, s)
    monkeypatch.undo()
    with pytest.raises(ValueError):
        load_moe(ck, TEXT, 3, DEV)


def test_shared_expert_dequant_matches_golden():
    layer = _layer()
    w1, w3 = layer.shared_mx["w1"], layer.shared_mx["w3"]
    fc1 = torch.cat([golden_mxfp8.mxfp8_dequant(*w1), golden_mxfp8.mxfp8_dequant(*w3)])
    assert bits_equal(layer.shared.fc1.weight, fc1)
    assert bits_equal(mxfp8_dequant(*w1), golden_mxfp8.mxfp8_dequant(*w1))
    assert isinstance(layer.shared.fc2, Bf16Linear)
