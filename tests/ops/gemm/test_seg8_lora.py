# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Contract seg8_lora_fp32_sm90.v1: fold-point schedule (CPU) and the SM90 kernels against the
simulated reference, schedule invariance, batch invariance, determinism and CUDA graphs (GPU)."""

import pytest
import torch

from rl_engine.backends.cuda.gemm import seg8_lora as be
from rl_engine.contracts.operators import seg8_lora as contract

HAS_SM90 = (
    torch.cuda.is_available()
    and getattr(torch.version, "hip", None) is None
    and torch.cuda.get_device_capability()[0] == 9
)


def _sm90_ext() -> bool:
    if not HAS_SM90:
        return False
    from rl_engine.backends.cuda.gemm.seg8_gemm import seg8_sm90_available
    from rl_engine.backends.extension import _C

    return seg8_sm90_available() and hasattr(_C, "seg8_lora_fold_sm90")


needs_sm90 = pytest.mark.skipif(not _sm90_ext(), reason="needs SM90 and the seg8 SM90 extension")


# --------------------------------------------------------------------------------------------
# CPU: the schedule rule (which launch carries u)
# --------------------------------------------------------------------------------------------


def test_contract_names_the_base_contract():
    assert contract.CONTRACT_VERSION == "seg8_lora_fp32_sm90.v1"
    assert contract.BASE_CONTRACT == "seg8_fp32_sm90.v1"
    assert contract.LORA_K_TILE == 64


def test_cta_count_includes_cluster_padding():
    # M = 2048 (16 M-tiles, CN = 2), N = 4096 (32 N-tiles): the extra tile brings a padding peer.
    assert be.base_ctas(2048, 4096, 8, 8, False) == 16 * 32
    assert be.base_ctas(2048, 4096, 8, 8, True) == 16 * 34
    # one M-tile runs unclustered: exactly one extra CTA per subtree
    assert be.base_ctas(1, 4096, 8, 2, True) == 33 * 4


def test_u_rides_only_without_an_extra_wave():
    assert be.ride_fits(1, 4096, 8, 2)  # 128 + 4 CTAs: one wave
    assert be.ride_fits(8, 256, 8, 1)  # 16 + 8 CTAs
    assert not be.ride_fits(2048, 4096, 8, 8)  # 544 > 528 (4 waves)


# --------------------------------------------------------------------------------------------
# GPU
# --------------------------------------------------------------------------------------------


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


def _assert_bits(a, b):
    assert a.shape == b.shape and torch.equal(_bits(a), _bits(b))


def _weights(n, k, slices, r=32, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def rnd(*shape, scale=1.0):
        return (torch.randn(*shape, generator=g, device="cuda") * scale).to(torch.bfloat16)

    return rnd(n, k, scale=k**-0.5), rnd(slices * r, k, scale=k**-0.5), rnd(n, r, scale=0.1)


def _x(m, k, seed=1):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(m, k, generator=g, device="cuda").to(torch.bfloat16)


SHAPES = [  # (N, K, slices, segments)
    (512, 1024, 1, 8),
    (512, 1024, 2, 8),
    (768, 1024, 1, 4),  # row-parallel rank (4 segments), 6 N-tiles
]


@needs_sm90
@pytest.mark.parametrize("n,k,slices,segments", SHAPES)
@pytest.mark.parametrize("m", (1, 64, 300))
def test_forward_matches_reference_for_both_u_launches(n, k, slices, segments, m):
    from rl_engine.ops.gemm.seg8_lora import STRICT
    from rl_engine.reference.gemm.seg8_lora_fp32 import lora_forward_reference

    w, a, b = _weights(n, k, slices)
    x = _x(m, k)
    p = STRICT.prep(w, a, b, slices)
    ref = lora_forward_reference(x, w, a, b, 2.0, slices=slices, segments=segments)
    for ride in (True, False):
        y, _ = be.lora_forward(x, 2.0, p, segments=segments, ride=ride)
        _assert_bits(y, ref)
    _assert_bits(STRICT.forward(x, w, a, b, 2.0, slices=slices, seg_k=segments, prep=p), ref)


@needs_sm90
@pytest.mark.parametrize("n,k,slices", [(512, 1024, 1), (512, 1024, 2)])
def test_forward_backward_matches_reference(n, k, slices):
    from rl_engine.ops.gemm.seg8_lora import STRICT
    from rl_engine.reference.gemm.seg8_lora_fp32 import (
        lora_backward_reference,
        lora_forward_reference,
    )

    w, a, b = _weights(n, k, slices)
    x, g = _x(512, k, 3), _x(512, n, 4)
    p = STRICT.prep(w, a, b, slices, backward=True)
    y, dx, da, db = STRICT.forward_backward(x, w, a, b, 2.0, g, slices=slices, seg_k=8, seg_n=8,
                                            prep=p)
    yr, ur = lora_forward_reference(x, w, a, b, 2.0, slices=slices, return_u=True)
    dxr, dar, dbr = lora_backward_reference(x, w, a, b, 2.0, g, ur, slices=slices)
    for got, want in ((y, yr), (dx, dxr), (da, dar), (db, dbr)):
        _assert_bits(got, want)
    for ride in (True, False):  # v rides the dX launch or has its own
        dx2, _ = be.lora_dx(g, 2.0, p, segments=8, ride=ride)
        _assert_bits(dx2, dxr)
    # trainer forward == rollout forward
    _assert_bits(STRICT.forward(x, w, a, b, 2.0, slices=slices, seg_k=8, prep=p), y)


@needs_sm90
def test_batch_invariance_determinism_and_graph_replay():
    from rl_engine.ops.gemm.seg8_lora import STRICT

    n, k, slices = 512, 1024, 2
    w, a, b = _weights(n, k, slices)
    p = STRICT.prep(w, a, b, slices)
    x = _x(64, k)

    def fwd(t):
        return STRICT.forward(t, w, a, b, 2.0, slices=slices, seg_k=8, prep=p)

    y = fwd(x)
    for i in (0, 37, 63):
        _assert_bits(fwd(x[i:i + 1].contiguous()), y[i:i + 1])
    big = _x(2048, k, 9)
    big[1000:1064] = x
    _assert_bits(fwd(big)[1000:1064], y)
    for _ in range(3):
        _assert_bits(fwd(x.clone()), y)
    for m in (1, 8, 64):
        xs = _x(m, k, 50 + m)
        fwd(xs)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = fwd(xs)
        xn = _x(m, k, 70 + m)
        xs.copy_(xn)
        graph.replay()
        torch.cuda.synchronize()
        _assert_bits(out, fwd(xn))


@needs_sm90
@pytest.mark.parametrize("slices", (1, 2))
def test_backward_only_prep_and_padding_inside_the_transposes(slices):
    """The autograd backward's prep (forward=False) and ``lora_grads(..., pad_to=)`` on unpadded
    tokens give the bytes of the full prep and of padding the tokens first."""
    n, k, m = 512, 1024, 300
    w, a, b = _weights(n, k, slices)
    x, g = _x(m, k, 3), _x(m, n, 4)
    full = be.lora_prep(w, a, b, slices, backward=True)
    lean = be.lora_prep(w, a, b, slices, backward=True, forward=False)
    for name in ("wt", "bbd_t", "at_pad"):
        _assert_bits(getattr(lean, name), getattr(full, name))
    with pytest.raises(ValueError, match="backward operands only"):
        be.lora_forward(x, 2.0, lean, segments=8)
    _, u = be.lora_forward(x, 2.0, full, segments=8, write_u=True)
    dx, v = be.lora_dx(g, 2.0, lean, segments=8)
    dx_full, v_full = be.lora_dx(g, 2.0, full, segments=8)
    _assert_bits(dx, dx_full)
    _assert_bits(v, v_full)

    def pad(t):
        return torch.nn.functional.pad(t, (0, 0, 0, 512 - m))

    da, db = be.lora_grads(x, g, u, v, 2.0, lean, pad_to=512)
    da_ref, db_ref = be.lora_grads(pad(x), pad(g), pad(u), pad(v), 2.0, full)
    _assert_bits(da, da_ref)
    _assert_bits(db, db_ref)
