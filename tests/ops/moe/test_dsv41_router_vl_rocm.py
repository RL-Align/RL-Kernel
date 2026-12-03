# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""DSv4.1 vision router (ROCm Triton): image-span tokens pick experts by ``bias_vl``.

Against the official-style golden ``rl_engine.reference.moe.dsv41_router_vl``; the text-only
launch (no ``bias_vl``) is byte-equal to the M3 golden and to itself before the change.
"""

import pytest
import torch

from rl_engine.backends.rocm.moe import dsv41_router as router
from rl_engine.models.deepseek_v41.moe_rocm import Dsv41Router
from rl_engine.reference.moe import dsv41_router as golden_router
from rl_engine.reference.moe import dsv41_router_vl as golden_vl

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (ROCm or CUDA)")
DEV = "cuda"
IMAGE_ID = 129264


def bits_equal(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    view = {2: torch.int16, 4: torch.int32, 8: torch.int64}[a.dtype.itemsize]
    return torch.equal(a.contiguous().view(view), b.contiguous().view(view))


def _case(t=64, e=384, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    logits = torch.randn(t, e, device=DEV, generator=g) * 3
    bias = torch.randn(e, device=DEV, generator=g) * 0.5
    bias_vl = torch.randn(e, device=DEV, generator=g) * 0.5 + 0.3
    ids = torch.randint(0, 1000, (t,), device=DEV, generator=g)
    ids[::3] = IMAGE_ID
    return logits, bias, bias_vl, ids


@pytest.mark.parametrize("t", [1, 17, 64, 129])
@pytest.mark.parametrize("e", [8, 384])
def test_vl_matches_official_style_golden(t, e):
    logits, bias, bias_vl, ids = _case(t, e)
    w, i = router.route_topk_triton(
        logits, bias, 1.5, input_ids=ids, bias_vl=bias_vl, image_token_id=IMAGE_ID
    )
    gw, gi = golden_vl.route_topk_vl(
        logits, bias, bias_vl, golden_vl.image_mask_from_ids(ids, IMAGE_ID), 1.5
    )
    assert torch.equal(i, gi)
    assert bits_equal(w, gw)


def test_image_tokens_pick_by_bias_vl_text_by_bias():
    logits, bias, bias_vl, ids = _case()
    mask = ids == IMAGE_ID
    _, i = router.route_topk_triton(
        logits, bias, 1.5, input_ids=ids, bias_vl=bias_vl, image_token_id=IMAGE_ID
    )
    _, text_only = router.route_topk_triton(logits, bias, 1.5)
    _, vl_only = router.route_topk_triton(logits, bias_vl, 1.5)
    assert mask.any() and (~mask).any()
    assert torch.equal(i[~mask], text_only[~mask])
    assert torch.equal(i[mask], vl_only[mask])
    assert not torch.equal(text_only[mask], vl_only[mask])  # the case really discriminates


def test_bias_vl_selects_but_does_not_weight():
    logits, bias, bias_vl, ids = _case()
    big = bias_vl.clone()
    big[5] = 1e3
    w, i = router.route_topk_triton(
        logits, bias, 1.5, input_ids=ids, bias_vl=big, image_token_id=IMAGE_ID
    )
    mask = ids == IMAGE_ID
    assert bool((i[mask] == 5).any(dim=1).all())
    assert torch.allclose(w.sum(1), torch.full_like(w[:, 0], 1.5), atol=1e-5)
    gw, _ = golden_vl.route_topk_vl(logits, bias, big, mask, 1.5)
    assert bits_equal(w, gw)


def test_text_only_bytes_unchanged():
    logits, bias, bias_vl, ids = _case()
    gw, gi = golden_router.route_topk(logits, bias, 1.5)
    base = router.route_topk_triton(logits, bias, 1.5)
    for kwargs in (
        {},
        {"bias_vl": bias_vl},  # no image id
        {"image_token_id": IMAGE_ID},  # no bias_vl
        {"input_ids": ids},
        {"input_ids": ids, "bias_vl": bias_vl},
    ):
        w, i = router.route_topk_triton(logits, bias, 1.5, **kwargs)
        assert torch.equal(i, gi) and bits_equal(w, gw)
        assert torch.equal(i, base[1]) and bits_equal(w, base[0])
    # no image token in the batch: the VL launch equals the text launch byte for byte
    text_ids = torch.where(ids == IMAGE_ID, torch.zeros_like(ids), ids)
    w, i = router.route_topk_triton(
        logits, bias, 1.5, input_ids=text_ids, bias_vl=bias_vl, image_token_id=IMAGE_ID
    )
    assert torch.equal(i, gi) and bits_equal(w, gw)


def test_vl_is_batch_invariant():
    logits, bias, bias_vl, ids = _case(t=40)
    kw = {"bias_vl": bias_vl, "image_token_id": IMAGE_ID}
    w, i = router.route_topk_triton(logits, bias, 1.5, input_ids=ids, **kw)
    for rows in (slice(0, 1), slice(7, 19), slice(33, 40)):
        w2, i2 = router.route_topk_triton(
            logits[rows].contiguous(), bias, 1.5, input_ids=ids[rows].contiguous(), **kw
        )
        assert torch.equal(i[rows], i2) and bits_equal(w[rows].contiguous(), w2)


def test_hash_layer_ignores_vision():
    t, e = 32, 16
    logits, _, bias_vl, ids = _case(t, e)
    bias_vl = bias_vl[:e].contiguous()
    table = torch.randint(0, e, (IMAGE_ID + 1, 6), device=DEV, dtype=torch.int32)
    w, i = router.route_topk_triton(
        logits, None, 1.5, input_ids=ids, tid2eid=table, bias_vl=bias_vl, image_token_id=IMAGE_ID
    )
    gw, gi = golden_router.route_topk(logits, None, 1.5, input_ids=ids, tid2eid=table)
    assert torch.equal(i, gi) and bits_equal(w, gw)


def test_argument_validation():
    logits, bias, bias_vl, ids = _case(t=8, e=16)
    bias, bias_vl = bias[:16], bias_vl[:16]
    with pytest.raises(ValueError, match="input_ids"):
        router.route_topk_triton(logits, bias, 1.5, bias_vl=bias_vl, image_token_id=IMAGE_ID)
    with pytest.raises(ValueError, match="bias_vl"):
        router.route_topk_triton(
            logits, bias, 1.5, input_ids=ids, bias_vl=bias_vl[:8], image_token_id=IMAGE_ID
        )


def test_router_dataclass_selects_per_token_and_keeps_backward():
    t, e, h = 32, 16, 64
    g = torch.Generator(device=DEV).manual_seed(3)
    gate = (torch.randn(e, h, device=DEV, generator=g) * 0.2).bfloat16()
    x = (torch.randn(t, h, device=DEV, generator=g)).bfloat16().requires_grad_()
    bias = torch.randn(e, device=DEV, generator=g)
    bias_vl = torch.randn(e, device=DEV, generator=g)
    ids = torch.randint(0, 100, (t,), device=DEV, generator=g)
    ids[::2] = IMAGE_ID
    text = Dsv41Router(gate, bias=bias)
    vl = Dsv41Router(gate, bias=bias, bias_vl=bias_vl, image_token_id=IMAGE_ID)
    wt, it = text(x)
    # without input_ids the VL router is the text router
    w0, i0 = vl(x)
    assert torch.equal(it, i0) and bits_equal(wt, w0)
    wv, iv = vl(x, ids)
    logits = router.gate_logits(x.detach(), gate)
    gw, gi = golden_vl.route_topk_vl(logits, bias, bias_vl, ids == IMAGE_ID, 1.5)
    assert torch.equal(iv, gi) and bits_equal(wv, gw)
    wv.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad.float()).all()
