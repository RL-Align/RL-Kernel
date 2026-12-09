# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Joint attention over named KV segments (RFC #1015 rows 11/12)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.models.vidu_s3.config import NUMERICS
from rl_engine.models.vidu_s3.joint_attention import (
    FROZEN_SEGMENTS,
    BatchPlacement,
    JointAttention,
    check_order,
    concat_segments,
)
from rl_engine.models.vidu_s3.streaming import tiny_config
from rl_engine.reference.vidu_s3 import ops
from rl_engine.reference.vidu_s3.block import (
    GOLDEN,
    Kernels,
    avatar_positions,
    mini_avatar_block,
    mini_avatar_conditions,
    modulation_tables,
    pro_avatar_block,
    random_block_weights,
)

from .conftest import fa4_available

BF = torch.bfloat16
PRO, MINI = NUMERICS["avatar-pro"], NUMERICS["avatar-mini"]


def _segments(names, lens, heads=2, seed=0, device="cpu"):
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = []
    for n, length in zip(names, lens):
        k = torch.randn(length, heads, 128, generator=g).to(BF).to(device)
        v = torch.randn(length, heads, 128, generator=g).to(BF).to(device)
        out.append((n, k, v))
    q = torch.randn(9, heads, 128, generator=g).to(BF).to(device)
    return q, out


# ----------------------------------------------------------------------------- order contract


@pytest.mark.parametrize(
    "names",
    [
        PRO.video_kv_order,
        ("video", "audio", "caption"),  # head chunk: no history, no refs
        ("hist_video", "hist_audio", "video", "audio", "caption"),
        PRO.audio_kv_order,
    ],
)
def test_pro_orders_accepted(names):
    JointAttention.for_numerics(PRO, backend="golden")  # constructs
    check_order(names, (PRO.video_kv_order, PRO.audio_kv_order))


@pytest.mark.parametrize(
    "names",
    [
        ("refs", "hist_video", "hist_audio", "video", "audio", "caption"),  # Mini order on Pro
        ("video", "video"),
        ("caption", "video"),
    ],
)
def test_pro_orders_rejected(names):
    with pytest.raises(ValueError):
        check_order(names, (PRO.video_kv_order, PRO.audio_kv_order))


def test_mini_order_differs_from_pro():
    check_order(MINI.video_kv_order, (MINI.video_kv_order,))
    with pytest.raises(ValueError):
        check_order(PRO.video_kv_order, (MINI.video_kv_order, MINI.audio_kv_order))


def test_single_segment_is_not_copied():
    _, segs = _segments(["caption"], [5])
    k, v = concat_segments(segs)
    assert k is segs[0][1] and v is segs[0][2]
    with pytest.raises(ValueError):
        concat_segments([])


# ----------------------------------------------------------------------------- golden semantics


def test_segment_list_equals_buffer_golden():
    q, segs = _segments(PRO.video_kv_order, [12, 4, 6, 9, 3, 5])
    attn = JointAttention.for_numerics(PRO, backend="golden")
    k, v = concat_segments(segs)
    out = attn(q, segs)
    assert torch.equal(out, ops.attention(q, k, v))
    assert torch.equal(out, JointAttention("golden")(q, [("kv", k, v)]))


def test_self_replay_detaches_frozen_segments():
    q, segs = _segments(PRO.video_kv_order, [12, 4, 6, 9, 3, 5])
    leaves = [
        (n, k.clone().requires_grad_(True), v.clone().requires_grad_(True)) for n, k, v in segs
    ]
    q = q.clone().requires_grad_(True)
    out = JointAttention.for_numerics(PRO, backend="golden", self_replay=True)(q, leaves)
    out.float().sum().backward()
    for n, k, v in leaves:
        if n in FROZEN_SEGMENTS:
            assert k.grad is None and v.grad is None, n
        else:
            assert k.grad is not None and v.grad is not None, n
    assert q.grad is not None

    # values identical to the non-detached forward; window grads identical too
    leaves2 = [
        (n, k.detach().clone().requires_grad_(True), v.detach().clone().requires_grad_(True))
        for n, k, v in segs
    ]
    q2 = q.detach().clone().requires_grad_(True)
    out2 = JointAttention.for_numerics(PRO, backend="golden")(q2, leaves2)
    out2.float().sum().backward()
    assert torch.equal(out, out2) and torch.equal(q.grad, q2.grad)
    for (n, k, v), (_, k2, v2) in zip(leaves, leaves2):
        if n not in FROZEN_SEGMENTS:
            assert torch.equal(k.grad, k2.grad) and torch.equal(v.grad, v2.grad)


def test_fail_closed():
    q, segs = _segments(["video"], [4])
    with pytest.raises(ValueError):
        JointAttention("golden", placement=BatchPlacement(2, 0))(q, segs)
    with pytest.raises(ValueError):
        JointAttention("golden")(q[..., :64], segs)
    with pytest.raises(ValueError):
        BatchPlacement(2, 2)
    with pytest.raises(ValueError):
        JointAttention("fa4")(q, segs)  # CPU tensors


# ----------------------------------------------------------------------------- block wiring


def _tables(cfg, w):
    g = torch.Generator().manual_seed(9)
    emb = tuple(torch.randn(1, cfg.hidden_size, generator=g).to(BF) for _ in range(4))
    return modulation_tables(cfg, w, emb, last=False)


def _pos(cfg, past):
    return avatar_positions(
        cfg,
        frames=3,
        grid=(2, 3),
        past_frames=past,
        past_audio=4 * past,
        audio_tokens=5,
        reference_grids=((1, 2, 3), (1, 1, 2)),
    )


@pytest.mark.parametrize("layer", [0, 1])
def test_pro_block_names_follow_variant_order(layer):
    """The joint path (order-checked) gives the golden block's exact bytes."""
    cfg = tiny_config("avatar-pro")
    w = random_block_weights(cfg, layer, seed=4)
    tables = _tables(cfg, w)
    g = torch.Generator().manual_seed(1)
    h = cfg.hidden_size
    video, audio = torch.randn(18, h, generator=g).to(BF), torch.randn(5, h, generator=g).to(BF)
    refs, caption = torch.randn(8, h, generator=g).to(BF), torch.randn(5, h, generator=g).to(BF)
    hist = tuple(
        tuple(torch.randn(n, 2, 128, generator=g).to(BF) for n in (6, 6, 4, 4)) for _ in range(2)
    )
    pos = _pos(cfg, past=2)
    joint = Kernels(joint_attention=JointAttention.for_numerics(cfg.numerics, backend="golden"))
    a = pro_avatar_block(cfg, w, layer, tables, video, audio, refs, caption, 2, pos, hist)
    b = pro_avatar_block(
        cfg, w, layer, tables, video, audio, refs, caption, 2, pos, hist, kernels=joint
    )
    for x, y in zip(a[:4], b[:4]):
        assert torch.equal(x, y)
    # layer 0: 2 reference images, video, audio, caption; the last layer: video, audio only
    assert joint.joint_attention.calls == (5 if layer == 0 else 2)


def test_mini_block_names_follow_variant_order():
    cfg = tiny_config("avatar-mini")
    w = random_block_weights(cfg, 0, seed=5)
    tables = _tables(cfg, w)
    g = torch.Generator().manual_seed(2)
    h = cfg.hidden_size
    video, audio = torch.randn(18, h, generator=g).to(BF), torch.randn(5, h, generator=g).to(BF)
    refs, caption = torch.randn(8, h, generator=g).to(BF), torch.randn(5, h, generator=g).to(BF)
    pos = _pos(cfg, past=1)
    ahist = (
        (torch.randn(4, 2, 128, generator=g).to(BF), torch.randn(4, 2, 128, generator=g).to(BF)),
    )
    vhist = (
        (torch.randn(6, 2, 128, generator=g).to(BF), torch.randn(6, 2, 128, generator=g).to(BF)),
    )
    joint = Kernels(joint_attention=JointAttention.for_numerics(cfg.numerics, backend="golden"))
    ca = mini_avatar_conditions(cfg, w, 0, tables, caption, audio, refs, ahist, pos)
    cb = mini_avatar_conditions(cfg, w, 0, tables, caption, audio, refs, ahist, pos, kernels=joint)
    assert all(torch.equal(x, y) for x, y in zip(ca[:3], cb[:3]))
    va, _ = mini_avatar_block(cfg, w, tables, video, 2, ca.conditions, vhist, pos)
    vb, _ = mini_avatar_block(cfg, w, tables, video, 2, cb.conditions, vhist, pos, kernels=joint)
    assert torch.equal(va, vb)
    assert GOLDEN.joint_attention is None


# ----------------------------------------------------------------------------- strict FA4 (GPU)

needs_fa4 = pytest.mark.skipif(not fa4_available(), reason="needs CUDA and the FA4 CuTe core")


def _run(q, segs, attn):
    q = q.clone().requires_grad_(True)
    leaves = [
        (n, k.clone().requires_grad_(True), v.clone().requires_grad_(True)) for n, k, v in segs
    ]
    out = attn(q, leaves)
    g = torch.Generator(device="cuda").manual_seed(3)
    out.backward(torch.randn(out.shape, generator=g, device="cuda").to(out.dtype))
    return out.detach(), q.grad, [(k.grad, v.grad) for _, k, v in leaves]


@needs_fa4
@pytest.mark.parametrize("heads", [2, 32])
def test_fa4_segments_batch_rows_repeat(heads):
    q, segs = _segments(PRO.video_kv_order, [96, 33, 54, 54, 25, 77], heads=heads, device="cuda")
    strict = JointAttention.for_numerics(PRO, backend="fa4")
    base = _run(q, segs, strict)
    again = _run(q, segs, strict)
    k, v = concat_segments(segs)
    buf = _run(q, [("video", k, v)], strict)
    assert torch.equal(base[0], again[0]) and torch.equal(base[1], again[1])
    assert torch.equal(base[0], buf[0]) and torch.equal(base[1], buf[1])
    assert torch.equal(torch.cat([g for g, _ in base[2]]), buf[2][0][0])
    for size, slot in ((2, 0), (2, 1), (4, 2)):
        placed = _run(q, segs, JointAttention("fa4", placement=BatchPlacement(size, slot)))
        assert torch.equal(placed[0], base[0]) and torch.equal(placed[1], base[1])
        assert all(torch.equal(a, b) for x, y in zip(placed[2], base[2]) for a, b in zip(x, y))
    sub = _run(q[:5], segs, strict)
    assert torch.equal(sub[0], base[0][:5]) and torch.equal(sub[1], base[1][:5])
    torch.testing.assert_close(base[0], ops.attention(q, k, v), atol=2e-2, rtol=0)


@needs_fa4
def test_fa4_rows_do_not_depend_on_query_count_past_2cta_threshold():
    """FA4 would switch to 2-CTA MMA past 256 query rows; the joint path pins 1-CTA."""
    q, segs = _segments(MINI.video_kv_order, [70, 300, 90, 25, 77], device="cuda")
    g = torch.Generator(device="cpu").manual_seed(8)
    q = torch.randn(400, 2, 128, generator=g).to(BF).cuda()
    strict = JointAttention.for_numerics(MINI, backend="fa4")
    full = _run(q, segs, strict)
    for n in (1, 100, 257):
        sub = _run(q[:n], segs, strict)
        assert torch.equal(sub[0], full[0][:n]) and torch.equal(sub[1], full[1][:n]), n
