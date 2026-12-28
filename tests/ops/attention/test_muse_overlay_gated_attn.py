# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU-side dispatch of the Muse overlay op ``gated_attn``: RL_KERNEL_MUSE_OVERLAY=1 selects the
overlay entry points, the default selects the reference ones, and the readback names the op."""

from __future__ import annotations

import pytest
import torch

from rl_engine.ops import muse_overlay
from rl_engine.ops.attention import gated_attention as ga

ENTRIES = ("forward", "backward")


class _FakeC:
    def __init__(self, build_id=muse_overlay.GATED_ATTN.build_id, overlay=True):
        for e in ENTRIES:
            setattr(self, f"gated_attention_{e}", f"ref:{e}")
            if overlay:
                setattr(self, f"gated_attention_ov_attn_{e}", f"ov:{e}")
        if overlay:
            self.gated_attention_ov_attn_build_id = lambda: build_id


@pytest.fixture
def fake_c(monkeypatch):
    ext = _FakeC()
    monkeypatch.setattr(ga, "_cuda", lambda: ext)
    monkeypatch.setattr(muse_overlay, "_checked", set())
    monkeypatch.setattr(muse_overlay, "_announced", set())
    monkeypatch.setattr(muse_overlay, "_counts", {})
    monkeypatch.delenv(muse_overlay.OVERLAY_ENV, raising=False)
    monkeypatch.delenv(muse_overlay.OVERLAY_OPS_ENV, raising=False)
    return ext


@pytest.mark.parametrize("path", ["decode", "prefill", "train"])
def test_default_off_selects_reference(fake_c, path):
    for e in ENTRIES:
        assert ga._cuda_entry(e, path) == f"ref:{e}"
    assert muse_overlay.kernel_ids(backend="cuda") == ()
    assert muse_overlay.ran() == ()


@pytest.mark.parametrize("path", ["decode", "prefill", "train"])
def test_switch_selects_overlay(fake_c, monkeypatch, capsys, path):
    monkeypatch.setenv(muse_overlay.OVERLAY_ENV, "1")
    for e in ENTRIES:
        assert ga._cuda_entry(e, path) == f"ov:{e}"
    ga._cuda_entry("forward", path)
    err = capsys.readouterr().err
    assert err.count("[rlk-muse-overlay]") == 1  # once per process and path
    assert f"op=gated_attn path={path} commit={muse_overlay.GATED_ATTN.commit}" in err
    assert "rlk_gated_attention_ov_attn::" in err
    assert muse_overlay.ran() == (("gated_attn", path),)
    (kid,) = [k for k in muse_overlay.kernel_ids(backend="cuda") if ".gated_attn@" in k]
    assert kid.startswith("muse_overlay.gated_attn@6ceb637ed{decode,prefill,train}[")
    assert muse_overlay.kernel_ids(backend="triton") == ()


def test_ops_list_turns_paths_back_to_reference(fake_c, monkeypatch):
    monkeypatch.setenv(muse_overlay.OVERLAY_ENV, "1")
    monkeypatch.setenv(muse_overlay.OVERLAY_OPS_ENV, "gated_attn.decode")
    assert ga._cuda_entry("forward", "decode") == "ov:forward"
    assert ga._cuda_entry("forward", "prefill") == "ref:forward"
    assert ga._cuda_entry("backward", "train") == "ref:backward"
    (kid,) = muse_overlay.kernel_ids()
    assert "{decode}[" in kid and muse_overlay.GATED_ATTN.symbols["decode"][0] in kid
    monkeypatch.setenv(muse_overlay.OVERLAY_OPS_ENV, "res_f1,lmhead_logp")
    assert ga._cuda_entry("forward", "decode") == "ref:forward"
    monkeypatch.setenv(muse_overlay.OVERLAY_OPS_ENV, "some_other_op_only")
    with pytest.raises(ValueError, match="known entries"):
        ga._cuda_entry("forward", "decode")


def test_overlay_fails_closed_without_its_build(monkeypatch):
    monkeypatch.setattr(muse_overlay, "_checked", set())
    monkeypatch.setenv(muse_overlay.OVERLAY_ENV, "1")
    monkeypatch.delenv(muse_overlay.OVERLAY_OPS_ENV, raising=False)
    monkeypatch.setattr(ga, "_cuda", lambda: _FakeC(overlay=False))
    with pytest.raises(RuntimeError, match="lacks"):
        ga._cuda_entry("forward", "decode")
    monkeypatch.setattr(ga, "_cuda", lambda: _FakeC(build_id="gated_attn@x;sm90a=0"))
    with pytest.raises(RuntimeError, match="reports build"):
        ga._cuda_entry("forward", "decode")


def test_built_extension_carries_both_kernels():
    ext = pytest.importorskip("rl_engine._C")
    for e in ENTRIES:
        assert callable(getattr(ext, f"gated_attention_{e}"))
        assert callable(getattr(ext, f"gated_attention_ov_attn_{e}"))
    assert ext.gated_attention_ov_attn_build_id() == muse_overlay.GATED_ATTN.build_id


# SM100 build: gated_attention_sm100.cuh against the mma.sync kernels of the reference op.
def _sm100_ext():
    from rl_engine.backends.extension import sm100_build

    if not torch.cuda.is_available() or not sm100_build():
        pytest.skip("needs a B200 and a KERNEL_ALIGN_SM100=1 build")
    return pytest.importorskip("rl_engine._C")


def _bf16(g, *shape, norm=None):
    x = torch.randn(*shape, device="cuda", generator=g)
    if norm is not None:
        x = x * norm / x.square().mean(-1, keepdim=True).sqrt()
    return x.bfloat16()


def _i32(values):
    return torch.tensor(values, dtype=torch.int32, device="cuda")


def _assert_same_bytes(got, want):
    for a, b in zip(got, want, strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


_SCALES = (ga.SCALE_LOG2, ga.LOG2E)


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("heads", [(32, 2), (16, 1), (4, 1)])
@pytest.mark.parametrize("lens", [[1], [65, 0, 127], [513, 40], [2300, 300], [37] * 40])
def test_sm100_train_matches_mma_sync(lens, heads, local):
    ext, (hq, hk), t = _sm100_ext(), heads, sum(lens)
    g = torch.Generator("cuda").manual_seed(t)
    q, k = _bf16(g, t, hq, 128, norm=3.87), _bf16(g, t, hk, 128, norm=1.0)
    v, gate, dy = _bf16(g, t, hk, 128), _bf16(g, t, hq * 128), _bf16(g, t, hq * 128)
    v[::7] *= 1e30  # quotients outside the range of the fast division
    cu = _i32([0, *torch.tensor(lens).cumsum(0).tolist()])
    fwd = (q, k, v, gate, cu, cu.diff(), cu[:-1], None, None, max(lens), max(lens), False, True)
    ref = ext.gated_attention_forward(*fwd, *_SCALES, local)
    got = ext.gated_attention_ov_attn_forward(*fwd, *_SCALES, local)
    _assert_same_bytes(got, ref)
    bwd = (dy, q, k, v, gate, ref[1], ref[2], cu, max(lens), ga.SCALE_LOG2, ga.SM_SCALE, ga.LOG2E)
    _assert_same_bytes(
        ext.gated_attention_ov_attn_backward(*bwd, local),
        ext.gated_attention_backward(*bwd, local),
    )


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize(
    "batch, kv_lens, capacity",
    [
        (1, [400], 41000),
        (3, [1, 511, 512], 0),
        (64, [513, 0, 1100, 30], 41000),
        (200, [2049, 5000], 0),
        (1500, [1, 600, 30], 0),
    ],
)
def test_sm100_decode_matches_mma_sync(batch, kv_lens, capacity, local):
    ext = _sm100_ext()
    lens = [kv_lens[i % len(kv_lens)] for i in range(batch)]
    pages = [(n + 15) // 16 for n in lens]
    g = torch.Generator("cuda").manual_seed(batch)
    k = _bf16(g, sum(pages) + 1, 16, 2, 128, norm=1.0)
    v = _bf16(g, sum(pages) + 1, 16, 2, 128)
    order = torch.randperm(sum(pages), device="cuda", generator=g).int().split(pages)
    table = torch.full((batch, max(pages) + 1), 2**30, dtype=torch.int32, device="cuda")
    for i, (n, own) in enumerate(zip(lens, order, strict=True)):
        table[i, : pages[i]] = own
        if n % 16:  # what a page holds past the end of its sequence must not matter
            k[own[-1].item(), n % 16 :] = float("nan")
            v[own[-1].item(), n % 16 :] = float("nan")
    q, gate = _bf16(g, batch, 32, 128, norm=3.87), _bf16(g, batch, 32 * 128)
    cu, one = _i32(range(batch + 1)), _i32(range(batch))
    args = (q, k, v, gate, cu, _i32(lens), None, table, one, 1, max(capacity, *lens), True, False)
    ref = ext.gated_attention_forward(*args, *_SCALES, local)[0]
    assert ref.isfinite().all()
    _assert_same_bytes([ext.gated_attention_ov_attn_forward(*args, *_SCALES, local)[0]], [ref])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(3):  # back to back launches overlap their set-up
            out = ext.gated_attention_ov_attn_forward(*args, *_SCALES, local)[0]
    for _ in range(2):
        out.zero_()
        graph.replay()
        _assert_same_bytes([out], [ref])
