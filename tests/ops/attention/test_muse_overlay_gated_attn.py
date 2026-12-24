# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU-side dispatch of the Muse overlay op ``gated_attn``: RL_KERNEL_MUSE_OVERLAY=1 selects the
overlay entry points, the default selects the reference ones, and the readback names the op."""

from __future__ import annotations

import pytest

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
    assert "{decode}[" in kid and "fwd_split_partial_kernel" in kid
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
