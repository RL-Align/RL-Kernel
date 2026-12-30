# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 05: strict BF16 vs performance profiles, fail-closed selection (CPU)."""

from __future__ import annotations

import json

import pytest

from rl_engine.models.vidu_s3 import profile as P
from rl_engine.models.vidu_s3.fingerprint import BACKBONES, REFINERS


def _ckpt(root, rel: str, backend: str, scaled: bool, shards: bool = True):
    d = root / rel
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({"gemm_backend": backend}))
    wm = {"vidu_blocks.0.self_attention.x_qkv.weight": "a.safetensors"}
    if scaled:
        wm["vidu_blocks.0.self_attention.x_qkv.weight_scale"] = "a.safetensors"
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))
    if shards:
        (d / "a.safetensors").write_bytes(b"")
    return d


def test_default_is_strict_and_applies_to_every_component():
    for c in BACKBONES:
        assert P.select_profile(c).profile.name == P.STRICT
    assert P.PROFILES[P.STRICT].strict and not P.PROFILES["released_w4a8"].strict


def test_unknown_names_and_misapplied_profiles_raise():
    with pytest.raises(P.ProfileError):
        P.select_profile("avatar-mini", "w4a8")
    with pytest.raises(P.ProfileError):
        P.select_profile("avatar-mini", "released_w4a8")  # Pro only
    with pytest.raises(P.ProfileError):
        P.select_profile("avatar-pro", "released_int8")
    with pytest.raises(P.ProfileError):
        P.select_profile("not-a-model")
    assert P.select_profile("avatar-pro", "released_w4a8").profile.gemm == "w4a8"
    assert P.default_for_released("refiner-avatar") == "released_int8"
    assert P.default_for_released("editing-pro") == "released_w4a8"


def test_strict_refiner_is_blocked_and_the_block_follows_the_published_files(tmp_path):
    for r in REFINERS:
        with pytest.raises(P.ProfileBlocked):
            P.select_profile(r)  # no root: known unpublished
        task = r.split("-", 1)[1]
        (tmp_path / "refiner" / task / "bf16").mkdir(parents=True)
        (tmp_path / "refiner" / task / "bf16" / "README.md").write_text("not published")
        _ckpt(tmp_path, f"refiner/{task}/quantized", "int8", True)
        with pytest.raises(P.ProfileBlocked):
            P.select_profile(r, root=tmp_path)
        assert P.select_profile(r, "released_int8", root=tmp_path).directory.name == "quantized"
    # once a BF16 refiner export exists the block lifts, and only for a real BF16 export
    (tmp_path / "refiner/avatar/bf16/README.md").unlink()
    _ckpt(tmp_path, "refiner/avatar/bf16", "bf16", False)
    assert P.select_profile("refiner-avatar", root=tmp_path).directory.name == "bf16"


def test_checkpoint_precision_refuses_disagreeing_exports(tmp_path):
    assert P.checkpoint_precision(_ckpt(tmp_path, "a", "bf16", False)) == "bf16"
    assert P.checkpoint_precision(_ckpt(tmp_path, "b", "w4a8", True)) == "w4a8"
    with pytest.raises(P.ProfileError):
        P.checkpoint_precision(_ckpt(tmp_path, "c", "bf16", True))  # scales under a bf16 config
    with pytest.raises(P.ProfileError):
        P.checkpoint_precision(_ckpt(tmp_path, "d", "int8", False))  # int8 config, no scales
    with pytest.raises(P.ProfileError):
        P.checkpoint_precision(_ckpt(tmp_path, "e", "fp8", False))


def test_strict_selection_with_root_refuses_a_quantized_export_in_the_bf16_slot(tmp_path):
    _ckpt(tmp_path, "avatar-mini/backbone/bf16", "int8", True)  # mislabelled export
    _ckpt(tmp_path, "avatar-mini/backbone/quantized", "int8", True)
    with pytest.raises(P.ProfileError):
        P.select_profile("avatar-mini", root=tmp_path)


def test_runtime_check_strict_rejects_everything_off_the_allow_list():
    ok = P.check_runtime(P.STRICT, attention=["fa4", "eager"])
    assert ok == []
    assert any("sage_sm90" in m for m in P.check_runtime(P.STRICT, attention=["sage_sm90"]))
    assert any("not allowed" in m for m in P.check_runtime(P.STRICT, attention=["new_backend"]))
    assert any("GEMM" in m for m in P.check_runtime(P.STRICT, gemm="int8"))
    assert any("MoE" in m for m in P.check_runtime(P.STRICT, moe="w4a8"))
    assert any("collectives" in m for m in P.check_runtime(P.STRICT, collectives="quantized"))
    assert any("fallback" in m for m in P.check_runtime(P.STRICT, fallbacks=2))
    assert any("checkpoint" in m for m in P.check_runtime(P.STRICT, checkpoint="w4a8"))
    with pytest.raises(P.ProfileError):
        P.require(P.STRICT, attention=["sage_sm90"])
    for check in (P.check_runtime, P.require):
        with pytest.raises(P.ProfileError, match="unknown profile"):
            check("released_w8a8")


def test_performance_profile_allows_sage_but_not_bf16_gemm():
    kw = dict(gemm="w4a8", moe="w4a8", checkpoint="w4a8", collectives="quantized")
    assert P.check_runtime("released_w4a8", attention=["sage_sm90"], **kw) == []
    bad = P.check_runtime("released_w4a8", attention=["sage_sm90"], **{**kw, "gemm": "bf16"})
    assert len(bad) == 1 and "GEMM" in bad[0]


def test_released_attention_table():
    assert P.released_attention((9, 0)) == "sageattn_qk_int8_pv_fp8_cuda_sm90"
    assert P.released_attention((10, 0)) == "flash_attn_func"
    assert P.released_attention((12, 0)) == "sageattn_qk_int8_pv_fp8_cuda"
    assert P.attention_label("flash_attn_func") == "flash"
    with pytest.raises(P.ProfileError):
        P.released_attention((7, 5))


def test_describe_is_json_and_covers_every_profile():
    doc = json.loads(json.dumps(P.describe()))
    assert {d["name"] for d in doc} == set(P.PROFILES)


def test_the_gate_checks_a_published_refiner_export(tmp_path):
    from benchmarks.vidu_s3 import row05_profile_gate as G

    def flag(root):
        c = G.Checks()
        G.real_root(c, root)
        return {r["name"]: r["pass"] for r in c.rows}[
            "refiner-avatar.strict_resolves_to_bf16_export"
        ]

    _ckpt(tmp_path, "refiner/avatar/bf16", "bf16", False)
    assert flag(tmp_path)
