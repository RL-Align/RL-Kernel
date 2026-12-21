# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU tests of the pinned checkpoint identity (RFC #1015 row 01)."""

from __future__ import annotations

import copy
import hashlib
import json
import pathlib

import pytest

from rl_engine.models.vidu_s3 import checkpoint_identity as ci
from rl_engine.models.vidu_s3.config import UPSTREAM_CODE_REVISION, UPSTREAM_WEIGHTS_REVISION


def test_pins_agree_with_config() -> None:
    assert ci.CODE_COMMIT == UPSTREAM_CODE_REVISION
    assert ci.WEIGHTS_REVISION == UPSTREAM_WEIGHTS_REVISION


def test_committed_manifest_is_valid_and_complete() -> None:
    m = ci.load_manifest()
    files = ci.select(m, ci.WEIGHTS_REPO)
    # the pinned revision lists 218 files; the three encoders add the files the CLI loads
    assert len(files) == 218
    assert len(m["files"]) == 218 + 16 + 1 + 7
    comps = ci.components(m)
    for must in (
        "avatar-pro/backbone/bf16",
        "avatar-pro/backbone/quantized",
        "avatar-mini/backbone/bf16",
        "editing-mini/backbone/quantized",
        "lightvae",
        "audio_vae",
    ):
        assert must in comps, must
    # Pro BF16 is the 56-shard 265.6 GB set of the model card (plus its small json files)
    pro = comps["avatar-pro/backbone/bf16"]
    assert 250e9 < pro["bytes"] < 280e9
    # every large file carries a 64-hex SHA-256, every small one a 40-hex git object id
    for f in m["files"]:
        if f.get("sha256"):
            assert len(f["sha256"]) == 64 and set(f["sha256"]) <= set("0123456789abcdef"), f
        else:
            assert len(f["git_oid"]) == 40, f


def test_manifest_holds_no_secret_or_path_shaped_value() -> None:
    text = ci.MANIFEST_PATH.read_text()
    assert "hf_" not in text and "/home/" not in text and "/data/" not in text


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: m.update(schema="other/1"),
        lambda m: m["code"].update(commit="0" * 40),
        lambda m: m["sources"][0].update(revision="0" * 40),
        lambda m: m["files"].append(copy.deepcopy(m["files"][0])),
        lambda m: m["files"][0].update(repo="evil/repo"),
        lambda m: m["files"][0].update(size=-1),
        lambda m: m["files"][0].pop("sha256", None) or m["files"][0].pop("git_oid", None),
    ],
)
def test_manifest_validation_fails_closed(mutate) -> None:  # type: ignore[no-untyped-def]
    m = copy.deepcopy(ci.load_manifest())
    mutate(m)
    with pytest.raises(ci.IdentityError):
        ci.validate_manifest(m)


def _entry(root: pathlib.Path, rel: str, data: bytes, lfs: bool) -> dict[str, object]:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    e: dict[str, object] = {"repo": ci.WEIGHTS_REPO, "path": rel, "size": len(data)}
    if lfs:
        e["sha256"] = hashlib.sha256(data).hexdigest()
    else:
        e["git_oid"] = hashlib.sha1(
            b"blob %d\0" % len(data) + data, usedforsecurity=False
        ).hexdigest()
    return e


def test_verify_tree_detects_every_kind_of_drift(tmp_path: pathlib.Path) -> None:
    entries = [
        _entry(tmp_path, "a/big.safetensors", b"x" * 1000, lfs=True),
        _entry(tmp_path, "a/config.json", b'{"k": 1}\n', lfs=False),
    ]
    ok = ci.verify_tree(tmp_path, entries, hashes=True)
    assert ok["ok"] and ok["checked"] == 2 and ok["bytes"] == 1000 + 9

    # a flipped byte with the same size passes the size check and fails the hash check
    (tmp_path / "a/big.safetensors").write_bytes(b"y" + b"x" * 999)
    assert ci.verify_tree(tmp_path, entries, hashes=False)["ok"]
    bad = ci.verify_tree(tmp_path, entries, hashes=True)
    assert not bad["ok"] and bad["problems"][0].startswith("hash ")

    (tmp_path / "a/big.safetensors").write_bytes(b"x" * 999)
    assert ci.verify_tree(tmp_path, entries, hashes=False)["problems"][0].startswith("size ")

    (tmp_path / "a/config.json").unlink()
    missing = ci.verify_tree(tmp_path, entries, hashes=True)
    assert any(p.startswith("missing ") for p in missing["problems"])

    # extra files are fine: a subset of a bigger tree is verified
    (tmp_path / "a/big.safetensors").write_bytes(b"x" * 1000)
    (tmp_path / "a/other.bin").write_bytes(b"z")
    subset = ci.verify_tree(tmp_path, entries[:1], hashes=True)
    assert subset["ok"] and not subset["problems"]


def test_dest_mapping_for_a_relocated_layout(tmp_path: pathlib.Path) -> None:
    e = _entry(tmp_path, "local/video_vae/Wan2.2_VAE.pth", b"vae", lfs=True)
    e.update(repo="Wan-AI/Wan2.2-TI2V-5B", path="Wan2.2_VAE.pth")
    dest = {("Wan-AI/Wan2.2-TI2V-5B", "Wan2.2_VAE.pth"): "local/video_vae/Wan2.2_VAE.pth"}
    assert ci.verify_tree(tmp_path, [e], hashes=True, dest=dest)["ok"]
    assert not ci.verify_tree(tmp_path, [e], hashes=True)["ok"]


def test_license_gate() -> None:
    rec = ci.license_gate(ci.Territory("sg"))
    assert rec["territory"] == "SG" and rec["excluded_territory"] is False
    refused = ("US", "gb", "KR", "EU", "DE", "FR", "UK", "uk", " uk ", "EL", "PR", "GU", "RE", "AX")
    for code in refused:
        with pytest.raises(ci.LicenseError):
            ci.license_gate(ci.Territory(code))
        rec = ci.license_gate(ci.Territory(code, authorised=True))
        assert rec["excluded_territory"] and rec["separate_written_authorisation"] is True
    for bad in ("", "USA", "1A", " ", "XX", "ZZ", "EN"):
        for authorised in (False, True):  # an unknown code is refused either way
            with pytest.raises(ci.LicenseError):
                ci.license_gate(ci.Territory(bad, authorised=authorised))


def test_territory_aliases_and_lists() -> None:
    assert ci.license_gate(ci.Territory("UK", authorised=True))["territory"] == "GB"
    assert ci.license_gate(ci.Territory("el", authorised=True))["territory"] == "GR"
    assert ci.Territory("uk").excluded and not ci.Territory("ch").excluded
    assert len(ci.ISO_3166_1_ALPHA_2) == 249
    for codes in (ci.EU_MEMBER_STATES, ci.US_TERRITORIES, ci.EU_TERRITORIES):
        assert codes <= ci.ISO_3166_1_ALPHA_2
    assert not set(ci.TERRITORY_ALIASES) & ci.ISO_3166_1_ALPHA_2
    with pytest.raises(ci.LicenseError, match="--authorised"):
        ci.license_gate(ci.Territory("UK"))


def test_require_revisions() -> None:
    ci.require_revisions(ci.CODE_COMMIT, ci.WEIGHTS_REVISION)
    ci.require_revisions()
    with pytest.raises(ci.IdentityError):
        ci.require_revisions(code_commit="8bbc0e7fa769")
    with pytest.raises(ci.IdentityError):
        ci.require_revisions(weights_revision="main")


def test_gate_cli_verify_exit_codes(tmp_path: pathlib.Path) -> None:
    from benchmarks.vidu_s3 import row01_identity_gate as gate

    m = ci.load_manifest()
    small = next(
        f for f in ci.select(m, ci.WEIGHTS_REPO) if f["path"] == "avatar-mini/model_index.json"
    )
    root = tmp_path / "w"
    (root / "avatar-mini").mkdir(parents=True)
    (root / small["path"]).write_bytes(b"x" * small["size"])
    rep = tmp_path / "report.json"
    argv = ["verify", "--root", str(root), "--prefix", "avatar-mini/model_index.json"]
    assert gate.main([*argv, "--report", str(rep)]) == 0  # size only
    assert json.loads(rep.read_text())["ok"] is True
    assert gate.main([*argv, "--hashes"]) == 1  # same size, wrong content
    assert gate.main(["verify", "--root", str(root), "--prefix", "nope/"]) == 2


@pytest.mark.parametrize("missing", ["repo", "path", "size"])
def test_manifest_entry_without_a_field_is_an_identity_error(missing: str) -> None:
    manifest = ci.load_manifest()
    del manifest["files"][0][missing]
    with pytest.raises(ci.IdentityError, match="without repo, path and size"):
        ci.validate_manifest(manifest)
