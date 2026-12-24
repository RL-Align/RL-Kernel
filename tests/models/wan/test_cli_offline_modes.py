# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import json

import pytest

from rl_engine.models.wan import checkpoint_identity as identity
from rl_engine.models.wan import fixtures as wan_fixtures
from tools.weights import verify_wan_checkpoint as cli

from .helpers import build_tiny_checkpoint, make_sparse_snapshot

ORIGINAL_LOADER = identity.load_checkpoint_profile


def patch_tiny_profile(monkeypatch, tiny) -> None:
    def loader(checkpoint_id):
        if checkpoint_id == tiny.profile.checkpoint_id:
            return tiny.profile
        return ORIGINAL_LOADER(checkpoint_id)

    monkeypatch.setattr(identity, "load_checkpoint_profile", loader)


def test_cli_root_offline_modes(tmp_path, monkeypatch, capsys):
    cid = "wan2.1-t2v-1.3b"
    root, _ = make_sparse_snapshot(tmp_path / "snap", cid, full_repo=False)

    def forbidden_client(*args, **kwargs):
        raise AssertionError("offline --root mode must not construct an HTTP client")

    monkeypatch.setattr(cli, "SafeHttpClient", forbidden_client)
    rc = cli.main(
        ["--profile", cid, "--root", str(root), "--metadata-only"]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "ok=True" in out
    assert "fixtures.wan13-short.temporal" in out

    full_root, _ = make_sparse_snapshot(
        tmp_path / "full", cid, full_repo=True
    )
    assert cli.main(
        ["--profile", cid, "--root", str(full_root), "--scope", "full-repo", "--metadata-only"]
    ) == 0


def test_cli_argument_errors(tmp_path):
    cid = "wan2.1-t2v-1.3b"
    root, _ = make_sparse_snapshot(tmp_path / "snap", cid, full_repo=False)
    bad_invocations = [
        ["--profile", "all", "--root", str(root)],
        ["--profile", cid, "--root", str(root), "--metadata-only", "--print-bf16-digest"],
        ["--profile", cid, "--root", str(root), "--metadata-only", "--verify-bf16-digest"],
        ["--profile", cid, "--root", str(root), "--include-auxiliary-weights"],
        ["--profile", cid, "--root", str(root), "--temp-dir", str(tmp_path / "tmp")],
        ["--profile", cid, "--root", str(root), "--keep-source"],
        ["--profile", cid],
        ["--profile", cid, "--remote-metadata", "--scope", "full-repo"],
        ["--profile", cid, "--remote-metadata", "--print-bf16-digest"],
        ["--profile", cid, "--download-transformer", "--scope", "full-repo"],
        ["--profile", cid, "--print-manifest-summary", "--scope", "full-repo"],
        ["--root", str(root), "--remote-metadata"],
    ]
    for argv in bad_invocations:
        with pytest.raises(SystemExit) as excinfo:
            cli.main(argv)
        assert excinfo.value.code == 2


def test_cli_print_manifest_summary_golden(capsys):
    rc = cli.main(["--profile", "all", "--print-manifest-summary"])
    assert rc == 0
    output = capsys.readouterr().out
    # Fixture literals are still proposed pending owner confirmation, so the
    # summary must match the currently stored identity rather than freezing it.
    stored_fixture_identity = json.loads(wan_fixtures.FIXTURES_PATH.read_text())[
        "fixture_identity_sha256"
    ]
    expected = [
        {
            "bf16_tensor_digest": None,
            "checkpoint_id": "wan2.1-t2v-1.3b",
            "files": 20,
            "fixture_identity_sha256": stored_fixture_identity,
            "license": "Apache-2.0",
            "revision": "0fad780a534b6463e45facd96134c9f345acfa5b",
            "tensor_count": 825,
        },
        {
            "bf16_tensor_digest": None,
            "checkpoint_id": "wan2.2-ti2v-5b",
            "files": 21,
            "fixture_identity_sha256": stored_fixture_identity,
            "license": "Apache-2.0",
            "revision": "b8fff7315c768468a5333511427288870b2e9635",
            "tensor_count": 825,
        },
    ]
    assert output == json.dumps(expected, sort_keys=True, indent=2, ensure_ascii=True) + "\n"
    capsys.readouterr()
    single_rc = cli.main(["--profile", "wan2.1-t2v-1.3b", "--print-manifest-summary"])
    assert single_rc == 0
    assert json.loads(capsys.readouterr().out) == expected[0]


def test_cli_fixture_tamper_fails_verification_but_not_summary(tmp_path, monkeypatch, capsys):
    cid = "wan2.1-t2v-1.3b"
    root, _ = make_sparse_snapshot(tmp_path / "snap", cid, full_repo=False)
    document = json.loads(wan_fixtures.FIXTURES_PATH.read_text())
    document["fixtures"]["wan13-short"]["prompt"] = "Tampered prompt."
    tampered = tmp_path / "phase_a_fixtures.json"
    tampered.write_text(json.dumps(document, sort_keys=True))
    monkeypatch.setattr(wan_fixtures, "FIXTURES_PATH", tampered)
    stored_identity = document["fixture_identity_sha256"]
    assert cli.main(["--profile", cid, "--root", str(root), "--metadata-only"]) == 1
    assert "fixtures.load" in capsys.readouterr().out
    # Summary only prints stored summary fields; it does not replace verification.
    assert cli.main(["--profile", cid, "--print-manifest-summary"]) == 0
    assert stored_identity in capsys.readouterr().out


def test_cli_digest_flags_with_synthetic_profile(tmp_path, monkeypatch, capsys):
    tiny = build_tiny_checkpoint(tmp_path)
    patch_tiny_profile(monkeypatch, tiny)
    cid = tiny.profile.checkpoint_id
    rc = cli.main(["--profile", cid, "--root", str(tiny.root), "--print-bf16-digest"])
    out = capsys.readouterr().out
    assert rc == 0
    assert f"bf16_tensor_digest={tiny.digest}" in out

    rc = cli.main(["--profile", cid, "--root", str(tiny.root), "--verify-bf16-digest"])
    out = capsys.readouterr().out
    assert rc == 0
    assert f"bf16_tensor_digest_matched={tiny.digest}" in out

    wrong = build_tiny_checkpoint(tmp_path / "wrong", digest_pin="0" * 64)
    patch_tiny_profile(monkeypatch, wrong)
    rc = cli.main(
        [
            "--profile",
            wrong.profile.checkpoint_id,
            "--root",
            str(wrong.root),
            "--verify-bf16-digest",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 1
    assert "mismatch" in (captured.out + captured.err)

    unresolved = build_tiny_checkpoint(tmp_path / "unresolved", digest_pin=None)
    patch_tiny_profile(monkeypatch, unresolved)
    rc = cli.main(
        [
            "--profile",
            unresolved.profile.checkpoint_id,
            "--root",
            str(unresolved.root),
            "--print-bf16-digest",
        ]
    )
    assert rc == 0
    assert unresolved.digest in capsys.readouterr().out
    rc = cli.main(
        [
            "--profile",
            unresolved.profile.checkpoint_id,
            "--root",
            str(unresolved.root),
            "--verify-bf16-digest",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 1
    assert "unresolved" in captured.err

    # Missing complete source shards fail before any digest work.
    missing_shard = tmp_path / "missing_shard"
    wrong_again = build_tiny_checkpoint(missing_shard, digest_pin="computed")
    patch_tiny_profile(monkeypatch, wrong_again)
    wrong_again.shards[-1].unlink()
    rc = cli.main(
        [
            "--profile",
            wrong_again.profile.checkpoint_id,
            "--root",
            str(wrong_again.root),
            "--verify-bf16-digest",
        ]
    )
    assert rc == 1

    corrupt = build_tiny_checkpoint(tmp_path / "corrupt", digest_pin="computed")
    patch_tiny_profile(monkeypatch, corrupt)
    shard_bytes = bytearray(corrupt.shards[0].read_bytes())
    shard_bytes[-1] ^= 0xFF
    corrupt.shards[0].write_bytes(bytes(shard_bytes))
    rc = cli.main(["--profile", corrupt.profile.checkpoint_id, "--root", str(corrupt.root)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "FAILED payload." in out
