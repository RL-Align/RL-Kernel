# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from rl_engine.models.wan import checkpoint_identity as identity
from tools.weights import verify_wan_checkpoint as cli

from .helpers import (
    REPO_ROOT,
    build_tiny_checkpoint,
    recorded_header_bytes,
)
from .stub_hub import StubHub

ORIGINAL_LOADER = identity.load_checkpoint_profile
REAL_13B = "wan2.1-t2v-1.3b"
REAL_5B = "wan2.2-ti2v-5b"


def patch_profile_dispatch(monkeypatch, profile) -> None:
    def loader(checkpoint_id):
        if checkpoint_id == profile.checkpoint_id:
            return profile
        return ORIGINAL_LOADER(checkpoint_id)

    monkeypatch.setattr(identity, "load_checkpoint_profile", loader)


def patch_tiny_profile(monkeypatch, tiny) -> None:
    patch_profile_dispatch(monkeypatch, tiny.profile)


def tiny_contents(tiny) -> dict[tuple[str, str], bytes]:
    return {
        (tiny.profile.hf_repo, shard.relative_to(tiny.root).as_posix()): shard.read_bytes()
        for shard in tiny.shards
    }


def test_remote_metadata_success_all_profiles_and_budget(monkeypatch, capsys):
    with StubHub() as hub:
        monkeypatch.setenv("HF_ENDPOINT", hub.endpoint)
        rc = cli.main(["--profile", "all", "--remote-metadata"])
        output = capsys.readouterr().out
        assert rc == 0, output
        assert output.count("ok=True") == 2
        assert "PASSED fixtures.wan13-short.config_geometry" in output
        assert "PASSED fixtures.wan5-recipe.config_geometry" in output
        # 17 safetensors shards x exactly 2 range requests per shard.
        assert len(hub.range_requests) == 34
        by_repo_path: dict[tuple[str, str], list[tuple[int, int]]] = {}
        for repo, path, start, end in hub.range_requests:
            by_repo_path.setdefault((repo, path), []).append((start, end))
        profiles = {
            ORIGINAL_LOADER(cid).hf_repo: ORIGINAL_LOADER(cid)
            for cid in (REAL_13B, REAL_5B)
        }
        for (repo, path), ranges in by_repo_path.items():
            assert len(ranges) == 2
            assert ranges[0] == (0, 7)
            pin = profiles[repo].files[path]
            assert ranges[1][0] == 0
            assert ranges[1][1] + 1 == 8 + pin.header_bytes
        # No safetensors payload is downloaded without Range and no LFS tokenizer payload.
        for method, path, headers in hub.requests:
            assert method == "GET"
            if path.endswith(".safetensors"):
                assert "Range" in headers, (path, headers)
            assert not path.endswith("spiece.model")
            assert not path.endswith("tokenizer.json")


def test_remote_metadata_rejections(monkeypatch, capsys):
    # Revision mismatch.
    with StubHub() as hub:
        hub.revision_overrides["Wan-AI/Wan2.1-T2V-1.3B-Diffusers"] = "deadbeef"
        monkeypatch.setenv("HF_ENDPOINT", hub.endpoint)
        rc = cli.main(["--profile", REAL_13B, "--remote-metadata"])
        output = capsys.readouterr().out
        assert rc == 1
        assert "FAILED remote.revision" in output

    # Hub tree size mismatch.
    with StubHub() as hub:
        hub.size_overrides["transformer/config.json"] = 1
        monkeypatch.setenv("HF_ENDPOINT", hub.endpoint)
        rc = cli.main(["--profile", REAL_13B, "--remote-metadata"])
        output = capsys.readouterr().out
        assert rc == 1
        assert "FAILED remote.file.transformer/config.json" in output
        assert "Hub tree size mismatch" in output

    # Hub LFS SHA mismatch.
    shard = "transformer/diffusion_pytorch_model-00001-of-00002.safetensors"
    with StubHub() as hub:
        hub.lfs_oid_overrides[shard] = "0" * 64
        monkeypatch.setenv("HF_ENDPOINT", hub.endpoint)
        rc = cli.main(["--profile", REAL_13B, "--remote-metadata"])
        output = capsys.readouterr().out
        assert rc == 1
        assert f"FAILED remote.file.{shard}" in output

    # Header pin mismatch (same-length key rename preserves header length/size).
    profile = ORIGINAL_LOADER(REAL_5B)
    aux_shard = next(
        path for path, pinned in profile.files.items() if pinned.role == "vae_weight"
    )
    raw = recorded_header_bytes(REAL_5B, aux_shard)
    header_bytes = raw[8:]
    header_obj = json.loads(header_bytes.decode("utf-8"))
    key = next(k for k in header_obj if k != "__metadata__")
    replacement = key[:-1] + ("Z" if key[-1] != "Z" else "Y")
    tampered_header = header_bytes.replace(
        ('"' + key + '"').encode(), ('"' + replacement + '"').encode(), 1
    )
    tampered_raw = raw[:8] + tampered_header
    with StubHub() as hub:
        hub.header_overrides[(profile.hf_repo, aux_shard)] = tampered_raw
        monkeypatch.setenv("HF_ENDPOINT", hub.endpoint)
        rc = cli.main(["--profile", REAL_5B, "--remote-metadata"])
        output = capsys.readouterr().out
        assert rc == 1
        assert f"FAILED remote.header.{aux_shard}" in output

    # Wrong licence with a matching SHA pin is rejected by remote semantics.
    readme = (REPO_ROOT / "tests/data/wan/files" / REAL_13B / "README.md").read_bytes()
    altered = readme.replace(b"license: apache-2.0", b"license: mit       ", 1)
    assert len(altered) == len(readme)
    readme_pin = replace(
        profile_13 := ORIGINAL_LOADER(REAL_13B),
        files={
            **profile_13.files,
            "README.md": replace(
                profile_13.files["README.md"],
                size_bytes=len(altered),
                sha256=identity.sha256_hex(altered),
            ),
        },
    )
    patch_profile_dispatch(monkeypatch, readme_pin)
    with StubHub(contents={(profile_13.hf_repo, "README.md"): altered}) as hub:
        monkeypatch.setenv("HF_ENDPOINT", hub.endpoint)
        rc = cli.main(["--profile", REAL_13B, "--remote-metadata"])
        output = capsys.readouterr().out
        assert rc == 1
        assert "FAILED remote.semantics.README.md" in output
    monkeypatch.setattr(identity, "load_checkpoint_profile", ORIGINAL_LOADER)


@pytest.mark.parametrize(
    ("mode", "match"),
    [
        ("429", "HTTP 429"),
        ("500", "HTTP 500"),
        ("416", "HTTP 416"),
        ("200", "200 OK"),
        ("bad_content_range", "Content-Range mismatch"),
        ("short_content_length", "Content-Length"),
        ("gzip", "Content-Encoding"),
    ],
)
def test_remote_metadata_range_protocol_rejections(monkeypatch, capsys, mode, match):
    profile = ORIGINAL_LOADER(REAL_13B)
    first_shard = next(
        path
        for path in sorted(profile.files)
        if path.endswith(".safetensors")
    )
    with StubHub() as hub:
        hub.range_modes[first_shard] = mode
        monkeypatch.setenv("HF_ENDPOINT", hub.endpoint)
        rc = cli.main(["--profile", REAL_13B, "--remote-metadata"])
        captured = capsys.readouterr()
        assert rc == 1
        assert match in (captured.out + captured.err)
        # The client aborts at the first bad range response instead of reading on.
        assert len(hub.range_requests) == 1


def test_remote_metadata_redirect_allowlist(monkeypatch, capsys):
    profile = ORIGINAL_LOADER(REAL_13B)
    shard = next(path for path in sorted(profile.files) if path.endswith(".safetensors"))
    with StubHub() as hub:
        relative = f"/redirected/{profile.hf_repo}/resolve/{profile.revision}/{shard}"
        hub.redirects[shard] = relative
        monkeypatch.setenv("HF_ENDPOINT", hub.endpoint)
        # Same-host redirect is allowed by default.
        rc = cli.main(["--profile", REAL_13B, "--remote-metadata"])
        assert rc == 0, capsys.readouterr().out
    with StubHub() as hub:
        external = (
            f"http://localhost:{hub.port}/redirected/{profile.hf_repo}/resolve/"
            f"{profile.revision}/{shard}"
        )
        hub.redirects[shard] = external
        monkeypatch.setenv("HF_ENDPOINT", hub.endpoint)
        rc = cli.main(["--profile", REAL_13B, "--remote-metadata"])
        captured = capsys.readouterr()
        assert rc == 1
        assert "not in allowlist" in captured.err
        assert not any(path.startswith("/redirected/") for _, path, _ in hub.requests)
    with StubHub() as hub:
        external = (
            f"http://localhost:{hub.port}/redirected/{profile.hf_repo}/resolve/"
            f"{profile.revision}/{shard}"
        )
        hub.redirects[shard] = external
        monkeypatch.setenv("HF_ENDPOINT", hub.endpoint)
        rc = cli.main(
            [
                "--profile",
                REAL_13B,
                "--remote-metadata",
                "--redirect-host-allowlist",
                "localhost",
            ]
        )
        assert rc == 0, capsys.readouterr().out
    with StubHub() as hub:
        hub.redirects[shard] = "http://evil.invalid/file"
        monkeypatch.setenv("HF_ENDPOINT", hub.endpoint)
        rc = cli.main(["--profile", REAL_13B, "--remote-metadata"])
        captured = capsys.readouterr()
        assert rc == 1
        assert "not in allowlist" in captured.err


def test_cli_download_transformer_streaming_and_cleanup(tmp_path, monkeypatch, capsys):
    tiny = build_tiny_checkpoint(tmp_path / "build")
    patch_tiny_profile(monkeypatch, tiny)
    cid = tiny.profile.checkpoint_id
    with StubHub(contents=tiny_contents(tiny)) as hub:
        monkeypatch.setenv("HF_ENDPOINT", hub.endpoint)
        temp_dir = tmp_path / "download"
        rc = cli.main(
            [
                "--profile",
                cid,
                "--download-transformer",
                "--temp-dir",
                str(temp_dir),
                "--print-bf16-digest",
            ]
        )
        output = capsys.readouterr().out
        assert rc == 0, output
        assert f"bf16_tensor_digest={tiny.digest}" in output
        assert list(temp_dir.rglob("*.safetensors")) == []
        assert list(temp_dir.rglob("*.part")) == []
        # Only the two shards were fetched; no repository files were written.
        resolve_requests = [
            path for _, path, _ in hub.requests if "/resolve/" in path
        ]
        assert len(resolve_requests) == len(tiny.shards)
        assert list((REPO_ROOT / "rl_engine").rglob("*.safetensors")) == []
        assert list((REPO_ROOT / "tools").rglob("*.safetensors")) == []

    with StubHub(contents=tiny_contents(tiny)) as hub:
        monkeypatch.setenv("HF_ENDPOINT", hub.endpoint)
        keep_dir = tmp_path / "keep"
        rc = cli.main(
            [
                "--profile",
                cid,
                "--download-transformer",
                "--temp-dir",
                str(keep_dir),
                "--keep-source",
            ]
        )
        assert rc == 0
        kept = sorted(keep_dir.rglob("*.safetensors"))
        assert [path.name for path in kept] == [shard.name for shard in tiny.shards]
        for path in kept:
            rel = f"transformer/{path.name}"
            assert path.stat().st_size == tiny.profile.files[rel].size_bytes
            assert identity.sha256_file(path) == tiny.profile.files[rel].sha256


def test_cli_download_transformer_verify_and_failures(tmp_path, monkeypatch, capsys):
    tiny = build_tiny_checkpoint(tmp_path / "build")
    patch_tiny_profile(monkeypatch, tiny)
    cid = tiny.profile.checkpoint_id
    with StubHub(contents=tiny_contents(tiny)) as hub:
        monkeypatch.setenv("HF_ENDPOINT", hub.endpoint)
        rc = cli.main(
            [
                "--profile",
                cid,
                "--download-transformer",
                "--temp-dir",
                str(tmp_path / "verify_ok"),
                "--verify-bf16-digest",
            ]
        )
        output = capsys.readouterr().out
        assert rc == 0, output
        assert f"bf16_tensor_digest_matched={tiny.digest}" in output

    wrong = build_tiny_checkpoint(tmp_path / "wrong", digest_pin="0" * 64)
    patch_tiny_profile(monkeypatch, wrong)
    with StubHub(contents=tiny_contents(wrong)) as hub:
        monkeypatch.setenv("HF_ENDPOINT", hub.endpoint)
        fail_dir = tmp_path / "verify_wrong"
        rc = cli.main(
            [
                "--profile",
                wrong.profile.checkpoint_id,
                "--download-transformer",
                "--temp-dir",
                str(fail_dir),
                "--verify-bf16-digest",
            ]
        )
        captured = capsys.readouterr()
        assert rc == 1
        assert "mismatch" in (captured.out + captured.err)
        assert list(fail_dir.rglob("*.safetensors")) == []

    unresolved = build_tiny_checkpoint(tmp_path / "unresolved", digest_pin=None)
    patch_tiny_profile(monkeypatch, unresolved)
    with StubHub(contents=tiny_contents(unresolved)) as hub:
        monkeypatch.setenv("HF_ENDPOINT", hub.endpoint)
        unresolved_dir = tmp_path / "download_unresolved"
        rc = cli.main(
            [
                "--profile",
                unresolved.profile.checkpoint_id,
                "--download-transformer",
                "--temp-dir",
                str(unresolved_dir),
                "--verify-bf16-digest",
            ]
        )
        captured = capsys.readouterr()
        assert rc == 1
        assert "unresolved" in captured.err
        assert list(unresolved_dir.rglob("*.safetensors")) == []

    # HTTP failure on the second shard while the first was already removed.
    patch_tiny_profile(monkeypatch, tiny)
    second_rel = tiny.shards[1].relative_to(tiny.root).as_posix()
    with StubHub(contents=tiny_contents(tiny)) as hub:
        hub.download_fail_paths.add(second_rel)
        monkeypatch.setenv("HF_ENDPOINT", hub.endpoint)
        failed_dir = tmp_path / "download_failed"
        rc = cli.main(
            [
                "--profile",
                cid,
                "--download-transformer",
                "--temp-dir",
                str(failed_dir),
                "--print-bf16-digest",
            ]
        )
        captured = capsys.readouterr()
        assert rc == 1
        assert "HTTP 500" in captured.err
        assert list(failed_dir.rglob("*.safetensors")) == []
        assert list(failed_dir.rglob("*.part")) == []

    # Corrupted bytes fail published SHA-256 and clean up.
    first_rel = tiny.shards[0].relative_to(tiny.root).as_posix()
    with StubHub(contents=tiny_contents(tiny)) as hub:
        hub.download_corrupt_paths.add(first_rel)
        monkeypatch.setenv("HF_ENDPOINT", hub.endpoint)
        corrupt_dir = tmp_path / "download_corrupt"
        rc = cli.main(
            [
                "--profile",
                cid,
                "--download-transformer",
                "--temp-dir",
                str(corrupt_dir),
                "--print-bf16-digest",
            ]
        )
        captured = capsys.readouterr()
        assert rc == 1
        assert "SHA-256 mismatch" in captured.err
        assert list(corrupt_dir.rglob("*.safetensors")) == []
        assert list(corrupt_dir.rglob("*.part")) == []

    # Truncated response is rejected and cleaned up.
    with StubHub(contents=tiny_contents(tiny)) as hub:
        hub.download_truncate_paths.add(first_rel)
        monkeypatch.setenv("HF_ENDPOINT", hub.endpoint)
        trunc_dir = tmp_path / "download_trunc"
        rc = cli.main(
            [
                "--profile",
                cid,
                "--download-transformer",
                "--temp-dir",
                str(trunc_dir),
                "--print-bf16-digest",
            ]
        )
        captured = capsys.readouterr()
        assert rc == 1
        assert list(trunc_dir.rglob("*.safetensors")) == []
        assert list(trunc_dir.rglob("*.part")) == []

    # --temp-dir inside the repository is rejected before creating anything.
    inside = REPO_ROOT / "download-temp-should-not-exist"
    rc = cli.main(
        [
            "--profile",
            cid,
            "--download-transformer",
            "--temp-dir",
            str(inside),
        ]
    )
    captured = capsys.readouterr()
    assert rc == 1
    assert "outside the repository" in captured.err
    assert not inside.exists()
