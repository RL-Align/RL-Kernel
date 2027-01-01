# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import copy
import json
import socket

from rl_engine.models.wan import checkpoint_identity as identity
from tools.weights import verify_wan_checkpoint as cli

from .helpers import PROFILES, recorded_header_bytes, write_tiny_snapshot
from .stub_hub import StubHub

REAL_13B = "wan2.1-t2v-1.3b"
SHARD_13B = "transformer/diffusion_pytorch_model-00001-of-00002.safetensors"


def test_cli_root_and_wrong_bf16_pin(tmp_path, monkeypatch, capsys):
    tiny = write_tiny_snapshot(tmp_path)
    monkeypatch.setattr(identity, "MANIFEST_PATH", tiny["manifest"])
    assert cli.main(["--root", str(tiny["root"]), "--profile", "tiny"]) == 0
    output = capsys.readouterr().out
    assert "snapshot ok" in output
    assert "bf16_sha256" in output

    document = copy.deepcopy(tiny["document"])
    document["checkpoints"]["tiny"]["bf16_sha256"] = "0" * 64
    tiny["manifest"].write_text(json.dumps(document))
    for extra in ([], ["--require-bf16-digest"]):
        assert cli.main(["--root", str(tiny["root"]), "--profile", "tiny", *extra]) == 1
        error = capsys.readouterr().err
        assert "bf16_sha256" in error
        assert "is not pinned" not in error


def _resolve_redirect(hub: StubHub, path: str, repo: str, rev: str) -> str:
    return f"http://us.aws.cdn.hf.co:{hub.port}/redirected/{repo}/resolve/{rev}/{path}"


def test_remote_metadata_default_hub_path_and_cdn_redirect(monkeypatch, capsys):
    monkeypatch.setenv("no_proxy", "*")
    monkeypatch.setattr(cli, "PROFILES", PROFILES)
    original = socket.getaddrinfo

    def fake_getaddrinfo(host, port, *args, **kwargs):
        if host == "us.aws.cdn.hf.co":
            host = "127.0.0.1"
        return original(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    profile = identity.load_checkpoint_profile(REAL_13B)
    with StubHub() as hub:
        hub.redirects[SHARD_13B] = _resolve_redirect(
            hub, SHARD_13B, profile["hf_repo"], profile["revision"]
        )
        monkeypatch.setenv("HF_ENDPOINT", hub.endpoint)
        assert cli.main(["--remote-metadata"]) == 0
    output = capsys.readouterr().out
    assert output.count("remote metadata ok") == 2
    assert output.count("payload bytes not verified") == 2
    assert len(hub.range_requests) == 34
    for method, path, headers in hub.requests:
        assert method == "GET"
        if path.split("?")[0].endswith(".safetensors"):
            assert "Range" in {key.title(): value for key, value in headers.items()}
        assert not path.endswith("spiece.model")
        assert not path.endswith("tokenizer.json")
        assert not path.endswith("tokenizer/special_tokens_map.json")
    assert any(
        headers.get("Host", "").startswith("us.aws.cdn.hf.co")
        for _, path, headers in hub.requests
        if "/redirected/" in path
    )
    resolved = {path.split("?")[0] for _, path, _ in hub.requests}
    assert (
        f"/{profile['hf_repo']}/resolve/{profile['revision']}/transformer/config.json" in resolved
    )
    assert any(path.endswith("vae/config.json") for path in resolved)


def test_remote_metadata_rejects_bad_revision_sha_size_and_header(monkeypatch, capsys):
    monkeypatch.setenv("no_proxy", "*")
    profile = identity.load_checkpoint_profile(REAL_13B)
    repo = profile["hf_repo"]

    with StubHub() as hub:
        hub.revision_overrides[repo] = "0" * 40
        monkeypatch.setenv("HF_ENDPOINT", hub.endpoint)
        assert cli.main(["--remote-metadata", "--profile", REAL_13B]) == 1
        assert "revision" in capsys.readouterr().err

    with StubHub() as hub:
        hub.lfs_oid_overrides[SHARD_13B] = "0" * 64
        monkeypatch.setenv("HF_ENDPOINT", hub.endpoint)
        assert cli.main(["--remote-metadata", "--profile", REAL_13B]) == 1
        assert "LFS" in capsys.readouterr().err

    with StubHub() as hub:
        hub.size_overrides["transformer/config.json"] = 1
        monkeypatch.setenv("HF_ENDPOINT", hub.endpoint)
        assert cli.main(["--remote-metadata", "--profile", REAL_13B]) == 1
        assert "Hub size" in capsys.readouterr().err

    raw = recorded_header_bytes(REAL_13B, SHARD_13B)
    parsed = json.loads(raw[8:].decode())
    key = next(name for name in parsed if name != "__metadata__")
    replacement = key[:-1] + ("Z" if key[-1] != "Z" else "Y")
    tampered = raw.replace(f'"{key}"'.encode(), f'"{replacement}"'.encode(), 1)
    with StubHub() as hub:
        hub.header_overrides[(repo, SHARD_13B)] = tampered
        monkeypatch.setenv("HF_ENDPOINT", hub.endpoint)
        assert cli.main(["--remote-metadata", "--profile", REAL_13B]) == 1
        assert "header pin mismatch" in capsys.readouterr().err
