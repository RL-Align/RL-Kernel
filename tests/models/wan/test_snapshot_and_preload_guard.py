# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from rl_engine.models.wan import (
    CheckpointIdentityError,
    preload_guard,
    verify_snapshot,
)
from rl_engine.models.wan import checkpoint_identity as identity
from rl_engine.models.wan import fixtures as wan_fixtures

from .helpers import (
    DATA_DIR,
    build_tiny_checkpoint,
    load_real_headers,
    make_sparse_snapshot,
    real_json,
)

ORIGINAL_LOADER = identity.load_checkpoint_profile


def patch_tiny_profile(monkeypatch, tiny) -> None:
    def loader(checkpoint_id):
        if checkpoint_id == tiny.profile.checkpoint_id:
            return tiny.profile
        return ORIGINAL_LOADER(checkpoint_id)

    monkeypatch.setattr(identity, "load_checkpoint_profile", loader)


def check_status(report, name: str) -> str:
    for check in report.checks:
        if check.name == name:
            return check.status
    raise AssertionError(f"check {name!r} not found")


def failed_names(report) -> list[str]:
    return [check.name for check in report.checks if check.status == "failed"]


def test_transformer_scope_minimal_and_optional_files(tmp_path):
    for cid in ("wan2.1-t2v-1.3b", "wan2.2-ti2v-5b"):
        root, _ = make_sparse_snapshot(tmp_path / cid / "minimal", cid, full_repo=False)
        report = verify_snapshot(
            root, checkpoint_id=cid, scope="transformer", verify_content=False
        )
        assert report.ok, failed_names(report)
        assert report.mode == "metadata-only"
        assert check_status(report, "manifest.bf16_digest_pin") == "skipped"
        assert check_status(report, "fixtures.identity_sha256") == "passed"
        assert check_status(report, "fixtures.wan13-short.temporal") == "passed"
        assert check_status(report, "fixtures.wan13-short.config_geometry") == "skipped"
        transformer_shard = next(
            path for path in (root / "transformer").glob("*.safetensors")
        )
        rel = transformer_shard.relative_to(root).as_posix()
        assert check_status(report, f"payload.{rel}.sha256") == "skipped"
        assert report.digests == {}

        # Optional files present are size/SHA/semantics/header validated.
        full_root, _ = make_sparse_snapshot(
            tmp_path / cid / "optional", cid, full_repo=True
        )
        report_optional = verify_snapshot(
            full_root, checkpoint_id=cid, scope="transformer", verify_content=False
        )
        assert report_optional.ok, failed_names(report_optional)
        assert check_status(report_optional, "license.README.md") == "passed"
        assert check_status(report_optional, "config.model_index.json") == "passed"
        vae_header = next(
            path
            for path, pinned in ORIGINAL_LOADER(cid).files.items()
            if pinned.role == "vae_weight"
        )
        assert check_status(report_optional, f"header.{vae_header}") == "passed"
        target_fixture = "wan13-short" if cid == "wan2.1-t2v-1.3b" else "wan5-recipe"
        assert (
            check_status(report_optional, f"fixtures.{target_fixture}.config_geometry")
            == "passed"
        )

        # Optional wrong size fails; optional missing README alone still passes.
        bad_root, _ = make_sparse_snapshot(
            tmp_path / cid / "bad_optional", cid, full_repo=True
        )
        readme = bad_root / "README.md"
        readme.write_bytes(readme.read_bytes()[:-1])
        report_bad = verify_snapshot(
            bad_root, checkpoint_id=cid, scope="transformer", verify_content=False
        )
        assert not report_bad.ok
        assert check_status(report_bad, "file.README.md.size") == "failed"
        assert "payload.stage" in failed_names(report_bad) or check_status(
            report_bad, "payload.stage"
        ) == "skipped"


def test_full_repo_scope_and_payload_hash_matrix(tmp_path, monkeypatch):
    for cid in ("wan2.1-t2v-1.3b", "wan2.2-ti2v-5b"):
        root, profile = make_sparse_snapshot(
            tmp_path / cid / "full", cid, full_repo=True
        )
        report = verify_snapshot(
            root, checkpoint_id=cid, scope="full-repo", verify_content=False
        )
        assert report.ok, failed_names(report)
        assert report.scope == "full-repo"
        assert report.mode == "metadata-only"
        aux_shards = sorted(
            path
            for path, pinned in profile.files.items()
            if pinned.role in {"vae_weight", "text_encoder_weight"}
        )
        for shard in aux_shards:
            assert check_status(report, f"header.{shard}") == "passed"
            assert check_status(report, f"payload.{shard}.sha256") == "skipped"
        assert any(
            check.name.startswith("payload.") and check.status == "skipped"
            for check in report.checks
        )
        assert all(
            check.status != "failed" for check in report.checks
        )

        calls: list[str] = []

        def fake_sha256_file(
            path: Path, root=root, calls=calls, profile=profile
        ) -> str:
            rel = path.relative_to(root).as_posix()
            calls.append(rel)
            return profile.files[rel].sha256

        monkeypatch.setattr(identity, "sha256_file", fake_sha256_file)
        calls.clear()
        content_report = verify_snapshot(
            root,
            checkpoint_id=cid,
            scope="full-repo",
            verify_content=True,
            include_auxiliary_weights=False,
        )
        assert content_report.ok, failed_names(content_report)
        transformer_shards = sorted(
            path
            for path, pinned in profile.files.items()
            if pinned.role == "transformer_weight"
        )
        assert sorted(calls) == transformer_shards

        calls.clear()
        aux_report = verify_snapshot(
            root,
            checkpoint_id=cid,
            scope="full-repo",
            verify_content=True,
            include_auxiliary_weights=True,
        )
        assert aux_report.ok, failed_names(aux_report)
        lfs_paths = sorted(
            path
            for path, pinned in profile.files.items()
            if pinned.sha256_source == "hf_lfs_oid"
        )
        assert sorted(calls) == lfs_paths
        assert set(transformer_shards) < set(calls)
        assert any(path.endswith("spiece.model") for path in calls)
        assert any(path.endswith("tokenizer.json") for path in calls)

        calls.clear()
        verify_snapshot(
            root,
            checkpoint_id=cid,
            scope="full-repo",
            verify_content=False,
            include_auxiliary_weights=True,
        )
        assert calls == []

        with pytest.raises(CheckpointIdentityError, match="full-repo"):
            verify_snapshot(
                root,
                checkpoint_id=cid,
                scope="transformer",
                verify_content=True,
                include_auxiliary_weights=True,
            )


def test_size_check_precedes_header_and_payload_hash(tmp_path, monkeypatch):
    cid = "wan2.1-t2v-1.3b"
    root, profile = make_sparse_snapshot(tmp_path / "size", cid, full_repo=False)
    shard_path = sorted(
        path for path, pinned in profile.files.items() if pinned.role == "transformer_weight"
    )[0]
    with (root / shard_path).open("r+b") as handle:
        handle.truncate(profile.files[shard_path].size_bytes - 1)

    hash_calls: list[Path] = []
    header_calls: list[Path] = []

    def forbidden_hash(path: Path) -> str:
        hash_calls.append(path)
        raise AssertionError("sha256_file must not run when size failed")

    original_header_reader = identity.read_safetensors_header

    def header_spy(path, **kwargs):
        header_calls.append(Path(path))
        return original_header_reader(path, **kwargs)

    monkeypatch.setattr(identity, "sha256_file", forbidden_hash)
    monkeypatch.setattr(identity, "read_safetensors_header", header_spy)
    report = verify_snapshot(
        root, checkpoint_id=cid, scope="transformer", verify_content=True
    )
    assert not report.ok
    assert check_status(report, f"file.{shard_path}.size") == "failed"
    assert check_status(report, "payload.stage") == "skipped"
    assert hash_calls == []
    assert header_calls == []


def test_same_size_different_content_fails_payload_sha(tmp_path, monkeypatch):
    tiny = build_tiny_checkpoint(tmp_path)
    patch_tiny_profile(monkeypatch, tiny)
    report = verify_snapshot(
        tiny.root,
        checkpoint_id=tiny.profile.checkpoint_id,
        scope="transformer",
        verify_content=True,
    )
    assert report.ok, failed_names(report)
    shard = tiny.shards[0]
    data = bytearray(shard.read_bytes())
    data[-1] ^= 0x01
    shard.write_bytes(bytes(data))
    # Header still parses because only the last payload byte changed.
    report_bad = verify_snapshot(
        tiny.root,
        checkpoint_id=tiny.profile.checkpoint_id,
        scope="transformer",
        verify_content=True,
    )
    assert not report_bad.ok
    rel = shard.relative_to(tiny.root).as_posix()
    assert check_status(report_bad, f"payload.{rel}.sha256") == "failed"
    assert check_status(report_bad, f"header.{rel}") == "passed"


def test_unpinned_transformer_files_and_excluded_paths(tmp_path):
    cid = "wan2.1-t2v-1.3b"
    root, _ = make_sparse_snapshot(tmp_path / "unpinned", cid, full_repo=False)
    extra = root / "transformer" / "alternate.safetensors"
    extra.write_bytes(b"not a checkpoint")
    report = verify_snapshot(root, checkpoint_id=cid, verify_content=False)
    assert not report.ok
    assert check_status(report, "inventory.unpinned_transformer") == "failed"
    extra.unlink()
    for rel in (".gitattributes", "assets/logo.png", "examples/input.jpg"):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"ignored")
    report_ok = verify_snapshot(root, checkpoint_id=cid, verify_content=False)
    assert report_ok.ok, failed_names(report_ok)


def test_rejects_5b_config_with_13b_weights_root_loader_guard(tmp_path, monkeypatch):
    cid = "wan2.2-ti2v-5b"
    root = tmp_path / "mixed"
    (root / "transformer").mkdir(parents=True)
    shutil.copyfile(
        DATA_DIR / "files/wan2.2-ti2v-5b/model_index.json",
        root / "model_index.json",
    )
    shutil.copyfile(
        DATA_DIR / "files/wan2.2-ti2v-5b/transformer/config.json",
        root / "transformer/config.json",
    )
    shutil.copyfile(
        DATA_DIR
        / "files/wan2.1-t2v-1.3b/transformer/"
        "diffusion_pytorch_model.safetensors.index.json",
        root / "transformer/diffusion_pytorch_model.safetensors.index.json",
    )
    for name in (
        "diffusion_pytorch_model-00001-of-00002.safetensors",
        "diffusion_pytorch_model-00002-of-00002.safetensors",
    ):
        rel = f"transformer/{name}"
        pin = ORIGINAL_LOADER("wan2.1-t2v-1.3b").files[rel]
        raw_header = (
            DATA_DIR
            / "headers/wan2.1-t2v-1.3b"
            / (rel.replace("/", "__") + ".header.bin")
        ).read_bytes()
        with (root / rel).open("wb") as handle:
            handle.write(raw_header)
            handle.truncate(pin.size_bytes)
    hash_calls: list[Path] = []
    monkeypatch.setattr(
        identity,
        "sha256_file",
        lambda path: hash_calls.append(path) or (_ for _ in ()).throw(AssertionError()),
    )
    loader_calls: list[str] = []
    profile = ORIGINAL_LOADER(cid)
    with pytest.raises(CheckpointIdentityError) as excinfo:
        preload_guard(profile, root=root)
    report = excinfo.value.report
    assert report is not None and not report.ok
    assert hash_calls == []
    failed = failed_names(report)
    assert failed
    assert all(
        name.startswith(("file.", "inventory."))
        for name in failed
    ) or any(name.startswith(("config.", "weights.", "header.")) for name in failed)
    assert check_status(report, "payload.stage") == "skipped"
    assert loader_calls == []

    with pytest.raises(CheckpointIdentityError):
        verify_snapshot(
            root,
            checkpoint_id=cid,
            scope="transformer",
            verify_content=True,
            raise_on_failure=True,
        )
    assert loader_calls == []


def test_preload_guard_modes_stateless_and_fail_closed(tmp_path, monkeypatch):
    cid = "wan2.1-t2v-1.3b"
    root, profile = make_sparse_snapshot(tmp_path / "root", cid, full_repo=False)
    config = real_json(cid, "transformer/config.json")
    model_index = real_json(cid, "model_index.json")
    vae_config = real_json(cid, "vae/config.json")
    index = real_json(
        cid, "transformer/diffusion_pytorch_model.safetensors.index.json"
    )
    headers = load_real_headers(cid, transformer_only=True)

    hash_calls: list[Path] = []
    monkeypatch.setattr(
        identity,
        "sha256_file",
        lambda path: hash_calls.append(path) or profile.files[
            Path(path).relative_to(root).as_posix()
        ].sha256,
    )
    header_calls = 0
    original_reader = identity.read_safetensors_header

    def header_spy(path, **kwargs):
        nonlocal header_calls
        header_calls += 1
        return original_reader(path, **kwargs)

    monkeypatch.setattr(identity, "read_safetensors_header", header_spy)
    loader_calls: list[str] = []

    def guarded_load():
        preload_guard(profile, root=root)
        loader_calls.append("load")

    guarded_load()
    first_count = header_calls
    assert first_count == 2
    assert hash_calls == []
    guarded_load()
    # No cached state: a second call performs the full header checks again.
    assert header_calls == first_count * 2
    assert loader_calls == ["load", "load"]

    preload_guard(profile, root=root, verify_content=True)
    assert len(hash_calls) == 2

    # Explicit mode with config + headers (and optional model_index/VAE/index).
    preload_guard(
        profile,
        transformer_config=config,
        weight_headers=headers,
        model_index=model_index,
        vae_config=vae_config,
        index=index,
    )
    loader_calls.clear()
    guarded_load()
    assert loader_calls == ["load"]

    # Fail-closed input validation; loader is never reached.
    bad_cases = [
        lambda: preload_guard(profile),
        lambda: preload_guard(profile, transformer_config=config),
        lambda: preload_guard(profile, transformer_config=config, weight_headers={}),
        lambda: preload_guard(profile, root=root, transformer_config=config),
        lambda: preload_guard(profile, root=root, model_index=model_index),
        lambda: preload_guard(profile, root=root, vae_config=vae_config),
        lambda: preload_guard(profile, root=root, index=index),
        lambda: preload_guard(
            profile, transformer_config=config, weight_headers=headers, verify_content=True
        ),
    ]
    for bad_case in bad_cases:
        loader_calls.clear()
        with pytest.raises(CheckpointIdentityError):
            bad_case()
        assert loader_calls == []

    profile_5 = ORIGINAL_LOADER("wan2.2-ti2v-5b")
    config_5 = real_json("wan2.2-ti2v-5b", "transformer/config.json")
    headers_13_for_5b = {
        key: value
        for key, value in load_real_headers("wan2.1-t2v-1.3b").items()
        if key.startswith("transformer/")
    }
    loader_calls.clear()
    with pytest.raises(CheckpointIdentityError, match="patch_embedding.weight"):
        preload_guard(
            profile_5,
            transformer_config=config_5,
            weight_headers=headers_13_for_5b,
        )
    assert loader_calls == []


def test_verify_snapshot_report_digest_and_fixture_toggle(tmp_path, monkeypatch):
    tiny = build_tiny_checkpoint(tmp_path)
    patch_tiny_profile(monkeypatch, tiny)
    report = verify_snapshot(
        tiny.root,
        checkpoint_id=tiny.profile.checkpoint_id,
        scope="transformer",
        verify_content=True,
    )
    assert report.ok, failed_names(report)
    assert check_status(report, "manifest.bf16_digest_pin") == "passed"
    assert check_status(report, "digest.bf16_tensor_digest") == "skipped"
    assert report.digests == {}

    digest_report = verify_snapshot(
        tiny.root,
        checkpoint_id=tiny.profile.checkpoint_id,
        scope="transformer",
        verify_content=True,
        verify_digest=True,
    )
    assert digest_report.ok, failed_names(digest_report)
    assert digest_report.digests["bf16_tensor_digest"] == tiny.digest
    assert check_status(digest_report, "digest.bf16_tensor_digest") == "passed"

    no_fixture_report = verify_snapshot(
        tiny.root,
        checkpoint_id=tiny.profile.checkpoint_id,
        scope="transformer",
        verify_content=True,
        verify_fixtures=False,
    )
    assert no_fixture_report.ok
    assert check_status(no_fixture_report, "fixtures.disabled") == "skipped"
    assert not any(check.name.startswith("fixtures.wan") for check in no_fixture_report.checks)

    with pytest.raises(CheckpointIdentityError, match="verify_content"):
        verify_snapshot(
            tiny.root,
            checkpoint_id=tiny.profile.checkpoint_id,
            scope="transformer",
            verify_content=False,
            verify_digest=True,
        )

    wrong = build_tiny_checkpoint(tmp_path / "wrong", digest_pin="0" * 64)
    patch_tiny_profile(monkeypatch, wrong)
    wrong_report = verify_snapshot(
        wrong.root,
        checkpoint_id=wrong.profile.checkpoint_id,
        scope="transformer",
        verify_content=True,
        verify_digest=True,
    )
    assert not wrong_report.ok
    assert check_status(wrong_report, "digest.bf16_tensor_digest") == "failed"
    with pytest.raises(CheckpointIdentityError) as excinfo:
        verify_snapshot(
            wrong.root,
            checkpoint_id=wrong.profile.checkpoint_id,
            scope="transformer",
            verify_content=True,
            verify_digest=True,
            raise_on_failure=True,
        )
    assert excinfo.value.report is not None
    assert not excinfo.value.report.ok

    unresolved = build_tiny_checkpoint(tmp_path / "unresolved", digest_pin=None)
    patch_tiny_profile(monkeypatch, unresolved)
    unresolved_meta = verify_snapshot(
        unresolved.root,
        checkpoint_id=unresolved.profile.checkpoint_id,
        scope="transformer",
        verify_content=True,
    )
    assert unresolved_meta.ok
    assert check_status(unresolved_meta, "manifest.bf16_digest_pin") == "skipped"
    unresolved_digest = verify_snapshot(
        unresolved.root,
        checkpoint_id=unresolved.profile.checkpoint_id,
        scope="transformer",
        verify_content=True,
        verify_digest=True,
    )
    assert not unresolved_digest.ok
    assert check_status(unresolved_digest, "digest.bf16_tensor_digest") == "failed"

    # Structural/parameter errors raise directly instead of producing reports.
    with pytest.raises(CheckpointIdentityError, match="scope"):
        verify_snapshot(tiny.root, checkpoint_id=tiny.profile.checkpoint_id, scope="bad")
    with pytest.raises(CheckpointIdentityError, match="directory"):
        verify_snapshot(
            tmp_path / "missing-dir",
            checkpoint_id=tiny.profile.checkpoint_id,
            verify_content=False,
        )
    with pytest.raises(CheckpointIdentityError, match="unknown Wan checkpoint"):
        verify_snapshot(tiny.root, checkpoint_id="missing-profile", verify_content=False)


def test_snapshot_license_and_fixture_failures(tmp_path, monkeypatch):
    cid = "wan2.1-t2v-1.3b"
    root, profile = make_sparse_snapshot(tmp_path / "full", cid, full_repo=True)
    (root / "README.md").unlink()
    report = verify_snapshot(root, checkpoint_id=cid, scope="full-repo", verify_content=False)
    assert not report.ok
    assert check_status(report, "file.README.md.exists") == "failed"
    # The minimal transformer scope does not require a local README.
    transformed_root, _ = make_sparse_snapshot(
        tmp_path / "transformer", cid, full_repo=False
    )
    report_min = verify_snapshot(
        transformed_root, checkpoint_id=cid, scope="transformer", verify_content=False
    )
    assert report_min.ok, failed_names(report_min)

    # README with matching SHA pin but wrong/missing licence is rejected by semantics.
    bad_readme = b"# missing frontmatter\n"
    readme_pin = replace(
        profile.files["README.md"],
        size_bytes=len(bad_readme),
        sha256=identity.sha256_hex(bad_readme),
    )
    files = dict(profile.files)
    files["README.md"] = readme_pin
    bad_profile = replace(profile, files=files)
    bad_root, _ = make_sparse_snapshot(tmp_path / "bad_readme", cid, full_repo=True)
    (bad_root / "README.md").write_bytes(bad_readme)
    monkeypatch.setattr(
        identity, "load_checkpoint_profile", lambda checkpoint_id: bad_profile
    )
    bad_report = verify_snapshot(
        bad_root, checkpoint_id=cid, scope="full-repo", verify_content=False
    )
    assert not bad_report.ok
    assert any(name.startswith("semantics.README.md") for name in failed_names(bad_report))

    # Tampered fixture document is surfaced as a failed fixtures check.
    monkeypatch.setattr(identity, "load_checkpoint_profile", ORIGINAL_LOADER)
    doc = json.loads(wan_fixtures.FIXTURES_PATH.read_text())
    doc["fixtures"]["wan13-short"]["prompt"] = "Tampered prompt."
    tampered_path = tmp_path / "phase_a_fixtures.json"
    tampered_path.write_text(json.dumps(doc, sort_keys=True))
    monkeypatch.setattr(wan_fixtures, "FIXTURES_PATH", tampered_path)
    root2, _ = make_sparse_snapshot(tmp_path / "fixture", cid, full_repo=False)
    fixture_report = verify_snapshot(
        root2, checkpoint_id=cid, scope="transformer", verify_content=False
    )
    assert not fixture_report.ok
    assert check_status(fixture_report, "fixtures.load") == "failed"
    with pytest.raises(CheckpointIdentityError):
        verify_snapshot(
            root2,
            checkpoint_id=cid,
            scope="transformer",
            verify_content=False,
            raise_on_failure=True,
        )


def test_snapshot_malformed_header_and_config_raise(tmp_path, monkeypatch):
    cid = "wan2.1-t2v-1.3b"
    root, profile = make_sparse_snapshot(
        tmp_path / "bad_header", cid, full_repo=False
    )
    shard_path = sorted(
        path for path, pinned in profile.files.items() if pinned.role == "transformer_weight"
    )[0]
    with (root / shard_path).open("r+b") as handle:
        handle.write(b"\x00" * 8)
    with pytest.raises(CheckpointIdentityError, match="invalid safetensors header length"):
        verify_snapshot(root, checkpoint_id=cid, verify_content=False)

    # Malformed config JSON raises as a structural input error when its pin matches.
    root2, profile2 = make_sparse_snapshot(
        tmp_path / "bad_config", cid, full_repo=False
    )
    config_path = root2 / "transformer/config.json"
    original = config_path.read_bytes()
    malformed = b"{" + b" " * (len(original) - 1)
    config_path.write_bytes(malformed)
    config_pin = replace(
        profile2.files["transformer/config.json"],
        size_bytes=len(malformed),
        sha256=identity.sha256_hex(malformed),
    )
    files = dict(profile2.files)
    files["transformer/config.json"] = config_pin
    bad_profile = replace(profile2, files=files)
    monkeypatch.setattr(identity, "load_checkpoint_profile", lambda checkpoint_id: bad_profile)
    with pytest.raises(CheckpointIdentityError, match="invalid JSON"):
        verify_snapshot(root2, checkpoint_id=cid, verify_content=False)


def test_snapshot_header_pin_mismatch_status_is_failed(tmp_path):
    cid = "wan2.1-t2v-1.3b"
    root, profile = make_sparse_snapshot(
        tmp_path / "header_pin", cid, full_repo=False
    )
    shard_path = sorted(
        path for path, pinned in profile.files.items() if pinned.role == "transformer_weight"
    )[0]
    raw = (
        DATA_DIR
        / "headers/wan2.1-t2v-1.3b"
        / (shard_path.replace("/", "__") + ".header.bin")
    ).read_bytes()
    header_bytes = raw[8:]
    header_obj = json.loads(header_bytes.decode("utf-8"))
    key = next(k for k in header_obj if k != "__metadata__")
    replacement = key[:-1] + ("Z" if key[-1] != "Z" else "Y")
    tampered_header = header_bytes.replace(
        ('"' + key + '"').encode(), ('"' + replacement + '"').encode(), 1
    )
    assert len(tampered_header) == len(header_bytes)
    with (root / shard_path).open("r+b") as handle:
        handle.write(raw[:8] + tampered_header)
    report = verify_snapshot(root, checkpoint_id=cid, verify_content=False)
    assert not report.ok
    check = next(c for c in report.checks if c.name == f"header.{shard_path}")
    assert check.status == "failed"
    assert check.expected != check.actual
