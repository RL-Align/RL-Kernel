#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Verify Wan2.1-T2V-1.3B / Wan2.2-TI2V-5B checkpoint identity (RFC #1352 row 01).

Stdlib-only metadata/header paths work without torch. torch and safetensors are
imported lazily only for BF16 digest conversion/streaming.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl_engine.models.wan import checkpoint_identity as identity  # noqa: E402
from rl_engine.models.wan import fixtures as wan_fixtures  # noqa: E402

PROFILE_IDS = ("wan2.1-t2v-1.3b", "wan2.2-ti2v-5b")
ALL_PROFILES = "all"
_MAX_METADATA_BYTES = 8 * 1024 * 1024
_DOWNLOAD_CHUNK = 1024 * 1024
_RANGE_RE = re.compile(r"^bytes (\d+)-(\d+)/(\d+|\*)$")
_REDIRECT_ENV = "WAN_CHECKPOINT_REDIRECT_HOST_ALLOWLIST"


class _RedirectSignal(Exception):
    def __init__(self, code: int, location: str | None) -> None:
        super().__init__(f"HTTP {code} redirect")
        self.code = code
        self.location = location


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        try:
            fp.close()
        except Exception:
            pass
        raise _RedirectSignal(code, newurl)

    def http_error_301(self, req, fp, code, msg, headers):  # type: ignore[override]
        location = headers.get("Location") if headers else None
        try:
            fp.close()
        except Exception:
            pass
        raise _RedirectSignal(code, location)

    def http_error_302(self, req, fp, code, msg, headers):  # type: ignore[override]
        return self.http_error_301(req, fp, code, msg, headers)

    def http_error_303(self, req, fp, code, msg, headers):  # type: ignore[override]
        return self.http_error_301(req, fp, code, msg, headers)

    def http_error_307(self, req, fp, code, msg, headers):  # type: ignore[override]
        return self.http_error_301(req, fp, code, msg, headers)

    def http_error_308(self, req, fp, code, msg, headers):  # type: ignore[override]
        return self.http_error_301(req, fp, code, msg, headers)


def _normalize_host_entry(entry: str) -> str | None:
    value = entry.strip()
    if not value:
        return None
    if "://" in value:
        parsed = urllib.parse.urlparse(value)
        host = parsed.hostname
    else:
        parsed = urllib.parse.urlparse("//" + value)
        host = parsed.hostname
    if not host:
        return None
    return host.lower()


class SafeHttpClient:
    """Small stdlib HTTP client with strict redirect/range safety rules."""

    def __init__(
        self,
        endpoint: str,
        *,
        redirect_allowlist: Sequence[str] = (),
        timeout: float = 60.0,
    ) -> None:
        parsed = urllib.parse.urlparse(endpoint)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise identity.CheckpointIdentityError(f"invalid HF endpoint {endpoint!r}")
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout
        allowed = {parsed.hostname.lower()}
        for entry in redirect_allowlist:
            host = _normalize_host_entry(entry)
            if host:
                allowed.add(host)
        self.allowed_hosts = allowed
        self._opener = urllib.request.build_opener(_NoRedirectHandler())

    def _require_allowed_host(self, url: str) -> None:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https"):
            raise identity.CheckpointIdentityError(f"unsupported URL scheme in {url!r}")
        if parsed.username is not None or parsed.password is not None:
            raise identity.CheckpointIdentityError(f"URL userinfo is not allowed: {url!r}")
        host = (parsed.hostname or "").lower()
        if host not in self.allowed_hosts:
            raise identity.CheckpointIdentityError(
                f"redirect/host {host!r} is not in allowlist {sorted(self.allowed_hosts)}"
            )

    def _open(
        self, url: str, *, headers: Mapping[str, str] | None = None
    ) -> tuple[Any, str]:
        current = url
        request_headers = {
            "User-Agent": "rlk-wan-checkpoint-verifier/1",
            "Accept-Encoding": "identity",
        }
        if headers:
            request_headers.update(headers)
        for _ in range(6):
            self._require_allowed_host(current)
            request = urllib.request.Request(current, headers=request_headers)
            try:
                response = self._opener.open(request, timeout=self.timeout)
                return response, current
            except _RedirectSignal as signal:
                if not signal.location:
                    raise identity.CheckpointIdentityError(
                        f"HTTP {signal.code} redirect without Location for {current}"
                    ) from None
                current = urllib.parse.urljoin(current, signal.location)
                continue
            except urllib.error.HTTPError as exc:
                code = exc.code
                location = exc.headers.get("Location") if exc.headers else None
                try:
                    exc.close()
                except Exception:
                    pass
                if code in (301, 302, 303, 307, 308) and location:
                    current = urllib.parse.urljoin(current, location)
                    continue
                raise identity.CheckpointIdentityError(f"HTTP {code} for {current}") from exc
            except urllib.error.URLError as exc:
                raise identity.CheckpointIdentityError(
                    f"HTTP request failed for {current}: {exc.reason}"
                ) from exc
        raise identity.CheckpointIdentityError(f"too many redirects for {url}")

    @staticmethod
    def _reject_encoding(headers: Any, *, url: str) -> None:
        encoding = headers.get("Content-Encoding") if headers else None
        if encoding and encoding.strip().lower() not in ("", "identity"):
            raise identity.CheckpointIdentityError(
                f"unsupported Content-Encoding {encoding!r} for {url}"
            )

    def get_bytes(self, url: str, *, max_bytes: int) -> bytes:
        response, final_url = self._open(url)
        with response:
            status = getattr(response, "status", response.getcode())
            if status != 200:
                raise identity.CheckpointIdentityError(
                    f"HTTP {status} for metadata URL {final_url}"
                )
            self._reject_encoding(response.headers, url=final_url)
            length_header = response.headers.get("Content-Length")
            if length_header is not None:
                try:
                    declared = int(length_header)
                except ValueError as exc:
                    raise identity.CheckpointIdentityError(
                        f"invalid Content-Length {length_header!r} for {final_url}"
                    ) from exc
                if declared < 0 or declared > max_bytes:
                    raise identity.CheckpointIdentityError(
                        f"response Content-Length {declared} exceeds limit {max_bytes} "
                        f"for {final_url}"
                    )
            data = response.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise identity.CheckpointIdentityError(
                    f"response body exceeds limit {max_bytes} for {final_url}"
                )
            return data

    def get_json(self, url: str, *, max_bytes: int = _MAX_METADATA_BYTES) -> Any:
        data = self.get_bytes(url, max_bytes=max_bytes)
        return identity.parse_strict_json_bytes(data, label=url)

    def get_range(
        self, repo: str, revision: str, path: str, start: int, end: int, total_size: int
    ) -> bytes:
        expected_len = end - start + 1
        if (
            start < 0
            or end < start
            or expected_len <= 0
            or expected_len > identity.MAX_HEADER_BYTES + 8
        ):
            raise identity.CheckpointIdentityError(
                f"invalid range request [{start}, {end}] for {path}"
            )
        quoted_path = urllib.parse.quote(path, safe="/")
        url = f"{self.endpoint}/{repo}/resolve/{revision}/{quoted_path}"
        response, final_url = self._open(
            url, headers={"Range": f"bytes={start}-{end}"}
        )
        with response:
            status = getattr(response, "status", response.getcode())
            if status == 200:
                raise identity.CheckpointIdentityError(
                    f"server ignored Range for {path}: returned 200 OK full body; aborting"
                )
            if status != 206:
                raise identity.CheckpointIdentityError(
                    f"expected 206 Partial Content for {path}, got HTTP {status}"
                )
            self._reject_encoding(response.headers, url=final_url)
            content_range = response.headers.get("Content-Range")
            if not content_range:
                raise identity.CheckpointIdentityError(
                    f"missing Content-Range for range {start}-{end} of {path}"
                )
            match = _RANGE_RE.fullmatch(content_range.strip())
            if not match:
                raise identity.CheckpointIdentityError(
                    f"invalid Content-Range {content_range!r} for {path}"
                )
            got_start, got_end, got_total = int(match.group(1)), int(match.group(2)), match.group(3)
            if got_total == "*":
                raise identity.CheckpointIdentityError(
                    f"Content-Range total is '*' for {path}; expected {total_size}"
                )
            if got_start != start or got_end != end or int(got_total) != total_size:
                raise identity.CheckpointIdentityError(
                    f"Content-Range mismatch for {path}: requested bytes {start}-{end}/"
                    f"{total_size}, got {content_range!r}"
                )
            length_header = response.headers.get("Content-Length")
            if length_header is None:
                raise identity.CheckpointIdentityError(
                    f"missing Content-Length for range {start}-{end} of {path}"
                )
            try:
                declared_len = int(length_header)
            except ValueError as exc:
                raise identity.CheckpointIdentityError(
                    f"invalid Content-Length {length_header!r} for {path}"
                ) from exc
            if declared_len != expected_len:
                raise identity.CheckpointIdentityError(
                    f"Content-Length {declared_len} != requested {expected_len} for {path}"
                )
            data = response.read(expected_len + 1)
            if len(data) != expected_len:
                raise identity.CheckpointIdentityError(
                    f"range body length {len(data)} != expected {expected_len} for {path}"
                )
            return data

    def download_to_file(
        self, repo: str, revision: str, path: str, dest: Path, *, expected_size: int
    ) -> str:
        quoted_path = urllib.parse.quote(path, safe="/")
        url = f"{self.endpoint}/{repo}/resolve/{revision}/{quoted_path}"
        response, final_url = self._open(url)
        digest = hashlib.sha256()
        total = 0
        part = dest.with_name(dest.name + ".part")
        try:
            with response:
                status = getattr(response, "status", response.getcode())
                if status != 200:
                    raise identity.CheckpointIdentityError(
                        f"expected 200 OK downloading {path}, got HTTP {status}"
                    )
                self._reject_encoding(response.headers, url=final_url)
                length_header = response.headers.get("Content-Length")
                if length_header is not None:
                    try:
                        declared = int(length_header)
                    except ValueError as exc:
                        raise identity.CheckpointIdentityError(
                            f"invalid Content-Length {length_header!r} for {path}"
                        ) from exc
                    if declared != expected_size:
                        raise identity.CheckpointIdentityError(
                            f"Content-Length {declared} != pinned size {expected_size} for {path}"
                        )
                with part.open("wb") as handle:
                    while True:
                        chunk = response.read(_DOWNLOAD_CHUNK)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > expected_size:
                            raise identity.CheckpointIdentityError(
                                f"download for {path} exceeded pinned size {expected_size}"
                            )
                        handle.write(chunk)
                        digest.update(chunk)
            if total != expected_size:
                raise identity.CheckpointIdentityError(
                    f"downloaded {total} bytes for {path}, expected {expected_size}"
                )
            part.replace(dest)
            return digest.hexdigest()
        except Exception:
            try:
                if part.exists():
                    part.unlink()
            except OSError:
                pass
            raise


def _error_print(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)


def _make_client(args: argparse.Namespace) -> SafeHttpClient:
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    allowlist: list[str] = []
    if getattr(args, "redirect_host_allowlist", None):
        for entry in args.redirect_host_allowlist:
            allowlist.extend(part for part in str(entry).split(",") if part.strip())
    env_allow = os.environ.get(_REDIRECT_ENV)
    if env_allow:
        allowlist.extend(part for part in env_allow.split(",") if part.strip())
    return SafeHttpClient(endpoint, redirect_allowlist=allowlist)


def _profile_ids(profile_arg: str) -> list[str]:
    if profile_arg == ALL_PROFILES:
        return list(PROFILE_IDS)
    if profile_arg not in PROFILE_IDS:
        raise identity.CheckpointIdentityError(f"unknown Wan checkpoint profile {profile_arg!r}")
    return [profile_arg]


def _fixture_identity_stored() -> str:
    try:
        data = wan_fixtures.FIXTURES_PATH.read_bytes()
    except OSError as exc:
        raise identity.CheckpointIdentityError(
            f"failed to read phase_a_fixtures.json: {exc}"
        ) from exc
    document = identity.parse_strict_json_bytes(data, label="phase_a_fixtures.json")
    if not isinstance(document, Mapping) or "fixture_identity_sha256" not in document:
        raise identity.CheckpointIdentityError(
            "phase_a_fixtures.json missing fixture_identity_sha256"
        )
    value = document["fixture_identity_sha256"]
    if not isinstance(value, str):
        raise identity.CheckpointIdentityError(
            "phase_a_fixtures.json fixture_identity_sha256 must be a string"
        )
    return value


def _manifest_summary(profile_id: str) -> dict[str, Any]:
    profile = identity.load_checkpoint_profile(profile_id)
    return {
        "checkpoint_id": profile_id,
        "revision": profile.revision,
        "license": profile.license,
        "files": len(profile.files),
        "tensor_count": len(profile.transformer_tensors),
        "bf16_tensor_digest": profile.precision_map.get("bf16_tensor_digest"),
        "fixture_identity_sha256": _fixture_identity_stored(),
    }


def _print_manifest_summary(profile_arg: str) -> int:
    ids = _profile_ids(profile_arg)
    summaries = [_manifest_summary(profile_id) for profile_id in ids]
    payload: Any = summaries[0] if len(summaries) == 1 else summaries
    print(json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True))
    return 0


def _print_report(report: identity.VerificationReport) -> None:
    for check in report.checks:
        detail = f" detail={check.detail}" if check.detail else ""
        print(
            f"{check.status.upper()} {check.name} expected={check.expected!r} "
            f"actual={check.actual!r}{detail}"
        )
    print(
        f"report checkpoint_id={report.checkpoint_id} scope={report.scope} "
        f"mode={report.mode} ok={report.ok}"
    )


def _run_root(args: argparse.Namespace) -> int:
    if args.profile == ALL_PROFILES:
        raise identity.CheckpointIdentityError(
            "--root only supports a single checkpoint profile (not 'all')"
        )
    profile_id = args.profile
    profile = identity.load_checkpoint_profile(profile_id)
    report = identity.verify_snapshot(
        root=args.root,
        checkpoint_id=profile_id,
        scope=args.scope,
        verify_content=not args.metadata_only,
        include_auxiliary_weights=args.include_auxiliary_weights,
        verify_digest=False,
        verify_fixtures=True,
        raise_on_failure=False,
    )
    _print_report(report)
    if not report.ok:
        return 1
    if args.print_bf16_digest or args.verify_bf16_digest:
        from rl_engine.models.wan.bf16_digest import bf16_tensor_digest_from_shards

        shards = [
            Path(args.root) / path
            for path, pinned in sorted(
                profile.files.items(), key=lambda item: item[0].encode("utf-8")
            )
            if pinned.role == "transformer_weight"
        ]
        digest = bf16_tensor_digest_from_shards(profile, shards)
        print(f"bf16_tensor_digest={digest}")
        if args.verify_bf16_digest:
            pin = profile.precision_map.get("bf16_tensor_digest")
            if pin is None:
                raise identity.CheckpointIdentityError(
                    f"{profile_id}: bf16_tensor_digest pin is unresolved; run "
                    "--download-transformer --print-bf16-digest and update manifest"
                )
            if digest != pin:
                _error_print(
                    f"{profile_id}: bf16_tensor_digest mismatch: expected {pin}, got {digest}"
                )
                return 1
            print(f"bf16_tensor_digest_matched={pin}")
    return 0


def _tree_entries(
    client: SafeHttpClient, profile: identity.CheckpointProfile
) -> dict[str, Mapping[str, Any]]:
    files: dict[str, Mapping[str, Any]] = {}
    pending = [""]
    visited: set[str] = set()
    while pending:
        directory = pending.pop()
        if directory in visited:
            continue
        visited.add(directory)
        quoted_rev = urllib.parse.quote(profile.revision, safe="")
        base = f"{client.endpoint}/api/models/{profile.hf_repo}/tree/{quoted_rev}"
        if directory:
            base += "/" + urllib.parse.quote(directory, safe="/")
        url = base + "?recursive=false&expand=true"
        data = client.get_json(url)
        if not isinstance(data, list):
            raise identity.CheckpointIdentityError(
                f"Hub tree response for {profile.hf_repo} is not a list"
            )
        for item in data:
            if not isinstance(item, Mapping):
                raise identity.CheckpointIdentityError(
                    f"Hub tree entry for {profile.hf_repo} is not an object"
                )
            kind = item.get("type")
            path = item.get("path")
            if kind == "directory":
                if not isinstance(path, str) or not path:
                    raise identity.CheckpointIdentityError("Hub tree directory entry missing path")
                pending.append(path)
            elif kind == "file":
                if not isinstance(path, str) or not path:
                    raise identity.CheckpointIdentityError("Hub tree file entry missing path")
                files[path] = item
            else:
                raise identity.CheckpointIdentityError(
                    f"unsupported Hub tree entry type {kind!r} for {path!r}"
                )
    return files


def _check_remote_revision(
    client: SafeHttpClient, profile: identity.CheckpointProfile
) -> identity.CheckResult:
    quoted_rev = urllib.parse.quote(profile.revision, safe="")
    url = f"{client.endpoint}/api/models/{profile.hf_repo}/revision/{quoted_rev}"
    data = client.get_json(url)
    if not isinstance(data, Mapping) or "sha" not in data:
        raise identity.CheckpointIdentityError(
            f"Hub revision response for {profile.hf_repo} missing sha"
        )
    sha = data["sha"]
    matched = sha == profile.revision
    return identity.CheckResult(
        "remote.revision",
        "passed" if matched else "failed",
        profile.revision,
        sha,
    )


def _verify_remote_metadata_for_profile(
    profile: identity.CheckpointProfile, args: argparse.Namespace
) -> identity.VerificationReport:
    client = _make_client(args)
    checks: list[identity.CheckResult] = []
    revision_check = _check_remote_revision(client, profile)
    checks.append(revision_check)
    if revision_check.status != "passed":
        return identity.VerificationReport(
            checkpoint_id=profile.checkpoint_id,
            scope="full-repo",
            mode="remote-metadata",
            ok=False,
            checks=tuple(checks),
        )
    entries = _tree_entries(client, profile)
    small_roles = {
        "license_evidence",
        "pipeline_config",
        "scheduler_config",
        "transformer_config",
        "transformer_index",
        "vae_config",
        "text_encoder_config",
        "text_encoder_index",
        "tokenizer_file",
    }
    parsed: dict[str, Any] = {}
    file_ok = True
    for path in sorted(profile.files, key=lambda p: p.encode("utf-8")):
        pinned = profile.files[path]
        item = entries.get(path)
        if item is None:
            checks.append(
                identity.CheckResult(
                    f"remote.file.{path}", "failed", "present in Hub tree", None, "missing"
                )
            )
            file_ok = False
            continue
        size = item.get("size")
        if not isinstance(size, int) or isinstance(size, bool) or size != pinned.size_bytes:
            checks.append(
                identity.CheckResult(
                    f"remote.file.{path}",
                    "failed",
                    pinned.size_bytes,
                    size,
                    "Hub tree size mismatch",
                )
            )
            file_ok = False
            continue
        lfs = item.get("lfs")
        if lfs is not None:
            if not isinstance(lfs, Mapping):
                checks.append(
                    identity.CheckResult(
                        f"remote.file.{path}", "failed", "lfs object", lfs
                    )
                )
                file_ok = False
                continue
            lfs_oid = lfs.get("oid")
            lfs_size = lfs.get("size")
            if (
                pinned.sha256_source != "hf_lfs_oid"
                or lfs_oid != pinned.sha256
                or lfs_size != pinned.size_bytes
            ):
                checks.append(
                    identity.CheckResult(
                        f"remote.file.{path}",
                        "failed",
                        {
                            "source": "hf_lfs_oid",
                            "sha256": pinned.sha256,
                            "size": pinned.size_bytes,
                        },
                        {"source": pinned.sha256_source, "sha256": lfs_oid, "size": lfs_size},
                    )
                )
                file_ok = False
                continue
            checks.append(
                identity.CheckResult(
                    f"remote.file.{path}",
                    "passed",
                    {"lfs_oid": pinned.sha256, "size": pinned.size_bytes},
                    {"lfs_oid": lfs_oid, "size": lfs_size},
                )
            )
            if pinned.role in small_roles and pinned.role != "tokenizer_file":
                # Non-LFS metadata roles must not be LFS pointers; fail closed.
                checks.append(
                    identity.CheckResult(
                        f"remote.file.{path}",
                        "failed",
                        "non-LFS metadata file",
                        "LFS object",
                    )
                )
                file_ok = False
            continue
        if pinned.sha256_source != "computed_at_revision":
            checks.append(
                identity.CheckResult(
                    f"remote.file.{path}",
                    "failed",
                    "computed_at_revision",
                    pinned.sha256_source,
                )
            )
            file_ok = False
            continue
        quoted_path = urllib.parse.quote(path, safe="/")
        url = f"{client.endpoint}/{profile.hf_repo}/resolve/{profile.revision}/{quoted_path}"
        content = client.get_bytes(url, max_bytes=max(pinned.size_bytes, 1) + 1)
        if len(content) != pinned.size_bytes:
            checks.append(
                identity.CheckResult(
                    f"remote.file.{path}",
                    "failed",
                    pinned.size_bytes,
                    len(content),
                    "downloaded small file size mismatch",
                )
            )
            file_ok = False
            continue
        actual_sha = identity.sha256_hex(content)
        if actual_sha != pinned.sha256:
            checks.append(
                identity.CheckResult(
                    f"remote.file.{path}", "failed", pinned.sha256, actual_sha
                )
            )
            file_ok = False
            continue
        checks.append(
            identity.CheckResult(
                f"remote.file.{path}", "passed", pinned.sha256, actual_sha
            )
        )
        try:
            if pinned.role == "license_evidence":
                identity.verify_license_document(profile, content)
                checks.append(
                    identity.CheckResult(
                        f"remote.license.{path}", "passed", profile.license, profile.license
                    )
                )
            elif pinned.role == "pipeline_config":
                raw = identity.parse_strict_json_bytes(content, label=path)
                identity.verify_pipeline_config(profile, raw)
                parsed["pipeline"] = raw
                checks.append(
                    identity.CheckResult(f"remote.config.{path}", "passed", "matched", "matched")
                )
            elif pinned.role == "transformer_config":
                raw = identity.parse_strict_json_bytes(content, label=path)
                identity.verify_transformer_config(profile, raw)
                parsed["transformer"] = raw
                checks.append(
                    identity.CheckResult(f"remote.config.{path}", "passed", "matched", "matched")
                )
            elif pinned.role == "vae_config":
                raw = identity.parse_strict_json_bytes(content, label=path)
                identity.verify_vae_config(profile, raw)
                parsed["vae"] = raw
                checks.append(
                    identity.CheckResult(f"remote.config.{path}", "passed", "matched", "matched")
                )
            elif pinned.role == "scheduler_config":
                raw = identity.parse_strict_json_bytes(content, label=path)
                identity.verify_scheduler_config(profile, raw)
                checks.append(
                    identity.CheckResult(f"remote.config.{path}", "passed", "matched", "matched")
                )
            elif pinned.role == "text_encoder_config":
                raw = identity.parse_strict_json_bytes(content, label=path)
                identity.verify_text_encoder_config(profile, raw)
                checks.append(
                    identity.CheckResult(f"remote.config.{path}", "passed", "matched", "matched")
                )
            elif pinned.role == "transformer_index":
                raw = identity.parse_strict_json_bytes(content, label=path)
                if not isinstance(raw, Mapping):
                    raise identity.CheckpointIdentityError(f"{path}: expected a JSON object")
                parsed["transformer_index"] = raw
                checks.append(
                    identity.CheckResult(f"remote.config.{path}", "passed", "matched", "matched")
                )
            elif pinned.role == "text_encoder_index":
                raw = identity.parse_strict_json_bytes(content, label=path)
                if not isinstance(raw, Mapping):
                    raise identity.CheckpointIdentityError(f"{path}: expected a JSON object")
                checks.append(
                    identity.CheckResult(f"remote.config.{path}", "passed", "matched", "matched")
                )
        except identity.CheckpointIdentityError as exc:
            checks.append(
                identity.CheckResult(
                    f"remote.semantics.{path}", "failed", "valid", str(exc), "contract mismatch"
                )
            )
            file_ok = False

    if not file_ok:
        return identity.VerificationReport(
            checkpoint_id=profile.checkpoint_id,
            scope="full-repo",
            mode="remote-metadata",
            ok=False,
            checks=tuple(checks),
        )

    try:
        identity.verify_config_binding(
            profile,
            transformer_config=parsed["transformer"],
            model_index=parsed.get("pipeline"),
            vae_config=parsed.get("vae"),
        )
        checks.append(
            identity.CheckResult("remote.config_binding", "passed", "matched", "matched")
        )
    except identity.CheckpointIdentityError as exc:
        checks.append(
            identity.CheckResult(
                "remote.config_binding", "failed", "profile binding", str(exc)
            )
        )
        return identity.VerificationReport(
            checkpoint_id=profile.checkpoint_id,
            scope="full-repo",
            mode="remote-metadata",
            ok=False,
            checks=tuple(checks),
        )

    transformer_headers: dict[str, identity.HeaderInfo] = {}
    headers_ok = True
    for path in sorted(profile.files, key=lambda p: p.encode("utf-8")):
        pinned = profile.files[path]
        if not path.endswith(".safetensors"):
            continue
        prefix = client.get_range(
            profile.hf_repo, profile.revision, path, 0, 7, pinned.size_bytes
        )
        if len(prefix) != 8:
            raise identity.CheckpointIdentityError(
                f"{path}: expected 8-byte prefix, got {len(prefix)} bytes"
            )
        header_len = struct.unpack("<Q", prefix)[0]
        if (
            header_len == 0
            or header_len > identity.MAX_HEADER_BYTES
            or 8 + header_len > pinned.size_bytes
        ):
            checks.append(
                identity.CheckResult(
                    f"remote.header.{path}",
                    "failed",
                    "valid header length",
                    header_len,
                )
            )
            headers_ok = False
            continue
        raw = client.get_range(
            profile.hf_repo,
            profile.revision,
            path,
            0,
            8 + header_len - 1,
            pinned.size_bytes,
        )
        try:
            header = identity.read_safetensors_header(
                raw, label=path, expected_file_size=pinned.size_bytes
            )
            identity.verify_pinned_shard_header(profile, path, header)
        except identity.CheckpointIdentityError as exc:
            checks.append(
                identity.CheckResult(
                    f"remote.header.{path}", "failed", pinned.header_sha256, str(exc)
                )
            )
            headers_ok = False
            continue
        checks.append(
            identity.CheckResult(
                f"remote.header.{path}",
                "passed",
                pinned.header_sha256,
                header.header_sha256,
            )
        )
        if pinned.role == "transformer_weight":
            transformer_headers[path] = header

    if headers_ok:
        try:
            identity.verify_index_and_headers(
                profile,
                transformer_config=parsed["transformer"],
                weight_headers=transformer_headers,
                index=parsed.get("transformer_index"),
            )
            checks.append(
                identity.CheckResult(
                    "remote.transformer_binding", "passed", "matched", "matched"
                )
            )
        except identity.CheckpointIdentityError as exc:
            checks.append(
                identity.CheckResult(
                    "remote.transformer_binding",
                    "failed",
                    "config/schema/header pins",
                    str(exc),
                )
            )
            headers_ok = False

    if headers_ok:
        checks.extend(
            wan_fixtures.fixture_checks(
                profile,
                vae_config=parsed.get("vae"),
                require_vae_config=True,
            )
        )
    ok = all(check.status != "failed" for check in checks)
    return identity.VerificationReport(
        checkpoint_id=profile.checkpoint_id,
        scope="full-repo",
        mode="remote-metadata",
        ok=ok,
        checks=tuple(checks),
    )


def _run_remote_metadata(args: argparse.Namespace) -> int:
    ok = True
    for profile_id in _profile_ids(args.profile):
        profile = identity.load_checkpoint_profile(profile_id)
        report = _verify_remote_metadata_for_profile(profile, args)
        _print_report(report)
        ok = ok and report.ok
    return 0 if ok else 1


def _repo_temp_check(temp_dir: Path) -> Path:
    resolved = temp_dir.resolve()
    repo_root = REPO_ROOT.resolve()
    try:
        resolved.relative_to(repo_root)
    except ValueError:
        return resolved
    raise identity.CheckpointIdentityError(
        f"--temp-dir {resolved} must be outside the repository ({repo_root})"
    )


def _run_download_transformer(args: argparse.Namespace) -> int:
    client = _make_client(args)
    overall_ok = True
    for profile_id in _profile_ids(args.profile):
        profile = identity.load_checkpoint_profile(profile_id)
        if args.temp_dir is not None:
            base_dir = _repo_temp_check(Path(args.temp_dir))
            base_dir.mkdir(parents=True, exist_ok=True)
            work_dir = base_dir / profile.checkpoint_id
            auto_created = False
        else:
            auto_base = Path(tempfile.mkdtemp(prefix="wan-checkpoint-"))
            work_dir = auto_base / profile.checkpoint_id
            auto_created = True
        work_dir.mkdir(parents=True, exist_ok=True)
        digest_flags = args.print_bf16_digest or args.verify_bf16_digest
        if args.verify_bf16_digest and profile.precision_map.get("bf16_tensor_digest") is None:
            raise identity.CheckpointIdentityError(
                f"{profile_id}: bf16_tensor_digest pin is unresolved; run "
                "--download-transformer --print-bf16-digest and update manifest first"
            )
        hasher = None
        if digest_flags:
            from rl_engine.models.wan.bf16_digest import (
                Bf16TensorDigest,
            )

            hasher = Bf16TensorDigest(profile)
        created_files: list[Path] = []
        combined: dict[str, identity.TensorSpec] = {}
        shard_paths = sorted(
            (
                (path, pinned)
                for path, pinned in profile.files.items()
                if pinned.role == "transformer_weight"
            ),
            key=lambda item: item[0].encode("utf-8"),
        )
        try:
            for shard_path, pinned in shard_paths:
                dest = work_dir / Path(shard_path).name
                actual_sha = client.download_to_file(
                    profile.hf_repo,
                    profile.revision,
                    shard_path,
                    dest,
                    expected_size=pinned.size_bytes,
                )
                created_files.append(dest)
                if actual_sha != pinned.sha256:
                    raise identity.CheckpointIdentityError(
                        f"{profile.checkpoint_id} {shard_path}: published SHA-256 mismatch: "
                        f"expected {pinned.sha256}, got {actual_sha}"
                    )
                header = identity.read_safetensors_header(
                    dest, label=shard_path, expected_file_size=pinned.size_bytes
                )
                identity.verify_pinned_shard_header(profile, shard_path, header)
                for name, spec in header.tensors.items():
                    if name in combined:
                        raise identity.CheckpointIdentityError(
                            f"{profile.checkpoint_id}: tensor {name!r} appears in multiple shards"
                        )
                    expected_spec = profile.transformer_tensors.get(name)
                    if expected_spec is None:
                        raise identity.CheckpointIdentityError(
                            f"{profile.checkpoint_id} {shard_path}: unexpected tensor {name!r}"
                        )
                    if spec.dtype != expected_spec.dtype or spec.shape != expected_spec.shape:
                        raise identity.CheckpointIdentityError(
                            f"{profile.checkpoint_id} {shard_path}: tensor {name!r} "
                            f"schema mismatch: expected {expected_spec.dtype} "
                            f"{list(expected_spec.shape)}, got {spec.dtype} {list(spec.shape)}"
                        )
                    combined[name] = spec
                if hasher is not None:
                    from rl_engine.models.wan.bf16_digest import add_shard_tensors_to_digest

                    add_shard_tensors_to_digest(hasher, dest)
                if not args.keep_source:
                    dest.unlink()
                    created_files.remove(dest)
            if set(combined) != set(profile.transformer_tensors):
                missing = sorted(
                    set(profile.transformer_tensors) - set(combined),
                    key=lambda k: k.encode("utf-8"),
                )
                raise identity.CheckpointIdentityError(
                    f"{profile.checkpoint_id}: downloaded transformer shards missing "
                    f"{len(missing)} tensors (first {missing[:5]})"
                )
            if hasher is not None:
                digest = hasher.hexdigest()
                print(f"{profile.checkpoint_id} bf16_tensor_digest={digest}")
                if args.verify_bf16_digest:
                    pin = profile.precision_map.get("bf16_tensor_digest")
                    if pin is None:
                        raise identity.CheckpointIdentityError(
                            f"{profile.checkpoint_id}: bf16_tensor_digest pin is unresolved; "
                            "update manifest with the printed digest first"
                        )
                    if digest != pin:
                        _error_print(
                            f"{profile.checkpoint_id}: bf16_tensor_digest mismatch: "
                            f"expected {pin}, got {digest}"
                        )
                        overall_ok = False
                    else:
                        print(f"{profile.checkpoint_id} bf16_tensor_digest_matched={pin}")
            else:
                print(
                    f"{profile.checkpoint_id} transformer shards verified "
                    f"({len(shard_paths)} shards)"
                )
        except Exception:
            for path in list(created_files):
                try:
                    if path.exists():
                        path.unlink()
                except OSError:
                    pass
            try:
                if auto_created and work_dir.exists():
                    work_dir.rmdir()
                    work_dir.parent.rmdir()
            except OSError:
                pass
            raise
        if args.keep_source:
            print(f"{profile.checkpoint_id} kept source shards in {work_dir}")
        else:
            if auto_created:
                try:
                    work_dir.rmdir()
                    work_dir.parent.rmdir()
                except OSError:
                    pass
    return 0 if overall_ok else 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Verify pinned Wan2.1-T2V-1.3B / Wan2.2-TI2V-5B Diffusers checkpoint "
            "identity, safetensors headers, Phase A fixtures and BF16 digest."
        )
    )
    parser.add_argument(
        "--profile",
        choices=(*PROFILE_IDS, ALL_PROFILES),
        default=ALL_PROFILES,
        help="checkpoint profile to verify (default: all)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--root", type=Path, help="local snapshot directory for one profile")
    mode.add_argument(
        "--remote-metadata",
        action="store_true",
        help="audit pinned Hub metadata, configs and all safetensors headers via ranges",
    )
    mode.add_argument(
        "--download-transformer",
        action="store_true",
        help="stream transformer shards to a temp dir and compute/verify BF16 digest",
    )
    mode.add_argument(
        "--print-manifest-summary",
        action="store_true",
        help="print pinned manifest summary fields",
    )
    parser.add_argument(
        "--scope",
        choices=("transformer", "full-repo"),
        default="transformer",
        help="offline snapshot scope (with --root)",
    )
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="skip weight payload SHA-256 checks in --root mode",
    )
    parser.add_argument(
        "--include-auxiliary-weights",
        action="store_true",
        help="also hash VAE/text_encoder/tokenizer LFS payloads in --scope full-repo",
    )
    parser.add_argument(
        "--print-bf16-digest",
        action="store_true",
        help="compute and print the canonical BF16 tensor digest",
    )
    parser.add_argument(
        "--verify-bf16-digest",
        action="store_true",
        help="compare the computed BF16 digest with the manifest pin",
    )
    parser.add_argument(
        "--temp-dir",
        type=Path,
        help="temporary directory for --download-transformer (must be outside repo)",
    )
    parser.add_argument(
        "--keep-source",
        action="store_true",
        help="keep downloaded source shards (with --download-transformer)",
    )
    parser.add_argument(
        "--redirect-host-allowlist",
        action="append",
        default=[],
        help=(
            "comma-separated hostnames allowed for HTTP redirects (e.g. LFS CDN); "
            f"also read from {_REDIRECT_ENV}"
        ),
    )
    return parser


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.root is not None:
        if args.profile == ALL_PROFILES:
            parser.error("--root requires a single checkpoint --profile (not 'all')")
        if args.metadata_only and (args.print_bf16_digest or args.verify_bf16_digest):
            parser.error("--metadata-only cannot be combined with BF16 digest flags")
        if args.include_auxiliary_weights and args.scope != "full-repo":
            parser.error("--include-auxiliary-weights requires --scope full-repo")
        if args.temp_dir is not None or args.keep_source:
            parser.error("--temp-dir/--keep-source only apply to --download-transformer")
        return
    if args.remote_metadata:
        if args.temp_dir is not None or args.keep_source:
            parser.error("--temp-dir/--keep-source only apply to --download-transformer")
        if args.metadata_only or args.include_auxiliary_weights:
            parser.error("--remote-metadata does not support --metadata-only/auxiliary flags")
        if args.print_bf16_digest or args.verify_bf16_digest:
            parser.error("--remote-metadata cannot compute BF16 digests")
        if args.scope != "transformer":
            parser.error("--scope only applies to --root")
        return
    if args.download_transformer:
        if args.metadata_only or args.include_auxiliary_weights:
            parser.error(
                "--download-transformer does not support --metadata-only/auxiliary flags"
            )
        if args.scope != "transformer":
            parser.error("--scope only applies to --root")
        return
    if args.print_manifest_summary:
        if args.temp_dir is not None or args.keep_source:
            parser.error("--temp-dir/--keep-source only apply to --download-transformer")
        if args.metadata_only or args.include_auxiliary_weights:
            parser.error("--print-manifest-summary does not support payload/auxiliary flags")
        if args.print_bf16_digest or args.verify_bf16_digest:
            parser.error("--print-manifest-summary cannot compute BF16 digests")
        if args.scope != "transformer":
            parser.error("--scope only applies to --root")
        return
    parser.error(
        "one mode is required: --root, --remote-metadata, --download-transformer, "
        "or --print-manifest-summary"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    try:
        if args.print_manifest_summary:
            return _print_manifest_summary(args.profile)
        if args.remote_metadata:
            return _run_remote_metadata(args)
        if args.download_transformer:
            return _run_download_transformer(args)
        return _run_root(args)
    except identity.CheckpointIdentityError as exc:
        _error_print(str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
