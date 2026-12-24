# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Local stub Hugging Face Hub server for offline CLI tests."""

from __future__ import annotations

import json
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .helpers import REPO_ROOT, recorded_header_bytes, real_files_dir

MANIFEST_PATH = REPO_ROOT / "rl_engine" / "models" / "wan" / "checkpoint.json"


def _load_manifest() -> dict[str, Any]:
    return json.loads(MANIFEST_PATH.read_text())


class StubHub:
    """Threaded HTTP stub implementing the subset of Hub endpoints used by the CLI."""

    def __init__(self, *, contents: dict[tuple[str, str], bytes] | None = None) -> None:
        self.document = _load_manifest()
        self.checkpoints = self.document["checkpoints"]
        self.repo_to_cid = {
            profile["hf_repo"]: cid for cid, profile in self.checkpoints.items()
        }
        self.contents = dict(contents or {})
        self.requests: list[tuple[str, str, dict[str, str]]] = []
        self.range_requests: list[tuple[str, str, int, int]] = []
        self.revision_overrides: dict[str, str] = {}
        self.size_overrides: dict[str, int] = {}
        self.lfs_oid_overrides: dict[str, str] = {}
        self.range_modes: dict[str, str] = {}
        self.redirects: dict[str, str] = {}
        self.resolve_status_overrides: dict[str, int] = {}
        self.header_overrides: dict[tuple[str, str], bytes] = {}
        self.download_fail_paths: set[str] = set()
        self.download_truncate_paths: set[str] = set()
        self.download_corrupt_paths: set[str] = set()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int | None = None

    @property
    def endpoint(self) -> str:
        assert self.port is not None
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> "StubHub":
        hub = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):  # noqa: A002
                return

            def _send_json(self, payload: Any, status: int = 200) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                path = parsed.path
                hub.requests.append(("GET", path, dict(self.headers)))
                if path == "/api/models/" + self.headers.get("X-Ignore", ""):
                    self._send_json({}, 404)
                    return
                if "/api/models/" in path and "/revision/" in path:
                    self._handle_revision(path)
                    return
                if "/api/models/" in path and "/tree/" in path:
                    self._handle_tree(path)
                    return
                if "/resolve/" in path or path.startswith("/redirected/"):
                    self._handle_resolve(path)
                    return
                self._send_json({"error": "not found"}, 404)

            def _handle_revision(self, path: str) -> None:
                suffix = path.split("/api/models/", 1)[1]
                repo, rev = suffix.split("/revision/", 1)
                repo = urllib.parse.unquote(repo)
                rev = urllib.parse.unquote(rev)
                if repo not in hub.repo_to_cid:
                    self._send_json({"error": "unknown repo"}, 404)
                    return
                if hub.revision_overrides.get(repo):
                    self._send_json({"sha": hub.revision_overrides[repo]})
                    return
                self._send_json({"sha": rev})

            def _handle_tree(self, path: str) -> None:
                suffix = path.split("/api/models/", 1)[1]
                marker = "/tree/"
                repo_part, rest = suffix.split(marker, 1)
                repo = urllib.parse.unquote(repo_part)
                cid = hub.repo_to_cid.get(repo)
                if cid is None:
                    self._send_json({"error": "unknown repo"}, 404)
                    return
                profile = hub.checkpoints[cid]
                if rest.endswith("/"):
                    rest = rest[:-1]
                rev, _, directory = rest.partition("/")
                rev = urllib.parse.unquote(rev)
                directory = urllib.parse.unquote(directory).strip("/")
                prefix = directory + "/" if directory else ""
                entries: list[dict[str, Any]] = []
                seen_dirs: set[str] = set()
                for file_path, pinned in sorted(profile["files"].items()):
                    if not file_path.startswith(prefix):
                        continue
                    remainder = file_path[len(prefix) :]
                    if "/" in remainder:
                        subdir = remainder.split("/", 1)[0]
                        if subdir not in seen_dirs:
                            seen_dirs.add(subdir)
                            entries.append(
                                {"type": "directory", "path": prefix + subdir, "size": 0}
                            )
                    else:
                        size = hub.size_overrides.get(
                            file_path, pinned["size_bytes"]
                        )
                        entry: dict[str, Any] = {
                            "type": "file",
                            "path": file_path,
                            "size": size,
                        }
                        if pinned["sha256_source"] == "hf_lfs_oid":
                            entry["lfs"] = {
                                "oid": hub.lfs_oid_overrides.get(file_path, pinned["sha256"]),
                                "size": size,
                            }
                        entries.append(entry)
                self._send_json(entries)

            def _handle_resolve(self, path: str) -> None:
                original_path = path
                if path.startswith("/redirected/"):
                    path = "/" + path[len("/redirected/") :]
                if "/resolve/" not in path:
                    self._send_json({"error": "not found"}, 404)
                    return
                repo_part, rest = path[1:].split("/resolve/", 1)
                repo = urllib.parse.unquote(repo_part)
                rev, _, rawrel = rest.partition("/")
                rev = urllib.parse.unquote(rev)
                rel_path = urllib.parse.unquote(rawrel)
                if rel_path in hub.redirects and not original_path.startswith("/redirected/"):
                    location = hub.redirects[rel_path]
                    self.send_response(302)
                    self.send_header("Location", location)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                cid = hub.repo_to_cid.get(repo)
                pinned = None
                if cid is not None:
                    pinned = hub.checkpoints[cid]["files"].get(rel_path)
                range_header = self.headers.get("Range")
                if range_header:
                    self._serve_range(repo, cid, rel_path, pinned, range_header)
                    return
                self._serve_file(repo, cid, rel_path, pinned)

            def _serve_range(self, repo, cid, rel_path, pinned, range_header) -> None:
                try:
                    start_s, end_s = range_header.split("=", 1)[1].split("-", 1)
                    start, end = int(start_s), int(end_s)
                except Exception:
                    self._send_json({"error": "bad range"}, 400)
                    return
                hub.range_requests.append((repo, rel_path, start, end))
                mode = hub.range_modes.get(rel_path, "normal")
                if mode in {"429", "500", "416"}:
                    self.send_response(int(mode))
                    body = b"error"
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if mode == "200":
                    body = b'{"ignored": true}'
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    try:
                        self.wfile.write(body)
                    except BrokenPipeError:
                        pass
                    return
                if (repo, rel_path) in hub.header_overrides:
                    base = hub.header_overrides[(repo, rel_path)]
                elif hub.contents.get((repo, rel_path)) is not None:
                    base = hub.contents[(repo, rel_path)]
                elif cid is not None and "/" in rel_path:
                    base = recorded_header_bytes(cid, rel_path)
                else:
                    self._send_json({"error": "not found"}, 404)
                    return
                pin_size = pinned["size_bytes"] if pinned else len(base)
                chunk = base[start : end + 1]
                if mode == "short_content_length":
                    declared = max(0, len(chunk) - 1)
                else:
                    declared = len(chunk)
                content_range = f"bytes {start}-{end}/{pin_size}"
                if mode == "bad_content_range":
                    content_range = f"bytes {start}-{end}/{pin_size + 1}"
                self.send_response(206)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(declared))
                self.send_header("Content-Range", content_range)
                if mode == "gzip":
                    self.send_header("Content-Encoding", "gzip")
                self.end_headers()
                try:
                    self.wfile.write(chunk)
                except BrokenPipeError:
                    pass

            def _serve_file(self, repo, cid, rel_path, pinned) -> None:
                if rel_path in hub.resolve_status_overrides:
                    code = hub.resolve_status_overrides[rel_path]
                    body = b"error"
                    self.send_response(code)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if rel_path in hub.download_fail_paths:
                    body = b"download failure"
                    self.send_response(500)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if (repo, rel_path) in hub.contents:
                    body = hub.contents[(repo, rel_path)]
                elif cid is not None and not rel_path.endswith(".safetensors"):
                    candidate = real_files_dir(cid) / rel_path
                    if candidate.exists():
                        body = candidate.read_bytes()
                    else:
                        self._send_json({"error": "not found"}, 404)
                        return
                else:
                    self._send_json({"error": "not found"}, 404)
                    return
                if rel_path in hub.download_corrupt_paths and body:
                    body = bytes([body[0] ^ 0xFF]) + body[1:]
                declared = len(body)
                if rel_path in hub.download_truncate_paths:
                    body = body[:-1]
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(declared))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except BrokenPipeError:
                    pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.stub = self  # type: ignore[attr-defined]
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)
