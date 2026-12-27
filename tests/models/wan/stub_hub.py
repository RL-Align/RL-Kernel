# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Local stub Hugging Face Hub server for offline CLI tests."""

from __future__ import annotations

import json
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .helpers import real_files_dir, recorded_header_bytes

MANIFEST_PATH = (
    Path(__file__).resolve().parents[3] / "rl_engine" / "models" / "wan" / "checkpoint.json"
)


class StubHub:
    """Threaded HTTP stub implementing the Hub endpoints used by the CLI."""

    def __init__(self, *, contents: dict[tuple[str, str], bytes] | None = None) -> None:
        document = json.loads(MANIFEST_PATH.read_text())
        self.checkpoints = document["checkpoints"]
        self.repo_to_cid = {profile["hf_repo"]: cid for cid, profile in self.checkpoints.items()}
        self.contents = dict(contents or {})
        self.requests: list[tuple[str, str, dict[str, str]]] = []
        self.range_requests: list[tuple[str, str, int, int]] = []
        self.revision_overrides: dict[str, str] = {}
        self.size_overrides: dict[str, int] = {}
        self.lfs_oid_overrides: dict[str, str] = {}
        self.redirects: dict[str, str] = {}
        self.header_overrides: dict[tuple[str, str], bytes] = {}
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
                hub.requests.append(("GET", self.path, dict(self.headers)))
                if "/api/models/" in path and "/revision/" in path:
                    self._handle_revision(path)
                elif "/api/models/" in path and "/tree/" in path:
                    self._handle_tree(path)
                elif "/resolve/" in path:
                    self._handle_resolve(path)
                else:
                    self._send_json({"error": "not found"}, 404)

            def _handle_revision(self, path: str) -> None:
                suffix = path.split("/api/models/", 1)[1]
                repo, rev = suffix.split("/revision/", 1)
                repo, rev = urllib.parse.unquote(repo), urllib.parse.unquote(rev)
                if repo not in hub.repo_to_cid:
                    self._send_json({"error": "unknown repo"}, 404)
                    return
                self._send_json({"sha": hub.revision_overrides.get(repo, rev)})

            def _handle_tree(self, path: str) -> None:
                suffix = path.split("/api/models/", 1)[1]
                repo = urllib.parse.unquote(suffix.split("/tree/", 1)[0])
                cid = hub.repo_to_cid.get(repo)
                if cid is None:
                    self._send_json({"error": "unknown repo"}, 404)
                    return
                entries = []
                for file_path, pinned in sorted(hub.checkpoints[cid]["files"].items()):
                    size = hub.size_overrides.get(file_path, pinned["size_bytes"])
                    entry: dict[str, Any] = {"type": "file", "path": file_path, "size": size}
                    if pinned["lfs"]:
                        entry["lfs"] = {
                            "oid": hub.lfs_oid_overrides.get(file_path, pinned["sha256"]),
                            "size": size,
                        }
                    entries.append(entry)
                self._send_json(entries)

            def _handle_resolve(self, path: str) -> None:
                original = path
                if path.startswith("/redirected/"):
                    path = "/" + path[len("/redirected/") :]
                repo_part, rest = path[1:].split("/resolve/", 1)
                repo = urllib.parse.unquote(repo_part)
                rest = rest.partition("/")[2]
                rel_path = urllib.parse.unquote(rest)
                if rel_path in hub.redirects and not original.startswith("/redirected/"):
                    self.send_response(302)
                    self.send_header("Location", hub.redirects[rel_path])
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                cid = hub.repo_to_cid.get(repo)
                pinned = hub.checkpoints[cid]["files"].get(rel_path) if cid else None
                range_header = self.headers.get("Range")
                if range_header:
                    self._serve_range(repo, cid, rel_path, pinned, range_header)
                else:
                    self._serve_file(repo, cid, rel_path)

            def _serve_range(self, repo, cid, rel_path, pinned, range_header) -> None:
                try:
                    start_s, end_s = range_header.split("=", 1)[1].split("-", 1)
                    start, end = int(start_s), int(end_s)
                except Exception:
                    self._send_json({"error": "bad range"}, 400)
                    return
                hub.range_requests.append((repo, rel_path, start, end))
                if (repo, rel_path) in hub.header_overrides:
                    base = hub.header_overrides[(repo, rel_path)]
                elif (repo, rel_path) in hub.contents:
                    base = hub.contents[(repo, rel_path)]
                elif cid is not None:
                    base = recorded_header_bytes(cid, rel_path)
                else:
                    self._send_json({"error": "not found"}, 404)
                    return
                total = pinned["size_bytes"] if pinned else len(base)
                chunk = base[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                self.end_headers()
                self.wfile.write(chunk)

            def _serve_file(self, repo, cid, rel_path) -> None:
                if (repo, rel_path) in hub.contents:
                    body = hub.contents[(repo, rel_path)]
                elif cid is not None:
                    candidate = real_files_dir(cid) / rel_path
                    body = candidate.read_bytes() if candidate.is_file() else None
                else:
                    body = None
                if body is None:
                    self._send_json({"error": "not found"}, 404)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)
