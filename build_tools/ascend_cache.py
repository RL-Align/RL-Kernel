# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Local object cache for mixed bisheng builds. No extra compiler flags required."""

import hashlib
import json
import os
import re
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path

_INCLUDE = re.compile(rb"^[ \t]*#[ \t]*include(?:_next)?\b[ \t]*(.*)", re.MULTILINE)
_LITERAL = re.compile(rb'(?:"([^"]+)"|<([^>]+)>)')
_ENV = (
    "CPATH",
    "CPLUS_INCLUDE_PATH",
    "C_INCLUDE_PATH",
    "ASCEND_HOME_PATH",
    "ASCEND_TOOLKIT_HOME",
    "ASCEND_OPP_PATH",
    "SOURCE_DATE_EPOCH",
)


@contextmanager
def build_lock(directory):
    """Keep two setup.py processes from changing the object list during link."""
    import fcntl

    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _tool_id(name):
    path = Path(name).resolve()
    if not path.is_file():
        return str(path)
    st = path.stat()
    return str(path), st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _sdk_id(roots):
    # No dependency flags are added to bisheng's combined host/device
    # compilation. Check metadata of explicit SDK include trees once per
    # invocation, including in-place changes with unchanged package versions.
    state = {}
    for root in roots:
        for directory, dirs, names in os.walk(root):
            for name in names:
                path = Path(directory, name)
                if path.is_file():
                    st = path.stat()
                    state[str(path)] = (st.st_size, st.st_mtime_ns, st.st_ctime_ns)
            for name in dirs:
                path = Path(directory, name)
                if path.is_symlink():
                    state[str(path)] = str(path.resolve())
    return _digest(state)


def _object_id(obj):
    h = hashlib.sha256()
    with obj.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _inputs(src, roots):
    """Hash direct and transitive local includes, even inside inactive #if branches.

    SDK headers are tracked by toolchain identity. A computed include in
    project code disables reuse for that translation unit.
    """
    todo = [Path(src).resolve()]
    files = {}
    while todo:
        path = todo.pop()
        if str(path) in files:
            continue
        data = path.read_bytes()
        files[str(path)] = hashlib.sha256(data).hexdigest()
        for inc in _INCLUDE.findall(data.replace(b"\\\n", b"")):
            match = _LITERAL.match(inc)
            if match is None:
                return None
            name = os.fsdecode(match.group(1) or match.group(2))
            search = [path.parent, *roots] if match.group(1) else roots
            for root in search:
                header = root / name
                if header.is_file():
                    todo.append(header.resolve())
                    break
    return files


class ObjectCache:
    def __init__(self, directory, *, force, context, includes):
        self.directory = directory
        self.force = force
        roots = [Path(d).resolve() for d in includes if d]
        self.roots = [d for d in roots if d.is_relative_to(Path.cwd() / "csrc")]
        self.context = [
            "ascend-v1",
            _sdk_id(d for d in roots if d not in self.roots),
            context,
            str(Path.cwd()),
            _tool_id(shutil.which("bisheng") or "bisheng"),
            {key: os.getenv(key) for key in _ENV},
        ]
        self.keys = {}

    def object_path(self, src):
        # Source order can change when an operator is added or removed.
        return str(self.directory / f"{Path(src).name}-{_digest(src)[:16]}.o")

    def key(self, src, cmd):
        inputs = _inputs(src, self.roots)
        return None if inputs is None else _digest([self.context, cmd, inputs])

    def reusable(self, src, cmd):
        obj = Path(cmd[-1])
        key = self.keys[src] = self.key(src, cmd)
        if self.force or key is None:
            return False
        try:
            saved = obj.with_suffix(".stamp").read_bytes()
            return saved == f"{key} {_object_id(obj)}".encode()
        except OSError:
            return False

    def compile(self, src, cmd):
        obj = Path(cmd[-1])
        stamp = obj.with_suffix(".stamp")
        # Invalidate before launching. A killed compiler can leave an object,
        # but it cannot leave a valid stamp for the next invocation.
        stamp.unlink(missing_ok=True)
        obj.unlink(missing_ok=True)
        subprocess.check_call(cmd)
        if not obj.is_file() or not obj.stat().st_size:
            raise OSError(f"bisheng did not write {obj}")
        key = self.keys[src]
        if key is not None:
            if key != self.key(src, cmd):
                raise OSError(f"input changed during compilation of {src}, rerun the build")
            stamp.write_text(f"{key} {_object_id(obj)}")
