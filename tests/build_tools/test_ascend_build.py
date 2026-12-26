# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Exercise the mixed Ascend build without torch, CANN or an NPU."""

import subprocess
import sys
from threading import Event
from types import ModuleType, SimpleNamespace

import pytest

from build_tools import extensions as build


@pytest.mark.parametrize("jobs", [None, "1"])
def test_serial_build(monkeypatch, capsys, jobs):
    if jobs is None:
        monkeypatch.delenv("MAX_JOBS", raising=False)
    else:
        monkeypatch.setenv("MAX_JOBS", jobs)
    calls = []
    monkeypatch.setattr(build.subprocess, "check_call", calls.append)
    build._compile_ascend_objects([("a", ["a"]), ("b", ["b"])])
    assert calls == [["a"], ["b"]]
    output = capsys.readouterr().out
    assert "jobs=1" in output and "[2/2] b" in output


@pytest.mark.parametrize("jobs", ["0", "-1", "abc", ""])
def test_invalid_jobs(monkeypatch, jobs):
    monkeypatch.setenv("MAX_JOBS", jobs)
    with pytest.raises(ValueError, match="MAX_JOBS"):
        build._compile_ascend_objects([("a", ["unused"])])


def test_parallel_link_order(monkeypatch, tmp_path, capsys):
    torch = ModuleType("torch")
    torch.__file__ = str(tmp_path / "torch.py")
    torch._C = SimpleNamespace(_GLIBCXX_USE_CXX11_ABI=True)
    torch.utils = ModuleType("torch.utils")
    torch.utils.cpp_extension = SimpleNamespace(include_paths=lambda: [])
    for module in (torch, torch.utils):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setitem(sys.modules, "torch.utils.cpp_extension", torch.utils.cpp_extension)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(__file__=torch.__file__))
    monkeypatch.setattr(build, "find_executable", lambda name: name)
    monkeypatch.setattr("tempfile.mkdtemp", lambda prefix: str(tmp_path))
    monkeypatch.setenv("MAX_JOBS", "2")
    sources = ["host.cpp", "one/op.asc", "two/op.asc"]
    ext = SimpleNamespace(name="rl_engine._C_npu", sources=sources)
    release = Event()
    objects = {}

    def compile_one(cmd):
        src, flag, obj = cmd[-3:]
        assert flag == "-o"
        assert ("-x" in cmd) == src.endswith(".asc")
        if src == sources[0]:
            assert release.wait(timeout=5)
        objects[src] = obj
        if src == sources[1]:
            release.set()

    monkeypatch.setattr(build.subprocess, "check_call", compile_one)
    link = build._bisheng_compile_cmd(ext, "out.so")
    assert len(set(objects.values())) == len(sources)
    assert link[:5] == ["bisheng", "-shared", *(objects[src] for src in sources)]
    output = capsys.readouterr().out
    assert "jobs=2" in output and "Linking rl_engine._C_npu" in output


def test_compile_failure_stops_submission(monkeypatch):
    monkeypatch.setenv("MAX_JOBS", "1")
    calls = []

    def fail(cmd):
        calls.append(cmd)
        raise subprocess.CalledProcessError(7, cmd)

    monkeypatch.setattr(build.subprocess, "check_call", fail)
    with pytest.raises(build.CompileError, match="bad.asc") as error:
        build._compile_ascend_objects([("bad.asc", ["bad"]), ("next.asc", ["next"])])
    assert error.value.__cause__.returncode == 7
    assert calls == [["bad"]]
