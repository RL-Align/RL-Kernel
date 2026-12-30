# SPDX-License-Identifier: Apache-2.0
"""INK-56 strict Triton ops give the same bits under two different ptxas builds.

SGLang imports ``flashinfer``, which points ``TRITON_PTXAS_BLACKWELL_PATH`` at
the system CUDA ptxas, while a trainer process uses Triton's bundled ptxas.
The CUDA 13.0 ptxas (V13.0.88) contracts LLVM's packed ``mul.rn.f32x2`` +
``add.rn.f32x2`` into ``FFMA2`` despite ``.rn`` and ``--fmad=false``, so the
same Triton source gave different bits in the two processes (the message-gate
blend and the multi-query AttnRes backward). The kernels now route those
operations through scalar inline-PTX ``.rn`` helpers.

This test compiles and runs every strict op twice in fresh processes with
empty Triton caches, once with the bundled ptxas and once with the
alternative ptxas (``RLK_ALT_PTXAS``, default ``/usr/local/cuda/bin/ptxas``),
and requires identical outputs and gradients. It is skipped when no second,
different ptxas is available. It takes a few minutes (two cold compiles).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.ws1

WORKER = Path(__file__).with_name("_strict_ops_ptxas_worker.py")
REPO = Path(__file__).resolve().parents[3]


def _ptxas_build(path: str) -> str:
    out = subprocess.run([path, "--version"], capture_output=True, text=True, check=True).stdout
    return out.strip().splitlines()[-1]


def _bundled_ptxas() -> str:
    from triton.backends.nvidia.compiler import get_ptxas

    major, minor = torch.cuda.get_device_capability()
    return get_ptxas(major * 10 + minor).path


def _alt_ptxas() -> str | None:
    path = os.environ.get("RLK_ALT_PTXAS", "/usr/local/cuda/bin/ptxas")
    if not os.path.isfile(path) or not os.access(path, os.X_OK):
        return None
    return path


def _run(out: Path, cache: Path, ptxas: str | None) -> None:
    env = dict(os.environ)
    env["TRITON_CACHE_DIR"] = str(cache)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO), env.get("PYTHONPATH")]))
    for var in ("TRITON_PTXAS_PATH", "TRITON_PTXAS_BLACKWELL_PATH"):
        env.pop(var, None)
        if ptxas is not None:
            env[var] = ptxas
    subprocess.run([sys.executable, str(WORKER), str(out)], env=env, check=True, cwd=REPO)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_strict_ops_same_bits_under_two_ptxas(tmp_path: Path) -> None:
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("strict Triton ops target SM90+")
    alt = _alt_ptxas()
    if alt is None:
        pytest.skip("no alternative ptxas (set RLK_ALT_PTXAS)")
    bundled = _bundled_ptxas()
    if _ptxas_build(alt) == _ptxas_build(bundled):
        pytest.skip(f"alternative ptxas is the same build as the bundled one ({_ptxas_build(alt)})")

    _run(tmp_path / "bundled.pt", tmp_path / "cache-bundled", None)
    _run(tmp_path / "alt.pt", tmp_path / "cache-alt", alt)
    a = torch.load(tmp_path / "bundled.pt")
    b = torch.load(tmp_path / "alt.pt")
    assert a.keys() == b.keys()
    mismatches = []
    for key in a:
        for i, (x, y) in enumerate(zip(a[key], b[key], strict=True)):
            if not torch.equal(_bits(x), _bits(y)):
                n = int((_bits(x) != _bits(y)).sum())
                mismatches.append(f"{key} {'out' if i == 0 else f'grad{i - 1}'}: {n} bytes")
    assert not mismatches, "\n".join(mismatches)
