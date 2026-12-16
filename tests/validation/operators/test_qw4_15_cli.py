# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import importlib.util
import json
import subprocess
import sys

import pytest
import torch


def test_qw4_15_replay_hashes_logical_tensor_values(tmp_path):
    x = torch.ones(1, 32, 128)
    fixture = dict(
        x=torch._neg_view(x),
        z=torch.zeros_like(x),
        weight=torch.ones(128),
        dy=torch.ones_like(x),
        eps=0.4375,
    )
    manifests = []
    for name in ("lazy", "materialized"):
        path = tmp_path / f"{name}.pt"
        out = tmp_path / name
        torch.save(fixture, path)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "tools.validation.operators.check_qw4_15",
                "--backend",
                "pytorch",
                "--dtype",
                "fp32",
                "--tokens",
                "1",
                "--fixture",
                str(path),
                "--out",
                str(out),
            ],
            check=True,
        )
        assert json.loads((out / "checker.json").read_text())["passed"]
        manifests.append(json.loads((out / "manifest.json").read_text())["inputs"])
        fixture["x"] = fixture["x"].resolve_neg()
    assert manifests[0] == manifests[1]


@pytest.mark.parametrize("flags", [(), ("-O",)], ids=["normal", "optimized"])
def test_qw4_15_replay_guards(tmp_path, flags):
    subprocess.run(
        [
            sys.executable,
            *flags,
            "-c",
            """
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from rl_engine.runtime.registry import kernel_registry
from tools.validation.operators import check_qw4_15 as checker

root = Path(sys.argv[1])

def replay(name, *args, backend="pytorch"):
    sys.argv = ["checker", "--backend", backend, "--out", str(root / name), *args]
    return checker.main()

fixture = dict(x=torch.zeros(5, 32, 128), z=torch.zeros(5, 32, 128),
               weight=torch.ones(128), dy=torch.ones(5, 32, 128), eps=1e-6)
path = root / "fixture.pt"
torch.save(fixture, path)
with pytest.raises(SystemExit, match="Invalid fixture x"):
    replay("dtype", "--fixture", str(path))

fixture["x"] = torch.zeros(4, 32, 128)
torch.save(fixture, path)
with pytest.raises(SystemExit, match="Invalid fixture x"):
    replay("shape", "--dtype", "fp32", "--fixture", str(path))

with patch.object(torch.cuda, "is_available", return_value=True), patch.object(
    torch.version, "hip", None
):
    with pytest.raises(SystemExit, match="Runtime/backend mismatch"):
        replay("runtime", backend="triton")

with patch.object(kernel_registry, "get_op", return_value=object()):
    with pytest.raises(SystemExit, match="differs from public dispatch"):
        replay("provider")

for extension in (
    SimpleNamespace(rmsnorm_gated_api_version=2),
    SimpleNamespace(rmsnorm_gated_api_version=3),
):
    op = SimpleNamespace(provider=SimpleNamespace(_C=extension))
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.version, "hip", None),
        patch.object(kernel_registry, "get_op", return_value=op),
        patch.object(checker, "make_candidate", return_value=SimpleNamespace(fn=op)),
    ):
        with pytest.raises(SystemExit, match="requires gated ABI 3 and native"):
            replay(f"abi-{extension.rmsnorm_gated_api_version}", backend="cuda")

with patch.object(checker, "run_operator_suite", return_value=SimpleNamespace(to_dict=dict)):
    with pytest.raises(SystemExit, match="Missing candidate or gold outputs/gradients"):
        replay("capture")

wrong_fold = {"family": "pytorch", "execution_count": 1,
              "kernel_ids": ["rl_engine._C.reduce_rows_fp32_left_fold"]}
with patch.object(
    checker, "snapshot_backward_runtime", return_value={"rms_norm_gated": wrong_fold}
):
    with pytest.raises(SystemExit, match="provider or trace provenance did not verify"):
        replay("wrong-fold", "--tokens", "1")

stale = root / "stale"
stale.mkdir()
(stale / "manifest.json").write_text('{"fallback": false}')
with pytest.raises(SystemExit, match="artifacts already exist"):
    replay("stale")
""",
            str(tmp_path),
        ],
        check=True,
    )


@pytest.mark.skipif(importlib.util.find_spec("triton") is None, reason="Triton required")
@pytest.mark.parametrize("flags", [(), ("-O",)], ids=["normal", "optimized"])
def test_qw4_15_offline_lowering_rejects_bad_ir_and_isa(tmp_path, flags):
    subprocess.run(
        [
            sys.executable,
            *flags,
            "-c",
            """
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tools.validation.operators import lower_qw4_15_rocm_fold as lower

out = sys.argv[1]
sys.argv = ["lower", "--out", out]
ir = '%x = fadd float %a, %b\\nphi float\\nbr i1\\n"denormal-fp-math-f32"="ieee"'
for llvm, isa, message in (
    ("", "v_add_f32", "expected FP32 additions"),
    (ir, "v_fma_f32", "expected ordered FP32 device additions"),
):
    result = SimpleNamespace(asm={"llir": llvm, "amdgcn": isa})
    with patch.object(lower.triton, "compile", return_value=result):
        with pytest.raises(SystemExit, match=message):
            lower.main()
Path(out, "gfx950-ordered-fold-fp32.llir").write_text("stale")
with pytest.raises(SystemExit, match="lowering artifacts already exist"):
    lower.main()
""",
            str(tmp_path),
        ],
        check=True,
    )
