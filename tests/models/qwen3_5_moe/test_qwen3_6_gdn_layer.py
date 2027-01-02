# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #642 Tasks 21-23: Qwen3.6 GDN layer layout and real-weight check.

The manifest checks run everywhere. The real-weight layer check needs CUDA
and a directory with the pinned config, index and the shards holding the
layer (``RLK_QWEN3_6_WEIGHTS``); it is skipped otherwise.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from rl_engine.ops.linear_attn import GDNProjectionGeometry

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / "configs/models/qwen3_6_35b_a3b.json"
TOOL = ROOT / "tools/validation/models/qwen3_6/qwen3_6_gdn_layer_check.py"


def _fingerprint():
    return json.loads(MANIFEST.read_text())["model_identity"]["config_fingerprint"]


def test_manifest_gdn_geometry_and_layer_pattern():
    fp = _fingerprint()
    geom = GDNProjectionGeometry.from_hf_config(fp)
    assert geom == GDNProjectionGeometry(16, 32, 128, 128)
    assert (geom.key_dim, geom.value_dim, geom.qkv_dim) == (2048, 4096, 8192)
    assert fp["linear_conv_kernel_dim"] == 4 and fp["mamba_ssm_dtype"] == "float32"
    assert fp["full_attention_interval"] == 4 and fp["num_hidden_layers"] == 40


def test_check_tool_expected_tensors_follow_the_manifest():
    sys.path.insert(0, str(TOOL.parent))
    try:
        import qwen3_6_gdn_layer_check as tool
    finally:
        sys.path.pop(0)
    fp = _fingerprint()
    geom = GDNProjectionGeometry.from_hf_config(fp)
    shapes = {name: shape for name, (shape, _) in tool.EXPECTED.items()}
    assert shapes["in_proj_qkv.weight"] == (geom.qkv_dim, fp["hidden_size"])
    assert shapes["in_proj_z.weight"] == (geom.value_dim, fp["hidden_size"])
    assert shapes["conv1d.weight"] == (geom.qkv_dim, 1, fp["linear_conv_kernel_dim"])
    assert shapes["A_log"] == shapes["dt_bias"] == (geom.num_v_heads,)
    assert shapes["norm.weight"] == (geom.head_v_dim,)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not os.environ.get("RLK_QWEN3_6_WEIGHTS"),
    reason="needs CUDA and RLK_QWEN3_6_WEIGHTS (pinned config, index, layer shards)",
)
def test_layer0_real_weights(tmp_path):
    out = tmp_path / "report.json"
    subprocess.run(
        [
            sys.executable,
            str(TOOL),
            "--weights",
            os.environ["RLK_QWEN3_6_WEIGHTS"],
            "--out",
            str(out),
        ],
        check=True,
        cwd=ROOT,
    )
    report = json.loads(out.read_text())
    assert report["index_sha256_matches_manifest"] and report["layout_ok"]
    assert all(report["group_major_bitwise"].values())
    assert all(report["prefill_then_decode_bitwise"].values())
    assert report["rel_err_rlk_vs_fp64"] < 1e-2
