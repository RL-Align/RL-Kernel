# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Rows 11-14 gate and survey scripts (RFC #1015): what counts as a pass."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import types

import pytest
import torch

from rl_engine.models.vidu_s3 import streaming as S

from .test_vs3_streaming_replay import _replay_kernels, _session

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


@pytest.mark.parametrize("variant", ["avatar-pro", "avatar-mini"])
def test_every_gated_gradient_exists(variant):
    from benchmarks.vidu_s3.streaming_replay_gate import GRAD_NAMES, grads_match

    cfg, fx, inputs = _session(variant, chunks=3)
    ro = S.rollout(fx, inputs)
    tfx = fx.trainable()
    assert not any(t.requires_grad for w in tfx.blocks for k, t in w.items() if "adamod" in k)
    rp = S.replay(tfx, inputs, ro.trace, (2, 3), kernels=_replay_kernels(cfg))
    S.probe_loss(rp.velocities).backward()
    grads = S.grad_digests(tfx, GRAD_NAMES)
    assert len(grads) == len(GRAD_NAMES) * cfg.num_layers
    assert grads_match(grads, dict(grads))


def test_missing_gradients_never_match():
    from benchmarks.vidu_s3.streaming_replay_gate import grads_match

    assert not grads_match({}, {})
    assert not grads_match({"0.w": None}, {"0.w": None})
    assert not grads_match({"0.w": "aa", "1.w": None}, {"0.w": "aa", "1.w": None})
    assert not grads_match({"0.w": "aa"}, {"0.w": "bb"})
    assert grads_match({"0.w": "aa"}, {"0.w": "aa"})


def test_prior_art_script_runs_by_path_without_pythonpath(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    script = ROOT / "benchmarks/vidu_s3/joint_attention_prior_art.py"
    done = subprocess.run(
        [sys.executable, str(script), "--help"], cwd=tmp_path, env=env, capture_output=True
    )
    assert done.returncode == 0, done.stderr.decode()[-2000:]


def test_flashinfer_ragged_plans_once_per_shape(monkeypatch):
    from benchmarks.vidu_s3 import joint_attention_prior_art as survey

    plans = []

    class Wrapper:
        def __init__(self, *_):
            pass

        def plan(self, *args, **_):
            plans.append(args)

        def run(self, q, k, v):
            return q

    stub = types.SimpleNamespace(BatchPrefillWithRaggedKVCacheWrapper=Wrapper)
    monkeypatch.setitem(sys.modules, "flashinfer", stub)
    fake = types.SimpleNamespace(**{n: getattr(torch, n) for n in ("uint8", "int32")})
    fake.empty = lambda *a, **k: None
    fake.arange = lambda n, dtype, device: torch.arange(n, dtype=dtype)
    monkeypatch.setattr(survey, "torch", fake)
    fn = survey._flashinfer_ragged(False)
    q, k = torch.zeros(2, 3, 4, 8), torch.zeros(2, 5, 4, 8)
    for _ in range(3):
        assert fn(q, k, k).shape == q.shape
    assert len(plans) == 1
    fn(q[:1], k[:1], k[:1])
    assert len(plans) == 2


def test_partial_error_is_not_a_pass():
    pytest.importorskip("matplotlib")
    from benchmarks.vidu_s3.plot_joint_attention import cell_text

    good, bad, err = {"batch": True}, {"batch": {"2": True, "4": False}}, {"error": "x"}
    assert cell_text([good] * 10, "batch") == (True, "\u2713 10/10")
    assert cell_text([good] * 9 + [err], "batch") == (False, "\u2717 9/10 (1 error)")
    assert cell_text([good, bad], "batch") == (False, "\u2717 1/2")
    assert cell_text([err, err], "batch") == (None, "error")
    assert cell_text([good], "rows") == (None, "n/a")
