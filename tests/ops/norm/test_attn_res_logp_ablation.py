# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Ablation rows of the Kimi-K3.1 AttnRes/norm/LM-head/logp chain (item 51, reduced vocab)."""

import pytest
import torch

from rl_engine.contracts.diagnostics.k31_attnres_logp import ablation_row
from rl_engine.ops.norm.attn_res_logp_ablation import make_problem, run_row

pytestmark = [pytest.mark.ws1, pytest.mark.cuda_only]

if not torch.cuda.is_available():
    pytest.skip("CUDA is required", allow_module_level=True)
if torch.cuda.get_device_capability()[0] != 9:
    pytest.skip("the strict LM-head / logp kernels are SM90-only", allow_module_level=True)

T, K, H, V = 140, 8, 7168, 16384


@pytest.fixture(scope="module")
def prob():
    return make_problem(T, K, H, V, seed=7)


@pytest.mark.parametrize("row_id", ["A0", "A5a", "C0", "C1", "C2"])
def test_strict_rows_are_bitwise(prob, row_id):
    rep = run_row(ablation_row(row_id), prob)
    assert rep["bitwise"], {k: v for k, v in rep["tensors"].items() if v["mismatch"]}
    assert rep["passed"] and rep["first_divergent_boundary"] is None
    assert {"x", "logp"} <= set(rep["tensors"])


@pytest.mark.parametrize(
    "row_id,first_boundary",
    [("A1", "out"), ("A1t", "out"), ("A2", "x"), ("A3", "logits"), ("A4", "logp")],
)
def test_native_rows_drift(prob, row_id, first_boundary):
    rep = run_row(ablation_row(row_id), prob)
    assert not rep["bitwise"] and rep["passed"]
    assert rep["first_divergent_boundary"] == first_boundary
    tok = rep["first_divergent_token"][first_boundary]
    assert isinstance(tok, int) and 0 <= tok < T
    d = rep["tensors"][first_boundary]
    assert d["mismatch"] > 0 and d["max_abs"] > 0


@pytest.mark.parametrize("row_id", ["A5b", "A5c"])
def test_fused_linear_logp_rows_report(prob, row_id):
    rep = run_row(ablation_row(row_id), prob)
    assert rep["passed"] and "logp" in rep["tensors"] and "logits" not in rep["tensors"]
    # the fused AttnRes + norm half stays bitwise whatever the logp fusion does
    assert rep["tensors"]["x"]["mismatch"] == 0.0


def test_rollout_matches_one_big_batch_for_every_slicing(prob):
    from rl_engine.ops.norm.attn_res_logp_ablation import run_rollout
    from rl_engine.ops.norm.attn_res_logp_chain import ChainConfig

    cfg = ChainConfig()
    ref = run_rollout(cfg, prob, (T,))
    for chunks in ((1,), (7,), (64,), (1, 7, 64)):
        got = run_rollout(cfg, prob, chunks)
        for name in ("out", "x", "logits", "logp"):
            assert torch.equal(got[name], ref[name]), (chunks, name)


def test_fused_linear_logp_is_itself_batch_invariant(prob):
    from rl_engine.ops.norm.attn_res_logp_ablation import run_rollout
    from rl_engine.ops.norm.attn_res_logp_chain import ChainConfig

    cfg = ChainConfig(fuse_attn_norm=True, fuse_linear_logp=True)
    ref = run_rollout(cfg, prob, (T,))
    for chunks in ((1,), (7,), (1, 7, 64)):
        got = run_rollout(cfg, prob, chunks)
        assert torch.equal(got["logp"], ref["logp"]), chunks
        assert torch.equal(got["x"], ref["x"]), chunks
