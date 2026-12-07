# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Item 60: multimodal RL full chain on real Kimi-K3.1 tensors (H20, strict env).

Needs the 4-layer text cache, the MoonViT weights, the range-fetched media-token embedding rows,
a CUDA SM90 device and ``CUBLAS_WORKSPACE_CONFIG=:16:8`` / ``CUBLASLT_WORKSPACE_SIZE=1``. Each
missing prerequisite skips the module with its own reason.
"""

import os

import pytest
import torch

from rl_engine.validation.k31_chain import weights as W
from rl_engine.validation.k31_mm_rl import data as D
from rl_engine.validation.k31_mm_rl.vision import vision_available

_ok, _why = W.cache_available()
_vok, _vwhy = vision_available()
_sok, _swhy = D.special_available()
pytestmark = [
    pytest.mark.skipif(not _ok, reason=_why or "tensor cache missing"),
    pytest.mark.skipif(not _vok, reason=_vwhy),
    pytest.mark.skipif(not _sok, reason=_swhy),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (H20)"),
    pytest.mark.skipif(
        os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":16:8"
        or os.environ.get("CUBLASLT_WORKSPACE_SIZE") != "1",
        reason="strict det-GEMM env (CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1)",
    ),
]


@pytest.fixture(scope="module")
def res():
    from rl_engine.validation.k31_mm_rl.matrix import Env
    from rl_engine.validation.k31_mm_rl.run import run_all

    return run_all(Env(), log=lambda s: None)


@pytest.mark.parametrize("row", ["A0", "A0p", "T0", "C0", "C1", "C2"])
def test_bitwise_rows(res, row):
    r = res["rows"][row]
    assert r["bitwise_zero"], r.get("first_drift")


def test_ws1_covers_every_stage(res):
    st = res["rows"]["A0"]["stages"]
    for k in ("vision", "merge", "chain", "logp"):
        assert st[k]["bitwise_zero"], k
    assert res["fixtures"]["ws1"].lay.fx.total > 2048  # the DSA layer really selects


@pytest.mark.parametrize("row", ["U0", "U1", "U2", "W2", "W2g"])
def test_update_is_bitwise_invariant(res, row):
    r = res["rows"][row]
    assert r["grads_bitwise_equal_ref"] and r["weights_bitwise_equal_ref"], row


def test_update_changes_the_policy(res):
    f = res["rows"]["flow"]
    assert f["versions"] == [0, 1] and f["adapters_changed"]
    assert f["checksum_v0"] != f["checksum_v1"] and f["sync"]["checksum_matches_trainer"]
    assert f["v1_logp_differs_from_v0"]
    assert f["grad_norm"] > 0 and f["adapter_delta_rel"] > 0


@pytest.mark.parametrize("row", ["M1", "M2", "M4", "M5", "M6"])
def test_ablation_detected_with_first_drift(res, row):
    from rl_engine.contracts.diagnostics.k31_mm_rl import mm_row

    r = res["rows"][row]
    assert r["detected"], row
    assert r["first_drift"]["stage"] == mm_row(row).first_stage


def test_copied_features_hide_the_vit_drift(res):
    r = res["rows"]["M3"]
    assert r["copy_hides_drift"], "copy ablation must be bitwise clean while the re-encode drifts"


def test_soft_token_mask_changes_loss_and_active_rows(res):
    r = res["rows"]["M5"]
    assert r["active_rows_with_soft"] > r["active_rows_contract"]
    assert r["loss_with_soft_tokens"] != r["loss_contract"]


def test_verdicts_all_pass(res):
    from rl_engine.validation.k31_mm_rl.run import verdicts

    bad = {k: v for k, v in verdicts(res["rows"]).items() if not v}
    assert not bad, bad


def test_hf_reference_is_reported_not_claimed(res):
    r = res["rows"]["HF"]
    assert r["merge_equal_to_hf_transcription"]
    assert "no zero claim" in r["chain"]["note"]
