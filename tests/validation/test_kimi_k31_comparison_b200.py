# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU tests for the labelled B200 scope mode around #992's comparison checker."""

from __future__ import annotations

import copy

import pytest

from tools.validation import kimi_k31_comparison as upstream
from tools.validation import kimi_k31_comparison_b200 as b200

pytestmark = pytest.mark.unit
MILES_REV = min(upstream.MILES_REVISIONS)


def b200_pair():
    native = {
        "schema": "kimi-k31.comparison-run.v1", "arm": "native", "run_id": "n",
        "state": "observed", "rlk_revision": "f" * 40,
        "match": {
            "model_revision": "fixture:" + "a" * 64, "miles_revision": MILES_REV,
            "megatron_revision": "b" * 40, "sglang_revision": "c" * 40,
            "image_digest": "sha256:" + "d" * 64, "dataset_sha256": "e" * 64,
            "topology": {
                "gpu": "B200", "nodes": 1, "gpus_per_node": 8,
                "actor": {"tp": 8, "pp": 1, "cp": 1, "ep": 8, "dp": 1},
                "rollout": {"tp": 8, "ep": 1, "attention_dp": 1, "engines": 1},
                "colocated": True,
            },
            "workload": {"prompts": 8}, "sampling": {"temperature": 1.0},
            "precision": "W4A16", "algorithm": "score_centering", "seed": 1234, "steps": 6,
        },
        "provenance": {"actual_mode": "native"},
    }  # fmt: skip
    strict = copy.deepcopy(native)
    strict.update(arm="strict", run_id="s", provenance={
        "actual_mode": "strict", "fallback_count": 0, "independent_logp": True,
        "train_backend_ids": ["kda:cuda"], "rollout_backend_ids": ["kda:kda-recurrent-cuda-v1"],
    })  # fmt: skip
    return native, strict


def test_upstream_rejects_b200_and_labelled_mode_accepts():
    native, strict = b200_pair()
    # the fixture is not the Hub revision; with that pin met, the 32xH200 topology pin fires
    with pytest.raises(ValueError, match="Wrong model revision"):
        upstream.compare(copy.deepcopy(native), copy.deepcopy(strict))
    pinned = copy.deepcopy(native), copy.deepcopy(strict)
    for run in pinned:
        run["match"]["model_revision"] = upstream.MODEL_REV
    with pytest.raises(ValueError, match="H200 recipe layout"):
        upstream.compare(*pinned)
    report = b200.compare(native, strict)
    assert report["schema"] == "kimi-k31.comparison-check.v1" and report["conditions_match"] is True
    assert report["checker_mode"] == b200.MODE
    assert report["upstream_checker"]["result"] == "rejected"
    assert "Wrong model revision" in report["upstream_checker"]["reason"]
    # the report carries the real B200 conditions, so #995's bundle can bind run.json to it
    assert report["match"] == native["match"]
    assert report["substituted_values"]["topology.gpu"] == "B200"
    assert report["substituted_values"]["model_revision"].startswith("fixture:")
    # the inputs are not modified
    assert native["match"]["topology"]["gpu"] == "B200"


def test_device_identity_is_compared_when_recorded_and_never_claimed_otherwise():
    native, strict = b200_pair()
    report = b200.compare(native, strict)
    assert report["device_identity"] == "not recorded"
    assert "placeholder" not in repr(report)
    nodes = [{"node_id": "n0", "devices": [{"uuid": "u0", "name": "NVIDIA B200"}]}]
    for run in (native, strict):
        run["match"]["topology"].update(gpu_actual="B200", gpu_nodes=copy.deepcopy(nodes))
    report = b200.compare(native, strict)
    assert report["device_identity"] == "matched" and report["match"] == native["match"]
    strict["match"]["topology"]["gpu_nodes"][0]["devices"][0]["uuid"] = "u1"
    with pytest.raises(ValueError, match="Unmatched scope field"):
        b200.compare(native, strict)


@pytest.mark.parametrize(
    "dotted,value",
    [
        ("topology.nodes", 2),
        ("topology.actor", {"tp": 4}),
        ("model_revision", "fixture:" + "0" * 64),
    ],
)
def test_scope_fields_must_still_match_between_arms(dotted, value):
    native, strict = b200_pair()
    b200._set(strict["match"], dotted, value)
    with pytest.raises(ValueError, match="Unmatched scope field"):
        b200.compare(native, strict)


@pytest.mark.parametrize(
    "key,value",
    [("seed", 1), ("steps", 7), ("sampling", {"temperature": 0.5}), ("workload", {"prompts": 4})],
)
def test_non_scope_mismatch_is_still_rejected_by_992(key, value):
    native, strict = b200_pair()
    strict["match"][key] = value
    with pytest.raises(ValueError, match="Unmatched conditions"):
        b200.compare(native, strict)


def test_992_strict_provenance_and_pins_still_apply():
    native, strict = b200_pair()
    strict["provenance"]["fallback_count"] = 1
    with pytest.raises(ValueError, match="Strict path"):
        b200.compare(native, strict)
    native, strict = b200_pair()
    for run in (native, strict):
        run["match"]["precision"] = "BF16"
    with pytest.raises(ValueError, match="native workload"):
        b200.compare(native, strict)
    native, strict = b200_pair()
    for run in (native, strict):
        run["match"]["miles_revision"] = "0" * 40
    with pytest.raises(ValueError, match="Miles"):
        b200.compare(native, strict)


def _cli(tmp_path, native, strict, *extra):
    import json
    import subprocess
    import sys

    (tmp_path / "n.json").write_text(json.dumps(native))
    (tmp_path / "s.json").write_text(json.dumps(strict))
    out = tmp_path / "c.json"
    if out.exists():
        out.unlink()
    proc = subprocess.run(
        [sys.executable, "-m", "tools.validation.kimi_k31_comparison_b200",
         "--native", str(tmp_path / "n.json"), "--strict", str(tmp_path / "s.json"),
         "--out", str(out), *extra],
        capture_output=True,
    )  # fmt: skip
    return proc.returncode, json.loads(out.read_text())


def test_strict_provenance_only_failure_gives_a_labelled_conditions_only_record(tmp_path):
    native, strict = b200_pair()
    strict["provenance"].update(independent_logp=False, rollout_backend_ids=[])
    rc, record = _cli(tmp_path, native, strict)
    assert rc == 2
    assert record["schema"] == b200.CONDITIONS_ONLY != "kimi-k31.comparison-check.v1"
    assert record["strict_provenance"]["accepted"] is False
    assert record["strict_provenance"]["failures"] == [
        "rollout_backend_ids empty",
        "independent_logp is not true",
    ]
    assert "Missing rollout_backend_ids" in record["upstream_rejection"]
    # the observed provenance is kept, not the stub
    assert record["strict_provenance"]["observed"]["independent_logp"] is False
    assert record["match"] == native["match"]


def test_other_mismatches_still_give_a_rejection_even_with_bad_provenance(tmp_path):
    native, strict = b200_pair()
    strict["provenance"]["independent_logp"] = False
    strict["match"]["seed"] = 7
    rc, record = _cli(tmp_path, native, strict)
    assert rc == 1
    assert record["schema"] == "kimi-k31.comparison-rejection.v1"
    assert "Unmatched conditions: seed" in record["reason"]


def test_a_passing_pair_gives_a_comparison_check(tmp_path):
    rc, record = _cli(tmp_path, *b200_pair())
    assert rc == 0 and record["schema"] == "kimi-k31.comparison-check.v1"


def _policy_pair():
    native, strict = b200_pair()
    for run in (native, strict):
        run["match"]["algorithm"] = "policy_loss"
    return native, strict


def test_policy_loss_cell_is_rejected_without_the_loss_mode(tmp_path):
    rc, record = _cli(tmp_path, *_policy_pair())
    assert rc == 1
    assert "Do not substitute a different native workload" in record["reason"]


def test_loss_mode_never_gives_a_comparison_check(tmp_path):
    native, strict = _policy_pair()
    rc, record = _cli(tmp_path, native, strict, "--substitute-loss")
    assert rc == 2
    assert record["schema"] == b200.CONDITIONS_ONLY
    assert record["checker_mode"] == b200.LOSS_MODE
    assert "algorithm" in record["substituted_fields"]
    assert record["substituted_values"]["algorithm"] == "policy_loss"
    assert record["match"]["algorithm"] == "policy_loss"
    assert record["strict_provenance"] == {
        "accepted": True, "failures": [], "observed": strict["provenance"],
    }  # fmt: skip


def test_loss_mode_still_reports_provenance_failures(tmp_path):
    native, strict = _policy_pair()
    strict["provenance"]["fallback_count"] = 2
    rc, record = _cli(tmp_path, native, strict, "--substitute-loss")
    assert rc == 2
    assert record["strict_provenance"]["accepted"] is False
    assert record["strict_provenance"]["failures"] == ["fallback_count=2"]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda n, s: s["match"].update(algorithm="score_centering"),  # arms differ
        lambda n, s: (n["match"].update(algorithm="score_centering"),
                      s["match"].update(algorithm="score_centering")),  # nothing to substitute
        lambda n, s: s["match"].update(precision="BF16"),  # other #992 pins still apply
    ],
)  # fmt: skip
def test_loss_mode_rejections(tmp_path, mutate):
    native, strict = _policy_pair()
    mutate(native, strict)
    rc, record = _cli(tmp_path, native, strict, "--substitute-loss")
    assert rc == 1
    assert record["schema"] == "kimi-k31.comparison-rejection.v1"
    assert record["checker_mode"] == b200.LOSS_MODE


def test_scope_mode_is_labelled_with_the_cells_gpu():
    native, strict = b200_pair()
    for run in (native, strict):
        run["match"]["topology"].update(gpu="H100", gpus_per_node=4)
        run["match"]["topology"]["actor"].update(tp=4, ep=4)
        run["match"]["topology"]["rollout"].update(tp=4)
    report = b200.compare(native, strict)
    assert report["schema"] == "kimi-k31.comparison-check.v1"
    assert report["checker_mode"] == "h100-reduced-fixture-scope-substituted"
    assert "H100 reduced-fixture cell" in report["acceptance"]
    assert b200.modes(native)[1] == "h100-reduced-fixture-scope-and-loss-substituted"
    # a B200 cell keeps the published labels
    assert b200.modes(b200_pair()[0]) == (b200.MODE, b200.LOSS_MODE)


def test_full_checkpoint_cell_is_labelled_as_such():
    # row 53's 4 x 8 cell: the pinned Hub revision and the recipe layout, only the GPU differs
    native, strict = b200_pair()
    for run in (native, strict):
        run["match"]["model_revision"] = b200.upstream.MODEL_REV
        run["match"]["topology"].update(b200.SCOPE_TOPOLOGY, gpu="B200")
    report = b200.compare(native, strict)
    assert report["checker_mode"] == "b200-full-checkpoint-scope-substituted"
    assert "B200 full-checkpoint cell" in report["acceptance"]
    assert report["substituted_values"]["model_revision"] == b200.upstream.MODEL_REV
    assert report["substituted_values"]["topology.gpu"] == "B200"
    assert "H200" in report["upstream_checker"]["reason"]
    assert report["substituted_diffs"] == {"topology.gpu": {"run": "B200", "pinned": "H200"}}


def test_cp1_full_checkpoint_cell_lists_cp_as_substituted():
    # row 53 with CP1 (strict KDA has no CP contract): cp 2 -> 1, TP / PP / EP unchanged
    native, strict = b200_pair()
    for run in (native, strict):
        run["match"]["model_revision"] = b200.upstream.MODEL_REV
        run["match"]["topology"].update(b200.SCOPE_TOPOLOGY, gpu="B200")
        run["match"]["topology"]["actor"] = {**b200.SCOPE_TOPOLOGY["actor"], "cp": 1}
    report = b200.compare(native, strict)
    assert report["checker_mode"] == "b200-full-checkpoint-scope-substituted"
    assert report["substituted_values"]["topology.actor"]["cp"] == 1
    assert report["substituted_diffs"] == {
        "topology.gpu": {"run": "B200", "pinned": "H200"},
        "topology.actor.cp": {"run": 1, "pinned": 2},
    }
