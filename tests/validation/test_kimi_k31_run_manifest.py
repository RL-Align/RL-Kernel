# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU tests for row 55's run manifest topology (#992 kimi-k31.comparison-run.v1)."""

import pytest

from tools.validation import kimi_k31_run_manifest as manifest


def _launch(**extra):
    train = (
        "--rollout-max-response-len 3072 --rollout-seed 1234 --colocate "
        "--rollout-temperature 1 --loss-type policy_loss"
    )
    launch = {
        "train_args": train,
        "layers": 4,
        "num_nodes": 2,
        "script_args": {
            "model_name": "Kimi-K3.1-4layer-896e-fixture", "rollout_max_concurrency": 64,
        },
        "derived": {
            "tensor_parallel_size": 4, "expert_parallel_size": 8, "pipeline_parallel_size": 1,
            "context_parallel_size": 1, "rollout_tp_size": 4, "rollout_ep_size": 1,
            "rollout_attn_dp_size": 1, "num_gpus": 8,
        },
    }  # fmt: skip
    launch.update(extra)
    return launch


def test_topology_records_the_launch_hardware_and_layout():
    _, _, topo = manifest.workload_and_sampling(_launch(hardware="H100"))
    assert topo["gpu"] == "H100" and topo["nodes"] == 2 and topo["gpus_per_node"] == 4
    assert topo["actor"] == {"tp": 4, "pp": 1, "cp": 1, "ep": 8, "dp": 2}
    assert topo["rollout"]["tp"] == 4 and topo["rollout"]["engines"] == 2


def test_launch_without_hardware_is_b200():
    # launch.json written before the --hardware option: every such run was on B200
    _, _, topo = manifest.workload_and_sampling(_launch())
    assert topo["gpu"] == "B200"


def _report(**extra):
    report = {
        "schema_version": "kimi_k31.checkpoint_verification_report.v1", "mode": "full",
        "manifest_digest": "ab" * 32, "index_verified": True,
        "expected_identity": {
            "repo_id": "moonshotai/Kimi-K3.1-Pro",
            "commit_sha": "80aff651e9b2d2f5b9f70f92a0a7a77054418e16",
        },
        "all_shards_verified_locally": True, "shard_digests_verified": True,
        "verified_shards_count": 96, "unverified_shards_count": 0, "total_shards": 96,
    }  # fmt: skip
    report.update(extra)
    return report


def test_full_checkpoint_revision_comes_from_a_full_verification_report():
    ckpt = manifest.verified_checkpoint(_report())
    assert ckpt["commit_sha"] == "80aff651e9b2d2f5b9f70f92a0a7a77054418e16"
    assert ckpt["verified_shards"] == 96 and ckpt["repo_id"] == "moonshotai/Kimi-K3.1-Pro"


@pytest.mark.parametrize(
    "bad",
    [
        {"mode": "structure"},
        {"verified_shards_count": 95},
        {"unverified_shards_count": 1},
        {"all_shards_verified_locally": False},
        {"shard_digests_verified": False},
        {"index_verified": False},
        {"total_shards": 0, "verified_shards_count": 0},
        {"expected_identity": {"commit_sha": "80aff651"}},
        {"schema_version": "other"},
    ],
)
def test_partial_or_unpinned_reports_are_refused(bad):
    with pytest.raises(ValueError):
        manifest.verified_checkpoint(_report(**bad))


def test_full_checkpoint_build_needs_the_report(tmp_path):
    import json

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    arm_dir, run_root = tmp_path / "native", tmp_path
    arm_dir.mkdir()
    launch = _launch(run_id="r-native")
    launch["script_args"]["hf_checkpoint"] = str(ckpt)
    (arm_dir / "launch.json").write_text(json.dumps(launch))
    (run_root / "revisions.json").write_text(json.dumps({"miles_dirty": False}))
    (run_root / "env.json").write_text("{}")
    with pytest.raises(ValueError, match="--checkpoint-report"):
        manifest.build(arm_dir, "native", run_root, "sha256:" + "0" * 64, tmp_path / "d")
