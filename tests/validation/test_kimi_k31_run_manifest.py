# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU tests for row 55's run manifest topology (#992 kimi-k31.comparison-run.v1)."""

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
