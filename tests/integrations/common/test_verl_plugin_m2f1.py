# SPDX-License-Identifier: Apache-2.0
"""CPU evidence-contract checks; no AMD training or capacity claim."""

import copy
import json

import pytest
import torch

from rl_engine.integrations.orchestrators.verl.m2f1 import (
    strict_response_parity,
    validate_actor_placement,
)
from rl_engine.integrations.orchestrators.verl.m2f1_report import verify_run
from rl_engine.integrations.orchestrators.verl.plugin_launch import (
    launch_plan,
    load_profile,
    m2f1_arguments,
    runtime_preflight,
)


def placement():
    return [
        dict(
            rank=rank,
            pp=rank // 8,
            dp=rank % 8,
            ep=rank % 8,
            expert_dp=0,
            node_ip=f"node{rank // 8}",
            physical_gpu=rank % 8,
            device=dict(pci_bus_id=str(rank % 8), architecture="gfx942:sramecc+"),
            runtime=dict(commit="CPU_FIXTURE"),
            groups=dict(
                dp=list(range(rank // 8 * 8, rank // 8 * 8 + 8)),
                ep=list(range(rank // 8 * 8, rank // 8 * 8 + 8)),
                pp=[rank % 8, rank % 8 + 8],
                expert_dp=[rank],
            ),
        )
        for rank in range(16)
    ]


@pytest.mark.parametrize(
    "field,value",
    [
        ("node_ip", "wrong"),
        ("physical_gpu", 7),
        ("ep", 1),
        ("expert_dp", 1),
        ("device", dict(pci_bus_id="0", architecture="gfx950")),
        ("runtime", dict(commit="other")),
        ("groups", {}),
    ],
)
def test_actual_placement_rejects_different_physical_or_communicator_map(field, value):
    records = placement()
    validate_actor_placement(records, ["node0", "node1"])
    records[0][field] = value
    with pytest.raises(ValueError):
        validate_actor_placement(records, ["node0", "node1"])


def test_strict_response_bits_include_signed_zero_and_ignore_padding():
    left = torch.tensor([[0.0, -1.0, float("nan")]])
    right = torch.tensor([[0.0, -1.0, 77.0]])
    mask = torch.tensor([[1, 1, 0]])
    assert strict_response_parity(left, right, mask)["compared_tokens"] == 2
    right[0, 0] = -0.0
    with pytest.raises(RuntimeError, match="bit mismatches"):
        strict_response_parity(left, right, mask)
    with pytest.raises(TypeError):
        strict_response_parity(left.bfloat16(), right, mask)
    with pytest.raises(ValueError):
        strict_response_parity(left, left, torch.ones_like(mask))
    with pytest.raises(ValueError):
        strict_response_parity(left, left, mask * 2)


def test_execution_command_requires_explicit_optimizer_and_three_updates(tmp_path):
    plan = launch_plan(
        load_profile("M2F-1"), checkpoint="/model path", train="/train", validation="/val"
    )
    kwargs = dict(
        node_ips=["node0", "node1"],
        ray_address="auto",
        output=tmp_path,
        steps=3,
        learning_rate=1e-4,
        weight_decay=0.0,
    )
    command = m2f1_arguments(plan, **kwargs)
    assert command[:3] == ["python", "-m", "verl.trainer.main_ppo"]
    assert command[6] == "dsv4_rocm_m2f1"
    assert "actor_rollout_ref.actor.optim.weight_decay=0.0" in command
    for bad in (
        dict(steps=2),
        dict(node_ips=["node0", "node0"]),
        dict(node_ips=["node1", "node0"]),
        dict(learning_rate=float("nan")),
        dict(weight_decay=-1.0),
    ):
        with pytest.raises(ValueError):
            m2f1_arguments(plan, **dict(kwargs, **bad))


def test_preflight_cannot_execute_on_cpu():
    if torch.version.hip:
        pytest.skip("CPU-only negative preflight")
    with pytest.raises(ValueError, match="pinned ROCm torch"):
        runtime_preflight("/missing", "/missing", "/missing", ["node0", "node1"], "auto")


@pytest.fixture
def receipts(tmp_path):
    def write(name, value):
        (tmp_path / name).write_text(json.dumps(value))

    actors = placement()
    write("launch.json", dict(steps=3, node_ips=["node0", "node1"]))
    write("actor-placement.json", dict(ranks=actors))
    metrics = []
    for version in range(4):
        spec = dict(shape=[16, 2], dtype="torch.bfloat16", sha256=f"{version:064x}")
        write(
            f"policy-v{version}.json",
            dict(weight_version=version, checkpoint="f" * 64, manifest={"embed.weight": spec}),
        )
        for engine in range(2):
            for tp in range(8):
                actor = actors[engine * 8 + tp]
                record = {
                    key: actor[key] for key in ("device", "runtime", "node_ip", "physical_gpu")
                }
                record.update(
                    engine=engine,
                    tp_rank=tp,
                    weight_version=version,
                    checkpoint="f" * 64,
                    parameter_load_completed=True,
                    sync_seconds=0.1,
                    peak_allocated_bytes=1024,
                    verified_original_tensors={
                        "embed.weight": dict(
                            shape=[2, 2],
                            dtype=spec["dtype"],
                            sha256=f"{tp + version:064x}",
                            logical_sha256=spec["sha256"],
                            tp_partition=dict(
                                axis=0, start=tp * 2, stop=tp * 2 + 2, logical_shape=spec["shape"]
                            ),
                        )
                    },
                )
                write(f"rollout-engine{engine}-tp{tp}-v{version}.json", record)
        if not version:
            continue
        for rank in range(16):
            write(
                f"actor-rank{rank}-v{version}.json",
                dict(
                    rank=rank,
                    weight_version=version,
                    placement=actors[rank],
                    gradients_finite=True,
                    gradients_nonzero=True,
                    changed_parameters=["weight"],
                    peak_allocated_bytes=2048,
                    parity=(
                        []
                        if rank < 8
                        else [
                            dict(
                                compared_tokens=9,
                                mismatch_count=0,
                                mean_abs_logprob_diff=0.0,
                                nonzero_advantages=1,
                            )
                        ]
                    ),
                ),
            )
        metrics.append(
            dict(
                step=version,
                data={"perf/throughput": 100.0, "perf/time_per_step": 1.0, "timing_s/step": 1.0},
            )
        )
    (tmp_path / "metrics.jsonl").write_text("\n".join(json.dumps(m) for m in metrics))
    return tmp_path


def test_complete_receipts_and_performance_window(receipts):
    report = verify_run(receipts)
    assert report["effective_updates"] == 3 and report["mismatch_count"] == 0
    assert report["steps"][0]["compared_tokens"] == 72
    assert report["steps"][0]["tokens_per_second"] == 1600
    assert report["amd_historical_comparison"].startswith("NOT_RUN")
    with pytest.raises(ValueError):
        verify_run(receipts, warmup=1, measured=3)


@pytest.mark.parametrize(
    "name,field,value",
    [
        ("actor-rank8-v2.json", "parity", []),
        ("actor-rank0-v3.json", "changed_parameters", []),
        ("actor-rank1-v1.json", "gradients_nonzero", False),
        ("rollout-engine1-tp7-v3.json", "weight_version", 2),
        ("rollout-engine1-tp0-v1.json", "verified_original_tensors", {}),
        ("rollout-engine0-tp0-v0.json", "checkpoint", "wrong"),
    ],
)
def test_receipts_reject_missing_effective_updates_or_engine_evidence(receipts, name, field, value):
    path = receipts / name
    record = json.loads(path.read_text())
    record[field] = value
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        verify_run(receipts)


def test_tp_gap_or_cross_engine_byte_difference_fails(receipts):
    path = receipts / "rollout-engine1-tp0-v3.json"
    record = json.loads(path.read_text())
    original = copy.deepcopy(record)
    record["verified_original_tensors"]["embed.weight"]["sha256"] = "bad"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="disagree"):
        verify_run(receipts)
    for engine in range(2):
        original["engine"] = engine
        original["verified_original_tensors"]["embed.weight"]["tp_partition"]["start"] = 1
        (receipts / f"rollout-engine{engine}-tp0-v3.json").write_text(json.dumps(original))
    with pytest.raises(ValueError, match="partition"):
        verify_run(receipts)
