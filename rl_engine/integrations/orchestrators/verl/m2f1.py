# SPDX-License-Identifier: Apache-2.0
"""Runtime attestation and retained evidence for the two-node Plugin regression."""

import json
import os
from pathlib import Path


def enabled():
    return os.environ.get("RLK_PLUGIN_M2F1") == "1"


def nodes():
    ips = os.environ.get("RLK_PLUGIN_NODE_IPS", "").split(",")
    if len(ips) != 2 or not all(ips) or len(set(ips)) != 2:
        raise ValueError("M2F-1 requires two ordered, distinct Ray node IPs")
    return ips


def write_receipt(name, record):
    root = Path(os.environ["RLK_PLUGIN_OUTPUT"])
    root.mkdir(parents=True, exist_ok=True)
    path = root / name
    temporary = path.with_suffix(f".{os.getpid()}.pending")
    temporary.write_text(json.dumps(record, indent=2))
    temporary.replace(path)


def _same_runtime(a, b):
    """Equal runtime identities, ignoring the host kernel release, which is still recorded."""
    return {k: v for k, v in a.items() if k != "kernel"} == {k: v for k, v in b.items() if k != "kernel"}


def validate_actor_placement(records, node_ips):
    if len(records) != 16 or {r["rank"] for r in records} != set(range(16)):
        raise ValueError("M2F-1 needs exactly 16 distinct Actor ranks")
    devices = set()
    for r in records:
        if r["device"]["architecture"].split(":", 1)[0] != "gfx942":
            raise ValueError("this M2F-1 candidate targets the MI308X gfx942 operator path")
        if not _same_runtime(r["runtime"], records[0]["runtime"]):
            raise ValueError("Actor ranks have different runtime/source identities")
        pp, dp = divmod(r["rank"], 8)
        if (
            (r["pp"], r["dp"], r["ep"], r["expert_dp"]) != (pp, dp, dp, 0)
            or r["node_ip"] != node_ips[pp]
            or r["physical_gpu"] != dp
        ):
            raise ValueError("actual Actor rank/node/GPU/EP order differs from M2F-1")
        groups = dict(
            dp=list(range(pp * 8, pp * 8 + 8)),
            ep=list(range(pp * 8, pp * 8 + 8)),
            pp=[dp, dp + 8],
            expert_dp=[r["rank"]],
        )
        if r["groups"] != groups:
            raise ValueError("actual MCore communicator membership differs from M2F-1")
        key = (r["node_ip"], r["device"]["pci_bus_id"])
        if key in devices:
            raise ValueError("Actor ranks share a physical GPU")
        devices.add(key)
    return records


def attest_actor():
    import ray
    import torch.distributed as dist
    from megatron.core import parallel_state as mpu

    from rl_engine.integrations.common.device_identity import hip_device_identity

    from .runtime_versions import runtime_identity

    gpu_ids = ray.get_runtime_context().get_accelerator_ids().get("GPU", [])
    if len(gpu_ids) != 1:
        raise ValueError("M2F-1 Actor must have one explicit Ray GPU assignment")
    record = dict(
        rank=dist.get_rank(),
        pp=mpu.get_pipeline_model_parallel_rank(),
        dp=mpu.get_data_parallel_rank(),
        ep=mpu.get_expert_model_parallel_rank(),
        expert_dp=mpu.get_expert_data_parallel_rank(),
        physical_gpu=int(gpu_ids[0]),
        node_ip=ray.util.get_node_ip_address(),
        device=hip_device_identity(),
        groups={},
        runtime=runtime_identity(),
        pid=os.getpid(),
    )
    for name, group in (
        ("pp", mpu.get_pipeline_model_parallel_group()),
        ("dp", mpu.get_data_parallel_group()),
        ("ep", mpu.get_expert_model_parallel_group()),
        ("expert_dp", mpu.get_expert_data_parallel_group()),
    ):
        record["groups"][name] = dist.get_process_group_ranks(group)
    records = [None] * dist.get_world_size()
    dist.all_gather_object(records, record)
    validate_actor_placement(records, nodes())
    if dist.get_rank() == 0:
        write_receipt("actor-placement.json", dict(ranks=records))
    dist.barrier()
    path = Path(os.environ["RLK_PLUGIN_OUTPUT"]) / "actor-placement.json"
    try:
        visible = json.loads(path.read_text()) == dict(ranks=records)
    except (OSError, ValueError):
        visible = False
    visibility = [None] * dist.get_world_size()
    dist.all_gather_object(visibility, visible)
    if not all(visibility):
        raise ValueError("Plugin output must be a coherent shared filesystem on both nodes")
    return record


def rollout_identity(worker):
    import socket

    import psutil
    from vllm.distributed import get_pp_group, get_tp_group

    from rl_engine.integrations.common.device_identity import hip_device_identity

    from .runtime_versions import runtime_identity

    replica = int(os.environ["VERL_REPLICA_RANK"])
    tp = get_tp_group()
    if replica not in (0, 1) or tp.world_size != 8 or get_pp_group().world_size != 1:
        raise ValueError("M2F-1 requires two PP1/TP8 Rollout engines")
    # The mp workers inherit the server's physical device list. Their native
    # local_rank is the TP rank in this node-local, DP1 engine.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if visible != [str(i) for i in range(8)] or worker.local_rank != tp.rank_in_group:
        raise ValueError("Rollout physical GPU order differs from M2F-1")
    local_addresses = {
        address.address.split("%", 1)[0]
        for addresses in psutil.net_if_addrs().values()
        for address in addresses
    }
    host_ip = nodes()[replica]
    if host_ip not in local_addresses:
        raise ValueError("Rollout engine is on the wrong allocated node")
    identity = dict(
        engine=replica,
        tp_rank=tp.rank_in_group,
        node_ip=host_ip,
        physical_gpu=worker.local_rank,
        hostname=socket.gethostname(),
        pid=os.getpid(),
        device=hip_device_identity(),
        runtime=runtime_identity(),
    )
    actors = json.loads(
        (Path(os.environ["RLK_PLUGIN_OUTPUT"]) / "actor-placement.json").read_text()
    )
    actor = next(r for r in actors["ranks"] if r["rank"] == replica * 8 + tp.rank_in_group)
    if identity["device"]["pci_bus_id"] != actor["device"]["pci_bus_id"]:
        raise ValueError("colocated Actor/Rollout ranks refer to different physical GPUs")
    if not _same_runtime(identity["runtime"], actor["runtime"]):
        raise ValueError("colocated Actor/Rollout runtime/source identities differ")
    return identity


def validate_rollout_receipts(receipts, version):
    expected = {(engine, tp) for engine in range(2) for tp in range(8)}
    actual = {(r["engine"], r["tp_rank"]) for r in receipts}
    if len(receipts) != 16 or actual != expected:
        raise ValueError("missing or duplicate readback from the two TP8 Rollout engines")
    for r in receipts:
        if (
            r["weight_version"] != version
            or not r["parameter_load_completed"]
            or not r["verified_original_tensors"]
        ):
            raise ValueError("incomplete or stale Rollout readback")
    return receipts


def strict_response_parity(actor, rollout, mask):
    import torch

    if actor.dtype != torch.float32 or rollout.dtype != torch.float32:
        raise TypeError("response parity requires original FP32 scores")
    if actor.shape != rollout.shape or actor.shape != mask.shape:
        raise ValueError("response logprob/mask shapes differ")
    if not torch.all((mask == 0) | (mask == 1)):
        raise ValueError("response mask must be binary")
    left, right = actor[mask.bool()].contiguous(), rollout[mask.bool()].contiguous()
    if not left.numel() or not torch.isfinite(left).all() or not torch.isfinite(right).all():
        raise ValueError("response parity needs nonempty finite raw scores")
    mismatch = int((left.view(torch.int32) != right.view(torch.int32)).sum())
    if mismatch:
        raise RuntimeError(f"raw FP32 response logprob bit mismatches: {mismatch}/{left.numel()}")
    return dict(compared_tokens=left.numel(), mismatch_count=0, mean_abs_logprob_diff=0.0)
