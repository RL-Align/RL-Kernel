# SPDX-License-Identifier: Apache-2.0
"""Runtime attestation and retained evidence for the Plugin regression."""

import json
import os
from pathlib import Path


def enabled():
    return os.environ.get("RLK_PLUGIN_M2F1") == "1"


def reconcile_visible_devices(environ=None):
    """Make HIP_VISIBLE_DEVICES equal to CUDA_VISIBLE_DEVICES where both are set and differ.

    verl's vLLMHttpServer sets CUDA_VISIBLE_DEVICES to its replica's Ray GPU ids but leaves the container's
    HIP_VISIBLE_DEVICES, and the HIP runtime aborts when the two differ. The container lists GPUs 0-7 in order, so
    Ray's GPU ids are the HIP device ids and the CUDA value is the one to keep. Returns the value set, or None.
    """  # noqa: E501
    environ = os.environ if environ is None else environ
    cuda, hip = environ.get("CUDA_VISIBLE_DEVICES"), environ.get("HIP_VISIBLE_DEVICES")
    if enabled() and cuda and hip and cuda != hip:
        environ["HIP_VISIBLE_DEVICES"] = cuda
        return cuda
    return None


def deterministic_order():
    """RLK_PLUGIN_DETERMINISTIC_ORDER=1: batch order from the data only (see batch_order.py)."""
    return enabled() and os.environ.get("RLK_PLUGIN_DETERMINISTIC_ORDER") == "1"


def recording():
    """Debug recording of raw data (RLK_PLUGIN_RECORD=1); off, the Plugin writes only its own receipts."""  # noqa: E501
    return enabled() and os.environ.get("RLK_PLUGIN_RECORD") == "1"


def nodes():
    ips = os.environ.get("RLK_PLUGIN_NODE_IPS", "").split(",")
    count = recipe_profile()["hardware"]["nodes"]
    if len(ips) != count or not all(ips) or len(set(ips)) != count:
        raise ValueError(f"the Recipe requires {count} ordered, distinct Ray node IPs")
    return ips


def recipe_profile():
    """The Recipe profile of this run; the launcher puts its name in RLK_PLUGIN_PROFILE."""
    from .plugin_launch import load_profile

    return load_profile(os.environ.get("RLK_PLUGIN_PROFILE", "M2F-1"))


def write_receipt(name, record):
    root = Path(os.environ["RLK_PLUGIN_OUTPUT"])
    root.mkdir(parents=True, exist_ok=True)
    path = root / name
    temporary = path.with_suffix(f".{os.getpid()}.pending")
    temporary.write_text(json.dumps(record, indent=2))
    temporary.replace(path)


def _same_runtime(a, b):
    """Equal runtime identities, ignoring the host kernel release, which is still recorded."""
    return {k: v for k, v in a.items() if k != "kernel"} == {
        k: v for k, v in b.items() if k != "kernel"
    }


def validate_actor_placement(records, node_ips, profile=None):
    """Check every Actor rank against the profile's PP x dense DP grid.

    Megatron orders ranks tp-cp-ep-dp-pp with TP=CP=1: the rank is pp * dense_dp + dp, the EP rank is
    dp % EP and the expert DP rank is dp // EP. Dense DP and EP groups lie inside one stage; an expert DP
    group holds the ranks of one stage with the same EP rank.
    """  # noqa: E501
    profile = profile or recipe_profile()
    actor = profile["actor"]
    # The two-node files say VERIFY_GFX942_OR_GFX950, but only gfx942 is accepted for them.
    architecture = "gfx950" if profile["hardware"]["architecture"] == "gfx950" else "gfx942"
    stages, dense_dp, ep_size = actor["pp"], actor["dense_dp"], actor["ep"]
    world = stages * dense_dp
    if len(records) != world or {r["rank"] for r in records} != set(range(world)):
        raise ValueError(f"the Recipe needs exactly {world} distinct Actor ranks")
    devices = set()
    for r in records:
        if r["device"]["architecture"].split(":", 1)[0] != architecture:
            raise ValueError(f"this Recipe profile targets the {architecture} operator path")
        if not _same_runtime(r["runtime"], records[0]["runtime"]):
            raise ValueError("Actor ranks have different runtime/source identities")
        pp, dp = divmod(r["rank"], dense_dp)
        ep, expert_dp = dp % ep_size, dp // ep_size
        node, gpu = actor["stage_rank_map"][pp][dp]
        if (
            (r["pp"], r["dp"], r["ep"], r["expert_dp"]) != (pp, dp, ep, expert_dp)
            or r["node_ip"] != node_ips[node]
            or r["physical_gpu"] != gpu
        ):
            raise ValueError("actual Actor rank/node/GPU/EP order differs from the Recipe")
        stage = pp * dense_dp
        groups = dict(
            dp=list(range(stage, stage + dense_dp)),
            ep=[stage + expert_dp * ep_size + i for i in range(ep_size)],
            pp=[dp + p * dense_dp for p in range(stages)],
            expert_dp=[stage + ep + i * ep_size for i in range(dense_dp // ep_size)],
        )
        if r["groups"] != groups:
            raise ValueError("actual MCore communicator membership differs from the Recipe")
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
    validate_actor_placement(records, nodes(), recipe_profile())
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
        raise ValueError("Plugin output must be a coherent shared filesystem on every node")
    return record


def rollout_identity(worker):
    import socket

    import psutil
    from vllm.distributed import get_pp_group, get_tp_group

    from rl_engine.integrations.common.device_identity import hip_device_identity

    from .runtime_versions import runtime_identity

    rollout = recipe_profile()["rollout"]
    replica = int(os.environ["VERL_REPLICA_RANK"])
    tp = get_tp_group()
    if (
        not 0 <= replica < rollout["instances"]
        or tp.world_size != rollout["tp"]
        or get_pp_group().world_size != 1
    ):
        raise ValueError("Rollout engine count or TP size differs from the Recipe")
    # Official verl gives replica r the Actor workers r * TP .. (r + 1) * TP - 1 and passes their Ray GPU ids  # noqa: E501
    # as the server's device list; the mp workers inherit it, so the native local_rank is the TP rank and  # noqa: E501
    # indexes that list. The Recipe's engine_rank_map names the (node, GPU) of each TP rank.
    planned = [tuple(pair) for pair in rollout["engine_rank_map"][replica]]
    visible = [int(i) for i in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")]
    hip = os.environ.get("HIP_VISIBLE_DEVICES")
    if hip is not None and [int(i) for i in hip.split(",")] != visible:
        raise ValueError(
            "HIP_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES differ in the Rollout worker"
        )
    if (
        visible != [gpu for _, gpu in planned]
        or len({node for node, _ in planned}) != 1
        or worker.local_rank != tp.rank_in_group
    ):
        raise ValueError("Rollout physical GPU order differs from the Recipe")
    local_addresses = {
        address.address.split("%", 1)[0]
        for addresses in psutil.net_if_addrs().values()
        for address in addresses
    }
    host_ip = nodes()[planned[0][0]]
    if host_ip not in local_addresses:
        raise ValueError("Rollout engine is on the wrong allocated node")
    identity = dict(
        engine=replica,
        tp_rank=tp.rank_in_group,
        node_ip=host_ip,
        physical_gpu=visible[worker.local_rank],
        hostname=socket.gethostname(),
        pid=os.getpid(),
        device=hip_device_identity(),
        runtime=runtime_identity(),
    )
    actors = json.loads(
        (Path(os.environ["RLK_PLUGIN_OUTPUT"]) / "actor-placement.json").read_text()
    )
    node, gpu = planned[tp.rank_in_group]
    actor_rank = node * recipe_profile()["hardware"]["gpus_per_node"] + gpu
    actor = next(r for r in actors["ranks"] if r["rank"] == actor_rank)
    if identity["device"]["pci_bus_id"] != actor["device"]["pci_bus_id"]:
        raise ValueError("colocated Actor/Rollout ranks refer to different physical GPUs")
    if not _same_runtime(identity["runtime"], actor["runtime"]):
        raise ValueError("colocated Actor/Rollout runtime/source identities differ")
    return identity


def validate_rollout_receipts(receipts, version, rollout=None):
    rollout = rollout or recipe_profile()["rollout"]
    expected = {(e, t) for e in range(rollout["instances"]) for t in range(rollout["tp"])}
    actual = {(r["engine"], r["tp_rank"]) for r in receipts}
    if len(receipts) != len(expected) or actual != expected:
        raise ValueError("missing or duplicate readback from the Rollout engines")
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
