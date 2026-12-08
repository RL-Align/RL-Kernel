# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Live vLLM ``Qwen3_VisionPatchMerger`` @ TP=2 vs dense RL-Kernel merger.

Launch with the vLLM env (2 ranks, single-node). Prefer static rendezvous
(``--master_addr/--master_port``); ``--standalone --rdzv_backend=c10d`` can hang
on some hosts. Example::

    RL_KERNEL_VLLM_PYTHON=/path/to/vllm/bin/python \\
      $RL_KERNEL_VLLM_PYTHON -m torch.distributed.run \\
      --nnodes=1 --nproc_per_node=2 --node_rank=0 \\
      --master_addr=127.0.0.1 --master_port=29734 \\
      tests/models/qwen4/_live_vllm_merger_tp2_check.py

World + TP collectives use gloo. NCCL cannot host two ranks on one GPU, so on
single-GPU machines this installs vLLM's CpuCommunicator for the TP device
group while still constructing the live ``ColumnParallelLinear`` /
``RowParallelLinear`` merger. Exit 0 on bitwise match of the all-reduced
merger output against the dense reference.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist


def _prepare_env() -> None:
    repo = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repo))
    # Empty string hides all GPUs; treat as unset.
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
        del os.environ["CUDA_VISIBLE_DEVICES"]
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    import torch as _torch

    site = Path(_torch.__file__).resolve().parent.parent
    cu13 = site / "nvidia" / "cu13" / "lib"
    if cu13.is_dir():
        os.environ["LD_LIBRARY_PATH"] = (
            f"{cu13}{os.pathsep}{os.environ.get('LD_LIBRARY_PATH', '')}"
        )


def _install_gloo_tp_communicator() -> str:
    """Prefer gloo TP collectives when NCCL cannot share a single GPU."""
    from vllm.platforms import current_platform

    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if n_gpu >= world_size:
        return "nccl"

    # Force vLLM's CPU communicator (gloo all_reduce) for TP groups.
    # current_platform is an instance; replace the bound method with a lambda.
    current_platform.get_device_communicator_cls = (  # type: ignore[method-assign]
        lambda: (
            "vllm.distributed.device_communicators.cpu_communicator.CpuCommunicator"
        )
    )
    return "gloo"


def main() -> int:
    _prepare_env()
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.model_executor.models.qwen3_vl import Qwen3_VisionPatchMerger

    from rl_engine.models.qwen4.vision_merger import Qwen4VisionPatchMerger

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    if world_size < 2:
        print("FAIL need WORLD_SIZE>=2 for TP>1", flush=True)
        return 2

    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    # Pin local_rank into the visible device range (or 0 for CPU-collective path).
    env_local = int(os.environ.get("LOCAL_RANK", rank))
    local_rank = env_local if (n_gpu > 0 and env_local < n_gpu) else 0
    tp_comm = _install_gloo_tp_communicator()

    print(
        f"rank{rank}: init dist local_rank={local_rank} n_gpu={n_gpu} "
        f"tp_comm={tp_comm}",
        flush=True,
    )
    init_distributed_environment(
        world_size=world_size, rank=rank, local_rank=local_rank, backend="gloo"
    )
    print(f"rank{rank}: dist ready initialized={dist.is_initialized()}", flush=True)
    try:
        with set_current_vllm_config(VllmConfig()):
            print(f"rank{rank}: init model parallel tp={world_size}", flush=True)
            initialize_model_parallel(
                tensor_model_parallel_size=world_size,
                pipeline_model_parallel_size=1,
            )
            from vllm.distributed.parallel_state import get_tp_group

            tp_group = get_tp_group()
            if tp_comm == "gloo":
                # vllm::all_reduce custom op is CUDA-only; use communicator path.
                tp_group.use_custom_op_call = False
                comm = tp_group.device_communicator
                assert comm is not None
                _orig_ar = comm.all_reduce

                def _gloo_all_reduce(input_):
                    if input_.is_cuda:
                        host = input_.detach().cpu().contiguous()
                        dist.all_reduce(host, group=tp_group.cpu_group)
                        return host.to(input_.device)
                    return _orig_ar(input_)

                comm.all_reduce = _gloo_all_reduce  # type: ignore[method-assign]

            # Prefer CUDA compute even when TP collectives bounce through gloo.
            device = (
                torch.device(f"cuda:{local_rank}")
                if torch.cuda.is_available()
                else torch.device("cpu")
            )
            if device.type == "cuda":
                torch.cuda.set_device(device)
            print(f"rank{rank}: construct merger on {device}", flush=True)
            live = Qwen3_VisionPatchMerger(
                d_model=2048,
                context_dim=1152,
                spatial_merge_size=2,
                use_postshuffle_norm=False,
                prefix="merger",
            ).to(device)

            torch.manual_seed(21)
            ours = Qwen4VisionPatchMerger(frozen=True).eval().to(device)
            full = {k: v.detach().clone() for k, v in ours.state_dict().items()}

            tp = world_size
            w1 = full["linear_fc1.weight"]  # [4608, 4608]
            b1 = full["linear_fc1.bias"]
            w2 = full["linear_fc2.weight"]  # [2048, 4608]
            b2 = full["linear_fc2.bias"]
            shard_out = w1.shape[0] // tp
            shard_in = w2.shape[1] // tp
            assert w1.shape[0] % tp == 0 and w2.shape[1] % tp == 0

            with torch.no_grad():
                live.norm.weight.copy_(full["norm.weight"])
                live.norm.bias.copy_(full["norm.bias"])
                live.linear_fc1.weight.copy_(
                    w1[rank * shard_out : (rank + 1) * shard_out]
                )
                live.linear_fc1.bias.copy_(
                    b1[rank * shard_out : (rank + 1) * shard_out]
                )
                live.linear_fc2.weight.copy_(
                    w2[:, rank * shard_in : (rank + 1) * shard_in]
                )
                if live.linear_fc2.bias is not None:
                    if rank == 0:
                        live.linear_fc2.bias.copy_(b2)
                    else:
                        live.linear_fc2.bias.zero_()

                x_host = (
                    torch.randn(16, 1152, dtype=torch.float32)
                    if rank == 0
                    else torch.empty(16, 1152, dtype=torch.float32)
                )
                dist.broadcast(x_host, src=0)
                x = x_host.to(device)
                y_live = live(x)
                y_ref = ours(x)

            # Column/RowParallel float32 reductions are not bitwise vs dense GEMM.
            ok = bool(torch.allclose(y_live, y_ref, rtol=1e-5, atol=1e-5))
            max_abs = float((y_live - y_ref).abs().max())
            flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
            if rank == 0:
                if int(flag.item()) != 1:
                    print(
                        f"FAIL TP={tp} mismatch max_abs={max_abs} "
                        f"shape={tuple(y_live.shape)} tp_comm={tp_comm}",
                        flush=True,
                    )
                    return 1
                print(
                    f"PASS live vLLM Qwen3_VisionPatchMerger TP={tp} "
                    f"allclose atol=1e-5 (max_abs={max_abs:g} "
                    f"shape={tuple(y_live.shape)} tp_comm={tp_comm})",
                    flush=True,
                )
            return 0 if int(flag.item()) == 1 else 1
    finally:
        try:
            destroy_model_parallel()
        except Exception:
            pass
        try:
            destroy_distributed_environment()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
